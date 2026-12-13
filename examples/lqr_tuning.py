"""Tune LQR weights by differentiating through the Riccati recursion and the closed loop.

A planar quadrotor (position ``x, z``, tilt ``theta`` and their rates, two rotor thrusts) returns to
hover from four offsets while a gust pushes it sideways. Finite-horizon LQR computes its gains on the
nominal model by the backward Riccati recursion

    S = R + B^T P B,   K = S^{-1} B^T P A,   P <- Q + A^T P (A - B K),

with ``Q = diag(exp(q))`` and ``R = exp(r) I``. The closed loop runs on the true vehicle, 20% heavier,
and its cost is what the designer cares about: position error, thrust, a penalty on tilting past
0.25 rad and the final position error. That is not the LQR cost, so the seven log-weights are tuned
for it by L-BFGS with the gradient of the closed-loop cost.

Both loops are scans. The recursion runs with ``reverse=True``, so step ``k`` stores the gain of time
``k`` and the closed loop reads the gains in order. The closed loop takes the step number with
``index=True`` to compute the gust. Reverse mode runs back through both scans and the Cholesky solve
inside the recursion.
"""

import numpy as np
from scipy import linalg as sla
from scipy import optimize

import scaly as sc
from scaly import linalg

H, N = 0.05, 100  # a 5 s horizon
NX, NU = 6, 2
G, ARM, TILT_LIMIT = 9.81, 0.15, 0.25
STARTS = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, -0.5], [0.5, 0.5]])  # (x, z) offsets from hover
NS = len(STARTS)


def hover_model(mass: float, inertia: float) -> tuple[np.ndarray, np.ndarray]:
  """The hover linearization in ``(x, z, theta, vx, vz, omega)``, discretized exactly."""
  a = np.zeros((NX, NX))
  a[0:3, 3:6] = np.eye(3)
  a[3, 2] = -G
  b = np.zeros((NX, NU))
  b[4] = 1.0 / mass
  b[5] = [ARM / inertia, -ARM / inertia]
  continuous = np.zeros((NX + NU, NX + NU))
  continuous[:NX, :NX], continuous[:NX, NX:] = a, b
  big = sla.expm(continuous * H)
  return big[:NX, :NX], big[:NX, NX:]


A_NOM, B_NOM = hover_model(0.5, 0.005)
A_TRUE, B_TRUE = hover_model(0.6, 0.006)


@sc.function(sc.arg("P", (NX, NX)), sc.arg("w", NX + 1))
def riccati_step(P: sc.Expr, w: sc.Expr) -> tuple[sc.Expr, sc.Expr]:
  a, b = sc.const(A_NOM), sc.const(B_NOM)
  K, _ = linalg.solve(sc.diag(w[NX].exp() * sc.const(np.ones(NU))) + b.T @ P @ b, b.T @ P @ a, assume="pos")
  P_prev = sc.diag(w[:NX].exp()) + a.T @ P @ (a - b @ K)
  return 0.5 * (P_prev + P_prev.T), K


@sc.function(sc.arg("X", (NX, NS)), sc.arg("k", sc.TensorType((), sc.dtypes.int64)), sc.arg("K", (NU, NX)))
def closed_loop_step(X: sc.Expr, k: sc.Expr, K: sc.Expr) -> tuple[sc.Expr, sc.Expr]:
  U = -(K @ X)
  t = H * sc.cast(k, "float64")
  push = sc.const(np.eye(NX)[:, 3:4] * H) * 3.0 * (-(((t - 1.5) / 0.3) ** 2)).exp()  # the gust, the same for every start
  tilt_excess = sc.maximum(X[2].abs() - TILT_LIMIT, 0.0)
  cost = H * (sc.sumsqr(X[0:2]) + 0.01 * sc.sumsqr(U) + 100.0 * sc.sumsqr(tilt_excess))
  return sc.const(A_TRUE) @ X + sc.const(B_TRUE) @ U + push, cost


@sc.function(sc.arg("w", NX + 1), outputs=sc.arg("cost", ()))
def closed_loop_cost(w: sc.Expr) -> sc.Expr:
  _, (gains,) = sc.scan(riccati_step, sc.diag(w[:NX].exp()), (sc.broadcast(w),), length=N, reverse=True)
  x0 = np.zeros((NX, NS))
  x0[0:2] = STARTS.T
  x_final, (costs,) = sc.scan(closed_loop_step, sc.const(x0), (gains,), length=N, index=True)
  return costs.sum() + 10.0 * sc.sumsqr(x_final[0:2])


value_and_grad = closed_loop_cost.factory("closed_loop_cost_and_grad", ["w"], ["cost", sc.factory.Grad("cost", "w")])


def reference_cost(w: np.ndarray) -> float:
  """The same closed-loop cost in NumPy."""
  q, r = np.diag(np.exp(w[:NX])), np.exp(w[NX]) * np.eye(NU)
  p, gains = q.copy(), []
  for _ in range(N):
    k = np.linalg.solve(r + B_NOM.T @ p @ B_NOM, B_NOM.T @ p @ A_NOM)
    p = q + A_NOM.T @ p @ (A_NOM - B_NOM @ k)
    p = 0.5 * (p + p.T)
    gains.append(k)
  x = np.zeros((NX, NS))
  x[0:2] = STARTS.T
  total = 0.0
  for step, k in enumerate(reversed(gains)):
    u = -k @ x
    total += H * (np.sum(x[0:2] ** 2) + 0.01 * np.sum(u**2) + 100.0 * np.sum(np.maximum(np.abs(x[2]) - TILT_LIMIT, 0.0) ** 2))
    x = A_TRUE @ x + B_TRUE @ u + np.eye(NX)[:, 3:4] * H * 3.0 * np.exp(-(((H * step - 1.5) / 0.3) ** 2))
  return total + 10.0 * np.sum(x[0:2] ** 2)


start = np.zeros(NX + 1)
cost, grad = value_and_grad(start)
eps = 1e-6
grad_fd = np.array([(reference_cost(start + eps * e) - reference_cost(start - eps * e)) / (2 * eps) for e in np.eye(NX + 1)])
print(f"Q = I, R = I: closed-loop cost {float(cost):.4f} (NumPy {reference_cost(start):.4f})")
print(f"gradient vs central differences of the NumPy cost: {np.abs(grad - grad_fd).max():.1e}")
assert abs(cost - reference_cost(start)) < 1e-10 * reference_cost(start)
assert np.abs(grad - grad_fd).max() < 1e-6 * np.abs(grad_fd).max()

result = optimize.minimize(value_and_grad, start, jac=True, method="L-BFGS-B", bounds=[(-8.0, 8.0)] * (NX + 1), options={"maxiter": 60})
print(f"tuned closed-loop cost {result.fun:.4f} after {result.nfev} evaluations (NumPy {reference_cost(result.x):.4f})")
print("tuned weights: " + ", ".join(f"{n} {np.exp(w):.3g}" for n, w in zip(["x", "z", "theta", "vx", "vz", "omega", "r"], result.x, strict=True)))
assert abs(result.fun - reference_cost(result.x)) < 1e-10 * result.fun
assert result.fun < 0.8 * float(cost)
