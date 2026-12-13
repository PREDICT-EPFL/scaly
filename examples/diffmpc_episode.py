"""Differentiable model predictive control: learn an MPC's state weights from the gradient of an episode.

A batch of initial states runs a 50-step episode. Every step solves a linear-quadratic (LQ) MPC problem
at the current state, applies the first control to ``x+ = A x + B u + b`` and adds ``|x+|^2 + |u|^2``
to the episode's cost. The MPC has ``T`` knots, cost ``1/2 sum_t x_t' Q x_t + 1/2 sum_t u_t' R u_t``
and ``Q = diag(qd)``. Learning ``qd`` needs the gradient of the episode cost through every MPC solve.
This is the setting of the DiffMPC study's reinforcement-learning benchmark.

``mpc`` solves the LQ problem by a Riccati ``scan`` backward over the horizon and returns
``u_0 = K_0 x_0 + k_0``. ``episode`` maps it with ``vmap`` over the batch inside a ``scan`` over the
episode, and reverse mode differentiates through all of it. ``mpc_implicit`` is the same MPC with a
custom reverse rule from the implicit-function theorem on the LQ problem (Amos et al., "Differentiable
MPC", 2018): the adjoint problem has the same Riccati gains and a single linear term, so the rule is one
rollout of the solution and of its adjoint instead of reverse mode through the recursion.
"""

import numpy as np
from scipy import optimize

import scaly as sc
from scaly import linalg

NX, NU, T, BATCH, STEPS = 8, 4, 30, 16, 50
rng = np.random.default_rng(0)
A = np.eye(NX) + 0.1 * rng.standard_normal((NX, NX))
lam, V = np.linalg.eig(A)
A = (V @ np.diag(np.where(np.abs(lam) < 0.99, lam, lam / (np.abs(lam) + 0.01))) @ np.linalg.inv(V)).real  # stable
B = rng.standard_normal((NX, NU))
b = 0.01 * rng.standard_normal(NX)
R = np.eye(NU)
X0 = 5.0 * rng.standard_normal((BATCH, NX))


@sc.function(sc.arg("P", (NX, NX)), sc.arg("p", NX), sc.arg("qd", NX))
def riccati_step(P: sc.Expr, p: sc.Expr, qd: sc.Expr) -> tuple[sc.Expr, ...]:
  pb = P @ sc.const(b) + p
  Qux = sc.const(B.T) @ P @ sc.const(A)
  gains, _ = linalg.solve(sc.const(R) + sc.const(B.T) @ P @ sc.const(B), -sc.concat([Qux, (sc.const(B.T) @ pb)[:, None]], axis=1), assume="pos")
  K, k = gains[:, :NX], gains[:, NX]
  P_prev = sc.const(A.T) @ P @ sc.const(A) + Qux.T @ K
  return 0.5 * (P_prev + P_prev.T) + sc.diag(qd), sc.const(A.T) @ pb + Qux.T @ k, K, k, P


def riccati(qd: sc.Expr) -> tuple[sc.Expr, ...]:
  """Step ``t`` stores the gains ``K_t``, ``k_t`` and the matrix ``P_{t+1}`` it started from."""
  _, stacked = sc.scan(riccati_step, (sc.diag(qd), sc.const(np.zeros(NX))), (sc.broadcast(qd),), length=T - 1, reverse=True)
  return stacked


@sc.function(sc.arg("x0", NX), sc.arg("qd", NX), outputs=sc.arg("u0", NU))
def mpc(x0: sc.Expr, qd: sc.Expr) -> sc.Expr:
  K, k, _ = riccati(qd)
  return K[0] @ x0 + k[0]


@sc.function(sc.arg("x0", NX), sc.arg("qd", NX))
def mpc_fwd(x0: sc.Expr, qd: sc.Expr) -> tuple[sc.Expr, tuple[sc.Expr, ...]]:
  K, k, P = riccati(qd)
  return K[0] @ x0 + k[0], (x0, K, k, P[0])


@sc.function()
def adjoint_step(x: sc.Expr, dx: sc.Expr, K: sc.Expr, k: sc.Expr) -> tuple[sc.Expr, sc.Expr, sc.Expr]:
  x_next = sc.const(A) @ x + sc.const(B) @ (K @ x + k) + sc.const(b)
  dx_next = sc.const(A) @ dx + sc.const(B) @ (K @ dx)
  return x_next, dx_next, dx_next * x_next


@sc.function()
def mpc_bwd(residuals: tuple[sc.Expr, ...], u_bar: sc.Expr) -> tuple[sc.Expr, sc.Expr]:
  """``x0_bar = K_0' u_bar`` and ``qd_bar = sum_t dx_t * x_t`` over the solution and the adjoint rollout."""
  x0, K, k, P1 = residuals
  du0, _ = linalg.solve(sc.const(R) + sc.const(B.T) @ P1 @ sc.const(B), -u_bar, assume="pos")
  x1 = sc.const(A) @ x0 + sc.const(B) @ (K[0] @ x0 + k[0]) + sc.const(b)
  dx1 = sc.const(B) @ du0
  _, (products,) = sc.scan(adjoint_step, (x1, dx1), (K[1:], k[1:]), length=T - 2)
  return K[0].T @ u_bar, dx1 * x1 + products.sum(axis=0)


mpc_implicit = sc.custom_derivative(mpc, fwd=mpc_fwd, bwd=mpc_bwd)


def make_episode(controller: sc.Function) -> sc.Function:
  @sc.function(sc.arg("X", (BATCH, NX)), sc.arg("cost", ()), sc.arg("qd", NX))
  def episode_step(X: sc.Expr, cost: sc.Expr, qd: sc.Expr) -> tuple[sc.Expr, sc.Expr]:
    U = sc.vmap(controller, BATCH)(X, sc.broadcast(qd))
    X_next = X @ sc.const(A.T) + U @ sc.const(B.T) + sc.const(b)
    return X_next, cost + sc.sumsqr(X_next) + sc.sumsqr(U)

  @sc.function(sc.arg("X0", (BATCH, NX)), sc.arg("qd", NX), outputs=sc.arg("cost", ()), name=f"episode_{controller.name}")
  def episode(X0: sc.Expr, qd: sc.Expr) -> sc.Expr:
    (_, cost), _ = sc.scan(episode_step, (X0, sc.const(0.0)), (sc.broadcast(qd),), length=STEPS)
    return cost

  return episode


episode = make_episode(mpc)
gradient_ad = sc.gradient(episode, "cost", "qd")
gradient_implicit = sc.gradient(make_episode(mpc_implicit), "cost", "qd")


def mpc_kkt(x0: np.ndarray, qd: np.ndarray) -> np.ndarray:
  """The first control of the LQ problem from its Karush-Kuhn-Tucker (KKT) system, an equality-constrained quadratic program."""
  nz, ne = (T - 1) * (NX + NU), (T - 1) * NX  # z = (x_1 .. x_{T-1}, u_0 .. u_{T-2})
  H = np.diag(np.r_[np.tile(qd, T - 1), np.tile(np.diag(R), T - 1)])
  E, e = np.zeros((ne, nz)), np.zeros(ne)
  for t in range(T - 1):  # x_{t+1} - A x_t - B u_t = b
    E[t * NX : (t + 1) * NX, t * NX : (t + 1) * NX] = np.eye(NX)
    E[t * NX : (t + 1) * NX, (T - 1) * NX + t * NU : (T - 1) * NX + (t + 1) * NU] = -B
    if t > 0:
      E[t * NX : (t + 1) * NX, (t - 1) * NX : t * NX] = -A
    e[t * NX : (t + 1) * NX] = b + (A @ x0 if t == 0 else 0.0)
  z = np.linalg.solve(np.block([[H, E.T], [E, np.zeros((ne, ne))]]), np.r_[np.zeros(nz), e])
  return z[(T - 1) * NX : (T - 1) * NX + NU]


def episode_numpy(qd: np.ndarray) -> float:
  P, p, gains = np.diag(qd), np.zeros(NX), []
  for _ in range(T - 1):
    pb = P @ b + p
    S = R + B.T @ P @ B
    K, k = -np.linalg.solve(S, B.T @ P @ A), -np.linalg.solve(S, B.T @ pb)
    P, p = A.T @ P @ A + (B.T @ P @ A).T @ K + np.diag(qd), A.T @ pb + (B.T @ P @ A).T @ k
    P = 0.5 * (P + P.T)
    gains.append((K, k))
  K0, k0 = gains[-1]
  X, cost = X0, 0.0
  for _ in range(STEPS):
    U = X @ K0.T + k0
    X = X @ A.T + U @ B.T + b
    cost += np.sum(X**2) + np.sum(U**2)
  return cost


qd = np.full(NX, 3.0)
u_error = max(np.abs(mpc(x0, qd) - mpc_kkt(x0, qd)).max() for x0 in X0[:4])
print(f"Riccati MPC vs the LQ problem solved as one KKT system: {u_error:.1e}")
assert u_error < 1e-10

cost, g_ad, g_implicit = episode(X0, qd), gradient_ad(X0, qd), gradient_implicit(X0, qd)
g_fd = np.array([(episode_numpy(qd + 1e-5 * e) - episode_numpy(qd - 1e-5 * e)) / 2e-5 for e in np.eye(NX)])
print(f"episode cost {cost:.4f} (NumPy {episode_numpy(qd):.4f})")
print(
  f"gradient in qd: reverse mode vs central differences {np.abs(g_ad - g_fd).max() / np.abs(g_fd).max():.1e}, implicit rule vs reverse mode {np.abs(g_implicit - g_ad).max() / np.abs(g_ad).max():.1e}"
)
assert abs(cost - episode_numpy(qd)) < 1e-10 * cost
assert np.abs(g_ad - g_fd).max() < 1e-6 * np.abs(g_fd).max()
assert np.abs(g_implicit - g_ad).max() < 1e-10 * np.abs(g_ad).max()

start = np.full(NX, 0.1)
learned = optimize.minimize(lambda q: (episode(X0, q), gradient_implicit(X0, q)), start, jac=True, method="L-BFGS-B", bounds=[(0.01, None)] * NX)
print(f"learning qd with L-BFGS-B: episode cost {episode(X0, start):.2f} -> {learned.fun:.2f} in {learned.nfev} evaluations")
print("learned qd: " + np.array2string(learned.x, precision=3))
assert learned.fun < 0.97 * episode(X0, start)
assert np.abs(learned.x - 1.0).max() < 0.1  # the episode's own weights: |x+|^2 + |u|^2 is the LQR cost with Q = R = I
