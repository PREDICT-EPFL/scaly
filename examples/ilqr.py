"""Iterative LQR (iLQR) for a car-like robot, the whole trajectory optimizer generated as one C function.

A car-like robot, ``x = (px, py, heading, speed)``, steered by ``u = (acceleration, curvature)``,

    px' = v cos(h),   py' = v sin(h),   h' = v kappa,   v' = a,

discretized by forward Euler with ``dt = 0.1`` s, must park past two circular obstacles. The cost is
quadratic in the state error and the inputs, plus a smooth exponential penalty inside each obstacle's
safety radius, and the goal is a parameter.

iLQR (Li and Todorov 2004, with the regularization of Tassa et al. 2012) is three loops here:

* the backward pass, a ``scan`` with ``reverse=True`` that carries the value function's gradient and
  Hessian. Each step's local model comes from derivative requests: the Jacobians of the dynamics and
  the gradients and Hessians of the cost. Its gains come from a Cholesky solve.
* the forward pass, a ``scan`` rolling out the feedback policy ``u = u_k + alpha k_k + K_k (x - x_k)``,
  mapped with ``vmap`` over eight step sizes ``alpha`` so the line search tries them all at once.
* an outer ``while_loop`` that keeps the best decrease, or rejects the step and raises the
  Levenberg-Marquardt regularization ``mu`` of ``Q_uu``, until the cost stops decreasing.

The solution is checked for first-order optimality with the gradient of the rolled-out cost in the
inputs, by one reverse sweep, and compared with SciPy's L-BFGS on that same gradient.
"""

import numpy as np
from scipy import optimize

import scaly as sc
from scaly import linalg

NX, NU, N, DT = 4, 2, 60, 0.1
Q = np.diag([0.0, 0.0, 0.0, 0.1])
R = np.diag([0.05, 0.5])
QF = np.diag([100.0, 100.0, 50.0, 10.0])
OBSTACLES = np.array([[2.0, 0.6, 0.6], [4.0, 1.7, 0.5]])  # (x, y, radius)
PENALTY, SOFTNESS = 20.0, 0.1
ALPHAS = 0.5 ** np.arange(8)
MAX_ITER, TOL = 200, 1e-10


@sc.function(sc.arg("x", NX), sc.arg("u", NU), outputs=sc.arg("xnext", NX))
def step(x: sc.Expr, u: sc.Expr) -> sc.Expr:
  h, v = x[2], x[3]
  return x + DT * sc.stack([v * h.cos(), v * h.sin(), v * u[1], u[0]])


@sc.function(sc.arg("x", NX), sc.arg("u", NU), sc.arg("goal", NX), outputs=sc.arg("l", ()))
def stage_cost(x: sc.Expr, u: sc.Expr, goal: sc.Expr) -> sc.Expr:
  e = x - goal
  cost = 0.5 * (e @ sc.const(Q) @ e) + 0.5 * (u @ sc.const(R) @ u)
  for ox, oy, radius in OBSTACLES:
    cost = cost + PENALTY * (-((x[0] - ox) ** 2 + (x[1] - oy) ** 2 - radius**2) / SOFTNESS).exp()
  return DT * cost


@sc.function(sc.arg("x", NX), sc.arg("goal", NX), outputs=sc.arg("vf", ()))
def terminal_cost(x: sc.Expr, goal: sc.Expr) -> sc.Expr:
  e = x - goal
  return 0.5 * (e @ sc.const(QF) @ e)


f_x, f_u = sc.jacobian(step, "xnext", "x"), sc.jacobian(step, "xnext", "u")
l_x, l_u = sc.gradient(stage_cost, "l", "x"), sc.gradient(stage_cost, "l", "u")
l_xx, l_uu = sc.hessian(stage_cost, "l", "x"), sc.hessian(stage_cost, "l", "u")
l_ux = sc.jacobian(l_u, "grad_l_u", "x")
v_x, v_xx = sc.gradient(terminal_cost, "vf", "x"), sc.hessian(terminal_cost, "vf", "x")


@sc.function(sc.arg("Vx", NX), sc.arg("Vxx", (NX, NX)), sc.arg("x", NX), sc.arg("u", NU), sc.arg("goal", NX), sc.arg("mu", ()))
def backward_step(Vx: sc.Expr, Vxx: sc.Expr, x: sc.Expr, u: sc.Expr, goal: sc.Expr, mu: sc.Expr) -> tuple[sc.Expr, ...]:
  A, B = f_x(x, u), f_u(x, u)
  Qx, Qu = l_x(x, u, goal) + A.T @ Vx, l_u(x, u, goal) + B.T @ Vx
  Qxx = l_xx(x, u, goal) + A.T @ Vxx @ A
  Qux = l_ux(x, u, goal) + B.T @ Vxx @ A
  Quu = l_uu(x, u, goal) + B.T @ Vxx @ B
  gains, status = linalg.solve(Quu + mu * sc.const(np.eye(NU)), -sc.concat([Qu[:, None], Qux], axis=1), assume="pos")
  k, K = gains[:, 0], gains[:, 1:]
  Vx = Qx + K.T @ Quu @ k + K.T @ Qu + Qux.T @ k
  Vxx = Qxx + K.T @ Quu @ K + K.T @ Qux + Qux.T @ K
  return Vx, 0.5 * (Vxx + Vxx.T), k, K, status


@sc.function(
  sc.arg("x", NX), sc.arg("x_ref", NX), sc.arg("u_ref", NU), sc.arg("k", NU), sc.arg("K", (NU, NX)), sc.arg("alpha", ()), sc.arg("goal", NX)
)
def policy_step(x: sc.Expr, x_ref: sc.Expr, u_ref: sc.Expr, k: sc.Expr, K: sc.Expr, alpha: sc.Expr, goal: sc.Expr) -> tuple[sc.Expr, ...]:
  u = u_ref + alpha * k + K @ (x - x_ref)
  return step(x, u), x, u, stage_cost(x, u, goal)


@sc.function(
  sc.arg("alpha", ()), sc.arg("xs", (N + 1, NX)), sc.arg("us", (N, NU)), sc.arg("k", (N, NU)), sc.arg("K", (N, NU, NX)), sc.arg("goal", NX)
)
def rollout(alpha: sc.Expr, xs: sc.Expr, us: sc.Expr, k: sc.Expr, K: sc.Expr, goal: sc.Expr) -> tuple[sc.Expr, sc.Expr, sc.Expr]:
  b = sc.broadcast
  x_final, (x_new, u_new, costs) = sc.scan(policy_step, xs[0], (xs[:N], us, k, K, b(alpha), b(goal)), length=N)
  return costs.sum() + terminal_cost(x_final, goal), sc.concat([x_new, x_final[None, :]]), u_new


@sc.function(sc.arg("xs", (N + 1, NX)), sc.arg("us", (N, NU)), sc.arg("cost", ()), sc.arg("mu", ()), sc.arg("change", ()), sc.arg("goal", NX))
def ilqr_iteration(xs: sc.Expr, us: sc.Expr, cost: sc.Expr, mu: sc.Expr, change: sc.Expr, goal: sc.Expr) -> tuple[sc.Expr, ...]:
  b = sc.broadcast
  terminal = (v_x(xs[N], goal), v_xx(xs[N], goal))
  gains: tuple[sc.Expr, sc.Expr, sc.Expr] = sc.scan(backward_step, terminal, (xs[:N], us, b(goal), b(mu)), length=N, reverse=True)[1]
  k, K, status = gains
  costs, xs_new, us_new = sc.vmap(rollout, len(ALPHAS))(sc.const(ALPHAS), b(xs), b(us), b(k), b(K), b(goal))
  factored = sc.cast(status, "float64").sum() < 0.5  # every Q_uu was positive definite
  costs = sc.where(sc.isfinite(costs) & factored, costs, np.inf)
  best = sc.argmin(costs)
  new_cost = sc.gather(costs, best)
  accept = new_cost < cost
  return (
    sc.where(accept, sc.gather(xs_new, best, axis=0), xs),
    sc.where(accept, sc.gather(us_new, best, axis=0), us),
    sc.where(accept, new_cost, cost),
    sc.where(accept, sc.maximum(0.1 * mu, 1e-9), 10.0 * mu),
    sc.where(accept, cost - new_cost, change),
  )


@sc.function(
  sc.arg("xs", (N + 1, NX)),
  sc.arg("us", (N, NU)),
  sc.arg("cost", ()),
  sc.arg("mu", ()),
  sc.arg("change", ()),
  sc.arg("goal", NX),
  outputs=sc.arg("go", sc.TensorType((), sc.dtypes.bool_)),
)
def improving(xs: sc.Expr, us: sc.Expr, cost: sc.Expr, mu: sc.Expr, change: sc.Expr, goal: sc.Expr) -> sc.Expr:
  return (change > TOL) & (mu < 1e10)


@sc.function(
  sc.arg("x0", NX),
  sc.arg("goal", NX),
  outputs=sc.group(sc.arg("xs", (N + 1, NX)), sc.arg("us", (N, NU)), sc.arg("cost", ()), sc.arg("iterations", sc.TensorType((), sc.dtypes.int64))),
)
def ilqr(x0: sc.Expr, goal: sc.Expr) -> tuple[sc.Expr, sc.Expr, sc.Expr, sc.Expr]:
  zeros = sc.const(np.zeros((N, NU)))
  cost, xs, us = rollout(sc.const(0.0), sc.concat([x0[None, :], sc.const(np.zeros((N, NX)))]), zeros, zeros, sc.const(np.zeros((N, NU, NX))), goal)
  start = (xs, us, cost, sc.const(1e-6), sc.const(np.inf))
  (xs, us, cost, _, _), iterations = sc.while_loop(improving, ilqr_iteration, start, max_iter=MAX_ITER, params=(goal,))
  return xs, us, cost, iterations


@sc.function(sc.arg("us", N * NU), sc.arg("x0", NX), sc.arg("goal", NX), outputs=sc.arg("cost", ()))
def shooting_cost(us: sc.Expr, x0: sc.Expr, goal: sc.Expr) -> sc.Expr:
  """The cost of the controls ``us`` rolled out from ``x0``."""
  zeros = sc.const(np.zeros((N, NU)))
  cost, _, _ = rollout(
    sc.const(1.0), sc.concat([x0[None, :], sc.const(np.zeros((N, NX)))]), zeros, us.reshape((N, NU)), sc.const(np.zeros((N, NU, NX))), goal
  )
  return cost


shooting_value_and_grad = shooting_cost.factory("shooting", ["us", "x0", "goal"], ["cost", sc.factory.Grad("cost", "us")])


def shooting_cost_numpy(us: np.ndarray, x0: np.ndarray, goal: np.ndarray) -> float:
  x, total = x0, 0.0
  for u in us.reshape(N, NU):
    e = x - goal
    penalty = sum(PENALTY * np.exp(-((x[0] - ox) ** 2 + (x[1] - oy) ** 2 - r**2) / SOFTNESS) for ox, oy, r in OBSTACLES)
    total += DT * (0.5 * e @ Q @ e + 0.5 * u @ R @ u + penalty)
    x = x + DT * np.array([x[3] * np.cos(x[2]), x[3] * np.sin(x[2]), x[3] * u[1], u[0]])
  return total + 0.5 * (x - goal) @ QF @ (x - goal)


x0, goal = np.zeros(NX), np.array([6.0, 2.5, np.pi / 2, 0.0])
xs, us, cost, iterations = ilqr(x0, goal)
_, grad = shooting_value_and_grad(us.ravel(), x0, goal)
clearance = min(float(np.min(np.hypot(xs[:, 0] - ox, xs[:, 1] - oy) - r)) for ox, oy, r in OBSTACLES)
print(f"iLQR: cost {cost:.6f} after {iterations} iterations (NumPy rollout of its controls {shooting_cost_numpy(us, x0, goal):.6f})")
print(f"first-order optimality: |d cost / d u|_inf = {np.abs(grad).max():.1e} (reverse mode through the rollout)")
print(f"final pose error {np.array2string(xs[-1] - goal, precision=3)}; closest approach to an obstacle's edge {clearance:.3f} m")
assert iterations < MAX_ITER
assert abs(cost - shooting_cost_numpy(us, x0, goal)) < 1e-10 * cost
assert np.abs(grad).max() < 1e-5
assert clearance > 0.0 and np.abs(xs[-1, :2] - goal[:2]).max() < 0.1

lbfgs = optimize.minimize(
  shooting_value_and_grad, np.zeros(N * NU), args=(x0, goal), jac=True, method="L-BFGS-B", options={"maxiter": 5000, "gtol": 1e-9}
)
print(f"L-BFGS on the same single-shooting gradient: cost {lbfgs.fun:.6f} after {lbfgs.nfev} evaluations")
assert -1e-9 < lbfgs.fun - cost < 1e-4 * cost  # the same local minimum, which iLQR resolves more tightly
