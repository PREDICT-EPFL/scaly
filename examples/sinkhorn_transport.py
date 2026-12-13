"""Entropic optimal transport by the log-domain Sinkhorn iteration, and its gradient through the loop.

Moving the histogram ``a`` on points ``x`` to the histogram ``b`` on points ``y`` at cost
``C_ij = |x_i - y_j|^2``, regularized with entropy ``eps``, has a dual solved by the Sinkhorn iteration
on the potentials ``(f, g)``,

    f_i = eps log a_i - eps LSE_j((g_j - C_ij) / eps),   g_j = eps log b_j - eps LSE_i((f_i - C_ij) / eps),

written with log-sum-exps so that a small ``eps`` does not underflow. The iteration runs in a
``while_loop`` until the row sums of the plan ``P_ij = exp((f_i + g_j - C_ij) / eps)`` match ``a``.

The regularized cost ``W_eps(a, b) = <f, a> + <g, b>`` is differentiable in ``a``, and the envelope
theorem says its gradient is the potential ``f``, up to a constant since ``a`` lives on the simplex.
``sc.gradient`` through the loop, which differentiates the iterations actually taken, gives the same
answer, and so do central differences. For a small ``eps`` the transport cost of the plan, ``<P, C>``,
approaches the exact one-dimensional ``W_2^2``, computed here from the quantile functions.
"""

import numpy as np

import scaly as sc

N, M = 100, 80
EPS, TOL, MAX_ITER = 2e-3, 1e-11, 3000


def lse(values: sc.Expr, axis: int) -> sc.Expr:
  """``log sum exp`` along ``axis``, shifted by the maximum."""
  shift = sc.max(values, axis=axis, keepdims=True)
  return (shift + (values - shift).exp().sum(axis=axis, keepdims=True).log()).squeeze(axis)


def plan(f: sc.Expr, g: sc.Expr, C: sc.Expr) -> sc.Expr:
  return ((f[:, None] + g[None, :] - C) / EPS).exp()


@sc.function(sc.arg("f", N), sc.arg("g", M), sc.arg("error", ()), sc.arg("a", N), sc.arg("b", M), sc.arg("C", (N, M)))
def sinkhorn_step(f: sc.Expr, g: sc.Expr, error: sc.Expr, a: sc.Expr, b: sc.Expr, C: sc.Expr) -> tuple[sc.Expr, sc.Expr, sc.Expr]:
  f = EPS * a.log() - EPS * lse((g[None, :] - C) / EPS, axis=1)
  g = EPS * b.log() - EPS * lse((f[:, None] - C) / EPS, axis=0)
  return f, g, (plan(f, g, C).sum(axis=1) - a).abs().sum()


@sc.function(
  sc.arg("f", N),
  sc.arg("g", M),
  sc.arg("error", ()),
  sc.arg("a", N),
  sc.arg("b", M),
  sc.arg("C", (N, M)),
  outputs=sc.arg("go", sc.TensorType((), sc.dtypes.bool_)),
)
def not_converged(f: sc.Expr, g: sc.Expr, error: sc.Expr, a: sc.Expr, b: sc.Expr, C: sc.Expr) -> sc.Expr:
  return error > TOL


@sc.function(
  sc.arg("a", N),
  sc.arg("b", M),
  sc.arg("x", N),
  sc.arg("y", M),
  outputs=sc.group(sc.arg("W", ()), sc.arg("plan_cost", ()), sc.arg("f", N), sc.arg("iterations", sc.TensorType((), sc.dtypes.int64))),
)
def transport(a: sc.Expr, b: sc.Expr, x: sc.Expr, y: sc.Expr) -> tuple[sc.Expr, sc.Expr, sc.Expr, sc.Expr]:
  C = (x[:, None] - y[None, :]) ** 2
  start = (sc.const(np.zeros(N)), sc.const(np.zeros(M)), sc.const(1.0))
  (f, g, _), iterations = sc.while_loop(not_converged, sinkhorn_step, start, max_iter=MAX_ITER, params=(a, b, C))
  return (f * a).sum() + (g * b).sum(), (plan(f, g, C) * C).sum(), f, iterations


transport_grad = sc.gradient(transport, "W", "a")


def mixture(points: np.ndarray, centers: list[float], widths: list[float], weights: list[float]) -> np.ndarray:
  h = sum(w * np.exp(-0.5 * ((points - c) / s) ** 2) for c, s, w in zip(centers, widths, weights, strict=True)) + 1e-3
  return h / h.sum()


def exact_w2(a: np.ndarray, x: np.ndarray, b: np.ndarray, y: np.ndarray) -> float:
  """One-dimensional ``W_2^2`` by integrating the squared difference of the quantile functions."""
  levels = np.unique(np.r_[0.0, np.cumsum(a), np.cumsum(b)].clip(0, 1))
  mid = 0.5 * (levels[1:] + levels[:-1])
  qa = x[np.minimum(np.searchsorted(np.cumsum(a), mid), len(x) - 1)]
  qb = y[np.minimum(np.searchsorted(np.cumsum(b), mid), len(y) - 1)]
  return float(np.sum(np.diff(levels) * (qa - qb) ** 2))


x, y = np.linspace(0, 1, N), np.linspace(0, 1, M)
a = mixture(x, [0.2, 0.6], [0.05, 0.1], [1.0, 0.5])
b = mixture(y, [0.45, 0.8], [0.08, 0.04], [0.7, 1.0])
w, plan_cost, f, iterations = transport(a, b, x, y)
grad = transport_grad(a, b, x, y)
w2 = exact_w2(a, x, b, y)
print(f"Sinkhorn with eps = {EPS}: {iterations} iterations, W_eps = {w:.6f}")
print(f"the plan's transport cost <P, C> = {plan_cost:.6f}; the exact W_2^2 = {w2:.6f}")
assert iterations < MAX_ITER
assert abs(plan_cost - w2) < 0.05 * w2

center = lambda v: v - v.mean()  # gradients on the simplex are defined up to a constant
gap = np.abs(center(grad) - center(f)).max() / np.abs(center(f)).max()
direction = center(np.random.default_rng(0).standard_normal(N))
h = 1e-6
fd = (transport(a + h * direction, b, x, y)[0] - transport(a - h * direction, b, x, y)[0]) / (2 * h)
print(f"gradient through the loop vs the potential f (envelope theorem): relative difference {gap:.1e}")
print(f"directional derivative: {grad @ direction:.8f} by reverse mode, {fd:.8f} by central differences")
assert gap < 1e-6
assert abs(grad @ direction - fd) < 1e-5 * abs(fd)
