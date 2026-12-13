"""Gaussian-process regression: the marginal likelihood through a Cholesky factor, to second order.

A zero-mean Gaussian process with the squared-exponential kernel and noise,

    k(x, x') = sf^2 exp(-|x - x'|^2 / (2 l^2)),   K = k(X, X) + sn^2 I,

has the negative log marginal likelihood

    NLL(theta) = 1/2 y^T K^{-1} y + sum_i log L_ii + n/2 log(2 pi),   K = L L^T,

in the log-hyperparameters ``theta = (log l, log sf, log sn)``. ``marginal_likelihood`` computes it with
the generated Cholesky factorization and a triangular solve, and derivative requests differentiate
through them. The value and gradient, combined in one function, are checked against the textbook
formula ``1/2 tr((K^{-1} - alpha alpha^T) dK/dtheta)`` and drive L-BFGS. The Hessian, its own function,
polishes the L-BFGS solution with three Newton steps and gives at the optimum the Laplace approximation
of the hyperparameters' posterior. ``predict`` computes the mean ``k_*^T K^{-1} y`` and the variance
``k(x_*, x_*) - |L^{-1} k_*|^2`` on a test grid, the part one would deploy.
"""

import numpy as np
from scipy import optimize

import scaly as sc
from scaly import linalg

N_TRAIN, N_TEST = 80, 200


def kernel(xa: sc.Expr, xb: sc.Expr, length: sc.Expr, scale: sc.Expr) -> sc.Expr:
  d = xa[:, None] - xb[None, :]
  return scale * scale * (-(d * d) / (2.0 * length * length)).exp()


def factor(theta: sc.Expr, x: sc.Expr) -> sc.Expr:
  length, scale, noise = theta[0].exp(), theta[1].exp(), theta[2].exp()
  L, _ = linalg.cholesky(kernel(x, x, length, scale) + sc.const(np.eye(N_TRAIN)) * (noise * noise))
  return L


@sc.function(sc.arg("theta", 3), sc.arg("x", N_TRAIN), sc.arg("y", N_TRAIN), outputs=sc.arg("nll", ()))
def marginal_likelihood(theta: sc.Expr, x: sc.Expr, y: sc.Expr) -> sc.Expr:
  L = factor(theta, x)
  white = linalg.solve_triangular(L, y, lower=True)
  return 0.5 * sc.sumsqr(white) + sc.diag(L).log().sum() + 0.5 * N_TRAIN * np.log(2 * np.pi)


value_and_grad = marginal_likelihood.factory("nll_and_grad", ["theta", "x", "y"], ["nll", sc.factory.Grad("nll", "theta")])
hessian = sc.hessian(marginal_likelihood, "nll", "theta")


@sc.function(sc.arg("theta", 3), sc.arg("x", N_TRAIN), sc.arg("y", N_TRAIN), sc.arg("x_test", N_TEST))
def predict(theta: sc.Expr, x: sc.Expr, y: sc.Expr, x_test: sc.Expr) -> tuple[sc.Expr, sc.Expr]:
  length, scale = theta[0].exp(), theta[1].exp()
  L = factor(theta, x)
  alpha = linalg.solve_triangular(L, linalg.solve_triangular(L, y, lower=True), lower=True, trans=True)
  k_star = kernel(x, x_test, length, scale)
  v = linalg.solve_triangular(L, k_star, lower=True)
  return k_star.T @ alpha, scale * scale - (v * v).sum(axis=0)


def reference(theta: np.ndarray, x: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
  """The NLL and its gradient by the trace formula, in NumPy."""
  ell, sf, sn = np.exp(theta)
  d2 = (x[:, None] - x[None, :]) ** 2
  k_f = sf**2 * np.exp(-d2 / (2 * ell**2))
  k = k_f + sn**2 * np.eye(len(x))
  alpha = np.linalg.solve(k, y)
  value = 0.5 * y @ alpha + np.log(np.diag(np.linalg.cholesky(k))).sum() + 0.5 * len(x) * np.log(2 * np.pi)
  inner = np.linalg.inv(k) - np.outer(alpha, alpha)
  dk = [k_f * d2 / ell**2, 2 * k_f, 2 * sn**2 * np.eye(len(x))]
  return float(value), np.array([0.5 * np.sum(inner * d) for d in dk])


rng = np.random.default_rng(0)
x = np.sort(rng.uniform(-4, 4, N_TRAIN))
truth = lambda s: np.sin(1.5 * s) + 0.3 * np.cos(4 * s)
y = truth(x) + 0.1 * rng.standard_normal(N_TRAIN)

theta0 = np.log([1.0, 1.0, 0.5])
nll, grad = value_and_grad(theta0, x, y)
hess = hessian(theta0, x, y)
ref_nll, ref_grad = reference(theta0, x, y)
eps = 1e-6
hess_fd = np.stack([(reference(theta0 + eps * e, x, y)[1] - reference(theta0 - eps * e, x, y)[1]) / (2 * eps) for e in np.eye(3)])
print(f"NLL vs NumPy {abs(nll - ref_nll):.1e}, gradient vs the trace formula {np.abs(grad - ref_grad).max():.1e}")
print(f"Hessian vs differences of the trace formula {np.abs(hess - hess_fd).max():.1e}")
assert abs(nll - ref_nll) < 1e-10 * abs(ref_nll)
assert np.abs(grad - ref_grad).max() < 1e-9 * np.abs(ref_grad).max()
assert np.abs(hess - hess_fd).max() < 1e-5 * np.abs(hess_fd).max()

fit = optimize.minimize(value_and_grad, theta0, args=(x, y), jac=True, method="L-BFGS-B")
theta = fit.x
for _ in range(3):  # Newton steps with the exact Hessian polish the L-BFGS solution
  theta = theta - np.linalg.solve(hessian(theta, x, y), value_and_grad(theta, x, y)[1])
_, grad_opt = value_and_grad(theta, x, y)
hess_opt = hessian(theta, x, y)
ell, sf, sn = np.exp(theta)
std = np.sqrt(np.diag(np.linalg.inv(hess_opt)))
print(f"L-BFGS in {fit.nfev} evaluations, then 3 Newton steps: l = {ell:.3f}, sf = {sf:.3f}, sn = {sn:.3f} (true noise 0.1)")
print(f"|grad| = {np.abs(value_and_grad(fit.x, x, y)[1]).max():.1e} after L-BFGS, {np.abs(grad_opt).max():.1e} after Newton")
print(f"Laplace posterior std of (log l, log sf, log sn): {np.array2string(std, precision=3)}")
assert np.abs(grad_opt).max() < 1e-9
assert np.linalg.eigvalsh(hess_opt).min() > 0
assert 0.07 < sn < 0.14

x_test = np.linspace(-5, 5, N_TEST)
mean, var = predict(theta, x, y, x_test)
inside = np.abs(x_test) < 4
rmse = np.sqrt(np.mean((mean[inside] - truth(x_test[inside])) ** 2))
coverage = np.mean(np.abs(mean[inside] - truth(x_test[inside])) < 2 * np.sqrt(var[inside]))
print(f"prediction on [-4, 4]: RMSE {rmse:.3f} against the noise-free function, {100 * coverage:.0f}% inside two standard deviations")
assert rmse < 0.08 and coverage > 0.8
