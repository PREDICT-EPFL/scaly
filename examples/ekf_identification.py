"""System identification by maximum likelihood: differentiating an extended Kalman filter end to end.

A forced Duffing oscillator, with a stiffening spring, a damper and a known forcing ``u``,

    x1' = x2,   x2' = -k x1 - k3 x1^3 - c x2 + u(t) + w,

is sampled every ``dt`` with its position measured in noise. The unknowns are
``theta = (log c, log k3, log q, log r)``: the damping, the spring nonlinearity and the process and
measurement noise intensities. The extended Kalman filter (EKF) gives the one-step-ahead innovations
``e_k`` and their variances ``S_k``, hence the negative log-likelihood

    NLL(theta) = 1/2 sum_k (log S_k + e_k^2 / S_k + log 2 pi),

and maximum likelihood fits ``theta`` to the record.

The whole filter is one ``scan``: its carry is the estimate and the covariance, the measurements and
the forcing are read one per step, and ``theta`` is passed to every step. Inside a step, the
transition Jacobian of a Runge-Kutta discretization is a derivative request, and the covariance update
is the Joseph form. The gradient of the NLL runs reverse mode back through all the steps, including the
derivative of the Jacobians the filter used, which needs second derivatives of the dynamics and is the
awkward part to write by hand. L-BFGS uses it.
"""

import numpy as np
from scipy import optimize

import scaly as sc

T, DT, K_LIN = 600, 0.05, 1.0
THETA_TRUE = np.log([0.3, 0.8, 0.02, 0.01])  # c, k3, q, r
NOISE_SHAPE = np.array([[DT**3 / 3, DT**2 / 2], [DT**2 / 2, DT]])  # white acceleration noise integrated over a step


@sc.function(sc.arg("x", 2), sc.arg("u", ()), sc.arg("c", ()), sc.arg("k3", ()), outputs=sc.arg("xnext", 2))
def rk4(x: sc.Expr, u: sc.Expr, c: sc.Expr, k3: sc.Expr) -> sc.Expr:
  f = lambda s: sc.stack([s[1], -K_LIN * s[0] - k3 * s[0] ** 3 - c * s[1] + u])
  k1 = f(x)
  k2 = f(x + 0.5 * DT * k1)
  k3_ = f(x + 0.5 * DT * k2)
  k4 = f(x + DT * k3_)
  return x + DT / 6 * (k1 + 2 * k2 + 2 * k3_ + k4)


transition_jac = sc.jacobian(rk4, "xnext", "x")


@sc.function(sc.arg("x", 2), sc.arg("P", (2, 2)), sc.arg("y", ()), sc.arg("u", ()), sc.arg("theta", 4))
def ekf_step(x: sc.Expr, P: sc.Expr, y: sc.Expr, u: sc.Expr, theta: sc.Expr) -> tuple[sc.Expr, sc.Expr, sc.Expr, sc.Expr]:
  c, k3, q, r = theta[0].exp(), theta[1].exp(), theta[2].exp(), theta[3].exp()
  x_pred = rk4(x, u, c, k3)
  F = transition_jac(x, u, c, k3)
  P_pred = F @ P @ F.T + sc.const(NOISE_SHAPE) * q
  e = y - x_pred[0]  # the position is measured: H = [1, 0]
  s = P_pred[0, 0] + r
  gain = P_pred[:, 0] / s
  I_KH = sc.const(np.eye(2)) - gain[:, None] * sc.const([[1.0, 0.0]])
  P_next = I_KH @ P_pred @ I_KH.T + r * gain[:, None] * gain[None, :]
  return x_pred + gain * e, P_next, 0.5 * (s.log() + e * e / s + np.log(2 * np.pi)), e


@sc.function(sc.arg("theta", 4), sc.arg("y", T), sc.arg("u", T), outputs=sc.group(sc.arg("nll", ()), sc.arg("innovations", T)))
def likelihood(theta: sc.Expr, y: sc.Expr, u: sc.Expr) -> tuple[sc.Expr, sc.Expr]:
  _, (nlls, innovations) = sc.scan(ekf_step, (sc.const(np.zeros(2)), sc.const(np.eye(2))), (y, u, sc.broadcast(theta)), length=T)
  return nlls.sum(), innovations


value_and_grad = likelihood.factory("nll_and_grad", ["theta", "y", "u"], ["nll", sc.factory.Grad("nll", "theta")])


def simulate(theta: np.ndarray, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
  """A record from the true system, with the process noise integrated over each step."""
  c, k3, q, r = np.exp(theta)
  rng = np.random.default_rng(seed)
  u = 1.2 * np.cos(0.9 * DT * np.arange(T))
  f = lambda x, uk: np.array([x[1], -K_LIN * x[0] - k3 * x[0] ** 3 - c * x[1] + uk])
  x, y = np.array([1.0, 0.0]), np.zeros(T)
  for k in range(T):
    k1 = f(x, u[k])
    k2 = f(x + 0.5 * DT * k1, u[k])
    k3_ = f(x + 0.5 * DT * k2, u[k])
    k4 = f(x + DT * k3_, u[k])
    x = x + DT / 6 * (k1 + 2 * k2 + 2 * k3_ + k4) + rng.multivariate_normal(np.zeros(2), q * NOISE_SHAPE)
    y[k] = x[0] + np.sqrt(r) * rng.standard_normal()
  return y, u


def nll_numpy(theta: np.ndarray, y: np.ndarray, u: np.ndarray) -> float:
  """The same filter in NumPy, with the transition Jacobian by complex-step differentiation."""
  c, k3, q, r = np.exp(theta)
  f = lambda x, uk: np.array([x[1], -K_LIN * x[0] - k3 * x[0] ** 3 - c * x[1] + uk])

  def step(x: np.ndarray, uk: float) -> np.ndarray:
    k1 = f(x, uk)
    k2 = f(x + 0.5 * DT * k1, uk)
    k3_ = f(x + 0.5 * DT * k2, uk)
    return x + DT / 6 * (k1 + 2 * k2 + 2 * k3_ + f(x + DT * k3_, uk))

  x, P, total = np.zeros(2), np.eye(2), 0.0
  for yk, uk in zip(y, u, strict=True):
    F = np.stack([step(x + 1e-30j * e, uk).imag / 1e-30 for e in np.eye(2)], axis=1)
    x, P = step(x, uk), F @ P @ F.T + q * NOISE_SHAPE
    s = P[0, 0] + r
    gain = P[:, 0] / s
    total += 0.5 * (np.log(s) + (yk - x[0]) ** 2 / s + np.log(2 * np.pi))
    x, P = x + gain * (yk - x[0]), (np.eye(2) - np.outer(gain, [1.0, 0.0])) @ P
  return total


y, u = simulate(THETA_TRUE)
theta0 = np.log([1.0, 0.1, 0.1, 0.1])
nll0, grad = value_and_grad(theta0, y, u)
eps = 1e-5
grad_fd = np.array([(nll_numpy(theta0 + eps * e, y, u) - nll_numpy(theta0 - eps * e, y, u)) / (2 * eps) for e in np.eye(4)])
print(f"NLL vs NumPy {abs(nll0 - nll_numpy(theta0, y, u)):.1e}")
print(
  f"gradient of the NLL through {T} EKF steps vs central differences of NumPy: relative error {np.abs(grad - grad_fd).max() / np.abs(grad_fd).max():.1e}"
)
assert abs(nll0 - nll_numpy(theta0, y, u)) < 1e-11 * abs(nll0)
assert np.abs(grad - grad_fd).max() < 1e-8 * np.abs(grad_fd).max()

fit = optimize.minimize(value_and_grad, theta0, args=(y, u), jac=True, method="L-BFGS-B")
nll_true = likelihood(THETA_TRUE, y, u)[0]
print(f"L-BFGS: NLL {nll0:.1f} -> {fit.fun:.1f} in {fit.nfev} evaluations (at the true parameters {nll_true:.1f})")
for name, fitted, true in zip(("c", "k3", "q", "r"), np.exp(fit.x), np.exp(THETA_TRUE), strict=True):
  print(f"  {name:>2} = {fitted:.4f}  (true {true:.4f})")
rms = [np.sqrt(np.mean(likelihood(t, y, u)[1] ** 2)) for t in (theta0, fit.x)]
print(f"innovation RMS {rms[0]:.3f} with the initial guess, {rms[1]:.3f} fitted")
assert fit.fun <= nll_true
assert np.all(np.abs(np.exp(fit.x[:2]) / np.exp(THETA_TRUE[:2]) - 1) < 0.25)  # damping and stiffening within 25%
assert rms[1] < 0.6 * rms[0]
