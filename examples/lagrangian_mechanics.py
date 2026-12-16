"""Equations of motion by differentiation: an n-link pendulum from its Lagrangian alone.

For a planar chain of ``n`` point masses on massless rods, with angles ``q`` from the vertical, the
only modelling is the positions of the masses as functions of ``q`` and the Lagrangian

    L(q, qd) = T - V,   T = 1/2 sum_k m_k |dr_k/dt|^2,   V = g sum_k m_k y_k,   dr_k/dt = (dr_k/dq) qd,

with ``r_k = (x_k, y_k)`` the position of mass ``k``.

Everything else is derivatives. The Euler-Lagrange equations

    M(q) qdd + (d^2 L / dqd dq) qd - dL/dq = tau,   M(q) = d^2 L / dqd^2,

take the mass matrix as the Jacobian of the momenta ``p = dL/dqd`` in ``qd``, the velocity-product
term as their Jacobian in ``q`` and the generalized forces as a gradient, and the forward dynamics
``qdd = M^{-1}(tau + dL/dq - (dp/dq) qd)`` is a Cholesky solve. The resulting ``forward_dynamics`` is
what one would embed in a simulator or a model predictive controller.

Classical Runge-Kutta steps run in one ``scan`` that also records the energy, whose drift checks the
derivation. The double pendulum is compared with its textbook equations. The triple pendulum is
chaotic: the Jacobian of the final state in the initial one, through the whole scan, gives the
finite-time Lyapunov exponent ``log(sigma_max) / t``, and two nearby simulations agree with it.
"""

from typing import Annotated

import numpy as np

import scaly as sc
from scaly import linalg

G = 9.81
DT, STEPS = 1e-3, 5000


def chain(masses: np.ndarray, lengths: np.ndarray) -> tuple[sc.Function, sc.Function]:
  """The forward dynamics and a simulator for one chain."""
  n = len(masses)
  lower = sc.const(np.tril(np.ones((n, n))) * lengths)  # p_k sums the rods up to k

  def lagrangian(q: sc.Expr, qd: sc.Expr) -> tuple[sc.Expr, sc.Expr]:
    x, y = lower @ q.sin(), -(lower @ q.cos())
    vx, vy = sc.jacobian(x, q) @ qd, sc.jacobian(y, q) @ qd
    kinetic = 0.5 * (sc.const(masses) * (vx * vx + vy * vy)).sum()
    potential = G * (sc.const(masses) * y).sum()
    return kinetic - potential, kinetic + potential

  @sc.function(f"forward_dynamics_{n}")
  def forward_dynamics(
    q: Annotated[sc.VectorXd, n], qd: Annotated[sc.VectorXd, n], tau: Annotated[sc.VectorXd, n]
  ) -> Annotated[sc.VectorXd, n, "qdd"]:
    lag, _ = lagrangian(q, qd)
    p = sc.gradient(lag, qd)  # the generalized momenta
    rhs = tau + sc.gradient(lag, q) - sc.jacobian(p, q) @ qd
    qdd, _ = linalg.solve(sc.jacobian(p, qd), rhs, assume="pos")
    return qdd

  @sc.function(f"energy_{n}")
  def energy(q: Annotated[sc.VectorXd, n], qd: Annotated[sc.VectorXd, n]) -> Annotated[sc.Scalar64, "energy"]:
    return lagrangian(q, qd)[1]

  @sc.function(f"rk4_step_{n}")
  def rk4_step(x: Annotated[sc.VectorXd, 2 * n]) -> sc.Tup[Annotated[sc.VectorXd, 2 * n, "x_next"], Annotated[sc.Scalar64, "energy"]]:
    f = lambda s: sc.concat([s[n:], forward_dynamics(s[:n], s[n:], sc.const(np.zeros(n)))])
    k1 = f(x)
    k2 = f(x + 0.5 * DT * k1)
    k3 = f(x + 0.5 * DT * k2)
    k4 = f(x + DT * k3)
    return sc.tup(x + DT / 6 * (k1 + 2 * k2 + 2 * k3 + k4), energy(x[:n], x[n:]))

  @sc.function(f"simulate_{n}")
  def simulate(
    x0: Annotated[sc.VectorXd, 2 * n],
  ) -> sc.Tup[
    Annotated[sc.VectorXd, 2 * n, "x_final"], Annotated[sc.VectorXd, STEPS, "energies"], Annotated[sc.MatrixXd, (2 * n, 2 * n), "sensitivity"]
  ]:
    x_final, (energies,) = sc.scan(rk4_step, x0, length=STEPS)
    return sc.tup(x_final, energies, sc.jacobian(x_final, x0))

  return forward_dynamics, simulate


def double_pendulum_textbook(q: np.ndarray, qd: np.ndarray, m: np.ndarray, lengths: np.ndarray) -> np.ndarray:
  """The classical closed-form double-pendulum accelerations."""
  (t1, t2), (w1, w2), (m1, m2), (l1, l2) = q, qd, m, lengths
  delta = t1 - t2
  den = 2 * m1 + m2 - m2 * np.cos(2 * delta)
  a1 = -G * (2 * m1 + m2) * np.sin(t1) - m2 * G * np.sin(t1 - 2 * t2) - 2 * np.sin(delta) * m2 * (w2**2 * l2 + w1**2 * l1 * np.cos(delta))
  a2 = 2 * np.sin(delta) * (w1**2 * l1 * (m1 + m2) + G * (m1 + m2) * np.cos(t1) + w2**2 * l2 * m2 * np.cos(delta))
  return np.array([a1 / (l1 * den), a2 / (l2 * den)])


rng = np.random.default_rng(0)
m2, l2 = np.array([1.0, 0.5]), np.array([1.0, 0.7])
double_dynamics, _ = chain(m2, l2)
error = 0.0
for _ in range(10):
  q, qd = rng.uniform(-2, 2, 2), rng.uniform(-1, 1, 2)
  error = max(error, np.abs(double_dynamics(q, qd, np.zeros(2)) - double_pendulum_textbook(q, qd, m2, l2)).max())
print(f"double pendulum: accelerations from the Lagrangian match the textbook equations to {error:.1e}")
assert error < 1e-12

_, triple = chain(np.ones(3), np.ones(3))
x0 = np.array([2.0, 2.2, 2.4, 0.0, 0.0, 0.0])
x_final, energies, sensitivity = triple(x0)
drift = np.abs(energies - energies[0]).max() / abs(energies[0])
t_final = STEPS * DT
_, singular_values, rows = np.linalg.svd(sensitivity)
ftle = np.log(singular_values[0]) / t_final
eps = 1e-8
ftle_twin = np.log(np.linalg.norm(triple(x0 + eps * rows[0])[0] - x_final) / eps) / t_final
print(f"triple pendulum, {STEPS} Runge-Kutta steps in one scan: relative energy drift {drift:.1e}")
print(f"finite-time Lyapunov exponent over {t_final:.0f} s: {ftle:.3f} /s from the Jacobian through the scan, {ftle_twin:.3f} /s from two runs")
assert drift < 1e-6
assert ftle > 0.5 and abs(ftle - ftle_twin) < 0.01
