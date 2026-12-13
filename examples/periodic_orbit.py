"""The Van der Pol limit cycle by shooting: Newton's method on a flow map, differentiated through a scan.

The oscillator ``x'' - mu (1 - x^2) x' + x = 0``, as ``x = (x1, x2)``, has one stable periodic orbit.
Single shooting finds it as a root of

    F(a, T) = phi_T((a, 0); mu) - (a, 0) = 0,

the flow over one period ``T`` from a point on the axis ``x2 = 0``, which fixes the phase. The flow is
``K`` classical Runge-Kutta steps in one ``scan``, with the step ``T / K`` an input to every step, so
the Jacobian of ``F`` in ``(a, T)`` is forward mode through the loop. Newton's method, with its steps
capped in length, runs as a ``while_loop`` in the generated code, so the whole shooting solver is one
C function.

At the solution, the Jacobian of the flow in the initial state is the monodromy matrix. Its
eigenvalues, the Floquet multipliers, are 1 (a shift along the orbit) and a stable one. By Liouville's
formula their product, hence the stable multiplier itself, is ``exp(int_0^T mu (1 - x1^2) dt)``, an
integral the same scan accumulates as a third state. Natural-parameter continuation then traces the
period as ``mu`` grows, reporting the stable multiplier from that integral, since once it falls below
machine precision relative to 1 the monodromy matrix can no longer resolve it.
"""

import numpy as np
from scipy import integrate

import scaly as sc
from scaly import linalg

K = 2000  # Runge-Kutta steps per period
TOL, MAX_NEWTON, MAX_STEP = 1e-12, 50, 0.5
PERIOD_MU_1 = 6.6632868593  # the known period for mu = 1


@sc.function(sc.arg("z", 3), sc.arg("mu", ()))
def vector_field(z: sc.Expr, mu: sc.Expr) -> sc.Expr:
  x1, x2 = z[0], z[1]
  return sc.stack([x2, mu * (1 - x1 * x1) * x2 - x1, mu * (1 - x1 * x1)])  # the third state integrates div f


@sc.function(sc.arg("z", 3), sc.arg("h", ()), sc.arg("mu", ()))
def rk4_step(z: sc.Expr, h: sc.Expr, mu: sc.Expr) -> sc.Expr:
  k1 = vector_field(z, mu)
  k2 = vector_field(z + 0.5 * h * k1, mu)
  k3 = vector_field(z + 0.5 * h * k2, mu)
  k4 = vector_field(z + h * k3, mu)
  return z + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


@sc.function(sc.arg("x0", 2), sc.arg("T", ()), sc.arg("mu", ()), outputs=sc.arg("z", 3))
def flow(x0: sc.Expr, T: sc.Expr, mu: sc.Expr) -> sc.Expr:
  """``(phi_T(x0), int_0^T div f dt)``."""
  b = sc.broadcast
  z, _ = sc.scan(rk4_step, sc.concat([x0, sc.const(np.zeros(1))]), (b(T / K), b(mu)), length=K)
  return z


@sc.function(sc.arg("y", 2), sc.arg("mu", ()), outputs=sc.arg("F", 2))
def shooting(y: sc.Expr, mu: sc.Expr) -> sc.Expr:  # y = (a, T)
  x0 = sc.stack([y[0], sc.const(0.0)])
  return flow(x0, y[1], mu)[:2] - x0


shooting_jac = sc.jacobian(shooting, "F", "y")
monodromy_of = sc.jacobian(flow, "z", "x0")


@sc.function(sc.arg("y", 2), sc.arg("mu", ()))
def newton_step(y: sc.Expr, mu: sc.Expr) -> sc.Expr:
  step, _ = linalg.solve(shooting_jac(y, mu), -shooting(y, mu), assume="gen")
  return y + step * sc.minimum(1.0, MAX_STEP / sc.norm_inf(step))  # capped far from the orbit


@sc.function(sc.arg("y", 2), sc.arg("mu", ()), outputs=sc.arg("go", sc.TensorType((), sc.dtypes.bool_)))
def unsolved(y: sc.Expr, mu: sc.Expr) -> sc.Expr:
  return sc.norm_inf(shooting(y, mu)) > TOL


@sc.function(
  sc.arg("guess", 2),
  sc.arg("mu", ()),
  outputs=sc.group(sc.arg("y", 2), sc.arg("monodromy", (2, 2)), sc.arg("liouville", ()), sc.arg("iterations", sc.TensorType((), sc.dtypes.int64))),
)
def limit_cycle(guess: sc.Expr, mu: sc.Expr) -> tuple[sc.Expr, sc.Expr, sc.Expr, sc.Expr]:
  y, iterations = sc.while_loop(unsolved, newton_step, guess, max_iter=MAX_NEWTON, params=(mu,))
  x0 = sc.stack([y[0], sc.const(0.0)])
  return y, monodromy_of(x0, y[1], mu)[:2], flow(x0, y[1], mu)[2].exp(), iterations


def shooting_residual_scipy(a: float, period: float, mu: float) -> float:
  """The shooting residual from SciPy's adaptive integrator, independent of the Runge-Kutta grid."""
  rhs = lambda t, x: [x[1], mu * (1 - x[0] ** 2) * x[1] - x[0]]
  end = integrate.solve_ivp(rhs, (0.0, period), [a, 0.0], method="DOP853", rtol=1e-12, atol=1e-12).y[:, -1]
  return float(np.abs(end - [a, 0.0]).max())


y, monodromy, liouville, iterations = limit_cycle(np.array([2.0, 6.0]), np.array(1.0))
multipliers = np.sort(np.abs(np.linalg.eigvals(monodromy)))
print(f"mu = 1: amplitude {y[0]:.10f}, period {y[1]:.10f} (known {PERIOD_MU_1}) after {iterations} Newton steps")
print(f"Floquet multipliers: 1 {multipliers[1] - 1:+.1e} and {multipliers[0]:.6e}")
print(f"det(monodromy) = {np.linalg.det(monodromy):.9e}, Liouville's exp(int div f) = {liouville:.9e}")
assert abs(y[1] - PERIOD_MU_1) < 1e-9
assert abs(multipliers[1] - 1) < 1e-8
assert abs(np.linalg.det(monodromy) - liouville) < 1e-8 * liouville
assert shooting_residual_scipy(y[0], y[1], 1.0) < 1e-8

print("continuation in mu:")
guess = y
for mu in np.arange(1.25, 4.01, 0.25):
  guess, _, rho, iterations = limit_cycle(guess, np.array(mu))
  residual = shooting_residual_scipy(guess[0], guess[1], mu)
  print(f"  mu = {mu:4.2f}: amplitude {guess[0]:.6f}, period {guess[1]:.6f}, stable multiplier {rho:.3e} ({iterations} Newton steps)")
  assert iterations < MAX_NEWTON and residual < 1e-6  # the Runge-Kutta grid error grows with mu
