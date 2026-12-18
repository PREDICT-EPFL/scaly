"""Race-car tracking model predictive control (MPC): a full-size Formula Student car follows a reference inside a corridor.

A kinematic bicycle model is integrated with fourth-order Runge-Kutta (RK4) and transcribed by
multiple shooting into a nonlinear program (NLP) over ``N + 1`` stages, each holding the state
``[X, Y, phi, v]`` and the control ``[throttle, steering]``. The cost weighs the squares of the
throttle against the steady throttle for the reference speed, the steering, and the longitudinal,
lateral, heading and speed errors against the stage's reference state. The front corners of the body
stay inside the corridor around the reference. The parameter vector ``p`` holds one reference state
per stage and then the seven car parameters. Constants and weights are those of the Formula Student
car in ``minimal_tracking_nmpc``.

The benchmarked kernels are the Lagrangian Hessian and the constraint Jacobian of the NLP, over the
horizon ``N``.
"""

from __future__ import annotations

from typing import Annotated

import numpy as np

import scaly as sc
from benchmarks.nlp import lagrangian_hessian_np, mixed_sign_multipliers, nlp_cases, repeat_stage

SIZES = (5, 10, 25, 50, 100, 200, 400)
NX, NU = 4, 2
NZ = NX + NU
N_PARAMS = 7
# Wheelbase, time step, mass, motor constant, and the constant, linear and quadratic resistance coefficients.
CAR = np.array([1.5706, 0.05, 230.0, 4.950, 297.030, 16.665, 0.6784])
T_MAX, DELTA_MAX, MAX_SPEED = 500.0, 0.5, 5.0
# The body is the wheelbase plus about 0.6 m of overhang at each end, and about 1.5 m across the tyres.
CAR_LENGTH, CAR_WIDTH = 2.8, 1.5
CORRIDOR_HALF_WIDTH = 1.5
# Throttle, steering, longitudinal, lateral, heading and speed weights; the terminal stage has its own state weights.
STAGE_WEIGHTS = (1e-3, 2.0, 10.0, 20.0, 50.0, 20.0)
TERMINAL_WEIGHTS = (1000.0, 1000.0, 500.0, 1000.0)


def n_param(horizon: int) -> int:
  return NX * (horizon + 1) + N_PARAMS


# The formulation in Scaly.


def dynamics(x, u, car):
  wheelbase, _, mass, c_m0, c_r0, c_r1, c_r2 = [car[i] for i in range(N_PARAMS)]
  phi, v = x[2], x[3]
  throttle, delta = u[0], u[1]
  beta = 0.5 * delta
  vx = v * beta.cos()
  lr = 0.5 * wheelbase
  return sc.stack(
    [
      v * (phi + beta).cos(),
      v * (phi + beta).sin(),
      v * beta.sin() / lr,
      (c_m0 * throttle - (c_r0 + c_r1 * vx + c_r2 * vx * vx) * (10 * vx).tanh()) / mass,
    ]
  )


def rk4(x, u, car):
  dt = car[1]
  k1 = dynamics(x, u, car)
  k2 = dynamics(x + dt / 2 * k1, u, car)
  k3 = dynamics(x + dt / 2 * k2, u, car)
  k4 = dynamics(x + dt * k3, u, car)
  return x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


type State = Annotated[sc.VectorXd, NX]
type Stage = Annotated[sc.VectorXd, NZ]
type CarParameters = Annotated[sc.VectorXd, N_PARAMS]


@sc.function("race_car_eq_initial")
def eq_initial(z: Stage, p: State) -> Annotated[State, "eq"]:
  return z[:NX] - p[:NX]


@sc.function("race_car_eq_interstage")
def eq_interstage(z: Stage, znext: Stage, car: CarParameters) -> Annotated[State, "eq"]:
  return rk4(z[:NX], z[NX : NX + NU], car) - znext[:NX]


def equalities(z: sc.Expr, p: sc.Expr, horizon: int) -> sc.Expr:
  initial = eq_initial(z[:NZ], p[:NX])
  mapped = sc.vmap(eq_interstage, horizon)(sc.window(z, 0, NZ), sc.window(z, NZ, NZ), sc.window(p, NX * (horizon + 1), 0)).ravel()
  return sc.concat([initial, mapped])


@sc.function("race_car_corridor_stage")
def corridor_stage(z: Stage, ref: State) -> Annotated[sc.Vector2d, "corridor"]:
  cos_ref, sin_ref = ref[2].cos(), ref[2].sin()
  dx, dy = z[0] - ref[0], z[1] - ref[1]
  e_lat = -sin_ref * dx + cos_ref * dy
  d_phi = z[2] - ref[2]
  reach = e_lat + 0.5 * CAR_LENGTH * d_phi.sin()
  half_width = 0.5 * CAR_WIDTH * d_phi.cos()
  return sc.stack([reach + half_width, reach - half_width])


@sc.function("race_car_cost_stage")
def cost_stage(z: Stage, ref: State, car: CarParameters) -> Annotated[Stage, "residuals"]:
  c_m0, c_r0, c_r1, c_r2 = car[3], car[4], car[5], car[6]
  v_ref = ref[3]
  throttle_ref = (10.0 * v_ref).tanh() * (c_r0 + c_r1 * v_ref + c_r2 * v_ref * v_ref) / c_m0
  cos_ref, sin_ref = ref[2].cos(), ref[2].sin()
  dx, dy = z[0] - ref[0], z[1] - ref[1]
  return sc.stack([z[NX] - throttle_ref, z[NX + 1], cos_ref * dx + sin_ref * dy, -sin_ref * dx + cos_ref * dy, z[2] - ref[2], z[3] - v_ref])


# The dense references, on a NumPy copy of the dynamics: the constraint Jacobian by complex step and
# the Lagrangian Hessian by hyper-dual numbers.


def dynamics_np(x, u, car: np.ndarray):
  wheelbase, _, mass, c_m0, c_r0, c_r1, c_r2 = car
  beta = 0.5 * u[1]
  vx = x[3] * np.cos(beta)
  resistance = (c_r0 + c_r1 * vx + c_r2 * vx * vx) * np.tanh(10.0 * vx)
  return np.array(
    [
      x[3] * np.cos(x[2] + beta),
      x[3] * np.sin(x[2] + beta),
      x[3] * np.sin(beta) / (0.5 * wheelbase),
      (c_m0 * u[0] - resistance) / mass,
    ]
  )


def rk4_np(x, u, car: np.ndarray):
  h = car[1]
  k1 = dynamics_np(x, u, car)
  k2 = dynamics_np(x + 0.5 * h * k1, u, car)
  k3 = dynamics_np(x + 0.5 * h * k2, u, car)
  k4 = dynamics_np(x + h * k3, u, car)
  return x + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def jac_reference(horizon: int, z: np.ndarray, p: np.ndarray) -> np.ndarray:
  """Dense Jacobian of the equality and corridor rows, the RK4 blocks by complex step."""
  car = p[-N_PARAMS:]
  dense = np.zeros((NX * (horizon + 1) + 2 * horizon, z.size), dtype=np.float64)
  dense[:NX, :NX] = np.eye(NX)
  complex_step = 1e-30
  for stage in range(horizon):
    row, col = NX * (stage + 1), NZ * stage
    value = z[col : col + NZ]
    for j in range(NZ):
      perturbed = value.astype(np.complex128)
      perturbed[j] += complex_step * 1j
      dense[row : row + NX, col + j] = np.imag(rk4_np(perturbed[:NX], perturbed[NX:], car)) / complex_step
    dense[row : row + NX, col + NZ : col + NZ + NX] = -np.eye(NX)

  for stage in range(horizon):
    row, col = NX * (horizon + 1) + 2 * stage, NZ * (stage + 1)
    ref = p[NX * (stage + 1) : NX * (stage + 2)]
    sin_ref, cos_ref = np.sin(ref[2]), np.cos(ref[2])
    d_phi = z[col + 2] - ref[2]
    dense[row : row + 2, col] = -sin_ref
    dense[row : row + 2, col + 1] = cos_ref
    dense[row : row + 2, col + 2] = 0.5 * CAR_LENGTH * np.cos(d_phi) + np.array([-0.5, 0.5]) * CAR_WIDTH * np.sin(d_phi)
  return dense


def hess_reference(horizon: int, z: np.ndarray, p: np.ndarray, lam_f: float, lam_g: np.ndarray) -> np.ndarray:
  """Dense Hessian of ``lam_f * f + dot(lam_g, g)``.

  Every nonlinear term touches one stage's ``z`` block only: the stage cost, the RK4 step into the
  next stage, and the corridor rows. The couplings to the next state are linear, so the Hessian is
  block diagonal and each block comes from one exact hyper-dual evaluation per column.
  """
  n = horizon
  car = p[-N_PARAMS:]
  _, _, _, c_m0, c_r0, c_r1, c_r2 = car
  n_eq = NX * (n + 1)
  dense = np.zeros((z.size, z.size), dtype=np.float64)
  for i in range(n + 1):
    ref = p[NX * i : NX * (i + 1)]
    v_ref = float(ref[3])
    throttle_ref = float(np.tanh(10.0 * v_ref) * (c_r0 + c_r1 * v_ref + c_r2 * v_ref * v_ref) / c_m0)
    cos_ref, sin_ref = float(np.cos(ref[2])), float(np.sin(ref[2]))
    weights = list(STAGE_WEIGHTS[:2])
    if 0 < i < n:
      weights += STAGE_WEIGHTS[2:]
    elif i == n:
      weights += TERMINAL_WEIGHTS

    def stage(zi, i=i, ref=ref, throttle_ref=throttle_ref, cos_ref=cos_ref, sin_ref=sin_ref, weights=weights):
      residuals = [zi[NX] - throttle_ref, zi[NX + 1]]
      outputs = []
      if i > 0:
        dx, dy = zi[0] - ref[0], zi[1] - ref[1]
        e_lat = -sin_ref * dx + cos_ref * dy
        d_phi = zi[2] - ref[2]
        residuals += [cos_ref * dx + sin_ref * dy, e_lat, d_phi, zi[3] - ref[3]]
        reach = e_lat + 0.5 * CAR_LENGTH * np.sin(d_phi)
        half_width = 0.5 * CAR_WIDTH * np.cos(d_phi)
        outputs += [reach + half_width, reach - half_width]
      cost = sum(weight * residual * residual for weight, residual in zip(weights, residuals, strict=True))
      step = list(rk4_np(zi[:NX], zi[NX:], car)) if i < n else []
      return [cost, *step, *outputs]

    multipliers = [lam_f]
    if i < n:
      multipliers += list(lam_g[NX * (i + 1) : NX * (i + 2)])
    if i > 0:
      multipliers += list(lam_g[n_eq + 2 * (i - 1) : n_eq + 2 * i])
    block = slice(NZ * i, NZ * (i + 1))
    dense[block, block] = lagrangian_hessian_np(stage, z[block], np.array(multipliers))
  return dense


# The formulation in CasADi.


def casadi_dynamics(x, u, car):
  import casadi as ca

  wheelbase, _, mass, c_m0, c_r0, c_r1, c_r2 = [car[i] for i in range(N_PARAMS)]
  phi, v = x[2], x[3]
  throttle, delta = u[0], u[1]
  beta = 0.5 * delta
  vx = v * ca.cos(beta)
  return ca.vertcat(
    v * ca.cos(phi + beta),
    v * ca.sin(phi + beta),
    v * ca.sin(beta) / (0.5 * wheelbase),
    (c_m0 * throttle - (c_r0 + c_r1 * vx + c_r2 * vx * vx) * ca.tanh(10 * vx)) / mass,
  )


def casadi_rk4(x, u, car):
  dt = car[1]
  k1 = casadi_dynamics(x, u, car)
  k2 = casadi_dynamics(x + dt / 2 * k1, u, car)
  k3 = casadi_dynamics(x + dt / 2 * k2, u, car)
  k4 = casadi_dynamics(x + dt * k3, u, car)
  return x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def casadi_repeated_equalities(z, p, horizon: int, encoding):
  """The equality rows with the RK4 rows as calls of one stage Function, which is the dynamics row of
  the one-stage problem and so takes two stages and their references."""
  import casadi as ca

  n = horizon
  zs, ps = encoding.sym.sym("z", 2 * NZ), encoding.sym.sym("p", n_param(1))
  stage = ca.Function("race_car_stage", [zs, ps], [casadi_rk4(zs[:NX], zs[NX:NZ], ps[2 * NX :]) - zs[NZ : NZ + NX]])
  stages = ca.reshape(z, NZ, n + 1)
  refs = ca.reshape(p[: NX * (n + 1)], NX, n + 1)
  stage_z = ca.vertcat(stages[:, :n], stages[:, 1:])
  stage_p = ca.vertcat(refs[:, :n], refs[:, 1:], ca.repmat(p[NX * (n + 1) :], 1, n))
  rows = repeat_stage(stage, n, (stage_z, stage_p), mapped=encoding.mapped)
  return ca.vertcat(z[:NX] - p[:NX], ca.reshape(rows, NX * n, 1))


def scaly_nlp(horizon: int) -> sc.Solver:
  n = horizon
  weights = np.tile(STAGE_WEIGHTS, (n + 1, 1))
  weights[-1, 2:] = TERMINAL_WEIGHTS
  weights[0, 2:] = 0.0
  n_variables = NZ * (n + 1)
  lb, ub = np.full(n_variables, -np.inf), np.full(n_variables, np.inf)
  for i in range(n + 1):
    lb[i * NZ + 3], ub[i * NZ + 3] = 0.0, MAX_SPEED
    lb[i * NZ + NX : (i + 1) * NZ] = [-T_MAX, -DELTA_MAX]
    ub[i * NZ + NX : (i + 1) * NZ] = [T_MAX, DELTA_MAX]
  problem_name = f"race_car_closed_loop_N{n}"

  @sc.problem(problem_name)
  def problem(z: Annotated[sc.VectorXd, n_variables], p: Annotated[sc.VectorXd, n_param(n)]) -> sc.ProblemSpec[sc.VectorXd]:
    residuals = sc.vmap(cost_stage, n + 1)(z, sc.window(p, 0, NX), sc.window(p, NX * (n + 1), 0)).ravel()
    corridor = sc.vmap(corridor_stage, n)(sc.window(z, NZ, NZ), sc.window(p, NX, NX)).ravel()
    return sc.ProblemSpec(
      minimize=sc.dot(sc.const(weights.reshape(-1)), residuals**2),
      eq=(equalities(z, p, n),),
      ineq=(
        sc.bounded(
          corridor,
          lo=sc.const(np.full(2 * n, -CORRIDOR_HALF_WIDTH)),
          hi=sc.const(np.full(2 * n, CORRIDOR_HALF_WIDTH)),
          name="corridor",
        ),
      ),
      lb=sc.const(lb),
      ub=sc.const(ub),
    )

  return sc.solver(problem, "ipopt", name=f"{problem_name}_ipopt")


def casadi_nlp(horizon: int, encoding) -> tuple:
  """The NLP in CasADi in the given ``benchmarks.nlp.Encoding``: decision vector, parameters, cost and constraints."""
  import casadi as ca

  n = horizon
  sym = ca.MX if encoding.calls else encoding.sym
  z = sym.sym("z", NZ * (n + 1))
  p = sym.sym("p", n_param(n))
  car = p[NX * (n + 1) :]
  c_m0, c_r0, c_r1, c_r2 = car[3], car[4], car[5], car[6]
  half_length, half_width = 0.5 * CAR_LENGTH, 0.5 * CAR_WIDTH

  weights: list[float] = []
  residuals = []
  corridor = []
  for i in range(n + 1):
    zi, ref = z[i * NZ : (i + 1) * NZ], p[i * NX : (i + 1) * NX]
    v_ref = ref[3]
    throttle_ref = ca.tanh(10.0 * v_ref) * (c_r0 + c_r1 * v_ref + c_r2 * v_ref * v_ref) / c_m0
    weights.extend(STAGE_WEIGHTS[:2])
    residuals.extend([zi[NX] - throttle_ref, zi[NX + 1]])
    if i == 0:
      continue
    cos_ref, sin_ref = ca.cos(ref[2]), ca.sin(ref[2])
    dx, dy = zi[0] - ref[0], zi[1] - ref[1]
    e_lon = cos_ref * dx + sin_ref * dy
    e_lat = -sin_ref * dx + cos_ref * dy
    d_phi, d_v = zi[2] - ref[2], zi[3] - v_ref
    weights.extend(TERMINAL_WEIGHTS if i == n else STAGE_WEIGHTS[2:])
    residuals.extend([e_lon, e_lat, d_phi, d_v])
    reach = e_lat + half_length * ca.sin(d_phi)
    corridor.extend([reach + half_width * ca.cos(d_phi), reach - half_width * ca.cos(d_phi)])
  stacked = ca.vertcat(*residuals)
  cost = ca.dot(ca.DM(np.array(weights)), stacked * stacked)

  if encoding.calls:
    eq = casadi_repeated_equalities(z, p, n, encoding)
  else:
    rows = [z[:NX] - p[:NX]]
    for i in range(n):
      zi = z[i * NZ : (i + 1) * NZ]
      rows.append(casadi_rk4(zi[:NX], zi[NX : NX + NU], car) - z[(i + 1) * NZ : (i + 1) * NZ + NX])
    eq = ca.vertcat(*rows)
  return z, p, cost, ca.vertcat(eq, ca.vertcat(*corridor))


def values(horizon: int, kernel: str) -> tuple[dict[str, np.ndarray], np.ndarray]:
  """The kernel's inputs at a random point, with mixed-sign multipliers, and its dense reference."""
  rng = np.random.default_rng(7)
  z = rng.normal(scale=0.4, size=NZ * (horizon + 1))
  p = np.concatenate([rng.normal(scale=0.4, size=NX * (horizon + 1)), CAR])
  if kernel == "jac":
    return {"z": z, "p": p}, jac_reference(horizon, z, p)
  lam_g = mixed_sign_multipliers(NX * (horizon + 1) + 2 * horizon)
  return {"z": z, "lam_f": np.array(1.0), "lam_g": lam_g, "p": p}, hess_reference(horizon, z, p, 1.0, lam_g)


CASES = nlp_cases(
  "race_cars",
  SIZES,
  scaly=scaly_nlp,
  casadi=casadi_nlp,
  values=values,
  casadi_names={"hess": "race_car_lag_hess_N", "jac": "race_car_constraints_jac_N"},
)
