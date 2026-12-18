"""Hanging-chain MPC problem with RK4 dynamics and a direct multiple-shooting transcription.

The benchmarked kernels are the Lagrangian Hessian and the constraint Jacobian of the transcribed
NLP, over the number of masses ``M``.
"""

from __future__ import annotations

from typing import Annotated

import numpy as np

import scaly as sc
from benchmarks.nlp import lagrangian_hessian_np, mixed_sign_multipliers, nlp_cases

SIZES = (3, 5, 9, 17, 33, 65)
NU = 3
N_PARAMS = 5
HORIZON = 40  # laopt instance: N=40 shooting intervals, tf=8.0 -> dt=0.2
# mass, spring constant, spring rest length, gravity, time step
PHYSICS = np.array([0.033, 1.0, 0.033, -9.81, 0.2])

# Cost weights: the end-mass position tracks `END_REF`, the intermediate velocities and the control
# are driven to zero. Stage and terminal weights differ, as usual, but they track the same reference.
Q_END, Q_VEL, R_U, Q_END_TERMINAL = 2.5, 25.0, 0.1, 10.0
# Where the actuated end mass is asked to go. This is the one deliberate deviation from the laopt
# instance: laopt writes each end-mass term expanded as `-q*x + 0.5*w*||p||^2`, which is minimal at
# `x = q/w`, but uses the same `q = -7.5` per stage and at the end against `w = 2.5` and `w = 10`
# (`chain_mass_ocp.hpp:38-52`) — so its stage cost pulls towards `x = 3.0` while its terminal cost
# pulls towards `x = 0.75`. Reference implementations track one position throughout (acados'
# `chain_mass` sets `W_e = Q` against the same steady-state `yref`; the ACADO hanging-chain
# benchmark uses one actuator target in every stage), so the split is an oversight there rather
# than an instance to reproduce. We keep the terminal one: `0.75` is within 5% of the `L*(M+1)*6 =
# 0.79` that acados asks this size of chain to stretch to, whereas `3.0` is over 4x further out.
END_REF = (0.75, 0.0, 0.0)


def n_state(n_masses: int) -> int:
  if n_masses < 3:
    raise ValueError(f"n_masses must be at least 3, got {n_masses}")
  return 3 * (2 * (n_masses - 2) + 1)


def n_dec(n_masses: int) -> int:
  return HORIZON * (n_state(n_masses) + NU) + n_state(n_masses)


def n_param(n_masses: int) -> int:
  return n_state(n_masses) + N_PARAMS


# The formulation in Scaly.

type Control = Annotated[sc.VectorXd, NU]
type Acceleration = Annotated[sc.Vector3d, "accel"]
type Coefficient = Annotated[sc.DenseTensor, sc.TensorType((1,), diff=False)]
type Physics = Annotated[sc.DenseTensor, sc.TensorType((N_PARAMS,), diff=False)]


@sc.function("chain_link_accel")
def link_accel(dist: sc.Vector3d, mass: sc.Vector1d, spring_d: sc.Vector1d, rest_len: sc.Vector1d) -> Acceleration:
  return (spring_d[0] / mass[0]) * (1.0 - rest_len[0] / sc.norm_2(dist)) * dist


@sc.function("chain_mass_accel")
def mass_accel(
  left: sc.Vector3d, pos: sc.Vector3d, right: sc.Vector3d, mass: sc.Vector1d, spring_d: sc.Vector1d, rest_len: sc.Vector1d, gravity: sc.Vector1d
) -> Acceleration:
  left_accel = link_accel(pos - left, mass, spring_d, rest_len)
  right_accel = link_accel(right - pos, mass, spring_d, rest_len)
  return right_accel - left_accel + sc.stack([0.0, 0.0, gravity[0]])


def ode_function(n_masses: int) -> sc.Function:
  """Build the continuous-time chain dynamics for the free masses and actuated end mass."""
  type State = Annotated[sc.VectorXd, n_state(n_masses)]

  @sc.function(f"chain_ode_M{n_masses}")
  def ode(x: State, u: Control, mass: Coefficient, spring_d: Coefficient, rest_len: Coefficient, gravity: Coefficient) -> Annotated[State, "xdot"]:
    positions = sc.concat([sc.const(np.zeros(3)), x[: 3 * (n_masses - 1)]])
    velocities = x[3 * (n_masses - 1) :]
    accel = sc.vmap(mass_accel, n_masses - 2)(
      sc.window(positions, 0, 3),
      sc.window(positions, 3, 3),
      sc.window(positions, 6, 3),
      sc.broadcast(mass),
      sc.broadcast(spring_d),
      sc.broadcast(rest_len),
      sc.broadcast(gravity),
    ).ravel()
    return sc.concat([velocities, u, accel])

  return ode


def step_function(n_masses: int) -> sc.Function:
  """Build one fourth-order Runge-Kutta step with a runtime time step."""
  ode = ode_function(n_masses)
  type State = Annotated[sc.VectorXd, n_state(n_masses)]

  @sc.function(f"chain_step_M{n_masses}")
  def step(
    x: State, u: Control, mass: Coefficient, spring_d: Coefficient, rest_len: Coefficient, gravity: Coefficient, dt: Coefficient
  ) -> Annotated[State, "next"]:

    def rhs(state: sc.Expr) -> sc.Expr:
      return ode(state, u, mass, spring_d, rest_len, gravity)

    h = dt[0]
    k1 = rhs(x)
    k2 = rhs(x + 0.5 * h * k1)
    k3 = rhs(x + 0.5 * h * k2)
    k4 = rhs(x + h * k3)
    return x + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

  return step


def eq_stage_function(n_masses: int) -> sc.Function:
  nx, nz = n_state(n_masses), n_state(n_masses) + NU

  type State = Annotated[sc.VectorXd, nx]

  @sc.function(f"chain_eq_stage_M{n_masses}")
  def equality(z: Annotated[sc.VectorXd, nz], xnext: State, params: Physics) -> Annotated[State, "eq"]:
    predicted = step_function(n_masses)(z[:nx], z[nx:], *[params[i : i + 1] for i in range(N_PARAMS)])
    return (predicted - xnext).scalar()

  return equality


def equalities(z: sc.Expr, p: sc.Expr, n_masses: int) -> sc.Expr:
  nx, nz = n_state(n_masses), n_state(n_masses) + NU
  mapped = sc.vmap(eq_stage_function(n_masses), HORIZON)(sc.window(z, 0, nz), sc.window(z, nz, nz), sc.window(p, nx, 0)).ravel()
  return sc.concat([z[:nx] - p[:nx], mapped])


def objective(z: sc.Expr, n_masses: int) -> sc.Expr:
  # laopt transcribes on normalized time: each stage cost enters as h*(0.5*|x-xref|^2_P + 0.5*u'Pu) with h=1/N, the Mayer term unscaled.
  nx, nz = n_state(n_masses), n_state(n_masses) + NU
  end = 3 * (n_masses - 2)
  vel = 3 * (n_masses - 1)
  h = 1.0 / HORIZON
  ref = sc.const(np.array(END_REF))
  cost = sc.const(0.0)
  for i in range(HORIZON):
    zi = z[i * nz : (i + 1) * nz]
    cost = cost + h * 0.5 * (Q_END * sc.sumsqr(zi[end : end + 3] - ref) + Q_VEL * sc.sumsqr(zi[vel:nx]) + R_U * sc.sumsqr(zi[nx:]))
  terminal = z[HORIZON * nz : HORIZON * nz + nx]
  return cost + 0.5 * Q_END_TERMINAL * sc.sumsqr(terminal[end : end + 3] - ref)


# The dense references: the constraint Jacobian from the stage function's own Jacobian, scattered
# into place, and the Lagrangian Hessian by hyper-dual numbers on a NumPy copy of the dynamics.


def jac_reference(n_masses: int, z: np.ndarray, p: np.ndarray) -> np.ndarray:
  nx, nz = n_state(n_masses), n_state(n_masses) + NU
  stage = eq_stage_function(n_masses).factory(
    f"chain_stage_dense_ref_M{n_masses}", ["z", "xnext", "params"], [sc.factory.Jac("eq", "z"), sc.factory.Jac("eq", "xnext")]
  )
  dense = np.zeros((nx * (HORIZON + 1), z.size), dtype=np.float64)
  dense[:nx, :nx] = np.eye(nx)
  for i in range(HORIZON):
    row, col = nx * (i + 1), nz * i
    jac_z, jac_xnext = stage(*(z[col : col + nz], z[col + nz : col + nz + nx], p[nx:]))
    dense[row : row + nx, col : col + nz] = jac_z
    dense[row : row + nx, col + nz : col + nz + nx] = jac_xnext
  return dense


def rhs_np(n_masses: int, x, u, params: np.ndarray):
  mass, spring_d, rest_len, gravity = (float(value) for value in params[:4])
  positions = [x[3 * i : 3 * (i + 1)] for i in range(n_masses - 1)]
  velocities = [x[3 * (n_masses - 1 + i) : 3 * (n_masses + i)] for i in range(n_masses - 2)]

  def link(dist):
    return (spring_d / mass) * (1.0 - rest_len / np.sqrt((dist * dist).sum())) * dist

  accel = []
  for i in range(n_masses - 2):
    left = np.zeros(3) if i == 0 else positions[i - 1]
    accel.append(link(positions[i + 1] - positions[i]) - link(positions[i] - left) + np.array([0.0, 0.0, gravity]))
  return np.concatenate([*velocities, u, *accel])


def step_np(n_masses: int, x, u, params: np.ndarray):
  dt = float(params[-1])
  k1 = rhs_np(n_masses, x, u, params)
  k2 = rhs_np(n_masses, x + 0.5 * dt * k1, u, params)
  k3 = rhs_np(n_masses, x + 0.5 * dt * k2, u, params)
  k4 = rhs_np(n_masses, x + dt * k3, u, params)
  return x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def hess_reference(n_masses: int, z: np.ndarray, p: np.ndarray, lam_f: float, lam_g: np.ndarray) -> np.ndarray:
  """Dense NumPy Hessian of ``lam_f * f + dot(lam_g, eq)`` for ``scaly_nlp``.

  The stage cost and the RK4 step depend on one stage's ``z`` block only and the coupling to the
  next state is linear, so the Hessian is block diagonal; each block is one exact hyper-dual
  evaluation per column.
  """
  nx, nz = n_state(n_masses), n_state(n_masses) + NU
  end, vel, h = 3 * (n_masses - 2), 3 * (n_masses - 1), 1.0 / HORIZON
  ref = np.asarray(END_REF)
  params = p[nx:]
  dense = np.zeros((z.size, z.size), dtype=np.float64)

  def sumsqr(values):
    return (values * values).sum()

  def stage(zi):
    cost = h * 0.5 * (Q_END * sumsqr(zi[end : end + 3] - ref) + Q_VEL * sumsqr(zi[vel:nx]) + R_U * sumsqr(zi[nx:]))
    return [cost, *step_np(n_masses, zi[:nx], zi[nx:], params)]

  def terminal(xn):
    return [0.5 * Q_END_TERMINAL * sumsqr(xn[end : end + 3] - ref)]

  for i in range(HORIZON):
    block = slice(nz * i, nz * (i + 1))
    dense[block, block] = lagrangian_hessian_np(stage, z[block], np.concatenate([[lam_f], lam_g[nx * (i + 1) : nx * (i + 2)]]))
  block = slice(nz * HORIZON, nz * HORIZON + nx)
  dense[block, block] = lagrangian_hessian_np(terminal, z[block], np.array([lam_f]))
  return dense


# The formulation in CasADi.


def casadi_rhs(n_masses: int, x, u, params):
  import casadi as ca

  mass, spring_d, rest_len, gravity, _ = [params[i] for i in range(N_PARAMS)]
  positions = [x[3 * i : 3 * (i + 1)] for i in range(n_masses - 1)]
  velocities = [x[3 * (n_masses - 1 + i) : 3 * (n_masses + i)] for i in range(n_masses - 2)]

  def link(dist):
    return (spring_d / mass) * (1.0 - rest_len / ca.norm_2(dist)) * dist

  accel = []
  for i in range(n_masses - 2):
    left = ca.DM.zeros(3) if i == 0 else positions[i - 1]
    accel.append(link(positions[i + 1] - positions[i]) - link(positions[i] - left) + ca.vertcat(0.0, 0.0, gravity))
  return ca.vertcat(*velocities, u, *accel)


def casadi_step(n_masses: int, x, u, params):
  dt = params[-1]
  k1 = casadi_rhs(n_masses, x, u, params)
  k2 = casadi_rhs(n_masses, x + 0.5 * dt * k1, u, params)
  k3 = casadi_rhs(n_masses, x + 0.5 * dt * k2, u, params)
  k4 = casadi_rhs(n_masses, x + dt * k3, u, params)
  return x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


def casadi_dynamics(n_masses: int, sym_t):
  import casadi as ca

  x = sym_t.sym("x", n_state(n_masses))
  u = sym_t.sym("u", NU)
  params = sym_t.sym("params", N_PARAMS)
  dt = params[-1]
  ode = ca.Function(f"ca_chain_ode_M{n_masses}_{sym_t.__name__}", [x, u, params], [casadi_rhs(n_masses, x, u, params)])
  k1 = ode(x, u, params)
  k2 = ode(x + 0.5 * dt * k1, u, params)
  k3 = ode(x + 0.5 * dt * k2, u, params)
  k4 = ode(x + dt * k3, u, params)
  xnext = x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
  return ca.Function(f"ca_chain_step_M{n_masses}_{sym_t.__name__}", [x, u, params], [xnext])


def casadi_equalities(n_masses: int, sym_t, *, map_stages: bool, call_stages: bool):
  import casadi as ca

  nx, nz = n_state(n_masses), n_state(n_masses) + NU
  z = (ca.MX if map_stages else sym_t).sym("z", n_dec(n_masses))
  p = (ca.MX if map_stages else sym_t).sym("p", n_param(n_masses))
  step = casadi_dynamics(n_masses, sym_t) if map_stages or call_stages else None
  parts = [z[:nx] - p[:nx]]
  if map_stages:
    assert step is not None
    stages = ca.reshape(z[: HORIZON * nz], nz, HORIZON)
    xnext = ca.horzcat(*[z[(i + 1) * nz : (i + 1) * nz + nx] for i in range(HORIZON)])
    mapped = step.map(HORIZON, "serial")(stages[:nx, :], stages[nx:, :], ca.repmat(p[nx:], 1, HORIZON))
    parts.append(ca.reshape(mapped - xnext, HORIZON * nx, 1))
  else:
    for i in range(HORIZON):
      zi = z[i * nz : (i + 1) * nz]
      xnext = step(zi[:nx], zi[nx:], p[nx:]) if step is not None else casadi_step(n_masses, zi[:nx], zi[nx:], p[nx:])
      parts.append(xnext - z[(i + 1) * nz : (i + 1) * nz + nx])
  return z, p, ca.vertcat(*parts)


# The sampled values.


def initial_state(n_masses: int) -> np.ndarray:
  x = np.zeros(n_state(n_masses), dtype=np.float64)
  x[: 3 * (n_masses - 1) : 3] = 7.0 * np.arange(1, n_masses) / (n_masses - 1)
  return x


def sample_inputs(n_masses: int) -> tuple[np.ndarray, np.ndarray]:
  rng = np.random.default_rng(7)
  nx, nz = n_state(n_masses), n_state(n_masses) + NU
  z = np.empty(n_dec(n_masses), dtype=np.float64)
  base = initial_state(n_masses)
  for i in range(HORIZON):
    z[i * nz : i * nz + nx] = base + rng.normal(scale=0.03, size=nx)
    z[i * nz + nx : (i + 1) * nz] = rng.normal(scale=0.1, size=NU)
  z[HORIZON * nz :] = base + rng.normal(scale=0.03, size=nx)
  return z, np.concatenate([base, PHYSICS])


def scaly_nlp(n_masses: int) -> sc.Solver:
  """Build the chain MPC solver with bounded controls and runtime initial state and physics."""
  nx, nz = n_state(n_masses), n_state(n_masses) + NU
  n_variables = n_dec(n_masses)
  lb = np.full(n_variables, -np.inf)
  ub = np.full(n_variables, np.inf)
  for i in range(HORIZON):
    lb[i * nz + nx : (i + 1) * nz] = -1.0
    ub[i * nz + nx : (i + 1) * nz] = 1.0
  problem_name = f"chain_M{n_masses}_N{HORIZON}"

  @sc.problem(problem_name)
  def problem(z: Annotated[sc.VectorXd, n_variables], p: Annotated[sc.VectorXd, n_param(n_masses)]) -> sc.ProblemSpec[sc.VectorXd]:
    return sc.ProblemSpec(
      minimize=objective(z, n_masses),
      eq=(equalities(z, p, n_masses),),
      lb=sc.const(lb),
      ub=sc.const(ub),
    )

  return sc.solver(problem, "ipopt", name=f"{problem_name}_ipopt")


def casadi_nlp(n_masses: int, encoding) -> tuple:
  """The NLP in CasADi in the given ``benchmarks.nlp.Encoding``: decision vector, parameters, cost and constraints."""
  import casadi as ca

  z, p, eq = casadi_equalities(n_masses, encoding.sym, map_stages=encoding.mapped, call_stages=encoding.calls)
  nx, nz = n_state(n_masses), n_state(n_masses) + NU
  end, vel, h = 3 * (n_masses - 2), 3 * (n_masses - 1), 1.0 / HORIZON
  ref = ca.DM(np.asarray(END_REF).reshape(3, 1))
  cost = 0
  for i in range(HORIZON):
    zi = z[i * nz : (i + 1) * nz]
    cost += h * 0.5 * (Q_END * ca.sumsqr(zi[end : end + 3] - ref) + Q_VEL * ca.sumsqr(zi[vel:nx]) + R_U * ca.sumsqr(zi[nx:]))
  terminal = z[HORIZON * nz : HORIZON * nz + nx]
  cost += 0.5 * Q_END_TERMINAL * ca.sumsqr(terminal[end : end + 3] - ref)
  return z, p, cost, eq


def values(n_masses: int, kernel: str) -> tuple[dict[str, np.ndarray], np.ndarray]:
  """The kernel's inputs at the sampled point, with mixed-sign multipliers, and its dense reference."""
  z, p = sample_inputs(n_masses)
  if kernel == "jac":
    return {"z": z, "p": p}, jac_reference(n_masses, z, p)
  lam_g = mixed_sign_multipliers(n_state(n_masses) * (HORIZON + 1))
  return {"z": z, "lam_f": np.array(1.0), "lam_g": lam_g, "p": p}, hess_reference(n_masses, z, p, 1.0, lam_g)


CASES = nlp_cases(
  "chain",
  SIZES,
  scaly=scaly_nlp,
  casadi=casadi_nlp,
  values=values,
  casadi_names={"hess": "chain_lag_hess_M", "jac": "chain_eq_jac_M"},
  cse=True,
)
