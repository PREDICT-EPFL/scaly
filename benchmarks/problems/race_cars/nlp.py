"""Race-car tracking formulation and its dense Hessian reference."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import scaly as sc
from benchmarks.problems.race_cars import (
  CAR_LENGTH,
  CAR_WIDTH,
  DELTA_MAX,
  N_PARAMS,
  NU,
  NX,
  NZ,
  T_MAX,
  RaceCarParams,
  _race_car_eq_vmap_expr,
  _rk4,
  n_param,
  rk4_step_np,
)


@dataclass(frozen=True)
class EpisodeConfig:
  """Weights, bounds and solver options for the race-car formulation."""

  track: str = "fsds_competition_1"
  horizon: int = 50
  params: RaceCarParams = RaceCarParams()
  v_ref: float = 5.0
  max_speed: float = 5.0
  initial_lateral_offset: float = 0.5
  # weights from minimal_tracking_nmpc/nmpc.py
  q_lon: float = 10.0
  q_lat: float = 20.0
  q_phi: float = 50.0
  q_v: float = 20.0
  r_throttle: float = 1e-3
  r_steering: float = 2.0
  q_lon_f: float = 1000.0
  q_lat_f: float = 1000.0
  q_phi_f: float = 500.0
  q_v_f: float = 1000.0
  # the FSDS tracks report 1.67-1.76 m per side; 1.5 m leaves margin for the 1.5 m-wide body
  track_half_width: float = 1.5
  ipopt_tol: float = 1e-6
  ipopt_max_iter: int = 80
  sqp_max_iter: int = 8


def steady_throttle(v: float, params: RaceCarParams = RaceCarParams()) -> float:
  """Throttle holding ``v`` against rolling and aerodynamic resistance."""
  return float(np.tanh(10.0 * v) * (params.c_r0 + params.c_r1 * v + params.c_r2 * v * v) / params.c_m0)


@sc.function(sc.arg("z", NZ), sc.arg("ref", NX), outputs=sc.arg("corridor", 2), name="race_car_corridor_stage")
def _corridor_stage(z: sc.Expr, ref: sc.Expr) -> sc.Expr:
  cos_ref, sin_ref = ref[2].cos(), ref[2].sin()
  dx, dy = z[0] - ref[0], z[1] - ref[1]
  e_lat = -sin_ref * dx + cos_ref * dy
  d_phi = z[2] - ref[2]
  reach = e_lat + 0.5 * CAR_LENGTH * d_phi.sin()
  half_width = 0.5 * CAR_WIDTH * d_phi.cos()
  return sc.stack([reach + half_width, reach - half_width])


@sc.function(sc.arg("z", NZ), sc.arg("ref", NX), sc.arg("params", N_PARAMS), outputs=sc.arg("residuals", NZ), name="race_car_cost_stage")
def _cost_stage(z: sc.Expr, ref: sc.Expr, params: sc.Expr) -> sc.Expr:
  c_m0, c_r0, c_r1, c_r2 = params[3], params[4], params[5], params[6]
  v_ref = ref[3]
  throttle_ref = (10.0 * v_ref).tanh() * (c_r0 + c_r1 * v_ref + c_r2 * v_ref * v_ref) / c_m0
  cos_ref, sin_ref = ref[2].cos(), ref[2].sin()
  dx, dy = z[0] - ref[0], z[1] - ref[1]
  return sc.stack([z[NX] - throttle_ref, z[NX + 1], cos_ref * dx + sin_ref * dy, -sin_ref * dx + cos_ref * dy, z[2] - ref[2], z[3] - v_ref])


def race_car_lag_hess_dense_reference(config: EpisodeConfig, z: np.ndarray, p: np.ndarray, lam_f: float, lam_g: np.ndarray) -> np.ndarray:
  """Dense NumPy Hessian of ``lam_f * f + dot(lam_g, [h_eq; g_ineq])`` for ``_race_car_nlp``.

  Every nonlinear term touches one stage's ``z`` block only: the stage cost, the RK4 step into the
  next stage, and the corridor rows. The couplings to the next state are linear, so the Hessian is
  block diagonal and each block comes from one exact hyper-dual evaluation per column.
  """
  from benchmarks.harness.hyperdual import lagrangian_hessian_np

  n = config.horizon
  z, p, lam_g = np.asarray(z, dtype=np.float64), np.asarray(p, dtype=np.float64), np.asarray(lam_g, dtype=np.float64)
  if z.shape != (NZ * (n + 1),) or p.shape != (n_param(n),) or lam_g.shape != (NX * (n + 1) + 2 * n,):
    raise ValueError(f"invalid z/p/lam_g shapes {z.shape} / {p.shape} / {lam_g.shape}")
  params = RaceCarParams(*p[-N_PARAMS:])
  n_eq = NX * (n + 1)
  dense = np.zeros((z.size, z.size), dtype=np.float64)
  for i in range(n + 1):
    ref = p[NX * i : NX * (i + 1)]
    throttle_ref = steady_throttle(float(ref[3]), params)
    cos_ref, sin_ref = float(np.cos(ref[2])), float(np.sin(ref[2]))
    stage_weights = [config.r_throttle, config.r_steering]
    if 0 < i < n:
      stage_weights += [config.q_lon, config.q_lat, config.q_phi, config.q_v]
    elif i == n:
      stage_weights += [config.q_lon_f, config.q_lat_f, config.q_phi_f, config.q_v_f]

    def stage(zi, i=i, ref=ref, throttle_ref=throttle_ref, cos_ref=cos_ref, sin_ref=sin_ref, stage_weights=stage_weights):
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
      cost = sum(weight * residual * residual for weight, residual in zip(stage_weights, residuals, strict=True))
      step = list(rk4_step_np(zi[:NX], zi[NX:], params)) if i < n else []
      return [cost, *step, *outputs]

    multipliers = [lam_f]
    if i < n:
      multipliers += list(lam_g[NX * (i + 1) : NX * (i + 2)])
    if i > 0:
      multipliers += list(lam_g[n_eq + 2 * (i - 1) : n_eq + 2 * i])
    block = slice(NZ * i, NZ * (i + 1))
    dense[block, block] = lagrangian_hessian_np(stage, z[block], np.array(multipliers))
  return dense


def _race_car_nlp(config: EpisodeConfig, *, solver: str = "ipopt") -> sc.Solver:
  n = config.horizon
  weights = np.tile([config.r_throttle, config.r_steering, config.q_lon, config.q_lat, config.q_phi, config.q_v], (n + 1, 1))
  weights[-1, 2:] = [config.q_lon_f, config.q_lat_f, config.q_phi_f, config.q_v_f]
  weights[0, 2:] = 0.0
  n_variables = NZ * (n + 1)
  lb, ub = np.full(n_variables, -np.inf), np.full(n_variables, np.inf)
  for i in range(n + 1):
    lb[i * NZ + 3], ub[i * NZ + 3] = 0.0, config.max_speed
    lb[i * NZ + NX : (i + 1) * NZ] = [-T_MAX, -DELTA_MAX]
    ub[i * NZ + NX : (i + 1) * NZ] = [T_MAX, DELTA_MAX]
  problem_name = f"race_car_closed_loop_N{n}"

  @sc.problem(vars=sc.arg("z", n_variables), params=sc.arg("p", n_param(n)), name=problem_name)
  def problem(z: sc.Expr, p: sc.Expr) -> sc.ProblemSpec[sc.Expr]:
    residuals = sc.vmap(_cost_stage, n + 1)(z, sc.window(p, 0, NX), sc.window(p, NX * (n + 1), 0)).ravel()
    corridor = sc.vmap(_corridor_stage, n)(sc.window(z, NZ, NZ), sc.window(p, NX, NX)).ravel()
    return sc.ProblemSpec(
      minimize=sc.dot(sc.const(weights.reshape(-1)), residuals**2),
      eq=(_race_car_eq_vmap_expr(z, p, n),),
      ineq=(
        sc.bounded(
          corridor,
          lo=sc.const(np.full(2 * n, -config.track_half_width)),
          hi=sc.const(np.full(2 * n, config.track_half_width)),
          name="corridor",
        ),
      ),
      lb=sc.const(lb),
      ub=sc.const(ub),
    )

  return sc.solver(problem, solver, name=f"{problem_name}_{solver}", options=solver_options(config, solver))


def solver_options(config: EpisodeConfig, solver: str) -> dict[str, str | int | float]:
  """The options of the formulation's IPOPT, SQP or Fatrop solver."""
  if solver == "sqp":
    return {"tol": config.ipopt_tol, "max_iter": config.sqp_max_iter}
  if solver == "fatrop":
    return {"tol": config.ipopt_tol, "max_iter": config.ipopt_max_iter}
  return {"print_level": 0, "sb": "yes", "tol": config.ipopt_tol, "max_iter": config.ipopt_max_iter, "warm_start_init_point": "yes"}


def race_car_ocp(config: EpisodeConfig) -> sc.DiscreteOCP:
  """The problem of ``_race_car_nlp`` stated by its stages with ``sc.DiscreteOCP``.

  The hand-written problem also has a control at the last stage, which only its own cost terms
  reach. Its stage-0 state cost is zero, and the corridor leaves out stage 0; with the episode's
  reference, whose first row is the measured state, both formulations have the same solution and cost.
  """

  @sc.function(sc.arg("x", NX), sc.arg("u", NU), sc.arg("car", N_PARAMS), outputs=sc.arg("x_next", NX), name="race_car_ocp_step")
  def step(x: sc.Expr, u: sc.Expr, car: sc.Expr) -> sc.Expr:
    return _rk4(x, u, car)

  stage_weights = sc.const(np.array([config.r_throttle, config.r_steering, config.q_lon, config.q_lat, config.q_phi, config.q_v]))
  terminal_weights = sc.const(np.array([config.q_lon_f, config.q_lat_f, config.q_phi_f, config.q_v_f]))

  @sc.function(sc.arg("x", NX), sc.arg("u", NU), sc.arg("ref", NX), sc.arg("car", N_PARAMS), outputs=sc.arg("l", ()), name="race_car_ocp_stage_cost")
  def stage_cost(x: sc.Expr, u: sc.Expr, ref: sc.Expr, car: sc.Expr) -> sc.Expr:
    return sc.dot(stage_weights, _cost_stage(sc.concat([x, u]), ref, car) ** 2)

  @sc.function(sc.arg("x", NX), sc.arg("ref", NX), sc.arg("car", N_PARAMS), outputs=sc.arg("vf", ()), name="race_car_ocp_terminal_cost")
  def terminal_cost(x: sc.Expr, ref: sc.Expr, car: sc.Expr) -> sc.Expr:
    return sc.dot(terminal_weights, _cost_stage(sc.concat([x, sc.const(np.zeros(NU))]), ref, car)[NU:] ** 2)

  @sc.function(sc.arg("x", NX), sc.arg("u", NU), sc.arg("ref", NX), outputs=sc.arg("corridor", 2), name="race_car_ocp_corridor")
  def corridor(x: sc.Expr, u: sc.Expr, ref: sc.Expr) -> sc.Expr:
    return _corridor_stage(sc.concat([x, u]), ref)

  @sc.function(sc.arg("x", NX), sc.arg("ref", NX), outputs=sc.arg("corridor", 2), name="race_car_ocp_terminal_corridor")
  def terminal_corridor(x: sc.Expr, ref: sc.Expr) -> sc.Expr:
    return _corridor_stage(sc.concat([x, sc.const(np.zeros(NU))]), ref)

  width = config.track_half_width
  return sc.DiscreteOCP(
    N=config.horizon,
    dynamics=step,
    stage_cost=stage_cost,
    terminal_cost=terminal_cost,
    path=(sc.StageConstraint(corridor, lo=-width, hi=width),),
    terminal=(sc.StageConstraint(terminal_corridor, lo=-width, hi=width),),
    x_bounds=([-np.inf, -np.inf, -np.inf, 0.0], [np.inf, np.inf, np.inf, config.max_speed]),
    u_bounds=([-T_MAX, -DELTA_MAX], [T_MAX, DELTA_MAX]),
    stage_params=("ref",),
    name=f"race_car_ocp_N{config.horizon}",
  )
