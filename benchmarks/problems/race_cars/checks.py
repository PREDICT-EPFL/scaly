"""Formulation correctness gates for the race-car problem.

These are properties of *this benchmark problem* — the vendored track data, the
spline reference generator, the physical constants, the transcription's parameter
layout, and the agreement between the Scaly and CasADi implementations of the
same NLP. They run before any timing is recorded, via
``benchmarks/run.py smoke``.

They deliberately do **not** live in ``tests/``: per `AGENTS.md`, the pytest suite
covers Scaly's core and must not depend on a benchmark problem. Where one of these
checks also pins an IR/AD/codegen behaviour, a minimal self-contained reproduction
of that behaviour lives in ``tests/integration/test_stage_transcription.py`` instead, so
this problem can be retired or reshaped without dropping compiler coverage.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

import scaly as sc
from scaly.function.model import as_concrete
from scaly.function.concrete import ConcreteFunction
from scaly.solvers.graph import solver_descriptor
from benchmarks.problems.race_cars import (
  CAR_LENGTH,
  CAR_WIDTH,
  DELTA_MAX,
  NX,
  NU,
  NZ,
  T_MAX,
  RaceCarParams,
  continuous_dynamics_np,
  n_param,
  race_car_constraint_jac_dense_reference,
  race_car_eq_function,
  rk4_step_np,
)
from benchmarks.problems.race_cars.nlp import (
  EpisodeConfig,
  _race_car_nlp,
  race_car_ocp,
  solver_options,
  steady_throttle,
)
from benchmarks.problems.race_cars.reference import MotionPlanner, fit_spline
from benchmarks.problems.race_cars.tracks import CONE_COLORS, load_track, track_names

CANONICAL_TRACK = "fsds_competition_1"
# minimal_tracking_nmpc reports this lap length for the canonical track through its OSQP spline fit
CANONICAL_LAP_LENGTH = 340.21


def check_track_data() -> None:
  """Every vendored track is a closed circuit with both cone walls and a plausible corridor."""
  names = track_names()
  assert CANONICAL_TRACK in names, f"canonical track missing; have {names}"
  for name in names:
    track = load_track(name)
    assert track.center_line.ndim == 2 and track.center_line.shape[1] == 2, name
    assert set(track.cones) == set(CONE_COLORS), name
    assert len(track.cones["blue"]) > 10 and len(track.cones["yellow"]) > 10, name
    spacing = np.linalg.norm(np.diff(track.center_line, axis=0), axis=1)
    closing = np.linalg.norm(track.center_line[0] - track.center_line[-1])
    # closed, and the first/last waypoints are distinct, which is what the spline fit assumes
    assert 0.1 < closing < 3.0 * spacing.max(), f"{name}: closing gap {closing:.3f} m"
    assert 1.5 < track.half_width < 2.0, f"{name}: half width {track.half_width:.3f} m"


def check_spline_fit_is_periodic() -> None:
  """The dependency-free KKT spline fit is closed to machine precision and tracks the waypoints."""
  center_line = load_track(CANONICAL_TRACK).center_line
  coeffs_x, coeffs_y = fit_spline(center_line)
  delta_s = np.concatenate([np.linalg.norm(np.diff(center_line, axis=0), axis=1), [np.linalg.norm(center_line[0] - center_line[-1])]])
  rho = delta_s / np.roll(delta_s, -1)
  for coeffs in (coeffs_x, coeffs_y):
    np.testing.assert_allclose(coeffs.sum(axis=1), np.roll(coeffs[:, 0], -1), atol=1e-9)
    np.testing.assert_allclose(coeffs[:, 1] + 2 * coeffs[:, 2] + 3 * coeffs[:, 3], rho * np.roll(coeffs[:, 1], -1), atol=1e-9)
    np.testing.assert_allclose(2 * coeffs[:, 2] + 6 * coeffs[:, 3], 2 * rho**2 * np.roll(coeffs[:, 2], -1), atol=1e-9)
  knots = np.stack([coeffs_x[:, 0], coeffs_y[:, 0]], axis=1)
  assert np.max(np.linalg.norm(knots - center_line, axis=1)) < 0.1


def check_planner() -> None:
  """Uniform arc-length sampling, the reference lap length, exact projection, forward horizons."""
  horizon, dt, v_ref = 40, 0.05, 5.0
  planner = MotionPlanner(load_track(CANONICAL_TRACK).center_line, horizon=horizon, dt=dt, v_ref=v_ref)
  assert abs(planner.lap_length - CANONICAL_LAP_LENGTH) < 0.05, f"lap length {planner.lap_length:.3f} m"
  assert abs(planner.lap_time - planner.lap_length / v_ref) < 1e-9
  samples = planner.center_path.shape[0]
  spacing = np.linalg.norm(np.diff(planner.center_path, axis=0), axis=1)
  np.testing.assert_allclose(spacing, planner.lap_length / samples, rtol=0.05)
  assert np.all(np.diff(planner.s_ref) > 0.0)
  # unwrapped heading, so the three laid-out laps advance by exactly three counter-clockwise turns
  assert abs((planner.phi_ref[-1] - planner.phi_ref[0]) - 6.0 * np.pi) < 0.1

  for k in range(0, samples, 41):
    expected = float(planner.s_ref[samples + k])
    x, y = float(planner.x_ref[samples + k]), float(planner.y_ref[samples + k])
    assert abs(planner.project(x, y, expected - 4.0) - expected) < 1e-6, f"projection at s={expected:.3f}"

  start = planner.center_path[0]
  s0, reference = planner.plan(float(start[0]), float(start[1]), float(planner.phi_ref[0]), 0.0)
  assert abs(s0) < 1e-6
  assert reference.shape == (horizon + 1, NX)
  assert np.all(reference[:, 3] == v_ref)
  travelled = np.sum(np.linalg.norm(np.diff(reference[:, :2], axis=0), axis=1))
  assert abs(travelled - horizon * dt * v_ref) < 0.01 * horizon * dt * v_ref
  assert np.all(np.abs(reference[:, 2] - planner.phi_ref[0]) < np.pi)


def check_plant_and_geometry() -> None:
  """The NumPy plant holds a steady speed at its feedforward throttle, and the body fits the corridor."""
  params = RaceCarParams(dt=0.02)
  x = np.array([1.0, -2.0, 0.4, 5.0])
  u = np.array([steady_throttle(5.0, params), 0.0])
  stepped = rk4_step_np(x, u, params)
  assert abs(stepped[3] - 5.0) < 1e-6, f"speed drifted to {stepped[3]:.6f}"
  np.testing.assert_allclose((stepped - x) / params.dt, continuous_dynamics_np(x, u, params), rtol=2e-2, atol=2e-2)
  half_step = rk4_step_np(x, u, RaceCarParams(dt=0.5 * params.dt))
  np.testing.assert_allclose(half_step - x, 0.5 * (stepped - x), rtol=5e-3, atol=2e-5)

  config = EpisodeConfig()
  assert CAR_LENGTH > RaceCarParams().wheelbase, "body must extend past the wheelbase"
  assert CAR_WIDTH < 2.0 * config.track_half_width, "body is wider than the corridor"
  assert config.track_half_width < load_track(config.track).half_width, "corridor bound exceeds the real track"


def check_transcription_parameter_layout() -> None:
  """Pins the tail order ``[wheelbase, dt, mass, c_m0, c_r0, c_r1, c_r2]`` of ``p``.

  A distinct value per entry means any permutation of the tail changes the residual, so this
  fails loudly if the symbolic layout and `RaceCarParams.array()` ever disagree.
  """
  horizon = 2
  params = RaceCarParams(wheelbase=2.9, dt=0.13, mass=0.77, c_m0=13.0, c_r0=0.21, c_r1=0.033, c_r2=0.0047)
  rng = np.random.default_rng(4)
  zv = rng.normal(size=NZ * (horizon + 1))
  pv = np.concatenate([rng.normal(size=NX * (horizon + 1)), params.array()])
  parts = [zv[:NX] - pv[:NX]]
  for i in range(horizon):
    zi, znext = zv[i * NZ : (i + 1) * NZ], zv[(i + 1) * NZ : (i + 2) * NZ]
    parts.append(rk4_step_np(zi[:NX], zi[NX:NZ], params) - znext[:NX])
  got = np.asarray(race_car_eq_function(horizon)(zv, pv)).reshape(-1)
  np.testing.assert_allclose(got, np.concatenate(parts), rtol=1e-12, atol=1e-12)


def check_default_constants() -> None:
  """Regression pin on the full-size Formula Student defaults; any constant edit changes these."""
  horizon = 1
  solver = _race_car_nlp(EpisodeConfig(horizon=horizon))
  fn = solver_descriptor(as_concrete(solver.function)).jac
  assert isinstance(fn, ConcreteFunction)
  rng = np.random.default_rng(0)
  zv = rng.normal(size=NZ * (horizon + 1))
  pv = np.zeros(n_param(horizon))
  pv[-RaceCarParams().array().size :] = RaceCarParams().array()
  expected = np.zeros((8, 12))
  expected[:4, :4] = np.eye(4)
  expected[4:, :10] = np.array(
    [
      [1.0, 0.0, -0.0029972578986962642, 0.02908579900413167, 1.6317700586218338e-05, -0.0014629269971133468, -1.0, 0.0, 0.0, 0.0],
      [0.0, 1.0, 0.0027872546854283233, 0.03130680634577367, 1.7564310241585775e-05, 0.0014397288376962168, 0.0, -1.0, 0.0, 0.0],
      [0.0, 0.0, 1.0, 0.00978476836121362, 5.489543220680116e-06, 0.002576808134174416, 0.0, 0.0, -1.0, 0.0],
      [0.0, 0.0, 0.0, 0.6984639883035602, 0.0008885917405503103, 0.0021584335486474196, 0.0, 0.0, 0.0, -1.0],
    ]
  )
  actual = fn(zv, pv).toarray()
  reference = race_car_constraint_jac_dense_reference(horizon, zv, pv)
  np.testing.assert_allclose(actual, reference, rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(actual[: expected.shape[0]], expected, rtol=1e-12, atol=1e-12)


def check_casadi_mirror_dimensions() -> None:
  """The CasADi mirror declares the same decision vector, rows, and bounds as the Scaly builder."""
  from benchmarks.problems.race_cars.casadi_nlp import build_casadi_race_car_nlp

  config = EpisodeConfig(horizon=4)
  pieces = build_casadi_race_car_nlp(config)
  assert pieces["z"].shape[0] == NZ * (config.horizon + 1)
  assert pieces["n_eq"] == NX * (config.horizon + 1) == pieces["h_eq"].shape[0]
  assert pieces["n_ineq"] == 2 * config.horizon == pieces["g_ineq"].shape[0]
  np.testing.assert_array_equal(pieces["x_lb"][NX : NX + 2], [-T_MAX, -DELTA_MAX])
  np.testing.assert_array_equal(pieces["x_ub"][3::NZ], np.full(config.horizon + 1, config.max_speed))


def check_mapped_cost_matches_casadi() -> None:
  """Initial, running and terminal costs and their derivatives match the unrolled mirror."""
  import casadi as ca

  from benchmarks.problems.race_cars.casadi_nlp import build_casadi_race_car_nlp

  rng = np.random.default_rng(19)
  for horizon in (1, 4):
    config = EpisodeConfig(horizon=horizon)
    descriptor = solver_descriptor(as_concrete(_race_car_nlp(config).function))
    pieces = build_casadi_race_car_nlp(config)
    z, p, cost = pieces["z"], pieces["p"], pieces["f"]
    reference = ca.Function("cost_reference", [z, p], [cost, ca.gradient(cost, z), ca.hessian(cost, z)[0]])
    zv = rng.normal(size=NZ * (horizon + 1))
    pv = np.concatenate([rng.normal(size=NX * (horizon + 1)), config.params.array()])
    expected = reference(zv, pv)
    base, grad, hess = descriptor.base, descriptor.grad, descriptor.hess
    assert isinstance(base, ConcreteFunction) and isinstance(grad, ConcreteFunction) and isinstance(hess, ConcreteFunction)
    np.testing.assert_allclose(base(zv, pv)[0], np.asarray(expected[0]).reshape(-1), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(grad(zv, pv), np.asarray(expected[1]).reshape(-1), rtol=1e-12, atol=1e-12)
    actual = hess(zv, pv, (np.array(1.0), np.zeros(NX * (horizon + 1) + 2 * horizon))).toarray()
    actual += np.tril(actual, -1).T
    np.testing.assert_allclose(actual, np.asarray(expected[2]), rtol=1e-12, atol=1e-12)


def check_exact_hessian_default() -> None:
  """The Scaly IPOPT and SQP formulations request exact Lagrangian Hessians."""
  solver = _race_car_nlp(EpisodeConfig(horizon=3, ipopt_tol=1e-5))
  assert solver_descriptor(as_concrete(solver.function)).hess is not None
  assert not any(
    option.name == b"hessian_approximation" and option.text == b"limited-memory"
    for option in solver_descriptor(as_concrete(solver.function)).runtime_options
  )
  sqp = _race_car_nlp(EpisodeConfig(horizon=3, ipopt_tol=1e-5), solver="sqp")
  assert next(option.integer for option in solver_descriptor(as_concrete(sqp.function)).runtime_options if option.name == b"hessian") == 1


def check_stage_layout() -> None:
  """Detection recovers the race-car stages, terminal controls and corridor rows."""
  for horizon in (1, 3):
    layout = solver_descriptor(as_concrete(_race_car_nlp(EpisodeConfig(horizon=horizon)).function)).stage_layout
    n_eq = NX * (horizon + 1)
    assert layout.N == horizon
    assert layout.nx == (NX,) * (horizon + 1)
    assert layout.nu == (NU,) * (horizon + 1)
    assert layout.dynamics == tuple(tuple(range(NX * (k + 1), NX * (k + 2))) for k in range(horizon))
    assert layout.eq == (tuple(range(NX)),) + ((),) * horizon
    assert layout.ineq == ((),) + tuple((n_eq + 2 * k, n_eq + 2 * k + 1) for k in range(horizon))


def _reference_guess(reference: np.ndarray, config: EpisodeConfig) -> np.ndarray:
  """Guess the reference states with their steady-state throttle and no steering."""
  stages = np.empty((config.horizon + 1, NZ), dtype=np.float64)
  stages[:, :NX] = reference
  stages[:, NX] = [steady_throttle(float(v), config.params) for v in reference[:, 3]]
  stages[:, NX + 1] = 0.0
  return stages.reshape(-1)


def _feasible_guess(state: np.ndarray, reference: np.ndarray, config: EpisodeConfig) -> np.ndarray:
  stages = np.empty((config.horizon + 1, NZ), dtype=np.float64)
  predicted = state.copy()
  for stage in range(config.horizon + 1):
    heading_error = (reference[stage, 2] - predicted[2] + np.pi) % (2.0 * np.pi) - np.pi
    dx, dy = predicted[0] - reference[stage, 0], predicted[1] - reference[stage, 1]
    lateral_error = -np.sin(reference[stage, 2]) * dx + np.cos(reference[stage, 2]) * dy
    control = np.array([T_MAX, np.clip(heading_error - 0.5 * lateral_error, -DELTA_MAX, DELTA_MAX)])
    stages[stage, :NX], stages[stage, NX:] = predicted, control
    if stage < config.horizon:
      predicted = rk4_step_np(predicted, control, config.params)
  return stages.reshape(-1)


def check_builder_matches_hand_written() -> None:
  """The race car stated with ``sc.DiscreteOCP`` solves the episode's first step to the hand-written
  problem's solution and cost with IPOPT and SQP."""
  config = EpisodeConfig(horizon=10, ipopt_tol=1e-10, sqp_max_iter=40)
  n = config.horizon
  planner = MotionPlanner(load_track(config.track).center_line, horizon=n, dt=config.params.dt, v_ref=config.v_ref)
  start, heading = planner.center_path[0], float(planner.phi_ref[0])
  offset = config.initial_lateral_offset
  state = np.array([start[0] - offset * np.sin(heading), start[1] + offset * np.cos(heading), heading, 0.0])
  _, reference = planner.plan(float(state[0]), float(state[1]), float(state[2]), 0.0)
  reference[0] = state
  ocp = race_car_ocp(config)
  assert ocp.problem().params.names == ("initial_state", "car", "ref")
  for solver in ("ipopt", "sqp"):
    guess = _feasible_guess(state, reference, config) if solver == "sqp" else _reference_guess(reference, config)
    hand = _race_car_nlp(config, solver=solver)
    expected, *_ = hand(np.concatenate([reference.reshape(-1), config.params.array()]), x0=guess)
    builder = sc.solver(ocp.problem(), solver, options=solver_options(config, solver))
    stages = guess.reshape(n + 1, NZ)
    variables, *_ = builder((state, config.params.array(), reference), x0=(stages[:n], stages[n, :NX]))
    assert hand.stats().to_solver_status().ok and builder.stats().to_solver_status().ok, solver
    xs, us = ocp.unpack(variables)
    expected = expected.reshape(n + 1, NZ)
    np.testing.assert_allclose(xs, expected[:, :NX], rtol=1e-7, atol=1e-7, err_msg=solver)
    np.testing.assert_allclose(us, expected[:n, NX:], rtol=1e-7, atol=1e-7, err_msg=solver)
    np.testing.assert_allclose(builder.stats().obj, hand.stats().obj, rtol=1e-8, err_msg=solver)


def check_fatrop_stage_functions() -> None:
  """Both Fatrop paths take the same iterations on the builder's race car."""
  config = EpisodeConfig(horizon=10)
  planner = MotionPlanner(load_track(config.track).center_line, horizon=10, dt=config.params.dt, v_ref=config.v_ref)
  start, heading = planner.center_path[0], float(planner.phi_ref[0])
  offset = config.initial_lateral_offset
  state = np.array([start[0] - offset * np.sin(heading), start[1] + offset * np.cos(heading), heading, 0.0])
  _, reference = planner.plan(float(state[0]), float(state[1]), float(state[2]), 0.0)
  reference[0] = state
  ocp = race_car_ocp(config)
  stages = _reference_guess(reference, config).reshape(11, NZ)
  guess = (stages[:10], stages[10, :NX])
  results, iterations = [], []
  for problem in (ocp.problem(), ocp.stage_problem()):
    solve = sc.solver(problem, "fatrop", options={"tol": 1e-10})
    variables, *_ = solve((state, config.params.array(), reference), x0=guess)
    assert solve.stats().to_solver_status().ok, solve.stats()
    results.append(np.concatenate([variables[0].ravel(), variables[1]]))
    iterations.append(solve.stats().iter)
  np.testing.assert_allclose(*results, rtol=0, atol=1e-8)
  assert iterations[0] == iterations[1], iterations


def check_fatrop_matches_ipopt() -> None:
  """Whole-problem Fatrop and IPOPT reach the same race-car solution to 1e-8."""
  config = EpisodeConfig(horizon=3, ipopt_tol=1e-10)
  planner = MotionPlanner(load_track(config.track).center_line, horizon=config.horizon, dt=config.params.dt, v_ref=config.v_ref)
  start = planner.center_path[0]
  heading = float(planner.phi_ref[0])
  _, reference = planner.plan(float(start[0]), float(start[1]), heading, 0.0)
  reference[0] = [
    start[0] - config.initial_lateral_offset * np.sin(heading),
    start[1] + config.initial_lateral_offset * np.cos(heading),
    heading,
    0.0,
  ]
  params = np.concatenate([reference.reshape(-1), config.params.array()])
  guess = _reference_guess(reference, config)
  solutions = []
  for backend in ("fatrop", "ipopt"):
    solve = _race_car_nlp(config, solver=backend)
    solutions.append(solve(params, x0=guess)[0])
    assert solve.stats().to_solver_status().ok, solve.stats()
  np.testing.assert_allclose(*solutions, rtol=0, atol=1e-8)


# name -> (check, required solver backend, requires CasADi)
CHECKS: dict[str, tuple[Callable[[], None], str | None, bool]] = {
  "track_data": (check_track_data, None, False),
  "spline_fit": (check_spline_fit_is_periodic, None, False),
  "planner": (check_planner, None, False),
  "plant_and_geometry": (check_plant_and_geometry, None, False),
  "parameter_layout": (check_transcription_parameter_layout, None, False),
  "default_constants": (check_default_constants, None, False),
  "casadi_mirror": (check_casadi_mirror_dimensions, None, True),
  "mapped_cost": (check_mapped_cost_matches_casadi, None, True),
  "exact_hessian_default": (check_exact_hessian_default, None, False),
  "stage_layout": (check_stage_layout, None, False),
  "builder": (check_builder_matches_hand_written, "ipopt", False),
  "fatrop_stage_functions": (check_fatrop_stage_functions, "fatrop", False),
  "fatrop_matches_ipopt": (check_fatrop_matches_ipopt, "fatrop", False),
}
