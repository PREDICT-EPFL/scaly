"""Formulation correctness gates for the neural-process MPC problem.

These are properties of *this benchmark problem* — the vendored checkpoint and reference episode,
the parameter tail's order, the pinned latent code and physical constants, the terminal Riccati
weight, the analytic plant, the transcribed NLP's constraint rows, and the agreement of this
formulation with the reference implementation that produced the episode. They run before any timing
is recorded, via ``benchmarks/run.py smoke``.

They deliberately do **not** live in ``tests/``: per `AGENTS.md`, the pytest suite covers Scaly's
core and must not depend on a benchmark problem. The IR behaviour this problem leans on — a dense
matmul body used through VMAP over a horizon, differentiated to second order — has a self-contained
reproduction in ``tests/integration/test_vmap_mlp.py``, so retiring this problem cannot drop the
compiler coverage.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Annotated

import numpy as np

from scaly.function.model import as_concrete
import scaly as sc
from scaly.solvers.graph import solver_descriptor
from benchmarks.problems.npmpc import (
  DT,
  HORIZON,
  HANGING,
  initial_guess,
  LATENT_SYS3,
  NLATENT,
  NU,
  NX,
  NY,
  PHI_LIMIT,
  SLACK_LIMIT,
  TORQUE_LIMIT,
  X0_BAND,
  CostWeights,
  Decoder,
  FurutaParams,
  decoder_mu_np,
  furuta_midpoint_np,
  furuta_ode_np,
  linearize,
  load_decoder_weights,
  load_reference_config,
  load_reference_episode,
  n_dec,
  n_param,
  npmpc_bounds,
  npmpc_ineq_bounds,
  npmpc_constraint_exprs,
  npmpc_eq_function,
  npmpc_lag_function,
  npmpc_nlp,
  pack_nlp_params,
  pack_params,
  plant_step,
  riccati_residual,
  sample_inputs,
  stage_function,
  step_np,
  terminal_P,
)

# The parameter tail, spelled out independently of `Decoder.blocks` so a silent reordering there
# moves the residual this file checks (see `check_parameter_tail_order`).
TAIL_ORDER = ("x_scale_w", "x_scale_b", "y_inv_w", "y_inv_b", "w0", "w1", "w2", "bias", "latent")
TAIL_SIZES = (5, 5, 2, 2, 288, 1024, 64, 2, 4)

# Their released episode was produced by a float32 checkpoint through CasADi, and their open-loop
# rollouts are recorded from a torch float32 model, so agreement is expected at float32 precision
# rather than at ours. Measured on the vendored episode: one-step decoder residual 1.7e-5 against
# velocity changes of magnitude up to 11, and the analytic-plant rollout 1.3e-4 over twelve steps.
DECODER_STEP_TOL = 5e-5
PLANT_ROLLOUT_TOL = 5e-4
# Measured: their recorded solutions violate our dynamics equalities by at most 5.4e-6, which is
# their solver tolerance plus the same float32 noise.
REFERENCE_FEASIBILITY_TOL = 5e-5
# Applied-control agreement against their episode, after their own reported settling step (14 at a
# 10-degree tolerance). Measured over steps 14..99: max 9.4e-4 on a torque bounded by 0.05. Before
# settling the swing-up admits more than one local minimum and the two runs pick different ones --
# measured max 1.6e-2 at step 8 -- so that window is gated on the objective instead. The headroom
# here is deliberately thin (2.7x rather than the ~100x the other problems use) because the gate
# stops discriminating anything at 5e-3: zeroing the terminal weight moves the applied torque by
# only 3.2e-3.
REFERENCE_CONTROL_TOL = 2.5e-3
REFERENCE_SETTLING_STEP = 14


def check_dims_and_checkpoint() -> None:
  """The declared dimensions, the vendored checkpoint's shape, and the pinned latent code."""
  assert (NX, NU, NY, NLATENT) == (4, 1, 2, 4)
  assert n_dec(HORIZON) == 65, n_dec(HORIZON)
  decoder = Decoder()
  assert decoder.hidden == (32, 32) and decoder.n_pw == 1396, (decoder.hidden, decoder.n_pw)
  assert n_param(decoder) == 1427, n_param(decoder)
  assert decoder.weight_shapes == ((32, 9), (32, 32), (2, 32)), decoder.weight_shapes
  # `load_decoder_weights` raises if the packed size is wrong, so only finiteness is left to check
  assert np.all(np.isfinite(load_decoder_weights(decoder)))

  # The recovered latent code for system 3. Moving it moves every trajectory downstream of it, so it
  # is pinned rather than recomputed; `check_decoder_matches_reference_rollout` is what validates it.
  np.testing.assert_allclose(LATENT_SYS3, [-2.34141442, 0.16122490, -10.00758909, -1.65464341], rtol=0.0, atol=0.0)


def check_matches_reference_config() -> None:
  """Every number this formulation shares with the reference controller comes from their own config.

  The cost weights, the bounds, the slack limit, the sample time, the horizon length and system 3's
  geometry are read out of the vendored `reference_config.json` -- their `model/furuta_mpc.json`,
  copied verbatim -- rather than compared against a transcription of them. That matters because the
  cross-implementation gate below turns out *not* to be sensitive to the cost weights, so this is
  the check that actually holds them to the reference.
  """
  config = load_reference_config()
  assert config["method"] == "neural" and config["system"] == "furuta" and config["integrator"] == "midpoint"
  assert config["horizon_steps"] == HORIZON and config["dt"] == DT

  weights = CostWeights()
  assert list(weights.x) == config["cost"]["x"], (weights.x, config["cost"]["x"])
  assert list(weights.x_diff) == config["cost"]["x_diff"], (weights.x_diff, config["cost"]["x_diff"])
  assert list(weights.x_end) == config["cost"]["x_end"], (weights.x_end, config["cost"]["x_end"])
  assert [weights.u] == config["cost"]["u"], (weights.u, config["cost"]["u"])
  # their `compute_terminal_P` builds the Riccati `R` from the same `cost['u']` as the stage weight
  assert weights.u_end == weights.u, (weights.u_end, weights.u)
  # their `MPCBase.slack_weight`, the one cost number that lives in code rather than in the config
  assert weights.slack == 1000.0

  # the arm angle is the only bounded state, and the only one the slack softens
  bounds = config["hard_bound"]["x"]
  assert bounds == [[-np.inf, np.inf], [-PHI_LIMIT, PHI_LIMIT], [-np.inf, np.inf], [-np.inf, np.inf]], bounds
  assert config["hard_bound"]["u"] == [[-TORQUE_LIMIT, TORQUE_LIMIT]], config["hard_bound"]["u"]
  assert config["slack_bound"]["x"] == [[np.inf], [SLACK_LIMIT], [np.inf], [np.inf]], config["slack_bound"]["x"]

  plant = FurutaParams()
  assert [plant.l_p, plant.m_p, plant.l_r, plant.m_r] == config["p"][0], (plant, config["p"])
  assert plant.gravity == 9.81, plant.gravity
  np.testing.assert_allclose(HANGING, config["experiment_options"]["x0"], rtol=0.0, atol=1e-6)
  assert X0_BAND == 1e-3


def check_parameter_tail_order() -> None:
  """Pins the order of ``pw`` by rebuilding the decoder from a tail assembled without `Decoder.slice`.

  Every block gets its own distinguishable values, and the reference evaluation indexes the tail by
  the order written out in ``TAIL_ORDER`` rather than by asking the `Decoder` where things are. A
  permutation of `Decoder.blocks` therefore moves the residual instead of moving both sides
  together, which is the failure a self-consistent check would miss.
  """
  decoder = Decoder()
  assert tuple(name for name, _ in decoder.blocks) == TAIL_ORDER, decoder.blocks
  assert tuple(size for _, size in decoder.blocks) == TAIL_SIZES, decoder.blocks

  rng = np.random.default_rng(5)
  parts = {name: rng.normal(scale=0.3, size=size) + index for index, (name, size) in enumerate(zip(TAIL_ORDER, TAIL_SIZES, strict=True))}
  pw = np.concatenate([parts[name] for name in TAIL_ORDER])
  assert pw.size == decoder.n_pw

  x, u = np.array([0.4, -0.3, 1.7, -2.1]), np.array([0.02])
  h = np.concatenate([np.array([np.sin(x[0]), np.cos(x[0]), x[2], x[3], u[0]]) * parts["x_scale_w"] + parts["x_scale_b"], parts["latent"]])
  h = 1.0 / (1.0 + np.exp(-(parts["w0"].reshape(32, 9) @ h)))
  h = 1.0 / (1.0 + np.exp(-(parts["w1"].reshape(32, 32) @ h)))
  expected = (parts["w2"].reshape(2, 32) @ h + parts["bias"]) * parts["y_inv_w"] + parts["y_inv_b"]
  np.testing.assert_allclose(decoder_mu_np(decoder, pw, x, u), expected, rtol=0.0, atol=1e-13)

  xnext = np.array([0.1, 0.2, 0.3, 0.4])
  residual = np.asarray(stage_function(decoder)(x, xnext, u, pw, np.array(DT))).reshape(-1)
  np.testing.assert_allclose(residual, x + np.concatenate([DT * (x[2:4] + expected / 2.0), expected]) - xnext, rtol=0.0, atol=1e-12)


def check_decoder_matches_reference_rollout() -> None:
  """The learned model reproduces the reference implementation's own open-loop rollout.

  This is what validates the recovered latent code and the extracted weights together: their
  `x_np` is a full neural-process rollout from their torch model, and our one-step map has to land
  on it from every recorded state. The Scaly stage function then has to land on our NumPy one.
  """
  decoder = Decoder()
  pw = pack_params(decoder, load_decoder_weights(decoder))
  episode = load_reference_episode()
  x_np, u = episode["x_np"], episode["u"]
  worst, where = 0.0, (0, 0)
  for step in range(x_np.shape[0]):
    for stage in range(u.shape[1]):
      error = float(np.max(np.abs(step_np(decoder, pw, x_np[step, stage], u[step, stage]) - x_np[step, stage + 1])))
      if error > worst:
        worst, where = error, (step, stage)
  assert worst <= DECODER_STEP_TOL, f"decoder one-step residual {worst:.3e} at step {where[0]}, stage {where[1]}"

  stage_fn = stage_function(decoder)
  rng = np.random.default_rng(2)
  for _ in range(20):
    x = np.array([rng.uniform(-np.pi, np.pi), rng.uniform(-2.0, 2.0), rng.normal(scale=4.0), rng.normal(scale=4.0)])
    u_sample = rng.uniform(-TORQUE_LIMIT, TORQUE_LIMIT, NU)
    xnext = step_np(decoder, pw, x, u_sample)
    np.testing.assert_allclose(np.asarray(stage_fn(x, xnext, u_sample, pw, np.array(DT))).reshape(-1), np.zeros(NX), rtol=0.0, atol=1e-12)


def check_plant_matches_reference_oracle() -> None:
  """The analytic plant reproduces their analytic open-loop rollout, and its substepping has converged.

  Their `x_oracle` is the same recorded control sequence rolled through the true pendulum with one
  midpoint step per 20 ms interval, so it pins the rigid-body model and the state order. The plant
  the closed loop drives takes 80 substeps per interval instead, which is a different quantity: one
  midpoint step over a whole interval is off by up to 0.25 rad/s on this pendulum, while quadrupling
  the substep count moves the substepped answer by 3e-6 relative.
  """
  episode = load_reference_episode()
  x, u, x_oracle = episode["x"], episode["u"], episode["x_oracle"]
  worst, where = 0.0, 0
  for step in range(x.shape[0]):
    state = x[step, 0]
    for stage in range(u.shape[1]):
      state = furuta_midpoint_np(state, u[step, stage], DT)
      error = float(np.max(np.abs(state - x_oracle[step, stage + 1])))
      if error > worst:
        worst, where = error, step
  assert worst <= PLANT_ROLLOUT_TOL, f"analytic rollout differs by {worst:.3e} at step {where}"

  start = np.array([np.pi, 0.0, 0.0, 0.0])
  torque = np.array([TORQUE_LIMIT])
  coarse, fine = plant_step(start, torque), plant_step(start, torque, substeps=4 * 80)
  np.testing.assert_allclose(coarse, fine, rtol=1e-5, atol=1e-9)
  assert float(np.max(np.abs(coarse - furuta_midpoint_np(start, torque, DT)))) > 0.1, "substepping must matter at this sample time"

  # Both poses of the pendulum are equilibria of the unforced plant, and only one is stable. The
  # inertia matrix is of order 1e-4 here, so inverting it multiplies the 1.2e-16 that `sin(pi)`
  # actually evaluates to by about 1e8 -- hence the tolerance rather than exact zeros.
  for theta in (0.0, np.pi):
    at_rest = np.array([theta, 0.3, 0.0, 0.0])
    np.testing.assert_allclose(furuta_ode_np(at_rest, np.zeros(NU)), np.zeros(NX), rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(plant_step(at_rest, np.zeros(NU)), at_rest, rtol=0.0, atol=1e-12)
  # Gravity accelerates the pendulum towards hanging from anywhere in between, which is what makes
  # `theta = 0` the unstable equilibrium the controller has to reach and `theta = pi` the one it
  # starts from. A sign error in the gravity term would reverse both.
  for theta in (0.01, 0.5 * np.pi, np.pi - 0.01):
    assert furuta_ode_np(np.array([theta, 0.0, 0.0, 0.0]), np.zeros(NU))[2] > 0.0, f"gravity pushes the wrong way at theta={theta:.3f}"


def check_terminal_riccati_weight() -> None:
  """The terminal weight solves the Riccati equation for the linearization it claims to come from.

  `linearize` reads `A` and `B` off `sc.factory.Jac` on the stage residual rather than from an autograd
  pass, so the finite-difference comparison is what keeps that shortcut honest, and the residual is
  what stops a pinned `P` from drifting away from the model it was solved for.
  """
  decoder = Decoder()
  pw = pack_params(decoder, load_decoder_weights(decoder))
  A, B = linearize(decoder, pw)
  step = 1e-6
  for column in range(NX):
    delta = np.zeros(NX)
    delta[column] = step
    expected = (step_np(decoder, pw, delta, np.zeros(NU)) - step_np(decoder, pw, -delta, np.zeros(NU))) / (2.0 * step)
    np.testing.assert_allclose(A[:, column], expected, rtol=1e-6, atol=1e-9)
  expected_b = (step_np(decoder, pw, np.zeros(NX), np.array([step])) - step_np(decoder, pw, np.zeros(NX), np.array([-step]))) / (2.0 * step)
  np.testing.assert_allclose(B[:, 0], expected_b, rtol=1e-6, atol=1e-9)

  P = terminal_P(decoder, pw)
  assert P.shape == (NX, NX)
  np.testing.assert_allclose(P, P.T, rtol=0.0, atol=1e-12)
  assert np.all(np.linalg.eigvalsh(P) > 0.0), np.linalg.eigvalsh(P)
  residual = riccati_residual(P, A, B)
  assert residual < 1e-8, f"Riccati residual {residual:.3e}"


def check_constraint_rows_and_bounds() -> None:
  """The transcribed inequalities and box bounds are the ones section 3.2 specifies.

  The rows are compared against a hand-written NumPy evaluation, so a mis-strided arm-angle gather
  or a slack on the wrong side of a row shows up as a value difference rather than as a shape one.
  """
  horizon = 3
  lower, upper = npmpc_ineq_bounds(horizon)

  type InitialState = Annotated[sc.DenseTensor, sc.TensorType((NX,), diff=False)]

  @sc.function("npmpc_ineq_check")
  def constraints(z: Annotated[sc.VectorXd, n_dec(horizon)], xstart: InitialState) -> Annotated[sc.VectorXd, NX + 2 * (horizon + 1), "g"]:
    rows, _, _ = npmpc_constraint_exprs(z, xstart, horizon)
    return rows

  rng = np.random.default_rng(9)
  z = rng.normal(size=n_dec(horizon))
  xstart = rng.normal(size=NX)
  states = z[: NX * (horizon + 1)].reshape(horizon + 1, NX)
  slack = z[-1]
  expected = np.concatenate([states[0] - xstart, states[:, 1] + slack, states[:, 1] - slack])
  np.testing.assert_allclose(np.asarray(constraints(z, xstart)).reshape(-1), expected, rtol=0.0, atol=1e-14)

  assert as_concrete(constraints).outputs[0].size == NX + 2 * (horizon + 1)
  np.testing.assert_array_equal(lower[:NX], -X0_BAND)
  np.testing.assert_array_equal(upper[:NX], X0_BAND)
  np.testing.assert_array_equal(lower[NX : NX + horizon + 1], -PHI_LIMIT)
  # the sign of the open side matters: `+inf` where `-inf` belongs makes the row infeasible instead
  # of unbounded, so `isinf` alone would not catch a flip
  np.testing.assert_array_equal(upper[NX : NX + horizon + 1], np.inf)
  np.testing.assert_array_equal(lower[NX + horizon + 1 :], -np.inf)
  np.testing.assert_array_equal(upper[NX + horizon + 1 :], PHI_LIMIT)

  box_lower, box_upper = npmpc_bounds(horizon)
  offset = NX * (horizon + 1)
  assert np.all(np.isinf(box_lower[:offset])) and np.all(np.isinf(box_upper[:offset]))
  np.testing.assert_array_equal(box_lower[offset : offset + NU * horizon], -TORQUE_LIMIT)
  np.testing.assert_array_equal(box_upper[offset : offset + NU * horizon], TORQUE_LIMIT)
  assert (box_lower[-1], box_upper[-1]) == (0.0, SLACK_LIMIT)


def _runtime_parameter_cases() -> tuple[Decoder, np.ndarray, tuple[np.ndarray, ...]]:
  decoder = Decoder()
  z, pw = sample_inputs(2, decoder)
  P = np.diag(CostWeights().x_end)
  base = pack_nlp_params(decoder, z[:NX], pw, P)
  changed_dt = pack_nlp_params(decoder, z[:NX], pw, P, dt=1.5 * DT)
  changed_cost = pack_nlp_params(decoder, z[:NX], pw, P, weights=replace(CostWeights(), u=10.0 * CostWeights().u))
  changed_P = pack_nlp_params(decoder, z[:NX], pw, 2.0 * P)
  return decoder, z, (base, changed_dt, changed_cost, changed_P)


def check_runtime_tuning_parameters() -> None:
  """One compiled Function accepts new numerical tuning data without reconstruction."""
  decoder, z, parameters = _runtime_parameter_cases()
  base = parameters[0]
  np.testing.assert_array_equal(base[:NX], z[:NX])
  assert base[NX + decoder.n_pw] == DT
  np.testing.assert_array_equal(base[NX + decoder.n_pw + 1 : NX + decoder.n_pw + 11], [*CostWeights().x, *CostWeights().x_diff, 1.0, 1000.0])
  np.testing.assert_array_equal(base[-NX * NX :].reshape(NX, NX), np.diag(CostWeights().x_end))
  lag = npmpc_lag_function(2, decoder)
  (base_cost, base_eq), (dt_cost, dt_eq), (weight_cost, weight_eq), (P_cost, P_eq) = (lag(z, p) for p in parameters)
  assert not np.allclose(dt_eq, base_eq)
  np.testing.assert_allclose(dt_cost, base_cost, rtol=0.0, atol=1e-12)
  np.testing.assert_allclose(weight_eq, base_eq, rtol=0.0, atol=1e-12)
  np.testing.assert_allclose(P_eq, base_eq, rtol=0.0, atol=1e-12)
  assert not np.allclose(weight_cost, base_cost, rtol=0.0, atol=1e-8)
  assert not np.allclose(P_cost, base_cost, rtol=0.0, atol=1e-8)


def check_casadi_runtime_parameters_match() -> None:
  """CasADi reads the same runtime tuning fields as Scaly for every changed field."""
  import casadi as ca

  from benchmarks.problems.npmpc import _ca_npmpc_joint_parameter_pieces

  decoder, z, parameters = _runtime_parameter_cases()
  scaly = npmpc_lag_function(2, decoder)
  pieces = _ca_npmpc_joint_parameter_pieces(2, decoder, ca.MX)
  casadi = ca.Function("npmpc_runtime_parameters", [pieces["z"], pieces["p"]], [pieces["f"], pieces["h_eq"]])
  for p in parameters:
    scaly_cost, scaly_eq = scaly(z, p)
    casadi_cost, casadi_eq = casadi(z, p)
    np.testing.assert_allclose(np.asarray(casadi_cost), np.asarray(scaly_cost), rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(np.asarray(casadi_eq).reshape(-1), np.asarray(scaly_eq).reshape(-1), rtol=0.0, atol=1e-12)


def check_nlp_uses_an_exact_hessian() -> None:
  """The IPOPT solver really *evaluates* the generated exact Lagrangian Hessian.

  The typed solver builder attaches a Hessian oracle unconditionally, so `descriptor.hess is not None` is true of
  every NLP and on its own proves nothing. The probe verifies that IPOPT calls the oracle: `n_eval_h` counts once per iteration here and
  drops to exactly zero the moment `hessian_approximation` is set to `limited-memory`. The
  sweep derives its Hessian from this formulation.
  """
  horizon, decoder = 4, Decoder()
  pw = pack_params(decoder, load_decoder_weights(decoder))
  P = terminal_P(decoder, pw)
  controller = npmpc_nlp(horizon, decoder)
  assert solver_descriptor(as_concrete(controller.function)).hess is not None
  requested = next(
    (option.text for option in solver_descriptor(as_concrete(controller.function)).runtime_options if option.name == b"hessian_approximation"), None
  )
  assert requested is None, f"the IPOPT solver asks for hessian_approximation={requested!r}"

  start = np.array(HANGING)
  controller(pack_nlp_params(decoder, start, pw, P), x0=initial_guess(start, horizon))
  stats = controller.stats()
  assert stats.iter > 0, "the probe solve did not iterate"
  assert stats.n_eval_h > 0, "IPOPT never evaluated the Lagrangian Hessian, so this solve used a quasi-Newton approximation"


def check_matches_reference_episode() -> None:
  """Solve our NLP after the first step of their released episode and compare against what they applied.

  This is the cross-implementation gate: it validates the model, the cost, the weights, the latent
  code and the terminal matrix against an independent implementation, without depending on plant
  reproducibility, because every solve starts from a state and warm start their run recorded. Three
  things are checked, in increasing strength of claim:

  * their recorded solution satisfies *our* dynamics equalities (measured max 5.4e-6);
  * our solve never lands on a worse objective than theirs, evaluated with our own cost -- measured
    strictly better at every step, by 0.29 to 10.7 on objectives of 1.5 to 170, which says their
    real-time-capped solves stop short rather than that the two objectives disagree;
  * after their own reported settling step, the applied torque agrees to `REFERENCE_CONTROL_TOL`.

  The swing-up window is excluded from the last one on purpose. There the problem admits more than
  one local minimum and the two runs pick different ones: at step 8 their horizon and ours differ by
  2.7 rad/s in pendulum velocity while both remain feasible and ours costs 10.7 less. Loosening the
  tolerance until that passed would have made the gate unable to fail, so the window is reported
  instead, and the first diverging step is named on failure.

  What this gate does **not** establish is the cost weights, and that is worth stating rather than
  implying. Their recorded solutions are feasible but well short of stationary for the problem
  either implementation writes down -- restarting our IPOPT from their step-50 solution moves the
  horizon by 0.46 and drops the objective from 2.11 to 1.52, almost all of it in the tail. The
  applied torque is insensitive to that tail, which is why it agrees so well; it is equally
  insensitive to the arm-angle stage weight, which can be moved from 1.5 to 6.0 without this gate
  noticing. `check_matches_reference_config` is what pins the weights, by reading them out of their
  own configuration file.
  """
  decoder = Decoder()
  pw = pack_params(decoder, load_decoder_weights(decoder))
  P = terminal_P(decoder, pw)
  episode = load_reference_episode()
  horizon = int(episode["horizon_steps"])
  assert horizon == HORIZON and float(episode["dt"]) == DT, (horizon, float(episode["dt"]))
  offset = NX * (horizon + 1)

  eq = npmpc_eq_function(horizon, decoder)
  lag = npmpc_lag_function(horizon, decoder)
  controller = npmpc_nlp(
    horizon,
    decoder,
    options={"print_level": 0, "sb": "yes", "tol": 1e-6, "max_iter": 50, "warm_start_init_point": "yes"},
  )
  for step in range(1, int(episode["steps"])):
    theirs = np.concatenate([episode["x"][step].reshape(-1), episode["u"][step].reshape(-1), np.zeros(1)])
    xstart = step_np(decoder, pw, episode["x0"][step], episode["u0"][step])
    p = pack_nlp_params(decoder, xstart, pw, P)
    feasibility = float(np.max(np.abs(np.asarray(eq(theirs, p)))))
    assert feasibility <= REFERENCE_FEASIBILITY_TOL, f"their step {step} violates our dynamics by {feasibility:.3e}"

    # their warm start, rebuilt: the previous solution's controls shifted, the measurement advanced
    # one step through the learned model, and the shifted controls rolled out from there
    previous = episode["u"][step - 1]
    shifted = np.concatenate([previous[1:], previous[-1:]])
    states = [xstart]
    for stage in range(horizon):
      states.append(step_np(decoder, pw, states[-1], shifted[stage]))
    guess = np.concatenate([np.asarray(states).reshape(-1), shifted.reshape(-1), np.zeros(1)])

    ours, *_ = controller(p, x0=guess)
    stats = controller.stats()
    assert stats.to_solver_status().ok, f"step {step}: {stats.status.name}"
    ours = np.asarray(ours, dtype=np.float64).reshape(-1)
    objective = float(np.asarray(lag(ours, p)[0]))
    gap = objective - float(np.asarray(lag(theirs, p)[0]))
    assert gap <= 1e-6 * (1.0 + abs(objective)), f"step {step}: our objective is {gap:.3e} worse than theirs"
    if step < REFERENCE_SETTLING_STEP:
      continue
    difference = float(np.max(np.abs(ours[offset : offset + NU] - episode["u"][step, 0])))
    assert difference <= REFERENCE_CONTROL_TOL, (
      f"applied torque first diverges from the reference episode at step {step}: |du|={difference:.3e} "
      f"(tolerance {REFERENCE_CONTROL_TOL:.1e}); ours={ours[offset]:+.6f}, theirs={episode['u'][step, 0, 0]:+.6f}, "
      f"objective gap {gap:.3e}, their feasibility {feasibility:.3e}"
    )


def check_initial_guess_reaches_upright() -> None:
  """The cold start interpolates towards the *forward* upright pose, which picks the swing direction.

  Interpolating towards `0` instead of `2 pi` is a one-character change that reverses the swing-up,
  so the direction is worth pinning: the guess has to end at the upright pose the reference
  implementation aims at, with no torque and no slack.
  """
  guess = initial_guess(np.array(HANGING), HORIZON)
  assert guess.shape == (n_dec(HORIZON),)
  states = guess[: NX * (HORIZON + 1)].reshape(HORIZON + 1, NX)
  np.testing.assert_allclose(states[0], [np.pi, 0.0, 0.0, 0.0], rtol=0.0, atol=0.0)
  np.testing.assert_allclose(states[-1], [2.0 * np.pi, 0.0, 0.0, 0.0], rtol=0.0, atol=1e-12)
  assert np.all(np.diff(states[:, 0]) > 0.0), "the cold start must rotate forward, not back"
  np.testing.assert_allclose(guess[NX * (HORIZON + 1) :], 0.0, rtol=0.0, atol=0.0)


# name -> (check, required solver backend, requires CasADi)
CHECKS: dict[str, tuple[Callable[[], None], str | None, bool]] = {
  "dims_and_checkpoint": (check_dims_and_checkpoint, None, False),
  "reference_config": (check_matches_reference_config, None, False),
  "parameter_tail_order": (check_parameter_tail_order, None, False),
  "decoder_rollout": (check_decoder_matches_reference_rollout, None, False),
  "plant_rollout": (check_plant_matches_reference_oracle, None, False),
  "terminal_riccati": (check_terminal_riccati_weight, None, False),
  "constraint_rows": (check_constraint_rows_and_bounds, None, False),
  "runtime_tuning_parameters": (check_runtime_tuning_parameters, None, False),
  "casadi_runtime_parameters": (check_casadi_runtime_parameters_match, None, True),
  "initial_guess": (check_initial_guess_reaches_upright, None, False),
  "exact_hessian": (check_nlp_uses_an_exact_hessian, "ipopt", False),
  "reference_episode": (check_matches_reference_episode, "ipopt", False),
}
