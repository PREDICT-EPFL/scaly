"""Formulation correctness gates for the unbumpercars HCBF filter problem.

These are properties of *this benchmark problem* — the agreement between the Scaly
and CasADi oracles, the ordering of the parameter tail, the pair barrier's relative
degree, and the exact-Hessian path over seeded synthetic states. They run before any timing is recorded, via
``benchmarks/run.py smoke``.

They deliberately do **not** live in ``tests/``: per `AGENTS.md`, the pytest suite
covers Scaly's core and must not depend on a benchmark problem. The sparse Lagrangian
Hessian and CasADi-differential behaviours these lean on have self-contained
reproductions in ``tests/ad/test_sparsity.py`` and
``tests/function/test_factory.py``.
"""

from __future__ import annotations

from collections.abc import Callable
from itertools import product

from scaly.function.concrete import ConcreteFunction
from scaly.function.model import as_concrete
import scaly as sc
from scaly.solvers.graph import solver_descriptor
import numpy as np
from scipy import sparse

from benchmarks.problems.unbumpercars.common import (
  DT_VF_DEADZONE,
  CarPhysics,
  ClosedLoopConfig,
  DTMLPWeights,
  FilterConfig,
  HCBFConfig,
  NCTRL,
  NSTATE,
  N_PHYSICS,
  N_PW_DT,
  dt_mlp_step_np,
  dt_mlp_step_smooth_np,
  load_ct_full_weights,
  load_dt_mlp_weights,
  pair_b_np,
  pose_rk4_np,
  rk4_step_np,
  sample_initial_states,
  wall_b_np,
  wall_h_np,
)


def check_oracle_matches_casadi() -> None:
  """Scaly and CasADi build the same cost and constraint rows for the same filter, either model."""
  from benchmarks.problems.unbumpercars.nlp import CasadiDTCBFSafetyFilter, build_scaly_oracle

  for model, ncars, arena in product(("ct", "dt"), (1, 4), (False, True)):
    loop_cfg = ClosedLoopConfig(ncars=ncars, arena_avoidance=arena)
    filt_cfg = FilterConfig(model=model)
    weights = load_dt_mlp_weights() if model == "dt" else load_ct_full_weights()
    oracle = build_scaly_oracle(loop_cfg, filt_cfg)
    assert oracle.inputs is not None
    ca_filt = CasadiDTCBFSafetyFilter(loop_cfg, filt_cfg, weights)
    rng = np.random.default_rng(3)
    bar_x = sample_initial_states(loop_cfg).reshape(-1)
    u_des = rng.uniform(-0.5, 0.5, 2 * loop_cfg.ncars)
    slack = rng.uniform(0.0, 0.05, loop_cfg.n_slack)
    z = np.concatenate([np.clip(u_des + rng.normal(scale=0.1, size=u_des.size), -1.0, 1.0), slack])
    physics, dt = loop_cfg.physics.array(), np.array([loop_cfg.dt])
    p = np.concatenate([bar_x, u_des, weights.packed, physics, dt])

    cost_al, g_al = oracle(z, bar_x, u_des, weights.packed, physics, dt)
    np.testing.assert_allclose(np.asarray(cost_al).reshape(-1), np.asarray(ca_filt.cost_fn(z, p)).reshape(-1), rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(np.asarray(g_al).reshape(-1), np.asarray(ca_filt.g_fn(z, p)).reshape(-1), rtol=1e-9, atol=1e-9)
    assert np.asarray(g_al).size == loop_cfg.n_slack
    if loop_cfg.n_pairs:
      assert ca_filt.hess_fn is not None
      args = (z, bar_x, u_des, weights.packed, physics, dt)
      for spec, reference in (
        (sc.factory.SpJac("g", "z"), np.asarray(ca_filt.jac_fn(z, p))),
        (sc.factory.SpHess("gamma", "z"), np.asarray(ca_filt.hess_fn(z, p, 0.0, np.arange(1.0, loop_cfg.n_slack + 1)))),
      ):
        is_hess = isinstance(spec, sc.factory.SpHess)
        derivative = oracle.factory("pair_derivative", [*oracle.inputs.names, *(["lam:g"] if is_hess else [])], [spec], aux={"gamma": ["g"]})
        values = derivative(*(*args, np.arange(1.0, loop_cfg.n_slack + 1)) if is_hess else args)
        np.testing.assert_allclose(sparse.coo_array(values).toarray(), reference, rtol=1e-8, atol=1e-9)


def check_pair_jac_codegen_growth() -> None:
  """Mapped pair and wall rows stay retained in the Jacobian and exact Hessian."""
  from scaly.codegen.aot import render_c_module, render_c_source
  from scaly.ir.program import ProgramOp, walk_program
  from scaly.passes.range import main_proc
  from benchmarks.problems.unbumpercars.nlp import build_scaly_oracle

  lines = []
  hess_lines = []
  hess_families = []
  for ncars in (2, 4, 8):
    loop_cfg = ClosedLoopConfig(ncars=ncars)
    oracle = build_scaly_oracle(loop_cfg, FilterConfig())
    assert oracle.inputs is not None
    jac = oracle.factory("pair_jac", list(oracle.inputs.names), [sc.factory.SpJac("g", "z")])
    lines.append(len(render_c_source(jac).splitlines()))
    if ncars < 4:
      continue
    hess = oracle.factory(
      "row_hess",
      [*oracle.inputs.names, "lam:cost", "lam:g"],
      [sc.factory.SpHess("gamma", "z")],
      aux={"gamma": ["cost", "g"]},
    )
    # Range IR inlines the row helpers, so each family is a loop over the cars or the pairs.
    # The car loops include the dynamics, so the source-line bound below is what catches unrolled wall rows.
    module = render_c_module(hess)
    hess_lines.append(len(module.body.splitlines()))
    family_of = {ncars: "car", loop_cfg.n_pairs: "pair"}
    families = []
    for node in walk_program(main_proc(module.program)):
      if node.op != ProgramOp.FOR:
        continue
      if node.attrs.get("vector_mapped"):
        trips = int(node.attrs["vector_count"])
      elif node.args[0].attrs.get("mapped"):
        trips = int(node.args[0].args[1].attrs["value"])
      else:
        continue
      # Storage for every car scales with C, so compare the loop and buffer counts, not the shapes.
      body = list(walk_program(node))[1:]
      families.append(
        (family_of.get(trips, str(trips)), sum(item.op == ProgramOp.FOR for item in body), sum(item.op == ProgramOp.BUFFER for item in body))
      )
    assert {"pair", "car"} <= {family for family, _, _ in families}, f"exact Hessian lost a mapped row family at C={ncars}: {families}"
    hess_families.append(sorted(families))
  assert lines[-1] - lines[-2] < 100, f"Jacobian source lines grew with a row family for C=2,4,8: {lines}"
  assert hess_lines[1] - hess_lines[0] < 100, f"exact Hessian source lines grew with a row family for C=4,8: {hess_lines}"
  assert hess_families[0] == hess_families[1], f"exact Hessian pair and car loops changed between C=4 and C=8: {hess_families}"


def check_parameter_tail_order() -> None:
  """An independent NumPy reference with a distinct value per physics entry pins the p-tail order."""
  from benchmarks.problems.unbumpercars.nlp import build_scaly_oracle

  physics = CarPhysics(lf=0.9, lr=1.3, max_delta=0.7, steering_time_constant=0.45, x_min=-3.0, x_max=11.0, y_min=1.0, y_max=17.0)
  loop_cfg = ClosedLoopConfig(ncars=2, physics=physics, dt=0.17)
  weights = load_ct_full_weights()
  oracle = build_scaly_oracle(loop_cfg, FilterConfig(model="ct"))

  rng = np.random.default_rng(9)
  states = sample_initial_states(loop_cfg)
  u = rng.uniform(-0.8, 0.8, (2, 2))
  slack = rng.uniform(0.01, 0.05, loop_cfg.n_slack)
  z = np.concatenate([u.reshape(-1), slack])
  _, g_al = oracle(z, states.reshape(-1), np.zeros(4), weights.packed, physics.array(), np.array([loop_cfg.dt]))

  # rk4_step_np's theta wrap is a no-op here: the barriers read theta only through
  # sin/cos, and the wall rows through pose and world velocity.
  nxt = np.stack([rk4_step_np(states[i], u[i], loop_cfg.dt, weights, physics) for i in range(2)])
  rows = [pair_b_np(nxt[0], nxt[1], loop_cfg) - (1.0 - loop_cfg.pair_gamma) * pair_b_np(states[0], states[1], loop_cfg)]
  for i in range(2):
    for b_next, b_cur in zip(wall_b_np(nxt[i], loop_cfg), wall_b_np(states[i], loop_cfg), strict=True):
      rows.append(b_next - (1.0 - loop_cfg.wall_gamma) * b_cur)
  np.testing.assert_allclose(np.asarray(g_al).reshape(-1), np.array(rows) + slack, rtol=1e-9, atol=1e-9)


def check_pair_barrier_is_order_one() -> None:
  """One step of the discrete model moves the pair barrier, and braking is what moves it up.

  This is the property the whole formulation rests on: at dt = 0.1 the position
  barrier it replaced barely responds to the input within one step, so the filter had
  no authority over it; the hyperbolic barrier constrains closing speed and does.
  The second assertion pins the envelope's meaning — closing head-on at 2 m/s with
  0.72 m of clearance is not stoppable, so the barrier must be negative there.
  """
  loop_cfg = ClosedLoopConfig(ncars=2)
  weights = load_ct_full_weights()
  head_on = (
    np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
    np.array([3.0, 0.0, np.pi, 1.0, 0.0, 0.0, 0.0]),
  )

  def after(u: list[float]) -> float:
    nxt = [rk4_step_np(x, np.array(u), loop_cfg.dt, weights, loop_cfg.physics) for x in head_on]
    return pair_b_np(nxt[0], nxt[1], loop_cfg)

  assert after([-1.0, 0.0]) - after([1.0, 0.0]) > 0.1, "braking must buy at least 0.1 m/s of closing speed in one step"
  assert pair_b_np(*head_on, loop_cfg) < 0.0
  # a larger braking envelope claims more stopping authority, so the same state looks safer
  bolder = ClosedLoopConfig(ncars=2, hcbf=HCBFConfig(envelope_c=2.0 * loop_cfg.hcbf.envelope_c))
  assert pair_b_np(*head_on, bolder) > pair_b_np(*head_on, loop_cfg)


def check_velocity_wall_barrier_has_control_authority() -> None:
  """The velocity-based wall barrier responds to control and keeps a car inside the arena."""
  from benchmarks.problems.unbumpercars.nlp import build_scaly_nlp, build_scaly_oracle

  loop_cfg = ClosedLoopConfig(ncars=1)
  filt_cfg = FilterConfig()
  weights = load_dt_mlp_weights()
  probe = np.array([13.0, 7.5, 0.0, 0.8, 0.0, 0.0, 0.0])
  brake = dt_mlp_step_smooth_np(probe, np.array([-1.0, 0.0]), loop_cfg.dt, weights, loop_cfg.physics)
  throttle = dt_mlp_step_smooth_np(probe, np.array([1.0, 0.0]), loop_cfg.dt, weights, loop_cfg.physics)
  assert wall_b_np(brake, loop_cfg)[1] - wall_b_np(throttle, loop_cfg)[1] > 0.1

  solve = build_scaly_nlp(
    loop_cfg,
    filt_cfg,
    options={"print_level": 0, "sb": "yes", "tol": 1e-6, "max_iter": 300, "warm_start_init_point": "yes", "hessian_approximation": "limited-memory"},
  )
  oracle = build_scaly_oracle(loop_cfg, filt_cfg)
  state = sample_initial_states(loop_cfg)[0]
  desired = np.array([loop_cfg.nominal_speed, 0.0])
  warm = ((desired, np.zeros(loop_cfg.n_slack)), (np.zeros(NCTRL), np.zeros(loop_cfg.n_slack)), np.zeros(0), np.zeros(loop_cfg.n_slack))
  min_clearance = float("inf")
  max_override = 0.0
  for _ in range(150):
    params = (state, desired, weights.packed, loop_cfg.physics.array(), np.array([loop_cfg.dt]))
    warm = solve(params, warm=warm)
    control, slack = warm[0]
    _, constraints = oracle(np.concatenate([control, slack]), *params)
    assert np.all(np.isfinite(warm[0][0])) and np.all(np.isfinite(slack))
    assert solve.stats().to_solver_status().ok and np.min(constraints) >= -1e-6, solve.stats()
    safe = np.clip(control, -1.0, 1.0)
    max_override = max(max_override, float(np.max(np.abs(safe - desired))))
    state = dt_mlp_step_np(state, safe, loop_cfg.dt, weights, loop_cfg.physics)
    min_clearance = min(min_clearance, min(wall_h_np(state, loop_cfg)))

  assert max_override > 0.1, "the wall barrier never materially changed the requested control"
  assert min_clearance > -0.01, f"the car escaped {abs(min_clearance):.3f} m past the wall margin"


def check_dt_plant_pieces() -> None:
  """The plant's three pieces stay separate: analytic pose, learned velocity, first-order steering.

  Only the middle piece is learned, so perturbing the network must leave the pose rows
  bit-identical — the pose is integrated with the velocity held over the step, not with the
  network's prediction. The steering row is the checkpoint's own actuator at ``tau``; the
  continuous-time model's ``3 tau`` would give a third of the motion.
  """
  physics = CarPhysics()
  weights = load_dt_mlp_weights()
  dt = 0.1
  rng = np.random.default_rng(11)
  state = np.array([1.0, 2.0, 0.4, 0.9, 0.12, -0.05, 0.3])
  u = np.array([0.3, -0.6])

  nxt = dt_mlp_step_np(state, u, dt, weights, physics)
  bumped = DTMLPWeights(
    weights.path,
    weights.x_scale,
    *(np.asarray(w) + rng.normal(scale=0.1, size=np.shape(w)) for w in (weights.w0, weights.b0, weights.w1, weights.b1, weights.w2, weights.b2)),
  )
  perturbed = dt_mlp_step_np(state, u, dt, bumped, physics)
  np.testing.assert_array_equal(perturbed[:3], nxt[:3])
  assert np.abs(perturbed[3:6] - nxt[3:6]).max() > 1e-3, "the perturbation must actually move the learned rows"
  np.testing.assert_allclose(nxt[:3], pose_rk4_np(state, dt, physics), rtol=0.0, atol=0.0)

  delta_ref = u[1] * physics.max_delta
  expected_delta = state[6] + dt * (delta_ref - state[6]) / physics.steering_time_constant
  np.testing.assert_allclose(nxt[6], expected_delta, rtol=1e-12)
  assert abs(nxt[6] - state[6]) > 2.0 * abs(dt * (delta_ref - state[6]) / (3.0 * physics.steering_time_constant)), "actuator must be the fast one"


def check_dt_plant_control_order() -> None:
  """The network's two controls are fed in the opposite order to ours, and the deadzone bites.

  Under the correct order full throttle beats full brake by >0.05 m/s of next-step speed at
  every speed in range. Swapping the pair leaves under 0.035 m/s and flips sign at the top of
  the range, which is how the ordering was recovered in the first place.
  """
  physics = CarPhysics()
  weights = load_dt_mlp_weights()
  dt = 0.1
  for vf in (0.05, 0.25, 0.5, 1.0, 1.5, 2.0):
    state = np.array([0.0, 0.0, 0.0, vf, 0.0, 0.0, 0.0])
    throttle = dt_mlp_step_np(state, np.array([1.0, 0.0]), dt, weights, physics)[3]
    brake = dt_mlp_step_np(state, np.array([-1.0, 0.0]), dt, weights, physics)[3]
    assert throttle - brake > 0.05, f"at vf={vf} the throttle/brake authority is {throttle - brake:.4f}, too small to be the right control order"

  creeping = np.array([0.0, 0.0, 0.0, 0.5 * DT_VF_DEADZONE, 0.0, 0.0, 0.0])
  assert dt_mlp_step_np(creeping, np.array([-1.0, 0.0]), dt, weights, physics)[3] == 0.0


def check_dt_filter_model_matches_numpy() -> None:
  """Both symbolic DT prediction paths reproduce `dt_mlp_step_smooth_np`, row for row.

  This is the gate on the filter's *model*, independent of the barrier wrapped around it: the
  constraint rows only ever see the step's output, so if the step is right and the barrier is
  gated separately, the oracle is right. It also pins the two departures from the plant — the
  smoothed ReLU and the dropped deadzone — by checking the filter against a reference that has
  them and the plant against one that does not (`dt_plant_pieces`).
  """
  from benchmarks.problems.unbumpercars.nlp import CasadiDTCBFSafetyFilter, scaly_dt_mlp_step_fn

  physics = CarPhysics()
  weights = load_dt_mlp_weights()
  filt_cfg = FilterConfig(model="dt")
  loop_cfg = ClosedLoopConfig(ncars=2, dt=0.1)
  ca_filt = CasadiDTCBFSafetyFilter(loop_cfg, filt_cfg, weights)
  ca = ca_filt.ca
  x_sym, u_sym = ca.MX.sym("x", NSTATE), ca.MX.sym("u", 2)
  pw_sym, ph_sym, dt_sym = ca.MX.sym("pw", weights.packed.size), ca.MX.sym("ph", 8), ca.MX.sym("dt")
  ca_step = ca.Function("dt_step", [x_sym, u_sym, pw_sym, ph_sym, dt_sym], [ca_filt._dt_step(x_sym, u_sym, pw_sym, ph_sym, dt_sym)])

  rng = np.random.default_rng(5)
  pw, ph = weights.packed, physics.array()
  for _ in range(12):
    state = np.concatenate(
      [rng.uniform(2.0, 13.0, 2), rng.uniform(-np.pi, np.pi, 1), rng.uniform(0.0, 2.0, 1), rng.normal(0.0, 0.3, 2), rng.uniform(-2.0, 2.0, 1)]
    )
    u = rng.uniform(-1.0, 1.0, 2)
    want = dt_mlp_step_smooth_np(state, u, loop_cfg.dt, weights, physics)
    got_ca = np.asarray(ca_step(state, u, pw, ph, loop_cfg.dt), dtype=np.float64).reshape(-1)
    got_al = np.asarray(scaly_dt_mlp_step_fn(state, u, pw, ph, np.array([loop_cfg.dt])), dtype=np.float64).reshape(-1)
    np.testing.assert_allclose(got_ca, want, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(got_al, want, rtol=1e-10, atol=1e-10)
    # The smoothing is an approximation of the plant, not a rewrite of it. Its pose rows are the
    # plant's exactly, and its velocity rows are within 3 mm/s — except where the plant's dropped
    # deadzone fires, which is the one place the two models genuinely disagree: with vf near zero
    # under hard braking the network extrapolates negative and the plant clamps to a standstill.
    plant = dt_mlp_step_np(state, u, loop_cfg.dt, weights, physics)
    np.testing.assert_allclose(want[:3], plant[:3], rtol=0.0, atol=1e-15)
    if plant[3] > 0.0:
      assert np.abs(want[3:] - plant[3:]).max() < 3e-3, f"smoothing moved the velocity block by {np.abs(want[3:] - plant[3:]).max():.4f}"
    else:
      assert want[3] < DT_VF_DEADZONE, "the deadzone fired in the plant, so the filter's vf must be the small value it clamped"


def check_exact_hess_matches_casadi() -> None:
  """The sweep's exact Lagrangian Hessian matches CasADi on its deterministic inputs."""
  from benchmarks.harness.sweep import _unbumpercars_hessian_inputs
  from benchmarks.problems.unbumpercars.nlp import build_scaly_nlp

  cfg = ClosedLoopConfig(ncars=2)
  hess = solver_descriptor(as_concrete(build_scaly_nlp(cfg, FilterConfig()).function)).hess
  assert isinstance(hess, ConcreteFunction)
  pieces, expected = _unbumpercars_hessian_inputs(cfg.ncars)
  params = tuple(pieces[key] for key in ("bar_x", "u_des", "pw", "physics", "dt"))
  actual = hess(pieces["z"], params, (pieces["lam_f"], pieces["lam_g"]))
  np.testing.assert_allclose(actual.data, expected.reshape(actual.shape)[actual.coords], rtol=1e-8)


def check_synthetic_hessian_inputs_at_range() -> None:
  """The C=16 and C=32 kernels have finite inputs without collision-free placement."""
  from benchmarks.harness.sweep import _unbumpercars_hessian_inputs

  for size in (16, 32):
    pieces, expected = _unbumpercars_hessian_inputs(size)
    assert pieces["bar_x"].shape == (NSTATE * size,)
    assert np.all(np.isfinite(expected)) and np.any(expected != 0.0)


def check_hessian_kernel_abi() -> None:
  """Both generators expose the exact Hessian and its input layout to the sweep."""
  from tempfile import TemporaryDirectory
  from pathlib import Path

  from benchmarks.harness.sweep import PROBLEMS

  problem = PROBLEMS["unbumpercars"]

  cfg = ClosedLoopConfig(ncars=2)
  with TemporaryDirectory() as directory:
    root = Path(directory)
    for backend in ("scaly", "casadi_sx", "casadi_mx"):
      output = root / backend
      output.mkdir()
      info = problem.build(cfg.ncars, backend, output, transform=False)
      if backend == "scaly":
        assert info["layout"] == "lower"
      else:
        assert info["symbol"] == "nlp_hess_l"
        assert [(name, type_.storage_size) for name, type_ in info["inputs"]] == [
          ("x", NCTRL * cfg.ncars + cfg.n_slack),
          ("p", NSTATE * cfg.ncars + NCTRL * cfg.ncars + N_PW_DT + N_PHYSICS + 1),
          ("lam_f", 1),
          ("lam_g", cfg.n_slack),
        ]
        assert info["output_index"] == 0 and info["requested_output_indices"] == (0,)
        assert info["layout"] == "upper"
      problem.sample(cfg.ncars, info)


def check_typed_problem_keeps_hessian_in_place() -> None:
  """The typed problem preserves bounded scalar Hessian source and workspace sizes."""
  from scaly.codegen import render_c_module

  from benchmarks.problems.unbumpercars.common import ClosedLoopConfig, FilterConfig
  from benchmarks.problems.unbumpercars.nlp import build_scaly_nlp

  hessian = solver_descriptor(as_concrete(build_scaly_nlp(ClosedLoopConfig(ncars=2), FilterConfig(model="dt")).function)).hess
  assert isinstance(hessian, ConcreteFunction)
  module = render_c_module(hessian, vector_width=1)

  # Scalar lowering isolates CALL boundaries from vector helper code and lane staging.
  # These budgets catch a CALL boundary materializing batched-JVP seed tables.
  assert len(module.body.encode()) < 200_000
  assert module.workspace_size < 100_000


def check_c32_assembly_index_tables_are_narrow() -> None:
  """The C=32 Hessian assembly loops, over 3,379 and 3,441 positions, read their 24 index tables at the width the entries need."""
  from scaly.ir.program import ProgramOp, walk_program
  from scaly.passes.range import lower_function

  from benchmarks.problems.unbumpercars.nlp import build_scaly_nlp

  hessian = solver_descriptor(as_concrete(build_scaly_nlp(ClosedLoopConfig(ncars=32), FilterConfig(model="dt")).function)).hess
  assert isinstance(hessian, ConcreteFunction)
  program = lower_function(hessian, vector_width="auto")
  tables = {n.attrs["name"]: n for n in walk_program(program) if n.op == ProgramOp.BUFFER and n.attrs.get("index_table")}
  # A vectorized loop records its trip count; a scalar one has it as the stop of its range.
  assembly = [
    n
    for n in walk_program(program)
    if n.op == ProgramOp.FOR and (n.attrs.get("vector_count") or n.args[0].args[1].attrs.get("value")) in (3379, 3441)
  ]
  read = {v.attrs["buffer"] for loop in assembly for v in walk_program(loop) if v.op == ProgramOp.VIEW and v.attrs["buffer"] in tables}
  size = sum(len(tables[name].attrs["values"]) * tables[name].dtype.itemsize for name in read)
  assert len(read) == 24 and size <= 204_600, f"{len(read)} assembly tables take {size} bytes"


# name -> (check, required solver backend, requires CasADi)
CHECKS: dict[str, tuple[Callable[[], None], str | None, bool]] = {
  "typed_hessian_in_place": (check_typed_problem_keeps_hessian_in_place, None, False),
  "oracle_matches_casadi": (check_oracle_matches_casadi, None, True),
  "pair_jac_codegen_growth": (check_pair_jac_codegen_growth, None, False),
  "parameter_tail_order": (check_parameter_tail_order, None, False),
  "pair_barrier_is_order_one": (check_pair_barrier_is_order_one, None, False),
  "velocity_wall_barrier_has_control_authority": (check_velocity_wall_barrier_has_control_authority, "ipopt", False),
  "dt_plant_pieces": (check_dt_plant_pieces, None, False),
  "dt_plant_control_order": (check_dt_plant_control_order, None, False),
  "dt_filter_model_matches_numpy": (check_dt_filter_model_matches_numpy, None, True),
  "exact_hess": (check_exact_hess_matches_casadi, None, True),
  "hessian_kernel_abi": (check_hessian_kernel_abi, None, True),
  "synthetic_hessian_inputs_at_range": (check_synthetic_hessian_inputs_at_range, None, True),
  "c32_assembly_index_tables": (check_c32_assembly_index_tables_are_narrow, None, False),
}
