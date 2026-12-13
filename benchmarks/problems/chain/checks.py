"""Formulation correctness gates for the chain-of-masses problem.

These are properties of *this benchmark problem* — its dimensions, the RK4 plant,
and the equality-constraint Jacobian against both CasADi and a dense reference. They run before any timing is recorded, via
``benchmarks/run.py smoke``.

They deliberately do **not** live in ``tests/``: per `AGENTS.md`, the pytest suite
covers Scaly's core and must not depend on a benchmark problem. The IR/AD/codegen
behaviours these touch have self-contained reproductions in
``tests/integration/test_stage_transcription.py`` and ``tests/ad/test_sparsity.py``,
so this problem can be retired without dropping compiler coverage.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from scaly.function.model import as_concrete
from scaly.function.concrete import ConcreteFunction
import scaly as sc
from scaly.ir.program import ProgramOp, walk_program
from scaly.passes.range import lower_function, main_proc
from scaly.solvers.graph import solver_descriptor
from benchmarks.problems.chain import (
  END_REF,
  HORIZON,
  N_PARAMS,
  NU,
  _eq_stage_fn,
  ChainParams,
  ca_chain_eq_jac,
  ca_chain_nlpsol,
  chain_eq_function,
  chain_eq_jac_dense_reference,
  chain_nlp,
  chain_objective_fn,
  chain_ocp,
  chain_step_fn,
  initial_state,
  n_dec,
  n_param,
  n_state,
  rk4_step_np,
  sample_inputs,
)


def check_dims_and_rk4() -> None:
  """Generated step function reproduces the NumPy RK4 plant at the declared dimensions."""
  assert n_state(5) == 21, n_state(5)
  params = ChainParams()
  rng = np.random.default_rng(3)
  for n_masses in (3, 5):
    x = initial_state(n_masses) + rng.normal(scale=0.02, size=n_state(n_masses))
    u = rng.normal(scale=0.1, size=NU)
    actual = chain_step_fn(n_masses)(x, u, *[np.array([value]) for value in params.array()])
    np.testing.assert_allclose(actual, rk4_step_np(x, u, params), rtol=1e-10, atol=1e-10)


def check_stage_layout() -> None:
  """Detection recovers the chain states, controls and original equality rows."""
  for n_masses, horizon in ((3, 1), (5, 3)):
    nx = n_state(n_masses)
    layout = solver_descriptor(as_concrete(chain_nlp(n_masses, horizon).function)).stage_layout
    assert layout.N == horizon
    assert layout.nx == (nx,) * (horizon + 1)
    assert layout.nu == (NU,) * horizon + (0,)
    assert layout.dynamics == tuple(tuple(range(nx * (k + 1), nx * (k + 2))) for k in range(horizon))
    assert layout.eq == (tuple(range(nx)),) + ((),) * horizon
    assert layout.ineq == ((),) * (horizon + 1)


def check_eq_jacobian_matches_casadi_and_dense_reference() -> None:
  """Dense and sparse equality Jacobians agree with CasADi and with the dense reference."""
  for n_masses, horizon in ((3, 2), (5, 3)):
    fn = chain_eq_function(n_masses, horizon)
    dense = fn.factory(f"chain_dense_M{n_masses}_N{horizon}", ["z", "p"], [sc.factory.Jac("eq", "z")])
    sparse = solver_descriptor(as_concrete(chain_nlp(n_masses, horizon).function)).jac
    assert isinstance(sparse, ConcreteFunction)
    ca_dense = ca_chain_eq_jac(n_masses, horizon)
    zv, pv = sample_inputs(n_masses, horizon, seed=11)

    actual = np.asarray(dense(zv, pv))
    np.testing.assert_allclose(actual, np.asarray(ca_dense(zv, pv)), rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(chain_eq_jac_dense_reference(n_masses, horizon, zv, pv), actual, rtol=1e-10, atol=1e-10)

    compact = sparse(zv, pv)
    np.testing.assert_allclose(compact.toarray(), actual, rtol=1e-10, atol=1e-10)
    assert compact.nnz < actual.size, (compact.nnz, actual.size)


def check_nlp_objective_matches_casadi() -> None:
  """Scaly/IPOPT and CasADi/IPOPT reach the same optimal objective from the same start."""
  n_masses, horizon = 3, 10
  nx, nz = n_state(n_masses), n_state(n_masses) + NU
  zv, pv = sample_inputs(n_masses, horizon, seed=0)
  base = initial_state(n_masses)
  for i in range(horizon):
    zv[i * nz : i * nz + nx] = base
    zv[i * nz + nx : (i + 1) * nz] = 0.0
  zv[horizon * nz :] = base

  generated = chain_nlp(n_masses, horizon)
  assert solver_descriptor(as_concrete(generated.function)).hess is not None
  assert not any(
    option.name == b"hessian_approximation" and option.text == b"limited-memory"
    for option in solver_descriptor(as_concrete(generated.function)).runtime_options
  )
  generated(pv, x0=zv)
  stats = generated.stats()
  assert stats is not None and stats.to_solver_status().ok and stats.iter > 0

  lb, ub = np.full(n_dec(n_masses, horizon), -np.inf), np.full(n_dec(n_masses, horizon), np.inf)
  for i in range(horizon):
    lb[i * nz + nx : (i + 1) * nz] = -1.0
    ub[i * nz + nx : (i + 1) * nz] = 1.0
  ca_solver = ca_chain_nlpsol(n_masses, horizon)
  ca_out = ca_solver(x0=zv, p=pv, lbg=0.0, ubg=0.0, lbx=lb, ubx=ub)
  assert ca_solver.stats()["success"]
  np.testing.assert_allclose(stats.obj, float(ca_out["f"]), rtol=1e-6)


def check_builder_matches_hand_written() -> None:
  """The chain stated with ``sc.DiscreteOCP`` solves to the hand-written problem's solution, through
  the same IPOPT and SQP iterations."""
  n_masses, horizon = 3, 10
  nx, nz = n_state(n_masses), n_state(n_masses) + NU
  zv, pv = sample_inputs(n_masses, horizon, seed=0)
  ocp = chain_ocp(n_masses, horizon)
  assert ocp.problem().params.names == ("initial_state", "mass", "spring_d", "rest_len", "gravity", "dt")
  params = (pv[:nx], *(pv[i : i + 1] for i in range(nx, nx + N_PARAMS)))
  guess = (zv[: horizon * nz].reshape(horizon, nz), zv[horizon * nz :])
  for solver in ("ipopt", "sqp"):
    hand = chain_nlp(n_masses, horizon, solver=solver)
    expected, *_ = hand(pv, x0=zv)
    expected_stats = hand.stats()
    builder = sc.solver(ocp.problem(), solver, options={"max_iter": 80, "tol": 1e-6} if solver == "sqp" else None)
    (z, x_last), *_ = builder(params, x0=guess)
    stats = builder.stats()
    assert expected_stats.to_solver_status().ok and stats.to_solver_status().ok, (solver, expected_stats.status, stats.status)
    assert stats.iter == expected_stats.iter, (solver, stats.iter, expected_stats.iter)
    np.testing.assert_allclose(np.concatenate([z.ravel(), x_last]), expected, rtol=1e-8, atol=1e-7, err_msg=solver)  # SQP stops at 1e-6


def check_fatrop_matches_ipopt() -> None:
  """Whole-problem Fatrop and IPOPT reach the same chain solution to 1e-8."""
  n_masses, horizon = 3, 10
  guess = np.tile(np.concatenate([initial_state(n_masses), np.zeros(NU)]), horizon + 1)[: n_dec(n_masses, horizon)]
  _, params = sample_inputs(n_masses, horizon)
  solutions = []
  for backend in ("fatrop", "ipopt"):
    solve = chain_nlp(n_masses, horizon, solver=backend, options={"tol": 1e-11})
    solutions.append(solve(params, x0=guess)[0])
    assert solve.stats().to_solver_status().ok, solve.stats()
  np.testing.assert_allclose(*solutions, rtol=0, atol=1e-8)


def check_fatrop_stage_functions() -> None:
  """Both Fatrop paths take the same iterations on the builder's chain."""
  ocp = chain_ocp(3, 10)
  start = initial_state(3)
  params = (start, *(np.array([value]) for value in ChainParams(dt=0.1).array()))
  guess = ocp.pack(start, 0.0)
  results, iterations = [], []
  for problem in (ocp.problem(), ocp.stage_problem()):
    solve = sc.solver(problem, "fatrop", options={"tol": 1e-10})
    variables, *_ = solve(params, x0=guess)
    assert solve.stats().to_solver_status().ok, solve.stats()
    results.append(np.concatenate([variables[0].ravel(), variables[1]]))
    iterations.append(solve.stats().iter)
  np.testing.assert_allclose(*results, rtol=0, atol=1e-8)
  assert iterations[0] == iterations[1], iterations


def check_one_reference_for_every_end_mass_term() -> None:
  """Stage and terminal costs track the same end-mass reference, and only that reference.

  This is the deliberate deviation from laopt, whose expanded stage and terminal terms imply two
  different targets (`x = 3.0` and `x = 0.75`), so it is worth pinning: put every end mass on
  ``END_REF`` at rest with zero control, and the objective's gradient must vanish in every
  end-mass block — a stage weight that disagreed with the terminal one would show up here.
  """
  n_masses, horizon = 5, 4
  nz = n_state(n_masses) + NU
  end = 3 * (n_masses - 2)
  grad = chain_objective_fn(n_masses, horizon).factory(f"chain_obj_grad_M{n_masses}_N{horizon}", ["z"], [sc.factory.Grad("f", "z")])

  z = np.zeros(n_dec(n_masses, horizon))
  for stage in range(horizon + 1):
    z[stage * nz + end : stage * nz + end + 3] = END_REF
  actual = np.asarray(grad(z)).reshape(-1)

  np.testing.assert_allclose(actual, np.zeros_like(actual), rtol=0.0, atol=1e-12)
  # and the reference really is the only stationary point: moving one end mass off it costs
  for offset in (np.array([0.1, 0.0, 0.0]), np.array([0.0, -0.2, 0.0]), np.array([0.0, 0.0, 0.3])):
    moved = z.copy()
    moved[end : end + 3] += offset
    assert np.any(np.abs(np.asarray(grad(moved)).reshape(-1)) > 1e-9), offset


def check_casadi_sweep_transforms_by_default() -> None:
  """The default sweep transforms the chain kernel without changing its values."""
  import tempfile
  from pathlib import Path

  from benchmarks.harness.sweep import build_kernel

  with tempfile.TemporaryDirectory() as directory:
    tmp_path = Path(directory)
    original = build_kernel("chain", 3, "casadi_sx", tmp_path, casadi_transform=False)["callable"]
    transformed = build_kernel("chain", 3, "casadi_sx", tmp_path)["callable"]
    assert transformed.serialize() == original.transform({}).serialize()
    assert transformed.n_instructions() < original.n_instructions()
    values = [np.full(original.size_in(i), 0.4 + i) for i in range(original.n_in())]
    for expected, actual in zip(original.call(values), transformed.call(values), strict=True):
      np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def check_hinted_stage_selects_hessian_procedure() -> None:
  """A ``.scalar()`` hint on the stage output makes the Lagrangian Hessian's stage straight-line code at M=3."""
  n_masses = 3
  nx, nz = n_state(n_masses), n_state(n_masses) + NU
  stage = _eq_stage_fn(n_masses)

  @sc.function(
    sc.arg("z", nz),
    sc.arg("xnext", nx),
    sc.arg("params", sc.TensorType((N_PARAMS,), diff=False)),
    outputs=sc.arg("eq", nx),
    name=f"{stage.name}_hinted",
  )
  def hinted(z: sc.Expr, xnext: sc.Expr, params: sc.Expr) -> sc.Expr:
    return stage(z, xnext, params).scalar()

  @sc.function(
    sc.arg("z", n_dec(n_masses, HORIZON)),
    sc.arg("p", sc.TensorType((n_param(n_masses),), diff=False)),
    sc.arg("lam", sc.TensorType((nx * (HORIZON + 1),), diff=False)),
    outputs=sc.arg("h"),
    name="chain_hess_hinted",
  )
  def hessian_values(z: sc.Expr, p: sc.Expr, lam: sc.Expr) -> sc.Expr:
    mapped = sc.vmap(hinted, HORIZON)(sc.window(z, 0, nz), sc.window(z, nz, nz), sc.window(p, nx, 0)).ravel()
    eq = sc.concat([z[:nx] - p[:nx], mapped])
    return sc.values(sc.sparse_hessian(lam @ eq, z, triangle="lower"))

  proc = main_proc(lower_function(hessian_values))
  stages = [n for n in proc.args if n.op == ProgramOp.FOR and n.args[0].attrs.get("mapped")]
  assert len(stages) == 1, [n.args[0].attrs for n in proc.args if n.op == ProgramOp.FOR]
  assert not any(n.op in (ProgramOp.FOR, ProgramOp.CALL) for stmt in stages[0].args[1:] for n in walk_program(stmt)), (
    "the hinted stage Hessian keeps a loop"
  )


# name -> (check, required solver backend, requires CasADi)
CHECKS: dict[str, tuple[Callable[[], None], str | None, bool]] = {
  "casadi_sweep_transform": (check_casadi_sweep_transforms_by_default, None, True),
  "dims_and_rk4": (check_dims_and_rk4, None, False),
  "stage_layout": (check_stage_layout, None, False),
  "eq_jacobian": (check_eq_jacobian_matches_casadi_and_dense_reference, None, True),
  "nlp_objective": (check_nlp_objective_matches_casadi, "ipopt", True),
  "builder": (check_builder_matches_hand_written, "ipopt", False),
  "fatrop_stage_functions": (check_fatrop_stage_functions, "fatrop", False),
  "fatrop_matches_ipopt": (check_fatrop_matches_ipopt, "fatrop", False),
  "one_reference": (check_one_reference_for_every_end_mass_term, None, False),
  "hinted_stage_hessian": (check_hinted_stage_selects_hessian_procedure, None, False),
}
