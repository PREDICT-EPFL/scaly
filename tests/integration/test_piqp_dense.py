"""The PIQP example in ``examples/piqp_dense`` takes PIQP 0.7.0's ``DenseSolver`` decisions: its status, iterations, ``rho`` and ``delta`` at every iteration, and its solution."""

import importlib.util
import sys

import numpy as np
import pytest
import scaly as sc

from tests.integration.test_piqp_sparse import (
  EXAMPLES,
  _assert_same_result,
  _bounds_only,
  _dual_infeasible,
  _equalities_only,
  _lp,
  _primal_infeasible,
  _qp,
  _ruiz,
)


def _load_example():
  spec = importlib.util.spec_from_file_location(
    "piqp_dense", EXAMPLES / "piqp_dense" / "__init__.py", submodule_search_locations=[str(EXAMPLES / "piqp_dense")]
  )
  assert spec is not None and spec.loader is not None
  module = sys.modules.setdefault("piqp_dense", importlib.util.module_from_spec(spec))
  if not hasattr(module, "DenseSolver"):
    spec.loader.exec_module(module)
  return module


piqp_dense = _load_example()
reference = importlib.import_module("piqp_dense.reference")
piqp_sparse = importlib.import_module("piqp_sparse")
DenseSolver, Settings, Status = piqp_dense.DenseSolver, piqp_dense.Settings, piqp_dense.Status


def _dense(problem):
  """The same problem with ``P``, ``A`` and ``G`` as dense arrays."""
  return {k: v.toarray() if k in ("P", "A", "G") else v for k, v in problem.items()}


def _solve(problem, settings):
  solver = DenseSolver(settings)
  solver.setup(**problem)
  return solver, solver.solve()


def _log(text):
  """The generated solver's iteration table, printed with ``Settings(verbose=True)``."""
  rows = []
  for line in text.splitlines():
    if line.startswith("piqp_dense "):
      rows.append({key: float(value) for key, value in (field.split("=") for field in line.split()[1:])})
  return rows


@pytest.mark.solver("piqp")
@pytest.mark.skipif(sys.platform == "win32", reason="the trace is read from the C runtime's standard output, which only POSIX flushes on demand")
def test_iterations_follow_piqp():
  problem, settings = _dense(_qp(0)), Settings(verbose=True)
  with reference._sparse._captured_stdout() as captured:
    solver, status = _solve(problem, settings)
  log = _log(captured.read())
  ref = reference.solve(**problem, settings=settings)
  assert status == ref.status == Status.SOLVED
  assert solver.result.info.iter == ref.info["iter"]
  assert len(log) == len(ref.log) == ref.info["iter"] + 1
  for ours, theirs in zip(log, ref.log, strict=True):
    assert ours["iter"] == theirs["iter"]
    # PIQP prints rho and delta to four significant digits.
    for key in ("rho", "delta"):
      assert ours[key] == pytest.approx(theirs[key], rel=1e-3), (theirs["iter"], key)
  _assert_same_result(solver.result, ref)


@pytest.mark.solver("piqp")
def test_update_follows_piqp():
  problem = _dense(_qp(1))
  solver, status = _solve(problem, Settings())
  assert status == reference.solve(**problem).status == Status.SOLVED

  # A dense matrix may change anywhere, here also where it was zero.
  rng = np.random.default_rng(11)
  P = 1.5 * problem["P"] + 0.1 * np.ones_like(problem["P"])
  changed = problem | {"P": P, "c": rng.standard_normal(len(problem["c"]))}
  solver.update(P=changed["P"], c=changed["c"])
  ref = reference.solve(**changed)
  assert solver.solve() == ref.status == Status.SOLVED
  assert solver.result.info.iter == ref.info["iter"]
  _assert_same_result(solver.result, ref)

  # Only vectors: PIQP reuses the scaling, and so does the generated update.
  wider = changed | {"h_u": changed["h_u"] + 0.5}
  solver.update(h_u=wider["h_u"])
  ref = reference.solve(**wider)
  assert solver.solve() == ref.status
  assert solver.result.info.iter == ref.info["iter"]
  _assert_same_result(solver.result, ref)


def test_update_refuses_another_shape():
  problem = _dense(_qp(2))
  solver = DenseSolver()
  solver.setup(**problem)
  with pytest.raises(ValueError, match="G must be 9 x 14"):
    solver.update(G=problem["G"][:-1])


def test_reads_the_upper_triangle_of_P():
  """PIQP reads ``P``'s upper triangle, so whatever lies below it changes nothing."""
  problem = _dense(_qp(7))
  lower = problem | {"P": np.triu(problem["P"]) + np.tril(np.ones_like(problem["P"]), -1)}
  solver, status = _solve(problem, Settings())
  other, other_status = _solve(lower, Settings())
  assert status == other_status == Status.SOLVED
  np.testing.assert_array_equal(other.result.x, solver.result.x)


@pytest.mark.parametrize(
  ("make", "expected"),
  [(_primal_infeasible, "PRIMAL_INFEASIBLE"), (_dual_infeasible, "DUAL_INFEASIBLE"), (lambda: _qp(6), "OK")],
  ids=["primal_infeasible", "dual_infeasible", "qp"],
)
def test_functions_return_int32_scaly_status(make, expected):
  """``build_solver``'s three Functions, called as a caller of the generated C would: the status is an int32 ``ScalySolveStatus`` code and every counter is int32."""
  problem = _dense(make())
  setup, solve, update = piqp_dense.build_solver(problem["P"], problem.get("A"), problem.get("G"))
  assert (setup.name, solve.name, update.name) == ("piqp_dense_setup", "piqp_dense_solve", "piqp_dense_update")
  solver = DenseSolver()
  solver.setup(**problem)
  raw = piqp_dense.pack_raw(*(solver._raw[name] for name in piqp_sparse.solver.RAW_INPUTS))
  data, scaling, AtA = setup(raw)
  _, status, info = solve(data, scaling, AtA)
  assert status.dtype == np.int32
  assert int(status) == sc.ScalySolveStatus[expected]
  counters = dict(zip(piqp_sparse.results.INFO_FIELDS, piqp_sparse.solver._leaves(info), strict=True))
  assert {name for name, value in counters.items() if value.dtype == np.int32} == piqp_sparse.results.INTEGER_INFO
  # The same values with the same scaling give the same data.
  updated, _ = update(raw, scaling)
  for ours, theirs in zip(piqp_sparse.solver._leaves(updated), piqp_sparse.solver._leaves(data), strict=True):
    np.testing.assert_allclose(ours, theirs, rtol=1e-14)


@pytest.mark.parametrize("max_iter", [5, 30])
def test_equilibration_follows_piqp(max_iter):
  """The scaling after setup is PIQP's, from the dense Ruiz loop that ``test_piqp_sparse`` checks the sparse one against."""
  sparse_problem, settings = _qp(0), Settings(preconditioner_iter=max_iter)
  expected, _ = _ruiz(sparse_problem, max_iter)
  solver = DenseSolver(settings)
  solver.setup(**_dense(sparse_problem))
  actual = [np.asarray(leaf) for leaf in piqp_sparse.solver._leaves(solver._scaled[1])]
  for name, ours, theirs in zip(("c", "delta_x", "delta_y", "delta_z", "delta_b"), actual, expected, strict=True):
    np.testing.assert_allclose(ours, theirs, rtol=1e-13, err_msg=name)


CASES = {
  "lp": (_lp, Settings()),
  "equalities_only": (_equalities_only, Settings()),
  "bounds_only": (_bounds_only, Settings()),
  "primal_infeasible": (_primal_infeasible, Settings()),
  "dual_infeasible": (_dual_infeasible, Settings()),
  "refinement": (lambda: _qp(3), Settings(iterative_refinement_always_enabled=True)),
  "cost_scaling": (lambda: _qp(4), Settings(preconditioner_scale_cost=True)),
  "no_equilibration": (lambda: _qp(5), Settings(preconditioner_iter=0)),
}


@pytest.mark.solver("piqp")
@pytest.mark.parametrize("case", sorted(CASES))
def test_cases_follow_piqp(case):
  make, settings = CASES[case]
  problem = _dense(make())
  solver, status = _solve(problem, settings)
  ref = reference.solve(**problem, settings=settings)
  assert status == ref.status
  assert solver.result.info.iter == ref.info["iter"]
  _assert_same_result(solver.result, ref)
