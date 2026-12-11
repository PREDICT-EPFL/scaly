"""The dense backend of ``examples/piqp_scaly`` takes the decisions of PIQP 0.7.0's ``DenseSolver``: its status, iterations, scaling and solution."""

import numpy as np
import pytest

from tests.integration.test_piqp_sparse import (
  _bounds_only,
  _dual_infeasible,
  _equalities_only,
  _lp,
  _primal_infeasible,
  _qp,
  _ruiz,
  assert_same_result,
  build_solver,
  check_functions,
  piqp_scaly,
  reference,
  setup_scaling,
  solve,
  update,
)

DENSE, Settings, Status = piqp_scaly.DENSE, piqp_scaly.Settings, piqp_scaly.Status


def _dense(problem):
  """The same problem with ``P``, ``A`` and ``G`` as dense arrays."""
  return {k: v.toarray() if k in ("P", "A", "G") else v for k, v in problem.items()}


@pytest.mark.solver("piqp")
def test_solve_follows_piqp():
  problem, settings = _dense(_qp(0)), Settings()
  ours = solve(problem, settings, DENSE, name="piqp_dense_qp")
  ref = reference.solve_dense(**problem, settings=settings)
  assert ours.status == ref.status == Status.SOLVED
  assert ours.info["iter"] == ref.info["iter"]
  assert_same_result(ours.result, ref)


@pytest.mark.solver("piqp")
def test_update_follows_piqp():
  problem = _dense(_qp(1))
  ours = solve(problem, Settings(), DENSE, name="piqp_dense_update")
  assert ours.status == reference.solve_dense(**problem).status == Status.SOLVED

  # A dense matrix may change anywhere, here also where it was zero.
  rng = np.random.default_rng(11)
  P = 1.5 * problem["P"] + 0.1 * np.ones_like(problem["P"])
  changed = problem | {"P": P, "c": rng.standard_normal(len(problem["c"]))}
  ours = update(ours, changed)
  ref = reference.solve_dense(**changed)
  assert ours.status == ref.status == Status.SOLVED
  assert ours.info["iter"] == ref.info["iter"]
  assert_same_result(ours.result, ref)

  # Only a vector: PIQP reuses the scaling, and so does an update generated for h_u alone.
  wider = changed | {"h_u": changed["h_u"] + 0.5}
  ours = update(ours, wider, build_solver(problem, Settings(), DENSE, name="piqp_dense_update_h_u", update_parts=("h_u",)))
  ref = reference.solve_dense(**wider)
  assert ours.status == ref.status
  assert ours.info["iter"] == ref.info["iter"]
  assert_same_result(ours.result, ref)


def test_values_refuse_another_shape():
  problem = _dense(_qp(2))
  solver = build_solver(problem, Settings(), DENSE, name="piqp_dense_shape")
  with pytest.raises(ValueError, match=r"G must have shape \(9, 14\), got \(8, 14\)"):
    solver.values(**problem | {"G": problem["G"][:-1]})


def test_reads_the_upper_triangle_of_P():
  """PIQP reads ``P``'s upper triangle, so whatever lies below it changes nothing."""
  problem = _dense(_qp(7))
  lower = problem | {"P": np.triu(problem["P"]) + np.tril(np.ones_like(problem["P"]), -1)}
  ours = solve(problem, Settings(), DENSE, name="piqp_dense_triangle")
  other = solve(lower, Settings(), DENSE, name="piqp_dense_triangle")
  assert ours.status == other.status == Status.SOLVED
  np.testing.assert_array_equal(other.result["x"], ours.result["x"])


@pytest.mark.parametrize(
  ("make", "expected"),
  [(_primal_infeasible, "PRIMAL_INFEASIBLE"), (_dual_infeasible, "DUAL_INFEASIBLE"), (lambda: _qp(6), "OK")],
  ids=["primal_infeasible", "dual_infeasible", "qp"],
)
def test_functions_return_int32_scaly_status(make, expected):
  check_functions(_dense(make()), expected, DENSE, "piqp_dense")


@pytest.mark.parametrize("max_iter", [5, 30])
def test_equilibration_follows_piqp(max_iter):
  """The scaling after setup is PIQP's, from the dense Ruiz loop that ``test_piqp_sparse`` checks the sparse one against."""
  sparse_problem, settings = _qp(0), Settings(preconditioner_iter=max_iter)
  expected, _ = _ruiz(sparse_problem, max_iter)
  actual = setup_scaling(_dense(sparse_problem), settings, DENSE)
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
  ours = solve(problem, settings, DENSE, name=f"piqp_dense_{case}")
  ref = reference.solve_dense(**problem, settings=settings)
  assert ours.status == ref.status
  assert ours.info["iter"] == ref.info["iter"]
  assert_same_result(ours.result, ref)
