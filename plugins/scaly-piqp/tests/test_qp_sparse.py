"""Sparse PIQP through the generated wrapper (L2: CSC pattern baked at codegen)."""

from __future__ import annotations

from typing import Annotated

import numpy as np
import pytest

import scaly as sc
from scaly.codegen import aot
from scaly.function.concrete import ConcreteFunction
from scaly.function.model import as_concrete
from scaly.solvers.graph import solver_descriptor
from tests.solvers.problem_helpers import build_qp, solve_qp


def _sparse_problem(sparse: bool, name: str, *, branch: bool = False) -> sc.Solver:
  """Parameterized expression-form QP with structural matrix zeros."""
  probe_sample = np.random.default_rng(0).standard_normal(2)

  @sc.problem(name)
  def problem_body(x: Annotated[sc.Vector4d, "decision"], t: sc.Vector2d) -> sc.ProblemSpec[sc.Expr]:
    a, cross = (t[0] - probe_sample[0], t[1] - probe_sample[1])
    objective = (
      0.5 * ((2.0 + t[0] * t[0]) * x[0] * x[0] + 2.0 * cross * x[0] * x[1] + 3.0 * x[1] * x[1] + (1.5 + t[1] * t[1]) * x[2] * x[2] + x[3] * x[3])
      + t[0] * x[0]
      - x[1]
      + 0.5 * x[2]
      + t[1] * x[3]
    )
    equality = x[0:1] + a * x[1:2] - (1.0 + t[0])
    if branch:
      equality = equality + sc.where(t[0] > 0.5, 1.0, 0.0) * x[2:3]
    return sc.ProblemSpec(
      minimize=objective,
      eq=(equality,),
      ineq=(sc.bounded(sc.stack([x[1] - x[3] + t[1], a * x[0] + x[2] - t[0]]), -2.0 + t[0], 3.0),),
      lb=sc.const(np.full(4, -5.0)) + t[1],
      ub=sc.const(np.full(4, 5.0)) + t[0],
    )

  return sc.solver(problem_body, "piqp", name=name, options={"sparse": sparse})


@pytest.mark.solver("piqp")
@pytest.mark.usefixtures("isolated_cache")
def test_sparse_qp_patterns_exclude_structural_zeros(monkeypatch: pytest.MonkeyPatch) -> None:
  calls: list[tuple[int, ...]] = []

  def count_probe(fn: ConcreteFunction) -> None:
    if fn.name.endswith("_pattern_probe"):
      calls.append(tuple(expr.size for expr in fn.outputs))

  monkeypatch.setattr(aot, "_RENDER_OBSERVERS", aot._RENDER_OBSERVERS.copy())
  aot.register_render_observer(count_probe)
  qp = _sparse_problem(sparse=True, name="sparse_pattern_qp")
  assert calls == [(6, 2, 4)]
  desc = solver_descriptor(as_concrete(qp.function))
  assert desc.P_sparsity is not None and desc.A_sparsity is not None and desc.G_sparsity is not None
  # P: upper triangle of {(0,0),(0,1),(1,1),(2,2),(3,3)}; dense triu would be 10.
  assert set(zip(desc.P_sparsity.rows, desc.P_sparsity.cols)) == {(0, 0), (0, 1), (1, 1), (2, 2), (3, 3)}
  assert set(zip(desc.A_sparsity.rows, desc.A_sparsity.cols)) == {(0, 0), (0, 1)}
  assert set(zip(desc.G_sparsity.rows, desc.G_sparsity.cols)) == {(0, 1), (0, 3), (1, 0), (1, 2)}
  # CSC order = identity value permutation (what the generated wrapper assumes).
  for sp in (desc.P_sparsity, desc.A_sparsity, desc.G_sparsity):
    assert sp.to_csc()[2] == tuple(range(sp.nnz))
  # The oracle emits compact value buffers.
  assert desc.oracle is not None
  out_sizes = dict(zip(desc.oracle_output_names, [int(e.size) for e in desc.oracle.outputs], strict=True))
  assert out_sizes["P"] == 5 and out_sizes["A_eq"] == 2 and out_sizes["G_ineq"] == 4


@pytest.mark.solver("piqp")
@pytest.mark.parametrize("branch", [False, True])
def test_sparse_qp_matches_dense_over_parameter_sweep(branch: bool) -> None:
  sparse_qp = _sparse_problem(sparse=True, name="sparse_parity_qp", branch=branch)
  dense_qp = _sparse_problem(sparse=False, name="dense_parity_qp", branch=branch)
  sparse_desc = solver_descriptor(as_concrete(sparse_qp.function))
  dense_desc = solver_descriptor(as_concrete(dense_qp.function))
  assert sparse_desc.oracle is not None and dense_desc.oracle is not None
  assert sparse_desc.A_sparsity is not None and sparse_desc.A_sparsity.nnz == (3 if branch else 2)
  patterns = {"P": sparse_desc.P_sparsity, "A_eq": sparse_desc.A_sparsity, "G_ineq": sparse_desc.G_sparsity}
  probe_sample = np.random.default_rng(0).standard_normal(2)
  samples = np.random.default_rng(1).uniform(-0.75, 0.75, size=(5, 2))
  for tv in (probe_sample, np.array([0.75, probe_sample[1]]), np.array([probe_sample[0], 0.75]), *samples):
    for name, actual, expected in zip(sparse_desc.oracle_output_names, sparse_desc.oracle(tv), dense_desc.oracle(tv), strict=True):
      if (pattern := patterns.get(name)) is not None:
        matrix = np.zeros(pattern.shape)
        matrix[list(pattern.rows), list(pattern.cols)] = actual
        expected = expected.reshape(pattern.shape)
        actual = matrix
        if name == "P":
          expected = np.triu(expected)
      np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=1e-14, err_msg=f"oracle {name} diverges for t={tv}")
    sparse_out = solve_qp(sparse_qp, np.zeros(4), np.zeros(1), np.zeros(2), tv)
    dense_out = solve_qp(dense_qp, np.zeros(4), np.zeros(1), np.zeros(2), tv)
    assert sparse_qp.stats() is not None and sparse_qp.stats().status == sc.ScalySolveStatus.OK
    for key in sparse_out:
      np.testing.assert_allclose(sparse_out[key], dense_out[key], rtol=1e-6, atol=1e-6, err_msg=f"output {key} diverges for t={tv}")


@pytest.mark.solver("piqp")
def test_sparse_qp_bakes_exactly_the_upper_triangle() -> None:
  """The sparse path gathers triu(P) exactly (PIQP's symmetric-P contract):
  an out-of-contract asymmetric P behaves as if symmetrized from its upper
  triangle. Compare against a dense solve of that symmetrized matrix."""
  kwargs: dict = {"c": np.array([-1.0, -1.0]), "x_lb": np.full(2, -3.0), "x_ub": np.full(2, 3.0)}
  sparse_qp = build_qp(P=np.array([[4.0, 1.0], [3.0, 4.0]]), sparse=True, name="asym_sparse", **kwargs)
  pattern = solver_descriptor(as_concrete(sparse_qp.function)).P_sparsity
  assert pattern is not None
  assert set(zip(pattern.rows, pattern.cols)) == {
    (0, 0),
    (0, 1),
    (1, 1),
  }
  dense_qp = build_qp(P=np.array([[4.0, 2.0], [2.0, 4.0]]), sparse=False, name="sym_dense", **kwargs)
  sparse_out = solve_qp(sparse_qp, np.zeros(2), np.zeros(0), np.zeros(0))
  dense_out = solve_qp(dense_qp, np.zeros(2), np.zeros(0), np.zeros(0))
  np.testing.assert_allclose(sparse_out["x"], [1.0 / 6.0, 1.0 / 6.0], atol=1e-7)
  for key in sparse_out:
    np.testing.assert_allclose(sparse_out[key], dense_out[key], rtol=1e-7, atol=1e-7, err_msg=key)


@pytest.mark.solver("piqp")
def test_sparse_qp_structurally_zero_P_keeps_valid_csc_handle() -> None:
  """An all-zero P (an LP) keeps one padded (0,0) entry whose gathered value
  is the structural zero, so the baked CSC handle stays valid."""
  qp = build_qp(
    P=np.zeros((2, 2)),
    c=np.array([1.0, -1.0]),
    x_lb=np.array([-1.0, -1.0]),
    x_ub=np.array([1.0, 1.0]),
    sparse=True,
    name="sparse_zero_P_lp",
  )
  pattern = solver_descriptor(as_concrete(qp.function)).P_sparsity
  assert pattern is not None
  assert list(zip(pattern.rows, pattern.cols)) == [(0, 0)]
  out = solve_qp(qp, np.zeros(2), np.zeros(0), np.zeros(0))
  assert qp.stats() is not None and qp.stats().status == sc.ScalySolveStatus.OK
  np.testing.assert_allclose(out["x"], [-1.0, 1.0], atol=1e-6)
