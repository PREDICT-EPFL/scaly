"""Tests for ``sc.linalg.analyze``: reusable sparse and dense LDL^T and Cholesky factorizations."""

from __future__ import annotations

from typing import Annotated, Any, Literal

import numpy as np
import pytest
from scipy import sparse as sp

import scaly as sc
from scaly import linalg
from scaly.linalg.analyze import Assume
from scaly.linalg.symbolic import Ordering


def _spd_sparse(n: int = 8, seed: int = 0) -> sp.csr_array:
  rng = np.random.default_rng(seed)
  off = rng.uniform(-0.2, 0.2, size=n - 1)
  mat = np.diag(np.full(n, 4.0)) + np.diag(off, 1) + np.diag(off, -1)
  mat[0, n - 1] = mat[n - 1, 0] = 0.3
  return sp.csr_array(mat)


def _sqd_sparse(n: int = 6, m: int = 3, seed: int = 1) -> sp.csr_array:
  rng = np.random.default_rng(seed)
  H = _spd_sparse(n, seed).toarray()
  A = rng.normal(size=(m, n)) * (rng.random((m, n)) < 0.6)
  R = np.diag(np.full(m, -1e-2))
  return sp.csr_array(np.block([[H, A.T], [A, R]]))


@pytest.mark.parametrize("assume", ["sym", "pos"])
@pytest.mark.parametrize("ordering", ["amd", "rcm", "natural"])
def test_analyze_sparse_reuses_factor_for_multiple_rhs(assume: Assume, ordering: Ordering) -> None:
  K_ref = _spd_sparse(8, seed=2)
  coo = K_ref.tocoo()
  pattern, _ = sc.SparsityPattern(K_ref.shape, tuple(coo.row.tolist()), tuple(coo.col.tolist())).canonicalize()

  @sc.function
  def solve_twice(
    k_vals: Annotated[sc.VectorXd, pattern.nnz],
    b1: Annotated[sc.VectorXd, 8],
    b2: Annotated[sc.MatrixXd, (8, 2)],
  ):
    K = sc.pack(k_vals, pattern)
    if assume == "sym":
      fac = linalg.analyze(pattern, assume="sym", ordering=ordering)
      assert fac.is_sparse and fac.perm is not None and fac.iperm is not None
      L, d, status = fac.factor(K)
      return fac.solve(L, d, b1), fac.solve(L, d, b2), status
    fac_pos = linalg.analyze(pattern, assume="pos", ordering=ordering)
    assert fac_pos.is_sparse and fac_pos.perm is not None and fac_pos.iperm is not None
    L, status = fac_pos.factor(K)
    return fac_pos.solve(L, b1), fac_pos.solve(L, b2), status

  rng = np.random.default_rng(10)
  b1 = rng.normal(size=8)
  b2 = rng.normal(size=(8, 2))
  K_dense = K_ref.toarray()
  k_csr = sp.csr_array(K_ref)
  k_csr.sort_indices()
  x1, x2, status = solve_twice(k_csr.data, b1, b2)
  assert int(status) == 0
  np.testing.assert_allclose(x1, np.linalg.solve(K_dense, b1), rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(x2, np.linalg.solve(K_dense, b2), rtol=1e-12, atol=1e-12)


def test_analyze_sparse_sqd_crosses_while_loop() -> None:
  """Factors returned by ``analyze(K).factor(K)`` are plain arrays that cross ``while_loop`` for refinement."""
  K_ref = _sqd_sparse(6, 3, seed=3)
  K_coo = K_ref.tocoo()
  pattern, _ = sc.SparsityPattern(K_ref.shape, tuple(K_coo.row.tolist()), tuple(K_coo.col.tolist())).canonicalize()
  fac = linalg.analyze(pattern, assume="sym", ordering="amd")
  n = K_ref.shape[0]

  @sc.function
  def refine(k_vals: Annotated[sc.VectorXd, pattern.nnz], b: Annotated[sc.VectorXd, n]):
    K = sc.pack(k_vals, pattern)
    L, d, status = fac.factor(K)
    x0 = fac.solve(L, d, b)
    (x_fin, _), _ = sc.while_loop(
      lambda x, it: it < 3,
      lambda x, it: (x + fac.solve(L, d, b - K @ x), it + 1),
      (x0, sc.const(np.int32(0))),
      max_iter=3,
    )
    return x_fin, status

  rng = np.random.default_rng(11)
  b = rng.normal(size=n)
  k_csr = sp.csr_array(K_ref)
  k_csr.sort_indices()
  x, status = refine(k_csr.data, b)
  assert int(status) == 0
  np.testing.assert_allclose(x, np.linalg.solve(K_ref.toarray(), b), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("assume", ["sym", "pos"])
def test_analyze_dense(assume: Literal["sym", "pos"]) -> None:
  rng = np.random.default_rng(12)
  M = rng.normal(size=(5, 5))
  K_ref = M @ M.T + np.eye(5)

  @sc.function
  def run(K: Annotated[sc.MatrixXd, (5, 5)], b1: Annotated[sc.VectorXd, 5], b2: Annotated[sc.MatrixXd, (5, 2)]):
    if assume == "sym":
      fac = linalg.analyze(sc.TensorType((5, 5), sc.dtypes.float64), assume="sym")
      assert not fac.is_sparse and fac.perm is None
      L, d, status = fac.factor(K)
      return fac.solve(L, d, b1), fac.solve(L, d, b2), status
    fac_pos = linalg.analyze(sc.TensorType((5, 5), sc.dtypes.float64), assume="pos")
    assert not fac_pos.is_sparse and fac_pos.perm is None
    L, status = fac_pos.factor(K)
    return fac_pos.solve(L, b1), fac_pos.solve(L, b2), status

  b1, b2 = rng.normal(size=5), rng.normal(size=(5, 2))
  x1, x2, status = run(K_ref, b1, b2)
  assert int(status) == 0
  np.testing.assert_allclose(x1, np.linalg.solve(K_ref, b1), rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(x2, np.linalg.solve(K_ref, b2), rtol=1e-12, atol=1e-12)


def test_analyze_validation() -> None:
  bad: Any = "gen"
  with pytest.raises(ValueError, match="assume must be"):
    linalg.analyze(sc.sym("K", (3, 3)), assume=bad)
  with pytest.raises(TypeError, match="ordering applies to a sparse matrix"):
    linalg.analyze(sc.sym("K", (3, 3)), ordering="amd")
  with pytest.raises(ValueError, match="square 2D matrix"):
    linalg.analyze(sc.sym("K", (3, 4)))


@pytest.mark.parametrize("assume", ["sym", "pos"])
def test_analyze_dense_empty_zero_by_zero(assume: Literal["sym", "pos"]) -> None:
  K0 = np.zeros((0, 0), dtype=np.float64)
  fac: Any = linalg.analyze(K0, assume=assume)

  @sc.function
  def run(
    K: Annotated[sc.DenseTensor, sc.TensorType((0, 0), sc.dtypes.float64)],
    b: Annotated[sc.DenseTensor, sc.TensorType((0,), sc.dtypes.float64)],
  ):
    if assume == "sym":
      L, d, st = fac.factor(K)
      return fac.solve(L, d, b), st
    L, st = fac.factor(K)
    return fac.solve(L, b), st

  x0, st0 = run(K0, np.zeros((0,), dtype=np.float64))
  assert np.asarray(x0).shape == (0,) and int(st0) == 0
