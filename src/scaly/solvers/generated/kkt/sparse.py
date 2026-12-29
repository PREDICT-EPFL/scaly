"""Sparse LDL^T condensed KKT solver built on ``sc.linalg.analyze`` (adapted from PIQP 0.7.0 ``sparse::KKT``, Copyright (c) 2023, EPFL, BSD-2)."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from .... import linalg
from ....ir.expr import Expr, concat, equal, gather, pack, segment_sum, triu, zeros
from ....ir.types import CanonicalPattern, SparsityPattern
from ....linalg.symbolic import Ordering
from ..common import index
from . import KKT, KKTMatrices, KKTPrepared


def pattern_of(M: Expr) -> CanonicalPattern:
  pattern = M.type.pattern
  assert pattern is not None, "sparse KKT matrices must carry a sparsity pattern"
  return pattern


def empty_sparse(rows: int, cols: int) -> Expr:
  pattern, _ = SparsityPattern((rows, cols), rows=(), cols=()).canonicalize()
  return pack(zeros(0), pattern)


def rows_cols(M: Expr) -> tuple[np.ndarray, np.ndarray]:
  pattern = pattern_of(M)
  return np.asarray(pattern.rows, dtype=np.int64), np.asarray(pattern.cols, dtype=np.int64)


class SparseFactors(NamedTuple):
  """Sparse ``L D L^T`` factorization and diagonal weights carried across solves."""

  delta: Expr
  z_reg_inv: Expr
  LT: Expr
  D: Expr


class SparseKKT(KKT):
  """Pure functional sparse condensed KKT solver using ``sc.linalg.analyze(..., assume="sym")``."""

  ordering: Ordering = "amd"

  def __init__(self, mats: KKTMatrices) -> None:
    self.n = mats.P_utri.shape[0]
    self.p = mats.AT.shape[1]
    self.m = mats.GT.shape[1]

    # Precompute static AT @ AT^T upper-triangle assembly tables.
    self._at_a_left, self._at_a_right, self._at_a_pos, self._at_a_pat = self._analyze_at_a(mats.AT)

    # Compute the structural union pattern of K = P_utri + diag + AT_A + triu(GT @ GT^T).
    gt_g_pat = pattern_of(triu(mats.GT @ mats.GT.T)) if self.m > 0 else pattern_of(empty_sparse(self.n, self.n))
    self._gt_g_pat = gt_g_pat
    patterns = [
      (np.arange(self.n, dtype=np.int64), np.arange(self.n, dtype=np.int64)),
      rows_cols(mats.P_utri),
      (np.asarray(self._at_a_pat.rows, dtype=np.int64), np.asarray(self._at_a_pat.cols, dtype=np.int64)),
      (np.asarray(gt_g_pat.rows, dtype=np.int64), np.asarray(gt_g_pat.cols, dtype=np.int64)),
    ]
    keys = np.unique(np.concatenate([r * self.n + c for r, c in patterns]))
    self.KKT_pattern, _ = SparsityPattern(
      (self.n, self.n), rows=tuple((keys // self.n).tolist()), cols=tuple((keys % self.n).tolist())
    ).canonicalize()
    self.diag_to_Ki = np.searchsorted(keys, np.arange(self.n, dtype=np.int64) * self.n + np.arange(self.n, dtype=np.int64))
    self.P_utri_to_Ki, self.AT_A_to_Ki, self.GT_G_to_Ki = (np.searchsorted(keys, r * self.n + c) for r, c in patterns[1:])
    self.fac = linalg.analyze(self.KKT_pattern, assume="sym", ordering=self.ordering)

  def _analyze_at_a(self, AT: Expr) -> tuple[np.ndarray, np.ndarray, np.ndarray, CanonicalPattern]:
    empty_i = np.zeros(0, dtype=np.int64)
    empty_pat = pattern_of(empty_sparse(self.n, self.n))
    if self.p == 0:
      return empty_i, empty_i, empty_i, empty_pat
    rows, cols = rows_cols(AT)
    left, right = [], []
    for k in range(self.p):
      in_col = np.flatnonzero(cols == k)
      s, t = np.meshgrid(in_col, in_col, indexing="ij")
      upper = rows[s] <= rows[t]
      left.append(s[upper])
      right.append(t[upper])
    if not left or all(len(a) == 0 for a in left):
      return empty_i, empty_i, empty_i, empty_pat
    left_arr, right_arr = np.concatenate(left), np.concatenate(right)
    target = rows[left_arr].astype(np.int64) * self.n + rows[right_arr]
    order = np.argsort(target, kind="stable")
    left_arr, right_arr, target = left_arr[order], right_arr[order], target[order]
    keys = np.unique(target)
    pat, _ = SparsityPattern((self.n, self.n), rows=tuple((keys // self.n).tolist()), cols=tuple((keys % self.n).tolist())).canonicalize()
    return left_arr, right_arr, np.searchsorted(keys, target), pat

  def prepared_field_names(self) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    return ("P_strict_utri",), ("AT_A",), ()

  def prepare_P(self, P_utri: Expr) -> tuple[Expr, ...]:
    return (triu(P_utri, 1),)

  def prepare_A(self, AT: Expr) -> tuple[Expr, ...]:
    if self._at_a_pat.nnz == 0:
      return (empty_sparse(self.n, self.n),)
    vals = AT.values()
    products = vals[self._at_a_left] * vals[self._at_a_right]
    return (pack(segment_sum(products, index(self._at_a_pos), self._at_a_pat.nnz), self._at_a_pat),)

  def prepare_G(self, GT: Expr) -> tuple[Expr, ...]:
    del GT
    return ()

  def zero_factors(self) -> SparseFactors:
    assert self.fac.factor_pattern is not None
    return SparseFactors(
      Expr.const(1.0),
      zeros(self.m),
      pack(zeros(self.fac.factor_pattern.nnz), self.fac.factor_pattern),
      zeros(self.n),
    )

  def factor(self, mats: KKTMatrices, prepared: KKTPrepared, delta: Expr, x_reg: Expr, z_reg: Expr) -> tuple[Expr, SparseFactors]:
    z_reg_inv = 1.0 / z_reg
    parts: list[tuple[Expr, np.ndarray]] = [
      (mats.P_utri.values(), self.P_utri_to_Ki),
      (x_reg, self.diag_to_Ki),
      (prepared.A[0].values() * (1.0 / delta), self.AT_A_to_Ki),
    ]
    if self.m > 0:
      G_rows = np.asarray(pattern_of(mats.GT).cols, dtype=np.int64)
      GT_W = pack(mats.GT.values() * gather(z_reg_inv, index(G_rows)), pattern_of(mats.GT))
      GT_W_G = triu(GT_W @ mats.GT.T)
      assert pattern_of(GT_W_G).digest == self._gt_g_pat.digest
      parts.append((GT_W_G.values(), self.GT_G_to_Ki))

    parts = [(v, k) for v, k in parts if len(k) > 0]
    vals = segment_sum(concat([v for v, _ in parts]), index(np.concatenate([k for _, k in parts])), self.KKT_pattern.nnz)
    LT, D, status = self.fac.factor(pack(vals, self.KKT_pattern))
    return equal(status, 0), SparseFactors(delta, z_reg_inv, LT, D)

  def solve(self, mats: KKTMatrices, prepared: KKTPrepared, factors: SparseFactors, rhs_x: Expr, rhs_y: Expr, rhs_z: Expr) -> tuple[Expr, Expr, Expr]:
    del prepared
    delta_inv = 1.0 / factors.delta
    rhs = rhs_x
    if self.m > 0:
      rhs = rhs + mats.GT @ (factors.z_reg_inv * rhs_z)
    if self.p > 0:
      rhs = rhs + delta_inv * (mats.AT @ rhs_y)
    lhs_x = self.fac.solve(factors.LT, factors.D, rhs)
    lhs_y = delta_inv * (mats.AT.T @ lhs_x) - delta_inv * rhs_y if self.p > 0 else zeros(0)
    lhs_z = (mats.GT.T @ lhs_x - rhs_z) * factors.z_reg_inv if self.m > 0 else zeros(0)
    return lhs_x, lhs_y, lhs_z

  def eval_P_x(self, mats: KKTMatrices, prepared: KKTPrepared, alpha: float, x: Expr) -> Expr:
    return alpha * (mats.P_utri @ x) + alpha * (prepared.P[0].T @ x)

  def eval_A_xn_and_AT_xt(self, mats: KKTMatrices, prepared: KKTPrepared, alpha_n: float, alpha_t: float, xn: Expr, xt: Expr) -> tuple[Expr, Expr]:
    del prepared
    if self.p == 0:
      return zeros(0), zeros(self.n)
    return alpha_n * (mats.AT.T @ xn), alpha_t * (mats.AT @ xt)

  def eval_G_xn_and_GT_xt(self, mats: KKTMatrices, prepared: KKTPrepared, alpha_n: float, alpha_t: float, xn: Expr, xt: Expr) -> tuple[Expr, Expr]:
    del prepared
    if self.m == 0:
      return zeros(0), zeros(self.n)
    return alpha_n * (mats.GT.T @ xn), alpha_t * (mats.GT @ xt)
