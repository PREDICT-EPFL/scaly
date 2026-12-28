"""Sparse LDL^T condensed KKT solver built on ``sc.linalg.analyze`` (adapted from PIQP 0.7.0 ``sparse::KKT``, Copyright (c) 2023, EPFL, BSD-2)."""

from __future__ import annotations

import numpy as np

from .... import linalg
from ....ir.expr import Expr, concat, equal, gather, pack, segment_sum
from ....ir.types import CanonicalPattern, SparsityPattern
from ....linalg.analyze import LDLFactorization
from ....linalg.symbolic import Ordering
from ..common import I64, index, unset, zeros
from . import KKT, KKTProblemData, KKTUpdateOptions


def pattern_of(M: Expr) -> CanonicalPattern:
  pattern = M.type.pattern
  assert pattern is not None, "sparse KKT matrices must carry a sparsity pattern"
  return pattern


def empty_sparse(rows: int, cols: int) -> Expr:
  pattern, _ = SparsityPattern((rows, cols), rows=(), cols=()).canonicalize()
  return pack(Expr.const(np.zeros(0)), pattern)


def upper_triangular_sparse(P: Expr) -> Expr:
  P_pattern = pattern_of(P)
  rows, cols = np.asarray(P_pattern.rows), np.asarray(P_pattern.cols)
  keep = np.flatnonzero(rows <= cols)
  pattern, _ = SparsityPattern(P_pattern.shape, rows=tuple(rows[keep].tolist()), cols=tuple(cols[keep].tolist())).canonicalize()
  return pack(gather(P.values(), Expr.const(keep, dtype=I64)), pattern)


def rows_cols(M: Expr) -> tuple[np.ndarray, np.ndarray]:
  pattern = pattern_of(M)
  return np.asarray(pattern.rows, dtype=np.int64), np.asarray(pattern.cols, dtype=np.int64)


class SparseKKT(KKT):
  """Sparse condensed KKT solver using ``sc.linalg.analyze(..., assume="sym")`` (PIQP 0.7.0 ``sparse::KKT<KKT_ALL_ELIMINATED>``)."""

  factor_fields = ("m_delta", "m_z_reg_inv", "GT_W_delta_inv_G", "LT", "D")
  solve_fields = ("m_delta", "m_z_reg_inv", "LT", "D", "P_strict_utri")

  def param_fields(self, data: KKTProblemData) -> tuple[str, ...]:
    return ("AT_A", "P_strict_utri")

  m_delta: Expr
  m_z_reg_inv: Expr
  ordering: Ordering = "amd"
  fac: LDLFactorization
  LT: Expr
  D: Expr
  work_z: Expr
  AT_A: Expr
  GT_W_delta_inv_G: Expr
  P_strict_utri: Expr
  P_utri_to_Ki: np.ndarray
  AT_A_to_Ki: np.ndarray
  GT_G_to_Ki: np.ndarray
  diag_to_Ki: np.ndarray
  KKT_pattern: CanonicalPattern

  def __init__(self, data: KKTProblemData) -> None:
    self.m_delta = Expr.const(1.0)
    self.m_z_reg_inv = zeros(data.m)
    self.work_z = zeros(data.m)
    self.LT = unset()
    self.D = unset()

    self.init_workspace(data)
    self.KKT_pattern = self.create_kkt_matrix(data)
    self.fac = linalg.analyze(self.KKT_pattern, assume="sym", ordering=self.ordering)
    assert self.fac.factor_pattern is not None
    self.LT = pack(zeros(self.fac.factor_pattern.nnz), self.fac.factor_pattern)
    self.D = zeros(data.n)

  def init_workspace(self, data: KKTProblemData) -> None:
    self.AT_A = empty_sparse(data.n, data.n)
    self.update_AT_A(data)
    self.update_P_strict_utri(data)
    if data.m > 0:
      GT_G = upper_triangular_sparse(data.GT @ data.GT.T)
      W_delta_inv = 1.0 / (1.0 + self.m_delta)
      self.GT_W_delta_inv_G = pack(GT_G.values() * W_delta_inv, pattern_of(GT_G))
    else:
      self.GT_W_delta_inv_G = empty_sparse(data.n, data.n)

  def create_kkt_matrix(self, data: KKTProblemData) -> CanonicalPattern:
    n = data.n
    sources = (data.P_utri, self.AT_A, self.GT_W_delta_inv_G)
    patterns = [(np.arange(n), np.arange(n))]
    patterns += [(np.asarray(pattern_of(M).rows, dtype=np.int64), np.asarray(pattern_of(M).cols, dtype=np.int64)) for M in sources]
    keys = np.unique(np.concatenate([rows * n + cols for rows, cols in patterns]))
    KKT_pattern, _ = SparsityPattern((n, n), rows=tuple((keys // n).tolist()), cols=tuple((keys % n).tolist())).canonicalize()
    self.P_utri_to_Ki, self.AT_A_to_Ki, self.GT_G_to_Ki = (np.searchsorted(keys, rows * n + cols) for rows, cols in patterns[1:])
    self.diag_to_Ki = np.searchsorted(keys, np.arange(n) * n + np.arange(n))
    return KKT_pattern

  def update_scalings_and_factor(self, data: KKTProblemData, delta: Expr, x_reg: Expr, z_reg: Expr) -> Expr:
    self.m_delta = delta
    self.m_z_reg_inv = 1.0 / z_reg
    if data.m > 0:
      G_rows = np.asarray(pattern_of(data.GT).cols, dtype=np.int64)
      GT_W = pack(data.GT.values() * gather(self.m_z_reg_inv, index(G_rows)), pattern_of(data.GT))
      GT_W_G = upper_triangular_sparse(GT_W @ data.GT.T)
      assert pattern_of(GT_W_G).digest == pattern_of(self.GT_W_delta_inv_G).digest
      self.GT_W_delta_inv_G = GT_W_G

    delta_inv = 1.0 / self.m_delta
    parts = [(data.P_utri.values(), self.P_utri_to_Ki), (x_reg, self.diag_to_Ki)]
    parts += [(self.AT_A.values() * delta_inv, self.AT_A_to_Ki), (self.GT_W_delta_inv_G.values(), self.GT_G_to_Ki)]
    parts = [(vals, to_Ki) for vals, to_Ki in parts if len(to_Ki) > 0]
    vals = segment_sum(concat([v for v, _ in parts]), index(np.concatenate([k for _, k in parts])), self.KKT_pattern.nnz)
    K = pack(vals, self.KKT_pattern)
    self.LT, self.D, status = self.fac.factor(K)
    return equal(status, 0)

  def solve(self, data: KKTProblemData, rhs_x: Expr, rhs_y: Expr, rhs_z: Expr) -> tuple[Expr, Expr, Expr]:
    delta_inv = 1.0 / self.m_delta
    rhs = rhs_x
    if data.m > 0:
      self.work_z = self.m_z_reg_inv * rhs_z
      rhs = rhs + data.GT @ self.work_z
    if data.p > 0:
      rhs = rhs + delta_inv * (data.AT @ rhs_y)
    lhs_x = self.fac.solve(self.LT, self.D, rhs)
    lhs_y = delta_inv * (data.AT.T @ lhs_x) - delta_inv * rhs_y if data.p > 0 else zeros(0)
    lhs_z = (data.GT.T @ lhs_x - rhs_z) * self.m_z_reg_inv if data.m > 0 else zeros(0)
    return lhs_x, lhs_y, lhs_z

  def eval_P_x(self, data: KKTProblemData, alpha: float, x: Expr) -> Expr:
    return alpha * (data.P_utri @ x) + alpha * (self.P_strict_utri.T @ x)

  def eval_A_xn_and_AT_xt(self, data: KKTProblemData, alpha_n: float, alpha_t: float, xn: Expr, xt: Expr) -> tuple[Expr, Expr]:
    if data.p == 0:
      return zeros(0), zeros(data.n)
    return alpha_n * (data.AT.T @ xn), alpha_t * (data.AT @ xt)

  def eval_G_xn_and_GT_xt(self, data: KKTProblemData, alpha_n: float, alpha_t: float, xn: Expr, xt: Expr) -> tuple[Expr, Expr]:
    if data.m == 0:
      return zeros(0), zeros(data.n)
    return alpha_n * (data.GT.T @ xn), alpha_t * (data.GT @ xt)

  def update_P_strict_utri(self, data: KKTProblemData) -> None:
    P_pattern = pattern_of(data.P_utri)
    rows, cols = np.asarray(P_pattern.rows), np.asarray(P_pattern.cols)
    strict = np.flatnonzero(rows < cols)
    pattern, _ = SparsityPattern(P_pattern.shape, rows=tuple(rows[strict].tolist()), cols=tuple(cols[strict].tolist())).canonicalize()
    self.P_strict_utri = pack(gather(data.P_utri.values(), index(strict)), pattern)

  def update_data(self, data: KKTProblemData, options: KKTUpdateOptions) -> None:
    if options & KKTUpdateOptions.KKT_UPDATE_P:
      self.update_P_strict_utri(data)
    if options & KKTUpdateOptions.KKT_UPDATE_A:
      self.update_AT_A(data)

  def update_AT_A(self, data: KKTProblemData) -> None:
    if data.p == 0:
      return
    n = data.n
    rows, cols = np.asarray(pattern_of(data.AT).rows), np.asarray(pattern_of(data.AT).cols)
    left, right = [], []
    for k in range(data.p):
      in_col = np.flatnonzero(cols == k)
      s, t = np.meshgrid(in_col, in_col, indexing="ij")
      upper = rows[s] <= rows[t]
      left.append(s[upper])
      right.append(t[upper])
    if not left or all(len(a) == 0 for a in left):
      self.AT_A = empty_sparse(n, n)
      return
    left_arr, right_arr = np.concatenate(left), np.concatenate(right)
    target = rows[left_arr].astype(np.int64) * n + rows[right_arr]
    order = np.argsort(target, kind="stable")
    left_arr, right_arr, target = left_arr[order], right_arr[order], target[order]
    keys = np.unique(target)
    pattern, _ = SparsityPattern((n, n), rows=tuple((keys // n).tolist()), cols=tuple((keys % n).tolist())).canonicalize()
    position = np.searchsorted(keys, target)
    vals = data.AT.values()
    products = gather(vals, index(left_arr)) * gather(vals, index(right_arr))
    self.AT_A = pack(segment_sum(products, index(position), pattern.nnz), pattern)
