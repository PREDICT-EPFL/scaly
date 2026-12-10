"""PIQP 0.7.0's ``sparse::RuizEquilibration``: the column maxima and diagonal scalings over the stored entries of each matrix."""

from __future__ import annotations

import numpy as np

import scaly as sc

from ..preconditioner import RuizEquilibration
from ..utils import index
from .utils import pattern_of, rows_cols


class SparseRuizEquilibration(RuizEquilibration):
  """Every product and maximum runs over the stored entries of ``P_utri``, ``AT`` and ``GT`` only, with the row and column of each entry read from its pattern when the solver is generated."""

  @staticmethod
  def kkt_column_max(P_utri: sc.Expr, AT: sc.Expr | None, GT: sc.Expr | None, x_b_scaling: sc.Expr, n: int, p: int, m: int) -> sc.Expr:
    """Column ``j < n`` gathers ``P``'s column ``j``, row ``j`` of ``AT`` and ``GT``, and ``x_b_scaling[j]``. Column ``n + j`` is column ``j`` of ``AT`` and column ``n + p + j`` is column ``j`` of ``GT``."""
    values, ids = [x_b_scaling], [np.arange(n)]
    P_rows, P_cols = rows_cols(P_utri)
    if len(P_rows):
      # P_utri and its mirror below the diagonal
      P = P_utri.values().abs()
      above = np.flatnonzero(P_rows != P_cols)
      values += [P, sc.gather(P, index(above))]
      ids += [P_cols, P_rows[above]]
    for M, offset in ((AT, n), (GT, n + p)):
      if M is None:
        continue
      rows, cols = rows_cols(M)
      if len(rows):
        M_abs = M.values().abs()
        values += [M_abs, M_abs]
        ids += [rows, offset + cols]
    return sc.segment_max(sc.concat(values), index(np.concatenate(ids)), n + p + m, fill_value=0.0)

  @staticmethod
  def P_column_max(P_utri: sc.Expr) -> sc.Expr:
    """``P_utri`` is an upper triangle, so its mirror below the diagonal counts too."""
    n = P_utri.shape[0]
    rows, cols = rows_cols(P_utri)
    if len(rows) == 0:
      return sc.const(np.zeros(n))
    values = P_utri.values().abs()
    above = np.flatnonzero(rows != cols)
    values, ids = sc.concat([values, sc.gather(values, index(above))]), np.concatenate([cols, rows[above]])
    return sc.segment_max(values, index(ids), n, fill_value=0.0)

  @staticmethod
  def scale_P(P_utri: sc.Expr, d: sc.Expr) -> sc.Expr:
    return SparseRuizEquilibration.scale_matrix(P_utri, d, d)

  @staticmethod
  def scale_matrix(M: sc.Expr, pre: sc.Expr, post: sc.Expr) -> sc.Expr:
    """Entry ``(i, j)`` times ``pre[i] * post[j]``."""
    if pattern_of(M).nnz == 0:
      return M
    rows, cols = rows_cols(M)
    return sc.pack(M.values() * sc.gather(pre, index(rows)) * sc.gather(post, index(cols)), pattern_of(M))

  @staticmethod
  def scale_values(M: sc.Expr, s: sc.Expr) -> sc.Expr:
    """Over the stored entries only."""
    if pattern_of(M).nnz == 0:
      return M
    return sc.pack(M.values() * s, pattern_of(M))
