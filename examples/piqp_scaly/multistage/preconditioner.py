"""The sparse backend's Ruiz equilibration with its loops over stored entries run by stages, so that their index tables do not grow with the horizon."""

from __future__ import annotations

import numpy as np

import scaly as sc

from ..sparse import SparseRuizEquilibration
from ..sparse.utils import pattern_of, rows_cols
from .periodic import EntryLoop, Read


class MultistageRuizEquilibration(SparseRuizEquilibration):
  """``SparseRuizEquilibration`` whose column maxima and scalings run each stretch of entries that repeats stage after stage as a loop over the stages, with `EntryLoop`."""

  @staticmethod
  def kkt_column_max(P_utri: sc.Expr, AT: sc.Expr | None, GT: sc.Expr | None, x_b_scaling: sc.Expr, n: int, p: int, m: int) -> sc.Expr:
    """As ``SparseRuizEquilibration.kkt_column_max``: the maximum of the column's entries, zero for an empty column, entry by entry into the columns."""
    target = sc.const(np.zeros(n + p + m))
    target = EntryLoop([Read(x_b_scaling)], n, np.arange(n)).scatter(target, lambda x: x, "max")
    P_rows, P_cols = rows_cols(P_utri)
    if len(P_rows):
      # P_utri and its mirror below the diagonal
      P = P_utri.values()
      target = EntryLoop([Read(P)], len(P_rows), P_cols).scatter(target, lambda v: v.abs(), "max")
      above = np.flatnonzero(P_rows != P_cols)
      if len(above):
        target = EntryLoop([Read(P, above)], len(above), P_rows[above]).scatter(target, lambda v: v.abs(), "max")
    for M, offset in ((AT, n), (GT, n + p)):
      if M is None:
        continue
      rows, cols = rows_cols(M)
      if len(rows):
        target = EntryLoop([Read(M.values())], len(rows), rows).scatter(target, lambda v: v.abs(), "max")
        target = EntryLoop([Read(M.values())], len(rows), offset + cols).scatter(target, lambda v: v.abs(), "max")
    return target

  @staticmethod
  def P_column_max(P_utri: sc.Expr) -> sc.Expr:
    """``P_utri`` is an upper triangle, so its mirror below the diagonal counts too."""
    n = P_utri.shape[0]
    target = sc.const(np.zeros(n))
    rows, cols = rows_cols(P_utri)
    if len(rows) == 0:
      return target
    P = P_utri.values()
    target = EntryLoop([Read(P)], len(rows), cols).scatter(target, lambda v: v.abs(), "max")
    above = np.flatnonzero(rows != cols)
    if len(above):
      target = EntryLoop([Read(P, above)], len(above), rows[above]).scatter(target, lambda v: v.abs(), "max")
    return target

  @staticmethod
  def scale_P(P_utri: sc.Expr, d: sc.Expr) -> sc.Expr:
    return MultistageRuizEquilibration.scale_matrix(P_utri, d, d)

  @staticmethod
  def scale_matrix(M: sc.Expr, pre: sc.Expr, post: sc.Expr) -> sc.Expr:
    """Entry ``(i, j)`` times ``pre[i] * post[j]``."""
    if pattern_of(M).nnz == 0:
      return M
    rows, cols = rows_cols(M)
    values = EntryLoop([Read(M.values()), Read(pre, rows), Read(post, cols)], len(rows)).map(lambda v, a, b: v * a * b)
    return sc.pack(values, pattern_of(M))
