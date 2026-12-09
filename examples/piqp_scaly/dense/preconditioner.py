"""PIQP 0.7.0's ``dense::RuizEquilibration`` (``dense/preconditioner.tpp``): the column maxima and diagonal scalings over whole rows and columns."""

from __future__ import annotations

import scaly as sc

from ..preconditioner import RuizEquilibration
from .utils import column, row


class DenseRuizEquilibration(RuizEquilibration):
  """PIQP's ``dense::RuizEquilibration``."""

  @staticmethod
  def kkt_column_max(P_utri: sc.Expr, AT: sc.Expr | None, GT: sc.Expr | None, x_b_scaling: sc.Expr, n: int, p: int, m: int) -> sc.Expr:
    delta_iter_x = sc.maximum(DenseRuizEquilibration.P_column_max(P_utri), x_b_scaling)
    parts = []
    if AT is not None:
      AT_abs = AT.abs()
      delta_iter_x = sc.maximum(delta_iter_x, AT_abs.max(axis=1))  # AT.row(k)
      parts.append(AT_abs.max(axis=0))  # AT.col(k)
    if GT is not None:
      GT_abs = GT.abs()
      delta_iter_x = sc.maximum(delta_iter_x, GT_abs.max(axis=1))  # GT.row(k)
      parts.append(GT_abs.max(axis=0))  # GT.col(k)
    return sc.concat([delta_iter_x, *parts]) if parts else delta_iter_x

  @staticmethod
  def P_column_max(P_utri: sc.Expr) -> sc.Expr:
    """PIQP's ``max(P_utri.col(k).head(k), P_utri.row(k).tail(n - k))``.

    ``P_utri`` is zero below the diagonal, so column ``k`` of ``P`` holds column ``k`` and row ``k`` of ``P_utri``.
    """
    P_abs = P_utri.abs()
    return sc.maximum(P_abs.max(axis=0), P_abs.max(axis=1))

  @staticmethod
  def scale_P(P_utri: sc.Expr, d: sc.Expr) -> sc.Expr:
    """Column ``k`` of ``P_utri``, then row ``k``, by ``d[k]``."""
    return P_utri * row(d) * column(d)

  @staticmethod
  def scale_matrix(M: sc.Expr, pre: sc.Expr, post: sc.Expr) -> sc.Expr:
    return column(pre) * M * row(post)

  @staticmethod
  def scale_values(M: sc.Expr, s: sc.Expr) -> sc.Expr:
    return M * s
