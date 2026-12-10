"""PIQP 0.7.0's ``sparse::Data`` (``sparse/data.hpp``): the matrices stored sparse, on patterns fixed at generation time."""

from __future__ import annotations

import numpy as np

import scaly as sc

from ..data import Problem
from ..utils import index, zeros
from .utils import empty_sparse, pattern_of, rows_cols, upper_triangular


class SparseProblem(Problem):
  """PIQP's ``sparse::Data``: ``P_utri``, ``AT`` and ``GT`` hold their stored entries only."""

  stores_pattern = True

  @staticmethod
  def zero_matrix(rows: int, cols: int) -> sc.Expr:
    return empty_sparse(rows, cols)

  @staticmethod
  def upper_triangular(P: sc.Expr) -> sc.Expr:
    return upper_triangular(P)

  def same_structure(self, new: sc.Expr, old: sc.Expr) -> bool:
    return new.type.pattern == old.type.pattern

  def set_G_row_zero(self, row: int) -> None:
    """Zero the stored entries of ``G``'s row ``row``, which is column ``row`` of ``GT``."""
    in_row = np.flatnonzero(np.asarray(pattern_of(self.GT).cols) == row)
    if len(in_row) > 0:
      self.GT = sc.pack(sc.index_set(self.GT.values(), index(in_row), zeros(len(in_row))), pattern_of(self.GT))

  def P_diagonal(self) -> sc.Expr:
    """PIQP's sparse ``extract_P_diag``: the stored diagonal entries of ``P_utri``.

    PIQP walks every stored entry and keeps those with row equal to column. Here the pattern is
    fixed when the solver is generated, so the positions of the diagonal entries are found then,
    and the generated code copies only those values. A diagonal entry ``P_utri`` does not store
    is zero.
    """
    rows, cols = rows_cols(self.P_utri)
    on_diagonal = np.flatnonzero(rows == cols)
    if len(on_diagonal) == 0:
      return zeros(self.n)
    return sc.index_set(zeros(self.n), index(cols[on_diagonal]), sc.gather(self.P_utri.values(), index(on_diagonal)))
