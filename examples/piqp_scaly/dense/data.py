"""PIQP 0.7.0's ``dense::Data`` (``dense/data.hpp``): the matrices stored whole."""

from __future__ import annotations

import numpy as np

import scaly as sc

from ..data import Problem
from .utils import row as row_vector
from .utils import upper_triangular


class DenseProblem(Problem):
  """PIQP's ``dense::Data``: ``P_utri`` holds zeros below the diagonal, ``AT`` and ``GT`` every entry."""

  @staticmethod
  def zero_matrix(rows: int, cols: int) -> sc.Expr:
    return sc.const(np.zeros((rows, cols)))

  @staticmethod
  def upper_triangular(P: sc.Expr) -> sc.Expr:
    return upper_triangular(P)

  def same_structure(self, new: sc.Expr, old: sc.Expr) -> bool:
    # a dense matrix of the checked shape fits, whatever its zeros
    return True

  def set_G_row_zero(self, row: int) -> None:
    keep = np.ones(self.m)
    keep[row] = 0.0
    self.GT = self.GT * row_vector(sc.const(keep))

  def P_diagonal(self) -> sc.Expr:
    """PIQP's dense ``extract_P_diag``: ``P_utri.diagonal()``."""
    return sc.diag(self.P_utri)
