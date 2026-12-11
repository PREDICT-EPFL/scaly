"""The sparse backend's data with ``A`` and ``G`` transposed by stages, so that the permutation's index table does not grow with the horizon."""

from __future__ import annotations

import numpy as np

import scaly as sc

from ..sparse import SparseProblem
from ..sparse.utils import rows_cols
from .periodic import EntryLoop, Read


class MultistageProblem(SparseProblem):
  """``SparseProblem`` whose transpose reads ``M``'s values through `EntryLoop`, a loop over the stages for the entries that repeat stage after stage."""

  @staticmethod
  def transpose(M: sc.Expr) -> sc.Expr:
    """``M`` transposed: its values in the row-major order of ``M^T``'s pattern."""
    rows, cols = rows_cols(M)
    pattern, order = sc.SparsityPattern((M.shape[1], M.shape[0]), rows=tuple(cols.tolist()), cols=tuple(rows.tolist())).canonicalize()
    if pattern.nnz == 0:
      return sc.pack(M.values(), pattern)
    values = EntryLoop([Read(M.values(), np.asarray(order, dtype=np.int64))], pattern.nnz).map(lambda v: v)
    return sc.pack(values, pattern)


