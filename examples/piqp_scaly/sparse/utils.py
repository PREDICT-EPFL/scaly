"""Helpers of the sparse backend that read a matrix's pattern, which is known when the solver is generated."""

from __future__ import annotations

import numpy as np

import scaly as sc

from ..utils import I64


def empty_sparse(rows: int, cols: int) -> sc.Expr:
  """A sparse ``rows x cols`` matrix with no stored entries, as ``SparseMat::resize`` leaves it."""
  pattern, _ = sc.SparsityPattern((rows, cols), rows=(), cols=()).canonicalize()
  return sc.pack(sc.const(np.zeros(0)), pattern)


def upper_triangular(P: sc.Expr) -> sc.Expr:
  """PIQP's ``P.triangularView<Upper>()``: the stored entries of ``P`` on and above the diagonal."""
  rows, cols = np.asarray(P.type.pattern.rows), np.asarray(P.type.pattern.cols)
  keep = np.flatnonzero(rows <= cols)
  pattern, _ = sc.SparsityPattern(P.shape, rows=tuple(rows[keep].tolist()), cols=tuple(cols[keep].tolist())).canonicalize()
  return sc.pack(sc.gather(P.values(), sc.const(keep, dtype=I64)), pattern)


def rows_cols(M: sc.Expr) -> tuple[np.ndarray, np.ndarray]:
  """The row and column of each stored entry of ``M``, in the order of ``M.values()``."""
  return np.asarray(M.type.pattern.rows, dtype=np.int64), np.asarray(M.type.pattern.cols, dtype=np.int64)
