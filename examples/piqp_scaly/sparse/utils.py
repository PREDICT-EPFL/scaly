"""Helpers of the sparse backend that read a matrix's pattern, which is known when the solver is generated."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

import scaly as sc

from ..utils import I64

if TYPE_CHECKING:
  from scaly.ir.types import CanonicalPattern


def pattern_of(M: sc.Expr) -> CanonicalPattern:
  """The pattern of ``M``, which every matrix of this backend stores."""
  pattern = M.type.pattern
  assert pattern is not None, "the sparse backend's matrices store their pattern"
  return pattern


def empty_sparse(rows: int, cols: int) -> sc.Expr:
  """A sparse ``rows x cols`` matrix with no stored entries, as ``SparseMat::resize`` leaves it."""
  pattern, _ = sc.SparsityPattern((rows, cols), rows=(), cols=()).canonicalize()
  return sc.pack(sc.const(np.zeros(0)), pattern)


def upper_triangular(P: sc.Expr) -> sc.Expr:
  """PIQP's ``P.triangularView<Upper>()``: the stored entries of ``P`` on and above the diagonal."""
  P_pattern = pattern_of(P)
  rows, cols = np.asarray(P_pattern.rows), np.asarray(P_pattern.cols)
  keep = np.flatnonzero(rows <= cols)
  pattern, _ = sc.SparsityPattern(P_pattern.shape, rows=tuple(rows[keep].tolist()), cols=tuple(cols[keep].tolist())).canonicalize()
  return sc.pack(sc.gather(P.values(), sc.const(keep, dtype=I64)), pattern)


def rows_cols(M: sc.Expr) -> tuple[np.ndarray, np.ndarray]:
  """The row and column of each stored entry of ``M``, in the order of ``M.values()``."""
  pattern = pattern_of(M)
  return np.asarray(pattern.rows, dtype=np.int64), np.asarray(pattern.cols, dtype=np.int64)
