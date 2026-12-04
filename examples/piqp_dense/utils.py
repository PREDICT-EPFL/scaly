"""Helpers of the dense solver that work on whole matrices. The vector helpers are in ``piqp_sparse.utils``."""

from __future__ import annotations

from functools import cache
from typing import Any

import numpy as np

import scaly as sc

from piqp_sparse.utils import I64


@cache
def _upper_row() -> sc.Function:
  """Row ``i`` of a matrix with the entries left of the diagonal set to zero."""

  @sc.function(sc.arg("i", sc.TensorType((), I64)), sc.arg("row", dtype=...), sc.arg("cols", dtype=...), name="upper_row")
  def upper_row(i: sc.Expr, row: sc.Expr, cols: sc.Expr) -> tuple[sc.Expr]:
    return (sc.where(cols < i, 0.0, row),)

  return upper_row


def upper_triangular(P: sc.Expr) -> sc.Expr:
  """PIQP's ``P.triangularView<Upper>()`` assigned to a dense matrix: ``P`` on and above the diagonal, zeros below.

  One loop over the rows compares column numbers with the row's: a mask of ``n x n`` constants
  would be folded into a table of that size in the generated C, where the loop stores ``n``.
  """
  n = P.shape[0]
  cols = sc.const(np.arange(n, dtype=np.int64), dtype=I64)
  _, (upper,) = sc.scan(_upper_row(), (), (P, sc.broadcast(cols)), length=n, index=True)
  return upper


@sc.function(sc.arg("j", sc.TensorType((), I64)), sc.arg("M", dtype=...), sc.arg("K", dtype=...), sc.arg("i", sc.TensorType((), I64)), name="lower_product_entry")
def _lower_product_entry(j: sc.Expr, M: sc.Expr, K: sc.Expr, i: sc.Expr) -> tuple[sc.Expr]:
  """Entry ``(i, j)`` of ``M K``: row ``i`` of ``M`` times column ``j`` of ``K``."""
  q, n = K.shape
  ks = sc.const(np.arange(q, dtype=np.int64), dtype=I64)
  return ((sc.gather(M, i * q + ks) * sc.gather(K, ks * n + j)).sum(),)


@sc.function(sc.arg("i", sc.TensorType((), I64)), sc.arg("M", dtype=...), sc.arg("K", dtype=...), name="lower_product_row")
def _lower_product_row(i: sc.Expr, M: sc.Expr, K: sc.Expr) -> tuple[sc.Expr]:
  """Row ``i`` of the lower triangle of ``M K``: its first ``i + 1`` entries, zeros after them."""
  _, (entries,) = sc.scan(_lower_product_entry, (), (sc.broadcast(M), sc.broadcast(K), sc.broadcast(i)), length=M.shape[0], trip=i + 1, index=True)
  return (entries,)


def lower_triangular_product(M: sc.Expr, K: sc.Expr) -> sc.Expr:
  """Eigen's ``triangularView<Lower>() = M * K`` for a product known to be symmetric: the lower triangle of ``M K``, zeros above it.

  Row ``i`` computes only its entries ``j <= i``, so the products above the diagonal are never
  computed, as in Eigen's triangular product.
  """
  _, (lower,) = sc.scan(_lower_product_row, (), (sc.broadcast(M), sc.broadcast(K)), length=M.shape[0], index=True)
  return lower


def named(groups: list[list[str]], tree: Any) -> dict[str, sc.Expr]:
  """The values of a loop's or a branch's nested argument, by name: ``groups`` lists the names of each group."""
  return {name: value for names, values in zip(groups, tree) for name, value in zip(names, values)}


def nested(groups: list[list[str]], values: dict[str, sc.Expr]) -> tuple[tuple[sc.Expr, ...], ...]:
  """Named values in the nesting of a loop's or a branch's argument: the inverse of ``named``."""
  return tuple(tuple(values[name] for name in names) for names in groups)


def row(v: sc.Expr) -> sc.Expr:
  """``v`` as a ``1 x size`` matrix, which multiplies each column ``j`` of a matrix by ``v[j]``."""
  return v.reshape((1, v.shape[0]))


def column(v: sc.Expr) -> sc.Expr:
  """``v`` as a ``size x 1`` matrix, which multiplies each row ``i`` of a matrix by ``v[i]``."""
  return v.reshape((v.shape[0], 1))
