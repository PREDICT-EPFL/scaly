"""A dense QP's data, PIQP 0.7.0's ``dense/data.hpp``: the sizes fixed at generation time and the values a solve reads.

The QP is the one ``piqp_sparse`` solves,

    minimize    1/2 x^T P x + c^T x
    subject to  A x = b,  h_l <= G x <= h_u,  x_l <= x <= x_u,

with ``P``, ``A`` and ``G`` dense. ``Data`` is ``piqp_sparse``'s, its matrices now ``n x n``,
``p x n`` and ``m x n`` arrays: PIQP's dense and sparse data hold the same fields.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

import numpy as np

import scaly as sc

from piqp_sparse.data import Data
from piqp_sparse.utils import BOOL, F64, I64, INF


@dataclass(frozen=True)
class Structure:
  """The sizes of a dense QP, which alone decide the generated code."""

  n: int  # number of variables
  p: int  # number of equality constraints
  m: int  # number of inequality constraints

  @classmethod
  def of(cls, P: np.ndarray, A: np.ndarray, G: np.ndarray) -> Structure:
    return cls(P.shape[0], A.shape[0], G.shape[0])


@cache
def _triangle_row(strict: bool) -> sc.Function:
  """Row ``i`` of a matrix with the entries left of the diagonal set to zero, and the diagonal one too when ``strict``."""

  @sc.function(sc.arg("i", sc.TensorType((), I64)), sc.arg("row", dtype=...), sc.arg("cols", dtype=...), name="strict_upper_row" if strict else "upper_row")
  def row(i: sc.Expr, row: sc.Expr, cols: sc.Expr) -> tuple[sc.Expr]:
    return (sc.where((cols <= i) if strict else (cols < i), 0.0, row),)

  return row


def upper_triangle(M: sc.Expr, *, strict: bool = False) -> sc.Expr:
  """``M``'s upper triangle, PIQP's ``triangularView<Upper>()``, or its strict part, with zeros elsewhere.

  One loop over the rows compares column numbers with the row's: a mask of ``n x n`` constants
  would be folded into a table of that size in the generated C, where the loop stores ``n``.
  """
  n = M.shape[0]
  cols = sc.const(np.arange(n, dtype=np.int64), dtype=I64)
  _, (upper,) = sc.scan(_triangle_row(strict), (), (M, sc.broadcast(cols)), length=n, index=True)
  return upper


def raw_types(s: Structure) -> tuple[sc.TensorType, ...]:
  """The types of the raw ``P, c, A, b, G, h_l, h_u, x_l, x_u``: ``P``, ``A`` and ``G`` whole."""
  matrices = {"P": (s.n, s.n), "A": (s.p, s.n), "G": (s.m, s.n)}
  vectors = {"c": s.n, "b": s.p, "h_l": s.m, "h_u": s.m, "x_l": s.n, "x_u": s.n}
  order = ("P", "c", "A", "b", "G", "h_l", "h_u", "x_l", "x_u")
  return tuple(sc.TensorType(matrices[k], F64) if k in matrices else sc.TensorType((vectors[k],), F64) for k in order)


def data_types(s: Structure) -> tuple[sc.TensorType, ...]:
  """The type of each field of ``Data`` for a structure, in order."""
  matrices = (sc.TensorType(shape, F64) for shape in ((s.n, s.n), (s.n,), (s.p, s.n), (s.p,), (s.m, s.n)))
  vectors = (sc.TensorType((size,), F64) for size in (s.m, s.m, s.n, s.n, s.n))
  masks = (sc.TensorType((size,), BOOL) for size in (s.m, s.m, s.n, s.n))
  return (*matrices, *vectors, *masks)


def make_data(
  s: Structure, P: sc.Expr, c: sc.Expr, A: sc.Expr, b: sc.Expr, G: sc.Expr, h_l: sc.Expr, h_u: sc.Expr, x_l: sc.Expr, x_u: sc.Expr
) -> Data:
  """The data PIQP's ``setup`` stores, before equilibration.

  ``P`` keeps its upper triangle, PIQP's ``P.triangularView<Upper>()``, and zeros below it. A row
  of ``G`` with both bounds infinite becomes ``-1 <= 0 x <= 1``, as PIQP's ``disable_inf_constraints``
  does with ``GT.col(row).setZero()``.
  """
  P = upper_triangle(P)
  h_l_finite, h_u_finite = h_l > -INF, h_u < INF
  disabled = ~h_l_finite & ~h_u_finite
  if s.m:
    G = sc.where(disabled.reshape((s.m, 1)), 0.0, G)
  h_l = sc.where(disabled, -1.0, sc.where(h_l_finite, h_l, -INF))
  h_u = sc.where(disabled, 1.0, sc.where(h_u_finite, h_u, INF))
  x_l_mask, x_u_mask = x_l > -INF, x_u < INF
  return Data(
    P=P,
    c=c,
    A=A,
    b=b,
    G=G,
    h_l=h_l,
    h_u=h_u,
    x_l=sc.where(x_l_mask, x_l, 0.0),
    x_u=sc.where(x_u_mask, x_u, 0.0),
    x_b_scaling=sc.const(np.ones(s.n)),
    h_l_mask=h_l_finite | disabled,
    h_u_mask=h_u_finite | disabled,
    x_l_mask=x_l_mask,
    x_u_mask=x_u_mask,
  )
