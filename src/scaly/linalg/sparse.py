"""Sparse Cholesky and LDL^T and their solves, as library Functions over loops that read the tables of ``symbolic.ldl``."""

from __future__ import annotations

import weakref
from dataclasses import dataclass
from functools import cache
from typing import Any

import numpy as np

from ..function.api import custom_derivative, function
from ..function.model import Function
from ..function.sugar import broadcast, scan
from ..function.tree import arg, group
from ..ir.expr import Expr, gather, not_equal, pack, scatter, values, where
from ..ir.types import CanonicalPattern, TensorType, dtypes
from . import symbolic
from .dense import _eps, _like, _name, _status
from .symbolic import LDLSymbolic, Ordering

_INDEX = TensorType((), dtypes.int64)
_STATUS = TensorType((), dtypes.int32)

# The tables the loops read, as two groups: those of the matrix and those of its factor. The first
# three of the factor's are the rows of L^T that the substitutions sweep.
_A_TABLES = ("a_ptr", "a_rows", "a_source", "diagonal")
_L_TABLES = ("lt_start", "lt_stop", "lt_cols", "r_ptr", "r_cols", "r_pos")
_LT_ROWS = _L_TABLES[:3]


@dataclass(frozen=True, eq=False)
class _Tables:
  """``symbolic.ldl``'s tables as the loops read them.

  The factor is stored as ``L^T`` row by row, Scaly's order for a sparse value: row ``k`` of
  ``L^T`` is column ``k`` of ``L``, its diagonal first, then its entries below the diagonal at
  ``lt_start[k] <= p < lt_stop[k]``, with ``lt_cols[p]`` their row in ``L``. ``r_ptr``, ``r_cols``
  and ``r_pos`` list row ``i`` of ``L`` below the diagonal: the columns ``k`` it has an entry in,
  ascending, and where that entry is stored. ``diagonal[j]`` is the position of the stored diagonal
  entry of column ``j`` of the permuted matrix among the matrix's values, or -1 when it is not
  stored, which a ``fill`` gather reads as zero.
  """

  analysis: LDLSymbolic
  arrays: dict[str, np.ndarray]

  def exprs(self, names: tuple[str, ...]) -> tuple[Expr, ...]:
    return tuple(Expr.const(self.arrays[name], dtype=dtypes.int64) for name in names)


# By digest and weakly held, so the tables live only as long as a Function that reads them.
_BY_DIGEST: weakref.WeakValueDictionary[str, _Tables] = weakref.WeakValueDictionary()


def _tables(pattern: CanonicalPattern, ordering: Ordering) -> _Tables:
  analysis = symbolic.ldl(pattern, ordering)
  if (cached := _BY_DIGEST.get(analysis.digest)) is not None:
    return cached
  n = analysis.n
  l_ptr, l_rows = np.asarray(analysis.l_ptr, dtype=np.int64), np.asarray(analysis.l_rows, dtype=np.int64)
  l_cols = np.repeat(np.arange(n, dtype=np.int64), np.diff(l_ptr))
  by_row = np.lexsort((l_cols, l_rows))
  a_ptr, a_rows, a_source = (np.asarray(t, dtype=np.int64) for t in (analysis.a_ptr, analysis.a_rows, analysis.a_source))
  a_cols = np.repeat(np.arange(n, dtype=np.int64), np.diff(a_ptr))
  diagonal = np.full(n, -1, dtype=np.int64)
  stored = a_rows == a_cols
  diagonal[a_cols[stored]] = a_source[stored]
  lt_rows = _triangle(_factor_patterns(analysis)[0], lower=False)
  arrays = {
    "a_ptr": a_ptr,
    "a_rows": a_rows,
    "a_source": a_source,
    "lt_start": lt_rows["start"],
    "lt_stop": lt_rows["stop"],
    "lt_cols": lt_rows["cols"],
    "r_ptr": np.concatenate([[0], np.cumsum(np.bincount(l_rows, minlength=n))]).astype(np.int64),
    "r_cols": l_cols[by_row],
    # entry p of the columns of L is stored after the diagonals of rows 0 to l_cols[p] of L^T
    "r_pos": (by_row + l_cols[by_row] + 1).astype(np.int64),
    "diagonal": diagonal,
  }
  return _BY_DIGEST.setdefault(analysis.digest, _Tables(analysis, arrays))


@cache
def _factor_patterns(analysis: LDLSymbolic) -> tuple[CanonicalPattern, CanonicalPattern, np.ndarray]:
  """The patterns of ``L^T`` and of ``L``, both with the diagonal, and for each stored entry of ``L`` the position of its value among ``L^T``'s."""
  n = analysis.n
  l_ptr = np.asarray(analysis.l_ptr, dtype=np.int64)
  # row k of L^T: its diagonal, then the rows of column k of L, ascending
  lt_ptr = l_ptr + np.arange(n + 1, dtype=np.int64)
  on_diagonal = np.zeros(lt_ptr[-1], dtype=bool)
  on_diagonal[lt_ptr[:-1]] = True
  lt_rows = np.repeat(np.arange(n, dtype=np.int64), np.diff(lt_ptr))
  lt_cols = np.empty(lt_ptr[-1], dtype=np.int64)
  lt_cols[on_diagonal] = np.arange(n, dtype=np.int64)
  lt_cols[~on_diagonal] = np.asarray(analysis.l_rows, dtype=np.int64)
  to_L = np.lexsort((lt_rows, lt_cols))
  LT = CanonicalPattern((n, n), tuple(lt_rows.tolist()), tuple(lt_cols.tolist()))
  L = CanonicalPattern((n, n), tuple(lt_cols[to_L].tolist()), tuple(lt_rows[to_L].tolist()))
  return LT, L, to_L.astype(np.int64)


def _group(names: tuple[str, ...]) -> Any:
  return group(*(arg(name, dtype=...) for name in names))


def _whole(tables: tuple[Expr, ...]) -> tuple[Any, ...]:
  """A group of tables that every step of a loop reads whole."""
  return tuple(broadcast(table) for table in tables)


def _ragged(body: Function, carry: Any, start: Expr, stop: Expr, length: int, *xs: Any) -> Any:
  """Run ``body`` over the entries ``start <= p < stop`` of a ragged table, ``body`` taking ``start`` last."""
  out, _ = scan(body, carry, (*xs, broadcast(start)), length=length, trip=stop - start, index=True)
  return out


# The factorization, left-looking: column j of the permuted matrix goes into a dense work column w,
# each column k with an entry in row j of L subtracts its contribution from row j down, and w then
# holds the pivot and column j of L, whose entries are cleared from w for the next column. Column k
# of L is row k of L^T, so the factorization writes L^T in Scaly's order as it goes.
#
# Every carry of these loops, and of the substitutions below, is updated in place: the inner loops
# thread the work column through the column step, which lowering proves link by link. The loops do
# not demand it with ``in_place``, which a derivative storing their trajectories would contradict;
# tests/linalg/test_sparse.py checks it in the generated C instead.


@function(
  arg("w", dtype=...),
  arg("t", _INDEX),
  arg("A", dtype=...),
  arg("a_rows", dtype=...),
  arg("a_source", dtype=...),
  arg("start", _INDEX),
  name="sparse_factor_load",
)
def _load(w: Expr, t: Expr, A: Expr, a_rows: Expr, a_source: Expr, start: Expr) -> Expr:
  """``w[a_rows[p]] = A[a_source[p]]`` for entry ``p = start + t`` of the permuted lower triangle."""
  p = start + t
  return scatter(w, gather(a_rows, p), gather(A, gather(a_source, p)), combine="set")


@function(
  arg("w", dtype=...),
  arg("t", _INDEX),
  arg("LTx", dtype=...),
  arg("lt_cols", dtype=...),
  arg("scale", dtype=...),
  arg("start", _INDEX),
  name="sparse_factor_axpy",
)
def _axpy(w: Expr, t: Expr, LTx: Expr, lt_cols: Expr, scale: Expr, start: Expr) -> Expr:
  """``w[lt_cols[p]] -= LTx[p] * scale`` for entry ``p = start + t`` of a column of ``L``."""
  p = start + t
  i = gather(lt_cols, p)
  return scatter(w, i, gather(w, i) - gather(LTx, p) * scale, combine="set")


@cache
def _update(kind: str) -> Function:
  """The contribution of the ``t``-th column ``k`` with an entry in row ``j`` of ``L``, subtracted from the work column from row ``j`` down."""

  @function(
    arg("w", dtype=...),
    arg("t", _INDEX),
    arg("LTx", dtype=...),
    arg("d", dtype=...),
    _group(_L_TABLES),
    arg("start", _INDEX),
    name=f"sparse_{kind}_update",
  )
  def update(w: Expr, t: Expr, LTx: Expr, d: Expr, l_tables: tuple[Expr, ...], start: Expr) -> Expr:
    _, lt_stop, lt_cols, _, r_cols, r_pos = l_tables
    q = start + t
    k, pos = gather(r_cols, q), gather(r_pos, q)
    entry = gather(LTx, pos)
    scale = gather(d, k) * entry if kind == "ldl" else entry
    return _ragged(_axpy, w, pos, gather(lt_stop, k), w.shape[0], broadcast(LTx), broadcast(lt_cols), broadcast(scale))

  return update


@function(
  arg("LTx", dtype=...),
  arg("w", dtype=...),
  arg("t", _INDEX),
  arg("lt_cols", dtype=...),
  arg("scale", dtype=...),
  arg("start", _INDEX),
  name="sparse_factor_store",
)
def _store(LTx: Expr, w: Expr, t: Expr, lt_cols: Expr, pivot: Expr, start: Expr) -> tuple[Expr, Expr]:
  """``LTx[p] = w[i] / pivot`` and ``w[i] = 0`` for entry ``p = start + t`` of the column, at row ``i = lt_cols[p]``.

  A division rather than a product with ``1 / pivot``, whose reciprocal overflows for a subnormal pivot.
  """
  p = start + t
  i = gather(lt_cols, p)
  return scatter(LTx, p, gather(w, i) / pivot, combine="set"), scatter(w, i, _like(w, 0.0), combine="set")


@cache
def _column(kind: str) -> Function:
  """Column ``j``: the pivot ``d[j]``, or the diagonal of ``L`` for Cholesky, the entries of ``L`` below it, and the status."""

  @function(
    arg("LTx", dtype=...),
    arg("d", dtype=...),
    arg("w", dtype=...),
    arg("status", _STATUS),
    arg("j", _INDEX),
    arg("A", dtype=...),
    _group(_A_TABLES),
    _group(_L_TABLES),
    name=f"sparse_{kind}_column",
  )
  def column(
    LTx: Expr, d: Expr, w: Expr, status: Expr, j: Expr, A: Expr, a_tables: tuple[Expr, ...], l_tables: tuple[Expr, ...]
  ) -> tuple[Expr, Expr, Expr, Expr]:
    a_ptr, a_rows, a_source, diagonal_source = a_tables
    lt_start, lt_stop, lt_cols, r_ptr, _, _ = l_tables
    n = w.shape[0]
    w = _ragged(_load, w, gather(a_ptr, j), gather(a_ptr, j + 1), n, broadcast(A), broadcast(a_rows), broadcast(a_source))
    w = _ragged(_update(kind), w, gather(r_ptr, j), gather(r_ptr, j + 1), n, broadcast(LTx), broadcast(d), _whole(l_tables))
    pivot = gather(w, j)
    diagonal = gather(A, gather(diagonal_source, j), mode="fill")
    if kind == "ldl":
      usable, value = (pivot.abs() > _eps(pivot) * diagonal.abs()) & pivot.isfinite(), pivot
    else:
      usable, value = pivot > _eps(A) * diagonal.abs(), pivot.sqrt()
    LTx, w = _ragged(_store, (LTx, w), gather(lt_start, j), gather(lt_stop, j), n, broadcast(lt_cols), broadcast(value))
    status = where(usable | not_equal(status, 0), status, _status(j + 1))
    return LTx, scatter(d, j, value, combine="set"), w, status

  return column


def _factor_parts(kind: str, A: Expr, tables: _Tables) -> tuple[Expr, Expr, Expr]:
  """``LTx``, ``d`` and the status of the matrix whose stored values, in canonical order, are ``A``.

  ``LTx`` holds the values of ``L^T`` row by row, with LDL^T's unit diagonal. Cholesky's diagonal
  is ``d``, which the substitutions read; only the factor that leaves ``cholesky`` stores it.
  """
  analysis = tables.analysis
  dtype = A.type.dtype
  zeros = lambda size: Expr.const(np.zeros(size, dtype=dtype.numpy()), dtype=dtype)  # noqa: E731
  LT_init = np.zeros(analysis.nnz_l + analysis.n, dtype=dtype.numpy())
  if kind == "ldl":
    LT_init[tables.arrays["lt_start"] - 1] = 1.0
  init = (Expr.const(LT_init, dtype=dtype), zeros(analysis.n), zeros(analysis.n), _status(0))
  (LTx, d, _, status), _ = scan(
    _column(kind),
    init,
    (broadcast(A), _whole(tables.exprs(_A_TABLES)), _whole(tables.exprs(_L_TABLES))),
    length=analysis.n,
    index=True,
  )
  return LTx, d, status


# The substitutions sweep the rows of a triangular matrix T stored row by row, Scaly's order, so
# they read its values where they are stored. Row i's strict triangle is one run of T's values,
# start[i] <= q < stop[i], with cols[q] the column of value q. A substitution with T reads each
# row as a dot product; one with T^T reads each row as a column of T^T and subtracts it as an
# axpy. Y holds one right-hand side per column.


@function(
  arg("Y", dtype=...),
  arg("t", _INDEX),
  arg("Tx", dtype=...),
  arg("cols", dtype=...),
  arg("y", dtype=...),
  arg("start", _INDEX),
  name="sparse_solve_axpy",
)
def _solve_axpy(Y: Expr, t: Expr, Tx: Expr, cols: Expr, y: Expr, start: Expr) -> Expr:
  """``Y[cols[q]] -= Tx[q] * y`` for value ``q = start + t`` of a row of ``T``."""
  q = start + t
  j = gather(cols, q)
  return scatter(Y, j, gather(Y, j, axis=0) - gather(Tx, q) * y, axis=0, combine="set")


@function(
  arg("s", dtype=...),
  arg("t", _INDEX),
  arg("Tx", dtype=...),
  arg("cols", dtype=...),
  arg("Y", dtype=...),
  arg("start", _INDEX),
  name="sparse_solve_dot",
)
def _solve_dot(s: Expr, t: Expr, Tx: Expr, cols: Expr, Y: Expr, start: Expr) -> Expr:
  """``s - Tx[q] * Y[cols[q]]`` for value ``q = start + t`` of a row of ``T``."""
  q = start + t
  return s - gather(Tx, q) * gather(Y, gather(cols, q), axis=0)


def _sweep_args() -> tuple[Any, ...]:
  """The inputs of one row of a substitution: the right-hand sides, the row, ``T``'s values, its diagonal and its row tables."""
  return (
    arg("Y", dtype=...),
    arg("i", _INDEX),
    arg("Tx", dtype=...),
    arg("d", dtype=...),
    arg("start", dtype=...),
    arg("stop", dtype=...),
    arg("cols", dtype=...),
  )


@cache
def _row_dot(kind: str) -> Function:
  """Row ``i`` of a substitution with ``T``: ``Y[i]`` loses ``T[i, j] Y[j]`` for each entry of the row's strict triangle in turn, then with Cholesky's diagonal ``Y[i] /= d[i]``.

  The sum starts from ``Y[i]`` rather than from zero, so no ``0.0 +`` survives unrolling: the
  addition of a zero is not folded, since it would turn ``-0.0`` into ``0.0``.
  """

  @function(*_sweep_args(), name=f"sparse_{kind}_row_dot")
  def row_dot(Y: Expr, i: Expr, Tx: Expr, d: Expr, start: Expr, stop: Expr, cols: Expr) -> Expr:
    y = _ragged(_solve_dot, gather(Y, i, axis=0), gather(start, i), gather(stop, i), Y.shape[0], broadcast(Tx), broadcast(cols), broadcast(Y))
    return scatter(Y, i, y / gather(d, i) if kind == "cholesky" else y, axis=0, combine="set")

  return row_dot


@cache
def _row_axpy(kind: str) -> Function:
  """Row ``i`` of a substitution with ``T^T``: with Cholesky's diagonal ``Y[i] /= d[i]`` first; then each column ``j`` of the row's strict triangle loses ``T[i, j] Y[i]``."""

  @function(*_sweep_args(), name=f"sparse_{kind}_row_axpy")
  def row_axpy(Y: Expr, i: Expr, Tx: Expr, d: Expr, start: Expr, stop: Expr, cols: Expr) -> Expr:
    y = gather(Y, i, axis=0)
    if kind == "cholesky":
      y = y / gather(d, i)
      Y = scatter(Y, i, y, axis=0, combine="set")
    return _ragged(_solve_axpy, Y, gather(start, i), gather(stop, i), Y.shape[0], broadcast(Tx), broadcast(cols), broadcast(y))

  return row_axpy


def _substitute(kind: str, LTx: Expr, d: Expr, B: Expr, tables: _Tables) -> Expr:
  """``K^{-1} B`` from the factor ``(LTx, d)`` of ``P K P^T``, for ``B`` in the original numbering.

  Both sweeps read the rows of ``L^T``: ``L Y = B`` as ``(L^T)^T Y = B``, rows ascending, then
  ``L^T X = Y``, rows from the last. These are QDLDL's column sweeps of ``L``, in its order.
  """
  analysis = tables.analysis
  n = analysis.n
  Y = gather(B, Expr.const(np.asarray(analysis.perm, dtype=np.int64), dtype=dtypes.int64), axis=0)
  sweep = (broadcast(LTx), broadcast(d), *_whole(tables.exprs(_LT_ROWS)))
  Y, _ = scan(_row_axpy(kind), Y, sweep, length=n, index=True)
  if kind == "ldl":
    Y = Y / d.reshape((n, *(1,) * (len(B.shape) - 1)))
  Y, _ = scan(_row_dot(kind), Y, sweep, length=n, index=True, reverse=True)
  return gather(Y, Expr.const(np.asarray(analysis.iperm, dtype=np.int64), dtype=dtypes.int64), axis=0)


# The matrix entries a factorization reads: of a pair stored in both triangles, the lower one.


def _read_coordinates(pattern: CanonicalPattern, tables: _Tables) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  source = tables.arrays["a_source"]
  return source, np.asarray(pattern.rows, dtype=np.int64)[source], np.asarray(pattern.cols, dtype=np.int64)[source]


def _symmetric_product(dK: Expr, X: Expr, pattern: CanonicalPattern, tables: _Tables) -> Expr:
  """``S X`` for the symmetric ``S`` that the read entries of the values ``dK`` stand for."""
  source, rows, cols = _read_coordinates(pattern, tables)
  off = rows != cols
  read = np.concatenate([source, source[off]])
  into, at = np.concatenate([rows, cols[off]]), np.concatenate([cols, rows[off]])
  index = lambda a: Expr.const(a, dtype=dtypes.int64)  # noqa: E731
  weights = gather(dK, index(read)).reshape((read.size, *(1,) * (len(X.shape) - 1)))
  zero = Expr.const(np.zeros(X.shape, dtype=X.type.dtype.numpy()), dtype=X.type.dtype)
  return scatter(zero, index(into), weights * gather(X, index(at), axis=0), axis=0, combine="add")


def _sampled_cotangent(B_bar: Expr, X: Expr, size: int, pattern: CanonicalPattern, tables: _Tables) -> Expr:
  """The values of ``-B_bar X^T`` on the read entries, both mirrored products on each off-diagonal one, and zero elsewhere."""
  source, rows, cols = _read_coordinates(pattern, tables)
  index = lambda a: Expr.const(a, dtype=dtypes.int64)  # noqa: E731
  axes = tuple(range(1, len(X.shape)))
  product = lambda r, c: (
    (gather(B_bar, index(r), axis=0) * gather(X, index(c), axis=0)).sum(axes) if axes else gather(B_bar, index(r)) * gather(X, index(c))
  )  # noqa: E731
  mirror = Expr.const((rows != cols).astype(X.type.dtype.numpy()), dtype=X.type.dtype)
  entries = -(product(rows, cols) + mirror * product(cols, rows))
  zero = Expr.const(np.zeros(size, dtype=X.type.dtype.numpy()), dtype=X.type.dtype)
  return scatter(zero, index(source), entries, combine="set")


# The library Functions, one per factorization and ordering, each a template over the pattern and
# the dtype of the matrix. Sparse values cross their boundaries in canonical, row-major order.


def _type_pattern(type_: TensorType) -> CanonicalPattern:
  """The pattern of a sparse type, which a sparse declaration guarantees."""
  assert type_.pattern is not None
  return type_.pattern


def _pattern(A: Expr) -> CanonicalPattern:
  return _type_pattern(A.type)


def _matrix(name: str) -> Any:
  return arg(name, dtype=..., pattern=..., layout="csr")


@cache
def _factorization(kind: str, ordering: Ordering, matrix: TensorType, transpose: bool = False) -> Function:
  """The factorization of one matrix type, whose factor outputs are declared nondifferentiable.

  The factor leaves as ``L^T`` as the factorization stores it with ``transpose``, and otherwise
  as ``L``, its values reordered once. The outputs' types depend on the analysis of the pattern,
  so the Function is built for each type rather than as a template over its pattern.
  """
  tables = _tables(_type_pattern(matrix), ordering)
  analysis = tables.analysis
  n, dtype = analysis.n, matrix.dtype
  LT_pattern, L_pattern, to_L = _factor_patterns(analysis)
  name = "LT" if transpose else "L"
  outputs = (
    arg(name, TensorType((n, n), dtype, diff=False, pattern=LT_pattern if transpose else L_pattern), layout="csr"),
    *((arg("d", TensorType((n,), dtype, diff=False)),) if kind == "ldl" else ()),
    arg("status", _STATUS),
  )
  token = f"{'f32_' if dtype == dtypes.float32 else ''}p{_type_pattern(matrix).digest[:8]}"
  index = lambda a: Expr.const(a, dtype=dtypes.int64)  # noqa: E731

  @function(arg("A", matrix, layout="csr"), outputs=group(*outputs), name=f"sparse_{kind}_{ordering}_{'transposed_' if transpose else ''}{token}")
  def factor(A: Expr) -> tuple[Expr, ...]:
    LTx, d, status = _factor_parts(kind, values(A), tables)
    if kind == "cholesky":
      LTx = scatter(LTx, index(tables.arrays["lt_start"] - 1), d, combine="set")
    out = pack(LTx, LT_pattern) if transpose else pack(gather(LTx, index(to_L)), L_pattern)
    return (out, status) if kind == "cholesky" else (out, d, status)

  return factor


@cache
def _solve(kind: str, ordering: Ordering) -> Function:
  """``(X, status)`` for ``K X = B``, with the implicit rules ``dX = K^{-1} (dB - dK X)``, ``B_bar = K^{-1} X_bar``, ``K_bar = -B_bar X^T``."""
  assume = "pos" if kind == "cholesky" else "sym"
  name = f"solve_{assume}_sparse_{ordering}"
  solve_outputs = group(arg("X", dtype=...), arg("status", _STATUS))

  def parts(K: Expr, B: Expr) -> tuple[Expr, Expr, Expr, Expr, _Tables]:
    tables = _tables(_pattern(K), ordering)
    Lx, d, status = _factor_parts(kind, values(K), tables)
    return _substitute(kind, Lx, d, B, tables), status, Lx, d, tables

  @function(_matrix("K"), arg("B", dtype=...), outputs=solve_outputs, name=name)
  def body(K: Expr, B: Expr) -> tuple[Expr, Expr]:
    X, status, *_ = parts(K, B)
    return X, status

  residuals = group(_matrix("K_"), arg("Lx", dtype=...), arg("d", dtype=...), arg("X_", dtype=...))

  @function(_matrix("K"), arg("B", dtype=...), outputs=group(solve_outputs, residuals), name=f"{name}_fwd")
  def fwd(K: Expr, B: Expr) -> tuple[tuple[Expr, Expr], tuple[Expr, Expr, Expr, Expr]]:
    X, status, Lx, d, _ = parts(K, B)
    return (X, status), (K, Lx, d, X)

  @function(residuals, group(arg("X_bar", dtype=...), arg("status_bar", _STATUS)), name=f"{name}_bwd")
  def bwd(saved: tuple[Expr, Expr, Expr, Expr], weights: tuple[Expr, Expr]) -> tuple[Expr, Expr]:
    (K, Lx, d, X), X_bar = saved, weights[0]
    tables = _tables(_pattern(K), ordering)
    B_bar = _substitute(kind, Lx, d, X_bar, tables)
    return pack(_sampled_cotangent(B_bar, X, _pattern(K).nnz, _pattern(K), tables), _pattern(K)), B_bar

  @function(residuals, group(_matrix("dK"), arg("dB", dtype=...)), outputs=solve_outputs, name=f"{name}_tangent")
  def tangent(saved: tuple[Expr, Expr, Expr, Expr], directions: tuple[Expr, Expr]) -> tuple[Expr, Expr]:
    """``dX = K^{-1} (dB - dK X)``, solved with the factorization and the solution of the call."""
    (K, Lx, d, X), (dK, dB) = saved, directions
    tables = _tables(_pattern(K), ordering)
    return _substitute(kind, Lx, d, dB - _symmetric_product(values(dK), X, _pattern(K), tables), tables), _status(0)

  return custom_derivative(body, fwd=fwd, tangent=tangent, bwd=bwd)


# Triangular solves with a sparse triangular matrix T read its values where they are stored, with
# the row sweeps of the factorizations' solves.


@cache
def _triangle(pattern: CanonicalPattern, lower: bool) -> dict[str, np.ndarray]:
  """``start``, ``stop`` and ``cols``: the run of each row's strict triangle among ``T``'s values and the column of each value; ``diagonal``: the position of each stored diagonal entry, or -1.

  The values are stored row by row with columns ascending, so a row's entries left of the
  diagonal open it and those right of it close it.
  """
  n = pattern.shape[0]
  rows, cols = np.asarray(pattern.rows, dtype=np.int64), np.asarray(pattern.cols, dtype=np.int64)
  strict = np.bincount(rows[cols < rows if lower else cols > rows], minlength=n)
  row_ptr = np.concatenate([[0], np.cumsum(np.bincount(rows, minlength=n))]).astype(np.int64)
  start = row_ptr[:-1] if lower else row_ptr[1:] - strict
  diagonal = np.full(n, -1, dtype=np.int64)
  on = np.flatnonzero(rows == cols)
  diagonal[rows[on]] = on
  return {"start": start, "stop": start + strict, "cols": cols, "diagonal": diagonal}


@cache
def _triangular_substitution(lower: bool, trans: bool, unit: bool) -> Function:
  """``X`` with ``T X = B``, or ``T^T X = B``, for a sparse triangular ``T`` and ``B`` shaped ``(n, k)``."""
  forward = lower != trans

  @function(_matrix("T"), arg("B", dtype=...), outputs=arg("X", dtype=...), name=f"sparse_{_name(lower, trans, unit)}")
  def substitution(T: Expr, B: Expr) -> Expr:
    tables = _triangle(_pattern(T), lower)
    index = lambda name: Expr.const(tables[name], dtype=dtypes.int64)  # noqa: E731
    n, entries = T.shape[0], values(T)
    # Without a unit diagonal, the sweeps of a Cholesky factor divide by it; a diagonal entry that
    # is not stored reads as zero and gives infinities or NaN, as a zero one does.
    d = _like(entries, np.ones(n)) if unit else gather(entries, index("diagonal"), mode="fill")
    sweep = (broadcast(entries), broadcast(d), broadcast(index("start")), broadcast(index("stop")), broadcast(index("cols")))
    kind = "ldl" if unit else "cholesky"
    X, _ = scan((_row_axpy if trans else _row_dot)(kind), B, sweep, length=n, index=True, reverse=not forward)
    return X

  return substitution


@cache
def _triangular(lower: bool, trans: bool, unit: bool) -> Function:
  """The substitution with reverse rules: ``B_bar`` a solve with the transposed matrix, ``T_bar`` the outer product sampled on the entries read."""
  name = _name(lower, trans, unit)

  @function(
    _matrix("T"), arg("B", dtype=...), outputs=group(arg("X", dtype=...), group(_matrix("T_"), arg("X_", dtype=...))), name=f"sparse_{name}_fwd"
  )
  def fwd(T: Expr, B: Expr) -> tuple[Expr, tuple[Expr, Expr]]:
    X = _triangular_substitution(lower, trans, unit)(T, B)
    return X, (T, X)

  @function(group(_matrix("T"), arg("X", dtype=...)), arg("X_bar", dtype=...), name=f"sparse_{name}_bwd")
  def bwd(residuals: tuple[Expr, Expr], X_bar: Expr) -> tuple[Expr, Expr]:
    T, X = residuals
    pattern = _pattern(T)
    B_bar = _triangular_substitution(lower, not trans, unit)(T, X_bar)
    rows, cols = np.asarray(pattern.rows, dtype=np.int64), np.asarray(pattern.cols, dtype=np.int64)
    read = np.flatnonzero((rows > cols if lower else rows < cols) | ((rows == cols) & (not unit)))
    index = lambda a: Expr.const(a, dtype=dtypes.int64)  # noqa: E731
    # T_bar = -B_bar X^T, or -X B_bar^T with trans, on the entries the solve reads.
    first, second = (X, B_bar) if trans else (B_bar, X)
    entries = -(gather(first, index(rows[read]), axis=0) * gather(second, index(cols[read]), axis=0)).sum(1)
    zero = Expr.const(np.zeros(pattern.nnz, dtype=X.type.dtype.numpy()), dtype=X.type.dtype)
    return pack(scatter(zero, index(read), entries, combine="set"), pattern), B_bar

  return custom_derivative(_triangular_substitution(lower, trans, unit), fwd=fwd, bwd=bwd)


def solve_triangular(T: Expr, B: Expr, lower: bool, trans: bool, unit: bool) -> Expr:
  _sparse_matrix("solve_triangular", T)
  return _triangular(lower, trans, unit)(T, B)


def permutation(pattern: CanonicalPattern, ordering: Ordering) -> np.ndarray:
  perm = np.asarray(symbolic.ldl(pattern, ordering).perm, dtype=np.int64)
  perm.flags.writeable = False
  return perm


def _sparse_matrix(name: str, A: Expr) -> None:
  if A.type.dtype not in (dtypes.float32, dtypes.float64):
    raise TypeError(f"{name} takes a float32 or float64 matrix, got {A.type.dtype}")
  if len(A.shape) != 2:
    raise ValueError(f"{name} takes one sparse matrix, not a stack of them, got shape {A.shape}")
  if A.shape[0] != A.shape[1]:
    raise ValueError(f"{name} needs a square matrix, got shape {A.shape}")


def _declared(A: Expr) -> TensorType:
  """The type a factorization declares for its matrix: ``A``'s shape, dtype and pattern."""
  return TensorType(A.shape, A.type.dtype, pattern=A.type.pattern)


def cholesky(A: Expr, ordering: Ordering, transpose: bool) -> tuple[Expr, Expr]:
  _sparse_matrix("cholesky", A)
  return _factorization("cholesky", ordering, _declared(A), transpose)(A)


def ldl(A: Expr, ordering: Ordering, transpose: bool) -> tuple[Expr, Expr, Expr]:
  _sparse_matrix("ldl", A)
  return _factorization("ldl", ordering, _declared(A), transpose)(A)


def solve(K: Expr, B: Expr, assume: str, ordering: Ordering) -> tuple[Expr, Expr]:
  _sparse_matrix("solve", K)
  return _solve("cholesky" if assume == "pos" else "ldl", ordering)(K, B)
