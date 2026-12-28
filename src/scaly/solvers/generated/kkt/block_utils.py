"""Stacked block helpers for the multistage block Cholesky KKT solver."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, overload

import numpy as np

from ....ir.expr import Expr, concat, matmul, pack, pad, swapaxes, take, to_dense, values as stored_values, where
from ....ir.types import CanonicalPattern, SparsityPattern
from ..common import index
from .periodic import EntryLoop, Read
from .sparse import pattern_of

if TYPE_CHECKING:
  from .block_structure import Placement


def transpose_by_stages(M: Expr) -> Expr:
  """Transpose a sparse matrix stage by stage with `EntryLoop`."""
  pattern = pattern_of(M)
  transposed, order = SparsityPattern((M.shape[1], M.shape[0]), rows=tuple(pattern.cols), cols=tuple(pattern.rows)).canonicalize()
  if transposed.nnz == 0:
    return pack(M.values(), transposed)
  return pack(EntryLoop([Read(M.values(), np.asarray(order, dtype=np.int64))], transposed.nnz).map(lambda v: v), transposed)


def stacked_zeros(stages: range, *shape: int) -> Expr:
  return Expr.const(np.zeros((len(stages), *shape)))


def block_of(starts: np.ndarray, j: int) -> int:
  return int(np.searchsorted(starts, j, side="right")) - 1


def scatter_blocks(values: Expr, placements: tuple[Placement, ...], kind: str, stages: range, shape: tuple[int, int]) -> Expr | None:
  rows, cols = shape
  blocks = [[(k, p.row, p.col) for k, p in enumerate(placements) if p.kind == kind and p.block == stage] for stage in stages]
  present = [bool(entries) for entries in blocks]
  if not any(present):
    return None
  if not all(present):
    raise ValueError(f"the layout's segment {stages} holds {kind} blocks both with and without entries")
  positions = np.array([t * rows * cols + row * cols + col for t, entries in enumerate(blocks) for _, row, col in entries], dtype=np.int64)
  ks = np.array([k for entries in blocks for k, _, _ in entries], dtype=np.int64)
  flat = EntryLoop([Read(values, ks)], len(ks), positions).scatter(Expr.const(np.zeros(len(stages) * rows * cols)), lambda v: v, "set")
  return flat.reshape((len(stages), rows, cols))


def packed_blocks(values: Expr, placements: tuple[Placement, ...], kind: str, stages: range, shape: tuple[int, int]) -> Expr | None:
  blocks = [sorted((p.row, p.col, k) for k, p in enumerate(placements) if p.kind == kind and p.block == stage) for stage in stages]
  if not any(blocks):
    return None
  places = [(row, col) for row, col, _ in blocks[0]]
  if any([(row, col) for row, col, _ in entries] != places for entries in blocks):
    raise ValueError(f"the layout's segment {stages} holds {kind} blocks with different patterns")
  if len(places) == shape[0] * shape[1]:
    return scatter_blocks(values, placements, kind, stages, shape)
  pattern = canonical(shape, [row for row, _ in places], [col for _, col in places])
  ks = np.array([k for entries in blocks for _, _, k in entries], dtype=np.int64)
  stored = EntryLoop([Read(values, ks)], len(ks)).map(lambda v: v)
  return pack(stored.reshape((len(stages), len(places))), pattern)


def restricted(X: Expr | None, places: Sequence[tuple[int, int]]) -> Expr | None:
  if X is None or not places:
    return X
  rows, cols = X.shape[-2:]
  if len(places) == rows * cols:
    return dense(X)
  pattern = canonical((rows, cols), [i for i, _ in places], [j for _, j in places])
  stored = X.type.pattern
  if stored == pattern:
    return X
  if stored is not None:
    position = {(i, j): k for k, (i, j) in enumerate(zip(stored.rows, stored.cols, strict=True))}
    if all(place in position for place in places):
      return pack(take(stored_values(X), index(np.array([position[place] for place in places])), axis=-1), pattern)
    X = to_dense(X)
  flat = X.reshape((X.shape[0], rows * cols))
  return pack(take(flat, index(np.array([i * cols + j for i, j in places])), axis=-1), pattern)


def canonical(shape: tuple[int, int], rows: Sequence[int], cols: Sequence[int]) -> CanonicalPattern:
  pattern, _ = SparsityPattern(shape, rows=tuple(int(i) for i in rows), cols=tuple(int(j) for j in cols)).canonicalize()
  return pattern


def dense(X: Expr | None) -> Expr | None:
  return X if X is None or X.type.pattern is None else to_dense(X)


def _kept(X: Expr, keep: Callable[[np.ndarray, np.ndarray], np.ndarray]) -> Expr:
  pattern = X.type.pattern
  assert pattern is not None
  rows, cols = np.asarray(pattern.rows, dtype=np.int64), np.asarray(pattern.cols, dtype=np.int64)
  kept = keep(rows, cols)
  if kept.all():
    return X
  return pack(take(stored_values(X), index(np.flatnonzero(kept)), axis=-1), canonical(pattern.shape, rows[kept], cols[kept]))


def padded(X: Expr, rows: int, cols: int) -> Expr:
  pattern = X.type.pattern
  assert pattern is not None
  return pack(stored_values(X), canonical((rows, cols), pattern.rows, pattern.cols))


def _stored_zeros(X: Expr, count: int) -> Expr:
  pattern = X.type.pattern
  assert pattern is not None
  return pack(Expr.const(np.zeros((count, pattern.nnz))), pattern)


def column(X: Expr | None, v: Expr | None) -> Expr | None:
  return None if X is None or v is None else dense(X @ v.reshape((v.shape[0], v.shape[1], 1)))


def product(X: Expr | None, Y: Expr | None) -> Expr | None:
  return None if X is None or Y is None else X @ swapaxes(Y, -1, -2)


def sampled_product(X: Expr | None, Y: Expr | None, places: Sequence[tuple[int, int]]) -> Expr | None:
  if X is None or Y is None or not places or len(places) == X.shape[-2] * Y.shape[-2] or X.type.pattern is None or Y.type.pattern is None:
    return product(X, Y)
  pattern = canonical((X.shape[-2], Y.shape[-2]), [i for i, _ in places], [j for _, j in places])
  return matmul(X, swapaxes(Y, -1, -2), sampled=pattern)


def add_blocks(*blocks: Expr | None) -> Expr | None:
  present = [X for X in blocks if X is not None]
  if any(X.type.pattern is None for X in present) and any(X.type.pattern is not None for X in present):
    present = [to_dense(X) for X in present]
  return None if not present else sum(present[1:], present[0])


def transposed_times(X: Expr, v: Expr) -> Expr:
  row = v.reshape((v.shape[0], 1, v.shape[1])) if len(v.shape) == 2 else v.reshape((1, 1, v.shape[0]))
  return to_dense(row @ X).reshape((X.shape[0], X.shape[2]))


@overload
def lower(X: Expr) -> Expr: ...
@overload
def lower(X: None) -> None: ...
def lower(X: Expr | None) -> Expr | None:
  if X is None:
    return None
  if X.type.pattern is not None:
    return _kept(X, lambda i, j: i >= j)
  rows, cols = X.shape[-2:]
  return where(Expr.const(np.tri(rows, cols, dtype=bool)), X, 0.0)


@overload
def strictly_lower(X: Expr) -> Expr: ...
@overload
def strictly_lower(X: None) -> None: ...
def strictly_lower(X: Expr | None) -> Expr | None:
  if X is None:
    return None
  if X.type.pattern is not None:
    return _kept(X, lambda i, j: i > j)
  rows, cols = X.shape[-2:]
  return where(Expr.const(np.tri(rows, cols, k=-1, dtype=bool)), X, 0.0)


def from_previous_stage(to_next: list[Expr | None], r: int, stages: range, shape: tuple[int, int]) -> Expr | None:
  rows, cols = shape
  received = None
  previous, own = to_next[r - 1] if r > 0 else None, to_next[r]
  shifted = [X for X in (previous, own) if X is not None]
  if shifted and all(X.type.pattern is not None for X in shifted):
    return _from_previous_stage_sparse(previous, own, stages, shape)
  previous, own = dense(previous), dense(own)
  if previous is not None:
    last = previous[previous.shape[0] - 1]
    first = pad(last, ((0, rows - last.shape[0]), (0, cols - last.shape[1]))).reshape((1, rows, cols))
    received = pad(first, ((0, len(stages) - 1), (0, 0), (0, 0)))
  if own is not None and len(stages) > 1:
    sent = own[: len(stages) - 1]
    received = add_blocks(received, pad(sent, ((1, 0), (0, rows - sent.shape[1]), (0, cols - sent.shape[2]))))
  return received


def _from_previous_stage_sparse(previous: Expr | None, own: Expr | None, stages: range, shape: tuple[int, int]) -> Expr | None:
  rows, cols = shape
  received = None
  if previous is not None:
    first = padded(previous[previous.shape[0] - 1 :], rows, cols)
    received = first if len(stages) == 1 else concat([first, _stored_zeros(first, len(stages) - 1)], axis=0)
  if own is not None and len(stages) > 1:
    sent = padded(own[: len(stages) - 1], rows, cols)
    received = add_blocks(received, concat([_stored_zeros(sent, 1), sent], axis=0))
  return received


def from_next_stage(x: tuple[Expr | None, ...], r: int, stages: range, o: int) -> Expr:
  own = x[r]
  assert own is not None
  received = pad(own[1:, :o], ((0, 1), (0, 0))) if len(stages) > 1 else None
  following = x[r + 1] if r + 1 < len(x) else None
  if following is not None:
    received = add_blocks(received, pad(following[0:1, :o], ((len(stages) - 1, 0), (0, 0))))
  return stacked_zeros(stages, o) if received is None else received
