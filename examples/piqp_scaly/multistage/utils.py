"""Helpers of the multistage backend: the stacked blocks of a segment of stages, where an entry lands, and the block products, where None is a block that does not exist.

A block that keeps its pattern is a sparse tensor whose pattern every stage of the segment shares,
``(len(stages), rows, cols)`` with one ``rows x cols`` pattern. The helpers keep that pattern where
Scaly's own operation would store more entries: the triangles, padding and the shift by one stage.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, overload

import numpy as np

import scaly as sc

from ..sparse.utils import pattern_of
from ..utils import index
from .periodic import EntryLoop, Read

if TYPE_CHECKING:
  from scaly.ir.types import CanonicalPattern

  from .block_structure import Placement


def transpose_by_stages(M: sc.Expr) -> sc.Expr:
  """``M^T`` for a sparse ``M``, its values reordered stage by stage with `EntryLoop`, so the index table holds one stage's entries whatever the horizon."""
  pattern = pattern_of(M)
  transposed, order = sc.SparsityPattern((M.shape[1], M.shape[0]), rows=tuple(pattern.cols), cols=tuple(pattern.rows)).canonicalize()
  if transposed.nnz == 0:
    return sc.pack(M.values(), transposed)
  return sc.pack(EntryLoop([Read(M.values(), np.asarray(order, dtype=np.int64))], transposed.nnz).map(lambda v: v), transposed)


def stacked_zeros(stages: range, *shape: int) -> sc.Expr:
  """Zeros for the blocks of the stages ``stages``: one ``shape`` block per stage."""
  return sc.const(np.zeros((len(stages), *shape)))


def block_of(starts: np.ndarray, j: int) -> int:
  """The block whose first variable is the last one at or before ``j``."""
  return int(np.searchsorted(starts, j, side="right")) - 1


def scatter_blocks(values: sc.Expr, placements: tuple[Placement, ...], kind: str, stages: range, shape: tuple[int, int]) -> sc.Expr | None:
  """The ``kind`` blocks of the segment ``stages`` as one ``(len(stages), *shape)`` array, ``values[k]`` at ``placements[k]``; None when they have no entry.

  The layout keeps a block present or absent along a whole segment, so the segment's blocks either all have
  entries or none has.
  """
  rows, cols = shape
  # per stage of the segment, the entries of its block: (position in values, row, column)
  blocks = [[(k, p.row, p.col) for k, p in enumerate(placements) if p.kind == kind and p.block == stage] for stage in stages]
  present = [bool(entries) for entries in blocks]
  if not any(present):
    return None
  if not all(present):
    raise ValueError(f"the layout's segment {stages} holds {kind} blocks both with and without entries")
  # array[t] is the block of stage stages[t], so entry (row, col) of it is at t * rows * cols + row * cols + col
  positions = np.array([t * rows * cols + row * cols + col for t, entries in enumerate(blocks) for _, row, col in entries], dtype=np.int64)
  ks = np.array([k for entries in blocks for k, _, _ in entries], dtype=np.int64)
  # the entries repeat stage after stage, so the scatter runs by stages with `EntryLoop`
  flat = EntryLoop([Read(values, ks)], len(ks), positions).scatter(sc.const(np.zeros(len(stages) * rows * cols)), lambda v: v, "set")
  return flat.reshape((len(stages), rows, cols))


def packed_blocks(values: sc.Expr, placements: tuple[Placement, ...], kind: str, stages: range, shape: tuple[int, int]) -> sc.Expr | None:
  """As `scatter_blocks`, but the blocks keep the pattern of their entries: ``values[k]`` stored at ``placements[k]``, the other entries not stored.

  The layout cuts the segments where the entries of a block change, so every stage of ``stages``
  has its entries at the same places, and they share one pattern. Blocks with every entry stored
  are `scatter_blocks`' dense ones, whose products need no index tables.
  """
  # per stage of the segment, the entries of its block in row-major order: (row, column, position in values)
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
  # the entries repeat stage after stage, so the gather runs by stages with `EntryLoop`
  stored = EntryLoop([Read(values, ks)], len(ks)).map(lambda v: v)
  return sc.pack(stored.reshape((len(stages), len(places))), pattern)


def restricted(X: sc.Expr | None, places: Sequence[tuple[int, int]]) -> sc.Expr | None:
  """The blocks ``X`` stored as `packed_blocks` stores them: only the entries at ``places``, in row-major order, or dense when every entry is there.

  A sum of products of blocks has the pattern of its terms, and stores every entry once one term is
  dense. ``places`` is the pattern of the sum computed on the patterns of the terms' operands.
  """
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
      return sc.pack(sc.take(sc.values(X), index(np.array([position[place] for place in places])), axis=-1), pattern)
    X = sc.to_dense(X)
  flat = X.reshape((X.shape[0], rows * cols))
  return sc.pack(sc.take(flat, index(np.array([i * cols + j for i, j in places])), axis=-1), pattern)


def canonical(shape: tuple[int, int], rows: Sequence[int], cols: Sequence[int]) -> CanonicalPattern:
  """The pattern of the entries at ``rows`` and ``cols`` of a ``shape`` block, its values in row-major order."""
  pattern, _ = sc.SparsityPattern(shape, rows=tuple(int(i) for i in rows), cols=tuple(int(j) for j in cols)).canonicalize()
  return pattern


def dense(X: sc.Expr | None) -> sc.Expr | None:
  """``X`` with zeros stored where its pattern has no entry; a dense ``X`` unchanged."""
  return X if X is None or X.type.pattern is None else sc.to_dense(X)


def _kept(X: sc.Expr, keep: Callable[[np.ndarray, np.ndarray], np.ndarray]) -> sc.Expr:
  """The entries of the blocks of the sparse ``X`` whose row and column ``keep`` accepts, in a pattern of these alone."""
  pattern = X.type.pattern
  assert pattern is not None
  rows, cols = np.asarray(pattern.rows, dtype=np.int64), np.asarray(pattern.cols, dtype=np.int64)
  kept = keep(rows, cols)
  if kept.all():
    return X
  return sc.pack(sc.take(sc.values(X), index(np.flatnonzero(kept)), axis=-1), canonical(pattern.shape, rows[kept], cols[kept]))


def padded(X: sc.Expr, rows: int, cols: int) -> sc.Expr:
  """Each block of the sparse ``X`` padded with entries it does not store to ``rows x cols``, as ``sc.pad`` at the end of its last two axes."""
  pattern = X.type.pattern
  assert pattern is not None
  return sc.pack(sc.values(X), canonical((rows, cols), pattern.rows, pattern.cols))


def _stored_zeros(X: sc.Expr, count: int) -> sc.Expr:
  """``count`` blocks with the pattern of the sparse ``X``, every stored value zero."""
  pattern = X.type.pattern
  assert pattern is not None
  return sc.pack(sc.const(np.zeros((count, pattern.nnz))), pattern)


def column(X: sc.Expr | None, v: sc.Expr | None) -> sc.Expr | None:
  """``X_i v_i`` for every stage of a segment, as ``(len(stages), rows, 1)``; None when either does not exist."""
  return None if X is None or v is None else dense(X @ v.reshape((v.shape[0], v.shape[1], 1)))


def product(X: sc.Expr | None, Y: sc.Expr | None) -> sc.Expr | None:
  """``X_i * Y_i^T`` for every stage of a segment, PIQP's ``dgemm_nt`` and ``dsyrk_ln``; None when a block does not exist."""
  return None if X is None or Y is None else X @ sc.swapaxes(Y, -1, -2)


def sampled_product(X: sc.Expr | None, Y: sc.Expr | None, places: Sequence[tuple[int, int]]) -> sc.Expr | None:
  """`product` of two sparse ``X`` and ``Y`` computed at ``places`` alone, with that pattern; `product` itself when ``places`` is every entry or none, or when either is dense, whose dense loops cost less than a pattern's tables."""
  if X is None or Y is None or not places or len(places) == X.shape[-2] * Y.shape[-2] or X.type.pattern is None or Y.type.pattern is None:
    return product(X, Y)
  pattern = canonical((X.shape[-2], Y.shape[-2]), [i for i, _ in places], [j for _, j in places])
  return sc.matmul(X, sc.swapaxes(Y, -1, -2), sampled=pattern)


def add_blocks(*blocks: sc.Expr | None) -> sc.Expr | None:
  """The sum of the blocks that exist, None when none does; dense if one of them is."""
  present = [X for X in blocks if X is not None]
  if any(X.type.pattern is None for X in present) and any(X.type.pattern is not None for X in present):
    present = [sc.to_dense(X) for X in present]
  return None if not present else sum(present[1:], present[0])


def transposed_times(X: sc.Expr, v: sc.Expr) -> sc.Expr:
  """``X_i^T v_i`` for every stage of a segment of sparse blocks ``X``, as ``(len(stages), cols)``; ``v`` is ``(len(stages), rows)``, or ``(rows,)`` for every stage.

  It is computed as ``v_i^T X_i``, which reads ``X`` as it is stored: ``sc.swapaxes`` of a sparse
  tensor stores its entries again in the transposed order.
  """
  row = v.reshape((v.shape[0], 1, v.shape[1])) if len(v.shape) == 2 else v.reshape((1, 1, v.shape[0]))
  return sc.to_dense(row @ X).reshape((X.shape[0], X.shape[2]))


@overload
def lower(X: sc.Expr) -> sc.Expr: ...
@overload
def lower(X: None) -> None: ...
def lower(X: sc.Expr | None) -> sc.Expr | None:
  """The lower triangle of each block of ``X``, the part PIQP's ``dsyrk_ln`` writes."""
  if X is None:
    return None
  if X.type.pattern is not None:
    return _kept(X, lambda i, j: i >= j)
  rows, cols = X.shape[-2:]
  return sc.where(sc.const(np.tri(rows, cols, dtype=bool)), X, 0.0)


@overload
def strictly_lower(X: sc.Expr) -> sc.Expr: ...
@overload
def strictly_lower(X: None) -> None: ...
def strictly_lower(X: sc.Expr | None) -> sc.Expr | None:
  """The strictly lower triangle of each block of ``X``: what ``blasfeo_dsymv_l`` reads of a symmetric block besides its diagonal."""
  if X is None:
    return None
  if X.type.pattern is not None:
    return _kept(X, lambda i, j: i > j)
  rows, cols = X.shape[-2:]
  return sc.where(sc.const(np.tri(rows, cols, k=-1, dtype=bool)), X, 0.0)


def from_previous_stage(to_next: list[sc.Expr | None], r: int, stages: range, shape: tuple[int, int]) -> sc.Expr | None:
  """What the stages of segment ``r``, ``stages``, receive from the stage before each, stacked ``(len(stages), *shape)``: ``to_next`` shifted by one stage, at the top-left of each block.

  ``to_next[r][t]`` is what stage ``stages[t]`` of segment ``r`` sends to the stage after it. The
  first stage of a segment receives from the last stage of the segment before, the others from the stage
  before them in the same segment. None when no stage of the segment receives anything.
  """
  rows, cols = shape
  received = None
  previous, own = to_next[r - 1] if r > 0 else None, to_next[r]
  shifted = [X for X in (previous, own) if X is not None]
  if shifted and all(X.type.pattern is not None for X in shifted):
    return _from_previous_stage_sparse(previous, own, stages, shape)
  # a dense block on either side: both shift dense
  previous, own = dense(previous), dense(own)
  if previous is not None:
    last = previous[previous.shape[0] - 1]
    first = sc.pad(last, ((0, rows - last.shape[0]), (0, cols - last.shape[1]))).reshape((1, rows, cols))
    received = sc.pad(first, ((0, len(stages) - 1), (0, 0), (0, 0)))
  if own is not None and len(stages) > 1:
    sent = own[: len(stages) - 1]
    received = add_blocks(received, sc.pad(sent, ((1, 0), (0, rows - sent.shape[1]), (0, cols - sent.shape[2]))))
  return received


def _from_previous_stage_sparse(previous: sc.Expr | None, own: sc.Expr | None, stages: range, shape: tuple[int, int]) -> sc.Expr | None:
  """`from_previous_stage` for blocks that keep their pattern: the stages that receive nothing store zeros at the pattern's entries."""
  rows, cols = shape
  received = None
  if previous is not None:
    first = padded(previous[previous.shape[0] - 1 :], rows, cols)
    received = first if len(stages) == 1 else sc.concat([first, _stored_zeros(first, len(stages) - 1)], axis=0)
  if own is not None and len(stages) > 1:
    sent = padded(own[: len(stages) - 1], rows, cols)
    received = add_blocks(received, sc.concat([_stored_zeros(sent, 1), sent], axis=0))
  return received


def from_next_stage(x: tuple[sc.Expr | None, ...], r: int, stages: range, o: int) -> sc.Expr:
  """The first ``o`` entries of the block after each stage of segment ``r``, stacked ``(len(stages), o)``: ``x`` shifted back by one stage.

  ``x[r][t]`` is the block of stage ``stages[t]``. The last stage of a segment reads the first stage of
  the next segment, and the last stage of all reads zero.
  """
  own = x[r]
  assert own is not None
  received = sc.pad(own[1:, :o], ((0, 1), (0, 0))) if len(stages) > 1 else None
  following = x[r + 1] if r + 1 < len(x) else None
  if following is not None:
    received = add_blocks(received, sc.pad(following[0:1, :o], ((len(stages) - 1, 0), (0, 0))))
  return stacked_zeros(stages, o) if received is None else received
