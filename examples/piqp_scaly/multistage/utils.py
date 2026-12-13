"""Helpers of the multistage backend: the stacked blocks of a segment of stages, where an entry lands, and the block products, where None is a block that does not exist."""

from __future__ import annotations

from typing import TYPE_CHECKING, overload

import numpy as np

import scaly as sc

from ..sparse.utils import pattern_of
from .periodic import EntryLoop, Read

if TYPE_CHECKING:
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


def product(X: sc.Expr | None, Y: sc.Expr | None) -> sc.Expr | None:
  """``X_i * Y_i^T`` for every stage of a segment, PIQP's ``dgemm_nt`` and ``dsyrk_ln``; None when a block does not exist."""
  return None if X is None or Y is None else X @ sc.swapaxes(Y, -1, -2)


def add_blocks(*blocks: sc.Expr | None) -> sc.Expr | None:
  """The sum of the blocks that exist, None when none does."""
  present = [X for X in blocks if X is not None]
  return None if not present else sum(present[1:], present[0])


@overload
def lower(X: sc.Expr) -> sc.Expr: ...
@overload
def lower(X: None) -> None: ...
def lower(X: sc.Expr | None) -> sc.Expr | None:
  """The lower triangle of each block of ``X``, the part PIQP's ``dsyrk_ln`` writes."""
  if X is None:
    return None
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
  previous = to_next[r - 1] if r > 0 else None
  if previous is not None:
    last = previous[previous.shape[0] - 1]
    first = sc.pad(last, ((0, rows - last.shape[0]), (0, cols - last.shape[1]))).reshape((1, rows, cols))
    received = sc.pad(first, ((0, len(stages) - 1), (0, 0), (0, 0)))
  own = to_next[r]
  if own is not None and len(stages) > 1:
    sent = own[: len(stages) - 1]
    received = add_blocks(received, sc.pad(sent, ((1, 0), (0, rows - sent.shape[1]), (0, cols - sent.shape[2]))))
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
