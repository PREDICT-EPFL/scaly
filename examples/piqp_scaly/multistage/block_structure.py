"""PIQP 0.7.0's blocks (``sparse/blocksparse/block_{info,kkt,mat,vec}.hpp``), stacked by stage, and the layout that cuts the stages into segments.

``BlockInfo`` describes one block. ``BlockStructureInfo`` and ``FlopCounts`` are the state
``extract_arrow_structure`` keeps while it finds them.

``block_info`` has ``N`` blocks: the stages ``0 … N-2`` and the corner of the arrow, ``N-1``.
PIQP keeps one BLASFEO matrix per block, a null pointer where a block has no entry. Here which
blocks exist is part of the layout, known when the solver is generated, and a block that does not
exist is not stored at all.

A *segment* belongs to the data matrices ``P``, ``AT``, ``GT``, ``AtA`` and ``GtG``: consecutive
stages whose blocks of these matrices have the same sizes and the same rows of ``A`` and ``G``.
Their blocks are stored one array per segment, ``(len(stages), d, d)`` for the ``D`` blocks with
``D[t]`` the block of stage ``stages[t]``, with no padding, and their products run once per
segment. When these blocks keep their pattern, the stages of a segment also have their entries at
the same places, and the array is a sparse tensor with one pattern for all of them. A segment is written as the ``range`` of its stages; the corner is never part of one.

The factor ``kkt_fac`` is stacked the same way, but by *kernel range* instead (`stage_kernels`),
``B`` padded to the kernel's coupling. Each segment lies inside one kernel range. Within a block,
entries are row-major.
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np

import scaly as sc

from .utils import stacked_zeros


class BlockInfo(NamedTuple):
  """PIQP's ``BlockInfo`` (``blocksparse/block_info.hpp``): a diagonal block of ``diag_size`` variables from ``start``, coupled to the first ``off_diag_size`` variables of the next block."""

  start: int
  diag_size: int
  off_diag_size: int


@dataclass
class BlockStructureInfo:
  """PIQP's ``block_structure_info``: the block being grown and the arrow so far."""

  prev_diag_block_size: int = 0
  diag_block_start: int = 0
  diag_block_size: int = 0
  off_diag_block_size: int = 0
  arrow_width: int = 0


@dataclass
class FlopCounts:
  """The flops of the blocks closed so far, which ``get_next_block_structure`` weighs each entry against.

  PIQP keeps these as locals of ``extract_arrow_structure``: ``tridiag`` for the tridiagonal
  factorization, and per column of the arrow, ``arrow_normalized_no_syrk`` for its factorization
  without the syrk operations and ``arrow_normalized_syrk`` for those alone.
  """

  tridiag: int = 0
  arrow_normalized_no_syrk: int = 0
  arrow_normalized_syrk: int = 0


@dataclass(frozen=True)
class BlockPattern:
  """Which ``D``, ``B`` and ``E`` blocks of a container exist, what PIQP's null pointers tell.

  A `BlockKKT` has ``N`` diagonal blocks, ``N-2`` off-diagonal ones and ``N-1`` arrow ones. A
  `BlockMat` has ``N-1`` row blocks, so ``N-1`` of ``D`` and ``E`` and ``N-2`` of ``B``.
  """

  D: tuple[bool, ...]
  B: tuple[bool, ...]
  E: tuple[bool, ...]

  def stage_signature(self, i: int) -> tuple[bool, bool, bool]:
    """Which of stage ``i``'s blocks exist: ``D_i``, ``B_i`` (none for the last stage) and ``E_i``."""
    return self.D[i], i < len(self.B) and self.B[i], self.E[i]


class Placement(NamedTuple):
  """Where one stored entry of a sparse matrix goes: the ``D``, ``B`` or ``E`` block number ``block``, at ``row`` and ``col`` in it."""

  kind: str
  block: int
  row: int
  col: int


@dataclass(frozen=True)
class BlockLayout:
  """How blocks are stacked: ``segments`` covers the stages ``0 … N-2`` in order, each the ``range`` of its stages, with the coupling ``o`` its ``B`` blocks are stored with.

  The data matrices' layout comes from `of`. The factor's comes from `StageKernels.layout`, whose
  ``segments`` are the kernel ranges.
  """

  block_info: tuple[BlockInfo, ...]
  segments: tuple[range, ...]
  # the rows of each segment's B blocks: the stages' own off_diag_size, or the kernel's padded one
  couplings: tuple[int, ...]

  @classmethod
  def of(
    cls,
    block_info: tuple[BlockInfo, ...],
    patterns: Sequence[BlockPattern],
    block_row_sizes: Sequence[tuple[int, ...]],
    factor: BlockLayout,
    entries: Sequence[Sequence[Hashable]] = (),
  ) -> BlockLayout:
    """The data matrices' segments: stages with the same sizes, blocks in every container and rows of every `BlockMat`, each inside one kernel range of ``factor``.

    With ``entries``, the stages of a segment also agree on each ``entries[k][i]``, the places of
    stage ``i``'s entries in the blocks of the ``k``-th matrix, so that its blocks share one pattern.
    """
    stages = block_info[:-1]
    in_factor = [f for f, segment in enumerate(factor.segments) for _ in segment]
    signatures = [
      (
        b.diag_size,
        b.off_diag_size,
        in_factor[i],
        *(p.stage_signature(i) for p in patterns),
        *(sizes[i] for sizes in block_row_sizes),
        *(places[i] for places in entries),
      )
      for i, b in enumerate(stages)
    ]
    segments = cut_where_changed(signatures)
    return cls(block_info, segments, tuple(block_info[segment[0]].off_diag_size for segment in segments))

  @property
  def arrow_width(self) -> int:
    return self.block_info[-1].diag_size

  def sizes(self, stages: range) -> tuple[int, int]:
    """The ``diag_size`` every stage of the segment ``stages`` shares, and the coupling its ``B`` blocks are stored with."""
    return self.block_info[stages[0]].diag_size, self.couplings[self.segments.index(stages)]


# The containers. Each field holds one array per segment (per kernel range for kkt_fac), ``array[t]``
# the block of stage ``stages[t]``, or None where those blocks do not exist.


@dataclass(frozen=True)
class BlockKKT:
  """PIQP's ``BlockKKT``: the lower triangle of the arrow, by blocks.

  For the segment ``stages``, ``D`` is ``(len(stages), d, d)`` with the lower triangle used, ``B`` is
  ``(len(stages), o, d)``, the first ``o`` rows of each next stage, and ``E`` is
  ``(len(stages), a, d)``, the arrow's rows. ``D_corner`` is ``(a, a)``.
  """

  D: tuple[sc.Expr | None, ...]
  B: tuple[sc.Expr | None, ...]
  E: tuple[sc.Expr | None, ...]
  D_corner: sc.Expr | None

  @classmethod
  def zeros(cls, layout: BlockLayout, pattern: BlockPattern) -> BlockKKT:
    """Zero blocks where ``pattern`` has them."""
    a = layout.arrow_width
    D, B, E = [], [], []
    for stages in layout.segments:
      d, o = layout.sizes(stages)
      has_D, has_B, has_E = pattern.stage_signature(stages[0])
      D.append(stacked_zeros(stages, d, d) if has_D and d > 0 else None)
      B.append(stacked_zeros(stages, o, d) if has_B and o > 0 else None)
      E.append(stacked_zeros(stages, a, d) if has_E and a > 0 else None)
    D_corner = sc.const(np.zeros((a, a))) if pattern.D[-1] and a > 0 else None
    return cls(tuple(D), tuple(B), tuple(E), D_corner)

  def fields(self, prefix: str) -> dict[str, sc.Expr]:
    """The blocks that exist, each named ``{prefix}_{kind}{segment}``, the corner ``{prefix}_corner``: how they cross a loop, a branch or a generated function."""
    named = blocks_by_name(prefix, self.D, self.B, self.E)
    if self.D_corner is not None:
      named[f"{prefix}_corner"] = self.D_corner
    return named

  def with_block(self, kind: str, r: int | None, value: sc.Expr) -> BlockKKT:
    """A copy with the ``kind`` block of segment ``r`` replaced by ``value``; the corner when ``r`` is None."""
    if r is None:
      return replace(self, D_corner=value)
    return replace(self, **{kind: replaced(getattr(self, kind), r, value)})


@dataclass(frozen=True)
class BlockMat:
  """PIQP's ``BlockMat`` stored transposed, as ``transpose_to_block_mat`` does with ``store_transpose``.

  ``perm``, ``perm_inv`` and ``block_row_sizes`` are those `transpose_pattern` finds; they are
  NumPy data, fixed when the solver is generated. For the segment
  ``stages``, with ``r`` rows in each of its row blocks, ``D`` is ``(len(stages), d, r)`` for the
  stage's own variables, ``B`` is ``(len(stages), o, r)`` for the next stage's first ``o`` and ``E``
  is ``(len(stages), a, r)`` for the arrow's.
  """

  perm: np.ndarray
  perm_inv: np.ndarray
  block_row_sizes: tuple[int, ...]
  D: tuple[sc.Expr | None, ...]
  B: tuple[sc.Expr | None, ...]
  E: tuple[sc.Expr | None, ...]

  def fields(self, prefix: str) -> dict[str, sc.Expr]:
    """The blocks that exist, each named ``{prefix}_{kind}{segment}``, as `BlockKKT.fields`."""
    return blocks_by_name(prefix, self.D, self.B, self.E)

  def with_block(self, kind: str, r: int | None, value: sc.Expr) -> BlockMat:
    """A copy with the ``kind`` block of segment ``r`` replaced by ``value``."""
    assert r is not None, "a BlockMat has no corner"
    return replace(self, **{kind: replaced(getattr(self, kind), r, value)})


@dataclass(frozen=True)
class BlockVec:
  """PIQP's ``BlockVec``: a vector cut into blocks, ``(len(stages), size)`` per segment, and the corner when it has one.

  Cut by ``block_info``, a vector of the variables has the corner of the arrow; cut by a
  `BlockMat`'s ``block_row_sizes``, a vector of the constraints has none.
  """

  x: tuple[sc.Expr | None, ...]
  corner: sc.Expr | None

  @classmethod
  def of_variables(cls, layout: BlockLayout) -> BlockVec:
    """PIQP's ``BlockVec(block_info)``, zero."""
    x = tuple(stacked_zeros(stages, layout.sizes(stages)[0]) for stages in layout.segments)
    return cls(x, sc.const(np.zeros(layout.arrow_width)) if layout.arrow_width > 0 else None)

  @classmethod
  def of_rows(cls, layout: BlockLayout, block_row_sizes: tuple[int, ...]) -> BlockVec:
    """PIQP's ``BlockVec(block_row_sizes)``, zero."""
    x = tuple(stacked_zeros(stages, r) if (r := block_row_sizes[stages[0]]) > 0 else None for stages in layout.segments)
    return cls(x, None)

  @classmethod
  def of_vector(cls, layout: BlockLayout, x: sc.Expr) -> BlockVec:
    """PIQP's ``BlockVec::assign``: the vector ``x`` of the variables, cut by ``block_info``.

    The stages of a segment follow one another and have the same size, so a segment's blocks are one slice
    of ``x``, reshaped to ``(len(stages), d)``.
    """
    blocks = []
    for stages in layout.segments:
      d = layout.sizes(stages)[0]
      start = layout.block_info[stages[0]].start
      blocks.append(x[start : start + len(stages) * d].reshape((len(stages), d)))
    a = layout.arrow_width
    corner = x[layout.block_info[-1].start : layout.block_info[-1].start + a] if a > 0 else None
    return cls(tuple(blocks), corner)

  def load(self, layout: BlockLayout) -> sc.Expr:
    """PIQP's ``BlockVec::load``: the vector of the variables from its blocks, the inverse of `of_vector`.

    Each segment's blocks are one slice of the vector, padded into place.
    """
    n = layout.block_info[-1].start + layout.arrow_width
    parts = []
    for stages, x in zip(layout.segments, self.x, strict=True):
      assert x is not None
      start, size = layout.block_info[stages[0]].start, x.shape[0] * x.shape[1]
      parts.append(sc.pad(x.reshape((size,)), ((start, n - start - size),)))
    if self.corner is not None:
      parts.append(sc.pad(self.corner, ((n - layout.arrow_width, 0),)))
    return sum(parts[1:], parts[0])


def cut_where_changed(signatures: Sequence[Hashable]) -> tuple[range, ...]:
  """The stages cut wherever ``signatures`` changes: ranges of consecutive stages with equal signatures.

  ``cut_where_changed("abbbc")`` is ``(range(0, 1), range(1, 4), range(4, 5))``.
  """
  starts = [i for i in range(len(signatures)) if i == 0 or signatures[i] != signatures[i - 1]]
  return tuple(range(start, stop) for start, stop in zip(starts, [*starts[1:], len(signatures)], strict=True))


def blocks_by_name(prefix: str, D: Sequence[sc.Expr | None], B: Sequence[sc.Expr | None], E: Sequence[sc.Expr | None]) -> dict[str, sc.Expr]:
  """The blocks that exist of ``D``, ``B`` and ``E``, each named ``{prefix}_{kind}{segment}``, ``kind`` one of D, B and E."""
  return {f"{prefix}_{kind}{r}": X for kind, blocks in (("D", D), ("B", B), ("E", E)) for r, X in enumerate(blocks) if X is not None}


def replaced(blocks: tuple[sc.Expr | None, ...], r: int, value: sc.Expr) -> tuple[sc.Expr | None, ...]:
  """``blocks`` with entry ``r`` replaced by ``value``."""
  assert blocks[r] is not None, f"segment {r} has no such block"
  return (*blocks[:r], value, *blocks[r + 1 :])
