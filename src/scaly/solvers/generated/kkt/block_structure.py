"""Block-tridiagonal arrow containers and stage layouts (adapted from PIQP 0.7.0, Copyright (c) 2023, EPFL, BSD-2)."""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np

from ....ir.expr import Expr, pad
from .block_utils import stacked_zeros


class BlockInfo(NamedTuple):
  start: int
  diag_size: int
  off_diag_size: int


@dataclass
class BlockStructureInfo:
  prev_diag_block_size: int = 0
  diag_block_start: int = 0
  diag_block_size: int = 0
  off_diag_block_size: int = 0
  arrow_width: int = 0


@dataclass
class FlopCounts:
  tridiag: int = 0
  arrow_normalized_no_syrk: int = 0
  arrow_normalized_syrk: int = 0


@dataclass(frozen=True)
class BlockPattern:
  D: tuple[bool, ...]
  B: tuple[bool, ...]
  E: tuple[bool, ...]

  def stage_signature(self, i: int) -> tuple[bool, bool, bool]:
    return self.D[i], i < len(self.B) and self.B[i], self.E[i]


class Placement(NamedTuple):
  kind: str
  block: int
  row: int
  col: int


@dataclass(frozen=True)
class BlockLayout:
  block_info: tuple[BlockInfo, ...]
  segments: tuple[range, ...]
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
    return self.block_info[stages[0]].diag_size, self.couplings[self.segments.index(stages)]


@dataclass(frozen=True)
class BlockKKT:
  D: tuple[Expr | None, ...]
  B: tuple[Expr | None, ...]
  E: tuple[Expr | None, ...]
  D_corner: Expr | None

  @classmethod
  def zeros(cls, layout: BlockLayout, pattern: BlockPattern) -> BlockKKT:
    a = layout.arrow_width
    D, B, E = [], [], []
    for stages in layout.segments:
      d, o = layout.sizes(stages)
      has_D, has_B, has_E = pattern.stage_signature(stages[0])
      D.append(stacked_zeros(stages, d, d) if has_D and d > 0 else None)
      B.append(stacked_zeros(stages, o, d) if has_B and o > 0 else None)
      E.append(stacked_zeros(stages, a, d) if has_E and a > 0 else None)
    D_corner = Expr.const(np.zeros((a, a))) if pattern.D[-1] and a > 0 else None
    return cls(tuple(D), tuple(B), tuple(E), D_corner)

  def fields(self, prefix: str) -> dict[str, Expr]:
    named = blocks_by_name(prefix, self.D, self.B, self.E)
    if self.D_corner is not None:
      named[f"{prefix}_corner"] = self.D_corner
    return named

  def with_block(self, kind: str, r: int | None, value: Expr) -> BlockKKT:
    if r is None:
      return replace(self, D_corner=value)
    return replace(self, **{kind: replaced(getattr(self, kind), r, value)})


@dataclass(frozen=True)
class BlockMat:
  perm: np.ndarray
  perm_inv: np.ndarray
  block_row_sizes: tuple[int, ...]
  D: tuple[Expr | None, ...]
  B: tuple[Expr | None, ...]
  E: tuple[Expr | None, ...]

  def fields(self, prefix: str) -> dict[str, Expr]:
    return blocks_by_name(prefix, self.D, self.B, self.E)

  def with_block(self, kind: str, r: int | None, value: Expr) -> BlockMat:
    assert r is not None, "a BlockMat has no corner"
    return replace(self, **{kind: replaced(getattr(self, kind), r, value)})


@dataclass(frozen=True)
class BlockVec:
  x: tuple[Expr | None, ...]
  corner: Expr | None

  @classmethod
  def of_variables(cls, layout: BlockLayout) -> BlockVec:
    x = tuple(stacked_zeros(stages, layout.sizes(stages)[0]) for stages in layout.segments)
    return cls(x, Expr.const(np.zeros(layout.arrow_width)) if layout.arrow_width > 0 else None)

  @classmethod
  def of_rows(cls, layout: BlockLayout, block_row_sizes: tuple[int, ...]) -> BlockVec:
    x = tuple(stacked_zeros(stages, r) if (r := block_row_sizes[stages[0]]) > 0 else None for stages in layout.segments)
    return cls(x, None)

  @classmethod
  def of_vector(cls, layout: BlockLayout, x: Expr) -> BlockVec:
    blocks = []
    for stages in layout.segments:
      d = layout.sizes(stages)[0]
      start = layout.block_info[stages[0]].start
      blocks.append(x[start : start + len(stages) * d].reshape((len(stages), d)))
    a = layout.arrow_width
    corner = x[layout.block_info[-1].start : layout.block_info[-1].start + a] if a > 0 else None
    return cls(tuple(blocks), corner)

  def load(self, layout: BlockLayout) -> Expr:
    n = layout.block_info[-1].start + layout.arrow_width
    parts = []
    for stages, x in zip(layout.segments, self.x, strict=True):
      assert x is not None
      start, size = layout.block_info[stages[0]].start, x.shape[0] * x.shape[1]
      parts.append(pad(x.reshape((size,)), ((start, n - start - size),)))
    if self.corner is not None:
      parts.append(pad(self.corner, ((n - layout.arrow_width, 0),)))
    return sum(parts[1:], parts[0])


def cut_where_changed(signatures: Sequence[Hashable]) -> tuple[range, ...]:
  starts = [i for i in range(len(signatures)) if i == 0 or signatures[i] != signatures[i - 1]]
  return tuple(range(start, stop) for start, stop in zip(starts, [*starts[1:], len(signatures)], strict=True))


def blocks_by_name(prefix: str, D: Sequence[Expr | None], B: Sequence[Expr | None], E: Sequence[Expr | None]) -> dict[str, Expr]:
  return {f"{prefix}_{kind}{r}": X for kind, blocks in (("D", D), ("B", B), ("E", E)) for r, X in enumerate(blocks) if X is not None}


def replaced(blocks: tuple[Expr | None, ...], r: int, value: Expr) -> tuple[Expr | None, ...]:
  assert blocks[r] is not None, f"segment {r} has no such block"
  return (*blocks[:r], value, *blocks[r + 1 :])
