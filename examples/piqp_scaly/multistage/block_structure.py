"""PIQP 0.7.0's blocks (``sparse/blocksparse/block_{info,kkt,mat,vec}.hpp``), stored by runs of stages, and the layout that cuts the stages into runs.

``BlockInfo`` describes one block. ``BlockStructureInfo`` and ``FlopCounts`` are the state
``extract_arrow_structure`` keeps while it finds them.

``block_info`` has ``N`` blocks: the stages ``0 … N-2`` and the corner of the arrow, ``N-1``.
PIQP keeps one BLASFEO matrix per block, a null pointer where a block has no entry. Here which
blocks exist is part of the layout, known when the solver is generated, and a block that does not
exist is not stored at all.

A *run* is a stretch of consecutive stages with the same layout in every container: the same
``diag_size`` and ``off_diag_size``, the same blocks present, and the same number of rows of ``A``
and of ``G``. A run is written as the ``range`` of its stages: ``range(1, 4)`` is the run of stages
1, 2 and 3. The corner is never part of a run.

The blocks of a run are stacked, stage first. For the run ``stages``, the diagonal blocks of a
`BlockKKT` are one array of shape ``(len(stages), d, d)``, and ``D[t]`` is the block of stage
``stages[t]``. One ``sc.scan`` of ``len(stages)`` steps then reads one block per step, whatever the
horizon. Within a block, entries are row-major.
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
  """Runs of the stages of the condensed KKT matrix, and the coupling ``o`` each run's blocks are stored with.

  ``runs`` covers the stages ``0 … N-2`` in order, each run the ``range`` of its stages. For T5,
  ``(range(0, 1), range(1, 4), range(4, 5))``. A `MultistageKKT` has two: the runs every
  container shares, from `of`, and the coarser runs of the factorization, from `of_factor`.
  """

  block_info: tuple[BlockInfo, ...]
  runs: tuple[range, ...]
  # the rows of each run's B blocks: the stages' own off_diag_size, or the padded one of `of_factor`
  couplings: tuple[int, ...]

  @classmethod
  def of(cls, block_info: tuple[BlockInfo, ...], patterns: Sequence[BlockPattern], block_row_sizes: Sequence[tuple[int, ...]], factor: BlockLayout) -> BlockLayout:
    """The layout whose runs keep every stage's sizes, every container's blocks and every `BlockMat`'s rows equal along each run, each run within one run of ``factor``."""
    stages = block_info[:-1]
    factor_run = [r for r, run in enumerate(factor.runs) for _ in run]
    signatures = [
      (b.diag_size, b.off_diag_size, factor_run[i], *(p.stage_signature(i) for p in patterns), *(sizes[i] for sizes in block_row_sizes))
      for i, b in enumerate(stages)
    ]
    runs = cut_runs(signatures)
    return cls(block_info, runs, tuple(block_info[run[0]].off_diag_size for run in runs))

  @classmethod
  def of_factor(cls, block_info: tuple[BlockInfo, ...], kkt_fac: BlockPattern) -> BlockLayout:
    """The runs of the factorization: stretches of consecutive stages with the same ``diag_size`` and the same arrow block in ``kkt_fac``, ``B`` padded to the run's largest coupling.

    A stage whose ``B_i`` couples to fewer rows than the others of its run holds zero rows in the
    rest, which factor to zero. The padding reaches into the next stage, so a run's last stage
    keeps its own coupling, as a run of its own, when the next stage has fewer variables than the
    padded coupling. A stage without ``B_i`` counts as coupling to no rows.
    """
    stages = block_info[:-1]
    coupling = [b.off_diag_size if i < len(kkt_fac.B) and kkt_fac.B[i] else 0 for i, b in enumerate(stages)]
    runs: list[range] = []
    couplings: list[int] = []
    for run in cut_runs([(b.diag_size, kkt_fac.E[i]) for i, b in enumerate(stages)]):
      o = max(coupling[i] for i in run)
      last = run[-1]
      next_size = stages[last + 1].diag_size if last + 1 < len(stages) else 0
      if len(run) > 1 and o > next_size:
        runs += [run[:-1], run[-1:]]
        couplings += [max(coupling[i] for i in run[:-1]), coupling[last]]
      else:
        runs.append(run)
        couplings.append(o)
    return cls(block_info, tuple(runs), tuple(couplings))

  @property
  def arrow_width(self) -> int:
    return self.block_info[-1].diag_size

  def sizes(self, stages: range) -> tuple[int, int]:
    """The ``diag_size`` every stage of the run ``stages`` shares, and the coupling its ``B`` blocks are stored with."""
    return self.block_info[stages[0]].diag_size, self.couplings[self.runs.index(stages)]


# The containers. Each field holds one array per run, ``array[t]`` the block of the run's stage
# ``stages[t]``, or None where the run's blocks do not exist.


@dataclass(frozen=True)
class BlockKKT:
  """PIQP's ``BlockKKT``: the lower triangle of the arrow, by blocks.

  For the run ``stages``, ``D`` is ``(len(stages), d, d)`` with the lower triangle used, ``B`` is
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
    for stages in layout.runs:
      d, o = layout.sizes(stages)
      has_D, has_B, has_E = pattern.stage_signature(stages[0])
      D.append(stacked_zeros(stages, d, d) if has_D and d > 0 else None)
      B.append(stacked_zeros(stages, o, d) if has_B and o > 0 else None)
      E.append(stacked_zeros(stages, a, d) if has_E and a > 0 else None)
    D_corner = sc.const(np.zeros((a, a))) if pattern.D[-1] and a > 0 else None
    return cls(tuple(D), tuple(B), tuple(E), D_corner)

  def fields(self, prefix: str) -> dict[str, sc.Expr]:
    """The blocks that exist, each named ``{prefix}_{kind}{run}``, the corner ``{prefix}_corner``: how they cross a loop, a branch or a generated function."""
    named = blocks_by_name(prefix, self.D, self.B, self.E)
    if self.D_corner is not None:
      named[f"{prefix}_corner"] = self.D_corner
    return named

  def with_block(self, kind: str, r: int | None, value: sc.Expr) -> BlockKKT:
    """A copy with the ``kind`` block of run ``r`` replaced by ``value``; the corner when ``r`` is None."""
    if r is None:
      return replace(self, D_corner=value)
    return replace(self, **{kind: replaced(getattr(self, kind), r, value)})


@dataclass(frozen=True)
class BlockMat:
  """PIQP's ``BlockMat`` stored transposed, as ``transpose_to_block_mat`` does with ``store_transpose``.

  ``perm``, ``perm_inv`` and ``block_row_sizes`` are those `transpose_pattern` finds; they are
  NumPy data, fixed when the solver is generated. For the run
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
    """The blocks that exist, each named ``{prefix}_{kind}{run}``, as `BlockKKT.fields`."""
    return blocks_by_name(prefix, self.D, self.B, self.E)

  def with_block(self, kind: str, r: int | None, value: sc.Expr) -> BlockMat:
    """A copy with the ``kind`` block of run ``r`` replaced by ``value``."""
    assert r is not None, "a BlockMat has no corner"
    return replace(self, **{kind: replaced(getattr(self, kind), r, value)})


@dataclass(frozen=True)
class BlockVec:
  """PIQP's ``BlockVec``: a vector cut into blocks, ``(len(stages), size)`` per run, and the corner when it has one.

  Cut by ``block_info``, a vector of the variables has the corner of the arrow; cut by a
  `BlockMat`'s ``block_row_sizes``, a vector of the constraints has none.
  """

  x: tuple[sc.Expr | None, ...]
  corner: sc.Expr | None

  @classmethod
  def of_variables(cls, layout: BlockLayout) -> BlockVec:
    """PIQP's ``BlockVec(block_info)``, zero."""
    x = tuple(stacked_zeros(stages, layout.sizes(stages)[0]) for stages in layout.runs)
    return cls(x, sc.const(np.zeros(layout.arrow_width)) if layout.arrow_width > 0 else None)

  @classmethod
  def of_rows(cls, layout: BlockLayout, block_row_sizes: tuple[int, ...]) -> BlockVec:
    """PIQP's ``BlockVec(block_row_sizes)``, zero."""
    x = tuple(stacked_zeros(stages, r) if (r := block_row_sizes[stages[0]]) > 0 else None for stages in layout.runs)
    return cls(x, None)

  @classmethod
  def of_vector(cls, layout: BlockLayout, x: sc.Expr) -> BlockVec:
    """PIQP's ``BlockVec::assign``: the vector ``x`` of the variables, cut by ``block_info``.

    The stages of a run follow one another and have the same size, so a run's blocks are one slice
    of ``x``, reshaped to ``(len(stages), d)``.
    """
    blocks = []
    for stages in layout.runs:
      d = layout.sizes(stages)[0]
      start = layout.block_info[stages[0]].start
      blocks.append(x[start : start + len(stages) * d].reshape((len(stages), d)))
    a = layout.arrow_width
    corner = x[layout.block_info[-1].start : layout.block_info[-1].start + a] if a > 0 else None
    return cls(tuple(blocks), corner)

  def load(self, layout: BlockLayout) -> sc.Expr:
    """PIQP's ``BlockVec::load``: the vector of the variables from its blocks, the inverse of `of_vector`.

    Each run's blocks are one slice of the vector, padded into place.
    """
    n = layout.block_info[-1].start + layout.arrow_width
    parts = []
    for stages, x in zip(layout.runs, self.x, strict=True):
      assert x is not None
      start, size = layout.block_info[stages[0]].start, x.shape[0] * x.shape[1]
      parts.append(sc.pad(x.reshape((size,)), ((start, n - start - size),)))
    if self.corner is not None:
      parts.append(sc.pad(self.corner, ((n - layout.arrow_width, 0),)))
    return sum(parts[1:], parts[0])


def cut_runs(signatures: Sequence[Hashable]) -> tuple[range, ...]:
  """The runs of the stages: each run is a longest stretch of consecutive stages with equal ``signatures``.

  ``cut_runs("abbbc")`` is ``(range(0, 1), range(1, 4), range(4, 5))``.
  """
  starts = [i for i in range(len(signatures)) if i == 0 or signatures[i] != signatures[i - 1]]
  return tuple(range(start, stop) for start, stop in zip(starts, [*starts[1:], len(signatures)], strict=True))


def blocks_by_name(prefix: str, D: Sequence[sc.Expr | None], B: Sequence[sc.Expr | None], E: Sequence[sc.Expr | None]) -> dict[str, sc.Expr]:
  """The blocks that exist of ``D``, ``B`` and ``E``, each named ``{prefix}_{kind}{run}``, ``kind`` one of D, B and E."""
  return {f"{prefix}_{kind}{r}": X for kind, blocks in (("D", D), ("B", B), ("E", E)) for r, X in enumerate(blocks) if X is not None}


def replaced(blocks: tuple[sc.Expr | None, ...], r: int, value: sc.Expr) -> tuple[sc.Expr | None, ...]:
  """``blocks`` with entry ``r`` replaced by ``value``."""
  assert blocks[r] is not None, f"run {r} has no such block"
  return (*blocks[:r], value, *blocks[r + 1 :])
