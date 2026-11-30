"""The multistage structure of a KKT system, PIQP 0.7.0's ``sparse::MultistageKKT`` up to its factorization: the same for ``piqp_sparse`` and ``piqp_dense``.

The condensed matrix of both examples is

    Psi = P + diag(x_reg) + A^T A / delta + G^T diag(z_reg)^-1 G,

kept in the given order of the variables. For a problem written stage after stage, ``Psi`` is then
block tridiagonal with an arrow: the variables coupled to every stage, such as a parameter shared
by all stages, collect in a dense border at the end. PIQP's ``extract_arrow_structure`` finds that
structure from the pattern of ``Psi`` alone:

    [D_1                                  ]
    [B_1 D_2                              ]
    [    B_2 D_3                          ]
    [            ...                      ]
    [                B_N-3 D_N-2          ]
    [                      B_N-2 D_N-1    ]
    [E_1 E_2 E_3 ... E_N-3 E_N-2 E_N-1 D_N]

and a Cholesky factor of ``Psi`` in this order keeps it: the fill of ``L`` stays inside the blocks.

Everything here reads only that pattern, so a sparse ``piqp_sparse`` structure and the nonzero
entries of ``piqp_dense``'s matrices give the same analysis: the blocks, the symbolic pattern of
``L``, and where consecutive stages differ (`MultistageKKT.stage_changes`) or can share a kernel
(`MultistageKKT.stage_kernels`). The one choice that depends on how the blocks are factored is the
flop model that places the arrow, a `BlockCost`. ``stages.py`` factors the blocks, and
``backends.py`` connects that factorization to each solver.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
from scipy import sparse

from scaly.linalg import symbolic

from piqp_sparse.data import Structure
from piqp_sparse.kkt import KKT

if TYPE_CHECKING:
  from scaly.ir.types import CanonicalPattern


class BlockInfo(NamedTuple):
  """PIQP's ``BlockInfo``: a diagonal block of ``diag_size`` variables from ``start``, coupled to the first ``off_diag_size`` variables of the next block."""

  start: int
  diag_size: int
  off_diag_size: int


class Block(NamedTuple):
  """One block of the lower triangle: ``kind`` is ``"D"``, ``"B"`` or ``"E"``, ``index`` counts from zero, and the block spans ``rows`` by ``cols``."""

  kind: str
  index: int
  rows: range
  cols: range


class StageChange(NamedTuple):
  """Where block ``kind`` of stage ``stage`` of ``L`` differs from the previous stage's.

  ``shape`` and ``previous_shape`` are the block's shape in the two stages, ``None`` for a stage
  without that block. ``added`` and ``removed`` are the entries, as ``(row, col)`` within the block,
  that this stage stores and the previous does not, and the other way around.
  """

  stage: int
  kind: str
  shape: tuple[int, int] | None
  previous_shape: tuple[int, int] | None
  added: tuple[tuple[int, int], ...]
  removed: tuple[tuple[int, int], ...]


class BlockKernel(NamedTuple):
  """One kernel for blocks of one kind: the pattern it computes, and the stages that run it.

  ``shape`` and ``entries``, as ``(row, col)`` within the block, are the pattern of the stage it
  was taken from. ``padded`` names, for each other stage whose pattern is smaller, the entries the
  kernel computes that the stage does not store, which that stage passes as zeros.
  """

  kind: str
  shape: tuple[int, int]
  entries: frozenset[tuple[int, int]]
  stages: tuple[int, ...]
  padded: dict[int, tuple[tuple[int, int], ...]]


class StageRun(NamedTuple):
  """Consecutive stages ``first`` to ``last`` that run the same kernel for each kind, by its position in ``StageKernels``; ``None`` for a kind the stages lack."""

  first: int
  last: int
  D: int | None
  B: int | None
  E: int | None


class StageKernels(NamedTuple):
  """The kernels each kind of block needs, which stage runs which, and the runs of stages that share all three: what one loop over stages can compute."""

  D: tuple[BlockKernel, ...]
  B: tuple[BlockKernel, ...]
  E: tuple[BlockKernel, ...]
  runs: tuple[StageRun, ...]

  def kernel_of(self, kind: str, stage: int) -> int | None:
    """The position, in ``self.D``, ``self.B`` or ``self.E``, of the kernel ``stage`` runs for ``kind``, or ``None`` when it has no such block."""
    return next((k for k, kernel in enumerate(getattr(self, kind)) if stage in kernel.stages), None)


# PIQP counts flops in `usize`, an unsigned 64-bit integer, and compares differences of such
# counts. The port keeps that arithmetic, wrap-around included, so that it takes PIQP's decisions.
_USIZE = 1 << 64


def _usize(x: int) -> int:
  return x % _USIZE


def flops_gemm(m: int, n: int, k: int) -> int:
  """``A * B``, ``A`` in ``R^{m x k}``, ``B`` in ``R^{k x n}``."""
  return _usize(2 * _usize(m) * _usize(n) * _usize(k))


def flops_trsm(m: int, n: int) -> int:
  """``A^-1 * B``, ``A`` in ``R^{m x m}`` triangular, ``B`` in ``R^{m x n}``."""
  return _usize(_usize(m) * _usize(m) * _usize(n))


def flops_syrk(n: int, k: int) -> int:
  """``C + A * A^T``, ``C`` in ``R^{n x n}`` triangular, ``A`` in ``R^{n x k}``."""
  return _usize(_usize(n) * _usize(n) * _usize(k))


def flops_potrf(n: int) -> int:
  """``chol(A)``, ``A`` in ``R^{n x n}``."""
  return _usize(_usize(n) * _usize(n) * _usize(n)) // 3


class BlockCost(NamedTuple):
  """The flop counts of the four block operations, from which `extract_arrow_structure` decides whether an entry grows a block or widens the arrow.

  The counts depend on how the blocks are factored, not on which solver assembles ``Psi``.
  ``DENSE_BLOCKS`` is PIQP's, for kernels that compute every entry of a block, as BLASFEO's and
  ``stages.py``'s do: both ``piqp_sparse`` and ``piqp_dense`` factor by stages with them. A kernel
  that computes only a block's pattern would need counts over that pattern instead; in the given
  order its flops are the same whichever way an entry goes, so the arrow would then have to be
  chosen by another rule.
  """

  gemm: Callable[[int, int, int], int]
  trsm: Callable[[int, int], int]
  syrk: Callable[[int, int], int]
  potrf: Callable[[int], int]


DENSE_BLOCKS = BlockCost(flops_gemm, flops_trsm, flops_syrk, flops_potrf)


@dataclass
class _Cursor:
  """PIQP's ``block_structure_info``: the block being grown and the arrow so far."""

  prev_diag_block_size: int = 0
  diag_block_start: int = 0
  diag_block_size: int = 0
  off_diag_block_size: int = 0
  arrow_width: int = 0


def extract_arrow_structure(pattern: CanonicalPattern, cost: BlockCost = DENSE_BLOCKS) -> tuple[BlockInfo, ...]:
  """PIQP's ``extract_arrow_structure``: the blocks of a symmetric pattern, the last one the corner of the arrow.

  ``pattern`` is the upper triangle of ``Psi``, row-major, with its diagonal stored. PIQP walks
  the lower triangle by columns, which visits the same entries in the same order. Row by row it
  grows the current diagonal block to cover each entry right of it, or, when that costs fewer
  flops, widens the arrow so that the entry falls in the border instead. It closes a block once
  the diagonal part is at least twice the coupling to the next one, once the next row would grow
  it, or at the arrow. Blocks split in two are merged at the end, which saves kernel calls and no
  flops. ``cost`` counts the flops, PIQP's dense ones by default.
  """
  n = pattern.shape[0]
  rows = np.asarray(pattern.rows, dtype=np.int64)
  cols = np.asarray(pattern.cols, dtype=np.int64)
  ptr = np.searchsorted(rows, np.arange(n + 1))
  row_cols = [cols[ptr[i] : ptr[i + 1]].tolist() for i in range(n)]

  # flop count of the tridiagonal factorization
  flops_tridiag = 0
  # flop counts of the arrow's factorization per column of the arrow, without and only with the syrk operations
  flops_arrow_normalized_no_syrk = 0
  flops_arrow_normalized_syrk = 0

  def next_block_structure(row: int, current: _Cursor) -> _Cursor:
    nxt = replace(current)
    for col in row_cols[row]:
      if col >= nxt.diag_block_start and col + nxt.arrow_width < n:
        current_block_size = nxt.diag_block_size + nxt.off_diag_block_size
        new_block_size = max(col - nxt.diag_block_start + 1, current_block_size)
        # the diagonal block is limited to the current block's height, and at least half the block
        max_diag_block_size = row - nxt.diag_block_start + 1
        new_min_diag_block_size = max(nxt.diag_block_size, (new_block_size + 1) // 2)
        new_diag_block_size = max(new_min_diag_block_size, max_diag_block_size)
        new_off_diag_block_size = new_block_size - new_diag_block_size
        remaining_width = n - nxt.diag_block_start - nxt.diag_block_size - nxt.off_diag_block_size
        new_arrow_width = min(max(nxt.arrow_width, n - col), remaining_width)

        # L_i = chol(D_i - C_{i-1} C_{i-1}^T), C_i = B_i L_i^-T
        flops_tridiag_new = (
          flops_tridiag
          + cost.syrk(new_diag_block_size, nxt.prev_diag_block_size)
          + cost.potrf(new_diag_block_size)
          + cost.trsm(new_diag_block_size, new_off_diag_block_size)
        )

        # the dense kernels work on blocks at least 4 wide, so the arrow is counted in multiples of 4
        arrow_width_flops = (nxt.arrow_width + 3) // 4 * 4
        new_arrow_width_flops = (new_arrow_width + 3) // 4 * 4
        flops_arrow = (
          arrow_width_flops * flops_arrow_normalized_no_syrk
          + arrow_width_flops * arrow_width_flops * flops_arrow_normalized_syrk
          + cost.potrf(arrow_width_flops)
        )
        flops_arrow_new = (
          new_arrow_width_flops * flops_arrow_normalized_no_syrk
          + new_arrow_width_flops * new_arrow_width_flops * flops_arrow_normalized_syrk
          # F_i = (E_i - F_{i-1} C_{i-1}^T) L_i^-T
          + cost.gemm(new_arrow_width_flops, nxt.prev_diag_block_size, new_diag_block_size)
          + cost.trsm(new_diag_block_size, new_arrow_width_flops)
          # L_N = chol(D_N - sum F_i F_i^T)
          + cost.syrk(new_arrow_width_flops, new_diag_block_size)
          + cost.potrf(new_arrow_width_flops)
        )

        # grow the diagonal block, or give the entry to the arrow
        if _usize(_usize(flops_tridiag_new) - _usize(flops_tridiag)) <= _usize(_usize(flops_arrow_new) - _usize(flops_arrow)):
          nxt.diag_block_size = new_diag_block_size
          nxt.off_diag_block_size = new_off_diag_block_size
        else:
          nxt.arrow_width = new_arrow_width
    return nxt

  def close_block(cursor: _Cursor) -> None:
    cursor.diag_block_start += cursor.diag_block_size
    cursor.prev_diag_block_size = cursor.diag_block_size
    cursor.diag_block_size = cursor.off_diag_block_size
    cursor.off_diag_block_size = 0

  blocks: list[BlockInfo] = []
  cur = _Cursor()
  for i in range(n):
    cur = next_block_structure(i, cur)
    if i + 1 < cur.diag_block_start + cur.diag_block_size:
      continue

    hit_optimal_ratio = cur.diag_block_size >= 2 * cur.off_diag_block_size
    at_end = i + 1 >= n - cur.arrow_width

    def next_block_grows(i: int = i, cur: _Cursor = cur) -> bool:
      following = next_block_structure(i + 1, cur)
      return following.diag_block_size + following.off_diag_block_size > cur.diag_block_size + cur.off_diag_block_size

    if hit_optimal_ratio or at_end or next_block_grows():
      blocks.append(BlockInfo(cur.diag_block_start, cur.diag_block_size, cur.off_diag_block_size))
      flops_tridiag += cost.syrk(cur.diag_block_size, cur.prev_diag_block_size + 1)
      flops_tridiag += cost.potrf(cur.diag_block_size)
      flops_tridiag += cost.trsm(cur.diag_block_size, cur.off_diag_block_size)
      flops_arrow_normalized_no_syrk += cost.gemm(1, cur.prev_diag_block_size, cur.diag_block_size)
      flops_arrow_normalized_no_syrk += cost.trsm(cur.diag_block_size, 1)
      flops_arrow_normalized_syrk += cost.syrk(1, cur.diag_block_size)
      close_block(cur)

    # the last block before the arrow
    if at_end and cur.diag_block_size > 0:
      assert cur.off_diag_block_size == 0
      blocks.append(BlockInfo(cur.diag_block_start, cur.diag_block_size, cur.off_diag_block_size))
      close_block(cur)

    if at_end:
      break

  # merge the blocks split in two; PIQP's loop steps past a merged block, and so does this one
  i = 0
  while i < len(blocks) - 1:
    if blocks[i].off_diag_size == blocks[i + 1].diag_size and blocks[i + 1].off_diag_size == 0:
      blocks[i] = BlockInfo(blocks[i].start, blocks[i].diag_size + blocks[i].off_diag_size, 0)
      del blocks[i + 1]
    i += 1

  # the last block is the corner of the arrow
  blocks.append(BlockInfo(cur.diag_block_start, cur.arrow_width, 0))
  assert len(blocks) >= 2
  return tuple(blocks)


def _lower_nonzeros(L: Any) -> sparse.csc_array:
  """Which entries of a factor, dense or sparse, are nonzero on and below the diagonal."""
  lower = sparse.tril(sparse.csc_array(L)).tocsc()
  lower.eliminate_zeros()
  return sparse.csc_array(lower != 0)


def _fits(kind: str, stage: int, pattern: tuple[tuple[int, int], frozenset[tuple[int, int]]], kernel: tuple[tuple[int, int], frozenset[tuple[int, int]]], block_info: tuple[BlockInfo, ...]) -> bool:
  """Whether ``stage``'s block of ``kind`` is the kernel's pattern with entries left out, padded as `MultistageKKT.stage_kernels` allows."""
  (rows, cols), entries = pattern
  (kernel_rows, kernel_cols), kernel_entries = kernel
  if kind == "B":
    shape_fits = cols == kernel_cols and rows <= kernel_rows <= block_info[stage + 1].diag_size
  else:
    shape_fits = (rows, cols) == (kernel_rows, kernel_cols)
  return shape_fits and entries <= kernel_entries


def _cover(kind: str, patterns: tuple[dict[str, Any], ...], block_info: tuple[BlockInfo, ...]) -> tuple[BlockKernel, ...]:
  """Greedily, the stages' own patterns of ``kind`` that every stage with such a block fits, each assigning the stages it covers."""
  present = {i: stage[kind] for i, stage in enumerate(patterns) if kind in stage}
  candidates = list(dict.fromkeys(present.values()))  # distinct patterns, in order of first appearance
  remaining, kernels = set(present), []
  while remaining:

    def covered(kernel: tuple[tuple[int, int], frozenset[tuple[int, int]]]) -> list[int]:
      return sorted(i for i in remaining if _fits(kind, i, present[i], kernel, block_info))

    # the pattern the most remaining stages fit; on a tie, the one more stages have exactly, then the first
    best = max(candidates, key=lambda k: (len(covered(k)), sum(present[i] == k for i in remaining), -candidates.index(k)))
    stages = covered(best)
    shape, entries = best
    padded = {i: tuple(sorted(entries - present[i][1])) for i in stages if present[i] != best}
    kernels.append(BlockKernel(kind, shape, entries, tuple(stages), padded))
    remaining -= set(stages)
  return tuple(sorted(kernels, key=lambda k: k.stages[0]))


@dataclass(frozen=True, eq=False)
class MultistageKKT:
  """The multistage structure of ``Psi``, from its pattern alone: the same object for ``piqp_sparse`` and ``piqp_dense``.

  ``pattern`` is ``Psi``'s upper triangle in the given order of the variables; `of_structure` and
  `from_matrices` build it from either solver's problem. ``cost`` is the flop model that places
  the arrow.
  """

  pattern: CanonicalPattern
  cost: BlockCost = DENSE_BLOCKS

  @classmethod
  def of_structure(cls, structure: Structure, cost: BlockCost = DENSE_BLOCKS) -> MultistageKKT:
    """From ``piqp_sparse``'s structure: the pattern of ``Psi`` its KKT system assembles."""
    return cls(KKT(structure).pattern, cost)

  @classmethod
  def from_matrices(cls, P: Any, A: Any, G: Any, cost: BlockCost = DENSE_BLOCKS) -> MultistageKKT:
    """From ``P``, ``A`` and ``G``, sparse or dense: the stored entries of a sparse matrix, the nonzero ones of a dense array, ``P``'s upper triangle."""
    return cls.of_structure(Structure.from_matrices(P, A, G)[0], cost)

  @property
  def n(self) -> int:
    return self.pattern.shape[0]

  @cached_property
  def block_info(self) -> tuple[BlockInfo, ...]:
    """PIQP's ``block_info``, which its constructor computes first."""
    return extract_arrow_structure(self.pattern, self.cost)

  @property
  def arrow_width(self) -> int:
    return self.block_info[-1].diag_size

  @cached_property
  def blocks(self) -> tuple[Block, ...]:
    """The blocks of PIQP's ``BlockKKT``: ``D_i`` on the diagonal, ``B_i`` below ``D_i``, ``E_i`` in the arrow's rows, and the corner ``D_N``.

    As in PIQP's ``construct_kkt_fac``, there is a ``B_i`` for every block but the last two, and
    it spans only the first ``off_diag_size`` rows of the next block.
    """
    n, info = self.n, self.block_info
    arrow = range(n - self.arrow_width, n)
    out = []
    for i, (start, diag, off) in enumerate(info):
      cols = range(start, start + diag)
      out.append(Block("D", i, cols, cols))
      if i < len(info) - 2 and off:
        out.append(Block("B", i, range(start + diag, start + diag + off), cols))
      if i < len(info) - 1 and len(arrow):
        out.append(Block("E", i, arrow, cols))
    return tuple(out)

  def block_mask(self) -> np.ndarray:
    """Which entries of the lower triangle the blocks cover."""
    n = self.n
    mask = np.zeros((n, n), dtype=bool)
    for block in self.blocks:
      mask[block.rows.start : block.rows.stop, block.cols.start : block.cols.stop] = True
    return np.tril(mask)

  # The pattern of L, stage by stage.

  @cached_property
  def factor_pattern(self) -> sparse.csc_array:
    """The lower pattern of ``L``, its diagonal included: the structural pattern a Cholesky factorization of ``Psi`` in the given order stores.

    It is the structural pattern of the symbolic analysis in the given order, the one the generated
    factorization stores, so an entry that cancels numerically is still in it.
    """
    analysis = symbolic.ldl(self.pattern, "natural")
    n = analysis.n
    rows = np.concatenate([np.asarray(analysis.l_rows, dtype=np.int64), np.arange(n)])
    cols = np.concatenate([np.repeat(np.arange(n), np.diff(analysis.l_ptr)), np.arange(n)])
    return sparse.csc_array((np.ones(len(rows), dtype=bool), (rows, cols)), shape=(n, n))

  @property
  def stages(self) -> int:
    """The number of stages, the blocks before the corner of the arrow."""
    return len(self.block_info) - 1

  def stage_patterns(self, L: Any = None) -> tuple[dict[str, tuple[tuple[int, int], frozenset[tuple[int, int]]]], ...]:
    """For each stage, the shape of its ``D_i``, ``B_i`` and ``E_i`` and the entries ``L`` stores in each, as ``(row, col)`` within the block.

    ``L`` defaults to ``factor_pattern``. Any other factor, a NumPy array or a SciPy matrix, counts
    its nonzero entries on and below the diagonal: the dense factor of ``piqp_dense`` stores every
    entry, and its nonzeros are the pattern to compare. A stage without a ``B_i`` or ``E_i`` has no
    key for it.
    """
    L = self.factor_pattern if L is None else _lower_nonzeros(L)
    stages: list[dict[str, tuple[tuple[int, int], frozenset[tuple[int, int]]]]] = [{} for _ in range(self.stages)]
    for block in self.blocks:
      if block.index == self.stages:
        continue
      local = L[block.rows.start : block.rows.stop, block.cols.start : block.cols.stop].tocoo()
      entries = frozenset(zip(local.row.tolist(), local.col.tolist(), strict=True))
      stages[block.index][block.kind] = ((len(block.rows), len(block.cols)), entries)
    return tuple(stages)

  def stage_changes(self, L: Any = None) -> tuple[StageChange, ...]:
    """Every block of ``L`` whose shape or pattern differs from the same block of the previous stage, by stage and then ``D``, ``B``, ``E``.

    ``L`` is as in `stage_patterns`. Stage 0 has no previous stage and is never flagged. A loop over
    the stages can share one body only between stages that no change separates.
    """
    patterns = self.stage_patterns(L)
    changes = []
    for i in range(1, len(patterns)):
      for kind in ("D", "B", "E"):
        shape, entries = patterns[i].get(kind, (None, frozenset()))
        previous_shape, previous = patterns[i - 1].get(kind, (None, frozenset()))
        if shape != previous_shape or entries != previous:
          changes.append(StageChange(i, kind, shape, previous_shape, tuple(sorted(entries - previous)), tuple(sorted(previous - entries))))
    return tuple(changes)

  def changed_stages(self, L: Any = None) -> tuple[int, ...]:
    """The stages whose ``L`` blocks differ from the previous stage's in shape or pattern; ``L`` is as in `stage_patterns`."""
    return tuple(sorted({change.stage for change in self.stage_changes(L)}))

  def stage_kernels(self, L: Any = None) -> StageKernels:
    """The fewest kernels per kind of block that compute every stage, a stage running a kernel whose pattern contains its own.

    After `stage_changes`, which flags every stage whose pattern differs from the previous one,
    this finds which of those differences only need zeros: a stage fits a kernel when its pattern
    is the kernel's with some entries left out, which the stage then passes as zeros, as the first
    stage of the chain-mass problem does with the one row of its ``B_0`` that the others store.

    - ``D_i`` and ``E_i`` fit a kernel of their own shape. A diagonal block padded with rows and
      columns would have zero pivots, and ``E_i``'s rows are the arrow and its columns the stage's.
    - ``B_i`` fits a kernel with as many columns and at least as many rows, as long as the next
      block has those rows: the extra rows are rows of ``D_{i+1}``, which hold zeros in ``Psi``.

    The kernels' patterns are stages' own, chosen greedily: each time, the pattern that the most
    remaining stages fit, so a kernel never computes more than the largest stage it serves.
    ``runs`` lists the consecutive stages that run the same three kernels. ``L`` is as in
    `stage_patterns`.
    """
    patterns = self.stage_patterns(L)
    kernels = {kind: _cover(kind, patterns, self.block_info) for kind in ("D", "B", "E")}
    table = StageKernels(kernels["D"], kernels["B"], kernels["E"], ())
    runs: list[StageRun] = []
    for i in range(self.stages):
      ids = (table.kernel_of("D", i), table.kernel_of("B", i), table.kernel_of("E", i))
      if runs and (runs[-1].D, runs[-1].B, runs[-1].E) == ids and runs[-1].last == i - 1:
        runs[-1] = runs[-1]._replace(last=i)
      else:
        runs.append(StageRun(i, i, *ids))
    return table._replace(runs=tuple(runs))
