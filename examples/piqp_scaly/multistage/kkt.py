"""PIQP 0.7.0's ``sparse::MultistageKKT`` (``sparse/multistage_kkt.hpp`` and ``.tpp``): the condensed KKT matrix factored by stages, in the given order of the variables."""

from __future__ import annotations

from collections.abc import Callable
import re
from dataclasses import replace

import numpy as np

import scaly as sc

from ..data import Problem
from ..kkt import KKT, KKTUpdateOptions
from ..sparse.utils import rows_cols
from ..utils import Outlined, const_bool, index, with_values, zeros
from .block_structure import BlockInfo, BlockKKT, BlockLayout, BlockMat, BlockPattern, BlockVec, Placement
from .multistage_kkt import extract_arrow_structure
from .stage_kernels import StageKernel, StageKernels
from .utils import (
  add_blocks,
  block_of,
  column,
  dense,
  from_next_stage,
  from_previous_stage,
  lower,
  packed_blocks,
  product,
  restricted,
  sampled_product,
  scatter_blocks,
  stacked_zeros,
  strictly_lower,
  transposed_times,
)


# A block of P, AT, GT, AtA or kkt_fac as one field: {container}_{kind}{segment}, or {container}_corner
_BLOCK_FIELD = re.compile(r"(P|AT|GT|AtA|kkt_fac)_(?:([DBE])(\d+)|corner)")


class MultistageKKT(KKT):
  """PIQP's ``sparse::MultistageKKT<T, I>``.

  Like ``KKT_ALL_ELIMINATED``, both the equality and the inequality rows are eliminated, so the
  matrix it factorizes is ``n x n``: ``P + diag(x_reg) + 1/delta * AT A + GT W^-1 G``. It keeps the
  given order of the variables and factors that matrix by the stage blocks its constructor finds.

  PIQP allocates each block when an entry first lands in it. Here the blocks are stacked by stage,
  so each of PIQP's functions that fills blocks is split in two: a ``*_pattern`` half, run when the
  solver is generated, finds which blocks exist and where each entry goes, and the other half
  writes the values.
  """

  # whether the blocks of P, AT, GT, AtA and GtG keep their pattern, as `SparseDataMultistageKKT`'s
  # do; PIQP's are dense
  sparse_data = False

  m_delta: sc.Expr
  m_z_reg_inv: sc.Expr
  work_z: sc.Expr

  # PIQP's block_info: the blocks of the condensed KKT matrix, the corner of the arrow last
  block_info: tuple[BlockInfo, ...]
  # the kernels of the factorization and the triangular solves, and their kernel ranges
  stage_kernels: StageKernels
  # kkt_fac and the triangular solves' vectors, by kernel range
  factor_layout: BlockLayout
  # P, AT, GT, AtA and GtG, by segment; where each stored entry of P_utri, AT and GT goes in its
  # blocks, which update_data reads again
  layout: BlockLayout
  P_placements: tuple[Placement, ...]
  AT_placements: tuple[Placement, ...]
  GT_placements: tuple[Placement, ...]

  P: BlockKKT
  AT: BlockMat
  GT: BlockMat
  G_scaling: BlockVec
  GT_scaled: BlockMat
  AtA: BlockKKT
  GtG: BlockKKT
  # PIQP's kkt_fac: the blocks of P + 1/delta * AT A + GT W^-1 G + diag(x_reg), which the
  # factorization overwrites with its Cholesky factor. Factored, each kernel range's D holds its
  # stages' panels (`StageKernel.factor`), B and E are none and the corner is L_N.
  kkt_fac: BlockKKT

  # The solver's loops, branches and generated functions pass values as named fields, one sc.Expr
  # each, which they read with getattr and write back with setattr. A block container is not one
  # sc.Expr, so each of its blocks that exists is its own field, named by `BlockKKT.fields` and
  # `BlockMat.fields`; __getattr__ and __setattr__ route those names to the blocks. Which blocks exist
  # is fixed when the solver is generated, so the tables are the instance's, built from the layout.

  def param_fields(self, data: Problem) -> tuple[str, ...]:
    # what the iteration only reads: P for eval_P_x, AT and GT for the evaluations and the solve, AtA
    # for assemble_kkt_factor
    return (*self.P.fields("P"), *self.AT.fields("AT"), *self.GT.fields("GT"), *self.AtA.fields("AtA"))

  def __getattr__(self, name: str) -> sc.Expr:
    """A block of a container, by its field name; called only for names that are not attributes."""
    match = _BLOCK_FIELD.fullmatch(name)
    if match is None:
      raise AttributeError(name)
    container, kind, r = match.groups()
    blocks = object.__getattribute__(self, container)
    value = blocks.D_corner if r is None else getattr(blocks, kind)[int(r)]
    if value is None:
      raise AttributeError(name)
    return value

  def __setattr__(self, name: str, value: object) -> None:
    match = _BLOCK_FIELD.fullmatch(name)
    if match is None:
      object.__setattr__(self, name, value)
      return
    assert isinstance(value, sc.Expr)
    container, kind, r = match.groups()
    object.__setattr__(self, container, getattr(self, container).with_block(kind, None if r is None else int(r), value))

  def __init__(self, data: Problem) -> None:
    """PIQP's constructor ``MultistageKKT(data, num_threads)``: the workspace, ``extract_arrow_structure`` and the block storage.

    PIQP's ``num_threads`` has no counterpart: the generated code runs on one thread.
    """
    # init workspace
    self.m_delta = sc.const(1.0)

    self.m_z_reg_inv = zeros(data.m)
    self.work_z = zeros(data.m)

    # ----- 1. The multistage structure, found from the patterns when the solver is generated -----
    # the stages' blocks D_i, B_i and E_i, and which of them each matrix fills
    self.block_info = extract_arrow_structure(data)
    assert data.P_utri is not None and data.AT is not None and data.GT is not None
    P_pattern, self.P_placements = self.utri_pattern(data.P_utri)
    AT_pattern, self.AT_placements, AT_perm, AT_perm_inv, AT_block_row_sizes = self.transpose_pattern(data.AT)
    GT_pattern, self.GT_placements, GT_perm, GT_perm_inv, GT_block_row_sizes = self.transpose_pattern(data.GT)
    # block_syrk_ln_alloc(AT, AT, AtA) and block_syrk_ln_alloc(GT, GT_scaled, GtG): GT_scaled has GT's blocks
    AtA_pattern = self.transpose_product_pattern(AT_pattern)
    GtG_pattern = self.transpose_product_pattern(GT_pattern)
    # init_kkt_fac()
    kkt_fac_pattern = self.construct_kkt_factor(P_pattern, AtA_pattern, GtG_pattern)

    # ----- 2. Kernels and kernel ranges: the factorization and the triangular solves -----
    # Stages with the same D, B and E shapes (B may be padded with zero rows) share one kernel.
    # A kernel range is consecutive stages run by one loop of one kernel.
    self.stage_kernels = StageKernels.of(self.block_info, kkt_fac_pattern)

    # ----- 3. Storage -----
    # kkt_fac: by kernel range (padded B), read by the kernels.
    # P, AT, GT, AtA, GtG: by segment, consecutive stages whose blocks of these matrices have the same sizes
    # (no padding), used by the products. Each segment lies inside one kernel range.
    self.factor_layout = self.stage_kernels.layout
    # Blocks that keep their pattern also need the same entries along a segment, in every container;
    # those of AtA and GtG, which the products would lose next to a dense block, are also kept to store them
    entries: tuple[list[tuple[Placement, ...]], ...] = ()
    self.AtA_entries: list[tuple[Placement, ...]] = []
    self.GtG_entries: list[tuple[Placement, ...]] = []
    if self.sparse_data:
      self.AtA_entries = self.transpose_product_entries(self.AT_placements, AT_block_row_sizes)
      self.GtG_entries = self.transpose_product_entries(self.GT_placements, GT_block_row_sizes)
      entries = (
        self.stage_entries(self.P_placements),
        *(self.stage_entries(p) for p in (self.AT_placements, self.GT_placements)),
        self.AtA_entries,
        self.GtG_entries,
      )
    self.layout = BlockLayout.of(
      self.block_info,
      [P_pattern, AT_pattern, GT_pattern, AtA_pattern, GtG_pattern, kkt_fac_pattern],
      [AT_block_row_sizes, GT_block_row_sizes],
      self.factor_layout,
      entries,
    )

    self.P = self.utri_to_kkt(data.P_utri, self.P_placements)

    self.AT = self.transpose_to_block_mat(data.AT, self.AT_placements, AT_perm, AT_perm_inv, AT_block_row_sizes)
    self.GT = self.transpose_to_block_mat(data.GT, self.GT_placements, GT_perm, GT_perm_inv, GT_block_row_sizes)
    self.G_scaling = BlockVec.of_rows(self.layout, self.GT.block_row_sizes)
    self.GT_scaled = self.GT

    # block_syrk_ln_calc(AT, AT, AtA): AtA is fixed until A changes
    self.AtA = self.transpose_product(self.AT, self.AtA_entries)
    # GtG depends on z_reg, so update_scalings_and_factor computes it, here only its blocks
    self.GtG = BlockKKT.zeros(self.layout, GtG_pattern)

    self.kkt_fac = self.factor_zeros()

    # what update_scalings_and_factor writes and the solves read after it: the factor, whose blocks
    # are those of the matrix it overwrites
    kkt_fac_fields = tuple(self.kkt_fac.fields("kkt_fac"))
    self.factor_fields = ("m_delta", "m_z_reg_inv", *kkt_fac_fields)
    # what solve reads, and P, which eval_P_x reads in the iterative refinement
    self.solve_fields = ("m_delta", "m_z_reg_inv", *kkt_fac_fields, *self.P.fields("P"), *self.AT.fields("AT"), *self.GT.fields("GT"))
    # the rows of A and G, which solve reads where PIQP reads data
    self._p, self._m = data.p, data.m
    # the named Functions of `_outlined`, by name, shared with every copy
    self._outlined_functions: dict[str, Outlined] = {}

  def _outlined(
    self, name: str, fields: tuple[str, ...], body: Callable[[MultistageKKT, dict[str, sc.Expr]], dict[str, sc.Expr]], **vectors: sc.Expr
  ) -> dict[str, sc.Expr]:
    """``body`` as the named Function ``name``, generated once and called from every site, as PIQP calls its KKT solver's methods.

    The Function reads ``fields`` of this object and ``vectors``; ``body`` runs on a copy holding
    them, and returns the outputs by name.
    """
    if name not in self._outlined_functions:

      def run(values: dict[str, sc.Expr]) -> dict[str, sc.Expr]:
        return body(with_values(self, **{field: values[field] for field in fields}), values)

      self._outlined_functions[name] = Outlined(run, name)
    return self._outlined_functions[name]({**{field: getattr(self, field) for field in fields}, **vectors})

  def stage_entries(self, placements: tuple[Placement, ...]) -> list[tuple[Placement, ...]]:
    """For each stage, where its entries lie in its blocks, in order, with the block numbers set to 0: what its blocks' patterns are."""
    count = len(self.block_info) - 1
    entries: list[list[Placement]] = [[] for _ in range(count)]
    for p in placements:
      if p.block < count:
        entries[p.block].append(p._replace(block=0))
    return [tuple(sorted(stage)) for stage in entries]

  def transpose_product_entries(self, placements: tuple[Placement, ...], block_row_sizes: tuple[int, ...]) -> list[tuple[Placement, ...]]:
    """`stage_entries` of `transpose_product` for the `BlockMat` with these entries and row blocks: the products' patterns, computed on booleans.

    A stage's blocks read its own blocks of ``A`` and, for ``D`` and ``E``, the ``B`` and ``E``
    blocks of the stage before, as `transpose_product` does.
    """
    stages = self.block_info[:-1]
    a = self.block_info[-1].diag_size
    blocks = []
    for i, b in enumerate(stages):
      shapes = {"D": b.diag_size, "B": b.off_diag_size, "E": a}
      X = {kind: np.zeros((rows, block_row_sizes[i]), dtype=bool) for kind, rows in shapes.items()}
      for p in placements:
        if p.block == i:
          X[p.kind][p.row, p.col] = True
      blocks.append(X)

    def product(X: np.ndarray, Y: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
      out = np.zeros(shape, dtype=bool)
      out[: X.shape[0], : Y.shape[0]] = (X.astype(np.int64) @ Y.T.astype(np.int64)) > 0
      return out

    out = []
    for i, b in enumerate(stages):
      d, o, X, previous = b.diag_size, b.off_diag_size, blocks[i], blocks[i - 1] if i > 0 else None
      D = product(X["D"], X["D"], (d, d))
      E = product(X["E"], X["D"], (a, d))
      if previous is not None:
        D |= product(previous["B"], previous["B"], (d, d))
        E |= product(previous["E"], previous["B"], (a, d))
      products = {"D": np.tril(D), "B": product(X["B"], X["D"], (o, d)), "E": E}
      out.append(tuple(Placement(kind, 0, int(row), int(col)) for kind, M in products.items() for row, col in np.argwhere(M)))
    return out

  def _blocks(self, values: sc.Expr, placements: tuple[Placement, ...], kind: str, stages: range, shape: tuple[int, int]) -> sc.Expr | None:
    """The ``kind`` blocks of the segment ``stages``: dense, or keeping their pattern with `sparse_data`."""
    return (packed_blocks if self.sparse_data else scatter_blocks)(values, placements, kind, stages, shape)

  def utri_pattern(self, A_utri: sc.Expr) -> tuple[BlockPattern, tuple[Placement, ...]]:
    """Where PIQP's ``utri_to_kkt`` writes each stored entry of the upper triangle ``A_utri``, and so which blocks it allocates.

    ``placements[k]`` is where ``A_utri.values()[k]`` goes in the lower triangle, which
    `utri_to_kkt` reads to write the values.
    """
    block_info = self.block_info
    N = len(block_info)
    n = A_utri.shape[0]
    arrow_width = block_info[-1].diag_size
    starts = np.array([b.start for b in block_info])
    D, B, E = [False] * N, [False] * (N - 2), [False] * (N - 1)
    placements: list[Placement] = []
    # an entry (j, i) of the upper triangle is the entry (i, j) of the lower one
    cols, rows = rows_cols(A_utri)
    for i, j in zip(rows.tolist(), cols.tolist(), strict=True):
      block_index = block_of(starts, i)
      block_start = block_info[block_index].start
      # check if on diagonal
      if j >= block_start:
        D[block_index] = True
        placements.append(Placement("D", block_index, i - block_start, j - block_start))
      # check if on arrow
      elif i >= n - arrow_width:
        arrow_block_index = block_of(starts, j)
        E[arrow_block_index] = True
        placements.append(Placement("E", arrow_block_index, i - block_start, j - block_info[arrow_block_index].start))
      # we have to be on off diagonal
      else:
        assert j >= block_info[block_index - 1].start, "indexes in no valid block"
        B[block_index - 1] = True
        placements.append(Placement("B", block_index - 1, i - block_start, j - block_info[block_index - 1].start))
    return BlockPattern(tuple(D), tuple(B), tuple(E)), tuple(placements)

  def utri_to_kkt(self, A_utri: sc.Expr, placements: tuple[Placement, ...]) -> BlockKKT:
    """PIQP's ``utri_to_kkt``: the upper triangle ``A_utri`` as the lower triangle of a `BlockKKT`.

    Where each entry goes is PIQP's walk over ``A_utri``, which only reads its pattern: `utri_pattern`
    makes it when the solver is generated and returns it as ``placements``. Here PIQP's
    ``BLASFEO_DMATEL`` becomes, for each segment, one scatter of the values into the stacked blocks.
    """
    N = len(self.block_info)
    arrow_width = self.layout.arrow_width
    values = A_utri.values()

    D, B, E = [], [], []
    for stages in self.layout.segments:
      d, o = self.layout.sizes(stages)
      D.append(self._blocks(values, placements, "D", stages, (d, d)))
      B.append(self._blocks(values, placements, "B", stages, (o, d)))
      E.append(self._blocks(values, placements, "E", stages, (arrow_width, d)))
    D_corner = self._blocks(values, placements, "D", range(N - 1, N), (arrow_width, arrow_width))
    if D_corner is not None:
      D_corner = D_corner[0] if self.sparse_data else D_corner.reshape((arrow_width, arrow_width))
    return BlockKKT(tuple(D), tuple(B), tuple(E), D_corner)

  def transpose_pattern(self, sAT: sc.Expr) -> tuple[BlockPattern, tuple[Placement, ...], np.ndarray, np.ndarray, tuple[int, ...]]:
    """Where PIQP's ``transpose_to_block_mat`` writes each stored entry of ``sAT`` with ``store_transpose``, and the blocks, ``perm``, ``perm_inv`` and ``block_row_sizes`` of the `BlockMat`.

    Each row of ``A`` goes to the row block of its first column, at most the last stage. ``perm[k]``
    is where the ``k``-th row goes in block order, the empty rows last, and ``perm_inv`` the inverse.
    ``placements[k]`` is where ``sAT.values()[k]`` goes in the transposed blocks: row ``j`` of the
    block's variables, column the row's place in its row block.
    """
    block_info = self.block_info
    N = len(block_info)
    n, rows = sAT.shape
    arrow_width = block_info[-1].diag_size
    starts = np.array([b.start for b in block_info[:-1]])
    variables, constraints = rows_cols(sAT)

    first_col = np.full(rows, -1)
    for j, i in zip(variables.tolist(), constraints.tolist(), strict=True):
      if first_col[i] < 0 or j < first_col[i]:
        first_col[i] = j
    # an empty row has no block
    block_of_row = np.array([block_of(starts, j) if j >= 0 else -1 for j in first_col.tolist()], dtype=np.int64)

    block_row_sizes = np.bincount(block_of_row[block_of_row >= 0], minlength=N - 1)
    offsets = np.concatenate(([0], np.cumsum(block_row_sizes)))
    perm = np.empty(rows, dtype=np.int64)
    fill = offsets[:-1].copy()
    no_block = int(offsets[-1])
    for i, block_index in enumerate(block_of_row.tolist()):
      if block_index >= 0:
        perm[i], fill[block_index] = fill[block_index], fill[block_index] + 1
      else:
        # empty rows get put in the back to ensure correct permutation
        perm[i], no_block = no_block, no_block + 1
    perm_inv = np.empty_like(perm)
    perm_inv[perm] = np.arange(rows)

    D, B, E = [False] * (N - 1), [False] * (N - 2), [False] * (N - 1)
    placements: list[Placement] = []
    for j, i in zip(variables.tolist(), constraints.tolist(), strict=True):
      block_index = int(block_of_row[i])
      block = block_info[block_index]
      # the row's place in its row block
      block_i = int(perm[i] - offsets[block_index])
      # arrow
      if j + arrow_width >= n:
        E[block_index] = True
        placements.append(Placement("E", block_index, j + arrow_width - n, block_i))
      # first block
      elif j < block.start + block.diag_size:
        D[block_index] = True
        placements.append(Placement("D", block_index, j - block.start, block_i))
      # second block
      else:
        assert j < block.start + block.diag_size + block.off_diag_size, "indexes in no valid block"
        B[block_index] = True
        placements.append(Placement("B", block_index, j - block.start - block.diag_size, block_i))
    return BlockPattern(tuple(D), tuple(B), tuple(E)), tuple(placements), perm, perm_inv, tuple(block_row_sizes.tolist())

  def transpose_to_block_mat(
    self, sAT: sc.Expr, placements: tuple[Placement, ...], perm: np.ndarray, perm_inv: np.ndarray, block_row_sizes: tuple[int, ...]
  ) -> BlockMat:
    """PIQP's ``transpose_to_block_mat`` with ``store_transpose``: ``sAT``, the transpose of ``A``, as the `BlockMat` of ``A`` stored transposed.

    As for `utri_to_kkt`, where each entry goes is PIQP's walk over the pattern, which
    `transpose_pattern` makes when the solver is generated and returns as ``placements``, with the
    row permutation and the rows of each row block. Here PIQP's ``BLASFEO_DMATEL`` becomes, for each
    segment, one scatter of the values into the stacked blocks.
    """
    arrow_width = self.layout.arrow_width
    values = sAT.values()

    D, B, E = [], [], []
    for stages in self.layout.segments:
      d, o = self.layout.sizes(stages)
      r = block_row_sizes[stages[0]]
      D.append(self._blocks(values, placements, "D", stages, (d, r)))
      B.append(self._blocks(values, placements, "B", stages, (o, r)))
      E.append(self._blocks(values, placements, "E", stages, (arrow_width, r)))
    return BlockMat(perm, perm_inv, block_row_sizes, tuple(D), tuple(B), tuple(E))

  @staticmethod
  def transpose_product_pattern(A: BlockPattern) -> BlockPattern:
    """PIQP's ``block_syrk_ln_alloc``: which blocks of the lower triangle of ``Aᵀ A`` exist, from the pattern of the `BlockMat` of ``A``.

    PIQP's routine takes two matrices; every call here passes the same one twice. Row block ``i`` of
    ``A`` reaches stage ``i``'s variables (``D``), the first ones of stage ``i+1`` (``B``) and the
    arrow (``E``). A block of ``Aᵀ A`` exists when one of the products that land in it has both of
    its factors.
    """
    N = len(A.D) + 1
    # ----- DIAGONAL -----
    # D_i: stage i's rows, and the rows of stage i-1 that reach stage i; the corner: every arrow row
    D = [A.D[i] or (i > 0 and A.B[i - 1]) for i in range(N - 1)]
    D.append(any(A.E[i] for i in range(N - 1)))
    # ----- OFF-DIAGONAL -----
    # B_i: stage i+1 against stage i, through stage i's rows
    B_ = [A.B[i] and A.D[i] for i in range(N - 2)]
    # ----- ARROW -----
    # E_i: the arrow against stage i, through stage i's rows and those of stage i-1
    E = [(A.E[i] and A.D[i]) or (i > 0 and A.E[i - 1] and A.B[i - 1]) for i in range(N - 1)]
    return BlockPattern(tuple(D), tuple(B_), tuple(E))

  def transpose_product(self, sA: BlockMat, entries: list[tuple[Placement, ...]]) -> BlockKKT:
    """PIQP's ``block_syrk_ln_calc`` with both operands ``A``: the lower triangle of ``Aᵀ A`` as a `BlockKKT`, from the `BlockMat` of ``A``.

    The blocks are those `transpose_product_pattern` finds, which the layout keeps along each segment.
    Every block is a sum of products of the matrix's blocks, independent of the other blocks,
    so each product runs at once over the stages of a segment: ``X @ swapaxes(Y, 1, 2)`` is PIQP's
    ``X_i * Y_i^T`` for every stage ``i`` of the segment. The rows of stage ``i`` also reach the first
    ``o`` variables of stage ``i+1``, so two products land one stage later: in the top-left of the
    next stage's ``D`` and in the first columns of its ``E``.

    With `sparse_data`, ``entries`` gives each stage's entries of the product, from
    `transpose_product_entries`, and each block keeps only those.
    """
    a = self.layout.arrow_width

    def places(kind: str, stages: range) -> list[tuple[int, int]]:
      return [(p.row, p.col) for p in entries[stages[0]] if p.kind == kind] if entries else []

    def kept(X: sc.Expr | None, kind: str, stages: range) -> sc.Expr | None:
      return restricted(X, places(kind, stages)) if entries else X

    def own(X: sc.Expr | None, Y: sc.Expr | None, kind: str, stages: range) -> sc.Expr | None:
      """``X_i Y_i^T``, at the entries of the block alone when it keeps its pattern."""
      return sampled_product(X, Y, places(kind, stages)) if entries else product(X, Y)

    # the products that land in the next stage's D and E: stage i's rows that reach stage i+1
    to_next_D = [product(AB, AB) for AB in sA.B]
    to_next_E = [product(AE, AB) for AE, AB in zip(sA.E, sA.B, strict=True)]

    D, B, E = [], [], []
    corner = None
    for r, stages in enumerate(self.layout.segments):
      d, _ = self.layout.sizes(stages)
      # D_{i,i} = lower triangular of A_{i,i} * A_{i,i}^T + A_{i-1,i} * A_{i-1,i}^T
      D.append(kept(lower(add_blocks(own(sA.D[r], sA.D[r], "D", stages), from_previous_stage(to_next_D, r, stages, (d, d)))), "D", stages))
      # D_{i+1,i} = A_{i,i+1} * A_{i,i}^T
      B.append(kept(own(sA.B[r], sA.D[r], "B", stages), "B", stages))
      # D_{N,i} = A_{i,N} * A_{i,i}^T + A_{i-1,N} * A_{i-1,i}^T
      E.append(kept(add_blocks(own(sA.E[r], sA.D[r], "E", stages), from_previous_stage(to_next_E, r, stages, (a, d))), "E", stages))
      # D_{N,N} += lower triangular of A_{i,N} * A_{i,N}^T, summed over the stages
      arrow = product(sA.E[r], sA.E[r])
      corner = add_blocks(corner, None if arrow is None else arrow.sum(axis=0))
    return BlockKKT(tuple(D), tuple(B), tuple(E), lower(corner))

  @staticmethod
  def construct_kkt_factor(P: BlockPattern, AtA: BlockPattern, GtG: BlockPattern) -> BlockPattern:
    """PIQP's ``construct_kkt_fac<true>``, which ``init_kkt_fac`` calls: which blocks of ``kkt_fac`` exist, for the matrix and its Cholesky factor.

    Every diagonal block exists, since ``diag(x_reg)`` fills it. An off-diagonal or arrow block
    exists where ``P``, ``AtA`` or ``GtG`` has one. The factorization adds one more: the arrow block
    ``F_i = (E_i - F_{i-1} C_{i-1}^T) L_i^{-T}`` is not zero once ``E_{i-1}`` and ``B_{i-1}`` exist,
    so the arrow fills along the stages that ``B`` couples, in stage order as PIQP walks them.
    """
    N = len(P.D)

    # ----- DIAGONAL -----
    D = [True] * N

    # ----- OFF-DIAGONAL -----
    B = [P.B[i] or AtA.B[i] or GtG.B[i] for i in range(N - 2)]

    # ----- ARROW -----
    E: list[bool] = []
    for i in range(N - 1):
      E.append(P.E[i] or AtA.E[i] or GtG.E[i] or (i > 0 and E[i - 1] and B[i - 1]))
    return BlockPattern(tuple(D), tuple(B), tuple(E))

  def factor_zeros(self) -> BlockKKT:
    """``kkt_fac`` before its first factorization, in the factor's shapes: for each range of stages of a kernel, zero panels."""
    a = self.factor_layout.arrow_width
    loops = self.stage_kernels.loops
    D = tuple(stacked_zeros(stages, kernel.panel_size) for stages, kernel in loops)
    return BlockKKT(D, (None,) * len(loops), (None,) * len(loops), sc.const(np.zeros((a, a))) if a > 0 else None)

  def assemble_kkt_factor(self, x_reg: sc.Expr) -> None:
    """PIQP's ``construct_kkt_fac<false>``: ``kkt_fac`` filled with the lower triangle of ``P + 1/delta * AT A + GT W^-1 G + diag(x_reg)``.

    Each block is the sum of the blocks of ``P``, ``AtA`` and ``GtG`` that exist, ``diag(x_reg)``
    added on the diagonal. An arrow block that only the factorization fills starts at zero. Each
    kernel range of ``kkt_fac`` joins the segments it holds, ``B`` padded with zero rows to the
    kernel's coupling.
    """
    layout, factor = self.layout, self.factor_layout
    a = layout.arrow_width
    delta_inv = 1.0 / self.m_delta

    def scaled(X: sc.Expr | None) -> sc.Expr | None:
      return None if X is None else delta_inv * X

    def joined(kind: str, parts: list[int], rows: int, cols: int) -> sc.Expr:
      """The ``kind`` blocks of the containers' segments ``parts``, each ``rows x cols``, zero where none exists."""
      blocks = []
      for r in parts:
        stages = layout.segments[r]
        X = dense(add_blocks(*(getattr(M, kind)[r] for M in (self.P, scaled_AtA, self.GtG))))
        if X is None:
          X = stacked_zeros(stages, rows, cols)
        elif X.shape[1] < rows:
          X = sc.pad(X, ((0, 0), (0, rows - X.shape[1]), (0, 0)))
        blocks.append(X)
      return blocks[0] if len(blocks) == 1 else sc.concat(blocks, axis=0)

    scaled_AtA = BlockKKT(*(tuple(scaled(X) for X in getattr(self.AtA, kind)) for kind in "DBE"), scaled(self.AtA.D_corner))
    x_reg_block = BlockVec.of_vector(factor, x_reg)
    D, B, E = [], [], []
    for f, (stages, kernel) in enumerate(self.stage_kernels.loops):
      d, o = kernel.d, kernel.o
      parts = [r for r, segment in enumerate(layout.segments) if segment[0] in stages]
      # D_i = P.D_i + delta^{-1} * AtA.D_i + GtG.D_i, diag(D_i) += x_reg
      x_reg_f = x_reg_block.x[f]
      assert x_reg_f is not None
      D.append(joined("D", parts, d, d) + x_reg_f.reshape((len(stages), d, 1)) * sc.const(np.eye(d)))
      # B_i = P.B_i + delta^{-1} * AtA.B_i + GtG.B_i, padded to the kernel's coupling
      B.append(joined("B", parts, o, d) if kernel.has_B else None)
      # E_i = P.E_i + delta^{-1} * AtA.E_i + GtG.E_i, zero where only the factorization fills it
      E.append(joined("E", parts, a, d) if kernel.has_E else None)

    D_corner = None
    if x_reg_block.corner is not None:
      terms = dense(add_blocks(self.P.D_corner, scaled_AtA.D_corner, self.GtG.D_corner))
      diagonal = sc.diag(x_reg_block.corner)
      D_corner = diagonal if terms is None else terms + diagonal
    self.kkt_fac = BlockKKT(tuple(D), tuple(B), tuple(E), D_corner)

  def update_data(self, data: Problem, options: KKTUpdateOptions) -> None:
    """PIQP's ``update_data``: the blocks of the matrices an update changed, refilled with their new values.

    An update keeps the patterns setup was given, so each refill reads the placements, permutation
    and row blocks the constructor found, as PIQP's ``transpose_to_block_mat<false>`` writes into the
    blocks it already allocated.
    """
    if options & KKTUpdateOptions.KKT_UPDATE_P:
      assert data.P_utri is not None
      self.P = self.utri_to_kkt(data.P_utri, self.P_placements)

    if options & KKTUpdateOptions.KKT_UPDATE_A:
      assert data.AT is not None
      self.AT = self.transpose_to_block_mat(data.AT, self.AT_placements, self.AT.perm, self.AT.perm_inv, self.AT.block_row_sizes)
      self.AtA = self.transpose_product(self.AT, self.AtA_entries)

    if options & KKTUpdateOptions.KKT_UPDATE_G:
      assert data.GT is not None
      self.GT = self.transpose_to_block_mat(data.GT, self.GT_placements, self.GT.perm, self.GT.perm_inv, self.GT.block_row_sizes)

  def update_scalings_and_factor(self, data: Problem, delta: sc.Expr, x_reg: sc.Expr, z_reg: sc.Expr) -> sc.Expr:
    """PIQP's ``update_scalings_and_factor``, as the named Function ``factor_kkt``: `_update_scalings_and_factor` on the matrices the iteration only reads."""

    def body(kkt: MultistageKKT, v: dict[str, sc.Expr]) -> dict[str, sc.Expr]:
      ok = kkt._update_scalings_and_factor(v["delta"], v["x_reg"], v["z_reg"])
      return {"ok": ok, **{field: getattr(kkt, field) for field in kkt.factor_fields}}

    out = self._outlined("factor_kkt", self.param_fields(data), body, delta=delta, x_reg=x_reg, z_reg=z_reg)
    for field in self.factor_fields:
      setattr(self, field, out[field])
    return out["ok"]

  def solve(self, data: Problem, rhs_x: sc.Expr, rhs_y: sc.Expr, rhs_z: sc.Expr) -> tuple[sc.Expr, sc.Expr, sc.Expr]:
    """PIQP's ``solve``, as the named Function ``kkt_solve``: `_solve` on the factor and the matrices it reads."""

    def body(kkt: MultistageKKT, v: dict[str, sc.Expr]) -> dict[str, sc.Expr]:
      x, y, z = kkt._solve(v["rhs_x"], v["rhs_y"], v["rhs_z"])
      return {"lhs_x": x, "lhs_y": y, "lhs_z": z, "work_z": kkt.work_z}

    out = self._outlined("kkt_solve", self.solve_fields, body, rhs_x=rhs_x, rhs_y=rhs_y, rhs_z=rhs_z)
    self.work_z = out["work_z"]
    return out["lhs_x"], out["lhs_y"], out["lhs_z"]

  def _update_scalings_and_factor(self, delta: sc.Expr, x_reg: sc.Expr, z_reg: sc.Expr) -> sc.Expr:
    """PIQP's ``update_scalings_and_factor``: ``GtG`` for the new ``z_reg``, ``kkt_fac`` for ``delta`` and ``x_reg``, then its factorization.

    Returns whether every pivot is usable, as `factor_kkt` does.
    """
    self.m_delta = delta
    self.m_z_reg_inv = 1.0 / z_reg

    # populate G scaling vector: entry k of the row blocks, in block order, is sqrt(z_reg_inv) of row perm_inv[k]
    self.G_scaling = self.row_blocks_of(self.GT, self.m_z_reg_inv.sqrt())

    self.GT_scaled = self.scale_columns(self.GT, self.G_scaling)
    self.GtG = self.transpose_product(self.GT_scaled, self.GtG_entries)
    self.assemble_kkt_factor(x_reg)

    return self.factor_kkt()

  def row_blocks_of(self, sAT: BlockMat, z: sc.Expr) -> BlockVec:
    """The vector ``z`` of the rows of ``A``, cut into ``sAT``'s row blocks: PIQP's loop that fills ``G_scaling``.

    The row blocks follow one another in block order, so the rows of a segment are one slice of
    ``perm_inv``, reshaped to ``(len(stages), r)``.
    """
    offsets = np.concatenate(([0], np.cumsum(sAT.block_row_sizes)))
    x = []
    for stages in self.layout.segments:
      r = sAT.block_row_sizes[stages[0]]
      rows = sAT.perm_inv[offsets[stages[0]] : offsets[stages[-1] + 1]]
      x.append(sc.gather(z, index(rows)).reshape((len(stages), r)) if r > 0 else None)
    return BlockVec(tuple(x), None)

  def scale_columns(self, sA: BlockMat, v: BlockVec) -> BlockMat:
    """PIQP's ``block_gemm_nd``: every block of ``sA`` times ``diag(v)`` of its row block, ``blasfeo_dgemm_nd``.

    The blocks are stored transposed, so a row of ``A`` is a column of each block, and the scaling
    multiplies each block's columns: ``X * v.reshape((len(stages), 1, r))`` for every stage of a segment.
    """

    def scaled(blocks: tuple[sc.Expr | None, ...]) -> tuple[sc.Expr | None, ...]:
      out = []
      for stages, X, x in zip(self.layout.segments, blocks, v.x, strict=True):
        out.append(None if X is None or x is None else X * x.reshape((len(stages), 1, x.shape[1])))
      return tuple(out)

    return replace(sA, D=scaled(sA.D), B=scaled(sA.B), E=scaled(sA.E))

  def factor_kkt(self) -> sc.Expr:
    """PIQP's ``factor_kkt``: ``kkt_fac`` overwritten with its Cholesky factor, stage by stage, then ``L_N = chol(D_N)``.

    Each kernel range is one ``sc.scan`` calling its kernel's ``factor`` step once per stage
    (`StageKernel.factor` gives the recurrence). What the previous range sends to its first stage,
    ``C C^T`` and ``F C^T``, is subtracted from that stage's ``D`` and ``E`` before the loop, so a
    kernel reads only its own stages' blocks. ``kkt_fac`` is left with each range's panels in
    ``D``, and ``L_N``.

    Returns whether every pivot is usable. PIQP's ``blasfeo_dpotrf_l`` fails on a pivot that is
    not positive; Scaly's test is stricter: a pivot no larger than machine epsilon times its
    diagonal entry fails too.
    """
    a = self.factor_layout.arrow_width
    fac = self.kkt_fac

    ok = const_bool(True)
    corner = fac.D_corner
    # what the last stage of the previous kernel range sends on, o_prev x o_prev and a x o_prev; None when it sends nothing
    S_last: sc.Expr | None = None
    T_last: sc.Expr | None = None
    panels = []
    for f, (stages, kernel) in enumerate(self.stage_kernels.loops):
      d, o = kernel.d, kernel.o
      D, B, E = fac.D[f], fac.B[f], fac.E[f]
      assert D is not None
      # the update from the previous kernel range, on this range's first stage
      if S_last is not None:
        D = D - _on_first(sc.pad(S_last, ((0, d - S_last.shape[0]), (0, d - S_last.shape[1]))), len(stages))
      if T_last is not None and E is not None:
        E = E - _on_first(sc.pad(T_last, ((0, 0), (0, d - T_last.shape[1]))), len(stages))

      init: list[sc.Expr] = [ok]
      if kernel.has_B:
        init.append(zeros(kernel.coupling_size))
        if kernel.has_E:
          init.append(sc.const(np.zeros((a, o))))
      if kernel.has_E:
        assert corner is not None
        init.append(corner)
      blocks = tuple(X for X in (D, B, E) if X is not None)
      # the kernel once per stage of the range; carry and input are tuples of the blocks that exist
      (carry,), (ys,) = sc.scan(kernel.factor, (tuple(init),), (blocks,), length=len(stages))

      c, y = iter(carry), iter(ys)
      ok = next(c)
      # C C^T, o x o from its packed lower triangle
      S_last = sc.gather(next(c), index(kernel.coupling_index)) if kernel.has_B else None
      T_last = next(c) if kernel.has_B and kernel.has_E else None
      if kernel.has_E:
        corner = next(c)
      panels.append(next(y))

    # L_N = chol(D_N - sum F_i * F_i^T)
    L_corner = None
    if corner is not None:
      L_corner, status = sc.linalg.cholesky(corner)
      ok = ok & sc.equal(status, 0)
    none = (None,) * len(panels)
    self.kkt_fac = BlockKKT(tuple(panels), none, none, L_corner)
    return ok

  def _solve(self, rhs_x: sc.Expr, rhs_y: sc.Expr, rhs_z: sc.Expr) -> tuple[sc.Expr, sc.Expr, sc.Expr]:
    """PIQP's ``solve``: the condensed right-hand side by blocks, its solve with `solve_llt_in_place`, then ``lhs_y`` and ``lhs_z`` from ``lhs_x``.

    Returns ``(lhs_x, lhs_y, lhs_z)``.
    """
    delta_inv = 1.0 / self.m_delta

    # rhs_z_bar
    self.work_z = self.m_z_reg_inv * rhs_z

    block_rhs = BlockVec.of_vector(self.layout, rhs_x)
    block_rhs_y = self.row_blocks_of(self.AT, rhs_y)
    block_rhs_z_bar = self.row_blocks_of(self.GT, self.work_z)

    # block_rhs += GT * block_rhs_z_bar
    block_rhs = self.add_transpose_times(1.0, self.GT, block_rhs_z_bar, block_rhs)
    # block_rhs += delta_inv * AT * block_rhs_y
    block_rhs = self.add_transpose_times(delta_inv, self.AT, block_rhs_y, block_rhs)

    # from segments to kernel ranges for the triangular solves, and back
    lhs_x = self.solve_llt_in_place(BlockVec.of_vector(self.factor_layout, block_rhs.load(self.layout))).load(self.factor_layout)
    block_lhs_x = BlockVec.of_vector(self.layout, lhs_x)

    # block_lhs_y = delta_inv * A * block_lhs_x
    block_lhs_y = self.times(delta_inv, self.AT, block_lhs_x)
    # block_lhs_z = G * block_lhs_x
    block_lhs_z = self.times(1.0, self.GT, block_lhs_x)

    lhs_y = self.rows_of(self.AT, block_lhs_y, self._p) - delta_inv * rhs_y
    lhs_z = (self.rows_of(self.GT, block_lhs_z, self._m) - rhs_z) * self.m_z_reg_inv
    return lhs_x, lhs_y, lhs_z

  def eval_P_x(self, data: Problem, alpha: float, x: sc.Expr) -> sc.Expr:
    """PIQP's ``eval_P_x``: ``alpha * P x``, by blocks, from the lower triangle of ``P`` with `symmetric_times`, ``P x`` as the named Function ``eval_P_x``."""

    def body(kkt: MultistageKKT, v: dict[str, sc.Expr]) -> dict[str, sc.Expr]:
      # block_z = P * block_x, P is symmetric and only the lower triangular part of P is accessed
      return {"z": kkt.symmetric_times(1.0, kkt.P, BlockVec.of_vector(kkt.layout, v["x"])).load(kkt.layout)}

    return alpha * self._outlined("eval_P_x", tuple(self.P.fields("P")), body, x=x)["z"]

  def eval_A_xn_and_AT_xt(self, data: Problem, alpha_n: float, alpha_t: float, xn: sc.Expr, xt: sc.Expr) -> tuple[sc.Expr, sc.Expr]:
    """PIQP's ``eval_A_xn_and_AT_xt``: ``(alpha_n * A xn, alpha_t * AT xt)``, by blocks, the products as the named Function ``eval_A_xn_and_AT_xt``.

    PIQP fuses the two products in ``block_t_gemv_nt`` when it runs on one thread; here they are
    `times` and `add_transpose_times`, as its OpenMP branch runs them.
    """
    if data.p == 0:
      return zeros(0), zeros(data.n)
    return self._outlined_xn_and_transpose_xt("AT", "_p", alpha_n, alpha_t, xn, xt)

  def eval_G_xn_and_GT_xt(self, data: Problem, alpha_n: float, alpha_t: float, xn: sc.Expr, xt: sc.Expr) -> tuple[sc.Expr, sc.Expr]:
    """PIQP's ``eval_G_xn_and_GT_xt``: ``(alpha_n * G xn, alpha_t * GT xt)``, by blocks, as `eval_A_xn_and_AT_xt`, the products as the named Function ``eval_G_xn_and_GT_xt``."""
    if data.m == 0:
      return zeros(0), zeros(data.n)
    return self._outlined_xn_and_transpose_xt("GT", "_m", alpha_n, alpha_t, xn, xt)

  def _outlined_xn_and_transpose_xt(
    self, matrix: str, rows: str, alpha_n: float, alpha_t: float, xn: sc.Expr, xt: sc.Expr
  ) -> tuple[sc.Expr, sc.Expr]:
    """``(alpha_n * M xn, alpha_t * M^T xt)`` for ``M`` stored transposed in the field ``matrix``, the products as the named Function ``eval_{A|G}_xn_and_{matrix}_xt``."""

    def body(kkt: MultistageKKT, v: dict[str, sc.Expr]) -> dict[str, sc.Expr]:
      zn, zt = kkt.eval_xn_and_transpose_xt(getattr(kkt, matrix), getattr(kkt, rows), v["xn"], v["xt"])
      return {"zn": zn, "zt": zt}

    out = self._outlined(f"eval_{matrix[0]}_xn_and_{matrix}_xt", tuple(getattr(self, matrix).fields(matrix)), body, xn=xn, xt=xt)
    return alpha_n * out["zn"], alpha_t * out["zt"]

  def eval_xn_and_transpose_xt(self, sAT: BlockMat, rows: int, xn: sc.Expr, xt: sc.Expr) -> tuple[sc.Expr, sc.Expr]:
    """The body PIQP's ``eval_A_xn_and_AT_xt`` and ``eval_G_xn_and_GT_xt`` share: ``(M xn, M^T xt)`` for ``sAT``, the `BlockMat` of ``M``."""
    block_xn = BlockVec.of_vector(self.layout, xn)
    block_xt = self.row_blocks_of(sAT, xt)

    # block_zt = MT * block_xt, block_zt starting at zero (beta = 0)
    block_zt = self.add_transpose_times(1.0, sAT, block_xt, BlockVec.of_variables(self.layout))
    # block_zn = M * block_xn
    block_zn = self.times(1.0, sAT, block_xn)

    return self.rows_of(sAT, block_zn, rows), block_zt.load(self.layout)

  def symmetric_times(self, alpha: float | sc.Expr, sA: BlockKKT, x: BlockVec) -> BlockVec:
    """PIQP's ``block_symv_l``: ``alpha * A x`` for the symmetric ``A`` of which ``sA`` holds the lower triangle.

    - ``z_i = alpha * D_i x_i``, ``blasfeo_dsymv_l``: ``D_i``'s lower triangle and its strictly
      lower part transposed, zero where ``D_i`` does not exist
    - ``z_{i+1} += alpha * B_i x_i`` and ``z_i += alpha * B_i^T x_{i+1}``, ``blasfeo_dgemv_nt``
    - ``z_N += alpha * E_i x_i`` and ``z_i += alpha * E_i^T x_N``, ``blasfeo_dgemv_nt``

    Every product runs at once over the stages of a segment; those of ``B`` land one stage later or
    read one stage ahead, at the top of the block.
    """

    def transposed(X: sc.Expr | None) -> sc.Expr | None:
      return None if X is None else sc.swapaxes(X, 1, 2)

    def column_transposed(X: sc.Expr | None, v: sc.Expr | None) -> sc.Expr | None:
      """``X_i^T v_i`` for every stage of a segment, as ``(len(stages), cols, 1)``."""
      if X is None or v is None or X.type.pattern is None:
        return column(transposed(X), v)
      return transposed_times(X, v).reshape((X.shape[0], X.shape[2], 1))

    def arrow_transposed(E: sc.Expr, x_N: sc.Expr, stages: range, d: int) -> sc.Expr:
      """``E_i^T x_N`` for every stage of a segment, as ``(len(stages), d, 1)``."""
      if E.type.pattern is not None:
        return transposed_times(E, x_N).reshape((len(stages), d, 1))
      return (sc.swapaxes(E, 1, 2) @ x_N).reshape((len(stages), d, 1))

    x_N = x.corner
    to_next = [column(B, xr) for B, xr in zip(sA.B, x.x, strict=True)]
    out = []
    z_N = None if x_N is None else zeros(x_N.shape[0])
    for r, stages in enumerate(self.layout.segments):
      d, o = self.layout.sizes(stages)
      D, B, E, xr = sA.D[r], sA.B[r], sA.E[r], x.x[r]
      assert xr is not None
      terms = add_blocks(
        # z_i = D_i * x_i, only the lower triangular part of D_i accessed
        column(lower(D), xr),
        column_transposed(strictly_lower(D), xr),
        # z_{i+1} += B_i * x_i, from the stage before
        from_previous_stage(to_next, r, stages, (d, 1)),
        # z_i += B_i^T * x_{i+1}
        None if B is None else column_transposed(B, from_next_stage(x.x, r, stages, o)),
        # z_i += E_i^T * x_N
        None if E is None or x_N is None else arrow_transposed(E, x_N, stages, d),
      )
      out.append(stacked_zeros(stages, d) if terms is None else alpha * terms.reshape((len(stages), d)))
      # z_N += E_i * x_i
      arrow = column(E, xr)
      if arrow is not None:
        assert z_N is not None
        z_N = z_N + arrow.sum(axis=0).reshape((z_N.shape[0],))

    if z_N is not None:
      assert x_N is not None
      D_N = sA.D_corner
      if D_N is not None and D_N.type.pattern is not None:
        z_N = z_N + sc.to_dense(lower(D_N) @ x_N) + sc.to_dense(x_N @ strictly_lower(D_N))
      elif D_N is not None:
        z_N = z_N + lower(D_N) @ x_N + strictly_lower(D_N).T @ x_N
      z_N = alpha * z_N
    return BlockVec(tuple(out), z_N)

  def rows_of(self, sAT: BlockMat, v: BlockVec, rows: int) -> sc.Expr:
    """PIQP's ``BlockVec::load`` with ``perm_inv``: the vector of the ``rows`` rows of ``A`` from its row blocks ``v``, the inverse of `row_blocks_of`.

    Each segment's blocks are padded into place in block order, and row ``i`` reads entry ``perm[i]``.
    A row in no block, an empty row of ``A``, reads zero.
    """
    if rows == 0:
      return zeros(0)
    offsets = np.concatenate(([0], np.cumsum(sAT.block_row_sizes)))
    parts = []
    for stages, x in zip(self.layout.segments, v.x, strict=True):
      if x is not None:
        start, size = int(offsets[stages[0]]), x.shape[0] * x.shape[1]
        parts.append(sc.pad(x.reshape((size,)), ((start, rows - start - size),)))
    in_block_order = add_blocks(*parts)
    return zeros(rows) if in_block_order is None else sc.gather(in_block_order, index(sAT.perm))

  def add_transpose_times(self, alpha: float | sc.Expr, sA: BlockMat, x: BlockVec, y: BlockVec) -> BlockVec:
    """PIQP's ``block_t_gemv_n`` with ``beta = 1``: ``y + alpha * A^T x``, for ``x`` cut into ``A``'s row blocks and ``y`` into ``block_info``.

    Row block ``i`` reaches stage ``i``'s variables through ``D_i``, the first ``o`` of stage
    ``i+1`` through ``B_i`` and the arrow through ``E_i``, each ``blasfeo_dgemv_n`` on the stored
    transposed block. Every product runs at once over the stages of a segment; those of ``B`` land one
    stage later, at the top of the next stage's block.
    """

    to_next = [column(B, xr) for B, xr in zip(sA.B, x.x, strict=True)]
    out = []
    corner = y.corner
    for r, stages in enumerate(self.layout.segments):
      d = self.layout.sizes(stages)[0]
      yr = y.x[r]
      assert yr is not None
      product = add_blocks(column(sA.D[r], x.x[r]), from_previous_stage(to_next, r, stages, (d, 1)))
      out.append(yr if product is None else yr + alpha * product.reshape((len(stages), d)))
      arrow = column(sA.E[r], x.x[r])
      if arrow is not None:
        assert corner is not None
        corner = corner + alpha * arrow.sum(axis=0).reshape((self.layout.arrow_width,))
    return BlockVec(tuple(out), corner)

  def times(self, alpha: float | sc.Expr, sA: BlockMat, x: BlockVec) -> BlockVec:
    """PIQP's ``block_t_gemv_t`` with ``beta = 0``: ``alpha * A x``, for ``x`` cut into ``block_info``, cut into ``A``'s row blocks.

    Row block ``i`` is ``D_i^T x_i + B_i^T x_{i+1}[:o] + E_i^T x_N``, each ``blasfeo_dgemv_t`` on the
    stored transposed block, at once over the stages of a segment.
    """
    out: list[sc.Expr | None] = []
    for r, stages in enumerate(self.layout.segments):
      rows = sA.block_row_sizes[stages[0]]
      if rows == 0:
        out.append(None)
        continue
      o = self.layout.sizes(stages)[1]
      D, B, E = sA.D[r], sA.B[r], sA.E[r]

      def stage_transposed_times(X: sc.Expr | None, v: sc.Expr | None, stages: range = stages, rows: int = rows) -> sc.Expr | None:
        """``X_i^T v_i`` for every stage of a segment, as ``(len(stages), rows)``."""
        if X is None or v is None:
          return None
        if X.type.pattern is not None:
          return transposed_times(X, v)
        return (sc.swapaxes(X, 1, 2) @ v.reshape((len(stages), v.shape[1], 1))).reshape((len(stages), rows))

      arrow = None
      if E is not None and x.corner is not None:
        arrow = sc.swapaxes(E, 1, 2) @ x.corner if E.type.pattern is None else transposed_times(E, x.corner)
      terms = add_blocks(
        stage_transposed_times(D, x.x[r]),
        stage_transposed_times(B, None if B is None else from_next_stage(x.x, r, stages, o)),
        arrow,
      )
      out.append(stacked_zeros(stages, rows) if terms is None else alpha * terms)
    return BlockVec(tuple(out), None)

  def solve_llt_in_place(self, b: BlockVec) -> BlockVec:
    """PIQP's ``solve_llt_in_place``: ``x`` with ``L L^T x = b``, ``L`` the factor `factor_kkt` leaves in ``kkt_fac``.

    ``b`` and ``x`` are cut by kernel range. The forward substitution, stage by
    stage, is ``y_i = L_i^{-1} (b_i - C_{i-1} y_{i-1})`` (``blasfeo_dgemv_n``,
    ``blasfeo_dtrsv_lnn``), then ``y_N = L_N^{-1} (b_N - sum_i F_i y_i)``. The backward one is
    ``x_N = L_N^{-T} y_N`` and, from the last stage to the first,
    ``x_i = L_i^{-T} (y_i - C_i^T x_{i+1} - F_i^T x_N)`` (``blasfeo_dgemv_t``, ``blasfeo_dtrsv_ltn``).

    As in `factor_kkt`, each kernel range is one ``sc.scan`` calling its kernel's ``forward``, then
    ``backward``, step once per stage, on the range's panels. The arrow products ``F_i y_i`` and
    ``F_i^T x_N`` depend on no other stage, so they run outside the loops, at once over a range, on
    the ``F_i`` read out of the panels.
    """
    loops = self.stage_kernels.loops
    fac = self.kkt_fac
    panels = fac.D
    F_of = [_arrow(panel, kernel, len(stages)) if kernel.has_E and panel is not None else None for panel, (stages, kernel) in zip(panels, loops, strict=True)]

    # ----- FORWARD SUBSTITUTION -----
    ys: list[sc.Expr] = []
    # C y of the last stage of the previous kernel range, None when that stage has no B
    u_last: sc.Expr | None = None
    for f, (stages, kernel) in enumerate(loops):
      panel, b_f = panels[f], b.x[f]
      assert panel is not None and b_f is not None
      u = zeros(kernel.m) if u_last is None else sc.pad(u_last, ((0, kernel.m - u_last.shape[0]),))
      (u,), (y,) = sc.scan(kernel.forward, (u,), ((panel, b_f),), length=len(stages))
      ys.append(y)
      u_last = u[: kernel.o] if kernel.has_B else None

    y_N = b.corner
    if y_N is not None:
      for F, y in zip(F_of, ys, strict=True):
        if F is not None:
          # y_N -= F_i * y_i
          y_N = y_N - (F @ y.reshape((y.shape[0], y.shape[1], 1))).sum(axis=0).reshape((y_N.shape[0],))
      # y_N = L_N^{-1} * y_N
      assert fac.D_corner is not None
      y_N = sc.linalg.solve_triangular(fac.D_corner, y_N, lower=True)

    # ----- BACK SUBSTITUTION -----
    x_N = None
    if y_N is not None:
      assert fac.D_corner is not None
      # x_N = L_N^{-T} * y_N
      x_N = sc.linalg.solve_triangular(fac.D_corner, y_N, lower=True, trans=True)

    xs: list[sc.Expr] = [zeros(0)] * len(loops)
    for f in reversed(range(len(loops))):
      stages, kernel = loops[f]
      panel, F = panels[f], F_of[f]
      assert panel is not None
      z = ys[f]
      if F is not None and x_N is not None:
        # x_i = y_i - F_i^T * x_N
        z = z - sc.swapaxes(F, 1, 2) @ x_N
      # x_{i+1} of the next kernel range's first stage, for this range's last stage
      w = zeros(kernel.m)
      if kernel.has_B:
        w = sc.pad(xs[f + 1][0, : kernel.o], ((0, kernel.m - kernel.o),))
      _, (x,) = sc.scan(kernel.backward, (w,), ((panel, z),), length=len(stages), reverse=True)
      xs[f] = x

    return BlockVec(tuple(xs), x_N)


class SparseDataMultistageKKT(MultistageKKT):
  """`MultistageKKT` whose blocks of ``P``, ``AT``, ``GT``, ``AtA`` and ``GtG`` keep the pattern they have when the solver is generated.

  Each such block is stored by segment as a sparse tensor, its entries the same at every stage of
  the segment: the layout cuts the segments wherever the entries change. The products with these
  blocks then read only the stored entries. The factor ``kkt_fac`` and the factorization stay
  PIQP's dense blocks.
  """

  sparse_data = True


def _arrow(panel: sc.Expr, kernel: StageKernel, stages: int) -> sc.Expr:
  """The ``F_i`` of the ``stages`` panels of one kernel range, ``(stages, a, d)``."""
  offsets = np.arange(stages).reshape((stages, 1, 1)) * kernel.panel_size
  return sc.gather(panel.reshape((stages * kernel.panel_size,)), index(offsets + kernel.arrow_index))


def _on_first(X: sc.Expr, stages: int) -> sc.Expr:
  """``X`` as the first of ``stages`` stacked blocks, the others zero."""
  return sc.pad(X.reshape((1, *X.shape)), ((0, stages - 1), (0, 0), (0, 0)))
