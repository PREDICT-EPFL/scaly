"""PIQP 0.7.0's ``sparse::MultistageKKT`` (``sparse/multistage_kkt.hpp`` and ``.tpp``): the condensed KKT matrix factored by stages, in the given order of the variables."""

from __future__ import annotations

import re
from dataclasses import replace

import numpy as np

import scaly as sc

from ..data import Problem
from ..kkt import KKT, KKTUpdateOptions
from ..sparse.utils import rows_cols
from ..utils import const_bool, index, zeros
from .block_structure import BlockInfo, BlockKKT, BlockLayout, BlockMat, BlockPattern, BlockVec, Placement
from .multistage_kkt import extract_arrow_structure
from .utils import add_blocks, block_of, from_next_stage, from_previous_stage, lower, product, scatter_blocks, stacked_zeros, strictly_lower


# A block of P, AT, GT, AtA or kkt_fac as one field: {container}_{kind}{run}, or {container}_corner
_BLOCK_FIELD = re.compile(r"(P|AT|GT|AtA|kkt_fac)_(?:([DBE])(\d+)|corner)")


class MultistageKKT(KKT):
  """PIQP's ``sparse::MultistageKKT<T, I>``.

  Like ``KKT_ALL_ELIMINATED``, both the equality and the inequality rows are eliminated, so the
  matrix it factorizes is ``n x n``: ``P + diag(x_reg) + 1/delta * AT A + GT W^-1 G``. It keeps the
  given order of the variables and factors that matrix by the stage blocks its constructor finds.

  PIQP allocates each block when an entry first lands in it. Here the blocks of a run are stacked,
  so each of PIQP's functions that fills blocks is split in two: a ``*_pattern`` half, run when the
  solver is generated, finds which blocks exist and where each entry goes, and the other half
  writes the values.
  """

  m_delta: sc.Expr
  m_z_reg_inv: sc.Expr
  work_x: sc.Expr
  work_z: sc.Expr

  # PIQP's block_info: the blocks of the condensed KKT matrix, the corner of the arrow last
  block_info: tuple[BlockInfo, ...]
  # the runs of stages every block container shares, and where each stored entry of P_utri, AT and
  # GT goes in its blocks, which update_data reads again
  layout: BlockLayout
  P_placements: tuple[Placement, ...]
  AT_placements: tuple[Placement, ...]
  GT_placements: tuple[Placement, ...]

  P: BlockKKT
  P_diag: BlockVec
  AT: BlockMat
  GT: BlockMat
  G_scaling: BlockVec
  GT_scaled: BlockMat
  AtA: BlockKKT
  GtG: BlockKKT
  # PIQP's kkt_fac: the blocks of P + 1/delta * AT A + GT W^-1 G + diag(x_reg), which the
  # factorization overwrites with its Cholesky factor
  kkt_fac: BlockKKT

  # the workspace of the solves, cut into blocks: x by block_info, y and z by the row blocks of A and G
  work_x_block_1: BlockVec
  work_x_block_2: BlockVec
  work_y_block_1: BlockVec
  work_y_block_2: BlockVec
  work_z_block_1: BlockVec
  work_z_block_2: BlockVec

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
    self.work_x = zeros(data.n)
    self.work_z = zeros(data.m)

    # prepare kkt factorization
    self.block_info = extract_arrow_structure(data)

    # Which blocks exist is found first, from the patterns, and the runs are cut from it.
    assert data.P_utri is not None and data.AT is not None and data.GT is not None
    P_pattern, self.P_placements = self.utri_pattern(data.P_utri)
    AT_pattern, self.AT_placements, AT_perm, AT_perm_inv, AT_block_row_sizes = self.transpose_pattern(data.AT)
    GT_pattern, self.GT_placements, GT_perm, GT_perm_inv, GT_block_row_sizes = self.transpose_pattern(data.GT)
    # block_syrk_ln_alloc(AT, AT, AtA) and block_syrk_ln_alloc(GT, GT_scaled, GtG): GT_scaled has GT's blocks
    AtA_pattern = self.transpose_product_pattern(AT_pattern, AT_pattern)
    GtG_pattern = self.transpose_product_pattern(GT_pattern, GT_pattern)
    # init_kkt_fac()
    kkt_fac_pattern = self.construct_kkt_factor(P_pattern, AtA_pattern, GtG_pattern)
    self.layout = BlockLayout.of(
      self.block_info,
      [P_pattern, AT_pattern, GT_pattern, AtA_pattern, GtG_pattern, kkt_fac_pattern],
      [AT_block_row_sizes, GT_block_row_sizes],
    )

    self.P = self.utri_to_kkt(data.P_utri, self.P_placements)

    # P_diag <= diag(P)
    self.P_diag = self.diagonal_of(self.P)

    self.AT = self.transpose_to_block_mat(data.AT, self.AT_placements, AT_perm, AT_perm_inv, AT_block_row_sizes)
    self.GT = self.transpose_to_block_mat(data.GT, self.GT_placements, GT_perm, GT_perm_inv, GT_block_row_sizes)
    self.G_scaling = BlockVec.of_rows(self.layout, self.GT.block_row_sizes)
    self.GT_scaled = self.GT

    # block_syrk_ln_calc(AT, AT, AtA): AtA is fixed until A changes
    self.AtA = self.transpose_product(self.AT, self.AT)
    # GtG depends on z_reg, so update_scalings_and_factor computes it, here only its blocks
    self.GtG = BlockKKT.zeros(self.layout, GtG_pattern)

    self.kkt_fac = BlockKKT.zeros(self.layout, kkt_fac_pattern)

    self.work_x_block_1 = BlockVec.of_variables(self.layout)
    self.work_x_block_2 = BlockVec.of_variables(self.layout)
    self.work_y_block_1 = BlockVec.of_rows(self.layout, self.AT.block_row_sizes)
    self.work_y_block_2 = BlockVec.of_rows(self.layout, self.AT.block_row_sizes)
    self.work_z_block_1 = BlockVec.of_rows(self.layout, self.GT.block_row_sizes)
    self.work_z_block_2 = BlockVec.of_rows(self.layout, self.GT.block_row_sizes)

    # what update_scalings_and_factor writes and the solves read after it: the factor, whose blocks
    # are those of the matrix it overwrites
    kkt_fac_fields = tuple(self.kkt_fac.fields("kkt_fac"))
    self.factor_fields = ("m_delta", "m_z_reg_inv", *kkt_fac_fields)
    # what solve reads, and P, which eval_P_x reads in the iterative refinement
    self.solve_fields = ("m_delta", "m_z_reg_inv", *kkt_fac_fields, *self.P.fields("P"), *self.AT.fields("AT"), *self.GT.fields("GT"))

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
    ``BLASFEO_DMATEL`` becomes, for each run, one scatter of the values into the stacked blocks.
    """
    N = len(self.block_info)
    arrow_width = self.layout.arrow_width
    values = A_utri.values()

    D, B, E = [], [], []
    for stages in self.layout.runs:
      d, o = self.layout.sizes(stages)
      D.append(scatter_blocks(values, placements, "D", stages, (d, d)))
      B.append(scatter_blocks(values, placements, "B", stages, (o, d)))
      E.append(scatter_blocks(values, placements, "E", stages, (arrow_width, d)))
    D_corner = scatter_blocks(values, placements, "D", range(N - 1, N), (arrow_width, arrow_width))
    return BlockKKT(tuple(D), tuple(B), tuple(E), None if D_corner is None else D_corner.reshape((arrow_width, arrow_width)))

  def diagonal_of(self, A_kkt: BlockKKT) -> BlockVec:
    """PIQP's ``blasfeo_ddiaex`` over the diagonal blocks of ``A_kkt``: its diagonal, cut by ``block_info``, zero where it has no diagonal block."""
    x = []
    for stages, D in zip(self.layout.runs, A_kkt.D, strict=True):
      d = self.layout.sizes(stages)[0]
      if D is None:
        x.append(sc.const(np.zeros((len(stages), d))))
      else:
        # entry (r, r) of a row-major d x d block is at r * (d + 1)
        x.append(sc.gather(D.reshape((len(stages), d * d)), index(np.arange(d) * (d + 1)), axis=1))
    a = self.layout.arrow_width
    corner = None if a == 0 else sc.const(np.zeros(a)) if A_kkt.D_corner is None else sc.diag(A_kkt.D_corner)
    return BlockVec(tuple(x), corner)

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
    run, one scatter of the values into the stacked blocks.
    """
    arrow_width = self.layout.arrow_width
    values = sAT.values()

    D, B, E = [], [], []
    for stages in self.layout.runs:
      d, o = self.layout.sizes(stages)
      r = block_row_sizes[stages[0]]
      D.append(scatter_blocks(values, placements, "D", stages, (d, r)))
      B.append(scatter_blocks(values, placements, "B", stages, (o, r)))
      E.append(scatter_blocks(values, placements, "E", stages, (arrow_width, r)))
    return BlockMat(perm, perm_inv, block_row_sizes, tuple(D), tuple(B), tuple(E))

  @staticmethod
  def transpose_product_pattern(A: BlockPattern, B: BlockPattern) -> BlockPattern:
    """PIQP's ``block_syrk_ln_alloc``: which blocks of the lower triangle of ``Aᵀ B`` exist, from the patterns of the `BlockMat`s of ``A`` and ``B``.

    Row block ``i`` of ``A`` and ``B`` reaches stage ``i``'s variables (``D``), the first ones of
    stage ``i+1`` (``B``) and the arrow (``E``). A block of ``Aᵀ B`` exists when one of the products
    that land in it has both of its factors.
    """
    N = len(A.D) + 1
    # ----- DIAGONAL -----
    # D_i: stage i's rows, and the rows of stage i-1 that reach stage i; the corner: every arrow row
    D = [(A.D[i] and B.D[i]) or (i > 0 and A.B[i - 1] and B.B[i - 1]) for i in range(N - 1)]
    D.append(any(A.E[i] and B.E[i] for i in range(N - 1)))
    # ----- OFF-DIAGONAL -----
    # B_i: stage i+1 against stage i, through stage i's rows
    B_ = [A.B[i] and B.D[i] for i in range(N - 2)]
    # ----- ARROW -----
    # E_i: the arrow against stage i, through stage i's rows and those of stage i-1
    E = [(A.E[i] and B.D[i]) or (i > 0 and A.E[i - 1] and B.B[i - 1]) for i in range(N - 1)]
    return BlockPattern(tuple(D), tuple(B_), tuple(E))

  def transpose_product(self, sA: BlockMat, sB: BlockMat) -> BlockKKT:
    """PIQP's ``block_syrk_ln_calc``: the lower triangle of ``Aᵀ B`` as a `BlockKKT`, from the `BlockMat`s of ``A`` and ``B``.

    The blocks are those `transpose_product_pattern` finds, which the layout keeps along each run.
    Every block is a sum of products of the two matrices' blocks, independent of the other blocks,
    so each product runs at once over the stages of a run: ``X @ swapaxes(Y, 1, 2)`` is PIQP's
    ``X_i * Y_i^T`` for every stage ``i`` of the run. The rows of stage ``i`` also reach the first
    ``o`` variables of stage ``i+1``, so two products land one stage later: in the top-left of the
    next stage's ``D`` and in the first columns of its ``E``.
    """
    a = self.layout.arrow_width
    # the products that land in the next stage's D and E: stage i's rows that reach stage i+1
    to_next_D = [product(AB, BB) for AB, BB in zip(sA.B, sB.B, strict=True)]
    to_next_E = [product(AE, BB) for AE, BB in zip(sA.E, sB.B, strict=True)]

    D, B, E = [], [], []
    corner = None
    for r, stages in enumerate(self.layout.runs):
      d, _ = self.layout.sizes(stages)
      # D_{i,i} = lower triangular of A_{i,i} * B_{i,i}^T + A_{i-1,i} * B_{i-1,i}^T
      D.append(lower(add_blocks(product(sA.D[r], sB.D[r]), from_previous_stage(to_next_D, r, stages, (d, d)))))
      # D_{i+1,i} = A_{i,i+1} * B_{i,i}^T
      B.append(product(sA.B[r], sB.D[r]))
      # D_{N,i} = A_{i,N} * B_{i,i}^T + A_{i-1,N} * B_{i-1,i}^T
      E.append(add_blocks(product(sA.E[r], sB.D[r]), from_previous_stage(to_next_E, r, stages, (a, d))))
      # D_{N,N} += lower triangular of A_{i,N} * B_{i,N}^T, summed over the stages
      arrow = product(sA.E[r], sB.E[r])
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

  def assemble_kkt_factor(self, x_reg: sc.Expr) -> None:
    """PIQP's ``construct_kkt_fac<false>``: ``kkt_fac`` filled with the lower triangle of ``P + 1/delta * AT A + GT W^-1 G + diag(x_reg)``.

    Each block is the sum of the blocks of ``P``, ``AtA`` and ``GtG`` that exist, ``diag(x_reg)``
    added on the diagonal. An arrow block that only the factorization fills starts at zero.
    """
    x_reg_block = BlockVec.of_vector(self.layout, x_reg)
    delta_inv = 1.0 / self.m_delta

    def scaled(X: sc.Expr | None) -> sc.Expr | None:
      return None if X is None else delta_inv * X

    D, B, E = [], [], []
    for r, stages in enumerate(self.layout.runs):
      d = self.layout.sizes(stages)[0]

      # ----- DIAGONAL -----
      # D_i = P.D_i + delta^{-1} * AtA.D_i + GtG.D_i, diag(D_i) += x_reg
      terms = add_blocks(self.P.D[r], scaled(self.AtA.D[r]), self.GtG.D[r])
      x_reg_r = x_reg_block.x[r]
      assert x_reg_r is not None
      diagonal = x_reg_r.reshape((len(stages), d, 1)) * sc.const(np.eye(d))
      D.append(diagonal if terms is None else terms + diagonal)

      # ----- OFF-DIAGONAL -----
      # B_i = P.B_i + delta^{-1} * AtA.B_i + GtG.B_i
      B.append(add_blocks(self.P.B[r], scaled(self.AtA.B[r]), self.GtG.B[r]))

      # ----- ARROW -----
      # E_i = P.E_i + delta^{-1} * AtA.E_i + GtG.E_i, zero where only the factorization fills it
      arrow = add_blocks(self.P.E[r], scaled(self.AtA.E[r]), self.GtG.E[r])
      # the fill starts at zero, not at the F_i the last factorization left in kkt_fac
      E.append((stacked_zeros(stages, self.layout.arrow_width, d) if self.kkt_fac.E[r] is not None else None) if arrow is None else arrow)

    D_corner = None
    if x_reg_block.corner is not None:
      terms = add_blocks(self.P.D_corner, scaled(self.AtA.D_corner), self.GtG.D_corner)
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

      # P_diag <= diag(P)
      self.P_diag = self.diagonal_of(self.P)

    if options & KKTUpdateOptions.KKT_UPDATE_A:
      assert data.AT is not None
      self.AT = self.transpose_to_block_mat(data.AT, self.AT_placements, self.AT.perm, self.AT.perm_inv, self.AT.block_row_sizes)
      self.AtA = self.transpose_product(self.AT, self.AT)

    if options & KKTUpdateOptions.KKT_UPDATE_G:
      assert data.GT is not None
      self.GT = self.transpose_to_block_mat(data.GT, self.GT_placements, self.GT.perm, self.GT.perm_inv, self.GT.block_row_sizes)

  def update_scalings_and_factor(self, data: Problem, delta: sc.Expr, x_reg: sc.Expr, z_reg: sc.Expr) -> sc.Expr:
    """PIQP's ``update_scalings_and_factor``: ``GtG`` for the new ``z_reg``, ``kkt_fac`` for ``delta`` and ``x_reg``, then its factorization.

    Returns whether every pivot is usable, as `factor_kkt` does.
    """
    self.m_delta = delta
    self.m_z_reg_inv = 1.0 / z_reg

    # populate G scaling vector: entry k of the row blocks, in block order, is sqrt(z_reg_inv) of row perm_inv[k]
    self.G_scaling = self.row_blocks_of(self.GT, self.m_z_reg_inv.sqrt())

    self.GT_scaled = self.scale_columns(self.GT, self.G_scaling)
    self.GtG = self.transpose_product(self.GT_scaled, self.GT_scaled)
    self.assemble_kkt_factor(x_reg)

    return self.factor_kkt()

  def row_blocks_of(self, sAT: BlockMat, z: sc.Expr) -> BlockVec:
    """The vector ``z`` of the rows of ``A``, cut into ``sAT``'s row blocks: PIQP's loop that fills ``G_scaling``.

    The row blocks follow one another in block order, so the rows of a run are one slice of
    ``perm_inv``, reshaped to ``(len(stages), r)``.
    """
    offsets = np.concatenate(([0], np.cumsum(sAT.block_row_sizes)))
    x = []
    for stages in self.layout.runs:
      r = sAT.block_row_sizes[stages[0]]
      rows = sAT.perm_inv[offsets[stages[0]] : offsets[stages[-1] + 1]]
      x.append(sc.gather(z, index(rows)).reshape((len(stages), r)) if r > 0 else None)
    return BlockVec(tuple(x), None)

  def scale_columns(self, sA: BlockMat, v: BlockVec) -> BlockMat:
    """PIQP's ``block_gemm_nd``: every block of ``sA`` times ``diag(v)`` of its row block, ``blasfeo_dgemm_nd``.

    The blocks are stored transposed, so a row of ``A`` is a column of each block, and the scaling
    multiplies each block's columns: ``X * v.reshape((len(stages), 1, r))`` for every stage of a run.
    """

    def scaled(blocks: tuple[sc.Expr | None, ...]) -> tuple[sc.Expr | None, ...]:
      out = []
      for stages, X, x in zip(self.layout.runs, blocks, v.x, strict=True):
        out.append(None if X is None or x is None else X * x.reshape((len(stages), 1, x.shape[1])))
      return tuple(out)

    return replace(sA, D=scaled(sA.D), B=scaled(sA.B), E=scaled(sA.E))

  def factor_kkt(self) -> sc.Expr:
    """PIQP's ``factor_kkt``: ``kkt_fac`` overwritten with its Cholesky factor, block by block.

    For stage ``i``, with ``C_{i-1}`` and ``F_{i-1}`` from the stage before:

    - ``L_i = chol(D_i - C_{i-1} C_{i-1}^T)``, ``blasfeo_dsyrk_ln`` then ``blasfeo_dpotrf_l``
    - ``C_i = B_i L_i^{-T}``, ``blasfeo_dtrsm_rltn``
    - ``F_i = (E_i - F_{i-1} C_{i-1}^T) L_i^{-T}``, ``blasfeo_dgemm_nt`` then ``blasfeo_dtrsm_rltn``
    - ``D_N -= F_i F_i^T``, ``blasfeo_dsyrk_ln``

    then ``L_N = chol(D_N)``. Each run is one ``sc.scan`` over its stages, whose step is
    `factor_step`. What a stage sends to the next, ``C_i C_i^T`` and ``F_i C_i^T``, is carried
    padded to ``m = max(d, o)`` columns, so the carry keeps one shape whether the next stage is in
    the same run or begins the next one. Only the blocks that exist are carried and computed.

    Returns whether every pivot is usable. PIQP's ``blasfeo_dpotrf_l`` fails on a pivot that is
    not positive; Scaly's test is stricter: a pivot no larger than machine epsilon times its
    diagonal entry fails too.
    """
    a = self.layout.arrow_width
    fac = self.kkt_fac

    ok = const_bool(True)
    corner = fac.D_corner
    # what the last stage of the previous run sends on, padded to that run's m; None when it sends nothing
    S_last: sc.Expr | None = None
    T_last: sc.Expr | None = None
    o_prev = 0
    L_runs, C_runs, F_runs = [], [], []
    for r, stages in enumerate(self.layout.runs):
      d, o = self.layout.sizes(stages)
      m = max(d, o)
      has_B, has_E = fac.B[r] is not None, fac.E[r] is not None
      # S enters every stage whose stage before has B, T every one that has E with E and B the stage before
      carry_S = S_last is not None or has_B
      carry_T = has_E and (T_last is not None or has_B)
      carry_corner = has_E

      init: list[sc.Expr] = [ok]
      if carry_S:
        S = sc.const(np.zeros((m, m))) if S_last is None else sc.pad(S_last[:o_prev, :o_prev], ((0, m - o_prev), (0, m - o_prev)))
        init.append(S)
      if carry_T:
        T = sc.const(np.zeros((a, m))) if T_last is None else sc.pad(T_last[:, :o_prev], ((0, 0), (0, m - o_prev)))
        init.append(T)
      if carry_corner:
        assert corner is not None
        init.append(corner)
      blocks = tuple(X for X in (fac.D[r], fac.B[r], fac.E[r]) if X is not None)

      step = self.factor_step(r, d, o, has_B, has_E, carry_S, carry_T, carry_corner)
      # one carry and one input, each a tuple of the blocks that exist
      (carry,), (ys,) = sc.scan(step, (tuple(init),), (blocks,), length=len(stages))

      c, y = iter(carry), iter(ys)
      ok = next(c)
      # a stage without B sends nothing on
      S_last = next(c) if carry_S else None
      S_last = S_last if has_B else None
      T_last = next(c) if carry_T else None
      T_last = T_last if has_B else None
      if carry_corner:
        corner = next(c)
      o_prev = o
      L_runs.append(next(y))
      C_runs.append(next(y) if has_B else None)
      F_runs.append(next(y) if has_E else None)

    # L_N = chol(D_N - sum F_i * F_i^T)
    L_corner = None
    if corner is not None:
      L_corner, status = sc.linalg.cholesky(corner)
      ok = ok & sc.equal(status, 0)
    self.kkt_fac = BlockKKT(tuple(L_runs), tuple(C_runs), tuple(F_runs), L_corner)
    return ok

  def factor_step(self, r: int, d: int, o: int, has_B: bool, has_E: bool, carry_S: bool, carry_T: bool, carry_corner: bool) -> sc.Function:
    """The step of `factor_kkt`'s loop over run ``r``: one stage's ``L_i``, ``C_i`` and ``F_i``.

    The carry is ``ok``, then where they are carried ``S = C_{i-1} C_{i-1}^T``,
    ``T = F_{i-1} C_{i-1}^T`` and the corner; the blocks are ``D_i``, then ``B_i`` and ``E_i``
    where they exist. It returns the carry for the next stage and ``L_i``, then ``C_i`` and ``F_i``.
    """
    a = self.layout.arrow_width
    m = max(d, o)

    @sc.function(name=f"factor_kkt_run_{r}")
    def step(carry: tuple[sc.Expr, ...], blocks: tuple[sc.Expr, ...]) -> tuple[tuple[sc.Expr, ...], tuple[sc.Expr, ...]]:
      c, x = iter(carry), iter(blocks)
      ok = next(c)
      S = next(c) if carry_S else None
      T = next(c) if carry_T else None
      corner = next(c) if carry_corner else None
      D = next(x)
      B = next(x) if has_B else None
      E = next(x) if has_E else None

      # L_i = chol(D_i - C_{i-1} * C_{i-1}^T)
      L, status = sc.linalg.cholesky(D if S is None else D - S[:d, :d])
      out_carry: list[sc.Expr] = [ok & sc.equal(status, 0)]
      out: list[sc.Expr] = [L]

      C = None
      if B is not None:
        # C_i = B_i * L_i^{-T}
        C = sc.linalg.solve_triangular(L, B.T, lower=True).T
        out.append(C)
      if carry_S:
        out_carry.append(sc.const(np.zeros((m, m))) if C is None else sc.pad(C @ C.T, ((0, m - o), (0, m - o))))

      F = None
      if E is not None:
        # F_i = (E_i - F_{i-1} * C_{i-1}^T) * L_i^{-T}
        F = sc.linalg.solve_triangular(L, (E if T is None else E - T[:, :d]).T, lower=True).T
        out.append(F)
      if carry_T:
        out_carry.append(sc.const(np.zeros((a, m))) if C is None or F is None else sc.pad(F @ C.T, ((0, 0), (0, m - o))))

      if corner is not None:
        assert F is not None
        # L_N -= F_i * F_i^T, of which the factorization reads the lower triangle
        out_carry.append(corner - F @ F.T)
      return tuple(out_carry), tuple(out)

    return step

  def solve(self, data: Problem, rhs_x: sc.Expr, rhs_y: sc.Expr, rhs_z: sc.Expr) -> tuple[sc.Expr, sc.Expr, sc.Expr]:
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

    block_lhs_x = self.solve_llt_in_place(block_rhs)

    # block_lhs_y = delta_inv * A * block_lhs_x
    block_lhs_y = self.times(delta_inv, self.AT, block_lhs_x)
    # block_lhs_z = G * block_lhs_x
    block_lhs_z = self.times(1.0, self.GT, block_lhs_x)

    lhs_x = block_lhs_x.load(self.layout)
    lhs_y = self.rows_of(self.AT, block_lhs_y, data.p) - delta_inv * rhs_y
    lhs_z = (self.rows_of(self.GT, block_lhs_z, data.m) - rhs_z) * self.m_z_reg_inv
    return lhs_x, lhs_y, lhs_z

  def eval_P_x(self, data: Problem, alpha: float, x: sc.Expr) -> sc.Expr:
    """PIQP's ``eval_P_x``: ``alpha * P x``, by blocks, from the lower triangle of ``P`` with `symmetric_times`."""
    block_x = BlockVec.of_vector(self.layout, x)
    # block_z = alpha * P * block_x, P is symmetric and only the lower triangular part of P is accessed
    block_z = self.symmetric_times(alpha, self.P, block_x)
    return block_z.load(self.layout)

  def eval_A_xn_and_AT_xt(self, data: Problem, alpha_n: float, alpha_t: float, xn: sc.Expr, xt: sc.Expr) -> tuple[sc.Expr, sc.Expr]:
    """PIQP's ``eval_A_xn_and_AT_xt``: ``(alpha_n * A xn, alpha_t * AT xt)``, by blocks.

    PIQP fuses the two products in ``block_t_gemv_nt`` when it runs on one thread; here they are
    `times` and `add_transpose_times`, as its OpenMP branch runs them.
    """
    if data.p == 0:
      return zeros(0), zeros(data.n)
    return self.eval_xn_and_transpose_xt(self.AT, data.p, alpha_n, alpha_t, xn, xt)

  def eval_G_xn_and_GT_xt(self, data: Problem, alpha_n: float, alpha_t: float, xn: sc.Expr, xt: sc.Expr) -> tuple[sc.Expr, sc.Expr]:
    """PIQP's ``eval_G_xn_and_GT_xt``: ``(alpha_n * G xn, alpha_t * GT xt)``, by blocks, as `eval_A_xn_and_AT_xt`."""
    if data.m == 0:
      return zeros(0), zeros(data.n)
    return self.eval_xn_and_transpose_xt(self.GT, data.m, alpha_n, alpha_t, xn, xt)

  def eval_xn_and_transpose_xt(self, sAT: BlockMat, rows: int, alpha_n: float, alpha_t: float, xn: sc.Expr, xt: sc.Expr) -> tuple[sc.Expr, sc.Expr]:
    """The body PIQP's ``eval_A_xn_and_AT_xt`` and ``eval_G_xn_and_GT_xt`` share: ``(alpha_n * M xn, alpha_t * M^T xt)`` for ``sAT``, the `BlockMat` of ``M``."""
    block_xn = BlockVec.of_vector(self.layout, xn)
    block_xt = self.row_blocks_of(sAT, xt)

    # block_zt = alpha_t * MT * block_xt, block_zt starting at zero (beta = 0)
    block_zt = self.add_transpose_times(alpha_t, sAT, block_xt, BlockVec.of_variables(self.layout))
    # block_zn = alpha_n * M * block_xn
    block_zn = self.times(alpha_n, sAT, block_xn)

    return self.rows_of(sAT, block_zn, rows), block_zt.load(self.layout)

  def symmetric_times(self, alpha: float | sc.Expr, sA: BlockKKT, x: BlockVec) -> BlockVec:
    """PIQP's ``block_symv_l``: ``alpha * A x`` for the symmetric ``A`` of which ``sA`` holds the lower triangle.

    - ``z_i = alpha * D_i x_i``, ``blasfeo_dsymv_l``: ``D_i``'s lower triangle and its strictly
      lower part transposed, zero where ``D_i`` does not exist
    - ``z_{i+1} += alpha * B_i x_i`` and ``z_i += alpha * B_i^T x_{i+1}``, ``blasfeo_dgemv_nt``
    - ``z_N += alpha * E_i x_i`` and ``z_i += alpha * E_i^T x_N``, ``blasfeo_dgemv_nt``

    Every product runs at once over the stages of a run; those of ``B`` land one stage later or
    read one stage ahead, at the top of the block.
    """

    def column(X: sc.Expr | None, v: sc.Expr | None) -> sc.Expr | None:
      """``X_i v_i`` for every stage of a run, as ``(len(stages), rows, 1)``."""
      return None if X is None or v is None else X @ v.reshape((v.shape[0], v.shape[1], 1))

    def transposed(X: sc.Expr | None) -> sc.Expr | None:
      return None if X is None else sc.swapaxes(X, 1, 2)

    x_N = x.corner
    to_next = [column(B, xr) for B, xr in zip(sA.B, x.x, strict=True)]
    out = []
    z_N = None if x_N is None else zeros(x_N.shape[0])
    for r, stages in enumerate(self.layout.runs):
      d, o = self.layout.sizes(stages)
      D, B, E, xr = sA.D[r], sA.B[r], sA.E[r], x.x[r]
      assert xr is not None
      terms = add_blocks(
        # z_i = D_i * x_i, only the lower triangular part of D_i accessed
        column(lower(D), xr),
        column(transposed(strictly_lower(D)), xr),
        # z_{i+1} += B_i * x_i, from the stage before
        from_previous_stage(to_next, r, stages, (d, 1)),
        # z_i += B_i^T * x_{i+1}
        None if B is None else column(transposed(B), from_next_stage(x.x, r, stages, o)),
        # z_i += E_i^T * x_N
        None if E is None or x_N is None else (sc.swapaxes(E, 1, 2) @ x_N).reshape((len(stages), d, 1)),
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
      if D_N is not None:
        z_N = z_N + lower(D_N) @ x_N + strictly_lower(D_N).T @ x_N
      z_N = alpha * z_N
    return BlockVec(tuple(out), z_N)

  def rows_of(self, sAT: BlockMat, v: BlockVec, rows: int) -> sc.Expr:
    """PIQP's ``BlockVec::load`` with ``perm_inv``: the vector of the ``rows`` rows of ``A`` from its row blocks ``v``, the inverse of `row_blocks_of`.

    Each run's blocks are padded into place in block order, and row ``i`` reads entry ``perm[i]``.
    A row in no block, an empty row of ``A``, reads zero.
    """
    if rows == 0:
      return zeros(0)
    offsets = np.concatenate(([0], np.cumsum(sAT.block_row_sizes)))
    parts = []
    for stages, x in zip(self.layout.runs, v.x, strict=True):
      if x is not None:
        start, size = int(offsets[stages[0]]), x.shape[0] * x.shape[1]
        parts.append(sc.pad(x.reshape((size,)), ((start, rows - start - size),)))
    in_block_order = add_blocks(*parts)
    return zeros(rows) if in_block_order is None else sc.gather(in_block_order, index(sAT.perm))

  def add_transpose_times(self, alpha: float | sc.Expr, sA: BlockMat, x: BlockVec, y: BlockVec) -> BlockVec:
    """PIQP's ``block_t_gemv_n`` with ``beta = 1``: ``y + alpha * A^T x``, for ``x`` cut into ``A``'s row blocks and ``y`` into ``block_info``.

    Row block ``i`` reaches stage ``i``'s variables through ``D_i``, the first ``o`` of stage
    ``i+1`` through ``B_i`` and the arrow through ``E_i``, each ``blasfeo_dgemv_n`` on the stored
    transposed block. Every product runs at once over the stages of a run; those of ``B`` land one
    stage later, at the top of the next stage's block.
    """

    def column(X: sc.Expr | None, x: sc.Expr | None) -> sc.Expr | None:
      """``X_i x_i`` for every stage of a run, as ``(len(stages), rows, 1)``."""
      return None if X is None or x is None else X @ x.reshape((x.shape[0], x.shape[1], 1))

    to_next = [column(B, xr) for B, xr in zip(sA.B, x.x, strict=True)]
    out = []
    corner = y.corner
    for r, stages in enumerate(self.layout.runs):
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
    stored transposed block, at once over the stages of a run.
    """
    out: list[sc.Expr | None] = []
    for r, stages in enumerate(self.layout.runs):
      rows = sA.block_row_sizes[stages[0]]
      if rows == 0:
        out.append(None)
        continue
      o = self.layout.sizes(stages)[1]
      D, B, E = sA.D[r], sA.B[r], sA.E[r]

      def transposed_times(X: sc.Expr | None, v: sc.Expr | None, stages: range = stages, rows: int = rows) -> sc.Expr | None:
        """``X_i^T v_i`` for every stage of a run, as ``(len(stages), rows)``."""
        if X is None or v is None:
          return None
        return (sc.swapaxes(X, 1, 2) @ v.reshape((len(stages), v.shape[1], 1))).reshape((len(stages), rows))

      terms = add_blocks(
        transposed_times(D, x.x[r]),
        transposed_times(B, None if B is None else from_next_stage(x.x, r, stages, o)),
        None if E is None or x.corner is None else sc.swapaxes(E, 1, 2) @ x.corner,
      )
      out.append(stacked_zeros(stages, rows) if terms is None else alpha * terms)
    return BlockVec(tuple(out), None)

  def solve_llt_in_place(self, b: BlockVec) -> BlockVec:
    """PIQP's ``solve_llt_in_place``: ``x`` with ``L L^T x = b``, ``L`` the factor `factor_kkt` leaves in ``kkt_fac``.

    The forward substitution, stage by stage, is ``y_i = L_i^{-1} (b_i - C_{i-1} y_{i-1})``
    (``blasfeo_dgemv_n``, ``blasfeo_dtrsv_lnn``), then ``y_N = L_N^{-1} (b_N - sum_i F_i y_i)``. The
    backward one is ``x_N = L_N^{-T} y_N`` and, from the last stage to the first,
    ``x_i = L_i^{-T} (y_i - C_i^T x_{i+1} - F_i^T x_N)`` (``blasfeo_dgemv_t``, ``blasfeo_dtrsv_ltn``).

    Each run is one ``sc.scan`` over its stages, `forward_step` and then, in reverse,
    `backward_step`. As in `factor_kkt`, the vector a stage passes to the next is carried padded to
    ``m = max(d, o)``. The products with the arrow, ``F_i y_i`` and ``F_i^T x_N``, depend on no other
    stage, so they run outside the loops, at once over each run.
    """
    runs = self.layout.runs
    fac = self.kkt_fac

    # ----- FORWARD SUBSTITUTION -----
    y_runs: list[sc.Expr] = []
    # C y of the last stage of the previous run, None when that stage has no B
    u_last: sc.Expr | None = None
    for r, stages in enumerate(runs):
      d, o = self.layout.sizes(stages)
      m = max(d, o)
      D, B = fac.D[r], fac.B[r]
      b_r = b.x[r]
      assert D is not None and b_r is not None
      u = zeros(m) if u_last is None else sc.pad(u_last, ((0, m - u_last.shape[0]),))
      blocks = (D, b_r) if B is None else (D, b_r, B)
      (u,), (y,) = sc.scan(self.forward_step(r, d, o), (u,), (blocks,), length=len(stages))
      y_runs.append(y)
      u_last = None if B is None else u[:o]

    y_N = b.corner
    if y_N is not None:
      for F, y in zip(fac.E, y_runs, strict=True):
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

    x_runs: list[sc.Expr] = [zeros(0)] * len(runs)
    for r in reversed(range(len(runs))):
      stages = runs[r]
      d, o = self.layout.sizes(stages)
      m = max(d, o)
      D, B, F = fac.D[r], fac.B[r], fac.E[r]
      assert D is not None
      z = y_runs[r]
      if F is not None and x_N is not None:
        # x_i = y_i - F_i^T * x_N
        z = z - sc.swapaxes(F, 1, 2) @ x_N
      # x_{i+1} of the first stage of the next run, for the last stage of this one
      w = zeros(m)
      if B is not None:
        x_next = x_runs[r + 1][0, :o]
        w = sc.pad(x_next, ((0, m - o),))
      blocks = (D, z) if B is None else (D, z, B)
      _, (x,) = sc.scan(self.backward_step(r, d, o), (w,), (blocks,), length=len(stages), reverse=True)
      x_runs[r] = x

    return BlockVec(tuple(x_runs), x_N)

  def forward_step(self, r: int, d: int, o: int) -> sc.Function:
    """The step of the forward substitution over run ``r``: ``y_i = L_i^{-1} (b_i - u)``, ``u = C_{i-1} y_{i-1}`` padded to ``m``.

    It returns ``C_i y_i`` padded to ``m``, zero when the stage has no ``B``, and ``y_i``.
    """
    m = max(d, o)

    @sc.function(name=f"solve_forward_run_{r}")
    def step(u: sc.Expr, blocks: tuple[sc.Expr, ...]) -> tuple[sc.Expr, sc.Expr]:
      L, b_i = blocks[0], blocks[1]
      # y_i = L_i^{-1} * (b_i - C_{i-1} * y_{i-1})
      y = sc.linalg.solve_triangular(L, b_i - u[:d], lower=True)
      if len(blocks) == 2:
        return zeros(m), y
      C = blocks[2]
      return sc.pad(C @ y, ((0, m - o),)), y

    return step

  def backward_step(self, r: int, d: int, o: int) -> sc.Function:
    """The step of the backward substitution over run ``r``: ``x_i = L_i^{-T} (z_i - C_i^T w[:o])``, ``w = x_{i+1}`` padded to ``m``.

    ``z_i`` is ``y_i`` less the arrow's ``F_i^T x_N``. It returns ``x_i`` padded to ``m`` and ``x_i``.
    """
    m = max(d, o)

    @sc.function(name=f"solve_backward_run_{r}")
    def step(w: sc.Expr, blocks: tuple[sc.Expr, ...]) -> tuple[sc.Expr, sc.Expr]:
      L, z = blocks[0], blocks[1]
      if len(blocks) == 3:
        C = blocks[2]
        # x_i = y_i - C_i^T * x_{i+1}
        z = z - C.T @ w[:o]
      # x_i = L_i^{-T} * x_i
      x = sc.linalg.solve_triangular(L, z, lower=True, trans=True)
      return sc.pad(x, ((0, m - d),)), x

    return step
