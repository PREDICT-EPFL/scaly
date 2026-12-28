"""Multistage block Cholesky condensed KKT solver (adapted from PIQP 0.7.0 ``sparse::MultistageKKT``, Copyright (c) 2023, EPFL, BSD-2)."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import replace

import numpy as np

from .... import linalg
from ....function.sugar import scan
from ....ir.expr import Expr, concat, diag, equal, gather, pad, swapaxes, to_dense
from ..common import Outlined, const_bool, index, with_values, zeros
from . import KKT, KKTProblemData, KKTUpdateOptions
from .arrow import extract_arrow_structure
from .block_structure import BlockInfo, BlockKKT, BlockLayout, BlockMat, BlockPattern, BlockVec, Placement
from .block_utils import (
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
from .sparse import rows_cols
from .stage_kernels import StageKernels

_BLOCK_FIELD = re.compile(r"(P|AT|GT|AtA|kkt_fac)_(?:([DBE])(\d+)|corner)")


class MultistageKKT(KKT):
  """Block-tridiagonal + arrow Cholesky condensed KKT solver shared by ``qp_ipm`` and ``nlp_ipm``."""

  sparse_data = False

  m_delta: Expr
  m_z_reg_inv: Expr
  work_z: Expr

  block_info: tuple[BlockInfo, ...]
  stage_kernels: StageKernels
  factor_layout: BlockLayout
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
  kkt_fac: BlockKKT

  def param_fields(self, data: KKTProblemData) -> tuple[str, ...]:
    return (*self.P.fields("P"), *self.AT.fields("AT"), *self.GT.fields("GT"), *self.AtA.fields("AtA"))

  def __getattr__(self, name: str) -> Expr:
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
    assert isinstance(value, Expr)
    container, kind, r = match.groups()
    object.__setattr__(self, container, getattr(self, container).with_block(kind, None if r is None else int(r), value))

  def __init__(self, data: KKTProblemData) -> None:
    self.m_delta = Expr.const(1.0)
    self.m_z_reg_inv = zeros(data.m)
    self.work_z = zeros(data.m)

    self.block_info = extract_arrow_structure(data)
    P_pattern, self.P_placements = self.utri_pattern(data.P_utri)
    AT_pattern, self.AT_placements, AT_perm, AT_perm_inv, AT_block_row_sizes = self.transpose_pattern(data.AT)
    GT_pattern, self.GT_placements, GT_perm, GT_perm_inv, GT_block_row_sizes = self.transpose_pattern(data.GT)
    AtA_pattern = self.transpose_product_pattern(AT_pattern)
    GtG_pattern = self.transpose_product_pattern(GT_pattern)
    kkt_fac_pattern = self.construct_kkt_factor(P_pattern, AtA_pattern, GtG_pattern)

    self.stage_kernels = StageKernels.of(self.block_info, kkt_fac_pattern)
    self.factor_layout = self.stage_kernels.layout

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
    self.AtA = self.transpose_product(self.AT, self.AtA_entries)
    self.GtG = BlockKKT.zeros(self.layout, GtG_pattern)
    self.kkt_fac = self.factor_zeros()

    kkt_fac_fields = tuple(self.kkt_fac.fields("kkt_fac"))
    self.factor_fields = ("m_delta", "m_z_reg_inv", *kkt_fac_fields)
    self.solve_fields = ("m_delta", "m_z_reg_inv", *kkt_fac_fields, *self.P.fields("P"), *self.AT.fields("AT"), *self.GT.fields("GT"))
    self._p, self._m = data.p, data.m
    self._outlined_functions: dict[str, Outlined] = {}

  def _outlined(
    self, name: str, fields: tuple[str, ...], body: Callable[[MultistageKKT, dict[str, Expr]], dict[str, Expr]], **vectors: Expr
  ) -> dict[str, Expr]:
    if name not in self._outlined_functions:

      def run(values: dict[str, Expr]) -> dict[str, Expr]:
        return body(with_values(self, **{field: values[field] for field in fields}), values)

      self._outlined_functions[name] = Outlined(run, name)
    return self._outlined_functions[name]({**{field: getattr(self, field) for field in fields}, **vectors})

  def stage_entries(self, placements: tuple[Placement, ...]) -> list[tuple[Placement, ...]]:
    count = len(self.block_info) - 1
    entries: list[list[Placement]] = [[] for _ in range(count)]
    for p in placements:
      if p.block < count:
        entries[p.block].append(p._replace(block=0))
    return [tuple(sorted(stage)) for stage in entries]

  def transpose_product_entries(self, placements: tuple[Placement, ...], block_row_sizes: tuple[int, ...]) -> list[tuple[Placement, ...]]:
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

    def prod(X: np.ndarray, Y: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
      out = np.zeros(shape, dtype=bool)
      out[: X.shape[0], : Y.shape[0]] = (X.astype(np.int64) @ Y.T.astype(np.int64)) > 0
      return out

    out = []
    for i, b in enumerate(stages):
      d, o, X, previous = b.diag_size, b.off_diag_size, blocks[i], blocks[i - 1] if i > 0 else None
      D = prod(X["D"], X["D"], (d, d))
      E = prod(X["E"], X["D"], (a, d))
      if previous is not None:
        D |= prod(previous["B"], previous["B"], (d, d))
        E |= prod(previous["E"], previous["B"], (a, d))
      products = {"D": np.tril(D), "B": prod(X["B"], X["D"], (o, d)), "E": E}
      out.append(tuple(Placement(kind, 0, int(row), int(col)) for kind, M in products.items() for row, col in np.argwhere(M)))
    return out

  def _blocks(self, values: Expr, placements: tuple[Placement, ...], kind: str, stages: range, shape: tuple[int, int]) -> Expr | None:
    return (packed_blocks if self.sparse_data else scatter_blocks)(values, placements, kind, stages, shape)

  def utri_pattern(self, A_utri: Expr) -> tuple[BlockPattern, tuple[Placement, ...]]:
    block_info = self.block_info
    N = len(block_info)
    n = A_utri.shape[0]
    arrow_width = block_info[-1].diag_size
    starts = np.array([b.start for b in block_info])
    D, B, E = [False] * N, [False] * (N - 2), [False] * (N - 1)
    placements: list[Placement] = []
    cols, rows = rows_cols(A_utri)
    for i, j in zip(rows.tolist(), cols.tolist(), strict=True):
      block_index = block_of(starts, i)
      block_start = block_info[block_index].start
      if j >= block_start:
        D[block_index] = True
        placements.append(Placement("D", block_index, i - block_start, j - block_start))
      elif i >= n - arrow_width:
        arrow_block_index = block_of(starts, j)
        E[arrow_block_index] = True
        placements.append(Placement("E", arrow_block_index, i - block_start, j - block_info[arrow_block_index].start))
      else:
        assert j >= block_info[block_index - 1].start, "indexes in no valid block"
        B[block_index - 1] = True
        placements.append(Placement("B", block_index - 1, i - block_start, j - block_info[block_index - 1].start))
    return BlockPattern(tuple(D), tuple(B), tuple(E)), tuple(placements)

  def utri_to_kkt(self, A_utri: Expr, placements: tuple[Placement, ...]) -> BlockKKT:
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

  def transpose_pattern(self, sAT: Expr) -> tuple[BlockPattern, tuple[Placement, ...], np.ndarray, np.ndarray, tuple[int, ...]]:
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
        perm[i], no_block = no_block, no_block + 1
    perm_inv = np.empty_like(perm)
    perm_inv[perm] = np.arange(rows)

    D, B, E = [False] * (N - 1), [False] * (N - 2), [False] * (N - 1)
    placements: list[Placement] = []
    for j, i in zip(variables.tolist(), constraints.tolist(), strict=True):
      block_index = int(block_of_row[i])
      block = block_info[block_index]
      block_i = int(perm[i] - offsets[block_index])
      if j + arrow_width >= n:
        E[block_index] = True
        placements.append(Placement("E", block_index, j + arrow_width - n, block_i))
      elif j < block.start + block.diag_size:
        D[block_index] = True
        placements.append(Placement("D", block_index, j - block.start, block_i))
      else:
        assert j < block.start + block.diag_size + block.off_diag_size, "indexes in no valid block"
        B[block_index] = True
        placements.append(Placement("B", block_index, j - block.start - block.diag_size, block_i))
    return BlockPattern(tuple(D), tuple(B), tuple(E)), tuple(placements), perm, perm_inv, tuple(block_row_sizes.tolist())

  def transpose_to_block_mat(
    self, sAT: Expr, placements: tuple[Placement, ...], perm: np.ndarray, perm_inv: np.ndarray, block_row_sizes: tuple[int, ...]
  ) -> BlockMat:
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
    N = len(A.D) + 1
    D = [A.D[i] or (i > 0 and A.B[i - 1]) for i in range(N - 1)]
    D.append(any(A.E[i] for i in range(N - 1)))
    B_ = [A.B[i] and A.D[i] for i in range(N - 2)]
    E = [(A.E[i] and A.D[i]) or (i > 0 and A.E[i - 1] and A.B[i - 1]) for i in range(N - 1)]
    return BlockPattern(tuple(D), tuple(B_), tuple(E))

  def transpose_product(self, sA: BlockMat, entries: list[tuple[Placement, ...]]) -> BlockKKT:
    a = self.layout.arrow_width

    def places(kind: str, stages: range) -> list[tuple[int, int]]:
      return [(p.row, p.col) for p in entries[stages[0]] if p.kind == kind] if entries else []

    def kept(X: Expr | None, kind: str, stages: range) -> Expr | None:
      return restricted(X, places(kind, stages)) if entries else X

    def own(X: Expr | None, Y: Expr | None, kind: str, stages: range) -> Expr | None:
      return sampled_product(X, Y, places(kind, stages)) if entries else product(X, Y)

    to_next_D = [product(AB, AB) for AB in sA.B]
    to_next_E = [product(AE, AB) for AE, AB in zip(sA.E, sA.B, strict=True)]

    D, B, E = [], [], []
    corner = None
    for r, stages in enumerate(self.layout.segments):
      d, _ = self.layout.sizes(stages)
      D.append(kept(lower(add_blocks(own(sA.D[r], sA.D[r], "D", stages), from_previous_stage(to_next_D, r, stages, (d, d)))), "D", stages))
      B.append(kept(own(sA.B[r], sA.D[r], "B", stages), "B", stages))
      E.append(kept(add_blocks(own(sA.E[r], sA.D[r], "E", stages), from_previous_stage(to_next_E, r, stages, (a, d))), "E", stages))
      arrow = product(sA.E[r], sA.E[r])
      corner = add_blocks(corner, None if arrow is None else arrow.sum(axis=0))
    return BlockKKT(tuple(D), tuple(B), tuple(E), lower(corner))

  @staticmethod
  def construct_kkt_factor(P: BlockPattern, AtA: BlockPattern, GtG: BlockPattern) -> BlockPattern:
    N = len(P.D)
    D = [True] * N
    B = [P.B[i] or AtA.B[i] or GtG.B[i] for i in range(N - 2)]
    E: list[bool] = []
    for i in range(N - 1):
      E.append(P.E[i] or AtA.E[i] or GtG.E[i] or (i > 0 and E[i - 1] and B[i - 1]))
    return BlockPattern(tuple(D), tuple(B), tuple(E))

  def factor_zeros(self) -> BlockKKT:
    a = self.factor_layout.arrow_width
    D, B, E = [], [], []
    for stages, kernel in self.stage_kernels.loops:
      D.append(stacked_zeros(stages, kernel.d, kernel.d))
      B.append(stacked_zeros(stages, kernel.o, kernel.d) if kernel.has_B else None)
      E.append(stacked_zeros(stages, a, kernel.d) if kernel.has_E else None)
    return BlockKKT(tuple(D), tuple(B), tuple(E), Expr.const(np.zeros((a, a))) if a > 0 else None)

  def assemble_kkt_factor(self, x_reg: Expr) -> None:
    layout, factor = self.layout, self.factor_layout
    a = layout.arrow_width
    delta_inv = 1.0 / self.m_delta

    def scaled(X: Expr | None) -> Expr | None:
      return None if X is None else delta_inv * X

    def joined(kind: str, parts: list[int], rows: int, cols: int) -> Expr:
      blocks = []
      for r in parts:
        stages = layout.segments[r]
        X = dense(add_blocks(*(getattr(M, kind)[r] for M in (self.P, scaled_AtA, self.GtG))))
        if X is None:
          X = stacked_zeros(stages, rows, cols)
        elif X.shape[1] < rows:
          X = pad(X, ((0, 0), (0, rows - X.shape[1]), (0, 0)))
        blocks.append(X)
      return blocks[0] if len(blocks) == 1 else concat(blocks, axis=0)

    scaled_AtA = BlockKKT(*(tuple(scaled(X) for X in getattr(self.AtA, kind)) for kind in "DBE"), scaled(self.AtA.D_corner))
    x_reg_block = BlockVec.of_vector(factor, x_reg)
    D, B, E = [], [], []
    for f, (stages, kernel) in enumerate(self.stage_kernels.loops):
      d, o = kernel.d, kernel.o
      parts = [r for r, segment in enumerate(layout.segments) if segment[0] in stages]
      x_reg_f = x_reg_block.x[f]
      assert x_reg_f is not None
      D.append(joined("D", parts, d, d) + x_reg_f.reshape((len(stages), d, 1)) * Expr.const(np.eye(d)))
      B.append(joined("B", parts, o, d) if kernel.has_B else None)
      E.append(joined("E", parts, a, d) if kernel.has_E else None)

    D_corner = None
    if x_reg_block.corner is not None:
      terms = dense(add_blocks(self.P.D_corner, scaled_AtA.D_corner, self.GtG.D_corner))
      diagonal = diag(x_reg_block.corner)
      D_corner = diagonal if terms is None else terms + diagonal
    self.kkt_fac = BlockKKT(tuple(D), tuple(B), tuple(E), D_corner)

  def update_data(self, data: KKTProblemData, options: KKTUpdateOptions) -> None:
    if options & KKTUpdateOptions.KKT_UPDATE_P:
      self.P = self.utri_to_kkt(data.P_utri, self.P_placements)
    if options & KKTUpdateOptions.KKT_UPDATE_A:
      self.AT = self.transpose_to_block_mat(data.AT, self.AT_placements, self.AT.perm, self.AT.perm_inv, self.AT.block_row_sizes)
      self.AtA = self.transpose_product(self.AT, self.AtA_entries)
    if options & KKTUpdateOptions.KKT_UPDATE_G:
      self.GT = self.transpose_to_block_mat(data.GT, self.GT_placements, self.GT.perm, self.GT.perm_inv, self.GT.block_row_sizes)

  def update_scalings_and_factor(self, data: KKTProblemData, delta: Expr, x_reg: Expr, z_reg: Expr) -> Expr:
    def body(kkt: MultistageKKT, v: dict[str, Expr]) -> dict[str, Expr]:
      ok = kkt._update_scalings_and_factor(v["delta"], v["x_reg"], v["z_reg"])
      return {"ok": ok, **{field: getattr(kkt, field) for field in kkt.factor_fields}}

    out = self._outlined("factor_kkt", self.param_fields(data), body, delta=delta, x_reg=x_reg, z_reg=z_reg)
    for field in self.factor_fields:
      setattr(self, field, out[field])
    return out["ok"]

  def solve(self, data: KKTProblemData, rhs_x: Expr, rhs_y: Expr, rhs_z: Expr) -> tuple[Expr, Expr, Expr]:
    def body(kkt: MultistageKKT, v: dict[str, Expr]) -> dict[str, Expr]:
      x, y, z = kkt._solve(v["rhs_x"], v["rhs_y"], v["rhs_z"])
      return {"lhs_x": x, "lhs_y": y, "lhs_z": z, "work_z": kkt.work_z}

    out = self._outlined("kkt_solve", self.solve_fields, body, rhs_x=rhs_x, rhs_y=rhs_y, rhs_z=rhs_z)
    self.work_z = out["work_z"]
    return out["lhs_x"], out["lhs_y"], out["lhs_z"]

  def _update_scalings_and_factor(self, delta: Expr, x_reg: Expr, z_reg: Expr) -> Expr:
    self.m_delta = delta
    self.m_z_reg_inv = 1.0 / z_reg
    self.G_scaling = self.row_blocks_of(self.GT, self.m_z_reg_inv.sqrt())
    self.GT_scaled = self.scale_columns(self.GT, self.G_scaling)
    self.GtG = self.transpose_product(self.GT_scaled, self.GtG_entries)
    self.assemble_kkt_factor(x_reg)
    return self.factor_kkt()

  def row_blocks_of(self, sAT: BlockMat, z: Expr) -> BlockVec:
    offsets = np.concatenate(([0], np.cumsum(sAT.block_row_sizes)))
    x = []
    for stages in self.layout.segments:
      r = sAT.block_row_sizes[stages[0]]
      rows = sAT.perm_inv[offsets[stages[0]] : offsets[stages[-1] + 1]]
      x.append(gather(z, index(rows)).reshape((len(stages), r)) if r > 0 else None)
    return BlockVec(tuple(x), None)

  def scale_columns(self, sA: BlockMat, v: BlockVec) -> BlockMat:
    def scaled(blocks: tuple[Expr | None, ...]) -> tuple[Expr | None, ...]:
      out = []
      for stages, X, x in zip(self.layout.segments, blocks, v.x, strict=True):
        out.append(None if X is None or x is None else X * x.reshape((len(stages), 1, x.shape[1])))
      return tuple(out)

    return replace(sA, D=scaled(sA.D), B=scaled(sA.B), E=scaled(sA.E))

  def factor_kkt(self) -> Expr:
    a = self.factor_layout.arrow_width
    fac = self.kkt_fac
    ok = const_bool(True)
    corner = fac.D_corner
    S_last: Expr | None = None
    T_last: Expr | None = None
    L, C, F = [], [], []
    for f, (stages, kernel) in enumerate(self.stage_kernels.loops):
      d, o, m = kernel.d, kernel.o, kernel.m
      D, B, E = fac.D[f], fac.B[f], fac.E[f]
      assert D is not None
      if S_last is not None:
        D = D - _on_first(pad(S_last, ((0, d - S_last.shape[0]), (0, d - S_last.shape[1]))), len(stages))
      if T_last is not None and E is not None:
        E = E - _on_first(pad(T_last, ((0, 0), (0, d - T_last.shape[1]))), len(stages))

      init: list[Expr] = [ok]
      if kernel.has_B:
        init.append(Expr.const(np.zeros((m, m))))
        if kernel.has_E:
          init.append(Expr.const(np.zeros((a, m))))
      if kernel.has_E:
        assert corner is not None
        init.append(corner)
      blocks = tuple(X for X in (D, B, E) if X is not None)
      (carry,), (ys,) = scan(kernel.factor, (tuple(init),), (blocks,), length=len(stages))

      c, y = iter(carry), iter(ys)
      ok = next(c)
      S_last = next(c)[:o, :o] if kernel.has_B else None
      T_last = next(c)[:, :o] if kernel.has_B and kernel.has_E else None
      if kernel.has_E:
        corner = next(c)
      L.append(next(y))
      C.append(next(y) if kernel.has_B else None)
      F.append(next(y) if kernel.has_E else None)

    L_corner = None
    if corner is not None:
      L_corner, status = linalg.cholesky(corner)
      ok = ok & equal(status, 0)
    self.kkt_fac = BlockKKT(tuple(L), tuple(C), tuple(F), L_corner)
    return ok

  def _solve(self, rhs_x: Expr, rhs_y: Expr, rhs_z: Expr) -> tuple[Expr, Expr, Expr]:
    delta_inv = 1.0 / self.m_delta
    self.work_z = self.m_z_reg_inv * rhs_z

    block_rhs = BlockVec.of_vector(self.layout, rhs_x)
    block_rhs_y = self.row_blocks_of(self.AT, rhs_y)
    block_rhs_z_bar = self.row_blocks_of(self.GT, self.work_z)

    block_rhs = self.add_transpose_times(1.0, self.GT, block_rhs_z_bar, block_rhs)
    block_rhs = self.add_transpose_times(delta_inv, self.AT, block_rhs_y, block_rhs)

    lhs_x = self.solve_llt_in_place(BlockVec.of_vector(self.factor_layout, block_rhs.load(self.layout))).load(self.factor_layout)
    block_lhs_x = BlockVec.of_vector(self.layout, lhs_x)

    block_lhs_y = self.times(delta_inv, self.AT, block_lhs_x)
    block_lhs_z = self.times(1.0, self.GT, block_lhs_x)

    lhs_y = self.rows_of(self.AT, block_lhs_y, self._p) - delta_inv * rhs_y
    lhs_z = (self.rows_of(self.GT, block_lhs_z, self._m) - rhs_z) * self.m_z_reg_inv
    return lhs_x, lhs_y, lhs_z

  def eval_P_x(self, data: KKTProblemData, alpha: float, x: Expr) -> Expr:
    def body(kkt: MultistageKKT, v: dict[str, Expr]) -> dict[str, Expr]:
      return {"z": kkt.symmetric_times(1.0, kkt.P, BlockVec.of_vector(kkt.layout, v["x"])).load(kkt.layout)}

    return alpha * self._outlined("eval_P_x", tuple(self.P.fields("P")), body, x=x)["z"]

  def eval_A_xn_and_AT_xt(self, data: KKTProblemData, alpha_n: float, alpha_t: float, xn: Expr, xt: Expr) -> tuple[Expr, Expr]:
    if data.p == 0:
      return zeros(0), zeros(data.n)
    return self._outlined_xn_and_transpose_xt("AT", "_p", alpha_n, alpha_t, xn, xt)

  def eval_G_xn_and_GT_xt(self, data: KKTProblemData, alpha_n: float, alpha_t: float, xn: Expr, xt: Expr) -> tuple[Expr, Expr]:
    if data.m == 0:
      return zeros(0), zeros(data.n)
    return self._outlined_xn_and_transpose_xt("GT", "_m", alpha_n, alpha_t, xn, xt)

  def _outlined_xn_and_transpose_xt(self, matrix: str, rows: str, alpha_n: float, alpha_t: float, xn: Expr, xt: Expr) -> tuple[Expr, Expr]:
    def body(kkt: MultistageKKT, v: dict[str, Expr]) -> dict[str, Expr]:
      zn, zt = kkt.eval_xn_and_transpose_xt(getattr(kkt, matrix), getattr(kkt, rows), v["xn"], v["xt"])
      return {"zn": zn, "zt": zt}

    out = self._outlined(f"eval_{matrix[0]}_xn_and_{matrix}_xt", tuple(getattr(self, matrix).fields(matrix)), body, xn=xn, xt=xt)
    return alpha_n * out["zn"], alpha_t * out["zt"]

  def eval_xn_and_transpose_xt(self, sAT: BlockMat, rows: int, xn: Expr, xt: Expr) -> tuple[Expr, Expr]:
    block_xn = BlockVec.of_vector(self.layout, xn)
    block_xt = self.row_blocks_of(sAT, xt)
    block_zt = self.add_transpose_times(1.0, sAT, block_xt, BlockVec.of_variables(self.layout))
    block_zn = self.times(1.0, sAT, block_xn)
    return self.rows_of(sAT, block_zn, rows), block_zt.load(self.layout)

  def symmetric_times(self, alpha: float | Expr, sA: BlockKKT, x: BlockVec) -> BlockVec:
    def transposed(X: Expr | None) -> Expr | None:
      return None if X is None else swapaxes(X, 1, 2)

    def column_transposed(X: Expr | None, v: Expr | None) -> Expr | None:
      if X is None or v is None or X.type.pattern is None:
        return column(transposed(X), v)
      return transposed_times(X, v).reshape((X.shape[0], X.shape[2], 1))

    def arrow_transposed(E: Expr, x_N: Expr, stages: range, d: int) -> Expr:
      if E.type.pattern is not None:
        return transposed_times(E, x_N).reshape((len(stages), d, 1))
      return (swapaxes(E, 1, 2) @ x_N).reshape((len(stages), d, 1))

    x_N = x.corner
    to_next = [column(B, xr) for B, xr in zip(sA.B, x.x, strict=True)]
    out = []
    z_N = None if x_N is None else zeros(x_N.shape[0])
    for r, stages in enumerate(self.layout.segments):
      d, o = self.layout.sizes(stages)
      D, B, E, xr = sA.D[r], sA.B[r], sA.E[r], x.x[r]
      assert xr is not None
      terms = add_blocks(
        column(lower(D), xr),
        column_transposed(strictly_lower(D), xr),
        from_previous_stage(to_next, r, stages, (d, 1)),
        None if B is None else column_transposed(B, from_next_stage(x.x, r, stages, o)),
        None if E is None or x_N is None else arrow_transposed(E, x_N, stages, d),
      )
      out.append(stacked_zeros(stages, d) if terms is None else alpha * terms.reshape((len(stages), d)))
      arrow = column(E, xr)
      if arrow is not None:
        assert z_N is not None
        z_N = z_N + arrow.sum(axis=0).reshape((z_N.shape[0],))

    if z_N is not None:
      assert x_N is not None
      D_N = sA.D_corner
      if D_N is not None and D_N.type.pattern is not None:
        z_N = z_N + to_dense(lower(D_N) @ x_N) + to_dense(x_N @ strictly_lower(D_N))
      elif D_N is not None:
        z_N = z_N + lower(D_N) @ x_N + strictly_lower(D_N).T @ x_N
      z_N = alpha * z_N
    return BlockVec(tuple(out), z_N)

  def rows_of(self, sAT: BlockMat, v: BlockVec, rows: int) -> Expr:
    if rows == 0:
      return zeros(0)
    offsets = np.concatenate(([0], np.cumsum(sAT.block_row_sizes)))
    parts = []
    for stages, x in zip(self.layout.segments, v.x, strict=True):
      if x is not None:
        start, size = int(offsets[stages[0]]), x.shape[0] * x.shape[1]
        parts.append(pad(x.reshape((size,)), ((start, rows - start - size),)))
    in_block_order = add_blocks(*parts)
    return zeros(rows) if in_block_order is None else gather(in_block_order, index(sAT.perm))

  def add_transpose_times(self, alpha: float | Expr, sA: BlockMat, x: BlockVec, y: BlockVec) -> BlockVec:
    to_next = [column(B, xr) for B, xr in zip(sA.B, x.x, strict=True)]
    out = []
    corner = y.corner
    for r, stages in enumerate(self.layout.segments):
      d = self.layout.sizes(stages)[0]
      yr = y.x[r]
      assert yr is not None
      prod = add_blocks(column(sA.D[r], x.x[r]), from_previous_stage(to_next, r, stages, (d, 1)))
      out.append(yr if prod is None else yr + alpha * prod.reshape((len(stages), d)))
      arrow = column(sA.E[r], x.x[r])
      if arrow is not None:
        assert corner is not None
        corner = corner + alpha * arrow.sum(axis=0).reshape((self.layout.arrow_width,))
    return BlockVec(tuple(out), corner)

  def times(self, alpha: float | Expr, sA: BlockMat, x: BlockVec) -> BlockVec:
    out: list[Expr | None] = []
    for r, stages in enumerate(self.layout.segments):
      rows = sA.block_row_sizes[stages[0]]
      if rows == 0:
        out.append(None)
        continue
      o = self.layout.sizes(stages)[1]
      D, B, E = sA.D[r], sA.B[r], sA.E[r]

      def stage_transposed_times(X: Expr | None, v: Expr | None, stages: range = stages, rows: int = rows) -> Expr | None:
        if X is None or v is None:
          return None
        if X.type.pattern is not None:
          return transposed_times(X, v)
        return (swapaxes(X, 1, 2) @ v.reshape((len(stages), v.shape[1], 1))).reshape((len(stages), rows))

      arrow = None
      if E is not None and x.corner is not None:
        arrow = swapaxes(E, 1, 2) @ x.corner if E.type.pattern is None else transposed_times(E, x.corner)
      terms = add_blocks(
        stage_transposed_times(D, x.x[r]),
        stage_transposed_times(B, None if B is None else from_next_stage(x.x, r, stages, o)),
        arrow,
      )
      out.append(stacked_zeros(stages, rows) if terms is None else alpha * terms)
    return BlockVec(tuple(out), None)

  def solve_llt_in_place(self, b: BlockVec) -> BlockVec:
    loops = self.stage_kernels.loops
    fac = self.kkt_fac
    ys: list[Expr] = []
    u_last: Expr | None = None
    for f, (stages, kernel) in enumerate(loops):
      D, B = fac.D[f], fac.B[f]
      b_f = b.x[f]
      assert D is not None and b_f is not None
      u = zeros(kernel.m) if u_last is None else pad(u_last, ((0, kernel.m - u_last.shape[0]),))
      blocks = (D, b_f) if B is None else (D, b_f, B)
      (u,), (y,) = scan(kernel.forward, (u,), (blocks,), length=len(stages))
      ys.append(y)
      u_last = u[: kernel.o] if kernel.has_B else None

    y_N = b.corner
    if y_N is not None:
      for F, y in zip(fac.E, ys, strict=True):
        if F is not None:
          y_N = y_N - (F @ y.reshape((y.shape[0], y.shape[1], 1))).sum(axis=0).reshape((y_N.shape[0],))
      assert fac.D_corner is not None
      y_N = linalg.solve_triangular(fac.D_corner, y_N, lower=True)

    x_N = None
    if y_N is not None:
      assert fac.D_corner is not None
      x_N = linalg.solve_triangular(fac.D_corner, y_N, lower=True, trans=True)

    xs: list[Expr] = [zeros(0)] * len(loops)
    for f in reversed(range(len(loops))):
      stages, kernel = loops[f]
      D, B, F = fac.D[f], fac.B[f], fac.E[f]
      assert D is not None
      z = ys[f]
      if F is not None and x_N is not None:
        z = z - swapaxes(F, 1, 2) @ x_N
      w = zeros(kernel.m)
      if kernel.has_B:
        w = pad(xs[f + 1][0, : kernel.o], ((0, kernel.m - kernel.o),))
      blocks = (D, z) if B is None else (D, z, B)
      _, (x,) = scan(kernel.backward, (w,), (blocks,), length=len(stages), reverse=True)
      xs[f] = x

    return BlockVec(tuple(xs), x_N)


class SparseDataMultistageKKT(MultistageKKT):
  """`MultistageKKT` whose blocks of ``P``, ``AT``, ``GT``, ``AtA`` and ``GtG`` keep their sparse patterns."""

  sparse_data = True


def _on_first(X: Expr, stages: int) -> Expr:
  return pad(X.reshape((1, *X.shape)), ((0, stages - 1), (0, 0), (0, 0)))
