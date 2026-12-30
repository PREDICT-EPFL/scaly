"""Jacobians, and compact sparse Hessians: AD-driven construction over a structural pattern.

The pattern itself — which entries can be nonzero — comes from ``sparsity.py``, which knows
nothing about AD. This module turns a pattern into values: the choice of mode for each row, graph
coloring, compressed JVPs and reverse sweeps, and the structured map decomposition that keeps a
multistage Jacobian from materializing densely.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np

from ..function.sugar import _mapped_call
from ..ir.expr import (
  Expr,
  ExprOp,
  is_map,
  _index_values,
  concat,
  gather,
  pack,
  _scatter_zero,
  to_dense,
  values as stored_values,
)
from ..passes.expr import cse, simplify, simplify_cse_fixpoint
from .derivatives import forward_jacobian, gradient
from .calls import _call_jvp_many_const_function, _call_sweeps_function, _pack_jvp_maps, map_window, sweeps
from .forward import _pushforward, jvp_many
from .reverse import reverse_agrees, sweep_vjp
from .sparsity import (
  _callee_mask,
  _wrt_input,
  _depends_on,
  _incidence,
  _mask_sparsity,
  _stored_slots,
  _symmetrize_sparsity,
  column_coloring,
  jacobian_sparsity,
  star_coloring,
)
from ..ir.types import SparsityPattern, stored_indices


Triangle = Literal["full", "lower", "upper"]
_TRIANGLES: tuple[Triangle, ...] = ("full", "lower", "upper")


def _validate_triangle(triangle: object) -> Triangle:
  """Validate and type-narrow a sparse-Hessian layout selection."""
  if not isinstance(triangle, str) or triangle not in _TRIANGLES:
    raise ValueError(f"triangle must be one of {_TRIANGLES}, got {triangle!r}")
  return triangle


Mode = Literal["auto", "forward", "reverse"]
_MODES: tuple[Mode, ...] = ("auto", "forward", "reverse")


def _validate_mode(mode: object) -> Mode:
  """Validate and type-narrow the differentiation mode of a Jacobian."""
  if not isinstance(mode, str) or mode not in _MODES:
    raise ValueError(f"mode must be one of {_MODES}, got {mode!r}")
  return mode


@dataclass(frozen=True, slots=True)
class _Compact:
  """Compact derivative values in the coordinate order of ``sparsity``, before they become a sparse leaf.

  ``coloring_width`` is the number of forward directions and reverse sweeps the values were
  computed from, or ``None`` when they did not come from a coloring. A result of a single batch also
  keeps that compressed batch and its recovery indices, so selecting a triangle or reordering gathers from it directly.
  """

  sparsity: SparsityPattern
  values: Expr
  coloring_width: int | None = None
  _compressed: Expr | None = field(default=None, compare=False, repr=False)
  _recovery: np.ndarray | None = field(default=None, compare=False, repr=False)

  def _select(self, keep: np.ndarray, sparsity: SparsityPattern) -> _Compact:
    """The entries at ``keep``, in that order, gathered straight from the compressed batch when there is one."""
    source = self._compressed if self._compressed is not None else self.values
    recovery = self._recovery[keep] if self._recovery is not None else keep
    return _Compact(sparsity, simplify_cse_fixpoint(gather(source, recovery)), self.coloring_width, source, recovery)

  def triangle(self, triangle: Triangle) -> _Compact:
    """Select one triangle from a symmetric sparse matrix without rebuilding its compressed batch."""
    triangle = _validate_triangle(triangle)
    if triangle == "full":
      return self
    if self.sparsity.shape[0] != self.sparsity.shape[1]:
      raise ValueError(f"triangle selection requires a square sparsity pattern, got {self.sparsity.shape}")
    rows = np.asarray(self.sparsity.rows, dtype=np.int64)
    cols = np.asarray(self.sparsity.cols, dtype=np.int64)
    keep = np.flatnonzero(rows >= cols if triangle == "lower" else rows <= cols)
    return self._select(keep, SparsityPattern(self.sparsity.shape, tuple(map(int, rows[keep])), tuple(map(int, cols[keep]))))

  def leaf(self) -> Expr:
    """The values as a sparse tensor over the canonical pattern."""
    logical_size = self.sparsity.shape[0] * self.sparsity.shape[1]
    if logical_size > np.iinfo(np.int64).max:
      raise ValueError(f"sparse derivative logical size {logical_size} exceeds int64; see #447")
    pattern, order = self.sparsity.canonicalize()
    values = self.values
    if order != tuple(range(len(order))):
      source = self._compressed if self._compressed is not None else self.values
      indices = np.asarray(order, dtype=np.int64)
      recovery = self._recovery[indices] if self._recovery is not None else indices
      values = simplify_cse_fixpoint(gather(source, recovery))
    return pack(values, pattern, shape=pattern.shape)


def jacobian(expr: Expr, wrt: Expr, *, mode: Mode = "auto") -> Expr:
  """Dense Jacobian ``d expr / d wrt``, shape ``(expr.size, wrt.size)``.

  ``wrt`` must be an independent input from ``sc.sym`` or a Function declaration.
  Column ``j`` is the derivative with respect to ``wrt[j]``. Forward mode computes the columns in one batched pass.
  With fewer than a sixteenth as many outputs as inputs, the entries are those of ``sparse_jacobian``, which chooses a
  mode for each row. Like ``gradient``, they can then overflow on very large
  intermediate factors. ``mode="forward"`` or ``mode="reverse"`` computes every row in that mode instead.
  """
  wrt = _wrt_input(wrt)
  mode = _validate_mode(mode)
  # The single forward batch is cheaper than the estimate says, so sweeps must need fewer than a quarter of its passes.
  if mode == "auto" and (4 * expr.type.storage_size >= _passes(0, wrt.type.storage_size) or not reverse_agrees((expr,))):
    mode = "forward"
  if mode != "forward" and expr.type.dtype.is_floating and wrt.type.dtype.is_floating:
    return simplify_cse_fixpoint(to_dense(sparse_jacobian(expr, wrt, mode=mode)))
  return forward_jacobian(expr, wrt)


def sparse_jacobian_reference(expr: Expr, wrt: Expr) -> Expr:
  """Reference sparse Jacobian path: build the dense Jacobian in forward mode and keep its structural nonzeros.

  ``wrt`` must be an independent input from ``sc.sym`` or a Function declaration.
  """

  sparsity = jacobian_sparsity(expr, wrt)
  dense = forward_jacobian(expr, wrt)
  flat = np.asarray(sparsity.rows, dtype=np.int64) * wrt.size + np.asarray(sparsity.cols, dtype=np.int64)
  return _Compact(sparsity, gather(dense, flat)).leaf()


def sparse_jacobian_colored(expr: Expr, wrt: Expr) -> Expr:
  """Sparse Jacobian from graph-colored forward directions and reverse sweeps over the whole pattern.

  ``wrt`` must be an independent input from ``sc.sym`` or a Function declaration.
  """
  return _colored(expr, wrt).leaf()


def _colored(expr: Expr, wrt: Expr, mode: Mode = "auto") -> _Compact:
  """Compact Jacobian over the whole pattern, each row in the mode ``_plan`` gives it."""
  wrt = _wrt_input(wrt)
  expr = cse(expr)
  sparsity = jacobian_sparsity(expr, wrt)
  rows, cols = np.asarray(sparsity.rows, dtype=np.int64), np.asarray(sparsity.cols, dtype=np.int64)
  row_slots, col_slots = _stored_slots(expr.type, rows), _stored_slots(wrt.type, cols)
  width = wrt.type.storage_size
  plan = _plan((_pattern((expr.type.storage_size, width), row_slots, col_slots),), expr, mode)
  (colors,) = plan.colors
  if not len(plan.seeds):
    return _sparse_jacobian_colored(expr, wrt, sparsity, colors)
  sweep = plan.sweep_of[row_slots]
  swept = np.flatnonzero(sweep >= 0)
  (adjoints,) = sweeps(expr, (wrt,), plan.seeds, sweep_vjp)
  recovery = sweep[swept] * width + col_slots[swept]
  values = simplify_cse_fixpoint(gather(adjoints, recovery))
  if len(swept) == sparsity.nnz:
    return _Compact(sparsity, values, plan.directions, adjoints, recovery)
  pushed = np.flatnonzero(sweep < 0)
  rest = _sparse_jacobian_colored(expr, wrt, _pattern(sparsity.shape, rows[pushed], cols[pushed]), colors)
  order = np.concatenate((pushed, swept))
  return _Compact(_pattern(sparsity.shape, rows[order], cols[order]), concat([rest.values, values]), plan.directions)


def _pattern(shape: tuple[int, int], rows: np.ndarray, cols: np.ndarray) -> SparsityPattern:
  return SparsityPattern(shape, tuple(map(int, rows)), tuple(map(int, cols)))


@dataclass(frozen=True, slots=True)
class _Plan:
  """The mode of every row of a Jacobian.

  Reverse sweep ``k`` seeds the stored output entries that ``seeds[k]`` selects. Forward mode computes the other
  rows, with the column coloring ``colors[b]`` for block ``b``.
  """

  seeds: np.ndarray
  colors: tuple[tuple[int, ...], ...]

  @property
  def sweep_of(self) -> np.ndarray:
    """The sweep that seeds each stored output entry, or ``-1`` for a row forward mode computes."""
    return np.where(self.seeds.any(axis=0), self.seeds.argmax(axis=0), -1) if len(self.seeds) else np.full(self.seeds.shape[1], -1)

  @property
  def directions(self) -> int:
    return len(self.seeds) + sum(_color_count(colors) for colors in self.colors)

  @property
  def passes(self) -> int:
    return _passes(len(self.seeds), self.directions - len(self.seeds))


# A forward direction is cheaper than a reverse sweep: a batch shares the primal work and its loops vectorize, while
# sweeps run one after another. Four to one is an estimate that holds for every target, because differentiation may not
# read the target. It equals the vector width that lowering assumes when the C compiler chooses the lanes.
_DIRECTIONS_PER_SWEEP = 4


def _passes(nsweeps: Any, directions: Any) -> Any:
  """The estimated passes over the graph of these reverse sweeps and forward directions, given as counts or arrays of them."""
  return nsweeps - (-directions // _DIRECTIONS_PER_SWEEP)


def _color_count(colors: tuple[int, ...]) -> int:
  return max(colors, default=-1) + 1


def _plan(blocks: Sequence[SparsityPattern], result: Expr, mode: Mode) -> _Plan:
  """Choose the mode of each row of ``result``'s Jacobian, whose columns are split into ``blocks`` that forward mode seeds apart.

  The cost is the number of passes over the graph. Long rows are what forces many column colors, so the candidates
  are the longest rows in reverse and the rest forward. Counts that bound both colorings from below pick one
  candidate, and its actual colorings must need fewer passes than forward mode alone. ``reverse_agrees`` alone
  decides whether reverse mode may be used at all. A ``mode`` other than ``"auto"`` skips both questions.
  """
  size = blocks[0].shape[0]
  coordinates = [(np.asarray(block.rows, dtype=np.int64), np.asarray(block.cols, dtype=np.int64)) for block in blocks]
  offsets = np.cumsum([0, *(block.shape[1] for block in blocks)])
  rows = np.concatenate([own for own, _ in coordinates])
  cols = np.concatenate([own + offset for (_, own), offset in zip(coordinates, offsets[:-1], strict=True)])

  def split(reverse: np.ndarray) -> _Plan:
    colors = []
    for block, (own_rows, own_cols) in zip(blocks, coordinates, strict=True):
      keep = ~reverse[own_rows]
      colors.append(column_coloring(_pattern(block.shape, own_rows[keep], own_cols[keep])) if keep.any() else ())
    active = np.flatnonzero(reverse)
    keep = reverse[rows]
    sweep = np.asarray(column_coloring(_pattern((int(offsets[-1]), len(active)), cols[keep], np.searchsorted(active, rows[keep]))), dtype=np.int64)
    seeds = np.zeros((int(sweep.max(initial=-1)) + 1, size), dtype=bool)
    seeds[sweep, active] = True
    return _Plan(seeds, tuple(colors))

  lengths = np.stack([np.bincount(own, minlength=size) for own, _ in coordinates])
  forward = np.zeros(size, dtype=bool)
  if mode != "auto":
    return split(lengths.sum(axis=0) > 0 if mode == "reverse" else forward)
  order = np.argsort(-lengths.sum(axis=0), kind="stable")
  rank = np.empty(size, dtype=np.int64)
  rank[order] = np.arange(size)
  # Entry k bounds the passes with the first k rows of ``order`` in reverse. A block needs a color for each entry
  # of its longest forward row, and a column a sweep for each of its entries in reverse.
  longest = np.zeros((len(blocks), size + 1), dtype=np.int64)
  longest[:, :size] = np.maximum.accumulate(lengths[:, order[::-1]], axis=1)[:, ::-1]
  by_column = np.lexsort((rank[rows], cols))
  _, starts, counts = np.unique(cols[by_column], return_index=True, return_counts=True)
  shared = np.zeros(size + 1, dtype=np.int64)
  np.maximum.at(shared, rank[rows[by_column]] + 1, np.arange(1, rows.size + 1) - np.repeat(starts, counts))
  bound = _passes(np.maximum.accumulate(shared), longest.sum(axis=0))
  best = int(np.argmin(bound))
  if not best or not reverse_agrees((result,)):
    return split(forward)
  mixed = split(rank < best)
  # A dense pattern is slow to color, so compare with its bound first.
  if mixed.passes < bound[0] or mixed.passes < (alone := split(forward)).passes:
    return mixed
  return alone


def _sparse_jacobian_colored(
  expr: Expr,
  wrt: Expr,
  sparsity: SparsityPattern,
  colors: tuple[int, ...],
  recovery_indices: np.ndarray | None = None,
) -> _Compact:
  """Build compact values from a coloring and an optional compressed-row recovery table."""
  if sparsity.nnz == 0:
    return _Compact(sparsity, Expr.const(np.zeros((0,), dtype=expr.type.dtype.numpy()), dtype=expr.type.dtype), 0)
  ncolors = _color_count(colors)
  seeds = np.zeros((ncolors, wrt.type.storage_size), dtype=wrt.type.dtype.numpy())
  for col, color in enumerate(colors):
    seeds[color, col] = 1.0
  seed_expr = Expr.const(seeds.reshape((ncolors, *wrt.type.storage_shape)), dtype=wrt.type.dtype)
  if wrt.type.pattern is not None:
    seed_expr = pack(seed_expr, wrt.type.pattern, shape=(ncolors, *wrt.shape))
  compressed = stored_values(jvp_many(expr, wrt, seed_expr)).reshape((ncolors, expr.type.storage_size)).T
  rows = np.asarray(sparsity.rows, dtype=np.int64)
  cols = np.asarray(sparsity.cols, dtype=np.int64)
  if recovery_indices is None:
    rows = _stored_slots(expr.type, rows)
    cols = _stored_slots(wrt.type, cols)
    flat = rows * ncolors + np.asarray([colors[int(col)] for col in cols], dtype=np.int64)
  else:
    flat = recovery_indices
  return _Compact(sparsity, simplify_cse_fixpoint(gather(compressed, flat)), ncolors, compressed, flat)


def _star_recovery_indices(sparsity: SparsityPattern, colors: tuple[int, ...]) -> np.ndarray:
  """Build constant compressed-row indices for recovering a symmetric pattern by star coloring."""
  if sparsity.shape[0] != sparsity.shape[1]:
    raise ValueError(f"star recovery requires a square sparsity pattern, got {sparsity.shape}")
  if len(colors) != sparsity.shape[1]:
    raise ValueError(f"star recovery colors have length {len(colors)}, expected {sparsity.shape[1]}")
  ncolors = _color_count(colors)
  neighbors = [set() for _ in range(sparsity.shape[0])]
  for row, col in zip(sparsity.rows, sparsity.cols, strict=True):
    if row != col:
      neighbors[row].add(col)
      neighbors[col].add(row)
  repeated: set[tuple[int, int]] = set()
  seen: set[int] = set()
  for row, adjacent in enumerate(neighbors):
    seen.clear()
    for col in adjacent:
      color = colors[col]
      if color in seen:
        repeated.add((row, color))
      seen.add(color)
  del neighbors

  flat: list[int] = []
  for row, col in zip(sparsity.rows, sparsity.cols, strict=True):
    if row != col and (row, colors[col]) in repeated:
      if (col, colors[row]) in repeated:
        raise ValueError(f"star coloring cannot recover Hessian entry ({row}, {col})")
      row, col = col, row
    flat.append(row * ncolors + colors[col])
  return np.asarray(flat, dtype=np.int64)


def sparse_jacobian(expr: Expr, wrt: Expr, *, mode: Mode = "auto") -> Expr:
  """Sparse Jacobian: a sparse tensor of shape ``(expr.size, wrt.size)`` storing only its structural nonzeros.

  ``wrt`` must be an independent input from ``sc.sym`` or a Function declaration.
  Takes the structured path when ``expr`` is a mapped loop (or a concatenation of them) over
  ``wrt`` or a constant gather of it. It colors the callee's small local pattern instead of the
  whole matrix, so the cost tracks the callee rather than the iteration count. Otherwise falls back
  to coloring the global pattern.

  Either way, long rows are computed in reverse mode when that takes fewer passes over the graph and
  gives the same derivative. Like ``gradient``, these rows can overflow on very large intermediate
  factors where ``jvp`` stays finite. ``mode="forward"`` or ``mode="reverse"`` computes every row in
  that mode instead.
  """
  return _sparse_jacobian(expr, wrt, mode=mode).leaf()


def _sparse_jacobian(expr: Expr, wrt: Expr, *, mode: Mode = "auto") -> _Compact:
  wrt = _wrt_input(wrt)
  mode = _validate_mode(mode)
  if not wrt.type.dtype.is_floating:
    raise TypeError("integer and boolean values have no tangent")
  structured = _sparse_jacobian_structured(expr, wrt, mode)
  if structured is not None:
    return structured
  return _colored(expr, wrt, mode)


def _sparse_jacobian_structured(expr: Expr, wrt: Expr, mode: Mode) -> _Compact | None:
  """Try to compute the compact sparse Jacobian by splitting along axis 0 and routing every
  rank-1 mapped loop through ``_sparse_jacobian_vmap``.

  Returns ``None`` if the expression's structure prevents this decomposition (any non-map piece
  that itself depends on ``wrt`` would force the fallback, which we handle by mixing the
  structured per-piece path with the global-colored path for the rest).
  """

  pieces = _split_axis0_pieces(expr)
  if pieces is None or not any(is_map(piece) for piece, _ in pieces):
    return None

  global_rows: list[int] = []
  global_cols: list[int] = []
  global_values: list[Expr] = []
  coloring_width = 0
  for piece, row_offset in pieces:
    if is_map(piece):
      sj = _sparse_jacobian_vmap(piece, wrt, mode)
    else:
      sj = _colored(piece, wrt, mode)
    if sj.coloring_width is not None:
      coloring_width += sj.coloring_width
    nnz_piece = sj.sparsity.nnz
    if nnz_piece == 0:
      continue
    global_rows.extend(r + row_offset for r in sj.sparsity.rows)
    global_cols.extend(sj.sparsity.cols)
    global_values.append(sj.values)
  sparsity = SparsityPattern((expr.size, wrt.size), tuple(global_rows), tuple(global_cols))
  if sparsity.nnz == 0:
    return _Compact(sparsity, Expr.const(np.zeros((0,), dtype=expr.type.dtype.numpy()), dtype=expr.type.dtype), coloring_width)
  # Flatten piece values that are themselves axis-0 CONCATs so their producers write straight
  # into the single output concat instead of materializing an intermediate nnz-sized buffer.
  flat = [a for v in global_values for a in (v.args if v.op == ExprOp.CONCAT and v.attrs.get("axis", 0) == 0 else (v,))]
  values = flat[0] if len(flat) == 1 else concat(flat, axis=0)
  return _Compact(sparsity, simplify_cse_fixpoint(values), coloring_width)


def _split_axis0_pieces(expr: Expr) -> list[tuple[Expr, int]] | None:
  """Split ``expr`` into a list of ``(piece, row_offset)`` along axis 0.

  Reshapes preserve flat row order, including the leading-axis wrappers of typed maps.
  Split their rank-1 producers and axis-0 concatenations; return ``None`` for other layouts.
  """

  while expr.op == ExprOp.RESHAPE:
    expr = expr.args[0]
  if len(expr.shape) != 1:
    return None
  if expr.op != ExprOp.CONCAT:
    return [(expr, 0)]
  if expr.attrs.get("axis", 0) != 0:
    return None
  pieces: list[tuple[Expr, int]] = []
  offset = 0
  for arg in expr.args:
    nested = _split_axis0_pieces(arg)
    if nested is None:
      return None
    pieces.extend((piece, offset + relative) for piece, relative in nested)
    offset += arg.size
  return pieces


def _sparse_jacobian_vmap(vmap_expr: Expr, wrt: Expr, mode: Mode) -> _Compact:
  """Compute compact sparse Jacobian of a rank-1 mapped loop w.r.t. ``wrt`` using per-formal
  local coloring, with the const-seed JVPs and reverse sweeps wrapped in maps.

  Falls back to ``sparse_jacobian_colored`` if any formal's actual outer tensor depends on
  ``wrt`` through computation rather than being ``wrt`` itself or a constant gather of it.
  """

  callee = vmap_expr.attrs["callee"]
  output_idx = vmap_expr.attrs["output"]
  length = vmap_expr.attrs["length"]
  starts = vmap_expr.attrs["starts"]
  strides = vmap_expr.attrs["strides"]
  slice_size = callee.results[output_idx].type.storage_size

  global_sparsity = jacobian_sparsity(vmap_expr, wrt)
  if global_sparsity.nnz == 0 or length == 0:
    return _Compact(global_sparsity, Expr.const(np.zeros((global_sparsity.nnz,), dtype=vmap_expr.type.dtype.numpy()), dtype=vmap_expr.type.dtype), 0)

  dep_memo: dict[tuple[int, int], bool] = {}
  direct_formals: dict[int, np.ndarray] = {}
  for f_idx, actual in enumerate(vmap_expr.args):
    while actual.op == ExprOp.RESHAPE:
      actual = actual.args[0]
    source = actual.args[0] if actual.op == ExprOp.GATHER else actual
    while source.op == ExprOp.RESHAPE:
      source = source.args[0]
    if source.id == wrt.id:
      if actual.op == ExprOp.GATHER:
        if actual.args[1].value is None:
          return _colored(vmap_expr, wrt, mode)
        indices = _index_values(actual).reshape(-1)
        if np.any(indices < 0):
          return _colored(vmap_expr, wrt, mode)
        direct_formals[f_idx] = indices
      else:
        direct_formals[f_idx] = np.arange(actual.size)
    elif _depends_on(actual, wrt, dep_memo):
      # Indirect dependency would require a chain-rule through actual_outer; fall back.
      return _colored(vmap_expr, wrt, mode)

  rows_arr = np.asarray(global_sparsity.rows, dtype=np.int64)
  cols_arr = np.asarray(global_sparsity.cols, dtype=np.int64)
  nnz = global_sparsity.nnz
  global_coordinates = rows_arr * wrt.size + cols_arr

  out = callee.results[output_idx]
  masks = {}
  for f_idx in direct_formals:
    mask = _callee_mask(callee, output_idx, f_idx, {})
    formal = callee.inputs[f_idx]
    if out.type.pattern is not None or formal.type.pattern is not None:
      mask = _incidence((slice_size, formal.type.storage_size), _stored_slots(out.type, mask.row), _stored_slots(formal.type, mask.col))
    if mask.nnz:
      masks[f_idx] = mask
  if not masks:
    return _Compact(global_sparsity, Expr.const(np.zeros((nnz,), dtype=vmap_expr.type.dtype.numpy()), dtype=vmap_expr.type.dtype), 0)
  mapped_pieces: list[tuple[Expr, np.ndarray, np.ndarray]] = []  # (mapped helper, its flat indices, nnz slots they cover)

  def add(f_idx: int, mapped: Expr, local_rows: np.ndarray, local_cols: np.ndarray, position: np.ndarray, width: int) -> None:
    """Record that entry ``position`` of each stage of ``mapped``, ``width`` long, is the local entry at the same index."""
    iterations = np.repeat(np.arange(length), len(local_rows))
    local_rows, local_cols, position = (np.tile(part, length) for part in (local_rows, local_cols, position))
    columns = direct_formals[f_idx][starts[f_idx] + iterations * strides[f_idx] + local_cols]
    coordinates = (iterations * slice_size + local_rows) * wrt.size + columns
    slots = np.searchsorted(global_coordinates, coordinates)
    valid = np.flatnonzero(slots < nnz)
    valid = valid[global_coordinates[slots[valid]] == coordinates[valid]]
    valid = valid[np.argsort(slots[valid], kind="stable")]
    if valid.size:
      mapped_pieces.append((mapped, iterations[valid] * width + position[valid], slots[valid]))

  plan = _plan([_mask_sparsity(mask) for mask in masks.values()], vmap_expr, mode)
  if len(plan.seeds):
    fn, arg_indices = _call_sweeps_function(callee, output_idx, tuple(masks), plan.seeds, pullback=sweep_vjp)
    specs = [map_window(vmap_expr, i) for i in arg_indices]
    for position, (f_idx, mask) in enumerate(masks.items()):
      sweep = plan.sweep_of[mask.row]
      swept = sweep >= 0
      if swept.any():
        size = callee.inputs[f_idx].type.storage_size
        add(
          f_idx,
          _mapped_call(fn, length, specs, position),
          mask.row[swept],
          mask.col[swept],
          sweep[swept] * size + mask.col[swept],
          len(plan.seeds) * size,
        )
  for (f_idx, mask), local_colors in zip(masks.items(), plan.colors, strict=True):
    if not local_colors:
      continue
    formal = callee.inputs[f_idx]
    c_f = _color_count(local_colors)
    seed_f = np.zeros((c_f, formal.type.storage_size), dtype=formal.type.dtype.numpy())
    for j, c in enumerate(local_colors):
      seed_f[c, j] = 1.0
    seed_f_shaped = seed_f.reshape((c_f, *formal.type.storage_shape))
    inner_fn, arg_indices, active = _call_jvp_many_const_function(callee, output_idx, f_idx, seed_f_shaped, pushforward=_pushforward)
    active_count = len(active)
    if active_count == 0:
      continue
    primal_specs = [map_window(vmap_expr, i) for i in arg_indices]
    active_to_pos = {c: i for i, c in enumerate(active)}
    pushed = plan.sweep_of[mask.row] < 0
    local_rows, local_cols = mask.row[pushed], mask.col[pushed]
    pos_at = np.asarray([active_to_pos[local_colors[int(col)]] for col in local_cols], dtype=np.int64)
    add(f_idx, _mapped_call(inner_fn, length, primal_specs), local_rows, local_cols, pos_at * slice_size + local_rows, active_count * slice_size)

  if not mapped_pieces:
    return _Compact(global_sparsity, Expr.const(np.zeros((nnz,), dtype=vmap_expr.type.dtype.numpy()), dtype=vmap_expr.type.dtype), plan.directions)
  # One mapped call for every helper that reads the stage, so its forward pass runs once. A constant tangent has none to share.
  maps = [mapped for mapped, _, _ in mapped_pieces if mapped.args]
  packed = _pack_jvp_maps(callee, maps, separate_results=True)
  pieces = [(gather(packed.get(mapped, mapped), indices), slots) for mapped, indices, slots in mapped_pieces]
  perm = np.concatenate([idx for _, idx in pieces])
  if perm.size == nnz and np.bincount(perm, minlength=nnz).max() == 1:
    # Piece supports exactly partition the nnz (verified: every slot covered exactly once), so
    # instead of scattering each piece into a full-nnz buffer and summing, emit the gathered
    # values back to back and permute the pattern to match — no full-nnz temporaries at all.
    values = pieces[0][0] if len(pieces) == 1 else concat([g for g, _ in pieces], axis=0)
    permuted = SparsityPattern(global_sparsity.shape, tuple(int(r) for r in rows_arr[perm]), tuple(int(c) for c in cols_arr[perm]))
    return _Compact(permuted, values, plan.directions)
  values = None
  for gathered, contrib_idx in pieces:
    piece_values = gathered if np.array_equal(contrib_idx, np.arange(nnz)) else _scatter_zero(gathered, contrib_idx, (nnz,))
    values = piece_values if values is None else values + piece_values
  assert values is not None
  return _Compact(global_sparsity, values, plan.directions)


def sparse_hessian(expr: Expr, wrt: Expr, *, triangle: Triangle = "full") -> Expr:
  """Sparse Hessian of a scalar expression, a sparse tensor of shape ``(wrt.size, wrt.size)``.

  ``wrt`` must be an independent input from ``sc.sym`` or a Function declaration. ``triangle``
  selects the entries stored: ``"full"`` keeps the whole symmetric pattern, ``"lower"`` and
  ``"upper"`` keep one triangle with the diagonal. All of them come from one star-colored JVP batch.
  """
  return _sparse_hessian(expr, wrt, triangle=triangle).leaf()


def _sparse_hessian(expr: Expr, wrt: Expr, *, triangle: Triangle = "full") -> _Compact:
  triangle = _validate_triangle(triangle)
  if expr.size != 1:
    raise ValueError("sparse_hessian expects a scalar expression")
  wrt = _wrt_input(wrt)
  if wrt.type.pattern is not None:
    grad = stored_values(gradient(expr, wrt))
    relation = jacobian_sparsity(grad, wrt)
    compact = _symmetrize_sparsity(
      SparsityPattern((grad.size, wrt.type.storage_size), relation.rows, tuple(map(int, _stored_slots(wrt.type, np.asarray(relation.cols)))))
    )
    entries = stored_indices(wrt.type)
    cols = tuple(map(int, entries[np.asarray(compact.cols, dtype=np.int64)]))
    relation = SparsityPattern((grad.size, wrt.size), compact.rows, cols)
    result = _sparse_jacobian_colored(grad, wrt, relation, column_coloring(compact))
    rows = entries[np.asarray(compact.rows, dtype=np.int64)]
    sparsity = SparsityPattern((wrt.size, wrt.size), tuple(map(int, rows)), cols)
    return replace(result, sparsity=sparsity).triangle(triangle)
  gradient_expr = cse(simplify(gradient(expr, wrt).reshape((wrt.size,))))
  sparsity = _symmetrize_sparsity(jacobian_sparsity(gradient_expr, wrt))
  colors = star_coloring(sparsity)
  recovery = _star_recovery_indices(sparsity, colors)
  return _sparse_jacobian_colored(gradient_expr, wrt, sparsity, colors, recovery).triangle(triangle)
