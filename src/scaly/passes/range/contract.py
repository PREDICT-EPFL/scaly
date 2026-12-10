"""Stored-entry contraction regions and ordered runtime scatters for Range IR."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ...ir.expr import Expr, ExprOp
from ...ir.program import ProgramOp
from ...ir.range import AxisType, Compressed, Dense, RangeNode, alu, const, index, param, reduce, scatter_add, sparse_contract, store, table
from ...ir.types import CanonicalPattern, dtypes
from .symbolic import box_of, flat, from_box, static, unflat

if TYPE_CHECKING:
  from .rangeify import Build, Coords, Reads, _Rangeify


def _batch(coords: Coords, shape: Sequence[int]) -> Coords:
  return tuple(const(0) if n == 1 else c for c, n in zip(coords[-len(shape) :] if shape else (), shape, strict=True))


def _at(data: Sequence[int] | np.ndarray, position: RangeNode) -> RangeNode:
  return index(table(np.asarray(data, dtype=np.int64)), position)


def _groups(major: np.ndarray, queries: np.ndarray) -> tuple[tuple[int, ...], np.ndarray]:
  active, counts = np.unique(major, return_counts=True)
  ptr = np.r_[0, np.cumsum(counts), len(major)]
  found = np.searchsorted(active, queries)
  present = np.isin(queries, active)
  return tuple(map(int, ptr)), np.where(present, found, len(active))


def sparse_product(self: _Rangeify, node: Expr, coords: Coords) -> tuple[Reads, Build]:
  """Plan a product, with tables shared by every batch."""
  x, y = node.args[:2]
  x_sparse, y_sparse = x.type.pattern is not None, y.type.pattern is not None
  if len(node.args) == 2 and x_sparse != y_sparse:
    dense = y if x_sparse else x
    if dense.op in (ExprOp.TRANSPOSE, ExprOp.RESHAPE, ExprOp.SLICE):
      batch, row, col = _dot_coordinates(node, coords)
      major = row if x_sparse else col
      limit = node.type.pattern.nnz if node.type.pattern is not None else x.shape[-2] if x_sparse else y.shape[-1]
      if static(major) and math.prod(box_of((major,))[1]) <= limit:
        ac, bc, k = _dot_operands(self, node, batch, row, col)

        def dot(v: list) -> RangeNode:
          a = v[0](ac) if x_sparse else v[0]
          b = v[1](bc) if y_sparse else v[1]
          return reduce("add", alu(ProgramOp.MUL, a, b), (k,))

        return [(x, None if x_sparse else ac), (y, None if y_sparse else bc)], dot

  def build(readers: list) -> RangeNode:
    if x.type.pattern is not None and y.type.pattern is not None:
      product = _sampled(self, node, readers) if "sampled" in node.attrs else _gustavson(self, node, readers)
    else:
      product = _dot(self, node, readers)
    stored = coords if node.type.pattern is None else self.lookup(node, coords)[0]
    return index(product, self.position(node, stored))

  return [(arg, None) for arg in node.args], build


def _gustavson(self: _Rangeify, node: Expr, read: list) -> RangeNode:
  a, b = node.args
  pa, pb, pc = a.type.pattern, b.type.pattern, node.type.pattern
  assert pa is not None and pb is not None and pc is not None
  logical = np.asarray(pc.rows, dtype=np.int64) * pc.shape[1] + np.asarray(pc.cols, dtype=np.int64)
  plan = SparseProductPlan.build(pa, pb, logical, np.arange(pc.nnz))
  batch = tuple(self.range(Dense(n)) for n in node.shape[:-2])
  column = self.range(Dense(len(plan.output_ptr) - 1))
  outer = (*batch, column)
  entry = self.range(Compressed(tuple(map(int, plan.output_ptr))), column)
  right = self.range(Compressed(tuple(map(int, plan.right_ptr))), column)
  left_ptr, group = _groups(np.asarray(pa.cols)[plan.left_slots], np.asarray(pb.rows)[plan.right_slots])
  left = self.range(Compressed(left_ptr), _at(group, right))
  work = param(self.private(), max(pa.shape[0], 1), node.type.dtype, "private")
  clear = store(work, _at(plan.output_rows, entry), const(0, node.type.dtype), (*outer, entry))
  row = _at(plan.left_rows, left)
  av = read[0]((*_batch(batch, a.shape[:-2]), _at(plan.left_slots, left)))
  bv = read[1]((*_batch(batch, b.shape[:-2]), _at(plan.right_slots, right)))
  update = store(clear, row, alu(ProgramOp.ADD, index(clear, row), alu(ProgramOp.MUL, av, bv)), (*outer, right, left))
  dest = param(self.private(), max(node.type.storage_size, 1), node.type.dtype, "private")
  at = flat(batch, node.shape[:-2]) * pc.nnz + _at(plan.output_writes, entry)
  write = store(dest, at, index(update, _at(plan.output_rows, entry)), (*outer, entry))
  return sparse_contract((clear, update, write), outer=len(outer), result=2)


def _dot_coordinates(node: Expr, coords: Coords) -> tuple[Coords, RangeNode, RangeNode]:
  a, b = node.args[:2]
  rank = len(node.shape) - (len(a.shape) > 1) - (len(b.shape) > 1)
  batch, rest = coords[:rank], iter(coords[rank:])
  row = next(rest) if len(a.shape) > 1 else const(0)
  col = next(rest) if len(b.shape) > 1 else const(0)
  return batch, row, col


def _dot_operands(self: _Rangeify, node: Expr, batch: Coords, row: RangeNode, col: RangeNode) -> tuple[Coords, Coords, RangeNode]:
  a, b = node.args[:2]
  sparse = a if a.type.pattern is not None else b if b.type.pattern is not None else None
  if sparse is None:
    k = self.range(Dense(a.shape[-1]), axis_type=AxisType.REDUCE)
    ac = (*_batch(batch, a.shape[:-2]), *((row,) if len(a.shape) > 1 else ()), k)
    bc = (*_batch(batch, b.shape[:-2]), k, *((col,) if len(b.shape) > 1 else ()))
  else:
    pattern = sparse.type.pattern
    assert pattern is not None
    is_left = sparse is a
    major, minor = (pattern.rows, pattern.cols) if is_left else (pattern.cols, pattern.rows)
    order = np.lexsort((minor, major))
    free, (positions,) = self.tabulate((row if is_left else col,), "a sparse contraction row")
    ptr, group = _groups(np.asarray(major)[order], positions)
    k = self.range(Compressed(ptr), from_box(group, free), axis_type=AxisType.REDUCE)
    slot, inner = _at(order, k), _at(np.asarray(minor)[order], k)
    ac = (*_batch(batch, a.shape[:-2]), slot) if is_left else (*_batch(batch, a.shape[:-2]), *((row,) if len(a.shape) > 1 else ()), inner)
    bc = (*_batch(batch, b.shape[:-2]), inner, *((col,) if len(b.shape) > 1 else ())) if is_left else (*_batch(batch, b.shape[:-2]), slot)
  return ac, bc, k


def _dot(self: _Rangeify, node: Expr, read: list) -> RangeNode:
  loops = self.fresh(node)
  ac, bc, k = _dot_operands(self, node, *_dot_coordinates(node, self.densify(node, loops)))
  value = alu(ProgramOp.MUL, read[0](ac), read[1](bc))
  if len(read) > 2:
    keep = alu(ProgramOp.AND, read[2](ac), read[3](bc))
    value = alu(ProgramOp.SELECT, keep, value, const(0, node.type.dtype))
  dest = param(self.private(), max(node.type.storage_size, 1), node.type.dtype, "private")
  return sparse_contract((store(dest, self.position(node, loops), reduce("add", value, (k,)), loops),))


def _sampled(self: _Rangeify, node: Expr, read: list) -> RangeNode:
  a, b = node.args[:2]
  pa, pb, pc = a.type.pattern, b.type.pattern, node.type.pattern
  assert pa is not None and pb is not None and pc is not None
  rows, counts = np.unique(pc.rows, return_counts=True)
  output_ptr = tuple(map(int, np.r_[0, np.cumsum(counts)]))
  left_ptr, left_group = _groups(np.asarray(pa.rows), rows)
  right_slots = np.lexsort((pb.rows, pb.cols))
  right_ptr, right_group = _groups(np.asarray(pb.cols)[right_slots], np.asarray(pc.cols))
  batch = tuple(self.range(Dense(n)) for n in node.shape[:-2])
  row = self.range(Dense(len(rows)))
  outer = (*batch, row)
  left = self.range(Compressed(left_ptr), _at(left_group, row))
  entry = self.range(Compressed(output_ptr), row)
  right = self.range(Compressed(right_ptr), _at(right_group, entry), axis_type=AxisType.REDUCE)
  slots = param(self.private(), max(pa.shape[1], 1), dtypes.int64, "private")
  active = np.unique(pb.rows)
  initial = self.range(Dense(len(active)))
  initialized = store(slots, _at(active, initial), const(-1), (initial,))
  filled = store(initialized, _at(pa.cols, left), left, (*outer, left))
  bs = _at(right_slots, right)
  slot = index(filled, _at(pb.rows, bs))
  ac = (*_batch(batch, a.shape[:-2]), alu(ProgramOp.MAXIMUM, slot, const(0)))
  bc = (*_batch(batch, b.shape[:-2]), bs)
  keep = slot >= 0
  if len(read) > 2:
    keep = alu(ProgramOp.AND, keep, alu(ProgramOp.AND, read[2](ac), read[3](bc)))
  term = alu(ProgramOp.SELECT, keep, alu(ProgramOp.MUL, read[0](ac), read[1](bc)), const(0, node.type.dtype))
  dest = param(self.private(), max(node.type.storage_size, 1), node.type.dtype, "private")
  write = store(dest, flat(batch, node.shape[:-2]) * pc.nnz + entry, reduce("add", term, (right,)), (*outer, entry))
  cleared = store(filled, _at(pa.cols, left), const(-1), (*outer, left))
  return sparse_contract((filled, write, cleared), outer=len(outer), result=1)


def runtime_scatter(self: _Rangeify, node: Expr, coords: Coords) -> tuple[Reads, Build]:
  """Use one ordered update loop; a ``fill`` update out of bounds writes at position -1, which bufferization drops."""
  base, indices, values = node.args
  axis, mode = node.attrs["axis"], node.attrs["mode"]
  initial = self.range(Dense(base.size))
  ordered = (self.range(Dense(values.size)),) if values.size != 1 else ()
  source = ordered[0] if ordered else const(0)
  after = 1 if axis is None else math.prod(base.shape[axis + 1 :])
  which = source if axis is None else (source // after) % indices.size
  extent = base.size if axis is None else base.shape[axis]
  reads = [(indices, unflat(which, indices.shape)), (values, unflat(source, values.shape))]
  if base.size:
    reads.append((base, unflat(initial, base.shape)))

  def build(v: list) -> RangeNode:
    raw, value = v[:2]
    at = raw if axis is None else ((source // (indices.size * after)) * extent + raw) * after + source % after
    if mode == "fill":
      at = alu(ProgramOp.SELECT, alu(ProgramOp.AND, raw >= 0, raw < extent), at, const(-1))
    old = v[2] if base.size else const(0, node.type.dtype)
    dest = param(self.private(), max(base.size, 1), node.type.dtype, "private")
    initialized = store(dest, initial, old, (initial,))
    updated = store(initialized, at, value, ordered)
    result = scatter_add(initialized, updated, combine=node.attrs["combine"], mode=mode, in_place=node in self.links)
    return index(result, self.position(node, coords))

  return reads, build


@dataclass(frozen=True)
class SparseProductPlan:
  """Compressed column traversals, with no table of scalar multiplication pairs."""

  left_slots: np.ndarray
  left_rows: np.ndarray
  right_slots: np.ndarray
  right_ptr: np.ndarray
  output_ptr: np.ndarray
  output_writes: np.ndarray
  output_rows: np.ndarray

  @staticmethod
  def build(a: CanonicalPattern, b: CanonicalPattern, logical: np.ndarray, writes: np.ndarray) -> SparseProductPlan:
    rows, cols = logical // b.shape[1], logical % b.shape[1]
    order = np.lexsort((rows, cols))
    columns, counts = np.unique(cols[order], return_counts=True)
    output_ptr = np.concatenate(([0], np.cumsum(counts)))
    left_slots = np.lexsort((a.rows, a.cols))
    left_columns = np.unique(np.asarray(a.cols)[left_slots])
    right_slots = np.lexsort((b.rows, b.cols))
    br, bc = np.asarray(b.rows, dtype=np.int64), np.asarray(b.cols, dtype=np.int64)
    right_slots = right_slots[np.isin(br[right_slots], left_columns) & np.isin(bc[right_slots], columns)]
    right_ptr = np.concatenate((np.searchsorted(bc[right_slots], columns), [len(right_slots)]))
    return SparseProductPlan(
      left_slots,
      np.asarray(a.rows, dtype=np.int64)[left_slots],
      right_slots,
      right_ptr,
      output_ptr,
      writes[order],
      rows[order],
    )
