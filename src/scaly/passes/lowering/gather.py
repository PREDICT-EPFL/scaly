"""Lower gathers and scatters using affine indices and residual tables."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ...ir import program as p
from ...ir.expr import _index_values, Expr, ExprOp
from ...ir.program import ProgramNode, ProgramOp, RangeKind
from ...ir.types import dtypes
from ..arith import constant
from .ctx import LowerCtx, lowers, _size_of, _flat_coordinates
from .demand import affine, scattered_values
from .fusion import scatter_targets
from .plans import lower_movement
from .in_place import fused_value, scatter_reuse


def _address(ctx: LowerCtx, node: Expr, k: ProgramNode, *, clamp: bool = False) -> tuple[ProgramNode, ProgramNode]:
  base, index = node.args[:2]
  axis = node.attrs.get("axis")
  if index.value is not None:
    address = ctx.index_at(_index_values(node).reshape(-1), k)
    valid = ProgramNode(
      ProgramOp.AND,
      (
        ProgramNode(ProgramOp.LE, (p.const_int(0), address), dtype=dtypes.bool_),
        ProgramNode(ProgramOp.LT, (address, p.const_int(base.size)), dtype=dtypes.bool_),
      ),
      dtype=dtypes.bool_,
    )
    if clamp:
      lower = ProgramNode(
        ProgramOp.SELECT, (ProgramNode(ProgramOp.LE, (p.const_int(0), address), dtype=dtypes.bool_), address, p.const_int(0)), dtype=dtypes.int64
      )
      address = ProgramNode(
        ProgramOp.SELECT,
        (ProgramNode(ProgramOp.LT, (address, p.const_int(base.size)), dtype=dtypes.bool_), lower, p.const_int(base.size - 1)),
        dtype=dtypes.int64,
      )
    return address, valid
  after = 1 if axis is None else _size_of(base.shape[axis + 1 :])
  position = k if axis is None else p.mod(p.div(k, p.const_int(after)), p.const_int(index.size))
  raw = p.load(p.view(ctx.buf_of(index), [position]))
  bound = base.size if axis is None else base.shape[axis]
  low = ProgramNode(ProgramOp.LE, (p.const_int(0), raw), dtype=dtypes.bool_)
  high = ProgramNode(ProgramOp.LT, (raw, p.const_int(bound)), dtype=dtypes.bool_)
  valid = ProgramNode(ProgramOp.AND, (low, high), dtype=dtypes.bool_)
  if clamp:
    raw = ProgramNode(ProgramOp.SELECT, (low, raw, p.const_int(0)), dtype=dtypes.int64)
    raw = ProgramNode(ProgramOp.SELECT, (high, raw, p.const_int(bound - 1)), dtype=dtypes.int64)
  if axis is not None:
    before = p.div(k, p.const_int(index.size * after))
    raw = p.add(p.mul(p.add(p.mul(before, p.const_int(bound)), raw), p.const_int(after)), p.mod(k, p.const_int(after)))
  return raw, valid


@lowers(ExprOp.GATHER)
def _lower_gather(ctx: LowerCtx, node: Expr) -> None:
  """``out[k] = src[indices[k]]`` over the flat output, the index as arithmetic or a ``static const`` table."""
  if node.args[0].type.pattern is not None:
    lower_movement(ctx, node)
    return
  src = node.args[0]
  if node.args[1].value is None or node.attrs.get("mode") == "fill":
    out = ctx.alloc_tmp(node)
    ranges, (k,) = ctx.nest((node.size,), f"i_{out.attrs['name']}")
    fill = constant(node.attrs.get("fill_value", 0), node.type.dtype)
    if src.size == 0:
      value = fill
    else:
      address, valid = _address(ctx, node, k, clamp=node.attrs.get("mode") == "fill")
      value = p.load(p.view(ctx.buf_of(src), [address]))
      if node.attrs.get("mode") == "fill":
        value = ProgramNode(ProgramOp.SELECT, (valid, value, fill), dtype=node.type.dtype)
    ctx.emit(ranges, [p.store(p.view(out, [k]), value)])
    return
  if (plan := ctx.gathered.get(node.id)) is not None:
    lower_scatter_sum(ctx, node, plan[1], plan[2])
    return
  idx = _index_values(node).reshape(-1)
  out = ctx.alloc_tmp(node)
  if (entries := ctx.domains.get(node.id)) is not None:
    ctx.emit_domain(node, out, entries)
    return
  ranges, (k,) = ctx.nest((len(idx),), f"i_{out.attrs['name']}")
  ctx.emit(ranges, [p.store(p.view(out, [k]), ctx.read_flat(src, ctx.index_at(idx, k)))], delinearize=node.id in ctx.permutes)


@lowers(ExprOp.SCATTER)
def _lower_scatter(ctx: LowerCtx, node: Expr) -> None:
  """Zero the output, then store unique indices or accumulate repeated indices in order."""
  if node.args[2].type.pattern is not None and node.args[0].support == frozenset() and node.args[1].value is not None:
    lower_movement(ctx, node)
    return
  src = node.args[2]
  base, index, _ = node.args
  reuse = node.id in ctx.value_buffers or scatter_reuse(ctx, node)
  if index.value is None or base.support != frozenset() or node.attrs["combine"] != "add" or node.attrs["mode"] == "fill":
    out = ctx.alloc_tmp(node)
    fill = node.attrs["mode"] == "fill"
    work = ctx.new_private(node.type.dtype, (node.size + 1,)) if fill else out
    ranges, (k,) = ctx.nest((node.size + int(fill),), f"zero_{work.attrs['name']}", kind=RangeKind.SERIAL)
    initial = constant(0, node.type.dtype)
    if base.support != frozenset() and node.size:
      address = (
        ProgramNode(
          ProgramOp.SELECT, (ProgramNode(ProgramOp.LT, (k, p.const_int(node.size)), dtype=dtypes.bool_), k, p.const_int(0)), dtype=dtypes.int64
        )
        if fill
        else k
      )
      initial = p.load(p.view(ctx.buf_of(base), [address]))
    if not reuse and base.support == frozenset():
      loop = p.for_(ranges[0], [p.store(p.view(work, [k]), initial)])
      ctx.statements.append(ProgramNode(loop.op, loop.args, {**loop.attrs, "zero_fill": True}, dtype=loop.dtype))
    elif not reuse:
      ctx.emit(ranges, [p.store(p.view(work, [k]), initial)])
    ranges, (i,) = ctx.nest((src.size,), f"scatter_{work.attrs['name']}", kind=RangeKind.REDUCE)
    dst, valid = _address(ctx, node, i, clamp=fill)
    if fill:
      dst = ProgramNode(ProgramOp.SELECT, (valid, dst, p.const_int(node.size)), dtype=dtypes.int64)
    target = p.view(work, [dst])
    value = (
      fused_value(ctx, src, node, dst, _flat_coordinates(i, src.shape)) if node.id in ctx.fused_scatter else p.load(p.view(ctx.buf_of(src), [i]))
    )
    combine = node.attrs["combine"]
    if combine == "add":
      value = p.add(p.load(target), value)
    elif combine in ("max", "min"):
      old = p.load(target)
      reduced = ProgramNode(ProgramOp.MAXIMUM if combine == "max" else ProgramOp.MINIMUM, (old, value), dtype=node.type.dtype)
      reduced = ProgramNode(ProgramOp.SELECT, (ProgramNode(ProgramOp.NE, (value, value), dtype=dtypes.bool_), value, reduced), dtype=node.type.dtype)
      value = ProgramNode(ProgramOp.SELECT, (ProgramNode(ProgramOp.NE, (old, old), dtype=dtypes.bool_), old, reduced), dtype=node.type.dtype)
    ctx.emit(ranges, [p.store(target, value)])
    if fill:
      ranges, (k,) = ctx.nest((node.size,), f"copy_{out.attrs['name']}")
      ctx.emit(ranges, [p.store(p.view(out, [k]), p.load(p.view(work, [k])))])
    return
  lower_scatter_sum(ctx, node, (node,))


def lower_scatter_sum(ctx: LowerCtx, node: Expr, scatters: Sequence[Expr], read: np.ndarray | None = None) -> None:
  """Zero ``node``'s buffer once, then let each scatter store into it, or accumulate when it repeats
  an index or follows another scatter.

  Where the consumers read only some entries, a scatter may store only the values that land on them
  (``scattered_values``), and the entries written and not overwritten by the first scatter's stores are
  zeroed alone when they are evenly spaced. With ``read``, ``node`` is a gather that reads the sum at
  those flat entries: each scatter stores the values landing there straight into the gather's output,
  its targets composed with the gather's table, so no buffer of the sum's size is formed."""
  out = ctx.alloc_tmp(node)
  entries = ctx.domains.get(node.id)
  writes = [scatter_targets(leaf) for leaf in scatters]
  if read is None:
    lanes = [scattered_values(leaf, entries) for leaf in scatters]
    slots = [targets[kept] for targets, kept in zip(writes, lanes, strict=True)]
  else:
    entries = np.arange(node.size) if entries is None else entries
    order = np.argsort(read[entries])
    ordered = read[entries][order]
    lanes = [np.flatnonzero(np.isin(targets, ordered)) for targets in writes]
    slots = [entries[order[np.searchsorted(ordered, targets[kept])]] for targets, kept in zip(writes, lanes, strict=True)]
  # A scatter repeating any index adds into zeros, as it does whole, even where it stores fewer
  # values, so that each entry keeps the sum and the sign of zero of the whole scatter.
  adds = [k > 0 or len(np.unique(targets)) != len(targets) for k, targets in enumerate(writes)]
  zeros = None
  if entries is not None:
    written = np.union1d(entries, np.concatenate(slots))
    zeros = written if adds[0] else np.setdiff1d(written, slots[0])
    zeros = zeros if affine(zeros) else None
  if zeros is None or len(zeros):
    zname = ctx.names.allocate(f"z_{out.attrs['name']}")
    zrng = p.range_(zname, 0, _size_of(node.shape) if zeros is None else len(zeros), kind=RangeKind.GLOBAL)
    z = p.var(zname) if zeros is None else ctx.index_at(zeros, p.var(zname), shared=True)
    ctx.statements.append(p.for_(zrng, [p.store(p.view(out, [z]), constant(0, node.type.dtype))]))
  for leaf, idx, kept, add in zip(scatters, slots, lanes, adds, strict=True):
    iname = ctx.names.allocate(f"i_{out.attrs['name']}")
    repeated = len(set(idx.tolist())) != len(idx)
    irng = p.range_(iname, 0, len(idx), kind=RangeKind.REDUCE if repeated else RangeKind.GLOBAL)
    i = p.var(iname)
    target = p.view(out, [ctx.index_at(idx, i, shared=True)])
    value = ctx.read_stored(leaf.args[2], kept, i)
    stmt = p.store(target, p.add(p.load(target), value) if add else value)
    if leaf.id in ctx.permutes:
      ctx.emit([irng], [stmt], delinearize=True)
    else:
      ctx.statements.append(p.for_(irng, [stmt]))
