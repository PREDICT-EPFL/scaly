"""Schedule ordered reductions from their scalar accesses and emit their accumulators."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from ...ir import program as p
from ...ir.program import ProgramNode, ProgramOp, walk_program
from ...ir.types import dtypes
from ..arith import constant
from ..program._common import substitute_var, trip_count
from .ctx import LowerCtx, _coefficients


def emit_reduction(
  ctx: LowerCtx,
  outputs: Sequence[ProgramNode],
  reductions: Sequence[ProgramNode],
  target: ProgramNode,
  value: ProgramNode,
  *,
  kind: str = "add",
  batch_axes: int = 0,
  identity: ProgramNode | None = None,
  delinearize: bool = False,
  finish: Callable[[ProgramNode], ProgramNode] | None = None,
) -> None:
  """Use four scalar output lanes for unit-stride reductions, otherwise put reduction axes first.

  Four output lanes expand during emission, each with its own named accumulator. A strided
  reduction carries its running sums in the destination between iterations, with batch axes outside.
  Loaded bounds keep the output coordinates outside the reduction and expose the accumulator to
  `widen_ranges`. A carried output range stays outside the reduction.

  With ``finish``, apply the consumer to the completed accumulator. For a strided reduction this
  uses the same destination for the partial sums and finishes it in place after accumulation.
  """
  if identity is None:
    identity = constant(
      9223372036854775807 if value.dtype == dtypes.int64 and kind == "min" else {"add": 0, "max": -float("inf"), "min": float("inf")}[kind],
      value.dtype,
    )

  def combine(a: ProgramNode, b: ProgramNode) -> ProgramNode:
    return combine_reduction(a, b, kind)

  names = frozenset(r.attrs["name"] for r in reductions)
  accesses = [_coefficients(n.args[0].args[0], names) for n in walk_program(value) if n.op == ProgramOp.LOAD]
  strided = any(c is None or any(c.get(name, 0) not in (0, 1) for name in names) for c in accesses)

  def accumulator() -> tuple[str, ProgramNode, ProgramNode]:
    name = ctx.names.allocate(f"acc_{target.attrs['buffer']}")
    return name, p.var(name, value.dtype), p.assign(name, identity, declare=True)

  loaded = any(n.op == ProgramOp.LOAD for r in reductions for bound in r.args[:2] for n in walk_program(bound))
  carried = any(r.attrs.get("carried") for r in outputs)
  outputs = [
    *(ProgramNode(r.op, r.args, {**r.attrs, "batch_axis": True}, dtype=r.dtype) for r in outputs[:batch_axes]),
    *outputs[batch_axes:],
  ]
  if strided and not loaded and not carried:
    ctx.emit(outputs, [p.store(target, identity)])
    ctx.emit([*outputs[:batch_axes], *reductions, *outputs[batch_axes:]], [p.store(target, combine(p.load(target), value))], delinearize=delinearize)
    if finish is not None:
      ctx.emit(outputs, [p.store(target, finish(p.load(target)))], delinearize=delinearize)
    return

  def emit(outer: Sequence[ProgramNode], coordinates: Sequence[ProgramNode] = ()) -> None:
    values = [substitute_var(value, outputs[-1].attrs["name"], coord) for coord in coordinates] if coordinates else [value]
    targets = [substitute_var(target, outputs[-1].attrs["name"], coord) for coord in coordinates] if coordinates else [target]
    accumulators = [accumulator() for _ in values]
    updates = [p.assign(name, combine(acc, term)) for (name, acc, _), term in zip(accumulators, values, strict=True)]
    # An empty reduction must not remove its identity or final store.
    ranges, updates = ctx.delinearize(reductions, updates, outer=outer) if delinearize else (reductions, updates)
    loops = ctx.nest_body(ranges, updates)
    results = [acc if finish is None else finish(acc) for _, acc, _ in accumulators]
    if finish is not None and coordinates:
      results = [substitute_var(result, outputs[-1].attrs["name"], coord) for result, coord in zip(results, coordinates, strict=True)]
    stores = [p.store(dst, result) for dst, result in zip(targets, results, strict=True)]
    ctx.emit(outer, [*(initial for _, _, initial in accumulators), *loops, *stores], delinearize=delinearize)

  count = trip_count(outputs[-1]) if outputs else 1
  if count is not None and count >= 4 and not loaded and not carried:
    axis = outputs[-1]
    blocks, tail = divmod(count, 4)
    block_name = ctx.names.allocate(f"{axis.attrs['name']}_block")
    block = p.range_(block_name, 0, blocks, kind=axis.attrs["kind"])
    coordinates = [p.add(axis.args[0], p.add(p.mul(p.var(block_name), p.const_int(4)), p.const_int(lane))) for lane in range(4)]
    emit([*outputs[:-1], block], coordinates)
    if tail:
      emit([*outputs[:-1], p.range_(axis.attrs["name"], axis.args[0].attrs["value"] + 4 * blocks, axis.args[1], kind=axis.attrs["kind"])])
  else:
    emit(outputs)


def combine_reduction(a: ProgramNode, b: ProgramNode, kind: str) -> ProgramNode:
  """Combine extrema with SELECT so either operand's NaN propagates."""
  if kind == "add":
    return p.add(a, b)
  chosen = ProgramNode(ProgramOp.LT, (b, a) if kind == "max" else (a, b), dtype=dtypes.bool_)
  nan = ProgramNode(ProgramOp.NE, (a, a), dtype=dtypes.bool_)
  condition = ProgramNode(ProgramOp.OR, (nan, chosen), dtype=dtypes.bool_)
  return ProgramNode(ProgramOp.SELECT, (condition, a, b), dtype=a.dtype)
