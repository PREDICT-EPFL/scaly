"""Lower elementwise unary and binary expressions with broadcasting."""

from __future__ import annotations

from ...ir import program as p
from ...ir.expr import Expr
from ...ir.program import ProgramNode
from ...ad.rules import ELEMENTWISE
from .ctx import LowerCtx, lowers
from .contraction import lower_seed_epilogue
from .gather import lower_scatter_sum
from .plans import lower_elementwise, lower_supported_elementwise


@lowers(*ELEMENTWISE)
def _lower_elementwise(ctx: LowerCtx, node: Expr) -> None:
  """Use the output's axes for broadcasts and transposed reads, merging contiguous axes."""
  if node.type.pattern is not None:
    lower_elementwise(ctx, node)
    return
  if (scatters := ctx.sums.get(node.id)) is not None:
    lower_scatter_sum(ctx, node, scatters)
    return
  if (epilogue := ctx.seed_epilogues.get(node.id)) is not None:
    lower_seed_epilogue(ctx, epilogue)
    return
  if lower_supported_elementwise(ctx, node):
    return
  out = ctx.alloc_tmp(node)
  if (entries := ctx.domains.get(node.id)) is not None:
    ctx.emit_domain(node, out, entries)
    return
  permuted = node.id in ctx.permutes
  broadcast = any(a.size not in (1, node.size) for a in node.args)
  if permuted or broadcast:
    ranges, coords = ctx.nest(node.shape, f"i_{out.attrs['name']}")
    target, value = ctx.write(node, coords, ctx.compute(node, coords)).args
    if broadcast:
      target = ProgramNode(target.op, target.args, {**target.attrs, "pack_rows": True}, dtype=target.dtype)
    ctx.emit(ranges, [p.store(target, value)], delinearize=permuted)
    return
  ranges, (flat,) = ctx.nest((node.size,), f"i_{out.attrs['name']}")
  ctx.emit(ranges, [p.store(p.view(out, [flat]), ctx.compute_flat(node, flat))])
