"""Lower elementwise unary and binary expressions with broadcasting."""

from __future__ import annotations

from ...ir.expr import Expr
from ...ad.rules import ELEMENTWISE
from .ctx import LowerCtx, lowers
from .contraction import lower_seed_epilogue
from .gather import lower_scatter_sum
from .plans import lower_elementwise, lower_supported_elementwise


@lowers(*ELEMENTWISE)
def _lower_elementwise(ctx: LowerCtx, node: Expr) -> None:
  """Loop over the output axes of a full dense kernel, merging axes that every access traverses contiguously."""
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
  ranges, coords = ctx.nest(node.shape, f"i_{out.attrs['name']}")
  ctx.emit(ranges, [ctx.write(node, coords, ctx.compute(node, coords))], delinearize=node.id in ctx.permutes)
