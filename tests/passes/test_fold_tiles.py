"""Periodic constant folding preserves exact values and pointer-visible storage."""

from scaly.ir import program as p
from scaly.ir.types import dtypes


def _program(values, dtype=dtypes.float64):
  table = p.const_buffer("tile", dtype, (len(values),), values)
  out = p.buffer("out", dtype, (len(values),))
  loop = p.for_(p.range_("i", 0, len(values)), [p.store(p.view(out, [p.var("i")]), p.load(p.view(table, [p.var("i")])))])
  return p.program([p.proc("tile_test", [out], [table, loop])])
