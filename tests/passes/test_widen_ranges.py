"""Lane splitting preserves independent range provenance and bounds live scalar values."""

from scaly.ir import program as p
from scaly.ir.program import ProgramNode
from scaly.ir.types import dtypes


def _program(count=9):
  x, y = (p.buffer(name, dtypes.float64, (count,)) for name in ("x", "y"))
  i = p.var("stage")
  rng = p.range_("stage", 0, count)
  rng = ProgramNode(rng.op, rng.args, {**rng.attrs, "mapped": True}, dtype=rng.dtype)
  return p.program([p.proc("mapped", [x, y], [p.for_(rng, [p.store(p.view(y, [i]), p.load(p.view(x, [i])))])])])
