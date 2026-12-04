import sys, scaly as sc
from scaly.ir.range import RangeOp, toposort
from scaly.passes.range import lower_function_range

def build(depth, twice_coords):
  @sc.function(sc.arg("x", 4), name=f"c_{depth}_{twice_coords}")
  def f(x):
    for _ in range(depth):
      x = (x[::-1] * 1.01 + x) if twice_coords else ((x * 1.01).sin() + x)
    return x
  return f

for twice in (False, True):
  seen = {}
  lower_function_range(build(50, twice), observe_range=seen.__setitem__)
  print("reads at two coordinates" if twice else "pinned chain", {k: sum(n.op == RangeOp.STORE for n in toposort(v)) for k, v in seen.items()})
