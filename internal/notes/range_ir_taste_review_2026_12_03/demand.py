import sys, numpy as np, scaly as sc
sys.path.insert(0, "tests/passes/range"); sys.path.insert(0, ".")
from scaly.ir.program import ProgramOp
from scaly.passes.range import lower_function_range
from scaly.passes.lowering import lower_function
from tests.passes.range.counting import executed

@sc.function(sc.arg("x", (100, 100)), name="demand2d")
def two_rows(x):
  y = x.sin()
  return (y[0:2, :] + y[1:3, :]).block()

@sc.function(sc.arg("x", 10000), name="demand1d")
def flat(x):
  y = x.sin()
  return (y[0:200] + y[100:300]).block()

for fn in (two_rows, flat):
  print(fn.name, "range sin count", executed(lower_function_range(fn))[ProgramOp.SIN])
  try:
    print(fn.name, "default sin count", executed(lower_function(fn))[ProgramOp.SIN])
  except Exception as exc:
    print("default count failed", type(exc).__name__, exc)
