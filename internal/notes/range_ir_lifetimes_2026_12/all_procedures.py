"""Count the private double arrays of every procedure in the neural MPC Jacobian's C, through Range IR or, with ``default``, the default lowering."""

import re
import sys

import scaly.codegen.aot as aot
from benchmarks.harness import sweep
from scaly.codegen import render_c_module
from scaly.passes.range import lower_function_range

if "default" not in sys.argv:
  aot.lower_function = lambda fun, *, lanes=1, **kwargs: lower_function_range(fun, vector_width=lanes, **kwargs)
for horizon in (6, 100):
  decoder = sweep.npmpc.Decoder()
  fun, _, _ = sweep._descriptor_kernel(sweep.npmpc.npmpc_nlp(horizon, decoder), "jac")
  for lanes in ("auto", 2, 4):
    source = render_c_module(fun, lanes=lanes, vector_libm="glibc").source
    sizes = [int(n) for n in re.findall(r"^\s+double \w+\[(\d+)\];", source, re.MULTILINE)]
    print(horizon, lanes, sum(sizes), sorted(sizes, reverse=True)[:6])
