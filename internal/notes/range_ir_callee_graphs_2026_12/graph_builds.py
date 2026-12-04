"""Count whole-function Range graph builds for the PIQP multistage solve pin."""

import importlib
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from tests.integration.test_piqp_multistage import chain_mass
from scaly.passes.range import lower_function_range
from scaly.passes.range.rangeify import _Rangeify

builds = []
run = _Rangeify.run


def counted(self, names, exprs=None, layouts=None):
  if exprs is None:
    builds.append((self.fun.name, self.fun.role, getattr(self, "argument_support", None), getattr(self, "varying", None)))
  return run(self, names, exprs, layouts)


if __name__ == "__main__":
  backends = importlib.import_module("piqp_multistage.backends")
  settings = importlib.import_module("piqp_sparse").Settings(eps_abs=1e-6, eps_rel=1e-6)
  matrices = chain_mass.ChainMassScenarioProblem(M=2, Ns=1, N=15).matrices
  _, solve, _ = backends.build_solver(matrices["P"], matrices["A"], matrices["G"], settings, backend="sparse", name="graphs_once")
  _Rangeify.run = counted
  try:
    lower_function_range(solve, vector_width=4)
  finally:
    _Rangeify.run = run
  print(json.dumps({"builds": len(builds), "distinct_keys": len(set(builds)), "by_function": dict(Counter(b[0] for b in builds))}, indent=2))
