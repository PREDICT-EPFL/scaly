"""The largest index tables of the generated setup, solve and update of the multistage PIQP solver, from the compiler's index-table metadata.

    uv run internal/notes/multistage_stage_kernels_2026_12_11/tables.py chain_mass 15 40 80
    uv run internal/notes/multistage_stage_kernels_2026_12_11/tables.py oscillating_masses 20 76

Run from the root of a checkout; it reads that checkout's ``piqp_scaly``. On the chain mass,
``solve`` carries no index table at any horizon while ``setup`` and ``update`` keep tables of
``n + p + m + 1`` entries from the Ruiz column maxima, from Range IR's lowering of a short static
scatter with repeated destinations between two loops (#626's follow-up).
"""

import importlib.util
import sys

sys.path.insert(0, "examples")

from scaly.ir.program import ProgramOp, walk_program
from scaly.passes.range import lower_function

from piqp_scaly import Settings, build_solver
from piqp_scaly.benchmark_problems import oscillating_masses
from piqp_scaly.multistage import MULTISTAGE_DENSE_BLOCKS

spec = importlib.util.spec_from_file_location("chain_mass", "examples/case_studies/chain_mass_scenario/problem.py")
assert spec is not None and spec.loader is not None
chain_mass = importlib.util.module_from_spec(spec)
sys.modules["chain_mass"] = chain_mass
spec.loader.exec_module(chain_mass)

problem = sys.argv[1]
for N in map(int, sys.argv[2:]):
  if problem == "chain_mass":
    m = chain_mass.ChainMassScenarioProblem(M=2, Ns=1, N=N).matrices
    P, A, G, h_l, h_u = m["P"], m["A"], m["G"], None, None
  else:
    q = oscillating_masses(N)
    P, A, G, h_l, h_u = q.P, q.A, q.G, q.h_l, q.h_u
  solver = build_solver(P, A, G, h_l, h_u, settings=Settings(), backend=MULTISTAGE_DENSE_BLOCKS, name=f"tables_{problem}_{N}")
  for part in ("setup", "solve", "update"):
    tables = [len(n.attrs["values"]) for n in walk_program(lower_function(getattr(solver, part))) if n.op == ProgramOp.BUFFER and n.attrs.get("index_table")]
    print(problem, N, part, sorted(tables, reverse=True)[:4], flush=True)
