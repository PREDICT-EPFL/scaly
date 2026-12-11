"""The largest index tables of the generated setup, solve and update on the chain mass, through Range IR.

    uv run internal/notes/multistage_stage_kernels_2026_12_11/tables.py 15 40 80

``solve`` carries no index table at any horizon. ``setup`` and ``update`` keep two tables of
``n + p + m + 1`` entries: Range IR lowers each short scatter-max of the Ruiz column maxima (the
first and last stages, outside the loop over the stages) as a segment reduction over the whole
target, whose row pointers span every column.
"""

import importlib.util
import sys

sys.path.insert(0, "examples")

from scaly.ir.program import ProgramOp, walk_program
from scaly.passes.range import lower_function_range

from piqp_scaly import Settings, build_solver
from piqp_scaly.multistage import SPARSE_MULTISTAGE

spec = importlib.util.spec_from_file_location("chain_mass", "examples/case_studies/chain_mass_scenario/problem.py")
assert spec is not None and spec.loader is not None
chain_mass = importlib.util.module_from_spec(spec)
sys.modules["chain_mass"] = chain_mass
spec.loader.exec_module(chain_mass)

for N in map(int, sys.argv[1:]):
  m = chain_mass.ChainMassScenarioProblem(M=2, Ns=1, N=N).matrices
  solver = build_solver(m["P"], m["A"], m["G"], settings=Settings(), backend=SPARSE_MULTISTAGE, name=f"tables_{N}")
  for part in ("setup", "solve", "update"):
    tables = [len(n.attrs["values"]) for n in walk_program(lower_function_range(getattr(solver, part))) if n.op == ProgramOp.BUFFER and n.attrs.get("index_table")]
    print(N, part, sorted(tables, reverse=True)[:4])
