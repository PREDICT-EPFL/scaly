import sys, numpy as np, scaly as sc
sys.path.insert(0, ".")
from scaly.ir.program import ProgramOp, walk_program
from scaly.passes.range import lower_function_range
from scaly.passes.lowering import lower_function

def tables(prog):
  return sorted((len(n.attrs["values"]) for n in walk_program(prog) if n.op == ProgramOp.BUFFER and n.attrs.get("index_table")), reverse=True)

def all_tables(prog):
  return sorted((len(n.attrs["values"]) for n in walk_program(prog) if n.op == ProgramOp.BUFFER and n.attrs["address_space"] == "constant" and n.dtype.is_integer), reverse=True)

def gather(stages, blocks):
  # a regular interior of `stages` stages of 75 entries, then `blocks` runs of 9 entries each skipping one source entry
  interior = np.arange(75 * stages)
  tail = (interior[-1] + 1 + np.arange(blocks)[:, None] * 10 + np.arange(9)).reshape(-1)
  table = np.concatenate((interior, tail))
  return sc.function(sc.arg("x", int(table.max()) + 2), name=f"tail_{stages}_{blocks}")(lambda x: (sc.gather(x, table) * 2.0).block())

for stages in (15, 40):
  for blocks in (4, 14):
    fn = gather(stages, blocks)
    print("stages", stages, "tail runs", blocks, "range index tables", tables(lower_function_range(fn))[:4], "default int tables", all_tables(lower_function(fn))[:4])
