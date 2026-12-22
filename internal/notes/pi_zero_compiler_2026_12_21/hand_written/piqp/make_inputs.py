"""Write inputs/<case>/<leaf>.bin for the failure paths of the quadcopter solve, with the benchmark's sparsity.

primal, dual: the infeasible problems of rule-e2/scripts/quad_certificates.py. nan2: sample 0 with two quiet NaNs of different payloads in
lanes 1 and 4 of preconditioner__delta_inv. nan_c: a NaN in the linear cost. nan_at: a NaN in the first dynamics block. nan_x: NaN initial state.
Run from the repository root: uv run --with nothing: `uv run STUDY/probes/north_star_quad/make_inputs.py`
"""
import json, os, struct, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; STUDY = HERE.parents[1]; ROOT = STUDY.parents[2]
os.environ["SCALY_CACHE_DIR"] = str(HERE / "jit-cache"); sys.path[:0] = [str(ROOT), str(STUDY / "rule-e2/scripts")]
import numpy as np
import quad_certificates as q
CELL = STUDY / "generated/quad-base/quadcopter_tracking/solve/scaly_multistage/10"; META = json.loads((CELL / "meta.json").read_text())
FILES = META["samples"][0]["files"]; NAMES = [f.split("_", 3)[3][:-4] for f in FILES]


def leaves(state):
  if isinstance(state, (tuple, list)): return [x for s in state for x in leaves(s)]
  return [] if state is None else [state.data if hasattr(state, "indptr") else np.asarray(state)]


def write(case, blobs):
  out = HERE / "inputs" / case; out.mkdir(parents=True, exist_ok=True)
  for i, b in enumerate(blobs): (out / f"{i}.bin").write_bytes(b)


if __name__ == "__main__":
  base = [(CELL / f).read_bytes() for f in FILES]; names = NAMES
  solver = q.c.build_solver(q.benchmark(), q.c.Settings(), q.c.SPARSE_MULTISTAGE, name="nsq_inputs")
  # the problem data and their scaling differ per case, the structure does not
  for case, qp in (("bench", q.benchmark()), ("primal", q.primal_infeasible()), ("dual", q.dual_infeasible())):
    state = solver.setup(solver.values(**qp)); blobs = [x.tobytes() for x in leaves(state) if x.size]
    if [len(b) for b in blobs] != [len(b) for b in base]: print([x.shape for x in leaves(state)], [len(b) // 8 for b in base])
    assert [len(b) for b in blobs] == [len(b) for b in base]; write(case, blobs)
    if case == "bench": print("bench equals sample 0 in", sum(a == b for a, b in zip(blobs, base)), "of", len(base), "leaves")
  def inject(case, name, *pairs):
    blobs = list(base); i = names.index(name); b = bytearray(blobs[i])
    for k, bits in pairs: struct.pack_into("<Q", b, 8 * k, bits)
    blobs[i] = bytes(b); write(case, blobs)
  inject("nan2", "preconditioner__delta_inv", (1, 0x7FF8000000000111), (4, 0x7FF8000000000222))
  inject("nan_c", "problem__c", (3, 0x7FF8000000000333))
  inject("nan_at", "kkt__AT_D0", (5, 0x7FF8000000000444))
  inject("inf_c", "problem__c", (3, 0x7FF0000000000000))
