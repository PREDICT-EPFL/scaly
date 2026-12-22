"""Failure inputs of the oscillating-masses cell, as make_inputs.py does for the quadcopter: inputs_masses/<case>/<leaf>.bin."""
import make_inputs as mi
import json, struct
from pathlib import Path
c = mi.q.c; CELL = mi.STUDY / "generated/p-parent/oscillating_masses/solve/scaly_multistage/10"; META = json.loads((CELL / "meta.json").read_text())
FILES = META["samples"][0]["files"]; NAMES = [f.split("_", 3)[3][:-4] for f in FILES]


def write(case, blobs):
  out = mi.HERE / "inputs_masses" / case; out.mkdir(parents=True, exist_ok=True)
  for i, b in enumerate(blobs): (out / f"{i}.bin").write_bytes(b)


base = [(CELL / f).read_bytes() for f in FILES]; bench = c.oscillating_masses(10)._asdict()
solver = c.build_solver(bench, c.Settings(), c.SPARSE_MULTISTAGE, name="nsm_inputs")
for case, qp in (("bench", bench), ("primal", c.primal_infeasible()), ("dual", c.dual_infeasible())):
  blobs = [x.tobytes() for x in mi.leaves(solver.setup(solver.values(**qp)))]
  assert [len(b) for b in blobs] == [len(b) for b in base], [(len(a) // 8, len(b) // 8) for a, b in zip(blobs, base)]
  write(case, blobs)
def inject(case, name, *pairs):
  blobs = list(base); i = NAMES.index(name); b = bytearray(blobs[i])
  for k, bits in pairs: struct.pack_into("<Q", b, 8 * k, bits)
  blobs[i] = bytes(b); write(case, blobs)
inject("nan2", "preconditioner__delta_inv", (1, 0x7FF8000000000111), (4, 0x7FF8000000000222)); inject("nan_c", "problem__c", (3, 0x7FF8000000000333))
inject("nan_at", "kkt__AT_D0", (5, 0x7FF8000000000444)); inject("inf_c", "problem__c", (3, 0x7FF0000000000000))
