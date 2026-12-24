from pathlib import Path
import numpy as np, nmpc_scaly as M
from scaly.codegen import write_module
s = M.solver()
for vw in (1, 2):
  m = write_module(s, Path(f"nmpc/gen_w{vw}"), vector_width=vw)
  print(m.header_name, [p.name for p in Path(f"nmpc/gen_w{vw}").iterdir()])
d = np.load("nmpc_calls.npz")
n = len(d["p"]); nt = len(d["n"])
with open("nmpc/calls.bin", "wb") as f:
  np.array([n, nt, M.NW, M.NP], np.int32).tofile(f)
  for k in ("cold", "iters", "valid", "tick"): d[k].astype(np.int32).tofile(f)
  for k in ("first", "n"): d[k].astype(np.int32).tofile(f)
  (d["kind"] == "outer").astype(np.int32).tofile(f)
  d["w0"].astype(float).tofile(f); d["p"].astype(float).tofile(f); d["w"].astype(float).tofile(f); d["cost"].astype(float).tofile(f)
