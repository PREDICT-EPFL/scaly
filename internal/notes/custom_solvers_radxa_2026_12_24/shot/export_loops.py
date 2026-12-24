"""NAME.pkl (loops_sim.py ... record) -> nmpc/NAME.bin: the format of calls.bin, then each update's release time in ms."""
import pickle, sys, numpy as np
for name in sys.argv[1:]:
  d = pickle.load(open(f"{name}.pkl", "rb")); c = d["calls"]; T = [t for t in d["ticks"] if t["n"]]
  t0, ep, off, ms = 0, None, 0, []
  for t in T:
    if t["episode"] != ep: off, ep = (ms[-1] + 200 if ms else 0) - t["i"] * 10, t["episode"]; off = -(-off // 20) * 20
    ms.append(off + t["i"] * 10)
  assert all(b >= a for a, b in zip(ms, ms[1:]))
  with open(f"nmpc/{name}.bin", "wb") as f:
    w0 = np.array([x["w0"] for x in c], float); p = np.array([np.r_[x["p"], x["t_lo"], x["t_hi"]] for x in c], float)
    np.array([len(c), len(T), w0.shape[1], p.shape[1]], np.int32).tofile(f)
    for k in ("cold", "iters", "valid", "tick"): np.array([x[k] for x in c], np.int32).tofile(f)
    for k in ("first", "n"): np.array([t[k] for t in T], np.int32).tofile(f)
    np.array([t["kind"] == "outer" for t in T], np.int32).tofile(f)
    w0.tofile(f); p.tofile(f); np.array([x["w"] for x in c], float).tofile(f); np.array([x["cost"] for x in c], float).tofile(f)
    np.array(ms, np.int32).tofile(f)
  print(name, len(c), "solves", len(T), "updates", ms[-1] / 1e3, "s")
