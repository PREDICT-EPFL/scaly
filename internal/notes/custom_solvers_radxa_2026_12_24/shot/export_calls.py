"""Recorded solves as plain arrays (run with the simulator's Python, which can unpickle them)."""
import json, pickle, numpy as np
d = pickle.load(open("nmpc_calls.pkl", "rb")); c = d["calls"]
json.dump(d["P"], open("params.json", "w"), indent=1)
np.savez("nmpc_calls.npz", w0=[x["w0"] for x in c], p=[np.r_[x["p"], x["t_lo"], x["t_hi"]] for x in c], w=[x["w"] for x in c], cost=[x["cost"] for x in c],
  iters=[x["iters"] for x in c], valid=[x["valid"] for x in c], cold=[x["cold"] for x in c], tick=[x["tick"] for x in c], t=[x["t"] for x in c],
  kind=[t["kind"] for t in d["ticks"]], first=[t["first"] for t in d["ticks"]], n=[t["n"] for t in d["ticks"]])
