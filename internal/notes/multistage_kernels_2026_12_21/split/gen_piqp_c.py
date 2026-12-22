"""Write the data of PIQP C++ runs: RESULTS/piqpc/generated/piqpms_M<M>_T<T>/data.h, for adapter_piqp.c.

uv run gen_piqp_c.py M T [T ...]
The same QP and settings piqp_scaly's osc_mass.py gives its reference (reference.solve): problem(T, M, 123)
in the native two-sided form, Settings(eps_abs=EPS, eps_rel=EPS) copied field by field, kkt_solver = sparse_multistage.
"""
import json, os, sys
from dataclasses import fields
from pathlib import Path
import numpy as np
from scipy import sparse
ROOT = Path(__file__).resolve().parents[4]
RESULTS = Path(os.environ.get("RESULTS", ROOT / "benchmarks" / "results" / "multistage_split_2026_12_22"))
HERE = RESULTS / "piqpc"
sys.path[:0] = [str(ROOT / "examples" / "case_studies" / "multistage"), str(ROOT / "examples")]
from osc_mass import _settings, problem  # noqa: E402


def num(v):
  return "INFINITY" if v == np.inf else "-INFINITY" if v == -np.inf else repr(float(v))


def arr(name, ctype, v):
  return f"static {ctype} {name}[{max(len(v), 1)}] = {{{','.join(num(x) if ctype == 'piqp_float' else str(int(x)) for x in v) or '0'}}};"


M = int(sys.argv[1])
for T in map(int, sys.argv[2:]):
  q = problem(T, M, 123)
  out = HERE / "generated" / f"piqpms_M{M}_T{T}"
  out.mkdir(parents=True, exist_ok=True)
  L = ["#include <math.h>"]
  for k in ("P", "A", "G"):
    c = sparse.csc_array(q[k]); c.sort_indices()
    L += [arr(f"{k}_p", "piqp_int", c.indptr), arr(f"{k}_i", "piqp_int", c.indices), arr(f"{k}_x", "piqp_float", c.data)]
    L.append(f"static piqp_csc {k}_csc = {{{c.shape[0]}, {c.shape[1]}, {c.nnz}, {k}_p, {k}_i, {k}_x}};")
  for k in ("c", "b", "h_l", "h_u", "x_l", "x_u"):
    L.append(arr(f"v_{k}", "piqp_float", q[k]))
  n, p, m = q["P"].shape[0], q["A"].shape[0], q["G"].shape[0]
  L.append(f"static piqp_data_sparse data = {{{n}, {p}, {m}, &P_csc, v_c, &A_csc, v_b, &G_csc, v_h_l, v_h_u, v_x_l, v_x_u}};")
  L.append("#define NV %d" % n)
  s = _settings()
  body = []
  for f in fields(s):
    if f.name == "verbose":
      continue
    v = getattr(s, f.name)
    body.append(f"  s->{'max_factor_retires' if f.name == 'max_factor_retries' else f.name} = {int(v) if isinstance(v, (bool, int)) else repr(float(v))};")
  L.append("static void copy_settings(piqp_settings* s) {\n" + "\n".join(body) + "\n  s->kkt_solver = PIQP_SPARSE_MULTISTAGE;\n  s->verbose = 0;\n  s->compute_timings = 0;\n}")
  (out / "data.h").write_text("\n".join(L) + "\n")
  (HERE / "generated" / f"piqpms_M{M}_T{T}.json").write_text(json.dumps(dict(M=M, T=T, n=n, p=p, m=m, eps=s.eps_abs)))
  print(f"piqpms M={M} T={T}: n={n} p={p} m={m}")
