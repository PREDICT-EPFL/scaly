"""Generate QOCOGEN solvers for the oscillating masses in QOCO's standard form: python3 gen_qocogen.py M T [T ...].

Writes RESULTS/qocogen/generated/qocogen_M<M>_T<T>/ and its .json. The two-sided bounds become G = [I; -I],
h = [h_u; -h_l], since QOCO takes only G x <= h.
"""
import json, os, shutil, sys, time
from pathlib import Path
import numpy as np
from scipy import sparse
ROOT = Path(__file__).resolve().parents[4]
RESULTS = Path(os.environ.get("RESULTS", ROOT / "benchmarks" / "results" / "multistage_split_2026_12_22"))
HERE = RESULTS / "qocogen"
sys.path.insert(0, str(ROOT / "examples" / "case_studies" / "multistage"))
sys.path.insert(0, str(ROOT / "examples"))
import qocogen
from osc_mass import problem

M = int(sys.argv[1])
for T in map(int, sys.argv[2:]):
  q = problem(T, M, 123)
  G1 = sparse.csc_array(q["G"])
  G = sparse.vstack([G1, -G1], format="csc")
  h = np.concatenate([q["h_u"], -q["h_l"]])
  P = sparse.csc_array(q["P"])
  n, m, p = P.shape[0], G.shape[0], q["A"].shape[0]
  out = HERE / "generated"
  name = f"qocogen_M{M}_T{T}"
  shutil.rmtree(out / name, ignore_errors=True)
  t0 = time.perf_counter()
  qocogen.generate_solver(n, m, p, sparse.triu(P, format="csc"), q["c"], sparse.csc_array(q["A"]), q["b"], G, h, m, 0, np.zeros(0, dtype=int), str(out), name)
  gen = time.perf_counter() - t0
  (out / f"{name}.json").write_text(json.dumps(dict(M=M, T=T, n=n, m=m, p=p, gen_s=gen)))
  print(f"qocogen M={M} T={T}: n={n} m={m} p={p} gen {gen:.1f} s", flush=True)
