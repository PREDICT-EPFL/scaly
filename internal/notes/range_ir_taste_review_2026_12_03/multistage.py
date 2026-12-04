import sys, re, importlib, tempfile
from pathlib import Path
sys.path.insert(0, __file__.rsplit("/", 1)[0]); sys.path.insert(0, ".")
from common import use_range, use_default
import tests.integration.test_piqp_multistage as t
from scaly.codegen import write_module

backends = importlib.import_module("piqp_multistage.backends")
settings = importlib.import_module("piqp_sparse").Settings(eps_abs=1e-6, eps_rel=1e-6)
for mode, use in (("default", use_default), ("range", use_range)):
  use()
  for backend in ("sparse", "dense"):
    for N in (15, 40, 80):
      m = t._backend_inputs(t.chain_mass.ChainMassScenarioProblem(M=2, Ns=1, N=N), backend)
      _, solve, _ = backends.build_solver(m["P"], m["A"], m["G"], settings, backend=backend, name=f"cm_{mode}_{backend}_N{N}")
      with tempfile.TemporaryDirectory() as d:
        write_module(solve, Path(d))
        text = (Path(d) / f"cm_{mode}_{backend}_N{N}_solve.c").read_text()
      tables = [int(x) for x in re.findall(r"static const \w+ \w+\[(\d+)\]", text)]
      print(mode, backend, N, "bytes", len(text), "lines", text.count("\n"), "for", text.count("for ("), "tables", len(tables), "max", max(tables, default=0), "sum", sum(tables))
