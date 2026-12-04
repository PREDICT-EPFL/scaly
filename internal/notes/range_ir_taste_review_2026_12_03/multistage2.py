import sys, re, importlib, tempfile
from pathlib import Path
sys.path.insert(0, __file__.rsplit("/", 1)[0]); sys.path.insert(0, ".")
from common import use_range, use_default
import tests.integration.test_piqp_multistage as t
from scaly.codegen import write_module

backends = importlib.import_module("piqp_multistage.backends")
settings = importlib.import_module("piqp_sparse").Settings(eps_abs=1e-6, eps_rel=1e-6)
out = Path(sys.argv[1])
for mode, use in (("default", use_default), ("range", use_range)):
  use()
  for N in (15, 40):
    m = t._backend_inputs(t.chain_mass.ChainMassScenarioProblem(M=2, Ns=1, N=N), "sparse")
    _, solve, _ = backends.build_solver(m["P"], m["A"], m["G"], settings, backend="sparse", name=f"cm_N{N}")
    d = out / f"{mode}_{N}"; d.mkdir(parents=True, exist_ok=True)
    write_module(solve, d)
    text = (d / f"cm_N{N}_solve.c").read_text()
    big = sorted(((int(n), ty, name) for ty, name, n in re.findall(r"static const (\w+) (\w+)\[(\d+)\]", text)), reverse=True)[:8]
    print(mode, N, big)
