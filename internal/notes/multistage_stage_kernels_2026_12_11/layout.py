"""The stage kernels ``MultistageKKT`` finds for the oscillating masses, the chain mass, an MPC problem with an arrow and irregular bands, and the segments its containers are stored by.

    uv run internal/notes/multistage_stage_kernels_2026_12_11/layout.py
"""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy import sparse

import scaly as sc

root = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(root / "examples"))
from piqp_scaly.benchmark_problems import banded_qp, mpc_qp, oscillating_masses  # noqa: E402
from piqp_scaly.multistage import MultistageKKT  # noqa: E402

spec = importlib.util.spec_from_file_location("chain_mass_problem", root / "examples/case_studies/chain_mass_scenario/problem.py")
assert spec is not None and spec.loader is not None
chain_mass = importlib.util.module_from_spec(spec)
sys.modules["chain_mass_problem"] = chain_mass
spec.loader.exec_module(chain_mass)


def pattern(M):
  M = sparse.coo_array(M)
  return sc.SparsityPattern(M.shape, rows=tuple(M.row.tolist()), cols=tuple(M.col.tolist())).canonicalize()[0]


def show(name, P, A, G):
  pU, pA, pG = pattern(sparse.triu(sparse.csr_array(P))), pattern(sparse.csr_array(A).T), pattern(sparse.csr_array(G).T)
  ones = lambda p: sc.pack(sc.const(np.ones(p.nnz)), p)  # noqa: E731
  data = SimpleNamespace(n=pU.shape[0], p=pA.shape[1], m=pG.shape[1], P_utri=ones(pU), AT=ones(pA), GT=ones(pG))
  kkt = MultistageKKT(data)
  print(name, "blocks", [tuple(b) for b in kkt.block_info[:2]], "...", [tuple(b) for b in kkt.block_info[-2:]])
  print("  " + str(kkt.stage_kernels).replace("\n", "\n  "))
  for r, stages in enumerate(kkt.layout.segments):
    i = stages[0]
    has = lambda c: "".join(k if getattr(c, k)[r] is not None else "." for k in "DBE")  # noqa: E731
    print(
      f"  segment {r} {stages} d,o={kkt.layout.sizes(stages)} rows A,G={kkt.AT.block_row_sizes[i]},{kkt.GT.block_row_sizes[i]}"
      f" P={has(kkt.P)} AT={has(kkt.AT)} GT={has(kkt.GT)} AtA={has(kkt.AtA)}"
    )


q = oscillating_masses(20)
show("oscillating masses, N = 20", q.P, q.A, q.G)
m = chain_mass.ChainMassScenarioProblem(M=2, Ns=1, N=15).matrices
show("chain mass, M = 2, N = 15", m["P"], m["A"], m["G"])
q = mpc_qp(10, 4, 2, 3, seed=0)
show("mpc_qp(10, 4, 2, 3)", q.P, q.A, q.G)
q = banded_qp(16, 2, 0.3, 0, seed=2)
show("banded_qp(16, 2, 0.3, 0, seed=2)", q.P, q.A, q.G)
