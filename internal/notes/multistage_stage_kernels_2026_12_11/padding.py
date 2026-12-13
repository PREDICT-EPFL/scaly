"""The cost of padding ``B``: for each problem, the stages whose ``B`` is padded, the zero rows each factors and solves, their multiply-adds against the stage's own, and the kernels the padding saves.

    uv run internal/notes/multistage_stage_kernels_2026_12_11/padding.py

Multiply-adds per stage, ``d`` its size, ``o`` the rows of ``B``, ``a`` the arrow's width:
Cholesky ``d^3/6``, ``C = B L^-T`` ``o d^2/2``, ``C C^T`` ``o^2 d/2``, ``F = E L^-T`` ``a d^2/2``,
``F C^T`` ``a o d``, the forward and backward substitutions ``d^2/2 + o d`` each. Padding raises
``o`` to the kernel's. Without padding, stages share a kernel only when their ``(d, o, E)`` agree.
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


def stage_madds(d: int, o: int, a: int, has_E: bool) -> float:
  factor = d**3 / 6 + o * d**2 / 2 + o**2 * d / 2 + (a * d**2 / 2 + a * o * d if has_E else 0)
  solves = 2 * (d**2 / 2 + o * d)
  return factor + solves


def show(name, P, A, G):
  pU, pA, pG = pattern(sparse.triu(sparse.csr_array(P))), pattern(sparse.csr_array(A).T), pattern(sparse.csr_array(G).T)
  ones = lambda p: sc.pack(sc.const(np.ones(p.nnz)), p)  # noqa: E731
  data = SimpleNamespace(n=pU.shape[0], p=pA.shape[1], m=pG.shape[1], P_utri=ones(pU), AT=ones(pA), GT=ones(pG))
  kkt = MultistageKKT(data)
  kernels = kkt.stage_kernels
  print(f"{name}: {kernels}".replace("\n", "\n  "))
  a = kkt.block_info[-1].diag_size
  own = []
  for stages, kernel in kernels.loops:
    for i in stages:
      # the stage's own coupling
      o_i = min(kkt.block_info[i].off_diag_size, kernel.o) if kernel.has_B else 0
      own.append((kernel.d, o_i, kernel.has_E))
      if o_i < kernel.o:
        extra = stage_madds(kernel.d, kernel.o, a, kernel.has_E) - stage_madds(kernel.d, o_i, a, kernel.has_E)
        base = stage_madds(kernel.d, o_i, a, kernel.has_E)
        print(f"  stage {i}: B {o_i} -> {kernel.o} rows, {kernel.o - o_i} zero rows, +{extra:.0f} multiply-adds on {base:.0f} ({extra / base:.0%})")
  print(f"  kernels: {len(kernels.kernels)} with padding, {len(set(own))} without")


q = oscillating_masses(20)
show("oscillating masses, N = 20", q.P, q.A, q.G)
m = chain_mass.ChainMassScenarioProblem(M=2, Ns=1, N=15).matrices
show("chain mass, M = 2, N = 15", m["P"], m["A"], m["G"])
q = mpc_qp(10, 4, 2, 3, seed=0)
show("mpc_qp(10, 4, 2, 3)", q.P, q.A, q.G)
q = banded_qp(16, 2, 0.3, 0, seed=2)
show("banded_qp(16, 2, 0.3, 0, seed=2)", q.P, q.A, q.G)
