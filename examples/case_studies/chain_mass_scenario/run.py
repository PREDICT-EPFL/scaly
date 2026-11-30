"""Solve the chain-mass scenario problem with ``examples/piqp_sparse`` or ``examples/piqp_dense`` and draw the multistage structure of its KKT factor.

    uv run examples/case_studies/chain_mass_scenario/run.py [--M 2] [--Ns 1] [--N 15] [--seed 0] [--out chain_mass_scenario]
        [--backend dense|sparse] [--multistage] [--c-dir DIR]

Solves with the generated solver of ``--backend`` and with PIQP's own solver of the same kind, at
the benchmark's tolerances of 1e-6, and compares them. With ``--multistage`` the generated solver
factors ``Psi`` by stages (``piqp_multistage.backends``), and ``--c-dir`` writes its C ahead of
time. Then finds the arrow structure of ``Psi`` with ``piqp_multistage``, factors ``Psi``, reports
where consecutive stages of ``L`` differ and which stages share a kernel, and saves a figure of
``Psi``, ``L`` and those differences.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse

# piqp_dense, piqp_sparse and piqp_multistage are packages in examples/, two levels up.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from piqp_dense import DenseSolver  # noqa: E402
from piqp_dense import reference as dense_reference  # noqa: E402
from piqp_multistage import MultistageKKT  # noqa: E402
from piqp_multistage import plot_arrow_structure as plot  # noqa: E402
from piqp_multistage.backends import DenseMultistageSolver, SparseMultistageSolver, build_solver  # noqa: E402
from piqp_multistage.problems import QP  # noqa: E402
from piqp_sparse import Settings, SparseSolver  # noqa: E402
from piqp_sparse import reference as sparse_reference  # noqa: E402
from problem import ChainMassScenarioProblem  # noqa: E402

# the benchmark's PIQP settings, eps_abs = eps_rel = 1e-6
SETTINGS = Settings(eps_abs=1e-6, eps_rel=1e-6)


def _inputs(problem: ChainMassScenarioProblem, backend: str) -> dict[str, Any]:
  """The problem as the backend takes it: sparse matrices, or dense arrays."""
  if backend == "sparse":
    return dict(problem.matrices)
  return {k: v.toarray() if hasattr(v, "toarray") else v for k, v in problem.matrices.items()}


def solve(problem: ChainMassScenarioProblem, backend: str, multistage: bool) -> None:
  inputs = _inputs(problem, backend)
  kind = {("sparse", False): SparseSolver, ("sparse", True): SparseMultistageSolver, ("dense", False): DenseSolver, ("dense", True): DenseMultistageSolver}
  solver = kind[(backend, multistage)](SETTINGS)
  solver.setup(**inputs)
  status = solver.solve()
  ref = (sparse_reference if backend == "sparse" else dense_reference).solve(**inputs, settings=SETTINGS)
  x = solver.result.x
  X, U = problem.trajectories(x)
  label = f"piqp_{backend}" + (" with the stage factorization" if multistage else "")
  print(f"{label}: {status.name}, {solver.result.info.iter} iterations, objective {solver.result.info.primal_obj:.6g}")
  print(f"PIQP {backend}: {ref.status.name}, {int(ref.info['iter'])} iterations, objective {ref.info['primal_obj']:.6g}")
  print(f"  max |x - x_PIQP| = {np.abs(x - ref.variables['x']).max():.1e}")
  print(f"  max |A x - b| = {np.abs(problem.A @ x - problem.b).max():.1e}, bounds violated by {max(0.0, (problem.x_l - x).max(), (x - problem.x_u).max()):.1e}")
  print(f"  first input u_0 = {np.array2string(U[:, 0, 0], precision=4)}, final state |x_N| = {np.abs(X[:, -1, :]).max():.3f}")


def structure(problem: ChainMassScenarioProblem, out: Path) -> Path:
  qp = QP(**problem.matrices)
  kkt = MultistageKKT.from_matrices(qp.P, qp.A, qp.G)
  L = plot.dense_factor(qp)
  print(f"n = {kkt.n}: {kkt.stages} stages and an arrow {kkt.arrow_width} wide")
  print("block_info (start, diag_size, off_diag_size):", [tuple(b) for b in kkt.block_info])
  print(f"L: {int((np.tril(L) != 0).sum())} nonzeros, the symbolic pattern: {np.array_equal(np.tril(L) != 0, kkt.factor_pattern.toarray())}")
  changes = kkt.stage_changes(L)
  if not changes:
    print("every stage of L has the pattern of the one before")
  for c in changes:
    print(f"  stage {c.stage} {c.kind}: shape {c.previous_shape} -> {c.shape}, {len(c.added)} entries added, {len(c.removed)} removed")
  kernels = kkt.stage_kernels(L)
  for kind in ("D", "B", "E"):
    for k in getattr(kernels, kind):
      padded = f", stages {sorted(k.padded)} padded with zeros" if k.padded else ""
      print(f"  kernel {kind} {k.shape}: stages {k.stages[0]}-{k.stages[-1]}{padded}")

  import matplotlib

  matplotlib.use("Agg")
  import matplotlib.pyplot as plt

  fig, axes = plt.subplots(1, 3, figsize=(18, 6.6), facecolor="#fcfcfb")
  plot.draw(axes[0], plot.psi(qp), kkt, "Psi")
  plot.draw(axes[1], sparse.csc_array(np.tril(L)), kkt, "L")
  plot.draw_changes(axes[2], sparse.csc_array(np.tril(L)), kkt)
  fig.suptitle(f"chain-mass scenario problem, M = {problem.M}, Ns = {problem.Ns}, N = {problem.N}", fontsize=12)
  fig.tight_layout(rect=(0, 0, 1, 0.96))
  out.mkdir(parents=True, exist_ok=True)
  path = out / f"chain_mass_scenario_M{problem.M}_Ns{problem.Ns}_N{problem.N}.png"
  fig.savefig(path, dpi=130)
  plt.close(fig)
  return path


def write_c(problem: ChainMassScenarioProblem, backend: str, out: Path) -> None:
  """The multistage solver's ``setup``, ``solve`` and ``update`` as C, ahead of time."""
  from scaly.codegen import write_module

  m = _inputs(problem, backend)
  name = f"chain_mass_{backend}_M{problem.M}_Ns{problem.Ns}_N{problem.N}"
  for fun in build_solver(m["P"], m["A"], m["G"], SETTINGS, backend=backend, name=name):
    write_module(fun, out)
  sizes = {p.name: p.stat().st_size for p in sorted(out.glob(f"{name}_*.[ch]"))}
  print(f"C in {out}: " + ", ".join(f"{k} {v:,} B" for k, v in sizes.items()))


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("--M", type=int, default=2)
  parser.add_argument("--Ns", type=int, default=1)
  parser.add_argument("--N", type=int, default=15)
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--out", type=Path, default=Path("chain_mass_scenario"))
  parser.add_argument("--backend", choices=("dense", "sparse"), default="dense")
  parser.add_argument("--multistage", action="store_true", help="factor Psi by stages")
  parser.add_argument("--c-dir", type=Path, help="write the multistage solver's C here")
  args = parser.parse_args()
  problem = ChainMassScenarioProblem(args.M, args.Ns, args.N, args.seed)
  solve(problem, args.backend, args.multistage)
  print(f"figure: {structure(problem, args.out)}")
  if args.c_dir is not None:
    write_c(problem, args.backend, args.c_dir)


if __name__ == "__main__":
  main()
