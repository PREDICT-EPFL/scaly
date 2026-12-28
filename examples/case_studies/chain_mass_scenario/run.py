"""Solve the chain-mass scenario problem with a backend of ``examples/piqp_scaly`` and with PIQP, and compare them.

    uv run examples/case_studies/chain_mass_scenario/run.py [--M 2] [--Ns 1] [--N 15] [--seed 0]
        [--backend sparse|dense|multistage_dense_blocks] [--c-dir DIR]

Solves with the generated solver of ``--backend`` and with PIQP's own solver of the same kind, at
the benchmark's tolerances of 1e-6, and compares them: ``sparse_ldlt_cond`` for ``sparse``, the
dense interface for ``dense`` and ``sparse_multistage`` for ``multistage_dense_blocks``, which factors
``Psi`` by stages. ``--c-dir`` writes the solver's C ahead of time.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np

# piqp_scaly is a package in examples/, two levels up.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import scaly as sc  # noqa: E402
from piqp_scaly import reference  # noqa: E402
from scaly.solvers.generated.qp_ipm import (  # noqa: E402
  DENSE,
  FROM_SCALY_STATUS,
  INFO_FIELDS,
  MULTISTAGE_DENSE_BLOCKS,
  MatrixQPSolver as Solver,
  QPSettings as Settings,
  SOLUTION_FIELDS,
  SPARSE,
  build_qp_solver as build_solver,
)
from problem import ChainMassScenarioProblem  # noqa: E402

# the benchmark's PIQP settings, eps_abs = eps_rel = 1e-6
SETTINGS = Settings(eps_abs=1e-6, eps_rel=1e-6)
BACKENDS = {"sparse": SPARSE, "dense": DENSE, "multistage_dense_blocks": MULTISTAGE_DENSE_BLOCKS}


def _leaves(tree: Any) -> list[Any]:
  return [leaf for part in tree for leaf in _leaves(part)] if isinstance(tree, tuple) else [tree]


def _build(problem: ChainMassScenarioProblem, backend: str) -> tuple[Solver, dict[str, Any]]:
  m = problem.matrices
  name = f"chain_mass_{backend}_M{problem.M}_Ns{problem.Ns}_N{problem.N}"
  solver = build_solver(m["P"], m["A"], m["G"], m["h_l"], m["h_u"], m["x_l"], m["x_u"], settings=SETTINGS, backend=BACKENDS[backend], name=name)
  return solver, m


def _reference(m: dict[str, Any], backend: str) -> Any:
  if backend == "dense":
    return reference.solve_dense(**{k: v.toarray() if hasattr(v, "toarray") else v for k, v in m.items()}, settings=SETTINGS)
  kkt_solver = reference.SPARSE_MULTISTAGE if backend == "multistage_dense_blocks" else reference.SPARSE_LDLT_COND
  return reference.solve(**m, settings=SETTINGS, kkt_solver=kkt_solver)


def solve(problem: ChainMassScenarioProblem, backend: str) -> None:
  solver, m = _build(problem, backend)
  status, solution, info = solver.solve(solver.setup(solver.values(**m)))
  status = FROM_SCALY_STATUS.get(sc.ScalySolveStatus(int(status)))
  x = np.asarray(_leaves(solution)[SOLUTION_FIELDS.index("x")])
  info = {k: np.asarray(v).item() for k, v in zip(INFO_FIELDS, _leaves(info), strict=True)}
  ref = _reference(m, backend)
  X, U = problem.trajectories(x)
  print(f"piqp_scaly {backend}: {getattr(status, 'name', 'ERROR')}, {info['iter']} iterations, objective {info['primal_obj']:.6g}")
  print(f"PIQP {backend}: {ref.status.name}, {int(ref.info['iter'])} iterations, objective {ref.info['primal_obj']:.6g}")
  print(f"  max |x - x_PIQP| = {np.abs(x - ref.variables['x']).max():.1e}")
  print(
    f"  max |A x - b| = {np.abs(problem.A @ x - problem.b).max():.1e}, bounds violated by {max(0.0, (problem.x_l - x).max(), (x - problem.x_u).max()):.1e}"
  )
  print(f"  first input u_0 = {np.array2string(U[:, 0, 0], precision=4)}, final state |x_N| = {np.abs(X[:, -1, :]).max():.3f}")


def write_c(problem: ChainMassScenarioProblem, backend: str, out: Path) -> None:
  """The solver's ``setup``, ``solve`` and ``update`` as C, ahead of time."""
  from scaly.codegen import write_module

  solver, _ = _build(problem, backend)
  for fun in (solver.setup, solver.solve, solver.update):
    write_module(fun, out)
  name = solver.setup.name.removesuffix("_setup")
  sizes = {p.name: p.stat().st_size for p in sorted(out.glob(f"{name}_*.[ch]"))}
  print(f"C in {out}: " + ", ".join(f"{k} {v:,} B" for k, v in sizes.items()))


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("--M", type=int, default=2)
  parser.add_argument("--Ns", type=int, default=1)
  parser.add_argument("--N", type=int, default=15)
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--backend", choices=tuple(BACKENDS), default="multistage_dense_blocks")
  parser.add_argument("--c-dir", type=Path, help="write the solver's C here")
  args = parser.parse_args()
  problem = ChainMassScenarioProblem(args.M, args.Ns, args.N, args.seed)
  solve(problem, args.backend)
  if args.c_dir is not None:
    write_c(problem, args.backend, args.c_dir)


if __name__ == "__main__":
  main()
