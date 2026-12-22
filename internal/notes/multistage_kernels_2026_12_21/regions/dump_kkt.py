"""Write the KKT blocks of the oscillating masses after setup, as a C header for kernels.c.

    python dump_kkt.py OUT.h --tree TREE --masses M [--T 10]

TREE is the Scaly source tree to build the solver from. The blocks are PIQP's multistage blocks of
the scaled problem: ``P_D*``, ``AtA_D*`` and ``AtA_B*`` (the stage and coupling blocks of P and
AᵀA), ``AT_D*`` and ``AT_B*`` (Aᵀ by stage and coupling) and ``GT_D*`` (Gᵀ by stage), each row-major.
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("out")
  ap.add_argument("--tree", required=True)
  ap.add_argument("--masses", type=int, required=True)
  ap.add_argument("--T", type=int, default=10)
  args = ap.parse_args()
  tree = Path(args.tree).resolve()
  sys.path[:0] = [str(tree / "src"), str(tree / "examples"), str(tree / "examples/case_studies/multistage")]
  import osc_mass as o
  from piqp_scaly import build_solver

  q = o.problem(args.T, args.masses)
  bounds = {a: q[a] for a in ("h_l", "h_u", "x_l", "x_u")}
  s = build_solver(q["P"], q["A"], q["G"], **bounds, settings=o._settings(), backend=o._backend("multistage_dense_blocks"), name="t")
  state = s.setup(s.values(**q))

  def flat(t):
    return [leaf for part in t for leaf in flat(part)] if isinstance(t, (tuple, list)) else [np.asarray(t).ravel()]

  leaves = flat(state)
  out = Path(args.out)
  names = _field_names(args.masses, args.T, tree)
  assert len(names) == len(leaves), (len(names), len(leaves))
  lines = []
  for (size, name), a in zip(names, leaves, strict=True):
    if not name.startswith("kkt_") or name.startswith("kkt_system"):
      continue
    assert a.size == size, (name, a.size, size)
    body = ",".join(repr(float(v)) for v in a)
    lines.append(f"static const double {name[4:]}[{size}] __attribute__((aligned(64))) = {{{body}}};")
  out.write_text("\n".join(lines) + "\n")
  print(f"wrote {out}: {len(lines)} blocks")


def _field_names(masses: int, T: int, tree: Path) -> list[tuple[int, str]]:
  """The state's fields in order, from the header generate.py wrote for this M."""
  root = tree / "benchmarks/results/multistage_kernels_2026_12_21/regions/scaly" / f"M{masses}" / "solve"
  header = next(root.glob("*_solve.h")).read_text()
  found = re.findall(rf"double data\[(\d+)\]; \}} osc_mass_sparse_multistage_T{T}_solve_((?:problem|preconditioner|kkt)\w*)_t;", header)
  return [(int(n), name) for n, name in found]


if __name__ == "__main__":
  main()
