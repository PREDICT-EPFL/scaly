"""Generate piqp_scaly's multistage solver for the oscillating masses (M = 2, T = 10) and time it.

    python generate.py OUT [--tree DIR] [--T 10] [--masses 2] [--check]

Writes OUT/setup and OUT/solve (write_module), OUT/glue.c (the board harness's adapter, with the
problem data as const arrays) and OUT/gen.json: generation times (build_solver, then write_module
of setup and solve), C source bytes and lines, workspace and frame bytes. With --check it also
solves on this machine through the JIT and compares with PIQP C++, as osc_mass.py --check does.
``--tree`` names the source tree under test (default: this checkout); its src, examples and
osc_mass.py are imported, ahead of anything installed.
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]

CT = {"float64": "double", "int32": "int32_t", "int64": "int64_t", "uint8": "uint8_t", "bool": "uint8_t"}


def flat(tree):
  return [x for part in tree for x in flat(part)] if isinstance(tree, (tuple, list)) else [tree]


def params(header: Path, fn: str) -> list[str]:
  proto = re.search(rf"^void {fn}\((.*?)\);", header.read_text(), re.M | re.S).group(1)
  return [p.strip().split()[-1].lstrip("*") for p in proto.split(",")][:-1]  # drop the workspace


def glue(out: Path, name: str, solver, q: dict, rec: dict) -> None:
  """The adapter bench.c calls: setup's inputs are const data, its results are solve's inputs."""
  vals = [np.asarray(v) for v in flat(solver.values(**{k: q[k] for k in solver.inputs}))]
  sin, sout, vout = rec["setup"]["inputs"], rec["setup"]["outputs"], rec["solve"]["outputs"]
  assert rec["solve"]["inputs"] == sout and len(vals) == len(sin)
  dt = lambda t: CT[t[2]]  # noqa: E731
  names_out = params(out / "solve" / f"{name}_solve.h", f"{name}_solve")[len(sout) :]
  i_iter, i_x = names_out.index("info_iter"), names_out.index("result_x")
  L = [
    f'#include <stdint.h>\n#include <math.h>\n#include "adapter.h"\n#include "{name}_setup.h"\n#include "{name}_solve.h"',
    'const char* SOLVER_NAME = "piqp_scaly";',
    "#define AL __attribute__((aligned(64)))",
  ]
  for k, (t, v) in enumerate(zip(sin, vals, strict=True)):
    assert v.size == t[1], (k, v.size, t[1])
    if dt(t) == "double":
      body = ",".join("INFINITY" if x == np.inf else "-INFINITY" if x == -np.inf else repr(float(x)) for x in v.ravel())
    else:
      body = ",".join(str(int(x)) for x in v.ravel())
    L.append(f"static const {dt(t)} in{k}[{max(t[1], 1)}] AL = {{{body or '0'}}};")
  L += [f"static {dt(t)} st{k}[{max(t[1], 1)}] AL;" for k, t in enumerate(sout)]
  L += [f"static {dt(t)} out{k}[{max(t[1], 1)}] AL;" for k, t in enumerate(vout)]
  L.append(f"static union {{ {name}_setup_workspace_t setup; {name}_solve_workspace_t solve; }} ws;")
  arr = lambda p, n, c="": "{" + ",".join(f"({c}void*){p}{k}" for k in range(n)) + "}"  # noqa: E731
  L.append(f"static const void* const setup_arg[] = {arr('in', len(sin), 'const ')};")
  L.append(f"static void* const setup_res[] = {arr('st', len(sout))};")
  L.append(f"static const void* const solve_arg[] = {arr('st', len(sout), 'const ')};")
  L.append(f"static void* const solve_res[] = {arr('out', len(vout))};")
  L.append(f"""int solver_setup(void) {{ return {name}_setup_abi(setup_arg, setup_res, &ws.setup); }}
void solver_solve(void) {{ {name}_solve_abi(solve_arg, solve_res, &ws.solve); }}
int solver_status(void) {{ return out0[0]; }}
int solver_solved(void) {{ return out0[0] == 0; }}
int solver_iters(void) {{ return out{i_iter}[0]; }}
int solver_n(void) {{ return {q["P"].shape[0]}; }}
const double* solver_x(void) {{ return out{i_x}; }}""")
  (out / "glue.c").write_text("\n".join(L) + "\n")


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("out", type=Path)
  ap.add_argument("--T", type=int, default=10)
  ap.add_argument("--masses", type=int, default=2)
  ap.add_argument("--check", action="store_true")
  ap.add_argument("--tree", type=Path, default=ROOT)
  a = ap.parse_args()
  tree = a.tree.resolve()
  # osc_mass.py puts its own examples first, so it must come from the same tree
  sys.path[:0] = [str(tree / "src"), str(tree / "examples"), str(tree / "examples" / "case_studies" / "multistage")]

  import osc_mass
  from scaly.codegen import write_module

  from piqp_scaly import build_solver

  q = osc_mass.problem(a.T, a.masses)
  name = f"osc_mass_sparse_multistage_T{a.T}"
  bounds = {k: q[k] for k in ("h_l", "h_u", "x_l", "x_u")}
  import scaly

  assert Path(scaly.__file__).is_relative_to(tree) and Path(osc_mass.__file__).is_relative_to(tree), (scaly.__file__, osc_mass.__file__)
  rec: dict = {"tree": str(tree), "T": a.T, "masses": a.masses, "n": q["P"].shape[0], "p": q["A"].shape[0], "m": q["G"].shape[0]}
  t0 = time.perf_counter()
  solver = build_solver(q["P"], q["A"], q["G"], **bounds, settings=osc_mass._settings(), backend=osc_mass._backend("multistage_dense_blocks"), name=name)
  rec["build_s"] = time.perf_counter() - t0
  for part, fun in (("setup", solver.setup), ("solve", solver.solve)):
    t1 = time.perf_counter()
    folder = a.out / part
    mod = write_module(fun, folder)
    files = sorted(f for f in folder.iterdir() if f.suffix in (".c", ".h"))
    rec[part] = {
      "write_s": time.perf_counter() - t1,
      "c_bytes": (folder / mod.source_name).stat().st_size,
      "c_lines": (folder / mod.source_name).read_bytes().count(b"\n"),
      "files_bytes": sum(f.stat().st_size for f in files),
      "workspace_bytes": mod.workspace_size,
      "frame_bytes": mod.frame_bytes,
      "inputs": [[str(e.type), e.type.storage_size, e.type.dtype.name] for e in mod.fun.inputs],
      "outputs": [[str(e.type), e.type.storage_size, e.type.dtype.name] for e in mod.fun.outputs],
    }
  rec["gen_s"] = time.perf_counter() - t0
  glue(a.out, name, solver, q, rec)
  if a.check:
    rec["check"] = osc_mass.check(a.T, "multistage_dense_blocks", a.masses)
  (a.out / "gen.json").write_text(json.dumps(rec, indent=1))
  s = rec["solve"]
  print(f"gen {rec['gen_s']:.1f} s (build {rec['build_s']:.1f}, setup {rec['setup']['write_s']:.1f}, solve {s['write_s']:.1f}); "
        f"solve.c {s['c_bytes'] / 1e3:.1f} kB / {s['c_lines']} lines; workspace {s['workspace_bytes']} B; check {rec.get('check')}")


if __name__ == "__main__":
  main()
