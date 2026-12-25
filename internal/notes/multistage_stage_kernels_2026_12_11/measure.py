"""C size and generation time of the multistage PIQP solvers on the oscillating masses (2 masses).

    uv run internal/notes/multistage_stage_kernels_2026_12_11/measure.py port 20 76 [--old DIR] [--out FILE]

``port`` is ``piqp_scaly``'s ``MULTISTAGE_DENSE_BLOCKS`` on this checkout. ``old`` is the old
``piqp_multistage`` sparse backend, read from ``DIR/examples`` (``git archive 767838fc
examples/piqp_multistage examples/piqp_sparse examples/piqp_dense``) with the two local changes
that let it take a problem without an arrow. One build per process: run each package and horizon
in its own process.

Each run prints one JSON record; ``--out`` appends it to a file. To compare against another
checkout's ``piqp_scaly``, copy this script into it and run it there. #626's results are in its
pull request.

The index tables are counted by ``tables.py``, from the compiler's metadata.

C is the source bytes ``write_module`` writes with the native recipe. Generation is tracing
(``build_solver``) plus ``write_module`` for setup, solve and update.
"""

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("package", choices=["port", "old"])
parser.add_argument("horizons", type=int, nargs="+")
parser.add_argument("--old")
parser.add_argument("--out")
args = parser.parse_args()

root = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(args.old) / "examples" if args.package == "old" else root / "examples"))
sys.path.insert(0, str(root / "examples"))

from scaly.codegen import write_module  # noqa: E402
from scaly.codegen.toolchain import find_c_compiler, native_recipe  # noqa: E402

from piqp_scaly.benchmark_problems import oscillating_masses  # noqa: E402

compiler = find_c_compiler()
assert compiler is not None
recipe = native_recipe(compiler.command)
# main before #624 named vector_width lanes
width = {"vector_width": recipe.vector_width} if hasattr(recipe, "vector_width") else {"lanes": recipe.lanes}

for N in args.horizons:
  q = oscillating_masses(N)
  t = time.perf_counter()
  if args.package == "port":
    from piqp_scaly import Settings, build_solver
    from piqp_scaly.multistage import MULTISTAGE_DENSE_BLOCKS

    s = build_solver(q.P, q.A, q.G, q.h_l, q.h_u, settings=Settings(), backend=MULTISTAGE_DENSE_BLOCKS, name=f"oscmass_T{N}")
    parts = {"setup": s.setup, "solve": s.solve, "update": s.update}
  else:
    from piqp_multistage.backends import build_solver as old_build_solver
    from piqp_sparse import Settings as OldSettings

    setup, solve, update = old_build_solver(q.P, q.A, q.G, OldSettings(), backend="sparse", name=f"oscmass_T{N}")
    parts = {"setup": setup, "solve": solve, "update": update}
  record = {"package": args.package, "N": N, "trace_s": round(time.perf_counter() - t, 2)}
  with tempfile.TemporaryDirectory() as work:
    for part, fun in parts.items():
      t = time.perf_counter()
      module = write_module(fun, Path(work) / part, cpu=recipe.cpu, **width, dialect=recipe.dialect, vector_libm=recipe.vector_libm)
      record[f"{part}_write_s"] = round(time.perf_counter() - t, 2)
      record[f"{part}_bytes"] = len(module.source)
  record["total_bytes"] = sum(record[f"{p}_bytes"] for p in parts)
  record["generation_s"] = round(record["trace_s"] + sum(record[f"{p}_write_s"] for p in parts), 2)
  print(json.dumps(record), flush=True)
  if args.out:
    with open(args.out, "a") as f:
      f.write(json.dumps(record) + "\n")
