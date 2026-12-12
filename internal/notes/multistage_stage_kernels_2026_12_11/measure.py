"""C size, generation time and largest index table of the multistage PIQP solvers on the oscillating masses (2 masses).

    uv run internal/notes/multistage_stage_kernels_2026_12_11/measure.py port 20 76 [--range] [--old DIR] [--out FILE]

``port`` is ``piqp_scaly``'s ``SPARSE_MULTISTAGE`` on this checkout. ``old`` is the old
``piqp_multistage`` sparse backend, read from ``DIR/examples`` (``git archive 767838fc
examples/piqp_multistage examples/piqp_sparse examples/piqp_dense``) with the two local changes
that let it take a problem without an arrow. ``--range`` lowers through Range IR, the default once
#624 lands; to measure on #624's compiler, put its ``src`` first on ``PYTHONPATH`` and run with
``uv run --no-sync``. One build per process: run each package and horizon in its own process.

``measurements.jsonl`` holds the runs on main's compiler and on #624's, one process each, run one
after another; ``branch`` is this checkout and ``port`` main's ``piqp_scaly``, measured from a
checkout of main with this script and ``oscillating_masses`` copied in.

C is the source bytes ``write_module`` writes with the native recipe. Generation is tracing
(``build_solver``) plus ``write_module`` for setup, solve and update.
"""

import argparse
import json
import re
import sys
import tempfile
import time
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("package", choices=["port", "old"])
parser.add_argument("horizons", type=int, nargs="+")
parser.add_argument("--range", action="store_true")
parser.add_argument("--old")
parser.add_argument("--out")
args = parser.parse_args()

root = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(args.old) / "examples" if args.package == "old" else root / "examples"))
sys.path.insert(0, str(root / "examples"))

import scaly.codegen.aot as aot  # noqa: E402
from scaly.codegen import write_module  # noqa: E402
from scaly.codegen.toolchain import find_c_compiler, native_recipe  # noqa: E402

if args.range:
  import scaly.passes.range as range_ir

  aot.lower_function = lambda fun, *, lanes=1, **kw: range_ir.lower_function_range(fun, vector_width=lanes, **kw)

from piqp_scaly.benchmark_problems import oscillating_masses  # noqa: E402

compiler = find_c_compiler()
assert compiler is not None
recipe = native_recipe(compiler.command)
# #624 renames lanes to vector_width
width = {"vector_width": recipe.vector_width} if hasattr(recipe, "vector_width") else {"lanes": recipe.lanes}
TABLE = re.compile(r"static const (?:u?int\w+|bool) \w+\[(\d+)\]")

for N in args.horizons:
  q = oscillating_masses(N)
  t = time.perf_counter()
  if args.package == "port":
    from piqp_scaly import Settings, build_solver
    from piqp_scaly.multistage import SPARSE_MULTISTAGE

    s = build_solver(q.P, q.A, q.G, q.h_l, q.h_u, settings=Settings(), backend=SPARSE_MULTISTAGE, name=f"oscmass_T{N}")
    parts = {"setup": s.setup, "solve": s.solve, "update": s.update}
  else:
    from piqp_multistage.backends import build_solver as old_build_solver
    from piqp_sparse import Settings as OldSettings

    setup, solve, update = old_build_solver(q.P, q.A, q.G, OldSettings(), backend="sparse", name=f"oscmass_T{N}")
    parts = {"setup": setup, "solve": solve, "update": update}
  record = {"package": args.package, "N": N, "lowering": "range" if args.range else "default", "trace_s": round(time.perf_counter() - t, 2)}
  with tempfile.TemporaryDirectory() as work:
    for part, fun in parts.items():
      t = time.perf_counter()
      module = write_module(fun, Path(work) / part, cpu=recipe.cpu, **width, dialect=recipe.dialect, vector_libm=recipe.vector_libm)
      record[f"{part}_write_s"] = round(time.perf_counter() - t, 2)
      record[f"{part}_bytes"] = len(module.source)
      record[f"{part}_max_table"] = max((int(x) for x in TABLE.findall(module.source)), default=0)
  record["total_bytes"] = sum(record[f"{p}_bytes"] for p in parts)
  record["generation_s"] = round(record["trace_s"] + sum(record[f"{p}_write_s"] for p in parts), 2)
  print(json.dumps(record), flush=True)
  if args.out:
    with open(args.out, "a") as f:
      f.write(json.dumps(record) + "\n")
