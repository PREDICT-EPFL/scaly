"""Profile one generation and report the share of time in bufferize's statement sharing and its tagging rewrite.

Run from the repository root: python profile_share.py {chain,multi15,multi40} OUT
"""

import cProfile
from importlib import import_module
from pathlib import Path
import pstats
import sys

case, out = sys.argv[1], Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
if case == "chain":
    from benchmarks.harness import sweep

    run = lambda: sweep.build_kernel("chain", 9, "scaly", out)  # noqa: E731
else:
    from piqp_scaly import build_solver
    from piqp_scaly.multistage import SPARSE_MULTISTAGE
    from scaly.codegen import write_module
    from scaly.codegen.toolchain import find_c_compiler, native_recipe

    sys.path.insert(0, str(Path.cwd() / "examples" / "case_studies" / "multistage"))
    bench = import_module("benchmark")
    horizon = int(case[5:])
    q = bench.problem(2, horizon)
    bounds = {key: q[key] for key in ("h_l", "h_u", "x_l", "x_u")}
    solver = build_solver(q["P"], q["A"], q["G"], **bounds, settings=bench._settings(), backend=SPARSE_MULTISTAGE, name=f"m{horizon}")
    recipe = native_recipe(find_c_compiler().command)
    run = lambda: write_module(solver.solve, out, cpu=recipe.cpu, vector_width=recipe.vector_width, dialect=recipe.dialect, vector_libm=recipe.vector_libm)  # noqa: E731
profile = cProfile.Profile()
profile.runcall(run)
stats = pstats.Stats(profile)
total = stats.total_tt
rows = {f"{func[2]}": (cum, calls) for func, (_, calls, _, cum, _) in stats.stats.items() if func[0].endswith("bufferize.py")}
print(f"{case}: total {total:.2f} s")
for name in ("share", "flush", "tagged", "untagged", "bufferize", "_fuse", "__init__"):
    if name in rows:
        cum, calls = rows[name]
        print(f"  {name:10s} {cum:7.2f} s  {100 * cum / total:5.1f}%  calls {calls}")
