import argparse
from collections import defaultdict
from contextlib import contextmanager
import functools
import hashlib
from importlib import import_module
import json
from pathlib import Path
import resource
import subprocess
import sys

parser = argparse.ArgumentParser()
parser.add_argument("case", choices=("chain", "multi15", "multi40", "cvx", "first"))
parser.add_argument("out", type=Path)
parser.add_argument("--counts", action="store_true")
args = parser.parse_args()
out = args.out.resolve()
root = Path.cwd()
out.mkdir(parents=True)
counts = defaultdict(lambda: [0, 0])


def inspect_calls():
    from scaly.ir import match, program, range as range_ir, spec
    from scaly.passes.program.scheduling import schedule_values

    def instrument(original, label, size):
        @functools.wraps(original)
        def wrapped(*args, **kwargs):
            frame = sys._getframe(1)
            key = f"{label} {frame.f_globals.get('__name__')}.{frame.f_code.co_qualname}"
            result = original(*args, **kwargs)
            if label == "walk":
                def counted():
                    for node in result:
                        counts[key][1] += 1
                        yield node
                counts[key][0] += 1
                return counted()
            counts[key][0] += 1
            counts[key][1] += size(args, result)
            return result
        return wrapped

    for original, label, size in (
        (range_ir.toposort, "toposort", lambda args, result: len(result)),
        (program.walk_program, "walk", None),
        (schedule_values, "schedule", lambda args, result: len(args[0])),
    ):
        wrapper = instrument(original, label, size)
        for name, module in tuple(sys.modules.items()):
            if name.startswith("scaly.") and module is not None:
                for symbol, func in tuple(vars(module).items()):
                    if func is original:
                        setattr(module, symbol, wrapper)
    check = spec.Spec.check

    def count_rules(self, node):
        counts[f"rule checks {type(node).__name__}"][0] += 1
        return check(self, node)

    spec.Spec.check = count_rules


def save(result):
    usage = {who: resource.getrusage(getattr(resource, f"RUSAGE_{who.upper()}")).ru_maxrss for who in ("self", "children")}
    result = dict(result, peak_rss_kib=usage)
    (out / "result.json").write_text(json.dumps(result, indent=2, default=str) + "\n")


def hashes(folder):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir() if p.suffix in (".c", ".h")}


if args.case == "chain":
    from benchmarks.harness import sweep

    if args.counts:
        inspect_calls()
        sweep.build_kernel("chain", 9, "scaly", out)
    else:
        row, _ = sweep.run_cell("chain", 9, "scaly", out, codegen_timeout=300, compile_timeout=240,
                                max_source_mb=50, benchmark_min_time="0.35s", load_harvested=False)
        save(dict(row, hashes=hashes(out)))
        assert row["runtime_status"] == "ok", row
elif args.case == "first":
    if args.counts:
        from scaly.codegen import jit
        from tests.integration import test_piqp_multistage as test

        problem = test.PROBLEMS["mpc_arrow"]()
        solver = test.build_solver(problem, test.Settings(), test.SPARSE_MULTISTAGE, name="piqp_multistage_update")
        inspect_calls()
        from scaly.function.model import as_concrete

        module = jit._render_native(as_concrete(solver.solve), ("gcc",))
        (out / "solve.c").write_text(module.body)
        (out / "solve.h").write_text(module.header)
    else:
        subprocess.run([sys.executable, str(Path(__file__).with_name("first.py")), "mpc_arrow", str(out / "first")], check=True)
else:
    import numpy as np
    from piqp_scaly import SPARSE, Settings, build_solver, reference
    from piqp_scaly.multistage import SPARSE_MULTISTAGE
    from scaly.codegen import write_module
    from scaly.codegen.toolchain import find_c_compiler, native_recipe

    case = "maros_meszaros" if args.case == "cvx" else "multistage"
    sys.path.insert(0, str(root / "examples" / "case_studies" / case))
    bench = import_module("benchmark")
    if args.case == "cvx":
        q = bench.mm.load("CVXQP1_M")
        backend, setting, name = SPARSE, Settings(), "piqp_sparse_CVXQP1_M"
        build_args = ("CVXQP1_M", out)
        ref_backend = reference.SPARSE_LDLT_COND
        unpack = bench._scaly_outputs
    else:
        horizon = int(args.case[5:])
        q = bench.problem(2, horizon)
        backend, setting, name = SPARSE_MULTISTAGE, bench._settings(), f"chain_mass_sparse_multistage_M2_N{horizon}"
        build_args = (2, horizon, "sparse_multistage", out)
        ref_backend = reference.SPARSE_MULTISTAGE
        unpack = bench._outputs
    if args.counts:
        bounds = {key: q[key] for key in ("h_l", "h_u", "x_l", "x_u")}
        solver = build_solver(q["P"], q["A"], q["G"], **bounds, settings=setting, backend=backend, name=name)
        recipe = native_recipe(find_c_compiler().command)
        inspect_calls()
        write_module(solver.solve, out, cpu=recipe.cpu, vector_width=recipe.vector_width,
                     dialect=recipe.dialect, vector_libm=recipe.vector_libm)
    else:
        bench.build(*build_args)
        native = json.loads(subprocess.check_output([str(out / "run"), str(out), "0.35"], text=True))
        expected = reference.solve(**q, settings=setting, kkt_solver=ref_backend)
        actual = unpack(out)
        status = bench._status(int(actual["status"][0]), scaly=True) if args.case == "cvx" else bench._status(int(actual["status"][0]))
        assert status.upper() == expected.status.name == "SOLVED", (status, expected.status.name)
        assert int(actual["iter"][0]) == int(expected.info["iter"])
        np.testing.assert_allclose(actual["x"], expected.variables["x"], atol=1e-6, rtol=1e-6)
        build = json.loads((out / "build.json").read_text())
        save(dict(build=build, native=native, status=status, iterations=int(actual["iter"][0]),
                  max_abs_x=float(np.abs(actual["x"] - expected.variables["x"]).max()), hashes=hashes(out / "solve")))

if args.counts:
    save(dict(counts=dict(sorted(counts.items())), hashes={str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest()
                                                         for p in sorted(out.rglob("*")) if p.suffix in (".c", ".h")}))
