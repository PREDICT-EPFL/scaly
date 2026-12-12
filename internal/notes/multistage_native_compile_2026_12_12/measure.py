import argparse
import ctypes
import json
import os
from pathlib import Path
import statistics
import subprocess
import time

import numpy as np
from scaly.codegen import jit
from tests.integration import test_piqp_multistage as test
from tests.integration import test_piqp_sparse as integration

parser = argparse.ArgumentParser()
parser.add_argument("shape", choices=("mpc_arrow", "banded_no_equalities"))
parser.add_argument("out", type=Path)
parser.add_argument("--profile", action="store_true")
parser.add_argument("--rewrite", choices=("noinline", "outline_all", "outline_all_inline"))
args = parser.parse_args()
out = args.out.resolve()
out.mkdir(parents=True)
root = Path(__file__).resolve().parent
problem = test.PROBLEMS[args.shape]()
settings = test.Settings()
name = "piqp_multistage_update" if args.shape == "mpc_arrow" else "piqp_banded_no_eq"
symbol = f"{name}_solve"
solver = test.build_solver(problem, settings, test.SPARSE_MULTISTAGE, name=name)
os.environ["SCALY_CACHE_DIR"] = str(out.parent / "setup-cache")
state = solver.setup(solver.values(**problem))
os.environ["SCALY_CACHE_DIR"] = str(out / "cache")

orig_render = jit._render_native
orig_run = subprocess.run
result = {"shape": args.shape, "symbol": symbol, "profile": args.profile, "rewrite": args.rewrite}


def render(fun, command):
    start = time.perf_counter()
    module = orig_render(fun, command)
    if fun.name != symbol:
        return module
    result["generation_s"] = time.perf_counter() - start
    result["recipe"] = repr(module.recipe)
    (out / "original.c").write_text(module.body)
    (out / "solve.h").write_text(module.header)
    return module


def run_compiler(command, *args_, **kwargs):
    if not isinstance(command, list):
        return orig_run(command, *args_, **kwargs)
    source = next((Path(path) for path in command if path.endswith(f"/{symbol}.c")), None)
    if source is None:
        return orig_run(command, *args_, **kwargs)
    text = source.read_text()
    if args.rewrite == "noinline":
        import re
        text = re.sub(r"static inline __attribute__\(\(always_inline\)\) void (lanes_\d+)\(", r"static __attribute__((noinline)) void \1(", text)
    elif args.rewrite:
        import sys
        sys.path.insert(0, str(root))
        from outline import outline_all
        text = outline_all(text, 50, "static inline" if args.rewrite == "outline_all_inline" else "static __attribute__((noinline))")
    if args.rewrite:
        variant = out / "variant.c"
        variant.write_text(text)
        command = [str(variant) if path == str(source) else path for path in command]
    result["source_bytes"] = len(text.encode())
    result["command"] = command
    if args.profile:
        command = [*command, "-ftime-report", "-save-temps=obj", "-fdump-tree-einline", "-fdump-tree-optimized"]
    start = time.perf_counter()
    completed = orig_run(command, *args_, **kwargs)
    result["compile_s"] = time.perf_counter() - start
    result["shared_bytes"] = Path(command[command.index("-o") + 1]).stat().st_size
    if args.profile:
        (out / "gcc.log").write_text(completed.stderr)
        obj, = list(source.parent.glob("*.o"))
        result["object_bytes"] = obj.stat().st_size
        result["object_sections"] = orig_run(["size", str(obj)], text=True, capture_output=True, check=True).stdout
    print(json.dumps(result), flush=True)
    return completed


jit._render_native = render
subprocess.run = run_compiler
try:
    ours = integration.run(solver, state)
finally:
    jit._render_native = orig_render
    subprocess.run = orig_run

ref = test.reference.solve(**problem, settings=settings, kkt_solver=test.reference.SPARSE_MULTISTAGE)
assert ours.status == ref.status == test.Status.SOLVED, (ours.status, ref.status)
assert ours.info["iter"] == ref.info["iter"], (ours.info["iter"], ref.info["iter"])
test.assert_same_result(ours.result, ref, rtol=1e-6)
result["status"], result["iterations"] = str(ours.status), int(ours.info["iter"])
result["max_abs_delta"] = {}
for key, expected in ref.variables.items():
    finite = np.isfinite(expected)
    result["max_abs_delta"][key] = float(np.abs(ours.result[key][finite] - expected[finite]).max(initial=0))

native_library = out / "native.so"
subprocess.run(
    ["gcc", "-O2", "-shared", "-fPIC", "-I", str(out), f"-DENTRY={symbol}_abi",
     f"-DWORKSPACE={symbol}_workspace_t", str(root / "native.c"), "-o", str(native_library)], check=True,
)
timer = ctypes.CDLL(str(native_library)).time_solves
timer.restype = ctypes.c_uint64
timer.argtypes = [ctypes.c_void_p, jit._C_VOID_PP, jit._C_VOID_PP, ctypes.c_void_p, ctypes.c_int]
orig_native_run = jit.CompiledFunction.run
timings = []


def time_native(self, inputs):
    if self._symbol != symbol:
        return orig_native_run(self, inputs)
    entry = self._entry

    def timed(arg, res, workspace):
        assert timer(entry, arg, res, workspace, 100) > 0
        for _ in range(7):
            ns = timer(entry, arg, res, workspace, 1000)
            assert ns > 0
            timings.append(ns / 1000)
        return entry(arg, res, workspace)

    self._entry = timed
    try:
        return orig_native_run(self, inputs)
    finally:
        self._entry = entry


jit.CompiledFunction.run = time_native
try:
    integration.run(solver, state)
finally:
    jit.CompiledFunction.run = orig_native_run
assert timings
result["solve_ns"] = statistics.median(timings)
result["native_batches_ns"] = timings
(out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result), flush=True)
