"""Compare the PIQP multistage solve lowerings at four lanes in fresh processes.

Run from the repository root with uv run internal/notes/range_ir_scalarize_2026_12/lowering_time.py.
Each pytest node keeps its checks against PIQP. Both runs use the default setup lowering.
The timings and source sizes cover only the solve function.
"""

import json
import os
import socket
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

CHILD = r"""
from dataclasses import fields, replace
from importlib import import_module
import json
import sys
from time import perf_counter, process_time

import numpy as np
import pytest
from scaly.codegen import aot, jit

node, backend, output, lowering = sys.argv[1:]
solve_name = f"piqp_{backend}_multistage_solve"
measurements = []
setup_lower = aot.lower_function

class Measure:
  @pytest.hookimpl(wrapper=True)
  def pytest_runtest_call(self, item):
    module = import_module("piqp_multistage.backends")
    cls = module.SparseMultistageSolver if backend == "sparse" else module.DenseMultistageSolver
    solve, lower, render, native = cls.solve, aot.lower_function, jit.render_c_module, jit.native_recipe

    def timed(fun, *args, **kwargs):
      if fun.name != solve_name:
        return setup_lower(fun, *args, **kwargs)
      start, start_cpu = perf_counter(), process_time()
      result = lower(fun, *args, **kwargs)
      measurements.append({"seconds": perf_counter() - start, "cpu_seconds": process_time() - start_cpu})
      return result

    def measured_module(fun, *args, **kwargs):
      result = render(fun, *args, **kwargs)
      if fun.name == solve_name:
        measurements[-1]["c_bytes"] = len(result.body.encode())
        measurements[-1]["lanes"] = result.recipe.lanes
        measurements[-1]["cpu_flags"] = result.recipe.cpu_flags
      return result

    def capture(solver):
      status = solve(solver)
      result = solver.result
      arrays = {f.name: getattr(result, f.name) for f in fields(result) if f.name != "info"}
      np.savez(output, status=int(status), iterations=result.info.iter, **arrays)
      return status

    with pytest.MonkeyPatch.context() as mp:
      mp.setattr(jit, "native_recipe", lambda command: replace(native(command), lanes=4))
      mp.setattr(aot, "lower_function", timed)
      mp.setattr(jit, "render_c_module", measured_module)
      mp.setattr(cls, "solve", capture)
      return (yield)

args = ["-q", "-p", "no:cacheprovider", node]
if lowering == "range":
  args.extend(("--range-ir", "--vector-width=4"))
code = pytest.main(args, plugins=[Measure()])
assert code == 0 and len(measurements) == 1, (code, measurements)
print("RESULT", json.dumps(measurements[0]))
"""


def run(node: str, backend: str, output: Path, lowering: str) -> dict:
  with tempfile.TemporaryDirectory() as cache:
    args = [sys.executable, "-c", CHILD, node, backend, str(output), lowering]
    proc = subprocess.run(args, capture_output=True, text=True, env={**os.environ, "SCALY_CACHE_DIR": cache}, check=False)
  if proc.returncode:
    raise RuntimeError(proc.stdout + proc.stderr)
  line = next(line for line in proc.stdout.splitlines() if line.startswith("RESULT "))
  return {**json.loads(line.removeprefix("RESULT ")), "pytest": proc.stdout.splitlines()[-2]}


def compare(default_path: Path, range_path: Path) -> dict:
  with np.load(default_path) as default, np.load(range_path) as ranged:
    assert default.files == ranged.files
    return {
      "status": [int(default["status"]), int(ranged["status"])],
      "iterations": [int(default["iterations"]), int(ranged["iterations"])],
      "array_equal": {name: bool(np.array_equal(default[name], ranged[name])) for name in default.files[2:]},
      "max_abs_x_difference": float(np.max(np.abs(default["x"] - ranged["x"]))),
    }


if __name__ == "__main__":
  print(json.dumps({"host": socket.gethostname(), "cc_opt": os.environ.get("SCALY_CC_OPT", "-O2")}), flush=True)
  selections = sys.argv[1:] or ["15-sparse", "15-dense", "40-sparse", "40-dense"]
  for selection in selections:
    horizon, backend = selection.split("-")
    node = f"tests/integration/test_piqp_multistage.py::test_stage_factorization_follows_piqp[2-{horizon}-{backend}]"
    with tempfile.TemporaryDirectory() as work:
      default_path, range_path = Path(work) / "default.npz", Path(work) / "range.npz"
      default = run(node, backend, default_path, "default")
      ranged = run(node, backend, range_path, "range")
      print(
        json.dumps(
          {
            "node": node,
            "default": default,
            "range_ir": ranged,
            "ratio": ranged["seconds"] / default["seconds"],
            "results": compare(default_path, range_path),
          },
          indent=2,
        ),
        flush=True,
      )
