"""Compare the PIQP multistage solve lowerings at four lanes in fresh processes.

From the repository root, run with taskset -c CORE uv run and this script's path.
Each pytest node checks against PIQP. Both runs use the default setup lowering.
The timings and source sizes cover only the solve function. Set SCALY_PROFILE_DIR
to collect cProfile data and SCALY_SOURCE_DIR to keep generated C. Set
SCALY_PROBE_INITIAL=1 to compare the initialization and first iteration separately.
Set SCALY_PROBE_KKT=1 to compare the initial factor and linear solve.
Set SCALY_PROBE_ITERATIONS to a comma-separated list of later iteration limits.
Set SCALY_TRACE_KKT=1 to trace the last stage factor and primal iterate in the solver.
"""

import atexit
import json
import os
import socket
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

CHILD = r"""
import cProfile
from dataclasses import fields, replace
from importlib import import_module
import json
import os
from pathlib import Path
import sys
from time import perf_counter, process_time

import numpy as np
import pytest
from scaly.codegen import aot, jit

node, backend, output, lowering = sys.argv[1:]
solve_name = f"piqp_{backend}_multistage_solve"
case = node.split("[")[1].removesuffix("]")
measurements = []
setup_lower = aot.lower_function

class Measure:
  @pytest.hookimpl(wrapper=True)
  def pytest_runtest_call(self, item):
    module = import_module("piqp_multistage.backends")
    cls = module.SparseMultistageSolver if backend == "sparse" else module.DenseMultistageSolver
    solve, lower, render, native = cls.solve, aot.lower_function, jit.render_c_module, jit.native_recipe

    def timed(fun, *args, **kwargs):
      if fun.name in {"initial_solve", "initial_kkt"} or fun.name.startswith("iteration"):
        return lower(fun, *args, **kwargs)
      if fun.name != solve_name:
        return setup_lower(fun, *args, **kwargs)
      profiler = cProfile.Profile() if os.environ.get("SCALY_PROFILE_DIR") else None
      start, start_cpu = perf_counter(), process_time()
      result = lower(fun, *args, **kwargs) if profiler is None else profiler.runcall(lower, fun, *args, **kwargs)
      measurements.append({"seconds": perf_counter() - start, "cpu_seconds": process_time() - start_cpu})
      if profiler is not None:
        profiler.dump_stats(Path(os.environ["SCALY_PROFILE_DIR"]) / f"{case}-{lowering}.prof")
      return result

    def measured_module(fun, *args, **kwargs):
      result = render(fun, *args, **kwargs)
      if fun.name == solve_name:
        if folder := os.environ.get("SCALY_SOURCE_DIR"):
          (Path(folder) / f"{case}-{lowering}.c").write_text(result.body)
        measurements[-1]["c_bytes"] = len(result.body.encode())
        measurements[-1]["lanes"] = result.recipe.lanes
        measurements[-1]["cpu_flags"] = result.recipe.cpu_flags
      return result

    def capture(solver):
      if os.environ.get("SCALY_TRACE_KKT"):
        import ctypes
        import scaly as sc
        from piqp_sparse.solver import _Method

        factor_kkt, newton_step = _Method.factor_kkt, _Method.newton_step

        def trace_factor(self, state, params):
          result, scalings, factor, failed, changed = factor_kkt(self, state, params)
          tail = sc.print("SCALY_TRACE factor {} iteration {}", factor.L_tail, state["iter"])
          return result, scalings, factor._replace(L_tail=tail), failed, changed

        def trace_step(self, state, params):
          result = newton_step(self, state, params)
          return dict(result, x=sc.print("SCALY_TRACE x {} iteration {}", result["x"], result["iter"]))

        with pytest.MonkeyPatch.context() as hooks:
          hooks.setattr(_Method, "factor_kkt", trace_factor)
          hooks.setattr(_Method, "newton_step", trace_step)
          status = solve(solver)
        ctypes.CDLL(None).fflush(None)
      else:
        status = solve(solver)
      result = solver.result
      arrays = {f.name: getattr(result, f.name) for f in fields(result) if f.name != "info"}
      limits = os.environ.get("SCALY_PROBE_ITERATIONS", "")
      if limits or os.environ.get("SCALY_PROBE_INITIAL"):
        from piqp_sparse.solver import _method, _leaves

        # Call the generated functions directly so max_iter=0 isolates the initial KKT solve.
        if limits:
          probes = [(int(limit), f"iteration{limit}") for limit in limits.split(",")]
        else:
          probes = [(0, "initial"), (1, "iteration")]
        for limit, name in probes:
          method = _method(solver._structure, replace(solver.settings, max_iter=limit), name, solver.backend)
          variables, _, _ = method.solve_function(*solver._scaled)
          arrays[f"{name}_x"] = _leaves(variables)[0]
      if os.environ.get("SCALY_PROBE_KKT"):
        import scaly as sc
        from piqp_sparse.solver import Data, Scaling, _Method, _method

        method = _method(solver._structure, solver.settings, "probe", solver.backend)
        names = []

        @sc.function(method._data_layout.tree(), method._scaling_layout.tree(), sc.arg("AtA", method._AtA_type))
        def initial_kkt(data_tree, scaling_tree, AtA):
          p = method.params(Data(**method._data_layout.unpack(data_tree)), Scaling(**method._scaling_layout.unpack(scaling_tree)), AtA)
          recorded = {}
          factor_kkt, kkt_solve = _Method.factor_kkt, _Method.kkt_solve

          def factor(self, *args):
            state, scalings, factors, failed, changed = factor_kkt(self, *args)
            recorded.update({f"factor_{k}": v for k, v in factors._asdict().items()})
            return state, scalings, factors, failed, changed

          def substitute(self, p, scalings, factors, rhs):
            result = kkt_solve(self, p, scalings, factors, rhs)
            recorded.update(rhs_x=rhs.x, substituted_x=result.x)
            return result

          with pytest.MonkeyPatch.context() as hooks:
            hooks.setattr(_Method, "factor_kkt", factor)
            hooks.setattr(_Method, "kkt_solve", substitute)
            state = method.start(method.initial_state(), p)
          recorded["start_x"] = state["x"]
          names[:] = recorded
          return tuple(recorded.values())

        arrays.update(zip(names, initial_kkt(*solver._scaled), strict=True))
      np.savez(output, status=int(status), iterations=result.info.iter, **arrays)
      return status

    with pytest.MonkeyPatch.context() as mp:
      mp.setattr(jit, "native_recipe", lambda command: replace(native(command), lanes=4))
      mp.setattr(aot, "lower_function", timed)
      mp.setattr(jit, "render_c_module", measured_module)
      mp.setattr(cls, "solve", capture)
      return (yield)

args = ["-q", "-p", "no:cacheprovider", node]
if os.environ.get("SCALY_TRACE_KKT"):
  args.append("-s")
if lowering == "range":
  args.extend(("--range-ir", "--vector-width=4"))
code = pytest.main(args, plugins=[Measure()])
assert code == 0 and len(measurements) == 1, (code, measurements)
print("RESULT", json.dumps(measurements[0]))
"""


def run(node: str, backend: str, output: Path, lowering: str) -> dict:
  with tempfile.TemporaryDirectory() as cache:
    args = [sys.executable, "-c", CHILD, node, backend, str(output), lowering]
    load_before = os.getloadavg()
    proc = subprocess.run(args, capture_output=True, text=True, env={**os.environ, "SCALY_CACHE_DIR": cache}, check=False)
  if proc.returncode:
    raise RuntimeError(proc.stdout + proc.stderr)
  lines = proc.stdout.splitlines()
  line = next(line for line in lines if line.startswith("RESULT "))
  report = next(line for line in lines if line.startswith("1 passed"))
  return {
    **json.loads(line.removeprefix("RESULT ")),
    "pytest": report,
    **({"trace": [line for line in lines if line.startswith("SCALY_TRACE ")]} if os.environ.get("SCALY_TRACE_KKT") else {}),
    "load_before": load_before,
    "load_after": os.getloadavg(),
  }


def difference(a: np.ndarray, b: np.ndarray) -> dict:
  different = np.flatnonzero(a.view(np.uint64).ravel() != b.view(np.uint64).ravel())
  first = int(different[0]) if len(different) else None
  return {
    "different_entries": len(different),
    "first_index": first,
    "first_values": None if first is None else [float(a.flat[first]).hex(), float(b.flat[first]).hex()],
    "max_abs_difference": float(np.max(np.abs(a - b))),
  }


def trace_differences(default: list[str], ranged: list[str]) -> list[dict]:
  def parse(line: str) -> tuple[str, int, np.ndarray]:
    body, iteration = line.removeprefix("SCALY_TRACE ").rsplit(" iteration ", 1)
    quantity, data = body.split(" ", 1)
    return quantity, int(iteration), np.asarray(json.loads(data, parse_int=float), dtype=np.float64)

  out = []
  for a, b in zip(default, ranged, strict=True):
    if a == b:
      continue
    quantity, iteration, default_values = parse(a)
    other_quantity, other_iteration, range_values = parse(b)
    assert (quantity, iteration) == (other_quantity, other_iteration)
    out.append({"quantity": quantity, "iteration": iteration, **difference(default_values, range_values)})
  return out


def compare(default_path: Path, range_path: Path) -> dict:
  with np.load(default_path) as default, np.load(range_path) as ranged:
    assert default.files == ranged.files
    differences = {}
    for name in default.files:
      if name in {"x", "initial_x", "rhs_x", "substituted_x", "start_x"} or name.startswith("factor_L") or name.endswith("_x"):
        differences[name] = difference(default[name], ranged[name])
    return {
      "status": [int(default["status"]), int(ranged["status"])],
      "iterations": [int(default["iterations"]), int(ranged["iterations"])],
      "bitwise_equal": {name: default[name].tobytes() == ranged[name].tobytes() for name in default.files[2:]},
      "differences": differences,
    }


if __name__ == "__main__":
  measuring = Path.home() / ".scaly-measuring"
  try:
    with measuring.open("x") as f:
      f.write(f"piqp-lowering-time pid:{os.getpid()}\n")
  except FileExistsError:
    sys.exit("Another Scaly measurement holds the machine.")
  atexit.register(measuring.unlink)
  print(
    json.dumps(
      {
        "host": socket.gethostname(),
        "cpus": sorted(os.sched_getaffinity(0)),
        "cc_opt": os.environ.get("SCALY_CC_OPT", "-O2"),
        "profiled": bool(os.environ.get("SCALY_PROFILE_DIR")),
        "probe_initial": bool(os.environ.get("SCALY_PROBE_INITIAL")),
        "probe_iterations": os.environ.get("SCALY_PROBE_ITERATIONS", ""),
        "probe_kkt": bool(os.environ.get("SCALY_PROBE_KKT")),
        "trace_kkt": bool(os.environ.get("SCALY_TRACE_KKT")),
      }
    ),
    flush=True,
  )
  selections = sys.argv[1:] or ["15-sparse", "15-dense", "40-sparse", "40-dense"]
  for selection in selections:
    horizon, backend = selection.split("-")
    node = f"tests/integration/test_piqp_multistage.py::test_stage_factorization_follows_piqp[2-{horizon}-{backend}]"
    with tempfile.TemporaryDirectory() as work:
      default_path, range_path = Path(work) / "default.npz", Path(work) / "range.npz"
      default = run(node, backend, default_path, "default")
      ranged = run(node, backend, range_path, "range")
      traces = {}
      if "trace" in default:
        a, b = default.pop("trace"), ranged.pop("trace")
        traces = {"trace_lengths": [len(a), len(b)], "trace_differences": trace_differences(a, b)}
      print(
        json.dumps(
          {
            "node": node,
            "default": default,
            "range_ir": ranged,
            "wall_ratio": ranged["seconds"] / default["seconds"],
            "cpu_ratio": ranged["cpu_seconds"] / default["cpu_seconds"],
            "results": compare(default_path, range_path),
            **traces,
          },
          indent=2,
        ),
        flush=True,
      )
