"""Replay the three issue examples that use standalone native drivers."""

import argparse
from collections import Counter
from importlib.metadata import version
import json
from math import prod
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys
from unittest.mock import patch

import numpy as np

import scaly
import scaly.codegen as codegen
import scaly.codegen.aot as aot
from scaly.codegen.jit import HOST_CFLAGS
from scaly.codegen.toolchain import no_gather_flags
from scaly.ir.program import ProgramOp, RangeKind, walk_program
from benchmarks.harness import compiler_version, gbench, math_flags
from benchmarks.harness.correctness import write_samples
from benchmarks.harness.provenance import collect, require_headline_settings, write

ROOT = Path.cwd()
PREVIOUS = Path(os.environ["SCALY_STUDY_BRANCH"]) / "internal/notes/range_ir_2026_12_02/issue71_studies"


def cpu_settings():
  settings = require_headline_settings(expected_boost=False)
  assert settings["affinity"] == [3], settings
  return settings


def save_json(path, value):
  path.write_text(json.dumps(value, indent=2) + "\n")


def program_counts(module):
  counts = {}
  for proc in module.program.args:
    if proc.op != ProgramOp.PROC:
      continue
    nodes = list(walk_program(proc))
    helpers = [n for n in nodes if n.op == ProgramOp.FOR and "vector_helper" in n.attrs]
    index_ops = {ProgramOp.DIV, ProgramOp.MOD}
    vector_index_ops = Counter(n.op.name for helper in helpers for n in walk_program(helper.args[1]) if n.dtype.is_integer and n.op in index_ops)
    counts[proc.attrs["name"]] = {
      "vector_helpers": len(helpers),
      "vector_div": vector_index_ops["DIV"],
      "vector_mod": vector_index_ops["MOD"],
      "all_integer_div": sum(n.dtype.is_integer and n.op == ProgramOp.DIV for n in nodes),
      "all_integer_mod": sum(n.dtype.is_integer and n.op == ProgramOp.MOD for n in nodes),
    }
  return counts


def run_fatrop(out, repetitions):
  replay = PREVIOUS / "issue71_fatrop_hessian_2026_12"
  sys.path.insert(0, str(replay))
  build = runpy.run_path(str(replay / "measure.py"))["build"]
  build.__globals__["CFLAGS"] = ("-O2", *HOST_CFLAGS)
  write_module = codegen.write_module

  def capture_module(*args, **kwargs):
    module = write_module(*args, **kwargs)
    save_json(out / "program-counts.json", program_counts(module))
    save_json(out / "lanes.json", lane_macros(("gcc",), HOST_CFLAGS, out / module.source_name))
    return module

  with patch.object(codegen, "write_module", capture_module):
    build(
      argparse.Namespace(out=out, lanes="auto", kernel="hess", december=False, guard=False, box_bounds=False, omit_pass=None, historical_affine=False)
    )

  entry = (out / "entry").read_text().strip()
  command = ["./time_kernel", "./kernel.so", entry, "inputs.bin"]
  subprocess.run([*command, "1", "check.bin"], cwd=out, check=True, capture_output=True, timeout=30)
  actual, expected = (np.fromfile(out / name) for name in ("check.bin", "reference.bin"))
  np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-13)
  error = float(np.max(np.abs(actual - expected)))
  save_json(out / "correctness.json", {"max_absolute_error": error, "max_normalized_error": error / max(1, float(np.max(np.abs(expected))))})
  print(f"{out} CasADi max absolute error {error:.3g}", flush=True)
  for index in range(1, repetitions + 1):
    cpu_settings()
    run = subprocess.run([*command, "200", "timed.bin"], cwd=out, check=True, capture_output=True, text=True, timeout=120)
    cpu_settings()
    samples = [float(value) for value in run.stdout.splitlines()]
    assert len(samples) == 200
    middle = samples[len(samples) // 2]
    save_json(out / f"{index}.json", {"batch_ns_per_call_sorted": samples, "upper_median_ns": middle})
    print(f"{out} process {index}: {middle / 1000:.3f} us", flush=True)


def inspect_guarded_fatrop(out):
  from scaly.solvers._stage import stage_oracles

  replay = runpy.run_path(str(PREVIOUS / "issue71_affine_derivatives_2026_12" / "measure.py"))
  problem = replay["paper_chain"](6).stage_problem()
  module = codegen.write_module(stage_oracles(problem).hess, out, cpu="native", lanes="auto", vector_libm="glibc")
  private = [
    {"procedure": proc.attrs["name"], "name": n.attrs["name"], "dtype": n.dtype.name, "shape": n.attrs["shape"]}
    for proc in module.program.args
    if proc.op == ProgramOp.PROC
    for n in walk_program(proc)
    if n.op == ProgramOp.BUFFER and n.attrs["address_space"] == "private" and prod(n.attrs["shape"]) == 42 * 39
  ]
  save_json(out / "direction-sized-buffers.json", private)


def lane_macros(cc, flags, source):
  macros = subprocess.check_output([*cc, *flags, "-dM", "-E", str(source)], text=True)
  lanes = re.search(r"^#define SCALY_LANES (\d+)$", macros, re.MULTILINE)
  assert "__AVX512F__" not in macros
  return {"lanes": int(lanes[1]) if lanes else None, "avx512f": False}


def product_input(kernel):
  if kernel == "gram":
    previous = runpy.run_path(str(PREVIOUS / "issue71_transpose_schedules_2026_12" / "measure.py"))
    values = np.random.default_rng(71).normal(size=(8, 16))
    return previous["gram"], "a", values, values @ values.T
  previous = runpy.run_path(str(PREVIOUS / "issue71_mapped_matvec_2026_12" / "measure.py"))
  rng = np.random.default_rng(0)
  weights = rng.normal(size=(12, 512))
  values = rng.normal(size=(64, 512))
  return previous["kernels"](weights)[kernel], "X", values, values @ weights.T


def product_schedule(module):
  proc = module.program.args[-1]
  nodes = list(walk_program(proc))
  reductions = [n for n in nodes if n.op == ProgramOp.FOR and n.args[0].attrs["kind"] == RangeKind.REDUCE]
  private = [n.attrs["shape"] for n in nodes if n.op == ProgramOp.BUFFER and n.attrs["address_space"] == "private"]
  layouts = Counter()
  helpers = []
  for n in nodes:
    if n.op == ProgramOp.FOR and "vector_helper" in n.attrs:
      helpers.append({"name": n.attrs["vector_helper"], "count": n.attrs["vector_count"], "single_group": n.attrs.get("vector_single", False)})
  for reduction in reductions:
    for n in walk_program(reduction):
      if n.op == ProgramOp.LOAD:
        a = n.args[0].attrs
        layouts[(a["buffer"], a.get("lane_layout"), a.get("lane_stride"))] += 1
  return {
    "private_shapes": private,
    "vector_helpers": helpers,
    "reduction_loads": [
      {"buffer": buffer, "layout": layout, "lane_stride": stride, "sites": sites} for (buffer, layout, stride), sites in layouts.items()
    ],
  }


def run_product(out, kernel, cc, lanes, repetitions, minimum):
  out.mkdir(parents=True)
  fun, input_name, values, expected = product_input(kernel)
  module = codegen.render_c_module(fun, cpu="native", lanes=lanes, vector_libm="none" if kernel == "gram" else "glibc")
  source = out / module.source_name
  source.write_text(module.source)
  (out / module.header_name).write_text(module.header)
  rows, cols = np.indices(expected.shape)
  info = {
    "name": kernel,
    "backend": "scaly",
    "source": source,
    "header": module.header_name,
    "inputs": [(input_name, values.size)],
    "n_rows": expected.shape[0],
    "n_cols": expected.shape[1],
    "nnz": expected.size,
    "rows": rows.ravel(),
    "cols": cols.ravel(),
    "w_size": module.workspace_size // 8,
    "benchmark": f"BM_{kernel}",
  }
  input_paths, expected_path = write_samples(out, {input_name: values}, expected)
  gbench.write_cpp(info, out, input_paths, expected_path)
  flags = (*HOST_CFLAGS, *no_gather_flags(cc), *(("-ffp-contract=off",) if kernel == "gram" else ()))
  provenance = collect(ROOT, gbench.compiler(), sys.argv)
  provenance.update(kernel_compiler=compiler_version(*cc), kernel_flags=("-O3", *flags, *math_flags(*cc)[0]), numpy_version=version("numpy"))
  write(out / "run", provenance)
  schedule = product_schedule(module)
  if kernel == "gram":
    schedule["transpose"] = "copied" if (128,) in map(tuple, schedule["private_shapes"]) else "in place"
  schedule.update(lane_macros(cc, flags, source))
  with patch.object(gbench, "c_compiler", return_value=cc), patch.object(gbench, "NATIVE_CFLAGS", flags):
    status, _, note = gbench.compile_kernel(info, out, timeout=180)
  if status != "ok":
    raise RuntimeError(f"{out}: {status}: {note}")
  assembly = subprocess.check_output(["objdump", "-d", str(out / "kernel.o")], text=True)
  schedule["gather_instructions"] = len(re.findall(r"\b(?:vpgather|vgather)\w+", assembly))
  save_json(out / "schedule.json", schedule)
  for index in range(1, repetitions + 1):
    cpu_settings()
    status, elapsed, note = gbench.run_kernel(info, out, minimum)
    cpu_settings()
    if status != "ok" or elapsed is None:
      raise RuntimeError(f"{out}: {status}: {note}")
    for filename in ("benchmark.json", "run.log"):
      (out / filename).rename(out / f"{index}-{filename}")
    print(f"{out} process {index}: {elapsed:.2f} ns", flush=True)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("kernel", choices=("fatrop", "fatrop_guarded", "mapped", "explicit_product", "gram"))
  parser.add_argument("out", type=Path)
  parser.add_argument("--repetitions", type=int, required=True)
  parser.add_argument("--compiler", choices=("gcc-13", "clang-20"), default="gcc-13")
  parser.add_argument("--lanes", type=lambda value: value if value == "auto" else int(value), choices=("auto", 4, 8), default="auto")
  parser.add_argument("--minimum", default="0.1s")
  args = parser.parse_args()
  assert Path(scaly.__file__).resolve().is_relative_to(ROOT / "src"), scaly.__file__
  assert Path(sys.prefix) == ROOT / ".venv", sys.prefix
  assert (aot.lower_function.__name__ == "lower") == (os.environ.get("SCALY_STUDY_RANGE_IR") == "1")
  cpu_settings()
  if args.kernel == "fatrop":
    run_fatrop(args.out, args.repetitions)
  elif args.kernel == "fatrop_guarded":
    inspect_guarded_fatrop(args.out)
  else:
    run_product(args.out, args.kernel, (args.compiler,), args.lanes, args.repetitions, args.minimum)


if __name__ == "__main__":
  main()
