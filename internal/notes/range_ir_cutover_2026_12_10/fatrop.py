"""Replay the Fatrop M = 6 paper-chain Hessian and check it against CasADi."""

import argparse
from hashlib import sha256
from inspect import signature
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import scaly
from scaly.codegen import write_module
from scaly.codegen.jit import HOST_CFLAGS
from scaly.solvers._stage import stage_oracles
from scaly.utils.names import c_ident

root = Path.cwd()
replay = Path(__file__).resolve().parent.parent / "range_ir_2026_12_02/issue71_studies/issue71_fatrop_hessian_2026_12"
sys.path[:0] = [str(root), str(replay)]

import november_paper as paper  # noqa: E402
from benchmarks.harness.provenance import require_headline_settings  # noqa: E402


def check_cpu():
  settings = require_headline_settings(expected_boost=False)
  assert settings["affinity"] == [3], settings


def save_json(path, data):
  path.write_text(json.dumps(data, indent=2) + "\n")


def measure(out, repetitions):
  assert Path(scaly.__file__).resolve().is_relative_to(root / "src"), scaly.__file__
  assert Path(sys.prefix) == root / ".venv", sys.prefix
  check_cpu()
  out.mkdir(parents=True)
  problem = paper.stage_problem(6, 25, guard=False, box_bounds=False)
  sample, reference = paper.sample_and_reference(6, 25, "hess", box_bounds=False)
  fun = stage_oracles(problem).hess
  width_option = "vector_width" if "vector_width" in signature(write_module).parameters else "lanes"
  module = write_module(fun, out, cpu="native", vector_libm="glibc", **{width_option: "auto"})
  symbol = c_ident(fun.name)
  inputs = ", ".join(f"arg[{i}]" for i in range(len(sample)))
  outputs = ", ".join(f"res[{i}]" for i in range(len(reference)))
  (out / "adapter.c").write_text(
    f'#include "{module.header_name}"\n'
    "int bench_entry(const double **arg, double **res, int *iw, double *w, int mem) {\n"
    f"  static {symbol}_workspace_t workspace;\n"
    f"  const void *inputs[] = {{{inputs}}};\n"
    f"  void *outputs[] = {{{outputs}}};\n"
    "  (void)iw; (void)w; (void)mem;\n"
    f"  return {symbol}_abi(inputs, outputs, &workspace);\n"
    "}\n"
  )
  assert tuple(x.shape for x in sample) == tuple(x.shape for x in fun.inputs)
  assert all(expected.shape == actual.shape or expected.size == actual.size == 0 for expected, actual in zip(reference, fun.outputs, strict=True))
  inputs = b"".join(x.astype(np.float64).tobytes() for x in sample)
  expected = np.concatenate([x.astype(np.float64).ravel() for x in reference])
  sizes = [len(sample), len(reference), 0, 0, 0, 0, *(x.size for x in (*sample, *reference))]
  (out / "inputs.bin").write_bytes(np.array(sizes, dtype=np.int64).tobytes() + inputs)
  source = (out / module.source_name).read_bytes()
  save_json(
    out / "build.json",
    {
      "scaly_path": str(Path(scaly.__file__).resolve()),
      "width_option": width_option,
      "input_shapes": [x.shape for x in sample],
      "output_shapes": [x.shape for x in reference],
      "input_data_sha256": sha256(inputs).hexdigest(),
      "source_bytes": len(source),
      "source_sha256": sha256(source).hexdigest(),
      "workspace_bytes": module.workspace_size,
    },
  )

  cflags = ("-O2", *HOST_CFLAGS)
  macros = subprocess.check_output(["gcc", *cflags, "-dM", "-E", module.source_name], cwd=out, text=True)
  width = re.search(r"^#define SCALY_(?:LANES|VECTOR_WIDTH) (\d+)$", macros, re.MULTILINE)
  assert width is not None and width[1] == "4" and "__AVX512F__" not in macros
  save_json(out / "lanes.json", {"lanes": int(width[1]), "avx512f": False})
  commands = [
    ["gcc", *cflags, "-g", "-shared", "-fPIC", module.source_name, "adapter.c", "-o", "kernel.so", "-lmvec", "-lm"],
    ["gcc", "-O2", str(replay / "time_kernel.c"), "-ldl", "-o", "time_kernel"],
  ]
  with (out / "compile.log").open("w") as log:
    for command in commands:
      print(" ".join(command), file=log, flush=True)
      subprocess.run(command, cwd=out, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=180)

  command = ["./time_kernel", "./kernel.so", "bench_entry", "inputs.bin"]
  subprocess.run([*command, "1", "check.bin"], cwd=out, check=True, capture_output=True, timeout=30)
  actual = np.fromfile(out / "check.bin")
  np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-13)
  error = float(np.max(np.abs(actual - expected)))
  save_json(out / "correctness.json", {"max_absolute_error": error, "max_normalized_error": error / max(1, float(np.max(np.abs(expected))))})
  print(f"{out} CasADi max absolute error {error:.3g}", flush=True)
  for index in range(1, repetitions + 1):
    check_cpu()
    run = subprocess.run([*command, "200", "timed.bin"], cwd=out, check=True, capture_output=True, text=True, timeout=120)
    check_cpu()
    samples = [float(value) for value in run.stdout.splitlines()]
    assert len(samples) == 200
    middle = samples[len(samples) // 2]
    save_json(out / f"{index}.json", {"batch_ns_per_call_sorted": samples, "upper_median_ns": middle})
    print(f"{out} process {index}: {middle / 1000:.3f} us", flush=True)


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("out", type=Path)
  parser.add_argument("--repetitions", type=int, required=True)
  args = parser.parse_args()
  measure(args.out, args.repetitions)
