"""Compare flat lowering, repacked nests, and affine nests on two Hessians."""

import argparse
from filecmp import cmp
from importlib.metadata import version
import io
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import tarfile


ROOT = Path(__file__).resolve().parents[3]
CELLS = (("chain", 9), ("unbumpercars", 8))
VARIANTS = ("flat", "a", "b")
EVENT = "resyncs_or_nc_redirects:u"


def build_cell(cell: Path, workload: str, harvested_path: Path | None) -> None:
  import numpy as np

  from benchmarks.harness import compiler_version, configure_math_policy, gbench, object_bytes
  from benchmarks.harness.sweep import _harvested_inputs, _samples, build_kernel, codegen_deadline

  configure_math_policy()
  size = dict(CELLS)[workload]
  cell.mkdir(parents=True)
  with codegen_deadline(300):
    info = build_kernel(workload, size, "scaly", cell)
  if info["source_bytes"] > 50 * 1024**2:
    raise RuntimeError(f"{cell}: generated source exceeds 50 MiB")
  if harvested_path is None or workload != "unbumpercars":
    harvested = _harvested_inputs(workload, size)
  else:
    with np.load(harvested_path) as data:
      harvested = {name: data[name] for name in data.files}
  paths, expected = _samples(workload, size, info, cell, harvested=harvested, load_harvested=False)
  wrapper = gbench.write_cpp(info, cell, paths, expected)
  status, _, error = gbench.compile_kernel(info, cell, timeout=180)
  if status != "ok":
    raise RuntimeError(f"{cell}: {status}: {error}")
  details = {key: info[key] for key in ("benchmark", "source_bytes", "source_lines", "w_size")}
  details.update(
    compiler=compiler_version(*gbench.c_compiler()),
    cxx=compiler_version(*gbench.compiler()),
    executable_bytes=object_bytes(cell / "kernel.o")[0],
    harvested_inputs=harvested is not None,
  )
  (cell / "build.json").write_text(json.dumps(details, indent=2) + "\n")

  # Use the compiled reference check and a fixed call count for perf.
  symbol = gbench._kernel_symbol(info)
  inputs = ", ".join(f"g_{name}.data()" for _, name, _ in gbench._ordered_inputs(info))
  prefix = wrapper.read_text().split(f"static void {info['benchmark']}(", 1)[0].removeprefix('#include "benchmark/benchmark.h"\n')
  driver = cell / "count.cpp"
  driver.write_text(
    prefix
    + f"""
#include <cstdlib>

int main(int argc, char** argv) {{
  if (argc != 2 || correctness_check() != 0) return 2;
  const long count = std::strtol(argv[1], nullptr, 10);
  const void* arg[] = {{{inputs}}};
  void* res[] = {{g_out_0.data()}};
  static {symbol}_workspace_t workspace;
  for (long i = 0; i < count; ++i) {{
    if ({symbol}_abi(arg, res, &workspace) != 0) return 3;
  }}
  return 0;
}}
"""
  )
  _, math_libs = gbench.math_flags(*gbench.compiler())
  subprocess.run(
    [*gbench.compiler(), "-O3", *gbench.NATIVE_CFLAGS, "-std=c++17", driver.name, "kernel.o", "-o", "count", *math_libs, "-lm"],
    cwd=cell,
    check=True,
  )
  print(f"built {cell}", flush=True)


def build(args: argparse.Namespace) -> None:
  out = args.output
  refs = dict(zip(VARIANTS, (args.flat_ref, args.a_ref, args.b_ref), strict=True))
  revisions = {variant: subprocess.check_output(["git", "rev-parse", ref], cwd=ROOT, text=True).strip() for variant, ref in refs.items()}
  out.mkdir()
  settings = {
    "SCALY_VECTOR_LIBM": "glibc",
    "SCALY_CC": "gcc",
    "CXX": "clang++",
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "PYTHONHASHSEED": "0",
  }
  manifest = {
    "revisions": revisions,
    "harness_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
    "command": sys.argv,
    "host": platform.node(),
    "glibc": platform.libc_ver(),
    "python": platform.python_version(),
    "packages": {name: version(name) for name in ("casadi", "numpy", "scipy")},
    "environment": settings,
  }
  (out / "build.json").write_text(json.dumps(manifest, indent=2) + "\n")
  for variant, revision in revisions.items():
    source = out / f"{variant}-source"
    archive = subprocess.check_output(["git", "archive", "--format=tar", revision, "src/scaly"], cwd=ROOT)
    with tarfile.open(fileobj=io.BytesIO(archive)) as sources:
      sources.extractall(source, filter="data")
    for workload, _ in CELLS:
      cell = out / variant / workload
      env = {
        **os.environ,
        **settings,
        "PYTHONPATH": os.pathsep.join(map(str, (source / "src", ROOT))),
        "SCALY_CACHE_DIR": str(cell / "cache"),
        "SCALY_CASADI_IPOPT_CACHE": str(cell / "cache" / "casadi-ipopt"),
      }
      command = [sys.executable, __file__, "_build", str(cell), "--workload", workload]
      if args.harvested_unbumpercars is not None:
        command.extend(["--harvested-unbumpercars", str(args.harvested_unbumpercars)])
      subprocess.run(command, cwd=ROOT, env=env, check=True)
      if variant != "flat":
        flat = out / "flat" / workload
        for sample in [*flat.glob("sample_*.bin"), flat / "expected_dense.bin"]:
          if not cmp(sample, cell / sample.name, shallow=False):
            raise RuntimeError(f"{cell}: {sample.name} differs from flat")


def collect(args: argparse.Namespace) -> None:
  sys.path.insert(0, str(ROOT))
  from benchmarks.harness import gbench
  from benchmarks.harness.provenance import cpu_settings, require_headline_settings

  os.sched_setaffinity(0, {args.cpu})
  count = args.action == "count"
  rng = random.Random(0)
  runs = []
  manifest = args.output / ("counts.json" if count else "timings.json")
  for workload, size in CELLS:
    initial = list(VARIANTS)
    rng.shuffle(initial)
    for run in range(args.repetitions):
      offset = run % len(VARIANTS)
      variants = initial[offset:] + initial[:offset]
      for variant in variants:
        cell = args.output / variant / workload
        record = {"workload": workload, "size": size, "variant": variant, "run": run}
        if count:
          record["cpu"] = cpu_settings()
          path = cell / f"resyncs-{run}.csv"
          subprocess.run(
            ["perf", "stat", "-x,", "--no-big-num", "-e", EVENT, "-o", str(path), "--", "./count", str(args.calls)],
            cwd=cell,
            check=True,
            stdout=subprocess.DEVNULL,
          )
          fields = next(line.split(",") for line in path.read_text().splitlines() if EVENT in line)
          record.update(resyncs=int(fields[0]), calls=args.calls)
          print(f"{workload} {size} {variant} {record['resyncs']} resyncs / {args.calls} repeated calls", flush=True)
        else:
          record["cpu_before"] = require_headline_settings(False)
          info = json.loads((cell / "build.json").read_text())
          status, runtime_ns, note = gbench.run_kernel(info, cell, args.min_time)
          (cell / "benchmark.json").replace(cell / f"time-{run}.json")
          (cell / "run.log").replace(cell / f"time-{run}.log")
          record.update(status=status, cpu_ns=runtime_ns, note=note, cpu_after=require_headline_settings(False))
          print(f"{workload} {size} {variant} {status} {runtime_ns} ns / call", flush=True)
        runs.append(record)
        manifest.write_text(json.dumps({"command": sys.argv, "runs": runs}, indent=2) + "\n")
        if not count and status != "ok":
          raise RuntimeError(f"{cell}: {status}: {note}")


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("action", choices=["study", "build", "count", "time", "_build"])
  parser.add_argument("output", type=lambda path: Path(path).resolve())
  parser.add_argument("--flat-ref", default="c51a57cc")
  parser.add_argument("--a-ref", default="26a20db7")
  parser.add_argument("--b-ref", default="HEAD")
  parser.add_argument("--harvested-unbumpercars", type=lambda path: Path(path).resolve())
  parser.add_argument("--cpu", type=int, default=3, help="logical CPU for counters and timings")
  parser.add_argument("--repetitions", type=int, default=5)
  parser.add_argument("--calls", type=int, default=128, help="fixed number of calls under perf")
  parser.add_argument("--min-time", default="0.5s", help="minimum Google Benchmark run time")
  parser.add_argument("--workload", choices=dict(CELLS), help=argparse.SUPPRESS)
  args = parser.parse_args()
  if args.action == "_build":
    build_cell(args.output, args.workload, args.harvested_unbumpercars)
    return
  if args.action in ("study", "build"):
    build(args)
  if args.action in ("study", "count", "time"):
    collect(args)


if __name__ == "__main__":
  main()
