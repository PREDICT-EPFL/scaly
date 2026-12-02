"""Build and compare the two Hessian kernels with flat and nested lowering."""

import argparse
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile


ROOT = Path(__file__).resolve().parents[3]
CELLS = (("chain", 9), ("unbumpercars", 8))
VARIANTS = ("flat", "nest")
EVENT = "resyncs_or_nc_redirects:u"


def build_cells(out: Path) -> None:
  from benchmarks.harness import gbench
  from benchmarks.harness.sweep import _samples, build_kernel

  for workload, size in CELLS:
    cell = out / workload
    cell.mkdir(parents=True)
    info = build_kernel(workload, size, "scaly", cell)
    paths, expected = _samples(workload, size, info, cell)
    wrapper = gbench.write_cpp(info, cell, paths, expected)
    status, _, error = gbench.compile_kernel(info, cell, timeout=180)
    if status != "ok":
      raise RuntimeError(f"{cell}: {error}")
    (cell / "benchmark-name").write_text(info["benchmark"] + "\n")

    # Use the same inputs, compiled kernel and correctness check for a fixed number of
    # calls under perf. The counter driver uses no timers or Google Benchmark loop.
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


def build(out: Path, flat_ref: str) -> None:
  archive = subprocess.check_output(["git", "archive", "--format=tar", flat_ref, "src/scaly"], cwd=ROOT)
  out.mkdir()
  with tarfile.open(fileobj=io.BytesIO(archive)) as sources:
    sources.extractall(out / "flat-source", filter="data")
  (out / "flat-ref").write_text(subprocess.check_output(["git", "rev-parse", flat_ref], cwd=ROOT, text=True))
  for variant, source in zip(VARIANTS, (out / "flat-source" / "src", ROOT / "src"), strict=True):
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(map(str, (source, ROOT)))}
    subprocess.run([sys.executable, __file__, "_build", str(out / variant)], cwd=ROOT, env=env, check=True)


def collect(args: argparse.Namespace) -> None:
  for workload, size in CELLS:
    for run in range(args.repetitions):
      variants = VARIANTS if run % 2 == 0 else VARIANTS[::-1]
      for variant in variants:
        cell = args.output / variant / workload
        if args.action == "count":
          record = cell / f"resyncs-{run}.csv"
          subprocess.run(
            ["perf", "stat", "-x,", "--no-big-num", "-e", EVENT, "-o", str(record), "--", "./count", str(args.calls)],
            cwd=cell,
            check=True,
            stdout=subprocess.DEVNULL,
          )
          fields = next(line.split(",") for line in record.read_text().splitlines() if EVENT in line)
          print(f"{workload} {size} {variant} {int(fields[0])} resyncs / {args.calls} repeated calls")
        else:
          name = (cell / "benchmark-name").read_text().strip()
          result = subprocess.check_output(
            ["./benchmark", f"--benchmark_min_time={args.min_time}", "--benchmark_format=json", f"--benchmark_filter={name}"],
            cwd=cell,
            text=True,
          )
          first = result.index("{")
          (cell / f"time-{run}.json").write_text(result[first:])
          sample = json.loads(result[first:])["benchmarks"][0]
          print(f"{workload} {size} {variant} {sample['real_time']} {sample['time_unit']} / call")


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("action", choices=["build", "count", "time", "_build"])
  parser.add_argument("output", type=lambda path: Path(path).resolve())
  parser.add_argument("--flat-ref", help="Git revision immediately before the lowering and widening changes")
  parser.add_argument("--repetitions", type=int, default=3)
  parser.add_argument("--calls", type=int, default=128, help="fixed number of calls under perf")
  parser.add_argument("--min-time", default="0.5s", help="minimum Google Benchmark run time")
  args = parser.parse_args()
  if args.action == "_build":
    build_cells(args.output)
  elif args.action == "build":
    if not args.flat_ref:
      parser.error("build requires --flat-ref")
    build(args.output, args.flat_ref)
  else:
    collect(args)


if __name__ == "__main__":
  main()
