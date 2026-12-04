"""Attribute cycles to source lines in the two Unbumpercars C = 8 kernels."""

import argparse
from pathlib import Path
import shlex
import subprocess


def profile(cell, out):
  out.mkdir(parents=True)
  kernel, _, link = [shlex.split(line[2:]) for line in (cell / "compile.log").read_text().splitlines() if line.startswith("$ ")]
  obj = out / "kernel.o"
  exe = out / "benchmark"
  trace = out / "perf.data"
  kernel[kernel.index("-o") + 1] = str(obj)
  kernel.insert(1, "-g")
  link[link.index("kernel.o")] = str(obj)
  link[link.index("-o") + 1] = str(exe)
  recorder = [
    "perf",
    "record",
    "-e",
    "cycles:u",
    "-F",
    "997",
    "-o",
    str(trace),
    "--",
    str(exe),
    "--benchmark_min_time=1s",
    "--benchmark_filter=BM_ScalyUnbumpercarsLagHessC8",
  ]
  with (out / "profile.log").open("w") as log:
    for command in (kernel, link, recorder):
      print(shlex.join(command), file=log, flush=True)
      subprocess.run(command, cwd=cell, check=True, timeout=180, stdout=log, stderr=subprocess.STDOUT)
  for label, filename in (("timed", cell / "kernel.o"), ("profiled", obj)):
    subprocess.run(["objcopy", "--dump-section", f".text={out / label}.text", str(filename), str(out / f"{label}.o")], check=True)
  assert (out / "timed.text").read_bytes() == (out / "profiled.text").read_bytes()
  with (out / "perf-report.txt").open("w") as report:
    subprocess.run(
      ["perf", "report", "--stdio", "-i", str(trace), "--sort", "symbol,dso,srcline", "--percent-limit", "0.5"], stdout=report, check=True
    )


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("run", type=Path)
  parser.add_argument("out", type=Path)
  args = parser.parse_args()
  for revision in ("main", "branch"):
    profile(args.run.resolve() / revision / "sweep/unbumpercars/repeat_1/unbumpercars/scaly_C8", args.out.resolve() / revision)
