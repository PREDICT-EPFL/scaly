"""Assign CPU timer samples to C lines without changing the kernel's machine code."""

import argparse
from collections import Counter
import json
from pathlib import Path
import shlex
import subprocess


def profile(cell: Path, out: Path, duration: str):
  out.mkdir()
  kernel, _, link = [shlex.split(line[2:]) for line in (cell / "compile.log").read_text().splitlines() if line.startswith("$ ")]
  original = cell / "kernel.o"
  with_debug = out / "kernel.o"
  sampler = out / "sample_pc.o"
  exe = out / "benchmark"
  kernel[kernel.index("-o") + 1] = str(with_debug)
  kernel.insert(1, "-gline-tables-only")
  link[link.index("kernel.o")] = str(with_debug)
  link[link.index("-o") + 1] = str(exe)
  link.extend(("-no-pie", str(sampler)))
  commands = [
    kernel,
    ["clang-20", "-O2", "-c", str(Path(__file__).with_name("sample_pc.c")), "-o", str(sampler)],
    link,
    ["objcopy", "--dump-section", f".text={out / 'baseline.text'}", str(original), str(out / "original.o")],
    ["objcopy", "--dump-section", f".text={out / 'profile.text'}", str(with_debug), str(out / "profile.o")],
  ]
  with (out / "compile.log").open("w") as log:
    for command in commands:
      print(shlex.join(command), file=log, flush=True)
      subprocess.run(command, cwd=cell, check=True, timeout=180, stdout=log, stderr=subprocess.STDOUT)
  assert (out / "baseline.text").read_bytes() == (out / "profile.text").read_bytes()
  # The executable opens the correctness sample files relative to its current directory.
  for path in cell.glob("*.bin"):
    (out / path.name).symlink_to(path)
  result = subprocess.run(
    [str(exe), f"--benchmark_min_time={duration}", "--benchmark_format=json"],
    cwd=out,
    check=True,
    capture_output=True,
    text=True,
    timeout=120,
  )
  assert "correctness ok" in result.stdout
  (out / "run.log").write_text(result.stdout + result.stderr)
  counts = Counter((out / "samples.pc").read_text().splitlines())
  assert sum(counts.values()) < 65536
  lookup = subprocess.run(
    ["llvm-symbolizer-20", f"--obj={exe}", "--output-style=JSON"],
    input="\n".join(counts) + "\n",
    check=True,
    capture_output=True,
    text=True,
  )
  records = []
  for line in lookup.stdout.splitlines():
    symbol = json.loads(line)
    symbol["samples"] = counts[symbol["Address"]]
    records.append(symbol)
  (out / "profile.json").write_text(json.dumps(records, indent=2) + "\n")
  by_line = Counter()
  for record in records:
    frames = record["Symbol"]
    leaf = frames[0]
    by_line[(leaf["FunctionName"], Path(leaf["FileName"]).name, leaf["Line"])] += record["samples"]
  print(f"{sum(counts.values())} CPU timer samples")
  for (function, source, line), samples in by_line.most_common(50):
    print(f"{samples:>6}  {function}  {source}:{line}")


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("cell", type=Path)
  parser.add_argument("out", type=Path)
  parser.add_argument("--duration", default="8s")
  args = parser.parse_args()
  profile(args.cell.resolve(), args.out.resolve(), args.duration)
