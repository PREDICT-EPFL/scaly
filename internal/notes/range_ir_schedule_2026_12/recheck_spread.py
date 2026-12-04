"""Rerun high-spread cells in fresh native processes."""

import argparse
import json
from pathlib import Path
from statistics import mean, median, stdev
import subprocess

from benchmarks.harness.provenance import require_headline_settings


def recheck(run, destination, selection):
  cells = {name: run / path for name, path in selection}
  raw = {name: [] for name in cells}
  for repetition in range(5):
    order = list(cells) if repetition % 2 == 0 else list(reversed(cells))
    for name in order:
      assert require_headline_settings(False)["affinity"] == [3]
      process = subprocess.run(
        ["./benchmark", "--benchmark_min_time=1s", "--benchmark_format=json"],
        cwd=cells[name],
        check=True,
        text=True,
        capture_output=True,
        timeout=30,
      )
      require_headline_settings(False)
      gate, result = process.stdout.split("{", 1)
      assert "correctness ok" in gate
      raw[name].append(json.loads("{" + result))
  destination.write_text(json.dumps(raw, indent=2) + "\n")
  for name, results in raw.items():
    times = [result["benchmarks"][0]["cpu_time"] for result in results]
    print(f"{name} ns: median {median(times):.2f}, range {min(times):.2f} to {max(times):.2f}, CV {100 * stdev(times) / mean(times):.2f}%")


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("run", type=Path)
  parser.add_argument("out", type=Path)
  parser.add_argument("--cell", nargs=2, action="append", metavar=("LABEL", "PATH"), help="cell directory relative to the run")
  args = parser.parse_args()
  recheck(
    args.run.resolve(),
    args.out,
    args.cell or [("explicit_product", "main/matvec/clang-20/explicit_product"), ("gram_fixed_8", "main/gram/clang-20/8")],
  )
