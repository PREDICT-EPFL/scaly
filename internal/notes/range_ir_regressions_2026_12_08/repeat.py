"""Time each already validated route five times in a fresh process, with alternating order."""

import argparse
import json
from pathlib import Path
from statistics import mean, median, stdev
import subprocess

from benchmarks.harness.provenance import cpu_settings, require_headline_settings


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("mode", choices=("diagnostic", "reference"))
  parser.add_argument("destination", type=Path)
  parser.add_argument("routes", nargs="+")
  parser.add_argument("--min-time", default="0.5s")
  args = parser.parse_args()
  mode, destination, routes = args.mode, args.destination, args.routes
  cells = {route: next((destination / route / "repeat_1").glob("*/scaly_*")) for route in routes}
  for sample in cells[routes[0]].glob("sample_*.bin"):
    assert all(sample.read_bytes() == (cells[route] / sample.name).read_bytes() for route in routes[1:]), sample.name
  times = {route: [] for route in routes}
  for repetition in range(5):
    offset = repetition % len(routes)
    for route in routes[offset:] + routes[:offset]:
      settings = require_headline_settings(False) if mode == "reference" else cpu_settings()
      assert settings["affinity"] == [3]
      path = destination / route / f"run_{repetition + 1}.json"
      result = subprocess.run(
        ["./benchmark", f"--benchmark_min_time={args.min_time}", "--benchmark_format=json"],
        cwd=cells[route],
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
      )
      gate, document = result.stdout.split("{", 1)
      assert "correctness ok" in gate, result.stdout
      report = json.loads("{" + document)
      path.write_text(json.dumps({"cpu": settings, "gate": gate.strip(), **report}, indent=2) + "\n")
      (row,) = report["benchmarks"]
      assert row["time_unit"] == "ns", row
      times[route].append(row["cpu_time"])
      if mode == "reference":
        require_headline_settings(False)
  default = median(times["0"])
  range_ir = median(times["1"])
  cv = {route: stdev(values) / mean(values) for route, values in times.items()}
  summary = {"median_ns": {"default": default, "range": range_ir}, "ratio": range_ir / default, "cv": cv, "times_ns": times}
  if "2" in times:
    summary["median_ns"]["narrow"] = median(times["2"])
  (destination / "timing.json").write_text(json.dumps(summary, indent=2) + "\n")
  print(f"{destination.parent.name} {destination.name}: median ns {summary['median_ns']}, {range_ir / default:.3f}x, CV {cv}")


if __name__ == "__main__":
  main()
