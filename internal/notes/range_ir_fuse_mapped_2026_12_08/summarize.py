"""Median runtime and caller workspace per cell and route from run.sh's output, with Range IR over the default lowering.

Usage: uv run internal/notes/range_ir_fuse_mapped_2026_12_08/summarize.py OUT_DIR
"""

import csv
import statistics
import sys
from pathlib import Path

out = Path(sys.argv[1])
routes = ("default", "range", "main-range")
cells: dict[tuple[str, int], dict[str, list[float]]] = {}
sizes: dict[tuple[str, int], dict[str, list[float]]] = {}
for route in routes:
  for path in sorted((out / route).glob("*.csv")):
    if path.name.endswith(".summary.csv"):
      continue
    for row in csv.DictReader(path.open()):
      assert row["compile_status"] == "ok" and row["runtime_status"] == "ok", row
      key = row["workload"], int(row["size"])
      cells.setdefault(key, {}).setdefault(route, []).append(float(row["runtime_ns"]))
      sizes.setdefault(key, {})[route] = [int(row["source_bytes"]), float(row["codegen_ms"]), float(row["compile_ms"]), int(row["workspace"])]
print(
  "| cell | default µs | main Range µs | branch Range µs | branch / default | branch / main | runs | C bytes main -> branch"
  " | generation ms main -> branch | compile ms main -> branch | workspace B default, main, branch |"
)
print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
for (workload, size), runs in cells.items():
  m = {r: statistics.median(runs[r]) / 1000 for r in routes}
  spread = max(max(v) / min(v) for v in runs.values())
  print(
    f"| {workload} {size} | {m['default']:.2f} | {m['main-range']:.2f} | {m['range']:.2f} | {m['range'] / m['default']:.3f} | "
    f"{m['range'] / m['main-range']:.3f} | {len(runs['range'])}, max/min {spread:.3f} | {sizes[workload, size]['main-range'][0]:,} -> {sizes[workload, size]['range'][0]:,} | "
    f"{sizes[workload, size]['main-range'][1]:.0f} -> {sizes[workload, size]['range'][1]:.0f} | "
    f"{sizes[workload, size]['main-range'][2]:.0f} -> {sizes[workload, size]['range'][2]:.0f} | "
    f"{', '.join(f'{sizes[workload, size][r][3]:,}' for r in ('default', 'main-range', 'range'))} |"
  )
