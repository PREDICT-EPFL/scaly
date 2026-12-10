"""Median of each 27-cell sweep metric per route, and Range IR over the default lowering."""

import csv
import statistics
import sys
from pathlib import Path

out = Path(sys.argv[1])
metrics = ["runtime_ns", "codegen_ms", "compile_ms", "source_bytes", "source_constant_bytes", "executable_bytes", "workspace"]
rows: dict[tuple[str, str, int], dict[str, list[float]]] = {}
for route in ("default", "range"):
  for path in sorted(p for p in (out / route / "sweep").glob("*.csv") if not p.name.endswith(".summary.csv")):
    for row in csv.DictReader(path.open()):
      if row["backend"] != "scaly" or row.get("runtime_status") not in ("ok", "", None):
        continue
      cell = rows.setdefault((row["workload"], route, int(row["size"])), {m: [] for m in metrics})
      for m in metrics:
        if row[m] not in ("", None):
          cell[m].append(float(row[m]))

print("| cell | run time ns (default -> range) | ratio | generation ms | compile ms | source bytes | constant bytes | executable bytes | workspace |")
print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
for workload, size in sorted({(w, s) for w, _, s in rows}):
  d, r = rows.get((workload, "default", size)), rows.get((workload, "range", size))
  if not d or not r:
    print(f"| {workload} {size} | missing |")
    continue
  med = {k: {m: statistics.median(v[m]) if v[m] else float("nan") for m in metrics} for k, v in (("d", d), ("r", r))}
  cols = [f"{med['d']['runtime_ns']:.0f} -> {med['r']['runtime_ns']:.0f}", f"{med['r']['runtime_ns'] / med['d']['runtime_ns']:.2f}"]
  cols += [f"{med['d'][m]:.0f} -> {med['r'][m]:.0f}" for m in metrics[1:]]
  print(f"| {workload} {size} | " + " | ".join(cols) + " |")
