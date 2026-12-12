"""Median of each 27-cell sweep metric per route, and Range IR over the default lowering."""

import argparse
import csv
import statistics
import subprocess
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("out", type=Path)
parser.add_argument("--final", action="store_true", help="Show workspace in bytes and include the C snapshot sizes.")
args = parser.parse_args()
out = args.out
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
          scale = 8 if args.final and m == "workspace" else 1
          cell[m].append(scale * float(row[m]))

workspace = "workspace bytes" if args.final else "workspace"
print(
  f"| cell | run time ns (default -> range) | ratio | generation ms | compile ms | source bytes | constant bytes | executable bytes | {workspace} |"
)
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


def snapshot_sizes(revision_file):
  revision = (out / revision_file).read_text().strip()
  listing = subprocess.check_output(["git", "ls-tree", "-rl", revision, "--", "tests/baseline/c/"], text=True)
  return {Path(path).name: int(info.split()[-1]) for info, path in (line.split("\t") for line in listing.splitlines())}


if args.final:
  main, branch = snapshot_sizes("main.revision"), snapshot_sizes("range.revision")
  print("\n### C snapshot sizes\n")
  print("| File | Main bytes | Range IR bytes |\n| --- | ---: | ---: |")
  for name in sorted(main.keys() | branch.keys()):
    print(f"| `{name}` | {main.get(name, 'absent')} | {branch.get(name, 'absent')} |")
  print(f"| Total | {sum(main.values())} | {sum(branch.values())} |")
