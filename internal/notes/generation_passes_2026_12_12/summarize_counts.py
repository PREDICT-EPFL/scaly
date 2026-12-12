"""Tabulate `study.sh counts`: traversal and verification work per case, and whether the C matches.

Run from the repository root with the counts output folder, normally benchmarks/results/issue-598/counts.
"""

import json
import sys
from pathlib import Path

raw = Path(sys.argv[1]) / "raw"
cases = ("chain", "multi15", "multi40", "cvx", "first")
labels = {"chain": "chain M=9", "multi15": "multistage N=15", "multi40": "multistage N=40", "cvx": "CVXQP1_M", "first": "first PIQP multistage solve"}


def load(variant, case):
  return json.loads((raw / variant / "counts" / case / "result.json").read_text())


def total(counts, prefix, field):
  return sum(v[field] for k, v in counts.items() if k.startswith(prefix))


print("| Case | toposort calls | toposort visits | walk_program visits | schedule_values calls | Range rule checks | Program rule checks | C |")
print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
for case in cases:
  before, after = load("before", case), load("after", case)
  b, a = before["counts"], after["counts"]
  cells = [
    f"{total(b, 'toposort', 0):,} → {total(a, 'toposort', 0):,}",
    f"{total(b, 'toposort', 1):,} → {total(a, 'toposort', 1):,}",
    f"{total(b, 'walk', 1):,} → {total(a, 'walk', 1):,}",
    f"{total(b, 'schedule', 0):,} → {total(a, 'schedule', 0):,}",
    f"{b.get('rule checks RangeNode', [0])[0]:,} → {a.get('rule checks RangeNode', [0])[0]:,}",
    f"{b.get('rule checks ProgramNode', [0])[0]:,} → {a.get('rule checks ProgramNode', [0])[0]:,}",
    "identical" if before["hashes"] == after["hashes"] else "differs: " + ", ".join(k for k in before["hashes"] if after["hashes"].get(k) != before["hashes"][k]),
  ]
  print(f"| {labels[case]} | " + " | ".join(cells) + " |")

for case in ("chain", "multi15"):
  print(f"\nLargest changes in node visits by caller, {labels[case]}:\n")
  b, a = load("before", case)["counts"], load("after", case)["counts"]
  keys = sorted(set(a) | set(b), key=lambda k: -abs(b.get(k, [0, 0])[1] - a.get(k, [0, 0])[1]))
  print("| Caller | before | after |\n| --- | ---: | ---: |")
  for key in keys[:12]:
    print(f"| `{key}` | {b.get(key, [0, 0])[1]:,} | {a.get(key, [0, 0])[1]:,} |")
