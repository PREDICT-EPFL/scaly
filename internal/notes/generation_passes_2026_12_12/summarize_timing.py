"""Tabulate the controlled `study.sh` run: median generation, native build, run time and peak memory per case.

Run from the repository root with the timing output folder, normally benchmarks/results/issue-598/timing.
"""

import json
import statistics
import sys
from pathlib import Path

raw = Path(sys.argv[1]) / "raw"
labels = {"chain": "chain M=9", "multi15": "multistage N=15", "multi40": "multistage N=40", "cvx": "CVXQP1_M", "first": "first PIQP multistage solve"}


def row(case, result):
  """Generation s, native build s, run time us, peak resident memory of the generating process in MB, C hashes."""
  if case == "chain":
    return float(result["codegen_ms"]) / 1e3, float(result["compile_ms"]) / 1e3, float(result["runtime_ns"]) / 1e3, result["peak_rss_kib"]["self"] / 1024, result["hashes"]
  if case == "first":
    return result["generation_s"], result["compile_s"], result["solve_ns"] / 1e3, result["peak_rss_kib"] / 1024, None
  build = result["build"]
  generation = build["generate_setup_s"] + build["generate_solve_s"]
  compile_s = build["compile_setup_s"] + build["compile_solve_s"]
  return generation, compile_s, result["native"]["solve_median_us"], result["peak_rss_kib"]["self"] / 1024, result["hashes"]


def load(variant, case, rep):
  folder = raw / variant / str(rep) / case
  return json.loads(((folder / "first") if case == "first" else folder).joinpath("result.json").read_text())


print("| Case | Generation (s) | Native build (s) | Run time (us) | Peak memory (MB) | C, three runs each |")
print("| --- | ---: | ---: | ---: | ---: | --- |")
for case, label in labels.items():
  rows = {v: [row(case, load(v, case, rep)) for rep in (1, 2, 3)] for v in ("before", "after")}
  cells = []
  for column, digits in ((0, 2), (1, 2), (2, 1), (3, 0)):
    b, a = (statistics.median(r[column] for r in rows[v]) for v in ("before", "after"))
    cells.append(f"{b:.{digits}f} → {a:.{digits}f} ({100 * (a - b) / b:+.1f}%)")
  hashes = {v: {json.dumps(r[4], sort_keys=True) for r in rows[v]} for v in rows}
  stable = "stable" if all(len(h) == 1 for h in hashes.values()) else "varies between runs"
  print(f"| {label} | " + " | ".join(cells) + f" | {stable if rows['before'][0][4] is not None else 'see counts'} |")
