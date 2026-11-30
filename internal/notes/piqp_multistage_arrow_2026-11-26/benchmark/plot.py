"""Plot the chain-mass benchmark of ``examples/case_studies/multistage/benchmark.py``: generation time, run time and C size by horizon.

    uv run internal/notes/piqp_multistage_arrow_2026-11-26/benchmark/plot.py [results.json]

Reads the benchmark's ``results.json`` (``examples/case_studies/multistage/build/results.json`` by
default) and writes ``generation.png``, ``run_time.png`` and ``c_size.png`` next to this script, one
panel per number of masses ``M``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
DEFAULT = HERE.parents[2] / "examples" / "case_studies" / "multistage" / "build" / "results.json"
COLORS = {"sparse": "#1b9e77", "dense": "#d95f02", "piqp": "#7570b3"}
LABELS = {"sparse": "piqp_sparse + stages", "dense": "piqp_dense + stages", "piqp": "PIQP multistage (C)"}


def series(rows: list[dict], value) -> dict[int, dict[str, list[tuple[int, float]]]]:
  """``{M: {solver: [(N, value), ...]}}`` for every built row, PIQP's included once per problem."""
  out: dict[int, dict[str, list[tuple[int, float]]]] = {}
  for row in rows:
    if not row["build"] or row["build"].get("stage") != "built":
      continue
    for solver in (row["solver"], "piqp"):
      v = value(row, solver)
      if v is not None and (row["N"], v) not in out.setdefault(row["M"], {}).setdefault(solver, []):
        out[row["M"]][solver].append((row["N"], v))
  return out


def figure(data: dict[int, dict[str, list[tuple[int, float]]]], title: str, ylabel: str, path: Path, *, log: bool = False) -> None:
  masses = sorted(data)
  fig, axes = plt.subplots(1, len(masses), figsize=(4 * len(masses), 3.4), sharey=True)
  for ax, M in zip(axes, masses, strict=True):
    for solver in ("sparse", "dense", "piqp"):
      points = sorted(data[M].get(solver, []))
      if points:
        ax.plot(*zip(*points, strict=True), marker="o", color=COLORS[solver], label=LABELS[solver])
    ax.set_title(f"M = {M}")
    ax.set_xlabel("horizon N")
    ax.set_xticks(sorted({n for points in data[M].values() for n, _ in points}))
    ax.grid(alpha=0.3)
    if log:
      ax.set_yscale("log")
  axes[0].set_ylabel(ylabel)
  axes[0].set_ylim(bottom=None if log else 0)
  handles, labels = axes[-1].get_legend_handles_labels()
  fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
  fig.suptitle(title)
  fig.tight_layout(rect=(0, 0.08, 1, 1))
  fig.savefig(path, dpi=130)
  plt.close(fig)


def main() -> None:
  rows = json.loads(Path(sys.argv[1] if len(sys.argv) > 1 else DEFAULT).read_text())
  ours = lambda f: lambda row, solver: None if solver == "piqp" else f(row)  # noqa: E731
  figure(
    series(rows, ours(lambda r: r["build"]["generate_setup_s"] + r["build"]["generate_solve_s"])),
    "Generation time: setup + solve", "seconds", HERE / "generation.png",
  )  # fmt: skip
  figure(
    series(rows, lambda r, s: r["piqp"]["solve_us"] / 1e3 if s == "piqp" else (r["timing"] or {}).get("solve_median_us", 0) / 1e3 or None),
    "Run time of the generated C: solve, median", "ms (log scale)", HERE / "run_time.png", log=True,
  )  # fmt: skip
  figure(
    series(rows, ours(lambda r: (r["build"]["source_setup_bytes"] + r["build"]["source_solve_bytes"]) / 1e3)),
    "Size of the generated C: setup + solve", "kB", HERE / "c_size.png",
  )  # fmt: skip


if __name__ == "__main__":
  main()
