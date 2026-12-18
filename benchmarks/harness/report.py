"""Render the sweep tables the results pages quote from a study directory."""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
from pathlib import Path


SWEEP_HEADER = (
  "| Kernel | Size | Implementation | Input | Successful processes | Mean, µs | CV, % | Source bytes | Executable bytes | Workspace, bytes | Kernel compile mean, ms |\n"
  "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"
)


def sweep_table(raw_csv: Path) -> str:
  """One Markdown row per kernel, size, implementation and input index.

  A kernel is a case name without its last part, the implementation."""
  rows = list(csv.DictReader(raw_csv.open()))
  summary = list(csv.DictReader(raw_csv.with_suffix(".summary.csv").open()))
  cells = defaultdict(list)
  for row in rows:
    cells[(row["case"], int(row["size"]), row["input_index"])].append(row)
  lines = [SWEEP_HEADER]

  def order(r):
    kernel, implementation = r["case"].rsplit("/", 1)
    return kernel, int(r["size"]), implementation, int(r["input_index"] or -1)

  for s in sorted(summary, key=order):
    group = cells[(s["case"], int(s["size"]), s["input_index"])]
    kernel, implementation = s["case"].rsplit("/", 1)
    successful = int(s["successful"])
    sizes = []
    for field in ("source_bytes", "executable_bytes", "workspace_bytes"):
      values = sorted({int(r[field]) for r in group if r[field]})
      sizes.append("" if not values else str(values[0]) if len(values) == 1 else f"{values[0]}–{values[-1]}")
    if successful:
      runtime = f"{float(s['runtime_ns_mean']) / 1000:.3f}"
    else:
      statuses = Counter((r["compile_status"], r["runtime_status"]) for r in group)
      runtime = "; ".join(a if b == "skipped" else f"{a}/{b}" for a, b in statuses)
    cv = f"{float(s['runtime_ns_cv']) * 100:.2f}" if s["runtime_ns_cv"] else ""
    compile_time = f"{float(s['kernel_compile_ms_mean']):.1f}" if s["kernel_compile_ms_mean"] else ""
    lines.append(
      f"| `{kernel}` | {s['size']} | `{implementation}` | {s['input_index']} | {successful}/{s['attempts']} | {runtime} | {cv} | {sizes[0]} | {sizes[1]} | {sizes[2]} | {compile_time} |"
    )
  return "\n".join(lines) + "\n"


def report(study_dir: Path) -> Path:
  """Write the sweep tables and return the combined `report.md`."""
  sections = []
  for raw_csv in sorted(study_dir.glob("sweep/*/*.csv")):
    if raw_csv.name.endswith(".summary.csv") or not raw_csv.with_suffix(".summary.csv").exists():
      continue
    table = sweep_table(raw_csv)
    (raw_csv.parent / "table.md").write_text(table)
    rows = list(csv.DictReader(raw_csv.open()))
    statuses = Counter((r["compile_status"], r["runtime_status"]) for r in rows)
    outcome = ", ".join(f"{count} {a if b == 'skipped' else b}" for (a, b), count in sorted(statuses.items()))
    sections.append(f"## Sweep: {raw_csv.parent.name}\n\n{len(rows)} rows: {outcome}.\n\n{table}")
  out = study_dir / "report.md"
  out.write_text(f"# Study report: {study_dir.name}\n\n" + "\n".join(sections))
  return out
