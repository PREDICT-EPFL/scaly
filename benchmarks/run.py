from __future__ import annotations

# ruff: noqa: E402 -- direct execution must add the repository root before package imports

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

from scaly.solvers.paths import solver_loadable
from benchmarks import registry
from benchmarks.harness import SMOKE_RESULTS, SWEEP_RESULTS, configure_math_policy
from benchmarks.harness.cell import run_cell
from benchmarks.harness.report import report
from benchmarks.harness.study import SWEEP_GRID, run_study
from benchmarks.harness.sweep import run_sweep

# Every Scaly case, and CasADi through `sc.extern` on each Jacobian kernel in the encoding that compiles
# quickest at every smallest size.
SMOKE_DEFAULT = ("*/scaly*", "*/jac/casadi_call_mx")


def _check_required_solvers(cells) -> None:
  """Fail when ``SCALY_REQUIRE_SOLVERS`` requires a solver plugin that does not load: ``1`` requires
  every plugin the selected cases name, a comma-separated list requires those listed."""
  value = os.environ.get("SCALY_REQUIRE_SOLVERS", "")
  names = {name for case, _ in cells for name in case.solvers} if value == "1" else set(filter(None, value.split(",")))
  missing = sorted(name for name in names if not solver_loadable(name))
  if missing:
    raise RuntimeError(f"required solvers not loadable: {', '.join(missing)}")


def _smoke_cell(case, size: int) -> list[dict]:
  return run_cell(
    case, size, SMOKE_RESULTS / case.name / str(size), codegen_timeout=300, compile_timeout=180, max_source_mb=50, benchmark_min_time="0.01s"
  )


def smoke(cells) -> bool:
  """Run each case at its smallest size, every cell in its own spawned process, and fail on anything but
  ``ok``. A cell whose solver plugin does not load is skipped; ``SCALY_REQUIRE_SOLVERS`` fails it first."""
  _check_required_solvers(cells)
  failures = []
  with ProcessPoolExecutor(mp_context=multiprocessing.get_context("spawn"), max_tasks_per_child=1) as pool:
    futures = {(case.name, min(sizes)): pool.submit(_smoke_cell, case, min(sizes)) for case, sizes in cells}
    for (name, size), future in futures.items():
      try:
        results = future.result()
      except Exception as e:
        results = [dict(compile_status="error", runtime_status="", note=f"{type(e).__name__}: {e}")]
      for result in results:
        status = f"{result['compile_status']}/{result['runtime_status']}"
        note = f" ({result['note']})" if result["note"] else ""
        print(f"smoke {name} size={size}: {status}{note}", flush=True)
        if result["runtime_status"] != "ok" and result["compile_status"] != "skipped_solver":
          failures.append(f"{name} size={size}: {status}")
  if failures:
    print("smoke failed: " + "; ".join(failures))
    return False
  print("smoke passed")
  return True


def main() -> None:
  parser = argparse.ArgumentParser(description="Scaly correctness-gated benchmark harness")
  subparsers = parser.add_subparsers(dest="command", required=True)
  selector_help = "a case name, a prefix of one or a glob, with optional :size,size"
  sweep_parser = subparsers.add_parser("sweep", help="time the selected cases")
  sweep_parser.add_argument("selectors", nargs="+", metavar="SELECTOR", help=selector_help)
  sweep_parser.add_argument("--out", type=Path, default=SWEEP_RESULTS / "scalability.csv")
  sweep_parser.add_argument("--compile-timeout", type=float, default=180.0)
  sweep_parser.add_argument("--codegen-timeout", type=float, default=300.0)
  sweep_parser.add_argument("--max-source-mb", type=float, default=50.0)
  sweep_parser.add_argument("--benchmark-min-time", default="0.1s")
  sweep_parser.add_argument("--repetitions", type=int, default=1, help="fresh processes per cell (default: 1)")
  sweep_parser.add_argument("--order-seed", type=int, default=0, help="seed for reproducible implementation order variation")
  sweep_parser.add_argument("--headline", action="store_true", help="require performance governor and explicit boost setting")
  sweep_parser.add_argument("--boost", choices=("on", "off"), help="required CPU boost state for a headline run")
  study_parser = subparsers.add_parser("study", help="run the frozen sweeps, then render the report")
  study_parser.add_argument("entries", nargs="*", choices=SWEEP_GRID, metavar="ENTRY", help=f"grid entries (default: {' '.join(SWEEP_GRID)})")
  study_parser.add_argument("--out-dir", type=Path, required=True, help="unused directory receiving sweep/<entry>/")
  study_parser.add_argument("--repetitions", type=int, default=1, help="fresh processes per cell (default: 1)")
  study_parser.add_argument("--order-seed", type=int, default=0)
  study_parser.add_argument(
    "--headline", action=argparse.BooleanOptionalAction, default=True, help="require performance governor and the --boost state (default: enabled)"
  )
  study_parser.add_argument("--boost", choices=("on", "off"), default="off")
  study_parser.add_argument("--overwrite", action="store_true", help="reuse an existing --out-dir, replacing existing sweep cells")
  report_parser = subparsers.add_parser("report", help="re-render the tables of an existing study directory")
  report_parser.add_argument("study_dir", type=Path)
  smoke_parser = subparsers.add_parser("smoke", help="run the selected cases once at their smallest size")
  smoke_parser.add_argument("selectors", nargs="*", metavar="SELECTOR", help=f"{selector_help} (default: {' '.join(SMOKE_DEFAULT)})")
  args = parser.parse_args()
  if args.command in {"sweep", "study", "smoke"}:
    configure_math_policy()
  if args.command in {"sweep", "smoke"}:
    try:
      cells = registry.select(args.selectors or list(SMOKE_DEFAULT))
    except ValueError as e:
      parser.error(str(e))
  if args.command == "sweep":
    if args.repetitions < 1:
      parser.error("--repetitions must be positive")
    if args.headline and args.boost is None:
      parser.error("--headline requires --boost on or off")
    _check_required_solvers(cells)
    success = run_sweep(cells, args, sys.argv[1:])
  elif args.command == "study":
    args.entries = args.entries or list(SWEEP_GRID)
    success = run_study(args, sys.argv[1:])
  elif args.command == "report":
    print(f"report written to {report(args.study_dir.resolve())}")
    success = True
  else:
    success = smoke(cells)
  raise SystemExit(0 if success else 1)


if __name__ == "__main__":
  main()
