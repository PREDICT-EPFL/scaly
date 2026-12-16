from __future__ import annotations

# ruff: noqa: E402 -- direct execution must add the repository root before package imports

import argparse
from concurrent.futures import ProcessPoolExecutor
import importlib
import importlib.util
import multiprocessing
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

from scaly.solvers.paths import solver_loadable
from benchmarks.harness import SMOKE_RESULTS, SWEEP_RESULTS, configure_math_policy
from benchmarks.harness.report import report
from benchmarks.harness.study import SWEEP_GRID, run_study
from benchmarks.harness.sweep import PROBLEMS, run_cell, run_sweep


def _csv(value: str) -> list[str]:
  return [item.strip() for item in value.split(",") if item.strip()]


def _ints(value: str) -> list[int]:
  try:
    return [int(item) for item in _csv(value)]
  except ValueError as e:
    raise argparse.ArgumentTypeError("expected comma-separated integers") from e


def _choices(values: list[str], allowed: tuple[str, ...], parser: argparse.ArgumentParser, flag: str) -> list[str]:
  invalid = [value for value in values if value not in allowed]
  if invalid:
    parser.error(f"{flag}: invalid choice(s): {', '.join(invalid)} (choose from {', '.join(allowed)})")
  return values


def _required_solvers() -> set[str]:
  value = os.environ.get("SCALY_REQUIRE_SOLVERS", "")
  return {"piqp", "ipopt", "sqp"} if value == "1" else set(filter(None, value.split(",")))


def _check_required_solvers() -> None:
  missing = sorted(name for name in _required_solvers() if not solver_loadable(name))
  if missing:
    raise RuntimeError(f"required solvers not loadable: {', '.join(missing)}")


SMOKE_PROBLEMS = ("race_cars", "chain", "unbumpercars", "npmpc", "npmpc_jac", "cholesky", "piqp_sparse")

# The problems smoke compares with CasADi. Any other problem runs on Scaly at its smallest size.
# The default runs the first two cells, and `--full` runs every listed cell.
SMOKE_CELLS: dict[str, tuple[tuple[str, int], ...]] = {
  "race_cars": (("scaly", 5), ("casadi_map_sx", 5), ("casadi_sx", 5), ("casadi_call_mx", 5)),
  "chain": (("scaly", 5), ("casadi_map_sx", 5), ("casadi_sx", 3)),
  "unbumpercars": (("scaly", 2), ("casadi_mx", 2)),
  "npmpc_jac": (("scaly", 6), ("casadi_sx", 6)),
}


def _problem_cells(problem: str, full: bool) -> None:
  if problem.startswith("piqp_") and not solver_loadable("piqp"):
    print(f"smoke {problem}: skipped: PIQP solver plugin not loadable", flush=True)
    return
  cells = SMOKE_CELLS.get(problem) or (("scaly", min(PROBLEMS[problem].sizes)),)
  for backend, size in cells if full else cells[:2]:
    results, info = run_cell(
      problem,
      size,
      backend,
      SMOKE_RESULTS / problem / f"{backend}_{size}",
      codegen_timeout=300,
      compile_timeout=180,
      max_source_mb=50,
      benchmark_min_time="0.01s",
    )
    for result in results:
      runtime = f", runtime_ns={result['runtime_ns']}" if result["runtime_ns"] else ""
      note = f" ({result['note']})" if result["note"] else ""
      print(f"smoke {problem} size={size} backend={backend}: {result['runtime_status']}{runtime}{note}", flush=True)
      # a comparison backend over budget is its own limitation, as in the sweep; scaly over budget is a regression
      if backend != "scaly" and result["compile_status"] in {"timeout", "skipped_size", "codegen_timeout"}:
        continue
      if result["runtime_status"] != "ok":
        raise RuntimeError(f"{problem} {backend} size={size} smoke failed: {result['note']}")
      if info is not None and "nnz" in info:
        assert 0 < info["nnz"] < info["n_rows"] * info["n_cols"]


# The formulation check smoke runs for each problem that has a `checks.py`. `--full` runs every check.
QUICK_CHECKS = {
  "race_cars": "mapped_cost",
  "chain": "eq_jacobian",
  "unbumpercars": "oracle_matches_casadi",
  "npmpc": "reference_episode",
}


def _problem_checks(problem: str, full: bool) -> None:
  _check_required_solvers()
  # the checks evaluate each module a few times, so optimizing multi-megabyte sources only costs compile time;
  # they run after the problem's cells, at the end of its own spawned process, so no timed build sees the flag
  os.environ["SCALY_CC_OPT"] = "-O0"
  table = importlib.import_module(f"benchmarks.problems.{problem}.checks").CHECKS
  available = {backend: solver_loadable(backend) for _, backend, _ in table.values() if backend is not None}
  have_casadi = importlib.util.find_spec("casadi") is not None
  names = tuple(table) if full else (QUICK_CHECKS[problem],)
  for name in names:
    check, backend, needs_casadi = table[name]
    if backend is not None and not available[backend]:
      outcome = f"skipped: {backend.upper()} plugin not loadable"
    elif needs_casadi and not have_casadi:
      outcome = "skipped: casadi not installed"
    else:
      check()
      outcome = "ok"
    print(f"smoke {problem}/{name}: {outcome}", flush=True)
    if _required_solvers() and outcome != "ok" and (backend is None or backend in _required_solvers()):
      raise RuntimeError(f"{problem}/{name} unexpectedly {outcome}")


def _smoke_problem(problem: str, full: bool) -> None:
  _problem_cells(problem, full)
  if problem in QUICK_CHECKS:
    _problem_checks(problem, full)


def smoke(args) -> bool:
  _check_required_solvers()
  failures = []
  # every problem runs in its own spawned process, so the problems run in parallel and fail independently
  with ProcessPoolExecutor(mp_context=multiprocessing.get_context("spawn"), max_tasks_per_child=1) as pool:
    futures = {problem: pool.submit(_smoke_problem, problem, args.full) for problem in dict.fromkeys(args.problems)}
    for problem, future in futures.items():
      try:
        future.result()
      except Exception as e:
        failures.append(f"{problem}: {e}")
        print(f"smoke {problem}: FAILED ({type(e).__name__}: {e})")
  if failures:
    print("smoke failed: " + "; ".join(failures))
    return False
  print("smoke passed")
  return True


def main() -> None:
  parser = argparse.ArgumentParser(description="Scaly correctness-gated benchmark harness")
  subparsers = parser.add_subparsers(dest="command", required=True)
  sweep_parser = subparsers.add_parser("sweep", help="run the scalability cell grid")
  sweep_default = ["race_cars", "unbumpercars", "chain", "npmpc", "npmpc_decoder"]
  sweep_parser.add_argument(
    "--problems", type=_csv, default=sweep_default, help=f"comma-separated subset of {', '.join(PROBLEMS)} (default: {','.join(sweep_default)})"
  )
  sweep_parser.add_argument("--sizes", type=_ints, help="comma-separated sizes (applied to each selected problem)")
  sweep_parser.add_argument("--backends", type=_csv, help="comma-separated backends; defaults to every encoding defined for each problem")
  sweep_parser.add_argument("--out", "--csv", type=Path, default=SWEEP_RESULTS / "scalability.csv")
  sweep_parser.add_argument("--compile-timeout", type=float, default=180.0)
  sweep_parser.add_argument("--codegen-timeout", type=float, default=300.0)
  sweep_parser.add_argument("--max-source-mb", type=float, default=50.0)
  sweep_parser.add_argument("--benchmark-min-time", default="0.1s")
  sweep_parser.add_argument("--repetitions", type=int, default=1, help="fresh processes per cell (default: 1)")
  sweep_parser.add_argument("--order-seed", type=int, default=0, help="seed for reproducible backend order variation")
  sweep_parser.add_argument("--headline", action="store_true", help="require performance governor and explicit boost setting")
  sweep_parser.add_argument("--boost", choices=("on", "off"), help="required CPU boost state for a headline run")
  sweep_parser.add_argument(
    "--casadi-transform",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="run CasADi 3.8's default Function.transform() simplification flow on every CasADi kernel (default: enabled)",
  )
  study_parser = subparsers.add_parser("study", help="run the frozen sweeps, then render the report")
  study_parser.add_argument("--out-dir", type=Path, required=True, help="unused directory receiving sweep/<problem>/")
  study_parser.add_argument("--problems", type=_csv, default=list(SWEEP_GRID), help="comma-separated subset of the study problems (default: all)")
  study_parser.add_argument("--repetitions", type=int, default=1, help="fresh processes per cell (default: 1)")
  study_parser.add_argument("--order-seed", type=int, default=0)
  study_parser.add_argument(
    "--headline", action=argparse.BooleanOptionalAction, default=True, help="require performance governor and the --boost state (default: enabled)"
  )
  study_parser.add_argument("--boost", choices=("on", "off"), default="off")
  study_parser.add_argument("--overwrite", action="store_true", help="reuse an existing --out-dir, replacing existing sweep cells")
  report_parser = subparsers.add_parser("report", help="re-render the tables of an existing study directory")
  report_parser.add_argument("study_dir", type=Path)
  smoke_parser = subparsers.add_parser("smoke", help="run fast correctness and invariant gates")
  smoke_parser.add_argument(
    "--problems", type=_csv, default=list(SMOKE_PROBLEMS), help=f"comma-separated subset of the sweep problems (default: {','.join(SMOKE_PROBLEMS)})"
  )
  smoke_parser.add_argument("--full", action="store_true", help="run every check and listed CasADi comparison, not one of each per problem")
  args = parser.parse_args()
  if args.command in {"sweep", "study", "smoke"}:
    configure_math_policy()
  if args.command == "sweep":
    if args.repetitions < 1:
      parser.error("--repetitions must be positive")
    if args.headline and args.boost is None:
      parser.error("--headline requires --boost on or off")
    args.problems = _choices(args.problems, tuple(PROBLEMS), parser, "--problems")
    if args.backends is not None:
      args.backends = _choices(
        args.backends, tuple(dict.fromkeys(backend for entry in PROBLEMS.values() for backend in entry.backends)), parser, "--backends"
      )
    success = run_sweep(args, sys.argv[1:])
  elif args.command == "study":
    args.problems = _choices(args.problems, tuple(SWEEP_GRID), parser, "--problems")
    success = run_study(args, sys.argv[1:])
  elif args.command == "report":
    print(f"report written to {report(args.study_dir.resolve())}")
    success = True
  else:
    args.problems = _choices(args.problems, tuple(PROBLEMS), parser, "--problems")
    success = smoke(args)
  raise SystemExit(0 if success else 1)


if __name__ == "__main__":
  main()
