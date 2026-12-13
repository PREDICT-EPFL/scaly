from __future__ import annotations

# ruff: noqa: E402 -- direct execution must add the repository root before package imports

import argparse
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import importlib
import importlib.util
import multiprocessing
import os
import random
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

import numpy as np

import scaly as sc
from scaly.codegen.aot import render_c_module
from scaly.codegen.external import compile_library, link_flags, prepare_library
from scaly.solvers.paths import solver_loadable, solver_paths
from benchmarks.harness import (
  CLOSED_LOOP_PAIRS,
  SMOKE_RESULTS,
  SWEEP_RESULTS,
  closed_loop_results_root,
  configure_math_policy,
  gbench,
  solver_oracle_name,
)
from benchmarks.harness.closed_loop import run as run_closed_loop
from benchmarks.harness import function
from benchmarks.harness.recording import layout_path
from benchmarks.harness.provenance import collect, write, require_headline_settings
from benchmarks.harness.report import report
from benchmarks.harness.study import PARTS, PROBLEMS, run_study
from benchmarks.harness.sweep import BACKENDS, DEFAULT_SIZES, run_cell, run_sweep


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


NX, NU, N_OBSTACLES = 4, 4, 3
SAFETY_MARGIN, ALPHA = 0.5, 1.0


def _qp_filter() -> sc.Function:
  obstacles = np.array([[1.0, 1.0], [-1.0, 1.5], [0.0, -2.0]], dtype=np.float64)

  @sc.function(sc.arg("x", (NX,)), sc.arg("u_ref", (NU,)), outputs=sc.arg("u", NU), name="smoke_safety_filter_qp")
  def safety_filter_qp(x: sc.Expr, u_ref: sc.Expr) -> sc.Expr:
    cars = sc.stack([sc.stack([x[2 * i], x[2 * i + 1]], axis=0) for i in range(2)], axis=0)
    rows, bias = [], []
    for car in range(2):
      for obstacle in obstacles:
        diff = cars[car] - sc.const(obstacle)
        grad = 2.0 * diff
        rows.append(sc.stack([grad[d] if k == car else sc.const(0.0) for k in range(2) for d in range(2)], axis=0))
        bias.append(ALPHA * (sc.dot(diff, diff) - sc.const(SAFETY_MARGIN**2)))

    @sc.problem(vars=sc.arg("u", NU), name="smoke_safety_filter_qp_problem")
    def problem(u: sc.Expr) -> sc.ProblemSpec[sc.Expr]:
      return sc.ProblemSpec(
        minimize=0.5 * sc.dot(u, u) - sc.dot(u_ref, u),
        ineq=(sc.bounded(sc.stack(rows, axis=0) @ u, lo=-sc.stack(bias, axis=0), name="obstacles"),),
      )

    solve: sc.Solver[sc.Expr, np.ndarray, tuple[sc.Expr, ...], tuple[np.ndarray, ...]] = sc.solver(
      problem, "piqp", name="smoke_safety_filter_qp_solver"
    )
    params: tuple[sc.Expr, ...] = problem.params.unflatten(tuple({"x": x, "u_ref": u_ref}[name] for name in problem.params.names))
    return solve(params)[0]

  return safety_filter_qp


def _nlp_filter() -> sc.Function:
  obstacles = np.array([[1.0, 1.0], [-1.0, 1.5], [0.0, -2.0]], dtype=np.float64)

  @sc.function(sc.arg("x", (NX,)), sc.arg("u_ref", (NU,)), outputs=sc.arg("u", NU), name="smoke_safety_filter_nlp")
  def safety_filter_nlp(x: sc.Expr, u_ref: sc.Expr) -> sc.Expr:
    cars = sc.stack([sc.stack([x[2 * i], x[2 * i + 1]], axis=0) for i in range(2)], axis=0)

    @sc.problem(vars=sc.arg("u", (NU,)), name="smoke_safety_filter_problem")
    def problem(u: sc.Expr) -> sc.ProblemSpec[sc.Expr]:
      rows = []
      for car in range(2):
        for obstacle in obstacles:
          diff = cars[car] - sc.const(obstacle)
          grad = 2.0 * diff
          rows.append(grad[0] * u[2 * car] + grad[1] * u[2 * car + 1] + ALPHA * (sc.dot(diff, diff) - sc.const(SAFETY_MARGIN**2)))
      return sc.ProblemSpec(
        minimize=0.5 * sc.dot(u - u_ref, u - u_ref),
        ineq=(
          sc.bounded(
            sc.stack(rows, axis=0),
            lo=sc.const(np.zeros(len(rows))),
            hi=sc.const(np.full(len(rows), 1e30)),
            name="obstacles",
          ),
        ),
      )

    nlp: sc.Solver[sc.Expr, np.ndarray, tuple[sc.Expr, ...], tuple[np.ndarray, ...]] = sc.solver(
      problem, "ipopt", name="smoke_safety_filter_nlp_solver"
    )
    params: tuple[sc.Expr, ...] = problem.params.unflatten(tuple({"x": x, "u_ref": u_ref}[name] for name in problem.params.names))
    return nlp(params)[0]

  return safety_filter_nlp


def _required_solvers() -> set[str]:
  value = os.environ.get("SCALY_REQUIRE_SOLVERS", "")
  return {"piqp", "ipopt", "sqp"} if value == "1" else set(filter(None, value.split(",")))


def _check_required_solvers() -> None:
  missing = sorted(name for name in _required_solvers() if not solver_loadable(name))
  if missing:
    raise RuntimeError(f"required solvers not loadable: {', '.join(missing)}")


def _solver_call_smoke(required: bool) -> str | None:
  _check_required_solvers()
  functions = []
  for backend, build in (("piqp", _qp_filter), ("ipopt", _nlp_filter)):
    if solver_loadable(backend):
      functions.append(build())
    elif required:
      raise RuntimeError(f"{backend} solver plugin is not loadable but solver_call was explicitly selected")
    else:
      print(f"smoke solver_call/{backend}: skipped: solver plugin not loadable", flush=True)
  if not functions:
    return "solver_call skipped: no loadable solver plugins"
  out_dir = SMOKE_RESULTS / "solver_call"
  out_dir.mkdir(parents=True, exist_ok=True)
  sources, flags, library_objects = [], [], []
  for fun in functions:
    module = render_c_module(fun)
    (out_dir / module.header_name).write_text(module.header)
    (out_dir / module.source_name).write_text(module.source)
    sources.append(module.source_name)
    compiler = gbench.c_compiler()
    builds = tuple(prepare_library(library, compiler) for library in module._libraries)
    library_objects.extend(obj for build in builds for obj in compile_library(build, compiler))
    for flag in (*module.recipe.link_flags, *link_flags(builds)):
      if flag not in flags:
        flags.append(flag)
  cpp = out_dir / "solver_smoke.cpp"
  cpp.write_text(
    "\n".join(
      [
        "#include <array>",
        "#include <cmath>",
        *(f'#include "{fun.name}.h"' for fun in functions),
        "int main() {",
        "  std::array<double, 4> x{0.0, 0.0, 2.0, 0.0}, ref{0.1, -0.1, 0.2, 0.0}, out{};",
        "  const void* arg[] = {x.data(), ref.data()};",
        "  void* res[] = {out.data()};",
        *(
          line
          for index, fun in enumerate(functions)
          for line in (
            f"  static {fun.name}_workspace_t w_{index};",
            '  out.fill(std::nan(""));',
            f"  if ({fun.name}_abi(arg, res, &w_{index}) != 0) return 1;",
            "  for (int i = 0; i < 4; ++i) if (!std::isfinite(out[i]) || std::abs(out[i] - ref[i]) > 1e-6) return 2;",
          )
        ),
        "  return 0;",
        "}",
      ]
    )
    + "\n"
  )
  objects = library_objects
  compile_flags = [flag for flag in flags if flag.startswith(("-I", "-D"))]
  for source in sources:
    obj = str(Path(source).with_suffix(".o"))
    subprocess.run([*gbench.c_compiler(), "-O2", "-I", str(out_dir), "-c", source, "-o", obj, *compile_flags], cwd=out_dir, check=True)
    objects.append(obj)
  exe = out_dir / ("solver_smoke.exe" if sys.platform == "win32" else "solver_smoke")
  cmd = [*gbench.compiler(), "-O2", "-std=c++17", "-I", str(out_dir), cpp.name, *objects, "-o", str(exe), *flags, "-lm"]
  proc = subprocess.run(cmd, cwd=out_dir, text=True, capture_output=True)
  (out_dir / "compile.log").write_text(f"$ {shlex.join(cmd)}\n{proc.stdout}{proc.stderr}")
  if proc.returncode:
    raise RuntimeError(f"solver_call compile failed: {proc.stderr[-500:].strip()}")
  env = os.environ.copy()
  if sys.platform == "win32":
    env["PATH"] = os.pathsep.join([*(str(path) for path in solver_paths().lib_dirs), env.get("PATH", "")])
  run = subprocess.run([str(exe)], cwd=out_dir, env=env, text=True, capture_output=True, timeout=120)
  if run.returncode:
    raise RuntimeError(f"solver_call binary exited {run.returncode}: {(run.stderr + run.stdout)[-500:].strip()}")
  return None


# The first backend of each problem is scaly and the second the CasADi encoding its correctness is
# compared against; `--full` adds the remaining CasADi encodings.
SMOKE_CELLS: dict[str, tuple[tuple[str, int], ...]] = {
  "race_cars": (("scaly", 5), ("casadi_map_sx", 5), ("casadi_sx", 5), ("casadi_call_mx", 5)),
  "chain": (("scaly", 5), ("casadi_map_sx", 5), ("casadi_sx", 3)),
  "unbumpercars": (("scaly", 2), ("casadi_mx", 2)),
  "npmpc_jac": (("scaly", 6), ("casadi_sx", 6)),
}


def _benchmark_smoke(full: bool) -> None:
  for workload, cells in SMOKE_CELLS.items():
    for backend, size in cells if full else cells[:2]:
      result, info = run_cell(
        workload,
        size,
        backend,
        SMOKE_RESULTS / workload / f"{backend}_{size}",
        codegen_timeout=300,
        compile_timeout=180,
        max_source_mb=50,
        benchmark_min_time="0.01s",
      )
      runtime = f", runtime_ns={result['runtime_ns']}" if result["runtime_ns"] else ""
      print(
        f"smoke {workload} size={size} backend={backend}: {result['runtime_status']}{runtime}" + (f" ({result['note']})" if result["note"] else "")
      )
      # a comparison backend over budget is its own limitation, as in the sweep; scaly over budget is a regression
      if backend != "scaly" and result["compile_status"] in {"timeout", "skipped_size", "codegen_timeout"}:
        continue
      if result["runtime_status"] != "ok" or info is None:
        raise RuntimeError(f"{workload} {backend} size={size} smoke failed: {result['note']}")
      assert info["nnz"] > 0 and info["w_size"] is not None and info["nnz"] < info["n_rows"] * info["n_cols"]


# One gate per problem that compares the scaly oracles against CasADi; `--full` runs every gate.
QUICK_CHECKS = {
  "race_cars": "oracles_agree",
  "chain": "sqp_oracles_agree",
  "unbumpercars": "sqp_oracles_agree",
  "npmpc": "oracles_agree",
}


def _problem_checks(problem: str, full: bool) -> None:
  _check_required_solvers()
  # the checks evaluate each module a few times, so optimizing multi-megabyte sources only costs compile time;
  # this runs in its own spawned process, and the flag is part of the cache keys, so timed builds are unaffected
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


def smoke(args) -> bool:
  _check_required_solvers()
  selected = set(args.select or ("benchmarks", "problems", "solver_call")) - set(args.skip or ())
  groups: dict[str, Callable[[], None]] = {
    problem: partial(_problem_checks, problem, args.full) for problem in QUICK_CHECKS if "problems" in selected
  }
  if "benchmarks" in selected:
    groups["benchmarks"] = partial(_benchmark_smoke, args.full)
  failures = []
  # every group runs in its own spawned process, so the groups run in parallel and fail independently
  with ProcessPoolExecutor(mp_context=multiprocessing.get_context("spawn"), max_tasks_per_child=1) as pool:
    futures = {name: pool.submit(task) for name, task in groups.items()}
    for name, future in futures.items():
      try:
        future.result()
      except Exception as e:
        failures.append(f"{name}: {e}")
        print(f"smoke {name}: FAILED ({type(e).__name__}: {e})")
  if "solver_call" in selected:
    try:
      note = _solver_call_smoke(required="solver_call" in (args.select or ()))
      print(note or "smoke solver_call: ok")
    except Exception as e:
      failures.append(f"solver_call: {e}")
      print(f"smoke solver_call: FAILED ({e})")
  if failures:
    print("smoke failed: " + "; ".join(failures))
    return False
  print("smoke passed")
  return True


def main() -> None:
  parser = argparse.ArgumentParser(description="Scaly correctness-gated benchmark harness")
  subparsers = parser.add_subparsers(dest="command", required=True)
  function_parser = subparsers.add_parser("function", help="build, check and time individual generated Functions")
  function_parser.add_argument("--case", action="append", required=True, metavar="SPEC")
  function_parser.add_argument("--out", type=Path, required=True)
  function_parser.add_argument("--budget", type=float, default=function.DEFAULT_BUDGET, help="seconds of timing per input set")
  function_parser.add_argument("--cache", type=Path, help="reuse a Scaly cache directory across cases")
  function_parser.add_argument("--headline", action="store_true", help="require performance governor and explicit boost setting")
  function_parser.add_argument("--boost", choices=("on", "off"), help="required CPU boost state for a headline run")
  sweep_parser = subparsers.add_parser("sweep", help="run the scalability cell grid")
  sweep_parser.add_argument("--workloads", type=_csv, default=["race_cars", "unbumpercars", "chain", "npmpc", "npmpc_decoder"])
  sweep_parser.add_argument("--sizes", type=_ints, help="comma-separated sizes (applied to each selected workload)")
  sweep_parser.add_argument("--backends", type=_csv, help="comma-separated backends; defaults to every encoding defined for each workload")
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
  study_parser = subparsers.add_parser("study", help="run the frozen headline sweeps and closed loops into one directory, then report")
  study_parser.add_argument("--out-dir", type=Path, required=True, help="unused directory receiving sweep/<problem>/ and closed-loop/<problem>/")
  study_parser.add_argument("--problem", type=_csv, default=list(PROBLEMS), help="comma-separated subset of the study problems (default: all)")
  study_parser.add_argument("--only", type=_csv, default=list(PARTS), help="comma-separated subset of: sweep, closed-loop")
  study_parser.add_argument("--repetitions", type=int, default=1, help="fresh processes per cell and per provider (default: 1)")
  study_parser.add_argument("--order-seed", type=int, default=0)
  study_parser.add_argument(
    "--headline", action=argparse.BooleanOptionalAction, default=True, help="require performance governor and the --boost state (default: enabled)"
  )
  study_parser.add_argument("--boost", choices=("on", "off"), default="off")
  study_parser.add_argument("--overwrite", action="store_true", help="reuse an existing --out-dir, replacing episodes and cells it already holds")
  report_parser = subparsers.add_parser("report", help="re-render the tables of an existing study directory")
  report_parser.add_argument("study_dir", type=Path)
  modes_parser = subparsers.add_parser("modes", help="derive the deployment table from recorded episode mode files")
  modes_parser.add_argument("inputs", type=Path, nargs="+", help="modes.csv files or episode result directories")
  modes_parser.add_argument("--out", type=Path, default=SWEEP_RESULTS.parent / "modes.csv")
  smoke_parser = subparsers.add_parser("smoke", help="run fast correctness and invariant gates")
  smoke_parser.add_argument("--select", action="append", choices=("benchmarks", "problems", "solver_call"))
  smoke_parser.add_argument("--skip", action="append", choices=("benchmarks", "problems", "solver_call"))
  smoke_parser.add_argument("--full", action="store_true", help="run every problem gate and CasADi encoding, not one of each per problem")
  closed_loop_parser = subparsers.add_parser("closed-loop", help="run a model-in-the-loop episode and write Foxglove artifacts")
  closed_loop_parser.add_argument(
    "--problem", type=_csv, default=["unbumpercars"], help="comma-separated subset of chain, race_cars, unbumpercars, npmpc"
  )
  closed_loop_parser.add_argument("--solver", type=_csv, default=["ipopt"], help="comma-separated subset of ipopt, sqp, none (default: ipopt)")
  closed_loop_parser.add_argument("--oracle", type=_csv, help="comma-separated subset of scaly, casadi; defaults to scaly")
  closed_loop_parser.add_argument("--smoke", action="store_true", help="use a short toolchain-check episode instead of the canonical point")
  closed_loop_parser.add_argument("--out-dir", type=Path)
  closed_loop_parser.add_argument("--casadi-interpreted", action="store_true", help="measure CasADi virtual-machine mode with its wheel IPOPT")
  closed_loop_parser.add_argument(
    "--repetitions",
    type=int,
    help="run every episode in this many fresh cold-cache processes under repeat_<n>/ (default: one episode in this process)",
  )
  closed_loop_parser.add_argument("--order-seed", type=int, default=0, help="initial solver+oracle order, rotated between repetitions")
  closed_loop_parser.add_argument("--overwrite", action="store_true", help="replace episodes and caches already present under --out-dir")
  closed_loop_parser.add_argument("--headline", action="store_true", help="require performance governor and explicit boost setting")
  closed_loop_parser.add_argument("--boost", choices=("on", "off"), help="required CPU boost state")
  args = parser.parse_args()
  if args.command in {"sweep", "study", "closed-loop", "smoke"}:
    configure_math_policy()
  if args.command == "function":
    from benchmarks.cases import parse_spec

    try:
      function._validate_budget(args.budget)
      for spec in args.case:
        parse_spec(spec)
    except ValueError as exc:
      parser.error(str(exc))
    if args.headline:
      if args.boost is None:
        parser.error("--headline requires --boost on or off")
      require_headline_settings(args.boost == "on")
    records = []
    for index, spec in enumerate(args.case, start=1):
      out_dir = args.out / f"{index:02d}-{spec.replace(':', '-')}"
      record = function.run_fresh(spec, out_dir, budget=args.budget, cache=args.cache)
      records.append(record)
      print(f"{spec}: {record['status']}" + (f" ({record['note']})" if record["note"] else ""), flush=True)
      if args.headline:
        require_headline_settings(args.boost == "on")
    function.write_summary(args.out, records, sys.argv[1:])
    success = all(record["status"] == "ok" for record in records)
  elif args.command == "sweep":
    if args.repetitions < 1:
      parser.error("--repetitions must be positive")
    if args.headline and args.boost is None:
      parser.error("--headline requires --boost on or off")
    args.workloads = _choices(args.workloads, tuple(DEFAULT_SIZES), parser, "--workloads")
    if args.backends is not None:
      args.backends = _choices(args.backends, BACKENDS, parser, "--backends")
    success = run_sweep(args, sys.argv[1:])
  elif args.command == "study":
    args.problem = _choices(args.problem, PROBLEMS, parser, "--problem")
    args.only = _choices(args.only, PARTS, parser, "--only")
    success = run_study(args, sys.argv[1:])
  elif args.command == "report":
    print(f"report written to {report(args.study_dir.resolve())}")
    success = True
  elif args.command == "modes":
    from benchmarks.harness.timing import summarize_modes

    rows = summarize_modes(args.inputs, args.out)
    print(f"{len(rows)} deployment mode rows written to {args.out}")
    success = bool(rows)
  elif args.command == "smoke":
    success = smoke(args)
  else:
    if args.repetitions is not None and args.repetitions < 1:
      parser.error("--repetitions must be positive")
    if args.headline and args.boost is None:
      parser.error("--headline requires --boost on or off")
    problems = _choices(args.problem, tuple(CLOSED_LOOP_PAIRS), parser, "--problem")
    solvers = _choices(args.solver, ("ipopt", "sqp", "none"), parser, "--solver")
    oracles = _choices(args.oracle or ["scaly"], ("scaly", "casadi"), parser, "--oracle")
    if solvers == ["none"] and args.oracle is not None:
      parser.error("--solver none does not accept --oracle")
    pairs = [(solver, oracle) for solver in solvers for oracle in ([None] if solver == "none" else oracles)]
    if args.casadi_interpreted and pairs != [("ipopt", "casadi")]:
      parser.error("--casadi-interpreted requires --solver ipopt --oracle casadi")
    for problem in problems:
      for pair in pairs:
        if pair not in CLOSED_LOOP_PAIRS[problem]:
          choices = ", ".join(solver_oracle_name(*allowed) for allowed in CLOSED_LOOP_PAIRS[problem])
          parser.error(f"{solver_oracle_name(*pair)} is not available for --problem {problem} (choose from {choices})")
    episodes = [(problem, *pair) for problem in problems for pair in pairs]
    output_root = closed_loop_results_root(smoke=args.smoke, out_dir=args.out_dir).resolve()
    if args.repetitions is not None or len(episodes) > 1:
      from benchmarks.harness.timing import summarize_modes

      random.Random(args.order_seed).shuffle(episodes)
      run_order = []
      for repetition in range(1, (args.repetitions or 1) + 1):
        if args.headline:
          require_headline_settings(args.boost == "on")
        repeat_root = output_root / f"repeat_{repetition}"
        repeat_root.mkdir(parents=True, exist_ok=True)
        offset = (repetition - 1) % len(episodes)
        for problem, solver, provider in episodes[offset:] + episodes[:offset]:
          if args.headline:
            require_headline_settings(args.boost == "on")
          run_order.append({"repetition": repetition, "problem": problem, "solver": solver, "oracle": provider})
          command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "closed-loop",
            "--problem",
            problem,
            "--solver",
            solver,
            "--out-dir",
            str(repeat_root),
          ]
          if provider is not None:
            command += ["--oracle", provider]
          if args.smoke:
            command += ["--smoke"]
          if args.casadi_interpreted:
            command += ["--casadi-interpreted"]
          name = "casadi_interpreted" if args.casadi_interpreted else solver_oracle_name(solver, provider)
          cache = repeat_root / "cache" / problem / name
          if cache.exists():
            if not args.overwrite:
              parser.error(f"fresh-process run requires an unused output directory: {repeat_root} (or pass --overwrite)")
            shutil.rmtree(cache)
            shutil.rmtree(repeat_root / problem / name, ignore_errors=True)
          cache.mkdir(parents=True)
          subprocess.run(
            command, check=True, env={**os.environ, "SCALY_CACHE_DIR": str(cache), "SCALY_CASADI_IPOPT_CACHE": str(cache / "casadi-ipopt")}
          )
          if args.headline:
            require_headline_settings(args.boost == "on")
      summarize_modes(sorted(output_root.glob("repeat_*/**/modes.csv")), output_root / "modes.summary.csv")
      write(output_root / "modes.summary.csv", {**collect(ROOT, gbench.compiler(), sys.argv[1:]), "run_order": run_order})
      print(f"Repeated episode artifacts written to {output_root}")
      return
    ((problem, solver, oracle),) = episodes
    if args.casadi_interpreted:
      output_root /= "interpreted"
    output = run_closed_loop(
      problem,
      smoke=args.smoke,
      solver=solver,
      oracle=oracle,
      out_dir=output_root,
      casadi_interpreted=args.casadi_interpreted,
      cli_args=sys.argv[1:],
    )
    print(f"closed-loop artifacts written to {output}")
    layout = layout_path(problem)
    hint = f"import {layout}" if layout.is_file() else f"no layout checked in yet; export one from Desktop to {layout}"
    print(f"Foxglove: {hint}, then open {output / 'episode.mcap'}")
    success = True
  raise SystemExit(0 if success else 1)


if __name__ == "__main__":
  main()
