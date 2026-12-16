"""Measure the 3D Fatrop paper chain's mapped stage derivatives on two Scaly revisions."""

from __future__ import annotations

import numpy as np
from typing import Annotated
import argparse
import io
import json
import os
from pathlib import Path
import platform
import random
import shlex
from statistics import median
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[3]
N = 25
SPRING, LENGTH, MASS, GRAVITY = 1.6, 0.0055, 0.03, 9.81
CFLAGS = ("-O2", "-march=native", "-fno-math-errno")
GATE_US = 912

sys.path.insert(0, str(ROOT))


def paper_chain(masses):
  import numpy as np
  import scaly as sc

  nx = 3 * (2 * masses + 1)
  position_size = 3 * (masses + 1)

  @sc.function
  def link(left: sc.Vector3d, right: sc.Vector3d):
    d = right - left
    squares = sc.sumsqr(d)
    norm = sc.where(squares > 0, squares.sqrt(), 0.0)
    return SPRING * (1.0 - LENGTH / norm) * d

  @sc.function
  def ode(x: Annotated[sc.Expr[np.ndarray], nx], u: sc.Vector3d):
    positions = sc.concat([sc.const(np.zeros(3)), x[:position_size]])
    forces = sc.vmap(link, masses + 1)(sc.window(positions, 0, 3), sc.window(positions, 3, 3)).ravel()
    gravity = sc.const(np.tile([0.0, -GRAVITY * MASS, 0.0], masses))
    return sc.concat([x[position_size:], u, (1.0 / MASS) * (forces[3:] - forces[: 3 * masses] + gravity)])

  @sc.function
  def step(x: Annotated[sc.Expr[np.ndarray], nx], u: sc.Vector3d):
    dt = 2.0 / N
    k1 = ode(x, u)
    k2 = ode(x + 0.5 * dt * k1, u)
    k3 = ode(x + 0.5 * dt * k2, u)
    k4 = ode(x + dt * k3, u)
    return x + (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)

  @sc.function
  def cost(x: Annotated[sc.Expr[np.ndarray], nx], u: sc.Vector3d):
    end_error = x[3 * masses : position_size] - sc.const(np.array([1.0, 0.0, 0.0]))
    return 25.0 * sc.sumsqr(end_error) + sc.sumsqr(x[position_size:]) + 0.01 * sc.sumsqr(u)

  return sc.DiscreteOCP(N=N, dynamics=step, stage_cost=cost, u_bounds=(-1.0, 1.0), name=f"paper_chain_M{masses}")


def sample_and_reference(masses, kernel):
  import casadi as ca
  import numpy as np

  nx = 3 * (2 * masses + 1)
  width = nx + 3
  position_size = 3 * (masses + 1)
  stage = ca.MX.sym("stage", width)
  state, control = stage[:nx], stage[nx:]
  positions = ca.horzcat(ca.DM.zeros(3, 1), ca.reshape(state[:position_size], 3, masses + 1))
  delta = positions[:, 1:] - positions[:, :-1]
  squared = ca.sum1(delta * delta)
  norm = ca.if_else(squared > 0, ca.sqrt(squared), 0)
  forces = SPRING * delta * ca.repmat(1 - LENGTH / norm, 3, 1)
  acceleration = (forces[:, 1:] - forces[:, :-1]) / MASS + ca.repmat(ca.DM([0, -GRAVITY, 0]), 1, masses)
  rhs = ca.Function("rhs", [stage], [ca.vertcat(state[position_size:], control, ca.vec(acceleration))])

  def step(dt):
    k1 = rhs(stage)
    k2 = rhs(ca.vertcat(state + dt / 2 * k1, control))
    k3 = rhs(ca.vertcat(state + dt / 2 * k2, control))
    k4 = rhs(ca.vertcat(state + dt * k3, control))
    return state + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

  goal = np.array([1.0, 0.0, 0.0])
  line = np.linspace(np.zeros(3), goal, masses + 2)
  x0 = np.concatenate([line[1:].ravel(), np.zeros(3 * masses)])
  simulate = ca.Function("simulate", [stage], [step(0.05)])
  for _ in range(3):
    x0 = np.asarray(simulate(np.r_[x0, [-1.5, 1.5, 1.5]])).ravel()
  initial_guess = np.zeros(width)
  initial_guess[: 3 * masses] = line[1:-1].ravel()
  rng = np.random.default_rng(0)
  z = np.concatenate([np.tile(initial_guess, N), initial_guess[:nx]]) + 0.05 * rng.standard_normal(N * width + nx)
  stages = z[: N * width].reshape(N, width)

  dynamics = step(2.0 / N)
  if kernel == "jac":
    jac = ca.Function("reference_jac", [stage], [ca.jacobian(dynamics, stage)])
    return (z, x0), (np.stack([np.asarray(jac(s)) for s in stages]), np.eye(nx), np.zeros(0), np.zeros(0))

  scale = 1.0
  multipliers = rng.uniform(-1.0, 1.0, (N + 1, nx))
  lam = ca.MX.sym("lam", nx)
  cost = 25 * ca.sumsqr(state[3 * masses : position_size] - goal) + ca.sumsqr(state[position_size:]) + 0.01 * ca.sumsqr(control)
  hessian, gradient = ca.hessian(scale * cost + ca.dot(lam, dynamics), stage)
  hess = ca.Function("reference_hess", [stage, lam], [ca.vertcat(hessian, gradient.T)])
  blocks = np.stack([np.asarray(hess(values, weights)) for values, weights in zip(stages, multipliers[1:], strict=True)])
  blocks[0, -1, :nx] += multipliers[0]
  return (z, x0, np.array(scale), multipliers.ravel()), (blocks, np.zeros((nx + 1, nx)))


def driver(symbol, header, inputs, outputs):
  arg = ", ".join(f"in_{i}.data()" for i in range(len(inputs)))
  res = ", ".join(f"out_{i}.data()" for i in range(len(outputs)))
  declarations = [f"static std::array<double, {size}> in_{i};" for i, size in enumerate(inputs)]
  checks = [f'load("in-{i}.bin", in_{i})' for i in range(len(inputs))]
  compares = []
  for i, size in enumerate(outputs):
    declarations.append(f"static std::array<double, {max(size, 1)}> out_{i};")
    if size:
      declarations.append(f"static std::array<double, {size}> expected_{i};")
      checks.append(f'load("expected-{i}.bin", expected_{i})')
      compares.append(f"error = std::max(error, relative_error(out_{i}, expected_{i}));")
  return f"""#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <string_view>
#include <benchmark/benchmark.h>
#include "{header}"

{chr(10).join(declarations)}
static const void* arg[] = {{{arg}}};
static void* res[] = {{{res}}};
static {symbol}_workspace_t workspace;

template <std::size_t Size>
bool load(const char* path, std::array<double, Size>& data) {{
  std::FILE* file = std::fopen(path, "rb");
  if (!file) return false;
  std::size_t count = std::fread(data.data(), sizeof(double), Size, file);
  std::fclose(file);
  return count == Size;
}}

template <std::size_t Size>
double relative_error(const std::array<double, Size>& got, const std::array<double, Size>& expected) {{
  double error = 0;
  for (std::size_t i = 0; i < Size; ++i) {{
    if (!std::isfinite(got[i])) return std::numeric_limits<double>::infinity();
    error = std::max(error, std::abs(got[i] - expected[i]) / (1 + std::abs(expected[i])));
  }}
  return error;
}}

static void stage_kernel(benchmark::State& state) {{
  for (auto _ : state) {{
    int status = {symbol}_abi(arg, res, &workspace);
    benchmark::DoNotOptimize(status);
    benchmark::ClobberMemory();
  }}
}}
BENCHMARK(stage_kernel);

int main(int argc, char** argv) {{
  if (!({" && ".join(checks)}) || {symbol}_abi(arg, res, &workspace) != 0) return 2;
  double error = 0;
  {chr(10).join(compares)}
  std::fprintf(stderr, "maximum normalized error %.17g\\n", error);
  if (error > 1e-9) return 2;
  if (argc == 2 && std::string_view(argv[1]) == "--check-only") return 0;
  benchmark::Initialize(&argc, argv);
  if (benchmark::ReportUnrecognizedArguments(argc, argv)) return 1;
  benchmark::RunSpecifiedBenchmarks();
  benchmark::Shutdown();
}}
"""


def loop_counts(program):
  from scaly.ir.program import ProgramOp, walk_program

  def operators(nodes):
    return sorted(
      {
        ("/" if n.op == ProgramOp.DIV else "%") + (str(n.args[1].attrs["value"]) if n.args[1].op == ProgramOp.CONST_INT else "?")
        for n in nodes
        if n.dtype.is_integer and n.op in (ProgramOp.DIV, ProgramOp.MOD)
      }
    )

  widened, scalar = 0, 0
  widened_sites, scalar_sites = [], []
  for proc in program.args:
    pending = list(proc.args[proc.attrs["param_count"] :])
    while pending:
      node = pending.pop()
      if node.op != ProgramOp.FOR:
        if node.op in (ProgramOp.BLOCK, ProgramOp.IF):
          pending.extend(node.args)
        continue
      rng, *body = node.args
      site = {"procedure": proc.attrs["name"], "range": rng.attrs["name"]}
      if (helper := node.attrs.get("vector_helper")) is not None:
        widened += 1
        if ops := operators(n for stmt in body for n in walk_program(stmt)):
          widened_sites.append({**site, "helper": helper, "trips": node.attrs["vector_count"], "operators": ops})
        continue

      scalar += 1
      # Charge a scalar division to its nearest loop. A widened helper owns its full body.
      direct = [rng]
      while body:
        stmt = body.pop()
        if stmt.op == ProgramOp.FOR:
          pending.append(stmt)
        elif stmt.op in (ProgramOp.BLOCK, ProgramOp.IF):
          body.extend(stmt.args)
        else:
          direct.append(stmt)
      if ops := operators(n for stmt in direct for n in walk_program(stmt)):
        scalar_sites.append({**site, "operators": ops})
  return {"widened_loops": widened, "widened_index_dividers": widened_sites, "scalar_loops": scalar, "scalar_index_dividers": scalar_sites}


def build(cell, masses, kernel, probe_only):
  from scaly.codegen import write_module
  from scaly.solvers._stage import stage_oracles

  problem = paper_chain(masses).stage_problem()
  fun = getattr(stage_oracles(problem), kernel)
  module = write_module(fun, cell, cpu="native", lanes="auto", vector_libm="glibc")
  source_size = (cell / module.source_name).stat().st_size
  if source_size > 50 * 1024**2:
    raise RuntimeError(f"{cell}: generated source exceeds 50 MiB")
  info = {
    "source_bytes": source_size,
    "workspace_bytes": module.workspace_size,
    **loop_counts(module.program),
    "scaly_source": str(Path(sys.modules["scaly"].__file__).resolve()),
  }
  if probe_only:
    (cell / "build.json").write_text(json.dumps(info, indent=2) + "\n")
    return

  import numpy as np
  from benchmarks.harness import compiler_version, object_bytes, vector_symbols
  from benchmarks.harness import gbench
  from scaly.utils.names import c_ident

  sample, expected = sample_and_reference(masses, kernel)
  input_sizes = [value.size for value in fun.inputs]
  output_sizes = [value.size for value in fun.outputs]
  assert input_sizes == [value.size for value in sample], fun.input_names
  assert output_sizes == [value.size for value in expected], fun.output_names
  for prefix, values in (("in", sample), ("expected", expected)):
    for i, value in enumerate(values):
      assert np.isfinite(value).all()
      np.asarray(value, dtype=np.float64).tofile(cell / f"{prefix}-{i}.bin")
  symbol = c_ident(fun.name)
  (cell / "benchmark.cpp").write_text(driver(symbol, module.header_name, input_sizes, output_sizes))
  cflags, libraries = gbench.gbench_flags()
  commands = [
    ["gcc", *CFLAGS, "-c", module.source_name, "-o", "kernel.o"],
    [*gbench.compiler(), "-std=c++17", "-O3", *cflags, "benchmark.cpp", "kernel.o", *libraries, "-lmvec", "-lm", "-o", "benchmark"],
  ]
  with (cell / "compile.log").open("w") as log:
    for command in commands:
      log.write(f"$ {shlex.join(command)}\n")
      log.flush()
      subprocess.run(command, cwd=cell, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=180)
  with (cell / "check.log").open("w") as log:
    subprocess.run(["./benchmark", "--check-only"], cwd=cell, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=30)
  (cell / "build.json").write_text(
    json.dumps(
      {
        **info,
        "benchmark": "stage_kernel",
        "object_bytes": object_bytes(cell / "kernel.o")[0],
        "gcc": compiler_version("gcc"),
        "cxx": compiler_version(*gbench.compiler()),
        "vector_symbols": vector_symbols(cell / "kernel.o"),
      },
      indent=2,
    )
    + "\n"
  )


def run(args):
  from importlib.metadata import version
  from benchmarks.harness import gbench
  from benchmarks.harness.provenance import require_headline_settings

  refs = {"base": args.base_ref, "head": args.head_ref}
  revisions = {label: subprocess.check_output(["git", "rev-parse", ref], cwd=ROOT, text=True).strip() for label, ref in refs.items()}
  settings = {"SCALY_CC": "gcc", "SCALY_VECTOR_LIBM": "glibc", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "PYTHONHASHSEED": "0"}
  args.out.mkdir(parents=True)
  manifest = {
    "command": sys.argv,
    "revisions": revisions,
    "settings": settings,
    "host": platform.node(),
    "glibc": platform.libc_ver(),
    "python": platform.python_version(),
    "packages": {package: version(package) for package in (("numpy",) if args.probe_only else ("numpy", "casadi"))},
    "runs": [],
  }
  timing = not (args.check_only or args.probe_only)
  if timing:
    os.sched_setaffinity(0, {args.cpu})
    manifest["cpu_before"] = require_headline_settings(False)
  (args.out / "study.json").write_text(json.dumps(manifest, indent=2) + "\n")
  for label, revision in revisions.items():
    source = subprocess.check_output(["git", "archive", revision, "src/scaly"], cwd=ROOT)
    with tarfile.open(fileobj=io.BytesIO(source)) as tree:
      tree.extractall(args.out / f"{label}-source", filter="data")

  rng = random.Random(0)
  summaries = {}
  for masses in args.masses:
    for kernel in ("jac", "hess"):
      order = list(revisions)
      rng.shuffle(order)
      for label in order:
        cell = args.out / label / f"M{masses}-{kernel}"
        cell.mkdir(parents=True)
        source = args.out / f"{label}-source" / "src"
        env = {
          **os.environ,
          **settings,
          "PYTHONPATH": str(source),
          "SCALY_CACHE_DIR": str(cell / "cache"),
        }
        with (cell / "build.log").open("w") as log:
          worker = [sys.executable, __file__, str(cell), "--worker", str(masses), kernel]
          if args.probe_only:
            worker.append("--probe-only")
          subprocess.run(
            worker,
            cwd=ROOT,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=480,
            check=True,
          )
        info = json.loads((cell / "build.json").read_text())
        print(
          f"M={masses} {kernel} {label}: {len(info['widened_index_dividers'])}/{info['widened_loops']} widened, "
          f"{len(info['scalar_index_dividers'])}/{info['scalar_loops']} scalar loops with integer / or %",
          flush=True,
        )
      if args.probe_only:
        continue
      base_cell, head_cell = [args.out / label / f"M{masses}-{kernel}" for label in revisions]
      for path in base_cell.glob("*.bin"):
        if path.read_bytes() != (head_cell / path.name).read_bytes():
          raise RuntimeError(f"{head_cell}: {path.name} differs from base")
      if args.check_only:
        continue

      samples = {label: [] for label in revisions}
      for repeat in range(args.repetitions):
        for label in order:
          cell = args.out / label / f"M{masses}-{kernel}"
          info = json.loads((cell / "build.json").read_text())
          status, ns, note = gbench.run_kernel(info, cell, "0.5s")
          (cell / "benchmark.json").replace(cell / f"time-{repeat}.json")
          (cell / "run.log").replace(cell / f"time-{repeat}.log")
          manifest["runs"].append({"M": masses, "kernel": kernel, "revision": label, "status": status, "cpu_ns": ns, "note": note})
          (args.out / "study.json").write_text(json.dumps(manifest, indent=2) + "\n")
          if status != "ok" or ns is None:
            raise RuntimeError(f"{cell}: {status}: {note}")
          samples[label].append(ns / 1000)
        order.reverse()
      summary = {label: median(values) for label, values in samples.items()}
      summaries[f"M{masses}-{kernel}"] = summary
      print(f"M={masses} {kernel}: base {summary['base']:.2f} us, head {summary['head']:.2f} us", flush=True)

  if timing:
    manifest["cpu_after"] = require_headline_settings(False)
    manifest["median_us"] = summaries
    if "M6-hess" in summaries:
      dividers = json.loads((args.out / "head/M6-hess/build.json").read_text())["widened_index_dividers"]
      manifest["M6_hess_gate"] = {"target_us": GATE_US, "passed": summaries["M6-hess"]["head"] <= GATE_US and not dividers}
      print(f"M=6 Hessian gate: {'pass' if manifest['M6_hess_gate']['passed'] else 'fail'} ({GATE_US} us and affine lane indices)")
    (args.out / "study.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("out", type=lambda path: Path(path).resolve())
  parser.add_argument("--base-ref", default="ted/implement-issue-71")
  parser.add_argument("--head-ref", default="HEAD")
  parser.add_argument("--masses", type=int, nargs="+", default=(3, 6, 15))
  parser.add_argument("--cpu", type=int, default=3)
  parser.add_argument("--repetitions", type=int, default=5)
  modes = parser.add_mutually_exclusive_group()
  modes.add_argument("--check-only", action="store_true", help="build and check the C kernels without timing them")
  modes.add_argument("--probe-only", action="store_true", help="emit C and count loops with integer division or remainder")
  parser.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
  args = parser.parse_args()
  if args.worker:
    masses, kernel = args.worker
    build(args.out, int(masses), kernel, args.probe_only)
    return
  if args.check_only or args.probe_only:
    run(args)
    return

  lock = Path.home() / ".scaly-measuring"
  with lock.open("x") as stream:
    stream.write(f"fatrop-affine-derivatives pid:{os.getpid()} out:{args.out}\n")
  try:
    run(args)
  finally:
    lock.unlink()


if __name__ == "__main__":
  main()
