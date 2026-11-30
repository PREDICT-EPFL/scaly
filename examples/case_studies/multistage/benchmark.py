"""Measure the solvers that factor ``Psi`` by stages against PIQP's multistage solver on the chain-mass problem.

    uv run examples/case_studies/multistage/benchmark.py [--work DIR] [--core C] [--M 2,5,10] [--N 10,50,100]

For each chain-mass problem, one scenario, ``M`` masses and horizon ``N``, three solvers:

- ``piqp_sparse`` and ``piqp_dense`` with the stage factorization (``piqp_multistage.backends``).
  Their setup and solve Functions are exported with ``scaly.codegen.write_module`` with the recipe
  the JIT uses on this machine, compiled to objects with the JIT's flags and linked with
  ``../maros_meszaros/driver.c``, which times the generated C with no Python in the process.
  Generation is ``write_module``'s time, compilation the C compiler's, size the C source's bytes
  and the objects' (text + data).
- PIQP 0.7.0, the ``scaly-piqp`` plugin's ``libpiqpc``, with ``kkt_solver = sparse_multistage``,
  timed by its own timers (``compute_timings``).

Each timing is the median over repeated calls, at least 3 and up to ``BUDGET_S`` seconds, pinned to
``--core``. Builds run one at a time, each in its own memory-limited process. A problem whose result
file exists is not run again. The table compares each generated solver's status, iterations and
solution with PIQP's. The timings are of this machine; ``internal/notes/benchmark_protocol.md``
governs any published comparison.
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
EXAMPLES = HERE.parents[1]
sys.path.insert(0, str(EXAMPLES))

DRIVER = HERE.parent / "maros_meszaros" / "driver.c"
EPS = 1e-6  # the benchmark's PIQP tolerances
GENERATE_S = 3600
COMPILE_S = 3600
MEMORY = 12 << 30  # address space per build, one build at a time on a 16 GB machine
BUDGET_S = 2.0
BACKENDS = ("sparse", "dense")


def _limit_memory() -> None:
  if sys.platform != "win32":
    import resource

    resource.setrlimit(resource.RLIMIT_AS, (MEMORY, MEMORY))


def _child(args: list[str], timeout: float, log: Path, core: int | None = None) -> int | str:
  """Run this file with ``args`` in a memory-limited child; its exit code, or ``"timeout"``."""
  command = [sys.executable, str(Path(__file__).resolve()), *args]
  if core is not None:
    command = ["taskset", "-c", str(core), *command]
  with log.open("a") as out:
    try:
      return subprocess.run(command, stdout=out, stderr=subprocess.STDOUT, timeout=timeout, preexec_fn=_limit_memory).returncode
    except subprocess.TimeoutExpired:
      return "timeout"


def _write(path: Path, value: Any) -> None:
  path.write_text(json.dumps(value, indent=1) + "\n")


def _load(path: Path) -> dict[str, Any] | None:
  return json.loads(path.read_text()) if path.exists() else None


def problem(M: int, N: int) -> dict[str, Any]:
  """The chain-mass QP with one scenario, sparse matrices."""
  import importlib.util

  location = EXAMPLES / "case_studies" / "chain_mass_scenario" / "problem.py"
  spec = importlib.util.spec_from_file_location("chain_mass_scenario_problem", location)
  assert spec is not None and spec.loader is not None
  module = sys.modules.setdefault("chain_mass_scenario_problem", importlib.util.module_from_spec(spec))
  spec.loader.exec_module(module)
  return dict(module.ChainMassScenarioProblem(M, 1, N, seed=0).matrices)


def _settings() -> Any:
  from piqp_sparse import Settings

  return Settings(eps_abs=EPS, eps_rel=EPS)


def build(M: int, N: int, backend: str, work: Path) -> None:
  """Export, compile and link one solver's setup and solve; writes ``build.json``."""
  from piqp_multistage.backends import DenseMultistageSolver, SparseMultistageSolver
  from piqp_sparse import solver as solver_mod
  from piqp_sparse.results import INFO_FIELDS
  from piqp_sparse.variables import Variables
  from scaly.codegen import write_module
  from scaly.codegen.abi import c_ident
  from scaly.codegen.toolchain import find_c_compiler, native_recipe, no_gather_flags, vector_libm_flags
  from scaly.function.model import as_concrete

  q = problem(M, N)
  if backend == "dense":
    q = {k: v.toarray() if hasattr(v, "toarray") else v for k, v in q.items()}
  kind = SparseMultistageSolver if backend == "sparse" else DenseMultistageSolver
  record: dict[str, Any] = {"stage": "generate"}
  _write(work / "build.json", record)
  P, A, G = kind._matrices(q["P"], q["A"], q["G"])
  structure, P_values, A_values, G_values = kind._structure_of(P, A, G)
  n, vector = P.shape[0], solver_mod._vector
  raw = [P_values, vector(q["c"], n, 0.0, "c"), A_values, vector(q["b"], structure.p, 0.0, "b"), G_values]
  raw += [vector(q["h_l"], structure.m, -np.inf, "h_l"), vector(q["h_u"], structure.m, np.inf, "h_u")]
  raw += [vector(q["x_l"], n, -np.inf, "x_l"), vector(q["x_u"], n, np.inf, "x_u")]
  method = solver_mod._method(structure, _settings(), kind.backend.name, kind.backend)

  compiler = find_c_compiler()
  assert compiler is not None, "no C compiler"
  cc = compiler.command
  recipe = native_recipe(cc)
  modules = {}
  for part, fun in (("setup", method.setup_function), ("solve", method.solve_function)):
    t = time.perf_counter()
    modules[part] = write_module(fun, work / part, cpu=recipe.cpu, lanes=recipe.lanes, dialect=recipe.dialect, vector_libm=recipe.vector_libm)
    record[f"generate_{part}_s"] = round(time.perf_counter() - t, 3)
    record[f"source_{part}_bytes"] = (work / part / modules[part].source_name).stat().st_size
    _write(work / "build.json", record)

  setup, solve = (as_concrete(modules[p].fun) for p in ("setup", "solve"))
  leaf_bytes = lambda leaves: [int(e.type.storage_size) * e.type.dtype.numpy().itemsize for e in leaves]  # noqa: E731
  names = [*Variables._fields, "status", *INFO_FIELDS]
  record["outputs"] = [[name, e.type.dtype.numpy().str, int(e.type.storage_size)] for name, e in zip(names, solve.outputs, strict=True)]
  meta = [
    len(setup.inputs),
    *leaf_bytes(setup.inputs),
    len(setup.outputs),
    *leaf_bytes(setup.outputs),
    len(solve.outputs),
    *leaf_bytes(solve.outputs),
  ]
  meta += [modules["setup"].workspace_size, modules["solve"].workspace_size]
  (work / "meta.txt").write_text(" ".join(map(str, meta)) + "\n")
  (work / "inputs.bin").write_bytes(b"".join(np.ascontiguousarray(v, dtype=np.float64).tobytes() for v in raw))

  record["stage"] = "compile"
  _write(work / "build.json", record)
  flags = ["-O2", *recipe.cpu_flags, "-fno-math-errno", *no_gather_flags(cc), *vector_libm_flags(cc, recipe.vector_libm)]
  record["compile_command"] = shlex.join([*cc, *flags, "-c"])
  objects = []
  for part, module in modules.items():
    obj = work / f"{part}.o"
    t = time.perf_counter()
    subprocess.run([*cc, *flags, "-c", str(work / part / module.source_name), f"-I{work / part}", "-o", str(obj)], check=True, timeout=COMPILE_S)
    record[f"compile_{part}_s"] = round(time.perf_counter() - t, 3)
    sizes = subprocess.run(["size", str(obj)], capture_output=True, text=True, check=True).stdout.splitlines()[1].split()
    record[f"object_{part}_bytes"] = int(sizes[0]) + int(sizes[1])
    objects.append(str(obj))
    _write(work / "build.json", record)
  symbols = {part: c_ident(module.fun.name) for part, module in modules.items()}
  link = [*cc, *flags, str(DRIVER), *objects, f"-DSETUP={symbols['setup']}_abi", f"-DSOLVE={symbols['solve']}_abi"]
  link += [*(("-lmvec",) if recipe.vector_libm == "glibc" else ()), "-lm", "-o", str(work / "run")]
  subprocess.run(link, check=True)
  record["stage"] = "built"
  _write(work / "build.json", record)


def piqp(M: int, N: int, work: Path) -> None:
  """PIQP's multistage solver, timed by its own timers; writes ``piqp.json`` and ``piqp.npz``."""
  from piqp_sparse import reference

  q = problem(M, N)
  runs, start = [], time.perf_counter()
  while len(runs) < 3 or (time.perf_counter() - start < BUDGET_S and len(runs) < 1000):
    result = reference.solve(**q, settings=_settings(), kkt_solver=reference.SPARSE_MULTISTAGE, compute_timings=True)
    runs.append((result.info["setup_time"], result.info["solve_time"]))
  setup_s, solve_s = (float(np.median([r[i] for r in runs])) for i in range(2))
  info = {"status": result.status.name, "iter": int(result.info["iter"]), "setup_us": setup_s * 1e6, "solve_us": solve_s * 1e6, "reps": len(runs)}
  _write(work / "piqp.json", info)
  np.savez(work / "piqp.npz", allow_pickle=False, **result.variables)


def _outputs(work: Path) -> dict[str, np.ndarray]:
  record = json.loads((work / "build.json").read_text())
  data, offset, out = (work / "outputs.bin").read_bytes(), 0, {}
  for name, dtype, size in record["outputs"]:
    width = np.dtype(dtype).itemsize * int(size)
    out[name] = np.frombuffer(data[offset : offset + width], dtype=dtype).copy()
    offset += width
  return out


def _status(code: int) -> str:
  from piqp_sparse.results import FROM_SCALY_STATUS

  import scaly as sc

  return FROM_SCALY_STATUS[sc.ScalySolveStatus(code)].name


def report(cases: list[tuple[int, int]], work: Path, out: Path) -> None:
  head = (
    "| M | N | n | Solver | Status | Iter | Δx vs PIQP | Generate s (setup + solve) | Compile s | Setup ms | Solve ms | C source kB | Object kB |\n"
    "|---|---|--:|---|---|--:|--:|--:|--:|--:|--:|--:|--:|"
  )
  lines, rows = [head], []
  for M, N in cases:
    d = work / f"M{M}_N{N}"
    p = _load(d / "piqp.json")
    x_ref = None
    if p and (d / "piqp.npz").exists():
      with np.load(d / "piqp.npz") as z:
        x_ref = z["x"]
    n = len(x_ref) if x_ref is not None else ""
    if p:
      lines.append(
        f"| {M} | {N} | {n} | PIQP multistage | {p['status']} | {p['iter']} | | | | {p['setup_us'] / 1e3:.3g} | {p['solve_us'] / 1e3:.3g} | | |"
      )
    for backend in BACKENDS:
      b, t = _load(d / backend / "build.json"), _load(d / backend / "timing.json")
      row: dict[str, Any] = {"M": M, "N": N, "solver": backend, "build": b, "timing": t, "piqp": p}
      if not b or b.get("stage") != "built":
        lines.append(f"| {M} | {N} | {n} | piqp_{backend} + stages | not built: {(b or {}).get('stage')} | | | | | | | | |")
        rows.append(row)
        continue
      status = it = dx = "–"
      if t and "failure" not in t and (d / backend / "outputs.bin").exists():
        v = _outputs(d / backend)
        status, it = _status(int(v["status"][0])), int(v["iter"][0])
        if x_ref is not None:
          dx = f"{float(np.abs(v['x'] - x_ref).max() / max(1.0, np.abs(x_ref).max())):.0e}"
          row["dx"] = dx
      gen = f"{b['generate_setup_s']:.1f} + {b['generate_solve_s']:.1f}"
      cc = b["compile_setup_s"] + b["compile_solve_s"]
      src = (b["source_setup_bytes"] + b["source_solve_bytes"]) / 1e3
      obj = (b["object_setup_bytes"] + b["object_solve_bytes"]) / 1e3
      setup = f"{t['setup_median_us'] / 1e3:.3g}" if t and "failure" not in t else "–"
      solve = f"{t['solve_median_us'] / 1e3:.3g}" if t and "failure" not in t else "–"
      lines.append(
        f"| {M} | {N} | {n} | piqp_{backend} + stages | {status} | {it} | {dx} | {gen} | {cc:.1f} | {setup} | {solve} | {src:,.0f} | {obj:,.0f} |"
      )
      rows.append(row)
  out.write_text("\n".join(lines) + "\n")
  _write(out.with_suffix(".json"), rows)


# The record of each problem's stages: pattern, ordering, operation counts and source size.

ORDERING = "the given order of the variables, unpermuted, as PIQP's sparse_multistage"
_DEFINITION = re.compile(r"^(?:static )?(?:inline )?(?:void|int|double|int64_t|bool)\s+(\w+)\s*\([^;{]*\)\s*\{", re.MULTILINE)
# the stage kernels, the loop bodies that call them, and the dense linalg they call
_KERNEL = re.compile(r"^(ms_|cholesky_|solve_triangular_)")


def stage_flops(d: int, o: int, a: int) -> dict[str, int]:
  """Flops of one regular stage as ``stages.py``'s kernels compute it, every entry of each block, in PIQP's counts (``flops_*``)."""
  from piqp_multistage.multistage_kkt import flops_gemm, flops_potrf, flops_trsm

  return {
    # factor_D: C C^T, chol; factor_B: L^-1 B^T; factor_E: F C^T, L^-1 (E - F C^T)^T, F F^T
    "factor": flops_gemm(o, o, d) + flops_potrf(d) + flops_trsm(d, o) + flops_gemm(a, o, d) + flops_trsm(d, a) + flops_gemm(a, a, d),
    # forward_D, forward_B, forward_E
    "forward": flops_trsm(d, 1) + flops_gemm(o, 1, d) + flops_gemm(a, 1, d),
    # backward_E, backward_B, backward_D
    "backward": flops_gemm(d, 1, a) + flops_gemm(d, 1, o) + flops_trsm(d, 1),
  }


def kernel_bytes(source: Path) -> dict[str, int]:
  """The bytes of each stage-kernel function in a generated C file, by name."""
  text = source.read_text()
  starts = [(m.start(), m.group(1)) for m in _DEFINITION.finditer(text)]
  sizes: dict[str, int] = {}
  for (start, name), (end, _) in zip(starts, [*starts[1:], (len(text), "")], strict=True):
    if _KERNEL.match(name):
      sizes[name] = sizes.get(name, 0) + end - start
  return sizes


def stage_record(M: int, N: int, work: Path) -> dict[str, Any]:
  """The stage pattern, ordering and horizon of one problem, its operation counts per stage and the size of its generated C."""
  from piqp_multistage import MultistageKKT
  from piqp_multistage.stages import StageLayout

  q = problem(M, N)
  analysis = MultistageKKT.from_matrices(q["P"], q["A"], q["G"])
  g = StageLayout.of(analysis)
  kernels = analysis.stage_kernels()
  regular = {kind: getattr(kernels, kind)[kernels.kernel_of(kind, 1) or 0] for kind in ("D", "B", "E")}
  out: dict[str, Any] = {
    "M": M,
    "N": N,
    "n": g.n,
    "ordering": ORDERING,
    "layout": {"regular_stages": g.R, "stage": g.d, "coupling_rows": g.o, "last_stage": g.t, "arrow": g.a},
    # the regular stage's pattern in L: entries the kernel computes against the dense block's
    "pattern": {kind: {"shape": list(k.shape), "entries": len(k.entries), "dense": k.shape[0] * k.shape[1]} for kind, k in regular.items()},
    "kernels": {kind: len(getattr(kernels, kind)) for kind in ("D", "B", "E")},
    "flops_per_stage": stage_flops(g.d, g.o, g.a),
  }
  for backend in BACKENDS:
    b = _load(work / backend / "build.json")
    if not b or b.get("stage") != "built":
      continue
    solve_c = next((work / backend / "solve").glob("*.c"))
    out[backend] = {
      "source_bytes": b["source_setup_bytes"] + b["source_solve_bytes"],
      "kernel_bytes": sum(kernel_bytes(solve_c).values()),
      "kernels": kernel_bytes(solve_c),
    }
  return out


def write_record(cases: list[tuple[int, int]], work: Path, out: Path) -> None:
  """``record.md`` and ``record.json``: one row per problem."""
  head = (
    "| M | N | n | Stages: R x d + t, arrow a | Pattern of L, regular stage: D / B / E entries of dense | Kernels D / B / E "
    "| Flops per stage: factor / forward / backward | Stage kernels C bytes, sparse / dense | Whole C kB, sparse / dense |\n"
    "|---|---|--:|---|---|---|---|--:|--:|"
  )
  lines, records = [head], []
  for M, N in cases:
    r = stage_record(M, N, work / f"M{M}_N{N}")
    records.append(r)
    g, p, f, k = r["layout"], r["pattern"], r["flops_per_stage"], r["kernels"]
    pattern = " / ".join(f"{p[kind]['entries']} of {p[kind]['dense']}" for kind in ("D", "B", "E"))
    kernel_c = " / ".join(f"{r[b]['kernel_bytes']:,}" if b in r else "–" for b in BACKENDS)
    whole = " / ".join(f"{r[b]['source_bytes'] / 1e3:,.0f}" if b in r else "–" for b in BACKENDS)
    lines.append(
      f"| {M} | {N} | {r['n']} | {g['regular_stages']} x {g['stage']} + {g['last_stage']}, arrow {g['arrow']} | {pattern} "
      f"| {k['D']} / {k['B']} / {k['E']} | {f['factor']:,} / {f['forward']:,} / {f['backward']:,} | {kernel_c} | {whole} |"
    )
  lines += ["", f"Ordering: {ORDERING}. Flops count every entry of each block, as the kernels compute them, in PIQP's `flops_*` counts."]
  out.write_text("\n".join(lines) + "\n")
  _write(out.with_suffix(".json"), records)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("--work", type=Path, default=HERE / "build")
  parser.add_argument("--core", type=int, default=3)
  parser.add_argument("--M", default="2,5,10", help="numbers of masses, comma separated")
  parser.add_argument("--N", default="10,50,100", help="horizons, comma separated")
  args = parser.parse_args()
  cases = [(int(M), int(N)) for M in args.M.split(",") for N in args.N.split(",")]
  args.work.mkdir(parents=True, exist_ok=True)
  for M, N in cases:
    d = args.work / f"M{M}_N{N}"
    for backend in BACKENDS:
      w = d / backend
      w.mkdir(parents=True, exist_ok=True)
      b = _load(w / "build.json")
      if b is None or (b.get("stage") != "built" and "failed" not in b.get("stage", "")):
        code = _child(["_build", str(M), str(N), backend, str(w)], GENERATE_S + 2 * COMPILE_S, w / "log.txt")
        b = _load(w / "build.json") or {"stage": "generate"}
        if b.get("stage") != "built":
          _write(w / "build.json", b | {"stage": f"failed in {b.get('stage')} ({'timeout' if code == 'timeout' else 'out of memory or error'})"})
      if b.get("stage") == "built" and not (w / "timing.json").exists():
        try:
          run = subprocess.run(
            ["taskset", "-c", str(args.core), str(w / "run"), str(w), str(BUDGET_S)], capture_output=True, text=True, timeout=3600, check=True
          )
          _write(w / "timing.json", json.loads(run.stdout))
        except (subprocess.SubprocessError, json.JSONDecodeError) as error:
          _write(w / "timing.json", {"failure": str(error)[:200]})
      print(f"M={M} N={N} {backend}: {(_load(w / 'build.json') or {}).get('stage')}", flush=True)
    if not (d / "piqp.json").exists():
      _child(["_piqp", str(M), str(N), str(d)], 3600, d / "log.txt", args.core)
    print(f"M={M} N={N}: timed", flush=True)
    report(cases, args.work, args.work / "results.md")
  write_record(cases, args.work, args.work / "record.md")
  print((args.work / "results.md").read_text())
  print((args.work / "record.md").read_text())


if __name__ == "__main__":
  if len(sys.argv) > 1 and sys.argv[1] == "_build":
    build(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], Path(sys.argv[5]))
  elif len(sys.argv) > 1 and sys.argv[1] == "_piqp":
    piqp(int(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4]))
  else:
    main()
