"""Measure ``piqp_scaly``'s multistage backend, and its sparse backend beside it, against PIQP's multistage solver on the chain-mass problem.

    uv run examples/case_studies/multistage/benchmark.py [--work DIR] [--core C] [--M 2,5,10] [--N 10,50,100]

For each chain-mass problem, one scenario, ``M`` masses and horizon ``N``, three solvers:

- ``piqp_scaly``'s ``MULTISTAGE_DENSE_BLOCKS``, which factors ``Psi`` by stages, and ``SPARSE``, which
  factors it with a sparse LDL^T in AMD order. Their setup and solve Functions are exported with
  ``scaly.codegen.write_module`` with the recipe the JIT uses on this machine, compiled to objects
  with the JIT's flags and linked with ``../maros_meszaros/driver.c``, which times the generated C
  with no Python in the process. Generation is ``write_module``'s time, compilation the C
  compiler's, size the C source's bytes and the objects' (text + data).
- PIQP 0.7.0, the ``scaly-piqp`` plugin's ``libpiqpc``, with ``kkt_solver = sparse_multistage``,
  timed by its own timers (``compute_timings``).

Each timing is the median over repeated calls, at least 3 and up to ``BUDGET_S`` seconds, pinned to
``--core``. Builds run one at a time, each in its own memory-limited process. A problem whose result
file exists is not run again. The table compares each generated solver's status, iterations and
solution with PIQP's, and ``record.md`` the multistage backend's blocks and runs of stages. The
timings are of this machine; ``internal/notes/benchmark_protocol.md`` governs any published
comparison.
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, cast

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
BACKENDS = ("multistage_dense_blocks", "sparse")
# written into each build.json: a build without it, or with another backend, came from an earlier
# version of this benchmark (the old piqp_multistage solvers also used a "sparse" directory) and is redone
SOLVER = "piqp_scaly"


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
  from piqp_scaly import Settings

  return Settings(eps_abs=EPS, eps_rel=EPS)


def build(M: int, N: int, backend: str, work: Path) -> None:
  """Export, compile and link one solver's setup and solve; writes ``build.json``."""
  from scaly.solvers.generated.qp_ipm import (
    INFO_FIELDS,
    MULTISTAGE_DENSE_BLOCKS,
    SOLUTION_FIELDS,
    SPARSE,
    build_qp_solver as build_solver,
  )
  from scaly.codegen import write_module
  from scaly.codegen.abi import c_ident
  from scaly.codegen.toolchain import find_c_compiler, native_recipe, no_gather_flags, no_if_convert_flags, vector_libm_flags
  from scaly.function.model import as_concrete

  q = problem(M, N)
  record: dict[str, Any] = {"stage": "generate", "solver": SOLVER, "backend": backend}
  _write(work / "build.json", record)
  kind = {"sparse": SPARSE, "multistage_dense_blocks": MULTISTAGE_DENSE_BLOCKS}[backend]
  bounds = {k: q[k] for k in ("h_l", "h_u", "x_l", "x_u")}
  solver = build_solver(q["P"], q["A"], q["G"], **bounds, settings=_settings(), backend=kind, name=f"chain_mass_{backend}_M{M}_N{N}")
  raw = _leaves(solver.values(**{k: q[k] for k in solver.inputs}))
  compiler = find_c_compiler()
  assert compiler is not None, "no C compiler"
  cc = compiler.command
  recipe = native_recipe(cc)
  modules = {}
  for part, fun in (("setup", solver.setup), ("solve", solver.solve)):
    t = time.perf_counter()
    modules[part] = write_module(fun, work / part, cpu=recipe.cpu, vector_width=recipe.vector_width, dialect=recipe.dialect, vector_libm=recipe.vector_libm)
    record[f"generate_{part}_s"] = round(time.perf_counter() - t, 3)
    record[f"source_{part}_bytes"] = (work / part / modules[part].source_name).stat().st_size
    _write(work / "build.json", record)

  setup, solve = (as_concrete(modules[p].fun) for p in ("setup", "solve"))
  leaf_bytes = lambda leaves: [int(e.type.storage_size) * e.type.dtype.numpy().itemsize for e in leaves]  # noqa: E731
  names = ["status", *SOLUTION_FIELDS, *INFO_FIELDS]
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
  flags = ["-O2", *recipe.release_flags, *no_gather_flags(cc), *no_if_convert_flags(cc), *vector_libm_flags(cc, recipe.vector_libm)]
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
  from piqp_scaly import reference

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
  from scaly.solvers.generated.qp_ipm import FROM_SCALY_STATUS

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
        lines.append(f"| {M} | {N} | {n} | piqp_scaly {backend} | not built: {(b or {}).get('stage')} | | | | | | | | |")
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
        f"| {M} | {N} | {n} | piqp_scaly {backend} | {status} | {it} | {dx} | {gen} | {cc:.1f} | {setup} | {solve} | {src:,.0f} | {obj:,.0f} |"
      )
      rows.append(row)
  out.write_text("\n".join(lines) + "\n")
  _write(out.with_suffix(".json"), rows)


# The record of each problem's stages: the blocks, the runs and the operation counts.

ORDERING = "the given order of the variables, unpermuted, as PIQP's sparse_multistage"


def _leaves(tree: Any) -> list[Any]:
  return [leaf for part in tree for leaf in _leaves(part)] if isinstance(tree, tuple) else [tree]


def _analysis(q: dict[str, Any]) -> Any:
  """The multistage backend's ``MultistageKKT`` for the patterns of ``q``, built outside any Function: only its blocks and runs are read."""
  from types import SimpleNamespace

  from scipy import sparse

  import scaly as sc
  from scaly.solvers.generated.kkt.block import MultistageKKT

  def packed(M: Any) -> sc.Expr:
    M = sparse.coo_array(M)
    pattern, _ = sc.SparsityPattern(M.shape, rows=tuple(M.row.tolist()), cols=tuple(M.col.tolist())).canonicalize()
    return sc.pack(sc.const(np.ones(pattern.nnz)), pattern)

  A, G = sparse.csr_array(q["A"]), sparse.csr_array(q["G"])
  data = SimpleNamespace(n=q["P"].shape[0], p=A.shape[0], m=G.shape[0], P_utri=packed(sparse.triu(q["P"])), AT=packed(A.T), GT=packed(G.T))
  return MultistageKKT(cast(Any, data))  # only the patterns of the data are read


def stage_flops(d: int, o: int, a: int) -> dict[str, int]:
  """Flops of one stage with a ``d x d`` diagonal block, ``o`` coupling rows and an arrow ``a`` wide, every entry of each block, in PIQP's counts (``flops_*``)."""
  from scaly.solvers.generated.kkt.arrow import flops_gemm, flops_potrf, flops_trsm

  return {
    # L = chol(D - C C^T); C = B L^-T; F = (E - F C^T) L^-T and the corner's F F^T
    "factor": flops_gemm(o, o, d) + flops_potrf(d) + flops_trsm(d, o) + flops_gemm(a, o, d) + flops_trsm(d, a) + flops_gemm(a, a, d),
    "forward": flops_trsm(d, 1) + flops_gemm(o, 1, d) + flops_gemm(a, 1, d),
    "backward": flops_gemm(d, 1, a) + flops_gemm(d, 1, o) + flops_trsm(d, 1),
  }


def stage_record(M: int, N: int, work: Path) -> dict[str, Any]:
  """The blocks and runs of stages of one problem, the operation counts of its longest run's stage and the size of its generated C."""
  q = problem(M, N)
  kkt = _analysis(q)
  *stages, corner = kkt.block_info
  runs = kkt.layout.segments
  longest = runs[max(range(len(runs)), key=lambda i: len(runs[i]))]
  d, o = stages[longest[0]].diag_size, stages[longest[0]].off_diag_size
  out: dict[str, Any] = {
    "M": M,
    "N": N,
    "n": q["P"].shape[0],
    "ordering": ORDERING,
    "blocks": [list(b) for b in kkt.block_info],
    "arrow": corner.diag_size,
    "runs": [[r.start, r.stop] for r in runs],
    "longest_run": {"stages": len(longest), "stage": d, "coupling_rows": o},
    "flops_per_stage": stage_flops(d, o, corner.diag_size),
  }
  for backend in BACKENDS:
    b = _load(work / backend / "build.json")
    if b and b.get("stage") == "built":
      out[backend] = {"source_bytes": b["source_setup_bytes"] + b["source_solve_bytes"]}
  return out


def write_record(cases: list[tuple[int, int]], work: Path, out: Path) -> None:
  """``record.md`` and ``record.json``: one row per problem."""
  head = (
    "| M | N | n | Blocks + arrow | Runs of stages | Longest run: stages x d, o | Flops per stage: factor / forward / backward "
    "| Whole C kB, " + " / ".join(BACKENDS) + " |\n|---|---|--:|---|---|---|---|--:|"
  )
  lines: list[str] = [head]
  records = []
  for M, N in cases:
    r = stage_record(M, N, work / f"M{M}_N{N}")
    records.append(r)
    f, run = r["flops_per_stage"], r["longest_run"]
    runs = ", ".join(f"{a}" if b - a == 1 else f"{a}-{b - 1}" for a, b in r["runs"])
    whole = " / ".join(f"{r[b]['source_bytes'] / 1e3:,.0f}" if b in r else "–" for b in BACKENDS)
    lines.append(
      f"| {M} | {N} | {r['n']} | {len(r['blocks']) - 1} + {r['arrow']} | {runs} | {run['stages']} x {run['stage']}, {run['coupling_rows']} "
      f"| {f['factor']:,} / {f['forward']:,} / {f['backward']:,} | {whole} |"
    )
  lines += ["", f"Ordering: {ORDERING}. Flops count every entry of each block, in PIQP's `flops_*` counts."]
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
      if b is not None and (b.get("solver"), b.get("backend")) != (SOLVER, backend):
        # a stale record must not survive a rebuild that fails before writing its own
        b = None
        for stale in ("build.json", "timing.json"):
          (w / stale).unlink(missing_ok=True)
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
