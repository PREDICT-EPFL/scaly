"""Measure the data memory of ``piqp_scaly``'s generated solver on the oscillating masses of the QOCO paper.

    uv run examples/case_studies/multistage/osc_mass.py [--T 5,20,76] [--masses 4] [--seed 123] [--backend sparse] [--out DIR] [--check]

The problem is ``qoco-benchmarks/problems/oscillating_masses.py`` written as a QP: ``N`` masses on
springs (four in the benchmark), each driven by one force, over a horizon of ``T`` steps of 0.25 s.
The state of the masses is ``x_k`` (``2 N`` positions and velocities) and the forces ``u_k`` (``N``),
so the QP has ``n = 3 N T + 2 N`` variables, ``p = 2 N (T + 1)`` equalities (the initial state and
the dynamics) and ``m = 3 N T`` two-sided inequalities (``|x_k| <= 2`` and ``|u_k| <= 5`` for
``k < T``). The random ``Q``, ``R`` and ``x_0`` are drawn as the benchmark draws them, from NumPy's
legacy generator seeded with ``--seed``, so a QOCOGEN solver generated from the benchmark with the
same seed solves the same problem.

For each ``T`` the solver's ``setup`` and ``solve`` are generated as separate Functions with
``scaly.codegen.write_module``, so that setup's buffers do not count toward solve's. Each is
reported with its workspace (``<name>_WORKSPACE_BYTES``), its largest stack frame, its C source and
the time ``write_module`` took. The workspace of a procedure is its own spilled buffers plus the
largest workspace of a procedure it calls, placed after them, so the table under each Function
follows the chain of calls that sizes it: each procedure's own buffers, and the workspace with its
callees. ``--check`` also compiles the solver, runs it and compares its status, iterations and
solution with PIQP's ``sparse_ldlt_cond`` (or ``sparse_multistage``).

The generated C goes in ``--out``, by default the gitignored
``benchmarks/results/osc_mass_workspace_<date>/``, with ``results.md`` and ``results.json``.
"""

from __future__ import annotations

import argparse
import datetime
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
EXAMPLES = HERE.parents[1]
ROOT = EXAMPLES.parent
sys.path.insert(0, str(EXAMPLES))

MASSES = 4  # as in the QOCO benchmark
SEED = 123  # as in Qocogen's oscmass_qocogen.py
EPS = 1e-6


def problem(T: int, masses: int = MASSES, seed: int = SEED) -> dict[str, Any]:
  """The oscillating masses QP over ``T`` steps: ``P``, ``c``, ``A``, ``b``, ``G``, ``h_l``, ``h_u``, ``x_l``, ``x_u``.

  The data are computed as the benchmark computes them, in the same order and with the same
  operations: ``Q``, ``R`` and then ``x_0`` from ``np.random.seed(seed)``, and ``B`` through
  ``inv(Ac)``. The variables are ordered ``x_0, u_0, x_1, ..., x_T``.
  """
  from scipy import linalg, sparse

  rng = np.random.RandomState(seed)  # the stream np.random.seed(seed) starts
  nx, nu, dt = 2 * masses, masses, 0.25
  Q = np.diag(rng.uniform(0, 10, nx))
  R = np.diag(rng.uniform(0, 10, nu))
  band = -2 * np.eye(nu)
  for i in range(1, nu):
    band[i, i - 1] = band[i - 1, i] = 1
  Ac = np.block([[np.zeros((nu, nu)), np.eye(nu)], [band, np.zeros((nu, nu))]])
  Bc = np.block([[np.zeros((nu, nu))], [np.eye(nu)]])
  Ad = linalg.expm(np.asarray(Ac * dt, dtype=np.float64))
  Bd = np.linalg.inv(Ac) @ (Ad - np.eye(nx)) @ Bc
  x_max, u_max = 2.0, 5.0
  x0 = np.clip(rng.randn(nx), -0.9 * x_max, 0.9 * x_max)

  nz = nx + nu
  n = T * nz + nx
  # the cost sum_k x_k' Q x_k + u_k' R u_k + x_T' Q x_T is 1/2 z' P z
  P = 2 * sparse.block_diag([sparse.coo_array(B) for B in [*([Q, R] * T), Q]], format="csc")
  A = sparse.lil_array((nx * (T + 1), n))
  A[:nx, :nx] = np.eye(nx)
  for k in range(T):
    rows = slice(nx * (k + 1), nx * (k + 2))
    A[rows, k * nz : k * nz + nx] = Ad
    A[rows, k * nz + nx : (k + 1) * nz] = Bd
    A[rows, (k + 1) * nz : (k + 1) * nz + nx] = -np.eye(nx)
  limits = np.tile(np.concatenate([np.full(nx, x_max), np.full(nu, u_max)]), T)
  return {
    "P": sparse.csc_array(P),
    "c": np.zeros(n),
    "A": sparse.csc_array(A),
    "b": np.concatenate([x0, np.zeros(nx * T)]),
    "G": sparse.eye_array(T * nz, n, format="csc"),
    "h_l": -limits,
    "h_u": limits,
    "x_l": np.full(n, -np.inf),
    "x_u": np.full(n, np.inf),
  }


def _settings() -> Any:
  from piqp_scaly import Settings

  return Settings(eps_abs=EPS, eps_rel=EPS)


def _backend(name: str) -> Any:
  from scaly.solvers.generated.qp_ipm import MULTISTAGE_DENSE_BLOCKS, MULTISTAGE_DENSE_BLOCKS_SPARSE_DATA, SPARSE

  return {"sparse": SPARSE, "multistage_dense_blocks": MULTISTAGE_DENSE_BLOCKS, "multistage_dense_blocks_sparse_data": MULTISTAGE_DENSE_BLOCKS_SPARSE_DATA}[name]


def procedures(program: Any) -> dict[str, dict[str, Any]]:
  """Each procedure of a lowered program: its own workspace bytes, its workspace with its callees, its frame and the procedures it calls."""
  from scaly.ir.program import ProgramOp, walk_program

  out = {}
  for proc in program.args:
    own: dict[Any, int] = {}
    callees: list[str] = []
    for node in walk_program(proc):
      if node.op == ProgramOp.BUFFER and "workspace_offset" in node.attrs:
        size = int(np.prod(node.attrs["shape"]))
        own[node.dtype] = max(own.get(node.dtype, 0), int(node.attrs["workspace_offset"]) + size)
      elif node.op == ProgramOp.CALL and node.attrs["callee"] not in callees:
        callees.append(node.attrs["callee"])
    out[proc.attrs["name"]] = {
      "own_bytes": sum(dtype.itemsize * n for dtype, n in own.items()),
      "workspace_bytes": int(proc.attrs.get("sz_w", 0)),
      "frame_bytes": int(proc.attrs.get("frame_bytes", 0)),
      "callees": callees,
    }
  return out


def chain(procs: dict[str, dict[str, Any]], main: str) -> list[str]:
  """The procedures from ``main`` down the callee with the largest workspace, the chain that sizes ``main``'s workspace."""
  names = [main]
  while callees := [c for c in procs[names[-1]]["callees"] if c in procs and c not in names]:
    names.append(max(callees, key=lambda c: procs[c]["workspace_bytes"]))
  return names


def measure(T: int, backend: str, out: Path, masses: int = MASSES, seed: int = SEED) -> dict[str, Any]:
  """Generate ``setup`` and ``solve`` for horizon ``T`` and record their sizes."""
  from piqp_scaly import build_solver
  from scaly.codegen import write_module
  from scaly.passes.range.functions import main_proc

  q = problem(T, masses, seed)
  record: dict[str, Any] = {"T": T, "masses": masses, "backend": backend, "n": q["P"].shape[0], "p": q["A"].shape[0], "m": q["G"].shape[0]}
  bounds = {k: q[k] for k in ("h_l", "h_u", "x_l", "x_u")}
  start = time.perf_counter()
  solver = build_solver(q["P"], q["A"], q["G"], **bounds, settings=_settings(), backend=_backend(backend), name=f"osc_mass_{backend}_T{T}")
  record["build_s"] = round(time.perf_counter() - start, 1)
  for part, fun in (("setup", solver.setup), ("solve", solver.solve)):
    start = time.perf_counter()
    folder = out / f"T{T}" / backend / part
    module = write_module(fun, folder)
    sources = [f.read_bytes() for f in sorted(folder.iterdir()) if f.suffix in (".c", ".h")]
    procs = procedures(module.program)
    main = main_proc(module.program).attrs["name"]
    record[part] = {
      "generate_s": round(time.perf_counter() - start, 1),
      "source_bytes": (folder / module.source_name).stat().st_size,
      # every generated .c and .h, as Qocogen's oscmass_qocogen.py counts them
      "files_bytes": sum(map(len, sources)),
      "files_lines": sum(f.count(b"\n") for f in sources),
      "workspace_bytes": module.workspace_size,
      # the arguments and results the caller holds: setup's results are solve's data
      "input_bytes": sum(e.type.storage_size * e.type.dtype.itemsize for e in module.fun.inputs),
      "output_bytes": sum(e.type.storage_size * e.type.dtype.itemsize for e in module.fun.outputs),
      "frame_bytes": module.frame_bytes,
      "chain": [{"procedure": name, **{k: v for k, v in procs[name].items() if k != "callees"}} for name in chain(procs, main)],
    }
    print(f"T={T} {backend} {part}: workspace {module.workspace_size / 1e3:,.1f} kB in {record[part]['generate_s']} s", flush=True)
  return record


def check(T: int, backend: str, masses: int = MASSES, seed: int = SEED) -> dict[str, Any]:
  """Compile and run the generated solver, and compare it with PIQP."""
  from piqp_scaly import reference
  from scaly.solvers.generated.qp_ipm import FROM_SCALY_STATUS, INFO_FIELDS, SOLUTION_FIELDS, build_qp_solver as build_solver

  import scaly as sc

  q = problem(T, masses, seed)
  bounds = {k: q[k] for k in ("h_l", "h_u", "x_l", "x_u")}
  solver = build_solver(q["P"], q["A"], q["G"], **bounds, settings=_settings(), backend=_backend(backend), name=f"osc_mass_{backend}_T{T}")
  status, solution, info = solver.solve(solver.setup(solver.values(**q)))
  flat = lambda tree: [leaf for part in tree for leaf in flat(part)] if isinstance(tree, tuple) else [tree]  # noqa: E731
  x = np.asarray(dict(zip(SOLUTION_FIELDS, flat(solution), strict=True))["x"])
  iters = int(np.asarray(dict(zip(INFO_FIELDS, flat(info), strict=True))["iter"]))
  kkt = reference.SPARSE_MULTISTAGE if backend.startswith("multistage") else reference.SPARSE_LDLT_COND
  ref = reference.solve(**q, settings=_settings(), kkt_solver=kkt)
  return {
    "status": FROM_SCALY_STATUS[sc.ScalySolveStatus(int(status))].name,
    "iter": iters,
    "piqp_status": ref.status.name,
    "piqp_iter": int(ref.info["iter"]),
    "dx": float(np.abs(x - ref.variables["x"]).max() / max(1.0, np.abs(ref.variables["x"]).max())),
    "objective": float(0.5 * x @ (q["P"] @ x) + q["c"] @ x),
  }


def report(records: list[dict[str, Any]]) -> str:
  kb = lambda b: f"{b / 1e3:,.1f}"  # noqa: E731
  lines = [
    "| T | Masses | n | p | m | Backend | Setup workspace kB | Solve workspace kB | Solve frame kB | Generate s (setup + solve) | C source kB (setup + solve) | Check |",
    "|--:|--:|--:|--:|--:|---|--:|--:|--:|--:|--:|---|",
  ]
  for r in records:
    s, v = r["setup"], r["solve"]
    c = r.get("check")
    checked = f"{c['status']} in {c['iter']} (PIQP {c['piqp_status']} in {c['piqp_iter']}), Δx {c['dx']:.0e}" if c else ""
    lines.append(
      f"| {r['T']} | {r.get('masses', MASSES)} | {r['n']} | {r['p']} | {r['m']} | {r['backend']} | {kb(s['workspace_bytes'])} | {kb(v['workspace_bytes'])} | {kb(v['frame_bytes'])} "
      f"| {s['generate_s']} + {v['generate_s']} | {kb(s['source_bytes'])} + {kb(v['source_bytes'])} | {checked} |"
    )
  for r in records:
    for part in ("setup", "solve"):
      lines += ["", f"T = {r['T']}, {r['backend']} {part}, the chain of calls that sizes the workspace:", ""]
      lines += ["| Procedure | Own kB | With callees kB | Frame kB |", "|---|--:|--:|--:|"]
      lines += [f"| `{p['procedure']}` | {kb(p['own_bytes'])} | {kb(p['workspace_bytes'])} | {kb(p['frame_bytes'])} |" for p in r[part]["chain"]]
  return "\n".join(lines) + "\n"


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("--T", default="5,20,76", help="horizons, comma separated")
  parser.add_argument("--masses", type=int, default=MASSES, help="number of masses")
  parser.add_argument("--seed", type=int, default=SEED, help="seed of the random Q, R and x_0")
  parser.add_argument("--backend", default="sparse", choices=("sparse", "multistage_dense_blocks", "multistage_dense_blocks_sparse_data"))
  parser.add_argument("--out", type=Path, default=ROOT / "benchmarks" / "results" / f"osc_mass_workspace_{datetime.date.today():%Y_%m_%d}")
  parser.add_argument("--check", action="store_true", help="also run the solver and compare it with PIQP")
  args = parser.parse_args()
  args.out.mkdir(parents=True, exist_ok=True)
  records = []
  for T in map(int, args.T.split(",")):
    record = measure(T, args.backend, args.out, args.masses, args.seed)
    if args.check:
      record["check"] = check(T, args.backend, args.masses, args.seed)
    (args.out / f"T{T}_{args.backend}.json").write_text(json.dumps(record, indent=1) + "\n")
    records.append(record)
  text = report(records)
  (args.out / "results.md").write_text(text)
  print(text)


if __name__ == "__main__":
  main()
