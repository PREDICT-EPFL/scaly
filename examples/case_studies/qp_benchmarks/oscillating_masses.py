"""The oscillating masses of the QOCO paper on the Raspberry Pi Zero 2 W: piqp_scaly, PIQP C++ and QOCOGEN.

    uv run examples/case_studies/qp_benchmarks/oscillating_masses.py [LABEL] [--T 8,20] [--solvers piqp_scaly,qocogen]
    uv run examples/case_studies/qp_benchmarks/oscillating_masses.py --compare OLD NEW

``LABEL`` names the version of piqp_scaly under test, ``main_<date>`` when it is left out, and each
one is measured once. The record goes to ``records/oscillating_masses/LABEL.json`` and its tables to
``LABEL.md``. ``README.md`` explains the measurement. ``harness.py`` compiles, runs and records.
"""

from __future__ import annotations

import argparse
import datetime
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Annotated, Any

import numpy as np
from scipy import linalg, sparse

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]

import harness  # noqa: E402

# ---------------------------------------------------------------------------------------------
# 1. The problem, with the parameters of the table "Iterations and solver runtimes for
#    oscillating masses problems" (table 6 of arXiv 2503.12658v3, table 8 of v4)
#
#    minimize    sum_{k<T} (x_k' Q x_k + u_k' R u_k) + x_T' Q x_T
#    subject to  x_0 = x_init,  x_{k+1} = A x_k + B u_k,  |x_k| <= 2 and |u_k| <= 5 for k < T
# ---------------------------------------------------------------------------------------------

MASSES = 4
NX, NU = 2 * MASSES, MASSES
DT = 0.25
X_MAX, U_MAX = 2.0, 5.0
HORIZONS = (8, 20, 32, 44, 56)  # the horizons for which the paper has a QOCOGEN solver
INSTANCES = 20  # per horizon in the paper. The benchmark solves the first
SEED = 123
EPS = 1e-7  # absolute and relative tolerance of every solver, as in the paper
QOCOGEN = "qocogen==0.1.9"

# the paper's results for the first instance of each horizon: size (stored entries of P's upper
# triangle, A and G), iterations and objective of QOCOGEN, from qoco-benchmarks' qoco_custom.csv
PAPER = {
  8: (1344, 5, 447.2992917191573),
  20: (3312, 5, 564.1290229623355),
  32: (5280, 5, 299.68273993905024),
  44: (7248, 5, 80.85387678295452),
  56: (9216, 5, 395.4185046637134),
}
# An x_0 from which some bounds are active at the optimum. None is in the instances solved here, whose
# solution would not show that a solver lost its bounds, so every solver also solves this one.
X_ACTIVE = np.array([1.8, -1.8, 1.8, -1.8, 0.0, 0.0, 0.0, 0.0])


def problem(T: int) -> dict[str, np.ndarray]:
  """The first instance with horizon ``T``, drawn where qoco-benchmarks' ``run_oscillating_masses`` draws it."""
  rng = np.random.RandomState(SEED)
  for _ in range(HORIZONS.index(T) * INSTANCES):
    rng.uniform(0, 10, NX), rng.uniform(0, 10, NU), rng.randn(NX)
  Q, R = np.diag(rng.uniform(0, 10, NX)), np.diag(rng.uniform(0, 10, NU))
  springs = -2 * np.eye(MASSES) + np.eye(MASSES, k=1) + np.eye(MASSES, k=-1)
  Ac = np.block([[np.zeros((MASSES, MASSES)), np.eye(MASSES)], [springs, np.zeros((MASSES, MASSES))]])
  Bc = np.vstack([np.zeros((MASSES, MASSES)), np.eye(MASSES)])
  A = np.asarray(linalg.expm(np.asarray(Ac * DT, dtype=np.float64)))
  B = np.linalg.inv(Ac) @ (A - np.eye(NX)) @ Bc
  x_init = np.clip(rng.randn(NX), -0.9 * X_MAX, 0.9 * X_MAX)
  return {"Q": Q, "R": R, "A": A, "B": B, "x_init": x_init}


# ---------------------------------------------------------------------------------------------
# 2. The formulation of each solver. Both have the variables and equalities of the problem CVXPY
#    gives the paper's solvers. CVXPY puts the cost on a copy of every x_k and u_k, so there are
#    twice as many variables as states and inputs.
# ---------------------------------------------------------------------------------------------


def qocogen_form(T: int, x_init: np.ndarray | None = None) -> dict[str, Any]:
  """``minimize 1/2 z'Pz + c'z  subject to  Az = b, Gz <= h``, with CVXPY's order of variables and rows.

  The variables are the copies of ``x_0, u_0, x_1, ..., x_T``, then ``x_0, ..., x_T``, then ``u_0, ..., u_{T-1}``.
  ``x_init`` replaces the problem's own.
  """
  d = problem(T)
  half = T * (NX + NU) + NX
  copies = np.concatenate([half + np.r_[_x(k), _u(k, T)] for k in range(T)] + [half + _x(T)])  # the variable each copy repeats
  weights = 2 * np.concatenate([*([np.diag(d["Q"]), np.diag(d["R"])] * T), np.diag(d["Q"])])
  P = sparse.csc_array((weights, (np.arange(half), np.arange(half))), shape=(2 * half, 2 * half))

  A = sparse.lil_array((half + NX * (T + 1), 2 * half))
  A[np.arange(half), np.arange(half)] = -1.0
  A[np.arange(half), copies] = 1.0
  A[half : half + NX, half + _x(0)] = np.eye(NX)
  for k in range(T):
    row = half + NX * (k + 1)
    A[row : row + NX, half + _x(k)] = -d["A"]
    A[row : row + NX, half + _u(k, T)] = -d["B"]
    A[row : row + NX, half + _x(k + 1)] = np.eye(NX)
  b = np.concatenate([np.zeros(half), d["x_init"] if x_init is None else x_init, np.zeros(NX * T)])

  rows, h = [], []
  for k in range(T):
    for index, limit in ((_x(k), X_MAX), (_u(k, T), U_MAX)):
      bounded = sparse.csr_array((np.ones(len(index)), (np.arange(len(index)), half + index)), shape=(len(index), 2 * half))
      rows += [-bounded, bounded]
      h.append(np.full(2 * len(index), limit))
  G = sparse.vstack(rows, format="csc")
  return {"P": P, "c": np.zeros(2 * half), "A": sparse.csc_array(A), "b": b, "G": G, "h": np.concatenate(h)}


def _x(k: int) -> np.ndarray:
  return np.arange(NX * k, NX * (k + 1))


def _u(k: int, T: int) -> np.ndarray:
  return NX * (T + 1) + np.arange(NU * k, NU * (k + 1))


def piqp_form(T: int, x_init: np.ndarray | None = None) -> tuple[dict[str, Any], np.ndarray]:
  """The same problem for PIQP: ``h_l <= Gz <= h_u``, and the variables ordered by stage, which its multistage KKT solver needs.

  Stage ``k`` is ``x_k, u_k`` and then their copies. Returns the problem and ``order``: variable ``i`` here is variable
  ``order[i]`` of ``qocogen_form``.
  """
  q = qocogen_form(T, x_init)
  half = T * (NX + NU) + NX
  stage = lambda k: half + np.r_[_x(k), _u(k, T)] if k < T else half + _x(T)  # noqa: E731
  copies_of = lambda k: np.arange(k * (NX + NU), min((k + 1) * (NX + NU), half))  # noqa: E731
  order = np.concatenate([np.r_[stage(k), copies_of(k)] for k in range(T + 1)])
  # the equalities by stage too: x_0's value, then each stage's copies and the dynamics to the next one
  dynamics = lambda k: half + NX * (k + 1) + np.arange(NX) if k < T else np.arange(0)  # noqa: E731
  rows = np.concatenate([half + np.arange(NX), *(np.r_[copies_of(k), dynamics(k)] for k in range(T + 1))])
  # each pair of one-sided rows -z <= h, z <= h is one two-sided row
  G, sign = q["G"].tocsr()[:, order], q["G"].sum(axis=1)
  upper, lower = np.flatnonzero(sign > 0), np.flatnonzero(sign < 0)
  assert abs(G[upper] + G[lower]).sum() == 0
  form = {
    "P": q["P"].tocsr()[order][:, order],
    "c": q["c"][order],
    "A": q["A"].tocsr()[rows][:, order],
    "b": q["b"][rows],
    "G": G[upper],
    "h_l": -q["h"][lower],
    "h_u": q["h"][upper],
  }
  return form, order


# ---------------------------------------------------------------------------------------------
# 3. The solvers. Each function writes its C into ``folder/generated`` and returns what to compile
# ---------------------------------------------------------------------------------------------


def piqp_modes() -> dict[str, str]:
  """The multistage backends of this checkout's piqp_scaly, by the name they have in the tables."""
  from piqp_scaly import multistage

  if hasattr(multistage, "SPARSE_MULTISTAGE"):  # the name of the first one before the second was added
    return {"piqp_scaly": "SPARSE_MULTISTAGE"}
  return {"piqp_scaly": "MULTISTAGE_DENSE_BLOCKS", "piqp_scaly_sparse_data": "MULTISTAGE_DENSE_BLOCKS_SPARSE_DATA"}


def generate_piqp_scaly(T: int, folder: Path, solver: str) -> dict[str, Any]:
  """PIQP written in Scaly, with a multistage backend: ``setup`` and ``solve`` as two C modules."""
  from piqp_scaly import Settings, build_solver, multistage
  from piqp_scaly.build import INFO_FIELDS, SOLUTION_FIELDS
  from scaly.codegen import write_module

  q, _ = piqp_form(T)
  settings = Settings(eps_abs=EPS, eps_rel=EPS, eps_duality_gap_abs=EPS, eps_duality_gap_rel=EPS)
  backend = piqp_modes()[solver]
  start = time.process_time()
  built = build_solver(q["P"], q["A"], q["G"], q["h_l"], q["h_u"], settings=settings, backend=getattr(multistage, backend), name="osc")
  setup, solve = (write_module(f, folder / part) for f, part in ((built.setup, "setup"), (built.solve, "solve")))
  seconds = time.process_time() - start

  # the board calls setup on the problem's values and solve on the state setup returns
  flat = lambda tree: [leaf for part in tree for leaf in flat(part)] if isinstance(tree, tuple) else [tree]  # noqa: E731
  values = [np.asarray(v) for v in flat(built.values(**{k: q[k] for k in built.inputs}))]
  b_input = built.inputs.index("b")
  assert np.array_equal(values[b_input], q["b"])
  types = lambda exprs: [({"float64": "double", "int32": "int32_t", "int64": "int64_t"}[e.type.dtype.name], e.type) for e in exprs]  # noqa: E731
  state, outputs = types(setup.fun.outputs), types(solve.fun.outputs)
  buffers = lambda name, ts: [f"static {c} {name}{i}[{max(t.storage_size, 1)}] __attribute__((aligned(64)));" for i, (c, t) in enumerate(ts)]  # noqa: E731
  pointers = lambda name, n: "{" + ", ".join(f"(void*){name}{i}" for i in range(n)) + "}"  # noqa: E731
  names = ["status", *SOLUTION_FIELDS, *INFO_FIELDS]
  assert len(names) == len(outputs)
  iterations, x = names.index("iter"), names.index("x")
  (folder / "adapter.c").write_text(
    "\n".join(
      [
        '#include <math.h>\n#include "bench.h"\n#include "osc_setup.h"\n#include "osc_solve.h"',
        *(harness.c_array(f"in{i}", v, c) for i, (v, (c, _)) in enumerate(zip(values, types(setup.fun.inputs), strict=True))),
        *buffers("state", state),
        *buffers("out", outputs),
        "static union { osc_setup_workspace_t setup; osc_solve_workspace_t solve; } workspace;",
        f"static const void* setup_in[] = {pointers('in', len(values))};",
        f"static void* const setup_out[] = {pointers('state', len(state))};",
        f"static const void* const solve_in[] = {pointers('state', len(state))};",
        f"static void* const solve_out[] = {pointers('out', len(outputs))};",
        f"int solver_p = {len(q['b'])};",
        f"void solver_set_b(const double* b) {{ setup_in[{b_input}] = b; }}",
        "int solver_run(uint64_t* setup_ticks, uint64_t* solve_ticks) {",
        "  uint64_t t0 = tick();",
        "  int error = osc_setup_abi(setup_in, setup_out, &workspace.setup);",
        "  uint64_t t1 = tick();",
        "  error |= osc_solve_abi(solve_in, solve_out, &workspace.solve);",
        "  *solve_ticks = tick() - t1;",
        "  *setup_ticks = t1 - t0;",
        "  return error;",
        "}",
        "int solver_solved(void) { return out0[0] == 0; }",
        f"int solver_iters(void) {{ return out{iterations}[0]; }}",
        f"int solver_n(void) {{ return {q['P'].shape[0]}; }}",
        f"const double* solver_x(void) {{ return out{x}; }}",
      ]
    )
    + "\n"
  )
  held = sum(t.storage_size * t.dtype.itemsize for _, t in (*types(setup.fun.inputs), *state, *outputs))
  return {
    "backend": backend,
    "generate_s": round(seconds, 2),
    "source_bytes": harness.source_bytes(folder / "setup") + harness.source_bytes(folder / "solve"),
    "workspace_bytes": max(setup.workspace_size, solve.workspace_size),
    "data_bytes": max(setup.workspace_size, solve.workspace_size) + held,
  }


def build_piqp_scaly(folder: Path, T: int, solver: str, meta: dict[str, Any]) -> harness.Build:
  generated = folder / "generated"
  setup, solve = generated / "setup" / "osc_setup.c", generated / "solve" / "osc_solve.c"
  return harness.Build(
    solver=solver,
    case=f"T{T}",
    folder=folder,
    sources=(setup, solve),
    adapter=generated / "adapter.c",
    includes=(setup.parent, solve.parent),
    meta=meta,
    defines=("NDEBUG",),
    active_b=piqp_form(T, X_ACTIVE)[0]["b"],
    timed_sources=((solve, harness.time_piqp_scaly(solve.read_text())),),
  )


def generate_piqp_cpp(T: int, folder: Path, solver: str) -> dict[str, Any]:
  """PIQP C++ behind the wrapper Scaly generates for ``sc.solver(..., "piqp")``, with PIQP's multistage KKT solver."""
  import scaly as sc
  from scaly.codegen import write_module

  q, _ = piqp_form(T)
  n, p, m = q["P"].shape[0], q["A"].shape[0], q["G"].shape[0]

  @sc.problem
  def osc(z: Annotated[sc.VectorXd, n], b: Annotated[sc.VectorXd, p]) -> sc.ProblemSpec[sc.VectorXd]:
    P, A, G = (sc.const(q[name]) for name in ("P", "A", "G"))
    return sc.ProblemSpec(
      minimize=0.5 * sc.dot(z, P @ z) + sc.dot(sc.const(q["c"]), z),
      eq=(A @ z - b,),
      ineq=(sc.bounded(G @ z, sc.const(q["h_l"]), sc.const(q["h_u"])),),
    )

  options = {
    "verbose": False,
    "kkt_solver": 5,  # PIQP_SPARSE_MULTISTAGE
    "eps_abs": EPS,
    "eps_rel": EPS,
    "eps_duality_gap_abs": EPS,
    "eps_duality_gap_rel": EPS,
  }
  module = write_module(sc.solver(osc, "piqp", name="osc_piqp", options={"sparse": True, **options}), folder)
  # written C starts from PIQP's defaults, and its caller passes the options
  entry = lambda v: f"1, 0, {v!r}, 0" if isinstance(v, float) else f"0, {int(v)}, 0.0, 0"  # noqa: E731
  entries = " ".join(f'{{"{name}", {entry(value)}}},' for name, value in options.items())
  (folder / "data.h").write_text(
    '#include "osc_piqp.h"\n#include <math.h>\n'
    f"#define N {n}\n#define P_EQ {p}\n#define M_INEQ {m}\n#define WORKSPACE_DOUBLES {module.workspace_size // 8 + 1}\n"
    f"#define WRAPPER_ABI osc_piqp_abi_with_options\n#define OPTIONS {entries}\n#define EPS {EPS!r}\n" + harness.c_array("param_b", q["b"]) + "\n"
  )
  return {}


def build_piqp_cpp(folder: Path, T: int, solver: str, meta: dict[str, Any]) -> harness.Build:
  include, libraries = harness.piqp_library()
  generated = folder / "generated"
  headers = folder / "include" / "piqp"  # the wrapper includes "piqp/piqp.h"
  shutil.rmtree(headers, ignore_errors=True)
  shutil.copytree(include, headers)
  return harness.Build(
    solver=solver,
    case=f"T{T}",
    folder=folder,
    sources=(generated / "osc_piqp.c", next((generated / "libraries").rglob("osc_piqp_extern.c"))),
    adapter=harness.BOARD_C / "adapter_piqp_cpp.c",
    includes=(generated, headers.parent, headers),
    meta=meta,
    defines=("NDEBUG",),
    active_b=piqp_form(T, X_ACTIVE)[0]["b"],
    wrap=("piqp_setup_sparse", "piqp_solve"),
    libraries=libraries,
    counts_calls=False,
  )


def generate_qocogen(T: int, folder: Path, solver: str) -> dict[str, Any]:
  """A QOCOGEN solver for the paper's form of the problem."""
  import qocogen  # ty: ignore[import-not-found]

  q = qocogen_form(T)
  n, m, p = q["P"].shape[0], q["G"].shape[0], q["A"].shape[0]
  P, A, G = (sparse.csc_matrix(M) for M in (sparse.triu(q["P"]), q["A"], q["G"]))
  start = time.process_time()
  qocogen.generate_solver(n, m, p, P, q["c"], A, q["b"], G, q["h"], m, 0, np.zeros(0, dtype=int), str(folder.parent), folder.name)
  return {"generate_s": round(time.process_time() - start, 2), "source_bytes": harness.source_bytes(folder, skip=("runtest.c",))}


def build_qocogen(folder: Path, T: int, solver: str, meta: dict[str, Any]) -> harness.Build:
  generated = folder / "generated"
  sources = tuple(generated / f"{name}.c" for name in ("qoco_custom", "kkt", "cone", "utils", "ldl"))
  # everything a QOCOGEN solver reads and writes is in one struct
  probe = folder / "workspace.c"
  probe.write_text('#include "qoco_custom.h"\nchar workspace_size[sizeof(Workspace)];\n')
  harness.sh([harness.CROSS + "gcc", f"-I{generated}", "-w", "-c", probe, "-o", probe.with_suffix(".o")])
  symbols = harness.sh([harness.CROSS + "nm", "-S", probe.with_suffix(".o")]).splitlines()
  size = next(int(line.split()[1], 16) for line in symbols if line.endswith(" workspace_size"))
  return harness.Build(
    solver=solver,
    case=f"T{T}",
    folder=folder,
    sources=sources,
    adapter=harness.BOARD_C / "adapter_qocogen.c",
    includes=(generated,),
    meta={**meta, "workspace_bytes": size, "data_bytes": size},
    active_b=qocogen_form(T, X_ACTIVE)["b"],
    timed_wrap=("ldl", "compute_WtW", "kkt_solve"),
    defines=(f"EPS={EPS}",),
  )


def solvers() -> dict[str, tuple[Any, Any]]:
  piqp_scaly = {name: (generate_piqp_scaly, build_piqp_scaly) for name in piqp_modes()}
  return {**piqp_scaly, "piqp_cpp": (generate_piqp_cpp, build_piqp_cpp), "qocogen": (generate_qocogen, build_qocogen)}


# ---------------------------------------------------------------------------------------------
# 4. Run
# ---------------------------------------------------------------------------------------------


def prepare(T: int, solver: str, label: str) -> harness.Build:
  """The solver, generated in a process of its own, or kept from an earlier run that had the same inputs.

  piqp_scaly's folder has the label, which stands for one version. The others change rarely and have a hash of their inputs.
  """
  inputs = generator_inputs(T, solver)
  top = harness.WORK / "oscillating_masses" / solver
  folder = top / label / f"T{T}" if solver in piqp_modes() else top / f"T{T}-{inputs}"
  path = folder / "meta.json"
  if not path.exists():
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    with_qocogen = ["--with", QOCOGEN] if solver == "qocogen" else []
    command = ["uv", "run", *with_qocogen, __file__, "--generate", solver, str(T), str(folder)]
    with (folder / "generate.log").open("w") as log:  # one thread each, as several generate at once
      subprocess.run(command, check=True, stdout=log, stderr=log, env={**os.environ, "OPENBLAS_NUM_THREADS": "1"})
  meta = json.loads(path.read_text())
  if meta["inputs"] != inputs:
    raise SystemExit(f"{folder} was generated from other code or another problem: use a new label")
  if meta["generated"] != harness.digest(folder / "generated"):
    raise SystemExit(f"the generated files in {folder} changed after they were written")
  return solvers()[solver][1](folder, T, solver, meta)


def generator_inputs(T: int, solver: str) -> str:
  """A hash of what the generated C depends on: the problem, the settings and the generator."""
  form = qocogen_form(T) if solver == "qocogen" else piqp_form(T)[0]
  # a matrix with its stored entries, as the generated C depends on which entries are stored
  arrays = []
  for v in form.values():
    arrays += [v] if isinstance(v, np.ndarray) else [v.format, v.shape, v.indptr.astype(np.int64), v.indices.astype(np.int64), v.data]
  if solver == "qocogen":
    code = [QOCOGEN]
  else:
    scaly = [harness.ROOT / "src", harness.PLUGIN if solver == "piqp_cpp" else harness.PIQP_SCALY]
    code = [piqp_modes().get(solver), inspect.getsource(harness.c_array), *scaly]
  return harness.digest(solver, *arrays, EPS, inspect.getsource(solvers()[solver][0]), *code)


def generate(solver: str, T: int, folder: Path) -> None:
  inputs = generator_inputs(T, solver)
  meta = solvers()[solver][0](T, folder / "generated", solver)
  meta |= {"inputs": inputs, "generated": harness.digest(folder / "generated")}
  (folder / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")


def reference(T: int, x_init: np.ndarray | None = None) -> np.ndarray:
  """The solution by PIQP C++ on this computer, in ``qocogen_form``'s order."""
  from piqp_scaly import Settings
  from piqp_scaly.reference import solve

  form, order = piqp_form(T, x_init)
  return solve(**form, settings=Settings(eps_abs=1e-9, eps_rel=1e-9)).variables["x"][np.argsort(order)]


def errors(T: int, x: np.ndarray, expected: np.ndarray, x_init: np.ndarray | None = None) -> list[str]:
  """What is wrong with a solution in ``qocogen_form``'s order: against the paper's objective, or ``expected``'s from another ``x_init``."""
  q = qocogen_form(T, x_init)
  if x.shape != expected.shape or not np.isfinite(x).all():
    return ["the solution has the wrong size or is not finite"]
  objective = lambda z: 0.5 * z @ (q["P"] @ z) + q["c"] @ z  # noqa: E731
  found = {
    "objective": abs(objective(x) / (PAPER[T][2] if x_init is None else objective(expected)) - 1),
    "equalities": np.abs(q["A"] @ x - q["b"]).max(),
    "bounds": (q["G"] @ x - q["h"]).max(),
    "distance to the solution": np.abs(x - expected).max(),
  }
  # with bounds active the cost is flat along some directions: at eps 1e-7 PIQP itself stops 3e-4 away, and a solution without bounds is over 1 away
  limits = {"objective": 1e-5, "equalities": 1e-5, "bounds": 1e-5, "distance to the solution": 1e-4 if x_init is None else 1e-2}
  where = "the paper's instance" if x_init is None else "from X_ACTIVE"
  return [f"{where}: {name} off by {value:.1e}" for name, value in found.items() if not value <= limits[name]]


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("label", nargs="?", default=f"main_{datetime.date.today()}", help="the version of piqp_scaly under test (default: %(default)s)")
  parser.add_argument("--T", default=",".join(map(str, HORIZONS)), help="horizons, comma separated")
  parser.add_argument("--solvers", default=None, help="solvers, comma separated")
  parser.add_argument("--jobs", type=int, default=4, help="solvers to generate, and files to compile, at the same time")
  parser.add_argument("--compare", nargs=2, metavar=("OLD", "NEW"), help="print how the times moved between two records")
  parser.add_argument("--generate", nargs=3, metavar=("SOLVER", "T", "FOLDER"), help=argparse.SUPPRESS)
  args = parser.parse_args()
  if args.generate:
    solver, T, folder = args.generate
    return generate(solver, int(T), Path(folder))
  if args.compare:
    old, new = (json.loads(harness.record_path("oscillating_masses", name).read_text()) for name in args.compare)
    return print(harness.compare(old, new))
  if not re.fullmatch(r"\w[\w.-]*", args.label):
    parser.error("name the version under test with letters, digits, '_', '.' and '-'")
  names = args.solvers.split(",") if args.solvers else list(solvers())
  horizons = [int(T) for T in args.T.split(",")]
  if len({*names}) < len(names) or not {*names} <= {*solvers()} or len({*horizons}) < len(horizons) or not {*horizons} <= {*HORIZONS}:
    parser.error(f"the solvers are {', '.join(solvers())} and the horizons {', '.join(map(str, HORIZONS))}, each at most once")
  with harness.lock():
    path = harness.record_path("oscillating_masses", args.label)
    if path.exists():
      if not path.with_suffix(".md").exists():  # a run was interrupted after it wrote the record
        path.with_suffix(".md").write_text(harness.tables(json.loads(path.read_text())))
      parser.error(f"{args.label} is already measured: use a new label, or delete its record to measure it again")
    ok = run(args.label, horizons, names, args.jobs)
  sys.exit(0 if ok else 1)


def run(label: str, horizons: list[int], names: list[str], jobs: int) -> bool:
  """Generate, compile, measure, check and record. Whether every solution is right."""
  for T in horizons:  # the problem is the paper's
    q = qocogen_form(T)
    assert sparse.triu(q["P"]).nnz + q["A"].nnz + q["G"].nnz == PAPER[T][0]
  library = harness.piqp_library()[0].parents[3].name if "piqp_cpp" in names else None
  settings = {"size_name": "T", "eps": EPS, "masses": MASSES, "seed": SEED, "instance": 0, "qocogen": QOCOGEN, "piqp_cpp": library}
  record = harness.new_record("oscillating_masses", label, settings)
  cases = [(T, solver) for T in horizons for solver in names]
  with ThreadPoolExecutor(jobs) as pool:
    builds = dict(zip(cases, pool.map(lambda case: prepare(*case, label), cases), strict=True))
  print("generated", flush=True)
  compiled = harness.compile_all(list(builds.values()), jobs)
  print("compiled", flush=True)
  results, record["board_state"] = harness.run_on_board(list(builds.values()))
  for T in horizons:
    expected, expected_active = reference(T), reference(T, X_ACTIVE)
    back = np.argsort(piqp_form(T)[1])
    for solver in names:
      build = builds[T, solver]
      result = results[build]
      in_order = lambda x: x if solver == "qocogen" or len(x) != len(back) else x[back]  # noqa: B023, E731
      wrong = [e for x in result.x for e in errors(T, in_order(x), expected)]
      wrong += [e for x in result.active_x for e in errors(T, in_order(x), expected_active, X_ACTIVE)]
      wrong = [*dict.fromkeys(wrong), *result.timing_errors, *([] if result.times["solved"] else ["a run did not end as solved"])]
      record["cases"].append(
        {"size": T, "solver": solver, "n": len(expected), **build.meta, **compiled[build], **result.times, "solved": not wrong, "errors": wrong}
      )
      if wrong:
        print(f"FAILED T={T} {solver}: {wrong}", flush=True)
  iterations = {(c["size"], c["solver"]): c["iterations"] for c in record["cases"]}
  for (T, solver), count in iterations.items():  # both are the same algorithm with the same settings
    if solver in piqp_modes() and iterations.get((T, "piqp_cpp"), count) != count:
      print(f"WARNING T={T}: {solver} takes {count} iterations and piqp_cpp {iterations[T, 'piqp_cpp']}", flush=True)
  path = harness.save(record)
  print(f"{path}\n\n{harness.tables(record)}")
  return all(c["solved"] for c in record["cases"])


if __name__ == "__main__":
  main()
