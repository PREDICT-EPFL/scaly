"""Function benchmark cases and their independent numerical checks."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
import importlib
import importlib.util
import sys

import numpy as np

import scaly as sc
from scaly.linalg import cholesky as scaly_cholesky
from benchmarks.harness import ROOT
from benchmarks.harness.correctness import check_dense_reference
from benchmarks.harness.function import Case
from benchmarks.harness.sweep import DEFAULT_SIZES, build_kernel, sample_values

PIQP_PARTS = ("setup", "solve", "update")
PIQP_BACKENDS = ("sparse", "dense", "sparse_multistage")


def sweep_cell(workload: str, size: int) -> Case:
  """Use the same inputs, output layout, and dense reference as a Scaly sweep cell."""
  if workload not in DEFAULT_SIZES:
    raise ValueError(f"unknown sweep workload {workload!r}")
  info = build_kernel(workload, size, "scaly", None)
  values, expected = sample_values(workload, size, info)
  rows, cols = np.asarray(info["rows"]), np.asarray(info["cols"])
  name = f"sweep:{workload}:{size}"

  def check(index: int, outputs: tuple[np.ndarray, ...]) -> None:
    (result,) = outputs
    try:
      check_dense_reference(result, rows, cols, expected, (info["n_rows"], info["n_cols"]), label=name, layout=info["layout"])
    except RuntimeError as exc:
      raise AssertionError(str(exc)) from exc

  args = tuple(values[name] for name, _ in info["inputs"])
  return Case(name, info["callable"], (args,), check, f"Fixed sweep sample for {workload}, size {size}", flat_inputs=True)


def cholesky(n: int) -> Case:
  """Factor a seeded positive definite matrix and compare with NumPy."""
  rng = np.random.default_rng(0)
  M = rng.standard_normal((n, n))
  A = M @ M.T + np.eye(n)
  expected = np.linalg.cholesky(A)

  @sc.function(sc.arg("A", (n, n)), name="benchmark_cholesky")
  def factor(A: sc.Expr) -> tuple[sc.Expr, sc.Expr]:
    return scaly_cholesky(A)

  def check(index: int, outputs: tuple[np.ndarray, ...]) -> None:
    L, status = outputs
    np.testing.assert_equal(status, np.zeros((), np.int32))
    np.testing.assert_allclose(L, expected, rtol=1e-12, atol=1e-12)

  return Case(f"cholesky:{n}", factor, ((A,),), check, f"M @ M.T + I for a {n} × {n} normal matrix, seed 0")


def _piqp_example():
  package = ROOT / "examples" / "piqp_scaly"
  spec = importlib.util.spec_from_file_location("piqp_scaly", package / "__init__.py", submodule_search_locations=[str(package)])
  assert spec is not None and spec.loader is not None
  module = sys.modules.setdefault("piqp_scaly", importlib.util.module_from_spec(spec))
  if not hasattr(module, "build_solver"):
    spec.loader.exec_module(module)
  return module


def piqp(part: str, backend: str, horizon: int = 20) -> Case:
  """Measure one generated PIQP setup, solve, or update on a fixed MPC problem."""
  if part not in PIQP_PARTS or backend not in PIQP_BACKENDS:
    raise ValueError(f"unknown PIQP case {part}:{backend}")
  example = _piqp_example()
  build = importlib.import_module("piqp_scaly.build")
  reference = importlib.import_module("piqp_scaly.reference")
  mpc_qp = importlib.import_module("piqp_scaly.benchmark_problems").mpc_qp
  problem = mpc_qp(horizon, 4, 2, seed=0)._asdict()
  settings = example.Settings()
  if backend == "dense":
    solve_ref, selected = reference.solve_dense, example.DENSE
  elif backend == "sparse_multistage":
    solve_ref = partial(reference.solve, kkt_solver=reference.SPARSE_MULTISTAGE)
    selected = importlib.import_module("piqp_scaly.multistage").SPARSE_MULTISTAGE
  else:
    solve_ref, selected = reference.solve, example.SPARSE

  structure = {name: value for name, value in problem.items() if name not in ("c", "b")}
  solver = example.build_solver(**structure, settings=settings, backend=selected)
  solve = solver.solve.instantiate()
  state_bytes = sum(t.storage_size * t.dtype.numpy().itemsize for t in solve.input_tree.types)
  raw = solver.values(**problem)
  description = f"mpc_qp({horizon}, 4, 2, seed=0) with default PIQP settings"
  if part == "setup":
    args = (raw,)
  else:
    state = solver.setup(raw)
    args = (state,)
    description += ", initial state from generated setup"
    if part == "update":
      changed = problem | {"c": problem["c"] + 0.01, "b": problem["b"] + 0.01}
      for name, shift in (("h_l", -0.01), ("h_u", 0.01), ("x_l", -0.01), ("x_u", 0.01)):
        bound = problem[name]
        changed[name] = np.where(np.isfinite(bound), bound + shift, bound)
      args = (state, solver.values(solver.update_inputs, **changed))
      problem = changed
      description += ", c and b increased and finite bounds widened by 0.01"

  expected = solve_ref(**problem, settings=settings)
  num_vars = len(build.SOLUTION_FIELDS)
  iteration = 1 + num_vars + build.INFO_FIELDS.index("iter")

  def check(index: int, outputs: tuple[np.ndarray, ...]) -> None:
    if part != "solve":
      if part == "update":
        error, *leaves = outputs
        np.testing.assert_equal(error, np.int32(sc.ScalySolveStatus.OK))
        outputs = tuple(leaves)
      solved = solver.solve(*solve.input_tree.unflatten(outputs))
      outputs = solve.output_tree.flatten_numerical(solved, "PIQP solution")
    status = build.FROM_SCALY_STATUS.get(int(outputs[0].item()))
    assert status == expected.status, f"status {status}, expected {expected.status}"
    assert outputs[iteration] == expected.info["iter"], f"iterations {outputs[iteration]}, expected {expected.info['iter']}"
    result = dict(zip(build.SOLUTION_FIELDS, outputs[1 : 1 + num_vars], strict=True))
    for name, want in expected.variables.items():
      got = result[name]
      finite = np.isfinite(want)
      scale = max(1.0, np.abs(want[finite]).max(initial=0.0))
      np.testing.assert_array_equal(got[~finite], want[~finite], err_msg=name)
      np.testing.assert_allclose(got[finite], want[finite], rtol=0.0, atol=1e-6 * scale, err_msg=name)

  return Case(f"piqp:{part}:{backend}:{horizon}", getattr(solver, part), (args,), check, description, state_bytes)


def _size(value: str) -> int:
  size = int(value)
  if size <= 0:
    raise ValueError("case size must be positive")
  return size


def parse_spec(spec: str) -> Callable[[], Case]:
  """Validate a case spec and return its builder so the case can be built in the worker."""
  match spec.split(":"):
    case ["sweep", workload, size] if workload in DEFAULT_SIZES:
      return partial(sweep_cell, workload, _size(size))
    case ["cholesky", n]:
      return partial(cholesky, _size(n))
    case ["piqp", part, backend, horizon] if part in PIQP_PARTS and backend in PIQP_BACKENDS:
      return partial(piqp, part, backend, _size(horizon))
    case _:
      raise ValueError(f"invalid case {spec!r}; use sweep:WORKLOAD:SIZE, cholesky:N, or piqp:PART:BACKEND:HORIZON")
