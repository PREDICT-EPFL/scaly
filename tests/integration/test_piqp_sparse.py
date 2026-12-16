"""The sparse backend of ``examples/piqp_scaly`` takes PIQP 0.7.0's decisions: its status, iterations, scaling and solution."""

import importlib.util
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any, NamedTuple, TypedDict

import numpy as np
from numpy.typing import NDArray
import pytest
import scaly as sc
from scipy import sparse

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


def _load_example():
  spec = importlib.util.spec_from_file_location(
    "piqp_scaly", EXAMPLES / "piqp_scaly" / "__init__.py", submodule_search_locations=[str(EXAMPLES / "piqp_scaly")]
  )
  assert spec is not None and spec.loader is not None
  module = sys.modules.setdefault("piqp_scaly", importlib.util.module_from_spec(spec))
  if not hasattr(module, "build_solver"):
    spec.loader.exec_module(module)
  return module


piqp_scaly = _load_example()
_mm_spec = importlib.util.spec_from_file_location("maros_meszaros", EXAMPLES / "case_studies" / "maros_meszaros" / "maros_meszaros.py")
assert _mm_spec is not None and _mm_spec.loader is not None
maros_meszaros = importlib.util.module_from_spec(_mm_spec)
_mm_spec.loader.exec_module(maros_meszaros)
build = importlib.import_module("piqp_scaly.build")
reference = importlib.import_module("piqp_scaly.reference")
utils = importlib.import_module("piqp_scaly.utils")

Settings, Status, SPARSE = piqp_scaly.Settings, piqp_scaly.Status, piqp_scaly.SPARSE
MATRICES = ("P", "A", "G")
BOUNDS = ("h_l", "h_u", "x_l", "x_u")


class _QP(TypedDict):
  P: sparse.csc_array[np.float64]
  c: NDArray[np.float64]
  A: sparse.csc_array[np.float64]
  b: NDArray[np.float64]
  G: sparse.csc_array[np.float64]
  h_l: NDArray[np.float64]
  h_u: NDArray[np.float64]
  x_l: NDArray[np.float64]
  x_u: NDArray[np.float64]


def _qp(seed: int, n: int = 14, p: int = 2, m: int = 9) -> _QP:
  """A feasible QP with every kind of constraint: equalities, one- and two-sided inequalities, a row with both bounds infinite, and finite and infinite box bounds."""
  rng = np.random.default_rng(seed)
  M = sparse.random_array((n, n), density=0.25, rng=rng)
  A = sparse.random_array((p, n), density=0.5, rng=rng)
  G = sparse.random_array((m, n), density=0.35, rng=rng)
  x0 = rng.standard_normal(n)
  gx0, b = G @ x0, A @ x0
  assert isinstance(gx0, np.ndarray) and isinstance(b, np.ndarray)
  h_l, h_u = gx0 - rng.uniform(0.1, 1.0, m), gx0 + rng.uniform(0.1, 1.0, m)
  h_l[[1, 4]], h_u[[2, 4]] = -np.inf, np.inf
  x_l, x_u = x0 - rng.uniform(0.1, 2.0, n), x0 + rng.uniform(0.1, 2.0, n)
  x_l[::3], x_u[1::4] = -np.inf, np.inf
  P = (M @ M.T + 1e-2 * sparse.eye_array(n)).tocsc()
  return {"P": P, "c": rng.standard_normal(n), "A": A.tocsc(), "b": b, "G": G.tocsc(), "h_l": h_l, "h_u": h_u, "x_l": x_l, "x_u": x_u}


def _lp():
  rng = np.random.default_rng(3)
  n, m = 10, 16
  G = sparse.random_array((m, n), density=0.4, rng=rng, dtype=np.float64).tocsc()
  x0 = rng.standard_normal(n)
  gx0 = G @ x0
  assert isinstance(gx0, np.ndarray)
  return {"P": sparse.csc_array((n, n)), "c": rng.standard_normal(n), "G": G, "h_l": gx0 - 1, "h_u": gx0 + 1, "x_l": x0 - 3, "x_u": x0 + 3}


def _equalities_only():
  rng = np.random.default_rng(4)
  n, p = 8, 3
  M = sparse.random_array((n, n), density=0.3, rng=rng)
  return {
    "P": (M @ M.T + sparse.eye_array(n)).tocsc(),
    "c": rng.standard_normal(n),
    "A": sparse.random_array((p, n), density=0.6, rng=rng).tocsc(),
    "b": rng.standard_normal(p),
  }


def _bounds_only():
  rng = np.random.default_rng(5)
  n = 8
  M = sparse.random_array((n, n), density=0.3, rng=rng)
  return {"P": (M @ M.T + sparse.eye_array(n)).tocsc(), "c": 3 * rng.standard_normal(n), "x_l": -np.ones(n), "x_u": np.ones(n)}


def _primal_infeasible():
  G = sparse.csc_array(np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 1.0]]))
  return {
    "P": sparse.csc_array((3, 3)),
    "c": np.ones(3),
    "G": G,
    "h_l": np.array([1.0, -np.inf, -1.0]),
    "h_u": np.array([np.inf, -1.0, 1.0]),
    "x_l": -5 * np.ones(3),
  }


def _dual_infeasible():
  G = sparse.csc_array(np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))
  return {"P": sparse.csc_array((3, 3)), "c": np.array([-1.0, 0.0, 0.0]), "G": G, "h_l": np.array([0.0, -1.0]), "h_u": np.array([np.inf, 1.0])}


class Run(NamedTuple):
  """One generated solve: PIQP's status, the solution and statistics by name, and the solver and state it came from."""

  status: Any
  result: dict[str, np.ndarray]
  info: dict[str, np.ndarray]
  solver: Any
  state: Any


def build_solver(
  problem: Mapping[str, Any], settings: Any, backend: Any = SPARSE, name: str | None = None, update_parts: tuple[str, ...] | None = None
) -> Any:
  """``build_solver`` for the structure of ``problem``: its matrices, and the bounds it gives. ``update`` takes ``update_parts``, every input by default."""
  parts = {} if update_parts is None else {"update_parts": update_parts}
  return piqp_scaly.build_solver(*(problem.get(key) for key in MATRICES + BOUNDS), settings=settings, backend=backend, name=name, **parts)


def run(solver: Any, state: Any) -> Run:
  """``solve`` on ``state``, its status as PIQP's."""
  status, solution, info = solver.solve(state)
  result = dict(zip(build.SOLUTION_FIELDS, map(np.asarray, utils._flatten(solution)), strict=True))
  stats = dict(zip(build.INFO_FIELDS, map(np.asarray, utils._flatten(info)), strict=True))
  return Run(build.FROM_SCALY_STATUS.get(sc.ScalySolveStatus(int(status))), result, stats, solver, state)


def solve(problem: Mapping[str, Any], settings: Any, backend: Any = SPARSE, name: str | None = None) -> Run:
  """Generate, set up and solve ``problem``."""
  solver = build_solver(problem, settings, backend, name)
  return run(solver, solver.setup(solver.values(**problem)))


def update(previous: Run, problem: Mapping[str, Any], updater: Any = None) -> Run:
  """``update`` with the parts of ``problem`` that ``updater`` updates, then ``previous``'s ``solve``.

  ``updater`` is ``previous``'s solver by default. Another one built for the same problem with
  fewer ``update_parts`` takes the same state, and only its ``update`` is compiled.
  """
  updater = updater or previous.solver
  error, state = updater.update(previous.state, updater.values(updater.update_inputs, **problem))
  assert int(error) == sc.ScalySolveStatus.OK
  return run(previous.solver, state)


def assert_same_result(result: dict[str, np.ndarray], ref: Any, rtol: float = 1e-7) -> None:
  """Every variable as PIQP returns it, infinite slacks included, to ``rtol`` of the largest entry of its kind.

  An inequality side with no finite bound is returned empty, where PIQP returns zero duals and infinite slacks.
  """
  for name, expected in ref.variables.items():
    actual = result[name]
    if actual.size == 0 and name in ("z_l", "z_u", "s_l", "s_u"):
      assert np.all(expected == (0.0 if name.startswith("z") else utils.INF)), name
      continue
    # PIQP's infinity is 1e30, not inf
    finite = np.abs(expected) < utils.INF
    assert np.array_equal(actual[~finite], expected[~finite]), name
    scale = max(1.0, np.abs(expected[finite]).max(initial=0.0))
    np.testing.assert_allclose(actual[finite], expected[finite], rtol=0.0, atol=rtol * scale, err_msg=name)


@pytest.mark.solver("piqp")
def test_solve_follows_piqp():
  problem, settings = _qp(0), Settings()
  ours = solve(problem, settings, name="piqp_sparse_qp")
  ref = reference.solve(**problem, settings=settings)
  assert ours.status == ref.status == Status.SOLVED
  assert ours.info["iter"] == ref.info["iter"]
  assert_same_result(ours.result, ref)


@pytest.mark.solver("piqp")
def test_update_follows_piqp():
  problem = _qp(1)
  ours = solve(problem, Settings(), name="piqp_sparse_update")
  assert ours.status == reference.solve(**problem).status == Status.SOLVED

  rng = np.random.default_rng(11)
  P = problem["P"].copy()
  P.data *= 1.5
  changed = problem | {"P": P, "c": rng.standard_normal(len(problem["c"]))}
  ours = update(ours, changed)
  ref = reference.solve(**changed)
  assert ours.status == ref.status == Status.SOLVED
  assert ours.info["iter"] == ref.info["iter"]
  assert_same_result(ours.result, ref)

  # Only a vector: PIQP reuses the scaling, and so does an update generated for h_u alone.
  wider = changed | {"h_u": changed["h_u"] + 0.5}
  ours = update(ours, wider, build_solver(problem, Settings(), name="piqp_sparse_update_h_u", update_parts=("h_u",)))
  ref = reference.solve(**wider)
  assert ours.status == ref.status
  assert ours.info["iter"] == ref.info["iter"]
  assert_same_result(ours.result, ref)


def test_values_refuse_another_pattern():
  problem = _qp(2)
  solver = build_solver(problem, Settings(), name="piqp_sparse_pattern")
  denser = problem["G"].toarray()
  denser[denser == 0] = 1.0
  with pytest.raises(ValueError, match="G does not have the pattern the solver was built for"):
    solver.values(**problem | {"G": sparse.csc_array(denser)})


def check_functions(problem: Mapping[str, Any], expected: str, backend: Any, prefix: str) -> None:
  """``build_solver``'s three Functions, called as a caller of the generated C would: the status is an int32 ``ScalySolveStatus`` code, every counter is int32, and an update with the same values gives the same state."""
  solver = build_solver(problem, Settings(), backend)
  assert (solver.setup.name, solver.solve.name, solver.update.name) == (f"{prefix}_setup", f"{prefix}_solve", f"{prefix}_update")
  state = solver.setup(solver.values(**problem))
  status, _, info = solver.solve(state)
  assert status.dtype == np.int32
  assert int(status) == sc.ScalySolveStatus[expected]
  counters = dict(zip(build.INFO_FIELDS, utils._flatten(info), strict=True))
  assert {name for name, value in counters.items() if np.asarray(value).dtype == np.int32} == build._INTEGER_INFO
  error, updated = solver.update(state, solver.values(solver.update_inputs, **problem))
  assert int(error) == sc.ScalySolveStatus.OK
  dense = lambda leaf: leaf.toarray() if sparse.issparse(leaf) else np.asarray(leaf)  # noqa: E731
  for ours, theirs in zip(utils._flatten(updated), utils._flatten(state), strict=True):
    np.testing.assert_allclose(dense(ours), dense(theirs), rtol=1e-14)


@pytest.mark.parametrize(
  ("make", "expected"),
  [(_primal_infeasible, "PRIMAL_INFEASIBLE"), (_dual_infeasible, "DUAL_INFEASIBLE"), (lambda: _qp(6), "OK")],
  ids=["primal_infeasible", "dual_infeasible", "qp"],
)
def test_functions_return_int32_scaly_status(make, expected):
  check_functions(make(), expected, SPARSE, "piqp_sparse")


def _ruiz(problem, max_iter=10, epsilon=1e-3):
  """PIQP's Ruiz loop in NumPy, on dense matrices: the scalings ``(c, delta_x, delta_y, delta_z, delta_b)`` and the number of passes."""
  P, G = np.triu(problem["P"].toarray()), problem["G"].toarray()
  G[np.isinf(problem["h_l"]) & np.isinf(problem["h_u"])] = 0.0
  A, n, p = problem["A"].toarray(), P.shape[0], problem["A"].shape[0]
  x_b, delta, delta_b = np.ones(n), np.ones(n + p + G.shape[0]), np.ones(n)
  delta_iter, delta_iter_b = np.zeros_like(delta), np.zeros(n)
  limit = lambda d: np.where(d < 1e-4, 1.0, np.minimum(d, 1e4))
  passes = 0
  while passes < max_iter and max(np.abs(1 - delta_iter).max(), np.abs(1 - delta_iter_b).max()) > epsilon:
    full = np.abs(np.block([[P + np.triu(P, 1).T, A.T, G.T], [A, np.zeros((p, p + G.shape[0]))], [G, np.zeros((G.shape[0], p + G.shape[0]))]]))
    norms = full.max(axis=0)
    norms[:n] = np.maximum(norms[:n], x_b)
    delta_iter, delta_iter_b = 1 / np.sqrt(limit(norms)), 1 / np.sqrt(limit(x_b))
    d_x, d_y, d_z = delta_iter[:n], delta_iter[n : n + p], delta_iter[n + p :]
    P, A, G = d_x[:, None] * P * d_x, d_y[:, None] * A * d_x, d_z[:, None] * G * d_x
    x_b = x_b * delta_iter_b * d_x
    delta, delta_b, passes = delta * delta_iter, delta_b * delta_iter_b, passes + 1
  return (1.0, delta[:n], delta[n : n + p], delta[n + p :], delta_b), passes


def setup_scaling(problem: Mapping[str, Any], settings: Any, backend: Any) -> list[np.ndarray]:
  """The scaling ``setup`` computes, ``(c, delta_x, delta_y, delta_z, delta_b)``, from a Function that runs only ``setup``."""
  solver = build_solver(problem, settings, backend)
  raw = utils.Layout(solver.inputs, tuple(solver.types[key] for key in solver.inputs))
  idx = {f"{key}_idx": np.flatnonzero(np.abs(problem[key]) < utils.INF) for key in BOUNDS if key in solver.inputs}
  n, p = problem["P"].shape[0], problem["A"].shape[0]

  def scaling_body(tree):
    preconditioner = piqp_scaly.setup(**raw.unpack(tree), **idx, settings=settings, backend=backend)[3]
    delta = preconditioner.delta
    return preconditioner.c, delta[:n], delta[n : n + p], delta[n + p :], preconditioner.delta_b

  scaling = sc.Function.build(scaling_body, (raw.annotation(),), name=f"scaling_{backend.name}_{settings.preconditioner_iter}")

  return [np.asarray(leaf) for leaf in scaling(solver.values(**problem))]


@pytest.mark.parametrize("max_iter", [5, 30])
def test_equilibration_follows_piqp(max_iter):
  """The scaling after setup is PIQP's: at most ``max_iter`` passes, and none after the first whose scalings are all near one.

  The generated loop runs every pass and skips the ones after the stop; with 30 passes allowed,
  the problem stops after 11.
  """
  problem, settings = _qp(0), Settings(preconditioner_iter=max_iter)
  expected, passes = _ruiz(problem, max_iter)
  assert passes == min(max_iter, 11)
  actual = setup_scaling(problem, settings, SPARSE)
  for name, ours, theirs in zip(("c", "delta_x", "delta_y", "delta_z", "delta_b"), actual, expected, strict=True):
    np.testing.assert_allclose(ours, theirs, rtol=1e-13, err_msg=name)


CASES = {
  "lp": (_lp, Settings()),
  "equalities_only": (_equalities_only, Settings()),
  "bounds_only": (_bounds_only, Settings()),
  "primal_infeasible": (_primal_infeasible, Settings()),
  "dual_infeasible": (_dual_infeasible, Settings()),
  "refinement": (lambda: _qp(3), Settings(iterative_refinement_always_enabled=True)),
  "cost_scaling": (lambda: _qp(4), Settings(preconditioner_scale_cost=True)),
  "no_equilibration": (lambda: _qp(5), Settings(preconditioner_iter=0)),
}


@pytest.mark.slow
@pytest.mark.solver("piqp")
@pytest.mark.parametrize("case", sorted(CASES))
def test_cases_follow_piqp(case):
  make, settings = CASES[case]
  problem = make()
  ours = solve(problem, settings, name=f"piqp_sparse_{case}")
  ref = reference.solve(**problem, settings=settings)
  assert ours.status == ref.status
  assert ours.info["iter"] == ref.info["iter"]
  assert_same_result(ours.result, ref)


# Small enough to generate in seconds; the rest of the 48 run with the slow tests.
FAST_PROBLEMS = ("HS21", "HS35", "HS118", "QAFIRO", "DUALC1")
JITTER_SCALES = (1e-13, 1e-12, 1e-11, 1e-10)


def _jittered(problem: Mapping[str, Any], scale: float, seed: int) -> dict[str, Any]:
  """``problem`` with each entry multiplied by ``1 + scale * N(0, 1)``."""
  rng = np.random.default_rng(seed)
  out = {}
  for key, value in problem.items():
    if sparse.issparse(value):
      value = value.copy()
      value.data = value.data * (1 + scale * rng.standard_normal(value.data.shape))
    else:
      value = value * (1 + scale * rng.standard_normal(value.shape))
    out[key] = value
  return out


def _reference_outcomes(problem: Mapping[str, Any]) -> set[tuple[Any, int]]:
  """Each status and iteration count PIQP reaches on ``problem``, with either KKT system or with the data jittered by 1e-13 to 1e-10."""
  runs = [reference.solve(**problem), reference.solve(**problem, kkt_solver=reference.SPARSE_LDLT)]
  runs += [reference.solve(**_jittered(problem, scale, 64 * i + seed)) for i, scale in enumerate(JITTER_SCALES) for seed in range(64)]
  return {(run.status, int(run.info["iter"])) for run in runs}


@pytest.mark.solver("piqp")
@pytest.mark.parametrize("name", [pytest.param(name, marks=() if name in FAST_PROBLEMS else pytest.mark.slow) for name in maros_meszaros.problems()])
def test_maros_meszaros_follows_piqp(name):
  """Same status, iterations and objective, unless the problem is sensitive to rounding.

  A problem is sensitive when PIQP itself reaches another status or iteration count with its full
  KKT system instead of the condensed one, or with each entry of the data jittered by 1e-13 to 1e-10
  of its value, below the tolerances: late in a solve, with ``rho`` and ``delta`` at ``1e-10``, the
  stopping test reads residuals that carry little more than rounding. On macOS arm64, DUAL4 stops
  after 11 iterations in both systems and after 10 in 8 of the 256 jittered runs. The generated
  solver stops after 10 when compiled for AVX-512 on Ice Lake and in Nightly's Clang, zig and macOS
  builds. On a sensitive problem the generated solver must reach one of the statuses PIQP reaches. A
  reference that reaches the iteration limit marks the problem sensitive too, and the generated
  solver must then solve it or reach the limit: on linux-arm64, where GCC fuses multiplies and adds,
  both systems stall on QBEACONF at 250 iterations, and its full system solves in 17 once that
  fusion is off. The objectives must agree when both solvers solve. Several problems are linear
  programs whose optimum is not unique, so the solutions may differ where the objectives agree.
  """
  problem = maros_meszaros.load(name)
  ours = solve(problem, Settings(), name=f"piqp_sparse_{name.lower()}")
  ref = reference.solve(**problem)
  outcomes = _reference_outcomes(problem)
  if ref.status == Status.MAX_ITER_REACHED:
    assert ours.status in (Status.SOLVED, Status.MAX_ITER_REACHED)
  elif len(outcomes) == 1:
    assert (ours.status, int(ours.info["iter"])) == (ref.status, int(ref.info["iter"]))
  else:
    assert ours.status in {status for status, _ in outcomes}
  if ours.status == ref.status == Status.SOLVED:
    assert float(ours.info["primal_obj"]) == pytest.approx(ref.info["primal_obj"], rel=1e-6, abs=1e-6)
