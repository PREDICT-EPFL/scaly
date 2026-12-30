from __future__ import annotations

import re
from typing import Annotated

import numpy as np
import pytest

from scaly.function.model import as_concrete
import scaly as sc
from examples.closed_loop.race_car import race_car_mpc
from tests.solvers.problem_helpers import render_solver_source as render_c_source
from scaly.ir.types import SparsityPattern
from scaly_piqp import PIQP_VERSION
from scaly.solvers.graph import solver_descriptor
from tests.solvers.problem_helpers import build_nlp, solve_nlp


def _problem(*, hessian: str = "exact", max_iter: int = 30, trace: bool = False, **options) -> sc.Solver:
  x = sc.sym("x", 2)
  target = sc.sym("target", 2, diff=False)
  suffix = "".join(f"_{key}_{value}" for key, value in sorted(options.items()))
  return build_nlp(
    x=x,
    p=target,
    f=0.5 * sc.dot(x - target, x - target),
    h_eq=sc.stack([x[0] + x[1] - 1.0]),
    g_ineq=sc.stack([x[0] - x[1]]),
    l_ineq=np.array([-0.5]),
    u_ineq=np.array([0.5]),
    x_lb=np.zeros(2),
    x_ub=np.ones(2),
    solver="sqp",
    name=f"test_sqp_{hessian}_{max_iter}{'_trace' if trace else ''}{suffix}",
    options={"hessian": hessian, "max_iter": max_iter, "tol": 1e-7, "qp_tol": 1e-8, "trace": trace, **options},
  )


@pytest.mark.parametrize("interface", ["sparse", "dense"])
def test_sqp_generated_wrapper_reuses_one_qp_workspace(interface: str) -> None:
  source = render_c_source((_problem() if interface == "sparse" else _problem(qp="dense")).function)
  assert source.count(f"piqp_setup_{interface}") == 1
  assert source.count(f"piqp_update_{interface}") == 1
  assert source.count("piqp_cleanup") == 1
  assert f"if (qp == NULL) piqp_setup_{interface}" in source
  assert f"else piqp_update_{interface}" in source
  assert "settings.preconditioner_reuse_on_update = 0" in source
  assert "settings.eps_duality_gap_abs = qp_tol" in source
  assert "settings.eps_duality_gap_rel = qp_tol" in source
  assert "settings.eps_primal_inf = qp_tol; settings.eps_dual_inf = qp_tol" in source
  assert f"// PIQP {PIQP_VERSION}-backed SQP wrapper" in source


@pytest.mark.solver("sqp")
@pytest.mark.parametrize("hessian", ["exact", "objective"])
def test_sqp_hessian_modes_solve_constrained_quadratic(hessian: str) -> None:
  solver = _problem(hessian=hessian)
  out = solve_nlp(solver, np.zeros(2), np.zeros(1), np.zeros(1), np.zeros(2), np.array([0.2, 0.8]))
  assert solver.stats().to_solver_status() is not None and solver.stats().to_solver_status().ok
  np.testing.assert_allclose(out["x"], [0.25, 0.75], atol=2e-6)
  np.testing.assert_allclose(out["h_eq"], 0.0, atol=1e-7)
  assert out["g_ineq"][0] == pytest.approx(-0.5, abs=2e-6)


@pytest.mark.solver("sqp")
def test_sqp_stats_split_is_additive() -> None:
  solver = _problem()
  solve_nlp(solver, np.zeros(2), np.zeros(1), np.zeros(1), np.zeros(2), np.array([0.2, 0.8]))
  stats = solver.stats()
  assert stats is not None and stats.status == sc.ScalySolveStatus.OK
  assert stats.t_fe >= 0.0 and stats.t_qp > 0.0 and stats.t_globalization >= 0.0
  assert stats.t_solver == 0.0
  assert stats.t_total == pytest.approx(stats.t_fe + stats.t_solver + stats.t_qp + stats.t_globalization + stats.t_glue, rel=1e-10, abs=1e-12)
  assert stats.n_eval_h > 0 and stats.n_eval_jac_g > 0


@pytest.mark.solver("sqp")
def test_sqp_diagnostics_stats_fields() -> None:
  solver = _problem()
  solve_nlp(solver, np.zeros(2), np.zeros(1), np.zeros(1), np.zeros(2), np.array([0.2, 0.8]))
  stats = solver.stats()
  assert stats is not None and stats.status == sc.ScalySolveStatus.OK
  assert stats.version == sc.SCALY_SOLVER_STATS_VERSION
  assert stats.qp_iter > 0 and stats.backtracks >= 0
  assert 0.0 <= stats.primal_viol <= 1e-7  # converged: violation within tol
  assert stats.step_inf >= 0.0
  assert stats.alpha > 0.0  # at least one accepted line-search step
  assert stats.merit_penalty == 0.0  # the default filter has no merit penalty


@pytest.mark.solver("sqp")
def test_sqp_rejects_nonfinite_warm_starts_before_the_kkt_check() -> None:
  solver = _problem()
  valid = [np.zeros(2), np.zeros(1), np.zeros(1), np.zeros(2), np.array([0.2, 0.8])]
  for slot in range(4):
    args = [value.copy() for value in valid]
    args[slot].reshape(-1)[0] = np.nan
    solve_nlp(solver, *args)
    assert solver.stats() is not None and solver.stats().status == sc.ScalySolveStatus.NUMERICS


@pytest.mark.solver("sqp")
def test_sqp_trace_is_off_by_default(capfd: pytest.CaptureFixture[str]) -> None:
  solver = _problem()
  solve_nlp(solver, np.zeros(2), np.zeros(1), np.zeros(1), np.zeros(2), np.array([0.2, 0.8]))
  assert "[scaly-sqp" not in capfd.readouterr().err


def test_sqp_trace_prefix_sanitizes_hostile_names() -> None:
  # the prefix lands inside C format strings: %, quotes, and escapes in the name must not survive
  x = sc.sym("x", 2)
  target = sc.sym("target", 2, diff=False)
  fun = build_nlp(
    x=x,
    p=target,
    f=0.5 * sc.dot(x - target, x - target),
    x_lb=np.zeros(2),
    x_ub=np.ones(2),
    solver="sqp",
    name='pct%s "quote\fsep\u2028end',
    options={"trace": True},
  )
  source = render_c_source(fun.function)
  assert "[scaly-sqp pct_s__quote_sep_end]" in source
  assert f'// PIQP {PIQP_VERSION}-backed SQP wrapper for pct%s "quote\fsep\u2028end (' in source
  # the raw name may appear in comments, but never inside a format string
  assert all("pct%s" not in line and '"quote' not in line for line in source.splitlines() if "fprintf" in line)


@pytest.mark.solver("sqp")
def test_sqp_trace_prints_per_iteration_lines_to_stderr(capfd: pytest.CaptureFixture[str]) -> None:
  solver = _problem(trace=True)
  solve_nlp(solver, np.zeros(2), np.zeros(1), np.zeros(1), np.zeros(2), np.array([0.2, 0.8]))
  err = capfd.readouterr().err
  assert "[scaly-sqp test_sqp_exact_30_trace] iter=1 qp_status=" in err
  assert "globalization=filter" in err and "alpha=" in err and "penalty=" in err and "backtracks=" in err


def _c_table(source: str, name: str) -> list[int]:
  match = re.search(rf"\b{name}\[\d+\] = {{ ([^}}]*) }};", source)
  assert match is not None, f"{name} table missing from generated source"
  return [int(value) for value in match.group(1).split(",")]


def _coupled_problem(name: str, *, solver: str = "sqp", **options) -> sc.Solver:
  """Scrambled Jacobian/Hessian patterns: the objective couples (0,3) and (1,2),
  the constraints touch non-adjacent variables, so a wrong COO-to-CSC
  permutation lands values in the wrong rows instead of cancelling out."""
  x = sc.sym("x", 4)
  return build_nlp(
    x=x,
    f=0.5 * ((x[0] - 1.0) ** 2 + 2.0 * (x[1] - 2.0) ** 2 + 3.0 * (x[2] + 1.0) ** 2 + 4.0 * (x[3] - 0.5) ** 2) + 0.3 * x[0] * x[3] + 0.2 * x[1] * x[2],
    h_eq=sc.stack([x[0] + 2.0 * x[2] - 1.0, x[1] - x[3]]),
    g_ineq=sc.stack([x[0] * x[3], x[1] ** 2 + x[2]]),
    l_ineq=np.array([-1.0, -np.inf]),
    u_ineq=np.array([1.0, 3.0]),
    x_lb=np.full(4, -2.0),
    x_ub=np.full(4, 2.0),
    solver=solver,
    name=name,
    options={"tol": 1e-9, "qp_tol": 1e-10, **options} if solver == "sqp" else {"tol": 1e-10},
  )


def _external_sqp_hessian_pattern(name: str, rows: tuple[int, ...], cols: tuple[int, ...]) -> sc.Function:
  from scaly_sqp.external import external_nlp

  return external_nlp(
    name=name,
    n=3,
    n_eq=0,
    n_ineq=0,
    params=(),
    source="",
    raw_symbols={"base": f"{name}_base", "grad": f"{name}_grad", "hess": f"{name}_hess", "bounds": f"{name}_bounds"},
    jac_sparsity=SparsityPattern.empty((0, 3)),
    hess_sparsity=SparsityPattern((3, 3), rows, cols),
  )


@pytest.mark.parametrize(
  ("rows", "cols", "expected_src"),
  [
    ((2, 2, 0, 1, 1), (0, 1, 0, 0, 1), [2, 3, 4, 0, 1, -1]),
    ((2, 1, 2, 0, 1, 0, 2, 0, 1), (1, 2, 0, 2, 0, 1, 2, 0, 1), [7, 4, 8, 2, 0, 6]),
  ],
  ids=["lower-scrambled", "full-symmetric-scrambled"],
)
def test_sqp_maps_lower_and_full_hessian_patterns_to_first_canonical_sources(
  rows: tuple[int, ...], cols: tuple[int, ...], expected_src: list[int]
) -> None:
  solver = _external_sqp_hessian_pattern("sqp_hessian_layout", rows, cols)
  source = render_c_source(solver)
  assert _c_table(source, "P_src") == expected_src
  assert "P_x[k] = src >= 0 ? hess_buf[src] : 0.0;" in source


def test_sqp_bakes_csc_patterns_from_the_descriptor_sparsity() -> None:
  solver = _coupled_problem("sqp_csc_pattern")
  desc = solver_descriptor(as_concrete(solver.function))
  assert desc.jac_sparsity is not None and desc.hess_sparsity is not None
  jac_sparsity, hess_sparsity = desc.jac_sparsity, desc.hess_sparsity
  source = render_c_source(solver.function)
  n, nh = desc.n, desc.n_eq

  p_ptr, p_row = _c_table(source, "P_p"), _c_table(source, "P_i")
  assert p_ptr[0] == 0 and p_ptr[-1] == len(p_row) and len(p_ptr) == n + 1
  p_col = [j for j in range(n) for _ in range(p_ptr[j + 1] - p_ptr[j])]
  # P is the upper triangle of the Hessian pattern, unioned with the full
  # diagonal and with the constraint-normal term's A.T @ A pattern
  eq_cols: dict[int, list[int]] = {}
  for r, c in zip(jac_sparsity.rows, jac_sparsity.cols):
    if r < nh:
      eq_cols.setdefault(r, []).append(c)
  expected = {(min(r, c), max(r, c)) for r, c in zip(hess_sparsity.rows, hess_sparsity.cols)} | {(i, i) for i in range(n)}
  expected |= {(min(a, b), max(a, b)) for cols in eq_cols.values() for a in cols for b in cols}
  assert set(zip(p_row, p_col)) == expected
  assert all(r <= c for r, c in zip(p_row, p_col))
  assert [_c_table(source, "P_diag")[i] for i in range(n)] == [list(zip(p_row, p_col)).index((i, i)) for i in range(n)]

  # A and G are the equality and inequality row blocks of the Jacobian, and
  # their value slots point back at the oracle's own COO buffer
  jac = list(zip(jac_sparsity.rows, jac_sparsity.cols))
  a_src, a_row = _c_table(source, "A_src"), _c_table(source, "A_i")
  assert [jac[k][0] for k in a_src] == a_row
  assert sorted(jac[k] for k in a_src) == sorted(entry for entry in jac if entry[0] < nh)
  g_src, g_row = _c_table(source, "G_src"), _c_table(source, "G_i")
  assert [jac[k][0] - nh for k in g_src] == g_row
  assert sorted(jac[k] for k in g_src) == sorted(entry for entry in jac if entry[0] >= nh)


@pytest.mark.solver("sqp")
@pytest.mark.solver("ipopt")
def test_sqp_sparse_assembly_reaches_the_same_solution_as_ipopt() -> None:
  """The sparse assembly's only external reference: a scrambled COO-to-CSC
  permutation still produces a self-consistent QP, so pattern assertions alone
  cannot catch it — an independent solver on the same NLP can."""
  start = np.array([0.5, 1.0, -0.5, 0.25])
  sqp = _coupled_problem("sqp_vs_ipopt_sparse")
  sqp_out = solve_nlp(sqp, start, np.zeros(2), np.zeros(2), np.zeros(4))
  assert sqp.stats().to_solver_status() is not None and sqp.stats().to_solver_status().ok

  ipopt = _coupled_problem("sqp_vs_ipopt_ipopt", solver="ipopt")
  ipopt_out = solve_nlp(ipopt, start, np.zeros(2), np.zeros(2), np.zeros(4))
  assert ipopt.stats().to_solver_status() is not None and ipopt.stats().to_solver_status().ok
  np.testing.assert_allclose(sqp_out["x"], ipopt_out["x"], rtol=1e-6, atol=1e-7)
  assert sqp_out["f"] == pytest.approx(float(ipopt_out["f"]), abs=1e-8)
  np.testing.assert_allclose(sqp_out["h_eq"], 0.0, atol=1e-9)


@pytest.mark.solver("sqp")
def test_sqp_sparse_and_dense_qp_interfaces_agree() -> None:
  """The dense interface assembles the same QP from the same patterns, so it
  is a differential check on the sparse assembly. Benchmarks never select it —
  it is slower at every canonical point (race N=40: 20.5 ms against 2.0 ms)."""
  start = np.array([0.5, 1.0, -0.5, 0.25])
  results = {}
  for interface in ("sparse", "dense"):
    solver = _coupled_problem(f"sqp_interface_{interface}") if interface == "sparse" else _coupled_problem("sqp_interface_dense", qp="dense")
    out = solve_nlp(solver, start, np.zeros(2), np.zeros(2), np.zeros(4))
    assert solver.stats().to_solver_status() is not None and solver.stats().to_solver_status().ok
    results[interface] = (out, solver.stats())
  sparse_out, sparse_stats = results["sparse"]
  dense_out, dense_stats = results["dense"]
  for key in ("x", "f", "h_eq", "g_ineq", "lam_eq", "lam_ineq", "lam_box"):
    np.testing.assert_allclose(sparse_out[key], dense_out[key], rtol=1e-6, atol=1e-8, err_msg=key)
  assert sparse_stats is not None and dense_stats is not None
  assert sparse_stats.iter == dense_stats.iter


@pytest.mark.solver("sqp")
@pytest.mark.parametrize("qp", ["sparse", "dense"])
@pytest.mark.parametrize("hub", range(7))
def test_sqp_solves_a_shared_variable_at_every_position(hub: int, qp: str) -> None:
  """One variable multiplies six others that have no curvature of their own. Eliminating those first
  leaves pivots the size of the regularization, which a correction taken from the pivots amplifies."""
  leaves = [i for i in range(7) if i != hub]

  @sc.problem(f"sqp_hub_{hub}")
  def problem(x: Annotated[sc.VectorXd, 7]) -> sc.ProblemSpec[sc.Expr]:
    h = x[hub]
    cost = 0.5 * (h - 1) ** 2 + (2 + h) * sum(x[i] for i in leaves)
    return sc.ProblemSpec(minimize=cost, lb=sc.const(np.zeros(7)), ub=sc.const(np.full(7, 2.0)))

  solver = sc.solver(problem, "sqp", options={"qp": qp})
  x, *_ = solver(())
  assert solver.stats().status == sc.ScalySolveStatus.OK
  assert x[hub] == pytest.approx(1.0, abs=1e-4)


@pytest.mark.solver("sqp")
@pytest.mark.parametrize("bounds", ["variables", "rows"])
def test_sqp_solves_a_strongly_coupled_shared_variable(bounds: str) -> None:
  """The other variables have no curvature of their own, whether their bounds are variable bounds or inequality rows."""

  @sc.problem(f"sqp_strong_hub_{bounds}")
  def problem(x: Annotated[sc.VectorXd, 7], coupling: sc.Scalar64) -> sc.ProblemSpec[sc.Expr]:
    cost = 0.5 * (x[3] - 1) ** 2 + coupling * (2 + x[3]) * (x[:3].sum() + x[4:].sum())
    if bounds == "rows":
      return sc.ProblemSpec(minimize=cost, ineq=(sc.bounded(1.0 * x, lo=0.0, hi=2.0),))
    return sc.ProblemSpec(minimize=cost, lb=sc.const(np.zeros(7)), ub=sc.const(np.full(7, 2.0)))

  solver = sc.solver(problem, "sqp")
  for coupling in (1.0, 100.0):
    x, *_ = solver(np.array(coupling))
    assert solver.stats().status == sc.ScalySolveStatus.OK, coupling
    assert x[3] == pytest.approx(1.0, abs=1e-4)


@pytest.mark.solver("sqp")
@pytest.mark.parametrize(("upper", "slope"), [(2.0, 2.0), (0.0, 0.0)], ids=["pushed", "fixed"])
def test_sqp_holds_variables_at_their_bounds(upper: float, slope: float) -> None:
  """Three variables with little curvature cannot move, so the one coupled to them reaches its solution in one step."""

  @sc.problem(f"sqp_held_{int(upper)}")
  def problem(x: sc.Vector4d) -> sc.ProblemSpec[sc.Expr]:
    cost = 0.5 * (x[0] - 1) ** 2 + 0.005 * sc.sumsqr(x[1:]) + (slope + x[0]) * x[1:].sum()
    return sc.ProblemSpec(minimize=cost, lb=sc.const([-2.0, 0.0, 0.0, 0.0]), ub=sc.const([2.0, upper, upper, upper]))

  solver = sc.solver(problem, "sqp")
  x, *_ = solver(())
  assert solver.stats().status == sc.ScalySolveStatus.OK and solver.stats().iter == 1
  np.testing.assert_allclose(x, [1.0, 0.0, 0.0, 0.0], atol=1e-4)


@pytest.mark.solver("sqp")
@pytest.mark.parametrize("hessian", ["exact", "objective"])
def test_sqp_leaves_a_stationary_point_along_an_equality(hessian: str) -> None:
  """The cost is concave along the equality and neither variable has curvature of its own."""

  @sc.problem("sqp_concave_along_equality")
  def problem(x: sc.Vector2d) -> sc.ProblemSpec[sc.Expr]:
    return sc.ProblemSpec(minimize=x[0] * x[1] + 0.1 * x[0], eq=(x[0] + x[1] - 1.0,), lb=sc.const(-2.0), ub=sc.const(2.0))

  solver = sc.solver(problem, "sqp", options={"hessian": hessian})
  x, *_ = solver((), x0=np.array([0.3, 0.2]))
  assert solver.stats().status == sc.ScalySolveStatus.OK
  np.testing.assert_allclose(x, [-1.0, 2.0], atol=1e-6)


@pytest.mark.solver("sqp")
def test_sqp_keeps_the_damping_with_the_objective_hessian() -> None:
  """The cost is concave along the equality. Correcting it without the damping ends in a failed line search."""

  @sc.problem("sqp_objective_damping")
  def problem(x: sc.Vector3d) -> sc.ProblemSpec[sc.Expr]:
    cost = 0.5 * (x[2] ** 2 - x[0] ** 2 - x[1] ** 2) + x[1] * x[2] + 0.1 * x[0]
    return sc.ProblemSpec(minimize=cost, eq=(x.sum() - 1.0,), lb=sc.const(-2.0), ub=sc.const(2.0))

  solver = sc.solver(problem, "sqp", options={"hessian": "objective"})
  x, *_ = solver((), x0=np.array([0.3, 0.2, 0.0]))
  assert solver.stats().status == sc.ScalySolveStatus.OK
  assert x.sum() == pytest.approx(1.0, abs=1e-6)


@pytest.mark.solver("sqp")
def test_sqp_raises_the_pivot_of_the_variable_it_belongs_to() -> None:
  """x[0] is coupled to the others, so a low-fill order eliminates it after at least two of them.
  Its pivot fails there, and one step must match the QP with that pivot raised in NumPy."""
  H = np.array([[-1.0, 0.3, 0.3, 0.3], [0.3, 1.0, 0.0, 0.0], [0.3, 0.0, 2.0, 0.0], [0.3, 0.0, 0.0, 3.0]])
  g = np.array([1.0, -1.0, 0.5, 0.2])

  @sc.problem("sqp_arrow")
  def problem(x: sc.Vector4d) -> sc.ProblemSpec[sc.Expr]:
    return sc.ProblemSpec(minimize=0.5 * sc.dot(x, sc.const(H) @ x) + sc.dot(sc.const(g), x), lb=sc.const(-10.0), ub=sc.const(10.0))

  steps = []
  for before in ([1, 2, 3], [1, 2], [1, 3], [2, 3]):
    pivot = H[0, 0] - H[0, before] @ (H[0, before] / np.diag(H)[before])
    raised = H.copy()
    raised[0, 0] += abs(pivot) - pivot
    steps.append(-np.linalg.solve(raised, g))
  x, *_ = sc.solver(problem, "sqp", options={"max_iter": 1})(())
  assert min(np.abs(x - step).max() for step in steps) < 1e-4


def test_sqp_factorizes_the_race_car_once_in_a_low_fill_order() -> None:
  source = render_c_source(sc.solver(race_car_mpc, "sqp").function)
  factor = re.findall(r"static double ldl_x\[(\d+)\]", source)
  assert len(factor) == 1 and int(factor[0]) < 2000
  assert source.count("ldl_x[p] * yi") == 1


type RandomQP = sc.Tup[Annotated[sc.MatrixXd, (8, 8), "H"], Annotated[sc.VectorXd, 8, "g"]]


@sc.problem("sqp_random_qp")
def random_qp(x: Annotated[sc.VectorXd, 8], data: RandomQP) -> sc.ProblemSpec[sc.Expr]:
  H, g = data
  return sc.ProblemSpec(minimize=0.5 * sc.dot(x, H @ x) + sc.dot(g, x), lb=sc.const(-1.0), ub=sc.const(1.0))


@pytest.mark.solver("sqp")
def test_sqp_leaves_a_stiff_semidefinite_hessian_alone(capfd: pytest.CaptureFixture[str]) -> None:
  """The Hessian 1e10 * a a^T has seven zero pivots, which round-off turns negative."""
  solver = sc.solver(random_qp, "sqp", options={"trace": True, "max_iter": 1})
  for seed in range(10):
    a = np.random.default_rng(seed).normal(size=8)
    solver((1e10 * np.outer(a, a), np.ones(8)))
  shifts = [float(value) for value in re.findall(r" shift=(\S+)", capfd.readouterr().err)]
  assert shifts == [0.0] * 10


@pytest.mark.solver("sqp")
@pytest.mark.parametrize("qp", ["sparse", "dense"])
def test_sqp_damps_the_equalities_without_changing_the_step(qp: str, capfd: pytest.CaptureFixture[str]) -> None:
  """The curvature x[0] * x[1] is negative only across x[0] - x[1] = 1. The problem is a QP, so the
  first step reaches its solution and its multiplier from an infeasible point, however large the damping."""

  @sc.problem("sqp_normal_curvature")
  def problem(x: sc.Vector2d) -> sc.ProblemSpec[sc.Expr]:
    return sc.ProblemSpec(minimize=x[0] * x[1], eq=(x[0] - x[1] - 1.0,), lb=sc.const(-2.0), ub=sc.const(2.0))

  solver = sc.solver(problem, "sqp", options={"trace": True, "qp": qp})
  x, _, lam, *_ = solver((), x0=np.array([1.0, 0.5]))
  assert solver.stats().status == sc.ScalySolveStatus.OK and solver.stats().iter == 1
  np.testing.assert_allclose(x, [0.5, -0.5], atol=1e-6)
  np.testing.assert_allclose(lam, 0.5, atol=1e-4)
  assert re.findall(r" shift=(\S+)", capfd.readouterr().err) == ["0.000e+00"]


@pytest.mark.solver("sqp")
def test_sqp_falls_back_to_the_objective_hessian(capfd: pytest.CaptureFixture[str]) -> None:
  """With the multiplier -1, the Lagrangian of x[0] on the unit circle is concave along the circle."""
  x = sc.sym("x", 2)
  solver = build_nlp(
    x=x, f=x[0], h_eq=sc.stack([sc.sumsqr(x) - 1.0]), solver="sqp", name="sqp_objective_fallback", options={"max_iter": 1, "trace": True}
  )
  solve_nlp(solver, np.array([-0.8, 0.6]), np.array([-1.0]), np.zeros(0), np.zeros(2))
  assert solver.stats().n_eval_h == 2
  assert re.findall(r" shift=(\S+)", capfd.readouterr().err) == ["0.000e+00"]


@pytest.mark.solver("sqp")
@pytest.mark.parametrize("order", [(0, 1, 2), (2, 0, 1)])
def test_sqp_sees_negative_curvature_behind_a_steep_equality(order: tuple[int, ...]) -> None:
  """Damping scales the diagonal to 1e14, where a relative pivot tolerance hides the curvature -2 along (1, -1, 0)."""
  curvature, slope = np.array([-1.0, -1.0, 0.2])[list(order)], np.array([-0.1, 0.0, 0.0])[list(order)]

  @sc.problem("sqp_steep_equality_" + "".join(map(str, order)))
  def problem(x: sc.Vector3d) -> sc.ProblemSpec[sc.Expr]:
    cost = 0.5 * sc.dot(sc.const(curvature) * x, x) + sc.dot(sc.const(slope), x)
    return sc.ProblemSpec(minimize=cost, eq=(1000.0 * x.sum(),), lb=sc.const(-1.0), ub=sc.const(1.0))

  solver = sc.solver(problem, "sqp")
  x, *_ = solver(())
  assert solver.stats().status == sc.ScalySolveStatus.OK
  np.testing.assert_allclose(x, np.array([1.0, -1.0, 0.0])[list(order)], atol=1e-6)


@pytest.mark.solver("sqp")
def test_sqp_raises_a_negative_pivot_to_its_magnitude(capfd: pytest.CaptureFixture[str]) -> None:
  """H = [[1, 2], [2, 1]] factors with the pivots 1 and 1 - 4 = -3. Raising -3 to its magnitude
  shifts the diagonal by 6; clamping it to the regularization would shift by about 3."""
  x = sc.sym("x", 2)
  solver = build_nlp(
    x=x,
    f=0.5 * x[0] ** 2 + 0.5 * x[1] ** 2 + 2.0 * x[0] * x[1],
    x_lb=np.full(2, -1.0),
    x_ub=np.full(2, 1.0),
    solver="sqp",
    name="sqp_negative_pivot_shift",
    options={"tol": 1e-8, "max_iter": 40, "trace": True},
  )
  solve_nlp(solver, np.array([0.3, -0.2]), np.zeros(0), np.zeros(0), np.zeros(2))
  shifts = [float(value) for value in re.findall(r" shift=(\S+)", capfd.readouterr().err)]
  assert shifts and shifts[0] == pytest.approx(6.0, rel=1e-3)


@pytest.mark.solver("sqp")
def test_sqp_leaves_a_block_beside_an_indefinite_one_alone() -> None:
  """The definite block of x[0] and x[1] is not diagonally dominant. Raising it along with the
  indefinite block of x[2] and x[3] shortens its steps until the solver runs out of iterations."""

  @sc.problem("sqp_separate_blocks")
  def problem(x: sc.Vector4d) -> sc.ProblemSpec[sc.Expr]:
    definite = 50 * x[0] ** 2 + 9 * x[0] * x[1] + 0.5 * x[1] ** 2
    indefinite = 0.5 * (x[2] ** 2 + x[3] ** 2) + 2 * x[2] * x[3] + x[2] + x[3]
    return sc.ProblemSpec(minimize=definite + indefinite, lb=sc.const([-10.0, -10.0, 0.0, 0.0]), ub=sc.const([10.0, 10.0, 1.0, 1.0]))

  solver = sc.solver(problem, "sqp")
  x, *_ = solver((), x0=np.array([0.0, 1.0, 0.0, 0.0]))
  assert solver.stats().status == sc.ScalySolveStatus.OK and solver.stats().iter <= 5
  np.testing.assert_allclose(x, 0.0, atol=1e-4)


@pytest.mark.solver("sqp")
def test_sqp_solves_an_indefinite_coupled_hessian() -> None:
  # H = [[1, 2], [2, 1]] has eigenvalues -1 and 3, so PIQP cannot take it
  # unregularized; the modified factorization shifts it positive definite
  x = sc.sym("x", 2)
  solver = build_nlp(
    x=x,
    f=0.5 * x[0] ** 2 + 0.5 * x[1] ** 2 + 2.0 * x[0] * x[1],
    x_lb=np.full(2, -1.0),
    x_ub=np.full(2, 1.0),
    solver="sqp",
    name="sqp_indefinite_coupled",
    options={"tol": 1e-8, "max_iter": 40},
  )
  out = solve_nlp(solver, np.array([0.3, -0.2]), np.zeros(0), np.zeros(0), np.zeros(2))
  assert solver.stats().to_solver_status() is not None and solver.stats().to_solver_status().ok
  assert out["f"] == pytest.approx(-1.0, abs=1e-7)
  np.testing.assert_allclose(np.abs(out["x"]), 1.0, atol=1e-7)
  assert out["x"][0] * out["x"][1] < 0.0


@pytest.mark.solver("sqp")
@pytest.mark.parametrize("globalization", ["filter", "l1"])
def test_sqp_globalizations_backtrack_before_accepting(globalization: str) -> None:
  x = sc.sym("x", 1)
  solver = build_nlp(
    x=x,
    f=0.25 * x[0] ** 4 - 0.5 * x[0] ** 2,
    solver="sqp",
    name=f"sqp_{globalization}_backtrack",
    options={"globalization": globalization, "regularization": 0.3, "tol": 1e-8, "max_iter": 30},
  )
  out = solve_nlp(solver, np.array([0.5]), np.zeros(0), np.zeros(0), np.zeros(1))
  stats = solver.stats()
  assert stats is not None and stats.status == sc.ScalySolveStatus.OK
  assert stats.backtracks > 0 and 0.0 < stats.alpha <= 1.0
  np.testing.assert_allclose(np.abs(out["x"]), 1.0, atol=2e-5)
  if globalization == "l1":
    assert stats.merit_penalty == pytest.approx(10.0)


@pytest.mark.solver("sqp")
def test_sqp_fails_when_filter_has_no_acceptable_trial() -> None:
  x = sc.sym("x", 1)
  solver = build_nlp(
    x=x,
    f=0.25 * x[0] ** 4 - 0.5 * x[0] ** 2,
    solver="sqp",
    name="sqp_filter_rejects_every_trial",
    options={"line_search_beta": 1e-5, "regularization": 0.03, "max_iter": 2},
  )
  solve_nlp(solver, np.array([0.5]), np.zeros(0), np.zeros(0), np.zeros(1))
  stats = solver.stats()
  assert stats is not None and stats.status == sc.ScalySolveStatus.NUMERICS
  assert stats.alpha == 0.0 and stats.backtracks == 1


@pytest.mark.solver("sqp")
def test_sqp_watchdog_falls_back_to_checkpoint_line_search() -> None:
  x = sc.sym("x", 1)
  solver = build_nlp(
    x=x,
    f=0.25 * x[0] ** 4 - 0.5 * x[0] ** 2,
    solver="sqp",
    name="sqp_watchdog_fallback",
    options={"globalization": "l1", "watchdog": 1, "regularization": 0.3, "tol": 1e-8, "max_iter": 30},
  )
  out = solve_nlp(solver, np.array([0.5]), np.zeros(0), np.zeros(0), np.zeros(1))
  stats = solver.stats()
  assert stats is not None and stats.status == sc.ScalySolveStatus.OK
  assert stats.backtracks > 0 and 0.0 < stats.alpha <= 1.0
  np.testing.assert_allclose(np.abs(out["x"]), 1.0, atol=2e-5)


@pytest.mark.solver("sqp")
def test_sqp_kkt_terminates_at_initial_bound_optima_with_signed_multipliers() -> None:
  x = sc.sym("x", 1)
  upper = build_nlp(x=x, f=-x[0], x_lb=np.array([0.0]), x_ub=np.array([1.0]), solver="sqp", name="sqp_upper_kkt")
  lower = build_nlp(x=x, f=x[0], x_lb=np.array([0.0]), x_ub=np.array([1.0]), solver="sqp", name="sqp_lower_kkt")
  for solver, x0, lam in ((upper, 1.0, 1.0), (lower, 0.0, -1.0)):
    solve_nlp(solver, np.array([x0]), np.zeros(0), np.zeros(0), np.array([lam]))
    stats = solver.stats()
    assert stats is not None and stats.status == sc.ScalySolveStatus.OK
    assert stats.iter == 0 and stats.qp_iter == 0 and stats.alpha == 0.0


@pytest.mark.solver("sqp")
def test_sqp_bound_complementarity_uses_the_slack_selected_by_multiplier_sign() -> None:
  x = sc.sym("x", 1)
  solver = build_nlp(
    x=x,
    f=x[0],
    x_lb=np.array([0.0]),
    x_ub=np.array([1.0]),
    solver="sqp",
    name="sqp_wrong_bound_sign",
    options={"max_iter": 1},
  )
  solve_nlp(solver, np.array([1.0]), np.zeros(0), np.zeros(0), np.array([-1.0]))
  stats = solver.stats()
  assert stats is not None and stats.iter == 1


@pytest.mark.solver("sqp")
def test_sqp_inequality_complementarity_uses_signed_two_sided_multiplier() -> None:
  x = sc.sym("x", 1)
  solver = build_nlp(
    x=x,
    f=-x[0],
    g_ineq=sc.stack([x[0]]),
    l_ineq=np.array([0.0]),
    u_ineq=np.array([1.0]),
    solver="sqp",
    name="sqp_upper_ineq_kkt",
  )
  solve_nlp(solver, np.array([1.0]), np.zeros(0), np.array([1.0]), np.zeros(1))
  stats = solver.stats()
  assert stats is not None and stats.status == sc.ScalySolveStatus.OK and stats.iter == 0


@pytest.mark.solver("sqp")
def test_sqp_continues_with_best_iterate_after_qp_max_iter() -> None:
  # the iteration cap makes PIQP stop just short of its tolerance with a polished
  # iterate; like laopt, the SQP must use it and still converge
  solver = _problem(qp_max_iter=4)
  out = solve_nlp(solver, np.zeros(2), np.zeros(1), np.zeros(1), np.zeros(2), np.array([0.2, 0.8]))
  stats = solver.stats()
  assert stats is not None and stats.status == sc.ScalySolveStatus.OK
  assert stats.native_status == -1  # PIQP_MAX_ITER_REACHED on the last QP
  np.testing.assert_allclose(out["x"], [0.25, 0.75], atol=2e-6)


@pytest.mark.solver("sqp")
def test_sqp_steps_through_a_qp_with_weak_curvature() -> None:
  # PIQP's default eps_dual_inf of 1e-4 calls this subproblem unbounded and returns a unit direction
  @sc.problem("sqp_weak_curvature")
  def weak_curvature(x: sc.Vector1d) -> sc.ProblemSpec[sc.Expr]:
    return sc.ProblemSpec(minimize=0.5e-6 * x[0] ** 2 - x[0], lb=sc.const(0.0))

  solver = sc.solver(weak_curvature, "sqp")
  x, *_ = solver(())
  assert solver.stats().status == sc.ScalySolveStatus.OK
  np.testing.assert_allclose(x, [1e6], rtol=1e-3)


@pytest.mark.solver("sqp")
def test_sqp_max_iter_status() -> None:
  x = sc.sym("x", 1)
  solver = build_nlp(
    x=x,
    f=(x[0] - 2.0) ** 4,
    h_eq=sc.stack([x[0] * x[0] - 1.0]),
    solver="sqp",
    name="sqp_max_iter",
    options={"max_iter": 1, "tol": 1e-12},
  )
  solve_nlp(solver, np.array([0.5]), np.zeros(1), np.zeros(0), np.zeros(1))
  assert solver.stats() is not None and solver.stats().status == sc.ScalySolveStatus.MAX_ITER


@pytest.mark.solver("sqp")
def test_sqp_enforces_coupled_constraints_and_reports_box_multiplier() -> None:
  x = sc.sym("x", 2)
  solver = build_nlp(
    x=x,
    f=0.5 * sc.dot(x - sc.const(np.array([2.0, 0.0])), x - sc.const(np.array([2.0, 0.0]))),
    h_eq=sc.stack([x[0] + x[1] - 1.0]),
    g_ineq=sc.stack([x[0] - x[1]]),
    l_ineq=np.array([-np.inf]),
    u_ineq=np.array([0.0]),
    x_lb=np.zeros(2),
    x_ub=np.ones(2),
    solver="sqp",
    name="sqp_coupled_constraints",
    options={"tol": 1e-8},
  )
  out = solve_nlp(solver, np.array([2.0, -1.0]), np.zeros(1), np.zeros(1), np.zeros(2))
  assert solver.stats().to_solver_status() is not None and solver.stats().to_solver_status().ok
  np.testing.assert_allclose(out["x"], [0.5, 0.5], atol=2e-7)
  np.testing.assert_allclose(out["h_eq"], 0.0, atol=1e-8)
  assert out["g_ineq"][0] <= 1e-8

  y = sc.sym("y", 1)
  bound = build_nlp(
    x=y, f=0.5 * (y[0] - 2.0) ** 2, x_lb=np.array([0.0]), x_ub=np.array([1.0]), solver="sqp", name="sqp_bound", options={"qp_tol": 1e-8}
  )
  bound_out = solve_nlp(bound, np.array([2.0]), np.zeros(0), np.zeros(0), np.zeros(1))
  assert bound.stats().to_solver_status() is not None and bound.stats().to_solver_status().ok
  np.testing.assert_allclose(bound_out["x"], [1.0], atol=1e-8)
  assert bound_out["lam_box"][0] > 0.0


@pytest.mark.solver("sqp")
def test_sqp_does_not_accept_unconverged_unconstrained_iterate() -> None:
  x = sc.sym("x", 1)
  solver = build_nlp(x=x, f=(x[0] - 2.0) ** 4, solver="sqp", name="sqp_unconverged", options={"max_iter": 1, "tol": 1e-12})
  solve_nlp(solver, np.array([0.0]), np.zeros(0), np.zeros(0), np.zeros(1))
  assert solver.stats() is not None and solver.stats().status == sc.ScalySolveStatus.MAX_ITER


@pytest.mark.parametrize(
  "options,match",
  [
    ({"line_search_beta": 1.0}, "line_search_beta"),
    ({"regularization": 0.0}, "regularization"),
    ({"max_iter": True}, "max_iter"),
    ({"globalization": "full"}, "globalization"),
    ({"watchdog": -1}, "watchdog"),
    ({"watchdog": 0}, "only to globalization='l1'"),
    ({"qp": "banded"}, "qp must be 'sparse' or 'dense'"),
  ],
)
def test_sqp_rejects_invalid_options(options: dict[str, str | int | float | bool], match: str) -> None:
  x = sc.sym("x", 1)
  with pytest.raises(ValueError, match=match):
    build_nlp(x=x, f=x[0] ** 2, solver="sqp", name="sqp_invalid_options", options=options)


@pytest.mark.solver("sqp")
def test_same_sqp_wrapper_accepts_casadi_codegen_oracles(monkeypatch: pytest.MonkeyPatch) -> None:
  import casadi as ca

  import scaly_sqp.casadi as adapter
  from scaly_sqp.casadi import build_casadi_external_sqp

  captured = {}
  transformed = []
  render_adapter, transform = adapter._adapter, ca.Function.transform

  def capture(fn, raw_symbol):
    captured[fn.name()] = fn
    return render_adapter(fn, raw_symbol)

  def record_transform(fn, options):
    assert options == {}
    transformed.append(fn.name())
    return transform(fn, options)

  monkeypatch.setattr(adapter, "_adapter", capture)
  monkeypatch.setattr(ca.Function, "transform", record_transform)

  x, p = ca.MX.sym("x", 2), ca.MX.sym("p", 2)
  f = 0.5 * ca.dot(x - p, x - p) + 0.125 * ca.sum1(x - p) ** 2
  g = ca.vertcat(x[0] + x[1] - 1.0)
  lam_f, lam_g = ca.MX.sym("lam_f"), ca.MX.sym("lam_g", 1)
  base = ca.Function("external_fixture_base", [x, p], [f, g])
  grad = ca.Function("external_fixture_grad", [x, p], [ca.gradient(f, x)])
  jac = ca.Function("external_fixture_jac", [x, p], [ca.jacobian(g, x)])
  hess = ca.Function("external_fixture_hess", [x, p, lam_f, lam_g], [ca.hessian(lam_f * f + ca.dot(lam_g, g), x)[0]])
  solver = build_casadi_external_sqp(
    name="external_fixture_sqp",
    base=base,
    grad=grad,
    jac=jac,
    hess=hess,
    n_eq=1,
    n_ineq=0,
    x_lb=np.full(2, -np.inf),
    x_ub=np.full(2, np.inf),
    l_ineq=np.zeros(0),
    u_ineq=np.zeros(0),
  )
  assert set(transformed) == {fn.name() for fn in (base, grad, jac, hess)} | {"external_fixture_sqp_bounds"}
  for fn in (base, grad, jac):
    assert captured[fn.name()].serialize() == transform(fn, {}).serialize()
  pattern = solver_descriptor(as_concrete(solver.function)).hess_sparsity
  assert pattern is not None and pattern.nnz == 3
  assert all(r <= c for r, c in zip(pattern.rows, pattern.cols))
  values = (np.array([0.3, 0.7]), np.array([0.2, 0.8]), 1.7, np.array([0.4]))
  np.testing.assert_allclose(np.asarray(captured[hess.name()](*values)), np.triu(np.asarray(hess(*values))))
  out = solve_nlp(solver, np.zeros(2), np.zeros(1), np.zeros(0), np.zeros(2), np.array([0.2, 0.8]))
  assert solver.stats().to_solver_status() is not None and solver.stats().to_solver_status().ok
  np.testing.assert_allclose(out["x"], [0.2, 0.8], atol=2e-6)


def test_casadi_external_sqp_validates_oracle_and_bound_shapes(monkeypatch: pytest.MonkeyPatch) -> None:
  import casadi as ca

  from scaly_sqp.casadi import build_casadi_external_sqp

  x, p = ca.MX.sym("shape_x", 2), ca.MX.sym("shape_p", 1)
  f = ca.dot(x, x)
  lam_f = ca.MX.sym("shape_lam_f")
  base = ca.Function("shape_base", [x, p], [f])
  grad = ca.Function("shape_grad", [x, p], [ca.gradient(f, x)])
  bad_grad = ca.Function("shape_bad_grad", [x, p], [f])
  hess = ca.Function("shape_hess", [x, p, lam_f], [ca.hessian(lam_f * f, x)[0]])
  with pytest.raises(ValueError, match="shape_bad_grad"):
    build_casadi_external_sqp(
      name="shape_external_sqp",
      base=base,
      grad=bad_grad,
      jac=None,
      hess=hess,
      n_eq=0,
      n_ineq=0,
      x_lb=np.full(2, -np.inf),
      x_ub=np.full(2, np.inf),
      l_ineq=np.zeros(0),
      u_ineq=np.zeros(0),
    )
  with pytest.raises(ValueError, match="x_lb"):
    build_casadi_external_sqp(
      name="shape_external_sqp",
      base=base,
      grad=grad,
      jac=None,
      hess=hess,
      n_eq=0,
      n_ineq=0,
      x_lb=np.zeros(1),
      x_ub=np.full(2, np.inf),
      l_ineq=np.zeros(0),
      u_ineq=np.zeros(0),
    )

  def unexpected_codegen(*args, **kwargs):
    raise AssertionError("invalid options reached C generation")

  monkeypatch.setattr(ca, "CodeGenerator", unexpected_codegen)
  with pytest.raises(ValueError, match="max_iter"):
    build_casadi_external_sqp(
      name="invalid_options_external_sqp",
      base=base,
      grad=grad,
      jac=None,
      hess=hess,
      n_eq=0,
      n_ineq=0,
      x_lb=np.zeros(2),
      x_ub=np.ones(2),
      l_ineq=np.zeros(0),
      u_ineq=np.zeros(0),
      options={"max_iter": True},
    )


@pytest.mark.solver("sqp")
def test_casadi_external_sqp_supports_unconstrained_problem_without_jacobian() -> None:
  import casadi as ca

  from scaly_sqp.casadi import build_casadi_external_sqp

  x, p = ca.MX.sym("free_x", 1), ca.MX.sym("free_p", 1)
  f = 0.5 * (x[0] - p[0]) ** 2
  lam_f = ca.MX.sym("free_lam_f")
  solver = build_casadi_external_sqp(
    name="free_external_sqp",
    base=ca.Function("free_base", [x, p], [f]),
    grad=ca.Function("free_grad", [x, p], [ca.gradient(f, x)]),
    jac=None,
    hess=ca.Function("free_hess", [x, p, lam_f], [ca.hessian(lam_f * f, x)[0]]),
    n_eq=0,
    n_ineq=0,
    x_lb=np.array([-np.inf]),
    x_ub=np.array([np.inf]),
    l_ineq=np.zeros(0),
    u_ineq=np.zeros(0),
    options={"qp_tol": 1e-8},
  )
  out = solve_nlp(solver, np.zeros(1), np.zeros(0), np.zeros(0), np.zeros(1), np.array([0.75]))
  assert solver.stats().to_solver_status() is not None and solver.stats().to_solver_status().ok
  np.testing.assert_allclose(out["x"], [0.75], atol=1e-6)


def test_sqp_uses_the_exact_lagrangian_hessian_by_default() -> None:
  x = sc.sym("x", 2)
  solver = build_nlp(x=x, f=sc.sumsqr(x), h_eq=sc.stack([x[0] * x[1] - 1.0]), solver="sqp", name="test_sqp_default_hessian")
  options = solver_descriptor(as_concrete(solver.function)).runtime_options
  assert next(option.integer for option in options if option.name == b"hessian") == 1
