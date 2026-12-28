"""Correctness tests for the generated ``nlp_sqp`` solver against ``scaly-sqp``, the plugin whose method it reproduces."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import scaly as sc
from scaly.codegen import write_module
from scaly.solvers.generated import nlp_sqp
from scaly.solvers.generated.nlp_sqp import GeneratedSQPSolver
from tests.solvers.problem_helpers import build_nlp

inf = np.inf
_COUNTS = ("status", "native_status", "iter", "qp_iter", "backtracks", "n_eval_f", "n_eval_grad_f", "n_eval_g", "n_eval_jac_g", "n_eval_h")


def _flat(solution: Any) -> np.ndarray:
  parts = solution if isinstance(solution, tuple | list) else (solution,)
  return np.concatenate([np.ravel(np.asarray(part)) for part in parts])


def _counts(solver: Any) -> dict[str, int]:
  return {name: int(getattr(solver.stats(), name)) for name in _COUNTS}


def _generated(problem: Any, **options: Any) -> GeneratedSQPSolver:
  solver = sc.solver(problem, "nlp_sqp", options=options)
  assert isinstance(solver, GeneratedSQPSolver)
  return solver


@sc.problem
def _hs71(x: sc.Vector4d, w: sc.Scalar64) -> sc.ProblemSpec[sc.Expr]:
  return sc.ProblemSpec(
    minimize=w * (x[0] * x[3] * (x[0] + x[1] + x[2]) + x[2]),
    eq=(sc.sumsqr(x) - 40.0,),
    ineq=(sc.bounded(x[0] * x[1] * x[2] * x[3], lo=25.0),),
    lb=sc.const(np.ones(4)),
    ub=sc.const(np.full(4, 5.0)),
  )


_HS71_X0 = np.array([1.0, 5.0, 5.0, 1.0])
_HS71_SOLUTION = np.array([1.0, 4.74299964, 3.82114998, 1.37940829])


def _cartpole(N: int) -> sc.DiscreteOCP:
  """A swing-up with bounded force and track, whose terminal constraint has equal bounds."""
  dt = 2.0 / N

  @sc.function
  def ode(x: sc.Vector4d, u: sc.Vector1d) -> sc.Vector4d:
    s, c = x[1].sin(), x[1].cos()
    den = 1.0 + 0.3 * s * s
    a = (0.3 * s * (0.5 * x[3] * x[3] + 9.81 * c) + u[0]) / den
    b = -(0.15 * x[3] * x[3] * c * s + u[0] * c + 1.3 * 9.81 * s) / (0.5 * den)
    return sc.stack([x[2], x[3], a, b])

  @sc.function
  def step(x: sc.Vector4d, u: sc.Vector1d) -> sc.Vector4d:
    k1 = ode(x, u)
    k2 = ode(x + 0.5 * dt * k1, u)
    k3 = ode(x + 0.5 * dt * k2, u)
    k4 = ode(x + dt * k3, u)
    return x + dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

  @sc.function
  def cost(x: sc.Vector4d, u: sc.Vector1d) -> sc.Scalar64:
    return dt * sc.sumsqr(u) + 1e-3 * dt * sc.sumsqr(x)

  @sc.function
  def end(x: sc.Vector4d) -> sc.Vector4d:
    return x - sc.const(np.array([1.0, np.pi, 0.0, 0.0]))

  return sc.DiscreteOCP(
    N=N,
    dynamics=step,
    stage_cost=cost,
    terminal=sc.StageConstraint(end, lo=0.0, hi=0.0),
    x_bounds=(np.array([-2.0, -inf, -inf, -inf]), np.array([2.0, inf, inf, inf])),
    u_bounds=(-20.0, 20.0),
    name=f"sqp_cartpole{N}",
  )


def _cartpole_guess(ocp: sc.DiscreteOCP) -> Any:
  t = np.linspace(0.0, 1.0, ocp.N + 1)
  return ocp.pack(np.stack([t, np.pi * t, 0 * t, 0 * t], axis=1), 0.0)


@pytest.mark.solver("sqp")
@pytest.mark.parametrize("linear_solver", ["dense", "sparse"])
def test_hs71_takes_the_iterations_of_scaly_sqp(linear_solver: str) -> None:
  native = sc.solver(_hs71, "sqp", options={"qp": linear_solver})
  ref = native(np.array(1.0), x0=_HS71_X0)
  solver = _generated(_hs71, qp_linear_solver=linear_solver)
  got = solver(np.array(1.0), x0=_HS71_X0)

  assert _counts(solver) == _counts(native)
  assert solver.stats().status == sc.ScalySolveStatus.OK
  assert solver.stats().obj == pytest.approx(native.stats().obj, abs=1e-6)
  for mine, theirs in zip(got, ref, strict=True):
    np.testing.assert_allclose(_flat(mine), _flat(theirs), atol=1e-6)


@pytest.mark.solver("sqp")
def test_cartpole_iterates_match_scaly_sqp_when_equal_bounds_stay_inequalities(monkeypatch: pytest.MonkeyPatch) -> None:
  """The plugin never turns equal bounds into equalities. Without that one difference, every step is the same."""
  classify = nlp_sqp.classify_problem_bounds
  monkeypatch.setattr(nlp_sqp, "classify_problem_bounds", lambda problem, **kw: classify(problem, promote_equal_ineq=False, **kw))
  ocp = _cartpole(20)
  options = {"max_iter": 12}
  native = sc.solver(ocp.stage_problem(), "sqp", options=options)
  solver = _generated(ocp.stage_problem(), linear_solver="sparse", **options)
  ref, got = (s(np.zeros(4), x0=_cartpole_guess(ocp)) for s in (native, solver))
  assert _counts(solver) == _counts(native)
  assert solver.stats().backtracks > 0
  np.testing.assert_allclose(_flat(got[0]), _flat(ref[0]), atol=1e-7)


@pytest.mark.solver("sqp")
@pytest.mark.parametrize("linear_solver", ["sparse", "auto"])
def test_cartpole_matches_scaly_sqp(linear_solver: str) -> None:
  ocp = _cartpole(20)
  native = sc.solver(ocp.stage_problem(), "sqp")
  solver = _generated(ocp.stage_problem(), linear_solver=linear_solver)
  ref, got = (s(np.zeros(4), x0=_cartpole_guess(ocp)) for s in (native, solver))
  assert solver.stats().status == native.stats().status == sc.ScalySolveStatus.OK
  assert solver.stats().obj == pytest.approx(native.stats().obj, rel=1e-8)
  np.testing.assert_allclose(_flat(got[0]), _flat(ref[0]), atol=1e-6)
  # The terminal multipliers come from equality rows of the QP, and return to the rows of the inequalities.
  np.testing.assert_allclose(_flat(got[3]), _flat(ref[3]), atol=1e-4)


@pytest.mark.slow
@pytest.mark.solver("ipopt")
def test_long_cartpole_reaches_the_solution_of_ipopt() -> None:
  """IPOPT is the reference because ``scaly-sqp`` stops this solve with ``NUMERICS`` near the solution."""
  ocp = _cartpole(60)
  native = sc.solver(ocp.stage_problem(), "ipopt", options={"tol": 1e-10})
  solver = _generated(ocp.stage_problem(), linear_solver="multistage")
  ref, got = (s(np.zeros(4), x0=_cartpole_guess(ocp)) for s in (native, solver))
  assert solver.stats().status == sc.ScalySolveStatus.OK
  np.testing.assert_allclose(_flat(got[0]), _flat(ref[0]), atol=1e-5)


def test_the_scale_of_the_cost_does_not_change_the_solution() -> None:
  solver = _generated(_hs71)
  for w in (1.0, 1e-3, 1e-6, 1e6):
    x, _, lam_eq, _ = solver(np.array(w), x0=_HS71_X0)
    assert solver.stats().status == sc.ScalySolveStatus.OK, w
    np.testing.assert_allclose(x, _HS71_SOLUTION, atol=5e-6, err_msg=str(w))
    # The objective and the multipliers are those of the cost as given.
    assert solver.stats().obj == pytest.approx(w * 17.0140173, rel=1e-6)
    assert float(lam_eq[0]) == pytest.approx(w * 0.16146857, rel=1e-4)


def test_bounds_that_parameters_move() -> None:
  @sc.problem
  def interval(x: sc.Vector2d, p: sc.Vector2d) -> sc.ProblemSpec[sc.Expr]:
    return sc.ProblemSpec(minimize=(x[0] - 1.0) ** 2 + x[1] ** 2, eq=(x[1:2],), ineq=(sc.bounded(x[0:1], lo=p[0], hi=p[1]),))

  @sc.problem
  def opening(x: sc.Vector2d, p: sc.Scalar64) -> sc.ProblemSpec[sc.Expr]:
    hi = sc.maximum(sc.const(0.0), p - 1.0)
    return sc.ProblemSpec(minimize=(x[0] - 1.0) ** 2 + x[1] ** 2, eq=(x[1:2],), ineq=(sc.bounded(x[0:1], lo=0.0, hi=hi),))

  solver = _generated(opening)
  for p, want in ((3.0, 1.0), (inf, 1.0), (1.0, 0.0)):
    x = solver(np.array(p))[0]
    assert solver.stats().status == sc.ScalySolveStatus.OK
    np.testing.assert_allclose(x, [want, 0.0], atol=2e-6)

  solver = _generated(interval)
  x = solver(np.array([2.0, 5.0]))[0]
  assert solver.stats().status == sc.ScalySolveStatus.OK
  np.testing.assert_allclose(x, [2.0, 0.0], atol=2e-6)
  for crossed in ([2.0, 0.0], [inf, inf], [-inf, -inf]):
    solver(np.array(crossed))
    assert solver.stats().status == sc.ScalySolveStatus.PRIMAL_INFEASIBLE
  solver(np.array([np.nan, 1.0]))
  assert solver.stats().status == sc.ScalySolveStatus.NUMERICS


def _indefinite(solver: str, **options: Any) -> sc.Solver[Any, Any]:
  """Negative curvature with bounds alone, so only the diagonal can be raised."""
  x = sc.sym("x", 2)
  f = 0.5 * x[0] ** 2 + 0.5 * x[1] ** 2 + 2.0 * x[0] * x[1]
  return build_nlp(x=x, f=f, x_lb=np.full(2, -1.0), x_ub=np.ones(2), solver=solver, name="indefinite", options={"tol": 1e-8, **options})


def _saddle(solver: str, **options: Any) -> sc.Solver[Any, Any]:
  """Negative curvature along the constraint, which no weight on ``A^T A`` removes."""
  x = sc.sym("x", 3)
  f = x[0] * x[1] - x[2] ** 2 + 0.1 * x[0] ** 4 + 0.1 * x[1] ** 4 + 0.3 * x[2] ** 4
  h = sc.stack([x.sum() - 1.0 + 0.5 * x[0] * x[2]])
  return build_nlp(x=x, f=f, h_eq=h, x_lb=np.full(3, -3.0), x_ub=np.full(3, 3.0), solver=solver, name="saddle", options=options)


def _impossible(solver: str, **options: Any) -> sc.Solver[Any, Any]:
  x = sc.sym("x", 2)
  return build_nlp(x=x, f=sc.dot(x, x), h_eq=sc.stack([sc.sumsqr(x) + 1.0]), solver=solver, name="impossible", options=options)


@pytest.mark.solver("sqp")
@pytest.mark.parametrize(
  ("build", "x0", "options", "status"),
  [
    (_indefinite, [0.3, -0.2], {}, sc.ScalySolveStatus.OK),
    (_saddle, [0.7, -0.4, 0.3], {}, sc.ScalySolveStatus.OK),
    (_saddle, [0.7, -0.4, 0.3], {"globalization": "l1"}, sc.ScalySolveStatus.OK),
    (_saddle, [0.7, -0.4, 0.3], {"globalization": "l1", "watchdog": 3}, sc.ScalySolveStatus.OK),
    (_impossible, [1.0, 0.5], {}, sc.ScalySolveStatus.NUMERICS),
  ],
  ids=["indefinite", "saddle-filter", "saddle-l1", "saddle-watchdog", "impossible"],
)
def test_convexification_and_globalization_match_scaly_sqp(build: Any, x0: list[float], options: dict[str, Any], status: sc.ScalySolveStatus) -> None:
  native, solver = build("sqp", **options), build("nlp_sqp", **options)
  ref, got = (s((), x0=np.array(x0)) for s in (native, solver))
  assert _counts(solver) == _counts(native)
  assert solver.stats().status == status
  np.testing.assert_allclose(_flat(got[0]), _flat(ref[0]), atol=1e-8)
  for name in ("obj", "primal_viol", "step_inf", "alpha"):
    assert getattr(solver.stats(), name) == pytest.approx(getattr(native.stats(), name), abs=1e-7, rel=1e-7), name
  assert solver.stats().merit_penalty == pytest.approx(native.stats().merit_penalty, abs=1e-5, rel=1e-5)


def test_warm_start_runtime_settings_and_kept_scaling() -> None:
  solver = _generated(_hs71, qp_reuse_scaling=True)
  first = solver(np.array(1.0), x0=_HS71_X0)
  assert solver.stats().status == sc.ScalySolveStatus.OK
  np.testing.assert_allclose(first[0], _HS71_SOLUTION, atol=5e-6)
  solver(np.array(1.0), warm=first)
  assert solver.stats().status == sc.ScalySolveStatus.OK
  assert solver.stats().iter == 0

  runtime = solver.settings.runtime_vector()
  runtime[2] = 2
  solver.solve(np.array(1.0), x0=_HS71_X0, settings=runtime)
  assert (solver.stats().status, solver.stats().iter) == (sc.ScalySolveStatus.MAX_ITER, 2)
  # An unreachable tolerance runs to the compiled cap, whatever limit the call asks for.
  runtime[:3] = 1e-300, 1e-300, 10_000
  solver.solve(np.array(1.0), x0=_HS71_X0, settings=runtime)
  assert solver.stats().status != sc.ScalySolveStatus.OK
  assert solver.stats().iter <= solver.settings.compiled_max_iter

  solver(np.array(1.0), x0=np.array([1.0, np.nan, 5.0, 1.0]))
  assert solver.stats().status == sc.ScalySolveStatus.NUMERICS
  with pytest.raises(TypeError, match="either x0 or warm"):
    solver(np.array(1.0), x0=_HS71_X0, warm=first)

  # A non-finite Lagrangian Hessian must be rejected even when objective fallback runs.
  @sc.problem
  def bad_hess(x: sc.Vector2d, c: sc.Scalar64) -> sc.ProblemSpec[sc.Expr]:
    return sc.ProblemSpec(minimize=0.5 * (x[0] ** 2 + x[1] ** 2), eq=(x[0] + c * (x[1] ** 2) - 1.0,))

  s_bh = _generated(bad_hess, max_iter=5)
  s_bh(np.array(np.inf), x0=np.array([1.0, 0.0]))
  assert s_bh.stats().status == sc.ScalySolveStatus.NUMERICS and s_bh.stats().iter == 0


def test_refused_derivatives_and_options() -> None:
  w = sc.sym("w", ())
  x = _generated(_hs71)(w)[0]
  with pytest.raises(NotImplementedError, match="sc.custom_derivative"):
    sc.jacobian(x, w)
  for options, message in (
    ({"watchdog": 2}, "watchdog"),
    ({"line_search_beta": 1.0}, "line_search_beta"),
    ({"max_iter": 0}, "max_iter"),
    ({"tol": -1.0}, "tol"),
    ({"nonsense": 1}, "unknown option"),
    ({"linear_solver": "magic"}, "linear_solver"),
  ):
    with pytest.raises(ValueError, match=message):
      sc.solver(_hs71, "nlp_sqp", options=options)


def test_c_export_compiles(tmp_path: Path) -> None:
  solver = _generated(_hs71)
  write_module(solver.function, tmp_path)
  source = next(tmp_path.glob("*.c"))
  built = subprocess.run(["cc", "-std=gnu11", "-O1", "-Wall", "-c", source.name, "-o", "out.o"], cwd=tmp_path, capture_output=True, text=True)
  assert built.returncode == 0, built.stderr
