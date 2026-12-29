"""Correctness tests for the generated ``qp_ipm`` solver (PIQP 0.7.0 in Scaly)."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Annotated

import numpy as np
import pytest
from scipy import linalg as sla

import scaly as sc
from scaly.codegen import write_module
from scaly.solvers.generated.qp_ipm import GeneratedQPSolver

inf = np.inf


@sc.problem
def _small_qp(x: sc.Vector4d, r: sc.Vector4d) -> sc.ProblemSpec[sc.Expr]:
  Q = sc.const(np.diag([4.0, 2.0, 3.0, 1.0]) + 0.5)
  return sc.ProblemSpec(
    minimize=0.5 * (x @ Q @ x) - r @ x,
    eq=(x.sum() - 1.0,),
    ineq=(sc.bounded(x[0] - 2.0 * x[1] + x[3], lo=-0.5, hi=r[0]), sc.bounded(x[1] + x[2], hi=0.8)),
    lb=sc.const(np.array([0.0, -inf, 0.0, -1.0])),
    ub=sc.const(np.array([inf, 0.6, inf, 1.0])),
  )


_SMALL_QP_PARAM = np.array([1.0, 0.5, 2.0, -0.3])


def _masses(N: int, n: int = 4) -> sc.DiscreteOCP:
  band = -2 * np.eye(n) + np.eye(n, k=1) + np.eye(n, k=-1)
  Ac = np.block([[np.zeros((n, n)), np.eye(n)], [band, np.zeros((n, n))]])
  Bc = np.vstack([np.zeros((n, n)), np.eye(n)])
  E = sla.expm(np.asarray(np.block([[Ac, Bc], [np.zeros((n, 3 * n))]]), dtype=np.float64) * 0.25)
  A, B = E[: 2 * n, : 2 * n], E[: 2 * n, 2 * n :]
  type X = Annotated[sc.VectorXd, 2 * n]
  type U = Annotated[sc.VectorXd, n]

  @sc.function
  def step(x: X, u: U) -> X:
    return sc.const(A) @ x + sc.const(B) @ u

  @sc.function
  def cost(x: X, u: U) -> sc.Scalar64:
    return 2.0 * sc.sumsqr(x) + 0.5 * sc.sumsqr(u)

  @sc.function
  def end(x: X) -> sc.Scalar64:
    return 2.0 * sc.sumsqr(x)

  return sc.DiscreteOCP(N=N, dynamics=step, stage_cost=cost, terminal_cost=end, x_bounds=(-2.5, 2.5), u_bounds=(-1.0, 1.0), name=f"qp_masses{N}")


_MASSES_X0 = np.array([1.5, -1.2, 0.8, -1.7, 0.4, 0.0, -0.6, 0.9])


def _flat(sol) -> np.ndarray:
  parts = sol if isinstance(sol, tuple | list) else (sol,)
  return np.concatenate([np.ravel(np.asarray(part)) for part in parts])


@pytest.mark.solver("piqp")
@pytest.mark.parametrize("linear_solver", ["dense", "sparse"])
def test_qp_ipm_small_qp_matches_piqp(linear_solver: str) -> None:
  ref_solver = sc.solver(_small_qp, "piqp", options={"sparse": linear_solver == "sparse"})
  ref = ref_solver(_SMALL_QP_PARAM)
  ref_stats = ref_solver.stats()

  gen = sc.solver(_small_qp, "qp_ipm", options={"linear_solver": linear_solver})
  got = gen(_SMALL_QP_PARAM)
  got_stats = gen.stats()

  assert got_stats.status == ref_stats.status == sc.ScalySolveStatus.OK
  assert got_stats.iter == ref_stats.iter
  assert got_stats.obj == pytest.approx(ref_stats.obj, rel=1e-7, abs=1e-7)
  np.testing.assert_allclose(_flat(got[0]), _flat(ref[0]), atol=1e-6)
  np.testing.assert_allclose(_flat(got[1]), _flat(ref[1]), atol=1e-5)
  np.testing.assert_allclose(_flat(got[2]), _flat(ref[2]), atol=1e-5)
  np.testing.assert_allclose(_flat(got[3]), _flat(ref[3]), atol=1e-5)


@pytest.mark.solver("piqp")
@pytest.mark.parametrize(
  ("N", "linear_solver"),
  [
    (10, "dense"),
    (10, "sparse"),
    (10, "multistage"),
    pytest.param(40, "sparse", marks=pytest.mark.slow),
    pytest.param(40, "multistage", marks=pytest.mark.slow),
  ],
)
def test_qp_ipm_masses_matches_piqp(N: int, linear_solver: str) -> None:
  prob = _masses(N).stage_problem()
  ref_solver = sc.solver(prob, "piqp", options={"sparse": linear_solver != "dense"})
  ref = ref_solver(_MASSES_X0)
  ref_stats = ref_solver.stats()

  gen = sc.solver(prob, "qp_ipm", options={"linear_solver": linear_solver})
  got = gen(_MASSES_X0)
  got_stats = gen.stats()

  assert got_stats.status == ref_stats.status == sc.ScalySolveStatus.OK
  assert got_stats.iter == ref_stats.iter
  assert got_stats.obj == pytest.approx(ref_stats.obj, rel=1e-7, abs=1e-7)
  np.testing.assert_allclose(_flat(got[0]), _flat(ref[0]), atol=1e-6)


@pytest.mark.solver("piqp")
def test_qp_ipm_partial_updates_match_piqp_reuse() -> None:
  @sc.problem
  def param_qp(x: sc.Vector4d, p: sc.Tup[sc.Scalar64, sc.Vector4d, sc.Scalar64]) -> sc.ProblemSpec[sc.Expr]:
    w, r, rhs = p
    Q = sc.const(np.diag([4.0, 2.0, 3.0, 1.0]) + 0.5)
    return sc.ProblemSpec(
      minimize=0.5 * w * (x @ Q @ x) - r @ x,
      eq=(x.sum() - rhs,),
      ineq=(sc.bounded(x[0] - 2.0 * x[1] + x[3], lo=-0.5, hi=r[0]), sc.bounded(x[1] + x[2], hi=0.8)),
      lb=sc.const(np.array([0.0, -inf, 0.0, -1.0])),
      ub=sc.const(np.array([inf, 0.6, inf, 1.0])),
    )

  p1 = (np.array(1.0), np.array([1.0, 0.5, 2.0, -0.3]), np.array(1.0))
  p2 = (np.array(2.5), np.array([1.2, -0.4, 1.5, 0.2]), np.array(0.8))

  ref = sc.solver(param_qp, "piqp", options={"sparse": True, "preconditioner_reuse_on_update": True})
  ref(p1)
  ref2 = ref(p2)
  ref2_stats = ref.stats()

  gen = sc.solver(param_qp, "qp_ipm", options={"linear_solver": "sparse", "preconditioner_reuse_on_update": True})
  gen(p1)
  got2 = gen(p2)
  got2_stats = gen.stats()

  assert got2_stats.status == ref2_stats.status == sc.ScalySolveStatus.OK
  assert got2_stats.iter == ref2_stats.iter
  np.testing.assert_allclose(_flat(got2[0]), _flat(ref2[0]), atol=1e-6)


def test_qp_ipm_scaled_cost_and_parametric_bounds() -> None:
  @sc.problem
  def scaled(x: sc.Vector4d, w: sc.Scalar64) -> sc.ProblemSpec[sc.Expr]:
    Q = sc.const(np.diag([4.0, 2.0, 3.0, 1.0]) + 0.5)
    r = sc.const(np.array([1.0, 0.5, 2.0, -0.3]))
    return sc.ProblemSpec(
      minimize=w * (0.5 * (x @ Q @ x) - r @ x),
      eq=(x.sum() - 1.0,),
      ineq=(sc.bounded(x[0] - 2.0 * x[1] + x[3], lo=-0.5, hi=1.0), sc.bounded(x[1] + x[2], hi=0.8)),
      lb=sc.const(np.array([0.0, -inf, 0.0, -1.0])),
      ub=sc.const(np.array([inf, 0.6, inf, 1.0])),
    )

  s = sc.solver(scaled, "qp_ipm", options={"linear_solver": "dense"})
  ref = np.asarray(s(np.array(1.0))[0])
  for w in (1e-3, 1e-6, 1e6):
    x = np.asarray(s(np.array(w))[0])
    assert s.stats().status == sc.ScalySolveStatus.OK
    np.testing.assert_allclose(x, ref, atol=1e-6)

  @sc.problem
  def opening(x: sc.Vector2d, p: sc.Scalar64) -> sc.ProblemSpec[sc.Expr]:
    hi = sc.maximum(sc.const(0.0), p - 1.0)
    return sc.ProblemSpec(minimize=(x[0] - 1.0) ** 2 + x[1] ** 2, eq=(x[1:2],), ineq=(sc.bounded(x[0:1], lo=0.0, hi=hi),))

  so = sc.solver(opening, "qp_ipm", options={"linear_solver": "dense"})
  r_open = so(np.array(3.0))
  assert so.stats().status == sc.ScalySolveStatus.OK
  np.testing.assert_allclose(r_open[0], [1.0, 0.0], atol=1e-6)
  # Parameter switches the upper bound to +inf at run time.
  r_inf = so(np.array(inf))
  assert so.stats().status == sc.ScalySolveStatus.OK
  np.testing.assert_allclose(r_inf[0], [1.0, 0.0], atol=1e-6)

  @sc.problem
  def crossed(x: sc.Vector2d, p: sc.Scalar64) -> sc.ProblemSpec[sc.Expr]:
    return sc.ProblemSpec(minimize=(x[0] - 1.0) ** 2 + x[1] ** 2, eq=(x[1:2],), ineq=(sc.bounded(x[0:1], lo=2.0, hi=p),))

  sc_s = sc.solver(crossed, "qp_ipm", options={"linear_solver": "dense"})
  for p in (0.0, -inf):
    sc_s(np.array(p))
    assert sc_s.stats().status == sc.ScalySolveStatus.PRIMAL_INFEASIBLE


def test_qp_ipm_statuses_runtime_limit_and_refused_derivatives() -> None:
  @sc.problem
  def infeasible(x: sc.Vector2d, b: sc.Scalar64) -> sc.ProblemSpec[sc.Expr]:
    return sc.ProblemSpec(minimize=sc.sumsqr(x), eq=(x[0] + x[1] - b,), lb=sc.const(np.array([1.0, 1.0])))

  @sc.problem
  def unbounded(x: sc.Vector2d, c: sc.Vector2d) -> sc.ProblemSpec[sc.Expr]:
    return sc.ProblemSpec(minimize=c @ x, lb=sc.const(np.array([0.0, 0.0])))

  @sc.problem
  def nonlinear(x: sc.Vector2d, p: sc.Scalar64) -> sc.ProblemSpec[sc.Expr]:
    return sc.ProblemSpec(minimize=(x[0] ** 4) + p * x[1] ** 2)

  s_inf = sc.solver(infeasible, "qp_ipm", options={"linear_solver": "dense"})
  s_inf(np.array(0.0))
  assert s_inf.stats().status == sc.ScalySolveStatus.PRIMAL_INFEASIBLE

  s_unb = sc.solver(unbounded, "qp_ipm", options={"linear_solver": "dense"})
  s_unb(np.array([-1.0, -1.0]))
  assert s_unb.stats().status == sc.ScalySolveStatus.DUAL_INFEASIBLE

  with pytest.raises(sc.NotQuadratic):
    sc.solver(nonlinear, "qp_ipm")

  s = sc.solver(_small_qp, "qp_ipm", options={"linear_solver": "dense"})
  assert isinstance(s, GeneratedQPSolver)
  s(_SMALL_QP_PARAM)
  rt_short = s.settings.runtime_vector().copy()
  rt_short[-1] = 2.0
  s.solve(settings=rt_short)
  assert s.stats().status == sc.ScalySolveStatus.MAX_ITER and s.stats().iter == 2

  r_sym = sc.sym("r", 4)
  out_sym = s(r_sym)[0]
  with pytest.raises(NotImplementedError, match="sc.custom_derivative"):
    sc.jvp(out_sym, r_sym, sc.const(np.ones(4)))
  with pytest.raises(NotImplementedError, match="sc.custom_derivative"):
    sc.vjp((out_sym,), (r_sym,), (sc.const(np.ones(4)),))


def test_qp_ipm_c_export_setup_update_solve(tmp_path: Path) -> None:
  """Export ``setup``, updates, and ``solve`` into one C module and run setup -> solve -> update_cost -> solve in C."""

  @sc.problem
  def simple(x: sc.Vector2d, w: sc.Scalar64) -> sc.ProblemSpec[sc.Expr]:
    return sc.ProblemSpec(minimize=0.5 * w * (x[0] ** 2 + 2.0 * x[1] ** 2) - (w + 1.0) * x[0], eq=(x[0] + x[1] - 1.0,))

  s = sc.solver(simple, "qp_ipm", options={"linear_solver": "dense"})
  assert isinstance(s, GeneratedQPSolver)
  x_py1 = np.asarray(s(np.array(1.0))[0])
  s.update_cost(np.array(4.0))
  x_py2 = np.asarray(s.solve()[0])

  module = write_module(s.export_functions(), tmp_path, name="qp")
  assert set(module.workspace_sizes) == {fn.name for fn in s.export_functions()}
  rt_init = ", ".join(repr(float(v)) for v in s.settings.runtime_vector())

  # Run setup -> solve -> update_cost -> solve in C with shared structs, no casts, and a workspace union.
  driver = tmp_path / "main.c"
  driver.write_text(
    f"""\
#include <stdio.h>
#include "qp.h"
int main(void) {{
  static union {{
    simple_qp_ipm_setup_workspace_t setup;
    simple_qp_ipm_update_cost_workspace_t upd;
    simple_qp_ipm_solve_workspace_t solve;
  }} ws;
  static simple_qp_ipm_setup_data_t data;
  simple_qp_ipm_setup_w_t w1 = {{{{ 1.0 }}}};
  simple_qp_ipm_update_cost_w_t w2 = {{{{ 4.0 }}}};
  simple_qp_ipm_solve_settings_t rt = {{{{ {rt_init} }}}};
  simple_qp_ipm_solve_x_t x;
  simple_qp_ipm_solve_lam_x_t lam_x;
  simple_qp_ipm_solve_lam_eq_t lam_eq;
  simple_qp_ipm_solve_lam_ineq_t lam_ineq;
  simple_qp_ipm_solve_status_t st;
  simple_qp_ipm_solve_native_status_t nst;
  simple_qp_ipm_solve_iter_t it;
  simple_qp_ipm_solve_obj_t obj;
  simple_qp_ipm_solve_primal_viol_t viol;
  if (simple_qp_ipm_setup_grouped(&w1, &data, &ws.setup) != SCALY_SUCCESS) return 1;
  if (simple_qp_ipm_solve_grouped(&data, &rt, &x, &lam_x, &lam_eq, &lam_ineq, &st, &nst, &it, &obj, &viol, &ws.solve) != SCALY_SUCCESS) return 2;
  printf("%.12f %.12f %d\\n", x.data[0], x.data[1], st.data[0]);
  if (simple_qp_ipm_update_cost_grouped(&w2, &data.scaling, &data.cost, &ws.upd) != SCALY_SUCCESS) return 3;
  if (simple_qp_ipm_solve_grouped(&data, &rt, &x, &lam_x, &lam_eq, &lam_ineq, &st, &nst, &it, &obj, &viol, &ws.solve) != SCALY_SUCCESS) return 4;
  printf("%.12f %.12f %d\\n", x.data[0], x.data[1], st.data[0]);
  return 0;
}}
"""
  )
  res = subprocess.run(["cc", "-std=gnu11", "-O2", "main.c", "qp.c", "-lm", "-o", "main"], cwd=tmp_path, capture_output=True, text=True)
  assert res.returncode == 0, res.stderr
  run = subprocess.run(["./main"], cwd=tmp_path, capture_output=True, text=True, check=True)
  lines = [line.split() for line in run.stdout.strip().splitlines()]
  assert len(lines) == 2
  x_c1 = np.array([float(lines[0][0]), float(lines[0][1])])
  x_c2 = np.array([float(lines[1][0]), float(lines[1][1])])
  assert int(lines[0][2]) == int(sc.ScalySolveStatus.OK) and int(lines[1][2]) == int(sc.ScalySolveStatus.OK)
  np.testing.assert_allclose(x_c1, x_py1, atol=1e-10)
  np.testing.assert_allclose(x_c2, x_py2, atol=1e-10)
  assert not np.allclose(x_c1, x_c2)


def test_qp_ipm_box_violation_manual_cache_tiny_cost_and_promoted_inf() -> None:
  """Regressions: box violation abs-norm, manual update cache invalidation, tiny-cost history, promoted +inf."""

  # Negative box bound violation must not be dropped by a signed max.
  @sc.problem
  def neg_ub(x: sc.Scalar64) -> sc.ProblemSpec[sc.Expr]:
    return sc.ProblemSpec(minimize=0.5 * x * x, ub=sc.const(-0.001))

  s_ub = sc.solver(neg_ub, "qp_ipm", options={"linear_solver": "dense"})
  x_ub = float(s_ub(())[0])
  assert s_ub.stats().status == sc.ScalySolveStatus.OK
  assert abs(x_ub - (-0.001)) < 1e-8

  # Manual update_cost must invalidate __call__'s cached parameter check.
  @sc.problem
  def track(x: sc.Scalar64, p: sc.Scalar64) -> sc.ProblemSpec[sc.Expr]:
    return sc.ProblemSpec(minimize=(x - p) ** 2)

  s_tr = sc.solver(track, "qp_ipm", options={"linear_solver": "dense"})
  assert isinstance(s_tr, GeneratedQPSolver)
  assert abs(float(s_tr(np.array(1.0))[0]) - 1.0) < 1e-7
  s_tr.update_cost(np.array(3.0))
  assert abs(float(s_tr.solve()[0]) - 3.0) < 1e-7
  assert abs(float(s_tr(np.array(1.0))[0]) - 1.0) < 1e-7

  # Tiny-cost normalization must not depend on previous call magnitude.
  @sc.problem
  def lin(x: sc.Scalar64, p: sc.Scalar64) -> sc.ProblemSpec[sc.Expr]:
    return sc.ProblemSpec(minimize=p * x, lb=sc.const(-1.0), ub=sc.const(1.0))

  s_lin = sc.solver(lin, "qp_ipm", options={"linear_solver": "dense"})
  s_lin(np.array(1.0))
  x_lin = float(s_lin(np.array(-1e-12))[0])
  assert s_lin.stats().status == sc.ScalySolveStatus.OK and abs(x_lin - 1.0) < 1e-7

  # Promoted equal row with infinite bound must report PRIMAL_INFEASIBLE.
  @sc.problem
  def eq_inf(x: sc.Scalar64, b: sc.Scalar64) -> sc.ProblemSpec[sc.Expr]:
    return sc.ProblemSpec(minimize=x * x, ineq=(sc.bounded(x, lo=b, hi=b),))

  s_inf = sc.solver(eq_inf, "qp_ipm", options={"linear_solver": "dense"})
  s_inf(np.array(np.inf))
  assert s_inf.stats().status == sc.ScalySolveStatus.PRIMAL_INFEASIBLE

  # Finite KKT factorization with overflowing RHS must propagate solve failure into NUMERICS.
  @sc.problem
  def huge_rhs(x: sc.Vector2d, r: sc.Vector2d) -> sc.ProblemSpec[sc.Expr]:
    return sc.ProblemSpec(minimize=0.5e-10 * (x[0] ** 2 + x[1] ** 2) + sc.dot(r, x))

  s_ovf = sc.solver(huge_rhs, "qp_ipm", options={"linear_solver": "dense", "tiny_cost_threshold": 0.0, "preconditioner_iter": 0})
  s_ovf(np.array([1e308, 1e308]))
  assert s_ovf.stats().status == sc.ScalySolveStatus.NUMERICS
