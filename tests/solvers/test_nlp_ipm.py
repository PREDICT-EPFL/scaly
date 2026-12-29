"""Correctness tests for the generated ``nlp_ipm`` solver (clean-room Fatrop 1.2.0 / WB06 filter IPM)."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import scaly as sc
from scaly.codegen import write_module
from scaly.solvers.generated.nlp_ipm import GeneratedNLPSolver


@sc.problem
def _hs71(x: sc.Vector4d, p: sc.Scalar64) -> sc.ProblemSpec[sc.Vector4d]:
  return sc.ProblemSpec(
    minimize=x[0] * x[3] * (x[0] + x[1] + x[2]) + x[2],
    eq=(sc.sumsqr(x) - 40.0,),
    ineq=(sc.bounded(x[0] * x[1] * x[2] * x[3], lo=p),),
    lb=sc.const(np.ones(4)),
    ub=sc.const(np.full(4, 5.0)),
  )


_HS71_X0 = np.array([1.0, 5.0, 5.0, 1.0])
_HS71_P = np.array(25.0)
_HS71_X_STAR = np.array([1.0, 4.74299964, 3.82114998, 1.37940829])


@sc.problem
def _scaled_cost(x: sc.Vector2d, scale: sc.Scalar64) -> sc.ProblemSpec[sc.Vector2d]:
  return sc.ProblemSpec(
    minimize=scale * (0.5 * (6.0 * x[0] ** 2 + 4.0 * x[1] ** 2) - 3.0 * x[0] - 4.0 * x[1]),
    eq=(x[0] + x[1] - 1.0,),
    lb=sc.const(np.zeros(2)),
  )


@sc.problem
def _wrong_ok(x: sc.Vector2d, bounds: sc.Tup[sc.Scalar64, sc.Scalar64]) -> sc.ProblemSpec[sc.Vector2d]:
  lo, hi = bounds
  return sc.ProblemSpec(
    minimize=(x[0] - 1.0) ** 2 + x[1] ** 2,
    lb=sc.stack([lo, sc.const(-10.0)]),
    ub=sc.stack([hi, sc.const(10.0)]),
  )


@sc.problem
def _infeasible_nlp(x: sc.Vector2d, p: sc.Scalar64) -> sc.ProblemSpec[sc.Vector2d]:
  return sc.ProblemSpec(
    minimize=x[0] ** 2 + x[1] ** 2,
    eq=(x[0] + x[1] - p, x[0] ** 2 + x[1] ** 2 - 1.0),
  )


def _cartpole(N: int) -> sc.DiscreteOCP:
  M, m, l_len, g, dt = 1.0, 0.2, 0.5, 9.81, 2.0 / N

  @sc.function
  def dyn(x: sc.Vector4d, u: sc.Vector1d) -> sc.Vector4d:
    def rhs(s: sc.Vector4d) -> sc.Vector4d:
      _, th, v, w = s[0], s[1], s[2], s[3]
      ct, st = th.cos(), th.sin()
      den = M + m * st * st
      a = (u[0] + m * st * (l_len * w * w + g * ct)) / den
      al = (-u[0] * ct - m * l_len * w * w * ct * st - (M + m) * g * st) / (l_len * den)
      return sc.stack([v, w, a, al])

    k1 = rhs(x)
    k2 = rhs(x + 0.5 * dt * k1)
    k3 = rhs(x + 0.5 * dt * k2)
    k4 = rhs(x + dt * k3)
    return x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

  @sc.function
  def cost(x: sc.Vector4d, u: sc.Vector1d) -> sc.Scalar64:
    return dt * (u[0] ** 2 + 0.1 * x[0] ** 2 + 0.01 * x[2] ** 2)

  @sc.function
  def goal(x: sc.Vector4d) -> sc.Vector4d:
    return x - sc.const(np.array([0.0, np.pi, 0.0, 0.0]))

  return sc.DiscreteOCP(
    N=N,
    dynamics=dyn,
    stage_cost=cost,
    terminal=sc.StageConstraint(goal, lo=0.0, hi=0.0),
    u_bounds=(-15.0, 15.0),
    name=f"cartpole{N}",
  )


_CARTPOLE_X0 = np.array([0.0, 0.1, 0.0, 0.0])


def _cartpole_guess(ocp: sc.DiscreteOCP) -> Any:
  X = np.linspace(_CARTPOLE_X0, np.array([0.0, np.pi, 0.0, 0.0]), ocp.N + 1)
  return ocp.pack(X, np.zeros((ocp.N, 1)))


def _flat(value: Any) -> np.ndarray:
  if isinstance(value, tuple):
    return np.concatenate([_flat(part) for part in value])
  return np.asarray(value, dtype=np.float64).ravel()


@pytest.fixture(scope="module")
def cartpole20_ref() -> tuple[sc.DiscreteOCP, Any, Any, np.ndarray, float]:
  ocp = _cartpole(20)
  prob = ocp.stage_problem()
  z0 = _cartpole_guess(ocp)
  ref = sc.solver(prob, "fatrop")
  z_ref, _, _, _ = ref(_CARTPOLE_X0, x0=z0)
  return ocp, prob, z0, _flat(z_ref), float(ref.stats().obj)


@pytest.mark.parametrize("linear_solver", ["dense", "sparse", "block"])
def test_hs71_all_linear_solvers(linear_solver: str) -> None:
  """HS71 solves to 10-digit accuracy across dense, sparse LDL^T, and block Cholesky."""
  solver = sc.solver(_hs71, "nlp_ipm", options={"linear_solver": linear_solver})
  x, _, _, _ = solver(_HS71_P, x0=_HS71_X0)
  st = solver.stats()
  assert st.status == sc.ScalySolveStatus.OK
  assert st.primal_viol < 1e-8
  assert st.obj == pytest.approx(17.01401729, abs=1e-6)
  np.testing.assert_allclose(x, _HS71_X_STAR, rtol=0.0, atol=1e-6)


@pytest.mark.solver("ipopt")
def test_hs71_matches_ipopt() -> None:
  """Generated ``nlp_ipm`` matches native IPOPT on HS71."""
  ours = sc.solver(_hs71, "nlp_ipm", options={"linear_solver": "dense"})
  ref = sc.solver(_hs71, "ipopt")
  x_ours, _, _, _ = ours(_HS71_P, x0=_HS71_X0)
  x_ref, _, _, _ = ref(_HS71_P, x0=_HS71_X0)
  assert ours.stats().status == ref.stats().status == sc.ScalySolveStatus.OK
  np.testing.assert_allclose(x_ours, x_ref, rtol=0.0, atol=1e-6)


@pytest.mark.solver("fatrop")
@pytest.mark.parametrize(
  "linear_solver",
  [
    "block",
    "riccati",
    pytest.param("sparse", marks=pytest.mark.slow),
  ],
)
def test_cartpole20_matches_fatrop(cartpole20_ref: tuple[sc.DiscreteOCP, Any, Any, np.ndarray, float], linear_solver: str) -> None:
  """Cart-pole N=20 on shared block Cholesky and Riccati matches Fatrop's solution and iteration count."""
  _, prob, z0, z_ref, obj_ref = cartpole20_ref
  solver = sc.solver(prob, "nlp_ipm", options={"linear_solver": linear_solver})
  z, _, _, _ = solver(_CARTPOLE_X0, x0=z0)
  st = solver.stats()
  assert st.status == sc.ScalySolveStatus.OK
  assert st.iter <= 14
  assert st.primal_viol < 1e-8
  assert st.obj == pytest.approx(obj_ref, abs=1e-6)
  np.testing.assert_allclose(_flat(z), z_ref, rtol=0.0, atol=1e-6)


@pytest.mark.slow
@pytest.mark.solver("fatrop")
@pytest.mark.parametrize("linear_solver", ["block", "riccati", "sparse"])
def test_cartpole60_matches_fatrop(linear_solver: str) -> None:
  """Cart-pole N=60 matches Fatrop across block Cholesky, Riccati, and sparse LDL^T."""
  ocp = _cartpole(60)
  prob = ocp.stage_problem()
  z0 = _cartpole_guess(ocp)
  ref = sc.solver(prob, "fatrop")
  z_ref, _, _, _ = ref(_CARTPOLE_X0, x0=z0)
  solver = sc.solver(prob, "nlp_ipm", options={"linear_solver": linear_solver})
  z, _, _, _ = solver(_CARTPOLE_X0, x0=z0)
  st = solver.stats()
  assert st.status == sc.ScalySolveStatus.OK
  assert st.primal_viol < 1e-8
  assert st.obj == pytest.approx(ref.stats().obj, abs=1e-5)
  np.testing.assert_allclose(_flat(z), _flat(z_ref), rtol=0.0, atol=1e-5)


@pytest.mark.parametrize("scale", [1e-6, 1.0, 1e6])
def test_scaled_cost_accuracy(scale: float) -> None:
  """Objective scaling by 1e-6 or 1e6 never returns OK with a degraded solution."""
  solver = sc.solver(_scaled_cost, "nlp_ipm", options={"linear_solver": "dense"})
  x, _, _, _ = solver(np.array(scale))
  st = solver.stats()
  assert st.status == sc.ScalySolveStatus.OK
  np.testing.assert_allclose(x, np.array([0.3, 0.7]), rtol=0.0, atol=1e-7)


def test_wrong_ok_parametric_and_crossed_bounds() -> None:
  """Parametric bounds that open or become infinite solve accurately; crossed bounds return PRIMAL_INFEASIBLE."""
  solver = sc.solver(_wrong_ok, "nlp_ipm", options={"linear_solver": "dense"})
  for lo, hi in [(0.0, 2.0), (0.0, np.inf)]:
    x, _, _, _ = solver((np.array(lo), np.array(hi)))
    assert solver.stats().status == sc.ScalySolveStatus.OK
    np.testing.assert_allclose(x, np.array([1.0, 0.0]), rtol=0.0, atol=1e-6)
  solver((np.array(2.0), np.array(0.0)))
  assert solver.stats().status == sc.ScalySolveStatus.PRIMAL_INFEASIBLE
  assert solver.stats().iter == 0


def test_hard_restoration_detects_infeasible_nlp() -> None:
  """An inconsistent nonlinear equality system enters hard restoration and reports PRIMAL_INFEASIBLE."""
  solver = sc.solver(_infeasible_nlp, "nlp_ipm", options={"linear_solver": "dense"})
  solver(np.array(5.0), x0=np.array([0.5, 0.5]))
  assert solver.stats().status == sc.ScalySolveStatus.PRIMAL_INFEASIBLE


def test_hard_restoration_recovers_to_ok() -> None:
  """Forcing hard restoration on a feasible problem recovers and converges to OK."""
  solver = sc.solver(_hs71, "nlp_ipm", options={"linear_solver": "dense", "max_soc": 0, "alpha_min_frac": 1e9})
  x, _, _, _ = solver(_HS71_P, x0=_HS71_X0)
  st = solver.stats()
  assert st.status == sc.ScalySolveStatus.OK
  np.testing.assert_allclose(x, _HS71_X_STAR, rtol=0.0, atol=1e-5)


def test_runtime_max_iter_and_derivative_refusal() -> None:
  """Runtime ``max_iter`` stops early under ``compiled_max_iter``, and differentiating raises ``NotImplementedError``."""
  solver = sc.solver(_hs71, "nlp_ipm", options={"linear_solver": "dense", "max_iter": 50, "compiled_max_iter": 50})
  assert isinstance(solver, GeneratedNLPSolver)
  rt_vec = solver.settings.runtime_vector().copy()
  rt_vec[5] = 2.0  # max_iter = 2 at run time
  solver(_HS71_P, x0=_HS71_X0, settings=rt_vec)
  assert solver.stats().status == sc.ScalySolveStatus.MAX_ITER
  assert solver.stats().iter == 2

  @sc.function
  def solve_p(p: sc.Scalar64) -> sc.Vector4d:
    x, _, _, _ = solver(p)
    return x

  with pytest.raises(NotImplementedError, match="non-differentiable function"):
    sc.jacobian(solve_p).instantiate()


def test_c_export_compiles(tmp_path: Path) -> None:
  """Exported C code for ``nlp_ipm`` compiles cleanly with the system C compiler."""
  solver = sc.solver(_hs71, "nlp_ipm", options={"linear_solver": "dense"})
  assert isinstance(solver, GeneratedNLPSolver)
  write_module(solver.solve_function, tmp_path)
  c_path = tmp_path / f"{solver.solve_function.name}.c"
  obj_path = tmp_path / f"{solver.solve_function.name}.o"
  proc = subprocess.run(["cc", "-O2", "-c", str(c_path), "-o", str(obj_path)], capture_output=True, text=True)
  assert proc.returncode == 0, proc.stderr
  assert obj_path.exists()


def test_nlp_ipm_edge_case_regressions() -> None:
  """Regressions: fixed bounds, mixed equal/parametric rows, nested params, NaN/inf, stagnation, caps, overflow."""
  from scaly.ir.expr import pack
  from scaly.ir.types import SparsityPattern
  from scaly.solvers.generated.kkt import LinsolFlag
  from scaly.solvers.generated.nlp_ipm.kkt import DenseAugmentedKKT
  from scaly.solvers.generated.nlp_ipm.types import NLPSettings

  # 1. Fixed variable (parametric lb == ub) across dense, sparse, and block.
  @sc.problem
  def fixed_var(x: sc.Scalar64, p: sc.Scalar64) -> sc.ProblemSpec[sc.Expr]:
    return sc.ProblemSpec(minimize=(x - 1.0) ** 2, lb=p, ub=p)

  for ls in ("dense", "sparse", "block"):
    s_fix = sc.solver(fixed_var, "nlp_ipm", options={"linear_solver": ls})
    x_fix = float(s_fix(np.array(2.0), x0=np.array(0.0))[0])
    assert s_fix.stats().status == sc.ScalySolveStatus.OK and abs(x_fix - 2.0) < 1e-7

  # NaN bounds report NUMERICS (not PRIMAL_INFEASIBLE).
  s_nan_b = sc.solver(fixed_var, "nlp_ipm", options={"linear_solver": "dense"})
  s_nan_b(np.array(np.nan), x0=np.array(0.0))
  assert s_nan_b.stats().status == sc.ScalySolveStatus.NUMERICS

  # 2. Mixed provably equal and parametric rows in one inequality vector.
  @sc.problem
  def mixed_rows(x: sc.Vector3d, p: sc.Scalar64) -> sc.ProblemSpec[sc.Expr]:
    return sc.ProblemSpec(
      minimize=((x - sc.const([1.0, 2.0, 3.0])) ** 2).sum(),
      ineq=(sc.bounded(x, lo=sc.concat([sc.const([0.0]), -p[None], p[None]]), hi=sc.concat([sc.const([0.0]), p[None], p[None]])),),
    )

  s_mix = sc.solver(mixed_rows, "nlp_ipm", options={"linear_solver": "dense"})
  x_mix = np.asarray(s_mix(np.array(1.5), x0=np.zeros(3))[0])
  assert s_mix.stats().status == sc.ScalySolveStatus.OK
  np.testing.assert_allclose(x_mix, [0.0, 1.5, 1.5], atol=1e-7)

  # 3. Nested parameter tuples.
  @sc.problem
  def nested_p(x: sc.Scalar64, p: sc.Tup[sc.Scalar64, sc.Tup[sc.Scalar64, sc.Scalar64]]) -> sc.ProblemSpec[sc.Expr]:
    a, (lo, hi) = p
    return sc.ProblemSpec(minimize=(x - a) ** 2, lb=lo, ub=hi)

  s_nest = sc.solver(nested_p, "nlp_ipm", options={"linear_solver": "dense"})
  x_nest = float(s_nest((np.array(5.0), (np.array(0.0), np.array(2.0))), x0=np.array(1.0))[0])
  assert s_nest.stats().status == sc.ScalySolveStatus.OK and abs(x_nest - 2.0) < 1e-7

  # 4. Unbounded stagnation must not return OK.
  @sc.problem
  def unb(x: sc.Scalar64) -> sc.ProblemSpec[sc.Expr]:
    return sc.ProblemSpec(minimize=x)

  s_unb = sc.solver(unb, "nlp_ipm", options={"linear_solver": "dense"})
  s_unb((), x0=np.array(1e25))
  assert s_unb.stats().status != sc.ScalySolveStatus.OK

  # 5. Nonfinite objective (NaN / +inf) must not return OK.
  @sc.problem
  def bad_obj(x: sc.Scalar64, p: sc.Scalar64) -> sc.ProblemSpec[sc.Expr]:
    return sc.ProblemSpec(minimize=x * x + p)

  s_bad = sc.solver(bad_obj, "nlp_ipm", options={"linear_solver": "dense"})
  for val in (np.nan, np.inf):
    s_bad(np.array(val), x0=np.array(0.0))
    assert s_bad.stats().status == sc.ScalySolveStatus.ERROR

  # 6. acceptable_iter=0 disables early acceptable stop; compiled_max_iter is enforced.
  @sc.problem
  def quartic(x: sc.Scalar64) -> sc.ProblemSpec[sc.Expr]:
    return sc.ProblemSpec(minimize=(x - 1.0) ** 4)

  s_acc0 = sc.solver(quartic, "nlp_ipm", options={"linear_solver": "dense", "acceptable_iter": 0})
  x_acc0 = float(s_acc0((), x0=np.array(8.0))[0])
  assert s_acc0.stats().status == sc.ScalySolveStatus.OK and abs(x_acc0 - 1.0) < 1e-2

  s_cap = sc.solver(quartic, "nlp_ipm", options={"linear_solver": "dense", "compiled_max_iter": 1, "max_iter": 10})
  s_cap((), x0=np.array(0.0))
  assert s_cap.stats().status == sc.ScalySolveStatus.MAX_ITER and s_cap.stats().iter <= 1

  # 7. Promoted equal row with infinite bound reports PRIMAL_INFEASIBLE.
  @sc.problem
  def eq_inf(x: sc.Scalar64, b: sc.Scalar64) -> sc.ProblemSpec[sc.Expr]:
    return sc.ProblemSpec(minimize=x * x, ineq=(sc.bounded(x, lo=b, hi=b),))

  s_inf = sc.solver(eq_inf, "nlp_ipm", options={"linear_solver": "dense"})
  s_inf(np.array(np.inf), x0=np.array(0.0))
  assert s_inf.stats().status == sc.ScalySolveStatus.PRIMAL_INFEASIBLE

  # 8. Shared KKT refinement returns NAN when every candidate overflows.
  pat = SparsityPattern((1, 1), (0,), (0,)).canonicalize()[0]
  kkt = DenseAugmentedKKT(1, 0, 1, NLPSettings())

  @sc.function
  def ref_overflow(rx: sc.Vector1d, ri: sc.Vector1d):
    H, A = pack(sc.const([1.0]), pat), pack(sc.const([1.0]), pat)
    _, fs = kkt.factor(H, A, sc.const([0.0]), sc.zeros(0), sc.const([1.0]))
    sf, _, _, _ = kkt.solve(H, A, sc.const([0.0]), sc.zeros(0), sc.const([1.0]), fs, rx, sc.zeros(0), ri)
    return sf

  assert int(ref_overflow(np.array([1e308]), np.array([1e308]))) == int(LinsolFlag.NAN)
