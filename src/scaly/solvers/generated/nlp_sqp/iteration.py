"""The SQP loop of ``nlp_sqp``: ``scaly-sqp``'s method, one ``qp_ipm`` solve per iteration, written in Scaly control flow."""

from __future__ import annotations

import dataclasses
from typing import Any, NamedTuple

from ....function.sugar import cond, while_loop
from ....ir.expr import Expr, all_finite, equal, gather, maximum, minimum, norm_inf, not_equal, to_dense, where, zeros
from ....ir.types import dtypes
from ...stats import ScalySolveStatus
from ..bounds import bound_inputs, check_bounds_runtime
from ..common import const_int, index, on_rows
from ..qp_ipm import _select_rows_matrix, setup, solve_impl, update_cost_part, update_eq_part, update_ineq_part
from ..qp_ipm.data import QPBackend
from ..qp_ipm.preconditioner import initial_scaling
from ..qp_ipm.types import QPData, Scaling, Status
from .convexify import Convexifier
from .globalization import Point, Search, initial_state
from .oracles import SQP_INF, Bounds, Oracles, complementarity, largest, primal_residual, stationarity
from .types import RuntimeSQPSettings, SQPSettings

_RUNNING = -1
_INT_STATS = ("status", "native_status", "iter", "qp_iter", "backtracks", "n_eval_f", "n_eval_grad_f", "n_eval_h")
_FLOAT_STATS = ("obj", "primal_viol", "step_inf", "alpha", "merit_penalty")
STATS = _INT_STATS + _FLOAT_STATS


class Solution(NamedTuple):
  x: Expr
  lam_box: Expr
  lam_g: Expr
  stats: dict[str, Expr]


class QPStep(NamedTuple):
  """The QP's minimizer and multipliers, ``lam_g`` in the rows of ``g``."""

  x: Expr
  lam_box: Expr
  lam_g: Expr
  status: Expr
  iter: Expr


class Subproblem:
  """The QP of one iteration: how ``qp_ipm`` is set up, or updated under the scaling it kept, and solved."""

  def __init__(self, oracles: Oracles, settings: SQPSettings, backend: QPBackend) -> None:
    self.oracles, self.settings, self.backend = oracles, settings.qp(), backend
    self.reuse_scaling = settings.qp_reuse_scaling

  def data(self, P: Expr, c: Expr, jac: Expr | None, x: Expr, g: Expr, bounds: Bounds) -> dict[str, Any]:
    cls, eq, ineq = self.oracles.cls, self.oracles.eq_rows, self.oracles.ineq_rows
    form = (lambda M: M) if self.backend.is_sparse else to_dense
    data: dict[str, Any] = {"P": form(P), "c": c}
    if eq.size:
      assert jac is not None
      data |= {"A": form(_select_rows_matrix(jac, eq, is_sparse=True)), "b": gather(bounds.g_lb - g, index(eq))}
    if ineq.size:
      assert jac is not None
      data["G"] = form(_select_rows_matrix(jac, ineq, is_sparse=True))
    g_lb, g_ub = (gather(side - g, index(ineq)) if ineq.size else zeros(0) for side in (bounds.g_lb, bounds.g_ub))
    return data | bound_inputs(cls, bounds.x_lb - x, bounds.x_ub - x, g_lb, g_ub, inf_threshold=SQP_INF)

  def initial_scaling(self) -> Scaling:
    """Unit scaling placeholder overwritten on the first SQP iteration when ``qp_reuse_scaling`` is enabled."""
    return initial_scaling(self.oracles.n, int(self.oracles.eq_rows.size), int(self.oracles.ineq_rows.size))

  def solve(self, data: dict[str, Any], valid: Expr, first: Expr, scaling: Scaling, runtime: RuntimeSQPSettings) -> tuple[QPStep, Scaling]:
    """Solve the QP, which reports ``NUMERICS`` without factoring when its data is not ``valid``."""
    raw: dict[str, Any] = {**data, "bounds_nan": ~valid}
    if self.reuse_scaling:
      form, _ = setup(**raw, settings=dataclasses.replace(self.settings, preconditioner_iter=0), backend=self.backend)
      scaling = cond(first, (lambda: scaling, lambda: setup(**raw, settings=self.settings, backend=self.backend)[1].scaling))
      qp_data = QPData(
        cost=update_cost_part(form, scaling, raw["P"], raw["c"]),
        eq=update_eq_part(form, scaling, raw.get("A"), raw.get("b")),
        ineq=update_ineq_part(
          form,
          scaling,
          raw.get("G"),
          raw.get("h_l"),
          raw.get("h_u"),
          raw.get("x_l"),
          raw.get("x_u"),
          h_l_mask=raw.get("h_l_mask"),
          h_u_mask=raw.get("h_u_mask"),
          x_l_mask=raw.get("x_l_mask"),
          x_u_mask=raw.get("x_u_mask"),
          bounds_crossed=raw.get("bounds_crossed"),
          bounds_nan=raw.get("bounds_nan"),
        ),
        scaling=scaling,
      )
    else:
      form, qp_data = setup(**raw, settings=self.settings, backend=self.backend)
    res = solve_impl(form, qp_data, self.settings, runtime=runtime.qp())
    v = res.variables
    rows = self.oracles.n_g
    lam_g = on_rows(v.y, self.oracles.eq_rows, rows)
    for z, sign in ((v.z_u, 1.0), (v.z_l, -1.0)):
      if z.size:
        lam_g = lam_g + sign * on_rows(z, self.oracles.ineq_rows, rows)
    return QPStep(v.x, v.z_bu - v.z_bl, lam_g, res.info.status, res.info.iter), scaling


def solve(
  oracles: Oracles,
  settings: SQPSettings,
  backend: QPBackend,
  runtime: RuntimeSQPSettings,
  start: tuple[Expr, Expr, Expr],
  leaves: tuple[Expr, ...],
) -> Solution:
  """Run the SQP method from ``start``, the point and its multipliers ``(x, lam_box, lam_g)``.

  The statuses are those of ``scaly-sqp``, except that crossed bounds report ``PRIMAL_INFEASIBLE``.
  """
  subproblem = Subproblem(oracles, settings, backend)
  x0, lam_box0, lam_g0 = start
  bounds = oracles.bounds(leaves)
  has_nan, crossed = check_bounds_runtime(bounds.x_lb, bounds.x_ub, bounds.g_lb, bounds.g_ub, inf_threshold=SQP_INF)
  status = where(crossed, const_int(ScalySolveStatus.PRIMAL_INFEASIBLE), const_int(_RUNNING))
  status = where(has_nan | ~_finite(x0, lam_box0, lam_g0), const_int(ScalySolveStatus.NUMERICS), status)
  x0 = maximum(bounds.x_lb, minimum(bounds.x_ub, x0))
  scale = _cost_scale(oracles, settings, x0, leaves)

  zero = Expr.const(0.0)
  i0 = const_int(0)
  mem0 = initial_state(oracles, settings)
  mem_keys = tuple(mem0)

  class _SQPState(NamedTuple):
    x: Expr
    lam_box: Expr
    lam_g: Expr
    status: Expr
    native_status: Expr
    iter: Expr
    qp_iter: Expr
    backtracks: Expr
    n_eval_f: Expr
    n_eval_grad_f: Expr
    n_eval_h: Expr
    obj: Expr
    primal_viol: Expr
    step_inf: Expr
    alpha: Expr
    merit_penalty: Expr
    memory: tuple[Expr, ...]
    scaling: Scaling

  init_state = _SQPState(
    x=x0,
    lam_box=lam_box0 * scale,
    lam_g=lam_g0 * scale,
    status=status,
    native_status=Expr.const(Status.SOLVED),
    iter=i0,
    qp_iter=i0,
    backtracks=i0,
    n_eval_f=i0,
    n_eval_grad_f=i0,
    n_eval_h=i0,
    obj=zero,
    primal_viol=zero,
    step_inf=zero,
    alpha=zero,
    merit_penalty=zero,
    memory=tuple(mem0[k] for k in mem_keys),
    scaling=subproblem.initial_scaling(),
  )

  def iterate(st: _SQPState) -> _SQPState:
    f, g = oracles.base(st.x, leaves)
    grad, jac = oracles.grad(st.x, leaves) * scale, oracles.jac(st.x, leaves)
    finite = all_finite(f, g, grad, *(() if jac is None else (jac,)))
    primal = primal_residual(st.x, g, bounds)
    first_ineq = oracles.cls.n_eq_orig
    slackness = maximum(
      complementarity(st.x, st.lam_box, bounds.x_lb, bounds.x_ub),
      complementarity(g[first_ineq:], st.lam_g[first_ineq:], bounds.g_lb[first_ineq:], bounds.g_ub[first_ineq:]),
    )
    dual = maximum(slackness, stationarity(grad, jac, st.lam_box, st.lam_g))
    optimal = (primal <= runtime.tol) & (dual <= runtime.dual_tol)
    last = st.iter >= minimum(runtime.max_iter, const_int(settings.compiled_max_iter))
    new_status = where(last, ScalySolveStatus.MAX_ITER, const_int(_RUNNING))
    new_status = where(optimal, ScalySolveStatus.OK, new_status)
    new_status = where(finite, new_status, ScalySolveStatus.NUMERICS)
    one = const_int(1)
    st1 = st._replace(
      status=new_status,
      obj=f,
      primal_viol=where(finite, primal, st.primal_viol),
      n_eval_f=st.n_eval_f + one,
      n_eval_grad_f=st.n_eval_grad_f + one,
    )

    def take_step() -> _SQPState:
      P, h_finite, obj_evals = _qp_hessian(oracles, settings, st1.x, st1.lam_g, scale, leaves, jac)
      qp_raw = subproblem.data(P, grad, jac, st1.x, g, bounds)
      qp, new_scaling = subproblem.solve(qp_raw, h_finite, equal(st1.iter, 0), st1.scaling, runtime)
      usable = h_finite & not_equal(qp.status, Status.NUMERICS) & all_finite(qp.x, qp.lam_box, qp.lam_g)

      point = Point(st1.x, st1.lam_box, st1.lam_g, f * scale, g, grad, qp.x, qp.lam_box, qp.lam_g)
      search = Search(oracles, settings, oracles.fixed(leaves, bounds), scale, usable)
      trials, memory_dict = search.run(point, dict(zip(mem_keys, st1.memory, strict=True)))
      accepted, alpha, start = usable & trials.accepted, trials.alpha, trials.point
      advance = lambda old, change: where(accepted, old + alpha * change, old)  # noqa: E731
      return st1._replace(
        x=advance(start.x, start.step),
        lam_box=advance(start.lam_box, start.qp_lam_box - start.lam_box),
        lam_g=advance(start.lam_g, start.qp_lam_g - start.lam_g),
        status=where(accepted, const_int(_RUNNING), ScalySolveStatus.NUMERICS),
        native_status=qp.status,
        iter=st1.iter + accepted.cast(dtypes.int32),
        qp_iter=st1.qp_iter + qp.iter,
        backtracks=st1.backtracks + trials.backtracks,
        n_eval_f=st1.n_eval_f + trials.evaluations,
        n_eval_h=st1.n_eval_h + one + obj_evals,
        step_inf=norm_inf(qp.x),
        alpha=where(accepted, alpha, st1.alpha),
        merit_penalty=trials.penalty,
        memory=tuple(memory_dict[k] for k in mem_keys),
        scaling=new_scaling,
      )

    return cond(equal(new_status, _RUNNING), (lambda: st1, take_step))

  last, _ = while_loop(lambda st: equal(st.status, _RUNNING), iterate, init_state, max_iter=settings.compiled_max_iter + 1)
  return Solution(last.x, last.lam_box / scale, last.lam_g / scale, {name: getattr(last, name) for name in STATS})


def _finite(*parts: Expr | None) -> Expr:
  """Whether every entry of vectors, scalars and sparse matrices is finite."""
  return all_finite(*(part for part in parts if part is not None))


def _cost_scale(oracles: Oracles, settings: SQPSettings, x: Expr, leaves: tuple[Expr, ...]) -> Expr:
  """One, or for a cost that is tiny at the start the factor that brings its largest first or second derivative to one."""
  if settings.tiny_cost_threshold <= 0.0:
    return Expr.const(1.0)
  size = largest(oracles.grad(x, leaves), oracles.hess(x, leaves, Expr.const(1.0), zeros(oracles.n_g)))
  tiny = (size > 0.0) & (size < settings.tiny_cost_threshold)
  return where(tiny, 1.0 / where(tiny, size, 1.0), 1.0)


def _qp_hessian(
  oracles: Oracles, settings: SQPSettings, x: Expr, lam_g: Expr, scale: Expr, leaves: tuple[Expr, ...], jac: Expr | None
) -> tuple[Expr, Expr, Expr]:
  """The convexified Hessian, whether what it was built from is finite, and how many more Hessians that took.

  When curvature normal to the equality constraints does not suffice, the constraints' curvature is
  dropped and the objective's Hessian is shifted on its diagonal.
  """
  exact, eq = settings.hessian == "exact", oracles.eq_rows
  hess = oracles.hess(x, leaves, scale, lam_g if exact else zeros(oracles.n_g))
  A = _select_rows_matrix(jac, eq, is_sparse=True) if jac is not None and eq.size else None
  convexifier = Convexifier.of(hess, A, settings.regularization)
  if A is None:
    return convexifier.on_diagonal(hess), _finite(hess), const_int(0)
  P, shift = convexifier(hess, A)
  if not exact:
    return P, _finite(hess), const_int(0)

  h_finite = _finite(hess)

  def from_objective() -> tuple[Expr, Expr]:
    objective = oracles.hess(x, leaves, scale, zeros(oracles.n_g))
    return convexifier.on_diagonal(objective), h_finite & _finite(objective)

  indefinite = shift > 0.0
  chosen_P, chosen_fin = cond(indefinite, (lambda: (P, h_finite), from_objective))
  return chosen_P, chosen_fin, indefinite.cast(dtypes.int32)
