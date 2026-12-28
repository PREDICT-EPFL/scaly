"""The SQP loop of ``nlp_sqp``: ``scaly-sqp``'s method, one ``qp_ipm`` solve per iteration, written in Scaly control flow."""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace
from typing import Any, NamedTuple

from ....ir.expr import Expr, equal, gather, maximum, minimum, not_equal, to_dense, values as stored_values, where
from ....ir.types import dtypes
from ...stats import ScalySolveStatus
from ..bounds import bound_inputs, check_bounds_runtime
from ..common import Layout, all_finite, branch, const_int, get_fields, index, inf_norm, loop, on_rows, zeros
from ..qp_ipm import _objects, _restore, _select_rows_matrix, setup, solve_impl, update
from ..qp_ipm.data import QPBackend, SolverVars
from ..qp_ipm.types import Result, Status
from .convexify import Convexifier
from .globalization import Point, Search, initial_state
from .oracles import SQP_INF, Bounds, Oracles, complementarity, largest, primal_residual, stationarity
from .types import RuntimeSQPSettings, SQPSettings

_RUNNING = -1
_INT_STATS = ("status", "native_status", "iter", "qp_iter", "backtracks", "n_eval_f", "n_eval_grad_f", "n_eval_h")
_FLOAT_STATS = ("obj", "primal_viol", "step_inf", "alpha", "merit_penalty")
STATS = _INT_STATS + _FLOAT_STATS

# What ``qp_reuse_scaling`` keeps from the first QP: the equilibration, and the factor of its cost.
_SCALING = {"problem": ("x_b_scaling", "cost_boost"), "preconditioner": ("c", "c_inv", "delta", "delta_inv", "delta_b", "delta_b_inv")}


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
    form = (lambda M: M) if self.backend.problem.stores_pattern else to_dense
    data: dict[str, Any] = {"P": form(P), "c": c}
    if eq.size:
      assert jac is not None
      data |= {"A": form(_select_rows_matrix(jac, eq, is_sparse=True)), "b": gather(bounds.g_lb - g, index(eq))}
    if ineq.size:
      assert jac is not None
      data["G"] = form(_select_rows_matrix(jac, ineq, is_sparse=True))
    g_lb, g_ub = (gather(side - g, index(ineq)) if ineq.size else zeros(0) for side in (bounds.g_lb, bounds.g_ub))
    return data | bound_inputs(cls, bounds.x_lb - x, bounds.x_ub - x, g_lb, g_ub, inf_threshold=SQP_INF)

  def initial_scaling(self) -> dict[str, Expr]:
    """Placeholders for the scaling the first iteration computes, or nothing when every iteration computes its own."""
    if not self.reuse_scaling:
      return {}
    problem, preconditioner = self.backend.problem(), self.backend.preconditioner()
    problem.resize(self.oracles.n, self.oracles.eq_rows.size, self.oracles.ineq_rows.size)
    preconditioner.init(problem)
    return get_fields(SimpleNamespace(problem=problem, preconditioner=preconditioner), _SCALING)

  def _updated(self, data: dict[str, Any], first: Expr, scaling: dict[str, Expr]) -> tuple[SimpleNamespace, dict[str, Expr]]:
    """The QP's data under the scaling of the first iteration, which that iteration computes with ``setup``."""
    given = {name: value for name, value in data.items() if isinstance(value, Expr)}
    fixed = {name: value for name, value in data.items() if name not in given}

    def compute(values: dict[str, Expr]) -> dict[str, Expr]:
      return get_fields(_objects(*setup(**fixed, **{name: values[name] for name in given}, settings=self.settings, backend=self.backend)), _SCALING)

    keep = lambda values: {name: values[name] for name in scaling}  # noqa: E731
    scaling = branch(first, {**given, **scaling}, if_false=keep, if_true=compute, outputs=Layout.of(scaling), name="qp_scaling")
    template = setup(**data, settings=self.settings, backend=self.backend)[0]
    objects = _restore(self.backend, template, scaling)
    reuse = dataclasses.replace(self.settings, preconditioner_reuse_on_update=True)
    update(objects.problem, objects.preconditioner, objects.kkt_system, objects.kkt, **data, settings=reuse)
    return objects, scaling

  def solve(
    self, data: dict[str, Any], valid: Expr, first: Expr, scaling: dict[str, Expr], runtime: RuntimeSQPSettings
  ) -> tuple[QPStep, dict[str, Expr]]:
    """Solve the QP, which reports ``NUMERICS`` without factoring when its data is not ``valid``."""
    data = {**data, "bounds_nan": ~valid}
    if self.reuse_scaling:
      objects, scaling = self._updated(data, first, scaling)
    else:
      objects = _objects(*setup(**data, settings=self.settings, backend=self.backend))
    result, variables = Result(), SolverVars()
    result.resize(*objects.problem.variable_sizes())
    variables.resize(objects.problem)
    status = solve_impl(
      objects.problem, result, variables, objects.preconditioner, objects.kkt_system, objects.kkt, self.settings, runtime=runtime.qp()
    )
    rows = self.oracles.n_g
    lam_g = on_rows(result.y, self.oracles.eq_rows, rows)
    for z, sign in ((result.z_u, 1.0), (result.z_l, -1.0)):
      if z.size:
        lam_g = lam_g + sign * on_rows(z, self.oracles.ineq_rows, rows)
    return QPStep(result.x, result.z_bu - result.z_bl, lam_g, status, result.info.iter), scaling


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
  state = {"x": x0, "lam_box": lam_box0 * scale, "lam_g": lam_g0 * scale}
  state |= dict.fromkeys(_INT_STATS, const_int(0)) | dict.fromkeys(_FLOAT_STATS, zero)
  state |= {"status": status, "native_status": const_int(Status.SOLVED)}
  state |= initial_state(oracles, settings) | subproblem.initial_scaling()
  fixed = oracles.fixed(leaves, bounds) | {"cost_scale": scale}
  fixed |= {f"runtime_{name}": value for name, value in runtime._asdict().items()}

  def iterate(st: dict[str, Expr], pr: dict[str, Expr]) -> dict[str, Expr]:
    return _iterate(oracles, settings, subproblem, st, pr)

  last = loop(lambda st, _: equal(st["status"], _RUNNING), iterate, state, fixed, settings.compiled_max_iter + 1, "sqp")
  return Solution(last["x"], last["lam_box"] / scale, last["lam_g"] / scale, {name: last[name] for name in STATS})


def _finite(*parts: Expr | None) -> Expr:
  """Whether every entry of vectors, scalars and sparse matrices is finite."""
  return all_finite(*(part if part.type.pattern is None else stored_values(part) for part in parts if part is not None and part.size))


def _cost_scale(oracles: Oracles, settings: SQPSettings, x: Expr, leaves: tuple[Expr, ...]) -> Expr:
  """One, or for a cost that is tiny at the start the factor that brings its largest first or second derivative to one."""
  if settings.tiny_cost_threshold <= 0.0:
    return Expr.const(1.0)
  size = largest(oracles.grad(x, leaves), oracles.hess(x, leaves, Expr.const(1.0), zeros(oracles.n_g)))
  tiny = (size > 0.0) & (size < settings.tiny_cost_threshold)
  return where(tiny, 1.0 / where(tiny, size, 1.0), 1.0)


def _iterate(oracles: Oracles, settings: SQPSettings, subproblem: Subproblem, st: dict[str, Expr], pr: dict[str, Expr]) -> dict[str, Expr]:
  """Evaluate the problem at the iterate, stop if it is optimal, and otherwise take one step."""
  (leaves, bounds), runtime = oracles.unpack(pr), _runtime(pr)
  x, scale = st["x"], pr["cost_scale"]
  f, g = oracles.base(x, leaves)
  grad, jac = oracles.grad(x, leaves) * scale, oracles.jac(x, leaves)
  finite = _finite(f, g, grad, jac)
  primal = primal_residual(x, g, bounds)
  first_ineq = oracles.cls.n_eq_orig
  slackness = maximum(
    complementarity(x, st["lam_box"], bounds.x_lb, bounds.x_ub),
    complementarity(g[first_ineq:], st["lam_g"][first_ineq:], bounds.g_lb[first_ineq:], bounds.g_ub[first_ineq:]),
  )
  dual = maximum(slackness, stationarity(grad, jac, st["lam_box"], st["lam_g"]))
  optimal = (primal <= runtime.tol) & (dual <= runtime.dual_tol)
  last = st["iter"] >= minimum(runtime.max_iter, const_int(settings.compiled_max_iter))
  status = where(last, const_int(ScalySolveStatus.MAX_ITER), const_int(_RUNNING))
  status = where(optimal, const_int(ScalySolveStatus.OK), status)
  status = where(finite, status, const_int(ScalySolveStatus.NUMERICS))
  one = const_int(1)
  st = {
    **st,
    "status": status,
    "obj": f,
    "primal_viol": where(finite, primal, st["primal_viol"]),
    "n_eval_f": st["n_eval_f"] + one,
    "n_eval_grad_f": st["n_eval_grad_f"] + one,
  }

  evaluated = {"f": f * scale, "g": g, "grad": grad} | ({} if jac is None else {"jac": jac})
  keep = lambda values: {name: values[name] for name in st}  # noqa: E731
  step = lambda values: _step(oracles, settings, subproblem, values, tuple(st))  # noqa: E731
  return branch(equal(status, _RUNNING), {**st, **pr, **evaluated}, if_false=keep, if_true=step, outputs=Layout.of(st), name="sqp_step")


def _runtime(values: dict[str, Expr]) -> RuntimeSQPSettings:
  return RuntimeSQPSettings(**{name: values[f"runtime_{name}"] for name in RuntimeSQPSettings._fields})


def _step(oracles: Oracles, settings: SQPSettings, subproblem: Subproblem, v: dict[str, Expr], names: tuple[str, ...]) -> dict[str, Expr]:
  """Convexify, solve the QP, globalize, and move the iterate."""
  leaves, bounds = oracles.unpack(v)
  x, g, grad, jac = v["x"], v["g"], v["grad"], v.get("jac")

  P, finite, objective_evals = _qp_hessian(oracles, settings, v, leaves, jac)
  data = subproblem.data(P, grad, jac, x, g, bounds)
  scaling = {name: v[name] for name in subproblem.initial_scaling()}
  qp, scaling = subproblem.solve(data, finite, equal(v["iter"], 0), scaling, _runtime(v))
  # As in scaly-sqp, the point of a QP that did not converge still goes to the globalization, which judges it.
  usable = finite & not_equal(qp.status, const_int(Status.NUMERICS)) & _finite(qp.x, qp.lam_box, qp.lam_g)

  point = Point(x, v["lam_box"], v["lam_g"], v["f"], g, grad, qp.x, qp.lam_box, qp.lam_g)
  search = Search(oracles, settings, oracles.fixed(leaves, bounds), v["cost_scale"], usable)
  trials, memory = search.run(point, {name: v[name] for name in initial_state(oracles, settings)})
  accepted, alpha, start = usable & trials.accepted, trials.alpha, trials.point
  advance = lambda old, change: where(accepted, old + alpha * change, old)  # noqa: E731
  return {
    **{name: v[name] for name in names},
    **memory,
    **scaling,
    "x": advance(start.x, start.step),
    "lam_box": advance(start.lam_box, start.qp_lam_box - start.lam_box),
    "lam_g": advance(start.lam_g, start.qp_lam_g - start.lam_g),
    "status": where(accepted, const_int(_RUNNING), const_int(ScalySolveStatus.NUMERICS)),
    "native_status": qp.status,
    "iter": v["iter"] + accepted.cast(dtypes.int32),
    "qp_iter": v["qp_iter"] + qp.iter,
    "backtracks": v["backtracks"] + trials.backtracks,
    "n_eval_f": v["n_eval_f"] + trials.evaluations,
    "n_eval_h": v["n_eval_h"] + const_int(1) + objective_evals,
    "step_inf": inf_norm(qp.x),
    "alpha": where(accepted, alpha, v["alpha"]),
    "merit_penalty": trials.penalty,
  }


def _qp_hessian(oracles: Oracles, settings: SQPSettings, v: dict[str, Expr], leaves: tuple[Expr, ...], jac: Expr | None) -> tuple[Expr, Expr, Expr]:
  """The convexified Hessian, whether what it was built from is finite, and how many more Hessians that took.

  When curvature normal to the equality constraints does not suffice, the constraints' curvature is
  dropped and the objective's Hessian is shifted on its diagonal.
  """
  scale, exact, eq = v["cost_scale"], settings.hessian == "exact", oracles.eq_rows
  hess = oracles.hess(v["x"], leaves, scale, v["lam_g"] if exact else zeros(oracles.n_g))
  A = _select_rows_matrix(jac, eq, is_sparse=True) if jac is not None and eq.size else None
  convexifier = Convexifier.of(hess, A, settings.regularization)
  if A is None:
    return convexifier.on_diagonal(hess), _finite(hess), const_int(0)
  P, shift = convexifier(hess, A)
  if not exact:
    return P, _finite(hess), const_int(0)

  def from_objective(values: dict[str, Expr]) -> dict[str, Expr]:
    params = tuple(values[f"param{i}"] for i in range(len(leaves)))
    objective = oracles.hess(values["x"], params, values["cost_scale"], zeros(oracles.n_g))
    return {"P": convexifier.on_diagonal(objective), "finite": values["finite"] & _finite(objective)}

  operands = {"x": v["x"], "cost_scale": scale, "P": P, "finite": _finite(hess)} | {f"param{i}": leaf for i, leaf in enumerate(leaves)}
  outputs = {name: operands[name] for name in ("P", "finite")}
  keep = lambda values: {name: values[name] for name in outputs}  # noqa: E731
  indefinite = shift > 0.0
  chosen = branch(indefinite, operands, if_false=keep, if_true=from_objective, outputs=Layout.of(outputs), name="objective_hessian")
  return chosen["P"], chosen["finite"], indefinite.cast(dtypes.int32)
