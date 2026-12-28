"""``nlp_sqp``: the laOPT sequential quadratic programming method of ``plugins/scaly-sqp``, generated in Scaly with ``qp_ipm`` inside.

It reproduces that plugin's method and defaults. Each iteration makes the Lagrangian Hessian positive
definite, solves the QP with ``qp_ipm`` (PIQP 0.7.0), and accepts a step with a filter or with an l1
merit function and its watchdog. Like the plugin, it has no second-order correction and no feasibility
restoration. It differs on purpose in three places: crossed bounds report ``PRIMAL_INFEASIBLE``, bounds that are
provably equal become equalities of the QP, and a tiny cost is scaled up before the absolute tolerances apply.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np

from ....function.concrete import ConcreteFunction, CustomRules
from ....function.model import Function
from ....function.spec import _Leaf, _Tuple
from ....ir.expr import Expr, concat
from ....ir.types import TensorType
from ...model import SolverFunction, solver_signature
from ...problem import Problem
from ...stats import SolverStats
from ..bounds import classify_problem_bounds
from ..common import F64, I32, fresh_names, make_solver_stats, zeros_for_spec
from ..qp_ipm import _select_backend, _unstack_vars
from .iteration import STATS, _INT_STATS, solve
from .oracles import SQP_INF, Oracles
from .types import RuntimeSQPSettings, SQPSettings


class GeneratedSQPSolver:
  """An ``nlp_sqp`` solver for one ``sc.Problem``, called like ``sc.Solver``.

  ``function`` is the plain Function with the signature every solver has. ``solve_function`` also takes the
  run-time settings and returns the statistics.
  """

  def __init__(
    self, *, problem: Problem[Any, Any], settings: SQPSettings, function: SolverFunction[Any, Any], solve_function: Function[Any, Any]
  ) -> None:
    self._problem = problem
    self.settings = settings
    self.function = function
    self.solve_function = solve_function
    self._last_stats: SolverStats | None = None

  def __call__(self, params: Any, /, *, x0: Any = None, warm: Any = None) -> Any:
    """Solve for ``params`` from ``warm``, or from ``x0`` and zero multipliers, or from zero."""
    return self.solve(params, x0=x0, warm=warm)

  def solve(self, params: Any, /, *, x0: Any = None, warm: Any = None, settings: np.ndarray | None = None) -> Any:
    """Solve with other run-time settings than those given at construction, in the order of ``SQPSettings.runtime_vector``."""
    if x0 is not None and warm is not None:
      raise TypeError("pass either x0 or warm, not both")
    spec = self.function.instantiate().input_spec
    assert isinstance(spec, _Tuple)
    symbolic = spec.parts[4].is_symbolic(params)
    if warm is None:
      warm = (zeros_for_spec(spec.parts[0], symbolic) if x0 is None else x0, *(zeros_for_spec(part, symbolic) for part in spec.parts[1:4]))
    if symbolic:
      if settings is not None:
        raise TypeError("run-time settings apply to a numerical call. Call solve_function in a symbolic graph")
      return self.function(*warm, params)
    vector = self.settings.runtime_vector() if settings is None else np.asarray(settings, dtype=np.float64)
    solution, stats = self.solve_function(tuple(warm), params, vector)
    named = {name: value.item() for name, value in zip(STATS, stats, strict=True)}
    n_g = self._problem.n_eq + self._problem.n_ineq
    self._last_stats = make_solver_stats(**named, n_eval_g=named["n_eval_f"] if n_g else 0, n_eval_jac_g=named["n_eval_grad_f"] if n_g else 0)
    return solution

  def stats(self) -> SolverStats:
    """The statistics of the latest numerical call."""
    if self._last_stats is None:
      raise RuntimeError("solver has not been called numerically yet")
    return self._last_stats


def build_nlp_sqp(problem: Problem[Any, Any], *, name: str, options: dict[str, Any] | None = None) -> GeneratedSQPSolver:
  """Build a generated ``nlp_sqp`` solver for ``problem``. ``linear_solver`` chooses the QP's, as for ``qp_ipm``."""
  opts = dict(options or {})
  if "qp_linear_solver" in opts:
    opts["linear_solver"] = opts.pop("qp_linear_solver")
  backend = _select_backend(problem, opts)
  valid = {field.name for field in dataclasses.fields(SQPSettings)}
  if unknown := sorted(set(opts) - valid):
    raise ValueError(f"nlp_sqp: unknown option {unknown[0]!r}; valid options are {sorted(valid | {'linear_solver', 'qp_linear_solver'})}")
  settings = SQPSettings(**opts)
  oracles = Oracles(problem, classify_problem_bounds(problem, inf_threshold=SQP_INF))

  sig_in, sig_out = solver_signature(problem.vars, problem.params, problem.n_eq, problem.n_ineq)
  runtime_spec = _Leaf("settings", TensorType((len(RuntimeSQPSettings._fields),), F64, diff=False))
  solve_in = _Tuple((_Tuple(sig_in.parts[:4]), problem.params, runtime_spec))
  stats_spec = _Tuple(tuple(_Leaf(stat, TensorType((), I32 if stat in _INT_STATS else F64, diff=False)) for stat in STATS))
  refuse = CustomRules(refuse_derivative=True)

  with fresh_names():
    symbols = tuple(solve_in.flatten_symbolic(solve_in.symbols(diff=False), f"{name}_solve"))
    n_vars, n_params = problem.vars.size, len(problem._param_symbols)
    stacked = lambda leaves: concat([leaf.reshape((leaf.size,)) for leaf in leaves])  # noqa: E731
    start = (stacked(symbols[:n_vars]), stacked(symbols[n_vars : 2 * n_vars]), stacked(symbols[2 * n_vars : 2 * n_vars + 2]))
    leaves, runtime = symbols[2 * n_vars + 2 : 2 * n_vars + 2 + n_params], RuntimeSQPSettings.from_vector(symbols[-1])
    found = solve(oracles, settings, backend, runtime, start, leaves)
    solution = (
      *_unstack_vars(found.x, problem.vars.shapes),
      *_unstack_vars(found.lam_box, problem.vars.shapes),
      found.lam_g[: problem.n_eq],
      found.lam_g[problem.n_eq :],
    )
    outputs = (*solution, *(found.stats[stat] for stat in STATS))
    concrete = ConcreteFunction.build(f"{name}_solve", solve_in, symbols, _Tuple((sig_out, stats_spec)), outputs)
    solve_function = Function._from_instance(dataclasses.replace(concrete, rules=refuse))

    symbols = tuple(sig_in.flatten_symbolic(sig_in.symbols(), name))
    *warm, params = sig_in.unflatten(symbols)
    solved, _ = solve_function(tuple(warm), params, Expr.const(settings.runtime_vector()))
    concrete = ConcreteFunction.build(name, sig_in, symbols, sig_out, tuple(sig_out.flatten_symbolic(solved, name)))
    function = Function._from_instance(dataclasses.replace(concrete, rules=refuse))

  return GeneratedSQPSolver(problem=problem, settings=settings, function=function, solve_function=solve_function)


__all__ = ["GeneratedSQPSolver", "RuntimeSQPSettings", "SQPSettings", "build_nlp_sqp"]
