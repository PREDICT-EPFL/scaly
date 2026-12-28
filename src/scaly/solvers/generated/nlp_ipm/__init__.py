"""``nlp_ipm``: clean-room filter interior-point NLP solver reproducing Fatrop 1.2.0 / IPOPT (WB06 & F23).

Implemented strictly from Wächter & Biegler (2006), Vanroye et al. (2023), and Fatrop 1.2.0's
BSD-2 helpers (Copyright (c) 2024 Lander Vanroye, KU Leuven; BSD-2 License), without any EPL code.
Supports ``dense``, ``sparse`` (``sc.linalg.analyze`` LDL^T), ``block`` (shared ``MultistageKKT``
block Cholesky with iterative refinement), and ``riccati`` linear solvers.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import numpy as np

from ....function.concrete import ConcreteFunction, CustomRules
from ....function.model import Function
from ....function.spec import _Leaf, _Tuple
from ....ir.expr import Expr, concat, index_set
from ....ir.types import TensorType
from ...model import solver_signature
from ...problem import Problem
from ...stats import SolverStats
from ..common import F64, I32, fresh_names, index, make_solver_stats, zeros, zeros_for_spec
from .iteration import solve_nlp_ipm
from .kkt import AugmentedKKT, BlockAugmentedKKT, DenseAugmentedKKT, SparseAugmentedKKT
from .oracles import NLPOracles
from .types import LinsolFlag, NLPSettings, RuntimeNLPSettings

_LINEAR_SOLVERS = frozenset({"auto", "dense", "sparse", "block", "multistage", "block_sparse", "riccati"})


def _select_linear_solver(problem: Problem[Any, Any], options: dict[str, Any]) -> str:
  choice = options.pop("linear_solver", None) or options.pop("kkt_solver", None) or "auto"
  if choice not in _LINEAR_SOLVERS:
    raise ValueError(f"nlp_ipm: linear_solver must be one of {sorted(_LINEAR_SOLVERS)}, got {choice!r}")
  if choice == "auto":
    if problem.stage_layout is not None or problem.stage_functions is not None:
      return "block"
    return "dense" if problem._nlp.x.size <= 40 else "sparse"
  if choice == "multistage":
    return "block"
  return str(choice)


def _parse_settings(options: dict[str, Any]) -> NLPSettings:
  valid = {f.name for f in dataclasses.fields(NLPSettings)}
  if unknown := sorted(set(options) - valid):
    raise ValueError(f"nlp_ipm: unknown option {unknown[0]!r}; valid options are {sorted(valid | {'linear_solver', 'kkt_solver'})}")
  return NLPSettings(**options)


def _unstack_vars(vec: Expr, shapes: tuple[tuple[int, ...], ...]) -> list[Expr]:
  ends = np.cumsum([math.prod(shape) for shape in shapes])
  return [vec[int(end) - math.prod(shape) : int(end)].reshape(shape) for end, shape in zip(ends, shapes, strict=True)]


def _unpack_multipliers(
  lam_box: Expr,
  lam_e: Expr,
  lam_i: Expr,
  n_eq_orig: int,
  n_ineq_orig: int,
  eq_from_ineq: np.ndarray,
  ineq_kept: np.ndarray,
) -> tuple[Expr, Expr, Expr]:
  lam_eq = lam_e[:n_eq_orig] if n_eq_orig > 0 else zeros(0)
  if n_ineq_orig == 0:
    return lam_box, lam_eq, zeros(0)
  if eq_from_ineq.size == 0:
    return lam_box, lam_eq, lam_i
  lam_ineq = zeros(n_ineq_orig)
  if ineq_kept.size > 0:
    lam_ineq = index_set(lam_ineq, index(ineq_kept), lam_i)
  lam_ineq = index_set(lam_ineq, index(eq_from_ineq), lam_e[n_eq_orig:])
  return lam_box, lam_eq, lam_ineq


def _build_kkt(linear_solver: str, oracles: NLPOracles, settings: NLPSettings) -> AugmentedKKT:
  if linear_solver == "dense":
    return DenseAugmentedKKT(oracles.n, oracles.m_e, oracles.m_i, settings)
  if linear_solver == "sparse":
    return SparseAugmentedKKT(oracles.n, oracles.m_e, oracles.m_i, oracles.hess_pat, oracles.a_all_pat, settings)
  if linear_solver in ("block", "block_sparse"):
    return BlockAugmentedKKT(
      oracles.n,
      oracles.m_e,
      oracles.m_i,
      oracles.hess_pat,
      oracles.a_all_pat,
      settings,
      sparse_data=(linear_solver == "block_sparse"),
    )
  if linear_solver == "riccati":
    from ...stages import detect_stage_layout
    from ..kkt.riccati import RiccatiAugmentedKKT

    layout = oracles.problem.stage_layout
    if layout is None:
      from ....ir.types import SparsityPattern

      h_sp = SparsityPattern(oracles.hess_pat.shape, oracles.hess_pat.rows, oracles.hess_pat.cols)
      layout = detect_stage_layout(oracles.nlp.jac_sparsity, h_sp, oracles.n_eq_orig)
    cls = oracles.bounds_cls
    orig_to_all: dict[int, int] = {r: r for r in range(oracles.n_eq_orig)}
    for j, orig_i in enumerate(cls.eq_from_ineq.tolist()):
      orig_to_all[oracles.n_eq_orig + int(orig_i)] = oracles.n_eq_orig + j
    for j, orig_i in enumerate(cls.ineq_kept.tolist()):
      orig_to_all[oracles.n_eq_orig + int(orig_i)] = oracles.m_e + j
    return RiccatiAugmentedKKT(
      n=oracles.n,
      m_e=oracles.m_e,
      m_i=oracles.m_i,
      hess_pat=oracles.hess_pat,
      a_all_pat=oracles.a_all_pat,
      orig_to_all=orig_to_all,
      layout=layout,
      cholesky_delta=settings.cholesky_delta,
      it_ref_max_iter=settings.it_ref_max_iter,
      it_ref_tol=settings.it_ref_tol,
    )
  raise ValueError(f"nlp_ipm: unsupported linear_solver {linear_solver!r}")


class GeneratedNLPSolver:
  """Typed ``nlp_ipm`` solver built for an ``sc.Problem``, compatible with ``sc.Solver``.

  Supports runtime tolerances and ``max_iter`` under ``compiled_max_iter``, ``x0`` / ``warm``
  initial guesses, ``stats()``, and C export via ``.function`` / ``.solve_function``.
  """

  def __init__(
    self,
    *,
    problem: Problem[Any, Any],
    linear_solver: str,
    settings: NLPSettings,
    function: Function[Any, Any],
    solve_function: Function[Any, Any],
  ) -> None:
    self._problem = problem
    self._linear_solver = linear_solver
    self.settings = settings
    self.function = function
    self.solve_function = solve_function
    self._last_stats: SolverStats | None = None
    self._rt_vec = settings.runtime_vector()

  def __call__(
    self,
    params: Any,
    /,
    *,
    x0: Any = None,
    warm: Any = None,
    settings: np.ndarray | None = None,
  ) -> Any:
    if x0 is not None and warm is not None:
      raise TypeError("pass either x0 or warm, not both")
    parts = self.function.instantiate().input_spec
    assert isinstance(parts, _Tuple)
    symbolic = parts.parts[4].is_symbolic(params)
    if symbolic:
      if warm is None:
        warm = (zeros_for_spec(parts.parts[0], True) if x0 is None else x0, *(zeros_for_spec(p, True) for p in parts.parts[1:4]))
      return self.function(*warm, params)

    x_init = warm[0] if warm is not None else (zeros_for_spec(parts.parts[0], False) if x0 is None else x0)
    rt = self._rt_vec if settings is None else np.asarray(settings, dtype=np.float64)
    out = self.solve_function(x_init, params, rt)
    solution, diag = out[0], out[1]
    status_code, iters, obj, primal_viol, step_inf, alpha, backtracks = diag
    self._last_stats = make_solver_stats(
      status=int(status_code),
      native_status=int(status_code),
      iter=int(iters),
      obj=float(obj),
      primal_viol=float(primal_viol),
      step_inf=float(step_inf),
      alpha=float(alpha),
      backtracks=int(backtracks),
    )
    return solution

  def stats(self) -> SolverStats:
    if self._last_stats is None:
      raise RuntimeError("solver has not been called numerically yet")
    return self._last_stats


def build_nlp_ipm(problem: Problem[Any, Any], *, name: str, options: dict[str, Any] | None = None) -> GeneratedNLPSolver:
  """Build a generated ``nlp_ipm`` (Fatrop 1.2.0 / WB06 filter IPM) solver for ``problem``."""
  opts = dict(options or {})
  linear_solver = _select_linear_solver(problem, opts)
  settings = _parse_settings(opts)

  oracles = NLPOracles(problem)
  kkt = _build_kkt(linear_solver, oracles, settings)

  sig_in, sig_out = solver_signature(problem.vars, problem.params, problem.n_eq, problem.n_ineq)
  rt_spec = _Leaf("settings", TensorType((len(RuntimeNLPSettings._fields),), F64, diff=False))
  solve_in_spec = _Tuple((problem.vars, problem.params, rt_spec))
  diag_spec = _Tuple(
    (
      _Leaf("status", TensorType((), I32, diff=False)),
      _Leaf("iter", TensorType((), I32, diff=False)),
      _Leaf("obj", TensorType((), F64, diff=False)),
      _Leaf("primal_viol", TensorType((), F64, diff=False)),
      _Leaf("step_inf", TensorType((), F64, diff=False)),
      _Leaf("alpha", TensorType((), F64, diff=False)),
      _Leaf("backtracks", TensorType((), I32, diff=False)),
    )
  )

  with fresh_names():
    s_syms = tuple(solve_in_spec.flatten_symbolic(solve_in_spec.symbols(diff=False), f"{name}_solve"))
    n_var_leaves = problem.vars.size
    x0_leaves = s_syms[:n_var_leaves]
    param_leaves = s_syms[n_var_leaves:-1]
    rt_vec = s_syms[-1]
    x0_vec = concat([leaf.ravel() for leaf in x0_leaves]) if n_var_leaves > 1 else x0_leaves[0].ravel()
    params_tree = problem.params.unflatten(param_leaves)

    res = solve_nlp_ipm(oracles, kkt, x0_vec, params_tree, settings, RuntimeNLPSettings.from_vector(rt_vec))
    lam_box, lam_eq, lam_ineq = _unpack_multipliers(
      res["lam_box"],
      res["lam_e"],
      res["lam_i"],
      oracles.n_eq_orig,
      oracles.n_ineq_orig,
      oracles.bounds_cls.eq_from_ineq,
      oracles.bounds_cls.ineq_kept,
    )
    sol_leaves = (*_unstack_vars(res["x"], problem.vars.shapes), *_unstack_vars(lam_box, problem.vars.shapes), lam_eq, lam_ineq)
    diag_leaves = (
      res["status"],
      res["iter"],
      res["obj"],
      res["primal_viol"],
      res["step_inf"],
      res["alpha"],
      res["backtracks"],
    )
    solve_cf = ConcreteFunction.build(f"{name}_solve", solve_in_spec, s_syms, _Tuple((sig_out, diag_spec)), (*sol_leaves, *diag_leaves))
    solve_cf = dataclasses.replace(solve_cf, rules=CustomRules(refuse_derivative=True))
    solve_fn = Function._from_instance(solve_cf)

    # Combined 5-in/4-out SolverFunction compatible with sc.Solver.function
    comb_syms = tuple(sig_in.flatten_symbolic(sig_in.symbols(), name))
    n_param_leaves = problem.params.size
    comb_x0 = sig_in.parts[0].unflatten(comb_syms[:n_var_leaves])
    comb_params = sig_in.parts[4].unflatten(comb_syms[len(comb_syms) - n_param_leaves :])
    comb_sol, _ = solve_fn(comb_x0, comb_params, Expr.const(settings.runtime_vector()))
    comb_out_leaves = tuple(sig_out.flatten_symbolic(comb_sol, f"{name}_out"))
    comb_cf = ConcreteFunction.build(name, sig_in, comb_syms, sig_out, comb_out_leaves)
    comb_cf = dataclasses.replace(comb_cf, rules=CustomRules(refuse_derivative=True))
    combined_fn = Function._from_instance(comb_cf)

  return GeneratedNLPSolver(
    problem=problem,
    linear_solver=linear_solver,
    settings=settings,
    function=combined_fn,
    solve_function=solve_fn,
  )


__all__ = [
  "GeneratedNLPSolver",
  "LinsolFlag",
  "NLPSettings",
  "RuntimeNLPSettings",
  "build_nlp_ipm",
]
