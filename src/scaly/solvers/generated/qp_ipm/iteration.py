"""PIQP 0.7.0 proximal interior-point iteration (adapted from ``solver.tpp``, Copyright (c) 2023, EPFL, BSD-2)."""

from __future__ import annotations

import copy
import dataclasses
from collections.abc import Callable
from typing import Annotated, Any, NamedTuple

import numpy as np

from ....function.annotated import DenseTensor
from ....function.model import Function
from ....function.sugar import while_loop as sc_while_loop
from ....ir.expr import Expr, broadcast_to, concat, dot, equal, gather, index_add, index_set, not_equal, where
from ....ir.types import TensorType
from ..common import (
  BOOL,
  INF,
  Layout,
  all_true,
  any_true,
  at_rows,
  branch,
  const_bool,
  const_int,
  declare,
  get_fields,
  index,
  inf_norm,
  masked_min,
  named,
  nested,
  on_rows,
  set_fields,
  set_head,
  std_max,
  std_min,
  zeros,
)
from ..kkt import KKT
from .data import QPProblem, SolverVars
from .kkt_system import KKTSystem
from .preconditioner import RuizEquilibration
from .types import BasicVariables, Info, QPSettings, Result, RuntimeQPSettings, Status, Variables


def _masked(vec: Expr, mask: Expr | None) -> Expr:
  return vec if mask is None else vec * mask


def _active_count(problem: QPProblem) -> Expr:
  if not problem.has_runtime_masks:
    return Expr.const(float(problem.n_h_l + problem.n_h_u + problem.n_x_l + problem.n_x_u))
  total = Expr.const(0.0)
  for n_b, mask in (
    (problem.n_h_l, problem.h_l_mask),
    (problem.n_h_u, problem.h_u_mask),
    (problem.n_x_l, problem.x_l_mask),
    (problem.n_x_u, problem.x_u_mask),
  ):
    if n_b > 0:
      total = total + (Expr.const(float(n_b)) if mask is None else mask.sum())
  return std_max(total, 1.0)


def solve(
  problem: QPProblem,
  result: Result,
  solver_vars: SolverVars,
  preconditioner: RuizEquilibration,
  kkt_system: KKTSystem,
  kkt: KKT,
  settings: QPSettings,
  runtime: RuntimeQPSettings | None = None,
) -> Expr:
  """Run PIQP 0.7.0's proximal interior-point method and return the PIQP ``Status`` code (int32)."""
  rt = RuntimeQPSettings.from_settings(settings) if runtime is None else runtime

  result.info = Info(
    status=const_int(Status.UNSOLVED),
    iter=const_int(0),
    reg_limit=Expr.const(settings.reg_lower_limit),
    factor_retries=const_int(0),
    no_primal_update=const_int(0),
    no_dual_update=const_int(0),
    mu=Expr.const(0.0),
    primal_step=Expr.const(0.0),
    dual_step=Expr.const(0.0),
    rho=Expr.const(settings.rho_init),
    delta=Expr.const(settings.delta_init),
    primal_res=Expr.const(0.0),
    dual_res=Expr.const(0.0),
    sigma=Expr.const(0.0),
    primal_res_reg=Expr.const(0.0),
    primal_res_reg_rel=Expr.const(0.0),
    dual_res_reg=Expr.const(0.0),
    dual_res_reg_rel=Expr.const(0.0),
    primal_prox_inf=Expr.const(0.0),
    dual_prox_inf=Expr.const(0.0),
    primal_res_rel=Expr.const(0.0),
    dual_res_rel=Expr.const(0.0),
    prev_primal_res=Expr.const(0.0),
    prev_dual_res=Expr.const(0.0),
    primal_obj=Expr.const(0.0),
    dual_obj=Expr.const(0.0),
    duality_gap=Expr.const(0.0),
    duality_gap_rel=Expr.const(0.0),
  )
  info = result.info

  result.s_l = result.z_l = Expr.const(np.ones(problem.n_h_l))
  result.s_u = result.z_u = Expr.const(np.ones(problem.n_h_u))
  result.s_bl = result.z_bl = Expr.const(np.ones(problem.n_x_l))
  result.s_bu = result.z_bu = Expr.const(np.ones(problem.n_x_u))

  solver_vars.enable_iterative_refinement = const_bool(settings.iterative_refinement_always_enabled)

  # Check invalid/crossed bounds before factoring. When static and valid, constant-folds away completely.
  info.status = where(problem.bounds_crossed, const_int(Status.PRIMAL_INFEASIBLE), info.status)
  info.status = where(problem.bounds_nan, const_int(Status.NUMERICS), info.status)

  state = _SolverState(
    problem,
    result,
    result.info,
    solver_vars,
    solver_vars.res_nr,
    solver_vars.res,
    solver_vars.step,
    solver_vars.prox_vars,
    solver_vars.delta_vars,
    preconditioner,
    kkt_system,
    kkt,
    rt,
  )

  def start_solve(st: _SolverState) -> None:
    _factorize(st, settings)
    _return_if(equal(st.info.status, const_int(Status.NUMERICS)), st, lambda s: _initial_point(s, settings), "first_factorization")

  _return_if(not_equal(info.status, const_int(Status.UNSOLVED)), state, start_solve, "bounds_valid")

  carry_layout = Layout.of(get_fields(state, _carry_fields(state)), "carry_")
  params_layout = Layout.of(get_fields(state, _params_fields(state)), "param_")

  def keep_iterating(carry: Any, params: Any) -> Expr:
    fields = carry_layout.unpack(carry)
    p = params_layout.unpack(params)
    return (fields["info__iter"] < p["runtime__max_iter"]) & equal(fields["info__status"], const_int(Status.UNSOLVED))

  def iteration(carry: Any, params: Any) -> Any:
    iter_state = _copy_with(state, {**carry_layout.unpack(carry), **params_layout.unpack(params)})
    info_it = iter_state.info

    solved = _is_solved(info_it, settings, iter_state.runtime)

    def unsolved(st: _SolverState) -> None:
      _update_residuals_r(st.problem, st.result, st.solver_vars, st.preconditioner)
      _keep_if(st.info.iter > 0, st, lambda s: _check_infeasibility(s, settings))

    _run_if(~solved, iter_state, unsolved, "unsolved")

    def rest_of_iteration(st: _SolverState) -> None:
      prob, res_v, inf = st.problem, st.result, st.info
      move_dual_center, move_primal_center = _prox_moves(inf)
      _run_if(move_dual_center | move_primal_center, st, _move_prox_centers, "prox_moved")

      inf.iter = inf.iter + const_int(1)

      res_v.z_l, shifted_l = _shift_from_boundary(res_v.z_l, np.arange(prob.n_h_l), per_entry=True)
      res_v.z_u, shifted_u = _shift_from_boundary(res_v.z_u, np.arange(prob.n_h_u), per_entry=True)
      res_v.z_bl, shifted_bl = _shift_from_boundary(res_v.z_bl, np.arange(prob.n_x_l), per_entry=False)
      res_v.z_bu, shifted_bu = _shift_from_boundary(res_v.z_bu, np.arange(prob.n_x_u), per_entry=False)
      inf.mu = where(shifted_l | shifted_u | shifted_bl | shifted_bu, _calculate_mu(prob, res_v), inf.mu)

      _avoid_local_minimum(inf, settings)
      _factorize(st, settings)
      _return_if(equal(inf.status, const_int(Status.NUMERICS)), st, lambda s: _pred_corr_step(s, settings), "numerics")

    _return_if(not_equal(info_it.status, const_int(Status.UNSOLVED)), iter_state, rest_of_iteration, "returned")
    return carry_layout.pack(get_fields(iter_state, _carry_fields(iter_state)))

  loop_inputs = (carry_layout.annotation(), params_layout.annotation())
  cond = Function.build(keep_iterating, loop_inputs, Annotated[DenseTensor, TensorType((), BOOL), "go"], "keep_iterating")
  body = Function.build(iteration, loop_inputs, loop_inputs[0], "iteration")
  first_carry = carry_layout.pack(get_fields(state, _carry_fields(state)))
  params = params_layout.pack(get_fields(state, _params_fields(state)))
  (last_carry,), _ = sc_while_loop(cond, body, (first_carry,), max_iter=settings.compiled_max_iter, params=(params,))
  set_fields(state, carry_layout.unpack(last_carry))

  info.status = where(equal(info.status, const_int(Status.UNSOLVED)), const_int(Status.MAX_ITER_REACHED), info.status)

  preconditioner.unscale_results(problem, result)
  # Undo tiny-cost normalization on duals and reported objective/residuals (exact no-op when cost_boost == 1.0).
  inv_boost = 1.0 / problem.cost_boost
  result.y = result.y * inv_boost
  result.z_l = result.z_l * inv_boost
  result.z_u = result.z_u * inv_boost
  result.z_bl = result.z_bl * inv_boost
  result.z_bu = result.z_bu * inv_boost
  info.primal_obj = info.primal_obj * inv_boost
  info.dual_obj = info.dual_obj * inv_boost
  info.duality_gap = info.duality_gap * inv_boost
  info.dual_res = info.dual_res * inv_boost

  _restore_dual(problem, result)
  return info.status


_VARIABLES = ("x", "y", "z_l", "z_u", "z_bl", "z_bu")
_SLACKS = ("s_l", "s_u", "s_bl", "s_bu")


def _carry_fields(state: _SolverState) -> dict[str, tuple[str, ...]]:
  return {
    "result": _VARIABLES + _SLACKS,
    "info": tuple(field.name for field in dataclasses.fields(Info)),
    "res_nr": _VARIABLES,
    "res": _VARIABLES + _SLACKS,
    "step": _VARIABLES + _SLACKS,
    "prox_vars": _VARIABLES,
    "delta_vars": _VARIABLES,
    "solver_vars": ("cert_c_x", "cert_dual_lin", "prox_c_x", "prox_dual_lin", "delta_c_x", "delta_dual_lin", "enable_iterative_refinement"),
    "kkt_system": (
      "m_delta",
      "m_s_l",
      "m_s_u",
      "m_s_bl",
      "m_s_bu",
      "m_z_l_inv",
      "m_z_u_inv",
      "m_z_bl_inv",
      "m_z_bu_inv",
      "m_x_reg",
      "m_z_reg",
      "work_z",
      "use_iterative_refinement",
    ),
    "kkt": state.kkt.factor_fields,
  }


def _params_fields(state: _SolverState) -> dict[str, tuple[str, ...]]:
  fields = params_fields(state.problem, state.kkt)
  return {**fields, "runtime": RuntimeQPSettings._fields}


def _mask_field_names(problem: QPProblem) -> tuple[str, ...]:
  return tuple(name for name in ("h_l_mask", "h_u_mask", "x_l_mask", "x_u_mask") if getattr(problem, name) is not None)


def params_fields(problem: QPProblem, kkt: KKT) -> dict[str, tuple[str, ...]]:
  return {
    "problem": (
      "P_utri",
      *(("AT",) if problem.p > 0 else ()),
      *(("GT",) if problem.m > 0 else ()),
      "c",
      "b",
      *(("h_l",) if problem.n_h_l > 0 else ()),
      *(("h_u",) if problem.n_h_u > 0 else ()),
      "x_l",
      "x_u",
      "x_b_scaling",
      "cost_boost",
      "bounds_crossed",
      "bounds_nan",
      *_mask_field_names(problem),
    ),
    "preconditioner": ("c_inv", "delta", "delta_inv", "delta_b", "delta_b_inv"),
    "kkt_system": ("P_diag",),
    "kkt": kkt.param_fields(problem),
  }


class _SolverState(NamedTuple):
  problem: QPProblem
  result: Result
  info: Info
  solver_vars: SolverVars
  res_nr: BasicVariables
  res: Variables
  step: Variables
  prox_vars: BasicVariables
  delta_vars: BasicVariables
  preconditioner: RuizEquilibration
  kkt_system: KKTSystem
  kkt: KKT
  runtime: RuntimeQPSettings


def _copy_with(state: _SolverState, values: dict[str, Expr]) -> _SolverState:
  # RuntimeQPSettings is a NamedTuple (immutable), so rebuild it if any runtime__ field is in values.
  rt_vals = {key.split("__", 1)[1]: val for key, val in values.items() if key.startswith("runtime__")}
  other_vals = {key: val for key, val in values.items() if not key.startswith("runtime__")}
  copies = _SolverState._make(
    [
      *(copy.copy(member) for member in state[:-1]),
      state.runtime._replace(**rt_vals) if rt_vals else state.runtime,
    ]
  )
  copies.result.info = copies.info
  copies.solver_vars.res_nr = copies.res_nr
  copies.solver_vars.res = copies.res
  copies.solver_vars.step = copies.step
  copies.solver_vars.prox_vars = copies.prox_vars
  copies.solver_vars.delta_vars = copies.delta_vars
  set_fields(copies, other_vals)
  return copies


def _keep_if(condition: Expr, state: _SolverState, update: Callable[[_SolverState], None]) -> None:
  updated = _copy_with(state, {})
  update(updated)
  fields = _carry_fields(state)
  before, after = get_fields(state, fields), get_fields(updated, fields)
  set_fields(state, {key: where(condition, after[key], value) for key, value in before.items() if after[key] is not value})


def _run_if(condition: Expr, state: _SolverState, update: Callable[[_SolverState], None], name: str) -> None:
  _return_if(~condition, state, update, name)


def _return_if(returned: Expr, state: _SolverState, rest_of_iteration: Callable[[_SolverState], None], name: str) -> None:
  fields = _carry_fields(state)
  carry = get_fields(state, fields)

  def run_rest(values: dict[str, Expr]) -> dict[str, Expr]:
    copies = _copy_with(state, values)
    rest_of_iteration(copies)
    return get_fields(copies, fields)

  operands = {**carry, **get_fields(state, _params_fields(state))}
  set_fields(
    state,
    branch(returned, operands, if_false=run_rest, if_true=lambda values: {key: values[key] for key in carry}, outputs=Layout.of(carry), name=name),
  )


def _initial_point(state: _SolverState, settings: QPSettings) -> None:
  problem, result, info, solver_vars, preconditioner, kkt_system, kkt = (
    state.problem,
    state.result,
    state.info,
    state.solver_vars,
    state.preconditioner,
    state.kkt_system,
    state.kkt,
  )
  info.factor_retries = const_int(0)

  res = solver_vars.res
  res.x = -problem.c
  res.y = problem.b
  res.z_l = -problem.h_l
  res.z_u = problem.h_u
  res.z_bl = -problem.x_l
  res.z_bu = problem.x_u
  res.s_l = zeros(problem.n_h_l)
  res.s_u = zeros(problem.n_h_u)
  res.s_bl = zeros(problem.n_x_l)
  res.s_bu = zeros(problem.n_x_u)

  kkt_system.solve(problem, settings, res, result, kkt)

  h_l = index(np.arange(problem.n_h_l))
  h_u = index(np.arange(problem.n_h_u))
  bl = index(np.arange(problem.n_x_l))
  bu = index(np.arange(problem.n_x_u))
  prox_vars = solver_vars.prox_vars

  if problem.m + problem.n_x_l + problem.n_x_u > 0:
    delta_s = Expr.const(0.0)
    if problem.n_h_l > 0:
      delta_s = std_max(delta_s, -_masked(result.s_l, problem.h_l_mask).min())
    if problem.n_h_u > 0:
      delta_s = std_max(delta_s, -_masked(result.s_u, problem.h_u_mask).min())
    if problem.n_x_l > 0:
      delta_s = std_max(delta_s, -_masked(gather(result.s_bl, bl), problem.x_l_mask).min())
    if problem.n_x_u > 0:
      delta_s = std_max(delta_s, -_masked(gather(result.s_bu, bu), problem.x_u_mask).min())
    delta_z = Expr.const(0.0)
    if problem.n_h_l > 0:
      delta_z = std_max(delta_z, -_masked(result.z_l, problem.h_l_mask).min())
    if problem.n_h_u > 0:
      delta_z = std_max(delta_z, -_masked(result.z_u, problem.h_u_mask).min())
    if problem.n_x_l > 0:
      delta_z = std_max(delta_z, -_masked(gather(result.z_bl, bl), problem.x_l_mask).min())
    if problem.n_x_u > 0:
      delta_z = std_max(delta_z, -_masked(gather(result.z_bu, bu), problem.x_u_mask).min())

    if problem.n_h_l > 0:
      result.s_l = index_add(result.s_l, h_l, broadcast_to(delta_s, (problem.n_h_l,)))
      result.z_l = index_add(result.z_l, h_l, broadcast_to(delta_z, (problem.n_h_l,)))
    if problem.n_h_u > 0:
      result.s_u = index_add(result.s_u, h_u, broadcast_to(delta_s, (problem.n_h_u,)))
      result.z_u = index_add(result.z_u, h_u, broadcast_to(delta_z, (problem.n_h_u,)))
    if problem.n_x_l > 0:
      result.s_bl = index_add(result.s_bl, bl, broadcast_to(delta_s, (problem.n_x_l,)))
      result.z_bl = index_add(result.z_bl, bl, broadcast_to(delta_z, (problem.n_x_l,)))
    if problem.n_x_u > 0:
      result.s_bu = index_add(result.s_bu, bu, broadcast_to(delta_s, (problem.n_x_u,)))
      result.z_bu = index_add(result.z_bu, bu, broadcast_to(delta_z, (problem.n_x_u,)))

    info.mu = std_max(_calculate_mu(problem, result), 1e-10)

    if problem.n_h_l > 0:
      c = gather(result.z_l, h_l) - delta_z
      z = (c + (c * c + 4.0 * info.mu).sqrt()) / 2.0
      s = z - c
      if problem.h_l_mask is not None:
        z, s = where(problem.h_l_mask > 0.5, z, 1.0), where(problem.h_l_mask > 0.5, s, 1.0)
      result.z_l = index_set(result.z_l, h_l, z)
      result.s_l = index_set(result.s_l, h_l, s)
    if problem.n_h_u > 0:
      c = gather(result.z_u, h_u) - delta_z
      z = (c + (c * c + 4.0 * info.mu).sqrt()) / 2.0
      s = z - c
      if problem.h_u_mask is not None:
        z, s = where(problem.h_u_mask > 0.5, z, 1.0), where(problem.h_u_mask > 0.5, s, 1.0)
      result.z_u = index_set(result.z_u, h_u, z)
      result.s_u = index_set(result.s_u, h_u, s)
    if problem.n_x_l > 0:
      c = gather(result.z_bl, bl) - delta_z
      z = (c + (c * c + 4.0 * info.mu).sqrt()) / 2.0
      s = z - c
      if problem.x_l_mask is not None:
        z, s = where(problem.x_l_mask > 0.5, z, 1.0), where(problem.x_l_mask > 0.5, s, 1.0)
      result.z_bl = index_set(result.z_bl, bl, z)
      result.s_bl = index_set(result.s_bl, bl, s)
    if problem.n_x_u > 0:
      c = gather(result.z_bu, bu) - delta_z
      z = (c + (c * c + 4.0 * info.mu).sqrt()) / 2.0
      s = z - c
      if problem.x_u_mask is not None:
        z, s = where(problem.x_u_mask > 0.5, z, 1.0), where(problem.x_u_mask > 0.5, s, 1.0)
      result.z_bu = index_set(result.z_bu, bu, z)
      result.s_bu = index_set(result.s_bu, bu, s)

    info.mu = _calculate_mu(problem, result)

  prox_vars.x = result.x
  prox_vars.y = result.y
  prox_vars.z_l = result.z_l
  prox_vars.z_u = result.z_u
  prox_vars.z_bl = set_head(prox_vars.z_bl, result.z_bl, problem.n_x_l)
  prox_vars.z_bu = set_head(prox_vars.z_bu, result.z_bu, problem.n_x_u)

  _update_residuals_nr(problem, result, solver_vars, preconditioner, kkt)
  solver_vars.prox_c_x = solver_vars.cert_c_x
  solver_vars.prox_dual_lin = solver_vars.cert_dual_lin
  info.prev_primal_res = info.primal_res
  info.prev_dual_res = info.dual_res


def _prox_moves(info: Info) -> tuple[Expr, Expr]:
  after_first_iteration = info.iter > 0
  return after_first_iteration & (info.primal_res_reg < 0.1 * info.primal_res), after_first_iteration & (info.dual_res_reg < 0.1 * info.dual_res)


def _move_prox_centers(state: _SolverState) -> None:
  move_dual_center, move_primal_center = _prox_moves(state.info)
  _keep_if(move_dual_center, state, lambda s: _update_dual_prox_center(s.problem, s.result, s.solver_vars))
  _keep_if(move_primal_center, state, lambda s: _update_primal_prox_center(s.result, s.solver_vars))
  _update_residuals_r(state.problem, state.result, state.solver_vars, state.preconditioner)


def _check_infeasibility(state: _SolverState, settings: QPSettings) -> None:
  info = state.info
  status = _check_infeasibility_certificates(state.problem, settings, state.runtime, state.result, state.solver_vars, state.preconditioner, state.kkt)
  info.status = where(not_equal(status, const_int(Status.UNSOLVED)), status, info.status)


def _avoid_local_minimum(info: Info, settings: QPSettings) -> None:
  lower = settings.reg_finetune_lower_limit
  primal_stuck = (info.no_primal_update > settings.reg_finetune_primal_update_threshold) & equal(info.rho, info.reg_limit)
  dual_stuck = (info.no_dual_update > settings.reg_finetune_dual_update_threshold) & equal(info.delta, info.reg_limit)
  stuck = (primal_stuck | dual_stuck) & not_equal(info.reg_limit, lower)
  finetune = stuck & (info.dual_prox_inf < settings.infeasibility_threshold) & (info.primal_prox_inf < settings.infeasibility_threshold)
  info.reg_limit = where(finetune, Expr.const(lower), info.reg_limit)
  info.no_primal_update = where(finetune, const_int(0), info.no_primal_update)
  info.no_dual_update = where(finetune, const_int(0), info.no_dual_update)


def _pred_corr_step(state: _SolverState, settings: QPSettings) -> None:
  problem, result, info, solver_vars, kkt_system, kkt = state.problem, state.result, state.info, state.solver_vars, state.kkt_system, state.kkt
  res, step, prox_vars, delta_vars = state.res, state.step, state.prox_vars, state.delta_vars
  n_x_l, n_x_u = problem.n_x_l, problem.n_x_u

  regularization_changed = info.factor_retries > 0
  info.factor_retries = const_int(0)
  _run_if(
    regularization_changed,
    state,
    lambda s: _update_residuals_r(s.problem, s.result, s.solver_vars, s.preconditioner),
    "regularization_changed",
  )

  if problem.m + n_x_l + n_x_u > 0:
    res.s_l = -_masked(result.s_l * result.z_l, problem.h_l_mask)
    res.s_u = -_masked(result.s_u * result.z_u, problem.h_u_mask)
    res.s_bl = set_head(res.s_bl, -_masked(result.s_bl[:n_x_l] * result.z_bl[:n_x_l], problem.x_l_mask), n_x_l)
    res.s_bu = set_head(res.s_bu, -_masked(result.s_bu[:n_x_u] * result.z_bu[:n_x_u], problem.x_u_mask), n_x_u)

    kkt_system.solve(problem, settings, res, step, kkt)

    alpha_s, alpha_z = _calculate_step(problem, result, step)
    alpha_s = alpha_s * settings.tau
    alpha_z = alpha_z * settings.tau

    sigma = dot(_masked(result.s_l + alpha_s * step.s_l, problem.h_l_mask), _masked(result.z_l + alpha_z * step.z_l, problem.h_l_mask))
    sigma = sigma + dot(_masked(result.s_u + alpha_s * step.s_u, problem.h_u_mask), _masked(result.z_u + alpha_z * step.z_u, problem.h_u_mask))
    sigma = sigma + dot(
      _masked(result.s_bl[:n_x_l] + alpha_s * step.s_bl[:n_x_l], problem.x_l_mask),
      _masked(result.z_bl[:n_x_l] + alpha_z * step.z_bl[:n_x_l], problem.x_l_mask),
    )
    sigma = sigma + dot(
      _masked(result.s_bu[:n_x_u] + alpha_s * step.s_bu[:n_x_u], problem.x_u_mask),
      _masked(result.z_bu[:n_x_u] + alpha_z * step.z_bu[:n_x_u], problem.x_u_mask),
    )
    sigma = sigma / (info.mu * _active_count(problem))
    sigma = std_max(0.0, std_min(1.0, sigma))
    info.sigma = sigma * sigma * sigma

    sigma_mu = info.sigma * info.mu
    res.s_l = res.s_l + _masked(-step.s_l * step.z_l + sigma_mu, problem.h_l_mask)
    res.s_u = res.s_u + _masked(-step.s_u * step.z_u + sigma_mu, problem.h_u_mask)
    res.s_bl = set_head(res.s_bl, res.s_bl[:n_x_l] + _masked(-step.s_bl[:n_x_l] * step.z_bl[:n_x_l] + sigma_mu, problem.x_l_mask), n_x_l)
    res.s_bu = set_head(res.s_bu, res.s_bu[:n_x_u] + _masked(-step.s_bu[:n_x_u] * step.z_bu[:n_x_u] + sigma_mu, problem.x_u_mask), n_x_u)

    kkt_system.solve(problem, settings, res, step, kkt)

    alpha_s, alpha_z = _calculate_step(problem, result, step)
    info.primal_step = alpha_s * settings.tau
    info.dual_step = alpha_z * settings.tau

    result.x = result.x + info.primal_step * step.x
    result.y = result.y + info.dual_step * step.y
    result.z_l = result.z_l + info.dual_step * step.z_l
    result.z_u = result.z_u + info.dual_step * step.z_u
    result.z_bl = set_head(result.z_bl, result.z_bl[:n_x_l] + info.dual_step * step.z_bl[:n_x_l], n_x_l)
    result.z_bu = set_head(result.z_bu, result.z_bu[:n_x_u] + info.dual_step * step.z_bu[:n_x_u], n_x_u)
    result.s_l = result.s_l + info.primal_step * step.s_l
    result.s_u = result.s_u + info.primal_step * step.s_u
    result.s_bl = set_head(result.s_bl, result.s_bl[:n_x_l] + info.primal_step * step.s_bl[:n_x_l], n_x_l)
    result.s_bu = set_head(result.s_bu, result.s_bu[:n_x_u] + info.primal_step * step.s_bu[:n_x_u], n_x_u)

    delta_vars.x = result.x - prox_vars.x
    delta_vars.y = result.y - prox_vars.y
    delta_vars.z_l = result.z_l - prox_vars.z_l
    delta_vars.z_u = result.z_u - prox_vars.z_u
    delta_vars.z_bl = set_head(delta_vars.z_bl, result.z_bl[:n_x_l] - prox_vars.z_bl[:n_x_l], n_x_l)
    delta_vars.z_bu = set_head(delta_vars.z_bu, result.z_bu[:n_x_u] - prox_vars.z_bu[:n_x_u], n_x_u)

    mu_prev = info.mu
    info.mu = _calculate_mu(problem, result)
    mu_rate = std_max(0.0, (mu_prev - info.mu) / mu_prev)

    _update_residuals_nr(problem, result, solver_vars, state.preconditioner, kkt)
    solver_vars.delta_c_x = solver_vars.cert_c_x - solver_vars.prox_c_x
    solver_vars.delta_dual_lin = solver_vars.cert_dual_lin - solver_vars.prox_dual_lin

    _update_regularization(state, settings, 1.0 - mu_rate, 1.0 - 0.666 * mu_rate, at_finetune_limit=True)
  else:
    kkt_system.solve(problem, settings, res, step, kkt)
    info.primal_step = Expr.const(1.0)
    info.dual_step = Expr.const(1.0)
    result.x = result.x + info.primal_step * step.x
    result.y = result.y + info.dual_step * step.y
    delta_vars.x = result.x - prox_vars.x
    delta_vars.y = result.y - prox_vars.y

    _update_residuals_nr(problem, result, solver_vars, state.preconditioner, kkt)
    solver_vars.delta_c_x = solver_vars.cert_c_x - solver_vars.prox_c_x
    solver_vars.delta_dual_lin = solver_vars.cert_dual_lin - solver_vars.prox_dual_lin

    _update_regularization(state, settings, 0.1, 0.5, at_finetune_limit=False)


def _update_regularization(state: _SolverState, settings: QPSettings, decrease: Any, slow_decrease: Any, at_finetune_limit: bool) -> None:
  info, rt = state.info, state.runtime

  dual_improved = (info.dual_res < 0.95 * info.prev_dual_res) | ((info.dual_res < rt.eps_abs) | (info.dual_res_rel < rt.eps_rel))
  if at_finetune_limit:
    dual_improved = dual_improved | equal(info.rho, settings.reg_finetune_lower_limit)
  _keep_if(dual_improved, state, lambda s: _update_primal_prox_center(s.result, s.solver_vars))
  slow = (info.iter < 5) | (info.dual_prox_inf < settings.infeasibility_threshold)
  rho_slow = where(slow, std_max(info.reg_limit, slow_decrease * info.rho), info.rho)
  info.rho = where(dual_improved, std_max(info.reg_limit, decrease * info.rho), rho_slow)
  info.no_primal_update = where(dual_improved, info.no_primal_update, info.no_primal_update + const_int(1))

  primal_improved = (info.primal_res < 0.95 * info.prev_primal_res) | ((info.primal_res < rt.eps_abs) | (info.primal_res_rel < rt.eps_rel))
  if at_finetune_limit:
    primal_improved = primal_improved | equal(info.delta, settings.reg_finetune_lower_limit)
  _keep_if(primal_improved, state, lambda s: _update_dual_prox_center(s.problem, s.result, s.solver_vars))
  slow = (info.iter < 5) | (info.primal_prox_inf < settings.infeasibility_threshold)
  delta_slow = where(slow, std_max(info.reg_limit, slow_decrease * info.delta), info.delta)
  info.delta = where(primal_improved, std_max(info.reg_limit, decrease * info.delta), delta_slow)
  info.no_dual_update = where(primal_improved, info.no_dual_update, info.no_dual_update + const_int(1))


def _calculate_mu(problem: QPProblem, result: Result) -> Expr:
  mu = Expr.const(0.0)
  if problem.m > 0:
    mu = mu + dot(_masked(result.s_l, problem.h_l_mask), _masked(result.z_l, problem.h_l_mask))
    mu = mu + dot(_masked(result.s_u, problem.h_u_mask), _masked(result.z_u, problem.h_u_mask))
  if problem.n_x_l > 0:
    bl = index(np.arange(problem.n_x_l))
    mu = mu + dot(_masked(gather(result.s_bl, bl), problem.x_l_mask), _masked(gather(result.z_bl, bl), problem.x_l_mask))
  if problem.n_x_u > 0:
    bu = index(np.arange(problem.n_x_u))
    mu = mu + dot(_masked(gather(result.s_bu, bu), problem.x_u_mask), _masked(gather(result.z_bu, bu), problem.x_u_mask))
  return mu / _active_count(problem)


def _factorize(state: _SolverState, settings: QPSettings) -> None:
  problem = state.problem
  carry_fields = (
    {"info": ("rho", "delta", "factor_retries", "reg_limit", "status"), "solver_vars": ("enable_iterative_refinement",)},
    {"kkt_system": ("m_delta", "m_s_l", "m_s_u", "m_s_bl", "m_s_bu", "m_z_l_inv")},
    {"kkt_system": ("m_z_u_inv", "m_z_bl_inv", "m_z_bu_inv", "m_x_reg", "m_z_reg", "work_z", "use_iterative_refinement")},
    {"kkt": state.kkt.factor_fields},
  )
  params_fields_local = (
    {
      "problem": ("P_utri", "x_b_scaling", *(("GT",) if problem.m > 0 else ()), *_mask_field_names(problem)),
      "kkt_system": ("P_diag",),
      "kkt": state.kkt.param_fields(problem),
      "runtime": ("eps_abs",),
    },
    {"result": ("s_l", "s_u", "s_bl", "s_bu", "z_l", "z_u", "z_bl", "z_bu")},
  )
  carry = [get_fields(state, fields) for fields in carry_fields]
  carry[0] = {"factorized": const_bool(False), **carry[0]}
  params = [get_fields(state, fields) for fields in params_fields_local]
  carry_names, params_names = [list(group) for group in carry], [list(group) for group in params]
  carry_args, carry_values = declare(tuple(carry))
  params_args, params_values = declare(tuple(params))

  def not_factorized(carry_tree: Any, params_tree: Any) -> Expr:
    values = named(carry_names, carry_tree)
    return ~values["factorized"] & not_equal(values["info__status"], const_int(Status.NUMERICS))

  def factor(carry_tree: Any, params_tree: Any) -> Any:
    values = {**named(carry_names, carry_tree), **named(params_names, params_tree)}
    del values["factorized"]
    copies = _copy_with(state, values)
    factorized = _factor(copies, settings)
    out = {"factorized": factorized}
    for fields in carry_fields:
      out.update(get_fields(copies, fields))
    return nested(carry_names, out)

  cond = Function.build(not_factorized, (carry_args, params_args), Annotated[DenseTensor, TensorType((), BOOL), "go"], "not_factorized")
  body = Function.build(factor, (carry_args, params_args), carry_args, "factor")
  (carry_values,), _ = sc_while_loop(cond, body, (carry_values,), max_iter=settings.max_factor_retries + 2, params=(params_values,))

  final = named(carry_names, carry_values)
  del final["factorized"]
  set_fields(state, final)


def _factor(state: _SolverState, settings: QPSettings) -> Expr:
  info, solver_vars, rt = state.info, state.solver_vars, state.runtime
  factorized = state.kkt_system.update_scalings_and_factor(
    state.problem, settings, solver_vars.enable_iterative_refinement, info.rho, info.delta, state.result, state.kkt
  )
  failed = ~factorized
  switch_refinement_on = failed & ~solver_vars.enable_iterative_refinement
  regularize = failed & solver_vars.enable_iterative_refinement & (info.factor_retries < settings.max_factor_retries)
  give_up = failed & solver_vars.enable_iterative_refinement & (info.factor_retries >= settings.max_factor_retries)
  solver_vars.enable_iterative_refinement = solver_vars.enable_iterative_refinement | switch_refinement_on
  info.delta = where(regularize, 100.0 * info.delta, info.delta)
  info.rho = where(regularize, 100.0 * info.rho, info.rho)
  info.factor_retries = where(regularize, info.factor_retries + const_int(1), info.factor_retries)
  info.reg_limit = where(regularize, std_min(10.0 * info.reg_limit, rt.eps_abs), info.reg_limit)
  info.status = where(give_up, const_int(Status.NUMERICS), info.status)
  return factorized


def _is_solved(info: Info, settings: QPSettings, rt: RuntimeQPSettings) -> Expr:
  solved = ((info.primal_res < rt.eps_abs) | (info.primal_res_rel < rt.eps_rel)) & ((info.dual_res < rt.eps_abs) | (info.dual_res_rel < rt.eps_rel))
  if settings.check_duality_gap:
    solved = solved & ((info.duality_gap < rt.eps_duality_gap_abs) | (info.duality_gap_rel < rt.eps_duality_gap_rel))
  info.status = where(solved, const_int(Status.SOLVED), info.status)
  return solved


def _shift_from_boundary(z: Expr, idx: np.ndarray, per_entry: bool) -> tuple[Expr, Expr]:
  if len(idx) == 0:
    return z, const_bool(False)
  eps = float(np.finfo(np.float64).eps)
  z_idx = gather(z, index(idx))
  below = z_idx < eps
  shifted = any_true(below)
  z_idx = where(below if per_entry else shifted, z_idx + eps, z_idx)
  return index_set(z, index(idx), z_idx), shifted


def _calculate_step(problem: QPProblem, result: Result, step: Variables) -> tuple[Expr, Expr]:
  n_l, n_u = problem.n_x_l, problem.n_x_u
  alpha_s = Expr.const(1.0)
  for s, ds, mask in (
    (result.s_l, step.s_l, problem.h_l_mask),
    (result.s_u, step.s_u, problem.h_u_mask),
    (result.s_bl[:n_l], step.s_bl[:n_l], problem.x_l_mask),
    (result.s_bu[:n_u], step.s_bu[:n_u], problem.x_u_mask),
  ):
    cond = (ds < 0) if mask is None else ((ds < 0) & (mask > 0.5))
    alpha_s = std_min(alpha_s, masked_min(-s / ds, cond))
  alpha_z = Expr.const(1.0)
  for z, dz, mask in (
    (result.z_l, step.z_l, problem.h_l_mask),
    (result.z_u, step.z_u, problem.h_u_mask),
    (result.z_bl[:n_l], step.z_bl[:n_l], problem.x_l_mask),
    (result.z_bu[:n_u], step.z_bu[:n_u], problem.x_u_mask),
  ):
    cond = (dz < 0) if mask is None else ((dz < 0) & (mask > 0.5))
    alpha_z = std_min(alpha_z, masked_min(-z / dz, cond))
  return alpha_s, alpha_z


def _update_residuals_nr(problem: QPProblem, result: Result, solver_vars: SolverVars, preconditioner: RuizEquilibration, kkt: KKT) -> None:
  info, res_nr, pre = result.info, solver_vars.res_nr, preconditioner
  n_l, n_u = problem.n_x_l, problem.n_x_u
  l_idx, u_idx = problem.x_l_idx[:n_l], problem.x_u_idx[:n_u]

  z_l_eff = _masked(result.z_l, problem.h_l_mask)
  z_u_eff = _masked(result.z_u, problem.h_u_mask)
  z_bl_eff = _masked(result.z_bl[:n_l], problem.x_l_mask)
  z_bu_eff = _masked(result.z_bu[:n_u], problem.x_u_mask)

  res_nr.y, work_x = kkt.eval_A_xn_and_AT_xt(problem, -1.0, 1.0, result.x, result.y)
  z_u_minus_z_l = on_rows(z_u_eff, problem.h_u_idx, problem.m) - on_rows(z_l_eff, problem.h_l_idx, problem.m)
  work_z, work_x_2 = kkt.eval_G_xn_and_GT_xt(problem, 1.0, 1.0, result.x, z_u_minus_z_l)
  work_x = work_x + work_x_2

  res_nr.x = kkt.eval_P_x(problem, -1.0, result.x)
  dual_rel_norm = inf_norm(pre.unscale_dual_res(res_nr.x))

  tmp = -dot(result.x, res_nr.x)
  info.primal_obj = 0.5 * tmp
  info.dual_obj = -0.5 * tmp
  duality_gap_rel_norm = pre.unscale_cost(tmp.abs())
  tmp = dot(problem.c, result.x)
  info.primal_obj = info.primal_obj + tmp
  solver_vars.cert_c_x = tmp
  duality_gap_rel_norm = std_max(duality_gap_rel_norm, pre.unscale_cost(tmp.abs()))
  terms = (
    dot(problem.b, result.y),
    -dot(problem.h_l, z_l_eff),
    dot(problem.h_u, z_u_eff),
    -dot(problem.x_l[:n_l], z_bl_eff),
    dot(problem.x_u[:n_u], z_bu_eff),
  )
  solver_vars.cert_dual_lin = terms[0]
  for k, tmp in enumerate(terms):
    info.dual_obj = info.dual_obj - tmp
    if k > 0:
      solver_vars.cert_dual_lin = solver_vars.cert_dual_lin + tmp
    duality_gap_rel_norm = std_max(duality_gap_rel_norm, pre.unscale_cost(tmp.abs()))

  info.duality_gap = (info.primal_obj - info.dual_obj).abs()
  info.primal_obj = pre.unscale_cost(info.primal_obj)
  info.dual_obj = pre.unscale_cost(info.dual_obj)
  info.duality_gap = pre.unscale_cost(info.duality_gap)
  info.duality_gap_rel = info.duality_gap / std_max(1.0, duality_gap_rel_norm)

  res_nr.x = res_nr.x - problem.c
  dual_rel_norm = std_max(dual_rel_norm, inf_norm(pre.unscale_dual_res(problem.c)))
  if n_l > 0:
    work_x = index_add(work_x, index(l_idx), -(gather(problem.x_b_scaling, index(l_idx)) * z_bl_eff))
  if n_u > 0:
    work_x = index_add(work_x, index(u_idx), gather(problem.x_b_scaling, index(u_idx)) * z_bu_eff)
  dual_rel_norm = std_max(dual_rel_norm, inf_norm(pre.unscale_dual_res(work_x)))
  res_nr.x = res_nr.x - work_x

  primal_rel_norm = inf_norm(pre.unscale_primal_res_eq(res_nr.y))
  res_nr.y = res_nr.y + problem.b
  primal_rel_norm = std_max(primal_rel_norm, inf_norm(pre.unscale_primal_res_eq(problem.b)))

  for name, Gx, h, s, sign, h_idx, mask in (
    ("z_l", work_z, problem.h_l, result.s_l, -1.0, problem.h_l_idx, problem.h_l_mask),
    ("z_u", -work_z, problem.h_u, result.s_u, 1.0, problem.h_u_idx, problem.h_u_mask),
  ):
    if len(h_idx) > 0:
      r = at_rows(Gx, h_idx)
      for v in (r, h, s):
        primal_rel_norm = std_max(primal_rel_norm, inf_norm(_masked(pre.unscale_primal_res_ineq(v, h_idx), mask)))
      setattr(res_nr, name, _masked(r + (sign * h - s), mask))

  if n_l > 0:
    r = gather(problem.x_b_scaling, index(l_idx)) * gather(result.x, index(l_idx))
    for v in (r, problem.x_l[:n_l], result.s_bl[:n_l]):
      primal_rel_norm = std_max(primal_rel_norm, inf_norm(_masked(pre.unscale_primal_res_b_i(v, l_idx), problem.x_l_mask)))
    res_nr.z_bl = set_head(res_nr.z_bl, _masked(r + (-problem.x_l[:n_l] - result.s_bl[:n_l]), problem.x_l_mask), n_l)
  if n_u > 0:
    r = -gather(problem.x_b_scaling, index(u_idx)) * gather(result.x, index(u_idx))
    for v in (r, problem.x_u[:n_u], result.s_bu[:n_u]):
      primal_rel_norm = std_max(primal_rel_norm, inf_norm(_masked(pre.unscale_primal_res_b_i(v, u_idx), problem.x_u_mask)))
    res_nr.z_bu = set_head(res_nr.z_bu, _masked(r + (problem.x_u[:n_u] - result.s_bu[:n_u]), problem.x_u_mask), n_u)

  info.prev_primal_res = info.primal_res
  info.prev_dual_res = info.dual_res
  info.primal_res = _primal_res(problem, preconditioner, res_nr)
  info.primal_res_rel = info.primal_res / std_max(1.0, primal_rel_norm)
  info.dual_res = _dual_res(preconditioner, res_nr)
  info.dual_res_rel = info.dual_res / std_max(1.0, dual_rel_norm)


def _update_residuals_r(problem: QPProblem, result: Result, solver_vars: SolverVars, preconditioner: RuizEquilibration) -> None:
  info, res, res_nr, prox, pre = result.info, solver_vars.res, solver_vars.res_nr, solver_vars.prox_vars, preconditioner
  n_l, n_u = problem.n_x_l, problem.n_x_u

  res.x = res_nr.x - info.rho * (result.x - prox.x)
  res.y = res_nr.y - info.delta * (prox.y - result.y)
  res.z_l = _masked(res_nr.z_l - info.delta * (prox.z_l - result.z_l), problem.h_l_mask)
  res.z_u = _masked(res_nr.z_u - info.delta * (prox.z_u - result.z_u), problem.h_u_mask)
  res.z_bl = set_head(res.z_bl, _masked(res_nr.z_bl[:n_l] - info.delta * (prox.z_bl[:n_l] - result.z_bl[:n_l]), problem.x_l_mask), n_l)
  res.z_bu = set_head(res.z_bu, _masked(res_nr.z_bu[:n_u] - info.delta * (prox.z_bu[:n_u] - result.z_bu[:n_u]), problem.x_u_mask), n_u)

  primal_rel_scaling = where(info.primal_res_rel > 0, info.primal_res / info.primal_res_rel, 1.0)
  dual_rel_scaling = where(info.dual_res_rel > 0, info.dual_res / info.dual_res_rel, 1.0)

  info.primal_res_reg = _primal_res(problem, preconditioner, res)
  info.primal_res_reg_rel = info.primal_res_reg / primal_rel_scaling
  info.dual_res_reg = _dual_res(preconditioner, res)
  info.dual_res_reg_rel = info.dual_res_reg / dual_rel_scaling

  primal_prox_inf = inf_norm(pre.unscale_dual_eq(prox.y - result.y))
  primal_prox_inf = std_max(primal_prox_inf, inf_norm(_masked(pre.unscale_dual_ineq(prox.z_l - result.z_l, problem.h_l_idx), problem.h_l_mask)))
  primal_prox_inf = std_max(primal_prox_inf, inf_norm(_masked(pre.unscale_dual_ineq(prox.z_u - result.z_u, problem.h_u_idx), problem.h_u_mask)))
  if n_l > 0:
    primal_prox_inf = std_max(
      primal_prox_inf, inf_norm(_masked(pre.unscale_dual_b_i(prox.z_bl[:n_l] - result.z_bl[:n_l], problem.x_l_idx[:n_l]), problem.x_l_mask))
    )
  if n_u > 0:
    primal_prox_inf = std_max(
      primal_prox_inf, inf_norm(_masked(pre.unscale_dual_b_i(prox.z_bu[:n_u] - result.z_bu[:n_u], problem.x_u_idx[:n_u]), problem.x_u_mask))
    )
  info.primal_prox_inf = primal_prox_inf * info.delta
  info.dual_prox_inf = inf_norm(pre.unscale_primal(result.x - prox.x)) * info.rho


def _primal_res(problem: QPProblem, preconditioner: RuizEquilibration, r: BasicVariables) -> Expr:
  n_l, n_u = problem.n_x_l, problem.n_x_u
  norm = inf_norm(preconditioner.unscale_primal_res_eq(r.y))
  norm = std_max(norm, inf_norm(_masked(preconditioner.unscale_primal_res_ineq(r.z_l, problem.h_l_idx), problem.h_l_mask)))
  norm = std_max(norm, inf_norm(_masked(preconditioner.unscale_primal_res_ineq(r.z_u, problem.h_u_idx), problem.h_u_mask)))
  if n_l > 0:
    norm = std_max(norm, inf_norm(_masked(preconditioner.unscale_primal_res_b_i(r.z_bl[:n_l], problem.x_l_idx[:n_l]), problem.x_l_mask)))
  if n_u > 0:
    norm = std_max(norm, inf_norm(_masked(preconditioner.unscale_primal_res_b_i(r.z_bu[:n_u], problem.x_u_idx[:n_u]), problem.x_u_mask)))
  return norm


def _dual_res(preconditioner: RuizEquilibration, r: BasicVariables) -> Expr:
  return inf_norm(preconditioner.unscale_dual_res(r.x))


def _update_primal_prox_center(result: Result, solver_vars: SolverVars) -> None:
  solver_vars.prox_vars.x = result.x
  solver_vars.prox_c_x = solver_vars.cert_c_x


def _update_dual_prox_center(problem: QPProblem, result: Result, solver_vars: SolverVars) -> None:
  prox = solver_vars.prox_vars
  prox.y = result.y
  prox.z_l = result.z_l
  prox.z_u = result.z_u
  prox.z_bl = set_head(prox.z_bl, result.z_bl, problem.n_x_l)
  prox.z_bu = set_head(prox.z_bu, result.z_bu, problem.n_x_u)
  solver_vars.prox_dual_lin = solver_vars.cert_dual_lin


def _check_infeasibility_certificates(
  problem: QPProblem,
  settings: QPSettings,
  rt: RuntimeQPSettings,
  result: Result,
  solver_vars: SolverVars,
  preconditioner: RuizEquilibration,
  kkt: KKT,
) -> Expr:
  info, dv, pre = result.info, solver_vars.delta_vars, preconditioner
  n_l, n_u = problem.n_x_l, problem.n_x_u
  l_idx, u_idx = problem.x_l_idx[:n_l], problem.x_u_idx[:n_u]

  dz_l = _masked(pre.unscale_dual_ineq(dv.z_l, problem.h_l_idx), problem.h_l_mask)
  dz_u = _masked(pre.unscale_dual_ineq(dv.z_u, problem.h_u_idx), problem.h_u_mask)
  dz_bl = _masked(pre.unscale_dual_b_i(dv.z_bl[:n_l], l_idx), problem.x_l_mask)
  dz_bu = _masked(pre.unscale_dual_b_i(dv.z_bu[:n_u], u_idx), problem.x_u_mask)
  norm_dual = inf_norm(pre.unscale_dual_eq(dv.y))
  farkas_obj = pre.unscale_cost(solver_vars.delta_dual_lin)

  solver_vars.cert_work_m_1 = zeros(problem.m)
  if problem.n_h_l > 0:
    solver_vars.cert_work_m_1 = index_add(solver_vars.cert_work_m_1, index(problem.h_l_idx), -_masked(dv.z_l, problem.h_l_mask))
  if problem.n_h_u > 0:
    solver_vars.cert_work_m_1 = index_add(solver_vars.cert_work_m_1, index(problem.h_u_idx), _masked(dv.z_u, problem.h_u_mask))
  norm_dual = std_max(norm_dual, inf_norm(dz_l))
  norm_dual = std_max(norm_dual, inf_norm(dz_u))
  norm_dual = std_max(norm_dual, inf_norm(dz_bl))
  norm_dual = std_max(norm_dual, inf_norm(dz_bu))
  eps_p = rt.eps_primal_inf * norm_dual
  primal_stalled = info.primal_res >= 0.95 * info.prev_primal_res
  primal_candidate = primal_stalled & (norm_dual > 0) & (farkas_obj < -eps_p)
  primal_candidate = primal_candidate & all_true(dz_l >= -eps_p) & all_true(dz_u >= -eps_p)
  primal_candidate = primal_candidate & all_true(dz_bl >= -eps_p) & all_true(dz_bu >= -eps_p)

  dx = pre.unscale_primal(dv.x)
  norm_dx = inf_norm(dx)
  eps_d = rt.eps_dual_inf * norm_dx
  dual_stalled = info.dual_res >= 0.95 * info.prev_dual_res
  dual_candidate = dual_stalled & (norm_dx > 0) & (pre.unscale_cost(solver_vars.delta_c_x) < -eps_d)
  if n_l > 0:
    dual_candidate = dual_candidate & all_true(_masked(gather(dx, index(l_idx)), problem.x_l_mask) >= -eps_d)
  if n_u > 0:
    dual_candidate = dual_candidate & all_true(_masked(gather(dx, index(u_idx)), problem.x_u_mask) <= eps_d)

  solver_vars.cert_work_p, solver_vars.cert_work_n_1 = kkt.eval_A_xn_and_AT_xt(problem, 1.0, 1.0, dv.x, dv.y)
  solver_vars.cert_work_m_2, solver_vars.cert_work_n_2 = kkt.eval_G_xn_and_GT_xt(problem, 1.0, 1.0, dv.x, solver_vars.cert_work_m_1)

  solver_vars.cert_work_n_1 = solver_vars.cert_work_n_1 + solver_vars.cert_work_n_2
  if n_l > 0:
    solver_vars.cert_work_n_1 = index_add(
      solver_vars.cert_work_n_1, index(l_idx), -(gather(problem.x_b_scaling, index(l_idx)) * _masked(dv.z_bl[:n_l], problem.x_l_mask))
    )
  if n_u > 0:
    solver_vars.cert_work_n_1 = index_add(
      solver_vars.cert_work_n_1, index(u_idx), gather(problem.x_b_scaling, index(u_idx)) * _masked(dv.z_bu[:n_u], problem.x_u_mask)
    )
  primal_infeasible = primal_candidate & (inf_norm(pre.unscale_dual_res(solver_vars.cert_work_n_1)) <= eps_p)

  dual_infeasible = dual_candidate & ~primal_infeasible & (inf_norm(pre.unscale_primal_res_eq(solver_vars.cert_work_p)) <= eps_d)
  G_dx = solver_vars.cert_work_m_2
  dual_infeasible = dual_infeasible & all_true(
    _masked(pre.unscale_primal_res_ineq(at_rows(G_dx, problem.h_l_idx), problem.h_l_idx), problem.h_l_mask) >= -eps_d
  )
  dual_infeasible = dual_infeasible & all_true(
    _masked(pre.unscale_primal_res_ineq(at_rows(G_dx, problem.h_u_idx), problem.h_u_idx), problem.h_u_mask) <= eps_d
  )
  P_dx = kkt.eval_P_x(problem, 1.0, dv.x)
  dual_infeasible = dual_infeasible & (inf_norm(pre.unscale_dual_res(P_dx)) <= eps_d)

  result.y = where(primal_infeasible, dv.y / norm_dual, result.y)
  result.z_l = where(primal_infeasible, dv.z_l / norm_dual, result.z_l)
  result.z_u = where(primal_infeasible, dv.z_u / norm_dual, result.z_u)
  result.z_bl = where(primal_infeasible, set_head(result.z_bl, dv.z_bl[:n_l] / norm_dual, n_l), result.z_bl)
  result.z_bu = where(primal_infeasible, set_head(result.z_bu, dv.z_bu[:n_u] / norm_dual, n_u), result.z_bu)
  result.x = where(dual_infeasible, dv.x / norm_dx, result.x)

  status = where(dual_infeasible, const_int(Status.DUAL_INFEASIBLE), const_int(Status.UNSOLVED))
  return where(primal_infeasible, const_int(Status.PRIMAL_INFEASIBLE), status)


def _restore_dual(problem: QPProblem, result: Result) -> None:
  for side, h_idx, mask in (("l", problem.h_l_idx, problem.h_l_mask), ("u", problem.h_u_idx, problem.h_u_mask)):
    if len(h_idx) > 0:
      z_in = _masked(getattr(result, f"z_{side}"), mask)
      s_in = getattr(result, f"s_{side}")
      z = on_rows(z_in, h_idx, problem.m)
      s = on_rows(s_in, h_idx, problem.m)
      setattr(result, f"z_{side}", z)
      setattr(result, f"s_{side}", where(equal(z, 0.0), Expr.const(np.full(problem.m, INF)), s))

  z_bl_in = _masked(result.z_bl[: problem.n_x_l], problem.x_l_mask) if problem.n_x_l > 0 else result.z_bl
  z_bu_in = _masked(result.z_bu[: problem.n_x_u], problem.x_u_mask) if problem.n_x_u > 0 else result.z_bu
  result.z_bl, result.s_bl = _box_to_variables(z_bl_in, result.s_bl, problem.n, problem.x_l_idx[: problem.n_x_l])
  result.z_bu, result.s_bu = _box_to_variables(z_bu_in, result.s_bu, problem.n, problem.x_u_idx[: problem.n_x_u])


def _box_to_variables(z_b: Expr, s_b: Expr, n: int, idx: np.ndarray) -> tuple[Expr, Expr]:
  n_b = len(idx)
  if n_b < n:
    z_b = concat([z_b, zeros(n - n_b)]) if n_b else zeros(n)
    s_b = concat([s_b, Expr.const(np.full(n - n_b, INF))]) if n_b else Expr.const(np.full(n, INF))
  order = np.arange(n)
  for i in reversed(range(n_b)):
    order[[i, idx[i]]] = order[[idx[i], i]]
  if np.array_equal(order, np.arange(n)):
    return z_b, s_b
  return gather(z_b, index(order)), gather(s_b, index(order))
