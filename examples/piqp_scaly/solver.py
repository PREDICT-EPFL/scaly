"""PIQP 0.7.0's ``SolverBase::solve_impl`` (``solver.tpp``): the interior-point iterations on the data ``setup`` scaled, then the results unscaled, the same for every backend."""

from __future__ import annotations

from typing import Annotated
import copy
import dataclasses
from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np

import scaly as sc

from .data import Problem, SolverVars
from .kkt import KKT
from .kkt_system import KKTSystem
from .preconditioner import RuizEquilibration
from .results import Info, Result, Status
from .settings import Settings
from .utils import (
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
from .variables import BasicVariables, Variables


def solve(
  problem: Problem,
  result: Result,
  solver_vars: SolverVars,
  preconditioner: RuizEquilibration,
  kkt_system: KKTSystem,
  kkt: KKT,
  settings: Settings,
) -> sc.Expr:
  """``solve_impl``: solve the problem ``setup`` returned and return the status."""
  # PIQP's kkt_factor_time and kkt_solve_time are timings, which the generated code does not keep
  result.info = Info(
    status=const_int(Status.UNSOLVED),
    iter=const_int(0),
    reg_limit=sc.const(settings.reg_lower_limit),
    factor_retries=const_int(0),
    no_primal_update=const_int(0),
    no_dual_update=const_int(0),
    mu=sc.const(0.0),
    primal_step=sc.const(0.0),
    dual_step=sc.const(0.0),
    rho=sc.const(settings.rho_init),
    delta=sc.const(settings.delta_init),
    # PIQP leaves these unset here; update_residuals_nr copies them into prev_* before setting them
    primal_res=sc.const(0.0),
    dual_res=sc.const(0.0),
    # PIQP leaves these unset until the main loop writes them; the loop carries them, so they need a
    # starting value, which is never read
    sigma=sc.const(0.0),
    primal_res_reg=sc.const(0.0),
    primal_res_reg_rel=sc.const(0.0),
    dual_res_reg=sc.const(0.0),
    dual_res_reg_rel=sc.const(0.0),
    primal_prox_inf=sc.const(0.0),
    dual_prox_inf=sc.const(0.0),
    # set by the initial point's update_residuals_nr, which the first factorization's early exit
    # skips; the branch carries them, so they need a starting value
    primal_res_rel=sc.const(0.0),
    dual_res_rel=sc.const(0.0),
    prev_primal_res=sc.const(0.0),
    prev_dual_res=sc.const(0.0),
    primal_obj=sc.const(0.0),
    dual_obj=sc.const(0.0),
    duality_gap=sc.const(0.0),
    duality_gap_rel=sc.const(0.0),
  )
  info = result.info

  # Infinite bounds have never active constraints.
  # Note that we set for all inactive constraints
  # z = 0 as well as s = 0. To be correct, we should
  # have s = Inf. But keeping it zero, simplifies calculations
  # down the road (e.g. norm calculations).
  # We are correcting this at the end when we restore the solution.
  # which bounds are finite is known at generation, so only those are stored
  result.s_l = result.z_l = sc.const(np.ones(problem.n_h_l))
  result.s_u = result.z_u = sc.const(np.ones(problem.n_h_u))
  result.s_bl = result.z_bl = sc.const(np.ones(problem.n_x_l))
  result.s_bu = result.z_bu = sc.const(np.ones(problem.n_x_u))

  solver_vars.enable_iterative_refinement = const_bool(settings.iterative_refinement_always_enabled)

  # The whole state of the solver in one value, which the stages below take as their argument.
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
  )

  # while loop that does the factorization (if it fails, it tries to enable the iterative refinement and then
  # increase the regularization terms up to a max number of tries)
  _factorize(state, settings)

  # PIQP returns when the first factorization failed (status NUMERICS): the initial point runs only
  # when it did not (sc.cond), and the main loop then does not start since status is not UNSOLVED
  _return_if(sc.equal(info.status, const_int(Status.NUMERICS)), state, lambda state: _initial_point(state, settings), "first_factorization")

  # ------------------ main loop ------------------
  # PIQP: while (iter < max_iter) { ... }. The loop's body sees only its arguments: the carry, what
  # an iteration changes, and the params, what it only reads (_carry_fields and _params_fields list
  # them). A return inside the iteration sets status, which ends the loop.
  carry_layout = Layout.of(get_fields(state, _carry_fields(state)), "carry_")
  params_layout = Layout.of(get_fields(state, _params_fields(state)), "param_")

  def keep_iterating(carry: Any, params: Any) -> sc.Expr:
    fields = carry_layout.unpack(carry)
    return (fields["info__iter"] < settings.max_iter) & sc.equal(fields["info__status"], const_int(Status.UNSOLVED))

  def iteration(carry: Any, params: Any) -> Any:
    iter_state = _copy_with(state, {**carry_layout.unpack(carry), **params_layout.unpack(params)})
    info = iter_state.info

    # PIQP returns as soon as the problem is solved, leaving the regularized residuals and the
    # certificates as they were
    solved = _is_solved(info, settings)  # Check the exit condition

    def unsolved(state: _SolverState) -> None:
      _update_residuals_r(state.problem, state.result, state.solver_vars, state.preconditioner)
      _check_infeasibility(state, settings)

    _run_if(~solved, iter_state, unsolved, "unsolved")

    def rest_of_iteration(state: _SolverState) -> None:
      problem, result, info = state.problem, state.result, state.info

      # The rest of PIQP's if (iter > 0) block, after the certificates.
      # If the regularized subproblem is solved, but the non-regularized residuals
      # stall, we still move the proximal centers. This keeps the outer proximal
      # point iteration going, such that the proximal steps converge to an
      # infeasibility certificate.
      move_dual_center, move_primal_center = _prox_moves(info)
      _run_if(move_dual_center | move_primal_center, state, _move_prox_centers, "prox_moved")

      info.iter = info.iter + const_int(1)

      # avoid getting to close to boundary which can result in a division by zero
      result.z_l, shifted_l = _shift_from_boundary(result.z_l, np.arange(problem.n_h_l), per_entry=True)
      result.z_u, shifted_u = _shift_from_boundary(result.z_u, np.arange(problem.n_h_u), per_entry=True)
      result.z_bl, shifted_bl = _shift_from_boundary(result.z_bl, np.arange(problem.n_x_l), per_entry=False)
      result.z_bu, shifted_bu = _shift_from_boundary(result.z_bu, np.arange(problem.n_x_u), per_entry=False)
      info.mu = sc.where(shifted_l | shifted_u | shifted_bl | shifted_bu, _calculate_mu(problem, result), info.mu)

      _avoid_local_minimum(info, settings)

      _factorize(state, settings)

      # PIQP returns when the factorization failed (status NUMERICS): the predictor-corrector step
      # runs only when it did not (sc.cond)
      _return_if(sc.equal(info.status, const_int(Status.NUMERICS)), state, lambda state: _pred_corr_step(state, settings), "numerics")

    # PIQP returns when the problem is solved or a certificate was found: the rest of the iteration
    # runs only while status is UNSOLVED (sc.cond)
    _return_if(sc.not_equal(info.status, const_int(Status.UNSOLVED)), iter_state, rest_of_iteration, "returned")
    return carry_layout.pack(get_fields(iter_state, _carry_fields(iter_state)))

  loop_inputs = (carry_layout.annotation(), params_layout.annotation())
  cond = sc.Function.build(keep_iterating, loop_inputs, Annotated[sc.DenseTensor, sc.TensorType((), BOOL), "go"], "keep_iterating")
  body = sc.Function.build(iteration, loop_inputs, loop_inputs[0], "iteration")
  first_carry = carry_layout.pack(get_fields(state, _carry_fields(state)))
  params = params_layout.pack(get_fields(state, _params_fields(state)))
  (last_carry,), _ = sc.while_loop(cond, body, (first_carry,), max_iter=settings.max_iter, params=(params,))
  set_fields(state, carry_layout.unpack(last_carry))

  # the loop ran out of iterations when it ended with status still UNSOLVED
  info.status = sc.where(sc.equal(info.status, const_int(Status.UNSOLVED)), const_int(Status.MAX_ITER_REACHED), info.status)

  # Report the results back in the units of the problem and the duals and slacks of the bounds where the problem has them
  preconditioner.unscale_results(problem, result)
  _restore_dual(problem, result)

  return info.status


# ------------------ the main loop's state ------------------
# The loop's body and the sc.cond of each early return see only their arguments: the fields below,
# named member__attribute (get_fields), which _copy_with sets on copies of the state's members. The
# carry is what an iteration changes, the params what it only reads. A matrix with no columns is left
# out. The KKT solver's fields are the backend's: its factor_fields and param_fields.

_VARIABLES = ("x", "y", "z_l", "z_u", "z_bl", "z_bu")
_SLACKS = ("s_l", "s_u", "s_bl", "s_bu")


def _carry_fields(state: _SolverState) -> dict[str, tuple[str, ...]]:
  """What an iteration changes."""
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
  """What an iteration only reads."""
  return params_fields(state.problem, state.kkt)


def params_fields(problem: Problem, kkt: KKT) -> dict[str, tuple[str, ...]]:
  """What the iterations only read, which setup and update write: the scaled data, the scaling, the diagonal of ``P`` and the KKT solver's ``param_fields``."""
  return {
    "problem": (
      "P_utri",
      *(("AT",) if problem.p > 0 else ()),
      *(("GT",) if problem.m > 0 else ()),
      "c",
      "b",
      # an inequality side with no finite bound is left out too
      *(("h_l",) if problem.n_h_l > 0 else ()),
      *(("h_u",) if problem.n_h_u > 0 else ()),
      "x_l",
      "x_u",
      "x_b_scaling",
    ),
    "preconditioner": ("c_inv", "delta", "delta_inv", "delta_b", "delta_b_inv"),
    "kkt_system": ("P_diag",),
    "kkt": kkt.param_fields(problem),
  }


class _SolverState(NamedTuple):
  """The whole state of the solver in one argument: the members of PIQP's ``SolverBase`` that the main loop reads or writes, the nested ones included."""

  problem: Problem
  result: Result
  info: Info  # result.info
  solver_vars: SolverVars
  res_nr: BasicVariables  # solver_vars.res_nr
  res: Variables  # solver_vars.res
  step: Variables  # solver_vars.step
  prox_vars: BasicVariables  # solver_vars.prox_vars
  delta_vars: BasicVariables  # solver_vars.delta_vars
  preconditioner: RuizEquilibration
  kkt_system: KKTSystem
  kkt: KKT


def _copy_with(state: _SolverState, values: dict[str, sc.Expr]) -> _SolverState:
  """Copies of the state's members with ``values`` set on them: how the loop's body and each branch hold their arguments."""
  copies = _SolverState._make(copy.copy(member) for member in state)
  copies.result.info = copies.info
  copies.solver_vars.res_nr = copies.res_nr
  copies.solver_vars.res = copies.res
  copies.solver_vars.step = copies.step
  copies.solver_vars.prox_vars = copies.prox_vars
  copies.solver_vars.delta_vars = copies.delta_vars
  set_fields(copies, values)
  return copies


def _keep_if(condition: sc.Expr, state: _SolverState, update: Callable[[_SolverState], None]) -> None:
  """PIQP's ``if (condition) update();`` for a cheap update: it runs on copies, and what it changed is kept where ``condition`` holds."""
  updated = _copy_with(state, {})
  update(updated)
  fields = _carry_fields(state)
  before, after = get_fields(state, fields), get_fields(updated, fields)
  set_fields(state, {key: sc.where(condition, after[key], value) for key, value in before.items() if after[key] is not value})


def _run_if(condition: sc.Expr, state: _SolverState, update: Callable[[_SolverState], None], name: str) -> None:
  """PIQP's ``if (condition) update();`` for an update that costs whole passes: ``update`` runs only when ``condition`` holds (sc.cond).

  Each branch is a generated procedure that takes and returns the whole state, which costs about a
  second of generation, so a cheap update uses `_keep_if`.
  """
  _return_if(~condition, state, update, name)


def _return_if(returned: sc.Expr, state: _SolverState, rest_of_iteration: Callable[[_SolverState], None], name: str) -> None:
  """PIQP's ``if (returned) return;``: the rest of the iteration runs only when ``returned`` does not hold (sc.cond)."""
  fields = _carry_fields(state)
  carry = get_fields(state, fields)

  def run_rest(values: dict[str, sc.Expr]) -> dict[str, sc.Expr]:
    copies = _copy_with(state, values)
    rest_of_iteration(copies)
    return get_fields(copies, fields)

  operands = {**carry, **get_fields(state, _params_fields(state))}
  set_fields(
    state,
    branch(returned, operands, if_false=run_rest, if_true=lambda values: {key: values[key] for key in carry}, outputs=Layout.of(carry), name=name),
  )


# ------------------ the stages of an iteration ------------------


def _initial_point(state: _SolverState, settings: Settings) -> None:
  """The initial point: a first solve, shifted so that the slacks and duals of the finite bounds are positive, and the proximal centers there."""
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

  # the right-hand side of the first solve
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

  # the finite bounds, the heads of their vectors
  h_l = index(np.arange(problem.n_h_l))
  h_u = index(np.arange(problem.n_h_u))
  bl = index(np.arange(problem.n_x_l))
  bu = index(np.arange(problem.n_x_u))
  prox_vars = solver_vars.prox_vars

  if problem.m + problem.n_x_l + problem.n_x_u > 0:
    delta_s = sc.const(0.0)
    if problem.n_h_l > 0:
      delta_s = std_max(delta_s, -result.s_l.min())
    if problem.n_h_u > 0:
      delta_s = std_max(delta_s, -result.s_u.min())
    if problem.n_x_l > 0:
      delta_s = std_max(delta_s, -sc.gather(result.s_bl, bl).min())
    if problem.n_x_u > 0:
      delta_s = std_max(delta_s, -sc.gather(result.s_bu, bu).min())
    delta_z = sc.const(0.0)
    if problem.n_h_l > 0:
      delta_z = std_max(delta_z, -result.z_l.min())
    if problem.n_h_u > 0:
      delta_z = std_max(delta_z, -result.z_u.min())
    if problem.n_x_l > 0:
      delta_z = std_max(delta_z, -sc.gather(result.z_bl, bl).min())
    if problem.n_x_u > 0:
      delta_z = std_max(delta_z, -sc.gather(result.z_bu, bu).min())

    # shift the finite bounds' entries
    if problem.n_h_l > 0:
      result.s_l = sc.index_add(result.s_l, h_l, sc.broadcast_to(delta_s, (problem.n_h_l,)))
      result.z_l = sc.index_add(result.z_l, h_l, sc.broadcast_to(delta_z, (problem.n_h_l,)))
    if problem.n_h_u > 0:
      result.s_u = sc.index_add(result.s_u, h_u, sc.broadcast_to(delta_s, (problem.n_h_u,)))
      result.z_u = sc.index_add(result.z_u, h_u, sc.broadcast_to(delta_z, (problem.n_h_u,)))
    if problem.n_x_l > 0:
      result.s_bl = sc.index_add(result.s_bl, bl, sc.broadcast_to(delta_s, (problem.n_x_l,)))
      result.z_bl = sc.index_add(result.z_bl, bl, sc.broadcast_to(delta_z, (problem.n_x_l,)))
    if problem.n_x_u > 0:
      result.s_bu = sc.index_add(result.s_bu, bu, sc.broadcast_to(delta_s, (problem.n_x_u,)))
      result.z_bu = sc.index_add(result.z_bu, bu, sc.broadcast_to(delta_z, (problem.n_x_u,)))

    info.mu = std_max(_calculate_mu(problem, result), 1e-10)

    # on each finite bound: c = z - delta_z, z = (c + sqrt(c^2 + 4 mu)) / 2, s = z - c
    if problem.n_h_l > 0:
      c = sc.gather(result.z_l, h_l) - delta_z
      z = (c + (c * c + 4.0 * info.mu).sqrt()) / 2.0
      result.z_l = sc.index_set(result.z_l, h_l, z)
      result.s_l = sc.index_set(result.s_l, h_l, z - c)
    if problem.n_h_u > 0:
      c = sc.gather(result.z_u, h_u) - delta_z
      z = (c + (c * c + 4.0 * info.mu).sqrt()) / 2.0
      result.z_u = sc.index_set(result.z_u, h_u, z)
      result.s_u = sc.index_set(result.s_u, h_u, z - c)
    if problem.n_x_l > 0:
      c = sc.gather(result.z_bl, bl) - delta_z
      z = (c + (c * c + 4.0 * info.mu).sqrt()) / 2.0
      result.z_bl = sc.index_set(result.z_bl, bl, z)
      result.s_bl = sc.index_set(result.s_bl, bl, z - c)
    if problem.n_x_u > 0:
      c = sc.gather(result.z_bu, bu) - delta_z
      z = (c + (c * c + 4.0 * info.mu).sqrt()) / 2.0
      result.z_bu = sc.index_set(result.z_bu, bu, z)
      result.s_bu = sc.index_set(result.s_bu, bu, z - c)

    info.mu = _calculate_mu(problem, result)

  # the proximal centers start at the initial point
  prox_vars.x = result.x
  prox_vars.y = result.y
  prox_vars.z_l = result.z_l
  prox_vars.z_u = result.z_u
  prox_vars.z_bl = set_head(prox_vars.z_bl, result.z_bl, problem.n_x_l)
  prox_vars.z_bu = set_head(prox_vars.z_bu, result.z_bu, problem.n_x_u)

  # PIQP's if (iter == 0) block runs at the start of the first iteration, before anything else
  # reads what it writes, so it runs here, once, before the loop
  _update_residuals_nr(problem, result, solver_vars, preconditioner, kkt)
  solver_vars.prox_c_x = solver_vars.cert_c_x
  solver_vars.prox_dual_lin = solver_vars.cert_dual_lin
  info.prev_primal_res = info.primal_res
  info.prev_dual_res = info.dual_res


def _prox_moves(info: Info) -> tuple[sc.Expr, sc.Expr]:
  """Whether the dual and the primal proximal centers move to the iterate after the first iteration: the regularized residual is well below the non-regularized one."""
  after_first_iteration = info.iter > 0
  return after_first_iteration & (info.primal_res_reg < 0.1 * info.primal_res), after_first_iteration & (info.dual_res_reg < 0.1 * info.dual_res)


def _move_prox_centers(state: _SolverState) -> None:
  """The centers that ``_prox_moves`` selects move, then the regularized residuals follow them."""
  move_dual_center, move_primal_center = _prox_moves(state.info)
  _keep_if(move_dual_center, state, lambda state: _update_dual_prox_center(state.problem, state.result, state.solver_vars))
  _keep_if(move_primal_center, state, lambda state: _update_primal_prox_center(state.result, state.solver_vars))
  _update_residuals_r(state.problem, state.result, state.solver_vars, state.preconditioner)


def _check_infeasibility(state: _SolverState, settings: Settings) -> None:
  """PIQP's ``if (iter > 0)`` check of the certificates: status PRIMAL_INFEASIBLE or DUAL_INFEASIBLE when one is found.

  As in PIQP, the cone tests and the products run only when the proximal step is a candidate.
  """
  candidates = _candidates(state.problem, settings, state.result, state.solver_vars, state.preconditioner)
  _run_if((state.info.iter > 0) & (candidates.primal | candidates.dual), state, lambda state: _certify(state, settings), "candidate")


def _certify(state: _SolverState, settings: Settings) -> None:
  # The status is still UNSOLVED here: the loop runs only while it is, and a solved iteration skips the check
  state.info.status = _check_infeasibility_certificates(state.problem, settings, state.result, state.solver_vars, state.preconditioner, state.kkt)


def _avoid_local_minimum(info: Info, settings: Settings) -> None:
  """Avoid possibility of converging to a local minimum: decrease the minimum regularization value."""
  lower = settings.reg_finetune_lower_limit
  primal_stuck = (info.no_primal_update > settings.reg_finetune_primal_update_threshold) & sc.equal(info.rho, info.reg_limit)
  dual_stuck = (info.no_dual_update > settings.reg_finetune_dual_update_threshold) & sc.equal(info.delta, info.reg_limit)
  stuck = (primal_stuck | dual_stuck) & sc.not_equal(info.reg_limit, lower)
  finetune = stuck & (info.dual_prox_inf < settings.infeasibility_threshold) & (info.primal_prox_inf < settings.infeasibility_threshold)
  info.reg_limit = sc.where(finetune, sc.const(lower), info.reg_limit)
  info.no_primal_update = sc.where(finetune, const_int(0), info.no_primal_update)
  info.no_dual_update = sc.where(finetune, const_int(0), info.no_dual_update)


def _pred_corr_step(state: _SolverState, settings: Settings) -> None:
  """The iteration once factorized: the predictor and corrector steps, the update of the iterate and of the regularization."""
  problem, result, info, solver_vars, kkt_system, kkt = state.problem, state.result, state.info, state.solver_vars, state.kkt_system, state.kkt
  res, step, prox_vars, delta_vars = state.res, state.step, state.prox_vars, state.delta_vars
  n_x_l, n_x_u = problem.n_x_l, problem.n_x_u

  # PIQP's regularization_changed: a retry raised the regularization. factor_retries counts those
  # retries and is zero when the factorization loop starts.
  regularization_changed = info.factor_retries > 0
  info.factor_retries = const_int(0)
  _run_if(
    regularization_changed,
    state,
    lambda state: _update_residuals_r(state.problem, state.result, state.solver_vars, state.preconditioner),
    "regularization_changed",
  )

  if problem.m + n_x_l + n_x_u > 0:
    # ------------------ predictor step ------------------
    res.s_l = -result.s_l * result.z_l
    res.s_u = -result.s_u * result.z_u
    res.s_bl = set_head(res.s_bl, -result.s_bl[:n_x_l] * result.z_bl[:n_x_l], n_x_l)
    res.s_bu = set_head(res.s_bu, -result.s_bu[:n_x_u] * result.z_bu[:n_x_u], n_x_u)

    kkt_system.solve(problem, settings, res, step, kkt)

    # step in the non-negative orthant
    alpha_s, alpha_z = _calculate_step(problem, result, step)

    # avoid getting to close to the boundary
    alpha_s = alpha_s * settings.tau
    alpha_z = alpha_z * settings.tau

    sigma = sc.dot(result.s_l + alpha_s * step.s_l, result.z_l + alpha_z * step.z_l)
    sigma = sigma + sc.dot(result.s_u + alpha_s * step.s_u, result.z_u + alpha_z * step.z_u)
    sigma = sigma + sc.dot(result.s_bl[:n_x_l] + alpha_s * step.s_bl[:n_x_l], result.z_bl[:n_x_l] + alpha_z * step.z_bl[:n_x_l])
    sigma = sigma + sc.dot(result.s_bu[:n_x_u] + alpha_s * step.s_bu[:n_x_u], result.z_bu[:n_x_u] + alpha_z * step.z_bu[:n_x_u])
    sigma = sigma / (info.mu * float(problem.n_h_l + problem.n_h_u + n_x_l + n_x_u))
    sigma = std_max(0.0, std_min(1.0, sigma))
    info.sigma = sigma * sigma * sigma

    # ------------------ corrector step ------------------
    sigma_mu = info.sigma * info.mu
    res.s_l = res.s_l + (-step.s_l * step.z_l + sigma_mu)
    res.s_u = res.s_u + (-step.s_u * step.z_u + sigma_mu)
    res.s_bl = set_head(res.s_bl, res.s_bl[:n_x_l] + (-step.s_bl[:n_x_l] * step.z_bl[:n_x_l] + sigma_mu), n_x_l)
    res.s_bu = set_head(res.s_bu, res.s_bu[:n_x_u] + (-step.s_bu[:n_x_u] * step.z_bu[:n_x_u] + sigma_mu), n_x_u)

    kkt_system.solve(problem, settings, res, step, kkt)

    # step in the non-negative orthant
    alpha_s, alpha_z = _calculate_step(problem, result, step)

    # avoid getting to close to the boundary
    info.primal_step = alpha_s * settings.tau
    info.dual_step = alpha_z * settings.tau

    # ------------------ update ------------------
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

    # displacement from the proximal centers, i.e., the proximal step,
    # used as candidate for the infeasibility certificates
    delta_vars.x = result.x - prox_vars.x
    delta_vars.y = result.y - prox_vars.y
    delta_vars.z_l = result.z_l - prox_vars.z_l
    delta_vars.z_u = result.z_u - prox_vars.z_u
    delta_vars.z_bl = set_head(delta_vars.z_bl, result.z_bl[:n_x_l] - prox_vars.z_bl[:n_x_l], n_x_l)
    delta_vars.z_bu = set_head(delta_vars.z_bu, result.z_bu[:n_x_u] - prox_vars.z_bu[:n_x_u], n_x_u)

    mu_prev = info.mu
    info.mu = _calculate_mu(problem, result)
    mu_rate = std_max(0.0, (mu_prev - info.mu) / mu_prev)

    # ------------------ update regularization ------------------
    _update_residuals_nr(problem, result, solver_vars, state.preconditioner, kkt)
    solver_vars.delta_c_x = solver_vars.cert_c_x - solver_vars.prox_c_x
    solver_vars.delta_dual_lin = solver_vars.cert_dual_lin - solver_vars.prox_dual_lin

    _update_regularization(state, settings, 1.0 - mu_rate, 1.0 - 0.666 * mu_rate, at_finetune_limit=True)
  else:
    # since there are no inequalities we can take full steps
    kkt_system.solve(problem, settings, res, step, kkt)

    info.primal_step = sc.const(1.0)
    info.dual_step = sc.const(1.0)
    result.x = result.x + info.primal_step * step.x
    result.y = result.y + info.dual_step * step.y

    delta_vars.x = result.x - prox_vars.x
    delta_vars.y = result.y - prox_vars.y

    # ------------------ update regularization ------------------
    _update_residuals_nr(problem, result, solver_vars, state.preconditioner, kkt)
    solver_vars.delta_c_x = solver_vars.cert_c_x - solver_vars.prox_c_x
    solver_vars.delta_dual_lin = solver_vars.cert_dual_lin - solver_vars.prox_dual_lin

    _update_regularization(state, settings, 0.1, 0.5, at_finetune_limit=False)


def _update_regularization(state: _SolverState, settings: Settings, decrease: Any, slow_decrease: Any, at_finetune_limit: bool) -> None:
  """PIQP's update of ``rho`` and ``delta``, the same for both but for their factors.

  When the dual (primal) residual improved, the primal (dual) proximal center moves to the iterate
  and ``rho`` (``delta``) is multiplied by ``decrease``; otherwise the no-update counter goes up and,
  early on or while the proximal step stays small, it is multiplied by ``slow_decrease``. Neither
  goes below ``reg_limit``. With ``at_finetune_limit``, a regularization at
  ``reg_finetune_lower_limit`` also moves its center.
  """
  info = state.info

  dual_improved = (info.dual_res < 0.95 * info.prev_dual_res) | ((info.dual_res < settings.eps_abs) | (info.dual_res_rel < settings.eps_rel))
  if at_finetune_limit:
    dual_improved = dual_improved | sc.equal(info.rho, settings.reg_finetune_lower_limit)
  _keep_if(dual_improved, state, lambda state: _update_primal_prox_center(state.result, state.solver_vars))
  slow = (info.iter < 5) | (info.dual_prox_inf < settings.infeasibility_threshold)
  rho_slow = sc.where(slow, std_max(info.reg_limit, slow_decrease * info.rho), info.rho)
  info.rho = sc.where(dual_improved, std_max(info.reg_limit, decrease * info.rho), rho_slow)
  info.no_primal_update = sc.where(dual_improved, info.no_primal_update, info.no_primal_update + const_int(1))

  primal_improved = (info.primal_res < 0.95 * info.prev_primal_res) | (
    (info.primal_res < settings.eps_abs) | (info.primal_res_rel < settings.eps_rel)
  )
  if at_finetune_limit:
    primal_improved = primal_improved | sc.equal(info.delta, settings.reg_finetune_lower_limit)
  _keep_if(primal_improved, state, lambda state: _update_dual_prox_center(state.problem, state.result, state.solver_vars))
  slow = (info.iter < 5) | (info.primal_prox_inf < settings.infeasibility_threshold)
  delta_slow = sc.where(slow, std_max(info.reg_limit, slow_decrease * info.delta), info.delta)
  info.delta = sc.where(primal_improved, std_max(info.reg_limit, decrease * info.delta), delta_slow)
  info.no_dual_update = sc.where(primal_improved, info.no_dual_update, info.no_dual_update + const_int(1))


def _calculate_mu(problem: Problem, result: Result) -> sc.Expr:
  """``calculate_mu``: the mean of s^T z over the finite bounds."""
  mu = sc.const(0.0)
  if problem.m > 0:
    mu = mu + sc.dot(result.s_l, result.z_l) + sc.dot(result.s_u, result.z_u)
  if problem.n_x_l > 0:
    bl = index(np.arange(problem.n_x_l))
    mu = mu + sc.dot(sc.gather(result.s_bl, bl), sc.gather(result.z_bl, bl))
  if problem.n_x_u > 0:
    bu = index(np.arange(problem.n_x_u))
    mu = mu + sc.dot(sc.gather(result.s_bu, bu), sc.gather(result.z_bu, bu))
  return mu / float(problem.n_h_l + problem.n_h_u + problem.n_x_l + problem.n_x_u)


# ------------------ the factorization loop ------------------


def _factorize(state: _SolverState, settings: Settings) -> None:
  """PIQP's factorization loop, ``while (!update_scalings_and_factor(...)) { retry }``: status NUMERICS when every retry failed."""
  problem = state.problem
  # carry: what the loop changes and solve reads after it. params: what it only reads.
  carry_fields = (
    # what the retry changes
    {"info": ("rho", "delta", "factor_retries", "reg_limit", "status"), "solver_vars": ("enable_iterative_refinement",)},
    # what KKTSystem.update_scalings_and_factor writes
    {"kkt_system": ("m_delta", "m_s_l", "m_s_u", "m_s_bl", "m_s_bu", "m_z_l_inv")},
    {"kkt_system": ("m_z_u_inv", "m_z_bl_inv", "m_z_bu_inv", "m_x_reg", "m_z_reg", "work_z", "use_iterative_refinement")},
    # what the backend's KKT.update_scalings_and_factor writes and its solve reads
    {"kkt": state.kkt.factor_fields},
  )
  params_fields = (
    # the scaled data and the parts of the KKT matrix that do not depend on the iterate
    {
      "problem": ("P_utri", "x_b_scaling", *(("GT",) if problem.m > 0 else ())),
      "kkt_system": ("P_diag",),
      "kkt": state.kkt.param_fields(problem),
    },
    # the iterate the scalings are computed from
    {"result": ("s_l", "s_u", "s_bl", "s_bu", "z_l", "z_u", "z_bl", "z_bu")},
  )
  carry = [get_fields(state, fields) for fields in carry_fields]
  carry[0] = {"factorized": const_bool(False), **carry[0]}
  params = [get_fields(state, fields) for fields in params_fields]
  carry_names, params_names = [list(group) for group in carry], [list(group) for group in params]

  # the declarations (name and type) of the loop's inputs, and the values as plain tuples
  carry_args, carry_values = declare(tuple(carry))
  params_args, params_values = declare(tuple(params))

  def not_factorized(carry_tree: Any, params_tree: Any) -> sc.Expr:
    """The loop's condition: go on while the last factorization failed and the retry has not given up."""
    values = named(carry_names, carry_tree)
    return ~values["factorized"] & sc.not_equal(values["info__status"], const_int(Status.NUMERICS))

  def factor(carry_tree: Any, params_tree: Any) -> Any:
    """The loop's body, on copies of the state that hold its arguments."""
    values = {**named(carry_names, carry_tree), **named(params_names, params_tree)}
    del values["factorized"]
    copies = _copy_with(state, values)
    factorized = _factor(copies, settings)
    out = {"factorized": factorized}
    for fields in carry_fields:
      out.update(get_fields(copies, fields))
    return nested(carry_names, out)

  cond = sc.Function.build(not_factorized, (carry_args, params_args), Annotated[sc.DenseTensor, sc.TensorType((), BOOL), "go"], "not_factorized")
  body = sc.Function.build(factor, (carry_args, params_args), carry_args, "factor")

  # A Scaly condition returns only its bool, so the body factorizes and the condition reads its flag:
  #   factorized = false
  #   while (!factorized && status != NUMERICS) { factorized = update_scalings_and_factor(...); if (!factorized) retry }
  # The retry ends the loop itself: the first try, one retry with iterative refinement, then
  # max_factor_retries retries with more regularization.
  (carry_values,), _ = sc.while_loop(cond, body, (carry_values,), max_iter=settings.max_factor_retries + 2, params=(params_values,))

  # the last carry back into the state
  final = named(carry_names, carry_values)
  del final["factorized"]
  set_fields(state, final)


def _factor(state: _SolverState, settings: Settings) -> sc.Expr:
  """One step of the loop: the scalings of the iterate and the factorization, then the retry if it failed."""
  info, solver_vars = state.info, state.solver_vars
  factorized = state.kkt_system.update_scalings_and_factor(
    state.problem, settings, solver_vars.enable_iterative_refinement, info.rho, info.delta, state.result, state.kkt
  )

  # retry, for the next step: first switch iterative refinement on, then raise the regularization
  # up to max_factor_retries times, then give up
  failed = ~factorized
  switch_refinement_on = failed & ~solver_vars.enable_iterative_refinement
  regularize = failed & solver_vars.enable_iterative_refinement & (info.factor_retries < settings.max_factor_retries)
  give_up = failed & solver_vars.enable_iterative_refinement & (info.factor_retries >= settings.max_factor_retries)
  solver_vars.enable_iterative_refinement = solver_vars.enable_iterative_refinement | switch_refinement_on
  info.delta = sc.where(regularize, 100.0 * info.delta, info.delta)
  info.rho = sc.where(regularize, 100.0 * info.rho, info.rho)
  info.factor_retries = sc.where(regularize, info.factor_retries + const_int(1), info.factor_retries)
  info.reg_limit = sc.where(regularize, std_min(10.0 * info.reg_limit, settings.eps_abs), info.reg_limit)
  info.status = sc.where(give_up, const_int(Status.NUMERICS), info.status)
  return factorized


# ------------------ the helpers of solve_impl ------------------


def _is_solved(info: Info, settings: Settings) -> sc.Expr:
  """The stopping test: the residuals, and the duality gap when it is checked, are within tolerance. Sets status SOLVED when it holds."""
  solved = ((info.primal_res < settings.eps_abs) | (info.primal_res_rel < settings.eps_rel)) & (
    (info.dual_res < settings.eps_abs) | (info.dual_res_rel < settings.eps_rel)
  )
  if settings.check_duality_gap:
    solved = solved & ((info.duality_gap < settings.eps_duality_gap_abs) | (info.duality_gap_rel < settings.eps_duality_gap_rel))
  info.status = sc.where(solved, const_int(Status.SOLVED), info.status)
  return solved


def _shift_from_boundary(z: sc.Expr, idx: np.ndarray, per_entry: bool) -> tuple[sc.Expr, sc.Expr]:
  """Add machine epsilon to the entries of ``z`` at ``idx`` below it (``per_entry``), or to all of them when any is; and whether any was."""
  if len(idx) == 0:
    return z, const_bool(False)
  eps = float(np.finfo(np.float64).eps)
  z_idx = sc.gather(z, index(idx))
  below = z_idx < eps
  shifted = any_true(below)
  z_idx = sc.where(below if per_entry else shifted, z_idx + eps, z_idx)
  return sc.index_set(z, index(idx), z_idx), shifted


def _calculate_step(problem: Problem, result: Result, step: Variables) -> tuple[sc.Expr, sc.Expr]:
  """``calculate_step``: the largest ``alpha_s`` and ``alpha_z`` up to one that keep the slacks and the duals nonnegative."""
  n_l, n_u = problem.n_x_l, problem.n_x_u
  alpha_s = sc.const(1.0)
  for s, ds in ((result.s_l, step.s_l), (result.s_u, step.s_u), (result.s_bl[:n_l], step.s_bl[:n_l]), (result.s_bu[:n_u], step.s_bu[:n_u])):
    alpha_s = std_min(alpha_s, masked_min(-s / ds, ds < 0))
  alpha_z = sc.const(1.0)
  for z, dz in ((result.z_l, step.z_l), (result.z_u, step.z_u), (result.z_bl[:n_l], step.z_bl[:n_l]), (result.z_bu[:n_u], step.z_bu[:n_u])):
    alpha_z = std_min(alpha_z, masked_min(-z / dz, dz < 0))
  return alpha_s, alpha_z


def _update_residuals_nr(problem: Problem, result: Result, solver_vars: SolverVars, preconditioner: RuizEquilibration, kkt: KKT) -> None:
  """``update_residuals_nr``: the non-regularized residuals, the objectives, the duality gap and the residual norms."""
  info, res_nr, pre = result.info, solver_vars.res_nr, preconditioner
  n_l, n_u = problem.n_x_l, problem.n_x_u
  l_idx, u_idx = problem.x_l_idx[:n_l], problem.x_u_idx[:n_u]

  # res_nr.y = -A x, work_x = A^T y
  res_nr.y, work_x = kkt.eval_A_xn_and_AT_xt(problem, -1.0, 1.0, result.x, result.y)
  # work_z = G x, work_x += G^T (z_u - z_l)
  z_u_minus_z_l = on_rows(result.z_u, problem.h_u_idx, problem.m) - on_rows(result.z_l, problem.h_l_idx, problem.m)
  work_z, work_x_2 = kkt.eval_G_xn_and_GT_xt(problem, 1.0, 1.0, result.x, z_u_minus_z_l)
  work_x = work_x + work_x_2

  # first part of the dual residual: res_nr.x = -P x
  res_nr.x = kkt.eval_P_x(problem, -1.0, result.x)
  dual_rel_norm = inf_norm(pre.unscale_dual_res(res_nr.x))

  # the primal and dual objectives and the duality gap
  tmp = -sc.dot(result.x, res_nr.x)  # x^T P x
  info.primal_obj = 0.5 * tmp
  info.dual_obj = -0.5 * tmp
  duality_gap_rel_norm = pre.unscale_cost(tmp.abs())
  tmp = sc.dot(problem.c, result.x)
  info.primal_obj = info.primal_obj + tmp
  solver_vars.cert_c_x = tmp
  duality_gap_rel_norm = std_max(duality_gap_rel_norm, pre.unscale_cost(tmp.abs()))
  terms = (
    sc.dot(problem.b, result.y),
    -sc.dot(problem.h_l, result.z_l),
    sc.dot(problem.h_u, result.z_u),
    -sc.dot(problem.x_l[:n_l], result.z_bl[:n_l]),
    sc.dot(problem.x_u[:n_u], result.z_bu[:n_u]),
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

  # dual residual: res_nr.x = -P x - c - (A^T y + G^T (z_u - z_l) - x_b_scaling z_bl + x_b_scaling z_bu)
  res_nr.x = res_nr.x - problem.c
  dual_rel_norm = std_max(dual_rel_norm, inf_norm(pre.unscale_dual_res(problem.c)))
  if n_l > 0:
    work_x = sc.index_add(work_x, index(l_idx), -(sc.gather(problem.x_b_scaling, index(l_idx)) * result.z_bl[:n_l]))
  if n_u > 0:
    work_x = sc.index_add(work_x, index(u_idx), sc.gather(problem.x_b_scaling, index(u_idx)) * result.z_bu[:n_u])
  dual_rel_norm = std_max(dual_rel_norm, inf_norm(pre.unscale_dual_res(work_x)))
  res_nr.x = res_nr.x - work_x

  # primal residual: res_nr.y = b - A x
  primal_rel_norm = inf_norm(pre.unscale_primal_res_eq(res_nr.y))
  res_nr.y = res_nr.y + problem.b
  primal_rel_norm = std_max(primal_rel_norm, inf_norm(pre.unscale_primal_res_eq(problem.b)))

  # res_nr.z_l = G x - h_l - s_l and res_nr.z_u = h_u - G x - s_u on the finite bounds.
  # PIQP takes these unscaled entries into primal_rel_norm signed, without abs.
  for name, Gx, h, s, sign, h_idx in (
    ("z_l", work_z, problem.h_l, result.s_l, -1.0, problem.h_l_idx),
    ("z_u", -work_z, problem.h_u, result.s_u, 1.0, problem.h_u_idx),
  ):
    if len(h_idx) > 0:
      r = at_rows(Gx, h_idx)
      for v in (r, h, s):
        primal_rel_norm = std_max(primal_rel_norm, pre.unscale_primal_res_ineq(v, h_idx).max())
      setattr(res_nr, name, r + (sign * h - s))

  # res_nr.z_bl = x_b_scaling x - x_l - s_bl and res_nr.z_bu = x_u - x_b_scaling x - s_bu on the heads
  if n_l > 0:
    r = sc.gather(problem.x_b_scaling, index(l_idx)) * sc.gather(result.x, index(l_idx))
    for v in (r, problem.x_l[:n_l], result.s_bl[:n_l]):
      primal_rel_norm = std_max(primal_rel_norm, pre.unscale_primal_res_b_i(v, l_idx).max())
    res_nr.z_bl = set_head(res_nr.z_bl, r + (-problem.x_l[:n_l] - result.s_bl[:n_l]), n_l)
  if n_u > 0:
    r = -sc.gather(problem.x_b_scaling, index(u_idx)) * sc.gather(result.x, index(u_idx))
    for v in (r, problem.x_u[:n_u], result.s_bu[:n_u]):
      primal_rel_norm = std_max(primal_rel_norm, pre.unscale_primal_res_b_i(v, u_idx).max())
    res_nr.z_bu = set_head(res_nr.z_bu, r + (problem.x_u[:n_u] - result.s_bu[:n_u]), n_u)

  info.prev_primal_res = info.primal_res
  info.prev_dual_res = info.dual_res

  info.primal_res = _primal_res(problem, preconditioner, res_nr)
  info.primal_res_rel = info.primal_res / std_max(1.0, primal_rel_norm)

  info.dual_res = _dual_res(preconditioner, res_nr)
  info.dual_res_rel = info.dual_res / std_max(1.0, dual_rel_norm)


def _update_residuals_r(problem: Problem, result: Result, solver_vars: SolverVars, preconditioner: RuizEquilibration) -> None:
  """``update_residuals_r``: the residuals regularized by the proximal terms, their norms and the proximal infeasibility measures."""
  info, res, res_nr, prox, pre = result.info, solver_vars.res, solver_vars.res_nr, solver_vars.prox_vars, preconditioner
  n_l, n_u = problem.n_x_l, problem.n_x_u

  res.x = res_nr.x - info.rho * (result.x - prox.x)
  res.y = res_nr.y - info.delta * (prox.y - result.y)
  res.z_l = res_nr.z_l - info.delta * (prox.z_l - result.z_l)
  res.z_u = res_nr.z_u - info.delta * (prox.z_u - result.z_u)
  res.z_bl = set_head(res.z_bl, res_nr.z_bl[:n_l] - info.delta * (prox.z_bl[:n_l] - result.z_bl[:n_l]), n_l)
  res.z_bu = set_head(res.z_bu, res_nr.z_bu[:n_u] - info.delta * (prox.z_bu[:n_u] - result.z_bu[:n_u]), n_u)

  primal_rel_scaling = sc.where(info.primal_res_rel > 0, info.primal_res / info.primal_res_rel, 1.0)
  dual_rel_scaling = sc.where(info.dual_res_rel > 0, info.dual_res / info.dual_res_rel, 1.0)

  info.primal_res_reg = _primal_res(problem, preconditioner, res)
  info.primal_res_reg_rel = info.primal_res_reg / primal_rel_scaling
  info.dual_res_reg = _dual_res(preconditioner, res)
  info.dual_res_reg_rel = info.dual_res_reg / dual_rel_scaling

  # primal_prox_inf and dual_prox_inf: how far the iterate is from the proximal centers, unscaled.
  # The box entries count signed, as in PIQP.
  primal_prox_inf = inf_norm(pre.unscale_dual_eq(prox.y - result.y))
  primal_prox_inf = std_max(primal_prox_inf, inf_norm(pre.unscale_dual_ineq(prox.z_l - result.z_l, problem.h_l_idx)))
  primal_prox_inf = std_max(primal_prox_inf, inf_norm(pre.unscale_dual_ineq(prox.z_u - result.z_u, problem.h_u_idx)))
  if n_l > 0:
    primal_prox_inf = std_max(primal_prox_inf, pre.unscale_dual_b_i(prox.z_bl[:n_l] - result.z_bl[:n_l], problem.x_l_idx[:n_l]).max())
  if n_u > 0:
    primal_prox_inf = std_max(primal_prox_inf, pre.unscale_dual_b_i(prox.z_bu[:n_u] - result.z_bu[:n_u], problem.x_u_idx[:n_u]).max())
  info.primal_prox_inf = primal_prox_inf * info.delta
  info.dual_prox_inf = inf_norm(pre.unscale_primal(result.x - prox.x)) * info.rho


def _primal_res(problem: Problem, preconditioner: RuizEquilibration, r: BasicVariables) -> sc.Expr:
  """``primal_res_nr`` (``r = res_nr``) and ``primal_res_r`` (``r = res``): the unscaled primal residual. The box entries count signed, as in PIQP."""
  n_l, n_u = problem.n_x_l, problem.n_x_u
  norm = inf_norm(preconditioner.unscale_primal_res_eq(r.y))
  norm = std_max(norm, inf_norm(preconditioner.unscale_primal_res_ineq(r.z_l, problem.h_l_idx)))
  norm = std_max(norm, inf_norm(preconditioner.unscale_primal_res_ineq(r.z_u, problem.h_u_idx)))
  if n_l > 0:
    norm = std_max(norm, preconditioner.unscale_primal_res_b_i(r.z_bl[:n_l], problem.x_l_idx[:n_l]).max())
  if n_u > 0:
    norm = std_max(norm, preconditioner.unscale_primal_res_b_i(r.z_bu[:n_u], problem.x_u_idx[:n_u]).max())
  return norm


def _dual_res(preconditioner: RuizEquilibration, r: BasicVariables) -> sc.Expr:
  """``dual_res_nr`` (``r = res_nr``) and ``dual_res_r`` (``r = res``): the unscaled dual residual."""
  return inf_norm(preconditioner.unscale_dual_res(r.x))


def _update_primal_prox_center(result: Result, solver_vars: SolverVars) -> None:
  """``update_primal_prox_center``: the primal proximal center moves to the iterate."""
  solver_vars.prox_vars.x = result.x
  solver_vars.prox_c_x = solver_vars.cert_c_x


def _update_dual_prox_center(problem: Problem, result: Result, solver_vars: SolverVars) -> None:
  """``update_dual_prox_center``: the dual proximal centers move to the iterate."""
  prox = solver_vars.prox_vars
  prox.y = result.y
  prox.z_l = result.z_l
  prox.z_u = result.z_u
  prox.z_bl = set_head(prox.z_bl, result.z_bl, problem.n_x_l)
  prox.z_bu = set_head(prox.z_bu, result.z_bu, problem.n_x_u)
  solver_vars.prox_dual_lin = solver_vars.cert_dual_lin


class _Candidates(NamedTuple):
  """The tests of the certificates before their cones: the norms and tolerances, and whether the proximal step may certify primal or dual infeasibility."""

  norm_dual: sc.Expr
  eps_p: sc.Expr
  primal: sc.Expr
  norm_dx: sc.Expr
  eps_d: sc.Expr
  dual: sc.Expr


def _candidates(problem: Problem, settings: Settings, result: Result, solver_vars: SolverVars, preconditioner: RuizEquilibration) -> _Candidates:
  """The first tests of ``check_infeasibility_certificates``, which PIQP runs at every iteration after the first."""
  info, dv, pre = result.info, solver_vars.delta_vars, preconditioner
  n_l, n_u = problem.n_x_l, problem.n_x_u
  l_idx, u_idx = problem.x_l_idx[:n_l], problem.x_u_idx[:n_u]

  # ------------------ primal infeasibility candidate ------------------
  norm_dual = inf_norm(pre.unscale_dual_eq(dv.y))
  norm_dual = std_max(norm_dual, inf_norm(pre.unscale_dual_ineq(dv.z_l, problem.h_l_idx)))
  norm_dual = std_max(norm_dual, inf_norm(pre.unscale_dual_ineq(dv.z_u, problem.h_u_idx)))
  norm_dual = std_max(norm_dual, inf_norm(pre.unscale_dual_b_i(dv.z_bl[:n_l], l_idx)))
  norm_dual = std_max(norm_dual, inf_norm(pre.unscale_dual_b_i(dv.z_bu[:n_u], u_idx)))
  eps_p = settings.eps_primal_inf * norm_dual
  # b^T dy - h_l^T dz_l + h_u^T dz_u - x_l^T dz_bl + x_u^T dz_bu, reused from the residual calculation
  farkas_obj = pre.unscale_cost(solver_vars.delta_dual_lin)
  # Large dual ascent steps of a converging method can look like a certificate,
  # hence, we only accept a certificate if the primal residual stalls.
  primal_stalled = info.primal_res >= 0.95 * info.prev_primal_res
  primal = primal_stalled & (norm_dual > 0) & (farkas_obj < -eps_p)

  # ------------------ dual infeasibility candidate ------------------
  norm_dx = inf_norm(pre.unscale_primal(dv.x))
  eps_d = settings.eps_dual_inf * norm_dx
  dual_stalled = info.dual_res >= 0.95 * info.prev_dual_res
  dual = dual_stalled & (norm_dx > 0) & (pre.unscale_cost(solver_vars.delta_c_x) < -eps_d)
  return _Candidates(norm_dual, eps_p, primal, norm_dx, eps_d, dual)


def _check_infeasibility_certificates(
  problem: Problem, settings: Settings, result: Result, solver_vars: SolverVars, preconditioner: RuizEquilibration, kkt: KKT
) -> sc.Expr:
  """``check_infeasibility_certificates``: the status the proximal step ``delta_vars`` certifies, primal or dual infeasible, or unsolved.

  PIQP returns at the first test that fails; here every test is computed and combined. A certificate
  found is stored in ``result``, as PIQP's ``store_*_infeasibility_certificate`` do.
  """
  dv, pre = solver_vars.delta_vars, preconditioner
  n_l, n_u = problem.n_x_l, problem.n_x_u
  l_idx, u_idx = problem.x_l_idx[:n_l], problem.x_u_idx[:n_u]
  norm_dual, eps_p, primal_candidate, norm_dx, eps_d, dual_candidate = _candidates(problem, settings, result, solver_vars, preconditioner)

  # ------------------ primal infeasibility candidate ------------------
  dz_l, dz_u = pre.unscale_dual_ineq(dv.z_l, problem.h_l_idx), pre.unscale_dual_ineq(dv.z_u, problem.h_u_idx)
  dz_bl, dz_bu = pre.unscale_dual_b_i(dv.z_bl[:n_l], l_idx), pre.unscale_dual_b_i(dv.z_bu[:n_u], u_idx)
  # dz_u - dz_l on the rows of G
  solver_vars.cert_work_m_1 = zeros(problem.m)
  if problem.n_h_l > 0:
    solver_vars.cert_work_m_1 = sc.index_add(solver_vars.cert_work_m_1, index(problem.h_l_idx), -dv.z_l)
  if problem.n_h_u > 0:
    solver_vars.cert_work_m_1 = sc.index_add(solver_vars.cert_work_m_1, index(problem.h_u_idx), dv.z_u)
  # dual cone: dz >= 0
  primal_candidate = primal_candidate & all_true(dz_l >= -eps_p) & all_true(dz_u >= -eps_p)
  primal_candidate = primal_candidate & all_true(dz_bl >= -eps_p) & all_true(dz_bu >= -eps_p)

  # ------------------ dual infeasibility candidate ------------------
  dx = pre.unscale_primal(dv.x)
  # recession cone of the variable bounds
  if n_l > 0:
    dual_candidate = dual_candidate & all_true(sc.gather(dx, index(l_idx)) >= -eps_d)
  if n_u > 0:
    dual_candidate = dual_candidate & all_true(sc.gather(dx, index(u_idx)) <= eps_d)

  # cert_work_p = A dx, cert_work_n_1 = A^T dy, cert_work_m_2 = G dx, cert_work_n_2 = G^T (dz_u - dz_l)
  solver_vars.cert_work_p, solver_vars.cert_work_n_1 = kkt.eval_A_xn_and_AT_xt(problem, 1.0, 1.0, dv.x, dv.y)
  solver_vars.cert_work_m_2, solver_vars.cert_work_n_2 = kkt.eval_G_xn_and_GT_xt(problem, 1.0, 1.0, dv.x, solver_vars.cert_work_m_1)

  # primal: A^T dy + G^T (dz_u - dz_l) - x_b_scaling dz_bl + x_b_scaling dz_bu = 0
  solver_vars.cert_work_n_1 = solver_vars.cert_work_n_1 + solver_vars.cert_work_n_2
  if n_l > 0:
    solver_vars.cert_work_n_1 = sc.index_add(solver_vars.cert_work_n_1, index(l_idx), -(sc.gather(problem.x_b_scaling, index(l_idx)) * dv.z_bl[:n_l]))
  if n_u > 0:
    solver_vars.cert_work_n_1 = sc.index_add(solver_vars.cert_work_n_1, index(u_idx), sc.gather(problem.x_b_scaling, index(u_idx)) * dv.z_bu[:n_u])
  primal_infeasible = primal_candidate & (inf_norm(pre.unscale_dual_res(solver_vars.cert_work_n_1)) <= eps_p)

  # dual: A dx = 0, (G dx)_i >= 0 for finite h_l, (G dx)_i <= 0 for finite h_u, P dx = 0
  dual_infeasible = dual_candidate & ~primal_infeasible & (inf_norm(pre.unscale_primal_res_eq(solver_vars.cert_work_p)) <= eps_d)
  G_dx = solver_vars.cert_work_m_2
  dual_infeasible = dual_infeasible & all_true(pre.unscale_primal_res_ineq(at_rows(G_dx, problem.h_l_idx), problem.h_l_idx) >= -eps_d)
  dual_infeasible = dual_infeasible & all_true(pre.unscale_primal_res_ineq(at_rows(G_dx, problem.h_u_idx), problem.h_u_idx) <= eps_d)
  P_dx = kkt.eval_P_x(problem, 1.0, dv.x)
  dual_infeasible = dual_infeasible & (inf_norm(pre.unscale_dual_res(P_dx)) <= eps_d)

  # store_primal_infeasibility_certificate: the duals become (dy, dz) / norm_dual
  result.y = sc.where(primal_infeasible, dv.y / norm_dual, result.y)
  result.z_l = sc.where(primal_infeasible, dv.z_l / norm_dual, result.z_l)
  result.z_u = sc.where(primal_infeasible, dv.z_u / norm_dual, result.z_u)
  result.z_bl = sc.where(primal_infeasible, set_head(result.z_bl, dv.z_bl[:n_l] / norm_dual, n_l), result.z_bl)
  result.z_bu = sc.where(primal_infeasible, set_head(result.z_bu, dv.z_bu[:n_u] / norm_dual, n_u), result.z_bu)
  # store_dual_infeasibility_certificate: x becomes dx / norm_dx
  result.x = sc.where(dual_infeasible, dv.x / norm_dx, result.x)

  status = sc.where(dual_infeasible, const_int(Status.DUAL_INFEASIBLE), const_int(Status.UNSOLVED))
  return sc.where(primal_infeasible, const_int(Status.PRIMAL_INFEASIBLE), status)


def _restore_dual(problem: Problem, result: Result) -> None:
  """PIQP's ``restore_dual``: an inactive bound gets slack INF, and the duals and slacks move to their row's or variable's index."""
  # an inactive constraint has z = 0 (an infinite bound never becomes active): its slack is infinite.
  # A side with no finite bound stays empty.
  for side, h_idx in (("l", problem.h_l_idx), ("u", problem.h_u_idx)):
    if len(h_idx) > 0:
      z = on_rows(getattr(result, f"z_{side}"), h_idx, problem.m)
      s = on_rows(getattr(result, f"s_{side}"), h_idx, problem.m)
      setattr(result, f"z_{side}", z)
      setattr(result, f"s_{side}", sc.where(sc.equal(z, 0.0), sc.const(np.full(problem.m, INF)), s))

  # Only the finite box bounds are stored, PIQP's first n_x_l (n_x_u) entries: the rest of the n gets
  # z = 0 and s = INF, and PIQP's swaps then move entry i to x_l_idx[i]. The indices are known at
  # generation, so the swaps become one gather.
  result.z_bl, result.s_bl = _box_to_variables(result.z_bl, result.s_bl, problem.n, problem.x_l_idx[: problem.n_x_l])
  result.z_bu, result.s_bu = _box_to_variables(result.z_bu, result.s_bu, problem.n, problem.x_u_idx[: problem.n_x_u])


def _box_to_variables(z_b: sc.Expr, s_b: sc.Expr, n: int, idx: np.ndarray) -> tuple[sc.Expr, sc.Expr]:
  """``restore_dual`` for one side of the box bounds: the tail set to z = 0 and s = INF, then entry i swapped with entry idx[i], from the last i down."""
  n_b = len(idx)
  if n_b < n:
    z_b = sc.concat([z_b, zeros(n - n_b)]) if n_b else zeros(n)
    s_b = sc.concat([s_b, sc.const(np.full(n - n_b, INF))]) if n_b else sc.const(np.full(n, INF))
  # order[k] is the entry that ends up at k after the swaps
  order = np.arange(n)
  for i in reversed(range(n_b)):
    order[[i, idx[i]]] = order[[idx[i], i]]
  if np.array_equal(order, np.arange(n)):
    return z_b, s_b
  return sc.gather(z_b, index(order)), sc.gather(s_b, index(order))
