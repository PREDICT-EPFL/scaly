"""PIQP 0.7.0 proximal interior-point iteration written idiomatically in Scaly (adapted from ``solver.tpp``, Copyright (c) 2023, EPFL, BSD-2)."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from ....function.sugar import cond, while_loop
from ....ir.expr import (
  Expr,
  all_ as sc_all,
  any_ as sc_any,
  clip,
  dot,
  equal,
  index_add,
  index_set,
  norm_inf,
  not_equal,
  tree_map,
  where,
  zeros,
)
from ..common import INF, const_bool, const_int, index, masked_min, on_rows, std_max, std_min
from .data import QPForm
from .kkt_system import KKTState, factor_kkt_system, solve_kkt_system, zero_kkt_state
from .preconditioner import (
  unscale_cost,
  unscale_dual_box,
  unscale_dual_eq,
  unscale_dual_ineq,
  unscale_dual_res,
  unscale_primal,
  unscale_primal_res_box,
  unscale_primal_res_eq,
  unscale_primal_res_ineq,
  unscale_variables,
)
from .types import Info, PrimalDual, QPData, QPSettings, Result, RuntimeQPSettings, Sides, Status, Variables


class _LoopState(NamedTuple):
  vars: Variables
  info: Info
  res_nr: PrimalDual
  res: Variables
  prox: PrimalDual
  delta_vars: PrimalDual
  cert_c_x: Expr
  cert_dual_lin: Expr
  prox_c_x: Expr
  prox_dual_lin: Expr
  delta_c_x: Expr
  delta_dual_lin: Expr
  enable_ir: Expr


class _FactorCarry(NamedTuple):
  factorized: Expr
  rho: Expr
  delta: Expr
  factor_retries: Expr
  reg_limit: Expr
  status: Expr
  enable_ir: Expr
  kkt: KKTState


def _side_masks(form: QPForm, data: QPData) -> tuple[tuple[bool, Expr], tuple[bool, Expr], tuple[bool, Expr], tuple[bool, Expr]]:
  return (
    (form.has_h_l_mask, data.ineq.h_l_mask),
    (form.has_h_u_mask, data.ineq.h_u_mask),
    (form.has_x_l_mask, data.ineq.x_l_mask),
    (form.has_x_u_mask, data.ineq.x_u_mask),
  )


def _masked(vec: Expr, has_mask: bool, mask: Expr) -> Expr:
  return vec * mask if has_mask else vec


def _mask_sides(sides: Sides, form: QPForm, data: QPData) -> Sides:
  return Sides(*(_masked(v, hm, m) for v, (hm, m) in zip(sides, _side_masks(form, data), strict=True)))


def _sides_dot(a: Sides, b: Sides) -> Expr:
  total = Expr.const(0.0)
  for x, y in zip(a, b, strict=True):
    if x.size > 0:
      total = total + dot(x, y)
  return total


def _active_count(form: QPForm, data: QPData) -> Expr:
  counts = (form.n_h_l, form.n_h_u, form.n_x_l, form.n_x_u)
  if not form.has_runtime_masks:
    return Expr.const(float(sum(counts)))
  total = Expr.const(0.0)
  for count, (has_mask, mask) in zip(counts, _side_masks(form, data), strict=True):
    if count > 0:
      total = total + (mask.sum() if has_mask else Expr.const(float(count)))
  return std_max(total, 1.0)


def _initial_info(settings: QPSettings, status: Expr) -> Info:
  z0 = Expr.const(0.0)
  i0 = const_int(0)
  return Info(
    status=status,
    iter=i0,
    rho=Expr.const(settings.rho_init),
    delta=Expr.const(settings.delta_init),
    mu=z0,
    sigma=z0,
    primal_step=z0,
    dual_step=z0,
    primal_res=z0,
    primal_res_rel=z0,
    dual_res=z0,
    dual_res_rel=z0,
    primal_res_reg=z0,
    primal_res_reg_rel=z0,
    dual_res_reg=z0,
    dual_res_reg_rel=z0,
    primal_prox_inf=z0,
    dual_prox_inf=z0,
    prev_primal_res=z0,
    prev_dual_res=z0,
    primal_obj=z0,
    dual_obj=z0,
    duality_gap=z0,
    duality_gap_rel=z0,
    factor_retries=i0,
    reg_limit=Expr.const(settings.reg_lower_limit),
    no_primal_update=i0,
    no_dual_update=i0,
  )


def solve(form: QPForm, data: QPData, settings: QPSettings, runtime: RuntimeQPSettings | None = None) -> Result:
  """Run PIQP 0.7.0's proximal interior-point method and return restored ``Result(variables, info)``."""
  rt = RuntimeQPSettings.from_settings(settings) if runtime is None else runtime
  sizes = form.variable_sizes()

  status = Expr.const(Status.UNSOLVED)
  status = where(data.ineq.bounds_crossed, Status.PRIMAL_INFEASIBLE, status)
  status = where(data.ineq.bounds_nan, Status.NUMERICS, status)

  ones_sides = Sides(
    Expr.const(np.ones(form.n_h_l)),
    Expr.const(np.ones(form.n_h_u)),
    Expr.const(np.ones(form.n_x_l)),
    Expr.const(np.ones(form.n_x_u)),
  )
  init_vars = Variables(zeros(form.n), zeros(form.p), *ones_sides, *ones_sides)
  z0 = Expr.const(0.0)
  state = _LoopState(
    vars=init_vars,
    info=_initial_info(settings, status),
    res_nr=PrimalDual.zeros(*sizes),
    res=Variables.zeros(*sizes),
    prox=PrimalDual.zeros(*sizes),
    delta_vars=PrimalDual.zeros(*sizes),
    cert_c_x=z0,
    cert_dual_lin=z0,
    prox_c_x=z0,
    prox_dual_lin=z0,
    delta_c_x=z0,
    delta_dual_lin=z0,
    enable_ir=const_bool(settings.iterative_refinement_always_enabled),
  )

  def start_solve() -> _LoopState:
    st, kkt = _factorize(form, data, settings, rt, state)
    return cond(not_equal(st.info.status, Status.NUMERICS), (lambda: st, lambda: _initial_point(form, data, settings, st, kkt)))

  state = cond(equal(state.info.status, Status.UNSOLVED), (lambda: state, start_solve))

  def iteration(st: _LoopState) -> _LoopState:
    return _iteration(form, data, settings, rt, st)

  state, _ = while_loop(
    lambda st: (st.info.iter < rt.max_iter) & equal(st.info.status, Status.UNSOLVED),
    iteration,
    state,
    max_iter=settings.compiled_max_iter,
  )

  info = state.info._replace(status=where(equal(state.info.status, Status.UNSOLVED), Status.MAX_ITER_REACHED, state.info.status))
  v = unscale_variables(form, data.scaling, state.vars)

  # Undo tiny-cost normalization on duals and reported objective/residuals (exact no-op when cost_boost == 1.0).
  inv_boost = 1.0 / data.scaling.cost_boost
  v = v._replace(y=v.y * inv_boost).with_z(tree_map(lambda z: z * inv_boost, v.z_sides))
  info = info._replace(
    primal_obj=info.primal_obj * inv_boost,
    dual_obj=info.dual_obj * inv_boost,
    duality_gap=info.duality_gap * inv_boost,
    dual_res=info.dual_res * inv_boost,
  )
  return Result(_restore_dual(form, data, v), info)


def _iteration(form: QPForm, data: QPData, settings: QPSettings, rt: RuntimeQPSettings, st: _LoopState) -> _LoopState:
  solved = _is_solved(st.info, settings, rt)
  st = st._replace(info=st.info._replace(status=where(solved, Status.SOLVED, st.info.status)))

  def on_unsolved() -> _LoopState:
    st1 = _update_residuals_r(form, data, st)
    infeas = _check_infeasibility_certificates(form, data, rt, st1)
    return where(st1.info.iter > 0, infeas, st1)

  st = cond(~solved, (lambda: st, on_unsolved))

  def rest() -> _LoopState:
    move_dual, move_primal = _prox_moves(st.info)
    st1 = cond(move_dual | move_primal, (lambda: st, lambda: _move_prox_centers(form, data, st)))
    info = st1.info._replace(iter=st1.info.iter + const_int(1))

    v = st1.vars
    shifted_z, shifted_flags = zip(
      *(_shift_from_boundary(z, per_entry=pe) for z, pe in zip(v.z_sides, (True, True, False, False), strict=True)),
      strict=True,
    )
    v = v.with_z(Sides(*shifted_z))
    any_shifted = shifted_flags[0] | shifted_flags[1] | shifted_flags[2] | shifted_flags[3]
    info = info._replace(mu=where(any_shifted, _calculate_mu(form, data, v), info.mu))
    info = _avoid_local_minimum(info, settings)

    st2, kkt = _factorize(form, data, settings, rt, st1._replace(vars=v, info=info))
    return cond(not_equal(st2.info.status, Status.NUMERICS), (lambda: st2, lambda: _pred_corr_step(form, data, settings, rt, st2, kkt)))

  return cond(equal(st.info.status, Status.UNSOLVED), (lambda: st, rest))


def _initial_point(form: QPForm, data: QPData, settings: QPSettings, st: _LoopState, kkt: KKTState) -> _LoopState:
  rhs = Variables(
    x=-data.cost.c,
    y=data.eq.b,
    z_l=-data.ineq.h_l,
    z_u=data.ineq.h_u,
    z_bl=-data.ineq.x_l,
    z_bu=data.ineq.x_u,
    s_l=zeros(form.n_h_l),
    s_u=zeros(form.n_h_u),
    s_bl=zeros(form.n_x_l),
    s_bu=zeros(form.n_x_u),
  )
  v, ok_solve = solve_kkt_system(form, data, settings, kkt, rhs)
  info = st.info._replace(factor_retries=const_int(0))

  if form.m + form.n_x_l + form.n_x_u > 0:
    delta_s = Expr.const(0.0)
    delta_z = Expr.const(0.0)
    for s_side, z_side in zip(_mask_sides(v.s_sides, form, data), _mask_sides(v.z_sides, form, data), strict=True):
      if s_side.size > 0:
        delta_s = std_max(delta_s, -s_side.min())
        delta_z = std_max(delta_z, -z_side.min())

    v = v.with_s(tree_map(lambda s: s + delta_s if s.size > 0 else s, v.s_sides)).with_z(
      tree_map(lambda z: z + delta_z if z.size > 0 else z, v.z_sides)
    )
    mu = std_max(_calculate_mu(form, data, v), 1e-10)

    def _push_pair(z_cur: Expr, has_mask: bool, mask: Expr) -> tuple[Expr, Expr]:
      if z_cur.size == 0:
        return z_cur, z_cur
      c_val = z_cur - delta_z
      z_new = (c_val + (c_val * c_val + 4.0 * mu).sqrt()) / 2.0
      s_new = z_new - c_val
      if has_mask:
        active = mask > 0.5
        z_new, s_new = where(active, z_new, 1.0), where(active, s_new, 1.0)
      return z_new, s_new

    pushed_z, pushed_s = zip(*(_push_pair(z, hm, m) for z, (hm, m) in zip(v.z_sides, _side_masks(form, data), strict=True)), strict=True)
    v = v.with_z(Sides(*pushed_z)).with_s(Sides(*pushed_s))
    info = info._replace(mu=_calculate_mu(form, data, v))

  st_ok = st._replace(vars=v, info=info, res=rhs, prox=v.primal_dual)
  st_ok = _update_residuals_nr(form, data, st_ok)
  st_ok = st_ok._replace(
    prox_c_x=st_ok.cert_c_x,
    prox_dual_lin=st_ok.cert_dual_lin,
    info=st_ok.info._replace(prev_primal_res=st_ok.info.primal_res, prev_dual_res=st_ok.info.dual_res),
  )
  return where(ok_solve, st_ok, st._replace(info=st.info._replace(status=const_int(Status.NUMERICS))))


def _prox_moves(info: Info) -> tuple[Expr, Expr]:
  after_first = info.iter > 0
  return after_first & (info.primal_res_reg < 0.1 * info.primal_res), after_first & (info.dual_res_reg < 0.1 * info.dual_res)


def _move_prox_centers(form: QPForm, data: QPData, st: _LoopState) -> _LoopState:
  move_dual, move_primal = _prox_moves(st.info)
  pd = st.vars.primal_dual
  prox = st.prox._replace(
    x=where(move_primal, pd.x, st.prox.x),
    y=where(move_dual, pd.y, st.prox.y),
  ).with_z(where(move_dual, pd.z_sides, st.prox.z_sides))
  st = st._replace(
    prox=prox,
    prox_c_x=where(move_primal, st.cert_c_x, st.prox_c_x),
    prox_dual_lin=where(move_dual, st.cert_dual_lin, st.prox_dual_lin),
  )
  return _update_residuals_r(form, data, st)


def _avoid_local_minimum(info: Info, settings: QPSettings) -> Info:
  lower = settings.reg_finetune_lower_limit
  primal_stuck = (info.no_primal_update > settings.reg_finetune_primal_update_threshold) & equal(info.rho, info.reg_limit)
  dual_stuck = (info.no_dual_update > settings.reg_finetune_dual_update_threshold) & equal(info.delta, info.reg_limit)
  stuck = (primal_stuck | dual_stuck) & not_equal(info.reg_limit, lower)
  finetune = stuck & (info.dual_prox_inf < settings.infeasibility_threshold) & (info.primal_prox_inf < settings.infeasibility_threshold)
  return info._replace(
    reg_limit=where(finetune, Expr.const(lower), info.reg_limit),
    no_primal_update=where(finetune, const_int(0), info.no_primal_update),
    no_dual_update=where(finetune, const_int(0), info.no_dual_update),
  )


def _pred_corr_step(form: QPForm, data: QPData, settings: QPSettings, rt: RuntimeQPSettings, st: _LoopState, kkt: KKTState) -> _LoopState:
  reg_changed = st.info.factor_retries > 0
  st = st._replace(info=st.info._replace(factor_retries=const_int(0)))
  st = cond(reg_changed, (lambda: st, lambda: _update_residuals_r(form, data, st)))

  v, info = st.vars, st.info
  if form.m + form.n_x_l + form.n_x_u > 0:
    res_aff = st.res.with_s(_mask_sides(tree_map(lambda s, z: -(s * z), v.s_sides, v.z_sides), form, data))
    step_aff, ok_aff = solve_kkt_system(form, data, settings, kkt, res_aff)

    alpha_s, alpha_z = _calculate_step(form, data, v, step_aff)
    alpha_s, alpha_z = alpha_s * settings.tau, alpha_z * settings.tau

    s_aff = _mask_sides(tree_map(lambda s, ds: s + alpha_s * ds, v.s_sides, step_aff.s_sides), form, data)
    z_aff = _mask_sides(tree_map(lambda z, dz: z + alpha_z * dz, v.z_sides, step_aff.z_sides), form, data)
    sigma = clip(_sides_dot(s_aff, z_aff) / (info.mu * _active_count(form, data)), 0.0, 1.0)
    sigma_cubed = sigma * sigma * sigma
    sigma_mu = sigma_cubed * info.mu

    cc_corr = _mask_sides(tree_map(lambda ds, dz: -ds * dz + sigma_mu, step_aff.s_sides, step_aff.z_sides), form, data)
    res_cc = res_aff.with_s(tree_map(lambda a, b: a + b, res_aff.s_sides, cc_corr))
    step, ok_cc = solve_kkt_system(form, data, settings, kkt, res_cc)
    ok_solve = ok_aff & ok_cc

    alpha_s, alpha_z = _calculate_step(form, data, v, step)
    p_step, d_step = alpha_s * settings.tau, alpha_z * settings.tau

    v_new = (
      v._replace(x=v.x + p_step * step.x, y=v.y + d_step * step.y)
      .with_z(tree_map(lambda z, dz: z + d_step * dz, v.z_sides, step.z_sides))
      .with_s(tree_map(lambda s, ds: s + p_step * ds, v.s_sides, step.s_sides))
    )
    delta_vars = tree_map(lambda a, b: a - b, v_new.primal_dual, st.prox)
    mu_prev = info.mu
    mu_new = _calculate_mu(form, data, v_new)
    mu_rate = std_max(0.0, (mu_prev - mu_new) / mu_prev)

    st_ok = st._replace(
      vars=v_new,
      res=res_cc,
      delta_vars=delta_vars,
      info=info._replace(sigma=sigma_cubed, primal_step=p_step, dual_step=d_step, mu=mu_new),
    )
    st_ok = _update_residuals_nr(form, data, st_ok)
    st_ok = st_ok._replace(delta_c_x=st_ok.cert_c_x - st_ok.prox_c_x, delta_dual_lin=st_ok.cert_dual_lin - st_ok.prox_dual_lin)
    st_ok = _update_regularization(st_ok, settings, rt, 1.0 - mu_rate, 1.0 - 0.666 * mu_rate, at_finetune_limit=True)
    return where(ok_solve, st_ok, st._replace(info=info._replace(status=const_int(Status.NUMERICS))))

  step, ok_solve = solve_kkt_system(form, data, settings, kkt, st.res)
  one = Expr.const(1.0)
  v_new = v._replace(x=v.x + step.x, y=v.y + step.y)
  delta_vars = st.delta_vars._replace(x=v_new.x - st.prox.x, y=v_new.y - st.prox.y)
  st_ok = st._replace(vars=v_new, delta_vars=delta_vars, info=info._replace(primal_step=one, dual_step=one))
  st_ok = _update_residuals_nr(form, data, st_ok)
  st_ok = st_ok._replace(delta_c_x=st_ok.cert_c_x - st_ok.prox_c_x, delta_dual_lin=st_ok.cert_dual_lin - st_ok.prox_dual_lin)
  st_ok = _update_regularization(st_ok, settings, rt, 0.1, 0.5, at_finetune_limit=False)
  return where(ok_solve, st_ok, st._replace(info=info._replace(status=const_int(Status.NUMERICS))))


def _update_regularization(
  st: _LoopState, settings: QPSettings, rt: RuntimeQPSettings, decrease: Expr | float, slow_decrease: Expr | float, *, at_finetune_limit: bool
) -> _LoopState:
  info, pd = st.info, st.vars.primal_dual

  dual_improved = (info.dual_res < 0.95 * info.prev_dual_res) | ((info.dual_res < rt.eps_abs) | (info.dual_res_rel < rt.eps_rel))
  if at_finetune_limit:
    dual_improved = dual_improved | equal(info.rho, settings.reg_finetune_lower_limit)
  slow_p = (info.iter < 5) | (info.dual_prox_inf < settings.infeasibility_threshold)
  rho_new = where(
    dual_improved, std_max(info.reg_limit, decrease * info.rho), where(slow_p, std_max(info.reg_limit, slow_decrease * info.rho), info.rho)
  )

  primal_improved = (info.primal_res < 0.95 * info.prev_primal_res) | ((info.primal_res < rt.eps_abs) | (info.primal_res_rel < rt.eps_rel))
  if at_finetune_limit:
    primal_improved = primal_improved | equal(info.delta, settings.reg_finetune_lower_limit)
  slow_d = (info.iter < 5) | (info.primal_prox_inf < settings.infeasibility_threshold)
  delta_new = where(
    primal_improved,
    std_max(info.reg_limit, decrease * info.delta),
    where(slow_d, std_max(info.reg_limit, slow_decrease * info.delta), info.delta),
  )

  prox = st.prox._replace(
    x=where(dual_improved, pd.x, st.prox.x),
    y=where(primal_improved, pd.y, st.prox.y),
  ).with_z(where(primal_improved, pd.z_sides, st.prox.z_sides))
  return st._replace(
    prox=prox,
    prox_c_x=where(dual_improved, st.cert_c_x, st.prox_c_x),
    prox_dual_lin=where(primal_improved, st.cert_dual_lin, st.prox_dual_lin),
    info=info._replace(
      rho=rho_new,
      delta=delta_new,
      no_primal_update=where(dual_improved, info.no_primal_update, info.no_primal_update + const_int(1)),
      no_dual_update=where(primal_improved, info.no_dual_update, info.no_dual_update + const_int(1)),
    ),
  )


def _calculate_mu(form: QPForm, data: QPData, v: Variables) -> Expr:
  return _sides_dot(_mask_sides(v.s_sides, form, data), _mask_sides(v.z_sides, form, data)) / _active_count(form, data)


def _factorize(form: QPForm, data: QPData, settings: QPSettings, rt: RuntimeQPSettings, st: _LoopState) -> tuple[_LoopState, KKTState]:
  init = _FactorCarry(
    factorized=const_bool(False),
    rho=st.info.rho,
    delta=st.info.delta,
    factor_retries=st.info.factor_retries,
    reg_limit=st.info.reg_limit,
    status=st.info.status,
    enable_ir=st.enable_ir,
    kkt=zero_kkt_state(form),
  )

  def not_factorized(c: _FactorCarry, _d: QPData, _r: RuntimeQPSettings, _v: Variables) -> Expr:
    return ~c.factorized & not_equal(c.status, Status.NUMERICS)

  def factor_step(c: _FactorCarry, d: QPData, r: RuntimeQPSettings, v: Variables) -> _FactorCarry:
    ok, new_kkt = factor_kkt_system(form, d, settings, c.enable_ir, c.rho, c.delta, v)
    failed = ~ok
    switch_ir = failed & ~c.enable_ir
    regularize = failed & c.enable_ir & (c.factor_retries < settings.max_factor_retries)
    give_up = failed & c.enable_ir & (c.factor_retries >= settings.max_factor_retries)
    return _FactorCarry(
      factorized=ok,
      rho=where(regularize, 100.0 * c.rho, c.rho),
      delta=where(regularize, 100.0 * c.delta, c.delta),
      factor_retries=where(regularize, c.factor_retries + const_int(1), c.factor_retries),
      reg_limit=where(regularize, std_min(10.0 * c.reg_limit, r.eps_abs), c.reg_limit),
      status=where(give_up, Status.NUMERICS, c.status),
      enable_ir=c.enable_ir | switch_ir,
      kkt=new_kkt,
    )

  final, _ = while_loop(
    not_factorized,
    factor_step,
    init,
    max_iter=settings.max_factor_retries + 2,
    params=(data, rt, st.vars),
  )
  next_st = st._replace(
    enable_ir=final.enable_ir,
    info=st.info._replace(
      rho=final.rho,
      delta=final.delta,
      factor_retries=final.factor_retries,
      reg_limit=final.reg_limit,
      status=final.status,
    ),
  )
  return next_st, final.kkt


def _is_solved(info: Info, settings: QPSettings, rt: RuntimeQPSettings) -> Expr:
  solved = ((info.primal_res < rt.eps_abs) | (info.primal_res_rel < rt.eps_rel)) & ((info.dual_res < rt.eps_abs) | (info.dual_res_rel < rt.eps_rel))
  if settings.check_duality_gap:
    solved = solved & ((info.duality_gap < rt.eps_duality_gap_abs) | (info.duality_gap_rel < rt.eps_duality_gap_rel))
  return solved


def _shift_from_boundary(z: Expr, *, per_entry: bool) -> tuple[Expr, Expr]:
  if z.size == 0:
    return z, const_bool(False)
  eps = float(np.finfo(np.float64).eps)
  below = z < eps
  shifted = sc_any(below)
  return where(below if per_entry else shifted, z + eps, z), shifted


def _sides_step_size(cur: Sides, delta: Sides, form: QPForm, data: QPData) -> Expr:
  alpha = Expr.const(1.0)
  for c, dc, (has_mask, mask) in zip(cur, delta, _side_masks(form, data), strict=True):
    cond_neg = (dc < 0) & (mask > 0.5) if has_mask else (dc < 0)
    alpha = std_min(alpha, masked_min(-c / dc, cond_neg))
  return alpha


def _calculate_step(form: QPForm, data: QPData, v: Variables, step: Variables) -> tuple[Expr, Expr]:
  return _sides_step_size(v.s_sides, step.s_sides, form, data), _sides_step_size(v.z_sides, step.z_sides, form, data)


def _unscale_primal_res_sides(form: QPForm, data: QPData, sides: Sides) -> Sides:
  sc = data.scaling
  raw = Sides(
    unscale_primal_res_ineq(form, sc, sides.h_l, form.h_l_idx),
    unscale_primal_res_ineq(form, sc, sides.h_u, form.h_u_idx),
    unscale_primal_res_box(sc, sides.x_l, form.x_l_idx),
    unscale_primal_res_box(sc, sides.x_u, form.x_u_idx),
  )
  return _mask_sides(raw, form, data)


def _unscale_dual_sides(form: QPForm, data: QPData, sides: Sides) -> Sides:
  sc = data.scaling
  raw = Sides(
    unscale_dual_ineq(form, sc, sides.h_l, form.h_l_idx),
    unscale_dual_ineq(form, sc, sides.h_u, form.h_u_idx),
    unscale_dual_box(sc, sides.x_l, form.x_l_idx),
    unscale_dual_box(sc, sides.x_u, form.x_u_idx),
  )
  return _mask_sides(raw, form, data)


def _sides_norm_inf(sides: Sides) -> Expr:
  out = Expr.const(0.0)
  for v in sides:
    out = std_max(out, norm_inf(v))
  return out


def _update_residuals_nr(form: QPForm, data: QPData, st: _LoopState) -> _LoopState:
  v, info, sc = st.vars, st.info, data.scaling
  mats, prep = data.matrices, data.prepared
  z_eff = _mask_sides(v.z_sides, form, data)

  res_y, work_x = form.kkt.eval_A_xn_and_AT_xt(mats, prep, -1.0, 1.0, v.x, v.y)
  z_u_minus_z_l = on_rows(z_eff.h_u, form.h_u_idx, form.m) - on_rows(z_eff.h_l, form.h_l_idx, form.m)
  work_z, work_x_2 = form.kkt.eval_G_xn_and_GT_xt(mats, prep, 1.0, 1.0, v.x, z_u_minus_z_l)
  work_x = work_x + work_x_2

  res_x = form.kkt.eval_P_x(mats, prep, -1.0, v.x)
  dual_rel_norm = norm_inf(unscale_dual_res(form, sc, res_x))

  tmp = -dot(v.x, res_x)
  primal_obj = 0.5 * tmp
  dual_obj = -0.5 * tmp
  gap_rel_norm = unscale_cost(sc, tmp.abs())

  cert_c_x = dot(data.cost.c, v.x)
  primal_obj = primal_obj + cert_c_x
  gap_rel_norm = std_max(gap_rel_norm, unscale_cost(sc, cert_c_x.abs()))

  terms = (
    dot(data.eq.b, v.y),
    -dot(data.ineq.h_l, z_eff.h_l),
    dot(data.ineq.h_u, z_eff.h_u),
    -dot(data.ineq.x_l, z_eff.x_l),
    dot(data.ineq.x_u, z_eff.x_u),
  )
  cert_dual_lin = terms[0]
  for k, term in enumerate(terms):
    dual_obj = dual_obj - term
    if k > 0:
      cert_dual_lin = cert_dual_lin + term
    gap_rel_norm = std_max(gap_rel_norm, unscale_cost(sc, term.abs()))

  duality_gap = unscale_cost(sc, (primal_obj - dual_obj).abs())
  primal_obj = unscale_cost(sc, primal_obj)
  dual_obj = unscale_cost(sc, dual_obj)
  duality_gap_rel = duality_gap / std_max(1.0, gap_rel_norm)

  res_x = res_x - data.cost.c
  dual_rel_norm = std_max(dual_rel_norm, norm_inf(unscale_dual_res(form, sc, data.cost.c)))
  if form.n_x_l > 0:
    work_x = index_add(work_x, index(form.x_l_idx), -(sc.x_b_scaling[form.x_l_idx] * z_eff.x_l))
  if form.n_x_u > 0:
    work_x = index_add(work_x, index(form.x_u_idx), sc.x_b_scaling[form.x_u_idx] * z_eff.x_u)
  dual_rel_norm = std_max(dual_rel_norm, norm_inf(unscale_dual_res(form, sc, work_x)))
  res_x = res_x - work_x

  primal_rel_norm = norm_inf(unscale_primal_res_eq(form, sc, res_y))
  res_y = res_y + data.eq.b
  primal_rel_norm = std_max(primal_rel_norm, norm_inf(unscale_primal_res_eq(form, sc, data.eq.b)))

  r_sides = Sides(
    work_z[form.h_l_idx] if form.n_h_l > 0 else zeros(0),
    (-work_z)[form.h_u_idx] if form.n_h_u > 0 else zeros(0),
    sc.x_b_scaling[form.x_l_idx] * v.x[form.x_l_idx] if form.n_x_l > 0 else zeros(0),
    -sc.x_b_scaling[form.x_u_idx] * v.x[form.x_u_idx] if form.n_x_u > 0 else zeros(0),
  )
  b_sides = Sides(data.ineq.h_l, data.ineq.h_u, data.ineq.x_l, data.ineq.x_u)
  for vec_sides in (r_sides, b_sides, v.s_sides):
    primal_rel_norm = std_max(primal_rel_norm, _sides_norm_inf(_unscale_primal_res_sides(form, data, vec_sides)))
  res_z = _mask_sides(
    Sides(
      r_sides.h_l + (-b_sides.h_l - v.s_l),
      r_sides.h_u + (b_sides.h_u - v.s_u),
      r_sides.x_l + (-b_sides.x_l - v.s_bl),
      r_sides.x_u + (b_sides.x_u - v.s_bu),
    ),
    form,
    data,
  )

  res_nr = PrimalDual(res_x, res_y, *res_z)
  p_res = _primal_res(form, data, res_nr)
  d_res = norm_inf(unscale_dual_res(form, sc, res_nr.x))
  return st._replace(
    res_nr=res_nr,
    cert_c_x=cert_c_x,
    cert_dual_lin=cert_dual_lin,
    info=info._replace(
      primal_obj=primal_obj,
      dual_obj=dual_obj,
      duality_gap=duality_gap,
      duality_gap_rel=duality_gap_rel,
      prev_primal_res=info.primal_res,
      prev_dual_res=info.dual_res,
      primal_res=p_res,
      primal_res_rel=p_res / std_max(1.0, primal_rel_norm),
      dual_res=d_res,
      dual_res_rel=d_res / std_max(1.0, dual_rel_norm),
    ),
  )


def _update_residuals_r(form: QPForm, data: QPData, st: _LoopState) -> _LoopState:
  v, info, res_nr, prox, sc = st.vars, st.info, st.res_nr, st.prox, data.scaling
  z_diff = tree_map(lambda p, cur: p - cur, prox.z_sides, v.z_sides)
  res = st.res._replace(
    x=res_nr.x - info.rho * (v.x - prox.x),
    y=res_nr.y - info.delta * (prox.y - v.y),
  ).with_z(_mask_sides(tree_map(lambda r, d: r - info.delta * d, res_nr.z_sides, z_diff), form, data))

  p_rel_scale = where(info.primal_res_rel > 0, info.primal_res / info.primal_res_rel, 1.0)
  d_rel_scale = where(info.dual_res_rel > 0, info.dual_res / info.dual_res_rel, 1.0)
  p_reg = _primal_res(form, data, res.primal_dual)
  d_reg = norm_inf(unscale_dual_res(form, sc, res.x))
  p_prox = std_max(norm_inf(unscale_dual_eq(form, sc, prox.y - v.y)), _sides_norm_inf(_unscale_dual_sides(form, data, z_diff)))

  return st._replace(
    res=res,
    info=info._replace(
      primal_res_reg=p_reg,
      primal_res_reg_rel=p_reg / p_rel_scale,
      dual_res_reg=d_reg,
      dual_res_reg_rel=d_reg / d_rel_scale,
      primal_prox_inf=p_prox * info.delta,
      dual_prox_inf=norm_inf(unscale_primal(form, sc, v.x - prox.x)) * info.rho,
    ),
  )


def _primal_res(form: QPForm, data: QPData, r: PrimalDual) -> Expr:
  return std_max(norm_inf(unscale_primal_res_eq(form, data.scaling, r.y)), _sides_norm_inf(_unscale_primal_res_sides(form, data, r.z_sides)))


def _check_infeasibility_certificates(form: QPForm, data: QPData, rt: RuntimeQPSettings, st: _LoopState) -> _LoopState:
  info, dv, sc = st.info, st.delta_vars, data.scaling
  mats, prep = data.matrices, data.prepared

  dz = _unscale_dual_sides(form, data, dv.z_sides)
  norm_dual = std_max(norm_inf(unscale_dual_eq(form, sc, dv.y)), _sides_norm_inf(dz))
  farkas_obj = unscale_cost(sc, st.delta_dual_lin)

  eps_p = rt.eps_primal_inf * norm_dual
  primal_cand = (info.primal_res >= 0.95 * info.prev_primal_res) & (norm_dual > 0) & (farkas_obj < -eps_p)
  for dvec in dz:
    primal_cand = primal_cand & sc_all(dvec >= -eps_p)

  dx = unscale_primal(form, sc, dv.x)
  norm_dx = norm_inf(dx)
  eps_d = rt.eps_dual_inf * norm_dx
  dual_cand = (info.dual_res >= 0.95 * info.prev_dual_res) & (norm_dx > 0) & (unscale_cost(sc, st.delta_c_x) < -eps_d)
  if form.n_x_l > 0:
    dual_cand = dual_cand & sc_all(_masked(dx[form.x_l_idx], form.has_x_l_mask, data.ineq.x_l_mask) >= -eps_d)
  if form.n_x_u > 0:
    dual_cand = dual_cand & sc_all(_masked(dx[form.x_u_idx], form.has_x_u_mask, data.ineq.x_u_mask) <= eps_d)

  dv_eff = _mask_sides(dv.z_sides, form, data)
  dz_m = on_rows(dv_eff.h_u, form.h_u_idx, form.m) - on_rows(dv_eff.h_l, form.h_l_idx, form.m)
  A_dx, AT_dy = form.kkt.eval_A_xn_and_AT_xt(mats, prep, 1.0, 1.0, dv.x, dv.y)
  G_dx, GT_dz = form.kkt.eval_G_xn_and_GT_xt(mats, prep, 1.0, 1.0, dv.x, dz_m)
  dual_sum = AT_dy + GT_dz
  if form.n_x_l > 0:
    dual_sum = index_add(dual_sum, index(form.x_l_idx), -(sc.x_b_scaling[form.x_l_idx] * dv_eff.x_l))
  if form.n_x_u > 0:
    dual_sum = index_add(dual_sum, index(form.x_u_idx), sc.x_b_scaling[form.x_u_idx] * dv_eff.x_u)

  primal_inf = primal_cand & (norm_inf(unscale_dual_res(form, sc, dual_sum)) <= eps_p)
  dual_inf = dual_cand & ~primal_inf & (norm_inf(unscale_primal_res_eq(form, sc, A_dx)) <= eps_d)
  if form.n_h_l > 0:
    dual_inf = dual_inf & sc_all(
      _masked(unscale_primal_res_ineq(form, sc, G_dx[form.h_l_idx], form.h_l_idx), form.has_h_l_mask, data.ineq.h_l_mask) >= -eps_d
    )
  if form.n_h_u > 0:
    dual_inf = dual_inf & sc_all(
      _masked(unscale_primal_res_ineq(form, sc, G_dx[form.h_u_idx], form.h_u_idx), form.has_h_u_mask, data.ineq.h_u_mask) <= eps_d
    )
  dual_inf = dual_inf & (norm_inf(unscale_dual_res(form, sc, form.kkt.eval_P_x(mats, prep, 1.0, dv.x))) <= eps_d)

  v = st.vars._replace(
    y=where(primal_inf, dv.y / norm_dual, st.vars.y),
    x=where(dual_inf, dv.x / norm_dx, st.vars.x),
  ).with_z(where(primal_inf, tree_map(lambda d: d / norm_dual, dv.z_sides), st.vars.z_sides))
  cert_status = where(primal_inf, Status.PRIMAL_INFEASIBLE, where(dual_inf, Status.DUAL_INFEASIBLE, Status.UNSOLVED))
  return st._replace(
    vars=v,
    info=info._replace(status=where(not_equal(cert_status, Status.UNSOLVED), cert_status, info.status)),
  )


def _restore_dual(form: QPForm, data: QPData, v: Variables) -> Variables:
  def restore_ineq(z_in: Expr, s_in: Expr, h_idx: np.ndarray, has_mask: bool, mask: Expr) -> tuple[Expr, Expr]:
    if h_idx.size == 0:
      return z_in, s_in
    z = on_rows(_masked(z_in, has_mask, mask), h_idx, form.m)
    s = on_rows(s_in, h_idx, form.m)
    return z, where(equal(z, 0.0), Expr.const(np.full(form.m, INF)), s)

  def restore_box(z_in: Expr, s_in: Expr, idx: np.ndarray, has_mask: bool, mask: Expr) -> tuple[Expr, Expr]:
    if idx.size == 0:
      return zeros(form.n), Expr.const(np.full(form.n, INF))
    z_eff = _masked(z_in, has_mask, mask)
    if idx.size == form.n and np.array_equal(idx, np.arange(form.n)):
      return z_eff, s_in
    z = index_set(zeros(form.n), index(idx), z_eff)
    s = index_set(Expr.const(np.full(form.n, INF)), index(idx), s_in)
    return z, s

  z_l, s_l = restore_ineq(v.z_l, v.s_l, form.h_l_idx, form.has_h_l_mask, data.ineq.h_l_mask)
  z_u, s_u = restore_ineq(v.z_u, v.s_u, form.h_u_idx, form.has_h_u_mask, data.ineq.h_u_mask)
  z_bl, s_bl = restore_box(v.z_bl, v.s_bl, form.x_l_idx, form.has_x_l_mask, data.ineq.x_l_mask)
  z_bu, s_bu = restore_box(v.z_bu, v.s_bu, form.x_u_idx, form.has_x_u_mask, data.ineq.x_u_mask)
  return v._replace(z_l=z_l, z_u=z_u, z_bl=z_bl, z_bu=z_bu, s_l=s_l, s_u=s_u, s_bl=s_bl, s_bu=s_bu)
