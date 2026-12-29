"""Pure functional condensed KKT system wrapper for ``qp_ipm`` (PIQP 0.7.0 ``kkt_system.hpp``, Copyright (c) 2023, EPFL, BSD-2)."""

from __future__ import annotations

from typing import Any, NamedTuple

from ....function.sugar import cond, while_loop
from ....ir.expr import Expr, all_finite, index_add, index_set, maximum, norm_inf, where, zeros
from ..common import const_bool, index
from .data import QPForm
from .types import QPData, QPSettings, Variables


class KKTState(NamedTuple):
  """Factorized condensed KKT state carried across predictor/corrector solves."""

  delta: Expr
  s_l: Expr
  s_u: Expr
  s_bl: Expr
  s_bu: Expr
  z_l_inv: Expr
  z_u_inv: Expr
  z_bl_inv: Expr
  z_bu_inv: Expr
  x_reg: Expr
  z_reg: Expr
  use_ir: Expr
  factors: Any


class _IRState(NamedTuple):
  x: Expr
  y: Expr
  z: Expr
  err_x: Expr
  err_y: Expr
  err_z: Expr
  refine_error: Expr
  stop: Expr


def zero_kkt_state(form: QPForm) -> KKTState:
  return KKTState(
    delta=Expr.const(0.0),
    s_l=zeros(form.n_h_l),
    s_u=zeros(form.n_h_u),
    s_bl=zeros(form.n_x_l),
    s_bu=zeros(form.n_x_u),
    z_l_inv=zeros(form.n_h_l),
    z_u_inv=zeros(form.n_h_u),
    z_bl_inv=zeros(form.n_x_l),
    z_bu_inv=zeros(form.n_x_u),
    x_reg=zeros(form.n),
    z_reg=zeros(form.m),
    use_ir=const_bool(False),
    factors=form.kkt.zero_factors(),
  )


def factor_kkt_system(
  form: QPForm,
  data: QPData,
  settings: QPSettings,
  iterative_refinement: Expr,
  rho: Expr,
  delta: Expr,
  v: Variables,
) -> tuple[Expr, KKTState]:
  """Update condensed primal/dual diagonal weights and factor the condensed KKT matrix."""
  z_l_inv = 1.0 / v.z_l
  z_u_inv = 1.0 / v.z_u
  z_bl_inv = 1.0 / v.z_bl
  z_bu_inv = 1.0 / v.z_bu

  x_reg = zeros(form.n) + rho
  for b_idx, z_b_inv, s_b, has_mask, mask in (
    (form.x_l_idx, z_bl_inv, v.s_bl, form.has_x_l_mask, data.ineq.x_l_mask),
    (form.x_u_idx, z_bu_inv, v.s_bu, form.has_x_u_mask, data.ineq.x_u_mask),
  ):
    if b_idx.size > 0:
      xb = data.scaling.x_b_scaling[b_idx]
      term = xb * xb / (z_b_inv * s_b + delta)
      if has_mask:
        term = term * mask
      x_reg = index_add(x_reg, index(b_idx), term)

  z_reg = zeros(form.m)
  for h_idx, z_h_inv, s_h, has_mask, mask in (
    (form.h_l_idx, z_l_inv, v.s_l, form.has_h_l_mask, data.ineq.h_l_mask),
    (form.h_u_idx, z_u_inv, v.s_u, form.has_h_u_mask, data.ineq.h_u_mask),
  ):
    if h_idx.size > 0:
      term = 1.0 / (z_h_inv * s_h + delta)
      if has_mask:
        term = term * mask
      z_reg = index_add(z_reg, index(h_idx), term)

  if form.has_h_l_mask or form.has_h_u_mask:
    z_reg = where(z_reg > 0.0, 1.0 / where(z_reg > 0.0, z_reg, 1.0), 1e16)
  else:
    z_reg = 1.0 / z_reg

  max_diag = maximum(norm_inf(data.cost.P_diag + x_reg), norm_inf(z_reg))
  reg = settings.iterative_refinement_static_regularization_eps + settings.iterative_refinement_static_regularization_rel * max_diag
  delta_reg = where(iterative_refinement, delta + reg, delta)
  x_reg_eff = where(iterative_refinement, x_reg + reg, x_reg)
  z_reg_eff = where(iterative_refinement, z_reg + reg, z_reg)

  ok, factors = form.kkt.factor(data.matrices, data.prepared, delta_reg, x_reg_eff, z_reg_eff)
  state = KKTState(
    delta=delta,
    s_l=v.s_l,
    s_u=v.s_u,
    s_bl=v.s_bl,
    s_bu=v.s_bu,
    z_l_inv=z_l_inv,
    z_u_inv=z_u_inv,
    z_bl_inv=z_bl_inv,
    z_bu_inv=z_bu_inv,
    # Matches PIQP 0.7.0 kkt_system.hpp: m_x_reg is updated in place before factoring while delta/z_reg stay unperturbed.
    x_reg=x_reg_eff,
    z_reg=z_reg,
    use_ir=iterative_refinement,
    factors=factors,
  )
  return ok, state


def _mul_condensed_kkt(form: QPForm, data: QPData, st: KKTState, lx: Expr, ly: Expr, lz: Expr) -> tuple[Expr, Expr, Expr]:
  mats, prep = data.matrices, data.prepared
  rx = form.kkt.eval_P_x(mats, prep, 1.0, lx) + st.x_reg * lx
  ry, wx = form.kkt.eval_A_xn_and_AT_xt(mats, prep, 1.0, 1.0, lx, ly)
  rx = rx + wx
  ry = ry - st.delta * ly
  rz, wx2 = form.kkt.eval_G_xn_and_GT_xt(mats, prep, 1.0, 1.0, lx, lz)
  rx = rx + wx2
  rz = rz - st.z_reg * lz
  return rx, ry, rz


def solve_kkt_system(form: QPForm, data: QPData, settings: QPSettings, st: KKTState, rhs: Variables) -> tuple[Variables, Expr]:
  """Solve the condensed KKT system (with optional iterative refinement) and recover all dual and slack steps."""
  rhs_z_bar = zeros(form.m)
  for sign, h_idx, z_inv, s, rz, rs, has_mask, mask in (
    (-1.0, form.h_l_idx, st.z_l_inv, st.s_l, rhs.z_l, rhs.s_l, form.has_h_l_mask, data.ineq.h_l_mask),
    (1.0, form.h_u_idx, st.z_u_inv, st.s_u, rhs.z_u, rhs.s_u, form.has_h_u_mask, data.ineq.h_u_mask),
  ):
    if h_idx.size > 0:
      term = (rz - z_inv * rs) / (z_inv * s + st.delta)
      if has_mask:
        term = term * mask
      rhs_z_bar = index_add(rhs_z_bar, index(h_idx), sign * term)
  rhs_z_bar = rhs_z_bar * st.z_reg

  rhs_x_bar = rhs.x
  for sign, b_idx, z_inv, s, rz, rs, has_mask, mask in (
    (-1.0, form.x_l_idx, st.z_bl_inv, st.s_bl, rhs.z_bl, rhs.s_bl, form.has_x_l_mask, data.ineq.x_l_mask),
    (1.0, form.x_u_idx, st.z_bu_inv, st.s_bu, rhs.z_bu, rhs.s_bu, form.has_x_u_mask, data.ineq.x_u_mask),
  ):
    if b_idx.size > 0:
      term = data.scaling.x_b_scaling[b_idx] * (rz - z_inv * rs) / (s * z_inv + st.delta)
      if has_mask:
        term = term * mask
      rhs_x_bar = index_add(rhs_x_bar, index(b_idx), sign * term)

  mats, prep = data.matrices, data.prepared
  lx0, ly0, lz0 = form.kkt.solve(mats, prep, st.factors, rhs_x_bar, rhs.y, rhs_z_bar)

  def _refine_err(x: Expr, y: Expr, z: Expr) -> tuple[Expr, Expr, Expr, Expr]:
    kx, ky, kz = _mul_condensed_kkt(form, data, st, x, y, z)
    ex, ey, ez = rhs_x_bar - kx, rhs.y - ky, rhs_z_bar - kz
    return ex, ey, ez, maximum(maximum(norm_inf(ex), norm_inf(ey)), norm_inf(ez))

  def check_finite() -> tuple[Expr, Expr, Expr, Expr]:
    return lx0, ly0, lz0, all_finite(lx0, ly0, lz0)

  def solve_refine() -> tuple[Expr, Expr, Expr, Expr]:
    rhs_norm = maximum(maximum(norm_inf(rhs_x_bar), norm_inf(rhs.y)), norm_inf(rhs_z_bar))
    tol = settings.iterative_refinement_eps_abs + settings.iterative_refinement_eps_rel * rhs_norm
    ex0, ey0, ez0, err0 = _refine_err(lx0, ly0, lz0)
    init = _IRState(lx0, ly0, lz0, ex0, ey0, ez0, err0, ~all_finite(ex0, ey0, ez0))

    def step(s: _IRState) -> _IRState:
      dx, dy, dz = form.kkt.solve(mats, prep, st.factors, s.err_x, s.err_y, s.err_z)
      nx, ny, nz = s.x + dx, s.y + dy, s.z + dz
      ex, ey, ez, err = _refine_err(nx, ny, nz)
      rate = s.refine_error / err
      too_slow = rate < settings.iterative_refinement_min_improvement_rate
      keep = ~too_slow | (rate > 1.0)
      return _IRState(
        x=where(keep, nx, s.x),
        y=where(keep, ny, s.y),
        z=where(keep, nz, s.z),
        err_x=ex,
        err_y=ey,
        err_z=ez,
        refine_error=err,
        stop=too_slow | ~all_finite(ex, ey, ez),
      )

    final, _ = while_loop(lambda s: ~s.stop & (s.refine_error > tol), step, init, max_iter=settings.iterative_refinement_max_iter)
    return final.x, final.y, final.z, all_finite(final.err_x, final.err_y, final.err_z)

  lhs_x, lhs_y, lhs_z, ok_finite = cond(st.use_ir, (check_finite, solve_refine))

  # Recover inequality dual and slack steps from condensed ``lhs_z``.
  lhs_z_l, lhs_z_u = zeros(form.n_h_l), zeros(form.n_h_u)
  lhs_s_l, lhs_s_u = zeros(form.n_h_l), zeros(form.n_h_u)
  if form.h_both.size > 0:
    z_reg_b, lz_b = st.z_reg[form.h_both], lhs_z[form.h_both]
    z_l_inv, s_l, rz_l, rs_l = st.z_l_inv[form.h_both_l], st.s_l[form.h_both_l], rhs.z_l[form.h_both_l], rhs.s_l[form.h_both_l]
    z_u_inv, s_u, rz_u, rs_u = st.z_u_inv[form.h_both_u], st.s_u[form.h_both_u], rhs.z_u[form.h_both_u], rhs.s_u[form.h_both_u]
    W_l_inv = 1.0 / (z_l_inv * s_l + st.delta)
    W_u_inv = 1.0 / (z_u_inv * s_u + st.delta)
    if form.has_h_l_mask:
      W_l_inv = W_l_inv * data.ineq.h_l_mask[form.h_both_l]
    if form.has_h_u_mask:
      W_u_inv = W_u_inv * data.ineq.h_u_mask[form.h_both_u]
    r_sum = W_l_inv * W_u_inv * ((rz_l - z_l_inv * rs_l) + (rz_u - z_u_inv * rs_u))
    zl = -z_reg_b * (r_sum + W_l_inv * lz_b)
    zu = -z_reg_b * (r_sum - W_u_inv * lz_b)
    if form.has_h_l_mask:
      ml = data.ineq.h_l_mask[form.h_both_l]
      zl = ml * zl
      sl = ml * (z_l_inv * (rs_l - s_l * zl))
    else:
      sl = z_l_inv * (rs_l - s_l * zl)
    if form.has_h_u_mask:
      mu_ = data.ineq.h_u_mask[form.h_both_u]
      zu = mu_ * zu
      su = mu_ * (z_u_inv * (rs_u - s_u * zu))
    else:
      su = z_u_inv * (rs_u - s_u * zu)
    i_l, i_u = index(form.h_both_l), index(form.h_both_u)
    lhs_z_l, lhs_s_l = index_set(lhs_z_l, i_l, zl), index_set(lhs_s_l, i_l, sl)
    lhs_z_u, lhs_s_u = index_set(lhs_z_u, i_u, zu), index_set(lhs_s_u, i_u, su)

  if form.h_l_only.size > 0:
    pos = form.h_l_only_pos
    zl = -lhs_z[form.h_l_only]
    if form.has_h_l_mask:
      ml = data.ineq.h_l_mask[pos]
      zl = ml * zl
      sl = ml * (st.z_l_inv[pos] * (rhs.s_l[pos] - st.s_l[pos] * zl))
    else:
      sl = st.z_l_inv[pos] * (rhs.s_l[pos] - st.s_l[pos] * zl)
    i_l = index(pos)
    lhs_z_l, lhs_s_l = index_set(lhs_z_l, i_l, zl), index_set(lhs_s_l, i_l, sl)

  if form.h_u_only.size > 0:
    pos = form.h_u_only_pos
    zu = lhs_z[form.h_u_only]
    if form.has_h_u_mask:
      mu_ = data.ineq.h_u_mask[pos]
      zu = mu_ * zu
      su = mu_ * (st.z_u_inv[pos] * (rhs.s_u[pos] - st.s_u[pos] * zu))
    else:
      su = st.z_u_inv[pos] * (rhs.s_u[pos] - st.s_u[pos] * zu)
    i_u = index(pos)
    lhs_z_u, lhs_s_u = index_set(lhs_z_u, i_u, zu), index_set(lhs_s_u, i_u, su)

  # Recover box-bound dual and slack steps.
  if form.n_x_l > 0:
    z_bl = (-data.scaling.x_b_scaling[form.x_l_idx] * lhs_x[form.x_l_idx] - rhs.z_bl + st.z_bl_inv * rhs.s_bl) / (st.s_bl * st.z_bl_inv + st.delta)
    s_bl = st.z_bl_inv * (rhs.s_bl - st.s_bl * z_bl)
    if form.has_x_l_mask:
      z_bl, s_bl = data.ineq.x_l_mask * z_bl, data.ineq.x_l_mask * s_bl
  else:
    z_bl, s_bl = zeros(0), zeros(0)

  if form.n_x_u > 0:
    z_bu = (data.scaling.x_b_scaling[form.x_u_idx] * lhs_x[form.x_u_idx] - rhs.z_bu + st.z_bu_inv * rhs.s_bu) / (st.s_bu * st.z_bu_inv + st.delta)
    s_bu = st.z_bu_inv * (rhs.s_bu - st.s_bu * z_bu)
    if form.has_x_u_mask:
      z_bu, s_bu = data.ineq.x_u_mask * z_bu, data.ineq.x_u_mask * s_bu
  else:
    z_bu, s_bu = zeros(0), zeros(0)

  sol = Variables(lhs_x, lhs_y, lhs_z_l, lhs_z_u, z_bl, z_bu, lhs_s_l, lhs_s_u, s_bl, s_bu)
  return sol, ok_finite & all_finite(sol)
