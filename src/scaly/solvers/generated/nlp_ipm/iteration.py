"""Clean-room filter interior-point iteration for ``nlp_ipm`` written idiomatically in Scaly.

Reproduces the filter line-search interior-point method of Wächter & Biegler (2006) [WB06] and
Vanroye et al. (2023) [F23] / Fatrop 1.2.0 (BSD-2 helpers: Copyright (c) 2024 Lander Vanroye,
KU Leuven; BSD-2 License): bound projection and least-squares multiplier initialization,
monotone barrier updates, inertia correction, filter line search with second-order corrections,
soft restoration, and L1-elastic hard restoration.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np

from ....function.sugar import cond, while_loop
from ....ir.expr import (
  Expr,
  all_ as sc_all,
  all_finite,
  clip,
  concat,
  equal,
  index_set,
  isfinite,
  norm_inf,
  pack,
  tree_map,
  where,
  zeros,
)
from ...stats import ScalySolveStatus
from ..common import F64, I64, const_bool, const_int, masked_min, std_max, std_min
from .kkt import AugmentedKKT
from .oracles import NLPBoundValues, NLPOracles
from .types import Filter, Iterate, LinsolFlag, NLPResult, NLPSettings, RuntimeNLPSettings, Step

_EPS = float(np.finfo(np.float64).eps)


def _zero_like(v: Expr) -> Expr:
  if v.type.pattern is None:
    return Expr.const(np.zeros(v.shape, dtype=v.type.dtype.numpy()))
  return pack(Expr.const(np.zeros(v.type.pattern.nnz, dtype=v.type.dtype.numpy())), v.type.pattern)


def _l1_norm(v: Expr) -> Expr:
  return Expr.const(0.0) if v.size == 0 else v.abs().sum()


def _dot(a: Expr, b: Expr) -> Expr:
  return Expr.const(0.0) if a.size == 0 else (a * b).sum()


def _mat_t_vec(A: Expr, v: Expr, n: int) -> Expr:
  if A.shape[0] == 0 or (A.type.pattern is not None and A.type.pattern.nnz == 0):
    return zeros(n)
  return A.T @ v


def _project_to_bounds(v: Expr, lb: Expr, ub: Expr, l_mask: Expr, u_mask: Expr, settings: NLPSettings) -> Expr:
  """WB06 §3.6 / Fatrop BSD ``IpInitializer::initialize_slacks`` interior projection."""
  if v.size == 0:
    return v
  bp, bf, one = Expr.const(settings.bound_push), Expr.const(settings.bound_frac), Expr.const(1.0)
  both = l_mask & u_mask
  width = std_max(Expr.const(0.0), ub - lb)
  pl = std_min(bp * std_max(one, lb.abs()), bf * width)
  pr = std_min(bp * std_max(one, ub.abs()), bf * width)
  proj_both = std_min(std_max(v, lb + pl), ub - pr)
  proj_l = std_max(v, lb + bp * std_max(one, lb.abs()))
  proj_u = std_min(v, ub - bp * std_max(one, ub.abs()))
  return where(both, proj_both, where(l_mask, proj_l, where(u_mask, proj_u, v)))


def _bound_distances(v: Expr, lb: Expr, ub: Expr, l_mask: Expr, u_mask: Expr) -> tuple[Expr, Expr]:
  """Distance to lower and upper bounds, returning 1.0 where no bound is active."""
  if v.size == 0:
    return v, v
  one = Expr.const(1.0)
  return where(l_mask, v - lb, one), where(u_mask, ub - v, one)


def _barrier_val_and_grad(dl: Expr, du: Expr, l_mask: Expr, u_mask: Expr, mu: Expr, kappa_d: float) -> tuple[Expr, Expr, Expr]:
  """Log-barrier value, gradient, and strict-interior flag (WB06 §2.1 & Fatrop BSD ``IpIterate``)."""
  if dl.size == 0:
    return Expr.const(0.0), dl, const_bool(True)
  zero, one, kd = Expr.const(0.0), Expr.const(1.0), Expr.const(kappa_d)
  strict = sc_all((~l_mask | (dl > zero)) & (~u_mask | (du > zero)))
  dl_s = where(l_mask & (dl > zero), dl, one)
  du_s = where(u_mask & (du > zero), du, one)
  only_l, only_u = l_mask & (~u_mask), u_mask & (~l_mask)
  val = (
    where(l_mask, -mu * dl_s.log(), zero).sum()
    + where(u_mask, -mu * du_s.log(), zero).sum()
    + where(only_l, kd * mu * dl, zero).sum()
    + where(only_u, kd * mu * du, zero).sum()
  )
  grad = where(l_mask, -mu / dl_s, zero) + where(u_mask, mu / du_s, zero) + where(only_l, kd * mu, zero) + where(only_u, -kd * mu, zero)
  return val, grad, strict


def _max_primal_step(dv: Expr, dl: Expr, du: Expr, l_mask: Expr, u_mask: Expr, tau: Expr) -> Expr:
  """Fraction-to-boundary primal step size ``alpha_max_pr <= 1`` (WB06 Eq. (15a))."""
  if dv.size == 0:
    return Expr.const(1.0)
  zero, one = Expr.const(0.0), Expr.const(1.0)
  neg, pos = l_mask & (dv < zero), u_mask & (dv > zero)
  a_l = masked_min(-tau * dl / where(neg, dv, -one), neg)
  a_u = masked_min(tau * du / where(pos, dv, one), pos)
  return std_min(one, std_min(a_l, a_u))


def _max_dual_step(dz_l: Expr, dz_u: Expr, z_l: Expr, z_u: Expr, l_mask: Expr, u_mask: Expr, tau: Expr) -> Expr:
  """Fraction-to-boundary dual step size ``alpha_max_du <= 1`` (WB06 Eq. (15b))."""
  if z_l.size == 0:
    return Expr.const(1.0)
  zero, one = Expr.const(0.0), Expr.const(1.0)
  neg_l, neg_u = l_mask & (dz_l < zero), u_mask & (dz_u < zero)
  a_l = masked_min(-tau * z_l / where(neg_l, dz_l, -one), neg_l)
  a_u = masked_min(-tau * z_u / where(neg_u, dz_u, -one), neg_u)
  return std_min(one, std_min(a_l, a_u))


def _clamp_bound_duals(z_l: Expr, z_u: Expr, dl: Expr, du: Expr, l_mask: Expr, u_mask: Expr, mu: Expr, kappa_sigma: float) -> tuple[Expr, Expr]:
  """WB06 Eq. (16) projection of bound multipliers into ``[mu/(kappa_sigma*d), kappa_sigma*mu/d]``."""
  if z_l.size == 0:
    return z_l, z_u
  ks, zero, one = Expr.const(kappa_sigma), Expr.const(0.0), Expr.const(1.0)
  dl_s = where(l_mask & (dl > zero), dl, one)
  du_s = where(u_mask & (du > zero), du, one)
  return (
    where(l_mask, clip(z_l, mu / (ks * dl_s), ks * mu / dl_s), zero),
    where(u_mask, clip(z_u, mu / (ks * du_s), ks * mu / du_s), zero),
  )


def _kkt_error(
  dual_x: Expr,
  dual_s: Expr,
  c_e: Expr,
  c_i: Expr,
  it: Iterate,
  dl_x: Expr,
  du_x: Expr,
  dl_s: Expr,
  du_s: Expr,
  b: NLPBoundValues,
  mu: Expr,
  s_max: float,
) -> tuple[Expr, Expr, Expr, Expr]:
  """Scaled KKT error ``(E_mu, primal_inf, dual_inf, compl_inf)`` (WB06 Eqs. (4)-(6), Fatrop BSD ``IpIterate::e_mu``)."""
  zero, one, sm = Expr.const(0.0), Expr.const(1.0), Expr.const(s_max)
  n_bx = where(b.x_l_mask, one, zero).sum() + where(b.x_u_mask, one, zero).sum()
  n_bs = (where(b.g_l_mask, one, zero).sum() + where(b.g_u_mask, one, zero).sum()) if it.z_sl.size > 0 else zero
  n_bounds = n_bx + n_bs
  n_dual = n_bounds + Expr.const(float(it.lam_e.size + it.lam_i.size))

  z_l1 = _l1_norm(it.z_xl) + _l1_norm(it.z_xu) + _l1_norm(it.z_sl) + _l1_norm(it.z_su)
  lam_l1 = _l1_norm(it.lam_e) + _l1_norm(it.lam_i)
  lam_mean = where(n_dual > zero, (z_l1 + lam_l1) / std_max(one, n_dual), zero)
  z_mean = where(n_bounds > zero, z_l1 / std_max(one, n_bounds), zero)
  sd = std_max(one, lam_mean / sm)
  sc_ = std_max(one, z_mean / sm)

  primal_inf = std_max(norm_inf(c_e), norm_inf(c_i))
  dual_inf = std_max(norm_inf(dual_x), norm_inf(dual_s)) / sd

  cl_x = where(b.x_l_mask, it.z_xl * dl_x - mu, zero)
  cu_x = where(b.x_u_mask, it.z_xu * du_x - mu, zero)
  cl_s = where(b.g_l_mask, it.z_sl * dl_s - mu, zero) if it.z_sl.size > 0 else zeros(0)
  cu_s = where(b.g_u_mask, it.z_su * du_s - mu, zero) if it.z_su.size > 0 else zeros(0)
  compl_inf = std_max(std_max(norm_inf(cl_x), norm_inf(cu_x)), std_max(norm_inf(cl_s), norm_inf(cu_s))) / sc_
  return std_max(primal_inf, std_max(dual_inf, compl_inf)), primal_inf, dual_inf, compl_inf


def _filter_reset(theta_max: Expr, cap: int) -> Filter:
  """Initialize filter with entry 0 = ``(theta_max, +inf)``."""
  th = index_set(Expr.const(np.full(cap, np.inf)), Expr.const(np.array([0], dtype=np.int64)), theta_max.reshape((1,)))
  return Filter(th, Expr.const(np.full(cap, np.inf)), const_int(1))


def _filter_acceptable(theta: Expr, phi: Expr, filt: Filter, cap: int) -> Expr:
  """True iff no active filter entry dominates ``(theta, phi)`` (Fatrop BSD ``IpFilter::is_acceptable``)."""
  active = Expr.const(np.arange(cap, dtype=np.int32)) < filt.length
  return ~(active & (theta > filt.theta) & (phi > filt.phi)).any()


def _filter_augment(theta: Expr, phi: Expr, filt: Filter, settings: NLPSettings) -> Filter:
  """Append ``((1 - gamma_theta) * theta, phi - gamma_phi * theta)`` to the filter."""
  cap = settings.filter_capacity
  slot = where(filt.length < const_int(cap), filt.length, const_int(cap - 1)).cast(I64).reshape((1,))
  new_th = (Expr.const(1.0 - settings.gamma_theta) * theta).reshape((1,))
  new_ph = (phi - Expr.const(settings.gamma_phi) * theta).reshape((1,))
  return Filter(
    index_set(filt.theta, slot, new_th),
    index_set(filt.phi, slot, new_ph),
    where(filt.length < const_int(cap), filt.length + const_int(1), const_int(cap)),
  )


def _solve_pd_orig(
  kkt: AugmentedKKT,
  H_utri: Expr,
  A_all: Expr,
  factor_state: Any,
  D_x_aug: Expr,
  D_e: Expr,
  D_i: Expr,
  sigma_s_inv: Expr,
  ss: Expr,
  r_x_red: Expr,
  r_e: Expr,
  r_i_red: Expr,
  cl_x: Expr,
  cu_x: Expr,
  cl_s: Expr,
  cu_s: Expr,
  dl_x: Expr,
  du_x: Expr,
  dl_s: Expr,
  du_s: Expr,
  it: Iterate,
  b: NLPBoundValues,
) -> tuple[Expr, Step]:
  """Solve reduced augmented system and back-substitute ``(flag, Step)``."""
  flag, dx, dlam_e, dlam_i = kkt.solve(H_utri, A_all, D_x_aug, D_e, D_i, factor_state, r_x_red, r_e, r_i_red)
  zero = Expr.const(0.0)
  dz_xl = where(b.x_l_mask, (-cl_x - it.z_xl * dx) / dl_x, zero)
  dz_xu = where(b.x_u_mask, (-cu_x + it.z_xu * dx) / du_x, zero)
  if it.z_sl.size > 0:
    ds = sigma_s_inv * (dlam_i - ss)
    dz_sl = where(b.g_l_mask, (-cl_s - it.z_sl * ds) / dl_s, zero)
    dz_su = where(b.g_u_mask, (-cu_s + it.z_su * ds) / du_s, zero)
  else:
    ds, dz_sl, dz_su = zeros(0), zeros(0), zeros(0)
  return flag, Step(dx, ds, dlam_e, dlam_i, dz_xl, dz_xu, dz_sl, dz_su)


class _InertiaState(NamedTuple):
  delta_w: Expr
  delta_c: Expr
  first_w: Expr
  solved: Expr
  failed: Expr
  it: Expr
  step: Step
  D_x_aug: Expr
  D_e: Expr
  D_i: Expr
  sigma_s_inv: Expr
  fac: Any


class _SearchDir(NamedTuple):
  solved: Expr
  step: Step
  D_x_aug: Expr
  D_e: Expr
  D_i: Expr
  sigma_s_inv: Expr
  fac: Any
  delta_w_last_new: Expr
  r_x_red: Expr
  ss: Expr
  cl_x: Expr
  cu_x: Expr
  cl_s: Expr
  cu_s: Expr


def _compute_search_dir_orig(
  kkt: AugmentedKKT,
  H_utri: Expr,
  A_all: Expr,
  dual_x: Expr,
  dual_s: Expr,
  c_e: Expr,
  c_i: Expr,
  dl_x: Expr,
  du_x: Expr,
  dl_s: Expr,
  du_s: Expr,
  it: Iterate,
  b: NLPBoundValues,
  mu: Expr,
  delta_w_last: Expr,
  settings: NLPSettings,
) -> _SearchDir:
  """Fatrop BSD ``IpSearchDirImpl::compute_search_dir`` with primal/dual inertia correction."""
  zero = Expr.const(0.0)
  n, m_e, m_i = dual_x.size, c_e.size, c_i.size

  cl_x = where(b.x_l_mask, it.z_xl * dl_x - mu, zero)
  cu_x = where(b.x_u_mask, it.z_xu * du_x - mu, zero)
  sigma_x_base = where(b.x_l_mask, it.z_xl / dl_x, zero) + where(b.x_u_mask, it.z_xu / du_x, zero)
  r_x_red = dual_x + where(b.x_l_mask, cl_x / dl_x, zero) - where(b.x_u_mask, cu_x / du_x, zero)

  if m_i > 0:
    cl_s = where(b.g_l_mask, it.z_sl * dl_s - mu, zero)
    cu_s = where(b.g_u_mask, it.z_su * du_s - mu, zero)
    sigma_s_base = where(b.g_l_mask, it.z_sl / dl_s, zero) + where(b.g_u_mask, it.z_su / du_s, zero)
    ss = dual_s + where(b.g_l_mask, cl_s / dl_s, zero) - where(b.g_u_mask, cu_s / du_s, zero)
  else:
    cl_s = cu_s = sigma_s_base = ss = zeros(0)

  # Probe factor template once for carry layout; zero-filled constants let DCE eliminate the probe.
  _, tmpl_fac = kkt.factor(H_utri, A_all, sigma_x_base + Expr.const(1e-4), zeros(m_e), zeros(m_i) + Expr.const(1.0) if m_i > 0 else zeros(0))
  fac_zeros = tree_map(_zero_like, tmpl_fac)

  state0 = _InertiaState(
    delta_w=zero,
    delta_c=zero,
    first_w=const_bool(True),
    solved=const_bool(False),
    failed=const_bool(False),
    it=const_int(0),
    step=Step.zeros(n, m_e, m_i),
    D_x_aug=zeros(n),
    D_e=zeros(m_e),
    D_i=zeros(m_i),
    sigma_s_inv=zeros(m_i),
    fac=fac_zeros,
  )

  def inertia_step(s: _InertiaState) -> _InertiaState:
    dw, dc = s.delta_w, s.delta_c
    D_x_aug = sigma_x_base + dw
    D_e = zeros(m_e) + dc if m_e > 0 else zeros(0)
    if m_i > 0:
      sig_s_inv = Expr.const(1.0) / std_max(Expr.const(1e-30), sigma_s_base + dw)
      D_i = sig_s_inv + dc
      r_i_red = c_i + sig_s_inv * ss
    else:
      sig_s_inv = D_i = r_i_red = zeros(0)

    fac_flag, fac_state = kkt.factor(H_utri, A_all, D_x_aug, D_e, D_i)
    fac_ok = equal(fac_flag, const_int(LinsolFlag.SUCCESS))

    def skip_solve() -> tuple[Expr, Step]:
      return fac_flag, Step.zeros(n, m_e, m_i)

    def do_solve() -> tuple[Expr, Step]:
      return _solve_pd_orig(
        kkt, H_utri, A_all, fac_state, D_x_aug, D_e, D_i, sig_s_inv, ss, r_x_red, c_e, r_i_red, cl_x, cu_x, cl_s, cu_s, dl_x, du_x, dl_s, du_s, it, b
      )

    flag, step_cand = cond(fac_ok, (skip_solve, do_solve))
    ok_now = equal(flag, const_int(LinsolFlag.SUCCESS))
    is_indef = equal(flag, const_int(LinsolFlag.INDEFINITE))
    is_rank = equal(flag, const_int(LinsolFlag.NOFULL_RANK))
    is_nan = equal(flag, const_int(LinsolFlag.NAN))

    dw_first = where(
      equal(delta_w_last, zero),
      Expr.const(settings.delta_w0),
      std_max(delta_w_last * Expr.const(settings.kappa_wmin), Expr.const(settings.delta_wmin)),
    )
    dw_more = where(equal(delta_w_last, zero), dw * Expr.const(settings.kappa_wplusem), dw * Expr.const(settings.kappa_wplus))
    dw_next = where(is_indef, where(s.first_w, dw_first, dw_more), dw)
    dw_exceeded = is_indef & (~(dw_next <= Expr.const(settings.delta_w_max)))

    dc_cand = Expr.const(settings.delta_c_stripe) * (mu ** Expr.const(settings.kappa_c))
    dc_stuck = is_rank & (~(dc_cand > dc))
    dc_next = where(is_rank & (dc_cand > dc), dc_cand, dc)

    return _InertiaState(
      delta_w=dw_next,
      delta_c=dc_next,
      first_w=where(is_indef, const_bool(False), s.first_w),
      solved=ok_now,
      failed=is_nan | dw_exceeded | dc_stuck,
      it=s.it + const_int(1),
      step=where(ok_now, step_cand, s.step),
      D_x_aug=where(ok_now, D_x_aug, s.D_x_aug),
      D_e=where(ok_now, D_e, s.D_e),
      D_i=where(ok_now, D_i, s.D_i),
      sigma_s_inv=where(ok_now, sig_s_inv, s.sigma_s_inv),
      fac=tree_map(lambda a, c: where(ok_now, a, c), fac_state, s.fac),
    )

  res, _ = while_loop(
    lambda s: (~s.solved) & (~s.failed) & (s.it < const_int(settings.max_inertia_tries)),
    inertia_step,
    state0,
    max_iter=settings.max_inertia_tries,
  )
  return _SearchDir(
    solved=res.solved,
    step=res.step,
    D_x_aug=res.D_x_aug,
    D_e=res.D_e,
    D_i=res.D_i,
    sigma_s_inv=res.sigma_s_inv,
    fac=res.fac,
    delta_w_last_new=where(res.solved & (res.delta_w > zero), res.delta_w, delta_w_last),
    r_x_red=r_x_red,
    ss=ss,
    cl_x=cl_x,
    cu_x=cu_x,
    cl_s=cl_s,
    cu_s=cu_s,
  )


class _RestoInertiaState(NamedTuple):
  dw: Expr
  ok: Expr
  k: Expr
  step: Step
  dp: Expr
  dn: Expr
  dzp: Expr
  dzn: Expr


class _RestoLSState(NamedTuple):
  alpha: Expr
  acc: Expr
  bt: Expr


class _RestoState(NamedTuple):
  it: Iterate
  p: Expr
  n_var: Expr
  zp: Expr
  zn: Expr
  mu_r: Expr
  delta_w_last: Expr
  iter: Expr
  done: Expr
  succeeded: Expr
  infeasible: Expr


class _HardRestoResult(NamedTuple):
  x: Expr
  s: Expr
  z_xl: Expr
  z_xu: Expr
  z_sl: Expr
  z_su: Expr
  succeeded: Expr
  infeasible: Expr


def _hard_restoration(
  oracles: NLPOracles,
  kkt: AugmentedKKT,
  params: Any,
  b: NLPBoundValues,
  obj_scale: Expr,
  entry: Iterate,
  mu_orig: Expr,
  theta_entry: Expr,
  filt: Filter,
  settings: NLPSettings,
  rt: RuntimeNLPSettings,
) -> _HardRestoResult:
  """WB06 §3.3.1 & Fatrop BSD ``IpNlpResto`` + ``IpInitializerResto`` + ``PdSolverResto`` L1-elastic restoration."""
  n, m_e, m_i = oracles.n, oracles.m_e, oracles.m_i
  m_a = m_e + m_i
  zero, one, rho = Expr.const(0.0), Expr.const(1.0), Expr.const(settings.resto_rho)

  _, ce0, gi0 = oracles.eval_fg(entry.x, params, b.eq_from_ineq_val)
  ci0 = gi0 - entry.s if m_i > 0 else zeros(0)
  c0 = concat([ce0, ci0]) if (m_e > 0 and m_i > 0) else (ce0 if m_e > 0 else ci0)

  mu_r0 = std_max(mu_orig, norm_inf(c0))
  zeta = mu_r0.sqrt()
  dr_x = one / std_max(one, entry.x.abs())
  dr_s = one / std_max(one, entry.s.abs()) if m_i > 0 else zeros(0)
  damp_x = zeta * dr_x * dr_x
  damp_s = zeta * dr_s * dr_s if m_i > 0 else zeros(0)

  # Numerically cancellation-free analytical central-path elastic slacks (p, n) > 0 with c + p - n = 0
  if m_a > 0:
    a = mu_r0 / (Expr.const(2.0) * rho)
    half_c = Expr.const(0.5) * c0
    rad = (a * a + half_c * half_c).sqrt()
    p0 = std_max(where(c0 >= zero, a + (a * a) / std_max(Expr.const(1e-30), rad + half_c), (a - half_c) + rad), Expr.const(1e-12))
    n0 = std_max(where(c0 >= zero, (a + half_c) + rad, a + (a * a) / std_max(Expr.const(1e-30), rad - half_c)), Expr.const(1e-12))
    zp0, zn0 = mu_r0 / p0, mu_r0 / n0
  else:
    p0 = n0 = zp0 = zn0 = zeros(0)

  it0 = Iterate(
    x=entry.x,
    s=entry.s,
    lam_e=zeros(m_e),
    lam_i=zeros(m_i),
    z_xl=where(b.x_l_mask, std_min(entry.z_xl, rho), zero),
    z_xu=where(b.x_u_mask, std_min(entry.z_xu, rho), zero),
    z_sl=where(b.g_l_mask, std_min(entry.z_sl, rho), zero) if m_i > 0 else zeros(0),
    z_su=where(b.g_u_mask, std_min(entry.z_su, rho), zero) if m_i > 0 else zeros(0),
  )
  state0 = _RestoState(it0, p0, n0, zp0, zn0, mu_r0, zero, const_int(0), const_bool(False), const_bool(False), const_bool(False))
  pos_mask = Expr.const(np.ones(m_a, dtype=bool))
  no_mask = Expr.const(np.zeros(m_a, dtype=bool))

  def resto_step(st: _RestoState) -> _RestoState:
    cur = st.it
    x, s, p_v, n_v, zp, zn, mu_r = cur.x, cur.s, st.p, st.n_var, st.zp, st.zn, st.mu_r

    f_orig, ce, gi = oracles.eval_fg(x, params, b.eq_from_ineq_val)
    ci = gi - s if m_i > 0 else zeros(0)
    theta_orig = _l1_norm(ce) + _l1_norm(ci)
    dl_x, du_x = _bound_distances(x, b.x_lb, b.x_ub, b.x_l_mask, b.x_u_mask)
    dl_s, du_s = _bound_distances(s, b.g_lb, b.g_ub, b.g_l_mask, b.g_u_mask)
    bar_x_orig, _, _ = _barrier_val_and_grad(dl_x, du_x, b.x_l_mask, b.x_u_mask, mu_orig, settings.kappa_d)
    bar_s_orig, _, _ = _barrier_val_and_grad(dl_s, du_s, b.g_l_mask, b.g_u_mask, mu_orig, settings.kappa_d)
    phi_orig = obj_scale * f_orig + bar_x_orig + bar_s_orig

    can_exit = (
      (st.iter >= const_int(1))
      & (theta_orig <= Expr.const(settings.required_infeasibility_reduction) * theta_entry)
      & _filter_acceptable(theta_orig, phi_orig, filt, settings.filter_capacity)
    )

    A_e, A_i, A_all = oracles.eval_jac(x, params)
    c_orig_all = concat([ce, ci]) if (m_e > 0 and m_i > 0) else (ce if m_e > 0 else ci)
    c_resto = c_orig_all + p_v - n_v if m_a > 0 else zeros(0)
    c_e_r = c_resto[:m_e] if m_e > 0 else zeros(0)
    c_i_r = c_resto[m_e:] if m_i > 0 else zeros(0)

    grad_x_r = damp_x * (x - entry.x)
    grad_s_r = damp_s * (s - entry.s) if m_i > 0 else zeros(0)
    dual_x_r = grad_x_r + _mat_t_vec(A_e, cur.lam_e, n) + _mat_t_vec(A_i, cur.lam_i, n) - cur.z_xl + cur.z_xu
    dual_s_r = grad_s_r - cur.lam_i - cur.z_sl + cur.z_su if m_i > 0 else zeros(0)
    lam_all = concat([cur.lam_e, cur.lam_i]) if (m_e > 0 and m_i > 0) else (cur.lam_e if m_e > 0 else cur.lam_i)
    f_p = rho + lam_all - zp if m_a > 0 else zeros(0)
    f_n = rho - lam_all - zn if m_a > 0 else zeros(0)

    def _resto_err(target_mu: Expr) -> Expr:
      comp = std_max(
        std_max(norm_inf(where(b.x_l_mask, cur.z_xl * dl_x - target_mu, zero)), norm_inf(where(b.x_u_mask, cur.z_xu * du_x - target_mu, zero))),
        std_max(
          std_max(norm_inf(where(b.g_l_mask, cur.z_sl * dl_s - target_mu, zero)), norm_inf(where(b.g_u_mask, cur.z_su * du_s - target_mu, zero)))
          if m_i > 0
          else zero,
          std_max(norm_inf(zp * p_v - target_mu), norm_inf(zn * n_v - target_mu)) if m_a > 0 else zero,
        ),
      )
      return std_max(
        std_max(norm_inf(c_resto), std_max(norm_inf(dual_x_r), norm_inf(dual_s_r))), std_max(std_max(norm_inf(f_p), norm_inf(f_n)), comp)
      )

    is_infeas = (~can_exit) & (_resto_err(zero) <= Expr.const(settings.resto_tol)) & (norm_inf(c_orig_all) > rt.constr_viol_tol)
    mu_r_next = where(
      _resto_err(mu_r) <= Expr.const(settings.kappa_eps) * mu_r,
      std_max(Expr.const(1e-9), std_min(Expr.const(settings.kappa_mu) * mu_r, mu_r ** Expr.const(settings.theta_mu))),
      mu_r,
    )
    tau = std_max(Expr.const(settings.tau_min), one - mu_r_next)

    H_utri = oracles.eval_hess(x, params, zero, cur.lam_e, cur.lam_i)
    cl_x = where(b.x_l_mask, cur.z_xl * dl_x - mu_r_next, zero)
    cu_x = where(b.x_u_mask, cur.z_xu * du_x - mu_r_next, zero)
    sigma_x_base = damp_x + where(b.x_l_mask, cur.z_xl / dl_x, zero) + where(b.x_u_mask, cur.z_xu / du_x, zero)
    r_x_red = dual_x_r + where(b.x_l_mask, cl_x / dl_x, zero) - where(b.x_u_mask, cu_x / du_x, zero)

    if m_i > 0:
      cl_s = where(b.g_l_mask, cur.z_sl * dl_s - mu_r_next, zero)
      cu_s = where(b.g_u_mask, cur.z_su * du_s - mu_r_next, zero)
      sigma_s_base = damp_s + where(b.g_l_mask, cur.z_sl / dl_s, zero) + where(b.g_u_mask, cur.z_su / du_s, zero)
      ss = dual_s_r + where(b.g_l_mask, cl_s / dl_s, zero) - where(b.g_u_mask, cu_s / du_s, zero)
    else:
      cl_s = cu_s = sigma_s_base = ss = zeros(0)

    if m_a > 0:
      rhs_cp, rhs_cn = zp * p_v - mu_r_next, zn * n_v - mu_r_next
      f_pp, f_nn = f_p + rhs_cp / p_v, f_n + rhs_cn / n_v
    else:
      rhs_cp = rhs_cn = f_pp = f_nn = zeros(0)

    dw_init = where(equal(st.delta_w_last, zero), Expr.const(settings.delta_w0), st.delta_w_last)

    def r_try(rs: _RestoInertiaState) -> _RestoInertiaState:
      dw_val = rs.dw
      D_x_aug = sigma_x_base + dw_val
      if m_a > 0:
        Xpm1 = p_v / std_max(Expr.const(1e-30), p_v * dw_val + zp)
        Xnm1 = n_v / std_max(Expr.const(1e-30), n_v * dw_val + zn)
        D_pn = Xpm1 + Xnm1
        r_pn = -Xpm1 * f_pp + Xnm1 * f_nn
      else:
        Xpm1 = Xnm1 = D_pn = r_pn = zeros(0)
      D_e_aug = D_pn[:m_e] if m_e > 0 else zeros(0)
      r_e_aug = c_e_r + r_pn[:m_e] if m_e > 0 else zeros(0)
      if m_i > 0:
        sig_s_inv = one / std_max(Expr.const(1e-30), sigma_s_base + dw_val)
        D_i_aug = sig_s_inv + D_pn[m_e:]
        r_i_aug = c_i_r + sig_s_inv * ss + r_pn[m_e:]
      else:
        sig_s_inv = D_i_aug = r_i_aug = zeros(0)
      ff, fstate = kkt.factor(H_utri, A_all, D_x_aug, D_e_aug, D_i_aug)
      sf, dx, dle, dli = kkt.solve(H_utri, A_all, D_x_aug, D_e_aug, D_i_aug, fstate, r_x_red, r_e_aug, r_i_aug)
      ok_s = equal(ff, const_int(LinsolFlag.SUCCESS)) & equal(sf, const_int(LinsolFlag.SUCCESS))
      dz_xl = where(b.x_l_mask, (-cl_x - cur.z_xl * dx) / dl_x, zero)
      dz_xu = where(b.x_u_mask, (-cu_x + cur.z_xu * dx) / du_x, zero)
      if m_i > 0:
        ds = sig_s_inv * (dli - ss)
        dz_sl = where(b.g_l_mask, (-cl_s - cur.z_sl * ds) / dl_s, zero)
        dz_su = where(b.g_u_mask, (-cu_s + cur.z_su * ds) / du_s, zero)
      else:
        ds = dz_sl = dz_su = zeros(0)
      if m_a > 0:
        dlam_all = concat([dle, dli]) if (m_e > 0 and m_i > 0) else (dle if m_e > 0 else dli)
        dp, dn = Xpm1 * (-f_pp - dlam_all), Xnm1 * (-f_nn + dlam_all)
        dzp, dzn = (-rhs_cp - zp * dp) / p_v, (-rhs_cn - zn * dn) / n_v
      else:
        dp = dn = dzp = dzn = zeros(0)
      cand_step = Step(dx, ds, dle, dli, dz_xl, dz_xu, dz_sl, dz_su)
      dw_next = where(equal(rs.k, const_int(0)), dw_init, dw_val * Expr.const(10.0))
      return _RestoInertiaState(
        dw=where(ok_s, dw_val, dw_next),
        ok=ok_s,
        k=rs.k + const_int(1),
        step=where(ok_s, cand_step, rs.step),
        dp=where(ok_s, dp, rs.dp),
        dn=where(ok_s, dn, rs.dn),
        dzp=where(ok_s, dzp, rs.dzp),
        dzn=where(ok_s, dzn, rs.dzn),
      )

    rs0 = _RestoInertiaState(zero, const_bool(False), const_int(0), Step.zeros(n, m_e, m_i), zeros(m_a), zeros(m_a), zeros(m_a), zeros(m_a))
    rs, _ = while_loop(lambda r: (~r.ok) & (r.k < const_int(10)), r_try, rs0, max_iter=10)

    a_pr_x = _max_primal_step(rs.step.dx, dl_x, du_x, b.x_l_mask, b.x_u_mask, tau)
    a_pr_s = _max_primal_step(rs.step.ds, dl_s, du_s, b.g_l_mask, b.g_u_mask, tau)
    if m_a > 0:
      a_pr_p = _max_primal_step(rs.dp, p_v, zeros(m_a) + one, pos_mask, no_mask, tau)
      a_pr_n = _max_primal_step(rs.dn, n_v, zeros(m_a) + one, pos_mask, no_mask, tau)
      a_du_p = _max_dual_step(rs.dzp, zeros(m_a), zp, zeros(m_a), pos_mask, no_mask, tau)
      a_du_n = _max_dual_step(rs.dzn, zeros(m_a), zn, zeros(m_a), pos_mask, no_mask, tau)
    else:
      a_pr_p = a_pr_n = a_du_p = a_du_n = one
    a_pr = std_min(std_min(a_pr_x, a_pr_s), std_min(a_pr_p, a_pr_n))
    a_du = std_min(
      std_min(
        _max_dual_step(rs.step.dz_xl, rs.step.dz_xu, cur.z_xl, cur.z_xu, b.x_l_mask, b.x_u_mask, tau),
        _max_dual_step(rs.step.dz_sl, rs.step.dz_su, cur.z_sl, cur.z_su, b.g_l_mask, b.g_u_mask, tau),
      ),
      std_min(a_du_p, a_du_n),
    )

    th_r0 = _l1_norm(c_resto)
    bar_x_r, _, _ = _barrier_val_and_grad(dl_x, du_x, b.x_l_mask, b.x_u_mask, mu_r_next, settings.kappa_d)
    bar_s_r, _, _ = _barrier_val_and_grad(dl_s, du_s, b.g_l_mask, b.g_u_mask, mu_r_next, settings.kappa_d)
    bar_pn_r = (-mu_r_next * (std_max(Expr.const(1e-30), p_v).log().sum() + std_max(Expr.const(1e-30), n_v).log().sum())) if m_a > 0 else zero
    obj_r0 = Expr.const(0.5) * zeta * (_dot(dr_x * (x - entry.x), dr_x * (x - entry.x)) + _dot(dr_s * (s - entry.s), dr_s * (s - entry.s))) + (
      rho * (p_v.sum() + n_v.sum()) if m_a > 0 else zero
    )
    phi_r0 = obj_r0 + bar_x_r + bar_s_r + bar_pn_r

    def rls_step(ls: _RestoLSState) -> _RestoLSState:
      al = ls.alpha
      xt, st_, pt, nt = x + al * rs.step.dx, s + al * rs.step.ds, p_v + al * rs.dp, n_v + al * rs.dn
      _, cet, git = oracles.eval_fg(xt, params, b.eq_from_ineq_val)
      cit = git - st_ if m_i > 0 else zeros(0)
      ct_all = concat([cet, cit]) if (m_e > 0 and m_i > 0) else (cet if m_e > 0 else cit)
      th_t = _l1_norm(ct_all + pt - nt if m_a > 0 else zeros(0))
      dlx_t, dux_t = _bound_distances(xt, b.x_lb, b.x_ub, b.x_l_mask, b.x_u_mask)
      dls_t, dus_t = _bound_distances(st_, b.g_lb, b.g_ub, b.g_l_mask, b.g_u_mask)
      bx_t, _, okx = _barrier_val_and_grad(dlx_t, dux_t, b.x_l_mask, b.x_u_mask, mu_r_next, settings.kappa_d)
      bs_t, _, oks = _barrier_val_and_grad(dls_t, dus_t, b.g_l_mask, b.g_u_mask, mu_r_next, settings.kappa_d)
      okpn = sc_all((pt > zero) & (nt > zero)) if m_a > 0 else const_bool(True)
      bpn_t = (-mu_r_next * (std_max(Expr.const(1e-30), pt).log().sum() + std_max(Expr.const(1e-30), nt).log().sum())) if m_a > 0 else zero
      obj_t = Expr.const(0.5) * zeta * (_dot(dr_x * (xt - entry.x), dr_x * (xt - entry.x)) + _dot(dr_s * (st_ - entry.s), dr_s * (st_ - entry.s))) + (
        rho * (pt.sum() + nt.sum()) if m_a > 0 else zero
      )
      phi_t = obj_t + bx_t + bs_t + bpn_t
      fin_t = okx & oks & okpn & isfinite(th_t) & isfinite(phi_t)
      improved = fin_t & (
        (th_t <= Expr.const(1.0 - settings.gamma_theta) * th_r0)
        | (phi_t <= phi_r0 - Expr.const(settings.gamma_phi) * th_r0 + Expr.const(10.0 * _EPS) * phi_r0.abs())
      )
      return _RestoLSState(where(improved, al, Expr.const(0.5) * al), improved, ls.bt + const_int(1))

    rls, _ = while_loop(lambda ls: (~ls.acc) & (ls.bt < const_int(16)), rls_step, _RestoLSState(a_pr, const_bool(False), const_int(0)), max_iter=16)
    take = (~can_exit) & (~is_infeas) & rs.ok & rls.acc
    alpha_use = where(take, rls.alpha, zero)
    a_du_use = where(take, a_du, zero)

    x_new, s_new = x + alpha_use * rs.step.dx, s + alpha_use * rs.step.ds
    p_new, n_new = p_v + alpha_use * rs.dp, n_v + alpha_use * rs.dn
    dlx_n, dux_n = _bound_distances(x_new, b.x_lb, b.x_ub, b.x_l_mask, b.x_u_mask)
    dls_n, dus_n = _bound_distances(s_new, b.g_lb, b.g_ub, b.g_l_mask, b.g_u_mask)
    z_xl_n, z_xu_n = _clamp_bound_duals(
      cur.z_xl + a_du_use * rs.step.dz_xl, cur.z_xu + a_du_use * rs.step.dz_xu, dlx_n, dux_n, b.x_l_mask, b.x_u_mask, mu_r_next, settings.kappa_sigma
    )
    z_sl_n, z_su_n = _clamp_bound_duals(
      cur.z_sl + a_du_use * rs.step.dz_sl, cur.z_su + a_du_use * rs.step.dz_su, dls_n, dus_n, b.g_l_mask, b.g_u_mask, mu_r_next, settings.kappa_sigma
    )
    if m_a > 0:
      zp_n, _ = _clamp_bound_duals(zp + a_du_use * rs.dzp, zeros(m_a), p_new, zeros(m_a) + one, pos_mask, no_mask, mu_r_next, settings.kappa_sigma)
      zn_n, _ = _clamp_bound_duals(zn + a_du_use * rs.dzn, zeros(m_a), n_new, zeros(m_a) + one, pos_mask, no_mask, mu_r_next, settings.kappa_sigma)
    else:
      zp_n = zn_n = zeros(0)

    next_it = Iterate(
      x=x_new,
      s=s_new,
      lam_e=cur.lam_e + alpha_use * rs.step.dlam_e,
      lam_i=cur.lam_i + alpha_use * rs.step.dlam_i,
      z_xl=where(take, z_xl_n, cur.z_xl),
      z_xu=where(take, z_xu_n, cur.z_xu),
      z_sl=where(take, z_sl_n, cur.z_sl),
      z_su=where(take, z_su_n, cur.z_su),
    )
    return _RestoState(
      it=next_it,
      p=p_new,
      n_var=n_new,
      zp=where(take, zp_n, zp),
      zn=where(take, zn_n, zn),
      mu_r=where(take, mu_r_next, mu_r),
      delta_w_last=where(take & (rs.dw > zero), rs.dw, st.delta_w_last),
      iter=st.iter + const_int(1),
      done=can_exit | is_infeas | ((~can_exit) & (~is_infeas) & (~take)),
      succeeded=can_exit,
      infeasible=is_infeas,
    )

  out, _ = while_loop(lambda st: (~st.done) & (st.iter < const_int(settings.resto_max_iter)), resto_step, state0, max_iter=settings.resto_max_iter)
  lm = Expr.const(settings.lam_max)
  return _HardRestoResult(
    x=out.it.x,
    s=out.it.s,
    z_xl=where(b.x_l_mask, where(out.it.z_xl > lm, one, std_max(Expr.const(1e-8), out.it.z_xl)), zero),
    z_xu=where(b.x_u_mask, where(out.it.z_xu > lm, one, std_max(Expr.const(1e-8), out.it.z_xu)), zero),
    z_sl=where(b.g_l_mask, where(out.it.z_sl > lm, one, std_max(Expr.const(1e-8), out.it.z_sl)), zero) if m_i > 0 else zeros(0),
    z_su=where(b.g_u_mask, where(out.it.z_su > lm, one, std_max(Expr.const(1e-8), out.it.z_su)), zero) if m_i > 0 else zeros(0),
    succeeded=out.succeeded,
    infeasible=out.infeasible,
  )


def _init_eq_multipliers(
  oracles: NLPOracles,
  kkt: AugmentedKKT,
  x: Expr,
  params: Any,
  obj_scale: Expr,
  z_xl: Expr,
  z_xu: Expr,
  z_sl: Expr,
  z_su: Expr,
  settings: NLPSettings,
) -> tuple[Expr, Expr]:
  """Fatrop BSD ``IpEqMultInitializer``: least-squares multiplier initialization with ``lam_max`` cutoff."""
  n, m_e, m_i = oracles.n, oracles.m_e, oracles.m_i
  if m_e == 0 and m_i == 0:
    return zeros(0), zeros(0)
  grad_x = obj_scale * oracles.eval_grad(x, params)
  _, _, A_all = oracles.eval_jac(x, params)
  H_zero = oracles.eval_hess(x, params, Expr.const(0.0), zeros(m_e), zeros(m_i))
  D_x, D_e, D_i = Expr.const(np.ones(n)), zeros(m_e), Expr.const(np.ones(m_i)) if m_i > 0 else zeros(0)
  r_x, r_s = grad_x - z_xl + z_xu, -z_sl + z_su if m_i > 0 else zeros(0)
  ff, fstate = kkt.factor(H_zero, A_all, D_x, D_e, D_i)
  sf, _, lam_e, lam_i = kkt.solve(H_zero, A_all, D_x, D_e, D_i, fstate, r_x, zeros(m_e), r_s)
  ok = (
    equal(ff, const_int(LinsolFlag.SUCCESS))
    & equal(sf, const_int(LinsolFlag.SUCCESS))
    & all_finite((lam_e, lam_i))
    & (std_max(norm_inf(lam_e), norm_inf(lam_i)) < Expr.const(settings.lam_max))
  )
  return where(ok, lam_e, zeros(m_e)), where(ok, lam_i, zeros(m_i))


class _MuState(NamedTuple):
  mu: Expr
  drops: Expr
  changed: Expr


class _SOCState(NamedTuple):
  soc_it: Expr
  acc: Expr
  stop: Expr
  f_type: Expr
  c_soc_e: Expr
  c_soc_i: Expr
  th_prev: Expr
  alpha: Expr
  step: Step


class _BTState(NamedTuple):
  alpha: Expr
  acc: Expr
  f_type: Expr
  rej_filt: Expr
  bt: Expr


class _HardBranchOut(NamedTuple):
  it: Iterate
  succeeded: Expr
  infeasible: Expr


class _RestoOutcome(NamedTuple):
  it: Iterate
  filt: Filter
  status: Expr


class _MainState(NamedTuple):
  it: Iterate
  mu: Expr
  delta_w_last: Expr
  filt: Filter
  theta_max: Expr
  filter_rej_streak: Expr
  filter_resets: Expr
  accept_count: Expr
  tiny_count: Expr
  iter: Expr
  status: Expr
  obj: Expr
  primal_viol: Expr
  step_inf: Expr
  alpha: Expr
  backtracks: Expr


def solve_nlp_ipm(
  oracles: NLPOracles,
  kkt: AugmentedKKT,
  x0: Expr,
  params: Any,
  settings: NLPSettings,
  rt: RuntimeNLPSettings,
) -> NLPResult:
  """Run the full filter interior-point method on ``oracles`` with ``kkt``, returning ``NLPResult``."""
  n, m_e, m_i = oracles.n, oracles.m_e, oracles.m_i
  zero, one = Expr.const(0.0), Expr.const(1.0)
  b = oracles.eval_bounds(params)
  init_status = where(
    b.bounds_nan,
    const_int(ScalySolveStatus.NUMERICS),
    where(b.bounds_crossed, const_int(ScalySolveStatus.PRIMAL_INFEASIBLE), const_int(-1)),
  )

  # Project x0 into interior of box bounds and initialize slacks s from g(x0) (Fatrop BSD IpInitializer)
  x_init = _project_to_bounds(x0, b.x_lb, b.x_ub, b.x_l_mask, b.x_u_mask, settings)
  f0, ce0, gi0 = oracles.eval_fg(x_init, params, b.eq_from_ineq_val)
  s_init = _project_to_bounds(gi0, b.g_lb, b.g_ub, b.g_l_mask, b.g_u_mask, settings) if m_i > 0 else zeros(0)

  # Automatic objective scaling (WB06 §3.8 + tiny-cost normalization)
  g0_norm = norm_inf(oracles.eval_grad(x_init, params))
  obj_mag = std_max(g0_norm, oracles.eval_hess_cost_norm(x_init, params))
  max_g, tiny_t = Expr.const(settings.nlp_scaling_max_gradient), Expr.const(settings.tiny_cost_threshold)
  obj_scale = where(
    g0_norm > max_g,
    max_g / std_max(one, g0_norm),
    where((obj_mag > zero) & (obj_mag < tiny_t), one / std_max(Expr.const(1e-30), obj_mag), one),
  )

  z_xl0, z_xu0 = where(b.x_l_mask, one, zero), where(b.x_u_mask, one, zero)
  z_sl0 = where(b.g_l_mask, one, zero) if m_i > 0 else zeros(0)
  z_su0 = where(b.g_u_mask, one, zero) if m_i > 0 else zeros(0)
  lam_e0, lam_i0 = _init_eq_multipliers(oracles, kkt, x_init, params, obj_scale, z_xl0, z_xu0, z_sl0, z_su0, settings)

  ci0 = gi0 - s_init if m_i > 0 else zeros(0)
  theta0 = _l1_norm(ce0) + _l1_norm(ci0)
  theta_min = Expr.const(1e-4) * std_max(one, theta0)
  theta_max = Expr.const(1e4) * std_max(one, theta0)
  mu_floor = std_max(Expr.const(settings.mu_min), rt.tol / Expr.const(10.0))

  state0 = _MainState(
    it=Iterate(x_init, s_init, lam_e0, lam_i0, z_xl0, z_xu0, z_sl0, z_su0),
    mu=rt.mu_init,
    delta_w_last=zero,
    filt=_filter_reset(theta_max, settings.filter_capacity),
    theta_max=theta_max,
    filter_rej_streak=const_int(0),
    filter_resets=const_int(0),
    accept_count=const_int(0),
    tiny_count=const_int(0),
    iter=const_int(0),
    status=init_status,
    obj=f0,
    primal_viol=std_max(norm_inf(ce0), norm_inf(ci0)),
    step_inf=zero,
    alpha=zero,
    backtracks=const_int(0),
  )

  def main_step(st: _MainState) -> _MainState:
    cur = st.it
    x, s = cur.x, cur.s

    # 1. Evaluate problem quantities and derivatives at current iterate
    f_val, ce, gi = oracles.eval_fg(x, params, b.eq_from_ineq_val)
    ci = gi - s if m_i > 0 else zeros(0)
    grad_x = obj_scale * oracles.eval_grad(x, params)
    A_e, A_i, A_all = oracles.eval_jac(x, params)

    dual_x = grad_x + _mat_t_vec(A_e, cur.lam_e, n) + _mat_t_vec(A_i, cur.lam_i, n) - cur.z_xl + cur.z_xu
    dual_s = -cur.lam_i - cur.z_sl + cur.z_su if m_i > 0 else zeros(0)
    dl_x, du_x = _bound_distances(x, b.x_lb, b.x_ub, b.x_l_mask, b.x_u_mask)
    dl_s, du_s = _bound_distances(s, b.g_lb, b.g_ub, b.g_l_mask, b.g_u_mask)

    # 2. Check strict and acceptable convergence (WB06 §2.1 Eqs. (4)-(6))
    e_0, p_inf, d_inf, c_inf_0 = _kkt_error(dual_x, dual_s, ce, ci, cur, dl_x, du_x, dl_s, du_s, b, zero, settings.s_max)
    converged_strict = (e_0 <= rt.tol) & (p_inf <= rt.constr_viol_tol) & (d_inf <= rt.dual_inf_tol) & (c_inf_0 <= rt.compl_inf_tol)
    is_acceptable_now = (e_0 <= rt.tol_acceptable) & (p_inf <= Expr.const(settings.acceptable_constr_viol_tol))
    accept_count_next = where(is_acceptable_now, st.accept_count + const_int(1), const_int(0))
    converged_accept = (
      const_bool(False) if settings.acceptable_iter <= 0 else is_acceptable_now & (accept_count_next >= const_int(settings.acceptable_iter))
    )
    hit_max_iter = (st.iter.cast(F64) >= rt.max_iter) | (st.iter >= const_int(settings.max_iter_cap))
    nonfinite_cur = ~all_finite((f_val, x, s, ce, ci, grad_x))

    early_status = where(
      nonfinite_cur,
      const_int(ScalySolveStatus.ERROR),
      where(
        converged_strict,
        const_int(ScalySolveStatus.OK),
        where(
          converged_accept,
          const_int(ScalySolveStatus.ACCEPTABLE),
          where(hit_max_iter, const_int(ScalySolveStatus.MAX_ITER), const_int(-1)),
        ),
      ),
    )

    def stop_here() -> _MainState:
      return st._replace(accept_count=accept_count_next, status=early_status, obj=f_val, primal_viol=p_inf)

    def take_step() -> _MainState:
      # 3. Monotone barrier parameter update (WB06 §2.1 Eq. (7) + Fatrop fast decrease)
      max_drops = const_int(10) if settings.mu_allow_fast_monotone_decrease else where(equal(st.iter, const_int(0)), const_int(10), const_int(1))

      def mu_keep(ms: _MuState) -> Expr:
        e_m, _, _, _ = _kkt_error(dual_x, dual_s, ce, ci, cur, dl_x, du_x, dl_s, du_s, b, ms.mu, settings.s_max)
        return (ms.drops < max_drops) & (ms.mu > mu_floor) & (e_m <= Expr.const(settings.kappa_eps) * ms.mu)

      def mu_step(ms: _MuState) -> _MuState:
        m_new = std_max(mu_floor, std_min(Expr.const(settings.kappa_mu) * ms.mu, ms.mu ** Expr.const(settings.theta_mu)))
        return _MuState(m_new, ms.drops + const_int(1), const_bool(True))

      mu_out, _ = while_loop(mu_keep, mu_step, _MuState(st.mu, const_int(0), const_bool(False)), max_iter=10)
      mu_cur = mu_out.mu
      tau = std_max(Expr.const(settings.tau_min), one - mu_cur)
      filt = where(mu_out.changed, _filter_reset(st.theta_max, settings.filter_capacity), st.filt)

      # 4. Evaluate Hessian and compute Newton search direction with inertia correction
      H_utri = oracles.eval_hess(x, params, obj_scale, cur.lam_e, cur.lam_i)
      sd = _compute_search_dir_orig(kkt, H_utri, A_all, dual_x, dual_s, ce, ci, dl_x, du_x, dl_s, du_s, cur, b, mu_cur, st.delta_w_last, settings)

      # 5. Filter line search with SOC (WB06 §§2.2-2.4)
      theta_cur = _l1_norm(ce) + _l1_norm(ci)
      bar_x, grad_bx, _ = _barrier_val_and_grad(dl_x, du_x, b.x_l_mask, b.x_u_mask, mu_cur, settings.kappa_d)
      bar_s, grad_bs, _ = _barrier_val_and_grad(dl_s, du_s, b.g_l_mask, b.g_u_mask, mu_cur, settings.kappa_d)
      phi_cur = obj_scale * f_val + bar_x + bar_s
      d_phi = _dot(grad_x + grad_bx, sd.step.dx) + _dot(grad_bs, sd.step.ds)

      a_pr_max = std_min(
        _max_primal_step(sd.step.dx, dl_x, du_x, b.x_l_mask, b.x_u_mask, tau),
        _max_primal_step(sd.step.ds, dl_s, du_s, b.g_l_mask, b.g_u_mask, tau),
      )
      a_du_max = std_min(
        _max_dual_step(sd.step.dz_xl, sd.step.dz_xu, cur.z_xl, cur.z_xu, b.x_l_mask, b.x_u_mask, tau),
        _max_dual_step(sd.step.dz_sl, sd.step.dz_su, cur.z_sl, cur.z_su, b.g_l_mask, b.g_u_mask, tau),
      )

      rel_step_x = norm_inf(sd.step.dx / std_max(one, x.abs()))
      rel_step_s = norm_inf(sd.step.ds / std_max(one, s.abs())) if m_i > 0 else zero
      is_tiny = sd.solved & (std_max(rel_step_x, rel_step_s) < Expr.const(10.0 * _EPS))

      alpha_min_switch = where(
        d_phi < zero,
        Expr.const(settings.delta_switch)
        * (theta_cur ** Expr.const(settings.s_theta))
        / std_max(Expr.const(1e-30), (-d_phi) ** Expr.const(settings.s_phi)),
        one,
      )
      alpha_min_theta = where(d_phi < zero, -Expr.const(settings.gamma_phi) * theta_cur / std_min(Expr.const(-1e-30), d_phi), one)
      alpha_min = Expr.const(settings.alpha_min_frac) * where(
        d_phi < zero,
        where(
          theta_cur <= theta_min,
          std_min(Expr.const(settings.gamma_theta), std_min(alpha_min_switch, alpha_min_theta)),
          std_min(Expr.const(settings.gamma_theta), alpha_min_theta),
        ),
        Expr.const(settings.gamma_theta),
      )

      def eval_trial(x_t: Expr, s_t: Expr, al_t: Expr) -> tuple[Expr, Expr, Expr, Expr, Expr, Expr]:
        ft, cet, git = oracles.eval_fg(x_t, params, b.eq_from_ineq_val)
        cit = git - s_t if m_i > 0 else zeros(0)
        th_t = _l1_norm(cet) + _l1_norm(cit)
        dlx_t, dux_t = _bound_distances(x_t, b.x_lb, b.x_ub, b.x_l_mask, b.x_u_mask)
        dls_t, dus_t = _bound_distances(s_t, b.g_lb, b.g_ub, b.g_l_mask, b.g_u_mask)
        bx_t, _, okx = _barrier_val_and_grad(dlx_t, dux_t, b.x_l_mask, b.x_u_mask, mu_cur, settings.kappa_d)
        bs_t, _, oks = _barrier_val_and_grad(dls_t, dus_t, b.g_l_mask, b.g_u_mask, mu_cur, settings.kappa_d)
        phi_t = obj_scale * ft + bx_t + bs_t
        fin_t = okx & oks & isfinite(th_t) & isfinite(phi_t) & (th_t <= st.theta_max)
        filter_ok = fin_t & _filter_acceptable(th_t, phi_t, filt, settings.filter_capacity)

        switch = (d_phi < zero) & (
          al_t * ((-std_min(zero, d_phi)) ** Expr.const(settings.s_phi))
          > Expr.const(settings.delta_switch) * (theta_cur ** Expr.const(settings.s_theta))
        )
        is_f_type = (theta_cur <= theta_min) & switch
        armijo = phi_t <= phi_cur + Expr.const(settings.eta_phi) * al_t * d_phi + Expr.const(10.0 * _EPS) * phi_cur.abs()
        suff_dec = (th_t <= Expr.const(1.0 - settings.gamma_theta) * theta_cur) | (
          phi_t <= phi_cur - Expr.const(settings.gamma_phi) * theta_cur + Expr.const(10.0 * _EPS) * phi_cur.abs()
        )
        return filter_ok & where(is_f_type, armijo, suff_dec), is_f_type, fin_t & (~filter_ok), th_t, cet, cit

      acc0, ftype0, rej_filt0, th_t0, ce_t0, ci_t0 = eval_trial(x + a_pr_max * sd.step.dx, s + a_pr_max * sd.step.ds, a_pr_max)

      # Second-Order Correction (WB06 §2.4 Eqs. (24)-(28))
      try_soc = sd.solved & (~is_tiny) & (~acc0) & (th_t0 >= theta_cur) & const_bool(settings.max_soc > 0)
      soc0 = _SOCState(
        const_int(0), const_bool(False), ~try_soc, const_bool(False), a_pr_max * ce + ce_t0, a_pr_max * ci + ci_t0, th_t0, a_pr_max, sd.step
      )

      def soc_step(ss_: _SOCState) -> _SOCState:
        r_i_soc = ss_.c_soc_i + sd.sigma_s_inv * sd.ss if m_i > 0 else zeros(0)
        sf, step_c = _solve_pd_orig(
          kkt,
          H_utri,
          A_all,
          sd.fac,
          sd.D_x_aug,
          sd.D_e,
          sd.D_i,
          sd.sigma_s_inv,
          sd.ss,
          sd.r_x_red,
          ss_.c_soc_e,
          r_i_soc,
          sd.cl_x,
          sd.cu_x,
          sd.cl_s,
          sd.cu_s,
          dl_x,
          du_x,
          dl_s,
          du_s,
          cur,
          b,
        )
        ok_c = equal(sf, const_int(LinsolFlag.SUCCESS))
        al_c = std_min(
          _max_primal_step(step_c.dx, dl_x, du_x, b.x_l_mask, b.x_u_mask, tau),
          _max_primal_step(step_c.ds, dl_s, du_s, b.g_l_mask, b.g_u_mask, tau),
        )
        acc_c, ftype_c, _, th_c, ce_c, ci_c = eval_trial(x + al_c * step_c.dx, s + al_c * step_c.ds, al_c)
        acc_now = ok_c & acc_c
        return _SOCState(
          soc_it=ss_.soc_it + const_int(1),
          acc=acc_now,
          stop=(~ok_c) | ((~acc_now) & (th_c > Expr.const(settings.kappa_soc) * ss_.th_prev)),
          f_type=where(acc_now, ftype_c, ss_.f_type),
          c_soc_e=al_c * ss_.c_soc_e + ce_c,
          c_soc_i=al_c * ss_.c_soc_i + ci_c,
          th_prev=th_c,
          alpha=where(acc_now, al_c, ss_.alpha),
          step=where(acc_now, step_c, ss_.step),
        )

      soc_res, _ = while_loop(
        lambda ss_: (~ss_.acc) & (~ss_.stop) & (ss_.soc_it < const_int(settings.max_soc)),
        soc_step,
        soc0,
        max_iter=max(1, settings.max_soc),
      )

      # Backtracking halving loop if neither first trial nor SOC accepted
      need_bt = sd.solved & (~is_tiny) & (~acc0) & (~soc_res.acc)
      bt0 = _BTState(Expr.const(0.5) * a_pr_max, ~need_bt, const_bool(False), rej_filt0, const_int(1))

      def bt_step(bs: _BTState) -> _BTState:
        acc_b, ftype_b, rf_b, _, _, _ = eval_trial(x + bs.alpha * sd.step.dx, s + bs.alpha * sd.step.ds, bs.alpha)
        return _BTState(where(acc_b, bs.alpha, Expr.const(0.5) * bs.alpha), acc_b, where(acc_b, ftype_b, bs.f_type), rf_b, bs.bt + const_int(1))

      bt_res, _ = while_loop(
        lambda bs: (~bs.acc) & (bs.bt < const_int(settings.max_backtracks)) & (bs.alpha >= alpha_min),
        bt_step,
        bt0,
        max_iter=settings.max_backtracks,
      )

      used_soc = (~is_tiny) & (~acc0) & soc_res.acc
      ls_accepted = sd.solved & (is_tiny | acc0 | soc_res.acc | (need_bt & bt_res.acc))
      step = where(used_soc, soc_res.step, sd.step)
      alpha_pr = where(is_tiny | acc0, a_pr_max, where(used_soc, soc_res.alpha, bt_res.alpha))
      alpha_du = where(
        used_soc,
        std_min(
          _max_dual_step(step.dz_xl, step.dz_xu, cur.z_xl, cur.z_xu, b.x_l_mask, b.x_u_mask, tau),
          _max_dual_step(step.dz_sl, step.dz_su, cur.z_sl, cur.z_su, b.g_l_mask, b.g_u_mask, tau),
        ),
        a_du_max,
      )
      is_f_step = where(is_tiny, const_bool(True), where(acc0, ftype0, where(used_soc, soc_res.f_type, bt_res.f_type)))
      bt_count = where(is_tiny | acc0, const_int(0), where(used_soc, soc_res.soc_it, bt_res.bt))

      filt_next = where(ls_accepted & (~is_f_step), _filter_augment(theta_cur, phi_cur, filt, settings), filt)
      first_rej_by_filt = ls_accepted & (~acc0) & (~is_tiny) & bt_res.rej_filt
      streak = where(first_rej_by_filt, st.filter_rej_streak + const_int(1), const_int(0))
      do_filt_reset = (streak >= const_int(settings.filter_reset_trigger)) & (st.filter_resets < const_int(settings.max_filter_resets))
      theta_max_new = where(do_filt_reset, std_max(theta_min * Expr.const(10.0), st.theta_max * Expr.const(0.1)), st.theta_max)
      filt_next = where(do_filt_reset, _filter_reset(theta_max_new, settings.filter_capacity), filt_next)
      filter_resets_next = where(do_filt_reset, st.filter_resets + const_int(1), st.filter_resets)
      streak_next = where(do_filt_reset, const_int(0), streak)

      x_ls, s_ls = x + alpha_pr * step.dx, s + alpha_pr * step.ds
      dlx_ls, dux_ls = _bound_distances(x_ls, b.x_lb, b.x_ub, b.x_l_mask, b.x_u_mask)
      dls_ls, dus_ls = _bound_distances(s_ls, b.g_lb, b.g_ub, b.g_l_mask, b.g_u_mask)
      z_xl_ls, z_xu_ls = _clamp_bound_duals(
        cur.z_xl + alpha_du * step.dz_xl, cur.z_xu + alpha_du * step.dz_xu, dlx_ls, dux_ls, b.x_l_mask, b.x_u_mask, mu_cur, settings.kappa_sigma
      )
      z_sl_ls, z_su_ls = _clamp_bound_duals(
        cur.z_sl + alpha_du * step.dz_sl, cur.z_su + alpha_du * step.dz_su, dls_ls, dus_ls, b.g_l_mask, b.g_u_mask, mu_cur, settings.kappa_sigma
      )
      it_ls = Iterate(x_ls, s_ls, cur.lam_e + alpha_pr * step.dlam_e, cur.lam_i + alpha_pr * step.dlam_i, z_xl_ls, z_xu_ls, z_sl_ls, z_su_ls)

      tiny_next = where(is_tiny, st.tiny_count + const_int(1), const_int(0))
      force_mu_drop = is_tiny & (tiny_next >= const_int(2)) & (mu_cur > mu_floor)
      mu_after_ls = where(
        force_mu_drop,
        std_max(mu_floor, std_min(Expr.const(settings.kappa_mu) * mu_cur, mu_cur ** Expr.const(settings.theta_mu))),
        mu_cur,
      )
      tiny_stagnated = is_tiny & (tiny_next >= const_int(3)) & (mu_cur <= mu_floor)

      # 6. Soft & hard restoration branch (only executed when ~ls_accepted)
      kkt_l1_cur = _l1_norm(dual_x) + _l1_norm(dual_s) + theta_cur

      def no_resto() -> _RestoOutcome:
        return _RestoOutcome(cur, filt, const_int(-1))

      def do_resto() -> _RestoOutcome:
        al_soft = std_min(a_pr_max, a_du_max)
        x_sf, s_sf = x + al_soft * sd.step.dx, s + al_soft * sd.step.ds
        le_sf, li_sf = cur.lam_e + al_soft * sd.step.dlam_e, cur.lam_i + al_soft * sd.step.dlam_i
        dlx_sf, dux_sf = _bound_distances(x_sf, b.x_lb, b.x_ub, b.x_l_mask, b.x_u_mask)
        dls_sf, dus_sf = _bound_distances(s_sf, b.g_lb, b.g_ub, b.g_l_mask, b.g_u_mask)
        zxl_sf, zxu_sf = _clamp_bound_duals(
          cur.z_xl + al_soft * sd.step.dz_xl, cur.z_xu + al_soft * sd.step.dz_xu, dlx_sf, dux_sf, b.x_l_mask, b.x_u_mask, mu_cur, settings.kappa_sigma
        )
        zsl_sf, zsu_sf = _clamp_bound_duals(
          cur.z_sl + al_soft * sd.step.dz_sl, cur.z_su + al_soft * sd.step.dz_su, dls_sf, dus_sf, b.g_l_mask, b.g_u_mask, mu_cur, settings.kappa_sigma
        )
        it_soft = Iterate(x_sf, s_sf, le_sf, li_sf, zxl_sf, zxu_sf, zsl_sf, zsu_sf)

        f_sf, ce_sf, gi_sf = oracles.eval_fg(x_sf, params, b.eq_from_ineq_val)
        ci_sf = gi_sf - s_sf if m_i > 0 else zeros(0)
        th_sf = _l1_norm(ce_sf) + _l1_norm(ci_sf)
        bx_sf, _, okx_sf = _barrier_val_and_grad(dlx_sf, dux_sf, b.x_l_mask, b.x_u_mask, mu_cur, settings.kappa_d)
        bs_sf, _, oks_sf = _barrier_val_and_grad(dls_sf, dus_sf, b.g_l_mask, b.g_u_mask, mu_cur, settings.kappa_d)
        phi_sf = obj_scale * f_sf + bx_sf + bs_sf
        Ae_sf, Ai_sf, _ = oracles.eval_jac(x_sf, params)
        dx_sf = obj_scale * oracles.eval_grad(x_sf, params) + _mat_t_vec(Ae_sf, le_sf, n) + _mat_t_vec(Ai_sf, li_sf, n) - zxl_sf + zxu_sf
        ds_sf = -li_sf - zsl_sf + zsu_sf if m_i > 0 else zeros(0)
        kkt_l1_sf = _l1_norm(dx_sf) + _l1_norm(ds_sf) + th_sf
        soft_ok = (
          sd.solved
          & okx_sf
          & oks_sf
          & isfinite(phi_sf)
          & isfinite(kkt_l1_sf)
          & (kkt_l1_sf <= Expr.const(settings.soft_resto_factor) * kkt_l1_cur)
          & _filter_acceptable(th_sf, phi_sf, filt, settings.filter_capacity)
        )

        filt_aug = _filter_augment(theta_cur, phi_cur, filt, settings)
        can_hard = (~soft_ok) & const_bool((m_e + m_i) > 0) & (theta_cur > rt.constr_viol_tol * Expr.const(1e-2))

        def skip_hard() -> _HardBranchOut:
          return _HardBranchOut(cur, const_bool(False), const_bool(False))

        def run_hard() -> _HardBranchOut:
          hr = _hard_restoration(oracles, kkt, params, b, obj_scale, cur, mu_cur, theta_cur, filt_aug, settings, rt)
          le_h, li_h = _init_eq_multipliers(oracles, kkt, hr.x, params, obj_scale, hr.z_xl, hr.z_xu, hr.z_sl, hr.z_su, settings)
          return _HardBranchOut(Iterate(hr.x, hr.s, le_h, li_h, hr.z_xl, hr.z_xu, hr.z_sl, hr.z_su), hr.succeeded, hr.infeasible)

        hr_out = cond(can_hard, (skip_hard, run_hard))
        r_status = where(
          soft_ok | hr_out.succeeded,
          const_int(-1),
          where(hr_out.infeasible, const_int(ScalySolveStatus.PRIMAL_INFEASIBLE), const_int(ScalySolveStatus.ERROR)),
        )
        return _RestoOutcome(
          it=where(soft_ok, it_soft, where(hr_out.succeeded, hr_out.it, cur)),
          filt=where(soft_ok, filt, filt_aug),
          status=r_status,
        )

      resto_res = cond(~ls_accepted, (no_resto, do_resto))
      next_status = where(
        ls_accepted,
        where(
          tiny_stagnated,
          where(is_acceptable_now, const_int(ScalySolveStatus.ACCEPTABLE), const_int(ScalySolveStatus.NUMERICS)),
          const_int(-1),
        ),
        resto_res.status,
      )
      return _MainState(
        it=where(ls_accepted, it_ls, resto_res.it),
        mu=where(ls_accepted, mu_after_ls, mu_cur),
        delta_w_last=where(ls_accepted, sd.delta_w_last_new, st.delta_w_last),
        filt=where(ls_accepted, filt_next, resto_res.filt),
        theta_max=where(ls_accepted, theta_max_new, st.theta_max),
        filter_rej_streak=where(ls_accepted, streak_next, const_int(0)),
        filter_resets=where(ls_accepted, filter_resets_next, st.filter_resets),
        accept_count=accept_count_next,
        tiny_count=where(ls_accepted, tiny_next, const_int(0)),
        iter=where(equal(next_status, const_int(-1)), st.iter + const_int(1), st.iter),
        status=next_status,
        obj=f_val,
        primal_viol=p_inf,
        step_inf=where(ls_accepted, norm_inf(alpha_pr * step.dx), st.step_inf),
        alpha=where(ls_accepted, alpha_pr, st.alpha),
        backtracks=st.backtracks + where(ls_accepted, bt_count, const_int(0)),
      )

    return cond(equal(early_status, const_int(-1)), (stop_here, take_step))

  final, _ = while_loop(lambda st: equal(st.status, const_int(-1)), main_step, state0, max_iter=settings.max_iter_cap + 2)
  final_status = where(equal(final.status, const_int(-1)), const_int(ScalySolveStatus.MAX_ITER), final.status)

  inv_scale = one / obj_scale
  f_final, ce_final, gi_final = oracles.eval_fg(final.it.x, params, b.eq_from_ineq_val)
  ci_final = gi_final - final.it.s if m_i > 0 else zeros(0)
  return NLPResult(
    x=final.it.x,
    lam_box=(final.it.z_xu - final.it.z_xl) * inv_scale,
    lam_e=final.it.lam_e * inv_scale,
    lam_i=final.it.lam_i * inv_scale,
    status=final_status,
    iter=final.iter,
    obj=f_final,
    primal_viol=std_max(norm_inf(ce_final), norm_inf(ci_final)),
    step_inf=final.step_inf,
    alpha=final.alpha,
    backtracks=final.backtracks,
  )
