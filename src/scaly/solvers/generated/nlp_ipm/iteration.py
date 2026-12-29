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
  dot,
  equal,
  index_set,
  isfinite,
  norm_1,
  norm_inf,
  tree_map,
  where,
  zeros,
)
from ...stats import ScalySolveStatus
from ..common import F64, I64, const_bool, const_int, masked_min, std_max, std_min
from ..kkt import combine_rhs
from .kkt import AugmentedKKT
from .oracles import NLPBoundValues, NLPOracles
from .types import Filter, Iterate, LinsolFlag, NLPResult, NLPSettings, RuntimeNLPSettings, Step

_EPS = float(np.finfo(np.float64).eps)
_RUNNING = -1


def _mat_t_vec(A: Expr, v: Expr, n: int) -> Expr:
  if A.shape[0] == 0 or (A.type.pattern is not None and A.type.pattern.nnz == 0):
    return zeros(n)
  return A.T @ v


def _project_to_bounds(v: Expr, lb: Expr, ub: Expr, l_mask: Expr, u_mask: Expr, settings: NLPSettings) -> Expr:
  """WB06 §3.6 / Fatrop BSD ``IpInitializer::initialize_slacks`` interior projection."""
  if v.size == 0:
    return v
  both = l_mask & u_mask
  width = std_max(0.0, ub - lb)
  pl = std_min(settings.bound_push * std_max(1.0, lb.abs()), settings.bound_frac * width)
  pr = std_min(settings.bound_push * std_max(1.0, ub.abs()), settings.bound_frac * width)
  proj_both = std_min(std_max(v, lb + pl), ub - pr)
  proj_l = std_max(v, lb + settings.bound_push * std_max(1.0, lb.abs()))
  proj_u = std_min(v, ub - settings.bound_push * std_max(1.0, ub.abs()))
  return where(both, proj_both, where(l_mask, proj_l, where(u_mask, proj_u, v)))


def _bound_distances(v: Expr, lb: Expr, ub: Expr, l_mask: Expr, u_mask: Expr) -> tuple[Expr, Expr]:
  """Distance to lower and upper bounds, returning 1.0 where no bound is active."""
  if v.size == 0:
    return v, v
  return where(l_mask, v - lb, 1.0), where(u_mask, ub - v, 1.0)


def _barrier_val_and_grad(dl: Expr, du: Expr, l_mask: Expr, u_mask: Expr, mu: Expr, kappa_d: float) -> tuple[Expr, Expr, Expr]:
  """Log-barrier value, gradient, and strict-interior flag (WB06 §2.1 & Fatrop BSD ``IpIterate``)."""
  if dl.size == 0:
    return Expr.const(0.0), dl, const_bool(True)
  strict = sc_all((~l_mask | (dl > 0.0)) & (~u_mask | (du > 0.0)))
  dl_s = where(l_mask & (dl > 0.0), dl, 1.0)
  du_s = where(u_mask & (du > 0.0), du, 1.0)
  only_l, only_u = l_mask & (~u_mask), u_mask & (~l_mask)
  val = (
    where(l_mask, -mu * dl_s.log(), 0.0).sum()
    + where(u_mask, -mu * du_s.log(), 0.0).sum()
    + where(only_l, kappa_d * mu * dl, 0.0).sum()
    + where(only_u, kappa_d * mu * du, 0.0).sum()
  )
  grad = where(l_mask, -mu / dl_s, 0.0) + where(u_mask, mu / du_s, 0.0) + where(only_l, kappa_d * mu, 0.0) + where(only_u, -kappa_d * mu, 0.0)
  return val, grad, strict


def _max_primal_step(dv: Expr, dl: Expr, du: Expr, l_mask: Expr, u_mask: Expr, tau: Expr) -> Expr:
  """Fraction-to-boundary primal step size ``alpha_max_pr <= 1`` (WB06 Eq. (15a))."""
  if dv.size == 0:
    return Expr.const(1.0)
  neg, pos = l_mask & (dv < 0.0), u_mask & (dv > 0.0)
  a_l = masked_min(-tau * dl / where(neg, dv, -1.0), neg)
  a_u = masked_min(tau * du / where(pos, dv, 1.0), pos)
  return std_min(1.0, std_min(a_l, a_u))


def _max_dual_step(dz_l: Expr, dz_u: Expr, z_l: Expr, z_u: Expr, l_mask: Expr, u_mask: Expr, tau: Expr) -> Expr:
  """Fraction-to-boundary dual step size ``alpha_max_du <= 1`` (WB06 Eq. (15b))."""
  if z_l.size == 0:
    return Expr.const(1.0)
  neg_l, neg_u = l_mask & (dz_l < 0.0), u_mask & (dz_u < 0.0)
  a_l = masked_min(-tau * z_l / where(neg_l, dz_l, -1.0), neg_l)
  a_u = masked_min(-tau * z_u / where(neg_u, dz_u, -1.0), neg_u)
  return std_min(1.0, std_min(a_l, a_u))


def _clamp_bound_duals(z_l: Expr, z_u: Expr, dl: Expr, du: Expr, l_mask: Expr, u_mask: Expr, mu: Expr, kappa_sigma: float) -> tuple[Expr, Expr]:
  """WB06 Eq. (16) projection of bound multipliers into ``[mu/(kappa_sigma*d), kappa_sigma*mu/d]``."""
  if z_l.size == 0:
    return z_l, z_u
  dl_s = where(l_mask & (dl > 0.0), dl, 1.0)
  du_s = where(u_mask & (du > 0.0), du, 1.0)
  return (
    where(l_mask, clip(z_l, mu / (kappa_sigma * dl_s), kappa_sigma * mu / dl_s), 0.0),
    where(u_mask, clip(z_u, mu / (kappa_sigma * du_s), kappa_sigma * mu / du_s), 0.0),
  )


def _advance_iterate(cur: Iterate, step: Step, a_pr: Expr, a_du: Expr, b: NLPBoundValues, mu: Expr, settings: NLPSettings) -> Iterate:
  """Advance ``cur`` along ``step`` by ``(a_pr, a_du)`` and clamp bound multipliers to WB06 Eq. (16)."""
  x_new, s_new = cur.x + a_pr * step.dx, cur.s + a_pr * step.ds
  dl_x, du_x = _bound_distances(x_new, b.x_lb, b.x_ub, b.x_l_mask, b.x_u_mask)
  dl_s, du_s = _bound_distances(s_new, b.g_lb, b.g_ub, b.g_l_mask, b.g_u_mask)
  z_xl, z_xu = _clamp_bound_duals(
    cur.z_xl + a_du * step.dz_xl, cur.z_xu + a_du * step.dz_xu, dl_x, du_x, b.x_l_mask, b.x_u_mask, mu, settings.kappa_sigma
  )
  z_sl, z_su = _clamp_bound_duals(
    cur.z_sl + a_du * step.dz_sl, cur.z_su + a_du * step.dz_su, dl_s, du_s, b.g_l_mask, b.g_u_mask, mu, settings.kappa_sigma
  )
  return Iterate(x_new, s_new, cur.lam_e + a_pr * step.dlam_e, cur.lam_i + a_pr * step.dlam_i, z_xl, z_xu, z_sl, z_su)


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
  new_th = ((1.0 - settings.gamma_theta) * theta).reshape((1,))
  new_ph = (phi - settings.gamma_phi * theta).reshape((1,))
  return Filter(
    index_set(filt.theta, slot, new_th),
    index_set(filt.phi, slot, new_ph),
    where(filt.length < const_int(cap), filt.length + const_int(1), const_int(cap)),
  )


class _EvalPoint(NamedTuple):
  """Problem quantities, residuals, and bound distances at the current iterate."""

  f: Expr
  ce: Expr
  ci: Expr
  grad_x: Expr
  A_e: Expr
  A_i: Expr
  A_all: Expr
  dual_x: Expr
  dual_s: Expr
  dl_x: Expr
  du_x: Expr
  dl_s: Expr
  du_s: Expr


class _ReducedSystem(NamedTuple):
  """Pre-eliminated bound terms and KKT factorization shared by search-direction and SOC solves."""

  H_utri: Expr
  A_all: Expr
  D_x_aug: Expr
  D_e: Expr
  D_i: Expr
  sigma_s_inv: Expr
  r_x_red: Expr
  ss: Expr
  cl_x: Expr
  cu_x: Expr
  cl_s: Expr
  cu_s: Expr
  fac: Any


class _SearchDir(NamedTuple):
  solved: Expr
  step: Step
  sys: _ReducedSystem
  delta_w_last_new: Expr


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


class _LineSearchOut(NamedTuple):
  accepted: Expr
  is_tiny: Expr
  step: Step
  alpha_pr: Expr
  alpha_du: Expr
  a_pr_max: Expr
  a_du_max: Expr
  is_f_step: Expr
  bt_count: Expr
  first_rej_by_filt: Expr
  theta_cur: Expr
  phi_cur: Expr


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


def _kkt_error(ev: _EvalPoint, it: Iterate, b: NLPBoundValues, mu: Expr, s_max: float) -> tuple[Expr, Expr, Expr, Expr]:
  """Scaled KKT error ``(E_mu, primal_inf, dual_inf, compl_inf)`` (WB06 Eqs. (4)-(6), Fatrop BSD ``IpIterate::e_mu``)."""
  n_bx = where(b.x_l_mask, 1.0, 0.0).sum() + where(b.x_u_mask, 1.0, 0.0).sum()
  n_bs = where(b.g_l_mask, 1.0, 0.0).sum() + where(b.g_u_mask, 1.0, 0.0).sum()
  n_bounds = n_bx + n_bs
  n_dual = n_bounds + float(it.lam_e.size + it.lam_i.size)

  z_l1 = norm_1(it.z_xl) + norm_1(it.z_xu) + norm_1(it.z_sl) + norm_1(it.z_su)
  lam_l1 = norm_1(it.lam_e) + norm_1(it.lam_i)
  lam_mean = where(n_dual > 0.0, (z_l1 + lam_l1) / std_max(1.0, n_dual), 0.0)
  z_mean = where(n_bounds > 0.0, z_l1 / std_max(1.0, n_bounds), 0.0)
  sd = std_max(1.0, lam_mean / s_max)
  sc_ = std_max(1.0, z_mean / s_max)

  primal_inf = std_max(norm_inf(ev.ce), norm_inf(ev.ci))
  dual_inf = std_max(norm_inf(ev.dual_x), norm_inf(ev.dual_s)) / sd

  comp_terms = (
    where(b.x_l_mask, it.z_xl * ev.dl_x - mu, 0.0),
    where(b.x_u_mask, it.z_xu * ev.du_x - mu, 0.0),
    where(b.g_l_mask, it.z_sl * ev.dl_s - mu, 0.0),
    where(b.g_u_mask, it.z_su * ev.du_s - mu, 0.0),
  )
  compl_inf = std_max(std_max(norm_inf(comp_terms[0]), norm_inf(comp_terms[1])), std_max(norm_inf(comp_terms[2]), norm_inf(comp_terms[3]))) / sc_
  return std_max(primal_inf, std_max(dual_inf, compl_inf)), primal_inf, dual_inf, compl_inf


def _solve_pd_orig(
  kkt: AugmentedKKT, sys: _ReducedSystem, r_e: Expr, r_i_red: Expr, ev: _EvalPoint, it: Iterate, b: NLPBoundValues
) -> tuple[Expr, Step]:
  """Solve reduced augmented system and back-substitute ``(flag, Step)``."""
  flag, dx, dlam_e, dlam_i = kkt.solve(sys.H_utri, sys.A_all, sys.D_x_aug, sys.D_e, sys.D_i, sys.fac, sys.r_x_red, r_e, r_i_red)
  dz_xl = where(b.x_l_mask, (-sys.cl_x - it.z_xl * dx) / ev.dl_x, 0.0)
  dz_xu = where(b.x_u_mask, (-sys.cu_x + it.z_xu * dx) / ev.du_x, 0.0)
  ds = sys.sigma_s_inv * (dlam_i - sys.ss)
  dz_sl = where(b.g_l_mask, (-sys.cl_s - it.z_sl * ds) / ev.dl_s, 0.0)
  dz_su = where(b.g_u_mask, (-sys.cu_s + it.z_su * ds) / ev.du_s, 0.0)
  return flag, Step(dx, ds, dlam_e, dlam_i, dz_xl, dz_xu, dz_sl, dz_su)


def _update_mu(ev: _EvalPoint, it: Iterate, b: NLPBoundValues, mu: Expr, mu_floor: Expr, iter_idx: Expr, settings: NLPSettings) -> tuple[Expr, Expr]:
  """Monotone barrier parameter update (WB06 §2.1 Eq. (7) + Fatrop fast decrease)."""
  max_drops = const_int(10) if settings.mu_allow_fast_monotone_decrease else where(equal(iter_idx, const_int(0)), const_int(10), const_int(1))

  def mu_keep(ms: _MuState) -> Expr:
    e_m, _, _, _ = _kkt_error(ev, it, b, ms.mu, settings.s_max)
    return (ms.drops < max_drops) & (ms.mu > mu_floor) & (e_m <= settings.kappa_eps * ms.mu)

  def mu_step(ms: _MuState) -> _MuState:
    m_new = std_max(mu_floor, std_min(settings.kappa_mu * ms.mu, ms.mu**settings.theta_mu))
    return _MuState(m_new, ms.drops + const_int(1), const_bool(True))

  out, _ = while_loop(mu_keep, mu_step, _MuState(mu, const_int(0), const_bool(False)), max_iter=10)
  return out.mu, out.changed


def _compute_search_dir_orig(
  kkt: AugmentedKKT,
  H_utri: Expr,
  ev: _EvalPoint,
  it: Iterate,
  b: NLPBoundValues,
  mu: Expr,
  delta_w_last: Expr,
  settings: NLPSettings,
) -> _SearchDir:
  """Fatrop BSD ``IpSearchDirImpl::compute_search_dir`` with primal/dual inertia correction."""
  n, m_e, m_i = ev.dual_x.size, ev.ce.size, ev.ci.size

  cl_x = where(b.x_l_mask, it.z_xl * ev.dl_x - mu, 0.0)
  cu_x = where(b.x_u_mask, it.z_xu * ev.du_x - mu, 0.0)
  sigma_x_base = where(b.x_l_mask, it.z_xl / ev.dl_x, 0.0) + where(b.x_u_mask, it.z_xu / ev.du_x, 0.0)
  r_x_red = ev.dual_x + where(b.x_l_mask, cl_x / ev.dl_x, 0.0) - where(b.x_u_mask, cu_x / ev.du_x, 0.0)

  cl_s = where(b.g_l_mask, it.z_sl * ev.dl_s - mu, 0.0)
  cu_s = where(b.g_u_mask, it.z_su * ev.du_s - mu, 0.0)
  sigma_s_base = where(b.g_l_mask, it.z_sl / ev.dl_s, 0.0) + where(b.g_u_mask, it.z_su / ev.du_s, 0.0)
  ss = ev.dual_s + where(b.g_l_mask, cl_s / ev.dl_s, 0.0) - where(b.g_u_mask, cu_s / ev.du_s, 0.0)

  state0 = _InertiaState(
    delta_w=Expr.const(0.0),
    delta_c=Expr.const(0.0),
    first_w=const_bool(True),
    solved=const_bool(False),
    failed=const_bool(False),
    it=const_int(0),
    step=Step.zeros(n, m_e, m_i),
    D_x_aug=zeros(n),
    D_e=zeros(m_e),
    D_i=zeros(m_i),
    sigma_s_inv=zeros(m_i),
    fac=kkt.zero_factors(),
  )

  def inertia_step(s: _InertiaState) -> _InertiaState:
    dw, dc = s.delta_w, s.delta_c
    D_x_aug = sigma_x_base + dw
    D_e = zeros(m_e) + dc
    sig_s_inv = 1.0 / std_max(1e-30, sigma_s_base + dw)
    D_i = sig_s_inv + dc
    r_i_red = ev.ci + sig_s_inv * ss

    fac_flag, fac_state = kkt.factor(H_utri, ev.A_all, D_x_aug, D_e, D_i)
    sys = _ReducedSystem(H_utri, ev.A_all, D_x_aug, D_e, D_i, sig_s_inv, r_x_red, ss, cl_x, cu_x, cl_s, cu_s, fac_state)
    flag, step_cand = cond(
      equal(fac_flag, const_int(LinsolFlag.SUCCESS)),
      (lambda: (fac_flag, Step.zeros(n, m_e, m_i)), lambda: _solve_pd_orig(kkt, sys, ev.ce, r_i_red, ev, it, b)),
    )
    ok_now = equal(flag, const_int(LinsolFlag.SUCCESS))
    is_indef = equal(flag, const_int(LinsolFlag.INDEFINITE))
    is_rank = equal(flag, const_int(LinsolFlag.NOFULL_RANK))
    is_nan = equal(flag, const_int(LinsolFlag.NAN))

    dw_first = where(equal(delta_w_last, 0.0), settings.delta_w0, std_max(delta_w_last * settings.kappa_wmin, settings.delta_wmin))
    dw_more = where(equal(delta_w_last, 0.0), dw * settings.kappa_wplusem, dw * settings.kappa_wplus)
    dw_next = where(is_indef, where(s.first_w, dw_first, dw_more), dw)
    dw_exceeded = is_indef & (~(dw_next <= settings.delta_w_max))

    dc_cand = settings.delta_c_stripe * (mu**settings.kappa_c)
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
  sys_final = _ReducedSystem(H_utri, ev.A_all, res.D_x_aug, res.D_e, res.D_i, res.sigma_s_inv, r_x_red, ss, cl_x, cu_x, cl_s, cu_s, res.fac)
  return _SearchDir(res.solved, res.step, sys_final, where(res.solved & (res.delta_w > 0.0), res.delta_w, delta_w_last))


def _filter_line_search(
  oracles: NLPOracles,
  kkt: AugmentedKKT,
  params: Any,
  b: NLPBoundValues,
  obj_scale: Expr,
  ev: _EvalPoint,
  it: Iterate,
  sd: _SearchDir,
  mu_cur: Expr,
  tau: Expr,
  filt: Filter,
  theta_min: Expr,
  theta_max: Expr,
  settings: NLPSettings,
) -> _LineSearchOut:
  """Filter line search with second-order corrections and backtracking (WB06 §§2.2-2.4)."""
  theta_cur = norm_1(ev.ce) + norm_1(ev.ci)
  bar_x, grad_bx, _ = _barrier_val_and_grad(ev.dl_x, ev.du_x, b.x_l_mask, b.x_u_mask, mu_cur, settings.kappa_d)
  bar_s, grad_bs, _ = _barrier_val_and_grad(ev.dl_s, ev.du_s, b.g_l_mask, b.g_u_mask, mu_cur, settings.kappa_d)
  phi_cur = obj_scale * ev.f + bar_x + bar_s
  d_phi = dot(ev.grad_x + grad_bx, sd.step.dx) + dot(grad_bs, sd.step.ds)

  a_pr_max = std_min(
    _max_primal_step(sd.step.dx, ev.dl_x, ev.du_x, b.x_l_mask, b.x_u_mask, tau),
    _max_primal_step(sd.step.ds, ev.dl_s, ev.du_s, b.g_l_mask, b.g_u_mask, tau),
  )
  a_du_max = std_min(
    _max_dual_step(sd.step.dz_xl, sd.step.dz_xu, it.z_xl, it.z_xu, b.x_l_mask, b.x_u_mask, tau),
    _max_dual_step(sd.step.dz_sl, sd.step.dz_su, it.z_sl, it.z_su, b.g_l_mask, b.g_u_mask, tau),
  )

  rel_step = std_max(norm_inf(sd.step.dx / std_max(1.0, it.x.abs())), norm_inf(sd.step.ds / std_max(1.0, it.s.abs())))
  is_tiny = sd.solved & (rel_step < 10.0 * _EPS)

  alpha_min_switch = where(
    d_phi < 0.0,
    settings.delta_switch * (theta_cur**settings.s_theta) / std_max(1e-30, (-d_phi) ** settings.s_phi),
    1.0,
  )
  alpha_min_theta = where(d_phi < 0.0, -settings.gamma_phi * theta_cur / std_min(-1e-30, d_phi), 1.0)
  alpha_min = settings.alpha_min_frac * where(
    d_phi < 0.0,
    where(
      theta_cur <= theta_min,
      std_min(settings.gamma_theta, std_min(alpha_min_switch, alpha_min_theta)),
      std_min(settings.gamma_theta, alpha_min_theta),
    ),
    settings.gamma_theta,
  )

  def eval_trial(x_t: Expr, s_t: Expr, al_t: Expr) -> tuple[Expr, Expr, Expr, Expr, Expr, Expr]:
    ft, cet, git = oracles.eval_fg(x_t, params, b.eq_from_ineq_val)
    cit = git - s_t
    th_t = norm_1(cet) + norm_1(cit)
    dlx_t, dux_t = _bound_distances(x_t, b.x_lb, b.x_ub, b.x_l_mask, b.x_u_mask)
    dls_t, dus_t = _bound_distances(s_t, b.g_lb, b.g_ub, b.g_l_mask, b.g_u_mask)
    bx_t, _, okx = _barrier_val_and_grad(dlx_t, dux_t, b.x_l_mask, b.x_u_mask, mu_cur, settings.kappa_d)
    bs_t, _, oks = _barrier_val_and_grad(dls_t, dus_t, b.g_l_mask, b.g_u_mask, mu_cur, settings.kappa_d)
    phi_t = obj_scale * ft + bx_t + bs_t
    fin_t = okx & oks & isfinite(th_t) & isfinite(phi_t) & (th_t <= theta_max)
    filter_ok = fin_t & _filter_acceptable(th_t, phi_t, filt, settings.filter_capacity)

    switch = (d_phi < 0.0) & (al_t * ((-std_min(0.0, d_phi)) ** settings.s_phi) > settings.delta_switch * (theta_cur**settings.s_theta))
    is_f_type = (theta_cur <= theta_min) & switch
    armijo = phi_t <= phi_cur + settings.eta_phi * al_t * d_phi + 10.0 * _EPS * phi_cur.abs()
    suff_dec = (th_t <= (1.0 - settings.gamma_theta) * theta_cur) | (phi_t <= phi_cur - settings.gamma_phi * theta_cur + 10.0 * _EPS * phi_cur.abs())
    return filter_ok & where(is_f_type, armijo, suff_dec), is_f_type, fin_t & (~filter_ok), th_t, cet, cit

  acc0, ftype0, rej_filt0, th_t0, ce_t0, ci_t0 = eval_trial(it.x + a_pr_max * sd.step.dx, it.s + a_pr_max * sd.step.ds, a_pr_max)

  # Second-Order Correction (WB06 §2.4 Eqs. (24)-(28))
  try_soc = sd.solved & (~is_tiny) & (~acc0) & (th_t0 >= theta_cur) & const_bool(settings.max_soc > 0)
  soc0 = _SOCState(
    const_int(0), const_bool(False), ~try_soc, const_bool(False), a_pr_max * ev.ce + ce_t0, a_pr_max * ev.ci + ci_t0, th_t0, a_pr_max, sd.step
  )

  def soc_step(ss_: _SOCState) -> _SOCState:
    r_i_soc = ss_.c_soc_i + sd.sys.sigma_s_inv * sd.sys.ss
    sf, step_c = _solve_pd_orig(kkt, sd.sys, ss_.c_soc_e, r_i_soc, ev, it, b)
    ok_c = equal(sf, const_int(LinsolFlag.SUCCESS))
    al_c = std_min(
      _max_primal_step(step_c.dx, ev.dl_x, ev.du_x, b.x_l_mask, b.x_u_mask, tau),
      _max_primal_step(step_c.ds, ev.dl_s, ev.du_s, b.g_l_mask, b.g_u_mask, tau),
    )
    acc_c, ftype_c, _, th_c, ce_c, ci_c = eval_trial(it.x + al_c * step_c.dx, it.s + al_c * step_c.ds, al_c)
    acc_now = ok_c & acc_c
    return _SOCState(
      soc_it=ss_.soc_it + const_int(1),
      acc=acc_now,
      stop=(~ok_c) | ((~acc_now) & (th_c > settings.kappa_soc * ss_.th_prev)),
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
  bt0 = _BTState(0.5 * a_pr_max, ~need_bt, const_bool(False), rej_filt0, const_int(1))

  def bt_step(bs: _BTState) -> _BTState:
    acc_b, ftype_b, rf_b, _, _, _ = eval_trial(it.x + bs.alpha * sd.step.dx, it.s + bs.alpha * sd.step.ds, bs.alpha)
    return _BTState(where(acc_b, bs.alpha, 0.5 * bs.alpha), acc_b, where(acc_b, ftype_b, bs.f_type), rf_b, bs.bt + const_int(1))

  bt_res, _ = while_loop(
    lambda bs: (~bs.acc) & (bs.bt < const_int(settings.max_backtracks)) & (bs.alpha >= alpha_min),
    bt_step,
    bt0,
    max_iter=settings.max_backtracks,
  )

  used_soc = (~is_tiny) & (~acc0) & soc_res.acc
  accepted = sd.solved & (is_tiny | acc0 | soc_res.acc | (need_bt & bt_res.acc))
  step = where(used_soc, soc_res.step, sd.step)
  alpha_pr = where(is_tiny | acc0, a_pr_max, where(used_soc, soc_res.alpha, bt_res.alpha))
  alpha_du = where(
    used_soc,
    std_min(
      _max_dual_step(step.dz_xl, step.dz_xu, it.z_xl, it.z_xu, b.x_l_mask, b.x_u_mask, tau),
      _max_dual_step(step.dz_sl, step.dz_su, it.z_sl, it.z_su, b.g_l_mask, b.g_u_mask, tau),
    ),
    a_du_max,
  )
  is_f_step = where(is_tiny, const_bool(True), where(acc0, ftype0, where(used_soc, soc_res.f_type, bt_res.f_type)))
  bt_count = where(is_tiny | acc0, const_int(0), where(used_soc, soc_res.soc_it, bt_res.bt))
  first_rej_by_filt = accepted & (~acc0) & (~is_tiny) & bt_res.rej_filt
  return _LineSearchOut(accepted, is_tiny, step, alpha_pr, alpha_du, a_pr_max, a_du_max, is_f_step, bt_count, first_rej_by_filt, theta_cur, phi_cur)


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
) -> _HardBranchOut:
  """WB06 §3.3.1 & Fatrop BSD ``IpNlpResto`` + ``IpInitializerResto`` + ``PdSolverResto`` L1-elastic restoration."""
  n, m_e, m_i = oracles.n, oracles.m_e, oracles.m_i
  m_a = m_e + m_i
  rho = settings.resto_rho

  _, ce0, gi0 = oracles.eval_fg(entry.x, params, b.eq_from_ineq_val)
  c0 = combine_rhs(ce0, gi0 - entry.s)

  mu_r0 = std_max(mu_orig, norm_inf(c0))
  zeta = mu_r0.sqrt()
  dr_x = 1.0 / std_max(1.0, entry.x.abs())
  dr_s = 1.0 / std_max(1.0, entry.s.abs())
  damp_x, damp_s = zeta * dr_x * dr_x, zeta * dr_s * dr_s

  if m_a > 0:
    a, half_c = mu_r0 / (2.0 * rho), 0.5 * c0
    rad = (a * a + half_c * half_c).sqrt()
    p0 = std_max(where(c0 >= 0.0, a + (a * a) / std_max(1e-30, rad + half_c), (a - half_c) + rad), 1e-12)
    n0 = std_max(where(c0 >= 0.0, (a + half_c) + rad, a + (a * a) / std_max(1e-30, rad - half_c)), 1e-12)
    zp0, zn0 = mu_r0 / p0, mu_r0 / n0
  else:
    p0 = n0 = zp0 = zn0 = zeros(0)

  it0 = Iterate(
    x=entry.x,
    s=entry.s,
    lam_e=zeros(m_e),
    lam_i=zeros(m_i),
    z_xl=where(b.x_l_mask, std_min(entry.z_xl, rho), 0.0),
    z_xu=where(b.x_u_mask, std_min(entry.z_xu, rho), 0.0),
    z_sl=where(b.g_l_mask, std_min(entry.z_sl, rho), 0.0),
    z_su=where(b.g_u_mask, std_min(entry.z_su, rho), 0.0),
  )
  state0 = _RestoState(it0, p0, n0, zp0, zn0, mu_r0, Expr.const(0.0), const_int(0), const_bool(False), const_bool(False), const_bool(False))
  pos_mask, no_mask = Expr.const(np.ones(m_a, dtype=bool)), Expr.const(np.zeros(m_a, dtype=bool))

  def resto_step(st: _RestoState) -> _RestoState:
    cur = st.it
    x, s, p_v, n_v, zp, zn, mu_r = cur.x, cur.s, st.p, st.n_var, st.zp, st.zn, st.mu_r

    f_orig, ce, gi = oracles.eval_fg(x, params, b.eq_from_ineq_val)
    ci = gi - s
    theta_orig = norm_1(ce) + norm_1(ci)
    dl_x, du_x = _bound_distances(x, b.x_lb, b.x_ub, b.x_l_mask, b.x_u_mask)
    dl_s, du_s = _bound_distances(s, b.g_lb, b.g_ub, b.g_l_mask, b.g_u_mask)
    bar_x_orig, _, _ = _barrier_val_and_grad(dl_x, du_x, b.x_l_mask, b.x_u_mask, mu_orig, settings.kappa_d)
    bar_s_orig, _, _ = _barrier_val_and_grad(dl_s, du_s, b.g_l_mask, b.g_u_mask, mu_orig, settings.kappa_d)
    phi_orig = obj_scale * f_orig + bar_x_orig + bar_s_orig

    can_exit = (
      (st.iter >= const_int(1))
      & (theta_orig <= settings.required_infeasibility_reduction * theta_entry)
      & _filter_acceptable(theta_orig, phi_orig, filt, settings.filter_capacity)
    )

    A_e, A_i, A_all = oracles.eval_jac(x, params)
    c_orig_all = combine_rhs(ce, ci)
    c_resto = c_orig_all + p_v - n_v
    c_e_r, c_i_r = c_resto[:m_e], c_resto[m_e:]

    dual_x_r = damp_x * (x - entry.x) + _mat_t_vec(A_e, cur.lam_e, n) + _mat_t_vec(A_i, cur.lam_i, n) - cur.z_xl + cur.z_xu
    dual_s_r = damp_s * (s - entry.s) - cur.lam_i - cur.z_sl + cur.z_su
    lam_all = combine_rhs(cur.lam_e, cur.lam_i)
    f_p, f_n = rho + lam_all - zp, rho - lam_all - zn

    def _resto_err(target_mu: Expr | float) -> Expr:
      comp = std_max(
        std_max(norm_inf(where(b.x_l_mask, cur.z_xl * dl_x - target_mu, 0.0)), norm_inf(where(b.x_u_mask, cur.z_xu * du_x - target_mu, 0.0))),
        std_max(
          std_max(norm_inf(where(b.g_l_mask, cur.z_sl * dl_s - target_mu, 0.0)), norm_inf(where(b.g_u_mask, cur.z_su * du_s - target_mu, 0.0))),
          std_max(norm_inf(zp * p_v - target_mu), norm_inf(zn * n_v - target_mu)),
        ),
      )
      return std_max(
        std_max(norm_inf(c_resto), std_max(norm_inf(dual_x_r), norm_inf(dual_s_r))), std_max(std_max(norm_inf(f_p), norm_inf(f_n)), comp)
      )

    is_infeas = (~can_exit) & (_resto_err(0.0) <= settings.resto_tol) & (norm_inf(c_orig_all) > rt.constr_viol_tol)
    mu_r_next = where(
      _resto_err(mu_r) <= settings.kappa_eps * mu_r,
      std_max(1e-9, std_min(settings.kappa_mu * mu_r, mu_r**settings.theta_mu)),
      mu_r,
    )
    tau = std_max(settings.tau_min, 1.0 - mu_r_next)

    H_utri = oracles.eval_hess(x, params, Expr.const(0.0), cur.lam_e, cur.lam_i)
    cl_x, cu_x = where(b.x_l_mask, cur.z_xl * dl_x - mu_r_next, 0.0), where(b.x_u_mask, cur.z_xu * du_x - mu_r_next, 0.0)
    sigma_x_base = damp_x + where(b.x_l_mask, cur.z_xl / dl_x, 0.0) + where(b.x_u_mask, cur.z_xu / du_x, 0.0)
    r_x_red = dual_x_r + where(b.x_l_mask, cl_x / dl_x, 0.0) - where(b.x_u_mask, cu_x / du_x, 0.0)

    cl_s, cu_s = where(b.g_l_mask, cur.z_sl * dl_s - mu_r_next, 0.0), where(b.g_u_mask, cur.z_su * du_s - mu_r_next, 0.0)
    sigma_s_base = damp_s + where(b.g_l_mask, cur.z_sl / dl_s, 0.0) + where(b.g_u_mask, cur.z_su / du_s, 0.0)
    ss = dual_s_r + where(b.g_l_mask, cl_s / dl_s, 0.0) - where(b.g_u_mask, cu_s / du_s, 0.0)

    rhs_cp, rhs_cn = zp * p_v - mu_r_next, zn * n_v - mu_r_next
    f_pp, f_nn = f_p + rhs_cp / p_v, f_n + rhs_cn / n_v
    dw_init = where(equal(st.delta_w_last, 0.0), settings.delta_w0, st.delta_w_last)

    def r_try(rs: _RestoInertiaState) -> _RestoInertiaState:
      dw_val = rs.dw
      D_x_aug = sigma_x_base + dw_val
      Xpm1 = p_v / std_max(1e-30, p_v * dw_val + zp)
      Xnm1 = n_v / std_max(1e-30, n_v * dw_val + zn)
      D_pn = Xpm1 + Xnm1
      r_pn = -Xpm1 * f_pp + Xnm1 * f_nn
      D_e_aug, r_e_aug = D_pn[:m_e], c_e_r + r_pn[:m_e]
      sig_s_inv = 1.0 / std_max(1e-30, sigma_s_base + dw_val)
      D_i_aug, r_i_aug = sig_s_inv + D_pn[m_e:], c_i_r + sig_s_inv * ss + r_pn[m_e:]

      ff, fstate = kkt.factor(H_utri, A_all, D_x_aug, D_e_aug, D_i_aug)
      sf, dx, dle, dli = kkt.solve(H_utri, A_all, D_x_aug, D_e_aug, D_i_aug, fstate, r_x_red, r_e_aug, r_i_aug)
      ok_s = equal(ff, const_int(LinsolFlag.SUCCESS)) & equal(sf, const_int(LinsolFlag.SUCCESS))
      ds = sig_s_inv * (dli - ss)
      cand_step = Step(
        dx,
        ds,
        dle,
        dli,
        where(b.x_l_mask, (-cl_x - cur.z_xl * dx) / dl_x, 0.0),
        where(b.x_u_mask, (-cu_x + cur.z_xu * dx) / du_x, 0.0),
        where(b.g_l_mask, (-cl_s - cur.z_sl * ds) / dl_s, 0.0),
        where(b.g_u_mask, (-cu_s + cur.z_su * ds) / du_s, 0.0),
      )
      dlam_all = combine_rhs(dle, dli)
      dp, dn = Xpm1 * (-f_pp - dlam_all), Xnm1 * (-f_nn + dlam_all)
      dzp, dzn = (-rhs_cp - zp * dp) / p_v, (-rhs_cn - zn * dn) / n_v
      dw_next = where(equal(rs.k, const_int(0)), dw_init, dw_val * 10.0)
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

    rs0 = _RestoInertiaState(
      Expr.const(0.0), const_bool(False), const_int(0), Step.zeros(n, m_e, m_i), zeros(m_a), zeros(m_a), zeros(m_a), zeros(m_a)
    )
    rs, _ = while_loop(lambda r: (~r.ok) & (r.k < const_int(10)), r_try, rs0, max_iter=10)

    a_pr = std_min(
      std_min(
        _max_primal_step(rs.step.dx, dl_x, du_x, b.x_l_mask, b.x_u_mask, tau), _max_primal_step(rs.step.ds, dl_s, du_s, b.g_l_mask, b.g_u_mask, tau)
      ),
      std_min(
        _max_primal_step(rs.dp, p_v, zeros(m_a) + 1.0, pos_mask, no_mask, tau),
        _max_primal_step(rs.dn, n_v, zeros(m_a) + 1.0, pos_mask, no_mask, tau),
      ),
    )
    a_du = std_min(
      std_min(
        _max_dual_step(rs.step.dz_xl, rs.step.dz_xu, cur.z_xl, cur.z_xu, b.x_l_mask, b.x_u_mask, tau),
        _max_dual_step(rs.step.dz_sl, rs.step.dz_su, cur.z_sl, cur.z_su, b.g_l_mask, b.g_u_mask, tau),
      ),
      std_min(
        _max_dual_step(rs.dzp, zeros(m_a), zp, zeros(m_a), pos_mask, no_mask, tau),
        _max_dual_step(rs.dzn, zeros(m_a), zn, zeros(m_a), pos_mask, no_mask, tau),
      ),
    )

    def _resto_phi(xt: Expr, st_: Expr, pt: Expr, nt: Expr, dlx: Expr, dux: Expr, dls: Expr, dus: Expr) -> tuple[Expr, Expr]:
      bx, _, okx = _barrier_val_and_grad(dlx, dux, b.x_l_mask, b.x_u_mask, mu_r_next, settings.kappa_d)
      bs, _, oks = _barrier_val_and_grad(dls, dus, b.g_l_mask, b.g_u_mask, mu_r_next, settings.kappa_d)
      okpn = sc_all((pt > 0.0) & (nt > 0.0))
      bpn = -mu_r_next * (std_max(1e-30, pt).log().sum() + std_max(1e-30, nt).log().sum())
      dx_ref, ds_ref = dr_x * (xt - entry.x), dr_s * (st_ - entry.s)
      obj = 0.5 * zeta * (dot(dx_ref, dx_ref) + dot(ds_ref, ds_ref)) + rho * (pt.sum() + nt.sum())
      return obj + bx + bs + bpn, okx & oks & okpn

    th_r0 = norm_1(c_resto)
    phi_r0, _ = _resto_phi(x, s, p_v, n_v, dl_x, du_x, dl_s, du_s)

    def rls_step(ls: _RestoLSState) -> _RestoLSState:
      al = ls.alpha
      xt, st_, pt, nt = x + al * rs.step.dx, s + al * rs.step.ds, p_v + al * rs.dp, n_v + al * rs.dn
      _, cet, git = oracles.eval_fg(xt, params, b.eq_from_ineq_val)
      th_t = norm_1(combine_rhs(cet, git - st_) + pt - nt)
      dlx_t, dux_t = _bound_distances(xt, b.x_lb, b.x_ub, b.x_l_mask, b.x_u_mask)
      dls_t, dus_t = _bound_distances(st_, b.g_lb, b.g_ub, b.g_l_mask, b.g_u_mask)
      phi_t, ok_bar = _resto_phi(xt, st_, pt, nt, dlx_t, dux_t, dls_t, dus_t)
      fin_t = ok_bar & isfinite(th_t) & isfinite(phi_t)
      improved = fin_t & (
        (th_t <= (1.0 - settings.gamma_theta) * th_r0) | (phi_t <= phi_r0 - settings.gamma_phi * th_r0 + 10.0 * _EPS * phi_r0.abs())
      )
      return _RestoLSState(where(improved, al, 0.5 * al), improved, ls.bt + const_int(1))

    rls, _ = while_loop(lambda ls: (~ls.acc) & (ls.bt < const_int(16)), rls_step, _RestoLSState(a_pr, const_bool(False), const_int(0)), max_iter=16)
    take = (~can_exit) & (~is_infeas) & rs.ok & rls.acc
    alpha_use, a_du_use = where(take, rls.alpha, 0.0), where(take, a_du, 0.0)

    cand_it = _advance_iterate(cur, rs.step, alpha_use, a_du_use, b, mu_r_next, settings)
    p_new, n_new = p_v + alpha_use * rs.dp, n_v + alpha_use * rs.dn
    zp_n, _ = _clamp_bound_duals(zp + a_du_use * rs.dzp, zeros(m_a), p_new, zeros(m_a) + 1.0, pos_mask, no_mask, mu_r_next, settings.kappa_sigma)
    zn_n, _ = _clamp_bound_duals(zn + a_du_use * rs.dzn, zeros(m_a), n_new, zeros(m_a) + 1.0, pos_mask, no_mask, mu_r_next, settings.kappa_sigma)

    return _RestoState(
      it=where(take, cand_it, cur),
      p=p_new,
      n_var=n_new,
      zp=where(take, zp_n, zp),
      zn=where(take, zn_n, zn),
      mu_r=where(take, mu_r_next, mu_r),
      delta_w_last=where(take & (rs.dw > 0.0), rs.dw, st.delta_w_last),
      iter=st.iter + const_int(1),
      done=can_exit | is_infeas | ((~can_exit) & (~is_infeas) & (~take)),
      succeeded=can_exit,
      infeasible=is_infeas,
    )

  out, _ = while_loop(lambda st: (~st.done) & (st.iter < const_int(settings.resto_max_iter)), resto_step, state0, max_iter=settings.resto_max_iter)
  lm = settings.lam_max
  z_xl = where(b.x_l_mask, where(out.it.z_xl > lm, 1.0, std_max(1e-8, out.it.z_xl)), 0.0)
  z_xu = where(b.x_u_mask, where(out.it.z_xu > lm, 1.0, std_max(1e-8, out.it.z_xu)), 0.0)
  z_sl = where(b.g_l_mask, where(out.it.z_sl > lm, 1.0, std_max(1e-8, out.it.z_sl)), 0.0)
  z_su = where(b.g_u_mask, where(out.it.z_su > lm, 1.0, std_max(1e-8, out.it.z_su)), 0.0)
  le_h, li_h = _init_eq_multipliers(oracles, kkt, out.it.x, params, obj_scale, z_xl, z_xu, z_sl, z_su, settings)
  return _HardBranchOut(Iterate(out.it.x, out.it.s, le_h, li_h, z_xl, z_xu, z_sl, z_su), out.succeeded, out.infeasible)


def _run_restoration(
  oracles: NLPOracles,
  kkt: AugmentedKKT,
  params: Any,
  b: NLPBoundValues,
  obj_scale: Expr,
  ev: _EvalPoint,
  cur: Iterate,
  sd: _SearchDir,
  ls: _LineSearchOut,
  mu_cur: Expr,
  filt: Filter,
  settings: NLPSettings,
  rt: RuntimeNLPSettings,
) -> _RestoOutcome:
  """Soft restoration attempt followed by L1-elastic hard restoration if needed (WB06 §3.3)."""
  n = oracles.n
  kkt_l1_cur = norm_1(ev.dual_x) + norm_1(ev.dual_s) + ls.theta_cur

  al_soft = std_min(ls.a_pr_max, ls.a_du_max)
  it_soft = _advance_iterate(cur, sd.step, al_soft, al_soft, b, mu_cur, settings)
  dlx_sf, dux_sf = _bound_distances(it_soft.x, b.x_lb, b.x_ub, b.x_l_mask, b.x_u_mask)
  dls_sf, dus_sf = _bound_distances(it_soft.s, b.g_lb, b.g_ub, b.g_l_mask, b.g_u_mask)
  f_sf, ce_sf, gi_sf = oracles.eval_fg(it_soft.x, params, b.eq_from_ineq_val)
  th_sf = norm_1(ce_sf) + norm_1(gi_sf - it_soft.s)
  bx_sf, _, okx_sf = _barrier_val_and_grad(dlx_sf, dux_sf, b.x_l_mask, b.x_u_mask, mu_cur, settings.kappa_d)
  bs_sf, _, oks_sf = _barrier_val_and_grad(dls_sf, dus_sf, b.g_l_mask, b.g_u_mask, mu_cur, settings.kappa_d)
  phi_sf = obj_scale * f_sf + bx_sf + bs_sf
  Ae_sf, Ai_sf, _ = oracles.eval_jac(it_soft.x, params)
  dx_sf = (
    obj_scale * oracles.eval_grad(it_soft.x, params)
    + _mat_t_vec(Ae_sf, it_soft.lam_e, n)
    + _mat_t_vec(Ai_sf, it_soft.lam_i, n)
    - it_soft.z_xl
    + it_soft.z_xu
  )
  ds_sf = -it_soft.lam_i - it_soft.z_sl + it_soft.z_su
  kkt_l1_sf = norm_1(dx_sf) + norm_1(ds_sf) + th_sf
  soft_ok = (
    sd.solved
    & okx_sf
    & oks_sf
    & isfinite(phi_sf)
    & isfinite(kkt_l1_sf)
    & (kkt_l1_sf <= settings.soft_resto_factor * kkt_l1_cur)
    & _filter_acceptable(th_sf, phi_sf, filt, settings.filter_capacity)
  )

  filt_aug = _filter_augment(ls.theta_cur, ls.phi_cur, filt, settings)
  can_hard = (~soft_ok) & const_bool((oracles.m_e + oracles.m_i) > 0) & (ls.theta_cur > rt.constr_viol_tol * 1e-2)
  hr_out = cond(
    can_hard,
    (
      lambda: _HardBranchOut(cur, const_bool(False), const_bool(False)),
      lambda: _hard_restoration(oracles, kkt, params, b, obj_scale, cur, mu_cur, ls.theta_cur, filt_aug, settings, rt),
    ),
  )
  r_status = where(
    soft_ok | hr_out.succeeded,
    const_int(_RUNNING),
    where(hr_out.infeasible, const_int(ScalySolveStatus.PRIMAL_INFEASIBLE), const_int(ScalySolveStatus.ERROR)),
  )
  return _RestoOutcome(
    it=where(soft_ok, it_soft, where(hr_out.succeeded, hr_out.it, cur)),
    filt=where(soft_ok, filt, filt_aug),
    status=r_status,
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
  D_x, D_e, D_i = Expr.const(np.ones(n)), zeros(m_e), Expr.const(np.ones(m_i))
  ff, fstate = kkt.factor(H_zero, A_all, D_x, D_e, D_i)
  sf, _, lam_e, lam_i = kkt.solve(H_zero, A_all, D_x, D_e, D_i, fstate, grad_x - z_xl + z_xu, zeros(m_e), -z_sl + z_su)
  ok = (
    equal(ff, const_int(LinsolFlag.SUCCESS))
    & equal(sf, const_int(LinsolFlag.SUCCESS))
    & all_finite(lam_e, lam_i)
    & (std_max(norm_inf(lam_e), norm_inf(lam_i)) < settings.lam_max)
  )
  return where(ok, lam_e, zeros(m_e)), where(ok, lam_i, zeros(m_i))


def solve_nlp_ipm(
  oracles: NLPOracles,
  kkt: AugmentedKKT,
  x0: Expr,
  params: Any,
  settings: NLPSettings,
  rt: RuntimeNLPSettings,
) -> NLPResult:
  """Run the full filter interior-point method on ``oracles`` with ``kkt``, returning ``NLPResult``."""
  n = oracles.n
  b = oracles.eval_bounds(params)
  init_status = where(
    b.bounds_nan,
    const_int(ScalySolveStatus.NUMERICS),
    where(b.bounds_crossed, const_int(ScalySolveStatus.PRIMAL_INFEASIBLE), const_int(_RUNNING)),
  )

  x_init = _project_to_bounds(x0, b.x_lb, b.x_ub, b.x_l_mask, b.x_u_mask, settings)
  f0, ce0, gi0 = oracles.eval_fg(x_init, params, b.eq_from_ineq_val)
  s_init = _project_to_bounds(gi0, b.g_lb, b.g_ub, b.g_l_mask, b.g_u_mask, settings)

  # Automatic objective scaling (WB06 §3.8 + tiny-cost normalization)
  g0_norm = norm_inf(oracles.eval_grad(x_init, params))
  obj_mag = std_max(g0_norm, oracles.eval_hess_cost_norm(x_init, params))
  obj_scale = where(
    g0_norm > settings.nlp_scaling_max_gradient,
    settings.nlp_scaling_max_gradient / std_max(1.0, g0_norm),
    where((obj_mag > 0.0) & (obj_mag < settings.tiny_cost_threshold), 1.0 / std_max(1e-30, obj_mag), 1.0),
  )

  z_xl0, z_xu0 = where(b.x_l_mask, 1.0, 0.0), where(b.x_u_mask, 1.0, 0.0)
  z_sl0, z_su0 = where(b.g_l_mask, 1.0, 0.0), where(b.g_u_mask, 1.0, 0.0)
  lam_e0, lam_i0 = _init_eq_multipliers(oracles, kkt, x_init, params, obj_scale, z_xl0, z_xu0, z_sl0, z_su0, settings)

  ci0 = gi0 - s_init
  theta0 = norm_1(ce0) + norm_1(ci0)
  theta_min, theta_max = 1e-4 * std_max(1.0, theta0), 1e4 * std_max(1.0, theta0)
  mu_floor = std_max(settings.mu_min, rt.tol / 10.0)

  state0 = _MainState(
    it=Iterate(x_init, s_init, lam_e0, lam_i0, z_xl0, z_xu0, z_sl0, z_su0),
    mu=rt.mu_init,
    delta_w_last=Expr.const(0.0),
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
    step_inf=Expr.const(0.0),
    alpha=Expr.const(0.0),
    backtracks=const_int(0),
  )

  def main_step(st: _MainState) -> _MainState:
    cur = st.it
    f_val, ce, gi = oracles.eval_fg(cur.x, params, b.eq_from_ineq_val)
    ci = gi - cur.s
    grad_x = obj_scale * oracles.eval_grad(cur.x, params)
    A_e, A_i, A_all = oracles.eval_jac(cur.x, params)
    dl_x, du_x = _bound_distances(cur.x, b.x_lb, b.x_ub, b.x_l_mask, b.x_u_mask)
    dl_s, du_s = _bound_distances(cur.s, b.g_lb, b.g_ub, b.g_l_mask, b.g_u_mask)
    ev = _EvalPoint(
      f=f_val,
      ce=ce,
      ci=ci,
      grad_x=grad_x,
      A_e=A_e,
      A_i=A_i,
      A_all=A_all,
      dual_x=grad_x + _mat_t_vec(A_e, cur.lam_e, n) + _mat_t_vec(A_i, cur.lam_i, n) - cur.z_xl + cur.z_xu,
      dual_s=-cur.lam_i - cur.z_sl + cur.z_su,
      dl_x=dl_x,
      du_x=du_x,
      dl_s=dl_s,
      du_s=du_s,
    )

    e_0, p_inf, d_inf, c_inf_0 = _kkt_error(ev, cur, b, Expr.const(0.0), settings.s_max)
    converged_strict = (e_0 <= rt.tol) & (p_inf <= rt.constr_viol_tol) & (d_inf <= rt.dual_inf_tol) & (c_inf_0 <= rt.compl_inf_tol)
    is_acceptable_now = (e_0 <= rt.tol_acceptable) & (p_inf <= settings.acceptable_constr_viol_tol)
    accept_count_next = where(is_acceptable_now, st.accept_count + const_int(1), const_int(0))
    converged_accept = (
      const_bool(False) if settings.acceptable_iter <= 0 else is_acceptable_now & (accept_count_next >= const_int(settings.acceptable_iter))
    )
    hit_max_iter = (st.iter.cast(F64) >= rt.max_iter) | (st.iter >= const_int(settings.compiled_max_iter))
    nonfinite_cur = ~all_finite(f_val, cur.x, cur.s, ce, ci, grad_x)

    early_status = where(
      nonfinite_cur,
      const_int(ScalySolveStatus.ERROR),
      where(
        converged_strict,
        const_int(ScalySolveStatus.OK),
        where(
          converged_accept,
          const_int(ScalySolveStatus.ACCEPTABLE),
          where(hit_max_iter, const_int(ScalySolveStatus.MAX_ITER), const_int(_RUNNING)),
        ),
      ),
    )

    def stop_here() -> _MainState:
      return st._replace(accept_count=accept_count_next, status=early_status, obj=f_val, primal_viol=p_inf)

    def take_step() -> _MainState:
      mu_cur, mu_changed = _update_mu(ev, cur, b, st.mu, mu_floor, st.iter, settings)
      tau = std_max(settings.tau_min, 1.0 - mu_cur)
      filt = where(mu_changed, _filter_reset(st.theta_max, settings.filter_capacity), st.filt)

      H_utri = oracles.eval_hess(cur.x, params, obj_scale, cur.lam_e, cur.lam_i)
      sd = _compute_search_dir_orig(kkt, H_utri, ev, cur, b, mu_cur, st.delta_w_last, settings)
      ls = _filter_line_search(oracles, kkt, params, b, obj_scale, ev, cur, sd, mu_cur, tau, filt, theta_min, st.theta_max, settings)

      filt_next = where(ls.accepted & (~ls.is_f_step), _filter_augment(ls.theta_cur, ls.phi_cur, filt, settings), filt)
      streak = where(ls.first_rej_by_filt, st.filter_rej_streak + const_int(1), const_int(0))
      do_filt_reset = (streak >= const_int(settings.filter_reset_trigger)) & (st.filter_resets < const_int(settings.max_filter_resets))
      theta_max_new = where(do_filt_reset, std_max(theta_min * 10.0, st.theta_max * 0.1), st.theta_max)
      filt_next = where(do_filt_reset, _filter_reset(theta_max_new, settings.filter_capacity), filt_next)

      it_ls = _advance_iterate(cur, ls.step, ls.alpha_pr, ls.alpha_du, b, mu_cur, settings)
      tiny_next = where(ls.is_tiny, st.tiny_count + const_int(1), const_int(0))
      mu_after_ls = where(
        ls.is_tiny & (tiny_next >= const_int(2)) & (mu_cur > mu_floor),
        std_max(mu_floor, std_min(settings.kappa_mu * mu_cur, mu_cur**settings.theta_mu)),
        mu_cur,
      )
      tiny_stagnated = ls.is_tiny & (tiny_next >= const_int(3)) & (mu_cur <= mu_floor)

      resto_res = cond(
        ~ls.accepted,
        (
          lambda: _RestoOutcome(cur, filt, const_int(_RUNNING)),
          lambda: _run_restoration(oracles, kkt, params, b, obj_scale, ev, cur, sd, ls, mu_cur, filt, settings, rt),
        ),
      )
      next_status = where(
        ls.accepted,
        where(
          tiny_stagnated, where(is_acceptable_now, const_int(ScalySolveStatus.ACCEPTABLE), const_int(ScalySolveStatus.NUMERICS)), const_int(_RUNNING)
        ),
        resto_res.status,
      )
      return _MainState(
        it=where(ls.accepted, it_ls, resto_res.it),
        mu=where(ls.accepted, mu_after_ls, mu_cur),
        delta_w_last=where(ls.accepted, sd.delta_w_last_new, st.delta_w_last),
        filt=where(ls.accepted, filt_next, resto_res.filt),
        theta_max=where(ls.accepted, theta_max_new, st.theta_max),
        filter_rej_streak=where(ls.accepted, where(do_filt_reset, const_int(0), streak), const_int(0)),
        filter_resets=where(ls.accepted, where(do_filt_reset, st.filter_resets + const_int(1), st.filter_resets), st.filter_resets),
        accept_count=accept_count_next,
        tiny_count=where(ls.accepted, tiny_next, const_int(0)),
        iter=where(equal(next_status, const_int(_RUNNING)), st.iter + const_int(1), st.iter),
        status=next_status,
        obj=f_val,
        primal_viol=p_inf,
        step_inf=where(ls.accepted, norm_inf(ls.alpha_pr * ls.step.dx), st.step_inf),
        alpha=where(ls.accepted, ls.alpha_pr, st.alpha),
        backtracks=st.backtracks + where(ls.accepted, ls.bt_count, const_int(0)),
      )

    return cond(equal(early_status, const_int(_RUNNING)), (stop_here, take_step))

  final, _ = while_loop(lambda st: equal(st.status, const_int(_RUNNING)), main_step, state0, max_iter=settings.compiled_max_iter + 2)
  final_status = where(equal(final.status, const_int(_RUNNING)), const_int(ScalySolveStatus.MAX_ITER), final.status)

  inv_scale = 1.0 / obj_scale
  f_final, ce_final, gi_final = oracles.eval_fg(final.it.x, params, b.eq_from_ineq_val)
  return NLPResult(
    x=final.it.x,
    lam_box=(final.it.z_xu - final.it.z_xl) * inv_scale,
    lam_e=final.it.lam_e * inv_scale,
    lam_i=final.it.lam_i * inv_scale,
    status=final_status,
    iter=final.iter,
    obj=f_final,
    primal_viol=std_max(norm_inf(ce_final), norm_inf(gi_final - final.it.s)),
    step_inf=final.step_inf,
    alpha=final.alpha,
    backtracks=final.backtracks,
  )
