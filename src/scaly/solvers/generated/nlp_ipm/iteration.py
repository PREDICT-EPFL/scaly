"""Clean-room filter interior-point iteration for ``nlp_ipm``.

Reproduces the filter line-search interior-point method of Wächter & Biegler (2006) [WB06] and
Vanroye et al. (2023) [F23] / Fatrop 1.2.0 (BSD-2 helpers: Copyright (c) 2024 Lander Vanroye,
KU Leuven; BSD-2 License): bound projection and least-squares multiplier initialization,
monotone barrier updates, inertia correction, filter line search with second-order corrections,
soft restoration, and L1-elastic hard restoration.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ....ir.expr import Expr, clip, concat, equal, index_set, isfinite, where
from ....ir.types import TensorType
from ...stats import ScalySolveStatus
from ..common import (
  BOOL,
  F64,
  I32,
  Layout,
  all_finite,
  all_true,
  branch,
  const_bool,
  const_int,
  inf_norm,
  loop,
  masked_min,
  std_max,
  std_min,
  zeros,
)
from .kkt import AugmentedKKT
from .oracles import NLPBoundValues, NLPOracles
from .types import LinsolFlag, NLPSettings, RuntimeNLPSettings

_EPS = float(np.finfo(np.float64).eps)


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
  bp = Expr.const(settings.bound_push)
  bf = Expr.const(settings.bound_frac)
  one = Expr.const(1.0)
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
  dl = where(l_mask, v - lb, one)
  du = where(u_mask, ub - v, one)
  return dl, du


def _barrier_val_and_grad(
  dl: Expr,
  du: Expr,
  l_mask: Expr,
  u_mask: Expr,
  mu: Expr,
  kappa_d: float,
) -> tuple[Expr, Expr, Expr]:
  """Log-barrier value, gradient, and strict-interior flag (WB06 §2.1 & Fatrop BSD ``IpIterate``)."""
  if dl.size == 0:
    return Expr.const(0.0), dl, const_bool(True)
  zero = Expr.const(0.0)
  one = Expr.const(1.0)
  strict = all_true((~l_mask | (dl > zero)) & (~u_mask | (du > zero)))
  dl_s = where(l_mask & (dl > zero), dl, one)
  du_s = where(u_mask & (du > zero), du, one)
  kd = Expr.const(kappa_d)
  only_l = l_mask & (~u_mask)
  only_u = u_mask & (~l_mask)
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
  zero = Expr.const(0.0)
  one = Expr.const(1.0)
  neg = l_mask & (dv < zero)
  pos = u_mask & (dv > zero)
  a_l = masked_min(-tau * dl / where(neg, dv, -one), neg)
  a_u = masked_min(tau * du / where(pos, dv, one), pos)
  return std_min(one, std_min(a_l, a_u))


def _max_dual_step(dz_l: Expr, dz_u: Expr, z_l: Expr, z_u: Expr, l_mask: Expr, u_mask: Expr, tau: Expr) -> Expr:
  """Fraction-to-boundary dual step size ``alpha_max_du <= 1`` (WB06 Eq. (15b))."""
  if z_l.size == 0:
    return Expr.const(1.0)
  zero = Expr.const(0.0)
  one = Expr.const(1.0)
  neg_l = l_mask & (dz_l < zero)
  neg_u = u_mask & (dz_u < zero)
  a_l = masked_min(-tau * z_l / where(neg_l, dz_l, -one), neg_l)
  a_u = masked_min(-tau * z_u / where(neg_u, dz_u, -one), neg_u)
  return std_min(one, std_min(a_l, a_u))


def _clamp_bound_duals(
  z_l: Expr,
  z_u: Expr,
  dl: Expr,
  du: Expr,
  l_mask: Expr,
  u_mask: Expr,
  mu: Expr,
  kappa_sigma: float,
) -> tuple[Expr, Expr]:
  """WB06 Eq. (16) projection of bound multipliers into ``[mu/(kappa_sigma*d), kappa_sigma*mu/d]``."""
  if z_l.size == 0:
    return z_l, z_u
  ks = Expr.const(kappa_sigma)
  zero = Expr.const(0.0)
  one = Expr.const(1.0)
  dl_s = where(l_mask & (dl > zero), dl, one)
  du_s = where(u_mask & (du > zero), du, one)
  zl_lo = mu / (ks * dl_s)
  zl_hi = ks * mu / dl_s
  zu_lo = mu / (ks * du_s)
  zu_hi = ks * mu / du_s
  return where(l_mask, clip(z_l, zl_lo, zl_hi), zero), where(u_mask, clip(z_u, zu_lo, zu_hi), zero)


def _kkt_error(
  dual_x: Expr,
  dual_s: Expr,
  c_e: Expr,
  c_i: Expr,
  z_xl: Expr,
  z_xu: Expr,
  z_sl: Expr,
  z_su: Expr,
  dl_x: Expr,
  du_x: Expr,
  dl_s: Expr,
  du_s: Expr,
  lam_e: Expr,
  lam_i: Expr,
  b: NLPBoundValues,
  mu: Expr,
  s_max: float,
) -> tuple[Expr, Expr, Expr, Expr]:
  """Scaled KKT error ``(E_mu, primal_inf, dual_inf, compl_inf)`` (WB06 Eqs. (4)-(6), Fatrop BSD ``IpIterate::e_mu``)."""
  zero = Expr.const(0.0)
  sm = Expr.const(s_max)
  n_bx = where(b.x_l_mask, Expr.const(1.0), zero).sum() + where(b.x_u_mask, Expr.const(1.0), zero).sum()
  n_bs = (where(b.g_l_mask, Expr.const(1.0), zero).sum() + where(b.g_u_mask, Expr.const(1.0), zero).sum()) if z_sl.size > 0 else zero
  n_bounds = n_bx + n_bs
  n_eq = Expr.const(float(lam_e.size + lam_i.size))
  n_dual = n_bounds + n_eq

  z_l1 = _l1_norm(z_xl) + _l1_norm(z_xu) + _l1_norm(z_sl) + _l1_norm(z_su)
  lam_l1 = _l1_norm(lam_e) + _l1_norm(lam_i)
  lam_mean = where(n_dual > zero, (z_l1 + lam_l1) / std_max(Expr.const(1.0), n_dual), zero)
  z_mean = where(n_bounds > zero, z_l1 / std_max(Expr.const(1.0), n_bounds), zero)
  sd = std_max(Expr.const(1.0), lam_mean / sm)
  sc = std_max(Expr.const(1.0), z_mean / sm)

  primal_inf = std_max(inf_norm(c_e), inf_norm(c_i))
  dual_inf = std_max(inf_norm(dual_x), inf_norm(dual_s)) / sd

  cl_x = where(b.x_l_mask, z_xl * dl_x - mu, zero)
  cu_x = where(b.x_u_mask, z_xu * du_x - mu, zero)
  cl_s = where(b.g_l_mask, z_sl * dl_s - mu, zero) if z_sl.size > 0 else zeros(0)
  cu_s = where(b.g_u_mask, z_su * du_s - mu, zero) if z_su.size > 0 else zeros(0)
  compl_inf = std_max(std_max(inf_norm(cl_x), inf_norm(cu_x)), std_max(inf_norm(cl_s), inf_norm(cu_s))) / sc
  return std_max(primal_inf, std_max(dual_inf, compl_inf)), primal_inf, dual_inf, compl_inf


def _filter_reset(theta_max: Expr, cap: int) -> tuple[Expr, Expr, Expr]:
  """Initialize filter with entry 0 = ``(theta_max, +inf)``."""
  th = Expr.const(np.full(cap, np.inf))
  ph = Expr.const(np.full(cap, np.inf))
  th = index_set(th, Expr.const(np.array([0], dtype=np.int64)), theta_max.reshape((1,)))
  return th, ph, const_int(1)


def _filter_acceptable(theta: Expr, phi: Expr, f_th: Expr, f_ph: Expr, f_len: Expr, cap: int) -> Expr:
  """True iff no active filter entry dominates ``(theta, phi)`` (Fatrop BSD ``IpFilter::is_acceptable``)."""
  idx = Expr.const(np.arange(cap, dtype=np.int32))
  active = idx < f_len
  dominated = active & (theta > f_th) & (phi > f_ph)
  return ~dominated.any()


def _filter_augment(
  theta: Expr,
  phi: Expr,
  f_th: Expr,
  f_ph: Expr,
  f_len: Expr,
  settings: NLPSettings,
) -> tuple[Expr, Expr, Expr]:
  """Append ``((1 - gamma_theta) * theta, phi - gamma_phi * theta)`` to the filter."""
  cap = settings.filter_capacity
  slot = where(f_len < const_int(cap), f_len, const_int(cap - 1))
  slot64 = slot.cast(Expr.const(np.array(0, dtype=np.int64)).type.dtype).reshape((1,))
  new_th = (Expr.const(1.0 - settings.gamma_theta) * theta).reshape((1,))
  new_ph = (phi - Expr.const(settings.gamma_phi) * theta).reshape((1,))
  f_th_new = index_set(f_th, slot64, new_th)
  f_ph_new = index_set(f_ph, slot64, new_ph)
  f_len_new = where(f_len < const_int(cap), f_len + const_int(1), const_int(cap))
  return f_th_new, f_ph_new, f_len_new


def _solve_pd_orig(
  kkt: AugmentedKKT,
  H_utri: Expr,
  A_all: Expr,
  factor_state: dict[str, Expr],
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
  z_xl: Expr,
  z_xu: Expr,
  z_sl: Expr,
  z_su: Expr,
  b: NLPBoundValues,
) -> tuple[Expr, Expr, Expr, Expr, Expr, Expr, Expr, Expr, Expr]:
  """Solve reduced augmented system and back-substitute ``(dx, ds, dlam_e, dlam_i, dz_xl, dz_xu, dz_sl, dz_su)``."""
  flag, dx, dlam_e, dlam_i = kkt.solve(H_utri, A_all, D_x_aug, D_e, D_i, factor_state, r_x_red, r_e, r_i_red)
  zero = Expr.const(0.0)
  dz_xl = where(b.x_l_mask, (-cl_x - z_xl * dx) / dl_x, zero)
  dz_xu = where(b.x_u_mask, (-cu_x + z_xu * dx) / du_x, zero)
  if z_sl.size > 0:
    ds = sigma_s_inv * (dlam_i - ss)
    dz_sl = where(b.g_l_mask, (-cl_s - z_sl * ds) / dl_s, zero)
    dz_su = where(b.g_u_mask, (-cu_s + z_su * ds) / du_s, zero)
  else:
    ds, dz_sl, dz_su = zeros(0), zeros(0), zeros(0)
  return flag, dx, ds, dlam_e, dlam_i, dz_xl, dz_xu, dz_sl, dz_su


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
  z_xl: Expr,
  z_xu: Expr,
  z_sl: Expr,
  z_su: Expr,
  b: NLPBoundValues,
  mu: Expr,
  delta_w_last: Expr,
  settings: NLPSettings,
) -> dict[str, Expr]:
  """Fatrop BSD ``IpSearchDirImpl::compute_search_dir`` with primal/dual inertia correction."""
  zero = Expr.const(0.0)
  n, m_e, m_i = dual_x.size, c_e.size, c_i.size

  cl_x = where(b.x_l_mask, z_xl * dl_x - mu, zero)
  cu_x = where(b.x_u_mask, z_xu * du_x - mu, zero)
  sigma_x_base = where(b.x_l_mask, z_xl / dl_x, zero) + where(b.x_u_mask, z_xu / du_x, zero)
  r_x_red = dual_x + where(b.x_l_mask, cl_x / dl_x, zero) - where(b.x_u_mask, cu_x / du_x, zero)

  if m_i > 0:
    cl_s = where(b.g_l_mask, z_sl * dl_s - mu, zero)
    cu_s = where(b.g_u_mask, z_su * du_s - mu, zero)
    sigma_s_base = where(b.g_l_mask, z_sl / dl_s, zero) + where(b.g_u_mask, z_su / du_s, zero)
    ss = dual_s + where(b.g_l_mask, cl_s / dl_s, zero) - where(b.g_u_mask, cu_s / du_s, zero)
  else:
    cl_s, cu_s, sigma_s_base, ss = zeros(0), zeros(0), zeros(0), zeros(0)

  # Probe factor_state template once to get carry layout.
  _, tmpl_fac = kkt.factor(H_utri, A_all, sigma_x_base + Expr.const(1e-4), zeros(m_e), zeros(m_i) + Expr.const(1.0) if m_i > 0 else zeros(0))
  fac_keys = tuple(tmpl_fac)
  fac_zeros = {f"fac__{k}": Expr.const(np.zeros(v.shape, dtype=v.type.dtype.numpy())) if v.type.pattern is None else v for k, v in tmpl_fac.items()}

  state0: dict[str, Expr] = {
    "delta_w": zero,
    "delta_c": zero,
    "first_w": const_bool(True),
    "solved": const_bool(False),
    "failed": const_bool(False),
    "it": const_int(0),
    "dx": zeros(n),
    "ds": zeros(m_i),
    "dlam_e": zeros(m_e),
    "dlam_i": zeros(m_i),
    "dz_xl": zeros(n),
    "dz_xu": zeros(n),
    "dz_sl": zeros(m_i),
    "dz_su": zeros(m_i),
    "D_x_aug": zeros(n),
    "D_e": zeros(m_e),
    "D_i": zeros(m_i),
    "sigma_s_inv": zeros(m_i),
    **fac_zeros,
  }
  fixed = {
    "H_utri": H_utri,
    "A_all": A_all,
    "sigma_x_base": sigma_x_base,
    "r_x_red": r_x_red,
    "c_e": c_e,
    "c_i": c_i,
    "cl_x": cl_x,
    "cu_x": cu_x,
    "dl_x": dl_x,
    "du_x": du_x,
    "z_xl": z_xl,
    "z_xu": z_xu,
    "x_l_mask": b.x_l_mask,
    "x_u_mask": b.x_u_mask,
    "mu": mu,
    "delta_w_last": delta_w_last,
  }
  if m_i > 0:
    fixed |= {
      "sigma_s_base": sigma_s_base,
      "ss": ss,
      "cl_s": cl_s,
      "cu_s": cu_s,
      "dl_s": dl_s,
      "du_s": du_s,
      "z_sl": z_sl,
      "z_su": z_su,
      "g_l_mask": b.g_l_mask,
      "g_u_mask": b.g_u_mask,
    }

  def keep_going(s: dict[str, Expr], p: dict[str, Expr]) -> Expr:
    return (~s["solved"]) & (~s["failed"]) & (s["it"] < const_int(settings.max_inertia_tries))

  def step(s: dict[str, Expr], p: dict[str, Expr]) -> dict[str, Expr]:
    dw = s["delta_w"]
    dc = s["delta_c"]
    D_x_aug = p["sigma_x_base"] + dw
    D_e = zeros(m_e) + dc if m_e > 0 else zeros(0)
    if m_i > 0:
      sig_s_inv = Expr.const(1.0) / std_max(Expr.const(1e-30), p["sigma_s_base"] + dw)
      D_i = sig_s_inv + dc
      r_i_red = p["c_i"] + sig_s_inv * p["ss"]
    else:
      sig_s_inv, D_i, r_i_red = zeros(0), zeros(0), zeros(0)

    fac_flag, fac_state = kkt.factor(p["H_utri"], p["A_all"], D_x_aug, D_e, D_i)
    fac_ok = equal(fac_flag, const_int(LinsolFlag.SUCCESS))

    sol_out_layout = Layout(
      ("sol_flag", "dx", "ds", "dlam_e", "dlam_i", "dz_xl", "dz_xu", "dz_sl", "dz_su"),
      (
        TensorType((), I32),
        TensorType((n,), F64),
        TensorType((m_i,), F64),
        TensorType((m_e,), F64),
        TensorType((m_i,), F64),
        TensorType((n,), F64),
        TensorType((n,), F64),
        TensorType((m_i,), F64),
        TensorType((m_i,), F64),
      ),
    )
    sol_operands = {
      "fac_flag": fac_flag,
      "H_utri": p["H_utri"],
      "A_all": p["A_all"],
      "D_x_aug": D_x_aug,
      "D_e": D_e,
      "D_i": D_i,
      "sig_s_inv": sig_s_inv,
      "r_x_red": p["r_x_red"],
      "c_e": p["c_e"],
      "r_i_red": r_i_red,
      "cl_x": p["cl_x"],
      "cu_x": p["cu_x"],
      "dl_x": p["dl_x"],
      "du_x": p["du_x"],
      "z_xl": p["z_xl"],
      "z_xu": p["z_xu"],
      "x_l_mask": p["x_l_mask"],
      "x_u_mask": p["x_u_mask"],
      **{f"fs__{k}": fac_state[k] for k in fac_keys},
    }
    if m_i > 0:
      sol_operands |= {
        "ss": p["ss"],
        "cl_s": p["cl_s"],
        "cu_s": p["cu_s"],
        "dl_s": p["dl_s"],
        "du_s": p["du_s"],
        "z_sl": p["z_sl"],
        "z_su": p["z_su"],
        "g_l_mask": p["g_l_mask"],
        "g_u_mask": p["g_u_mask"],
      }

    def skip_solve(v: dict[str, Expr]) -> dict[str, Expr]:
      return {
        "sol_flag": v["fac_flag"],
        "dx": zeros(n),
        "ds": zeros(m_i),
        "dlam_e": zeros(m_e),
        "dlam_i": zeros(m_i),
        "dz_xl": zeros(n),
        "dz_xu": zeros(n),
        "dz_sl": zeros(m_i),
        "dz_su": zeros(m_i),
      }

    def do_solve(v: dict[str, Expr]) -> dict[str, Expr]:
      b_inner = NLPBoundValues(
        x_lb=zeros(n),
        x_ub=zeros(n),
        g_lb=zeros(m_i),
        g_ub=zeros(m_i),
        x_l_mask=v["x_l_mask"],
        x_u_mask=v["x_u_mask"],
        g_l_mask=v["g_l_mask"] if m_i > 0 else Expr.const(np.zeros(0, dtype=bool)),
        g_u_mask=v["g_u_mask"] if m_i > 0 else Expr.const(np.zeros(0, dtype=bool)),
        eq_from_ineq_val=zeros(0),
        bounds_nan=const_bool(False),
        bounds_crossed=const_bool(False),
      )
      fs = {k: v[f"fs__{k}"] for k in fac_keys}
      sf, dx, ds, dle, dli, dzxl, dzxu, dzsl, dzsu = _solve_pd_orig(
        kkt,
        v["H_utri"],
        v["A_all"],
        fs,
        v["D_x_aug"],
        v["D_e"],
        v["D_i"],
        v["sig_s_inv"],
        v["ss"] if m_i > 0 else zeros(0),
        v["r_x_red"],
        v["c_e"],
        v["r_i_red"],
        v["cl_x"],
        v["cu_x"],
        v["cl_s"] if m_i > 0 else zeros(0),
        v["cu_s"] if m_i > 0 else zeros(0),
        v["dl_x"],
        v["du_x"],
        v["dl_s"] if m_i > 0 else zeros(0),
        v["du_s"] if m_i > 0 else zeros(0),
        v["z_xl"],
        v["z_xu"],
        v["z_sl"] if m_i > 0 else zeros(0),
        v["z_su"] if m_i > 0 else zeros(0),
        b_inner,
      )
      return {
        "sol_flag": sf,
        "dx": dx,
        "ds": ds,
        "dlam_e": dle,
        "dlam_i": dli,
        "dz_xl": dzxl,
        "dz_xu": dzxu,
        "dz_sl": dzsl,
        "dz_su": dzsu,
      }

    sol = branch(fac_ok, sol_operands, skip_solve, do_solve, sol_out_layout, "nlp_sd_solve")
    flag = sol["sol_flag"]
    ok_now = equal(flag, const_int(LinsolFlag.SUCCESS))
    is_indef = equal(flag, const_int(LinsolFlag.INDEFINITE))
    is_rank = equal(flag, const_int(LinsolFlag.NOFULL_RANK))
    is_nan = equal(flag, const_int(LinsolFlag.NAN))

    # Update delta_w on INDEFINITE (Fatrop BSD IpSearchDirImpl)
    dw_first = where(
      equal(p["delta_w_last"], Expr.const(0.0)),
      Expr.const(settings.delta_w0),
      std_max(p["delta_w_last"] * Expr.const(settings.kappa_wmin), Expr.const(settings.delta_wmin)),
    )
    dw_more = where(
      equal(p["delta_w_last"], Expr.const(0.0)),
      dw * Expr.const(settings.kappa_wplusem),
      dw * Expr.const(settings.kappa_wplus),
    )
    dw_next = where(is_indef, where(s["first_w"], dw_first, dw_more), dw)
    dw_exceeded = is_indef & (~(dw_next <= Expr.const(settings.delta_w_max)))

    # Update delta_c on NOFULL_RANK
    dc_cand = Expr.const(settings.delta_c_stripe) * (p["mu"] ** Expr.const(settings.kappa_c))
    dc_stuck = is_rank & (~(dc_cand > dc))
    dc_next = where(is_rank & (dc_cand > dc), dc_cand, dc)

    failed = is_nan | dw_exceeded | dc_stuck
    out = {
      "delta_w": dw_next,
      "delta_c": dc_next,
      "first_w": where(is_indef, const_bool(False), s["first_w"]),
      "solved": ok_now,
      "failed": failed,
      "it": s["it"] + const_int(1),
      "dx": where(ok_now, sol["dx"], s["dx"]),
      "ds": where(ok_now, sol["ds"], s["ds"]),
      "dlam_e": where(ok_now, sol["dlam_e"], s["dlam_e"]),
      "dlam_i": where(ok_now, sol["dlam_i"], s["dlam_i"]),
      "dz_xl": where(ok_now, sol["dz_xl"], s["dz_xl"]),
      "dz_xu": where(ok_now, sol["dz_xu"], s["dz_xu"]),
      "dz_sl": where(ok_now, sol["dz_sl"], s["dz_sl"]),
      "dz_su": where(ok_now, sol["dz_su"], s["dz_su"]),
      "D_x_aug": where(ok_now, D_x_aug, s["D_x_aug"]),
      "D_e": where(ok_now, D_e, s["D_e"]),
      "D_i": where(ok_now, D_i, s["D_i"]),
      "sigma_s_inv": where(ok_now, sig_s_inv, s["sigma_s_inv"]),
    }
    for k in fac_keys:
      out[f"fac__{k}"] = where(ok_now, fac_state[k], s[f"fac__{k}"])
    return out

  res = loop(keep_going, step, state0, fixed, max_iter=settings.max_inertia_tries, name="nlp_inertia")
  res["delta_w_last_new"] = where(res["solved"] & (res["delta_w"] > zero), res["delta_w"], delta_w_last)
  res["r_x_red"] = r_x_red
  res["ss"] = ss
  res["cl_x"] = cl_x
  res["cu_x"] = cu_x
  res["cl_s"] = cl_s
  res["cu_s"] = cu_s
  return res


def _hard_restoration(
  oracles: NLPOracles,
  kkt: AugmentedKKT,
  params: Any,
  b: NLPBoundValues,
  obj_scale: Expr,
  x_entry: Expr,
  s_entry: Expr,
  z_xl_entry: Expr,
  z_xu_entry: Expr,
  z_sl_entry: Expr,
  z_su_entry: Expr,
  mu_orig: Expr,
  theta_entry: Expr,
  f_th: Expr,
  f_ph: Expr,
  f_len: Expr,
  settings: NLPSettings,
  rt: RuntimeNLPSettings,
) -> dict[str, Expr]:
  """WB06 §3.3.1 & Fatrop BSD ``IpNlpResto`` + ``IpInitializerResto`` + ``PdSolverResto`` L1-elastic restoration."""
  n, m_e, m_i = oracles.n, oracles.m_e, oracles.m_i
  m_a = m_e + m_i
  zero = Expr.const(0.0)
  one = Expr.const(1.0)
  rho = Expr.const(settings.resto_rho)

  # Evaluate original constraints at entry
  _, ce0, gi0 = oracles.eval_fg(x_entry, params, b.eq_from_ineq_val)
  ci0 = gi0 - s_entry if m_i > 0 else zeros(0)
  c0 = concat([ce0, ci0]) if (m_e > 0 and m_i > 0) else (ce0 if m_e > 0 else ci0)
  c_inf0 = inf_norm(c0)

  mu_r0 = std_max(mu_orig, c_inf0)
  zeta = mu_r0.sqrt()
  dr_x = one / std_max(one, x_entry.abs())
  dr_s = one / std_max(one, s_entry.abs()) if m_i > 0 else zeros(0)

  # Numerically cancellation-free analytical central-path elastic slacks (p, n) > 0 with c + p - n = 0
  if m_a > 0:
    a = mu_r0 / (Expr.const(2.0) * rho)
    half_c = Expr.const(0.5) * c0
    rad = (a * a + half_c * half_c).sqrt()
    p0 = where(c0 >= zero, a + (a * a) / std_max(Expr.const(1e-30), rad + half_c), (a - half_c) + rad)
    n0 = where(c0 >= zero, (a + half_c) + rad, a + (a * a) / std_max(Expr.const(1e-30), rad - half_c))
    p0 = std_max(p0, Expr.const(1e-12))
    n0 = std_max(n0, Expr.const(1e-12))
    zp0 = mu_r0 / p0
    zn0 = mu_r0 / n0
  else:
    p0 = n0 = zp0 = zn0 = zeros(0)

  z_xl0 = where(b.x_l_mask, std_min(z_xl_entry, rho), zero)
  z_xu0 = where(b.x_u_mask, std_min(z_xu_entry, rho), zero)
  z_sl0 = where(b.g_l_mask, std_min(z_sl_entry, rho), zero) if m_i > 0 else zeros(0)
  z_su0 = where(b.g_u_mask, std_min(z_su_entry, rho), zero) if m_i > 0 else zeros(0)
  lam_e0 = zeros(m_e)
  lam_i0 = zeros(m_i)

  state0: dict[str, Expr] = {
    "x": x_entry,
    "s": s_entry,
    "p": p0,
    "n_var": n0,
    "lam_e": lam_e0,
    "lam_i": lam_i0,
    "z_xl": z_xl0,
    "z_xu": z_xu0,
    "z_sl": z_sl0,
    "z_su": z_su0,
    "zp": zp0,
    "zn": zn0,
    "mu_r": mu_r0,
    "delta_w_last": zero,
    "it": const_int(0),
    "done": const_bool(False),
    "succeeded": const_bool(False),
    "infeasible": const_bool(False),
  }

  # Pack params for the restoration loop
  param_leaves = tuple(oracles.problem.params.flatten_symbolic(params, "resto_params"))
  fixed: dict[str, Expr] = {
    **{f"par__{i}": leaf for i, leaf in enumerate(param_leaves)},
    "x_lb": b.x_lb,
    "x_ub": b.x_ub,
    "g_lb": b.g_lb,
    "g_ub": b.g_ub,
    "x_l_mask": b.x_l_mask,
    "x_u_mask": b.x_u_mask,
    "g_l_mask": b.g_l_mask,
    "g_u_mask": b.g_u_mask,
    "eq_from_ineq_val": b.eq_from_ineq_val,
    "obj_scale": obj_scale,
    "x_ref": x_entry,
    "s_ref": s_entry,
    "dr_x": dr_x,
    "dr_s": dr_s,
    "zeta": zeta,
    "mu_orig": mu_orig,
    "theta_entry": theta_entry,
    "f_th": f_th,
    "f_ph": f_ph,
    "f_len": f_len,
    "constr_viol_tol": rt.constr_viol_tol,
  }

  def keep_going(st: dict[str, Expr], fp: dict[str, Expr]) -> Expr:
    return (~st["done"]) & (st["it"] < const_int(settings.resto_max_iter))

  def resto_step(st: dict[str, Expr], fp: dict[str, Expr]) -> dict[str, Expr]:
    p_unflat = oracles.problem.params.unflatten(tuple(fp[f"par__{i}"] for i in range(len(param_leaves))))
    b_loc = NLPBoundValues(
      x_lb=fp["x_lb"],
      x_ub=fp["x_ub"],
      g_lb=fp["g_lb"],
      g_ub=fp["g_ub"],
      x_l_mask=fp["x_l_mask"],
      x_u_mask=fp["x_u_mask"],
      g_l_mask=fp["g_l_mask"],
      g_u_mask=fp["g_u_mask"],
      eq_from_ineq_val=fp["eq_from_ineq_val"],
      bounds_nan=const_bool(False),
      bounds_crossed=const_bool(False),
    )
    x, s, p_v, n_v = st["x"], st["s"], st["p"], st["n_var"]
    lam_e, lam_i = st["lam_e"], st["lam_i"]
    z_xl, z_xu, z_sl, z_su = st["z_xl"], st["z_xu"], st["z_sl"], st["z_su"]
    zp, zn, mu_r = st["zp"], st["zn"], st["mu_r"]

    f_orig, ce, gi = oracles.eval_fg(x, p_unflat, b_loc.eq_from_ineq_val)
    ci = gi - s if m_i > 0 else zeros(0)
    theta_orig = _l1_norm(ce) + _l1_norm(ci)
    dl_x, du_x = _bound_distances(x, b_loc.x_lb, b_loc.x_ub, b_loc.x_l_mask, b_loc.x_u_mask)
    dl_s, du_s = _bound_distances(s, b_loc.g_lb, b_loc.g_ub, b_loc.g_l_mask, b_loc.g_u_mask)
    bar_x_orig, _, _ = _barrier_val_and_grad(dl_x, du_x, b_loc.x_l_mask, b_loc.x_u_mask, fp["mu_orig"], settings.kappa_d)
    bar_s_orig, _, _ = _barrier_val_and_grad(dl_s, du_s, b_loc.g_l_mask, b_loc.g_u_mask, fp["mu_orig"], settings.kappa_d)
    phi_orig = fp["obj_scale"] * f_orig + bar_x_orig + bar_s_orig

    # Exit restoration with success if theta reduced and acceptable to original filter (WB06 §3.3.1)
    can_exit = (
      (st["it"] >= const_int(1))
      & (theta_orig <= Expr.const(settings.required_infeasibility_reduction) * fp["theta_entry"])
      & _filter_acceptable(theta_orig, phi_orig, fp["f_th"], fp["f_ph"], fp["f_len"], settings.filter_capacity)
    )

    # Restoration residuals
    A_e, A_i, A_all = oracles.eval_jac(x, p_unflat)
    c_orig_all = concat([ce, ci]) if (m_e > 0 and m_i > 0) else (ce if m_e > 0 else ci)
    c_resto = c_orig_all + p_v - n_v if m_a > 0 else zeros(0)
    c_e_r = c_resto[:m_e] if m_e > 0 else zeros(0)
    c_i_r = c_resto[m_e:] if m_i > 0 else zeros(0)

    damp_x = fp["zeta"] * fp["dr_x"] * fp["dr_x"]
    damp_s = fp["zeta"] * fp["dr_s"] * fp["dr_s"] if m_i > 0 else zeros(0)
    grad_x_r = damp_x * (x - fp["x_ref"])
    grad_s_r = damp_s * (s - fp["s_ref"]) if m_i > 0 else zeros(0)

    dual_x_r = grad_x_r + _mat_t_vec(A_e, lam_e, n) + _mat_t_vec(A_i, lam_i, n) - z_xl + z_xu
    dual_s_r = grad_s_r - lam_i - z_sl + z_su if m_i > 0 else zeros(0)
    lam_all = concat([lam_e, lam_i]) if (m_e > 0 and m_i > 0) else (lam_e if m_e > 0 else lam_i)
    f_p = rho + lam_all - zp if m_a > 0 else zeros(0)
    f_n = rho - lam_all - zn if m_a > 0 else zeros(0)

    # Restoration KKT error (for local infeasibility detection and mu_r reduction)
    comp_r_0 = std_max(
      std_max(inf_norm(where(b_loc.x_l_mask, z_xl * dl_x, zero)), inf_norm(where(b_loc.x_u_mask, z_xu * du_x, zero))),
      std_max(
        std_max(inf_norm(where(b_loc.g_l_mask, z_sl * dl_s, zero)), inf_norm(where(b_loc.g_u_mask, z_su * du_s, zero))) if m_i > 0 else zero,
        std_max(inf_norm(zp * p_v), inf_norm(zn * n_v)) if m_a > 0 else zero,
      ),
    )
    e_resto_0 = std_max(
      std_max(inf_norm(c_resto), std_max(inf_norm(dual_x_r), inf_norm(dual_s_r))),
      std_max(std_max(inf_norm(f_p), inf_norm(f_n)), comp_r_0),
    )
    is_infeas = (~can_exit) & (e_resto_0 <= Expr.const(settings.resto_tol)) & (inf_norm(c_orig_all) > fp["constr_viol_tol"])

    # Barrier reduction for restoration mu_r
    comp_r_mu = std_max(
      std_max(inf_norm(where(b_loc.x_l_mask, z_xl * dl_x - mu_r, zero)), inf_norm(where(b_loc.x_u_mask, z_xu * du_x - mu_r, zero))),
      std_max(
        std_max(inf_norm(where(b_loc.g_l_mask, z_sl * dl_s - mu_r, zero)), inf_norm(where(b_loc.g_u_mask, z_su * du_s - mu_r, zero)))
        if m_i > 0
        else zero,
        std_max(inf_norm(zp * p_v - mu_r), inf_norm(zn * n_v - mu_r)) if m_a > 0 else zero,
      ),
    )
    e_resto_mu = std_max(
      std_max(inf_norm(c_resto), std_max(inf_norm(dual_x_r), inf_norm(dual_s_r))),
      std_max(std_max(inf_norm(f_p), inf_norm(f_n)), comp_r_mu),
    )
    mu_r_next = where(
      e_resto_mu <= Expr.const(settings.kappa_eps) * mu_r,
      std_max(Expr.const(1e-9), std_min(Expr.const(settings.kappa_mu) * mu_r, mu_r ** Expr.const(settings.theta_mu))),
      mu_r,
    )
    tau = std_max(Expr.const(settings.tau_min), one - mu_r_next)

    # Hessian with obj_scale = 0 (Fatrop BSD IpNlpResto::eval_lag_hess)
    H_utri = oracles.eval_hess(x, p_unflat, zero, lam_e, lam_i)

    # PdSolverResto Schur reduction of (p, n, zp, zn) into D_e, D_i!
    cl_x = where(b_loc.x_l_mask, z_xl * dl_x - mu_r_next, zero)
    cu_x = where(b_loc.x_u_mask, z_xu * du_x - mu_r_next, zero)
    sigma_x_base = damp_x + where(b_loc.x_l_mask, z_xl / dl_x, zero) + where(b_loc.x_u_mask, z_xu / du_x, zero)
    r_x_red = dual_x_r + where(b_loc.x_l_mask, cl_x / dl_x, zero) - where(b_loc.x_u_mask, cu_x / du_x, zero)

    if m_i > 0:
      cl_s = where(b_loc.g_l_mask, z_sl * dl_s - mu_r_next, zero)
      cu_s = where(b_loc.g_u_mask, z_su * du_s - mu_r_next, zero)
      sigma_s_base = damp_s + where(b_loc.g_l_mask, z_sl / dl_s, zero) + where(b_loc.g_u_mask, z_su / du_s, zero)
      ss = dual_s_r + where(b_loc.g_l_mask, cl_s / dl_s, zero) - where(b_loc.g_u_mask, cu_s / du_s, zero)
    else:
      cl_s = cu_s = sigma_s_base = ss = zeros(0)

    if m_a > 0:
      rhs_cp = zp * p_v - mu_r_next
      rhs_cn = zn * n_v - mu_r_next
      f_pp = f_p + rhs_cp / p_v
      f_nn = f_n + rhs_cn / n_v
    else:
      rhs_cp = rhs_cn = f_pp = f_nn = zeros(0)

    # Simple inertia loop for restoration step
    dw_init = where(equal(st["delta_w_last"], zero), Expr.const(settings.delta_w0), st["delta_w_last"])

    def try_resto_step(dw_val: Expr) -> tuple[Expr, Expr, Expr, Expr, Expr, Expr, Expr, Expr, Expr, Expr, Expr, Expr, Expr]:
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
      sf, dx, dlam_e, dlam_i = kkt.solve(H_utri, A_all, D_x_aug, D_e_aug, D_i_aug, fstate, r_x_red, r_e_aug, r_i_aug)
      ok_s = equal(ff, const_int(LinsolFlag.SUCCESS)) & equal(sf, const_int(LinsolFlag.SUCCESS))
      dz_xl = where(b_loc.x_l_mask, (-cl_x - z_xl * dx) / dl_x, zero)
      dz_xu = where(b_loc.x_u_mask, (-cu_x + z_xu * dx) / du_x, zero)
      if m_i > 0:
        ds = sig_s_inv * (dlam_i - ss)
        dz_sl = where(b_loc.g_l_mask, (-cl_s - z_sl * ds) / dl_s, zero)
        dz_su = where(b_loc.g_u_mask, (-cu_s + z_su * ds) / du_s, zero)
      else:
        ds = dz_sl = dz_su = zeros(0)
      if m_a > 0:
        dlam_all = concat([dlam_e, dlam_i]) if (m_e > 0 and m_i > 0) else (dlam_e if m_e > 0 else dlam_i)
        dp = Xpm1 * (-f_pp - dlam_all)
        dn = Xnm1 * (-f_nn + dlam_all)
        dzp = (-rhs_cp - zp * dp) / p_v
        dzn = (-rhs_cn - zn * dn) / n_v
      else:
        dp = dn = dzp = dzn = zeros(0)
      return ok_s, dx, ds, dp, dn, dlam_e, dlam_i, dz_xl, dz_xu, dz_sl, dz_su, dzp, dzn

    # Try dw=0 first, then escalate dw up to 8 times
    r_state0 = {
      "dw": zero,
      "ok": const_bool(False),
      "k": const_int(0),
      "dx": zeros(n),
      "ds": zeros(m_i),
      "dp": zeros(m_a),
      "dn": zeros(m_a),
      "dlam_e": zeros(m_e),
      "dlam_i": zeros(m_i),
      "dz_xl": zeros(n),
      "dz_xu": zeros(n),
      "dz_sl": zeros(m_i),
      "dz_su": zeros(m_i),
      "dzp": zeros(m_a),
      "dzn": zeros(m_a),
    }
    r_fixed = {
      "H_utri": H_utri,
      "A_all": A_all,
      "sigma_x_base": sigma_x_base,
      "r_x_red": r_x_red,
      "c_e_r": c_e_r,
      "c_i_r": c_i_r,
      "cl_x": cl_x,
      "cu_x": cu_x,
      "dl_x": dl_x,
      "du_x": du_x,
      "z_xl": z_xl,
      "z_xu": z_xu,
      "x_l_mask": b_loc.x_l_mask,
      "x_u_mask": b_loc.x_u_mask,
      "dw_init": dw_init,
    }
    if m_i > 0:
      r_fixed |= {
        "sigma_s_base": sigma_s_base,
        "ss": ss,
        "cl_s": cl_s,
        "cu_s": cu_s,
        "dl_s": dl_s,
        "du_s": du_s,
        "z_sl": z_sl,
        "z_su": z_su,
        "g_l_mask": b_loc.g_l_mask,
        "g_u_mask": b_loc.g_u_mask,
      }
    if m_a > 0:
      r_fixed |= {"p_v": p_v, "n_v": n_v, "zp": zp, "zn": zn, "f_pp": f_pp, "f_nn": f_nn, "rhs_cp": rhs_cp, "rhs_cn": rhs_cn}

    # Note: execute a compact inertia loop inside resto_step (up to 10 tries)
    # Using captured closures on loop-local variables cleanly via r_fixed:
    def r_keep(rs: dict[str, Expr], rf: dict[str, Expr]) -> Expr:
      return (~rs["ok"]) & (rs["k"] < const_int(10))

    def r_try(rs: dict[str, Expr], rf: dict[str, Expr]) -> dict[str, Expr]:
      dw_val = rs["dw"]
      D_x_aug = rf["sigma_x_base"] + dw_val
      if m_a > 0:
        Xpm1 = rf["p_v"] / std_max(Expr.const(1e-30), rf["p_v"] * dw_val + rf["zp"])
        Xnm1 = rf["n_v"] / std_max(Expr.const(1e-30), rf["n_v"] * dw_val + rf["zn"])
        D_pn = Xpm1 + Xnm1
        r_pn = -Xpm1 * rf["f_pp"] + Xnm1 * rf["f_nn"]
      else:
        Xpm1 = Xnm1 = D_pn = r_pn = zeros(0)
      D_e_aug = D_pn[:m_e] if m_e > 0 else zeros(0)
      r_e_aug = rf["c_e_r"] + r_pn[:m_e] if m_e > 0 else zeros(0)
      if m_i > 0:
        sig_s_inv = one / std_max(Expr.const(1e-30), rf["sigma_s_base"] + dw_val)
        D_i_aug = sig_s_inv + D_pn[m_e:]
        r_i_aug = rf["c_i_r"] + sig_s_inv * rf["ss"] + r_pn[m_e:]
      else:
        sig_s_inv = D_i_aug = r_i_aug = zeros(0)
      ff, fstate = kkt.factor(rf["H_utri"], rf["A_all"], D_x_aug, D_e_aug, D_i_aug)
      sf, dx, dle, dli = kkt.solve(rf["H_utri"], rf["A_all"], D_x_aug, D_e_aug, D_i_aug, fstate, rf["r_x_red"], r_e_aug, r_i_aug)
      ok_s = equal(ff, const_int(LinsolFlag.SUCCESS)) & equal(sf, const_int(LinsolFlag.SUCCESS))
      dz_xl = where(rf["x_l_mask"], (-rf["cl_x"] - rf["z_xl"] * dx) / rf["dl_x"], zero)
      dz_xu = where(rf["x_u_mask"], (-rf["cu_x"] + rf["z_xu"] * dx) / rf["du_x"], zero)
      if m_i > 0:
        ds = sig_s_inv * (dli - rf["ss"])
        dz_sl = where(rf["g_l_mask"], (-rf["cl_s"] - rf["z_sl"] * ds) / rf["dl_s"], zero)
        dz_su = where(rf["g_u_mask"], (-rf["cu_s"] + rf["z_su"] * ds) / rf["du_s"], zero)
      else:
        ds = dz_sl = dz_su = zeros(0)
      if m_a > 0:
        dlam_all = concat([dle, dli]) if (m_e > 0 and m_i > 0) else (dle if m_e > 0 else dli)
        dp = Xpm1 * (-rf["f_pp"] - dlam_all)
        dn = Xnm1 * (-rf["f_nn"] + dlam_all)
        dzp = (-rf["rhs_cp"] - rf["zp"] * dp) / rf["p_v"]
        dzn = (-rf["rhs_cn"] - rf["zn"] * dn) / rf["n_v"]
      else:
        dp = dn = dzp = dzn = zeros(0)
      dw_next = where(equal(rs["k"], const_int(0)), rf["dw_init"], dw_val * Expr.const(10.0))
      return {
        "dw": where(ok_s, dw_val, dw_next),
        "ok": ok_s,
        "k": rs["k"] + const_int(1),
        "dx": where(ok_s, dx, rs["dx"]),
        "ds": where(ok_s, ds, rs["ds"]),
        "dp": where(ok_s, dp, rs["dp"]),
        "dn": where(ok_s, dn, rs["dn"]),
        "dlam_e": where(ok_s, dle, rs["dlam_e"]),
        "dlam_i": where(ok_s, dli, rs["dlam_i"]),
        "dz_xl": where(ok_s, dz_xl, rs["dz_xl"]),
        "dz_xu": where(ok_s, dz_xu, rs["dz_xu"]),
        "dz_sl": where(ok_s, dz_sl, rs["dz_sl"]),
        "dz_su": where(ok_s, dz_su, rs["dz_su"]),
        "dzp": where(ok_s, dzp, rs["dzp"]),
        "dzn": where(ok_s, dzn, rs["dzn"]),
      }

    del try_resto_step
    rs = loop(r_keep, r_try, r_state0, r_fixed, max_iter=10, name="nlp_resto_inertia")

    # Fraction-to-boundary step sizes in restoration
    a_pr_x = _max_primal_step(rs["dx"], dl_x, du_x, b_loc.x_l_mask, b_loc.x_u_mask, tau)
    a_pr_s = _max_primal_step(rs["ds"], dl_s, du_s, b_loc.g_l_mask, b_loc.g_u_mask, tau)
    if m_a > 0:
      pos_mask = Expr.const(np.ones(m_a, dtype=bool))
      no_mask = Expr.const(np.zeros(m_a, dtype=bool))
      a_pr_p = _max_primal_step(rs["dp"], p_v, zeros(m_a) + one, pos_mask, no_mask, tau)
      a_pr_n = _max_primal_step(rs["dn"], n_v, zeros(m_a) + one, pos_mask, no_mask, tau)
      a_du_p = _max_dual_step(rs["dzp"], zeros(m_a), zp, zeros(m_a), pos_mask, no_mask, tau)
      a_du_n = _max_dual_step(rs["dzn"], zeros(m_a), zn, zeros(m_a), pos_mask, no_mask, tau)
    else:
      a_pr_p = a_pr_n = a_du_p = a_du_n = one
    a_pr = std_min(std_min(a_pr_x, a_pr_s), std_min(a_pr_p, a_pr_n))
    a_du = std_min(
      std_min(
        _max_dual_step(rs["dz_xl"], rs["dz_xu"], z_xl, z_xu, b_loc.x_l_mask, b_loc.x_u_mask, tau),
        _max_dual_step(rs["dz_sl"], rs["dz_su"], z_sl, z_su, b_loc.g_l_mask, b_loc.g_u_mask, tau),
      ),
      std_min(a_du_p, a_du_n),
    )

    # Backtracking line search on restoration merit (theta_r + phi_r)
    th_r0 = _l1_norm(c_resto)
    bar_x_r, _, _ = _barrier_val_and_grad(dl_x, du_x, b_loc.x_l_mask, b_loc.x_u_mask, mu_r_next, settings.kappa_d)
    bar_s_r, _, _ = _barrier_val_and_grad(dl_s, du_s, b_loc.g_l_mask, b_loc.g_u_mask, mu_r_next, settings.kappa_d)
    bar_pn_r = (-mu_r_next * (std_max(Expr.const(1e-30), p_v).log().sum() + std_max(Expr.const(1e-30), n_v).log().sum())) if m_a > 0 else zero
    obj_r0 = Expr.const(0.5) * fp["zeta"] * (
      _dot(fp["dr_x"] * (x - fp["x_ref"]), fp["dr_x"] * (x - fp["x_ref"])) + _dot(fp["dr_s"] * (s - fp["s_ref"]), fp["dr_s"] * (s - fp["s_ref"]))
    ) + (rho * (p_v.sum() + n_v.sum()) if m_a > 0 else zero)
    phi_r0 = obj_r0 + bar_x_r + bar_s_r + bar_pn_r

    ls_s0 = {"alpha": a_pr, "acc": const_bool(False), "bt": const_int(0)}
    ls_p = {
      **{f"par__{i}": fp[f"par__{i}"] for i in range(len(param_leaves))},
      "x": x,
      "s": s,
      "p_v": p_v,
      "n_v": n_v,
      "dx": rs["dx"],
      "ds": rs["ds"],
      "dp": rs["dp"],
      "dn": rs["dn"],
      "x_lb": b_loc.x_lb,
      "x_ub": b_loc.x_ub,
      "g_lb": b_loc.g_lb,
      "g_ub": b_loc.g_ub,
      "x_l_mask": b_loc.x_l_mask,
      "x_u_mask": b_loc.x_u_mask,
      "g_l_mask": b_loc.g_l_mask,
      "g_u_mask": b_loc.g_u_mask,
      "eq_from_ineq_val": b_loc.eq_from_ineq_val,
      "x_ref": fp["x_ref"],
      "s_ref": fp["s_ref"],
      "dr_x": fp["dr_x"],
      "dr_s": fp["dr_s"],
      "zeta": fp["zeta"],
      "mu_r": mu_r_next,
      "th_r0": th_r0,
      "phi_r0": phi_r0,
    }

    def rls_keep(ls: dict[str, Expr], lp: dict[str, Expr]) -> Expr:
      return (~ls["acc"]) & (ls["bt"] < const_int(16))

    def rls_step(ls: dict[str, Expr], lp: dict[str, Expr]) -> dict[str, Expr]:
      al = ls["alpha"]
      xt = lp["x"] + al * lp["dx"]
      st_ = lp["s"] + al * lp["ds"]
      pt = lp["p_v"] + al * lp["dp"]
      nt = lp["n_v"] + al * lp["dn"]
      p_u = oracles.problem.params.unflatten(tuple(lp[f"par__{i}"] for i in range(len(param_leaves))))
      _, cet, git = oracles.eval_fg(xt, p_u, lp["eq_from_ineq_val"])
      cit = git - st_ if m_i > 0 else zeros(0)
      ct_all = concat([cet, cit]) if (m_e > 0 and m_i > 0) else (cet if m_e > 0 else cit)
      cr_t = ct_all + pt - nt if m_a > 0 else zeros(0)
      th_t = _l1_norm(cr_t)
      dlx_t, dux_t = _bound_distances(xt, lp["x_lb"], lp["x_ub"], lp["x_l_mask"], lp["x_u_mask"])
      dls_t, dus_t = _bound_distances(st_, lp["g_lb"], lp["g_ub"], lp["g_l_mask"], lp["g_u_mask"])
      bx_t, _, okx = _barrier_val_and_grad(dlx_t, dux_t, lp["x_l_mask"], lp["x_u_mask"], lp["mu_r"], settings.kappa_d)
      bs_t, _, oks = _barrier_val_and_grad(dls_t, dus_t, lp["g_l_mask"], lp["g_u_mask"], lp["mu_r"], settings.kappa_d)
      okpn = all_true((pt > zero) & (nt > zero)) if m_a > 0 else const_bool(True)
      bpn_t = (-lp["mu_r"] * (std_max(Expr.const(1e-30), pt).log().sum() + std_max(Expr.const(1e-30), nt).log().sum())) if m_a > 0 else zero
      obj_t = Expr.const(0.5) * lp["zeta"] * (
        _dot(lp["dr_x"] * (xt - lp["x_ref"]), lp["dr_x"] * (xt - lp["x_ref"]))
        + _dot(lp["dr_s"] * (st_ - lp["s_ref"]), lp["dr_s"] * (st_ - lp["s_ref"]))
      ) + (rho * (pt.sum() + nt.sum()) if m_a > 0 else zero)
      phi_t = obj_t + bx_t + bs_t + bpn_t
      fin_t = okx & oks & okpn & isfinite(th_t) & isfinite(phi_t)
      improved = fin_t & (
        (th_t <= Expr.const(1.0 - settings.gamma_theta) * lp["th_r0"])
        | (phi_t <= lp["phi_r0"] - Expr.const(settings.gamma_phi) * lp["th_r0"] + Expr.const(10.0 * _EPS) * lp["phi_r0"].abs())
      )
      return {"alpha": where(improved, al, Expr.const(0.5) * al), "acc": improved, "bt": ls["bt"] + const_int(1)}

    rls = loop(rls_keep, rls_step, ls_s0, ls_p, max_iter=16, name="nlp_resto_ls")
    take = (~can_exit) & (~is_infeas) & rs["ok"] & rls["acc"]
    alpha_use = where(take, rls["alpha"], zero)
    a_du_use = where(take, a_du, zero)

    x_new = x + alpha_use * rs["dx"]
    s_new = s + alpha_use * rs["ds"]
    p_new = p_v + alpha_use * rs["dp"]
    n_new = n_v + alpha_use * rs["dn"]
    lam_e_new = lam_e + alpha_use * rs["dlam_e"]
    lam_i_new = lam_i + alpha_use * rs["dlam_i"]
    dlx_n, dux_n = _bound_distances(x_new, b_loc.x_lb, b_loc.x_ub, b_loc.x_l_mask, b_loc.x_u_mask)
    dls_n, dus_n = _bound_distances(s_new, b_loc.g_lb, b_loc.g_ub, b_loc.g_l_mask, b_loc.g_u_mask)
    z_xl_n, z_xu_n = _clamp_bound_duals(
      z_xl + a_du_use * rs["dz_xl"], z_xu + a_du_use * rs["dz_xu"], dlx_n, dux_n, b_loc.x_l_mask, b_loc.x_u_mask, mu_r_next, settings.kappa_sigma
    )
    z_sl_n, z_su_n = _clamp_bound_duals(
      z_sl + a_du_use * rs["dz_sl"], z_su + a_du_use * rs["dz_su"], dls_n, dus_n, b_loc.g_l_mask, b_loc.g_u_mask, mu_r_next, settings.kappa_sigma
    )
    if m_a > 0:
      pos_mask = Expr.const(np.ones(m_a, dtype=bool))
      no_mask = Expr.const(np.zeros(m_a, dtype=bool))
      zp_n, _ = _clamp_bound_duals(zp + a_du_use * rs["dzp"], zeros(m_a), p_new, zeros(m_a) + one, pos_mask, no_mask, mu_r_next, settings.kappa_sigma)
      zn_n, _ = _clamp_bound_duals(zn + a_du_use * rs["dzn"], zeros(m_a), n_new, zeros(m_a) + one, pos_mask, no_mask, mu_r_next, settings.kappa_sigma)
    else:
      zp_n, zn_n = zeros(0), zeros(0)

    failed_step = (~can_exit) & (~is_infeas) & (~take)
    return {
      "x": x_new,
      "s": s_new,
      "p": p_new,
      "n_var": n_new,
      "lam_e": lam_e_new,
      "lam_i": lam_i_new,
      "z_xl": where(take, z_xl_n, z_xl),
      "z_xu": where(take, z_xu_n, z_xu),
      "z_sl": where(take, z_sl_n, z_sl),
      "z_su": where(take, z_su_n, z_su),
      "zp": where(take, zp_n, zp),
      "zn": where(take, zn_n, zn),
      "mu_r": where(take, mu_r_next, mu_r),
      "delta_w_last": where(take & (rs["dw"] > zero), rs["dw"], st["delta_w_last"]),
      "it": st["it"] + const_int(1),
      "done": can_exit | is_infeas | failed_step,
      "succeeded": can_exit,
      "infeasible": is_infeas,
    }

  out = loop(keep_going, resto_step, state0, fixed, max_iter=settings.resto_max_iter, name="nlp_hard_resto")
  # On return from restoration, reset large bound multipliers (> lam_max -> 1.0) per Ipopt/WB06 §3.3.1
  lm = Expr.const(settings.lam_max)
  z_xl_ret = where(b.x_l_mask, where(out["z_xl"] > lm, one, std_max(Expr.const(1e-8), out["z_xl"])), zero)
  z_xu_ret = where(b.x_u_mask, where(out["z_xu"] > lm, one, std_max(Expr.const(1e-8), out["z_xu"])), zero)
  z_sl_ret = where(b.g_l_mask, where(out["z_sl"] > lm, one, std_max(Expr.const(1e-8), out["z_sl"])), zero) if m_i > 0 else zeros(0)
  z_su_ret = where(b.g_u_mask, where(out["z_su"] > lm, one, std_max(Expr.const(1e-8), out["z_su"])), zero) if m_i > 0 else zeros(0)
  return {
    "x": out["x"],
    "s": out["s"],
    "z_xl": z_xl_ret,
    "z_xu": z_xu_ret,
    "z_sl": z_sl_ret,
    "z_su": z_su_ret,
    "succeeded": out["succeeded"],
    "infeasible": out["infeasible"],
  }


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
  D_x = Expr.const(np.ones(n))
  D_e = zeros(m_e)
  D_i = Expr.const(np.ones(m_i)) if m_i > 0 else zeros(0)
  r_x = grad_x - z_xl + z_xu
  r_s = -z_sl + z_su if m_i > 0 else zeros(0)
  ff, fstate = kkt.factor(H_zero, A_all, D_x, D_e, D_i)
  sf, _, lam_e, lam_i = kkt.solve(H_zero, A_all, D_x, D_e, D_i, fstate, r_x, zeros(m_e), r_s)
  ok = (
    equal(ff, const_int(LinsolFlag.SUCCESS))
    & equal(sf, const_int(LinsolFlag.SUCCESS))
    & all_finite(lam_e, lam_i)
    & (std_max(inf_norm(lam_e), inf_norm(lam_i)) < Expr.const(settings.lam_max))
  )
  return where(ok, lam_e, zeros(m_e)), where(ok, lam_i, zeros(m_i))


def solve_nlp_ipm(
  oracles: NLPOracles,
  kkt: AugmentedKKT,
  x0: Expr,
  params: Any,
  settings: NLPSettings,
  rt: RuntimeNLPSettings,
) -> dict[str, Expr]:
  """Run the full filter interior-point method on ``oracles`` with ``kkt``, returning primal/dual solution and stats."""
  n, m_e, m_i = oracles.n, oracles.m_e, oracles.m_i
  zero = Expr.const(0.0)
  one = Expr.const(1.0)
  b = oracles.eval_bounds(params)
  bad_bounds = b.bounds_nan | b.bounds_crossed

  # Project x0 into interior of box bounds and initialize slacks s from g(x0) (Fatrop BSD IpInitializer)
  x_init = _project_to_bounds(x0, b.x_lb, b.x_ub, b.x_l_mask, b.x_u_mask, settings)
  f0, ce0, gi0 = oracles.eval_fg(x_init, params, b.eq_from_ineq_val)
  s_init = _project_to_bounds(gi0, b.g_lb, b.g_ub, b.g_l_mask, b.g_u_mask, settings) if m_i > 0 else zeros(0)

  # Automatic objective scaling (WB06 §3.8 + tiny-cost normalization so scaled_cost 1e-6 and 1e6 both solve cleanly)
  g0_norm = inf_norm(oracles.eval_grad(x_init, params))
  h0_norm = oracles.eval_hess_cost_norm(x_init, params)
  obj_mag = std_max(g0_norm, h0_norm)
  max_g = Expr.const(settings.nlp_scaling_max_gradient)
  tiny_t = Expr.const(settings.tiny_cost_threshold)
  obj_scale = where(
    g0_norm > max_g,
    max_g / std_max(one, g0_norm),
    where((obj_mag > zero) & (obj_mag < tiny_t), one / std_max(Expr.const(1e-30), obj_mag), one),
  )

  # Initial bound multipliers z = 1 where bounded, 0 otherwise; equality multipliers via least squares
  z_xl0 = where(b.x_l_mask, one, zero)
  z_xu0 = where(b.x_u_mask, one, zero)
  z_sl0 = where(b.g_l_mask, one, zero) if m_i > 0 else zeros(0)
  z_su0 = where(b.g_u_mask, one, zero) if m_i > 0 else zeros(0)
  lam_e0, lam_i0 = _init_eq_multipliers(oracles, kkt, x_init, params, obj_scale, z_xl0, z_xu0, z_sl0, z_su0, settings)

  ci0 = gi0 - s_init if m_i > 0 else zeros(0)
  theta0 = _l1_norm(ce0) + _l1_norm(ci0)
  theta_min = Expr.const(1e-4) * std_max(one, theta0)
  theta_max = Expr.const(1e4) * std_max(one, theta0)
  f_th0, f_ph0, f_len0 = _filter_reset(theta_max, settings.filter_capacity)

  # Main iteration loop carry state
  state0: dict[str, Expr] = {
    "x": x_init,
    "s": s_init,
    "lam_e": lam_e0,
    "lam_i": lam_i0,
    "z_xl": z_xl0,
    "z_xu": z_xu0,
    "z_sl": z_sl0,
    "z_su": z_su0,
    "mu": rt.mu_init,
    "delta_w_last": zero,
    "f_th": f_th0,
    "f_ph": f_ph0,
    "f_len": f_len0,
    "theta_max": theta_max,
    "filter_rej_streak": const_int(0),
    "filter_resets": const_int(0),
    "accept_count": const_int(0),
    "tiny_count": const_int(0),
    "it": const_int(0),
    "status": where(bad_bounds, const_int(ScalySolveStatus.PRIMAL_INFEASIBLE), const_int(-1)),
    "obj": f0,
    "primal_viol": std_max(inf_norm(ce0), inf_norm(ci0)),
    "step_inf": zero,
    "alpha": zero,
    "backtracks": const_int(0),
  }

  param_leaves = tuple(oracles.problem.params.flatten_symbolic(params, "nlp_params"))
  fixed: dict[str, Expr] = {
    **{f"par__{i}": leaf for i, leaf in enumerate(param_leaves)},
    "x_lb": b.x_lb,
    "x_ub": b.x_ub,
    "g_lb": b.g_lb,
    "g_ub": b.g_ub,
    "x_l_mask": b.x_l_mask,
    "x_u_mask": b.x_u_mask,
    "g_l_mask": b.g_l_mask,
    "g_u_mask": b.g_u_mask,
    "eq_from_ineq_val": b.eq_from_ineq_val,
    "obj_scale": obj_scale,
    "theta_min": theta_min,
    "tol": rt.tol,
    "constr_viol_tol": rt.constr_viol_tol,
    "dual_inf_tol": rt.dual_inf_tol,
    "compl_inf_tol": rt.compl_inf_tol,
    "tol_acceptable": rt.tol_acceptable,
    "max_iter": rt.max_iter,
    "mu_init": rt.mu_init,
  }

  def keep_going(st: dict[str, Expr], fp: dict[str, Expr]) -> Expr:
    return equal(st["status"], const_int(-1))

  def main_step(st: dict[str, Expr], fp: dict[str, Expr]) -> dict[str, Expr]:
    p_unflat = oracles.problem.params.unflatten(tuple(fp[f"par__{i}"] for i in range(len(param_leaves))))
    b_loc = NLPBoundValues(
      x_lb=fp["x_lb"],
      x_ub=fp["x_ub"],
      g_lb=fp["g_lb"],
      g_ub=fp["g_ub"],
      x_l_mask=fp["x_l_mask"],
      x_u_mask=fp["x_u_mask"],
      g_l_mask=fp["g_l_mask"],
      g_u_mask=fp["g_u_mask"],
      eq_from_ineq_val=fp["eq_from_ineq_val"],
      bounds_nan=const_bool(False),
      bounds_crossed=const_bool(False),
    )
    rt_loc = RuntimeNLPSettings(
      tol=fp["tol"],
      constr_viol_tol=fp["constr_viol_tol"],
      dual_inf_tol=fp["dual_inf_tol"],
      compl_inf_tol=fp["compl_inf_tol"],
      tol_acceptable=fp["tol_acceptable"],
      max_iter=fp["max_iter"],
      mu_init=fp["mu_init"],
    )

    x, s = st["x"], st["s"]
    lam_e, lam_i = st["lam_e"], st["lam_i"]
    z_xl, z_xu, z_sl, z_su = st["z_xl"], st["z_xu"], st["z_sl"], st["z_su"]
    mu = st["mu"]

    # 1. Evaluate problem quantities and derivatives at current iterate
    f_val, ce, gi = oracles.eval_fg(x, p_unflat, b_loc.eq_from_ineq_val)
    ci = gi - s if m_i > 0 else zeros(0)
    grad_x = fp["obj_scale"] * oracles.eval_grad(x, p_unflat)
    A_e, A_i, A_all = oracles.eval_jac(x, p_unflat)

    dual_x = grad_x + _mat_t_vec(A_e, lam_e, n) + _mat_t_vec(A_i, lam_i, n) - z_xl + z_xu
    dual_s = -lam_i - z_sl + z_su if m_i > 0 else zeros(0)
    dl_x, du_x = _bound_distances(x, b_loc.x_lb, b_loc.x_ub, b_loc.x_l_mask, b_loc.x_u_mask)
    dl_s, du_s = _bound_distances(s, b_loc.g_lb, b_loc.g_ub, b_loc.g_l_mask, b_loc.g_u_mask)

    # 2. Check strict and acceptable convergence (WB06 §2.1 Eqs. (4)-(6))
    e_0, p_inf, d_inf, c_inf_0 = _kkt_error(
      dual_x, dual_s, ce, ci, z_xl, z_xu, z_sl, z_su, dl_x, du_x, dl_s, du_s, lam_e, lam_i, b_loc, zero, settings.s_max
    )
    converged_strict = (e_0 <= fp["tol"]) & (p_inf <= fp["constr_viol_tol"]) & (d_inf <= fp["dual_inf_tol"]) & (c_inf_0 <= fp["compl_inf_tol"])
    is_acceptable_now = (e_0 <= fp["tol_acceptable"]) & (p_inf <= Expr.const(settings.acceptable_constr_viol_tol))
    accept_count_next = where(is_acceptable_now, st["accept_count"] + const_int(1), const_int(0))
    converged_accept = accept_count_next >= const_int(settings.acceptable_iter)
    hit_max_iter = st["it"].cast(F64) >= fp["max_iter"]
    nonfinite_cur = ~all_finite(x, s, ce, ci, grad_x)

    early_status = where(
      nonfinite_cur,
      const_int(ScalySolveStatus.ERROR),
      where(
        converged_strict | converged_accept,
        const_int(ScalySolveStatus.OK),
        where(hit_max_iter, const_int(ScalySolveStatus.MAX_ITER), const_int(-1)),
      ),
    )

    # 3. Monotone barrier parameter update (WB06 §2.1 Eq. (7) + Fatrop fast decrease)
    mu_floor = std_max(Expr.const(settings.mu_min), fp["tol"] / Expr.const(10.0))

    def mu_keep(ms: dict[str, Expr], mp: dict[str, Expr]) -> Expr:
      max_drops = const_int(10) if settings.mu_allow_fast_monotone_decrease else where(equal(mp["it"], const_int(0)), const_int(10), const_int(1))
      e_m, _, _, _ = _kkt_error(
        mp["dual_x"],
        mp["dual_s"],
        mp["ce"],
        mp["ci"],
        mp["z_xl"],
        mp["z_xu"],
        mp["z_sl"],
        mp["z_su"],
        mp["dl_x"],
        mp["du_x"],
        mp["dl_s"],
        mp["du_s"],
        mp["lam_e"],
        mp["lam_i"],
        NLPBoundValues(
          x_lb=zeros(n),
          x_ub=zeros(n),
          g_lb=zeros(m_i),
          g_ub=zeros(m_i),
          x_l_mask=mp["x_l_mask"],
          x_u_mask=mp["x_u_mask"],
          g_l_mask=mp["g_l_mask"],
          g_u_mask=mp["g_u_mask"],
          eq_from_ineq_val=zeros(0),
          bounds_nan=const_bool(False),
          bounds_crossed=const_bool(False),
        ),
        ms["mu"],
        settings.s_max,
      )
      return (ms["drops"] < max_drops) & (ms["mu"] > mp["mu_floor"]) & (e_m <= Expr.const(settings.kappa_eps) * ms["mu"])

    def mu_step(ms: dict[str, Expr], mp: dict[str, Expr]) -> dict[str, Expr]:
      m_cur = ms["mu"]
      m_new = std_max(mp["mu_floor"], std_min(Expr.const(settings.kappa_mu) * m_cur, m_cur ** Expr.const(settings.theta_mu)))
      return {"mu": m_new, "drops": ms["drops"] + const_int(1), "changed": const_bool(True)}

    mu_fixed = {
      "it": st["it"],
      "mu_floor": mu_floor,
      "dual_x": dual_x,
      "dual_s": dual_s,
      "ce": ce,
      "ci": ci,
      "z_xl": z_xl,
      "z_xu": z_xu,
      "z_sl": z_sl,
      "z_su": z_su,
      "dl_x": dl_x,
      "du_x": du_x,
      "dl_s": dl_s,
      "du_s": du_s,
      "lam_e": lam_e,
      "lam_i": lam_i,
      "x_l_mask": b_loc.x_l_mask,
      "x_u_mask": b_loc.x_u_mask,
      "g_l_mask": b_loc.g_l_mask,
      "g_u_mask": b_loc.g_u_mask,
    }
    mu_out = loop(mu_keep, mu_step, {"mu": mu, "drops": const_int(0), "changed": const_bool(False)}, mu_fixed, max_iter=10, name="nlp_mu_update")
    mu_cur = mu_out["mu"]
    mu_changed = mu_out["changed"]
    tau = std_max(Expr.const(settings.tau_min), one - mu_cur)

    # Reset filter when mu changes (WB06 A-3.2)
    f_th_r, f_ph_r, f_len_r = _filter_reset(st["theta_max"], settings.filter_capacity)
    f_th = where(mu_changed, f_th_r, st["f_th"])
    f_ph = where(mu_changed, f_ph_r, st["f_ph"])
    f_len = where(mu_changed, f_len_r, st["f_len"])

    # Only run Newton step + line search if not already stopped
    run_step = equal(early_status, const_int(-1))

    # 4. Evaluate Hessian and compute Newton search direction with inertia correction
    H_utri = oracles.eval_hess(x, p_unflat, fp["obj_scale"], lam_e, lam_i)
    sd = _compute_search_dir_orig(
      kkt, H_utri, A_all, dual_x, dual_s, ce, ci, dl_x, du_x, dl_s, du_s, z_xl, z_xu, z_sl, z_su, b_loc, mu_cur, st["delta_w_last"], settings
    )
    dx, ds = sd["dx"], sd["ds"]
    dlam_e, dlam_i = sd["dlam_e"], sd["dlam_i"]
    dz_xl, dz_xu, dz_sl, dz_su = sd["dz_xl"], sd["dz_xu"], sd["dz_sl"], sd["dz_su"]

    # 5. Filter line search with SOC (WB06 §§2.2-2.4)
    theta_cur = _l1_norm(ce) + _l1_norm(ci)
    bar_x, grad_bx, _ = _barrier_val_and_grad(dl_x, du_x, b_loc.x_l_mask, b_loc.x_u_mask, mu_cur, settings.kappa_d)
    bar_s, grad_bs, _ = _barrier_val_and_grad(dl_s, du_s, b_loc.g_l_mask, b_loc.g_u_mask, mu_cur, settings.kappa_d)
    phi_cur = fp["obj_scale"] * f_val + bar_x + bar_s
    d_phi = _dot(grad_x + grad_bx, dx) + _dot(grad_bs, ds)

    a_pr_max = std_min(
      _max_primal_step(dx, dl_x, du_x, b_loc.x_l_mask, b_loc.x_u_mask, tau),
      _max_primal_step(ds, dl_s, du_s, b_loc.g_l_mask, b_loc.g_u_mask, tau),
    )
    a_du_max = std_min(
      _max_dual_step(dz_xl, dz_xu, z_xl, z_xu, b_loc.x_l_mask, b_loc.x_u_mask, tau),
      _max_dual_step(dz_sl, dz_su, z_sl, z_su, b_loc.g_l_mask, b_loc.g_u_mask, tau),
    )

    # Tiny step detection (WB06 §3.9)
    rel_step_x = inf_norm(dx / std_max(one, x.abs()))
    rel_step_s = inf_norm(ds / std_max(one, s.abs())) if m_i > 0 else zero
    is_tiny = sd["solved"] & (std_max(rel_step_x, rel_step_s) < Expr.const(10.0 * _EPS))

    # Minimum step size alpha_min (WB06 Eq. (23))
    alpha_min_switch = where(
      d_phi < zero,
      Expr.const(settings.delta_switch)
      * (theta_cur ** Expr.const(settings.s_theta))
      / std_max(Expr.const(1e-30), (-d_phi) ** Expr.const(settings.s_phi)),
      Expr.const(1.0),
    )
    alpha_min_theta = where(
      d_phi < zero,
      -Expr.const(settings.gamma_phi) * theta_cur / std_min(Expr.const(-1e-30), d_phi),
      Expr.const(1.0),
    )
    alpha_min_base = where(
      (theta_cur <= fp["theta_min"]) & (d_phi < zero),
      std_min(Expr.const(settings.gamma_theta), std_min(alpha_min_switch, alpha_min_theta)),
      Expr.const(settings.gamma_theta),
    )
    alpha_min = Expr.const(settings.alpha_min_frac) * std_min(Expr.const(1e-4), alpha_min_base)

    def eval_trial(
      x_t: Expr,
      s_t: Expr,
      al_t: Expr,
      p_u: Any,
      lp: dict[str, Expr],
    ) -> tuple[Expr, Expr, Expr, Expr, Expr, Expr, Expr]:
      """Evaluate trial point and return ``(accepted, f_type, rejected_by_filter, th_t, phi_t, ce_t, ci_t)``."""
      ft, cet, git = oracles.eval_fg(x_t, p_u, lp["eq_from_ineq_val"])
      cit = git - s_t if m_i > 0 else zeros(0)
      th_t = _l1_norm(cet) + _l1_norm(cit)
      dlx_t, dux_t = _bound_distances(x_t, lp["x_lb"], lp["x_ub"], lp["x_l_mask"], lp["x_u_mask"])
      dls_t, dus_t = _bound_distances(s_t, lp["g_lb"], lp["g_ub"], lp["g_l_mask"], lp["g_u_mask"])
      bx_t, _, okx = _barrier_val_and_grad(dlx_t, dux_t, lp["x_l_mask"], lp["x_u_mask"], lp["mu"], settings.kappa_d)
      bs_t, _, oks = _barrier_val_and_grad(dls_t, dus_t, lp["g_l_mask"], lp["g_u_mask"], lp["mu"], settings.kappa_d)
      phi_t = lp["obj_scale"] * ft + bx_t + bs_t
      fin_t = okx & oks & isfinite(th_t) & isfinite(phi_t) & (th_t <= lp["theta_max"])
      filter_ok = fin_t & _filter_acceptable(th_t, phi_t, lp["f_th"], lp["f_ph"], lp["f_len"], settings.filter_capacity)

      # Switching condition (WB06 Eq. (19))
      switch = (lp["d_phi"] < zero) & (
        al_t * ((-std_min(zero, lp["d_phi"])) ** Expr.const(settings.s_phi))
        > Expr.const(settings.delta_switch) * (lp["theta_cur"] ** Expr.const(settings.s_theta))
      )
      is_f_type = (lp["theta_cur"] <= lp["theta_min"]) & switch
      armijo = phi_t <= lp["phi_cur"] + Expr.const(settings.eta_phi) * al_t * lp["d_phi"] + Expr.const(10.0 * _EPS) * lp["phi_cur"].abs()
      suff_dec = (th_t <= Expr.const(1.0 - settings.gamma_theta) * lp["theta_cur"]) | (
        phi_t <= lp["phi_cur"] - Expr.const(settings.gamma_phi) * lp["theta_cur"] + Expr.const(10.0 * _EPS) * lp["phi_cur"].abs()
      )
      accepted = filter_ok & where(is_f_type, armijo, suff_dec)
      rej_by_filter = fin_t & (~filter_ok)
      return accepted, is_f_type, rej_by_filter, th_t, phi_t, cet, cit

    ls_params: dict[str, Expr] = {
      **{f"par__{i}": fp[f"par__{i}"] for i in range(len(param_leaves))},
      "x": x,
      "s": s,
      "dx": dx,
      "ds": ds,
      "dlam_e": dlam_e,
      "dlam_i": dlam_i,
      "dz_xl": dz_xl,
      "dz_xu": dz_xu,
      "dz_sl": dz_sl,
      "dz_su": dz_su,
      "x_lb": b_loc.x_lb,
      "x_ub": b_loc.x_ub,
      "g_lb": b_loc.g_lb,
      "g_ub": b_loc.g_ub,
      "x_l_mask": b_loc.x_l_mask,
      "x_u_mask": b_loc.x_u_mask,
      "g_l_mask": b_loc.g_l_mask,
      "g_u_mask": b_loc.g_u_mask,
      "eq_from_ineq_val": b_loc.eq_from_ineq_val,
      "obj_scale": fp["obj_scale"],
      "mu": mu_cur,
      "tau": tau,
      "theta_cur": theta_cur,
      "phi_cur": phi_cur,
      "d_phi": d_phi,
      "theta_min": fp["theta_min"],
      "theta_max": st["theta_max"],
      "f_th": f_th,
      "f_ph": f_ph,
      "f_len": f_len,
      "alpha_min": alpha_min,
      # For SOC re-solve with cached factorization
      "H_utri": H_utri,
      "A_all": A_all,
      "D_x_aug": sd["D_x_aug"],
      "D_e": sd["D_e"],
      "D_i": sd["D_i"],
      "sigma_s_inv": sd["sigma_s_inv"],
      "r_x_red": sd["r_x_red"],
      "ss": sd["ss"],
      "cl_x": sd["cl_x"],
      "cu_x": sd["cu_x"],
      "cl_s": sd["cl_s"],
      "cu_s": sd["cu_s"],
      "dl_x": dl_x,
      "du_x": du_x,
      "dl_s": dl_s,
      "du_s": du_s,
      "z_xl": z_xl,
      "z_xu": z_xu,
      "z_sl": z_sl,
      "z_su": z_su,
      **{k: v for k, v in sd.items() if k.startswith("fac__")},
    }
    fac_keys = tuple(k[5:] for k in sd if k.startswith("fac__"))

    # First trial at alpha = a_pr_max
    acc0, ftype0, rej_filt0, th_t0, _, ce_t0, ci_t0 = eval_trial(x + a_pr_max * dx, s + a_pr_max * ds, a_pr_max, p_unflat, ls_params)

    # Second-Order Correction (WB06 §2.4 Eqs. (24)-(28)): trigger if first trial rejected & theta did not improve
    try_soc = run_step & sd["solved"] & (~is_tiny) & (~acc0) & (th_t0 >= theta_cur) & (Expr.const(settings.max_soc) > zero)
    soc_s0 = {
      "soc_it": const_int(0),
      "acc": const_bool(False),
      "stop": ~try_soc,
      "f_type": const_bool(False),
      "c_soc_e": a_pr_max * ce + ce_t0,
      "c_soc_i": a_pr_max * ci + ci_t0,
      "th_prev": th_t0,
      "alpha": a_pr_max,
      "dx": dx,
      "ds": ds,
      "dlam_e": dlam_e,
      "dlam_i": dlam_i,
      "dz_xl": dz_xl,
      "dz_xu": dz_xu,
      "dz_sl": dz_sl,
      "dz_su": dz_su,
    }

    def soc_keep(ss_: dict[str, Expr], lp: dict[str, Expr]) -> Expr:
      return (~ss_["acc"]) & (~ss_["stop"]) & (ss_["soc_it"] < const_int(settings.max_soc))

    def soc_step(ss_: dict[str, Expr], lp: dict[str, Expr]) -> dict[str, Expr]:
      b_in = NLPBoundValues(
        x_lb=lp["x_lb"],
        x_ub=lp["x_ub"],
        g_lb=lp["g_lb"],
        g_ub=lp["g_ub"],
        x_l_mask=lp["x_l_mask"],
        x_u_mask=lp["x_u_mask"],
        g_l_mask=lp["g_l_mask"],
        g_u_mask=lp["g_u_mask"],
        eq_from_ineq_val=lp["eq_from_ineq_val"],
        bounds_nan=const_bool(False),
        bounds_crossed=const_bool(False),
      )
      fs = {k: lp[f"fac__{k}"] for k in fac_keys}
      r_i_soc = ss_["c_soc_i"] + lp["sigma_s_inv"] * lp["ss"] if m_i > 0 else zeros(0)
      sf, dx_c, ds_c, dle_c, dli_c, dzxl_c, dzxu_c, dzsl_c, dzsu_c = _solve_pd_orig(
        kkt,
        lp["H_utri"],
        lp["A_all"],
        fs,
        lp["D_x_aug"],
        lp["D_e"],
        lp["D_i"],
        lp["sigma_s_inv"],
        lp["ss"],
        lp["r_x_red"],
        ss_["c_soc_e"],
        r_i_soc,
        lp["cl_x"],
        lp["cu_x"],
        lp["cl_s"],
        lp["cu_s"],
        lp["dl_x"],
        lp["du_x"],
        lp["dl_s"],
        lp["du_s"],
        lp["z_xl"],
        lp["z_xu"],
        lp["z_sl"],
        lp["z_su"],
        b_in,
      )
      ok_c = equal(sf, const_int(LinsolFlag.SUCCESS))
      al_c = std_min(
        _max_primal_step(dx_c, lp["dl_x"], lp["du_x"], lp["x_l_mask"], lp["x_u_mask"], lp["tau"]),
        _max_primal_step(ds_c, lp["dl_s"], lp["du_s"], lp["g_l_mask"], lp["g_u_mask"], lp["tau"]),
      )
      p_u = oracles.problem.params.unflatten(tuple(lp[f"par__{i}"] for i in range(len(param_leaves))))
      acc_c, ftype_c, _, th_c, _, ce_c, ci_c = eval_trial(lp["x"] + al_c * dx_c, lp["s"] + al_c * ds_c, al_c, p_u, lp)
      acc_now = ok_c & acc_c
      stop_now = (~ok_c) | ((~acc_now) & (th_c > Expr.const(settings.kappa_soc) * ss_["th_prev"]))
      return {
        "soc_it": ss_["soc_it"] + const_int(1),
        "acc": acc_now,
        "stop": stop_now,
        "f_type": where(acc_now, ftype_c, ss_["f_type"]),
        "c_soc_e": al_c * ss_["c_soc_e"] + ce_c,
        "c_soc_i": al_c * ss_["c_soc_i"] + ci_c,
        "th_prev": th_c,
        "alpha": where(acc_now, al_c, ss_["alpha"]),
        "dx": where(acc_now, dx_c, ss_["dx"]),
        "ds": where(acc_now, ds_c, ss_["ds"]),
        "dlam_e": where(acc_now, dle_c, ss_["dlam_e"]),
        "dlam_i": where(acc_now, dli_c, ss_["dlam_i"]),
        "dz_xl": where(acc_now, dzxl_c, ss_["dz_xl"]),
        "dz_xu": where(acc_now, dzxu_c, ss_["dz_xu"]),
        "dz_sl": where(acc_now, dzsl_c, ss_["dz_sl"]),
        "dz_su": where(acc_now, dzsu_c, ss_["dz_su"]),
      }

    soc_res = loop(soc_keep, soc_step, soc_s0, ls_params, max_iter=max(1, settings.max_soc), name="nlp_soc")

    # Backtracking halving loop if neither first trial nor SOC accepted
    need_bt = run_step & sd["solved"] & (~is_tiny) & (~acc0) & (~soc_res["acc"])
    bt_s0 = {
      "alpha": Expr.const(0.5) * a_pr_max,
      "acc": ~need_bt,
      "f_type": const_bool(False),
      "rej_filt": rej_filt0,
      "bt": const_int(1),
    }

    def bt_keep(bs: dict[str, Expr], lp: dict[str, Expr]) -> Expr:
      return (~bs["acc"]) & (bs["bt"] < const_int(settings.max_backtracks)) & (bs["alpha"] >= lp["alpha_min"])

    def bt_step(bs: dict[str, Expr], lp: dict[str, Expr]) -> dict[str, Expr]:
      al = bs["alpha"]
      p_u = oracles.problem.params.unflatten(tuple(lp[f"par__{i}"] for i in range(len(param_leaves))))
      acc_b, ftype_b, rf_b, _, _, _, _ = eval_trial(lp["x"] + al * lp["dx"], lp["s"] + al * lp["ds"], al, p_u, lp)
      return {
        "alpha": where(acc_b, al, Expr.const(0.5) * al),
        "acc": acc_b,
        "f_type": where(acc_b, ftype_b, bs["f_type"]),
        "rej_filt": rf_b,
        "bt": bs["bt"] + const_int(1),
      }

    bt_res = loop(bt_keep, bt_step, bt_s0, ls_params, max_iter=settings.max_backtracks, name="nlp_bt")

    # Combine step outcomes: tiny, first trial, SOC, or backtracking
    used_soc = (~is_tiny) & (~acc0) & soc_res["acc"]
    ls_accepted = sd["solved"] & (is_tiny | acc0 | soc_res["acc"] | (need_bt & bt_res["acc"]))
    step_dx = where(used_soc, soc_res["dx"], dx)
    step_ds = where(used_soc, soc_res["ds"], ds)
    step_dle = where(used_soc, soc_res["dlam_e"], dlam_e)
    step_dli = where(used_soc, soc_res["dlam_i"], dlam_i)
    step_dzxl = where(used_soc, soc_res["dz_xl"], dz_xl)
    step_dzxu = where(used_soc, soc_res["dz_xu"], dz_xu)
    step_dzsl = where(used_soc, soc_res["dz_sl"], dz_sl)
    step_dzsu = where(used_soc, soc_res["dz_su"], dz_su)
    alpha_pr = where(is_tiny | acc0, a_pr_max, where(used_soc, soc_res["alpha"], bt_res["alpha"]))
    alpha_du = where(
      used_soc,
      std_min(
        _max_dual_step(step_dzxl, step_dzxu, z_xl, z_xu, b_loc.x_l_mask, b_loc.x_u_mask, tau),
        _max_dual_step(step_dzsl, step_dzsu, z_sl, z_su, b_loc.g_l_mask, b_loc.g_u_mask, tau),
      ),
      a_du_max,
    )
    is_f_step = where(is_tiny, const_bool(True), where(acc0, ftype0, where(used_soc, soc_res["f_type"], bt_res["f_type"])))
    bt_count = where(is_tiny | acc0, const_int(0), where(used_soc, soc_res["soc_it"], bt_res["bt"]))

    # Augment filter on non-f-type accepted steps
    f_th_aug, f_ph_aug, f_len_aug = _filter_augment(theta_cur, phi_cur, f_th, f_ph, f_len, settings)
    augment_now = ls_accepted & (~is_f_step)
    f_th_next = where(augment_now, f_th_aug, f_th)
    f_ph_next = where(augment_now, f_ph_aug, f_ph)
    f_len_next = where(augment_now, f_len_aug, f_len)

    # Rejection-triggered filter reset (WB06 §3.2)
    first_rej_by_filt = ls_accepted & (~acc0) & (~is_tiny) & bt_res["rej_filt"]
    streak = where(first_rej_by_filt, st["filter_rej_streak"] + const_int(1), const_int(0))
    do_filt_reset = (streak >= const_int(settings.filter_reset_trigger)) & (st["filter_resets"] < const_int(settings.max_filter_resets))
    theta_max_new = where(do_filt_reset, std_max(fp["theta_min"] * Expr.const(10.0), st["theta_max"] * Expr.const(0.1)), st["theta_max"])
    f_th_rr, f_ph_rr, f_len_rr = _filter_reset(theta_max_new, settings.filter_capacity)
    f_th_next = where(do_filt_reset, f_th_rr, f_th_next)
    f_ph_next = where(do_filt_reset, f_ph_rr, f_ph_next)
    f_len_next = where(do_filt_reset, f_len_rr, f_len_next)
    filter_resets_next = where(do_filt_reset, st["filter_resets"] + const_int(1), st["filter_resets"])
    streak_next = where(do_filt_reset, const_int(0), streak)

    # Normal primal/dual update
    x_ls = x + alpha_pr * step_dx
    s_ls = s + alpha_pr * step_ds
    lam_e_ls = lam_e + alpha_pr * step_dle
    lam_i_ls = lam_i + alpha_pr * step_dli
    dlx_ls, dux_ls = _bound_distances(x_ls, b_loc.x_lb, b_loc.x_ub, b_loc.x_l_mask, b_loc.x_u_mask)
    dls_ls, dus_ls = _bound_distances(s_ls, b_loc.g_lb, b_loc.g_ub, b_loc.g_l_mask, b_loc.g_u_mask)
    z_xl_ls, z_xu_ls = _clamp_bound_duals(
      z_xl + alpha_du * step_dzxl, z_xu + alpha_du * step_dzxu, dlx_ls, dux_ls, b_loc.x_l_mask, b_loc.x_u_mask, mu_cur, settings.kappa_sigma
    )
    z_sl_ls, z_su_ls = _clamp_bound_duals(
      z_sl + alpha_du * step_dzsl, z_su + alpha_du * step_dzsu, dls_ls, dus_ls, b_loc.g_l_mask, b_loc.g_u_mask, mu_cur, settings.kappa_sigma
    )

    # Tiny-step barrier decrease / stagnation check (WB06 §3.9)
    tiny_next = where(is_tiny, st["tiny_count"] + const_int(1), const_int(0))
    force_mu_drop = is_tiny & (tiny_next >= const_int(2)) & (mu_cur > mu_floor)
    mu_after_ls = where(
      force_mu_drop,
      std_max(mu_floor, std_min(Expr.const(settings.kappa_mu) * mu_cur, mu_cur ** Expr.const(settings.theta_mu))),
      mu_cur,
    )
    tiny_stagnated = is_tiny & (tiny_next >= const_int(3)) & (mu_cur <= mu_floor)

    # 6. Soft & hard restoration branch (only executed when run_step & ~ls_accepted!)
    need_resto = run_step & (~ls_accepted)
    resto_out_layout = Layout(
      ("x", "s", "lam_e", "lam_i", "z_xl", "z_xu", "z_sl", "z_su", "f_th", "f_ph", "f_len", "status"),
      (
        TensorType((n,), F64),
        TensorType((m_i,), F64),
        TensorType((m_e,), F64),
        TensorType((m_i,), F64),
        TensorType((n,), F64),
        TensorType((n,), F64),
        TensorType((m_i,), F64),
        TensorType((m_i,), F64),
        TensorType((settings.filter_capacity,), F64),
        TensorType((settings.filter_capacity,), F64),
        TensorType((), I32),
        TensorType((), I32),
      ),
    )
    resto_operands = {
      **{f"par__{i}": fp[f"par__{i}"] for i in range(len(param_leaves))},
      "x": x,
      "s": s,
      "lam_e": lam_e,
      "lam_i": lam_i,
      "z_xl": z_xl,
      "z_xu": z_xu,
      "z_sl": z_sl,
      "z_su": z_su,
      "dx": dx,
      "ds": ds,
      "dlam_e": dlam_e,
      "dlam_i": dlam_i,
      "dz_xl": dz_xl,
      "dz_xu": dz_xu,
      "dz_sl": dz_sl,
      "dz_su": dz_su,
      "sd_solved": sd["solved"],
      "a_pr_max": a_pr_max,
      "a_du_max": a_du_max,
      "x_lb": b_loc.x_lb,
      "x_ub": b_loc.x_ub,
      "g_lb": b_loc.g_lb,
      "g_ub": b_loc.g_ub,
      "x_l_mask": b_loc.x_l_mask,
      "x_u_mask": b_loc.x_u_mask,
      "g_l_mask": b_loc.g_l_mask,
      "g_u_mask": b_loc.g_u_mask,
      "eq_from_ineq_val": b_loc.eq_from_ineq_val,
      "obj_scale": fp["obj_scale"],
      "mu": mu_cur,
      "theta_cur": theta_cur,
      "phi_cur": phi_cur,
      "f_th": f_th,
      "f_ph": f_ph,
      "f_len": f_len,
      "tol": rt_loc.tol,
      "constr_viol_tol": rt_loc.constr_viol_tol,
      "dual_inf_tol": rt_loc.dual_inf_tol,
      "compl_inf_tol": rt_loc.compl_inf_tol,
      "tol_acceptable": rt_loc.tol_acceptable,
      "max_iter": rt_loc.max_iter,
      "mu_init": rt_loc.mu_init,
      "kkt_l1_cur": _l1_norm(dual_x) + _l1_norm(dual_s) + _l1_norm(ce) + _l1_norm(ci),
    }

    def no_resto(v: dict[str, Expr]) -> dict[str, Expr]:
      return {
        "x": v["x"],
        "s": v["s"],
        "lam_e": v["lam_e"],
        "lam_i": v["lam_i"],
        "z_xl": v["z_xl"],
        "z_xu": v["z_xu"],
        "z_sl": v["z_sl"],
        "z_su": v["z_su"],
        "f_th": v["f_th"],
        "f_ph": v["f_ph"],
        "f_len": v["f_len"],
        "status": const_int(-1),
      }

    def do_resto(v: dict[str, Expr]) -> dict[str, Expr]:
      p_u = oracles.problem.params.unflatten(tuple(v[f"par__{i}"] for i in range(len(param_leaves))))
      b_in = NLPBoundValues(
        x_lb=v["x_lb"],
        x_ub=v["x_ub"],
        g_lb=v["g_lb"],
        g_ub=v["g_ub"],
        x_l_mask=v["x_l_mask"],
        x_u_mask=v["x_u_mask"],
        g_l_mask=v["g_l_mask"],
        g_u_mask=v["g_u_mask"],
        eq_from_ineq_val=v["eq_from_ineq_val"],
        bounds_nan=const_bool(False),
        bounds_crossed=const_bool(False),
      )
      # Soft restoration attempt (WB06 §3.3.2): one shared fraction step reducing KKT L1 norm
      al_soft = std_min(v["a_pr_max"], v["a_du_max"])
      x_soft = v["x"] + al_soft * v["dx"]
      s_soft = v["s"] + al_soft * v["ds"]
      le_soft = v["lam_e"] + al_soft * v["dlam_e"]
      li_soft = v["lam_i"] + al_soft * v["dlam_i"]
      dlx_sf, dux_sf = _bound_distances(x_soft, b_in.x_lb, b_in.x_ub, b_in.x_l_mask, b_in.x_u_mask)
      dls_sf, dus_sf = _bound_distances(s_soft, b_in.g_lb, b_in.g_ub, b_in.g_l_mask, b_in.g_u_mask)
      zxl_sf, zxu_sf = _clamp_bound_duals(
        v["z_xl"] + al_soft * v["dz_xl"],
        v["z_xu"] + al_soft * v["dz_xu"],
        dlx_sf,
        dux_sf,
        b_in.x_l_mask,
        b_in.x_u_mask,
        v["mu"],
        settings.kappa_sigma,
      )
      zsl_sf, zsu_sf = _clamp_bound_duals(
        v["z_sl"] + al_soft * v["dz_sl"],
        v["z_su"] + al_soft * v["dz_su"],
        dls_sf,
        dus_sf,
        b_in.g_l_mask,
        b_in.g_u_mask,
        v["mu"],
        settings.kappa_sigma,
      )
      f_sf, ce_sf, gi_sf = oracles.eval_fg(x_soft, p_u, b_in.eq_from_ineq_val)
      ci_sf = gi_sf - s_soft if m_i > 0 else zeros(0)
      th_sf = _l1_norm(ce_sf) + _l1_norm(ci_sf)
      bx_sf, _, okx_sf = _barrier_val_and_grad(dlx_sf, dux_sf, b_in.x_l_mask, b_in.x_u_mask, v["mu"], settings.kappa_d)
      bs_sf, _, oks_sf = _barrier_val_and_grad(dls_sf, dus_sf, b_in.g_l_mask, b_in.g_u_mask, v["mu"], settings.kappa_d)
      phi_sf = v["obj_scale"] * f_sf + bx_sf + bs_sf
      Ae_sf, Ai_sf, _ = oracles.eval_jac(x_soft, p_u)
      gx_sf = v["obj_scale"] * oracles.eval_grad(x_soft, p_u)
      dx_sf = gx_sf + _mat_t_vec(Ae_sf, le_soft, n) + _mat_t_vec(Ai_sf, li_soft, n) - zxl_sf + zxu_sf
      ds_sf = -li_soft - zsl_sf + zsu_sf if m_i > 0 else zeros(0)
      kkt_l1_sf = _l1_norm(dx_sf) + _l1_norm(ds_sf) + th_sf
      soft_ok = (
        v["sd_solved"]
        & okx_sf
        & oks_sf
        & isfinite(phi_sf)
        & isfinite(kkt_l1_sf)
        & (kkt_l1_sf <= Expr.const(settings.soft_resto_factor) * v["kkt_l1_cur"])
        & _filter_acceptable(th_sf, phi_sf, v["f_th"], v["f_ph"], v["f_len"], settings.filter_capacity)
      )

      # Augment filter with entry point before hard restoration
      f_th_a, f_ph_a, f_len_a = _filter_augment(v["theta_cur"], v["phi_cur"], v["f_th"], v["f_ph"], v["f_len"], settings)

      # Only run hard restoration if soft restoration did not succeed AND problem has constraints!
      can_hard = (~soft_ok) & const_bool((m_e + m_i) > 0) & (v["theta_cur"] > v["constr_viol_tol"] * Expr.const(1e-2))
      hard_layout = Layout(
        ("x", "s", "lam_e", "lam_i", "z_xl", "z_xu", "z_sl", "z_su", "succeeded", "infeasible"),
        (
          TensorType((n,), F64),
          TensorType((m_i,), F64),
          TensorType((m_e,), F64),
          TensorType((m_i,), F64),
          TensorType((n,), F64),
          TensorType((n,), F64),
          TensorType((m_i,), F64),
          TensorType((m_i,), F64),
          TensorType((), BOOL),
          TensorType((), BOOL),
        ),
      )

      def skip_hard(hv: dict[str, Expr]) -> dict[str, Expr]:
        return {
          "x": hv["x"],
          "s": hv["s"],
          "lam_e": hv["lam_e"],
          "lam_i": hv["lam_i"],
          "z_xl": hv["z_xl"],
          "z_xu": hv["z_xu"],
          "z_sl": hv["z_sl"],
          "z_su": hv["z_su"],
          "succeeded": const_bool(False),
          "infeasible": const_bool(False),
        }

      def run_hard(hv: dict[str, Expr]) -> dict[str, Expr]:
        p_h = oracles.problem.params.unflatten(tuple(hv[f"par__{i}"] for i in range(len(param_leaves))))
        b_h = NLPBoundValues(
          x_lb=hv["x_lb"],
          x_ub=hv["x_ub"],
          g_lb=hv["g_lb"],
          g_ub=hv["g_ub"],
          x_l_mask=hv["x_l_mask"],
          x_u_mask=hv["x_u_mask"],
          g_l_mask=hv["g_l_mask"],
          g_u_mask=hv["g_u_mask"],
          eq_from_ineq_val=hv["eq_from_ineq_val"],
          bounds_nan=const_bool(False),
          bounds_crossed=const_bool(False),
        )
        rt_h = RuntimeNLPSettings(
          tol=hv["tol"],
          constr_viol_tol=hv["constr_viol_tol"],
          dual_inf_tol=hv["dual_inf_tol"],
          compl_inf_tol=hv["compl_inf_tol"],
          tol_acceptable=hv["tol_acceptable"],
          max_iter=hv["max_iter"],
          mu_init=hv["mu_init"],
        )
        hr = _hard_restoration(
          oracles,
          kkt,
          p_h,
          b_h,
          hv["obj_scale"],
          hv["x"],
          hv["s"],
          hv["z_xl"],
          hv["z_xu"],
          hv["z_sl"],
          hv["z_su"],
          hv["mu"],
          hv["theta_cur"],
          hv["f_th_a"],
          hv["f_ph_a"],
          hv["f_len_a"],
          settings,
          rt_h,
        )
        le_h, li_h = _init_eq_multipliers(oracles, kkt, hr["x"], p_h, hv["obj_scale"], hr["z_xl"], hr["z_xu"], hr["z_sl"], hr["z_su"], settings)
        return {
          "x": hr["x"],
          "s": hr["s"],
          "lam_e": le_h,
          "lam_i": li_h,
          "z_xl": hr["z_xl"],
          "z_xu": hr["z_xu"],
          "z_sl": hr["z_sl"],
          "z_su": hr["z_su"],
          "succeeded": hr["succeeded"],
          "infeasible": hr["infeasible"],
        }

      hard_ops = {**v, "f_th_a": f_th_a, "f_ph_a": f_ph_a, "f_len_a": f_len_a}
      hr_out = branch(can_hard, hard_ops, skip_hard, run_hard, hard_layout, "nlp_hard_branch")

      r_status = where(
        soft_ok | hr_out["succeeded"],
        const_int(-1),
        where(hr_out["infeasible"], const_int(ScalySolveStatus.PRIMAL_INFEASIBLE), const_int(ScalySolveStatus.ERROR)),
      )
      return {
        "x": where(soft_ok, x_soft, where(hr_out["succeeded"], hr_out["x"], v["x"])),
        "s": where(soft_ok, s_soft, where(hr_out["succeeded"], hr_out["s"], v["s"])),
        "lam_e": where(soft_ok, le_soft, where(hr_out["succeeded"], hr_out["lam_e"], v["lam_e"])),
        "lam_i": where(soft_ok, li_soft, where(hr_out["succeeded"], hr_out["lam_i"], v["lam_i"])),
        "z_xl": where(soft_ok, zxl_sf, where(hr_out["succeeded"], hr_out["z_xl"], v["z_xl"])),
        "z_xu": where(soft_ok, zxu_sf, where(hr_out["succeeded"], hr_out["z_xu"], v["z_xu"])),
        "z_sl": where(soft_ok, zsl_sf, where(hr_out["succeeded"], hr_out["z_sl"], v["z_sl"])),
        "z_su": where(soft_ok, zsu_sf, where(hr_out["succeeded"], hr_out["z_su"], v["z_su"])),
        "f_th": where(soft_ok, v["f_th"], f_th_a),
        "f_ph": where(soft_ok, v["f_ph"], f_ph_a),
        "f_len": where(soft_ok, v["f_len"], f_len_a),
        "status": r_status,
      }

    resto_res = branch(need_resto, resto_operands, no_resto, do_resto, resto_out_layout, "nlp_resto_branch")

    # Assemble next state
    take_ls = run_step & ls_accepted
    take_resto = need_resto
    next_status = where(
      ~run_step,
      early_status,
      where(
        take_ls,
        where(
          tiny_stagnated, where(p_inf <= fp["constr_viol_tol"], const_int(ScalySolveStatus.OK), const_int(ScalySolveStatus.ERROR)), const_int(-1)
        ),
        resto_res["status"],
      ),
    )

    step_inf_now = where(take_ls, inf_norm(alpha_pr * step_dx), st["step_inf"])
    return {
      "x": where(take_ls, x_ls, where(take_resto, resto_res["x"], x)),
      "s": where(take_ls, s_ls, where(take_resto, resto_res["s"], s)),
      "lam_e": where(take_ls, lam_e_ls, where(take_resto, resto_res["lam_e"], lam_e)),
      "lam_i": where(take_ls, lam_i_ls, where(take_resto, resto_res["lam_i"], lam_i)),
      "z_xl": where(take_ls, z_xl_ls, where(take_resto, resto_res["z_xl"], z_xl)),
      "z_xu": where(take_ls, z_xu_ls, where(take_resto, resto_res["z_xu"], z_xu)),
      "z_sl": where(take_ls, z_sl_ls, where(take_resto, resto_res["z_sl"], z_sl)),
      "z_su": where(take_ls, z_su_ls, where(take_resto, resto_res["z_su"], z_su)),
      "mu": where(take_ls, mu_after_ls, mu_cur),
      "delta_w_last": where(take_ls, sd["delta_w_last_new"], st["delta_w_last"]),
      "f_th": where(take_ls, f_th_next, where(take_resto, resto_res["f_th"], f_th)),
      "f_ph": where(take_ls, f_ph_next, where(take_resto, resto_res["f_ph"], f_ph)),
      "f_len": where(take_ls, f_len_next, where(take_resto, resto_res["f_len"], f_len)),
      "theta_max": where(take_ls, theta_max_new, st["theta_max"]),
      "filter_rej_streak": where(take_ls, streak_next, const_int(0)),
      "filter_resets": where(take_ls, filter_resets_next, st["filter_resets"]),
      "accept_count": accept_count_next,
      "tiny_count": where(take_ls, tiny_next, const_int(0)),
      "it": where(run_step & equal(next_status, const_int(-1)), st["it"] + const_int(1), st["it"]),
      "status": next_status,
      "obj": f_val,
      "primal_viol": p_inf,
      "step_inf": step_inf_now,
      "alpha": where(take_ls, alpha_pr, st["alpha"]),
      "backtracks": st["backtracks"] + where(take_ls, bt_count, const_int(0)),
    }

  final = loop(keep_going, main_step, state0, fixed, max_iter=settings.max_iter_cap + 2, name="nlp_ipm_main")
  # If loop hit compiled cap while still running, report MAX_ITER
  final_status = where(equal(final["status"], const_int(-1)), const_int(ScalySolveStatus.MAX_ITER), final["status"])

  # Unscale dual multipliers back to original objective scale
  inv_scale = one / obj_scale
  lam_box = (final["z_xu"] - final["z_xl"]) * inv_scale
  lam_e_out = final["lam_e"] * inv_scale
  lam_i_out = final["lam_i"] * inv_scale
  f_final, ce_final, gi_final = oracles.eval_fg(final["x"], params, b.eq_from_ineq_val)
  ci_final = gi_final - final["s"] if m_i > 0 else zeros(0)
  p_viol_final = std_max(inf_norm(ce_final), inf_norm(ci_final))

  return {
    "x": final["x"],
    "lam_box": lam_box,
    "lam_e": lam_e_out,
    "lam_i": lam_i_out,
    "status": final_status,
    "iter": final["it"],
    "obj": f_final,
    "primal_viol": p_viol_final,
    "step_inf": final["step_inf"],
    "alpha": final["alpha"],
    "backtracks": final["backtracks"],
  }
