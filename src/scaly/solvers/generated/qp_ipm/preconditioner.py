"""Pure functional Ruiz equilibration for dense, sparse, and multistage ``qp_ipm`` (PIQP 0.7.0, Copyright (c) 2023, EPFL, BSD-2)."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from ....function.sugar import while_loop
from ....ir.expr import Expr, cast, concat, maximum, norm_inf, pack, segment_max, where, zeros
from ..common import F64, index
from ..kkt.periodic import EntryLoop, Read
from ..kkt.sparse import pattern_of, rows_cols
from .data import QPBackend, QPForm
from .types import Scaling, Variables

_MIN_SCALING = 1e-4
_MAX_SCALING = 1e4


class _RuizState(NamedTuple):
  P_utri: Expr
  AT: Expr
  GT: Expr
  c_data: Expr
  x_b_scaling: Expr
  c: Expr
  delta: Expr
  delta_b: Expr
  delta_iter: Expr
  delta_iter_b: Expr


def limit_scaling(d: Expr) -> Expr:
  return where(d < _MIN_SCALING, 1.0, where(d > _MAX_SCALING, _MAX_SCALING, d))


def populated_mean(d: Expr) -> Expr:
  if d.size == 0:
    return Expr.const(0.0)
  n_populated = cast(d > 0.0, F64).sum()
  total = where(d > 0.0, d, 0.0).sum()
  return where(n_populated > 0.0, total / maximum(n_populated, 1.0), 0.0)


def _P_column_max_stage(target: Expr, P_utri: Expr) -> Expr:
  rows, cols = rows_cols(P_utri)
  if len(rows) == 0:
    return target
  P = P_utri.values()
  target = EntryLoop([Read(P)], len(rows), cols).scatter(target, lambda v: v.abs(), "max")
  above = np.flatnonzero(rows != cols)
  if len(above):
    target = EntryLoop([Read(P, above)], len(above), rows[above]).scatter(target, lambda v: v.abs(), "max")
  return target


def P_column_max(backend: QPBackend, P_utri: Expr) -> Expr:
  if not backend.is_sparse:
    P_abs = P_utri.abs()
    return maximum(P_abs.max(axis=0), P_abs.max(axis=1))
  if backend.use_stage_loops:
    return _P_column_max_stage(zeros(P_utri.shape[0]), P_utri)
  n = P_utri.shape[0]
  rows, cols = rows_cols(P_utri)
  if len(rows) == 0:
    return zeros(n)
  vals = P_utri.values().abs()
  above = np.flatnonzero(rows != cols)
  return segment_max(concat([vals, vals[above]]), index(np.concatenate([cols, rows[above]])), n, fill_value=0.0)


def kkt_column_max(backend: QPBackend, P_utri: Expr, AT: Expr, GT: Expr, x_b_scaling: Expr, n: int, p: int, m: int) -> Expr:
  if not backend.is_sparse:
    delta_x = maximum(P_column_max(backend, P_utri), x_b_scaling)
    parts: list[Expr] = []
    if p > 0:
      AT_abs = AT.abs()
      delta_x = maximum(delta_x, AT_abs.max(axis=1))
      parts.append(AT_abs.max(axis=0))
    if m > 0:
      GT_abs = GT.abs()
      delta_x = maximum(delta_x, GT_abs.max(axis=1))
      parts.append(GT_abs.max(axis=0))
    return concat([delta_x, *parts]) if parts else delta_x

  if backend.use_stage_loops:
    target = zeros(n + p + m)
    target = EntryLoop([Read(x_b_scaling)], n, np.arange(n)).scatter(target, lambda x: x, "max")
    target = _P_column_max_stage(target, P_utri)
    for M, count, offset in ((AT, p, n), (GT, m, n + p)):
      if count == 0:
        continue
      rows, cols = rows_cols(M)
      if len(rows):
        target = EntryLoop([Read(M.values())], len(rows), rows).scatter(target, lambda v: v.abs(), "max")
        target = EntryLoop([Read(M.values())], len(rows), offset + cols).scatter(target, lambda v: v.abs(), "max")
    return target

  values, ids = [x_b_scaling], [np.arange(n)]
  P_rows, P_cols = rows_cols(P_utri)
  if len(P_rows):
    P = P_utri.values().abs()
    above = np.flatnonzero(P_rows != P_cols)
    values += [P, P[above]]
    ids += [P_cols, P_rows[above]]
  for M, count, offset in ((AT, p, n), (GT, m, n + p)):
    if count == 0:
      continue
    rows, cols = rows_cols(M)
    if len(rows):
      M_abs = M.values().abs()
      values += [M_abs, M_abs]
      ids += [rows, offset + cols]
  return segment_max(concat(values), index(np.concatenate(ids)), n + p + m, fill_value=0.0)


def scale_matrix(backend: QPBackend, M: Expr, pre: Expr, post: Expr) -> Expr:
  if not backend.is_sparse:
    return pre[:, None] * M * post[None, :]
  if pattern_of(M).nnz == 0:
    return M
  rows, cols = rows_cols(M)
  if backend.use_stage_loops:
    vals = EntryLoop([Read(M.values()), Read(pre, rows), Read(post, cols)], len(rows)).map(lambda v, a, b: v * a * b)
    return pack(vals, pattern_of(M))
  return pack(M.values() * pre[rows] * post[cols], pattern_of(M))


def scale_P(backend: QPBackend, P_utri: Expr, d: Expr) -> Expr:
  return scale_matrix(backend, P_utri, d, d)


def scale_values(M: Expr, s: Expr) -> Expr:
  if M.type.pattern is not None and M.type.pattern.nnz == 0:
    return M
  return M * s


def initial_scaling(n: int, p: int, m: int, cost_boost: Expr | None = None) -> Scaling:
  ones_all = Expr.const(np.ones(n + p + m))
  ones_n = Expr.const(np.ones(n))
  one = Expr.const(1.0)
  return Scaling(
    x_b_scaling=ones_n,
    cost_boost=one if cost_boost is None else cost_boost,
    c=one,
    c_inv=one,
    delta=ones_all,
    delta_inv=ones_all,
    delta_b=ones_n,
    delta_b_inv=ones_n,
  )


def equilibrate(
  backend: QPBackend,
  n: int,
  p: int,
  m: int,
  P_utri: Expr,
  AT: Expr,
  GT: Expr,
  c: Expr,
  b: Expr,
  h_l: Expr,
  h_u: Expr,
  x_l: Expr,
  x_u: Expr,
  *,
  h_l_idx: np.ndarray,
  h_u_idx: np.ndarray,
  x_l_idx: np.ndarray,
  x_u_idx: np.ndarray,
  cost_boost: Expr,
  scale_cost: bool = False,
  max_iter: int = 10,
  epsilon: float = 1e-3,
) -> tuple[Expr, Expr, Expr, Expr, Expr, Expr, Expr, Expr, Expr, Scaling]:
  """Run PIQP's Ruiz equilibration loop and scale all vectors, returning the scaled data and ``Scaling``."""
  st = _RuizState(
    P_utri=P_utri,
    AT=AT,
    GT=GT,
    c_data=c,
    x_b_scaling=Expr.const(np.ones(n)),
    c=Expr.const(1.0),
    delta=Expr.const(np.ones(n + p + m)),
    delta_b=Expr.const(np.ones(n)),
    delta_iter=zeros(n + p + m),
    delta_iter_b=zeros(n),
  )

  if max_iter > 0:

    def keep_going(s: _RuizState) -> Expr:
      return maximum(norm_inf(1.0 - s.delta_iter), norm_inf(1.0 - s.delta_iter_b)) > epsilon

    def ruiz_step(s: _RuizState) -> _RuizState:
      d_iter = 1.0 / limit_scaling(kkt_column_max(backend, s.P_utri, s.AT, s.GT, s.x_b_scaling, n, p, m)).sqrt()
      d_iter_b = 1.0 / limit_scaling(s.x_b_scaling).sqrt()
      dx, dy, dz = d_iter[:n], d_iter[n : n + p], d_iter[n + p :]

      P_new = scale_P(backend, s.P_utri, dx)
      c_new = s.c_data * dx
      AT_new = scale_matrix(backend, s.AT, dx, dy) if p > 0 else s.AT
      GT_new = scale_matrix(backend, s.GT, dx, dz) if m > 0 else s.GT
      xb_new = s.x_b_scaling * (d_iter_b * dx)
      c_scale = s.c

      if scale_cost:
        gamma = limit_scaling(populated_mean(P_column_max(backend, P_new)))
        gamma = 1.0 / limit_scaling(maximum(gamma, norm_inf(c_new)))
        P_new = scale_values(P_new, gamma)
        c_new = c_new * gamma
        c_scale = c_scale * gamma

      return _RuizState(
        P_utri=P_new,
        AT=AT_new,
        GT=GT_new,
        c_data=c_new,
        x_b_scaling=xb_new,
        c=c_scale,
        delta=s.delta * d_iter,
        delta_b=s.delta_b * d_iter_b,
        delta_iter=d_iter,
        delta_iter_b=d_iter_b,
      )

    st, _ = while_loop(keep_going, ruiz_step, st, max_iter=max_iter)

  scaling = Scaling(
    x_b_scaling=st.x_b_scaling,
    cost_boost=cost_boost,
    c=st.c,
    c_inv=1.0 / st.c,
    delta=st.delta,
    delta_inv=1.0 / st.delta,
    delta_b=st.delta_b,
    delta_b_inv=1.0 / st.delta_b,
  )
  b_s = b * scaling.delta[n : n + p] if p > 0 else b
  dz = scaling.delta[n + p :]
  h_l_s = h_l * dz[h_l_idx] if h_l_idx.size > 0 else h_l
  h_u_s = h_u * dz[h_u_idx] if h_u_idx.size > 0 else h_u
  x_l_s = x_l * scaling.delta_b[x_l_idx] if x_l_idx.size > 0 else x_l
  x_u_s = x_u * scaling.delta_b[x_u_idx] if x_u_idx.size > 0 else x_u
  return st.P_utri, st.AT, st.GT, st.c_data, b_s, h_l_s, h_u_s, x_l_s, x_u_s, scaling


def unscale_cost(scaling: Scaling, cost: Expr) -> Expr:
  return scaling.c_inv * cost


def unscale_primal(form: QPForm, scaling: Scaling, x: Expr) -> Expr:
  return x * scaling.delta[: form.n]


def unscale_dual_eq(form: QPForm, scaling: Scaling, y: Expr) -> Expr:
  return y * scaling.c_inv * scaling.delta[form.n : form.n + form.p]


def unscale_dual_ineq(form: QPForm, scaling: Scaling, z: Expr, idx: np.ndarray) -> Expr:
  if idx.size == 0:
    return z
  return z * scaling.c_inv * scaling.delta[form.n + form.p :][idx]


def unscale_dual_box(scaling: Scaling, z_b: Expr, idx: np.ndarray) -> Expr:
  if idx.size == 0:
    return z_b
  return z_b * scaling.c_inv * scaling.delta_b[idx]


def unscale_primal_res_eq(form: QPForm, scaling: Scaling, p_res_eq: Expr) -> Expr:
  return p_res_eq * scaling.delta_inv[form.n : form.n + form.p]


def unscale_primal_res_ineq(form: QPForm, scaling: Scaling, p_res_in: Expr, idx: np.ndarray) -> Expr:
  if idx.size == 0:
    return p_res_in
  return p_res_in * scaling.delta_inv[form.n + form.p :][idx]


def unscale_primal_res_box(scaling: Scaling, p_res_b: Expr, idx: np.ndarray) -> Expr:
  if idx.size == 0:
    return p_res_b
  return p_res_b * scaling.delta_b_inv[idx]


def unscale_dual_res(form: QPForm, scaling: Scaling, d_res: Expr) -> Expr:
  return d_res * scaling.c_inv * scaling.delta_inv[: form.n]


def unscale_slack_ineq(form: QPForm, scaling: Scaling, s: Expr, idx: np.ndarray) -> Expr:
  if idx.size == 0:
    return s
  return s * scaling.delta_inv[form.n + form.p :][idx]


def unscale_slack_box(scaling: Scaling, s_b: Expr, idx: np.ndarray) -> Expr:
  if idx.size == 0:
    return s_b
  return s_b * scaling.delta_b_inv[idx]


def unscale_variables(form: QPForm, scaling: Scaling, v: Variables) -> Variables:
  return Variables(
    x=unscale_primal(form, scaling, v.x),
    y=unscale_dual_eq(form, scaling, v.y),
    z_l=unscale_dual_ineq(form, scaling, v.z_l, form.h_l_idx),
    z_u=unscale_dual_ineq(form, scaling, v.z_u, form.h_u_idx),
    z_bl=unscale_dual_box(scaling, v.z_bl, form.x_l_idx),
    z_bu=unscale_dual_box(scaling, v.z_bu, form.x_u_idx),
    s_l=unscale_slack_ineq(form, scaling, v.s_l, form.h_l_idx),
    s_u=unscale_slack_ineq(form, scaling, v.s_u, form.h_u_idx),
    s_bl=unscale_slack_box(scaling, v.s_bl, form.x_l_idx),
    s_bu=unscale_slack_box(scaling, v.s_bu, form.x_u_idx),
  )
