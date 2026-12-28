"""Ruiz equilibration for dense, sparse, and multistage ``qp_ipm`` (adapted from PIQP 0.7.0, Copyright (c) 2023, EPFL, BSD-2)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ....ir.expr import Expr, cast, concat, gather, index_set, maximum, pack, segment_max, where
from ..common import F64, at_rows, index, inf_norm, loop, set_head, unset
from ..kkt.dense import col_vec, row_vec
from ..kkt.periodic import EntryLoop, Read
from ..kkt.sparse import pattern_of, rows_cols
from .data import QPProblem
from .types import Result

_MIN_SCALING = 1e-4
_MAX_SCALING = 1e4


@dataclass
class RuizEquilibration:
  """PIQP 0.7.0 ``RuizEquilibration`` with part-wise scaling helpers for independent updates."""

  n: int = 0
  p: int = 0
  m: int = 0

  c: Expr = unset()
  delta: Expr = unset()
  delta_b: Expr = unset()

  c_inv: Expr = unset()
  delta_inv: Expr = unset()
  delta_b_inv: Expr = unset()

  @staticmethod
  def kkt_column_max(P_utri: Expr, AT: Expr | None, GT: Expr | None, x_b_scaling: Expr, n: int, p: int, m: int) -> Expr:
    raise NotImplementedError

  @staticmethod
  def P_column_max(P_utri: Expr) -> Expr:
    raise NotImplementedError

  @staticmethod
  def scale_P(P_utri: Expr, d: Expr) -> Expr:
    raise NotImplementedError

  @staticmethod
  def scale_matrix(M: Expr, pre: Expr, post: Expr) -> Expr:
    raise NotImplementedError

  @staticmethod
  def scale_values(M: Expr, s: Expr) -> Expr:
    raise NotImplementedError

  def init(self, data: QPProblem) -> None:
    self.n, self.p, self.m = data.n, data.p, data.m
    self.c = Expr.const(1.0)
    self.delta = Expr.const(np.ones(self.n + self.p + self.m))
    self.delta_b = Expr.const(np.ones(self.n))
    self.c_inv = Expr.const(1.0)
    self.delta_inv = Expr.const(np.ones(self.n + self.p + self.m))
    self.delta_b_inv = Expr.const(np.ones(self.n))

  def scale_cost_only(self, P_utri: Expr, c: Expr) -> tuple[Expr, Expr]:
    """Scale raw ``(P_utri, c)`` using the stored equilibration without reading other parts."""
    delta_x = self.delta[: self.n]
    return self.scale_P(self.scale_values(P_utri, self.c), delta_x), c * (self.c * delta_x)

  def scale_eq_only(self, AT: Expr, b: Expr) -> tuple[Expr, Expr]:
    """Scale raw ``(AT, b)`` using the stored equilibration without reading other parts."""
    delta_x, delta_y = self.delta[: self.n], self.delta[self.n : self.n + self.p]
    return self.scale_matrix(AT, delta_x, delta_y), b * delta_y

  def scale_ineq_only(self, data: QPProblem, GT: Expr, h_l: Expr, h_u: Expr, x_l: Expr, x_u: Expr) -> tuple[Expr, Expr, Expr, Expr, Expr]:
    """Scale raw ``(GT, h_l, h_u, x_l, x_u)`` using the stored equilibration without reading other parts."""
    n, p, m = self.n, self.p, self.m
    delta_x, delta_z = self.delta[:n], self.delta[n + p :]
    GT_s = self.scale_matrix(GT, delta_x, delta_z) if m > 0 else GT
    h_l_s = h_l * at_rows(delta_z, data.h_l_idx) if m > 0 and data.n_h_l > 0 else h_l
    h_u_s = h_u * at_rows(delta_z, data.h_u_idx) if m > 0 and data.n_h_u > 0 else h_u
    x_l_s, x_u_s = x_l, x_u
    if data.n_x_l > 0:
      first = index(np.arange(data.n_x_l))
      x_l_s = index_set(x_l_s, first, gather(x_l_s, first) * gather(self.delta_b, index(data.x_l_idx[: data.n_x_l])))
    if data.n_x_u > 0:
      first = index(np.arange(data.n_x_u))
      x_u_s = index_set(x_u_s, first, gather(x_u_s, first) * gather(self.delta_b, index(data.x_u_idx[: data.n_x_u])))
    return GT_s, h_l_s, h_u_s, x_l_s, x_u_s

  def scale_data(
    self, data: QPProblem, reuse_prev_scaling: bool = False, scale_cost: bool = False, max_iter: int = 10, epsilon: float = 1e-3
  ) -> None:
    n, p, m = self.n, self.p, self.m

    if not reuse_prev_scaling:
      self.c = Expr.const(1.0)
      self.delta = Expr.const(np.ones(n + p + m))
      self.delta_b = Expr.const(np.ones(n))

      state = {
        "P_utri": data.P_utri,
        "c_data": data.c,
        "x_b_scaling": data.x_b_scaling,
        "c": self.c,
        "delta": self.delta,
        "delta_b": self.delta_b,
        "delta_iter": Expr.const(np.zeros(n + p + m)),
        "delta_iter_b": Expr.const(np.zeros(n)),
      }
      if p > 0:
        state["AT"] = data.AT
      if m > 0:
        state["GT"] = data.GT

      def keep_going(st: dict[str, Expr], _: dict[str, Expr]) -> Expr:
        return maximum(inf_norm(1.0 - st["delta_iter"]), inf_norm(1.0 - st["delta_iter_b"])) > epsilon

      def ruiz_iteration(st: dict[str, Expr], _: dict[str, Expr]) -> dict[str, Expr]:
        st = dict(st)
        delta_iter = self.kkt_column_max(st["P_utri"], st.get("AT"), st.get("GT"), st["x_b_scaling"], n, p, m)
        delta_iter_b = st["x_b_scaling"]

        delta_iter = limit_scaling(delta_iter)
        delta_iter_b = limit_scaling(delta_iter_b)

        delta_iter = 1.0 / delta_iter.sqrt()
        delta_iter_b = 1.0 / delta_iter_b.sqrt()
        delta_x, delta_y, delta_z = delta_iter[:n], delta_iter[n : n + p], delta_iter[n + p :]

        st["P_utri"] = self.scale_P(st["P_utri"], delta_x)
        st["c_data"] = st["c_data"] * delta_x
        if p > 0:
          st["AT"] = self.scale_matrix(st["AT"], delta_x, delta_y)
        if m > 0:
          st["GT"] = self.scale_matrix(st["GT"], delta_x, delta_z)
        st["x_b_scaling"] = st["x_b_scaling"] * (delta_iter_b * delta_x)

        st["delta"] = st["delta"] * delta_iter
        st["delta_b"] = st["delta_b"] * delta_iter_b

        if scale_cost:
          gamma = populated_mean(self.P_column_max(st["P_utri"]))
          gamma = limit_scaling(gamma)
          gamma = maximum(gamma, inf_norm(st["c_data"]))
          gamma = limit_scaling(gamma)
          gamma = 1.0 / gamma
          st["P_utri"] = self.scale_values(st["P_utri"], gamma)
          st["c_data"] = st["c_data"] * gamma
          st["c"] = st["c"] * gamma

        st["delta_iter"], st["delta_iter_b"] = delta_iter, delta_iter_b
        return st

      if max_iter > 0:
        state = loop(keep_going, ruiz_iteration, state, {}, max_iter, "ruiz")

      data.P_utri = state["P_utri"]
      if p > 0:
        data.AT = state["AT"]
      if m > 0:
        data.GT = state["GT"]
      data.c, data.x_b_scaling = state["c_data"], state["x_b_scaling"]
      self.c, self.delta, self.delta_b = state["c"], state["delta"], state["delta_b"]
      self.c_inv = 1.0 / self.c
      self.delta_inv = 1.0 / self.delta
      self.delta_b_inv = 1.0 / self.delta_b
    else:
      delta_x, delta_y, delta_z = self.delta[:n], self.delta[n : n + p], self.delta[n + p :]
      data.P_utri = self.scale_P(self.scale_values(data.P_utri, self.c), delta_x)
      data.c = data.c * (self.c * delta_x)
      if p > 0:
        data.AT = self.scale_matrix(data.AT, delta_x, delta_y)
      if m > 0:
        data.GT = self.scale_matrix(data.GT, delta_x, delta_z)
      data.x_b_scaling = data.x_b_scaling * (self.delta_b * delta_x)

    if p > 0:
      data.b = data.b * self.delta[n : n + p]
    if m > 0:
      data.h_l = data.h_l * at_rows(self.delta[n + p :], data.h_l_idx)
      data.h_u = data.h_u * at_rows(self.delta[n + p :], data.h_u_idx)
    if data.n_x_l > 0:
      first = index(np.arange(data.n_x_l))
      data.x_l = index_set(data.x_l, first, gather(data.x_l, first) * gather(self.delta_b, index(data.x_l_idx[: data.n_x_l])))
    if data.n_x_u > 0:
      first = index(np.arange(data.n_x_u))
      data.x_u = index_set(data.x_u, first, gather(data.x_u, first) * gather(self.delta_b, index(data.x_u_idx[: data.n_x_u])))

  def unscale_data(self, data: QPProblem) -> None:
    n, p, m = self.n, self.p, self.m
    delta_x_inv, delta_y_inv, delta_z_inv = self.delta_inv[:n], self.delta_inv[n : n + p], self.delta_inv[n + p :]
    data.P_utri = self.scale_P(self.scale_values(data.P_utri, self.c_inv), delta_x_inv)
    data.c = data.c * (self.c_inv * delta_x_inv)
    if p > 0:
      data.AT = self.scale_matrix(data.AT, delta_x_inv, delta_y_inv)
    if m > 0:
      data.GT = self.scale_matrix(data.GT, delta_x_inv, delta_z_inv)
    data.x_b_scaling = data.x_b_scaling * (self.delta_b_inv * delta_x_inv)
    if p > 0:
      data.b = data.b * delta_y_inv
    if m > 0:
      data.h_l = data.h_l * at_rows(delta_z_inv, data.h_l_idx)
      data.h_u = data.h_u * at_rows(delta_z_inv, data.h_u_idx)
    if data.n_x_l > 0:
      first = index(np.arange(data.n_x_l))
      data.x_l = index_set(data.x_l, first, gather(data.x_l, first) * gather(self.delta_b_inv, index(data.x_l_idx[: data.n_x_l])))
    if data.n_x_u > 0:
      first = index(np.arange(data.n_x_u))
      data.x_u = index_set(data.x_u, first, gather(data.x_u, first) * gather(self.delta_b_inv, index(data.x_u_idx[: data.n_x_u])))

  def unscale_cost(self, cost: Expr) -> Expr:
    return self.c_inv * cost

  def unscale_primal(self, x: Expr) -> Expr:
    return x * self.delta[: self.n]

  def unscale_dual_eq(self, y: Expr) -> Expr:
    return y * self.c_inv * self.delta[self.n : self.n + self.p]

  def unscale_dual_ineq(self, z: Expr, idx: np.ndarray) -> Expr:
    return z * self.c_inv * at_rows(self.delta[self.n + self.p :], idx)

  def unscale_dual_b_i(self, z_b: Expr, idx: np.ndarray) -> Expr:
    return z_b * self.c_inv * gather(self.delta_b, index(idx))

  def unscale_primal_res_eq(self, p_res_eq: Expr) -> Expr:
    return p_res_eq * self.delta_inv[self.n : self.n + self.p]

  def unscale_primal_res_ineq(self, p_res_in: Expr, idx: np.ndarray) -> Expr:
    return p_res_in * at_rows(self.delta_inv[self.n + self.p :], idx)

  def unscale_primal_res_b_i(self, p_res_b: Expr, idx: np.ndarray) -> Expr:
    return p_res_b * gather(self.delta_b_inv, index(idx))

  def unscale_dual_res(self, d_res: Expr) -> Expr:
    return d_res * self.c_inv * self.delta_inv[: self.n]

  def unscale_slack_ineq(self, s: Expr, idx: np.ndarray) -> Expr:
    return s * at_rows(self.delta_inv[self.n + self.p :], idx)

  def unscale_slack_b_i(self, s_b: Expr, idx: np.ndarray) -> Expr:
    return s_b * gather(self.delta_b_inv, index(idx))

  def unscale_results(self, data: QPProblem, result: Result) -> None:
    result.x = self.unscale_primal(result.x)
    result.y = self.unscale_dual_eq(result.y)
    result.z_l = self.unscale_dual_ineq(result.z_l, data.h_l_idx)
    result.z_u = self.unscale_dual_ineq(result.z_u, data.h_u_idx)
    result.s_l = self.unscale_slack_ineq(result.s_l, data.h_l_idx)
    result.s_u = self.unscale_slack_ineq(result.s_u, data.h_u_idx)
    n_x_l, n_x_u = data.n_x_l, data.n_x_u
    if n_x_l > 0:
      x_l_idx = data.x_l_idx[:n_x_l]
      result.z_bl = set_head(result.z_bl, self.unscale_dual_b_i(result.z_bl[:n_x_l], x_l_idx), n_x_l)
      result.s_bl = set_head(result.s_bl, self.unscale_slack_b_i(result.s_bl[:n_x_l], x_l_idx), n_x_l)
    if n_x_u > 0:
      x_u_idx = data.x_u_idx[:n_x_u]
      result.z_bu = set_head(result.z_bu, self.unscale_dual_b_i(result.z_bu[:n_x_u], x_u_idx), n_x_u)
      result.s_bu = set_head(result.s_bu, self.unscale_slack_b_i(result.s_bu[:n_x_u], x_u_idx), n_x_u)


class DenseRuizEquilibration(RuizEquilibration):
  """PIQP 0.7.0 ``dense::RuizEquilibration``."""

  @staticmethod
  def kkt_column_max(P_utri: Expr, AT: Expr | None, GT: Expr | None, x_b_scaling: Expr, n: int, p: int, m: int) -> Expr:
    delta_iter_x = maximum(DenseRuizEquilibration.P_column_max(P_utri), x_b_scaling)
    parts = []
    if AT is not None:
      AT_abs = AT.abs()
      delta_iter_x = maximum(delta_iter_x, AT_abs.max(axis=1))
      parts.append(AT_abs.max(axis=0))
    if GT is not None:
      GT_abs = GT.abs()
      delta_iter_x = maximum(delta_iter_x, GT_abs.max(axis=1))
      parts.append(GT_abs.max(axis=0))
    return concat([delta_iter_x, *parts]) if parts else delta_iter_x

  @staticmethod
  def P_column_max(P_utri: Expr) -> Expr:
    P_abs = P_utri.abs()
    return maximum(P_abs.max(axis=0), P_abs.max(axis=1))

  @staticmethod
  def scale_P(P_utri: Expr, d: Expr) -> Expr:
    return P_utri * row_vec(d) * col_vec(d)

  @staticmethod
  def scale_matrix(M: Expr, pre: Expr, post: Expr) -> Expr:
    return col_vec(pre) * M * row_vec(post)

  @staticmethod
  def scale_values(M: Expr, s: Expr) -> Expr:
    return M * s


class SparseRuizEquilibration(RuizEquilibration):
  """PIQP 0.7.0 ``sparse::RuizEquilibration``."""

  @staticmethod
  def kkt_column_max(P_utri: Expr, AT: Expr | None, GT: Expr | None, x_b_scaling: Expr, n: int, p: int, m: int) -> Expr:
    values, ids = [x_b_scaling], [np.arange(n)]
    P_rows, P_cols = rows_cols(P_utri)
    if len(P_rows):
      P = P_utri.values().abs()
      above = np.flatnonzero(P_rows != P_cols)
      values += [P, gather(P, index(above))]
      ids += [P_cols, P_rows[above]]
    for M, offset in ((AT, n), (GT, n + p)):
      if M is None:
        continue
      rows, cols = rows_cols(M)
      if len(rows):
        M_abs = M.values().abs()
        values += [M_abs, M_abs]
        ids += [rows, offset + cols]
    return segment_max(concat(values), index(np.concatenate(ids)), n + p + m, fill_value=0.0)

  @staticmethod
  def P_column_max(P_utri: Expr) -> Expr:
    n = P_utri.shape[0]
    rows, cols = rows_cols(P_utri)
    if len(rows) == 0:
      return Expr.const(np.zeros(n))
    vals = P_utri.values().abs()
    above = np.flatnonzero(rows != cols)
    vals, ids = concat([vals, gather(vals, index(above))]), np.concatenate([cols, rows[above]])
    return segment_max(vals, index(ids), n, fill_value=0.0)

  @staticmethod
  def scale_P(P_utri: Expr, d: Expr) -> Expr:
    return SparseRuizEquilibration.scale_matrix(P_utri, d, d)

  @staticmethod
  def scale_matrix(M: Expr, pre: Expr, post: Expr) -> Expr:
    if pattern_of(M).nnz == 0:
      return M
    rows, cols = rows_cols(M)
    return pack(M.values() * gather(pre, index(rows)) * gather(post, index(cols)), pattern_of(M))

  @staticmethod
  def scale_values(M: Expr, s: Expr) -> Expr:
    if pattern_of(M).nnz == 0:
      return M
    return pack(M.values() * s, pattern_of(M))


class MultistageRuizEquilibration(SparseRuizEquilibration):
  """``SparseRuizEquilibration`` running periodic stage loops so index tables stay stage-sized."""

  @staticmethod
  def kkt_column_max(P_utri: Expr, AT: Expr | None, GT: Expr | None, x_b_scaling: Expr, n: int, p: int, m: int) -> Expr:
    target = Expr.const(np.zeros(n + p + m))
    target = EntryLoop([Read(x_b_scaling)], n, np.arange(n)).scatter(target, lambda x: x, "max")
    target = _P_column_max_into(target, P_utri)
    for M, offset in ((AT, n), (GT, n + p)):
      if M is None:
        continue
      rows, cols = rows_cols(M)
      if len(rows):
        target = EntryLoop([Read(M.values())], len(rows), rows).scatter(target, lambda v: v.abs(), "max")
        target = EntryLoop([Read(M.values())], len(rows), offset + cols).scatter(target, lambda v: v.abs(), "max")
    return target

  @staticmethod
  def P_column_max(P_utri: Expr) -> Expr:
    return _P_column_max_into(Expr.const(np.zeros(P_utri.shape[0])), P_utri)

  @staticmethod
  def scale_P(P_utri: Expr, d: Expr) -> Expr:
    return MultistageRuizEquilibration.scale_matrix(P_utri, d, d)

  @staticmethod
  def scale_matrix(M: Expr, pre: Expr, post: Expr) -> Expr:
    if pattern_of(M).nnz == 0:
      return M
    rows, cols = rows_cols(M)
    vals = EntryLoop([Read(M.values()), Read(pre, rows), Read(post, cols)], len(rows)).map(lambda v, a, b: v * a * b)
    return pack(vals, pattern_of(M))


def _P_column_max_into(target: Expr, P_utri: Expr) -> Expr:
  rows, cols = rows_cols(P_utri)
  if len(rows) == 0:
    return target
  P = P_utri.values()
  target = EntryLoop([Read(P)], len(rows), cols).scatter(target, lambda v: v.abs(), "max")
  above = np.flatnonzero(rows != cols)
  if len(above):
    target = EntryLoop([Read(P, above)], len(above), rows[above]).scatter(target, lambda v: v.abs(), "max")
  return target


def limit_scaling(d: Expr) -> Expr:
  return where(d < _MIN_SCALING, 1.0, where(d > _MAX_SCALING, _MAX_SCALING, d))


def populated_mean(d: Expr) -> Expr:
  if d.size == 0:
    return Expr.const(0.0)
  n_populated = cast(d > 0.0, F64).sum()
  total = where(d > 0.0, d, 0.0).sum()
  return where(n_populated > 0.0, total / maximum(n_populated, 1.0), 0.0)
