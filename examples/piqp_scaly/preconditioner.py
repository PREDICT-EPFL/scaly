"""Ruiz equilibration, PIQP 0.7.0's ``sparse::RuizEquilibration`` and ``dense::RuizEquilibration``: the scaling of a QP's data.

Both of PIQP's versions take the same steps. They differ only in how a column maximum and a
diagonal scaling of ``P_utri``, ``AT`` and ``GT`` run over the stored matrix, which a backend's
subclass supplies.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import scaly as sc

from .data import Problem
from .results import Result
from .utils import F64, at_rows, index, inf_norm, loop, set_head, unset

# PIQP's bounds on a scaling factor, MIN_SCALING and MAX_SCALING.
_MIN_SCALING = 1e-4
_MAX_SCALING = 1e4


@dataclass
class RuizEquilibration:
  """PIQP's ``RuizEquilibration``."""

  n: int = 0
  p: int = 0
  m: int = 0

  c: sc.Expr = unset()
  delta: sc.Expr = unset()
  delta_b: sc.Expr = unset()

  c_inv: sc.Expr = unset()
  delta_inv: sc.Expr = unset()
  delta_b_inv: sc.Expr = unset()

  # ------------------ supplied by the backend ------------------

  @staticmethod
  def kkt_column_max(P_utri: sc.Expr, AT: sc.Expr | None, GT: sc.Expr | None, x_b_scaling: sc.Expr, n: int, p: int, m: int) -> sc.Expr:
    """The largest magnitude in each of the first ``n + p + m`` columns of the full KKT matrix ``[P AT GT D; A 0 0 0; G 0 0 0; D 0 0 0]``.

    ``AT`` is ``None`` without equalities and ``GT`` without inequalities.
    """
    raise NotImplementedError

  @staticmethod
  def P_column_max(P_utri: sc.Expr) -> sc.Expr:
    """The largest magnitude in each column of ``P``, from its upper triangle: the cost scaling's column norms."""
    raise NotImplementedError

  @staticmethod
  def scale_P(P_utri: sc.Expr, d: sc.Expr) -> sc.Expr:
    """``diag(d) P_utri diag(d)``."""
    raise NotImplementedError

  @staticmethod
  def scale_matrix(M: sc.Expr, pre: sc.Expr, post: sc.Expr) -> sc.Expr:
    """PIQP's ``pre_mult_diagonal`` then ``post_mult_diagonal``: ``diag(pre) M diag(post)``."""
    raise NotImplementedError

  @staticmethod
  def scale_values(M: sc.Expr, s: sc.Expr) -> sc.Expr:
    """``M * s`` for a scalar ``s``."""
    raise NotImplementedError

  # ------------------ shared ------------------

  def init(self, data: Problem) -> None:
    self.n = data.n
    self.p = data.p
    self.m = data.m

    self.c = sc.const(1.0)
    self.delta = sc.const(np.ones(self.n + self.p + self.m))
    self.delta_b = sc.const(np.ones(self.n))
    self.c_inv = sc.const(1.0)
    self.delta_inv = sc.const(np.ones(self.n + self.p + self.m))
    self.delta_b_inv = sc.const(np.ones(self.n))

  def scale_data(self, data: Problem, reuse_prev_scaling: bool = False, scale_cost: bool = False, max_iter: int = 10, epsilon: float = 1e-3) -> None:
    """PIQP's ``scale_data``: scale ``data`` in place and store the scaling."""
    n, p, m = self.n, self.p, self.m

    if not reuse_prev_scaling:
      # init scaling in case max_iter is 0
      self.c = sc.const(1.0)
      self.delta = sc.const(np.ones(n + p + m))
      self.delta_b = sc.const(np.ones(n))

      # PIQP keeps delta_iter in delta_inv's memory and delta_iter_b in delta_b_inv's, both are
      # overwritten after the loop. A matrix with no columns is left out of the loop.
      state = {
        "P_utri": data.P_utri,
        "c_data": data.c,
        "x_b_scaling": data.x_b_scaling,
        "c": self.c,
        "delta": self.delta,
        "delta_b": self.delta_b,
        "delta_iter": sc.const(np.zeros(n + p + m)),
        "delta_iter_b": sc.const(np.zeros(n)),
      }
      if p > 0:
        state["AT"] = data.AT
      if m > 0:
        state["GT"] = data.GT

      def keep_going(st: dict[str, sc.Expr], _: dict[str, sc.Expr]) -> sc.Expr:
        return sc.maximum(inf_norm(1.0 - st["delta_iter"]), inf_norm(1.0 - st["delta_iter_b"])) > epsilon

      def ruiz_iteration(st: dict[str, sc.Expr], _: dict[str, sc.Expr]) -> dict[str, sc.Expr]:
        st = dict(st)

        # calculate scaling of full KKT matrix
        # [ P AT GT D ]
        # [ A 0  0  0 ]
        # [ G 0  0  0 ]
        # [ D 0  0  0 ]
        # where D is the diagonal of the bounds scaling
        delta_iter = self.kkt_column_max(st["P_utri"], st.get("AT"), st.get("GT"), st["x_b_scaling"], n, p, m)
        delta_iter_b = st["x_b_scaling"]

        delta_iter = limit_scaling(delta_iter)
        delta_iter_b = limit_scaling(delta_iter_b)

        delta_iter = 1.0 / delta_iter.sqrt()
        delta_iter_b = 1.0 / delta_iter_b.sqrt()
        delta_x, delta_y, delta_z = delta_iter[:n], delta_iter[n : n + p], delta_iter[n + p :]

        # scale cost
        st["P_utri"] = self.scale_P(st["P_utri"], delta_x)
        st["c_data"] = st["c_data"] * delta_x

        # scale AT
        if p > 0:
          st["AT"] = self.scale_matrix(st["AT"], delta_x, delta_y)

        # scale GT
        if m > 0:
          st["GT"] = self.scale_matrix(st["GT"], delta_x, delta_z)

        # scale box scalings
        st["x_b_scaling"] = st["x_b_scaling"] * (delta_iter_b * delta_x)

        st["delta"] = st["delta"] * delta_iter
        st["delta_b"] = st["delta_b"] * delta_iter_b

        if scale_cost:
          # scaling for the cost
          # average over the columns of P which are actually populated, since empty
          # columns carry no cost and would only drag the average towards zero
          gamma = populated_mean(self.P_column_max(st["P_utri"]))
          gamma = limit_scaling(gamma)
          gamma = sc.maximum(gamma, inf_norm(st["c_data"]))
          gamma = limit_scaling(gamma)
          gamma = 1.0 / gamma

          # scale cost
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

      # inverse scaling
      self.c_inv = 1.0 / self.c
      self.delta_inv = 1.0 / self.delta
      self.delta_b_inv = 1.0 / self.delta_b
    else:
      delta_x, delta_y, delta_z = self.delta[:n], self.delta[n : n + p], self.delta[n + p :]

      # scale cost
      data.P_utri = self.scale_P(self.scale_values(data.P_utri, self.c), delta_x)
      data.c = data.c * (self.c * delta_x)

      # scale AT
      if p > 0:
        data.AT = self.scale_matrix(data.AT, delta_x, delta_y)

      # scale GT
      if m > 0:
        data.GT = self.scale_matrix(data.GT, delta_x, delta_z)

      # scale box scalings
      data.x_b_scaling = data.x_b_scaling * (self.delta_b * delta_x)

    # scale bounds
    if p > 0:
      data.b = data.b * self.delta[n : n + p]
    if m > 0:
      # h_l and h_u hold only the finite bounds, the one of row h_l_idx[i] at i
      data.h_l = data.h_l * at_rows(self.delta[n + p :], data.h_l_idx)
      data.h_u = data.h_u * at_rows(self.delta[n + p :], data.h_u_idx)
    # x_l and x_u hold only the finite bounds, the one of variable x_l_idx[i] at i
    if data.n_x_l > 0:
      first = index(np.arange(data.n_x_l))
      scaled = sc.gather(data.x_l, first) * sc.gather(self.delta_b, index(data.x_l_idx[: data.n_x_l]))
      data.x_l = sc.index_set(data.x_l, first, scaled)
    if data.n_x_u > 0:
      first = index(np.arange(data.n_x_u))
      scaled = sc.gather(data.x_u, first) * sc.gather(self.delta_b, index(data.x_u_idx[: data.n_x_u]))
      data.x_u = sc.index_set(data.x_u, first, scaled)

  def unscale_data(self, data: Problem) -> None:
    """PIQP's ``unscale_data``: undo ``scale_data`` on ``data`` in place, with the stored scaling."""
    n, p, m = self.n, self.p, self.m
    delta_x_inv, delta_y_inv, delta_z_inv = self.delta_inv[:n], self.delta_inv[n : n + p], self.delta_inv[n + p :]

    # unscale cost
    data.P_utri = self.scale_P(self.scale_values(data.P_utri, self.c_inv), delta_x_inv)
    data.c = data.c * (self.c_inv * delta_x_inv)

    # unscale AT and GT
    if p > 0:
      data.AT = self.scale_matrix(data.AT, delta_x_inv, delta_y_inv)
    if m > 0:
      data.GT = self.scale_matrix(data.GT, delta_x_inv, delta_z_inv)

    # unscale box scalings
    data.x_b_scaling = data.x_b_scaling * (self.delta_b_inv * delta_x_inv)

    # unscale bounds
    if p > 0:
      data.b = data.b * delta_y_inv
    if m > 0:
      data.h_l = data.h_l * at_rows(delta_z_inv, data.h_l_idx)
      data.h_u = data.h_u * at_rows(delta_z_inv, data.h_u_idx)
    # x_l and x_u hold only the finite bounds, the one of variable x_l_idx[i] at i
    if data.n_x_l > 0:
      first = index(np.arange(data.n_x_l))
      unscaled = sc.gather(data.x_l, first) * sc.gather(self.delta_b_inv, index(data.x_l_idx[: data.n_x_l]))
      data.x_l = sc.index_set(data.x_l, first, unscaled)
    if data.n_x_u > 0:
      first = index(np.arange(data.n_x_u))
      unscaled = sc.gather(data.x_u, first) * sc.gather(self.delta_b_inv, index(data.x_u_idx[: data.n_x_u]))
      data.x_u = sc.index_set(data.x_u, first, unscaled)

  # PIQP's unscale_* functions: a scaled quantity back in the units of the problem as given. The
  # *_ineq ones take the entries of some rows of G with the row of each, idx, and the *_b_i ones the
  # box entries with the variable index of each, idx, as NumPy arrays.

  def unscale_cost(self, cost: sc.Expr) -> sc.Expr:
    return self.c_inv * cost

  def unscale_primal(self, x: sc.Expr) -> sc.Expr:
    return x * self.delta[: self.n]

  def unscale_dual_eq(self, y: sc.Expr) -> sc.Expr:
    return y * self.c_inv * self.delta[self.n : self.n + self.p]

  def unscale_dual_ineq(self, z: sc.Expr, idx: np.ndarray) -> sc.Expr:
    return z * self.c_inv * at_rows(self.delta[self.n + self.p :], idx)

  def unscale_dual_b_i(self, z_b: sc.Expr, idx: np.ndarray) -> sc.Expr:
    return z_b * self.c_inv * sc.gather(self.delta_b, index(idx))

  def unscale_primal_res_eq(self, p_res_eq: sc.Expr) -> sc.Expr:
    return p_res_eq * self.delta_inv[self.n : self.n + self.p]

  def unscale_primal_res_ineq(self, p_res_in: sc.Expr, idx: np.ndarray) -> sc.Expr:
    return p_res_in * at_rows(self.delta_inv[self.n + self.p :], idx)

  def unscale_primal_res_b_i(self, p_res_b: sc.Expr, idx: np.ndarray) -> sc.Expr:
    return p_res_b * sc.gather(self.delta_b_inv, index(idx))

  def unscale_dual_res(self, d_res: sc.Expr) -> sc.Expr:
    return d_res * self.c_inv * self.delta_inv[: self.n]

  def unscale_slack_ineq(self, s: sc.Expr, idx: np.ndarray) -> sc.Expr:
    return s * at_rows(self.delta_inv[self.n + self.p :], idx)

  def unscale_slack_b_i(self, s_b: sc.Expr, idx: np.ndarray) -> sc.Expr:
    return s_b * sc.gather(self.delta_b_inv, index(idx))

  def unscale_results(self, data: Problem, result: Result) -> None:
    """PIQP's ``SolverBase::unscale_results``: the iterate back in the units of the problem as given."""
    result.x = self.unscale_primal(result.x)
    result.y = self.unscale_dual_eq(result.y)
    result.z_l = self.unscale_dual_ineq(result.z_l, data.h_l_idx)
    result.z_u = self.unscale_dual_ineq(result.z_u, data.h_u_idx)
    result.s_l = self.unscale_slack_ineq(result.s_l, data.h_l_idx)
    result.s_u = self.unscale_slack_ineq(result.s_u, data.h_u_idx)
    # the finite box bounds are in the first n_x_l (n_x_u) entries, x_l_idx (x_u_idx) gives the variable of each
    n_x_l, n_x_u = data.n_x_l, data.n_x_u
    if n_x_l > 0:
      x_l_idx = data.x_l_idx[:n_x_l]
      result.z_bl = set_head(result.z_bl, self.unscale_dual_b_i(result.z_bl[:n_x_l], x_l_idx), n_x_l)
      result.s_bl = set_head(result.s_bl, self.unscale_slack_b_i(result.s_bl[:n_x_l], x_l_idx), n_x_l)
    if n_x_u > 0:
      x_u_idx = data.x_u_idx[:n_x_u]
      result.z_bu = set_head(result.z_bu, self.unscale_dual_b_i(result.z_bu[:n_x_u], x_u_idx), n_x_u)
      result.s_bu = set_head(result.s_bu, self.unscale_slack_b_i(result.s_bu[:n_x_u], x_u_idx), n_x_u)


def limit_scaling(d: sc.Expr) -> sc.Expr:
  """PIQP's ``limit_scaling``: a scaling below ``MIN_SCALING`` becomes one and one above ``MAX_SCALING`` is capped."""
  return sc.where(d < _MIN_SCALING, 1.0, sc.where(d > _MAX_SCALING, _MAX_SCALING, d))


def populated_mean(d: sc.Expr) -> sc.Expr:
  """The mean of the positive entries of ``d``, zero when none is: empty columns of ``P`` carry no cost."""
  if d.size == 0:
    return sc.const(0.0)
  n_populated = sc.cast(d > 0.0, F64).sum()
  total = sc.where(d > 0.0, d, 0.0).sum()
  return sc.where(n_populated > 0.0, total / sc.maximum(n_populated, 1.0), 0.0)
