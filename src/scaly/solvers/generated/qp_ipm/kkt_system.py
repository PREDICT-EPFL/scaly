"""Condensed KKT system wrapper for ``qp_ipm`` (adapted from PIQP 0.7.0 ``kkt_system.hpp``, Copyright (c) 2023, EPFL, BSD-2)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated

import numpy as np

from ....function.annotated import AnyTensor, DenseTensor, Tup
from ....function.model import Function
from ....function.sugar import cond as sc_cond, while_loop as sc_while_loop
from ....ir.expr import Expr, gather, index_set, maximum, where
from ....ir.types import TensorType
from ..common import BOOL, all_finite, const_bool, declare, index, inf_norm, named, nested, set_head, unset, with_values, zeros
from ..kkt import KKT, KKTUpdateOptions
from .data import QPProblem
from .types import QPSettings, Variables


@dataclass
class KKTSystem:
  """PIQP's ``KKTSystem``: condensed primal/dual scalings, iterative refinement, and dual recovery."""

  m_delta: Expr = unset()
  P_diag: Expr = unset()

  m_s_l: Expr = unset()
  m_s_u: Expr = unset()
  m_s_bl: Expr = unset()
  m_s_bu: Expr = unset()
  m_z_l_inv: Expr = unset()
  m_z_u_inv: Expr = unset()
  m_z_bl_inv: Expr = unset()
  m_z_bu_inv: Expr = unset()

  m_x_reg: Expr = unset()
  m_z_reg: Expr = unset()

  rhs_x_bar: Expr = unset()
  rhs_z_bar: Expr = unset()
  work_z: Expr = unset()
  use_iterative_refinement: Expr | bool = False

  def init(self, data: QPProblem) -> None:
    self.m_delta = Expr.const(0.0)
    self.use_iterative_refinement = const_bool(False)
    self.P_diag = zeros(data.n)
    self.m_s_l = zeros(data.n_h_l)
    self.m_s_u = zeros(data.n_h_u)
    self.m_s_bl = zeros(data.n_x_l)
    self.m_s_bu = zeros(data.n_x_u)
    self.m_z_l_inv = zeros(data.n_h_l)
    self.m_z_u_inv = zeros(data.n_h_u)
    self.m_z_bl_inv = zeros(data.n_x_l)
    self.m_z_bu_inv = zeros(data.n_x_u)
    self.m_x_reg = zeros(data.n)
    self.m_z_reg = zeros(data.m)
    self.rhs_x_bar = zeros(data.n)
    self.rhs_z_bar = zeros(data.m)
    self.work_z = zeros(data.m)
    self.extract_P_diag(data)

  def update_scalings_and_factor(
    self,
    data: QPProblem,
    settings: QPSettings,
    iterative_refinement: Expr,
    rho: Expr,
    delta: Expr,
    vars: Variables,
    kkt_solver: KKT,
  ) -> Expr:
    self.m_delta = delta
    self.m_s_l = vars.s_l
    self.m_s_u = vars.s_u
    self.m_s_bl = set_head(self.m_s_bl, vars.s_bl, data.n_x_l)
    self.m_s_bu = set_head(self.m_s_bu, vars.s_bu, data.n_x_u)
    self.m_z_l_inv = 1.0 / vars.z_l
    self.m_z_u_inv = 1.0 / vars.z_u
    self.m_z_bl_inv = set_head(self.m_z_bl_inv, 1.0 / vars.z_bl, data.n_x_l)
    self.m_z_bu_inv = set_head(self.m_z_bu_inv, 1.0 / vars.z_bu, data.n_x_u)

    self.m_x_reg = Expr.const(np.zeros(data.n)) + rho
    for n_b, b_idx, z_b_inv, s_b, mask in (
      (data.n_x_l, data.x_l_idx, self.m_z_bl_inv, self.m_s_bl, data.x_l_mask),
      (data.n_x_u, data.x_u_idx, self.m_z_bu_inv, self.m_s_bu, data.x_u_mask),
    ):
      if n_b > 0:
        idx, head = index(b_idx[:n_b]), index(np.arange(n_b))
        x_b_scaling = gather(data.x_b_scaling, idx)
        term = x_b_scaling * x_b_scaling / (gather(z_b_inv, head) * gather(s_b, head) + self.m_delta)
        if mask is not None:
          term = term * mask
        self.m_x_reg = index_set(self.m_x_reg, idx, gather(self.m_x_reg, idx) + term)

    self.m_z_reg = zeros(data.m)
    for h_idx, z_h_inv, s_h, mask in (
      (data.h_l_idx, self.m_z_l_inv, self.m_s_l, data.h_l_mask),
      (data.h_u_idx, self.m_z_u_inv, self.m_s_u, data.h_u_mask),
    ):
      if len(h_idx) > 0:
        idx = index(h_idx)
        term = 1.0 / (z_h_inv * s_h + delta)
        if mask is not None:
          term = term * mask
        self.m_z_reg = index_set(self.m_z_reg, idx, gather(self.m_z_reg, idx) + term)
    # Guard against a row whose runtime masks disabled both sides at run time.
    if data.h_l_mask is not None or data.h_u_mask is not None:
      self.m_z_reg = where(self.m_z_reg > 0.0, 1.0 / where(self.m_z_reg > 0.0, self.m_z_reg, 1.0), 1e16)
    else:
      self.m_z_reg = 1.0 / self.m_z_reg
    m_z_reg_iter_ref = self.m_z_reg

    max_diag = maximum(inf_norm(self.P_diag + self.m_x_reg), inf_norm(m_z_reg_iter_ref))
    reg = settings.iterative_refinement_static_regularization_eps + settings.iterative_refinement_static_regularization_rel * max_diag
    delta_reg = where(iterative_refinement, delta + reg, delta)
    self.m_x_reg = where(iterative_refinement, self.m_x_reg + reg, self.m_x_reg)
    m_z_reg_iter_ref = where(iterative_refinement, m_z_reg_iter_ref + reg, m_z_reg_iter_ref)
    self.work_z = m_z_reg_iter_ref

    self.use_iterative_refinement = iterative_refinement
    return kkt_solver.update_scalings_and_factor(data, delta_reg, self.m_x_reg, m_z_reg_iter_ref)

  def solve(self, data: QPProblem, settings: QPSettings, rhs: Variables, lhs: Variables, kkt_solver: KKT) -> Expr:
    self.rhs_z_bar = zeros(data.m)
    for sign, h_idx, z_inv, s, rz, rs, mask in (
      (-1.0, data.h_l_idx, self.m_z_l_inv, self.m_s_l, rhs.z_l, rhs.s_l, data.h_l_mask),
      (1.0, data.h_u_idx, self.m_z_u_inv, self.m_s_u, rhs.z_u, rhs.s_u, data.h_u_mask),
    ):
      if len(h_idx) > 0:
        idx = index(h_idx)
        term = 1.0 / (z_inv * s + self.m_delta) * (rz - z_inv * rs)
        if mask is not None:
          term = term * mask
        self.rhs_z_bar = index_set(self.rhs_z_bar, idx, gather(self.rhs_z_bar, idx) + sign * term)
    self.rhs_z_bar = self.rhs_z_bar * self.m_z_reg

    self.rhs_x_bar = rhs.x
    for sign, n_b, b_idx, z_b_inv, s_b, rhs_z_b, rhs_s_b, mask in (
      (-1.0, data.n_x_l, data.x_l_idx, self.m_z_bl_inv, self.m_s_bl, rhs.z_bl, rhs.s_bl, data.x_l_mask),
      (1.0, data.n_x_u, data.x_u_idx, self.m_z_bu_inv, self.m_s_bu, rhs.z_bu, rhs.s_bu, data.x_u_mask),
    ):
      if n_b > 0:
        idx = index(b_idx[:n_b])
        z_inv, s, rz, rs = z_b_inv[:n_b], s_b[:n_b], rhs_z_b[:n_b], rhs_s_b[:n_b]
        term = gather(data.x_b_scaling, idx) * (rz - z_inv * rs) / (s * z_inv + self.m_delta)
        if mask is not None:
          term = term * mask
        self.rhs_x_bar = index_set(self.rhs_x_bar, idx, gather(self.rhs_x_bar, idx) + sign * term)

    lhs.x, lhs.y, self.work_z = kkt_solver.solve(data, self.rhs_x_bar, rhs.y, self.rhs_z_bar)

    operands = (
      {"lhs_x": lhs.x, "lhs_y": lhs.y, "lhs_z": self.work_z},
      {
        "rhs_x_bar": self.rhs_x_bar,
        "rhs_y": rhs.y,
        "rhs_z_bar": self.rhs_z_bar,
        "P_utri": data.P_utri,
        **({"AT": data.AT} if data.p > 0 else {}),
        **({"GT": data.GT} if data.m > 0 else {}),
        "P_diag": self.P_diag,
      },
      {
        "m_x_reg": self.m_x_reg,
        "m_z_reg": self.m_z_reg,
        "m_delta": self.m_delta,
        **{f"kkt_{name}": getattr(kkt_solver, name) for name in kkt_solver.solve_fields},
      },
    )
    names = [list(group) for group in operands]
    operand_args, operand_values = declare(operands)
    outputs = Tup.of(
      Annotated[AnyTensor, lhs.x.type, "x"],
      Annotated[AnyTensor, lhs.y.type, "y"],
      Annotated[AnyTensor, self.work_z.type, "z"],
      Annotated[DenseTensor, TensorType((), BOOL), "allFinite"],
    )
    check_finite = Function.build(lambda tree: _check_finite(named(names, tree)), (operand_args,), outputs, "solve_check_finite")
    refine = Function.build(lambda tree: _refine(named(names, tree), data, settings, self, kkt_solver), (operand_args,), outputs, "solve_refine")
    lhs.x, lhs.y, self.work_z, allFinite = sc_cond(self.use_iterative_refinement, (check_finite, refine), operand_values)
    lhs_z = self.work_z

    h_l, h_u = data.h_l_idx, data.h_u_idx
    both, l_only, u_only = (np.intersect1d(h_l, h_u), np.setdiff1d(h_l, h_u), np.setdiff1d(h_u, h_l))
    lhs.z_l, lhs.z_u, lhs.s_l, lhs.s_u = zeros(data.n_h_l), zeros(data.n_h_u), zeros(data.n_h_l), zeros(data.n_h_u)
    if len(both) > 0:
      i, i_l, i_u = index(both), index(np.searchsorted(h_l, both)), index(np.searchsorted(h_u, both))
      z_reg, l_z = gather(self.m_z_reg, i), gather(lhs_z, i)
      z_l_inv, s_l, rhs_z_l, rhs_s_l = (gather(v, i_l) for v in (self.m_z_l_inv, self.m_s_l, rhs.z_l, rhs.s_l))
      z_u_inv, s_u, rhs_z_u, rhs_s_u = (gather(v, i_u) for v in (self.m_z_u_inv, self.m_s_u, rhs.z_u, rhs.s_u))
      rz_l_bar = rhs_z_l - z_l_inv * rhs_s_l
      W_l_inv = 1.0 / (z_l_inv * s_l + self.m_delta)
      rz_u_bar = rhs_z_u - z_u_inv * rhs_s_u
      W_u_inv = 1.0 / (z_u_inv * s_u + self.m_delta)
      if data.h_l_mask is not None:
        W_l_inv = W_l_inv * gather(data.h_l_mask, i_l)
      if data.h_u_mask is not None:
        W_u_inv = W_u_inv * gather(data.h_u_mask, i_u)
      r_sum = W_l_inv * W_u_inv * (rz_l_bar + rz_u_bar)
      z_l = -z_reg * (r_sum + W_l_inv * l_z)
      z_u = -z_reg * (r_sum - W_u_inv * l_z)
      if data.h_l_mask is not None:
        ml = gather(data.h_l_mask, i_l)
        z_l = ml * z_l
        sl_val = ml * (z_l_inv * (rhs_s_l - s_l * z_l))
      else:
        sl_val = z_l_inv * (rhs_s_l - s_l * z_l)
      if data.h_u_mask is not None:
        mu_ = gather(data.h_u_mask, i_u)
        z_u = mu_ * z_u
        su_val = mu_ * (z_u_inv * (rhs_s_u - s_u * z_u))
      else:
        su_val = z_u_inv * (rhs_s_u - s_u * z_u)
      lhs.z_l = index_set(lhs.z_l, i_l, z_l)
      lhs.z_u = index_set(lhs.z_u, i_u, z_u)
      lhs.s_l = index_set(lhs.s_l, i_l, sl_val)
      lhs.s_u = index_set(lhs.s_u, i_u, su_val)
    if len(l_only) > 0:
      i_l = index(np.searchsorted(h_l, l_only))
      z_l = -gather(lhs_z, index(l_only))
      if data.h_l_mask is not None:
        ml = gather(data.h_l_mask, i_l)
        z_l = ml * z_l
        sl_val = ml * (gather(self.m_z_l_inv, i_l) * (gather(rhs.s_l, i_l) - gather(self.m_s_l, i_l) * z_l))
      else:
        sl_val = gather(self.m_z_l_inv, i_l) * (gather(rhs.s_l, i_l) - gather(self.m_s_l, i_l) * z_l)
      lhs.z_l = index_set(lhs.z_l, i_l, z_l)
      lhs.s_l = index_set(lhs.s_l, i_l, sl_val)
    if len(u_only) > 0:
      i_u = index(np.searchsorted(h_u, u_only))
      z_u = gather(lhs_z, index(u_only))
      if data.h_u_mask is not None:
        mu_ = gather(data.h_u_mask, i_u)
        z_u = mu_ * z_u
        su_val = mu_ * (gather(self.m_z_u_inv, i_u) * (gather(rhs.s_u, i_u) - gather(self.m_s_u, i_u) * z_u))
      else:
        su_val = gather(self.m_z_u_inv, i_u) * (gather(rhs.s_u, i_u) - gather(self.m_s_u, i_u) * z_u)
      lhs.z_u = index_set(lhs.z_u, i_u, z_u)
      lhs.s_u = index_set(lhs.s_u, i_u, su_val)

    if data.n_x_l > 0:
      n_b, idx = data.n_x_l, index(data.x_l_idx[: data.n_x_l])
      z_inv, s, rz, rs = self.m_z_bl_inv[:n_b], self.m_s_bl[:n_b], rhs.z_bl[:n_b], rhs.s_bl[:n_b]
      z_bl = (-gather(data.x_b_scaling, idx) * gather(lhs.x, idx) - rz + z_inv * rs) / (s * z_inv + self.m_delta)
      s_bl = z_inv * (rs - s * z_bl)
      if data.x_l_mask is not None:
        z_bl, s_bl = data.x_l_mask * z_bl, data.x_l_mask * s_bl
      lhs.z_bl = set_head(lhs.z_bl, z_bl, n_b)
      lhs.s_bl = set_head(lhs.s_bl, s_bl, n_b)
    if data.n_x_u > 0:
      n_b, idx = data.n_x_u, index(data.x_u_idx[: data.n_x_u])
      z_inv, s, rz, rs = self.m_z_bu_inv[:n_b], self.m_s_bu[:n_b], rhs.z_bu[:n_b], rhs.s_bu[:n_b]
      z_bu = (gather(data.x_b_scaling, idx) * gather(lhs.x, idx) - rz + z_inv * rs) / (s * z_inv + self.m_delta)
      s_bu = z_inv * (rs - s * z_bu)
      if data.x_u_mask is not None:
        z_bu, s_bu = data.x_u_mask * z_bu, data.x_u_mask * s_bu
      lhs.z_bu = set_head(lhs.z_bu, z_bu, n_b)
      lhs.s_bu = set_head(lhs.s_bu, s_bu, n_b)

    return allFinite

  def mul_condensed_kkt(self, data: QPProblem, kkt_solver: KKT, lhs_x: Expr, lhs_y: Expr, lhs_z: Expr) -> tuple[Expr, Expr, Expr]:
    rhs_x = kkt_solver.eval_P_x(data, 1.0, lhs_x)
    rhs_x = rhs_x + self.m_x_reg * lhs_x
    rhs_y, work_x = kkt_solver.eval_A_xn_and_AT_xt(data, 1.0, 1.0, lhs_x, lhs_y)
    rhs_x = rhs_x + work_x
    rhs_y = rhs_y - self.m_delta * lhs_y
    rhs_z, work_x = kkt_solver.eval_G_xn_and_GT_xt(data, 1.0, 1.0, lhs_x, lhs_z)
    rhs_x = rhs_x + work_x
    rhs_z = rhs_z - self.m_z_reg * lhs_z
    return rhs_x, rhs_y, rhs_z

  def get_refine_error(
    self, data: QPProblem, kkt_solver: KKT, lhs_x: Expr, lhs_y: Expr, lhs_z: Expr, rhs_x: Expr, rhs_y: Expr, rhs_z: Expr
  ) -> tuple[tuple[Expr, Expr, Expr], Expr]:
    Kx, Ky, Kz = self.mul_condensed_kkt(data, kkt_solver, lhs_x, lhs_y, lhs_z)
    err_x, err_y, err_z = rhs_x - Kx, rhs_y - Ky, rhs_z - Kz
    return (err_x, err_y, err_z), maximum(maximum(inf_norm(err_x), inf_norm(err_y)), inf_norm(err_z))

  def extract_P_diag(self, data: QPProblem) -> None:
    self.P_diag = data.P_diagonal()

  def update_data(self, data: QPProblem, options: KKTUpdateOptions, kkt_solver: KKT) -> None:
    if options & KKTUpdateOptions.KKT_UPDATE_P:
      self.extract_P_diag(data)
    kkt_solver.update_data(data, options)


_RHS_NAMES = ("rhs_x_bar", "rhs_y", "rhs_z_bar", "P_utri", "AT", "GT", "P_diag")
_SYSTEM_NAMES = ("m_x_reg", "m_z_reg", "m_delta")


def _copies(values: dict[str, Expr], data: QPProblem, system: KKTSystem, kkt_solver: KKT) -> tuple[QPProblem, KKTSystem, KKT]:
  data = with_values(data, **{name: values[name] for name in ("P_utri", "AT", "GT") if name in values})
  system = with_values(system, P_diag=values["P_diag"], m_x_reg=values["m_x_reg"], m_z_reg=values["m_z_reg"], m_delta=values["m_delta"])
  kkt_solver = with_values(kkt_solver, **{name: values[f"kkt_{name}"] for name in kkt_solver.solve_fields})
  return data, system, kkt_solver


def _check_finite(values: dict[str, Expr]) -> tuple[Expr, Expr, Expr, Expr]:
  lhs_x, lhs_y, lhs_z = values["lhs_x"], values["lhs_y"], values["lhs_z"]
  return lhs_x, lhs_y, lhs_z, all_finite(lhs_x, lhs_y, lhs_z)


def _refine(values: dict[str, Expr], data: QPProblem, settings: QPSettings, system: KKTSystem, kkt_solver: KKT) -> tuple[Expr, Expr, Expr, Expr]:
  data, system, kkt_solver = _copies(values, data, system, kkt_solver)
  lhs_x, lhs_y, lhs_z = values["lhs_x"], values["lhs_y"], values["lhs_z"]
  rhs_x_bar, rhs_y, rhs_z_bar = values["rhs_x_bar"], values["rhs_y"], values["rhs_z_bar"]

  rhs_norm = maximum(maximum(inf_norm(rhs_x_bar), inf_norm(rhs_y)), inf_norm(rhs_z_bar))
  (err_x, err_y, err_z), refine_error = system.get_refine_error(data, kkt_solver, lhs_x, lhs_y, lhs_z, rhs_x_bar, rhs_y, rhs_z_bar)

  carry = (
    {"x": lhs_x, "y": lhs_y, "z": lhs_z},
    {"err_x": err_x, "err_y": err_y, "err_z": err_z, "refine_error": refine_error, "stop": ~all_finite(err_x, err_y, err_z)},
  )
  params = (
    {**{name: values[name] for name in _RHS_NAMES if name in values}, "rhs_norm": rhs_norm},
    {name: values[name] for name in (*_SYSTEM_NAMES, *(f"kkt_{name}" for name in kkt_solver.solve_fields))},
  )
  carry_names, params_names = [list(group) for group in carry], [list(group) for group in params]
  carry_args, carry_values = declare(carry)
  params_args, params_values = declare(params)
  not_refined = Function.build(
    lambda carry_t, params_t: _not_refined(named(carry_names, carry_t), named(params_names, params_t), settings),
    (carry_args, params_args),
    Annotated[DenseTensor, TensorType((), BOOL), "go"],
    "not_refined",
  )
  refine_step = Function.build(
    lambda carry_t, params_t: nested(
      carry_names, _refine_step(named(carry_names, carry_t), named(params_names, params_t), data, settings, system, kkt_solver)
    ),
    (carry_args, params_args),
    carry_args,
    "refine_step",
  )
  (carry_values,), _ = sc_while_loop(
    not_refined, refine_step, (carry_values,), max_iter=settings.iterative_refinement_max_iter, params=(params_values,)
  )

  final = named(carry_names, carry_values)
  return final["x"], final["y"], final["z"], all_finite(final["err_x"], final["err_y"], final["err_z"])


def _not_refined(carry: dict[str, Expr], params: dict[str, Expr], settings: QPSettings) -> Expr:
  return ~carry["stop"] & (carry["refine_error"] > settings.iterative_refinement_eps_abs + settings.iterative_refinement_eps_rel * params["rhs_norm"])


def _refine_step(
  carry: dict[str, Expr], params: dict[str, Expr], data: QPProblem, settings: QPSettings, system: KKTSystem, kkt_solver: KKT
) -> dict[str, Expr]:
  data, system, kkt_solver = _copies(params, data, system, kkt_solver)
  x, y, z = carry["x"], carry["y"], carry["z"]
  prev_refine_error = carry["refine_error"]
  ref_lhs_x, ref_lhs_y, ref_lhs_z = kkt_solver.solve(data, carry["err_x"], carry["err_y"], carry["err_z"])
  ref_lhs_x, ref_lhs_y, ref_lhs_z = ref_lhs_x + x, ref_lhs_y + y, ref_lhs_z + z
  (err_x, err_y, err_z), refine_error = system.get_refine_error(
    data, kkt_solver, ref_lhs_x, ref_lhs_y, ref_lhs_z, params["rhs_x_bar"], params["rhs_y"], params["rhs_z_bar"]
  )
  improvement_rate = prev_refine_error / refine_error
  too_slow = improvement_rate < settings.iterative_refinement_min_improvement_rate
  keep = ~too_slow | (improvement_rate > 1.0)
  x, y, z = where(keep, ref_lhs_x, x), where(keep, ref_lhs_y, y), where(keep, ref_lhs_z, z)
  stop = too_slow | ~all_finite(err_x, err_y, err_z)
  return {"x": x, "y": y, "z": z, "err_x": err_x, "err_y": err_y, "err_z": err_z, "refine_error": refine_error, "stop": stop}
