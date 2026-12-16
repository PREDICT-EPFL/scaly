"""PIQP 0.7.0's ``KKTSystem`` (``kkt_system.hpp``): the KKT system's scalings and work vectors, the same for every backend."""

from __future__ import annotations

from typing import Annotated
from dataclasses import dataclass

import numpy as np

import scaly as sc

from .data import Problem
from .kkt import KKT, KKTUpdateOptions
from .settings import Settings
from .utils import BOOL, all_finite, const_bool, declare, index, inf_norm, named, nested, set_head, unset, with_values, zeros
from .variables import Variables


@dataclass
class KKTSystem:
  """PIQP's ``KKTSystem``."""

  m_delta: sc.Expr = unset()

  P_diag: sc.Expr = unset()

  m_s_l: sc.Expr = unset()
  m_s_u: sc.Expr = unset()
  m_s_bl: sc.Expr = unset()
  m_s_bu: sc.Expr = unset()
  m_z_l_inv: sc.Expr = unset()
  m_z_u_inv: sc.Expr = unset()
  m_z_bl_inv: sc.Expr = unset()
  m_z_bu_inv: sc.Expr = unset()

  m_x_reg: sc.Expr = unset()
  m_z_reg: sc.Expr = unset()

  rhs_x_bar: sc.Expr = unset()
  rhs_z_bar: sc.Expr = unset()

  # working variables
  work_z: sc.Expr = unset()

  use_iterative_refinement: sc.Expr | bool = False  # a value of the generated code once a factorization ran

  def init(self, data: Problem) -> None:
    """PIQP's ``init`` without ``init_kkt_solver``, which setup does by building the backend's ``KKT``."""
    # PIQP leaves these unset until update_scalings_and_factor writes them. The factorization loop
    # in solve carries them, so they need a starting value; it is never read.
    self.m_delta = sc.const(0.0)
    self.use_iterative_refinement = const_bool(False)

    self.P_diag = zeros(data.n)

    # only the finite bounds, as in Variables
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
    data: Problem,
    settings: Settings,
    iterative_refinement: sc.Expr,
    rho: sc.Expr,
    delta: sc.Expr,
    vars: Variables,
    kkt_solver: KKT,
  ) -> sc.Expr:
    """PIQP's ``update_scalings_and_factor``: the condensed scalings ``x_reg`` and ``z_reg`` of the current iterate, then the factorization.

    ``kkt_solver`` is PIQP's ``kkt_solver`` member. Returns whether the factorization succeeded.
    """
    # PIQP's m_z_reg_iter_ref is work_z's memory: z_reg with the static regularization
    self.m_delta = delta
    self.m_s_l = vars.s_l
    self.m_s_u = vars.s_u
    self.m_s_bl = set_head(self.m_s_bl, vars.s_bl, data.n_x_l)
    self.m_s_bu = set_head(self.m_s_bu, vars.s_bu, data.n_x_u)
    self.m_z_l_inv = 1.0 / vars.z_l
    self.m_z_u_inv = 1.0 / vars.z_u
    self.m_z_bl_inv = set_head(self.m_z_bl_inv, 1.0 / vars.z_bl, data.n_x_l)
    self.m_z_bu_inv = set_head(self.m_z_bu_inv, 1.0 / vars.z_bu, data.n_x_u)

    # x_reg: rho, plus each finite box bound's x_b_scaling^2 / (s / z + delta) on its variable
    self.m_x_reg = sc.const(np.zeros(data.n)) + rho
    for n_b, b_idx, z_b_inv, s_b in (
      (data.n_x_l, data.x_l_idx, self.m_z_bl_inv, self.m_s_bl),
      (data.n_x_u, data.x_u_idx, self.m_z_bu_inv, self.m_s_bu),
    ):
      if n_b > 0:
        idx, head = index(b_idx[:n_b]), index(np.arange(n_b))
        x_b_scaling = sc.gather(data.x_b_scaling, idx)
        term = x_b_scaling * x_b_scaling / (sc.gather(z_b_inv, head) * sc.gather(s_b, head) + self.m_delta)
        self.m_x_reg = sc.index_set(self.m_x_reg, idx, sc.gather(self.m_x_reg, idx) + term)

    # z_reg: one over the sum of 1 / (s / z + delta) of each finite bound on a row of G. Every row
    # has one, since setup gives the rows with neither the bounds -1 and 1.
    self.m_z_reg = zeros(data.m)
    for h_idx, z_h_inv, s_h in ((data.h_l_idx, self.m_z_l_inv, self.m_s_l), (data.h_u_idx, self.m_z_u_inv, self.m_s_u)):
      if len(h_idx) > 0:
        idx = index(h_idx)
        term = 1.0 / (z_h_inv * s_h + delta)
        self.m_z_reg = sc.index_set(self.m_z_reg, idx, sc.gather(self.m_z_reg, idx) + term)
    self.m_z_reg = 1.0 / self.m_z_reg
    m_z_reg_iter_ref = self.m_z_reg

    # with iterative refinement, a static regularization on the whole diagonal, which the
    # refinement then corrects for
    max_diag = sc.maximum(inf_norm(self.P_diag + self.m_x_reg), inf_norm(m_z_reg_iter_ref))
    reg = settings.iterative_refinement_static_regularization_eps + settings.iterative_refinement_static_regularization_rel * max_diag
    delta_reg = sc.where(iterative_refinement, delta + reg, delta)
    self.m_x_reg = sc.where(iterative_refinement, self.m_x_reg + reg, self.m_x_reg)
    m_z_reg_iter_ref = sc.where(iterative_refinement, m_z_reg_iter_ref + reg, m_z_reg_iter_ref)
    self.work_z = m_z_reg_iter_ref

    self.use_iterative_refinement = iterative_refinement
    return kkt_solver.update_scalings_and_factor(data, delta_reg, self.m_x_reg, m_z_reg_iter_ref)

  def solve(self, data: Problem, settings: Settings, rhs: Variables, lhs: Variables, kkt_solver: KKT) -> sc.Expr:
    """PIQP's ``solve``: the step ``lhs`` for the right-hand side ``rhs``, and whether it is finite.

    ``kkt_solver`` is PIQP's ``kkt_solver`` member. ``work_z`` holds PIQP's ``lhs_z``.
    """
    # rhs_z_bar: on each row of G, the scaled residuals of its finite bounds
    self.rhs_z_bar = zeros(data.m)
    for sign, h_idx, z_inv, s, rz, rs in (
      (-1.0, data.h_l_idx, self.m_z_l_inv, self.m_s_l, rhs.z_l, rhs.s_l),
      (1.0, data.h_u_idx, self.m_z_u_inv, self.m_s_u, rhs.z_u, rhs.s_u),
    ):
      if len(h_idx) > 0:
        idx = index(h_idx)
        term = 1.0 / (z_inv * s + self.m_delta) * (rz - z_inv * rs)
        self.rhs_z_bar = sc.index_set(self.rhs_z_bar, idx, sc.gather(self.rhs_z_bar, idx) + sign * term)
    self.rhs_z_bar = self.rhs_z_bar * self.m_z_reg

    # rhs_x_bar: rhs.x plus the scaled residuals of each finite box bound on its variable; the box
    # bounds' vectors are stored in the head
    self.rhs_x_bar = rhs.x
    for sign, n_b, b_idx, z_b_inv, s_b, rhs_z_b, rhs_s_b in (
      (-1.0, data.n_x_l, data.x_l_idx, self.m_z_bl_inv, self.m_s_bl, rhs.z_bl, rhs.s_bl),
      (1.0, data.n_x_u, data.x_u_idx, self.m_z_bu_inv, self.m_s_bu, rhs.z_bu, rhs.s_bu),
    ):
      if n_b > 0:
        idx = index(b_idx[:n_b])
        z_inv, s, rz, rs = z_b_inv[:n_b], s_b[:n_b], rhs_z_b[:n_b], rhs_s_b[:n_b]
        term = sc.gather(data.x_b_scaling, idx) * (rz - z_inv * rs) / (s * z_inv + self.m_delta)
        self.rhs_x_bar = sc.index_set(self.rhs_x_bar, idx, sc.gather(self.rhs_x_bar, idx) + sign * term)

    lhs.x, lhs.y, self.work_z = kkt_solver.solve(data, self.rhs_x_bar, rhs.y, self.rhs_z_bar)

    # if use_iterative_refinement: refine lhs, else: check it is finite. sc.cond runs only the
    # selected branch; both see only their operands. A matrix with no columns is left out, and the
    # KKT solver's fields are its solve_fields.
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
    # allFinite is a boolean variable to warn if any lhs is not a finite number
    outputs = sc.Tup.of(
      Annotated[sc.AnyTensor, lhs.x.type, "x"],
      Annotated[sc.AnyTensor, lhs.y.type, "y"],
      Annotated[sc.AnyTensor, self.work_z.type, "z"],
      Annotated[sc.DenseTensor, sc.TensorType((), BOOL), "allFinite"],
    )
    check_finite = sc.Function.build(lambda tree: _check_finite(named(names, tree)), (operand_args,), outputs, "solve_check_finite")
    refine = sc.Function.build(lambda tree: _refine(named(names, tree), data, settings, self, kkt_solver), (operand_args,), outputs, "solve_refine")
    lhs.x, lhs.y, self.work_z, allFinite = sc.cond(self.use_iterative_refinement, (check_finite, refine), operand_values)
    lhs_z = self.work_z

    # dual recovery: z and s of each row of G from lhs_z, by which of its bounds are finite (every
    # row has at least one, see setup)
    h_l, h_u = data.h_l_idx, data.h_u_idx
    both, l_only, u_only = (np.intersect1d(h_l, h_u), np.setdiff1d(h_l, h_u), np.setdiff1d(h_u, h_l))
    lhs.z_l, lhs.z_u, lhs.s_l, lhs.s_u = zeros(data.n_h_l), zeros(data.n_h_u), zeros(data.n_h_l), zeros(data.n_h_u)
    if len(both) > 0:
      # where these rows are in each side's vectors
      i, i_l, i_u = index(both), index(np.searchsorted(h_l, both)), index(np.searchsorted(h_u, both))
      z_reg, l_z = sc.gather(self.m_z_reg, i), sc.gather(lhs_z, i)
      z_l_inv, s_l, rhs_z_l, rhs_s_l = (sc.gather(v, i_l) for v in (self.m_z_l_inv, self.m_s_l, rhs.z_l, rhs.s_l))
      z_u_inv, s_u, rhs_z_u, rhs_s_u = (sc.gather(v, i_u) for v in (self.m_z_u_inv, self.m_s_u, rhs.z_u, rhs.s_u))
      rz_l_bar = rhs_z_l - z_l_inv * rhs_s_l
      W_l_inv = 1.0 / (z_l_inv * s_l + self.m_delta)
      rz_u_bar = rhs_z_u - z_u_inv * rhs_s_u
      W_u_inv = 1.0 / (z_u_inv * s_u + self.m_delta)
      r_sum = W_l_inv * W_u_inv * (rz_l_bar + rz_u_bar)
      z_l = -z_reg * (r_sum + W_l_inv * l_z)
      z_u = -z_reg * (r_sum - W_u_inv * l_z)
      lhs.z_l = sc.index_set(lhs.z_l, i_l, z_l)
      lhs.z_u = sc.index_set(lhs.z_u, i_u, z_u)
      lhs.s_l = sc.index_set(lhs.s_l, i_l, z_l_inv * (rhs_s_l - s_l * z_l))
      lhs.s_u = sc.index_set(lhs.s_u, i_u, z_u_inv * (rhs_s_u - s_u * z_u))
    if len(l_only) > 0:
      i_l = index(np.searchsorted(h_l, l_only))
      z_l = -sc.gather(lhs_z, index(l_only))
      lhs.z_l = sc.index_set(lhs.z_l, i_l, z_l)
      lhs.s_l = sc.index_set(lhs.s_l, i_l, sc.gather(self.m_z_l_inv, i_l) * (sc.gather(rhs.s_l, i_l) - sc.gather(self.m_s_l, i_l) * z_l))
    if len(u_only) > 0:
      i_u = index(np.searchsorted(h_u, u_only))
      z_u = sc.gather(lhs_z, index(u_only))
      lhs.z_u = sc.index_set(lhs.z_u, i_u, z_u)
      lhs.s_u = sc.index_set(lhs.s_u, i_u, sc.gather(self.m_z_u_inv, i_u) * (sc.gather(rhs.s_u, i_u) - sc.gather(self.m_s_u, i_u) * z_u))

    # box dual recovery: the box bounds' vectors are stored in the head
    if data.n_x_l > 0:
      n_b, idx = data.n_x_l, index(data.x_l_idx[: data.n_x_l])
      z_inv, s, rz, rs = self.m_z_bl_inv[:n_b], self.m_s_bl[:n_b], rhs.z_bl[:n_b], rhs.s_bl[:n_b]
      z_bl = (-sc.gather(data.x_b_scaling, idx) * sc.gather(lhs.x, idx) - rz + z_inv * rs) / (s * z_inv + self.m_delta)
      lhs.z_bl = set_head(lhs.z_bl, z_bl, n_b)
      lhs.s_bl = set_head(lhs.s_bl, z_inv * (rs - s * z_bl), n_b)
    if data.n_x_u > 0:
      n_b, idx = data.n_x_u, index(data.x_u_idx[: data.n_x_u])
      z_inv, s, rz, rs = self.m_z_bu_inv[:n_b], self.m_s_bu[:n_b], rhs.z_bu[:n_b], rhs.s_bu[:n_b]
      z_bu = (sc.gather(data.x_b_scaling, idx) * sc.gather(lhs.x, idx) - rz + z_inv * rs) / (s * z_inv + self.m_delta)
      lhs.z_bu = set_head(lhs.z_bu, z_bu, n_b)
      lhs.s_bu = set_head(lhs.s_bu, z_inv * (rs - s * z_bu), n_b)

    return allFinite

  def mul_condensed_kkt(self, data: Problem, kkt_solver: KKT, lhs_x: sc.Expr, lhs_y: sc.Expr, lhs_z: sc.Expr) -> tuple[sc.Expr, sc.Expr, sc.Expr]:
    """PIQP's ``mul_condensed_kkt``: the condensed KKT matrix, regularized by ``m_x_reg``, ``m_delta`` and ``m_z_reg``, times ``lhs``.

    The products are the backend's own, ``kkt_solver.eval_*``, as PIQP's ``KKTSystem::eval_*`` forward
    them to its ``kkt_solver``.
    """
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
    self, data: Problem, kkt_solver: KKT, lhs_x: sc.Expr, lhs_y: sc.Expr, lhs_z: sc.Expr, rhs_x: sc.Expr, rhs_y: sc.Expr, rhs_z: sc.Expr
  ) -> tuple[tuple[sc.Expr, sc.Expr, sc.Expr], sc.Expr]:
    """PIQP's ``get_refine_error``: the residual ``(err_x, err_y, err_z)`` of ``lhs`` and its infinity norm."""
    Kx, Ky, Kz = self.mul_condensed_kkt(data, kkt_solver, lhs_x, lhs_y, lhs_z)
    err_x, err_y, err_z = rhs_x - Kx, rhs_y - Ky, rhs_z - Kz
    return (err_x, err_y, err_z), sc.maximum(sc.maximum(inf_norm(err_x), inf_norm(err_y)), inf_norm(err_z))

  def extract_P_diag(self, data: Problem) -> None:
    """PIQP's ``extract_P_diag``: the diagonal of ``P_utri``, read as the backend stores it."""
    self.P_diag = data.P_diagonal()

  def update_data(self, data: Problem, options: KKTUpdateOptions, kkt_solver: KKT) -> None:
    """PIQP's ``update_data``: after an update, the parts of the KKT system that depend on the matrices it changed."""
    # the diagonal of P changes with P's values, and a new scaling changes P even when the update left it out
    if options & KKTUpdateOptions.KKT_UPDATE_P:
      self.extract_P_diag(data)

    kkt_solver.update_data(data, options)


# The branches of the sc.cond in KKTSystem.solve and the refinement loop. They see only their
# arguments, given by name, so they run the methods on copies of the objects that hold them.

_RHS_NAMES = ("rhs_x_bar", "rhs_y", "rhs_z_bar", "P_utri", "AT", "GT", "P_diag")
_SYSTEM_NAMES = ("m_x_reg", "m_z_reg", "m_delta")


def _copies(values: dict[str, sc.Expr], data: Problem, system: KKTSystem, kkt_solver: KKT) -> tuple[Problem, KKTSystem, KKT]:
  """Copies of the data, the KKT system and the KKT solver that hold the values a branch or a loop step got."""
  data = with_values(data, **{name: values[name] for name in ("P_utri", "AT", "GT") if name in values})
  system = with_values(system, P_diag=values["P_diag"], m_x_reg=values["m_x_reg"], m_z_reg=values["m_z_reg"], m_delta=values["m_delta"])
  kkt_solver = with_values(kkt_solver, **{name: values[f"kkt_{name}"] for name in kkt_solver.solve_fields})
  return data, system, kkt_solver


def _check_finite(values: dict[str, sc.Expr]) -> tuple:
  """Without iterative refinement: ``lhs`` unchanged, and whether it is finite."""
  lhs_x, lhs_y, lhs_z = values["lhs_x"], values["lhs_y"], values["lhs_z"]
  return lhs_x, lhs_y, lhs_z, all_finite(lhs_x, lhs_y, lhs_z)


def _refine(values: dict[str, sc.Expr], data: Problem, settings: Settings, system: KKTSystem, kkt_solver: KKT) -> tuple:
  """PIQP's iterative refinement: correct ``lhs`` with solves of its residual until it is small or stops improving."""
  data, system, kkt_solver = _copies(values, data, system, kkt_solver)
  lhs_x, lhs_y, lhs_z = values["lhs_x"], values["lhs_y"], values["lhs_z"]
  rhs_x_bar, rhs_y, rhs_z_bar = values["rhs_x_bar"], values["rhs_y"], values["rhs_z_bar"]

  rhs_norm = sc.maximum(sc.maximum(inf_norm(rhs_x_bar), inf_norm(rhs_y)), inf_norm(rhs_z_bar))
  (err_x, err_y, err_z), refine_error = system.get_refine_error(data, kkt_solver, lhs_x, lhs_y, lhs_z, rhs_x_bar, rhs_y, rhs_z_bar)

  # The loop stops when the error is within the tolerance, stops improving or is not finite.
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
  not_refined = sc.Function.build(
    lambda carry, params: _not_refined(named(carry_names, carry), named(params_names, params), settings),
    (carry_args, params_args),
    Annotated[sc.DenseTensor, sc.TensorType((), BOOL), "go"],
    "not_refined",
  )
  refine_step = sc.Function.build(
    lambda carry, params: nested(
      carry_names, _refine_step(named(carry_names, carry), named(params_names, params), data, settings, system, kkt_solver)
    ),
    (carry_args, params_args),
    carry_args,
    "refine_step",
  )
  (carry_values,), _ = sc.while_loop(
    not_refined, refine_step, (carry_values,), max_iter=settings.iterative_refinement_max_iter, params=(params_values,)
  )

  final = named(carry_names, carry_values)
  return final["x"], final["y"], final["z"], all_finite(final["err_x"], final["err_y"], final["err_z"])


def _not_refined(carry: dict[str, sc.Expr], params: dict[str, sc.Expr], settings: Settings) -> sc.Expr:
  """The refinement loop's condition: go on while the error is above the tolerance and the last step did not stop it."""
  return ~carry["stop"] & (carry["refine_error"] > settings.iterative_refinement_eps_abs + settings.iterative_refinement_eps_rel * params["rhs_norm"])


def _refine_step(
  carry: dict[str, sc.Expr], params: dict[str, sc.Expr], data: Problem, settings: Settings, system: KKTSystem, kkt_solver: KKT
) -> dict[str, sc.Expr]:
  """One refinement step: solve for the residual, add the correction, keep it if it improved."""
  data, system, kkt_solver = _copies(params, data, system, kkt_solver)
  x, y, z = carry["x"], carry["y"], carry["z"]

  prev_refine_error = carry["refine_error"]
  ref_lhs_x, ref_lhs_y, ref_lhs_z = kkt_solver.solve(data, carry["err_x"], carry["err_y"], carry["err_z"])

  # use ref_lhs to store refined solution
  ref_lhs_x, ref_lhs_y, ref_lhs_z = ref_lhs_x + x, ref_lhs_y + y, ref_lhs_z + z
  (err_x, err_y, err_z), refine_error = system.get_refine_error(
    data, kkt_solver, ref_lhs_x, ref_lhs_y, ref_lhs_z, params["rhs_x_bar"], params["rhs_y"], params["rhs_z_bar"]
  )

  # PIQP swaps lhs and ref_lhs, except when the improvement is too slow and not an improvement
  improvement_rate = prev_refine_error / refine_error
  too_slow = improvement_rate < settings.iterative_refinement_min_improvement_rate
  keep = ~too_slow | (improvement_rate > 1.0)
  x, y, z = sc.where(keep, ref_lhs_x, x), sc.where(keep, ref_lhs_y, y), sc.where(keep, ref_lhs_z, z)
  stop = too_slow | ~all_finite(err_x, err_y, err_z)
  return {"x": x, "y": y, "z": z, "err_x": err_x, "err_y": err_y, "err_z": err_z, "refine_error": refine_error, "stop": stop}
