"""PIQP 0.7.0's ``KKTSystem`` (``kkt_system.hpp``) for the sparse solver: the KKT system's scalings and work vectors."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import scaly as sc

from .data import Problem
from .kkt import KKT, KKTUpdateOptions
from .settings import Settings
from .utils import BOOL, all_finite, const_bool, declare, index, inf_norm, set_head, with_values, zeros
from .variables import Variables


@dataclass
class KKTSystem:
  """PIQP's ``KKTSystem``."""

  m_rho: sc.Expr | None = None
  m_delta: sc.Expr | None = None

  P_diag: sc.Expr | None = None

  m_s_l: sc.Expr | None = None
  m_s_u: sc.Expr | None = None
  m_s_bl: sc.Expr | None = None
  m_s_bu: sc.Expr | None = None
  m_z_l_inv: sc.Expr | None = None
  m_z_u_inv: sc.Expr | None = None
  m_z_bl_inv: sc.Expr | None = None
  m_z_bu_inv: sc.Expr | None = None

  m_x_reg: sc.Expr | None = None
  m_z_reg: sc.Expr | None = None

  rhs_x_bar: sc.Expr | None = None
  rhs_z_bar: sc.Expr | None = None

  # working variables
  work_z: sc.Expr | None = None

  use_iterative_refinement: sc.Expr | bool = False  # a value of the generated code once a factorization ran

  def init(self, data: Problem) -> None:
    """PIQP's ``init`` without ``init_kkt_solver``: the sparse solver's factorization is generated, not chosen at setup."""
    # PIQP leaves these unset until update_scalings_and_factor writes them. The factorization loop
    # in solve carries them, so they need a starting value; it is never read.
    self.m_rho = sc.const(0.0)
    self.m_delta = sc.const(0.0)
    self.use_iterative_refinement = const_bool(False)

    self.P_diag = zeros(data.n)

    self.m_s_l = zeros(data.m)
    self.m_s_u = zeros(data.m)
    self.m_s_bl = zeros(data.n)
    self.m_s_bu = zeros(data.n)
    self.m_z_l_inv = zeros(data.m)
    self.m_z_u_inv = zeros(data.m)
    self.m_z_bl_inv = zeros(data.n)
    self.m_z_bu_inv = zeros(data.n)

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
    """PIQP's ``update_scalings_and_factor``: the condensed scalings ``x_reg`` and ``z_reg`` of the current iterate, then the numeric factorization.

    ``kkt_solver`` is PIQP's ``kkt_solver`` member. Returns whether the factorization succeeded.
    """
    # PIQP's m_z_reg_iter_ref is work_z's memory: z_reg with the static regularization
    self.m_rho = rho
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
    for n_h, h_idx, z_h_inv, s_h in ((data.n_h_l, data.h_l_idx, self.m_z_l_inv, self.m_s_l), (data.n_h_u, data.h_u_idx, self.m_z_u_inv, self.m_s_u)):
      if n_h > 0:
        idx = index(h_idx[:n_h])
        term = 1.0 / (sc.gather(z_h_inv, idx) * sc.gather(s_h, idx) + delta)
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
    return kkt_solver.factorize_numeric(data, delta_reg, self.m_x_reg, m_z_reg_iter_ref)

  def solve(self, data: Problem, settings: Settings, rhs: Variables, lhs: Variables, kkt_solver: KKT) -> sc.Expr:
    """PIQP's ``solve``: the step ``lhs`` for the right-hand side ``rhs``, and whether it is finite.

    ``kkt_solver`` is PIQP's ``kkt_solver`` member. ``work_z`` holds PIQP's ``lhs_z``.
    """
    # rhs_z_bar: on each row of G, the scaled residuals of its finite bounds
    self.rhs_z_bar = zeros(data.m)
    for sign, n_h, h_idx, z_h_inv, s_h, rhs_z_h, rhs_s_h in (
      (-1.0, data.n_h_l, data.h_l_idx, self.m_z_l_inv, self.m_s_l, rhs.z_l, rhs.s_l),
      (1.0, data.n_h_u, data.h_u_idx, self.m_z_u_inv, self.m_s_u, rhs.z_u, rhs.s_u),
    ):
      if n_h > 0:
        idx = index(h_idx[:n_h])
        z_inv, s, rz, rs = (sc.gather(v, idx) for v in (z_h_inv, s_h, rhs_z_h, rhs_s_h))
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
    # selected branch; both see only their operands.
    operands = (
      {"lhs_x": lhs.x, "lhs_y": lhs.y, "lhs_z": self.work_z},
      {"rhs_x_bar": self.rhs_x_bar, "rhs_y": rhs.y, "rhs_z_bar": self.rhs_z_bar, "P_utri": data.P_utri, "AT": data.AT, "GT": data.GT, "P_diag": self.P_diag},
      {
        "m_x_reg": self.m_x_reg,
        "m_z_reg": self.m_z_reg,
        "m_delta": self.m_delta,
        "LT": kkt_solver.LT,
        "D_inv": kkt_solver.D_inv,
        "m_z_reg_inv": kkt_solver.m_z_reg_inv,
        "kkt_m_delta": kkt_solver.m_delta,
      },
    )
    operand_args, operand_values = declare(operands)
    # allFinite is a boolean variable to warn if any lhs is not a finite number
    outputs = sc.group(sc.arg("x", lhs.x.type), sc.arg("y", lhs.y.type), sc.arg("z", self.work_z.type), sc.arg("allFinite", sc.TensorType((), BOOL)))
    check_finite = sc.function(operand_args, outputs=outputs, name="solve_check_finite")(_check_finite)
    refine = sc.function(operand_args, outputs=outputs, name="solve_refine")(lambda operands: _refine(operands, data, settings, self, kkt_solver))
    lhs.x, lhs.y, self.work_z, allFinite = sc.cond(self.use_iterative_refinement, (check_finite, refine), operand_values)
    lhs_z = self.work_z

    # dual recovery: z and s of each row of G from lhs_z, by which of its bounds are finite (every
    # row has at least one, see setup)
    h_l, h_u = data.h_l_idx[: data.n_h_l], data.h_u_idx[: data.n_h_u]
    both, l_only, u_only = (np.intersect1d(h_l, h_u), np.setdiff1d(h_l, h_u), np.setdiff1d(h_u, h_l))
    lhs.z_l, lhs.z_u, lhs.s_l, lhs.s_u = zeros(data.m), zeros(data.m), zeros(data.m), zeros(data.m)
    if len(both) > 0:
      i = index(both)
      z_l_inv, s_l, z_u_inv, s_u, z_reg, l_z = (sc.gather(v, i) for v in (self.m_z_l_inv, self.m_s_l, self.m_z_u_inv, self.m_s_u, self.m_z_reg, lhs_z))
      rhs_z_l, rhs_s_l, rhs_z_u, rhs_s_u = (sc.gather(v, i) for v in (rhs.z_l, rhs.s_l, rhs.z_u, rhs.s_u))
      rz_l_bar = rhs_z_l - z_l_inv * rhs_s_l
      W_l_inv = 1.0 / (z_l_inv * s_l + self.m_delta)
      rz_u_bar = rhs_z_u - z_u_inv * rhs_s_u
      W_u_inv = 1.0 / (z_u_inv * s_u + self.m_delta)
      r_sum = W_l_inv * W_u_inv * (rz_l_bar + rz_u_bar)
      z_l = -z_reg * (r_sum + W_l_inv * l_z)
      z_u = -z_reg * (r_sum - W_u_inv * l_z)
      lhs.z_l = sc.index_set(lhs.z_l, i, z_l)
      lhs.z_u = sc.index_set(lhs.z_u, i, z_u)
      lhs.s_l = sc.index_set(lhs.s_l, i, z_l_inv * (rhs_s_l - s_l * z_l))
      lhs.s_u = sc.index_set(lhs.s_u, i, z_u_inv * (rhs_s_u - s_u * z_u))
    if len(l_only) > 0:
      i = index(l_only)
      z_l = -sc.gather(lhs_z, i)
      lhs.z_l = sc.index_set(lhs.z_l, i, z_l)
      lhs.s_l = sc.index_set(lhs.s_l, i, sc.gather(self.m_z_l_inv, i) * (sc.gather(rhs.s_l, i) - sc.gather(self.m_s_l, i) * z_l))
    if len(u_only) > 0:
      i = index(u_only)
      z_u = sc.gather(lhs_z, i)
      lhs.z_u = sc.index_set(lhs.z_u, i, z_u)
      lhs.s_u = sc.index_set(lhs.s_u, i, sc.gather(self.m_z_u_inv, i) * (sc.gather(rhs.s_u, i) - sc.gather(self.m_s_u, i) * z_u))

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

  def mul_condensed_kkt(self, data: Problem, lhs_x: sc.Expr, lhs_y: sc.Expr, lhs_z: sc.Expr) -> tuple[sc.Expr, sc.Expr, sc.Expr]:
    """PIQP's ``mul_condensed_kkt``: the condensed KKT matrix, regularized by ``m_x_reg``, ``m_delta`` and ``m_z_reg``, times ``lhs``."""
    # P from its upper triangle: P_utri x + P_utri^T x counts the diagonal twice
    rhs_x = data.P_utri @ lhs_x + data.P_utri.T @ lhs_x - self.P_diag * lhs_x + self.m_x_reg * lhs_x
    rhs_y, rhs_z = zeros(data.p), zeros(data.m)
    if data.p > 0:
      rhs_y = data.AT.T @ lhs_x - self.m_delta * lhs_y
      rhs_x = rhs_x + data.AT @ lhs_y
    if data.m > 0:
      rhs_z = data.GT.T @ lhs_x - self.m_z_reg * lhs_z
      rhs_x = rhs_x + data.GT @ lhs_z
    return rhs_x, rhs_y, rhs_z

  def get_refine_error(
    self, data: Problem, lhs_x: sc.Expr, lhs_y: sc.Expr, lhs_z: sc.Expr, rhs_x: sc.Expr, rhs_y: sc.Expr, rhs_z: sc.Expr
  ) -> tuple[tuple[sc.Expr, sc.Expr, sc.Expr], sc.Expr]:
    """PIQP's ``get_refine_error``: the residual ``(err_x, err_y, err_z)`` of ``lhs`` and its infinity norm."""
    Kx, Ky, Kz = self.mul_condensed_kkt(data, lhs_x, lhs_y, lhs_z)
    err_x, err_y, err_z = rhs_x - Kx, rhs_y - Ky, rhs_z - Kz
    return (err_x, err_y, err_z), sc.maximum(sc.maximum(inf_norm(err_x), inf_norm(err_y)), inf_norm(err_z))

  def extract_P_diag(self, data: Problem) -> None:
    """PIQP's sparse ``extract_P_diag``: copy the stored diagonal entries of ``P_utri`` into ``P_diag``.

    PIQP walks every stored entry and keeps those with row equal to column. Here the pattern is
    fixed when the solver is generated, so the positions of the diagonal entries are found then,
    and the generated code copies only those values. A diagonal entry ``P_utri`` does not store
    stays zero.
    """
    rows, cols = np.asarray(data.P_utri.type.pattern.rows), np.asarray(data.P_utri.type.pattern.cols)
    on_diagonal = np.flatnonzero(rows == cols)
    if len(on_diagonal) > 0:
      self.P_diag = sc.index_set(self.P_diag, index(cols[on_diagonal]), sc.gather(data.P_utri.values(), index(on_diagonal)))

  def update_data(self, data: Problem, options: KKTUpdateOptions, kkt_solver: KKT) -> None:
    """PIQP's ``update_data``: after an update, the parts of the KKT system that depend on the matrices it changed."""
    # the diagonal of P changes with P's values, and a new scaling changes P even when the update left it out
    if options & KKTUpdateOptions.KKT_UPDATE_P:
      self.extract_P_diag(data)

    kkt_solver.update_data(data, options)


# The branches of the sc.cond in KKTSystem.solve and the refinement loop. They see only their
# arguments, so they run the methods on copies of the objects that hold them.


def _check_finite(operands: tuple) -> tuple:
  """Without iterative refinement: ``lhs`` unchanged, and whether it is finite."""
  (lhs_x, lhs_y, lhs_z), _, _ = operands
  return lhs_x, lhs_y, lhs_z, all_finite(lhs_x, lhs_y, lhs_z)


def _refine(operands: tuple, data: Problem, settings: Settings, system: KKTSystem, kkt_solver: KKT) -> tuple:
  """PIQP's iterative refinement: correct ``lhs`` with solves of its residual until it is small or stops improving."""
  (lhs_x, lhs_y, lhs_z), rhs_group, kkt_group = operands
  (rhs_x_bar, rhs_y, rhs_z_bar, P_utri, AT, GT, P_diag), (m_x_reg, m_z_reg, m_delta, LT, D_inv, m_z_reg_inv, kkt_m_delta) = rhs_group, kkt_group
  data = with_values(data, P_utri=P_utri, AT=AT, GT=GT)
  system = with_values(system, P_diag=P_diag, m_x_reg=m_x_reg, m_z_reg=m_z_reg, m_delta=m_delta)
  kkt_solver = with_values(kkt_solver, LT=LT, D_inv=D_inv, m_z_reg_inv=m_z_reg_inv, m_delta=kkt_m_delta)

  rhs_norm = sc.maximum(sc.maximum(inf_norm(rhs_x_bar), inf_norm(rhs_y)), inf_norm(rhs_z_bar))
  (err_x, err_y, err_z), refine_error = system.get_refine_error(data, lhs_x, lhs_y, lhs_z, rhs_x_bar, rhs_y, rhs_z_bar)

  # The loop stops when the error is within the tolerance, stops improving or is not finite.
  carry = (
    {"x": lhs_x, "y": lhs_y, "z": lhs_z},
    {"err_x": err_x, "err_y": err_y, "err_z": err_z, "refine_error": refine_error, "stop": ~all_finite(err_x, err_y, err_z)},
  )
  rhs_names = ("rhs_x_bar", "rhs_y", "rhs_z_bar", "P_utri", "AT", "GT", "P_diag")
  kkt_names = ("m_x_reg", "m_z_reg", "m_delta", "LT", "D_inv", "m_z_reg_inv", "kkt_m_delta")
  params = ({**dict(zip(rhs_names, rhs_group, strict=True)), "rhs_norm": rhs_norm}, dict(zip(kkt_names, kkt_group, strict=True)))
  carry_args, carry_values = declare(carry)
  params_args, params_values = declare(params)
  not_refined = sc.function(carry_args, params_args, outputs=sc.arg("go", sc.TensorType((), BOOL)), name="not_refined")(
    lambda carry, params: _not_refined(carry, params, settings)
  )
  refine_step = sc.function(carry_args, params_args, outputs=carry_args, name="refine_step")(
    lambda carry, params: _refine_step(carry, params, data, settings, system, kkt_solver)
  )
  (carry_values,), _ = sc.while_loop(not_refined, refine_step, (carry_values,), max_iter=settings.iterative_refinement_max_iter, params=(params_values,))

  (lhs_x, lhs_y, lhs_z), (err_x, err_y, err_z, _, _) = carry_values
  return lhs_x, lhs_y, lhs_z, all_finite(err_x, err_y, err_z)


def _not_refined(carry: tuple, params: tuple, settings: Settings) -> sc.Expr:
  """The refinement loop's condition: go on while the error is above the tolerance and the last step did not stop it."""
  _, (_, _, _, refine_error, stop) = carry
  rhs_norm = params[0][7]
  return ~stop & (refine_error > settings.iterative_refinement_eps_abs + settings.iterative_refinement_eps_rel * rhs_norm)


def _refine_step(carry: tuple, params: tuple, data: Problem, settings: Settings, system: KKTSystem, kkt_solver: KKT) -> tuple:
  """One refinement step: solve for the residual, add the correction, keep it if it improved."""
  (x, y, z), (err_x, err_y, err_z, refine_error, _) = carry
  (rhs_x_bar, rhs_y, rhs_z_bar, P_utri, AT, GT, P_diag, _), (m_x_reg, m_z_reg, m_delta, LT, D_inv, m_z_reg_inv, kkt_m_delta) = params
  data = with_values(data, P_utri=P_utri, AT=AT, GT=GT)
  system = with_values(system, P_diag=P_diag, m_x_reg=m_x_reg, m_z_reg=m_z_reg, m_delta=m_delta)
  kkt_solver = with_values(kkt_solver, LT=LT, D_inv=D_inv, m_z_reg_inv=m_z_reg_inv, m_delta=kkt_m_delta)

  prev_refine_error = refine_error
  ref_lhs_x, ref_lhs_y, ref_lhs_z = kkt_solver.solve(data, err_x, err_y, err_z)

  # use ref_lhs to store refined solution
  ref_lhs_x, ref_lhs_y, ref_lhs_z = ref_lhs_x + x, ref_lhs_y + y, ref_lhs_z + z
  (err_x, err_y, err_z), refine_error = system.get_refine_error(data, ref_lhs_x, ref_lhs_y, ref_lhs_z, rhs_x_bar, rhs_y, rhs_z_bar)

  # PIQP swaps lhs and ref_lhs, except when the improvement is too slow and not an improvement
  improvement_rate = prev_refine_error / refine_error
  too_slow = improvement_rate < settings.iterative_refinement_min_improvement_rate
  keep = ~too_slow | (improvement_rate > 1.0)
  x, y, z = sc.where(keep, ref_lhs_x, x), sc.where(keep, ref_lhs_y, y), sc.where(keep, ref_lhs_z, z)
  stop = too_slow | ~all_finite(err_x, err_y, err_z)
  return (x, y, z), (err_x, err_y, err_z, refine_error, stop)
