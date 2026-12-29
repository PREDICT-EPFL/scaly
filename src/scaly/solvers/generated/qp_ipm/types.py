"""Immutable records, settings, and status codes for ``qp_ipm`` (reproduces PIQP 0.7.0, Copyright (c) 2023, EPFL, BSD-2)."""

from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from ....ir.expr import Expr, zeros
from ...stats import ScalySolveStatus
from ..common import I32, const_int
from ..kkt import KKTMatrices, KKTPrepared

_EPS = float(np.finfo(np.float64).eps)


class Status(enum.IntEnum):
  """PIQP 0.7.0 ``Status`` codes."""

  SOLVED = 1
  MAX_ITER_REACHED = -1
  PRIMAL_INFEASIBLE = -2
  DUAL_INFEASIBLE = -3
  NUMERICS = -8
  UNSOLVED = -9
  INVALID_SETTINGS = -10


TO_SCALY_STATUS: dict[Status, ScalySolveStatus] = {
  Status.SOLVED: ScalySolveStatus.OK,
  Status.MAX_ITER_REACHED: ScalySolveStatus.MAX_ITER,
  Status.PRIMAL_INFEASIBLE: ScalySolveStatus.PRIMAL_INFEASIBLE,
  Status.DUAL_INFEASIBLE: ScalySolveStatus.DUAL_INFEASIBLE,
  Status.NUMERICS: ScalySolveStatus.NUMERICS,
}
FROM_SCALY_STATUS: dict[ScalySolveStatus, Status] = {v: k for k, v in TO_SCALY_STATUS.items()}


class RuntimeQPSettings(NamedTuple):
  """Runtime tolerances and iteration limit passed into the generated ``qp_ipm`` solve under its compiled cap."""

  eps_abs: Expr
  eps_rel: Expr
  eps_duality_gap_abs: Expr
  eps_duality_gap_rel: Expr
  eps_primal_inf: Expr
  eps_dual_inf: Expr
  max_iter: Expr  # int32

  @classmethod
  def from_vector(cls, vec: Expr) -> RuntimeQPSettings:
    return cls(
      eps_abs=vec[0],
      eps_rel=vec[1],
      eps_duality_gap_abs=vec[2],
      eps_duality_gap_rel=vec[3],
      eps_primal_inf=vec[4],
      eps_dual_inf=vec[5],
      max_iter=vec[6].cast(I32),
    )

  @classmethod
  def from_settings(cls, settings: QPSettings) -> RuntimeQPSettings:
    return cls(
      eps_abs=Expr.const(settings.eps_abs),
      eps_rel=Expr.const(settings.eps_rel),
      eps_duality_gap_abs=Expr.const(settings.eps_duality_gap_abs),
      eps_duality_gap_rel=Expr.const(settings.eps_duality_gap_rel),
      eps_primal_inf=Expr.const(settings.eps_primal_inf),
      eps_dual_inf=Expr.const(settings.eps_dual_inf),
      max_iter=const_int(settings.max_iter),
    )


@dataclass(frozen=True)
class QPSettings:
  """PIQP 0.7.0 settings for ``qp_ipm``.

  Tolerances and ``max_iter`` are supplied at run time under the compiled cap ``max_iter_cap``
  (defaulting to ``max(max_iter, 250)``). All other flags are fixed at generation time.
  """

  rho_init: float = 1e-6
  delta_init: float = 1e-4

  eps_abs: float = 1e-8
  eps_rel: float = 1e-9

  check_duality_gap: bool = True

  eps_duality_gap_abs: float = 1e-8
  eps_duality_gap_rel: float = 1e-9

  infeasibility_threshold: float = 0.9

  eps_primal_inf: float = 1e-4
  eps_dual_inf: float = 1e-4

  reg_lower_limit: float = 1e-10
  reg_finetune_lower_limit: float = 1e-13
  reg_finetune_primal_update_threshold: int = 7
  reg_finetune_dual_update_threshold: int = 7

  max_iter: int = 250
  max_iter_cap: int | None = None

  max_factor_retries: int = 10

  preconditioner_scale_cost: bool = False
  preconditioner_reuse_on_update: bool = False
  preconditioner_iter: int = 10

  tau: float = 0.99

  iterative_refinement_always_enabled: bool = False
  iterative_refinement_eps_abs: float = 1e-12
  iterative_refinement_eps_rel: float = 1e-12
  iterative_refinement_max_iter: int = 10
  iterative_refinement_min_improvement_rate: float = 5.0
  iterative_refinement_static_regularization_eps: float = 1e-8
  iterative_refinement_static_regularization_rel: float = _EPS * _EPS

  # Normalize costs smaller than this threshold internally so tiny costs (e.g. 1e-6) keep full accuracy
  # without disturbing normal-scale problems (set 0.0 to disable).
  tiny_cost_threshold: float = 1e-3

  verbose: bool = False

  @property
  def compiled_max_iter(self) -> int:
    return max(self.max_iter, 250) if self.max_iter_cap is None else max(self.max_iter, self.max_iter_cap)

  def runtime_vector(self) -> np.ndarray:
    return np.array(
      [
        self.eps_abs,
        self.eps_rel,
        self.eps_duality_gap_abs,
        self.eps_duality_gap_rel,
        self.eps_primal_inf,
        self.eps_dual_inf,
        float(self.max_iter),
      ],
      dtype=np.float64,
    )


class CostData(NamedTuple):
  """Scaled objective part: ``P_utri``, ``c``, ``P_diag``, and KKT-prepared ``P`` terms."""

  P_utri: Expr
  c: Expr
  P_diag: Expr
  kkt: tuple[Expr, ...]


class EqData(NamedTuple):
  """Scaled equality part: ``AT``, ``b``, and KKT-prepared ``A`` terms (e.g. ``A^T A``)."""

  AT: Expr
  b: Expr
  kkt: tuple[Expr, ...]


class IneqData(NamedTuple):
  """Scaled inequality and box-bound part, optional runtime active masks (size-0 when static), validity flags, and KKT-prepared ``G`` terms."""

  GT: Expr
  h_l: Expr
  h_u: Expr
  x_l: Expr
  x_u: Expr
  h_l_mask: Expr
  h_u_mask: Expr
  x_l_mask: Expr
  x_u_mask: Expr
  bounds_crossed: Expr
  bounds_nan: Expr
  kkt: tuple[Expr, ...]


class Scaling(NamedTuple):
  """PIQP Ruiz equilibration and tiny-cost boost kept across partial updates."""

  x_b_scaling: Expr
  cost_boost: Expr
  c: Expr
  c_inv: Expr
  delta: Expr
  delta_inv: Expr
  delta_b: Expr
  delta_b_inv: Expr


class QPData(NamedTuple):
  """Grouped QP problem state partitioned into four independent parts."""

  cost: CostData
  eq: EqData
  ineq: IneqData
  scaling: Scaling

  @property
  def matrices(self) -> KKTMatrices:
    return KKTMatrices(self.cost.P_utri, self.eq.AT, self.ineq.GT)

  @property
  def prepared(self) -> KKTPrepared:
    return KKTPrepared(self.cost.kkt, self.eq.kkt, self.ineq.kkt)


class Sides(NamedTuple):
  """The four bound sides ``(h_l, h_u, x_l, x_u)`` grouped for uniform ``tree_map`` operations."""

  h_l: Expr
  h_u: Expr
  x_l: Expr
  x_u: Expr


class PrimalDual(NamedTuple):
  """Primal variables and dual multipliers (PIQP's ``BasicVariables``)."""

  x: Expr
  y: Expr
  z_l: Expr
  z_u: Expr
  z_bl: Expr
  z_bu: Expr

  @property
  def z_sides(self) -> Sides:
    return Sides(self.z_l, self.z_u, self.z_bl, self.z_bu)

  def with_z(self, z: Sides) -> PrimalDual:
    return self._replace(z_l=z.h_l, z_u=z.h_u, z_bl=z.x_l, z_bu=z.x_u)

  @classmethod
  def zeros(cls, n: int, p: int, n_h_l: int, n_h_u: int, n_x_l: int, n_x_u: int) -> PrimalDual:
    return cls(zeros(n), zeros(p), zeros(n_h_l), zeros(n_h_u), zeros(n_x_l), zeros(n_x_u))


class Variables(NamedTuple):
  """Primal, dual, and slack variables (PIQP's ``Variables``)."""

  x: Expr
  y: Expr
  z_l: Expr
  z_u: Expr
  z_bl: Expr
  z_bu: Expr
  s_l: Expr
  s_u: Expr
  s_bl: Expr
  s_bu: Expr

  @property
  def primal_dual(self) -> PrimalDual:
    return PrimalDual(self.x, self.y, self.z_l, self.z_u, self.z_bl, self.z_bu)

  @property
  def z_sides(self) -> Sides:
    return Sides(self.z_l, self.z_u, self.z_bl, self.z_bu)

  @property
  def s_sides(self) -> Sides:
    return Sides(self.s_l, self.s_u, self.s_bl, self.s_bu)

  def with_z(self, z: Sides) -> Variables:
    return self._replace(z_l=z.h_l, z_u=z.h_u, z_bl=z.x_l, z_bu=z.x_u)

  def with_s(self, s: Sides) -> Variables:
    return self._replace(s_l=s.h_l, s_u=s.h_u, s_bl=s.x_l, s_bu=s.x_u)

  @classmethod
  def zeros(cls, n: int, p: int, n_h_l: int, n_h_u: int, n_x_l: int, n_x_u: int) -> Variables:
    return cls(zeros(n), zeros(p), zeros(n_h_l), zeros(n_h_u), zeros(n_x_l), zeros(n_x_u), zeros(n_h_l), zeros(n_h_u), zeros(n_x_l), zeros(n_x_u))


class Info(NamedTuple):
  """PIQP 0.7.0 ``Info`` diagnostics."""

  status: Expr
  iter: Expr
  rho: Expr
  delta: Expr
  mu: Expr
  sigma: Expr
  primal_step: Expr
  dual_step: Expr
  primal_res: Expr
  primal_res_rel: Expr
  dual_res: Expr
  dual_res_rel: Expr
  primal_res_reg: Expr
  primal_res_reg_rel: Expr
  dual_res_reg: Expr
  dual_res_reg_rel: Expr
  primal_prox_inf: Expr
  dual_prox_inf: Expr
  prev_primal_res: Expr
  prev_dual_res: Expr
  primal_obj: Expr
  dual_obj: Expr
  duality_gap: Expr
  duality_gap_rel: Expr
  factor_retries: Expr
  reg_limit: Expr
  no_primal_update: Expr
  no_dual_update: Expr


class Result(NamedTuple):
  """Outcome of a ``qp_ipm`` solve: restored ``Variables`` and ``Info``."""

  variables: Variables
  info: Info
