"""Settings, status codes, variables, and results for ``qp_ipm`` (reproduces PIQP 0.7.0, Copyright (c) 2023, EPFL, BSD-2)."""

from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from ....ir.expr import Expr
from ...stats import ScalySolveStatus
from ..common import I32, const_int, unset, zeros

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


RUNTIME_SETTING_NAMES = (
  "eps_abs",
  "eps_rel",
  "eps_duality_gap_abs",
  "eps_duality_gap_rel",
  "eps_primal_inf",
  "eps_dual_inf",
  "max_iter",
)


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


@dataclass
class BasicVariables:
  """PIQP's ``BasicVariables``: primal variables and dual multipliers."""

  x: Expr = unset()
  y: Expr = unset()
  z_l: Expr = unset()
  z_u: Expr = unset()
  z_bl: Expr = unset()
  z_bu: Expr = unset()

  def resize(self, n: int, p: int, n_h_l: int, n_h_u: int, n_x_l: int, n_x_u: int) -> None:
    self.x = zeros(n)
    self.y = zeros(p)
    self.z_l = zeros(n_h_l)
    self.z_u = zeros(n_h_u)
    self.z_bl = zeros(n_x_l)
    self.z_bu = zeros(n_x_u)


@dataclass
class Variables(BasicVariables):
  """PIQP's ``Variables``: ``BasicVariables`` plus slacks."""

  s_l: Expr = unset()
  s_u: Expr = unset()
  s_bl: Expr = unset()
  s_bu: Expr = unset()

  def resize(self, n: int, p: int, n_h_l: int, n_h_u: int, n_x_l: int, n_x_u: int) -> None:
    super().resize(n, p, n_h_l, n_h_u, n_x_l, n_x_u)
    self.s_l = zeros(n_h_l)
    self.s_u = zeros(n_h_u)
    self.s_bl = zeros(n_x_l)
    self.s_bu = zeros(n_x_u)


@dataclass
class Info:
  """PIQP 0.7.0 ``Info`` diagnostics."""

  status: Expr = unset()
  iter: Expr = unset()
  rho: Expr = unset()
  delta: Expr = unset()
  mu: Expr = unset()
  sigma: Expr = unset()
  primal_step: Expr = unset()
  dual_step: Expr = unset()
  primal_res: Expr = unset()
  primal_res_rel: Expr = unset()
  dual_res: Expr = unset()
  dual_res_rel: Expr = unset()
  primal_res_reg: Expr = unset()
  primal_res_reg_rel: Expr = unset()
  dual_res_reg: Expr = unset()
  dual_res_reg_rel: Expr = unset()
  primal_prox_inf: Expr = unset()
  dual_prox_inf: Expr = unset()
  prev_primal_res: Expr = unset()
  prev_dual_res: Expr = unset()
  primal_obj: Expr = unset()
  dual_obj: Expr = unset()
  duality_gap: Expr = unset()
  duality_gap_rel: Expr = unset()
  factor_retries: Expr = unset()
  reg_limit: Expr = unset()
  no_primal_update: Expr = unset()
  no_dual_update: Expr = unset()


@dataclass
class Result(Variables):
  """PIQP 0.7.0 ``Result``: solution variables, slacks, and ``Info``."""

  info: Info = unset()
