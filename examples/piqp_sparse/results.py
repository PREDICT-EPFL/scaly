"""A solve's status, statistics and solution, as PIQP 0.7.0's ``piqp/results.hpp`` defines them."""

from __future__ import annotations

import enum
from dataclasses import dataclass

import scaly as sc

from .variables import Variables


class Status(enum.IntEnum):
  """PIQP's ``Status`` codes."""

  SOLVED = 1
  MAX_ITER_REACHED = -1
  PRIMAL_INFEASIBLE = -2
  DUAL_INFEASIBLE = -3
  NUMERICS = -8
  UNSOLVED = -9
  INVALID_SETTINGS = -10


@dataclass
class Info:
  """PIQP's ``Info``: how the solve ended and the last iteration's quantities.

  Every field changes while the generated code runs, so each holds a Scaly value once ``solve``
  starts; before that it is ``None``.
  """

  status: sc.Expr | None = None
  iter: sc.Expr | None = None
  rho: sc.Expr | None = None
  delta: sc.Expr | None = None
  mu: sc.Expr | None = None
  sigma: sc.Expr | None = None
  primal_step: sc.Expr | None = None
  dual_step: sc.Expr | None = None
  primal_res: sc.Expr | None = None
  primal_res_rel: sc.Expr | None = None
  dual_res: sc.Expr | None = None
  dual_res_rel: sc.Expr | None = None
  primal_res_reg: sc.Expr | None = None
  primal_res_reg_rel: sc.Expr | None = None
  dual_res_reg: sc.Expr | None = None
  dual_res_reg_rel: sc.Expr | None = None
  primal_prox_inf: sc.Expr | None = None
  dual_prox_inf: sc.Expr | None = None
  prev_primal_res: sc.Expr | None = None
  prev_dual_res: sc.Expr | None = None
  primal_obj: sc.Expr | None = None
  dual_obj: sc.Expr | None = None
  duality_gap: sc.Expr | None = None
  duality_gap_rel: sc.Expr | None = None
  factor_retries: sc.Expr | None = None
  reg_limit: sc.Expr | None = None
  no_primal_update: sc.Expr | None = None
  no_dual_update: sc.Expr | None = None


@dataclass
class Result(Variables):
  """PIQP's ``Result``: the primal and dual solution and the slacks (``Variables``), and the statistics."""

  info: Info | None = None
