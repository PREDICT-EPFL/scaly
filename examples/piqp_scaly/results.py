"""A solve's status, statistics and solution, as PIQP 0.7.0's ``piqp/results.hpp`` defines them."""

from __future__ import annotations

import enum
from dataclasses import dataclass

import scaly as sc

from .utils import unset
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

  status: sc.Expr = unset()
  iter: sc.Expr = unset()
  rho: sc.Expr = unset()
  delta: sc.Expr = unset()
  mu: sc.Expr = unset()
  sigma: sc.Expr = unset()
  primal_step: sc.Expr = unset()
  dual_step: sc.Expr = unset()
  primal_res: sc.Expr = unset()
  primal_res_rel: sc.Expr = unset()
  dual_res: sc.Expr = unset()
  dual_res_rel: sc.Expr = unset()
  primal_res_reg: sc.Expr = unset()
  primal_res_reg_rel: sc.Expr = unset()
  dual_res_reg: sc.Expr = unset()
  dual_res_reg_rel: sc.Expr = unset()
  primal_prox_inf: sc.Expr = unset()
  dual_prox_inf: sc.Expr = unset()
  prev_primal_res: sc.Expr = unset()
  prev_dual_res: sc.Expr = unset()
  primal_obj: sc.Expr = unset()
  dual_obj: sc.Expr = unset()
  duality_gap: sc.Expr = unset()
  duality_gap_rel: sc.Expr = unset()
  factor_retries: sc.Expr = unset()
  reg_limit: sc.Expr = unset()
  no_primal_update: sc.Expr = unset()
  no_dual_update: sc.Expr = unset()


@dataclass
class Result(Variables):
  """PIQP's ``Result``: the primal and dual solution and the slacks (``Variables``), and the statistics."""

  info: Info = unset()
