"""Shared KKT linear solver interface for generated solvers (dense, sparse, block Cholesky, Riccati).

Contains code adapted from PIQP 0.7.0 (Copyright (c) 2023, EPFL, BSD 2-Clause License).
"""

from __future__ import annotations

import enum
from typing import Protocol

from ....ir.expr import Expr


class KKTUpdateOptions(enum.IntFlag):
  """Which matrices an update replaced (PIQP 0.7.0 ``KKTUpdateOptions``)."""

  KKT_UPDATE_NONE = 0
  KKT_UPDATE_P = 0x1
  KKT_UPDATE_A = 0x2
  KKT_UPDATE_G = 0x4


class KKTProblemData(Protocol):
  """Minimal problem-matrix view read by every KKT linear solver."""

  n: int
  p: int
  m: int
  P_utri: Expr
  AT: Expr
  GT: Expr


class KKT:
  """Interface for condensed KKT linear solvers shared across ``qp_ipm`` and ``nlp_ipm``.

  Solves systems of the form::

      [ P + diag(x_reg)   A^T         G^T          ] [ x ]   [ rhs_x ]
      [ A                -delta * I   0            ] [ y ] = [ rhs_y ]
      [ G                 0          -diag(z_reg)  ] [ z ]   [ rhs_z ]

  by eliminating equalities and inequalities into the ``n x n`` symmetric matrix
  ``Psi = P + diag(x_reg) + (1 / delta) A^T A + G^T diag(1 / z_reg) G``.
  """

  factor_fields: tuple[str, ...] = ()
  solve_fields: tuple[str, ...] = ()

  m_delta: Expr
  m_z_reg_inv: Expr

  def param_fields(self, data: KKTProblemData) -> tuple[str, ...]:
    raise NotImplementedError

  def __init__(self, data: KKTProblemData) -> None:
    raise NotImplementedError

  def update_data(self, data: KKTProblemData, options: KKTUpdateOptions) -> None:
    raise NotImplementedError

  def update_scalings_and_factor(self, data: KKTProblemData, delta: Expr, x_reg: Expr, z_reg: Expr) -> Expr:
    raise NotImplementedError

  def solve(self, data: KKTProblemData, rhs_x: Expr, rhs_y: Expr, rhs_z: Expr) -> tuple[Expr, Expr, Expr]:
    raise NotImplementedError

  def eval_P_x(self, data: KKTProblemData, alpha: float, x: Expr) -> Expr:
    raise NotImplementedError

  def eval_A_xn_and_AT_xt(self, data: KKTProblemData, alpha_n: float, alpha_t: float, xn: Expr, xt: Expr) -> tuple[Expr, Expr]:
    raise NotImplementedError

  def eval_G_xn_and_GT_xt(self, data: KKTProblemData, alpha_n: float, alpha_t: float, xn: Expr, xt: Expr) -> tuple[Expr, Expr]:
    raise NotImplementedError
