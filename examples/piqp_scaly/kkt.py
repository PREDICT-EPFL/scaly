"""PIQP 0.7.0's KKT solver interface (``kkt_solver_base.hpp``): the condensed KKT matrix, its factorization and its solve, which each backend supplies."""

from __future__ import annotations

import enum

import scaly as sc

from .data import Problem
from .utils import zeros


class KKTUpdateOptions(enum.IntFlag):
  """PIQP's ``KKTUpdateOptions`` (``kkt_fwd.hpp``): which matrices an update changed."""

  KKT_UPDATE_NONE = 0
  KKT_UPDATE_P = 0x1
  KKT_UPDATE_A = 0x2
  KKT_UPDATE_G = 0x4


class KKT:
  """PIQP's ``KKTSolverBase``.

  Both the equality and the inequality rows are eliminated, so the matrix a backend factorizes is
  ``n x n``: ``P + diag(x_reg) + 1/delta * AT A + GT W^-1 G``.

  The loops of ``solve`` see only their arguments, so a backend also names its fields in three
  tables, which the loops carry or read by name:

  - ``factor_fields``: what ``update_scalings_and_factor`` writes and the solves read after it,
  - ``solve_fields``: what ``solve`` reads, which the iterative refinement passes on,
  - ``param_fields(data)``: what the iteration only reads, set at setup or update.
  """

  factor_fields: tuple[str, ...] = ()
  solve_fields: tuple[str, ...] = ()

  m_delta: sc.Expr
  m_z_reg_inv: sc.Expr

  def param_fields(self, data: Problem) -> tuple[str, ...]:
    raise NotImplementedError

  # ------------------ supplied by the backend ------------------

  def __init__(self, data: Problem) -> None:
    """PIQP's constructor: the workspace, and for a sparse backend the symbolic factorization."""
    raise NotImplementedError

  def update_data(self, data: Problem, options: KKTUpdateOptions) -> None:
    """PIQP's ``update_data``: the workspace that depends on the matrices an update changed."""
    raise NotImplementedError

  def update_scalings_and_factor(self, data: Problem, delta: sc.Expr, x_reg: sc.Expr, z_reg: sc.Expr) -> sc.Expr:
    """PIQP's ``update_scalings_and_factor``: write the KKT matrix for ``delta``, ``x_reg`` and ``z_reg``, then factor it. Returns whether it succeeded."""
    raise NotImplementedError

  def solve(self, data: Problem, rhs_x: sc.Expr, rhs_y: sc.Expr, rhs_z: sc.Expr) -> tuple[sc.Expr, sc.Expr, sc.Expr]:
    """PIQP's ``solve``: ``(lhs_x, lhs_y, lhs_z)`` for the condensed right-hand side."""
    raise NotImplementedError

  def eval_P_x(self, data: Problem, alpha: float, x: sc.Expr) -> sc.Expr:
    """PIQP's ``eval_P_x``: ``alpha * P x``, from the upper triangle of ``P``."""
    raise NotImplementedError

  # ------------------ shared ------------------

  def eval_A_xn_and_AT_xt(self, data: Problem, alpha_n: float, alpha_t: float, xn: sc.Expr, xt: sc.Expr) -> tuple[sc.Expr, sc.Expr]:
    """PIQP's ``eval_A_xn_and_AT_xt``: ``(alpha_n * A xn, alpha_t * AT xt)``."""
    if data.p == 0:
      return zeros(0), zeros(data.n)
    return alpha_n * (data.AT.T @ xn), alpha_t * (data.AT @ xt)

  def eval_G_xn_and_GT_xt(self, data: Problem, alpha_n: float, alpha_t: float, xn: sc.Expr, xt: sc.Expr) -> tuple[sc.Expr, sc.Expr]:
    """PIQP's ``eval_G_xn_and_GT_xt``: ``(alpha_n * G xn, alpha_t * GT xt)``."""
    if data.m == 0:
      return zeros(0), zeros(data.n)
    return alpha_n * (data.GT.T @ xn), alpha_t * (data.GT @ xt)
