"""PIQP 0.7.0's ``dense::KKT`` (``kkt_solver = dense_cholesky``): the condensed KKT matrix and its Cholesky factorization."""

from __future__ import annotations

import numpy as np

import scaly as sc

from ..data import Problem
from ..kkt import KKT, KKTUpdateOptions
from ..utils import unset, zeros
from .utils import column, lower_triangular_product


class DenseKKT(KKT):
  """PIQP's ``dense::KKT``.

  Both the equality and the inequality rows are eliminated, so the matrix it factorizes is ``n x n``:
  ``P + diag(x_reg) + 1/delta * AT A + GT W^-1 G``, factored as ``L L^T`` (Eigen's ``LLT``, lower).
  """

  # the field tables of KKT: what the factorization writes, what solve reads, what only setup and
  # update write. The KKT matrix and W_delta_inv_G are rebuilt by every factorization and read by
  # nothing else, so they are not carried.
  factor_fields = ("m_delta", "m_z_reg_inv", "L")
  solve_fields = ("m_delta", "m_z_reg_inv", "L")

  def param_fields(self, data: Problem) -> tuple[str, ...]:
    # without equalities PIQP leaves AT_A unallocated
    return ("AT_A",) if data.p > 0 else ()

  m_delta: sc.Expr

  m_z_reg_inv: sc.Expr

  kkt_mat: sc.Expr  # lower triangle of the KKT matrix, zeros above it
  # Eigen's llt: the factor L, lower triangular. A dense factorization has no symbolic step,
  # since every entry is stored: scaly.linalg.cholesky computes L from kkt_mat in one call.
  L: sc.Expr

  AT_A: sc.Expr  # lower triangle of AT A
  W_delta_inv_G: sc.Expr
  work_z: sc.Expr  # working variable

  def __init__(self, data: Problem) -> None:
    n, p, m = data.n, data.p, data.m

    # PIQP leaves m_delta unset until update_scalings_and_factor writes it. The factorization loop
    # in solve carries it, so it needs a starting value; it is never read.
    self.m_delta = sc.const(1.0)

    # init workspace
    self.m_z_reg_inv = zeros(m)
    self.W_delta_inv_G = sc.const(np.zeros((m, n)))
    self.work_z = zeros(m)

    self.kkt_mat = sc.const(np.zeros((n, n)))
    # PIQP factors the zero matrix here only so that Eigen allocates the LLT's storage. The
    # generated code has nothing to allocate, so L only gets its starting value.
    self.L = sc.const(np.zeros((n, n)))

    # only the lower triangle, the part the factorization reads. Without equalities PIQP leaves it unallocated.
    self.AT_A = lower_triangular_product(data.AT, data.AT.T) if p > 0 else unset()

  def update_data(self, data: Problem, options: KKTUpdateOptions) -> None:
    """PIQP's ``update_data``: ``AT_A`` again when ``A`` changed. The other matrices are read from ``data`` when the KKT matrix is built."""
    if options & KKTUpdateOptions.KKT_UPDATE_A:
      if data.p > 0:
        self.AT_A = lower_triangular_product(data.AT, data.AT.T)

  def update_scalings_and_factor(self, data: Problem, delta: sc.Expr, x_reg: sc.Expr, z_reg: sc.Expr) -> sc.Expr:
    """PIQP's ``update_scalings_and_factor``: write the KKT matrix for ``delta``, ``x_reg`` and ``z_reg``, then factor it.

    Returns whether every pivot is usable, PIQP's ``llt.info() == Eigen::Success``. Scaly's test is
    stricter than Eigen's, which only fails on a pivot that is not positive: a pivot no larger than
    machine epsilon times its diagonal entry fails too.
    """
    self.m_delta = delta
    self.m_z_reg_inv = 1.0 / z_reg

    self.update_kkt(data, x_reg)

    # llt.compute(kkt_mat): reads the lower triangle only
    self.L, status = sc.linalg.cholesky(self.kkt_mat)
    return sc.equal(status, 0)

  def solve(self, data: Problem, rhs_x: sc.Expr, rhs_y: sc.Expr, rhs_z: sc.Expr) -> tuple[sc.Expr, sc.Expr, sc.Expr]:
    """PIQP's ``solve``: the condensed right-hand side, its solve with the factorization, then ``lhs_y`` and ``lhs_z`` from ``lhs_x``.

    Returns ``(lhs_x, lhs_y, lhs_z)``.
    """
    delta_inv = 1.0 / self.m_delta

    lhs_x = rhs_x
    if data.m > 0:
      self.work_z = self.m_z_reg_inv * rhs_z
      lhs_x = lhs_x + data.GT @ self.work_z
    if data.p > 0:
      lhs_x = lhs_x + delta_inv * (data.AT @ rhs_y)

    lhs_x = self.solve_ldlt_in_place(lhs_x)

    lhs_y = delta_inv * (data.AT.T @ lhs_x) - delta_inv * rhs_y if data.p > 0 else zeros(0)
    lhs_z = (data.GT.T @ lhs_x - rhs_z) * self.m_z_reg_inv if data.m > 0 else zeros(0)
    return lhs_x, lhs_y, lhs_z

  def eval_P_x(self, data: Problem, alpha: float, x: sc.Expr) -> sc.Expr:
    """PIQP's ``eval_P_x``: ``alpha * P x``, from ``P_utri`` and the strictly lower part of ``P_utri^T``.

    ``P_utri^T`` less its diagonal is that strictly lower part, so no copy of it is kept.
    """
    alpha_x = alpha * x
    return alpha * (data.P_utri @ x) + (data.P_utri.T @ alpha_x - sc.diag(data.P_utri) * alpha_x)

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

  def update_kkt(self, data: Problem, x_reg: sc.Expr) -> None:
    """PIQP's ``update_kkt``: the lower triangle of ``P + diag(x_reg) + 1/delta * AT A + GT W^-1 G``.

    The entries above the diagonal are never written, as in PIQP: they stay zero.
    """
    # kkt_cost: P_utri is zero below the diagonal, so its transpose is zero above it
    self.kkt_mat = data.P_utri.T + sc.diag(x_reg)

    # kkt_equality
    if data.p > 0:
      self.kkt_mat = self.kkt_mat + (1.0 / self.m_delta) * self.AT_A

    # kkt_inequality
    if data.m > 0:
      self.W_delta_inv_G = column(self.m_z_reg_inv) * data.GT.T
      self.kkt_mat = self.kkt_mat + lower_triangular_product(data.GT, self.W_delta_inv_G)

  def solve_ldlt_in_place(self, x: sc.Expr) -> sc.Expr:
    """PIQP's ``solve_ldlt_in_place``, Eigen's ``llt.solveInPlace``: ``L L^T x = b``, a forward and a backward substitution with ``L``."""
    x = sc.linalg.solve_triangular(self.L, x, lower=True)  # L y = b
    return sc.linalg.solve_triangular(self.L, x, lower=True, trans=True)  # L^T x = y
