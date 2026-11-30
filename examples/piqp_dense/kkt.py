"""The dense KKT system, PIQP 0.7.0's ``dense::KKT``: every constraint eliminated and ``Psi`` factored by a dense Cholesky.

The condensed matrix is ``piqp_sparse``'s,

    Psi = P + diag(x_reg) + A^T A / delta + G^T diag(z_reg)^-1 G,

now an ``n x n`` array, which PIQP factors with Eigen's ``LLT`` and this example with the dense
case of ``scaly.linalg.cholesky``. It has the methods of ``piqp_sparse.kkt.KKT`` that the shared
iteration calls.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import ClassVar, NamedTuple

import numpy as np

import scaly as sc
from scaly import linalg

from piqp_sparse.data import Data
from piqp_sparse.utils import F64, all_true, zeros

from .data import Structure, upper_triangle


class Factor(NamedTuple):
  """``Psi``'s factorization ``Psi = L L^T`` and whether every pivot is positive, Eigen's test of success."""

  L: sc.Expr
  ok: sc.Expr


@sc.function(sc.arg("P", dtype=...), sc.arg("x", dtype=...), name="dense_eval_P_x")
def _eval_P_x(P: sc.Expr, x: sc.Expr) -> sc.Expr:
  return P @ x + upper_triangle(P, strict=True).T @ x


@dataclass(frozen=True, eq=False)
class KKT:
  """The dense KKT system of one QP's sizes."""

  structure: Structure

  Factor: ClassVar[type[Factor]] = Factor

  @cached_property
  def AtA_type(self) -> sc.TensorType:
    """``A^T A``, PIQP's ``AT_A``, computed once per setup; an empty vector without equalities, as PIQP leaves it unallocated."""
    s = self.structure
    return sc.TensorType((s.n, s.n) if s.p else (0,), F64)

  # Values.

  def init_AtA(self, data: Data) -> sc.Expr:
    """``A^T A``, PIQP's ``AT_A.triangularView<Lower>() = AT * AT^T``, which each factorization scales by ``1 / delta``."""
    return data.A.T @ data.A if self.structure.p else zeros(0)

  def empty_factor(self, data: Data, AtA: sc.Expr) -> dict[str, sc.Expr]:
    """Zeros of the type of ``L``, which start the loop that retries the factorization."""
    n = self.structure.n
    return {"L": sc.const(np.zeros((n, n)))}

  def P_diag(self, data: Data) -> sc.Expr:
    """``P``'s diagonal, PIQP's ``P_utri.diagonal()``."""
    return sc.diag(data.P)

  def eval_P_x(self, data: Data, x: sc.Expr) -> sc.Expr:
    """``P x`` from its upper triangle: ``P_utri x`` plus ``P_utri^T``'s strictly lower part times ``x``.

    One function of the generated C, which every caller calls, as ``piqp_sparse``'s products are.
    """
    return _eval_P_x(data.P, x)

  def eval_A_xn_and_AT_xt(self, data: Data, xn: sc.Expr, xt: sc.Expr) -> tuple[sc.Expr, sc.Expr]:
    """``(A xn, A^T xt)``."""
    s = self.structure
    return (data.A @ xn, data.A.T @ xt) if s.p else (zeros(0), zeros(s.n))

  def eval_G_xn_and_GT_xt(self, data: Data, xn: sc.Expr, xt: sc.Expr) -> tuple[sc.Expr, sc.Expr]:
    """``(G xn, G^T xt)``."""
    s = self.structure
    return (data.G @ xn, data.G.T @ xt) if s.m else (zeros(0), zeros(s.n))

  def assemble(self, data: Data, AtA: sc.Expr, delta: sc.Expr, x_reg: sc.Expr, z_reg: sc.Expr) -> sc.Expr:
    """``Psi``, PIQP's ``update_kkt``: ``P_utri^T``, then ``x_reg`` on the diagonal, ``A^T A / delta`` and ``G^T diag(z_reg)^-1 G``.

    PIQP fills only the lower triangle, which is all the factorization reads; this matrix is
    whole, its upper triangle holding ``P_utri``'s mirror and ``Psi``'s other terms.
    """
    s = self.structure
    kkt = data.P.T + sc.diag(x_reg)
    if s.p:
      kkt = kkt + (1.0 / delta) * AtA
    if s.m:
      # W_delta_inv_G = diag(z_reg)^-1 G
      W_delta_inv_G = (1.0 / z_reg).reshape((s.m, 1)) * data.G
      kkt = kkt + data.G.T @ W_delta_inv_G
    return kkt

  def update_scalings_and_factor(self, data: Data, AtA: sc.Expr, delta: sc.Expr, x_reg: sc.Expr, z_reg: sc.Expr) -> Factor:
    """Assemble ``Psi`` and factor it, PIQP's ``update_scalings_and_factor`` with ``llt.compute``.

    Success is Eigen's: every pivot positive. ``scaly.linalg``'s own status also refuses a pivot
    that is tiny next to its diagonal entry. Past a pivot that is not positive the dense
    factorization takes its square root, NaN or zero, which the test on ``L``'s diagonal catches.
    """
    L, _ = linalg.cholesky(self.assemble(data, AtA, delta, x_reg, z_reg))
    return Factor(L, all_true(sc.diag(L) > 0.0))

  def solve_ldlt_in_place(self, factor: Factor, b: sc.Expr) -> sc.Expr:
    """``Psi^-1 b``, PIQP's ``llt.solveInPlace``: a forward and a backward substitution with ``L``."""
    y = linalg.solve_triangular(factor.L, b, lower=True)
    return linalg.solve_triangular(factor.L, y, lower=True, trans=True)

  def solve(
    self, data: Data, factor: Factor, delta: sc.Expr, z_reg: sc.Expr, rhs_x: sc.Expr, rhs_y: sc.Expr, rhs_z: sc.Expr
  ) -> tuple[sc.Expr, sc.Expr, sc.Expr]:
    """Solve the regularized KKT system for ``(dx, dy, dz)`` with the duals eliminated, PIQP's dense ``KKT::solve``."""
    s = self.structure
    delta_inv = 1.0 / delta
    z_reg_inv = 1.0 / z_reg

    lhs_x = rhs_x
    if s.m:
      lhs_x = lhs_x + data.G.T @ (z_reg_inv * rhs_z)
    if s.p:
      lhs_x = lhs_x + delta_inv * (data.A.T @ rhs_y)

    lhs_x = self.solve_ldlt_in_place(factor, lhs_x)

    lhs_y = delta_inv * (data.A @ lhs_x) - delta_inv * rhs_y if s.p else zeros(0)
    lhs_z = (data.G @ lhs_x - rhs_z) * z_reg_inv if s.m else zeros(0)
    return lhs_x, lhs_y, lhs_z
