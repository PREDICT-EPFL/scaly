"""Dense Cholesky condensed KKT solver (adapted from PIQP 0.7.0 ``dense::KKT``, Copyright (c) 2023, EPFL, BSD-2)."""

from __future__ import annotations

from typing import Annotated

import numpy as np

from .... import linalg
from ....function.annotated import DenseTensor, Tup, tup
from ....function.api import function
from ....function.sugar import broadcast, scan
from ....ir.expr import Expr, diag, equal, gather, where
from ....ir.types import TensorType
from ....linalg.analyze import CholeskyFactorization
from ..common import I64, unset, zeros
from . import KKT, KKTProblemData, KKTUpdateOptions

type _Index = Annotated[DenseTensor, TensorType((), I64)]


@function("upper_row")
def _upper_row(i: _Index, row_vec: DenseTensor, cols: DenseTensor) -> Tup[DenseTensor]:
  """Row ``i`` of a matrix with entries left of the diagonal set to zero."""
  return tup(where(cols < i, 0.0, row_vec))


def upper_triangular_dense(P: Expr) -> Expr:
  """Upper triangle of dense square ``P``, zeros below the diagonal."""
  n = P.shape[0]
  cols = Expr.const(np.arange(n, dtype=np.int64), dtype=I64)
  _, (upper,) = scan(_upper_row, (), (P, broadcast(cols)), length=n, index=True)
  return upper


@function("lower_product_entry")
def _lower_product_entry(j: _Index, M: DenseTensor, K: DenseTensor, i: _Index) -> Tup[DenseTensor]:
  q, n = K.shape
  ks = Expr.const(np.arange(q, dtype=np.int64), dtype=I64)
  return tup((gather(M, i * q + ks) * gather(K, ks * n + j)).sum())


@function("lower_product_row")
def _lower_product_row(i: _Index, M: DenseTensor, K: DenseTensor) -> Tup[DenseTensor]:
  _, (entries,) = scan(_lower_product_entry, (), (broadcast(M), broadcast(K), broadcast(i)), length=M.shape[0], trip=i + 1, index=True)
  return tup(entries)


def lower_triangular_product(M: Expr, K: Expr) -> Expr:
  """Lower triangle of symmetric product ``M K``, zeros above the diagonal."""
  _, (lower,) = scan(_lower_product_row, (), (broadcast(M), broadcast(K)), length=M.shape[0], index=True)
  return lower


def row_vec(v: Expr) -> Expr:
  return v.reshape((1, v.shape[0]))


def col_vec(v: Expr) -> Expr:
  return v.reshape((v.shape[0], 1))


class DenseKKT(KKT):
  """Dense Cholesky condensed KKT solver (PIQP 0.7.0 ``dense::KKT``)."""

  factor_fields = ("m_delta", "m_z_reg_inv", "L")
  solve_fields = ("m_delta", "m_z_reg_inv", "L")

  def param_fields(self, data: KKTProblemData) -> tuple[str, ...]:
    return ("AT_A",) if data.p > 0 else ()

  m_delta: Expr
  m_z_reg_inv: Expr
  kkt_mat: Expr
  L: Expr
  AT_A: Expr
  W_delta_inv_G: Expr
  work_z: Expr
  _fac: CholeskyFactorization

  def __init__(self, data: KKTProblemData) -> None:
    n, p, m = data.n, data.p, data.m
    self.m_delta = Expr.const(1.0)
    self.m_z_reg_inv = zeros(m)
    self.W_delta_inv_G = Expr.const(np.zeros((m, n)))
    self.work_z = zeros(m)
    self.kkt_mat = Expr.const(np.zeros((n, n)))
    self.L = Expr.const(np.zeros((n, n)))
    self._fac = linalg.analyze(TensorType((n, n), self.kkt_mat.type.dtype), assume="pos")
    self.AT_A = lower_triangular_product(data.AT, data.AT.T) if p > 0 else unset()

  def update_data(self, data: KKTProblemData, options: KKTUpdateOptions) -> None:
    if options & KKTUpdateOptions.KKT_UPDATE_A:
      if data.p > 0:
        self.AT_A = lower_triangular_product(data.AT, data.AT.T)

  def update_scalings_and_factor(self, data: KKTProblemData, delta: Expr, x_reg: Expr, z_reg: Expr) -> Expr:
    self.m_delta = delta
    self.m_z_reg_inv = 1.0 / z_reg
    self.update_kkt(data, x_reg)
    self.L, status = self._fac.factor(self.kkt_mat)
    return equal(status, 0)

  def solve(self, data: KKTProblemData, rhs_x: Expr, rhs_y: Expr, rhs_z: Expr) -> tuple[Expr, Expr, Expr]:
    delta_inv = 1.0 / self.m_delta
    lhs_x = rhs_x
    if data.m > 0:
      self.work_z = self.m_z_reg_inv * rhs_z
      lhs_x = lhs_x + data.GT @ self.work_z
    if data.p > 0:
      lhs_x = lhs_x + delta_inv * (data.AT @ rhs_y)
    lhs_x = self._fac.solve(self.L, lhs_x)
    lhs_y = delta_inv * (data.AT.T @ lhs_x) - delta_inv * rhs_y if data.p > 0 else zeros(0)
    lhs_z = (data.GT.T @ lhs_x - rhs_z) * self.m_z_reg_inv if data.m > 0 else zeros(0)
    return lhs_x, lhs_y, lhs_z

  def eval_P_x(self, data: KKTProblemData, alpha: float, x: Expr) -> Expr:
    alpha_x = alpha * x
    return alpha * (data.P_utri @ x) + (data.P_utri.T @ alpha_x - diag(data.P_utri) * alpha_x)

  def eval_A_xn_and_AT_xt(self, data: KKTProblemData, alpha_n: float, alpha_t: float, xn: Expr, xt: Expr) -> tuple[Expr, Expr]:
    if data.p == 0:
      return zeros(0), zeros(data.n)
    return alpha_n * (data.AT.T @ xn), alpha_t * (data.AT @ xt)

  def eval_G_xn_and_GT_xt(self, data: KKTProblemData, alpha_n: float, alpha_t: float, xn: Expr, xt: Expr) -> tuple[Expr, Expr]:
    if data.m == 0:
      return zeros(0), zeros(data.n)
    return alpha_n * (data.GT.T @ xn), alpha_t * (data.GT @ xt)

  def update_kkt(self, data: KKTProblemData, x_reg: Expr) -> None:
    self.kkt_mat = data.P_utri.T + diag(x_reg)
    if data.p > 0:
      self.kkt_mat = self.kkt_mat + (1.0 / self.m_delta) * self.AT_A
    if data.m > 0:
      self.W_delta_inv_G = col_vec(self.m_z_reg_inv) * data.GT.T
      self.kkt_mat = self.kkt_mat + lower_triangular_product(data.GT, self.W_delta_inv_G)
