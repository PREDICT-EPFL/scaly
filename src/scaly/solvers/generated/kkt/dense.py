"""Dense Cholesky condensed KKT solver (adapted from PIQP 0.7.0 ``dense::KKT``, Copyright (c) 2023, EPFL, BSD-2)."""

from __future__ import annotations

from typing import Annotated, NamedTuple

import numpy as np

from .... import linalg
from ....function.annotated import DenseTensor, Tup, tup
from ....function.api import function
from ....function.sugar import broadcast, scan
from ....ir.expr import Expr, diag, equal, gather, zeros
from ....ir.types import TensorType
from ..common import I64
from . import KKT, KKTMatrices, KKTPrepared

type _Index = Annotated[DenseTensor, TensorType((), I64)]


class DenseFactors(NamedTuple):
  """Cholesky factorization and diagonal weights carried across solves."""

  delta: Expr
  z_reg_inv: Expr
  L: Expr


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


class DenseKKT(KKT):
  """Pure functional dense Cholesky condensed KKT solver (PIQP 0.7.0 ``dense::KKT``)."""

  def __init__(self, mats: KKTMatrices) -> None:
    self.n = mats.P_utri.shape[0]
    self.p = mats.AT.shape[1]
    self.m = mats.GT.shape[1]
    self._fac = linalg.analyze(TensorType((self.n, self.n), mats.P_utri.type.dtype), assume="pos")

  def prepared_field_names(self) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    return (), (("AT_A",) if self.p > 0 else ()), ()

  def prepare_P(self, P_utri: Expr) -> tuple[Expr, ...]:
    del P_utri
    return ()

  def prepare_A(self, AT: Expr) -> tuple[Expr, ...]:
    return (lower_triangular_product(AT, AT.T),) if self.p > 0 else ()

  def prepare_G(self, GT: Expr) -> tuple[Expr, ...]:
    del GT
    return ()

  def zero_factors(self) -> DenseFactors:
    return DenseFactors(Expr.const(1.0), zeros(self.m), zeros((self.n, self.n)))

  def factor(self, mats: KKTMatrices, prepared: KKTPrepared, delta: Expr, x_reg: Expr, z_reg: Expr) -> tuple[Expr, DenseFactors]:
    z_reg_inv = 1.0 / z_reg
    kkt_mat = mats.P_utri.T + diag(x_reg)
    if self.p > 0:
      kkt_mat = kkt_mat + (1.0 / delta) * prepared.A[0]
    if self.m > 0:
      kkt_mat = kkt_mat + lower_triangular_product(mats.GT, z_reg_inv[:, None] * mats.GT.T)
    L, status = self._fac.factor(kkt_mat)
    return equal(status, 0), DenseFactors(delta, z_reg_inv, L)

  def solve(self, mats: KKTMatrices, prepared: KKTPrepared, factors: DenseFactors, rhs_x: Expr, rhs_y: Expr, rhs_z: Expr) -> tuple[Expr, Expr, Expr]:
    del prepared
    delta_inv = 1.0 / factors.delta
    lhs_x = rhs_x
    if self.m > 0:
      lhs_x = lhs_x + mats.GT @ (factors.z_reg_inv * rhs_z)
    if self.p > 0:
      lhs_x = lhs_x + delta_inv * (mats.AT @ rhs_y)
    lhs_x = self._fac.solve(factors.L, lhs_x)
    lhs_y = delta_inv * (mats.AT.T @ lhs_x) - delta_inv * rhs_y if self.p > 0 else zeros(0)
    lhs_z = (mats.GT.T @ lhs_x - rhs_z) * factors.z_reg_inv if self.m > 0 else zeros(0)
    return lhs_x, lhs_y, lhs_z

  def eval_P_x(self, mats: KKTMatrices, prepared: KKTPrepared, alpha: float, x: Expr) -> Expr:
    del prepared
    alpha_x = alpha * x
    return alpha * (mats.P_utri @ x) + (mats.P_utri.T @ alpha_x - diag(mats.P_utri) * alpha_x)

  def eval_A_xn_and_AT_xt(self, mats: KKTMatrices, prepared: KKTPrepared, alpha_n: float, alpha_t: float, xn: Expr, xt: Expr) -> tuple[Expr, Expr]:
    del prepared
    if self.p == 0:
      return zeros(0), zeros(self.n)
    return alpha_n * (mats.AT.T @ xn), alpha_t * (mats.AT @ xt)

  def eval_G_xn_and_GT_xt(self, mats: KKTMatrices, prepared: KKTPrepared, alpha_n: float, alpha_t: float, xn: Expr, xt: Expr) -> tuple[Expr, Expr]:
    del prepared
    if self.m == 0:
      return zeros(0), zeros(self.n)
    return alpha_n * (mats.GT.T @ xn), alpha_t * (mats.GT @ xt)
