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


class DenseKKT(KKT[DenseFactors]):
  """Pure functional dense Cholesky condensed KKT solver (PIQP 0.7.0 ``dense::KKT``)."""

  def __init__(self, mats: KKTMatrices) -> None:
    self.n = mats.P_utri.shape[0]
    self.p = mats.AT.shape[1]
    self.m = mats.GT.shape[1]
    self._fac = linalg.analyze(TensorType((self.n, self.n), mats.P_utri.type.dtype), assume="pos")

  def prepared_field_names(self) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    return (), (("AT_A",) if self.p > 0 else ()), ()

  def prepare_A(self, AT: Expr) -> tuple[Expr, ...]:
    return (lower_triangular_product(AT, AT.T),) if self.p > 0 else ()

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
    return self._solve_condensed(mats, factors.delta, factors.z_reg_inv, lambda rhs: self._fac.solve(factors.L, rhs), rhs_x, rhs_y, rhs_z)

  def eval_P_x(self, mats: KKTMatrices, prepared: KKTPrepared, alpha: float, x: Expr) -> Expr:
    alpha_x = alpha * x
    return alpha * (mats.P_utri @ x) + (mats.P_utri.T @ alpha_x - diag(mats.P_utri) * alpha_x)
