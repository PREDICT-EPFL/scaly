"""Shared functional KKT linear solver interface for generated solvers (dense, sparse, block Cholesky, Riccati).

Contains code adapted from PIQP 0.7.0 (Copyright (c) 2023, EPFL, BSD-2-Clause License).
"""

from __future__ import annotations

import enum
from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np

from ....function.sugar import while_loop
from ....ir.expr import Expr, all_finite, concat, isfinite, norm_inf, where, zeros
from ..common import const_bool, const_int, std_max


class LinsolFlag(enum.IntEnum):
  """Outcome of one augmented-system factorization or solve."""

  SUCCESS = 0
  INDEFINITE = 1
  NOFULL_RANK = 2
  NAN = 3


class KKTMatrices(NamedTuple):
  """Problem matrices ``(P_utri, AT, GT)`` read by every condensed KKT solver."""

  P_utri: Expr
  AT: Expr
  GT: Expr


class KKTPrepared(NamedTuple):
  """Precomputed KKT terms partitioned by problem part ``(P, A, G)`` for independent partial updates."""

  P: tuple[Expr, ...]
  A: tuple[Expr, ...]
  G: tuple[Expr, ...]


class _RefineState(NamedTuple):
  x: Expr
  lam: Expr
  best_x: Expr
  best_lam: Expr
  best_err: Expr
  it: Expr
  done: Expr


def d_true_and_eff(D_e: Expr, D_i: Expr, delta: float) -> tuple[Expr, Expr, Expr]:
  """Combine ``(D_e, D_i)`` into true diagonal and statically perturbed positive diagonal."""
  m_e, m_i = D_e.shape[0], D_i.shape[0]
  if m_e == 0 and m_i == 0:
    return zeros(0), zeros(0), const_bool(False)
  if m_e == 0:
    return D_i, D_i, const_bool(False)
  has_zero_de = (D_e <= Expr.const(0.0)).any()
  D_e_eff = std_max(D_e, Expr.const(delta))
  if m_i == 0:
    return D_e, D_e_eff, has_zero_de
  return concat([D_e, D_i]), concat([D_e_eff, D_i]), has_zero_de


def split_lam(lam: Expr, m_e: int, m_i: int) -> tuple[Expr, Expr]:
  return (lam[:m_e] if m_e > 0 else zeros(0)), (lam[m_e:] if m_i > 0 else zeros(0))


def combine_rhs(r_e: Expr, r_i: Expr) -> Expr:
  if r_e.shape[0] == 0:
    return r_i
  if r_i.shape[0] == 0:
    return r_e
  return concat([r_e, r_i])


def refine_solve(
  *,
  n: int,
  m_a: int,
  r_x: Expr,
  r_z: Expr,
  D_x: Expr,
  D_true: Expr,
  has_zero_de: Expr,
  mv_fn: Callable[[Expr, Expr], tuple[Expr, Expr]],
  backsolve_fn: Callable[[Expr, Expr], tuple[Expr, Expr]],
  max_iter: int,
  tol_rel: float,
  name: str = "itref",
) -> tuple[Expr, Expr, Expr]:
  """Iterative refinement for ``[H + Dx, A^T; A, -D_true] [x; lam] = -[r_x; r_z]``."""
  del has_zero_de, name
  rhs_norm = std_max(Expr.const(1.0), std_max(norm_inf(r_x), norm_inf(r_z)))
  tol = Expr.const(tol_rel) * rhs_norm
  rank_fail_tol = Expr.const(1e-3) * rhs_norm

  state0 = _RefineState(
    x=zeros(n),
    lam=zeros(m_a),
    best_x=zeros(n),
    best_lam=zeros(m_a),
    best_err=Expr.const(np.inf),
    it=const_int(0),
    done=const_bool(False),
  )

  def keep_going(s: _RefineState) -> Expr:
    return (~s.done) & (s.it < const_int(max_iter))

  def step(s: _RefineState) -> _RefineState:
    ax, az = mv_fn(s.x, s.lam)
    dx_s, dlam_s = backsolve_fn(-r_x - ax, -r_z - az)
    x_new = s.x + dx_s
    lam_new = s.lam + dlam_s
    finite = all_finite(x_new, lam_new)
    ax_n, az_n = mv_fn(x_new, lam_new)
    err_n = std_max(norm_inf(-r_x - ax_n), norm_inf(-r_z - az_n))
    improved = finite & (err_n < s.best_err)
    best_x = where(improved, x_new, s.best_x)
    best_lam = where(improved, lam_new, s.best_lam)
    best_err = where(improved, err_n, s.best_err)
    converged = finite & (err_n <= tol)
    diverged = (~finite) | ((s.it >= const_int(1)) & (err_n > Expr.const(2.0) * s.best_err))
    return _RefineState(
      x=where(finite, x_new, s.x),
      lam=where(finite, lam_new, s.lam),
      best_x=best_x,
      best_lam=best_lam,
      best_err=best_err,
      it=s.it + const_int(1),
      done=converged | diverged,
    )

  out, _ = while_loop(keep_going, step, state0, max_iter=max_iter)
  sol_finite = isfinite(out.best_err) & all_finite(out.best_x, out.best_lam)
  rank_fail = out.best_err > rank_fail_tol
  flag = where(
    ~sol_finite,
    Expr.const(LinsolFlag.NAN),
    where(rank_fail, Expr.const(LinsolFlag.NOFULL_RANK), Expr.const(LinsolFlag.SUCCESS)),
  )
  return flag, out.best_x, out.best_lam


class KKT:
  """Pure functional interface for condensed KKT linear solvers shared across ``qp_ipm`` and ``nlp_ipm``.

  Solves systems of the form::

      [ P + diag(x_reg)   A^T         G^T          ] [ x ]   [ rhs_x ]
      [ A                -delta * I   0            ] [ y ] = [ rhs_y ]
      [ G                 0          -diag(z_reg)  ] [ z ]   [ rhs_z ]

  by eliminating equalities and inequalities into the ``n x n`` symmetric matrix
  ``Psi = P + diag(x_reg) + (1 / delta) A^T A + G^T diag(1 / z_reg) G``.
  Instances hold only static compile-time structure; all symbolic tensors live in
  ``KKTMatrices``, ``KKTPrepared``, and the solver's ``Factors`` ``NamedTuple``.
  """

  n: int
  p: int
  m: int

  def prepared_field_names(self) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Field names for ``KKTPrepared.(P, A, G)`` when exported in C structs."""
    raise NotImplementedError

  def prepare_P(self, P_utri: Expr) -> tuple[Expr, ...]:
    raise NotImplementedError

  def prepare_A(self, AT: Expr) -> tuple[Expr, ...]:
    raise NotImplementedError

  def prepare_G(self, GT: Expr) -> tuple[Expr, ...]:
    raise NotImplementedError

  def prepare(self, mats: KKTMatrices) -> KKTPrepared:
    return KKTPrepared(self.prepare_P(mats.P_utri), self.prepare_A(mats.AT), self.prepare_G(mats.GT))

  def zero_factors(self) -> Any:
    raise NotImplementedError

  def factor(self, mats: KKTMatrices, prepared: KKTPrepared, delta: Expr, x_reg: Expr, z_reg: Expr) -> tuple[Expr, Any]:
    raise NotImplementedError

  def solve(self, mats: KKTMatrices, prepared: KKTPrepared, factors: Any, rhs_x: Expr, rhs_y: Expr, rhs_z: Expr) -> tuple[Expr, Expr, Expr]:
    raise NotImplementedError

  def eval_P_x(self, mats: KKTMatrices, prepared: KKTPrepared, alpha: float, x: Expr) -> Expr:
    raise NotImplementedError

  def eval_A_xn_and_AT_xt(self, mats: KKTMatrices, prepared: KKTPrepared, alpha_n: float, alpha_t: float, xn: Expr, xt: Expr) -> tuple[Expr, Expr]:
    raise NotImplementedError

  def eval_G_xn_and_GT_xt(self, mats: KKTMatrices, prepared: KKTPrepared, alpha_n: float, alpha_t: float, xn: Expr, xt: Expr) -> tuple[Expr, Expr]:
    raise NotImplementedError
