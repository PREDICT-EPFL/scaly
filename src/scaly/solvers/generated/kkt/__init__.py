"""Shared functional KKT linear solver interface for generated solvers (dense, sparse, block Cholesky, Riccati).

Contains code adapted from PIQP 0.7.0 (Copyright (c) 2023, EPFL, BSD-2-Clause License).
"""

from __future__ import annotations

import enum
from collections.abc import Callable
from typing import NamedTuple

import numpy as np

from ....function.sugar import while_loop
from ....ir.expr import Expr, all_finite, concat, gather, isfinite, norm_inf, pack, values as stored_values, where, zeros
from ....ir.types import CanonicalPattern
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


def d_true_and_eff(D_e: Expr, D_i: Expr, delta: float) -> tuple[Expr, Expr]:
  """Combine ``(D_e, D_i)`` into true diagonal and statically perturbed positive diagonal."""
  m_e, m_i = D_e.shape[0], D_i.shape[0]
  if m_e == 0 and m_i == 0:
    return zeros(0), zeros(0)
  if m_e == 0:
    return D_i, D_i
  D_e_eff = std_max(D_e, delta)
  if m_i == 0:
    return D_e, D_e_eff
  return concat([D_e, D_i]), concat([D_e_eff, D_i])


def split_lam(lam: Expr, m_e: int, m_i: int) -> tuple[Expr, Expr]:
  return (lam[:m_e] if m_e > 0 else zeros(0)), (lam[m_e:] if m_i > 0 else zeros(0))


def combine_rhs(r_e: Expr, r_i: Expr) -> Expr:
  if r_e.shape[0] == 0:
    return r_i
  if r_i.shape[0] == 0:
    return r_e
  return concat([r_e, r_i])


def sparse_sym_mul(H_utri: Expr, h_strict_pat: CanonicalPattern, h_strict_gather: np.ndarray, x: Expr) -> Expr:
  """Sparse symmetric matrix-vector product ``H @ x`` from upper-triangular ``H_utri``."""
  out = H_utri @ x if H_utri.type.pattern is not None and H_utri.type.pattern.nnz > 0 else zeros(x.shape[0])
  if h_strict_pat.nnz > 0:
    h_strict = pack(gather(stored_values(H_utri), Expr.const(h_strict_gather)), h_strict_pat)
    out = out + h_strict.T @ x
  return out


def refine_solve(
  *,
  n: int,
  m_a: int,
  r_x: Expr,
  r_z: Expr,
  mv_fn: Callable[[Expr, Expr], tuple[Expr, Expr]],
  backsolve_fn: Callable[[Expr, Expr], tuple[Expr, Expr]],
  max_iter: int,
  tol_rel: float,
) -> tuple[Expr, Expr, Expr]:
  """Iterative refinement for ``[H + Dx, A^T; A, -D_true] [x; lam] = -[r_x; r_z]``."""
  rhs_norm = std_max(1.0, std_max(norm_inf(r_x), norm_inf(r_z)))
  tol = tol_rel * rhs_norm
  rank_fail_tol = 1e-3 * rhs_norm

  state0 = _RefineState(
    x=zeros(n),
    lam=zeros(m_a),
    best_x=zeros(n),
    best_lam=zeros(m_a),
    best_err=Expr.const(np.inf),
    it=const_int(0),
    done=const_bool(False),
  )

  def step(s: _RefineState) -> _RefineState:
    ax, az = mv_fn(s.x, s.lam)
    dx_s, dlam_s = backsolve_fn(-r_x - ax, -r_z - az)
    x_new, lam_new = s.x + dx_s, s.lam + dlam_s
    finite = all_finite(x_new, lam_new)
    ax_n, az_n = mv_fn(x_new, lam_new)
    err_n = std_max(norm_inf(-r_x - ax_n), norm_inf(-r_z - az_n))
    improved = finite & (err_n < s.best_err)
    converged = finite & (err_n <= tol)
    diverged = (~finite) | ((s.it >= const_int(1)) & (err_n > 2.0 * s.best_err))
    return _RefineState(
      x=where(finite, x_new, s.x),
      lam=where(finite, lam_new, s.lam),
      best_x=where(improved, x_new, s.best_x),
      best_lam=where(improved, lam_new, s.best_lam),
      best_err=where(improved, err_n, s.best_err),
      it=s.it + const_int(1),
      done=converged | diverged,
    )

  out, _ = while_loop(lambda s: (~s.done) & (s.it < const_int(max_iter)), step, state0, max_iter=max_iter)
  sol_finite = isfinite(out.best_err) & all_finite(out.best_x, out.best_lam)
  flag = where(
    ~sol_finite,
    Expr.const(LinsolFlag.NAN),
    where(out.best_err > rank_fail_tol, Expr.const(LinsolFlag.NOFULL_RANK), Expr.const(LinsolFlag.SUCCESS)),
  )
  return flag, out.best_x, out.best_lam


def solve_augmented_system(
  *,
  n: int,
  m_e: int,
  m_i: int,
  r_x: Expr,
  r_e: Expr,
  r_i: Expr,
  mv_fn: Callable[[Expr, Expr], tuple[Expr, Expr]],
  backsolve_fn: Callable[[Expr, Expr], tuple[Expr, Expr]],
  direct_unconstrained: Callable[[Expr], Expr] | None = None,
  max_iter: int,
  tol_rel: float,
) -> tuple[Expr, Expr, Expr, Expr]:
  """Shared augmented-system solve epilogue: direct unconstrained shortcut or iterative refinement + split."""
  m_a = m_e + m_i
  if m_a == 0 and direct_unconstrained is not None:
    dx = direct_unconstrained(-r_x)
    flag = where(all_finite(dx), Expr.const(LinsolFlag.SUCCESS), Expr.const(LinsolFlag.NAN))
    return flag, dx, zeros(0), zeros(0)
  flag, dx, dlam = refine_solve(
    n=n,
    m_a=m_a,
    r_x=r_x,
    r_z=combine_rhs(r_e, r_i),
    mv_fn=mv_fn,
    backsolve_fn=backsolve_fn,
    max_iter=max_iter,
    tol_rel=tol_rel,
  )
  dlam_e, dlam_i = split_lam(dlam, m_e, m_i)
  return flag, dx, dlam_e, dlam_i


class KKT[F]:
  """Pure functional interface for condensed KKT linear solvers shared across ``qp_ipm`` and ``nlp_ipm``.

  Solves systems of the form::

      [ P + diag(x_reg)   A^T         G^T          ] [ x ]   [ rhs_x ]
      [ A                -delta * I   0            ] [ y ] = [ rhs_y ]
      [ G                 0          -diag(z_reg)  ] [ z ]   [ rhs_z ]

  by eliminating equalities and inequalities into the ``n x n`` symmetric matrix
  ``Psi = P + diag(x_reg) + (1 / delta) A^T A + G^T diag(1 / z_reg) G``.
  Instances hold only static compile-time structure; all symbolic tensors live in
  ``KKTMatrices``, ``KKTPrepared``, and the solver's factor record ``F``.
  """

  n: int
  p: int
  m: int

  def prepared_field_names(self) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Field names for ``KKTPrepared.(P, A, G)`` when exported in C structs."""
    raise NotImplementedError

  def prepare_P(self, P_utri: Expr) -> tuple[Expr, ...]:
    return ()

  def prepare_A(self, AT: Expr) -> tuple[Expr, ...]:
    return ()

  def prepare_G(self, GT: Expr) -> tuple[Expr, ...]:
    return ()

  def prepare(self, mats: KKTMatrices) -> KKTPrepared:
    return KKTPrepared(self.prepare_P(mats.P_utri), self.prepare_A(mats.AT), self.prepare_G(mats.GT))

  def zero_factors(self) -> F:
    raise NotImplementedError

  def factor(self, mats: KKTMatrices, prepared: KKTPrepared, delta: Expr, x_reg: Expr, z_reg: Expr) -> tuple[Expr, F]:
    raise NotImplementedError

  def solve(self, mats: KKTMatrices, prepared: KKTPrepared, factors: F, rhs_x: Expr, rhs_y: Expr, rhs_z: Expr) -> tuple[Expr, Expr, Expr]:
    raise NotImplementedError

  def _solve_condensed(
    self,
    mats: KKTMatrices,
    delta: Expr,
    z_reg_inv: Expr,
    solve_psi: Callable[[Expr], Expr],
    rhs_x: Expr,
    rhs_y: Expr,
    rhs_z: Expr,
  ) -> tuple[Expr, Expr, Expr]:
    """Shared Schur-complement condensed solve for direct (dense/sparse) backends."""
    delta_inv = 1.0 / delta
    rhs = rhs_x
    if self.m > 0:
      rhs = rhs + mats.GT @ (z_reg_inv * rhs_z)
    if self.p > 0:
      rhs = rhs + delta_inv * (mats.AT @ rhs_y)
    lhs_x = solve_psi(rhs)
    lhs_y = delta_inv * (mats.AT.T @ lhs_x) - delta_inv * rhs_y if self.p > 0 else zeros(0)
    lhs_z = (mats.GT.T @ lhs_x - rhs_z) * z_reg_inv if self.m > 0 else zeros(0)
    return lhs_x, lhs_y, lhs_z

  def eval_P_x(self, mats: KKTMatrices, prepared: KKTPrepared, alpha: float, x: Expr) -> Expr:
    raise NotImplementedError

  def eval_A_xn_and_AT_xt(self, mats: KKTMatrices, prepared: KKTPrepared, alpha_n: float, alpha_t: float, xn: Expr, xt: Expr) -> tuple[Expr, Expr]:
    if self.p == 0:
      return zeros(0), zeros(self.n)
    return alpha_n * (mats.AT.T @ xn), alpha_t * (mats.AT @ xt)

  def eval_G_xn_and_GT_xt(self, mats: KKTMatrices, prepared: KKTPrepared, alpha_n: float, alpha_t: float, xn: Expr, xt: Expr) -> tuple[Expr, Expr]:
    if self.m == 0:
      return zeros(0), zeros(self.n)
    return alpha_n * (mats.GT.T @ xn), alpha_t * (mats.GT @ xt)
