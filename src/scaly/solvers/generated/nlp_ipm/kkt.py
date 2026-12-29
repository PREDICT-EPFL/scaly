"""Augmented-system linear solvers for ``nlp_ipm``: dense Cholesky, sparse LDL^T (``sc.linalg.analyze``), and shared multistage block Cholesky (``MultistageKKT``)."""

from __future__ import annotations

from typing import Any, NamedTuple, Protocol

import numpy as np

from .... import linalg
from ....ir.expr import Expr, all_finite, concat, diag, equal, gather, index_add, pack, to_dense, values as stored_values, where, zeros
from ....ir.types import CanonicalPattern, SparsityPattern, TensorType
from ..common import F64, const_int
from ..kkt import KKTMatrices, KKTPrepared, LinsolFlag, combine_rhs, d_true_and_eff, refine_solve, split_lam
from ..kkt.block import BlockFactors, MultistageKKT, SparseDataMultistageKKT
from ..kkt.sparse import empty_sparse
from .types import NLPSettings


class DenseAugFactors(NamedTuple):
  """Cholesky factor and effective constraint regularization for ``DenseAugmentedKKT``."""

  L: Expr
  D_eff: Expr


class SparseAugFactors(NamedTuple):
  """Sparse LDL^T factors for ``SparseAugmentedKKT``."""

  Lt: Expr
  d: Expr


class BlockAugFactors(NamedTuple):
  """Prepared stage blocks and Cholesky factors for ``BlockAugmentedKKT``."""

  prepared: KKTPrepared
  factors: BlockFactors


class AugmentedKKT(Protocol):
  """Common functional interface for every ``nlp_ipm`` linear solver (dense, sparse, block, Riccati)."""

  def factor(
    self,
    H_utri: Expr,
    A_all: Expr,
    D_x: Expr,
    D_e: Expr,
    D_i: Expr,
  ) -> tuple[Expr, Any]:
    """Factor the augmented matrix; return ``(LinsolFlag, factor_state)`` where ``factor_state`` is a Scaly tree."""
    ...

  def solve(
    self,
    H_utri: Expr,
    A_all: Expr,
    D_x: Expr,
    D_e: Expr,
    D_i: Expr,
    factor_state: Any,
    r_x: Expr,
    r_e: Expr,
    r_i: Expr,
  ) -> tuple[Expr, Expr, Expr, Expr]:
    """Solve ``[H+Dx, Ae^T, Ai^T; Ae, -De, 0; Ai, 0, -Di] [dx; dlam_e; dlam_i] = -[r_x; r_e; r_i]``."""
    ...


def _sym_dense_from_utri(H_utri: Expr) -> Expr:
  H_u = to_dense(H_utri)
  return H_u + H_u.T - diag(diag(H_u))


class DenseAugmentedKKT:
  """Condensed dense Cholesky (``sc.linalg.analyze(..., assume='pos')``) with iterative refinement."""

  def __init__(self, n: int, m_e: int, m_i: int, settings: NLPSettings) -> None:
    self.n, self.m_e, self.m_i = n, m_e, m_i
    self.m_a = m_e + m_i
    self.settings = settings
    self._fac = linalg.analyze(TensorType((n, n), F64), assume="pos")

  def factor(
    self,
    H_utri: Expr,
    A_all: Expr,
    D_x: Expr,
    D_e: Expr,
    D_i: Expr,
  ) -> tuple[Expr, DenseAugFactors]:
    H_full = _sym_dense_from_utri(H_utri)
    _, D_eff, _ = d_true_and_eff(D_e, D_i, self.settings.cholesky_delta)
    Psi = H_full + diag(D_x)
    if self.m_a > 0:
      A_d = to_dense(A_all)
      Psi = Psi + A_d.T @ (A_d / D_eff[:, None])
    L, status = self._fac.factor(Psi)
    flag = where(equal(status, const_int(0)), const_int(LinsolFlag.SUCCESS), const_int(LinsolFlag.INDEFINITE))
    return flag, DenseAugFactors(L, D_eff)

  def solve(
    self,
    H_utri: Expr,
    A_all: Expr,
    D_x: Expr,
    D_e: Expr,
    D_i: Expr,
    factor_state: DenseAugFactors,
    r_x: Expr,
    r_e: Expr,
    r_i: Expr,
  ) -> tuple[Expr, Expr, Expr, Expr]:
    H_full = _sym_dense_from_utri(H_utri)
    D_true, _, has_zero_de = d_true_and_eff(D_e, D_i, self.settings.cholesky_delta)
    r_z = combine_rhs(r_e, r_i)
    if self.m_a == 0:
      dx = self._fac.solve(factor_state.L, -r_x)
      flag = where(all_finite(dx), const_int(LinsolFlag.SUCCESS), const_int(LinsolFlag.NAN))
      return flag, dx, zeros(0), zeros(0)

    A_d = to_dense(A_all)
    L_fac, D_eff_fac = factor_state.L, factor_state.D_eff

    def mv(x: Expr, lam: Expr) -> tuple[Expr, Expr]:
      return H_full @ x + D_x * x + A_d.T @ lam, A_d @ x - D_true * lam

    def backsolve(res_x: Expr, res_z: Expr) -> tuple[Expr, Expr]:
      rhs = res_x + A_d.T @ (res_z / D_eff_fac)
      dx = self._fac.solve(L_fac, rhs)
      dlam = (A_d @ dx - res_z) / D_eff_fac
      return dx, dlam

    flag, dx, dlam = refine_solve(
      n=self.n,
      m_a=self.m_a,
      r_x=r_x,
      r_z=r_z,
      D_x=D_x,
      D_true=D_true,
      has_zero_de=has_zero_de,
      mv_fn=mv,
      backsolve_fn=backsolve,
      max_iter=self.settings.it_ref_max_iter,
      tol_rel=self.settings.it_ref_tol,
      name="nlp_dense_kkt",
    )
    dlam_e, dlam_i = split_lam(dlam, self.m_e, self.m_i)
    return flag, dx, dlam_e, dlam_i


def _build_sqd_pattern(
  n: int,
  m_a: int,
  hess_pat: CanonicalPattern,
  a_all_pat: CanonicalPattern,
) -> tuple[CanonicalPattern, np.ndarray, np.ndarray, np.ndarray, np.ndarray, CanonicalPattern, np.ndarray]:
  """Build upper-triangular SQD pattern ``[H + Dx, A^T; A, -D_eff]`` and scatter maps + strict-upper H pattern."""
  dim = n + m_a
  h_r, h_c = np.asarray(hess_pat.rows, dtype=np.int64), np.asarray(hess_pat.cols, dtype=np.int64)
  a_r, a_c = np.asarray(a_all_pat.rows, dtype=np.int64), np.asarray(a_all_pat.cols, dtype=np.int64)

  diag_idx = np.arange(dim, dtype=np.int64)
  all_r = np.concatenate([diag_idx, h_r, a_c])
  all_c = np.concatenate([diag_idx, h_c, n + a_r])
  pairs = np.unique(np.stack([all_r, all_c], axis=1), axis=0)
  k_pat, _ = SparsityPattern((dim, dim), tuple(pairs[:, 0].tolist()), tuple(pairs[:, 1].tolist())).canonicalize()
  k_r, k_c = np.asarray(k_pat.rows, dtype=np.int64), np.asarray(k_pat.cols, dtype=np.int64)
  slot = {(int(r), int(c)): i for i, (r, c) in enumerate(zip(k_r, k_c, strict=True))}

  h_slots = np.array([slot[(int(r), int(c))] for r, c in zip(h_r, h_c, strict=True)], dtype=np.int64)
  dx_slots = np.array([slot[(i, i)] for i in range(n)], dtype=np.int64)
  a_slots = np.array([slot[(int(c), n + int(r))] for r, c in zip(a_r, a_c, strict=True)], dtype=np.int64)
  de_slots = np.array([slot[(n + i, n + i)] for i in range(m_a)], dtype=np.int64)

  strict = np.flatnonzero(h_r < h_c)
  h_strict_pat, h_strict_perm = SparsityPattern((n, n), tuple(h_r[strict].tolist()), tuple(h_c[strict].tolist())).canonicalize()
  h_strict_gather = strict[np.asarray(h_strict_perm, dtype=np.int64)]
  return k_pat, h_slots, dx_slots, a_slots, de_slots, h_strict_pat, h_strict_gather


class SparseAugmentedKKT:
  """Sparse symmetric indefinite LDL^T (``sc.linalg.analyze(..., assume='sym')``) with exact inertia test and refinement."""

  def __init__(
    self,
    n: int,
    m_e: int,
    m_i: int,
    hess_pat: CanonicalPattern,
    a_all_pat: CanonicalPattern,
    settings: NLPSettings,
  ) -> None:
    self.n, self.m_e, self.m_i = n, m_e, m_i
    self.m_a = m_e + m_i
    self.settings = settings
    (
      self._k_pat,
      self._h_slots,
      self._dx_slots,
      self._a_slots,
      self._de_slots,
      self._h_strict_pat,
      self._h_strict_gather,
    ) = _build_sqd_pattern(n, self.m_a, hess_pat, a_all_pat)
    self._fac = linalg.analyze(self._k_pat, assume="sym")

  def _assemble_K(self, H_utri: Expr, A_all: Expr, D_x: Expr, D_eff: Expr) -> Expr:
    vals = zeros(self._k_pat.nnz)
    if self._h_slots.size > 0:
      vals = index_add(vals, Expr.const(self._h_slots), stored_values(H_utri))
    vals = index_add(vals, Expr.const(self._dx_slots), D_x)
    if self._a_slots.size > 0:
      vals = index_add(vals, Expr.const(self._a_slots), stored_values(A_all))
    if self._de_slots.size > 0:
      vals = index_add(vals, Expr.const(self._de_slots), -D_eff)
    return pack(vals, self._k_pat)

  def _h_sym_mul(self, H_utri: Expr, x: Expr) -> Expr:
    out = H_utri @ x if H_utri.type.pattern is not None and H_utri.type.pattern.nnz > 0 else zeros(self.n)
    if self._h_strict_pat.nnz > 0:
      h_strict = pack(gather(stored_values(H_utri), Expr.const(self._h_strict_gather)), self._h_strict_pat)
      out = out + h_strict.T @ x
    return out

  def factor(
    self,
    H_utri: Expr,
    A_all: Expr,
    D_x: Expr,
    D_e: Expr,
    D_i: Expr,
  ) -> tuple[Expr, SparseAugFactors]:
    _, D_eff, _ = d_true_and_eff(D_e, D_i, self.settings.cholesky_delta)
    K = self._assemble_K(H_utri, A_all, D_x, D_eff)
    Lt, d, status = self._fac.factor(K)
    fin = all_finite(d)
    piv_tol = Expr.const(1e-14)
    n_pos = where(d > piv_tol, const_int(1), const_int(0)).sum()
    n_neg = where(d < -piv_tol, const_int(1), const_int(0)).sum()
    exact_inertia = equal(status, const_int(0)) & fin & equal(n_pos, const_int(self.n)) & equal(n_neg, const_int(self.m_a))
    flag = where(
      ~fin,
      const_int(LinsolFlag.NAN),
      where(
        exact_inertia,
        const_int(LinsolFlag.SUCCESS),
        where(n_pos < const_int(self.n), const_int(LinsolFlag.INDEFINITE), const_int(LinsolFlag.NOFULL_RANK)),
      ),
    )
    return flag, SparseAugFactors(Lt, d)

  def solve(
    self,
    H_utri: Expr,
    A_all: Expr,
    D_x: Expr,
    D_e: Expr,
    D_i: Expr,
    factor_state: SparseAugFactors,
    r_x: Expr,
    r_e: Expr,
    r_i: Expr,
  ) -> tuple[Expr, Expr, Expr, Expr]:
    D_true, _, has_zero_de = d_true_and_eff(D_e, D_i, self.settings.cholesky_delta)
    r_z = combine_rhs(r_e, r_i)
    if self.m_a == 0:
      dx = self._fac.solve(factor_state.Lt, factor_state.d, -r_x)
      flag = where(all_finite(dx), const_int(LinsolFlag.SUCCESS), const_int(LinsolFlag.NAN))
      return flag, dx, zeros(0), zeros(0)

    Lt, d = factor_state.Lt, factor_state.d

    def mv(x: Expr, lam: Expr) -> tuple[Expr, Expr]:
      hx = self._h_sym_mul(H_utri, x) + D_x * x
      if self.m_a > 0 and A_all.type.pattern is not None and A_all.type.pattern.nnz > 0:
        hx = hx + A_all.T @ lam
        ax = A_all @ x - D_true * lam
      else:
        ax = -D_true * lam
      return hx, ax

    def backsolve(res_x: Expr, res_z: Expr) -> tuple[Expr, Expr]:
      sol = self._fac.solve(Lt, d, concat([res_x, res_z]))
      return sol[: self.n], sol[self.n :]

    flag, dx, dlam = refine_solve(
      n=self.n,
      m_a=self.m_a,
      r_x=r_x,
      r_z=r_z,
      D_x=D_x,
      D_true=D_true,
      has_zero_de=has_zero_de,
      mv_fn=mv,
      backsolve_fn=backsolve,
      max_iter=self.settings.it_ref_max_iter,
      tol_rel=self.settings.it_ref_tol,
      name="nlp_sparse_kkt",
    )
    dlam_e, dlam_i = split_lam(dlam, self.m_e, self.m_i)
    return flag, dx, dlam_e, dlam_i


def _transpose_map(pat: CanonicalPattern) -> tuple[CanonicalPattern, np.ndarray]:
  rows, cols = np.asarray(pat.rows, dtype=np.int64), np.asarray(pat.cols, dtype=np.int64)
  t_pat, perm = SparsityPattern((pat.shape[1], pat.shape[0]), tuple(cols.tolist()), tuple(rows.tolist())).canonicalize()
  return t_pat, np.asarray(perm, dtype=np.int64)


class BlockAugmentedKKT:
  """Shared multistage block Cholesky (``MultistageKKT`` from ``qp_ipm``) with iterative refinement."""

  def __init__(
    self,
    n: int,
    m_e: int,
    m_i: int,
    hess_pat: CanonicalPattern,
    a_all_pat: CanonicalPattern,
    settings: NLPSettings,
    *,
    sparse_data: bool = False,
  ) -> None:
    self.n, self.m_e, self.m_i = n, m_e, m_i
    self.m_a = m_e + m_i
    self.settings = settings
    self._gt_pat, self._gt_perm = _transpose_map(a_all_pat)

    H_tmpl = pack(zeros(hess_pat.nnz), hess_pat) if hess_pat.nnz > 0 else empty_sparse(n, n)
    GT_tmpl = pack(zeros(self._gt_pat.nnz), self._gt_pat) if self._gt_pat.nnz > 0 else empty_sparse(n, self.m_a)
    tmpl = KKTMatrices(H_tmpl, empty_sparse(n, 0), GT_tmpl)
    kkt_cls = SparseDataMultistageKKT if sparse_data else MultistageKKT
    self._kkt: MultistageKKT = kkt_cls(tmpl)

  def _make_mats(self, H_utri: Expr, A_all: Expr) -> KKTMatrices:
    if self._gt_pat.nnz == 0:
      GT = empty_sparse(self.n, self.m_a)
    else:
      GT = pack(gather(stored_values(A_all), Expr.const(self._gt_perm)), self._gt_pat)
    return KKTMatrices(H_utri, empty_sparse(self.n, 0), GT)

  def factor(
    self,
    H_utri: Expr,
    A_all: Expr,
    D_x: Expr,
    D_e: Expr,
    D_i: Expr,
  ) -> tuple[Expr, BlockAugFactors]:
    _, D_eff, _ = d_true_and_eff(D_e, D_i, self.settings.cholesky_delta)
    mats = self._make_mats(H_utri, A_all)
    prep = self._kkt.prepare(mats)
    ok, fac = self._kkt.factor(mats, prep, Expr.const(1.0), D_x, D_eff)
    flag = where(ok, Expr.const(LinsolFlag.SUCCESS), Expr.const(LinsolFlag.INDEFINITE))
    return flag, BlockAugFactors(prep, fac)

  def solve(
    self,
    H_utri: Expr,
    A_all: Expr,
    D_x: Expr,
    D_e: Expr,
    D_i: Expr,
    factor_state: BlockAugFactors,
    r_x: Expr,
    r_e: Expr,
    r_i: Expr,
  ) -> tuple[Expr, Expr, Expr, Expr]:
    D_true, _, has_zero_de = d_true_and_eff(D_e, D_i, self.settings.cholesky_delta)
    r_z = combine_rhs(r_e, r_i)
    mats = self._make_mats(H_utri, A_all)
    prep, fac = factor_state.prepared, factor_state.factors
    if self.m_a == 0:
      dx, _, _ = self._kkt.solve(mats, prep, fac, -r_x, zeros(0), zeros(0))
      flag = where(all_finite(dx), Expr.const(LinsolFlag.SUCCESS), Expr.const(LinsolFlag.NAN))
      return flag, dx, zeros(0), zeros(0)

    def mv(x: Expr, lam: Expr) -> tuple[Expr, Expr]:
      Gx, GTlam = self._kkt.eval_G_xn_and_GT_xt(mats, prep, 1.0, 1.0, x, lam)
      return self._kkt.eval_P_x(mats, prep, 1.0, x) + D_x * x + GTlam, Gx - D_true * lam

    def backsolve(res_x: Expr, res_z: Expr) -> tuple[Expr, Expr]:
      dx, _, dlam = self._kkt.solve(mats, prep, fac, res_x, zeros(0), res_z)
      return dx, dlam

    flag, dx, dlam = refine_solve(
      n=self.n,
      m_a=self.m_a,
      r_x=r_x,
      r_z=r_z,
      D_x=D_x,
      D_true=D_true,
      has_zero_de=has_zero_de,
      mv_fn=mv,
      backsolve_fn=backsolve,
      max_iter=self.settings.it_ref_max_iter,
      tol_rel=self.settings.it_ref_tol,
      name="nlp_block_kkt",
    )
    dlam_e, dlam_i = split_lam(dlam, self.m_e, self.m_i)
    return flag, dx, dlam_e, dlam_i


__all__ = [
  "AugmentedKKT",
  "BlockAugFactors",
  "BlockAugmentedKKT",
  "DenseAugFactors",
  "DenseAugmentedKKT",
  "SparseAugFactors",
  "SparseAugmentedKKT",
]
