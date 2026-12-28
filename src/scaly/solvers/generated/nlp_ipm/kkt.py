"""Augmented-system linear solvers for ``nlp_ipm``: dense Cholesky, sparse LDL^T (``sc.linalg.analyze``), and shared multistage block Cholesky (``MultistageKKT``)."""

from __future__ import annotations

import copy
from types import SimpleNamespace
from typing import Protocol

import numpy as np

from .... import linalg
from ....ir.expr import Expr, concat, diag, equal, gather, index_add, pack, to_dense, values as stored_values, where
from ....ir.types import CanonicalPattern, SparsityPattern, TensorType
from ..common import F64, all_finite, const_int, with_values, zeros
from ..kkt import KKTUpdateOptions, LinsolFlag, combine_rhs, d_true_and_eff, refine_solve, split_lam
from ..kkt.block import MultistageKKT, SparseDataMultistageKKT
from ..kkt.sparse import empty_sparse
from .types import NLPSettings


class AugmentedKKT(Protocol):
  """Common interface for every ``nlp_ipm`` linear solver (dense, sparse, block, Riccati)."""

  def factor(
    self,
    H_utri: Expr,
    A_all: Expr,
    D_x: Expr,
    D_e: Expr,
    D_i: Expr,
  ) -> tuple[Expr, dict[str, Expr]]:
    """Factor the augmented matrix; return ``(LinsolFlag, factor_state)``."""
    ...

  def solve(
    self,
    H_utri: Expr,
    A_all: Expr,
    D_x: Expr,
    D_e: Expr,
    D_i: Expr,
    factor_state: dict[str, Expr],
    r_x: Expr,
    r_e: Expr,
    r_i: Expr,
  ) -> tuple[Expr, Expr, Expr, Expr]:
    """Solve ``[H+Dx, Ae^T, Ai^T; Ae, -De, 0; Ai, 0, -Di] [dx; dlam_e; dlam_i] = -[r_x; r_e; r_i]``."""
    ...


_d_true_and_eff = d_true_and_eff
_combine_rhs = combine_rhs
_split_lam = split_lam


def _refine_solve(
  *,
  n: int,
  m_a: int,
  r_x: Expr,
  r_z: Expr,
  D_x: Expr,
  D_true: Expr,
  has_zero_de: Expr,
  mv_fn,
  backsolve_fn,
  fixed_params: dict[str, Expr],
  settings: NLPSettings,
  name: str,
) -> tuple[Expr, Expr, Expr]:
  return refine_solve(
    n=n,
    m_a=m_a,
    r_x=r_x,
    r_z=r_z,
    D_x=D_x,
    D_true=D_true,
    has_zero_de=has_zero_de,
    mv_fn=mv_fn,
    backsolve_fn=backsolve_fn,
    fixed_params=fixed_params,
    max_iter=settings.it_ref_max_iter,
    tol_rel=settings.it_ref_tol,
    name=name,
  )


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
  ) -> tuple[Expr, dict[str, Expr]]:
    H_full = _sym_dense_from_utri(H_utri)
    _, D_eff, _ = _d_true_and_eff(D_e, D_i, self.settings.cholesky_delta)
    Psi = H_full + diag(D_x)
    if self.m_a > 0:
      A_d = to_dense(A_all)
      Psi = Psi + A_d.T @ (A_d / D_eff[:, None])
    L, status = self._fac.factor(Psi)
    flag = where(equal(status, const_int(0)), const_int(LinsolFlag.SUCCESS), const_int(LinsolFlag.INDEFINITE))
    return flag, {"L": L, "D_eff": D_eff}

  def solve(
    self,
    H_utri: Expr,
    A_all: Expr,
    D_x: Expr,
    D_e: Expr,
    D_i: Expr,
    factor_state: dict[str, Expr],
    r_x: Expr,
    r_e: Expr,
    r_i: Expr,
  ) -> tuple[Expr, Expr, Expr, Expr]:
    H_full = _sym_dense_from_utri(H_utri)
    D_true, D_eff, has_zero_de = _d_true_and_eff(D_e, D_i, self.settings.cholesky_delta)
    r_z = _combine_rhs(r_e, r_i)
    if self.m_a == 0:
      dx = self._fac.solve(factor_state["L"], -r_x)
      flag = where(all_finite(dx), const_int(LinsolFlag.SUCCESS), const_int(LinsolFlag.NAN))
      return flag, dx, zeros(0), zeros(0)

    A_d = to_dense(A_all)
    fixed = {"H": H_full, "A": A_d, "L": factor_state["L"], "D_eff": factor_state["D_eff"]}

    def mv(x: Expr, lam: Expr, p: dict[str, Expr]) -> tuple[Expr, Expr]:
      return p["H"] @ x + p["D_x"] * x + p["A"].T @ lam, p["A"] @ x - p["D_true"] * lam

    def backsolve(res_x: Expr, res_z: Expr, p: dict[str, Expr]) -> tuple[Expr, Expr]:
      rhs = res_x + p["A"].T @ (res_z / p["D_eff"])
      dx = self._fac.solve(p["L"], rhs)
      dlam = (p["A"] @ dx - res_z) / p["D_eff"]
      return dx, dlam

    flag, dx, dlam = _refine_solve(
      n=self.n,
      m_a=self.m_a,
      r_x=r_x,
      r_z=r_z,
      D_x=D_x,
      D_true=D_true,
      has_zero_de=has_zero_de,
      mv_fn=mv,
      backsolve_fn=backsolve,
      fixed_params=fixed,
      settings=self.settings,
      name="nlp_dense_kkt",
    )
    dlam_e, dlam_i = _split_lam(dlam, self.m_e, self.m_i)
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

  # Strict upper triangle of H for sparse symmetric matrix-vector product H @ x = H_utri @ x + H_strict_utri.T @ x.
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
  ) -> tuple[Expr, dict[str, Expr]]:
    _, D_eff, _ = _d_true_and_eff(D_e, D_i, self.settings.cholesky_delta)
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
    return flag, {"Lt": Lt, "d": d}

  def solve(
    self,
    H_utri: Expr,
    A_all: Expr,
    D_x: Expr,
    D_e: Expr,
    D_i: Expr,
    factor_state: dict[str, Expr],
    r_x: Expr,
    r_e: Expr,
    r_i: Expr,
  ) -> tuple[Expr, Expr, Expr, Expr]:
    D_true, _, has_zero_de = _d_true_and_eff(D_e, D_i, self.settings.cholesky_delta)
    r_z = _combine_rhs(r_e, r_i)
    if self.m_a == 0:
      dx = self._fac.solve(factor_state["Lt"], factor_state["d"], -r_x)
      flag = where(all_finite(dx), const_int(LinsolFlag.SUCCESS), const_int(LinsolFlag.NAN))
      return flag, dx, zeros(0), zeros(0)

    fixed = {"H_utri": H_utri, "A_all": A_all, "Lt": factor_state["Lt"], "d": factor_state["d"]}

    def mv(x: Expr, lam: Expr, p: dict[str, Expr]) -> tuple[Expr, Expr]:
      hx = self._h_sym_mul(p["H_utri"], x) + p["D_x"] * x
      if self.m_a > 0 and p["A_all"].type.pattern is not None and p["A_all"].type.pattern.nnz > 0:
        hx = hx + p["A_all"].T @ lam
        ax = p["A_all"] @ x - p["D_true"] * lam
      else:
        ax = -p["D_true"] * lam
      return hx, ax

    def backsolve(res_x: Expr, res_z: Expr, p: dict[str, Expr]) -> tuple[Expr, Expr]:
      sol = self._fac.solve(p["Lt"], p["d"], concat([res_x, res_z]))
      return sol[: self.n], sol[self.n :]

    flag, dx, dlam = _refine_solve(
      n=self.n,
      m_a=self.m_a,
      r_x=r_x,
      r_z=r_z,
      D_x=D_x,
      D_true=D_true,
      has_zero_de=has_zero_de,
      mv_fn=mv,
      backsolve_fn=backsolve,
      fixed_params=fixed,
      settings=self.settings,
      name="nlp_sparse_kkt",
    )
    dlam_e, dlam_i = _split_lam(dlam, self.m_e, self.m_i)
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
    tmpl = SimpleNamespace(n=n, p=0, m=self.m_a, P_utri=H_tmpl, AT=empty_sparse(n, 0), GT=GT_tmpl)
    kkt_cls = SparseDataMultistageKKT if sparse_data else MultistageKKT
    self._kkt: MultistageKKT = kkt_cls(tmpl)  # type: ignore[arg-type]

  def _make_data(self, H_utri: Expr, A_all: Expr) -> SimpleNamespace:
    if self._gt_pat.nnz == 0:
      GT = empty_sparse(self.n, self.m_a)
    else:
      GT = pack(gather(stored_values(A_all), Expr.const(self._gt_perm)), self._gt_pat)
    return SimpleNamespace(n=self.n, p=0, m=self.m_a, P_utri=H_utri, AT=empty_sparse(self.n, 0), GT=GT)

  def factor(
    self,
    H_utri: Expr,
    A_all: Expr,
    D_x: Expr,
    D_e: Expr,
    D_i: Expr,
  ) -> tuple[Expr, dict[str, Expr]]:
    _, D_eff, _ = _d_true_and_eff(D_e, D_i, self.settings.cholesky_delta)
    data = self._make_data(H_utri, A_all)
    kkt = copy.copy(self._kkt)
    kkt.update_data(data, KKTUpdateOptions.KKT_UPDATE_P | KKTUpdateOptions.KKT_UPDATE_G)  # type: ignore[arg-type]
    ok = kkt.update_scalings_and_factor(data, Expr.const(1.0), D_x, D_eff)  # type: ignore[arg-type]
    state = {f: getattr(kkt, f) for f in kkt.solve_fields}
    flag = where(ok, const_int(LinsolFlag.SUCCESS), const_int(LinsolFlag.INDEFINITE))
    return flag, state

  def solve(
    self,
    H_utri: Expr,
    A_all: Expr,
    D_x: Expr,
    D_e: Expr,
    D_i: Expr,
    factor_state: dict[str, Expr],
    r_x: Expr,
    r_e: Expr,
    r_i: Expr,
  ) -> tuple[Expr, Expr, Expr, Expr]:
    D_true, _, has_zero_de = _d_true_and_eff(D_e, D_i, self.settings.cholesky_delta)
    r_z = _combine_rhs(r_e, r_i)
    meta = SimpleNamespace(n=self.n, p=0, m=self.m_a)
    if self.m_a == 0:
      kkt = with_values(self._kkt, **factor_state)
      dx, _, _ = kkt.solve(meta, -r_x, zeros(0), zeros(0))  # type: ignore[arg-type]
      flag = where(all_finite(dx), const_int(LinsolFlag.SUCCESS), const_int(LinsolFlag.NAN))
      return flag, dx, zeros(0), zeros(0)

    def mv(x: Expr, lam: Expr, p: dict[str, Expr]) -> tuple[Expr, Expr]:
      kkt = with_values(self._kkt, **{f: p[f] for f in self._kkt.solve_fields})
      Gx, GTlam = kkt.eval_G_xn_and_GT_xt(meta, 1.0, 1.0, x, lam)  # type: ignore[arg-type]
      return kkt.eval_P_x(meta, 1.0, x) + p["D_x"] * x + GTlam, Gx - p["D_true"] * lam  # type: ignore[arg-type]

    def backsolve(res_x: Expr, res_z: Expr, p: dict[str, Expr]) -> tuple[Expr, Expr]:
      kkt = with_values(self._kkt, **{f: p[f] for f in self._kkt.solve_fields})
      dx, _, dlam = kkt.solve(meta, res_x, zeros(0), res_z)  # type: ignore[arg-type]
      return dx, dlam

    flag, dx, dlam = _refine_solve(
      n=self.n,
      m_a=self.m_a,
      r_x=r_x,
      r_z=r_z,
      D_x=D_x,
      D_true=D_true,
      has_zero_de=has_zero_de,
      mv_fn=mv,
      backsolve_fn=backsolve,
      fixed_params=factor_state,
      settings=self.settings,
      name="nlp_block_kkt",
    )
    dlam_e, dlam_i = _split_lam(dlam, self.m_e, self.m_i)
    return flag, dx, dlam_e, dlam_i


__all__ = [
  "AugmentedKKT",
  "BlockAugmentedKKT",
  "DenseAugmentedKKT",
  "SparseAugmentedKKT",
]
