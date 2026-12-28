"""General stagewise Riccati recursion linear solver for ``nlp_ipm`` over any ``StageLayout``.

Implements the backward/forward Riccati recursion of Vanroye et al. (2023) [F23] with
``sc.scan`` over consecutive identical stage segments (giving O(1) generated C size in horizon N),
Woodbury-Cholesky soft-dynamics elimination for restoration (exact no-op when ``D_d == 0``),
penalized local equalities/inequalities, and iterative refinement to machine precision.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated, Any

import numpy as np

from .... import linalg
from ....function.annotated import DenseTensor
from ....function.model import Function
from ....function.sugar import scan
from ....ir.expr import Expr, concat, diag, equal, gather, index_set, pack, values as stored_values, where
from ....ir.types import CanonicalPattern, SparsityPattern, TensorType
from ...stages import StageLayout
from ..common import BOOL, F64, Outlined, all_true, const_bool, const_int, index, std_max, zeros
from . import LinsolFlag, combine_rhs, d_true_and_eff, refine_solve, split_lam


@dataclass(frozen=True)
class _StageSegment:
  """One maximal contiguous run of stages ``start..stop-1`` sharing ``(nx, nu, nx_next, m_loc)``."""

  start: int
  stop: int
  nx: int
  nu: int
  nx_next: int
  m_loc: int
  # Gather/scatter tables mapping global sparse values to dense batched stage tensors
  h_src: np.ndarray
  h_dst: np.ndarray
  b_src: np.ndarray
  b_dst: np.ndarray
  e_src: np.ndarray
  e_dst: np.ndarray
  c_src: np.ndarray
  c_dst: np.ndarray
  # Variable and row index tables for vectorized gather/scatter across the segment
  z_idx: np.ndarray  # (L, nz)
  dyn_idx: np.ndarray  # (L, nx_next)
  loc_idx: np.ndarray  # (L, m_loc)

  @property
  def length(self) -> int:
    return self.stop - self.start

  @property
  def nz(self) -> int:
    return self.nx + self.nu


def _scatter_batched(vals: Expr, src: np.ndarray, dst: np.ndarray, shape: tuple[int, ...]) -> Expr:
  """Scatter ``vals[src]`` into a zero tensor of ``shape`` at flat positions ``dst``."""
  size = int(np.prod(shape))
  if src.size == 0:
    return Expr.const(np.zeros(shape))
  buf = index_set(zeros(size), index(dst), gather(vals, index(src)))
  return buf.reshape(shape)


def _symmetrize_stage(H_tri: Expr) -> Expr:
  """Reflect upper triangle of a dense ``(L, nz, nz)`` (or ``(nz, nz)``) matrix into a full symmetric matrix."""
  if len(H_tri.shape) == 2:
    return H_tri + H_tri.T - diag(diag(H_tri))
  L, nz, _ = H_tri.shape
  i, j = np.indices((nz, nz))
  hi = np.maximum(i, j)
  lo = np.minimum(i, j)
  # Upper triangle has row = lo, col = hi
  flat_tri = (lo * nz + hi).ravel()
  offsets = (np.arange(L, dtype=np.int64) * (nz * nz))[:, None]
  idx = (offsets + flat_tri[None, :]).ravel()
  return gather(H_tri.ravel(), index(idx)).reshape((L, nz, nz))


def _woodbury_p(P: Expr, Dd: Expr) -> tuple[Expr, Expr, Expr, Expr]:
  """Compute ``W = I + diag(d) P diag(d) = Lw Lw^T`` and ``V = Lw^-1 (d P)``, ``P_tilde = P - V^T V``.

  Exact no-op (``Lw = I, V = 0, P_tilde = P``) when ``Dd == 0``; exact Schur complement of soft
  dynamics slacks when ``Dd > 0``.
  """
  nx = P.shape[0]
  d = std_max(Expr.const(0.0), Dd).sqrt()
  W = Expr.const(np.eye(nx)) + (d[:, None] * P) * d[None, :]
  Lw, st = linalg.cholesky(W)
  ok = equal(st, const_int(0))
  V = linalg.solve_triangular(Lw, d[:, None] * P, lower=True)
  Pt = P - V.T @ V
  Pt = Expr.const(0.5) * (Pt + Pt.T)
  return Pt, Lw, V, ok


def _build_stage_extractors(
  *,
  n: int,
  m_a: int,
  hess_pat: CanonicalPattern,
  a_all_pat: CanonicalPattern,
  orig_to_all: dict[int, int],
  layout: StageLayout,
) -> tuple[tuple[_StageSegment, ...], _StageSegment, np.ndarray, CanonicalPattern, np.ndarray]:
  """Build segment descriptors, terminal descriptor, variable offsets, and strict-upper H map."""
  N = layout.N

  offsets = np.zeros(N + 2, dtype=np.int64)
  for k in range(N + 1):
    offsets[k + 1] = offsets[k] + layout.nx[k] + layout.nu[k]
  if int(offsets[N + 1]) != n:
    raise ValueError(f"Riccati: StageLayout total variables {int(offsets[N + 1])} != problem n={n}")

  dyn_rows = [np.array([orig_to_all[r] for r in layout.dynamics[k]], dtype=np.int64) for k in range(N)]
  loc_rows = [np.array([orig_to_all[r] for r in (*layout.eq[k], *layout.ineq[k])], dtype=np.int64) for k in range(N + 1)]

  # Verify every row of A_all is accounted for by dynamics or local stage constraints.
  covered = set()
  for arr in (*dyn_rows, *loc_rows):
    covered.update(arr.tolist())
  if len(covered) != m_a:
    raise ValueError(f"Riccati: StageLayout covers {len(covered)} of {m_a} constraints; global coupling constraints are not supported")

  # Lookup tables for sparse H_utri and A_all entries
  h_r, h_c = np.asarray(hess_pat.rows, dtype=np.int64), np.asarray(hess_pat.cols, dtype=np.int64)
  h_slot = {(int(r), int(c)): idx for idx, (r, c) in enumerate(zip(h_r, h_c, strict=True))}
  a_r, a_c = np.asarray(a_all_pat.rows, dtype=np.int64), np.asarray(a_all_pat.cols, dtype=np.int64)
  a_slot = {(int(r), int(c)): idx for idx, (r, c) in enumerate(zip(a_r, a_c, strict=True))}

  def make_segment(start: int, stop: int, *, is_terminal: bool = False) -> _StageSegment:
    L = stop - start
    nx = layout.nx[start]
    nu = layout.nu[start]
    nz = nx + nu
    nx_next = 0 if is_terminal else layout.nx[start + 1]
    m_loc = int(loc_rows[start].size)

    h_src, h_dst = [], []
    b_src, b_dst = [], []
    e_src, e_dst = [], []
    c_src, c_dst = [], []
    z_idx = np.zeros((L, nz), dtype=np.int64)
    dyn_idx = np.zeros((L, nx_next), dtype=np.int64)
    loc_idx = np.zeros((L, m_loc), dtype=np.int64)

    for s_i, k in enumerate(range(start, stop)):
      off = int(offsets[k])
      z_idx[s_i] = np.arange(off, off + nz, dtype=np.int64)
      # Stage upper-triangular Hessian block
      for r_l in range(nz):
        for c_l in range(r_l, nz):
          pos = h_slot.get((off + r_l, off + c_l))
          if pos is not None:
            h_src.append(pos)
            h_dst.append(s_i * nz * nz + r_l * nz + c_l)
      # Dynamics rows (for k < N)
      if not is_terminal:
        off_n = int(offsets[k + 1])
        d_rows = dyn_rows[k]
        dyn_idx[s_i] = d_rows
        for i_d, row in enumerate(d_rows.tolist()):
          for c_l in range(nz):
            pos = a_slot.get((row, off + c_l))
            if pos is not None:
              b_src.append(pos)
              b_dst.append(s_i * nx_next * nz + i_d * nz + c_l)
          pos_e = a_slot.get((row, off_n + i_d))
          if pos_e is not None:
            e_src.append(pos_e)
            e_dst.append(s_i * nx_next + i_d)
      # Local constraint rows
      l_rows = loc_rows[k]
      loc_idx[s_i] = l_rows
      for i_l, row in enumerate(l_rows.tolist()):
        for c_l in range(nz):
          pos = a_slot.get((row, off + c_l))
          if pos is not None:
            c_src.append(pos)
            c_dst.append(s_i * m_loc * nz + i_l * nz + c_l)

    return _StageSegment(
      start=start,
      stop=stop,
      nx=nx,
      nu=nu,
      nx_next=nx_next,
      m_loc=m_loc,
      h_src=np.asarray(h_src, dtype=np.int64),
      h_dst=np.asarray(h_dst, dtype=np.int64),
      b_src=np.asarray(b_src, dtype=np.int64),
      b_dst=np.asarray(b_dst, dtype=np.int64),
      e_src=np.asarray(e_src, dtype=np.int64),
      e_dst=np.asarray(e_dst, dtype=np.int64),
      c_src=np.asarray(c_src, dtype=np.int64),
      c_dst=np.asarray(c_dst, dtype=np.int64),
      z_idx=z_idx,
      dyn_idx=dyn_idx,
      loc_idx=loc_idx,
    )

  # Group stages 0..N-1 into maximal identical-shape segments
  segments: list[_StageSegment] = []
  k = 0
  while k < N:
    sig = (layout.nx[k], layout.nu[k], layout.nx[k + 1], int(loc_rows[k].size))
    end = k + 1
    while end < N and (layout.nx[end], layout.nu[end], layout.nx[end + 1], int(loc_rows[end].size)) == sig:
      end += 1
    segments.append(make_segment(k, end, is_terminal=False))
    k = end

  term = make_segment(N, N + 1, is_terminal=True)

  # Strict upper triangle of H for sparse residual evaluation in iterative refinement
  strict = np.flatnonzero(h_r < h_c)
  h_strict_pat, h_strict_perm = SparsityPattern((n, n), tuple(h_r[strict].tolist()), tuple(h_c[strict].tolist())).canonicalize()
  h_strict_gather = strict[np.asarray(h_strict_perm, dtype=np.int64)]
  return tuple(segments), term, offsets, h_strict_pat, h_strict_gather


def _ann(shape: tuple[int, ...], dtype: Any = F64) -> Any:
  return Annotated[DenseTensor, TensorType(shape, dtype)]


class RiccatiAugmentedKKT:
  """Stagewise Riccati recursion over ``StageLayout`` with ``sc.scan`` and iterative refinement."""

  def __init__(
    self,
    *,
    n: int,
    m_e: int,
    m_i: int,
    hess_pat: CanonicalPattern,
    a_all_pat: CanonicalPattern,
    orig_to_all: dict[int, int],
    layout: StageLayout,
    cholesky_delta: float = 1e-8,
    it_ref_max_iter: int = 15,
    it_ref_tol: float = 1e-10,
  ) -> None:
    self.n, self.m_e, self.m_i = n, m_e, m_i
    self.m_a = self.m_e + self.m_i
    self._delta = cholesky_delta
    self._it_ref_max_iter = it_ref_max_iter
    self._it_ref_tol = it_ref_tol
    self.layout = layout
    self._segments, self._term, self._offsets, self._h_strict_pat, self._h_strict_gather = _build_stage_extractors(
      n=n, m_a=self.m_a, hess_pat=hess_pat, a_all_pat=a_all_pat, orig_to_all=orig_to_all, layout=layout
    )

    # Pre-build per-segment scan body Functions once so generated C is O(1) in horizon N!
    self._fac_bodies: list[Function] = [self._build_seg_factor_fn(seg, s_idx) for s_idx, seg in enumerate(self._segments)]
    self._bwd_bodies: list[Function] = [self._build_seg_bwd_fn(seg, s_idx) for s_idx, seg in enumerate(self._segments)]
    self._fwd_bodies: list[Function] = [self._build_seg_fwd_fn(seg, s_idx) for s_idx, seg in enumerate(self._segments)]
    self._outlined_factor: Outlined | None = None
    self._outlined_sub: Outlined | None = None

  def _build_seg_factor_fn(self, seg: _StageSegment, s_idx: int) -> Function:
    nx, nu, nz, nxn, ml = seg.nx, seg.nu, seg.nz, seg.nx_next, seg.m_loc
    in_specs = (
      _ann((nxn, nxn)),  # P_next
      _ann((), BOOL),  # ok
      _ann((nz, nz)),  # H_k
      _ann((nxn, nz)),  # A_eff_k
      _ann((ml, nz)),  # C_k
      _ann((nz,)),  # Dx_k
      _ann((nxn,)),  # Dd_eff_k
      _ann((ml,)),  # Dloc_eff_k
    )

    def body(P_next: Expr, ok: Expr, H_k: Expr, A_eff: Expr, C_k: Expr, Dx_k: Expr, Dd_eff: Expr, Dloc_eff: Expr):
      Pt, Lw, V, ok_w = _woodbury_p(P_next, Dd_eff)
      M = H_k + diag(Dx_k) + A_eff.T @ (Pt @ A_eff)
      if ml > 0:
        M = M + C_k.T @ (C_k / Dloc_eff[:, None])
      M = Expr.const(0.5) * (M + M.T)
      Q = M[:nx, :nx]
      if nu > 0:
        S = M[nx:, :nx]
        R = M[nx:, nx:]
        L_u, st = linalg.cholesky(R)
        ok_u = equal(st, const_int(0))
        K = linalg.solve_triangular(L_u, S, lower=True)
        P_k = Q - K.T @ K
        P_k = Expr.const(0.5) * (P_k + P_k.T)
      else:
        L_u = Expr.const(np.zeros((0, 0)))
        K = Expr.const(np.zeros((0, nx)))
        ok_u = const_bool(True)
        P_k = Q
      return P_k, ok & ok_w & ok_u, P_next, Pt, Lw, V, L_u, K

    return Function.build(body, in_specs, name=f"riccati_fac_seg{s_idx}")

  def _build_seg_bwd_fn(self, seg: _StageSegment, s_idx: int) -> Function:
    nx, nu, nz, nxn = seg.nx, seg.nu, seg.nz, seg.nx_next
    in_specs = (
      _ann((nxn,)),  # p_next
      _ann((nz,)),  # m_k
      _ann((nxn,)),  # b_eff_k
      _ann((nxn, nz)),  # A_eff_k
      _ann((nxn, nxn)),  # Pt
      _ann((nxn, nxn)),  # Lw
      _ann((nxn, nxn)),  # V
      _ann((nxn,)),  # Dd_eff
      _ann((nu, nu)),  # L_u
      _ann((nu, nx)),  # K
    )

    def body(p_next: Expr, m_k: Expr, b_eff: Expr, A_eff: Expr, Pt: Expr, Lw: Expr, V: Expr, Dd_eff: Expr, L_u: Expr, K: Expr):
      d = std_max(Expr.const(0.0), Dd_eff).sqrt()
      pt = p_next - V.T @ linalg.solve_triangular(Lw, d * p_next, lower=True)
      r = m_k + A_eff.T @ (pt + Pt @ b_eff)
      if nu > 0:
        k_vec = linalg.solve_triangular(L_u, r[nx:], lower=True)
        p_k = r[:nx] - K.T @ k_vec
      else:
        k_vec = zeros(0)
        p_k = r[:nx]
      return p_k, p_next, k_vec

    return Function.build(body, in_specs, name=f"riccati_bwd_seg{s_idx}")

  def _build_seg_fwd_fn(self, seg: _StageSegment, s_idx: int) -> Function:
    nx, nu, nxn = seg.nx, seg.nu, seg.nx_next
    nz = nx + nu
    in_specs = (
      _ann((nx,)),  # x_k
      _ann((nxn,)),  # p_next
      _ann((nu,)),  # k_vec
      _ann((nxn,)),  # b_eff
      _ann((nxn, nz)),  # A_eff
      _ann((nxn, nxn)),  # P_next
      _ann((nxn, nxn)),  # Lw
      _ann((nxn,)),  # Dd_eff
      _ann((nu, nu)),  # L_u
      _ann((nu, nx)),  # K
    )

    def body(x_k: Expr, p_next: Expr, k_vec: Expr, b_eff: Expr, A_eff: Expr, P_next: Expr, Lw: Expr, Dd_eff: Expr, L_u: Expr, K: Expr):
      if nu > 0:
        u_k = -linalg.solve_triangular(L_u.T, k_vec + K @ x_k, lower=False)
        z_k = concat([x_k, u_k])
      else:
        z_k = x_k
      y_k = A_eff @ z_k + b_eff
      d = std_max(Expr.const(0.0), Dd_eff).sqrt()
      # x_next = y_k - d * Lw^-T Lw^-1 (d * (p_next + P_next @ y_k))
      q_w = linalg.solve_triangular(Lw, d * (p_next + P_next @ y_k), lower=True)
      x_next = y_k - d * linalg.solve_triangular(Lw.T, q_w, lower=False)
      lam_d_tilde = -(p_next + P_next @ x_next)
      return x_next, z_k, lam_d_tilde

    return Function.build(body, in_specs, name=f"riccati_fwd_seg{s_idx}")

  def _extract_stage_data(self, H_utri: Expr, A_all: Expr, D_x: Expr, D_e: Expr, D_eff: Expr) -> dict[str, Expr]:
    h_vals = stored_values(H_utri) if H_utri.type.pattern is not None and H_utri.type.pattern.nnz > 0 else zeros(0)
    a_vals = stored_values(A_all) if A_all.type.pattern is not None and A_all.type.pattern.nnz > 0 else zeros(0)
    out: dict[str, Expr] = {}
    e_valid = const_bool(True)
    for s_idx, seg in enumerate(self._segments):
      L, nz, nxn, ml = seg.length, seg.nz, seg.nx_next, seg.m_loc
      H_tri = _scatter_batched(h_vals, seg.h_src, seg.h_dst, (L, nz, nz))
      out[f"H_{s_idx}"] = _symmetrize_stage(H_tri)
      B_raw = _scatter_batched(a_vals, seg.b_src, seg.b_dst, (L, nxn, nz))
      E_raw = _scatter_batched(a_vals, seg.e_src, seg.e_dst, (L, nxn))
      e_nz = E_raw.abs() > Expr.const(1e-30)
      e_valid = e_valid & all_true(e_nz)
      E_diag = where(e_nz, E_raw, Expr.const(1.0))
      out[f"E_{s_idx}"] = E_diag
      out[f"A_{s_idx}"] = -B_raw / E_diag[:, :, None]
      out[f"C_{s_idx}"] = _scatter_batched(a_vals, seg.c_src, seg.c_dst, (L, ml, nz)) if ml > 0 else Expr.const(np.zeros((L, 0, nz)))
      out[f"Dx_{s_idx}"] = gather(D_x, index(seg.z_idx.ravel())).reshape((L, nz))
      Dd_raw = gather(D_e, index(seg.dyn_idx.ravel())).reshape((L, nxn)) if self.m_e > 0 else Expr.const(np.zeros((L, nxn)))
      out[f"Dd_{s_idx}"] = Dd_raw / (E_diag * E_diag)
      out[f"Dloc_{s_idx}"] = gather(D_eff, index(seg.loc_idx.ravel())).reshape((L, ml)) if ml > 0 else Expr.const(np.zeros((L, 0)))
    out["e_valid"] = e_valid

    # Terminal stage
    t = self._term
    H_t = _symmetrize_stage(_scatter_batched(h_vals, t.h_src, t.h_dst, (1, t.nz, t.nz))[0])
    out["H_N"] = H_t
    out["C_N"] = _scatter_batched(a_vals, t.c_src, t.c_dst, (1, t.m_loc, t.nz))[0] if t.m_loc > 0 else Expr.const(np.zeros((0, t.nz)))
    out["Dx_N"] = gather(D_x, index(t.z_idx.ravel()))
    out["Dloc_N"] = gather(D_eff, index(t.loc_idx.ravel())) if t.m_loc > 0 else zeros(0)
    return out

  def _factor_impl(self, v: dict[str, Expr]) -> dict[str, Expr]:
    t = self._term
    # Terminal stage M_N and elimination of terminal controls (if nu_N > 0)
    M_N = v["H_N"] + diag(v["Dx_N"])
    if t.m_loc > 0:
      M_N = M_N + v["C_N"].T @ (v["C_N"] / v["Dloc_N"][:, None])
    M_N = Expr.const(0.5) * (M_N + M_N.T)
    ok = const_bool(True)
    if t.nu > 0:
      Q_N = M_N[: t.nx, : t.nx]
      S_N = M_N[t.nx :, : t.nx]
      R_N = M_N[t.nx :, t.nx :]
      L_N, st_N = linalg.cholesky(R_N)
      ok = ok & equal(st_N, const_int(0))
      K_N = linalg.solve_triangular(L_N, S_N, lower=True)
      P = Q_N - K_N.T @ K_N
      P = Expr.const(0.5) * (P + P.T)
    else:
      L_N = Expr.const(np.zeros((0, 0)))
      K_N = Expr.const(np.zeros((0, t.nx)))
      P = M_N

    out: dict[str, Expr] = {"L_N": L_N, "K_N": K_N}
    for s_idx in reversed(range(len(self._segments))):
      seg = self._segments[s_idx]
      args = (v[f"H_{s_idx}"], v[f"A_{s_idx}"], v[f"C_{s_idx}"], v[f"Dx_{s_idx}"], v[f"Dd_{s_idx}"], v[f"Dloc_{s_idx}"])
      if seg.length == 1:
        P, ok, p_next, pt, lw, vm, l_u, k_m = self._fac_bodies[s_idx](P, ok, *(a[0] for a in args))
        P_nexts, Pts, Lws, Vs, L_us, Ks = (x[None] for x in (p_next, pt, lw, vm, l_u, k_m))
      else:
        (P, ok), (P_nexts, Pts, Lws, Vs, L_us, Ks) = scan(
          self._fac_bodies[s_idx],
          (P, ok),
          args,
          length=seg.length,
          reverse=True,
        )
      out[f"Pnext_{s_idx}"] = P_nexts
      out[f"Pt_{s_idx}"] = Pts
      out[f"Lw_{s_idx}"] = Lws
      out[f"V_{s_idx}"] = Vs
      out[f"Lu_{s_idx}"] = L_us
      out[f"K_{s_idx}"] = Ks

    # Initial state x_0 solve: P_0 = L_0 L_0^T
    L_0, st_0 = linalg.cholesky(P)
    ok = ok & v["e_valid"] & equal(st_0, const_int(0))
    out["L_0"] = L_0
    out["P_0"] = P
    out["ok"] = ok
    return out

  def _substitute_impl(self, v: dict[str, Expr]) -> dict[str, Expr]:
    """One O(N) backward + forward Riccati substitution for ``[H+Dx, A^T; A, -D_eff] [dx; dlam] = [res_x; res_z]``."""
    # Note sign convention: input (res_x, res_z) is the RHS of [H+Dx, A^T; A, -D_eff] [dx; dlam] = [res_x; res_z],
    # i.e. standard minimization form has m = -res_x - C^T Dloc^-1 res_loc and b_eff = res_dyn / E_diag!
    res_x, res_z = v["res_x"], v["res_z"]
    t = self._term
    m_N = -gather(res_x, index(t.z_idx.ravel()))
    if t.m_loc > 0:
      r_loc_N = gather(res_z, index(t.loc_idx.ravel()))
      m_N = m_N - v["C_N"].T @ (r_loc_N / v["Dloc_N"])
    if t.nu > 0:
      k_N = linalg.solve_triangular(v["L_N"], m_N[t.nx :], lower=True)
      p = m_N[: t.nx] - v["K_N"].T @ k_N
    else:
      k_N = zeros(0)
      p = m_N[: t.nx]

    # Backward RHS sweep over segments
    p_nexts_list: list[Expr] = []
    k_vecs_list: list[Expr] = []
    b_effs_list: list[Expr] = []
    for s_idx in reversed(range(len(self._segments))):
      seg = self._segments[s_idx]
      L, nz, nxn, ml = seg.length, seg.nz, seg.nx_next, seg.m_loc
      m_seg = -gather(res_x, index(seg.z_idx.ravel())).reshape((L, nz))
      if ml > 0:
        r_loc_seg = gather(res_z, index(seg.loc_idx.ravel())).reshape((L, ml))
        # m_seg -= C_seg^T (r_loc_seg / Dloc_seg)
        scaled = (r_loc_seg / v[f"Dloc_{s_idx}"])[:, :, None]
        m_seg = m_seg - (v[f"C_{s_idx}"] * scaled).sum(axis=1)
      b_eff_seg = gather(res_z, index(seg.dyn_idx.ravel())).reshape((L, nxn)) / v[f"E_{s_idx}"]
      bwd_args = (
        m_seg,
        b_eff_seg,
        v[f"A_{s_idx}"],
        v[f"Pt_{s_idx}"],
        v[f"Lw_{s_idx}"],
        v[f"V_{s_idx}"],
        v[f"Dd_{s_idx}"],
        v[f"Lu_{s_idx}"],
        v[f"K_{s_idx}"],
      )
      if L == 1:
        p, p_n1, k_v1 = self._bwd_bodies[s_idx](p, *(a[0] for a in bwd_args))
        p_nexts, k_vecs = p_n1[None], k_v1[None]
      else:
        (p,), (p_nexts, k_vecs) = scan(
          self._bwd_bodies[s_idx],
          (p,),
          bwd_args,
          length=L,
          reverse=True,
        )
      p_nexts_list.insert(0, p_nexts)
      k_vecs_list.insert(0, k_vecs)
      b_effs_list.insert(0, b_eff_seg)

    # Initial state x_0 = -P_0^-1 p_0
    x_cur = -linalg.solve_triangular(v["L_0"].T, linalg.solve_triangular(v["L_0"], p, lower=True), lower=False)

    # Forward sweep over segments
    dx = zeros(self.n)
    dlam = zeros(self.m_a)
    for s_idx, seg in enumerate(self._segments):
      L, nxn, ml = seg.length, seg.nx_next, seg.m_loc
      fwd_args = (
        p_nexts_list[s_idx],
        k_vecs_list[s_idx],
        b_effs_list[s_idx],
        v[f"A_{s_idx}"],
        v[f"Pnext_{s_idx}"],
        v[f"Lw_{s_idx}"],
        v[f"Dd_{s_idx}"],
        v[f"Lu_{s_idx}"],
        v[f"K_{s_idx}"],
      )
      if L == 1:
        x_cur, z_1, ld_1 = self._fwd_bodies[s_idx](x_cur, *(a[0] for a in fwd_args))
        z_seg, lam_d_tilde = z_1[None], ld_1[None]
      else:
        (x_cur,), (z_seg, lam_d_tilde) = scan(
          self._fwd_bodies[s_idx],
          (x_cur,),
          fwd_args,
          length=L,
        )
      dx = index_set(dx, index(seg.z_idx.ravel()), z_seg.ravel())
      lam_d = lam_d_tilde / v[f"E_{s_idx}"]
      dlam = index_set(dlam, index(seg.dyn_idx.ravel()), lam_d.ravel())
      if ml > 0:
        r_loc_seg = gather(res_z, index(seg.loc_idx.ravel())).reshape((L, ml))
        cz = (v[f"C_{s_idx}"] * z_seg[:, None, :]).sum(axis=2)
        lam_loc = (cz - r_loc_seg) / v[f"Dloc_{s_idx}"]
        dlam = index_set(dlam, index(seg.loc_idx.ravel()), lam_loc.ravel())

    # Terminal stage z_N and local multipliers
    if t.nu > 0:
      u_N = -linalg.solve_triangular(v["L_N"].T, k_N + v["K_N"] @ x_cur, lower=False)
      z_N = concat([x_cur, u_N])
    else:
      z_N = x_cur
    dx = index_set(dx, index(t.z_idx.ravel()), z_N)
    if t.m_loc > 0:
      r_loc_N = gather(res_z, index(t.loc_idx.ravel()))
      lam_loc_N = (v["C_N"] @ z_N - r_loc_N) / v["Dloc_N"]
      dlam = index_set(dlam, index(t.loc_idx.ravel()), lam_loc_N)
    return {"dx": dx, "dlam": dlam}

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
    _, D_eff, _ = d_true_and_eff(D_e, D_i, self._delta)
    stage_data = self._extract_stage_data(H_utri, A_all, D_x, D_e, D_eff)
    if self._outlined_factor is None:
      self._outlined_factor = Outlined(self._factor_impl, "riccati_factor")
    fac = self._outlined_factor(stage_data)
    ok = fac["ok"]
    # Carry both factor blocks and extracted stage blocks needed for substitution
    keep_stage = {k: v for k, v in stage_data.items() if not k.startswith("H_") and not k.startswith("Dx_")}
    state = {**keep_stage, **{k: v for k, v in fac.items() if k != "ok"}}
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
    D_true, _, has_zero_de = d_true_and_eff(D_e, D_i, self._delta)
    r_z = combine_rhs(r_e, r_i)
    if self._outlined_sub is None:
      self._outlined_sub = Outlined(self._substitute_impl, "riccati_sub")
    sub_fn = self._outlined_sub
    fac_keys = tuple(factor_state)
    fixed = {"H_utri": H_utri, "A_all": A_all, **factor_state}

    def mv(x: Expr, lam: Expr, p: dict[str, Expr]) -> tuple[Expr, Expr]:
      hx = self._h_sym_mul(p["H_utri"], x) + p["D_x"] * x
      if self.m_a > 0 and p["A_all"].type.pattern is not None and p["A_all"].type.pattern.nnz > 0:
        hx = hx + p["A_all"].T @ lam
        ax = p["A_all"] @ x - p["D_true"] * lam
      else:
        ax = -p["D_true"] * lam
      return hx, ax

    def backsolve(res_x: Expr, res_z: Expr, p: dict[str, Expr]) -> tuple[Expr, Expr]:
      out = sub_fn({"res_x": res_x, "res_z": res_z, **{k: p[k] for k in fac_keys}})
      return out["dx"], out["dlam"]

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
      fixed_params=fixed,
      max_iter=self._it_ref_max_iter,
      tol_rel=self._it_ref_tol,
      name="nlp_riccati_kkt",
    )
    dlam_e, dlam_i = split_lam(dlam, self.m_e, self.m_i)
    return flag, dx, dlam_e, dlam_i


__all__ = ["RiccatiAugmentedKKT"]
