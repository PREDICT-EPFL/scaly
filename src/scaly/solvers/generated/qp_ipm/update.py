"""Pure functional setup, partial updates, C-struct specs, and matrix-interface builder for ``qp_ipm`` (PIQP 0.7.0, Copyright (c) 2023, EPFL, BSD-2)."""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np

from ....function.concrete import ConcreteFunction
from ....function.model import Function
from ....function.spec import _Leaf, _Tuple
from ....ir.expr import Expr, all_ as sc_all, diag, equal, maximum, norm_inf, triu, where, zeros
from ....ir.layout import sparse_layout
from ....ir.types import SparsityPattern, TensorType
from ...stats import ScalySolveStatus
from ..common import F64, I32, INF, const_bool
from ..kkt import KKTMatrices
from .data import (
  DENSE,
  MULTISTAGE_DENSE_BLOCKS,
  MULTISTAGE_DENSE_BLOCKS_SPARSE_DATA,
  SPARSE,
  QPBackend,
  QPForm,
  check_input_data,
  pack_bound_side,
  pack_box_side,
)
from .iteration import solve as solve_impl
from .preconditioner import equilibrate, scale_matrix, scale_P, scale_values
from .types import (
  FROM_SCALY_STATUS,
  TO_SCALY_STATUS,
  CostData,
  EqData,
  IneqData,
  Info,
  QPData,
  QPSettings,
  Scaling,
  Variables,
)

RAW_INPUTS = ("P", "c", "A", "b", "G", "h_l", "h_u", "x_l", "x_u")
SOLUTION_FIELDS = Variables._fields
INFO_FIELDS = tuple(f for f in Info._fields if f != "status")
_INTEGER_INFO = frozenset({"iter", "factor_retries", "no_primal_update", "no_dual_update"})


class VectorData(NamedTuple):
  """Scaled vector fields returned by ``update_vectors`` without touching any matrix or KKT term."""

  c: Expr
  b: Expr
  h_l: Expr
  h_u: Expr
  x_l: Expr
  x_u: Expr
  h_l_mask: Expr
  h_u_mask: Expr
  x_l_mask: Expr
  x_u_mask: Expr
  bounds_crossed: Expr
  bounds_nan: Expr


def _tiny_cost_boost(form_or_backend: QPBackend, P_utri: Expr, c: Expr, threshold: float) -> tuple[Expr, Expr, Expr]:
  if threshold <= 0.0:
    return P_utri, c, Expr.const(1.0)
  p_norm = norm_inf(P_utri.values()) if form_or_backend.is_sparse else norm_inf(P_utri)
  cost_mag = maximum(p_norm, norm_inf(c))
  is_tiny = (cost_mag > 0.0) & (cost_mag < threshold)
  boost = where(is_tiny, 1.0 / where(cost_mag > 0.0, cost_mag, 1.0), 1.0)
  return scale_values(P_utri, boost), c * boost, boost


def setup(
  P: Expr,
  c: Expr,
  A: Expr | None = None,
  b: Expr | None = None,
  G: Expr | None = None,
  h_l: Expr | None = None,
  h_u: Expr | None = None,
  x_l: Expr | None = None,
  x_u: Expr | None = None,
  *,
  h_l_idx: np.ndarray | None = None,
  h_u_idx: np.ndarray | None = None,
  x_l_idx: np.ndarray | None = None,
  x_u_idx: np.ndarray | None = None,
  h_l_mask: Expr | None = None,
  h_u_mask: Expr | None = None,
  x_l_mask: Expr | None = None,
  x_u_mask: Expr | None = None,
  bounds_crossed: Expr | None = None,
  bounds_nan: Expr | None = None,
  settings: QPSettings,
  backend: QPBackend,
) -> tuple[QPForm, QPData]:
  """PIQP 0.7.0 ``setup_impl`` returning immutable static ``QPForm`` and symbolic ``QPData``."""
  n = P.shape[0]
  p = A.shape[0] if A is not None else 0
  m = G.shape[0] if G is not None else 0
  check_input_data(n, p, m, P, c, A, b, G, h_l, h_u, x_l, x_u, setup=True)

  P_utri = triu(P)
  AT = backend.transpose(A) if A is not None else backend.zero_matrix(n, 0)
  GT = backend.transpose(G) if G is not None else backend.zero_matrix(n, 0)
  b_vec = b if b is not None else zeros(0)

  finite = lambda bound, idx, size: (
    np.unique(np.asarray(np.arange(size) if idx is None else idx, dtype=np.int64)) if bound is not None else np.zeros(0, dtype=np.int64)
  )
  h_l_fin = finite(h_l, h_l_idx, m)
  h_u_fin = finite(h_u, h_u_idx, m)
  x_l_fin = finite(x_l, x_l_idx, n)
  x_u_fin = finite(x_u, x_u_idx, n)

  disabled = np.setdiff1d(np.arange(m, dtype=np.int64), np.union1d(h_l_fin, h_u_fin))
  h_l_idx_eff = np.union1d(h_l_fin, disabled) if disabled.size > 0 else h_l_fin
  h_u_idx_eff = np.union1d(h_u_fin, disabled) if disabled.size > 0 else h_u_fin

  h_l_v, h_l_m = pack_bound_side(h_l, h_l_fin, disabled, -1.0, h_l_mask)
  h_u_v, h_u_m = pack_bound_side(h_u, h_u_fin, disabled, 1.0, h_u_mask)
  x_l_v, x_l_m = pack_box_side(x_l, x_l_fin, x_l_mask)
  x_u_v, x_u_m = pack_box_side(x_u, x_u_fin, x_u_mask)

  # Zero out statically disabled rows of G before equilibration.
  if disabled.size > 0 and m > 0:
    if not backend.is_sparse:
      keep = np.ones(m, dtype=np.float64)
      keep[disabled] = 0.0
      GT = GT * Expr.const(keep)[None, :]
    else:
      from ..kkt.sparse import pattern_of
      from ....ir.expr import index_set, pack
      from ..common import index

      pat = pattern_of(GT)
      in_dis = np.flatnonzero(np.isin(np.asarray(pat.cols, dtype=np.int64), disabled))
      if in_dis.size > 0:
        GT = pack(index_set(GT.values(), index(in_dis), zeros(int(in_dis.size))), pat)

  P_utri, c_vec, cost_boost = _tiny_cost_boost(backend, P_utri, c, settings.tiny_cost_threshold)

  P_s, AT_s, GT_s, c_s, b_s, h_l_s, h_u_s, x_l_s, x_u_s, scaling = equilibrate(
    backend,
    n,
    p,
    m,
    P_utri,
    AT,
    GT,
    c_vec,
    b_vec,
    h_l_v,
    h_u_v,
    x_l_v,
    x_u_v,
    h_l_idx=h_l_idx_eff,
    h_u_idx=h_u_idx_eff,
    x_l_idx=x_l_fin,
    x_u_idx=x_u_fin,
    cost_boost=cost_boost,
    scale_cost=settings.preconditioner_scale_cost,
    max_iter=settings.preconditioner_iter,
  )

  mats = KKTMatrices(P_s, AT_s, GT_s)
  form = QPForm.build(
    n=n,
    p=p,
    m=m,
    mats=mats,
    backend=backend,
    h_l_finite=h_l_fin,
    h_u_finite=h_u_fin,
    x_l_finite=x_l_fin,
    x_u_finite=x_u_fin,
    has_h_l_mask=h_l_mask is not None,
    has_h_u_mask=h_u_mask is not None,
    has_x_l_mask=x_l_mask is not None,
    has_x_u_mask=x_u_mask is not None,
  )
  prep = form.kkt.prepare(mats)
  data = QPData(
    cost=CostData(P_s, c_s, diag(P_s), prep.P),
    eq=EqData(AT_s, b_s, prep.A),
    ineq=IneqData(
      GT_s,
      h_l_s,
      h_u_s,
      x_l_s,
      x_u_s,
      h_l_m,
      h_u_m,
      x_l_m,
      x_u_m,
      const_bool(False) if bounds_crossed is None else bounds_crossed,
      const_bool(False) if bounds_nan is None else bounds_nan,
      prep.G,
    ),
    scaling=scaling,
  )
  return form, data


def update_cost_part(form: QPForm, scaling: Scaling, P: Expr, c: Expr) -> CostData:
  """Recompute only ``CostData`` under a fixed ``scaling`` (no untouched parts read)."""
  dx = scaling.delta[: form.n]
  P_s = scale_P(form.backend, scale_values(triu(P), scaling.cost_boost * scaling.c), dx)
  c_s = (c * scaling.cost_boost) * (scaling.c * dx)
  return CostData(P_s, c_s, diag(P_s), form.kkt.prepare_P(P_s))


def update_eq_part(form: QPForm, scaling: Scaling, A: Expr | None, b: Expr | None) -> EqData:
  """Recompute only ``EqData`` (including ``A^T A``) under a fixed ``scaling``."""
  if form.p == 0:
    AT_s = form.backend.zero_matrix(form.n, 0)
    return EqData(AT_s, zeros(0), form.kkt.prepare_A(AT_s))
  assert A is not None and b is not None
  dx, dy = scaling.delta[: form.n], scaling.delta[form.n : form.n + form.p]
  AT_s = scale_matrix(form.backend, form.backend.transpose(A), dx, dy)
  return EqData(AT_s, b * dy, form.kkt.prepare_A(AT_s))


def update_ineq_part(
  form: QPForm,
  scaling: Scaling,
  G: Expr | None = None,
  h_l: Expr | None = None,
  h_u: Expr | None = None,
  x_l: Expr | None = None,
  x_u: Expr | None = None,
  *,
  h_l_mask: Expr | None = None,
  h_u_mask: Expr | None = None,
  x_l_mask: Expr | None = None,
  x_u_mask: Expr | None = None,
  bounds_crossed: Expr | None = None,
  bounds_nan: Expr | None = None,
) -> IneqData:
  """Recompute only ``IneqData`` under a fixed ``scaling``."""
  dx, dz = scaling.delta[: form.n], scaling.delta[form.n + form.p :]
  if form.m > 0:
    assert G is not None
    GT_s = scale_matrix(form.backend, form.zero_disabled_G_rows(form.backend.transpose(G)), dx, dz)
  else:
    GT_s = form.backend.zero_matrix(form.n, 0)

  h_l_v, h_l_m = pack_bound_side(h_l, form.h_l_finite, form.disabled_h, -1.0, h_l_mask)
  h_u_v, h_u_m = pack_bound_side(h_u, form.h_u_finite, form.disabled_h, 1.0, h_u_mask)
  x_l_v, x_l_m = pack_box_side(x_l, form.x_l_finite, x_l_mask)
  x_u_v, x_u_m = pack_box_side(x_u, form.x_u_finite, x_u_mask)

  h_l_s = h_l_v * dz[form.h_l_idx] if form.n_h_l > 0 else h_l_v
  h_u_s = h_u_v * dz[form.h_u_idx] if form.n_h_u > 0 else h_u_v
  x_l_s = x_l_v * scaling.delta_b[form.x_l_idx] if form.n_x_l > 0 else x_l_v
  x_u_s = x_u_v * scaling.delta_b[form.x_u_idx] if form.n_x_u > 0 else x_u_v
  return IneqData(
    GT_s,
    h_l_s,
    h_u_s,
    x_l_s,
    x_u_s,
    h_l_m,
    h_u_m,
    x_l_m,
    x_u_m,
    const_bool(False) if bounds_crossed is None else bounds_crossed,
    const_bool(False) if bounds_nan is None else bounds_nan,
    form.kkt.prepare_G(GT_s),
  )


def update_vectors_part(
  form: QPForm,
  scaling: Scaling,
  c: Expr,
  b: Expr | None = None,
  h_l: Expr | None = None,
  h_u: Expr | None = None,
  x_l: Expr | None = None,
  x_u: Expr | None = None,
  *,
  h_l_mask: Expr | None = None,
  h_u_mask: Expr | None = None,
  x_l_mask: Expr | None = None,
  x_u_mask: Expr | None = None,
  bounds_crossed: Expr | None = None,
  bounds_nan: Expr | None = None,
) -> VectorData:
  """Scale only the vector fields under a fixed ``scaling``, leaving all matrices and KKT terms untouched."""
  dx = scaling.delta[: form.n]
  dy = scaling.delta[form.n : form.n + form.p]
  dz = scaling.delta[form.n + form.p :]
  c_s = (c * scaling.cost_boost) * (scaling.c * dx)
  b_s = (b * dy) if (form.p > 0 and b is not None) else zeros(0)
  h_l_v, h_l_m = pack_bound_side(h_l, form.h_l_finite, form.disabled_h, -1.0, h_l_mask)
  h_u_v, h_u_m = pack_bound_side(h_u, form.h_u_finite, form.disabled_h, 1.0, h_u_mask)
  x_l_v, x_l_m = pack_box_side(x_l, form.x_l_finite, x_l_mask)
  x_u_v, x_u_m = pack_box_side(x_u, form.x_u_finite, x_u_mask)
  return VectorData(
    c=c_s,
    b=b_s,
    h_l=h_l_v * dz[form.h_l_idx] if form.n_h_l > 0 else h_l_v,
    h_u=h_u_v * dz[form.h_u_idx] if form.n_h_u > 0 else h_u_v,
    x_l=x_l_v * scaling.delta_b[form.x_l_idx] if form.n_x_l > 0 else x_l_v,
    x_u=x_u_v * scaling.delta_b[form.x_u_idx] if form.n_x_u > 0 else x_u_v,
    h_l_mask=h_l_m,
    h_u_mask=h_u_m,
    x_l_mask=x_l_m,
    x_u_mask=x_u_m,
    bounds_crossed=const_bool(False) if bounds_crossed is None else bounds_crossed,
    bounds_nan=const_bool(False) if bounds_nan is None else bounds_nan,
  )


def update(
  form: QPForm,
  data: QPData,
  P: Expr | None = None,
  c: Expr | None = None,
  A: Expr | None = None,
  b: Expr | None = None,
  G: Expr | None = None,
  h_l: Expr | None = None,
  h_u: Expr | None = None,
  x_l: Expr | None = None,
  x_u: Expr | None = None,
  *,
  h_l_idx: np.ndarray | None = None,
  h_u_idx: np.ndarray | None = None,
  x_l_idx: np.ndarray | None = None,
  x_u_idx: np.ndarray | None = None,
  h_l_mask: Expr | None = None,
  h_u_mask: Expr | None = None,
  x_l_mask: Expr | None = None,
  x_u_mask: Expr | None = None,
  bounds_crossed: Expr | None = None,
  bounds_nan: Expr | None = None,
  settings: QPSettings,
) -> tuple[QPData, Expr]:
  """Pure functional partial update of any subset of QP data.

  When ``settings.preconditioner_reuse_on_update`` holds or no matrix changed, keeps ``data.scaling``
  and scales only the supplied inputs without reading untouched parts. Otherwise unscales and runs
  a fresh Ruiz equilibration (matching PIQP's default update behavior).
  """
  n, p, m = form.n, form.p, form.m
  check_input_data(n, p, m, P, c, A, b, G, h_l, h_u, x_l, x_u)

  bounds_kept = const_bool(True)
  if not form.has_runtime_masks:
    for name, bound, idx, fin, size, lower in (
      ("h_l", h_l, h_l_idx, form.h_l_finite, m, True),
      ("h_u", h_u, h_u_idx, form.h_u_finite, m, False),
      ("x_l", x_l, x_l_idx, form.x_l_finite, n, True),
      ("x_u", x_u, x_u_idx, form.x_u_finite, n, False),
    ):
      if bound is not None:
        bounds_kept = bounds_kept & _keeps_finite_entries(name, bound, np.arange(size) if idx is None else idx, fin, lower)

  has_matrix_update = P is not None or A is not None or G is not None
  reuse = settings.preconditioner_reuse_on_update or not has_matrix_update

  sc = data.scaling
  dx, dy, dz = sc.delta[:n], sc.delta[n : n + p], sc.delta[n + p :]

  if reuse:
    cost, eq, ineq = data.cost, data.eq, data.ineq
    if P is not None:
      P_utri = triu(P)
      if not form.backend.same_structure(P_utri, cost.P_utri):
        raise ValueError("P nonzeros mismatch")
      P_s = scale_P(form.backend, scale_values(P_utri, sc.cost_boost * sc.c), dx)
      cost = cost._replace(P_utri=P_s, P_diag=diag(P_s), kkt=form.kkt.prepare_P(P_s))
    if c is not None:
      cost = cost._replace(c=(c * sc.cost_boost) * (sc.c * dx))
    if A is not None:
      AT = form.backend.transpose(A)
      if not form.backend.same_structure(AT, eq.AT):
        raise ValueError("A nonzeros mismatch")
      AT_s = scale_matrix(form.backend, AT, dx, dy)
      eq = eq._replace(AT=AT_s, kkt=form.kkt.prepare_A(AT_s))
    if b is not None:
      eq = eq._replace(b=b * dy)
    if G is not None:
      GT = form.backend.transpose(G)
      if not form.backend.same_structure(GT, ineq.GT):
        raise ValueError("G nonzeros mismatch")
      GT_s = scale_matrix(form.backend, form.zero_disabled_G_rows(GT), dx, dz)
      ineq = ineq._replace(GT=GT_s, kkt=form.kkt.prepare_G(GT_s))
    if h_l is not None:
      v_l, m_l = pack_bound_side(h_l, form.h_l_finite, form.disabled_h, -1.0, h_l_mask)
      ineq = ineq._replace(h_l=v_l * dz[form.h_l_idx] if form.n_h_l > 0 else v_l, h_l_mask=m_l)
    if h_u is not None:
      v_u, m_u = pack_bound_side(h_u, form.h_u_finite, form.disabled_h, 1.0, h_u_mask)
      ineq = ineq._replace(h_u=v_u * dz[form.h_u_idx] if form.n_h_u > 0 else v_u, h_u_mask=m_u)
    if x_l is not None:
      v_xl, m_xl = pack_box_side(x_l, form.x_l_finite, x_l_mask)
      ineq = ineq._replace(x_l=v_xl * sc.delta_b[form.x_l_idx] if form.n_x_l > 0 else v_xl, x_l_mask=m_xl)
    if x_u is not None:
      v_xu, m_xu = pack_box_side(x_u, form.x_u_finite, x_u_mask)
      ineq = ineq._replace(x_u=v_xu * sc.delta_b[form.x_u_idx] if form.n_x_u > 0 else v_xu, x_u_mask=m_xu)
    if bounds_crossed is not None:
      ineq = ineq._replace(bounds_crossed=bounds_crossed)
    if bounds_nan is not None:
      ineq = ineq._replace(bounds_nan=bounds_nan)
    return QPData(cost, eq, ineq, sc), bounds_kept

  # Full re-equilibration path: unscale retained parts, substitute supplied parts, re-run Ruiz.
  dx_inv, dy_inv, dz_inv = sc.delta_inv[:n], sc.delta_inv[n : n + p], sc.delta_inv[n + p :]
  inv_boost = 1.0 / sc.cost_boost

  if P is not None:
    P_utri = triu(P)
    if not form.backend.same_structure(P_utri, data.cost.P_utri):
      raise ValueError("P nonzeros mismatch")
  else:
    P_utri = scale_values(scale_P(form.backend, scale_values(data.cost.P_utri, sc.c_inv), dx_inv), inv_boost)

  c_vec = c if c is not None else (data.cost.c * (sc.c_inv * dx_inv)) * inv_boost

  if A is not None:
    AT = form.backend.transpose(A)
    if not form.backend.same_structure(AT, data.eq.AT):
      raise ValueError("A nonzeros mismatch")
  else:
    AT = scale_matrix(form.backend, data.eq.AT, dx_inv, dy_inv) if p > 0 else data.eq.AT

  b_vec = b if b is not None else (data.eq.b * dy_inv if p > 0 else data.eq.b)

  if G is not None:
    GT = form.backend.transpose(G)
    if not form.backend.same_structure(GT, data.ineq.GT):
      raise ValueError("G nonzeros mismatch")
    GT = form.zero_disabled_G_rows(GT)
  else:
    GT = scale_matrix(form.backend, data.ineq.GT, dx_inv, dz_inv) if m > 0 else data.ineq.GT

  if h_l is not None:
    h_l_v, h_l_m = pack_bound_side(h_l, form.h_l_finite, form.disabled_h, -1.0, h_l_mask)
  else:
    h_l_v = data.ineq.h_l * dz_inv[form.h_l_idx] if form.n_h_l > 0 else data.ineq.h_l
    h_l_m = data.ineq.h_l_mask

  if h_u is not None:
    h_u_v, h_u_m = pack_bound_side(h_u, form.h_u_finite, form.disabled_h, 1.0, h_u_mask)
  else:
    h_u_v = data.ineq.h_u * dz_inv[form.h_u_idx] if form.n_h_u > 0 else data.ineq.h_u
    h_u_m = data.ineq.h_u_mask

  if x_l is not None:
    x_l_v, x_l_m = pack_box_side(x_l, form.x_l_finite, x_l_mask)
  else:
    x_l_v = data.ineq.x_l * sc.delta_b_inv[form.x_l_idx] if form.n_x_l > 0 else data.ineq.x_l
    x_l_m = data.ineq.x_l_mask

  if x_u is not None:
    x_u_v, x_u_m = pack_box_side(x_u, form.x_u_finite, x_u_mask)
  else:
    x_u_v = data.ineq.x_u * sc.delta_b_inv[form.x_u_idx] if form.n_x_u > 0 else data.ineq.x_u
    x_u_m = data.ineq.x_u_mask

  P_utri, c_vec, cost_boost = _tiny_cost_boost(form.backend, P_utri, c_vec, settings.tiny_cost_threshold)
  P_s, AT_s, GT_s, c_s, b_s, h_l_s, h_u_s, x_l_s, x_u_s, new_sc = equilibrate(
    form.backend,
    n,
    p,
    m,
    P_utri,
    AT,
    GT,
    c_vec,
    b_vec,
    h_l_v,
    h_u_v,
    x_l_v,
    x_u_v,
    h_l_idx=form.h_l_idx,
    h_u_idx=form.h_u_idx,
    x_l_idx=form.x_l_idx,
    x_u_idx=form.x_u_idx,
    cost_boost=cost_boost,
    scale_cost=settings.preconditioner_scale_cost,
    max_iter=settings.preconditioner_iter,
  )
  mats = KKTMatrices(P_s, AT_s, GT_s)
  prep = form.kkt.prepare(mats)
  new_data = QPData(
    cost=CostData(P_s, c_s, diag(P_s), prep.P),
    eq=EqData(AT_s, b_s, prep.A),
    ineq=IneqData(
      GT_s,
      h_l_s,
      h_u_s,
      x_l_s,
      x_u_s,
      h_l_m,
      h_u_m,
      x_l_m,
      x_u_m,
      data.ineq.bounds_crossed if bounds_crossed is None else bounds_crossed,
      data.ineq.bounds_nan if bounds_nan is None else bounds_nan,
      prep.G,
    ),
    scaling=new_sc,
  )
  return new_data, bounds_kept


def _keeps_finite_entries(name: str, bound: Expr, idx: np.ndarray, finite: np.ndarray, lower: bool) -> Expr:
  if not np.array_equal(np.unique(np.asarray(idx, dtype=np.int64)), finite):
    raise ValueError(f"the update changes which entries of {name} are finite; generate a new solver for them")
  is_finite = bound > -INF if lower else bound < INF
  expected = np.zeros(bound.shape[0], dtype=bool)
  expected[finite] = True
  return sc_all(equal(is_finite, Expr.const(expected)))


# ------------------ Shared C-Struct Specs for QPData / VectorData ------------------


def _leaf(name: str, expr: Expr) -> _Leaf:
  t = TensorType(expr.type.shape, expr.type.dtype, diff=False, pattern=expr.type.pattern)
  return _Leaf(name, t, layout=sparse_layout(t.pattern, "csr") if t.pattern is not None else None)


def _record_spec(
  struct_name: str, cls: Any, named_exprs: list[tuple[str, Expr]], kkt_exprs: tuple[Expr, ...] = (), kkt_names: tuple[str, ...] = ()
) -> _Tuple:
  """Build a C-struct ``_Tuple`` whose Python value is ``cls`` and whose C struct holds flat named fields."""
  parts: list[Any] = [_leaf(f"{struct_name}_{fname}", expr) for fname, expr in named_exprs]
  fields: list[str] = [fname for fname, _ in named_exprs]
  if kkt_names or cls in (CostData, EqData, IneqData):
    kkt_leaves = tuple(_leaf(f"{struct_name}_{kname}", expr) for kname, expr in zip(kkt_names, kkt_exprs, strict=True))
    parts.append(_Tuple(kkt_leaves))
    fields.extend(kkt_names)
  return _Tuple(tuple(parts), struct=struct_name, cls=cls, fields=tuple(fields))


def qp_data_specs(form: QPForm, template: QPData) -> tuple[_Tuple, dict[str, _Tuple]]:
  """Build C-struct specs for ``QPData`` and its four parts, returning real ``NamedTuple`` records in Python."""
  kkt_p_names, kkt_a_names, kkt_g_names = form.kkt.prepared_field_names()
  cost_spec = _record_spec(
    "cost",
    CostData,
    [("P_utri", template.cost.P_utri), ("c", template.cost.c), ("P_diag", template.cost.P_diag)],
    template.cost.kkt,
    kkt_p_names,
  )
  eq_spec = _record_spec(
    "eq",
    EqData,
    [("AT", template.eq.AT), ("b", template.eq.b)],
    template.eq.kkt,
    kkt_a_names,
  )
  ineq_spec = _record_spec(
    "ineq",
    IneqData,
    [
      ("GT", template.ineq.GT),
      ("h_l", template.ineq.h_l),
      ("h_u", template.ineq.h_u),
      ("x_l", template.ineq.x_l),
      ("x_u", template.ineq.x_u),
      ("h_l_mask", template.ineq.h_l_mask),
      ("h_u_mask", template.ineq.h_u_mask),
      ("x_l_mask", template.ineq.x_l_mask),
      ("x_u_mask", template.ineq.x_u_mask),
      ("bounds_crossed", template.ineq.bounds_crossed),
      ("bounds_nan", template.ineq.bounds_nan),
    ],
    template.ineq.kkt,
    kkt_g_names,
  )
  scaling_spec = _record_spec(
    "scaling",
    Scaling,
    [(name, getattr(template.scaling, name)) for name in Scaling._fields],
  )
  parts = {"cost": cost_spec, "eq": eq_spec, "ineq": ineq_spec, "scaling": scaling_spec}
  data_spec = _Tuple(
    (cost_spec, eq_spec, ineq_spec, scaling_spec),
    struct="data",
    cls=QPData,
    fields=("cost", "eq", "ineq", "scaling"),
  )
  return data_spec, parts


def vector_data_spec(template: VectorData) -> _Tuple:
  return _record_spec("vectors", VectorData, [(name, getattr(template, name)) for name in VectorData._fields])


def build_fn(name: str, in_spec: _Tuple, syms: tuple[Expr, ...], out_spec: Any, out_value: Any) -> Function[Any, Any]:
  leaves = tuple(out_spec.flatten_symbolic(out_value, name))
  return Function._from_instance(ConcreteFunction.build(name, in_spec, syms, out_spec, leaves))


def _scaly_status(status: Expr) -> Expr:
  out = Expr.const(ScalySolveStatus.ERROR)
  for piqp, scaly in TO_SCALY_STATUS.items():
    out = where(equal(status, piqp), scaly, out)
  return out


# ------------------ Matrix-Interface Builder (for raw-matrix benchmarks & tests) ------------------


class MatrixQPSolver(NamedTuple):
  """Generated matrix-interface QP solver Functions with CStruct-grouped ``QPData`` and partial updates."""

  setup: Function[Any, Any]
  solve: Function[Any, Any]
  update: Function[Any, Any]
  update_cost: Function[Any, Any]
  update_eq: Function[Any, Any] | None
  update_ineq: Function[Any, Any]
  update_vectors: Function[Any, Any]
  inputs: tuple[str, ...]
  update_inputs: tuple[str, ...]
  types: dict[str, TensorType]
  settings: QPSettings

  def values(self, names: tuple[str, ...] | None = None, **parts: Any) -> Any:
    names = names or self.inputs
    return tuple(_raw_value(name, parts[name], self.types[name]) for name in names)

  def export_functions(self) -> tuple[Function[Any, Any], ...]:
    """Return ``(setup, update_cost, [update_eq], update_ineq, update_vectors, solve)`` for ``write_module``."""
    fns: list[Function[Any, Any]] = [self.setup, self.update_cost]
    if self.update_eq is not None:
      fns.append(self.update_eq)
    fns.extend([self.update_ineq, self.update_vectors, self.solve])
    return tuple(fns)


def build_qp_solver(
  P: Any,
  A: Any = None,
  G: Any = None,
  h_l: Any = None,
  h_u: Any = None,
  x_l: Any = None,
  x_u: Any = None,
  *,
  settings: QPSettings = QPSettings(),
  backend: QPBackend = SPARSE,
  update_parts: tuple[str, ...] = RAW_INPUTS,
  name: str | None = None,
) -> MatrixQPSolver:
  """Generate ``setup``, part-wise updates, ``update``, and ``solve`` for a raw QP matrix structure."""
  from scipy import sparse

  name = name or f"qp_ipm_{backend.name}"
  P = sparse.csr_array(P)
  n = P.shape[0]
  A = None if A is None else sparse.csr_array(A)
  G = None if G is None else sparse.csr_array(G)
  bounds = {"h_l": h_l, "h_u": h_u, "x_l": x_l, "x_u": x_u}
  idx = {f"{key}_idx": np.flatnonzero(np.abs(np.asarray(bound, dtype=np.float64)) < INF) for key, bound in bounds.items() if bound is not None}

  dense = not backend.is_sparse
  matrix = lambda M: TensorType(M.shape, F64, diff=False) if dense else TensorType(M.shape, F64, diff=False, pattern=_pattern(M))
  vector = lambda size: TensorType((size,), F64, diff=False)
  types: dict[str, TensorType] = {"P": matrix(P if dense else sparse.triu(P, format="csr")), "c": vector(n)}
  if A is not None:
    types |= {"A": matrix(A), "b": vector(A.shape[0])}
  if G is not None:
    types["G"] = matrix(G)
  m = 0 if G is None else G.shape[0]
  given = [key for key, bound in bounds.items() if bound is not None and (G is not None or key.startswith("x"))]
  types |= {key: vector(m if key.startswith("h") else n) for key in given}
  inputs = tuple(key for key in RAW_INPUTS if key in types)
  update_inputs = tuple(key for key in inputs if key in update_parts)
  idx = {key: value for key, value in idx.items() if key[:-4] in types}

  def raw_spec(keys: tuple[str, ...]) -> _Tuple:
    leaves = []
    for k in keys:
      pat = types[k].pattern
      leaves.append(_Leaf(k, types[k], layout=sparse_layout(pat, "csr") if pat is not None else None))
    return _Tuple(tuple(leaves))

  setup_in_spec = _Tuple((raw_spec(inputs),))
  s_syms = tuple(setup_in_spec.flatten_symbolic(setup_in_spec.symbols(diff=False), f"{name}_setup"))
  raw_dict: dict[str, Any] = {**dict(zip(inputs, s_syms, strict=True)), **idx}
  form, data0 = setup(**raw_dict, settings=settings, backend=backend)
  data_spec, part_specs = qp_data_specs(form, data0)
  setup_fn = build_fn(f"{name}_setup", setup_in_spec, s_syms, data_spec, data0)

  # solve: (data) -> (status, solution, info)
  solve_in_spec = _Tuple((data_spec,))
  sv_syms = tuple(solve_in_spec.flatten_symbolic(solve_in_spec.symbols(diff=False), f"{name}_solve"))
  sv_data = data_spec.unflatten(sv_syms)
  res = solve_impl(form, sv_data, settings)
  sol_spec = _Tuple(tuple(_Leaf(f"result_{f}", getattr(res.variables, f).type) for f in SOLUTION_FIELDS))
  info_spec = _Tuple(tuple(_Leaf(f"info_{f}", TensorType((), I32 if f in _INTEGER_INFO else F64, diff=False)) for f in INFO_FIELDS))
  solve_out_spec = _Tuple((_Leaf("status", TensorType((), I32, diff=False)), sol_spec, info_spec))
  solve_out = (
    _scaly_status(res.info.status),
    tuple(getattr(res.variables, f) for f in SOLUTION_FIELDS),
    tuple(getattr(res.info, f) for f in INFO_FIELDS),
  )
  solve_fn = build_fn(f"{name}_solve", solve_in_spec, sv_syms, solve_out_spec, solve_out)

  # full update: (data, raw_update) -> (error, data)
  upd_raw_spec = raw_spec(update_inputs)
  upd_in_spec = _Tuple((data_spec, upd_raw_spec))
  u_syms = tuple(upd_in_spec.flatten_symbolic(upd_in_spec.symbols(diff=False), f"{name}_update"))
  u_data, u_raw_vals = upd_in_spec.unflatten(u_syms)
  u_kw: dict[str, Any] = dict(zip(update_inputs, u_raw_vals, strict=True))
  u_kw |= {k: v for k, v in idx.items() if k[:-4] in u_kw}
  new_data, kept = update(form, u_data, **u_kw, settings=settings)
  err_code = where(kept, ScalySolveStatus.OK, ScalySolveStatus.ERROR)
  upd_out_spec = _Tuple((_Leaf("error", TensorType((), I32, diff=False)), data_spec))
  update_fn = build_fn(f"{name}_update", upd_in_spec, u_syms, upd_out_spec, (err_code, new_data))

  # Part-wise updates: (part_raw, scaling) -> part
  scaling_spec = part_specs["scaling"]

  def make_part_fn(part: str, keys: tuple[str, ...]) -> Function[Any, Any]:
    present = tuple(k for k in keys if k in types)
    p_raw_spec = raw_spec(present)
    in_spec = _Tuple((p_raw_spec, scaling_spec))
    syms = tuple(in_spec.flatten_symbolic(in_spec.symbols(diff=False), f"{name}_update_{part}"))
    raw_vals, sc_val = in_spec.unflatten(syms)
    kw = dict(zip(present, raw_vals, strict=True))
    if part == "cost":
      out = update_cost_part(form, sc_val, kw["P"], kw["c"])
    elif part == "eq":
      out = update_eq_part(form, sc_val, kw.get("A"), kw.get("b"))
    else:
      out = update_ineq_part(form, sc_val, kw.get("G"), kw.get("h_l"), kw.get("h_u"), kw.get("x_l"), kw.get("x_u"))
    return build_fn(f"{name}_update_{part}", in_spec, syms, part_specs[part], out)

  update_cost_fn = make_part_fn("cost", ("P", "c"))
  update_eq_fn = make_part_fn("eq", ("A", "b")) if A is not None else None
  ineq_keys = tuple(k for k in ("G", "h_l", "h_u", "x_l", "x_u") if k in types)
  update_ineq_fn = make_part_fn("ineq", ineq_keys if ineq_keys else ("c",))

  vec_keys = tuple(k for k in ("c", "b", "h_l", "h_u", "x_l", "x_u") if k in types)
  v_raw_spec = raw_spec(vec_keys)
  v_in_spec = _Tuple((v_raw_spec, scaling_spec))
  v_syms = tuple(v_in_spec.flatten_symbolic(v_in_spec.symbols(diff=False), f"{name}_update_vectors"))
  v_raw_vals, v_sc = v_in_spec.unflatten(v_syms)
  v_kw = dict(zip(vec_keys, v_raw_vals, strict=True))
  v_out = update_vectors_part(form, v_sc, v_kw["c"], v_kw.get("b"), v_kw.get("h_l"), v_kw.get("h_u"), v_kw.get("x_l"), v_kw.get("x_u"))
  update_vectors_fn = build_fn(f"{name}_update_vectors", v_in_spec, v_syms, vector_data_spec(v_out), v_out)

  return MatrixQPSolver(
    setup=setup_fn,
    solve=solve_fn,
    update=update_fn,
    update_cost=update_cost_fn,
    update_eq=update_eq_fn,
    update_ineq=update_ineq_fn,
    update_vectors=update_vectors_fn,
    inputs=inputs,
    update_inputs=update_inputs,
    types=types,
    settings=settings,
  )


def _pattern(M: Any) -> Any:
  from scipy import sparse

  M = sparse.coo_array(M)
  return SparsityPattern(M.shape, rows=tuple(M.row.tolist()), cols=tuple(M.col.tolist())).canonicalize()[0]


def _raw_value(name: str, value: Any, type_: TensorType) -> np.ndarray:
  from scipy import sparse

  if type_.pattern is None:
    array = value.toarray() if sparse.issparse(value) else np.asarray(value, dtype=np.float64)
    if array.shape != type_.shape:
      raise ValueError(f"{name} must have shape {type_.shape}, got {array.shape}")
    return np.ascontiguousarray(array, dtype=np.float64)
  M = sparse.triu(value, format="coo") if name == "P" else sparse.coo_array(value)
  if _pattern(M) != type_.pattern:
    raise ValueError(f"{name} does not have the pattern the solver was built for")
  M = sparse.csr_array(M)
  M.sort_indices()
  return np.asarray(M.data, dtype=np.float64)


__all__ = [
  "DENSE",
  "FROM_SCALY_STATUS",
  "INFO_FIELDS",
  "MULTISTAGE_DENSE_BLOCKS",
  "MULTISTAGE_DENSE_BLOCKS_SPARSE_DATA",
  "MatrixQPSolver",
  "RAW_INPUTS",
  "SOLUTION_FIELDS",
  "SPARSE",
  "TO_SCALY_STATUS",
  "VectorData",
  "build_fn",
  "build_qp_solver",
  "qp_data_specs",
  "setup",
  "update",
  "update_cost_part",
  "update_eq_part",
  "update_ineq_part",
  "update_vectors_part",
  "vector_data_spec",
]
