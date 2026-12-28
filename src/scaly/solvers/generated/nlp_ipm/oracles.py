"""Outlined NLP oracle wrappers for ``nlp_ipm`` over ``sc.Problem._nlp`` and ``ProblemBounds``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ....function.concrete import ConcreteFunction
from ....function.model import Function
from ....ir.expr import Expr, concat, gather, index_set, maximum as std_max, pack, values as stored_values, where
from ....ir.types import CanonicalPattern, SparsityPattern
from ...problem import Problem, _value_order
from ..bounds import BoundClassification, check_bounds_runtime, classify_problem_bounds, runtime_active_mask
from ..common import INF, index, zeros
from ..kkt.sparse import empty_sparse


@dataclass(frozen=True)
class NLPBoundValues:
  """Evaluated runtime bounds, finite active masks, and validity flags for one parameter point."""

  x_lb: Expr
  x_ub: Expr
  g_lb: Expr
  g_ub: Expr
  x_l_mask: Expr
  x_u_mask: Expr
  g_l_mask: Expr
  g_u_mask: Expr
  eq_from_ineq_val: Expr
  bounds_nan: Expr
  bounds_crossed: Expr


def _canonical_map(sp: SparsityPattern) -> tuple[CanonicalPattern, np.ndarray | None]:
  pat, perm = sp.canonicalize()
  perm_arr = np.asarray(perm, dtype=np.int64)
  if np.array_equal(perm_arr, np.arange(perm_arr.size)):
    return pat, None
  return pat, perm_arr


def _row_slice_map(sp: SparsityPattern, rows: np.ndarray) -> tuple[CanonicalPattern, np.ndarray]:
  """Canonical pattern and gather indices selecting ``rows`` from a value-order sparse matrix."""
  n_cols = sp.shape[1]
  if rows.size == 0:
    return SparsityPattern.empty((0, n_cols)).canonicalize()[0], np.zeros(0, dtype=np.int64)
  r_all = np.asarray(sp.rows, dtype=np.int64)
  c_all = np.asarray(sp.cols, dtype=np.int64)
  row_map = np.full(sp.shape[0], -1, dtype=np.int64)
  row_map[rows] = np.arange(rows.size, dtype=np.int64)
  new_r = row_map[r_all]
  keep = np.flatnonzero(new_r >= 0)
  if keep.size == 0:
    return SparsityPattern.empty((int(rows.size), n_cols)).canonicalize()[0], np.zeros(0, dtype=np.int64)
  sub = SparsityPattern((int(rows.size), n_cols), tuple(new_r[keep].tolist()), tuple(c_all[keep].tolist()))
  pat, perm = sub.canonicalize()
  return pat, keep[np.asarray(perm, dtype=np.int64)]


def _pack_gathered(vals: Expr, pat: CanonicalPattern, gather_idx: np.ndarray | None) -> Expr:
  if pat.nnz == 0:
    return empty_sparse(*pat.shape)
  raw = stored_values(vals) if vals.type.pattern is not None else vals
  if gather_idx is None:
    return pack(raw, pat)
  return pack(gather(raw, index(gather_idx)), pat)


def _relax_equal_bounds(lb: Expr, ub: Expr, l_mask: Expr, u_mask: Expr) -> tuple[Expr, Expr]:
  """Relax active equal or near-equal two-sided bounds symmetrically so the interior-point barrier stays finite."""
  if lb.size == 0:
    return lb, ub
  eps = std_max(Expr.const(1e-9), Expr.const(1e-12) * lb.abs())
  tight = l_mask & u_mask & ((ub - lb) < Expr.const(2.0) * eps)
  return where(tight, lb - eps, lb), where(tight, ub + eps, ub)


class NLPOracles:
  """Outlined symbolic evaluators for objective, constraints, Jacobian, and upper-triangular Lagrangian Hessian.

  Promotes provably equal inequalities (``lo == hi``) into ``c_e`` and keeps parametric bounds
  as two-sided inequalities with runtime active masks, matching ``ProblemBounds``.
  """

  def __init__(self, problem: Problem[Any, Any]) -> None:
    self.problem = problem
    self.nlp = problem._nlp
    self.bounds_cls: BoundClassification = classify_problem_bounds(problem, promote_equal_ineq=True, inf_threshold=INF)
    self.n = self.bounds_cls.n
    self.m_e = self.bounds_cls.n_eq
    self.m_i = self.bounds_cls.n_ineq
    self.n_eq_orig = self.bounds_cls.n_eq_orig
    self.n_ineq_orig = self.bounds_cls.n_ineq_orig

    self._base_fn = Function._from_instance(self.nlp.base)
    self._grad_fn = Function._from_instance(self.nlp.grad)
    self._bounds_fn = Function._from_instance(self.nlp.bounds)
    self._jac_fn: Function[Any, Any] | None = None if self.nlp.jac is None else Function._from_instance(self.nlp.jac)
    self._hess_cf: ConcreteFunction = self.nlp.hess("upper")
    self._hess_fn = Function._from_instance(self._hess_cf)

    # Sparsity maps for Hessian (upper triangle) and split Jacobians (A_e, A_i).
    # Note: calling ``_hess_fn`` / ``_jac_fn`` returns a sparse Expr whose ``stored_values`` follow
    # ``outputs[0].type.pattern`` (canonical CSR), NOT ``_value_order`` (plugin COO layout).
    hess_out_pat = self._hess_cf.outputs[0].type.pattern
    if hess_out_pat is not None:
      self.hess_pat, self._hess_perm = hess_out_pat, None
    else:
      self.hess_pat, self._hess_perm = _canonical_map(_value_order(self._hess_cf))

    if self.nlp.jac is not None and self.nlp.jac.outputs[0].type.pattern is not None:
      jp = self.nlp.jac.outputs[0].type.pattern
      jac_sp = SparsityPattern(jp.shape, jp.rows, jp.cols)
    else:
      jac_sp = self.nlp.jac_sparsity
    eq_rows = np.concatenate([np.arange(self.n_eq_orig, dtype=np.int64), self.n_eq_orig + self.bounds_cls.eq_from_ineq])
    ineq_rows = self.n_eq_orig + self.bounds_cls.ineq_kept
    self.ae_pat, self._ae_gather = _row_slice_map(jac_sp, eq_rows)
    self.ai_pat, self._ai_gather = _row_slice_map(jac_sp, ineq_rows)
    self._eq_rows = eq_rows
    self._ineq_rows = ineq_rows

    # Full combined Jacobian pattern [A_e; A_i] for shared BlockKKT.
    all_rows = np.concatenate([eq_rows, ineq_rows])
    self.a_all_pat, self._a_all_gather = _row_slice_map(jac_sp, all_rows)

  def eval_bounds(self, params: Any) -> NLPBoundValues:
    raw = self._bounds_fn(*self.problem.params.flatten_symbolic(params, "bounds"))
    if self.n_ineq_orig == 0:
      x_lb_raw, x_ub_raw = raw[0], raw[1]
      g_lb_orig, g_ub_orig = zeros(0), zeros(0)
    else:
      x_lb_raw, x_ub_raw, g_lb_orig, g_ub_orig = raw[0], raw[1], raw[2], raw[3]

    cls = self.bounds_cls
    eq_from_ineq_val = gather(g_lb_orig, index(cls.eq_from_ineq)) if cls.eq_from_ineq.size > 0 else zeros(0)
    g_lb_kept = gather(g_lb_orig, index(cls.ineq_kept)) if cls.ineq_kept.size > 0 else zeros(0)
    g_ub_kept = gather(g_ub_orig, index(cls.ineq_kept)) if cls.ineq_kept.size > 0 else zeros(0)

    bounds_nan, bounds_crossed = check_bounds_runtime(
      x_lb_raw,
      x_ub_raw,
      g_lb_orig if self.n_ineq_orig > 0 else None,
      g_ub_orig if self.n_ineq_orig > 0 else None,
      inf_threshold=INF,
    )

    x_l_always = np.zeros(self.n, dtype=bool)
    x_l_always[cls.x_l_idx] = cls.x_l_always_finite
    x_u_always = np.zeros(self.n, dtype=bool)
    x_u_always[cls.x_u_idx] = cls.x_u_always_finite
    x_lb_safe, x_l_mask = runtime_active_mask(x_lb_raw, lower=True, always_finite=x_l_always, inf_threshold=INF)
    x_ub_safe, x_u_mask = runtime_active_mask(x_ub_raw, lower=False, always_finite=x_u_always, inf_threshold=INF)
    # Zero out provably absent entries cleanly at trace time.
    x_l_present = np.zeros(self.n, dtype=bool)
    x_l_present[cls.x_l_idx] = True
    x_u_present = np.zeros(self.n, dtype=bool)
    x_u_present[cls.x_u_idx] = True
    x_l_mask = (x_l_mask > Expr.const(0.5)) & Expr.const(x_l_present)
    x_u_mask = (x_u_mask > Expr.const(0.5)) & Expr.const(x_u_present)
    x_lb_safe, x_ub_safe = _relax_equal_bounds(x_lb_safe, x_ub_safe, x_l_mask, x_u_mask)

    if self.m_i > 0:
      g_l_always = np.zeros(self.m_i, dtype=bool)
      g_l_always[cls.g_l_idx] = cls.g_l_always_finite
      g_u_always = np.zeros(self.m_i, dtype=bool)
      g_u_always[cls.g_u_idx] = cls.g_u_always_finite
      g_lb_safe, g_l_mask = runtime_active_mask(g_lb_kept, lower=True, always_finite=g_l_always, inf_threshold=INF)
      g_ub_safe, g_u_mask = runtime_active_mask(g_ub_kept, lower=False, always_finite=g_u_always, inf_threshold=INF)
      g_l_present = np.zeros(self.m_i, dtype=bool)
      g_l_present[cls.g_l_idx] = True
      g_u_present = np.zeros(self.m_i, dtype=bool)
      g_u_present[cls.g_u_idx] = True
      g_l_mask = (g_l_mask > Expr.const(0.5)) & Expr.const(g_l_present)
      g_u_mask = (g_u_mask > Expr.const(0.5)) & Expr.const(g_u_present)
      g_lb_safe, g_ub_safe = _relax_equal_bounds(g_lb_safe, g_ub_safe, g_l_mask, g_u_mask)
    else:
      g_lb_safe, g_ub_safe = zeros(0), zeros(0)
      g_l_mask, g_u_mask = Expr.const(np.zeros(0, dtype=bool)), Expr.const(np.zeros(0, dtype=bool))

    return NLPBoundValues(
      x_lb=x_lb_safe,
      x_ub=x_ub_safe,
      g_lb=g_lb_safe,
      g_ub=g_ub_safe,
      x_l_mask=x_l_mask,
      x_u_mask=x_u_mask,
      g_l_mask=g_l_mask,
      g_u_mask=g_u_mask,
      eq_from_ineq_val=eq_from_ineq_val,
      bounds_nan=bounds_nan,
      bounds_crossed=bounds_crossed,
    )

  def eval_fg(self, x: Expr, params: Any, eq_from_ineq_val: Expr) -> tuple[Expr, Expr, Expr]:
    """Return ``(f, c_e, g_i)`` at ``x``."""
    if self.nlp.g is None:
      return self._base_fn(x, params), zeros(0), zeros(0)
    f, g_all = self._base_fn(x, params)
    c_e_orig = g_all[: self.n_eq_orig] if self.n_eq_orig > 0 else zeros(0)
    if self.bounds_cls.eq_from_ineq.size > 0:
      promoted = gather(g_all, index(self.n_eq_orig + self.bounds_cls.eq_from_ineq)) - eq_from_ineq_val
      c_e = concat([c_e_orig, promoted]) if self.n_eq_orig > 0 else promoted
    else:
      c_e = c_e_orig
    g_i = gather(g_all, index(self._ineq_rows)) if self.m_i > 0 else zeros(0)
    return f, c_e, g_i

  def eval_grad(self, x: Expr, params: Any) -> Expr:
    return self._grad_fn(x, params)

  def eval_jac(self, x: Expr, params: Any) -> tuple[Expr, Expr, Expr]:
    """Return canonical sparse ``(A_e, A_i, A_all)`` where ``A_all = vstack([A_e, A_i])``."""
    if self._jac_fn is None:
      return empty_sparse(0, self.n), empty_sparse(0, self.n), empty_sparse(0, self.n)
    vals = self._jac_fn(x, params)
    A_e = _pack_gathered(vals, self.ae_pat, self._ae_gather)
    A_i = _pack_gathered(vals, self.ai_pat, self._ai_gather)
    A_all = _pack_gathered(vals, self.a_all_pat, self._a_all_gather)
    return A_e, A_i, A_all

  def _pack_orig_lam(self, lam_e: Expr, lam_i: Expr) -> Expr:
    """Reassemble ``(lam_e, lam_i)`` into the original ``nlp.g`` row order for the Lagrangian Hessian."""
    n_total = self.n_eq_orig + self.n_ineq_orig
    if n_total == 0:
      return zeros(0)
    if self.bounds_cls.eq_from_ineq.size == 0:
      if self.n_eq_orig == 0:
        return lam_i
      if self.n_ineq_orig == 0:
        return lam_e
      return concat([lam_e, lam_i])
    lam = zeros(n_total)
    if self.n_eq_orig > 0:
      lam = index_set(lam, index(np.arange(self.n_eq_orig)), lam_e[: self.n_eq_orig])
    lam = index_set(lam, index(self.n_eq_orig + self.bounds_cls.eq_from_ineq), lam_e[self.n_eq_orig :])
    if self.m_i > 0:
      lam = index_set(lam, index(self.n_eq_orig + self.bounds_cls.ineq_kept), lam_i)
    return lam

  def eval_hess(self, x: Expr, params: Any, obj_scale: Expr, lam_e: Expr, lam_i: Expr) -> Expr:
    """Return canonical sparse upper-triangular Lagrangian Hessian ``obj_scale * H_f + sum lam_j H_j``."""
    if self.nlp.g is None:
      vals = self._hess_fn(x, params, obj_scale)
    else:
      lam = self._pack_orig_lam(lam_e, lam_i)
      vals = self._hess_fn(x, params, (obj_scale, lam))
    return _pack_gathered(vals, self.hess_pat, self._hess_perm)

  def eval_hess_cost_norm(self, x: Expr, params: Any) -> Expr:
    """Infinity norm of the objective Hessian at ``x`` (used once at setup for tiny-cost detection)."""
    H_f = self.eval_hess(x, params, Expr.const(1.0), zeros(self.m_e), zeros(self.m_i))
    return Expr.const(0.0) if self.hess_pat.nnz == 0 else stored_values(H_f).abs().max()
