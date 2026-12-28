"""Shared bound classification for generated solvers: provably equal bounds, provably infinite bounds, and runtime masks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ...ir.expr import Expr, ExprOp, any_ as sc_any, gather, index_set, isfinite, where
from ...passes.expr import simplify_cse_fixpoint
from ..problem import Problem
from .common import INF, const_bool, index, zeros


def _const_vector(expr: Expr) -> np.ndarray | None:
  """Return the 1D float64 array when ``expr`` simplifies to a constant, else ``None``."""
  simplified = simplify_cse_fixpoint(expr)
  if simplified.op == ExprOp.CONST and simplified.value is not None:
    return np.asarray(simplified.value, dtype=np.float64).reshape(-1)
  return None


def _extract_entry_exprs(expr: Expr, size: int) -> list[Expr]:
  """Split a 1D expression into ``size`` scalar element expressions, unwrapping ``CONCAT`` and ``RESHAPE``."""
  s = simplify_cse_fixpoint(expr)
  if s.op == ExprOp.CONCAT and s.attrs.get("axis", 0) == 0:
    out: list[Expr] = []
    for arg in s.args:
      out.extend(_extract_entry_exprs(arg, arg.size))
    if len(out) == size:
      return out
  if s.op == ExprOp.RESHAPE and len(s.args) == 1 and len(s.args[0].shape) == 1 and s.args[0].size == size:
    return _extract_entry_exprs(s.args[0], size)
  if len(s.shape) == 0 and size == 1:
    return [s]
  flat = s.reshape((size,)) if len(s.shape) != 1 else s
  return [flat[i] for i in range(size)]


def _provably_equal_mask(lo: Expr, hi: Expr, size: int) -> np.ndarray:
  """Entry ``i`` is True iff ``lo[i] == hi[i]`` and finite is provable at generation time without sampling."""
  if size == 0:
    return np.zeros(0, dtype=bool)
  lo_c, hi_c = _const_vector(lo), _const_vector(hi)
  if lo_c is not None and hi_c is not None:
    return (lo_c == hi_c) & np.isfinite(lo_c) & (np.abs(lo_c) < INF)
  lo_vals = _extract_static_entries(lo, size)
  hi_vals = _extract_static_entries(hi, size)
  if lo is hi:
    return np.array([v is None or (np.isfinite(v) and abs(v) < INF) for v in lo_vals], dtype=bool)
  lo_exprs = _extract_entry_exprs(lo, size)
  hi_exprs = _extract_entry_exprs(hi, size)
  mask = np.zeros(size, dtype=bool)
  for i in range(size):
    lv, hv = lo_vals[i], hi_vals[i]
    if lv is not None and hv is not None:
      mask[i] = bool(lv == hv and np.isfinite(lv) and abs(lv) < INF)
    elif lv is None and hv is None:
      if lo_exprs[i] is hi_exprs[i]:
        mask[i] = True
      else:
        diff_i = _const_vector(hi_exprs[i] - lo_exprs[i])
        mask[i] = bool(diff_i is not None and diff_i.size == 1 and diff_i[0] == 0.0)
  return mask


def _side_classification(bound: Expr, size: int, *, lower: bool, inf_threshold: float = INF) -> tuple[np.ndarray, np.ndarray]:
  """Classify each entry of a bound side into ``(kept_idx, always_finite_mask)``.

  Entries provably always infinite (constant ``<= -inf_threshold`` for lower or ``>= inf_threshold``
  for upper) are dropped from ``kept_idx``. All other entries (constant finite or parameter-dependent)
  stay in ``kept_idx``; ``always_finite_mask[k]`` is True when entry ``kept_idx[k]`` is provably finite
  at generation time, and False when it must be checked at run time.
  """
  if size == 0:
    return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=bool)
  const = _const_vector(bound)
  if const is not None:
    finite = (const > -inf_threshold) & np.isfinite(const) if lower else (const < inf_threshold) & np.isfinite(const)
    idx = np.flatnonzero(finite).astype(np.int64)
    return idx, np.ones(idx.size, dtype=bool)
  # Non-constant expression: check elementwise whether any entry is constant infinite by probing
  # structural slices only for concat/const; otherwise keep all entries with runtime masking.
  # Walk simple 1D concat of constants so mixed static+parametric bounds (e.g. shot's LO/HI) drop static infinities!
  static_vals = _extract_static_entries(bound, size)
  kept: list[int] = []
  always_finite: list[bool] = []
  for i in range(size):
    val = static_vals[i]
    if val is None:
      kept.append(i)
      always_finite.append(False)
    else:
      is_fin = bool(np.isfinite(val) and (val > -inf_threshold if lower else val < inf_threshold))
      if is_fin:
        kept.append(i)
        always_finite.append(True)
  return np.asarray(kept, dtype=np.int64), np.asarray(always_finite, dtype=bool)


def _extract_static_entries(expr: Expr, size: int) -> list[float | None]:
  """Return each entry's constant float value when statically known from ``CONST`` / ``CONCAT`` / ``RESHAPE``, else ``None``."""
  s = simplify_cse_fixpoint(expr)
  if s.op == ExprOp.CONST and s.value is not None:
    return [float(v) for v in np.asarray(s.value, dtype=np.float64).reshape(-1)]
  if s.op == ExprOp.CONCAT and s.attrs.get("axis", 0) == 0:
    out: list[float | None] = []
    for arg in s.args:
      out.extend(_extract_static_entries(arg, arg.size))
    if len(out) == size:
      return out
  if s.op == ExprOp.RESHAPE and len(s.args) == 1:
    return _extract_static_entries(s.args[0], size)
  return [None] * size


@dataclass(frozen=True, eq=False)
class BoundClassification:
  """Static classification of a problem's variable and inequality bounds at generation time.

  - ``eq_from_ineq``: indices into the original ``n_ineq`` rows whose lower and upper bounds are
    provably equal at generation (e.g., ``StageConstraint(..., lo=0, hi=0)``).
  - ``ineq_kept``: indices into the original ``n_ineq`` rows that remain inequality rows.
  - ``x_l_idx``, ``x_u_idx``: indices into ``0..n-1`` of potentially finite variable bounds.
  - ``g_l_idx``, ``g_u_idx``: indices into ``0..len(ineq_kept)-1`` of potentially finite inequality bounds.
  - ``*_static``: True when every kept entry of that side is provably finite (so no runtime mask is needed).
  """

  n: int
  n_eq_orig: int
  n_ineq_orig: int
  eq_from_ineq: np.ndarray
  ineq_kept: np.ndarray
  x_l_idx: np.ndarray
  x_u_idx: np.ndarray
  g_l_idx: np.ndarray
  g_u_idx: np.ndarray
  x_l_always_finite: np.ndarray
  x_u_always_finite: np.ndarray
  g_l_always_finite: np.ndarray
  g_u_always_finite: np.ndarray

  @property
  def n_eq(self) -> int:
    return self.n_eq_orig + int(self.eq_from_ineq.size)

  @property
  def n_ineq(self) -> int:
    return int(self.ineq_kept.size)


def classify_problem_bounds(
  problem: Problem[Any, Any],
  *,
  promote_equal_ineq: bool = True,
  inf_threshold: float = INF,
) -> BoundClassification:
  """Classify a ``Problem``'s bounds purely from its traced expressions (never by sampling)."""
  nlp = problem._nlp
  n, n_eq_orig, n_ineq_orig = nlp.x.size, problem.n_eq, problem.n_ineq
  bounds_out = nlp.bounds.outputs
  x_lb, x_ub = bounds_out[0], bounds_out[1]
  x_l_idx, x_l_af = _side_classification(x_lb, n, lower=True, inf_threshold=inf_threshold)
  x_u_idx, x_u_af = _side_classification(x_ub, n, lower=False, inf_threshold=inf_threshold)

  if n_ineq_orig == 0:
    empty_i = np.zeros(0, dtype=np.int64)
    empty_b = np.zeros(0, dtype=bool)
    return BoundClassification(
      n=n,
      n_eq_orig=n_eq_orig,
      n_ineq_orig=0,
      eq_from_ineq=empty_i,
      ineq_kept=empty_i,
      x_l_idx=x_l_idx,
      x_u_idx=x_u_idx,
      g_l_idx=empty_i,
      g_u_idx=empty_i,
      x_l_always_finite=x_l_af,
      x_u_always_finite=x_u_af,
      g_l_always_finite=empty_b,
      g_u_always_finite=empty_b,
    )

  g_lb, g_ub = bounds_out[2], bounds_out[3]
  eq_mask = _provably_equal_mask(g_lb, g_ub, n_ineq_orig) if promote_equal_ineq else np.zeros(n_ineq_orig, dtype=bool)
  eq_from_ineq = np.flatnonzero(eq_mask).astype(np.int64)
  ineq_kept = np.flatnonzero(~eq_mask).astype(np.int64)

  if ineq_kept.size == 0:
    empty_i = np.zeros(0, dtype=np.int64)
    empty_b = np.zeros(0, dtype=bool)
    g_l_idx, g_l_af = empty_i, empty_b
    g_u_idx, g_u_af = empty_i, empty_b
  else:
    g_lb_kept = g_lb[ineq_kept] if ineq_kept.size < n_ineq_orig else g_lb
    g_ub_kept = g_ub[ineq_kept] if ineq_kept.size < n_ineq_orig else g_ub
    g_l_idx, g_l_af = _side_classification(g_lb_kept, int(ineq_kept.size), lower=True, inf_threshold=inf_threshold)
    g_u_idx, g_u_af = _side_classification(g_ub_kept, int(ineq_kept.size), lower=False, inf_threshold=inf_threshold)

  return BoundClassification(
    n=n,
    n_eq_orig=n_eq_orig,
    n_ineq_orig=n_ineq_orig,
    eq_from_ineq=eq_from_ineq,
    ineq_kept=ineq_kept,
    x_l_idx=x_l_idx,
    x_u_idx=x_u_idx,
    g_l_idx=g_l_idx,
    g_u_idx=g_u_idx,
    x_l_always_finite=x_l_af,
    x_u_always_finite=x_u_af,
    g_l_always_finite=g_l_af,
    g_u_always_finite=g_u_af,
  )


def check_bounds_runtime(
  x_lb: Expr,
  x_ub: Expr,
  g_lb: Expr | None = None,
  g_ub: Expr | None = None,
  *,
  inf_threshold: float = INF,
) -> tuple[Expr, Expr]:
  """Return ``(has_nan, has_crossed)`` booleans over variable and constraint bounds at run time.

  A bound pair is crossed when ``lo > hi``, or when a side is infinite in the direction that no value satisfies.
  """
  has_nan = const_bool(False)
  has_crossed = const_bool(False)
  pairs: list[tuple[Expr, Expr]] = [(x_lb, x_ub)]
  if g_lb is not None and g_ub is not None and g_lb.size > 0:
    pairs.append((g_lb, g_ub))
  for lo, hi in pairs:
    if lo.size == 0:
      continue
    # NaN: x != x
    nan_lo = ~isfinite(lo) & ~(lo < -inf_threshold) & ~(lo > inf_threshold)
    nan_hi = ~isfinite(hi) & ~(hi < -inf_threshold) & ~(hi > inf_threshold)
    has_nan = has_nan | sc_any(nan_lo) | sc_any(nan_hi)
    has_crossed = has_crossed | sc_any((lo > hi) | (lo >= inf_threshold) | (hi <= -inf_threshold))
  return has_nan, has_crossed


def runtime_active_mask(bound: Expr, *, lower: bool, always_finite: np.ndarray, inf_threshold: float = INF) -> tuple[Expr, Expr]:
  """Return ``(safe_values, active_mask_f64)`` for one side of a bound vector.

  Where a bound is inactive (infinite at run time), ``safe_values`` is set to ``0.0`` and
  ``active_mask_f64`` is ``0.0`` so no multiplication by infinity can produce NaN.
  """
  if bound.size == 0:
    return bound, Expr.const(np.zeros(0))
  if always_finite.all():
    return bound, Expr.const(np.ones(bound.size))
  active = (isfinite(bound) & (bound > -inf_threshold)) if lower else (isfinite(bound) & (bound < inf_threshold))
  safe = where(active, bound, 0.0)
  return safe, where(active, 1.0, 0.0)


def bound_inputs(
  cls: BoundClassification, x_lb: Expr, x_ub: Expr, g_lb: Expr, g_ub: Expr, *, inf_threshold: float = INF
) -> dict[str, Expr | np.ndarray | None]:
  """The bound arguments of ``qp_ipm``'s ``setup`` and ``update``: values, kept entries, and masks for sides that may be infinite at run time.

  ``g_lb`` and ``g_ub`` hold the rows of ``cls.ineq_kept``. An argument with nothing to say is ``None``.
  """
  out: dict[str, Expr | np.ndarray | None] = {}
  for name, bound, idx, always_finite, lower in (
    ("h_l", g_lb, cls.g_l_idx, cls.g_l_always_finite, True),
    ("h_u", g_ub, cls.g_u_idx, cls.g_u_always_finite, False),
    ("x_l", x_lb, cls.x_l_idx, cls.x_l_always_finite, True),
    ("x_u", x_ub, cls.x_u_idx, cls.x_u_always_finite, False),
  ):
    value = mask = None
    if idx.size > 0:
      safe, active = runtime_active_mask(gather(bound, index(idx)), lower=lower, always_finite=always_finite, inf_threshold=inf_threshold)
      static = bool(always_finite.all())
      value = bound if static else index_set(zeros(bound.size), index(idx), safe)
      mask = None if static else active
    out |= {name: value, f"{name}_idx": idx if idx.size > 0 else None, f"{name}_mask": mask}
  return out
