"""Shared tracing constants, small expression helpers, and statistics assembly for generated solvers."""

from __future__ import annotations

import contextlib
import contextvars
from collections.abc import Generator
from typing import Any

import numpy as np

from ...ir.expr import Expr, index_set, where, zeros
from ...ir.types import dtypes
from ..stats import CSolverStats, SCALY_SOLVER_STATS_VERSION, ScalySolveStatus, SolverStats

# PIQP_INF / bound-infinity threshold: a bound at or beyond it in magnitude is absent.
INF = 1e30

F64 = dtypes.float64
BOOL = dtypes.bool_
I32 = dtypes.int32
I64 = dtypes.int64


def const_bool(value: bool) -> Expr:
  return Expr.const(np.array(value), dtype=BOOL)


def const_int(value: int) -> Expr:
  """An int32 scalar constant, matching status codes and loop counters."""
  return Expr.const(np.array(int(value), dtype=np.int32), dtype=I32)


def index(values: Any) -> Expr:
  """An int64 constant index table for ``gather`` or ``segment_sum``."""
  return Expr.const(np.asarray(values, dtype=np.int64), dtype=I64)


def zeros_for_spec(declaration: Any, symbolic: bool) -> Any:
  """Zero-filled value matching a function argument ``_Spec`` (symbolic ``Expr`` or NumPy)."""
  leaves = tuple(np.zeros(shape) for shape in declaration.shapes)
  return declaration.unflatten(tuple(Expr.const(leaf) for leaf in leaves) if symbolic else leaves)


def _expr(x: Any) -> Expr:
  return x if isinstance(x, Expr) else Expr.const(float(x))


def std_max(a: Any, b: Any) -> Expr:
  """``std::max(a, b)``, returning ``a`` when either operand is NaN."""
  a, b = _expr(a), _expr(b)
  return where(a < b, b, a)


def std_min(a: Any, b: Any) -> Expr:
  """``std::min(a, b)``, returning ``a`` when either operand is NaN."""
  a, b = _expr(a), _expr(b)
  return where(b < a, b, a)


def on_rows(v: Expr, idx: np.ndarray, m: int) -> Expr:
  """Scatter ``v`` into a zero vector of length ``m`` at ``idx``."""
  if len(idx) == m:
    return v
  return index_set(zeros(m), index(idx), v) if len(idx) > 0 else zeros(m)


def masked_min(x: Expr, mask: Expr) -> Expr:
  """Smallest entry of ``x`` where ``mask`` holds, or ``+inf`` when none does."""
  return Expr.const(np.inf) if x.size == 0 else where(mask, x, np.inf).min()


_names: contextvars.ContextVar[list[int] | None] = contextvars.ContextVar("_generated_solver_names", default=None)


def unique_name(stem: str) -> str:
  """Return a Function name unique within the active ``fresh_names`` scope."""
  counter = _names.get()
  if counter is None:
    counter = [0]
    _names.set(counter)
  idx = counter[0]
  counter[0] = idx + 1
  return f"{stem}_{idx}"


@contextlib.contextmanager
def fresh_names() -> Generator[None]:
  """Reset ``unique_name`` numbering from zero so generated Functions have deterministic names for the JIT cache."""
  token = _names.set([0])
  try:
    yield
  finally:
    _names.reset(token)


def make_solver_stats(
  *,
  status: int | ScalySolveStatus,
  native_status: int = 0,
  iter: int = 0,
  obj: float = 0.0,
  primal_viol: float = 0.0,
  step_inf: float = 0.0,
  alpha: float = 0.0,
  merit_penalty: float = 0.0,
  backtracks: int = 0,
  qp_iter: int = 0,
  n_eval_f: int = 0,
  n_eval_grad_f: int = 0,
  n_eval_g: int = 0,
  n_eval_jac_g: int = 0,
  n_eval_h: int = 0,
) -> SolverStats:
  """Build a ``SolverStats`` record matching the C ABI layout from numerical outputs of a generated solver."""
  return SolverStats.from_c(
    CSolverStats(
      version=SCALY_SOLVER_STATS_VERSION,
      status=int(status),
      native_status=int(native_status),
      iter=int(iter),
      obj=float(obj),
      primal_viol=float(primal_viol),
      step_inf=float(step_inf),
      alpha=float(alpha),
      merit_penalty=float(merit_penalty),
      backtracks=int(backtracks),
      qp_iter=int(qp_iter),
      n_eval_f=int(n_eval_f),
      n_eval_grad_f=int(n_eval_grad_f),
      n_eval_g=int(n_eval_g),
      n_eval_jac_g=int(n_eval_jac_g),
      n_eval_h=int(n_eval_h),
    )
  )


__all__ = [
  "BOOL",
  "F64",
  "I32",
  "I64",
  "INF",
  "const_bool",
  "const_int",
  "fresh_names",
  "index",
  "make_solver_stats",
  "masked_min",
  "on_rows",
  "std_max",
  "std_min",
  "unique_name",
  "zeros_for_spec",
]
