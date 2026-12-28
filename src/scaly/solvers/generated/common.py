"""Shared tracing helpers, loop/branch builders, safe norms, and statistics assembly for generated solvers."""

from __future__ import annotations

import contextlib
import contextvars
import copy
import functools
from collections.abc import Callable, Generator, Mapping
from dataclasses import dataclass
from typing import Annotated, Any

import numpy as np

from ...function.annotated import AnyTensor, CSR, DenseTensor, RowMajor, Tup
from ...function.model import Function
from ...function.sugar import cond as sc_cond, while_loop as sc_while_loop
from ...ir.expr import (
  Expr,
  all_ as sc_all,
  any_ as sc_any,
  broadcast_to,
  concat,
  equal,
  gather,
  index_set,
  isfinite,
  maximum,
  minimum,
  norm_inf,
  where,
)
from ...ir.types import TensorType, dtypes
from ..stats import CSolverStats, SCALY_SOLVER_STATS_VERSION, ScalySolveStatus, SolverStats

# PIQP_INF / bound-infinity threshold: a bound at or beyond it in magnitude is absent.
INF = 1e30

F64 = dtypes.float64
BOOL = dtypes.bool_
I32 = dtypes.int32
I64 = dtypes.int64


def unset() -> Any:
  """Placeholder for a dataclass attribute populated by init or resize before it is read."""
  return None


def const_bool(value: bool) -> Expr:
  return Expr.const(np.array(value), dtype=BOOL)


def const_int(value: int) -> Expr:
  """An int32 scalar constant, matching status codes and loop counters."""
  return Expr.const(np.array(int(value), dtype=np.int32), dtype=I32)


def index(values: Any) -> Expr:
  """An int64 constant index table for ``gather`` or ``segment_sum``."""
  return Expr.const(np.asarray(values, dtype=np.int64), dtype=I64)


def zeros(size: int) -> Expr:
  return Expr.const(np.zeros(size))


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


def set_head(x: Expr, source: Expr, count: int) -> Expr:
  """Copy the first ``count`` entries of ``source`` into ``x``, keeping the tail of ``x``."""
  if count == 0:
    return x
  head = index(np.arange(count))
  return index_set(x, head, gather(source, head))


def at_rows(v: Expr, idx: np.ndarray) -> Expr:
  """Gather entries at ``idx`` from a vector, returning an empty vector when ``idx`` is empty."""
  if len(idx) == v.shape[0]:
    return v
  return gather(v, index(idx)) if len(idx) > 0 else zeros(0)


def on_rows(v: Expr, idx: np.ndarray, m: int) -> Expr:
  """Scatter ``v`` into a zero vector of length ``m`` at ``idx``."""
  if len(idx) == m:
    return v
  return index_set(zeros(m), index(idx), v) if len(idx) > 0 else zeros(m)


def inf_norm(x: Expr) -> Expr:
  """Infinity norm, returning 0.0 for an empty vector."""
  return Expr.const(0.0) if x.size == 0 else norm_inf(x)


def masked_min(x: Expr, mask: Expr) -> Expr:
  """Smallest entry of ``x`` where ``mask`` holds, or ``+inf`` when none does."""
  return Expr.const(np.inf) if x.size == 0 else where(mask, x, np.inf).min()


def all_true(mask: Expr) -> Expr:
  return sc_all(mask)


def any_true(mask: Expr) -> Expr:
  return sc_any(mask)


def all_finite(*vectors: Expr) -> Expr:
  """True iff every entry of every given vector is finite."""
  return functools.reduce(lambda a, b: a & b, (sc_all(isfinite(v)) for v in vectors))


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
  """Reset `unique_name` numbering from zero so generated Functions have deterministic names for the JIT cache."""
  token = _names.set([0])
  try:
    yield
  finally:
    _names.reset(token)


@dataclass(frozen=True)
class Layout:
  """Named values packed as one Scaly tree, nesting into groups of at most eight leaves."""

  names: tuple[str, ...]
  types: tuple[TensorType, ...]
  prefix: str = ""

  @classmethod
  def of(cls, values: Mapping[str, Expr], prefix: str = "") -> Layout:
    return cls(tuple(values), tuple(v.type for v in values.values()), prefix)

  def annotation(self) -> Any:
    declare_leaf = lambda name, type_: Annotated[AnyTensor, type_, self.prefix + name, CSR if type_.pattern is not None else RowMajor]
    return _nest([declare_leaf(name, type_) for name, type_ in zip(self.names, self.types, strict=True)], Tup.of)

  def pack(self, values: Mapping[str, Any]) -> Any:
    return _nest([values[name] for name in self.names], lambda *parts: parts)

  def unpack(self, tree: Any) -> dict[str, Expr]:
    return dict(zip(self.names, _flatten(tree), strict=True))


class Outlined:
  """A function generated once and called from every site, rather than inlined at each call."""

  def __init__(self, fn: Callable[[dict[str, Expr]], Mapping[str, Expr]], name: str) -> None:
    self._fn, self._name = fn, name
    self._function: Function[Any, Any] | None = None
    self._inputs: Layout | None = None
    self._outputs: list[str] = []

  def __call__(self, inputs: Mapping[str, Expr]) -> dict[str, Expr]:
    layout = Layout(tuple(inputs), tuple(TensorType(v.type.shape, v.type.dtype, pattern=v.type.pattern) for v in inputs.values()), "in_")
    if self._function is None:
      self._inputs = layout
      names = self._outputs

      def body(tree: Any) -> Any:
        out = self._fn(layout.unpack(tree))
        names.extend(out)
        return _nest([out[name] for name in names], lambda *parts: parts)

      self._function = Function.build(body, (layout.annotation(),), name=unique_name(self._name))
    elif layout != self._inputs:
      raise ValueError(f"{self._name}: called with other inputs than at its first call")
    return dict(zip(self._outputs, _flatten(self._function(layout.pack(inputs))), strict=True))


def _nest(parts: list[Any], group: Callable[..., Any]) -> Any:
  while len(parts) > 8:
    parts = [group(*parts[i : i + 8]) if len(parts[i : i + 8]) > 1 else parts[i] for i in range(0, len(parts), 8)]
  return group(*parts)


def _flatten(tree: Any) -> list[Expr]:
  if isinstance(tree, tuple):
    return [leaf for part in tree for leaf in _flatten(part)]
  return [tree]


def branch(
  selector: Expr,
  operands: Mapping[str, Expr],
  if_false: Callable[[dict[str, Expr]], Mapping[str, Expr]],
  if_true: Callable[[dict[str, Expr]], Mapping[str, Expr]],
  outputs: Layout,
  name: str,
) -> dict[str, Expr]:
  """``sc.cond`` over named operands: only the selected branch executes in generated C."""
  inputs = Layout.of(operands, "in_")
  outputs = Layout(outputs.names, outputs.types, "out_")

  def make(fn: Callable[[dict[str, Expr]], Mapping[str, Expr]], stem: str) -> Function[Any, Any]:
    def traced(tree: Any) -> Any:
      return outputs.pack(fn(inputs.unpack(tree)))

    return Function.build(traced, (inputs.annotation(),), outputs.annotation(), unique_name(stem))

  result = sc_cond(selector, (make(if_false, f"{name}_no"), make(if_true, f"{name}_yes")), inputs.pack(operands))
  return outputs.unpack(result)


def loop(
  keep_going: Callable[[dict[str, Expr], dict[str, Expr]], Expr],
  step: Callable[[dict[str, Expr], dict[str, Expr]], Mapping[str, Expr]],
  state: Mapping[str, Expr],
  params: Mapping[str, Expr],
  max_iter: int,
  name: str,
) -> dict[str, Expr]:
  """``sc.while_loop`` over a named carry state and named loop-invariant parameters."""
  carry, fixed = Layout.of(state, "carry_"), Layout.of(params, "param_")
  carry_tree = carry.annotation()
  go = Annotated[DenseTensor, TensorType((), BOOL), "go"]
  if params:

    def cond(tree: Any, param_tree: Any) -> Expr:
      return keep_going(carry.unpack(tree), fixed.unpack(param_tree))

    def body(tree: Any, param_tree: Any) -> Any:
      return carry.pack(step(carry.unpack(tree), fixed.unpack(param_tree)))

    inputs = (carry_tree, fixed.annotation())
    condition = Function.build(cond, inputs, go, unique_name(f"{name}_cond"))
    iteration = Function.build(body, inputs, carry_tree, unique_name(f"{name}_body"))
    final, _ = sc_while_loop(condition, iteration, (carry.pack(state),), max_iter=max_iter, params=(fixed.pack(params),))
  else:

    def cond_alone(tree: Any) -> Expr:
      return keep_going(carry.unpack(tree), {})

    def body_alone(tree: Any) -> Any:
      return carry.pack(step(carry.unpack(tree), {}))

    condition = Function.build(cond_alone, (carry_tree,), go, unique_name(f"{name}_cond"))
    iteration = Function.build(body_alone, (carry_tree,), carry_tree, unique_name(f"{name}_body"))
    final, _ = sc_while_loop(condition, iteration, (carry.pack(state),), max_iter=max_iter)
  return carry.unpack(final)


def declare(groups: tuple[dict[str, Expr], ...]) -> tuple[Any, tuple[Any, ...]]:
  """Build ``Tup.of`` type annotations and packed values for a tuple of named expression dicts."""
  args = Tup.of(
    *(
      _nest(
        [Annotated[AnyTensor, value.type, name, CSR if value.type.pattern is not None else RowMajor] for name, value in group.items()],
        Tup.of,
      )
      for group in groups
    )
  )
  return args, tuple(_nest(list(group.values()), lambda *parts: parts) for group in groups)


def named(groups: list[list[str]], tree: Any) -> dict[str, Expr]:
  """Unpack a nested argument tree produced by `declare` back into a flat name-to-Expr dict."""
  return {name: value for names, values in zip(groups, tree, strict=True) for name, value in zip(names, _flatten(values), strict=True)}


def nested(groups: list[list[str]], values: dict[str, Expr]) -> tuple[Any, ...]:
  """Inverse of `named`."""
  return tuple(_nest([values[name] for name in names], lambda *parts: parts) for names in groups)


def with_values(obj: Any, **values: Expr) -> Any:
  """Shallow copy of ``obj`` with the given attributes replaced."""
  obj = copy.copy(obj)
  for name, value in values.items():
    setattr(obj, name, value)
  return obj


def get_fields(objects: Any, fields: Mapping[str, tuple[str, ...]]) -> dict[str, Expr]:
  """Collect ``member__attribute`` expressions from ``objects``."""
  return {f"{member}__{name}": getattr(getattr(objects, member), name) for member, names in fields.items() for name in names}


def set_fields(objects: Any, values: Mapping[str, Expr]) -> None:
  """Write ``member__attribute`` expressions back onto ``objects``."""
  for key, value in values.items():
    member, name = key.split("__")
    setattr(getattr(objects, member), name, value)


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


# Re-export commonly used expression ops so submodules can share one import surface.
__all__ = [
  "BOOL",
  "F64",
  "I32",
  "I64",
  "INF",
  "Layout",
  "Outlined",
  "all_finite",
  "all_true",
  "any_true",
  "at_rows",
  "branch",
  "broadcast_to",
  "concat",
  "const_bool",
  "const_int",
  "declare",
  "equal",
  "fresh_names",
  "get_fields",
  "index",
  "inf_norm",
  "loop",
  "make_solver_stats",
  "masked_min",
  "maximum",
  "minimum",
  "named",
  "nested",
  "on_rows",
  "set_fields",
  "set_head",
  "std_max",
  "std_min",
  "unique_name",
  "unset",
  "where",
  "with_values",
  "zeros",
  "zeros_for_spec",
]
