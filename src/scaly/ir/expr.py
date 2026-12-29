"""Expression dialect vocabulary: ``ExprOp``, ``OP_INFO``, ``Expr``, interning, builders, topo.

The verify rules are ``ir/expr_spec.py`` and ``function/sugar.py`` owns ``vmap``, the builder that
needs a ``Function``. The assembly printers are ``ir/text.py``. ``format_expr`` stays here with
helpers for type text because ``Expr.debug`` calls it, and moving it would make ``ir/expr.py``
import ``ir/text.py``, which imports ``ir/expr.py``.
"""

from __future__ import annotations

import builtins
import hashlib
import string
import struct
import weakref
from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from enum import IntEnum, StrEnum
from types import EllipsisType
from typing import TYPE_CHECKING, Any, Generator, Generic, Iterable, Iterator, Literal, Mapping, Protocol, Sequence, overload

import numpy as np
from numpy.typing import ArrayLike

from .layout import _is_scipy_sparse, SparseArray
from .support import (
  Support,
  compute_support,
  index_entries,
  index_shape,
  reduce_entries,
  slice_entries,
  transpose_entries,
  _constant_condition,
  _is_full_slice,
)
from .types import (
  CanonicalPattern,
  SparsityPattern,
  DType,
  Lowering,
  TensorType,
  _array_data,
  as_dtype,
  as_shape,
  broadcast_shape,
  dtypes,
  frozen,
  stored_indices,
)

if TYPE_CHECKING:
  from ..function.concrete import ConcreteFunction
  from ..function.extern import _Extern

type ExprLike = Expr | ArrayLike
"""An operand: an ``Expr``, or a NumPy or Python value that becomes a constant."""
type _IndexItem = int | np.integer | slice | EllipsisType | None | np.ndarray
type Index = _IndexItem | tuple[_IndexItem, ...]
"""A static index for ``Expr.__getitem__``: integers, slices, ``...``, ``None``, or a 1D integer/boolean NumPy array."""


class ExprOp(StrEnum):
  """The expression dialect's operation set.

  A ``StrEnum``, so an op is a proper enum value and still prints and serializes as its name.
  ``OP_INFO`` carries the arity and the differentiability of each.
  """

  INPUT = "input"
  CONST = "const"
  PACK = "pack"
  VALUES = "values"
  NEG = "neg"
  SIN = "sin"
  COS = "cos"
  TAN = "tan"
  ASIN = "asin"
  ACOS = "acos"
  ATAN = "atan"
  SINH = "sinh"
  COSH = "cosh"
  TANH = "tanh"
  ERF = "erf"
  EXP = "exp"
  LOG = "log"
  SQRT = "sqrt"
  ABS = "abs"
  FLOOR = "floor"
  CEIL = "ceil"
  ADD = "add"
  SUB = "sub"
  MUL = "mul"
  DIV = "div"
  POW = "pow"
  ATAN2 = "atan2"
  MINIMUM = "minimum"
  MAXIMUM = "maximum"
  LT = "lt"
  LE = "le"
  EQ = "eq"
  NE = "ne"
  AND = "and"
  OR = "or"
  NOT = "not"
  ISFINITE = "isfinite"
  SELECT = "select"
  CAST = "cast"
  FLOORDIV = "floordiv"
  MOD = "mod"
  REDUCE = "reduce"
  RESHAPE = "reshape"
  TRANSPOSE = "transpose"
  SLICE = "slice"
  GATHER = "gather"
  SCATTER = "scatter"
  STACK = "stack"
  CONCAT = "concat"
  MATMUL = "matmul"
  CALL = "call"
  EXTERN = "extern"
  LOOP = "loop"
  COND = "cond"
  PRINT = "print"
  STOP_GRADIENT = "stop_gradient"


CALLEE_OPS = {ExprOp.CALL, ExprOp.LOOP, ExprOp.EXTERN, ExprOp.COND}


COMMON_ELEMENTWISE_UNARY = {
  ExprOp.NEG,
  ExprOp.SIN,
  ExprOp.COS,
  ExprOp.TAN,
  ExprOp.ASIN,
  ExprOp.ACOS,
  ExprOp.ATAN,
  ExprOp.SINH,
  ExprOp.COSH,
  ExprOp.TANH,
  ExprOp.ERF,
  ExprOp.EXP,
  ExprOp.LOG,
  ExprOp.SQRT,
  ExprOp.ABS,
  ExprOp.FLOOR,
  ExprOp.CEIL,
  ExprOp.NOT,
  ExprOp.ISFINITE,
  ExprOp.CAST,
}

COMMON_ELEMENTWISE_BINARY = {
  ExprOp.ADD,
  ExprOp.SUB,
  ExprOp.MUL,
  ExprOp.DIV,
  ExprOp.POW,
  ExprOp.ATAN2,
  ExprOp.MINIMUM,
  ExprOp.MAXIMUM,
  ExprOp.LT,
  ExprOp.LE,
  ExprOp.EQ,
  ExprOp.NE,
  ExprOp.AND,
  ExprOp.OR,
  ExprOp.FLOORDIV,
  ExprOp.MOD,
}

COMMON_ELEMENTWISE_TERNARY = {ExprOp.SELECT}

COMMON_STRUCTURAL = {
  ExprOp.INPUT,
  ExprOp.CONST,
  ExprOp.PACK,
  ExprOp.VALUES,
  ExprOp.REDUCE,
  ExprOp.RESHAPE,
  ExprOp.TRANSPOSE,
  ExprOp.SLICE,
  ExprOp.GATHER,
  ExprOp.SCATTER,
  ExprOp.STACK,
  ExprOp.CONCAT,
  ExprOp.MATMUL,
  ExprOp.CALL,
  ExprOp.EXTERN,
  ExprOp.LOOP,
  ExprOp.COND,
  ExprOp.PRINT,
  ExprOp.STOP_GRADIENT,
}

# Deliberately not in the MVP set: expm1/log1p (nice but low priority), splines/interpolants
# (important but require carefully specified extrapolation, knots, derivatives, and codegen tables),
# matrix exponentials/decompositions, and solver/control-flow ops.
COMMON_OPS = COMMON_STRUCTURAL | COMMON_ELEMENTWISE_UNARY | COMMON_ELEMENTWISE_BINARY | COMMON_ELEMENTWISE_TERNARY


@dataclass(frozen=True, slots=True)
class OpInfo:
  """What the compiler knows about one ``ExprOp``: its arity (``None`` for variadic) and whether it
  has derivative rules. ``OP_INFO`` holds one per op.

  ``pattern_rule`` gives the stored pattern of an elementwise op or ``MATMUL`` with a sparse
  operand. An elementwise op without one refuses a sparse operand. Movement ops and reductions
  compute the pattern from the stored coordinates instead. ``support_rule`` names how ``Expr.support`` follows the op, ``None`` when
  any entry may be nonzero.
  """

  op: ExprOp
  arity: int | None
  differentiable: bool = True
  pattern_rule: Literal["preserve", "union", "intersection", "numerator", "matmul"] | None = None
  support_rule: (
    Literal[
      "const",
      "pack",
      "values",
      "preserve",
      "union",
      "select",
      "numerator",
      "reduce",
      "transpose",
      "slice",
      "gather",
      "scatter",
      "stack",
      "concat",
      "call",
      "loop",
      "cond",
    ]
    | None
  ) = None

  @property
  def name(self) -> str:
    return self.op.value


OP_INFO: dict[ExprOp, OpInfo] = {
  ExprOp.INPUT: OpInfo(ExprOp.INPUT, 0),
  ExprOp.CONST: OpInfo(ExprOp.CONST, 0, False, support_rule="const"),
  ExprOp.PACK: OpInfo(ExprOp.PACK, 1, support_rule="pack"),
  ExprOp.VALUES: OpInfo(ExprOp.VALUES, 1, support_rule="values"),
  ExprOp.NEG: OpInfo(ExprOp.NEG, 1, pattern_rule="preserve"),
  ExprOp.SIN: OpInfo(ExprOp.SIN, 1, pattern_rule="preserve"),
  ExprOp.COS: OpInfo(ExprOp.COS, 1),
  ExprOp.TAN: OpInfo(ExprOp.TAN, 1, pattern_rule="preserve"),
  ExprOp.ASIN: OpInfo(ExprOp.ASIN, 1, pattern_rule="preserve"),
  ExprOp.ACOS: OpInfo(ExprOp.ACOS, 1),
  ExprOp.ATAN: OpInfo(ExprOp.ATAN, 1, pattern_rule="preserve"),
  ExprOp.SINH: OpInfo(ExprOp.SINH, 1, pattern_rule="preserve"),
  ExprOp.COSH: OpInfo(ExprOp.COSH, 1),
  ExprOp.TANH: OpInfo(ExprOp.TANH, 1, pattern_rule="preserve"),
  ExprOp.ERF: OpInfo(ExprOp.ERF, 1, pattern_rule="preserve"),
  ExprOp.EXP: OpInfo(ExprOp.EXP, 1),
  ExprOp.LOG: OpInfo(ExprOp.LOG, 1),
  ExprOp.SQRT: OpInfo(ExprOp.SQRT, 1, pattern_rule="preserve"),
  ExprOp.ABS: OpInfo(ExprOp.ABS, 1, pattern_rule="preserve"),
  ExprOp.FLOOR: OpInfo(ExprOp.FLOOR, 1, True, pattern_rule="preserve"),
  ExprOp.CEIL: OpInfo(ExprOp.CEIL, 1, True, pattern_rule="preserve"),
  ExprOp.ADD: OpInfo(ExprOp.ADD, 2, pattern_rule="union"),
  ExprOp.SUB: OpInfo(ExprOp.SUB, 2, pattern_rule="union"),
  ExprOp.MUL: OpInfo(ExprOp.MUL, 2, pattern_rule="intersection"),
  ExprOp.DIV: OpInfo(ExprOp.DIV, 2, pattern_rule="numerator"),
  ExprOp.POW: OpInfo(ExprOp.POW, 2),
  ExprOp.ATAN2: OpInfo(ExprOp.ATAN2, 2),
  ExprOp.MINIMUM: OpInfo(ExprOp.MINIMUM, 2, True, pattern_rule="union"),
  ExprOp.MAXIMUM: OpInfo(ExprOp.MAXIMUM, 2, True, pattern_rule="union"),
  # Each predicate or logic op that is false wherever both operands are zero follows their union;
  # the others (x <= x, x == x, not 0, isfinite(0)) are true at zero and have no support rule.
  ExprOp.LT: OpInfo(ExprOp.LT, 2, False, support_rule="union"),
  ExprOp.LE: OpInfo(ExprOp.LE, 2, False),
  ExprOp.EQ: OpInfo(ExprOp.EQ, 2, False),
  ExprOp.NE: OpInfo(ExprOp.NE, 2, False, support_rule="union"),
  ExprOp.AND: OpInfo(ExprOp.AND, 2, False, support_rule="union"),
  ExprOp.OR: OpInfo(ExprOp.OR, 2, False, support_rule="union"),
  ExprOp.NOT: OpInfo(ExprOp.NOT, 1, False),
  ExprOp.ISFINITE: OpInfo(ExprOp.ISFINITE, 1, False),
  ExprOp.SELECT: OpInfo(ExprOp.SELECT, 3, pattern_rule="union", support_rule="select"),
  ExprOp.CAST: OpInfo(ExprOp.CAST, 1, pattern_rule="preserve"),
  # A zero divisor gives 0, so the dividend's zeros stay.
  ExprOp.FLOORDIV: OpInfo(ExprOp.FLOORDIV, 2, False, pattern_rule="numerator"),
  ExprOp.MOD: OpInfo(ExprOp.MOD, 2, False, pattern_rule="numerator"),
  ExprOp.REDUCE: OpInfo(ExprOp.REDUCE, 1, support_rule="reduce"),
  ExprOp.RESHAPE: OpInfo(ExprOp.RESHAPE, 1, support_rule="preserve"),
  ExprOp.TRANSPOSE: OpInfo(ExprOp.TRANSPOSE, 1, support_rule="transpose"),
  ExprOp.SLICE: OpInfo(ExprOp.SLICE, 1, support_rule="slice"),
  ExprOp.GATHER: OpInfo(ExprOp.GATHER, 2, support_rule="gather"),
  ExprOp.SCATTER: OpInfo(ExprOp.SCATTER, 3, support_rule="scatter"),
  ExprOp.STACK: OpInfo(ExprOp.STACK, None, support_rule="stack"),
  ExprOp.CONCAT: OpInfo(ExprOp.CONCAT, None, support_rule="concat"),
  ExprOp.MATMUL: OpInfo(ExprOp.MATMUL, None, pattern_rule="matmul"),
  ExprOp.CALL: OpInfo(ExprOp.CALL, None, support_rule="call"),
  ExprOp.EXTERN: OpInfo(ExprOp.EXTERN, None),
  ExprOp.COND: OpInfo(ExprOp.COND, None, support_rule="cond"),
  ExprOp.LOOP: OpInfo(ExprOp.LOOP, None, support_rule="loop"),
  ExprOp.PRINT: OpInfo(ExprOp.PRINT, None, support_rule="preserve"),
  ExprOp.STOP_GRADIENT: OpInfo(ExprOp.STOP_GRADIENT, 1, pattern_rule="preserve"),
}


def _broadcast_pattern(type_: TensorType, shape: tuple[int, int]) -> CanonicalPattern:
  pattern = type_.pattern
  if pattern is None:
    return CanonicalPattern(shape, tuple(r for r in range(shape[0]) for _ in range(shape[1])), tuple(range(shape[1])) * shape[0])
  if pattern.shape == shape:
    return pattern
  if broadcast_shape(pattern.shape, shape) != shape:
    raise ValueError(f"cannot broadcast pattern {pattern.shape} to {shape}")
  coordinates = [
    (r, c)
    for row, col in zip(pattern.rows, pattern.cols, strict=True)
    for r in (range(shape[0]) if pattern.shape[0] == 1 else (row,))
    for c in (range(shape[1]) if pattern.shape[1] == 1 else (col,))
  ]
  return CanonicalPattern(shape, tuple(r for r, _ in coordinates), tuple(c for _, c in coordinates))


def _movement_entries(
  op: ExprOp, types: tuple[TensorType, ...], shape: tuple[int, ...], attrs: Mapping[str, Any], indices: np.ndarray | None
) -> np.ndarray:
  chunks = []
  offset = 0
  for i, type_ in enumerate(types):
    entries = stored_indices(type_)
    if op == ExprOp.REDUCE:
      entries = reduce_entries(entries, type_.shape, attrs["axes"])
    elif op == ExprOp.TRANSPOSE:
      entries = transpose_entries(entries, type_.shape, attrs["axes"])
    elif op == ExprOp.SLICE:
      entries, _ = slice_entries(entries, type_.shape, attrs["index"])
    elif op == ExprOp.GATHER:
      assert indices is not None
      entries = np.flatnonzero(np.isin(indices.reshape(-1), entries))
    elif op == ExprOp.SCATTER:
      assert indices is not None
      entries = indices.reshape(-1)[entries]
    elif op in (ExprOp.STACK, ExprOp.CONCAT):
      axis = attrs["axis"]
      coords = list(np.unravel_index(entries, type_.shape))
      if op == ExprOp.STACK:
        coords.insert(axis, np.full(len(entries), i))
      else:
        coords[axis] += offset
        offset += type_.shape[axis]
      entries = np.ravel_multi_index(tuple(coords), shape)
    chunks.append(entries)
  return np.concatenate(chunks)


def stored_pattern(
  op: ExprOp,
  types: tuple[TensorType, ...],
  shape: tuple[int, ...],
  attrs: Mapping[str, Any] | None = None,
  *,
  indices: np.ndarray | None = None,
) -> CanonicalPattern | None:
  """Apply the fixed storage rule, also usable for support restricted to sparse operands."""
  if op == ExprOp.SELECT:
    if types[0].pattern is not None and not any(t.pattern is not None for t in types[1:]):
      raise ValueError("select has no stored-pattern rule for a sparse condition with dense branches; use to_dense() explicitly")
    types = types[1:]
  if op == ExprOp.MATMUL and attrs is not None and (sampled := attrs.get("sampled")) is not None:
    if (
      not isinstance(sampled, CanonicalPattern)
      or sampled.shape != shape[-2:]
      or any(t.ndim < 2 for t in types)
      or len(shape) == 2
      and any(t.pattern is None for t in types)
    ):
      raise ValueError("sampled MATMUL requires matrix operands and a matching canonical output pattern")
    return sampled
  if not any(t.pattern is not None for t in types):
    return None
  if op == ExprOp.REDUCE:
    assert attrs is not None
    if len(shape) < 2 or (attrs["kind"] != "add" and any(types[0].shape[axis] == 0 for axis in attrs["axes"])):
      return None
    if all(axis < types[0].ndim - 2 for axis in attrs["axes"]) and all(types[0].shape[axis] for axis in attrs["axes"]):
      return types[0].pattern
  # An empty batch has no stored coordinates to project onto the matrix axes.
  if op == ExprOp.SLICE and attrs is not None and len(shape) >= 2 and all(shape[:-2]):
    source = types[0]
    if all(_is_full_slice(item, dim) for item, dim in zip(attrs["index"][-2:], source.shape[-2:], strict=True)):
      return source.pattern
  if op == ExprOp.RESHAPE and shape == types[0].shape:
    return types[0].pattern
  if op == ExprOp.TRANSPOSE and attrs is not None and attrs["axes"] == tuple(range(types[0].ndim)):
    return types[0].pattern
  if op in (ExprOp.REDUCE, ExprOp.RESHAPE, ExprOp.TRANSPOSE, ExprOp.SLICE, ExprOp.GATHER, ExprOp.SCATTER, ExprOp.STACK, ExprOp.CONCAT):
    if len(shape) < 2:
      return None
    entries = _movement_entries(op, types, shape, attrs or {}, indices)
    width = shape[-2] * shape[-1]
    local = np.unique(entries % width) if width else np.empty(0, dtype=np.int64)
    return CanonicalPattern((shape[-2], shape[-1]), tuple(map(int, local // shape[-1])), tuple(map(int, local % shape[-1])))
  rule = OP_INFO[op].pattern_rule
  if rule == "matmul" and len(shape) < 2:
    return None
  if rule is None or len(shape) < 2:
    raise ValueError(f"{op} has no stored-pattern rule for sparse operands with output shape {shape}; use to_dense() explicitly")
  if rule == "preserve":
    return types[0].pattern
  matrix_shape = (shape[-2], shape[-1])
  if rule == "numerator":
    if types[1].pattern is not None:
      raise ValueError(f"{op} has no stored-pattern rule for a sparse denominator; use to_dense() explicitly")
    return _broadcast_pattern(types[0], matrix_shape)
  if rule == "intersection" and any(t.pattern is None for t in types):
    return _broadcast_pattern(next(t for t in types if t.pattern is not None), matrix_shape)
  if rule == "matmul":
    if any(t.ndim == 1 for t in types):
      return None
    x, y = types
    if x.pattern is None or y.pattern is None:
      rows = range(x.shape[-2]) if x.pattern is None else sorted(set(x.pattern.rows))
      cols = range(y.shape[-1]) if y.pattern is None else sorted(set(y.pattern.cols))
      return CanonicalPattern(matrix_shape, tuple(r for r in rows for _ in cols), tuple(c for _ in rows for c in cols))
    return x.pattern.matmul(y.pattern)
  a, b = (_broadcast_pattern(t, matrix_shape) for t in types)
  return a.union(b) if rule == "union" else a.intersection(b)


def _pattern_text(pattern: CanonicalPattern | None) -> str:
  return "" if pattern is None else f" nnz={pattern.nnz} pattern={pattern.digest[:12]}"


def _type_text(type_: TensorType) -> str:
  return f"{type_.dtype}{type_.shape}{_pattern_text(type_.pattern)}"


def check_stored_pattern(op: ExprOp, args: tuple[Expr, ...], type_: TensorType, attrs: Mapping[str, Any] | None = None) -> None:
  """Reject an unsupported sparse operation or an output pattern that disagrees with its rule."""
  if op == ExprOp.INPUT:
    return
  if op == ExprOp.PACK:
    if type_.pattern is None or args[0].type.pattern is not None or args[0].shape != type_.storage_shape:
      raise ValueError("PACK requires dense stored values matching the sparse storage shape")
    return
  if op == ExprOp.VALUES:
    if args[0].type.pattern is None or type_.pattern is not None or type_.shape != args[0].type.storage_shape:
      raise ValueError("VALUES requires a sparse operand and its dense storage shape")
    return
  if op in CALLEE_OPS:
    return  # The verifier checks the callee signature.
  indices = None
  if op in (ExprOp.GATHER, ExprOp.SCATTER):
    source = args[0] if op == ExprOp.GATHER else args[2]
    if type_.pattern is None and source.type.pattern is None:
      return
    if args[1].value is None:
      if type_.pattern is not None:
        raise ValueError("runtime indexing requires a dense result")
      return
    indices = index_entries(args[0].shape, args[1].value, (attrs or {}).get("axis"))
    if op == ExprOp.SCATTER and args[0].support != frozenset():
      if type_.pattern is not None:
        raise ValueError("scatter with a nonzero base requires a dense result")
      return
    args = (source,)
  expected = stored_pattern(op, tuple(arg.type for arg in args), type_.shape, attrs, indices=indices)
  if type_.pattern is not expected:
    raise ValueError(
      f"{op} output pattern disagrees with its stored-pattern rule:"
      f" got{_pattern_text(type_.pattern) or ' dense'}, expected{_pattern_text(expected) or ' dense'}"
    )


def _asarray(value: ArrayLike | SparseArray, *, dtype: DType | str | None = None) -> np.ndarray:
  np_dtype = as_dtype(dtype).numpy() if dtype is not None else np.float64
  if np.issubdtype(np_dtype, np.floating):
    return np.asarray(value).astype(np_dtype, copy=False)
  return np.asarray(value, dtype=np_dtype)


# Construction-time hash-consing cache. Two ``Expr(...)`` constructions with the same
# (op, args-by-identity, type, name, value-bytes, attrs, lowering) collapse to a single
# Python object — so structural equality becomes identity, ``is`` works as a fast equality
# check, and any pass that builds new graphs gets CSE for free.
#
# WeakValueDictionary lets nodes be garbage-collected when no live reference remains; the
# cache shrinks automatically. Arg refs in cache keys are weakrefs, not raw ``id(...)``
# integers, so CPython id reuse cannot alias a new subgraph to a still-cached old node.
_NODE_CACHE: weakref.WeakValueDictionary[tuple[Any, ...], "Expr"] = weakref.WeakValueDictionary()


def _intern_key(
  op: ExprOp,
  args: tuple["Expr", ...],
  type_: "TensorType",
  name: str | None,
  value: np.ndarray | None,
  attrs: Mapping[str, Any],
  lowering: Lowering,
) -> tuple[Any, ...]:
  args_key = tuple(weakref.ref(a) for a in args)
  value_key = None if value is None else _array_key(value)
  return (op.value, args_key, type_, name, value_key, _attrs_key(attrs), lowering)


class Inv[T]:
  """A typing-only invariant box: ``Expr``'s and a declaration's two interpretations are read through it."""

  value: T


if TYPE_CHECKING:
  from typing_extensions import TypeVar as _TypeVar

  _Storage = _TypeVar("_Storage", bound=np.ndarray | SparseArray, default=Any)
else:
  from typing import TypeVar as _TypeVar

  _Storage = _TypeVar("_Storage")


# ``init=False``: ``__new__`` is the whole constructor. A generated ``__init__`` would run again on
# the node an interning hit returns, which Functions already hold.
@dataclass(frozen=True, slots=True, weakref_slot=True, eq=False, init=False)
class Expr(Generic[_Storage]):
  """One node of the expression graph: an op, its argument nodes and the resulting ``TensorType``.

  Nodes are immutable and interned, so building the same expression twice returns the same
  object. Create leaves with ``sym`` and ``const``, then combine them with the operators, methods
  and builders below.
  """

  op: ExprOp
  args: tuple[Expr, ...] = ()
  type: TensorType = field(default_factory=TensorType)
  name: str | None = None
  value: np.ndarray | None = None
  attrs: Mapping[str, Any] = field(default_factory=dict)
  lowering: Lowering = "auto"
  # Frozen → safe to cache. Populated lazily by structural_key on first call.
  _key_cache: tuple[Any, ...] | None = field(default=None, init=False, repr=False, compare=False)
  _value_key: tuple[Any, ...] | None = field(default=None, init=False, repr=False, compare=False)
  _attrs_key_cache: tuple[tuple[str, Any], ...] = field(default=(), init=False, repr=False, compare=False)
  _support_cache: tuple[Support] | None = field(default=None, init=False, repr=False, compare=False)
  _custom_derivative_cache: bool | None = field(default=None, init=False, repr=False, compare=False)

  __array_priority__ = 1000

  # ``Storage`` only annotates a ``@function`` parameter or result: the type that leaf takes in a
  # numerical call, ``np.ndarray`` or ``NumericalArray``.
  if TYPE_CHECKING:

    @property
    def __sym__(self) -> Inv[Expr]: ...
    @property
    def __num__(self) -> Inv[_Storage]: ...

  @property
  def id(self) -> int:
    # Interned: two structurally-equal Expr's are the same Python object, so Python's
    # ``id()`` doubles as the structural identity. Stable for the object's lifetime; the
    # WeakValueDictionary releases the slot when GC reclaims the node, so id reuse is
    # safe (any memo dict still holding the node also holds it alive).
    return id(self)

  def __new__(
    cls,
    op: ExprOp | None = None,
    args: tuple["Expr", ...] = (),
    type: TensorType | None = None,
    name: str | None = None,
    value: np.ndarray | None = None,
    attrs: Mapping[str, Any] | None = None,
    lowering: Lowering = "auto",
  ) -> "Expr":
    if op is None:  # callers like ``copy.copy`` / pickling instantiate w/o args
      return object.__new__(cls)
    type_eff = type if type is not None else TensorType()
    if type_eff.pattern is not None or any(arg.type.pattern is not None for arg in args):
      check_stored_pattern(op, args, type_eff, attrs)
    attrs_eff = attrs if attrs is not None else {}
    if value is not None:
      data = _array_data(value)
      bits = data.view(np.dtype(f"u{value.dtype.itemsize}"))
      if bits.size and np.all(bits == bits.flat[0]):
        value = np.broadcast_to(data.flat[:1].reshape(()), value.shape)
    key = _intern_key(op, args, type_eff, name, value, attrs_eff, lowering)
    cached = _NODE_CACHE.get(key)
    if cached is not None:
      active = _ACTIVE_CREATED.get()
      if active and op not in (ExprOp.INPUT, ExprOp.CONST):
        node_id = id(cached)
        for bucket in active:
          bucket.add(node_id)
      return cached
    instance = object.__new__(cls)
    put = object.__setattr__
    put(instance, "op", op)
    put(instance, "args", tuple(args))
    put(instance, "type", type_eff)
    put(instance, "name", name)
    put(instance, "value", None if value is None else frozen(value))
    put(instance, "attrs", frozen(attrs_eff))
    put(instance, "lowering", lowering)
    put(instance, "_key_cache", None)
    put(instance, "_value_key", key[4])
    put(instance, "_attrs_key_cache", key[5])
    put(instance, "_support_cache", None)
    put(instance, "_custom_derivative_cache", None)
    _NODE_CACHE[key] = instance
    active = _ACTIVE_CREATED.get()
    if active and op not in (ExprOp.INPUT, ExprOp.CONST):
      node_id = id(instance)
      for bucket in active:
        bucket.add(node_id)
    return instance

  @staticmethod
  def sym(
    name: str,
    shape: int | tuple[int, ...] | None = None,
    *,
    dtype: DType | str = dtypes.float64,
    diff: bool = True,
    lowering: Lowering = "auto",
  ) -> Expr:
    """Create a named symbolic input, the leaf every graph is built from.

    Args:
      name: the input's name, which becomes its name on any ``Function`` declaring it.
      shape: an ``int`` for a rank-1 shape, a tuple as given, or ``None`` for a scalar.
      dtype: the element type, ``float64`` unless you say otherwise.
      diff: whether derivatives with respect to this input are meaningful. Setting it to
        ``False`` tells AD the input is a constant parameter, so terms through it vanish.
    """
    return Expr(ExprOp.INPUT, type=TensorType(as_shape(shape), dtype=as_dtype(dtype), diff=diff), name=name, lowering=lowering)

  @staticmethod
  def const(
    value: Any, *, dtype: DType | str | None = None, lowering: Lowering = "auto", pattern: CanonicalPattern | SparsityPattern | None = None
  ) -> Expr:
    """Wrap an array or scalar as a constant node.

    A NumPy array or scalar keeps its dtype, a Python ``bool`` becomes ``bool``, and anything else,
    Python ``int`` and ``float`` included, becomes ``float64``, unless ``dtype`` says otherwise.
    Constants are never differentiable: a derivative with respect to one is structurally zero.

    A SciPy sparse array becomes a sparse constant with its pattern. Duplicate entries are summed
    and explicitly stored zeros stay stored. ``pattern`` instead makes ``value`` the stored values
    of a sparse constant, in the pattern's coordinate order.
    """
    if _is_scipy_sparse(value):
      from scipy.sparse import coo_array

      if pattern is not None:
        raise ValueError("a SciPy sparse constant already declares its pattern")
      coo = coo_array(value, copy=True)
      if len(coo.shape) < 2:
        raise ValueError("a sparse constant must have at least two axes")
      coo.sum_duplicates()
      coordinates = np.unique(np.stack(coo.coords[-2:]), axis=1)
      canonical = CanonicalPattern(coo.shape[-2:], tuple(map(int, coordinates[0])), tuple(map(int, coordinates[1])))
      order = np.lexsort(tuple(reversed(coo.coords)))
      type_ = TensorType(coo.shape, pattern=canonical)
      logical = np.ravel_multi_index(coo.coords, coo.shape)
      if not np.array_equal(logical[order], stored_indices(type_)):
        raise ValueError("batched sparse constants require a shared stored pattern")
      return pack(Expr.const(coo.data[order].reshape(type_.storage_shape), dtype=dtype, lowering=lowering), canonical)
    if pattern is not None:
      return pack(Expr.const(value, dtype=dtype, lowering=lowering), pattern)
    if dtype is None:
      if isinstance(value, np.ndarray | np.generic):
        dtype = value.dtype.name
      elif isinstance(value, bool):
        dtype = dtypes.bool_
      elif isinstance(value, IntEnum):
        dtype = dtypes.int32
      else:
        dtype = dtypes.float64
    dtype_eff = as_dtype(dtype)
    arr = _asarray(value, dtype=dtype_eff)
    return Expr(ExprOp.CONST, type=TensorType(tuple(arr.shape), dtype=dtype_eff, diff=False), value=arr, lowering=lowering)

  @property
  def shape(self) -> tuple[int, ...]:
    return self.type.shape

  @property
  def size(self) -> int:
    return self.type.size

  @property
  def support(self) -> Support:
    """Flat row-major indices of the entries that may be nonzero, or ``None`` when any may be.

    Every other entry is zero for all finite input values. A product with a constant zero counts
    as zero. The result is a set or a sorted array of indices, computed on first access and cached.
    """
    return compute_support(self, OP_INFO, is_map)

  def structural_key(self) -> tuple[Any, ...]:
    stack: list[tuple[Expr, bool]] = [(self, False)]
    while stack:
      node, visited = stack.pop()
      if node._key_cache is not None:
        continue
      if not visited:
        stack.append((node, True))
        stack.extend((arg, False) for arg in reversed(node.args) if arg._key_cache is None)
        continue
      value_key = node._value_key
      key = (
        node.op.value,
        node.name,
        node.type.shape,
        node.type.dtype,
        node.type.diff,
        node.lowering,
        node._attrs_key_cache,
        value_key,
        tuple(arg._key_cache for arg in node.args),
      )
      if node.type.pattern is not None:
        key = (*key, ("pattern", node.type.pattern.digest))
      object.__setattr__(node, "_key_cache", key)
    assert self._key_cache is not None
    return self._key_cache

  def structural_hash(self) -> int:
    return hash(self.structural_key())

  def structurally_equal(self, other: Expr) -> bool:
    return isinstance(other, Expr) and self.structural_key() == other.structural_key()

  def debug(self) -> str:
    return format_expr(self)

  def with_lowering(self, lowering: Lowering) -> Expr:
    if self.op == ExprOp.INPUT and lowering != self.lowering:
      return self._lowering_identity(lowering, name=self.name)
    return self._rebuild(self.args, lowering)

  def _rebuild(self, args: tuple[Expr, ...], lowering: Lowering) -> Expr:
    rebuilt = Expr(self.op, args, self.type, self.name, self.value, self.attrs, lowering)
    if self.op == ExprOp.PRINT and (trace := _PRINT_TRACE.get()) and (origins := trace.get(self)):
      trace.setdefault(rebuilt, set()).update(origins)
    return rebuilt

  def _lowering_identity(self, lowering: Lowering, *, name: str | None = None) -> Expr:
    return Expr(ExprOp.RESHAPE, (self,), self.type, name=name, attrs={"shape": self.shape, "lowering_identity": True}, lowering=lowering)

  def _without_lowering_identity(self) -> Expr:
    node = self
    while node.op == ExprOp.RESHAPE and node.attrs.get("lowering_identity"):
      node = node.args[0]
    return node

  def scalar(self) -> Expr:
    """Return this expression with a hint to expand its procedure into straight-line scalar code.

    The hint overrides the automatic size limits and applies to the entry point too. Expansion
    can retain stores to preserve their rounding and conversion. A ``block`` hint in the same
    function wins. A warning names each operation that stays a loop.
    See the lowering page of *How it works* for the policy.
    """
    return self.with_lowering("scalar")

  def block(self) -> Expr:
    """Return this expression with a hint to keep its procedure as loops over buffers.

    The procedure is not expanded into scalar code and survives as its own C procedure. Every other
    optimization still runs on it.
    """
    return self.with_lowering("block")

  def opaque(self) -> Expr:
    """Prevent scalar expansion of the containing procedure, retaining its loopy form."""
    return self.with_lowering("opaque")

  def reshape(self, shape: int | tuple[int, ...]) -> Expr:
    shape = as_shape(shape)
    if np.prod(shape, dtype=int) != self.size:
      raise ValueError(f"cannot reshape {self.shape} with {self.size} entries to {shape}")
    return Expr(
      ExprOp.RESHAPE,
      (self,),
      TensorType(shape, dtype=self.type.dtype, diff=self.type.diff, pattern=stored_pattern(ExprOp.RESHAPE, (self.type,), shape)),
      attrs={"shape": shape},
      lowering=self.lowering,
    )

  def ravel(self) -> Expr:
    """Flatten this expression to rank 1 in row-major order."""
    return self.reshape((self.size,))

  def squeeze(self, axis: int | tuple[int, ...] | None = None) -> Expr:
    """Remove singleton axes, or only those named by ``axis``.

    Negative axes count from the end. A selected axis must have extent one.
    Omitting ``axis`` removes every singleton axis, possibly producing a scalar.
    """
    return squeeze(self, axis)

  def flatten(self, order: str = "C") -> Expr:
    """Return a rank-1 expression in row-major order. Only ``order='C'`` is supported.

    This is a reshape and does not request a copy of the expression's storage.
    """
    if order != "C":
      raise ValueError("flatten supports only row-major order='C'")
    return self.reshape((self.size,))

  def swapaxes(self, axis1: int, axis2: int) -> Expr:
    """Exchange two axes. Negative axes count from the end."""
    return swapaxes(self, axis1, axis2)

  def transpose(self, axes: tuple[int, ...] | None = None) -> Expr:
    axes = tuple(reversed(range(len(self.shape)))) if axes is None else tuple(axes)
    if sorted(axes) != list(range(len(self.shape))):
      raise ValueError(f"transpose axes {axes} are not a permutation for shape {self.shape}")
    return Expr(
      ExprOp.TRANSPOSE,
      (self,),
      TensorType(
        tuple(self.shape[i] for i in axes),
        dtype=self.type.dtype,
        diff=self.type.diff,
        pattern=stored_pattern(ExprOp.TRANSPOSE, (self.type,), tuple(self.shape[i] for i in axes), {"axes": axes}),
      ),
      attrs={"axes": axes},
      lowering=self.lowering,
    )

  @property
  def T(self) -> Expr:
    return self.transpose()

  def __getitem__(self, index: Index) -> Expr:
    """Select with integers, slices, steps, and 1D integer or boolean NumPy arrays. ``...`` fills remaining axes and ``None`` inserts a singleton axis."""
    if isinstance(index, np.ndarray) and index.ndim > 0:
      return _array_getitem(self, (index,))
    if isinstance(index, tuple) and any(isinstance(item, np.ndarray) and item.ndim > 0 for item in index):
      return _array_getitem(self, index)
    index = _normalize_index(index, self.shape)
    shape = tuple(np.broadcast_to(np.empty(()), self.shape)[index].shape)
    if any(item is None for item in index):
      return self[tuple(item for item in index if item is not None)].reshape(shape)
    return Expr(
      ExprOp.SLICE,
      (self,),
      TensorType(shape, dtype=self.type.dtype, diff=self.type.diff, pattern=stored_pattern(ExprOp.SLICE, (self.type,), shape, {"index": index})),
      attrs={"index": index},
      lowering=self.lowering,
    )

  def gather(self, indices: ExprLike, *, axis: int | None = None, mode: str = "promise_in_bounds", fill_value: float = 0.0) -> Expr:
    return gather(self, indices, axis=axis, mode=mode, fill_value=fill_value)

  def values(self) -> Expr:
    """Return the stored values in row-major coordinate order, as ``sc.values`` does."""
    return values(self)

  def to_dense(self) -> Expr:
    """Place stored values at their coordinates, filling other entries with zero."""
    return to_dense(self)

  def sum(self, axis: int | tuple[int, ...] | None = None, *, keepdims: bool = False) -> Expr:
    """Sum over the chosen axes, or every axis when ``axis`` is ``None``.

    Negative axes count from the end. An empty tuple leaves every entry unchanged.
    ``keepdims`` retains the reduced axes with extent one. Empty domains sum to zero.
    The result keeps the operand's dtype.
    """
    if not (self.type.dtype.is_floating or self.type.dtype.is_integer):
      raise TypeError(f"sum takes floating values or integers, got {self.type.dtype}; convert with sc.cast")
    result = _reduce(self, "add", axis)
    return result.reshape(tuple(1 if i in result.attrs["axes"] else n for i, n in enumerate(self.shape))) if keepdims else result

  def mean(self, axis: int | tuple[int, ...] | None = None, *, keepdims: bool = False) -> Expr:
    """Average over the chosen axes, counting structural zeros in sparse inputs.

    Axes and ``keepdims`` follow ``sum``. An empty reduction domain returns NaN.
    Integer and bool inputs return float64, and floating inputs keep their dtype.
    Integer sums keep their accumulator dtype, bool sums use int64, and the sum
    is cast to float64 before division.
    """
    result = _reduce(cast(self, dtypes.int64) if self.type.dtype.is_bool else self, "add", axis)
    count = int(np.prod([self.shape[i] for i in result.attrs["axes"]], dtype=np.int64))
    if keepdims:
      result = result.reshape(tuple(1 if i in result.attrs["axes"] else n for i, n in enumerate(self.shape)))
    if not result.type.dtype.is_floating:
      result = cast(result, dtypes.float64)
    if count == 0:
      return _uniform(np.nan, result.shape, dtype=result.type.dtype, lowering=self.lowering)
    return result / count

  def max(self, axis: int | tuple[int, ...] | None = None, *, keepdims: bool = False) -> Expr:
    """Maximum over axes, with the same rules as ``sc.max``."""
    return max(self, axis, keepdims=keepdims)

  def min(self, axis: int | tuple[int, ...] | None = None, *, keepdims: bool = False) -> Expr:
    """Minimum over axes, with the same rules as ``sc.min``."""
    return min(self, axis, keepdims=keepdims)

  def any(self, axis: int | tuple[int, ...] | None = None, *, keepdims: bool = False) -> Expr:
    """Reduce a boolean tensor with OR, as ``sc.any`` does."""
    return any_(self, axis, keepdims=keepdims)

  def all(self, axis: int | tuple[int, ...] | None = None, *, keepdims: bool = False) -> Expr:
    """Reduce a boolean tensor with AND, as ``sc.all`` does."""
    return all_(self, axis, keepdims=keepdims)

  def dot(self, other: ExprLike) -> Expr:
    return dot(self, other)

  def sumsqr(self) -> Expr:
    return sumsqr(self)

  def norm_2(self) -> Expr:
    return norm_2(self)

  def sin(self) -> Expr:
    return unary(ExprOp.SIN, self)

  def cos(self) -> Expr:
    return unary(ExprOp.COS, self)

  def tan(self) -> Expr:
    return unary(ExprOp.TAN, self)

  def asin(self) -> Expr:
    return unary(ExprOp.ASIN, self)

  def acos(self) -> Expr:
    return unary(ExprOp.ACOS, self)

  def atan(self) -> Expr:
    return unary(ExprOp.ATAN, self)

  def atan2(self, other: ExprLike) -> Expr:
    return atan2(self, other)

  def sinh(self) -> Expr:
    return unary(ExprOp.SINH, self)

  def cosh(self) -> Expr:
    return unary(ExprOp.COSH, self)

  def tanh(self) -> Expr:
    return unary(ExprOp.TANH, self)

  def erf(self) -> Expr:
    return unary(ExprOp.ERF, self)

  def exp(self) -> Expr:
    return unary(ExprOp.EXP, self)

  def log(self) -> Expr:
    return unary(ExprOp.LOG, self)

  def sqrt(self) -> Expr:
    return unary(ExprOp.SQRT, self)

  def abs(self) -> Expr:
    """Elementwise absolute value, retaining the operand's dtype."""
    return unary(ExprOp.ABS, self)

  def floor(self) -> Expr:
    return unary(ExprOp.FLOOR, self)

  def ceil(self) -> Expr:
    return unary(ExprOp.CEIL, self)

  def isfinite(self) -> Expr:
    return isfinite(self)

  def cast(self, dtype: DType | str) -> Expr:
    return cast(self, dtype)

  def minimum(self, other: ExprLike) -> Expr:
    return minimum(self, other)

  def maximum(self, other: ExprLike) -> Expr:
    return maximum(self, other)

  def __neg__(self) -> Expr:
    return unary(ExprOp.NEG, self)

  def __add__(self, other: ExprLike) -> Expr:
    return binary(ExprOp.ADD, self, _coerce(other, self))

  def __radd__(self, other: ExprLike) -> Expr:
    return binary(ExprOp.ADD, _coerce(other, self), self)

  def __sub__(self, other: ExprLike) -> Expr:
    return binary(ExprOp.SUB, self, _coerce(other, self))

  def __rsub__(self, other: ExprLike) -> Expr:
    return binary(ExprOp.SUB, _coerce(other, self), self)

  def __mul__(self, other: ExprLike) -> Expr:
    return binary(ExprOp.MUL, self, _coerce(other, self))

  def __rmul__(self, other: ExprLike) -> Expr:
    return binary(ExprOp.MUL, _coerce(other, self), self)

  def __truediv__(self, other: ExprLike) -> Expr:
    return binary(ExprOp.DIV, self, _coerce(other, self))

  def __rtruediv__(self, other: ExprLike) -> Expr:
    return binary(ExprOp.DIV, _coerce(other, self), self)

  def __pow__(self, other: ExprLike) -> Expr:
    return binary(ExprOp.POW, self, _coerce(other, self))

  def __rpow__(self, other: ExprLike) -> Expr:
    return binary(ExprOp.POW, _coerce(other, self), self)

  def __floordiv__(self, other: ExprLike) -> Expr:
    return binary(ExprOp.FLOORDIV, self, _coerce(other, self))

  def __rfloordiv__(self, other: ExprLike) -> Expr:
    return binary(ExprOp.FLOORDIV, _coerce(other, self), self)

  def __mod__(self, other: ExprLike) -> Expr:
    return binary(ExprOp.MOD, self, _coerce(other, self))

  def __rmod__(self, other: ExprLike) -> Expr:
    return binary(ExprOp.MOD, _coerce(other, self), self)

  # ``==`` stays identity, which interning relies on; ``sc.equal`` compares values.
  def __lt__(self, other: ExprLike) -> Expr:
    return binary(ExprOp.LT, self, _coerce(other, self))

  def __le__(self, other: ExprLike) -> Expr:
    return binary(ExprOp.LE, self, _coerce(other, self))

  def __gt__(self, other: ExprLike) -> Expr:
    return binary(ExprOp.LT, _coerce(other, self), self)

  def __ge__(self, other: ExprLike) -> Expr:
    return binary(ExprOp.LE, _coerce(other, self), self)

  def __and__(self, other: ExprLike) -> Expr:
    return binary(ExprOp.AND, self, _condition(other))

  def __rand__(self, other: ExprLike) -> Expr:
    return binary(ExprOp.AND, _condition(other), self)

  def __or__(self, other: ExprLike) -> Expr:
    return binary(ExprOp.OR, self, _condition(other))

  def __ror__(self, other: ExprLike) -> Expr:
    return binary(ExprOp.OR, _condition(other), self)

  def __invert__(self) -> Expr:
    return unary(ExprOp.NOT, self)

  def __matmul__(self, other: ExprLike) -> Expr:
    return matmul(self, _coerce(other, self))

  def __rmatmul__(self, other: ExprLike) -> Expr:
    return matmul(_coerce(other, self), self)

  def __bool__(self) -> bool:
    raise TypeError("an Expr has no truth value: a Python branch on one would take the same path for every input; use sc.where to choose a value")

  def inputs(self) -> dict[str, Expr]:
    ret: dict[str, Expr] = {}
    for e in topo([self]):
      if e.op == ExprOp.INPUT and e.name is not None:
        ret[e.name] = e
    return ret


def _array_key(value: np.ndarray) -> tuple[Any, ...]:
  compact = _array_data(value)
  bits = compact.view(np.dtype(f"u{value.dtype.itemsize}"))
  if bits.size and np.all(bits == bits.flat[0]):
    return (value.shape, value.dtype.str, bits.flat[0].tobytes())
  for axis, extent in enumerate(compact.shape):
    if extent > 1:
      index = tuple(slice(0, 1) if i == axis else slice(None) for i in range(compact.ndim))
      if np.all(bits == bits[index]):
        compact, bits = compact[index], bits[index]
  data = compact.tobytes()
  return (value.shape, value.dtype.str, compact.shape, hashlib.blake2b(data, digest_size=32).digest(), data)


def _uniform(value: ArrayLike, shape: tuple[int, ...], *, dtype: DType = dtypes.float64, lowering: Lowering = "auto") -> Expr:
  return Expr.const(np.broadcast_to(np.asarray(value, dtype=dtype.numpy()), shape), dtype=dtype, lowering=lowering)


def _attrs_key(attrs: Mapping[str, Any]) -> tuple[tuple[str, Any], ...]:
  def key(v: Any) -> Any:
    # ``==`` merges what generated code tells apart: ``-0.0`` with ``0.0``, and ``1`` with ``True``
    # and ``1.0``. A float keys by its bits, which also lets a NaN match itself, and a flag by its kind.
    if isinstance(v, (bool, np.bool_)):
      return (bool, bool(v))
    if isinstance(v, (float, np.floating)):
      return (float, struct.pack("<d", v))
    if isinstance(v, Expr):
      return v.structural_key()
    if hasattr(v, "structural_key") and callable(getattr(v, "structural_key")):
      return v.structural_key()
    if hasattr(v, "name") and hasattr(v, "input_names") and hasattr(v, "output_names"):
      return ("Function", weakref.ref(v))
    if isinstance(v, np.ndarray):
      return ("ndarray", _array_key(v))
    if isinstance(v, Mapping):
      return tuple((k, key(x)) for k, x in sorted(v.items()))
    if isinstance(v, slice):
      return ("slice", v.start, v.stop, v.step)
    if isinstance(v, (tuple, list)):
      return tuple(key(x) for x in v)
    return v

  return tuple((k, key(v)) for k, v in sorted(attrs.items()))


def callees_of(node: Expr) -> tuple[ConcreteFunction[Any, Any] | _Extern[Any, Any], ...]:
  """The concrete functions invoked by ``node``, or an empty tuple for other operations."""
  if node.op == ExprOp.COND:
    return node.attrs["branches"]
  if node.op == ExprOp.LOOP and node.attrs["cond"] is not None:
    return node.attrs["callee"], node.attrs["cond"]
  return (node.attrs["callee"],) if node.op in CALLEE_OPS else ()


def is_map(node: Expr) -> bool:
  """Whether a result is a stacked output of an independent, forward, static loop."""
  return (
    node.op == ExprOp.LOOP
    and node.attrs["n_carry"] == 0
    and node.attrs["cond"] is None
    and not node.attrs["index"]
    and not node.attrs["reverse"]
    and len(node.args) == len(node.attrs["starts"])
    and node.attrs["output"] < len(node.attrs["callee"].results)
  )


def invocation_key(node: Expr) -> tuple[ExprOp, tuple[int, ...], tuple[int, ...], tuple[tuple[str, object], ...]]:
  """Group a call operation's results by operation, callee identity, argument identity and invocation attributes."""
  attrs = {k: v for k, v in node.attrs.items() if k not in ("callee", "branches", "output")}
  return node.op, tuple(id(callee) for callee in callees_of(node)), tuple(arg.id for arg in node.args), _attrs_key(attrs)


def as_expr(x: ExprLike | SparseArray) -> Expr:
  return x if isinstance(x, Expr) else Expr.const(x)


_WEAK_KINDS = {"b": 0, "i": 1, "u": 1, "f": 2}


def _weak_kind(x: ExprLike) -> int:
  # Read from the Python values: NumPy infers ``object`` for an int beyond int64 and ``float64`` for ``[]``.
  if isinstance(x, list | tuple):
    return builtins.max(map(_weak_kind, x), default=0)
  if isinstance(x, bool):
    return 0
  if isinstance(x, int):
    return 1
  if isinstance(x, float):
    return 2
  return _WEAK_KINDS.get(np.asarray(x).dtype.kind, len(_WEAK_KINDS))


def _coerce(x: ExprLike, like: Expr | None) -> Expr:
  """``x`` as an operand beside ``like``. A Python value is weak and takes ``like``'s dtype; an
  ``Expr``, ``IntEnum`` or NumPy value is strong and keeps its own, which ``elementwise_dtype`` then checks."""
  if isinstance(x, Expr | np.ndarray | np.generic | IntEnum) or like is None:
    return as_expr(x)
  dtype = like.type.dtype
  if _weak_kind(x) > _WEAK_KINDS[dtype.numpy().kind]:
    raise TypeError(f"cannot combine {type(x).__name__} {x!r} with an expression of dtype {dtype}")
  return Expr.const(x, dtype=dtype)


def _operands(*xs: ExprLike) -> tuple[Expr, ...]:
  """Coerce every operand beside the first ``Expr`` among them, or else the first strong value."""
  strong = [x for x in xs if isinstance(x, Expr | np.ndarray | np.generic | IntEnum)]
  like = next((x for x in strong if isinstance(x, Expr)), as_expr(strong[0]) if strong else None)
  return tuple(_coerce(x, like) for x in xs)


def common_lowering(*exprs: Expr) -> Lowering:
  explicit = {e.lowering for e in exprs if e.lowering != "auto"}
  if len(explicit) == 1:
    return next(iter(explicit))
  if len(explicit) > 1:
    return "auto"
  return "auto"


def diff_any(*exprs: Expr) -> bool:
  return any(e.type.diff for e in exprs)


def op_diff(op: ExprOp, *exprs: Expr) -> bool:
  return OP_INFO[op].differentiable and diff_any(*exprs)


def promote_dtype(*exprs: Expr) -> DType:
  if not exprs:
    return dtypes.float64
  first = exprs[0].type.dtype
  for e in exprs[1:]:
    if e.type.dtype != first:
      raise TypeError(f"mixed dtypes {first} and {e.type.dtype}; convert one with sc.cast")
  return first


_PREDICATES = {ExprOp.LT, ExprOp.LE, ExprOp.EQ, ExprOp.NE}
_LOGIC = {ExprOp.AND, ExprOp.OR, ExprOp.NOT}
# What C computes exactly on integers; the libm functions and / would round through a double.
_INTEGER_OPS = _PREDICATES | {
  ExprOp.NEG,
  ExprOp.ABS,
  ExprOp.ADD,
  ExprOp.SUB,
  ExprOp.MUL,
  ExprOp.MINIMUM,
  ExprOp.MAXIMUM,
  ExprOp.FLOORDIV,
  ExprOp.MOD,
  ExprOp.SELECT,
}


def elementwise_dtype(op: ExprOp, *operands: DType) -> DType:
  """The dtype of an elementwise ``op`` on operands of these dtypes, or a ``TypeError`` saying what
  to change. A ``CAST`` is not asked: its dtype is its target."""
  if op == ExprOp.SELECT:
    condition, *operands_ = operands
    if not condition.is_bool:
      raise TypeError(f"where takes a bool condition, got {condition}; compare first, as in x > 0")
    operands = tuple(operands_)
  got = ", ".join(map(str, operands))
  if op in _LOGIC and not all(d.is_bool for d in operands):
    raise TypeError(f"{op.value} takes bool operands, got {got}")
  if op == ExprOp.ISFINITE and not operands[0].is_floating:
    raise TypeError(f"isfinite takes a floating operand, got {got}")
  if op in {ExprOp.FLOORDIV, ExprOp.MOD} and not all(d.is_integer for d in operands):
    raise TypeError(f"{op.value} takes integer operands, got {got}")
  if op not in _INTEGER_OPS and any(d.is_integer for d in operands):
    raise TypeError(f"{'/' if op == ExprOp.DIV else op.value} takes floating operands, got {got}; convert with sc.cast")
  if op not in _PREDICATES | _LOGIC | {ExprOp.SELECT} and any(d.is_bool for d in operands):
    raise TypeError(f"{op.value} takes numbers, got {got}; convert with sc.cast")
  first = operands[0]
  for dtype in operands[1:]:
    if dtype != first:
      raise TypeError(f"mixed dtypes {first} and {dtype}; convert one with sc.cast")
  return dtypes.bool_ if op in _PREDICATES or op == ExprOp.ISFINITE else first


def unary(op: ExprOp, x: Expr) -> Expr:
  dtype = elementwise_dtype(op, x.type.dtype)
  return Expr(op, (x,), TensorType(x.shape, dtype=dtype, diff=op_diff(op, x), pattern=stored_pattern(op, (x.type,), x.shape)), lowering=x.lowering)


def binary(op: ExprOp, x: Expr, y: Expr) -> Expr:
  shape = broadcast_shape(x.shape, y.shape)
  return Expr(
    op,
    (x, y),
    TensorType(
      shape, dtype=elementwise_dtype(op, x.type.dtype, y.type.dtype), diff=op_diff(op, x, y), pattern=stored_pattern(op, (x.type, y.type), shape)
    ),
    lowering=common_lowering(x, y),
  )


def print_pieces(fmt: str) -> tuple[str, ...]:
  """The literal text around each ``{}`` placeholder of a print format: one more piece than placeholders."""
  if "\0" in fmt:
    raise ValueError(f"print format {fmt!r} contains a NUL character, which would end the C string")
  pieces = [""]
  for literal, field_name, spec, conversion in string.Formatter().parse(fmt):
    pieces[-1] += literal
    if field_name is None:
      continue
    if field_name or spec or conversion:
      raise ValueError(f"print format {fmt!r} may contain only empty '{{}}' placeholders")
    pieces.append("")
  return tuple(pieces)


# Map each print expression to the original print nodes it came from during this trace.
_PRINT_TRACE: ContextVar[dict[Expr, set[Expr]] | None] = ContextVar("print_trace", default=None)
_TRACE_DEPTH: ContextVar[int] = ContextVar("trace_depth", default=0)
_ACTIVE_CREATED: ContextVar[tuple[set[int], ...]] = ContextVar("active_created", default=())


@contextmanager
def trace_scope(*, isolate_top_level: bool = False) -> Generator[object | None]:
  """Enter a tracing scope, yielding a unique ``_trace`` token for nested inputs (or ``None`` at top level)."""
  depth = _TRACE_DEPTH.get()
  tag = object() if (depth > 0 or isolate_top_level) else None
  token = _TRACE_DEPTH.set(depth + 1)
  try:
    yield tag
  finally:
    _TRACE_DEPTH.reset(token)


@contextmanager
def tracking_created() -> Generator[set[int]]:
  """Record every non-leaf ``Expr`` evaluated (cache hit or miss) while tracing a closure.

  Recording hits as well as misses ensures an expression built inside a branch or loop is never
  mistaken for a pre-computed outer value even if an earlier function already interned it in
  ``_NODE_CACHE``.
  """
  created: set[int] = set()
  active = _ACTIVE_CREATED.get()
  token = _ACTIVE_CREATED.set((*active, created))
  try:
    yield created
  finally:
    _ACTIVE_CREATED.reset(token)


@contextmanager
def pause_tracking_created() -> Generator[None]:
  """Temporarily suspend ``tracking_created`` while building canonical ``ConcreteFunction`` graphs."""
  token = _ACTIVE_CREATED.set(())
  try:
    yield
  finally:
    _ACTIVE_CREATED.reset(token)


@contextmanager
def recording_prints() -> Generator[dict[Expr, set[Expr]]]:
  """Collect the prints this thread builds inside the block, for ``check_prints_reach``."""
  prints: dict[Expr, set[Expr]] = {}
  token = _PRINT_TRACE.set(prints)
  try:
    yield prints
  finally:
    _PRINT_TRACE.reset(token)


def check_prints_reach(prints: dict[Expr, set[Expr]], outputs: Iterable[Expr], owner: str) -> None:
  """Raise if an original print reaches no output, even through a rebuilt print."""
  if not prints:
    return
  reached: set[Expr] = set()
  for node in topo(outputs):
    reached.update(prints.get(node, ()))
  for node, origins in prints.items():
    if node in origins and node not in reached:
      raise ValueError(f"print {node.attrs['format']!r} in {owner} does not reach its outputs; use the value it returns")


def print_(fmt: str, *values: ExprLike) -> Expr:
  """Return the first of ``values``, printing them all each time generated code computes it.

  ``fmt`` has one ``{}`` for each value, and ``{{`` and ``}}`` for literal braces. Each print ends
  its line. A ``float64`` prints with 17 significant digits and a ``float32`` with 9, enough to
  read each back exactly, an integer in full and a ``bool`` as ``True`` or ``False``, and a tensor
  prints flat as ``[a, b, ...]``. The print is part of the returned expression, so a
  function's outputs have to use it. A print they do not use raises ``ValueError`` when Scaly runs
  the function body to build its expression graph.

  Args:
    fmt: the text to print, with a ``{}`` placeholder for each value.
    values: the expressions to print. The first is returned.
  """
  exprs = tuple(as_expr(value) for value in values)
  if not exprs:
    raise ValueError("print needs at least one value, the one it returns")
  placeholders = len(print_pieces(fmt)) - 1
  if placeholders != len(exprs):
    raise ValueError(f"print format {fmt!r} has {placeholders} placeholders for {len(exprs)} values")
  node = Expr(ExprOp.PRINT, exprs, exprs[0].type, attrs={"format": fmt}, lowering=exprs[0].lowering)
  if (trace := _PRINT_TRACE.get()) is not None:
    trace.setdefault(node, set()).add(node)
  return node


def stop_gradient(value: ExprLike) -> Expr:
  """Return ``value`` unchanged in evaluation and treat it as a constant in derivatives.

  Forward and reverse derivatives through this expression are zero, as is its Jacobian sparsity.
  Other uses of ``value`` still contribute their derivatives. Its generated evaluation C is unchanged.
  """
  expr = as_expr(value)
  return Expr(ExprOp.STOP_GRADIENT, (expr,), expr.type, lowering=expr.lowering)


def atan2(y: ExprLike, x: ExprLike) -> Expr:
  """Two-argument arctangent, elementwise: the angle of the point ``(x, y)``."""
  return binary(ExprOp.ATAN2, *_operands(y, x))


def equal(x: ExprLike, y: ExprLike) -> Expr:
  """Elementwise ``x == y`` as a bool expression. The ``==`` operator compares expressions by identity."""
  return binary(ExprOp.EQ, *_operands(x, y))


def not_equal(x: ExprLike, y: ExprLike) -> Expr:
  """Elementwise ``x != y`` as a bool expression, true wherever either side is NaN."""
  return binary(ExprOp.NE, *_operands(x, y))


def isfinite(x: ExprLike) -> Expr:
  """Elementwise test that a floating value is neither infinite nor NaN.

  The generated C refuses to compile under ``-ffast-math``, which assumes no value is either.
  """
  return unary(ExprOp.ISFINITE, as_expr(x))


def _condition(x: ExprLike) -> Expr:
  if not isinstance(x, Expr | np.ndarray | np.generic):
    raise TypeError(f"a condition is a bool expression, got {type(x).__name__}; == compares identity, use sc.equal")
  return as_expr(x)


if TYPE_CHECKING:
  type _SymTree = Expr[Any] | tuple[_SymTree, ...]

  class _SymNamedTuple(Protocol):
    def _asdict(self) -> dict[str, Any]: ...
    def __iter__(self) -> Iterator[_SymTree]: ...


def is_named_tuple_type(cls: Any) -> bool:
  """Whether ``cls`` is a ``NamedTuple`` class (a tuple subclass with string ``_fields`` and tuple helpers)."""
  return (
    isinstance(cls, type)
    and issubclass(cls, tuple)
    and isinstance(getattr(cls, "_fields", None), tuple)
    and all(isinstance(field, str) for field in cls._fields)
    and callable(getattr(cls, "_asdict", None))
    and callable(getattr(cls, "_make", None))
  )


def is_named_tuple(value: Any) -> bool:
  """Whether ``value`` is an instance of a ``NamedTuple`` class."""
  return isinstance(value, tuple) and is_named_tuple_type(type(value))


def reads_differently(cls: Any) -> str | None:
  """Name a method by which ``cls`` stops being read, compared or hashed as the tuple of its fields."""
  return next((name for name in ("__iter__", "__getitem__", "__len__", "__eq__", "__hash__") if getattr(cls, name) is not getattr(tuple, name)), None)


def _tree_map(fn: Callable[..., Any], trees: tuple[Any, ...]) -> Any:
  first = trees[0]
  if is_named_tuple(first):
    cls = type(first)
    if any(type(t) is not cls for t in trees[1:]):
      got = ", ".join(type(t).__name__ for t in trees)
      raise TypeError(f"tree_map expects matching named tuple classes, got ({got})")
    if overridden := reads_differently(cls):
      raise TypeError(f"{cls.__name__} overrides {overridden}; a named tuple given to tree_map keeps the tuple's own")
    return cls(*(_tree_map(fn, items) for items in zip(*(tuple.__iter__(t) for t in trees), strict=True)))
  if isinstance(first, tuple):
    if any(not isinstance(t, tuple) or is_named_tuple(t) or len(t) != len(first) for t in trees[1:]):
      raise TypeError("tree_map expects matching tuples of equal length")
    return tuple(_tree_map(fn, items) for items in zip(*trees, strict=True))
  if any(isinstance(t, tuple) for t in trees[1:]):
    raise TypeError("tree_map expects matching tree structures")
  return fn(*trees)


@overload
def tree_map[T: _SymNamedTuple](fn: Callable[[Expr], Expr], tree: T, /) -> T: ...
@overload
def tree_map[T: _SymNamedTuple](fn: Callable[[Expr, Expr], Expr], tree: T, other: T, /) -> T: ...
@overload
def tree_map[T: _SymNamedTuple](fn: Callable[..., Expr], tree: T, /, *rest: T) -> T: ...
@overload
def tree_map(fn: Callable[..., Any], tree: Any, /, *rest: Any) -> Any: ...
def tree_map(fn: Callable[..., Any], tree: Any, /, *rest: Any) -> Any:
  """Apply ``fn`` to every leaf of ``tree`` (and matching leaves of ``rest``), preserving ``NamedTuple`` and tuple structure."""
  return _tree_map(fn, (tree, *rest))


def _finite_leaves(item: Any, out: list[Expr]) -> None:
  if isinstance(item, tuple):
    for part in tuple.__iter__(item):
      _finite_leaves(part, out)
  elif isinstance(item, Expr):
    leaf = values(item) if item.type.pattern is not None else item
    if leaf.size > 0:
      out.append(leaf)
  else:
    leaf = as_expr(item)
    if leaf.size > 0:
      out.append(leaf)


def all_finite(*trees: Any) -> Expr:
  """Return a scalar bool ``Expr`` that is true iff every stored entry of every given expression, tuple, or ``NamedTuple`` is finite."""
  leaves: list[Expr] = []
  for tree in trees:
    _finite_leaves(tree, leaves)
  if not leaves:
    return Expr.const(True)
  acc = all_(isfinite(leaves[0]))
  for leaf in leaves[1:]:
    acc = acc & all_(isfinite(leaf))
  return acc


def _where_tree(condition: Expr, x: Any, y: Any) -> Any:
  if is_named_tuple(x) or is_named_tuple(y):
    if type(x) is not type(y):
      raise TypeError(f"where chooses between two named tuples of one class, got {type(x).__name__} and {type(y).__name__}")
    if overridden := reads_differently(type(x)):
      raise TypeError(f"{type(x).__name__} overrides {overridden}; a named tuple given to where keeps the tuple's own")
    return type(x)(*(_where_tree(condition, a, b) for a, b in zip(tuple.__iter__(x), tuple.__iter__(y), strict=True)))
  if isinstance(x, tuple) or isinstance(y, tuple):
    if not (isinstance(x, tuple) and isinstance(y, tuple)) or len(x) != len(y):
      raise TypeError("where chooses between matching tuples of equal length inside a named tuple")
    return tuple(_where_tree(condition, a, b) for a, b in zip(x, y, strict=True))
  if not isinstance(x, Expr) or not isinstance(y, Expr):
    raise TypeError("where on named tuples expects Expr fields; wrap numerical constants in scaly.const")
  return where(condition, x, y)


@overload
def where[T: _SymNamedTuple](condition: ExprLike, x: T, y: T) -> T: ...
@overload
def where(condition: ExprLike, x: ExprLike, y: ExprLike) -> Expr: ...
def where(condition: ExprLike, x: Any, y: Any) -> Any:
  """Choose elementwise: ``x`` where the bool ``condition`` holds, ``y`` elsewhere.

  The three broadcast together and ``x`` and ``y`` share a dtype. Two ``NamedTuple`` instances of
  the same class are selected field by field, recursing into nested records and tuples. The
  generated C computes both
  branches, so a branch may be NaN or infinite where it is not chosen, and the derivative ignores
  the branch not chosen too: ``where(x > 0, sqrt(x), 0)`` has derivative zero at ``x = 0``,
  including when a ``Function`` or ``vmap`` computes the square root. The condition has no derivative.
  Custom derivative rules receive numerical seeds without condition flags and must return finite
  results on inactive entries. In reverse mode, a select inside a mapped ``Function`` also guards
  derivatives of the map's arguments. A selected zero tangent guards later partials, including across
  ordinary and mapped calls:
  ``sqrt(where(x > 0, x, 0))`` has derivative zero at ``x = -1`` in both modes.
  Dense matrix products drop the condition in reverse mode: for a 2-by-2 matrix of ones ``M``,
  ``where(x > 0, sqrt(x) @ M, 0).sum()`` at ``x = [0, 0]`` gives a zero forward product
  with seed ``[1, 1]``, but gradient ``[NaN, NaN]``.
  """
  if is_named_tuple(x) or is_named_tuple(y):
    return _where_tree(_condition(condition), x, y)
  condition = _condition(condition)
  x, y = _operands(x, y)
  dtype = elementwise_dtype(ExprOp.SELECT, condition.type.dtype, x.type.dtype, y.type.dtype)
  if condition.type.pattern is not None and x.type.pattern is None and y.type.pattern is None:
    condition = to_dense(condition)
  shape = broadcast_shape(condition.shape, broadcast_shape(x.shape, y.shape))
  type_ = TensorType(
    shape, dtype=dtype, diff=op_diff(ExprOp.SELECT, x, y), pattern=stored_pattern(ExprOp.SELECT, (condition.type, x.type, y.type), shape)
  )
  if type_.pattern is not None:
    chosen = _constant_condition(condition, stored_indices(type_), shape)
    if chosen is not None:
      condition = pack(Expr.const(chosen.reshape(type_.storage_shape), dtype=dtypes.bool_, lowering=condition.lowering), type_.pattern, shape=shape)
  return Expr(
    ExprOp.SELECT,
    (condition, x, y),
    type_,
    lowering=common_lowering(condition, x, y),
  )


def cast(x: ExprLike, dtype: DType | str) -> Expr:
  """Convert ``x`` elementwise to ``dtype``.

  A float becomes an integer by dropping its fraction. Out-of-range and non-finite float-to-integer
  conversions follow the target's C conversion and are undefined in standard C. Constant folding
  leaves these conversions as casts. A cast to ``bool`` is ``x != 0``, so NaN is true. A cast keeps
  its derivative only from one float dtype to another.

  ``uint8`` is not supported for expressions and raises ``ValueError``.
  """
  x, dtype = _condition(x) if isinstance(x, bool) else as_expr(x), as_dtype(dtype)
  if dtype == x.type.dtype:
    return x
  if dtype.is_bool:
    return not_equal(x, 0) if x.type.pattern is None else pack(not_equal(values(x), 0), x.type.pattern, shape=x.shape)
  diff = x.type.diff and x.type.dtype.is_floating and dtype.is_floating
  return Expr(ExprOp.CAST, (x,), TensorType(x.shape, dtype=dtype, diff=diff, pattern=x.type.pattern), lowering=x.lowering)


def minimum(x: ExprLike, y: ExprLike) -> Expr:
  """Elementwise minimum, propagating NaN. Of two zeros either may come back. Derivatives split equally at ties."""
  return binary(ExprOp.MINIMUM, *_operands(x, y))


def maximum(x: ExprLike, y: ExprLike) -> Expr:
  """Elementwise maximum, propagating NaN. Of two zeros either may come back. Derivatives split equally at ties."""
  return binary(ExprOp.MAXIMUM, *_operands(x, y))


def _array_getitem(expr: Expr, items: tuple[Any, ...]) -> Expr:
  """Select along one axis with a 1D integer or boolean NumPy array, combined with ordinary slices."""
  ellipses = [i for i, item in enumerate(items) if item is Ellipsis]
  if len(ellipses) > 1:
    raise IndexError("indexing accepts only one ellipsis")
  consumed = sum(item is not None and item is not Ellipsis for item in items)
  if ellipses:
    pos = ellipses[0]
    fill = len(expr.shape) - consumed
    if fill < 0:
      raise IndexError(f"too many indices for shape {expr.shape}")
    items = items[:pos] + (slice(None),) * fill + items[pos + 1 :]
    consumed += fill
  if consumed > len(expr.shape):
    raise IndexError(f"too many indices for shape {expr.shape}")
  items = items + (slice(None),) * (len(expr.shape) - consumed)

  array_positions = [i for i, item in enumerate(items) if isinstance(item, np.ndarray) and item.ndim > 0]
  if len(array_positions) != 1:
    raise TypeError("array indexing supports one 1D integer or boolean array index at a time")
  arr_pos = array_positions[0]
  arr = items[arr_pos]
  assert isinstance(arr, np.ndarray)
  if arr.ndim != 1:
    raise TypeError(f"array index must be 1D, got shape {arr.shape}")

  src_axis = sum(item is not None for item in items[:arr_pos])
  axis_size = expr.shape[src_axis]
  if arr.dtype == np.bool_:
    if arr.shape != (axis_size,):
      raise IndexError(f"boolean index has length {arr.shape[0]}, expected {axis_size}")
    idx = np.flatnonzero(arr).astype(np.int64)
  elif np.issubdtype(arr.dtype, np.integer):
    idx = np.asarray(arr, dtype=np.int64)
    idx = np.where(idx < 0, idx + axis_size, idx)
    if idx.size and (idx.min() < 0 or idx.max() >= axis_size):
      raise IndexError(f"index out of bounds for axis {src_axis} with size {axis_size}")
  else:
    raise TypeError(f"unsupported index component {arr!r}")

  regular = items[:arr_pos] + (slice(None),) + items[arr_pos + 1 :]
  sliced = expr[regular]
  gather_axis = sum(not isinstance(item, int | np.integer) or isinstance(item, bool | np.bool_) for item in regular[:arr_pos])
  out = gather(sliced, Expr.const(idx, dtype=dtypes.int64), axis=gather_axis)
  # Match NumPy's advanced-indexing rule: if any integer index is separated from the array index by a
  # slice or ``None``, move the gathered axis to position 0.
  adv_positions = [
    i for i, item in enumerate(items) if i == arr_pos or (isinstance(item, int | np.integer) and not isinstance(item, bool | np.bool_))
  ]
  if gather_axis != 0 and adv_positions[-1] - adv_positions[0] + 1 != len(adv_positions):
    perm = (gather_axis, *(a for a in range(len(out.shape)) if a != gather_axis))
    out = out.transpose(perm)
  return out


def _normalize_index(index: Index, shape: tuple[int, ...]) -> tuple[int | slice | None, ...]:
  if not isinstance(index, tuple):
    index = (index,)
  ellipses = [i for i, item in enumerate(index) if item is Ellipsis]
  if len(ellipses) > 1:
    raise IndexError("indexing accepts only one ellipsis")
  consumed = sum(item is not None and item is not Ellipsis for item in index)
  if ellipses:
    ellipsis_pos = ellipses[0]
    fill = len(shape) - consumed
    if fill < 0:
      raise IndexError(f"too many indices for shape {shape}")
    index = index[:ellipsis_pos] + (slice(None),) * fill + index[ellipsis_pos + 1 :]
    consumed += fill
  if consumed > len(shape):
    raise IndexError(f"too many indices for shape {shape}")
  index = index + (slice(None),) * (len(shape) - consumed)

  def integer(item: object) -> int:
    if isinstance(item, bool | np.bool_) or not isinstance(item, int | np.integer):
      raise TypeError(f"unsupported index component {item!r}")
    return int(item)

  return tuple(
    None
    if item is None
    else slice(*(None if v is None else integer(v) for v in (item.start, item.stop, item.step)))
    if isinstance(item, slice)
    else integer(item)
    for item in index
  )


def squeeze(a: ExprLike, axis: int | tuple[int, ...] | None = None) -> Expr:
  """Remove axes of extent one, retaining the dtype and row-major value order.

  ``axis`` selects an integer axis or a tuple of axes, with negative axes counting
  from the end. Selected axes must have extent one. ``None`` selects all singleton axes.
  """
  x = as_expr(a)
  try:
    shape = np.squeeze(np.broadcast_to(np.empty(()), x.shape), axis=axis).shape
  except (ValueError, IndexError) as exc:
    raise ValueError(f"squeeze: {exc}") from exc
  return x.reshape(shape)


def expand_dims(a: ExprLike, axis: int | tuple[int, ...]) -> Expr:
  """Insert singleton axes at ``axis``, an integer or tuple of output-axis positions.

  Negative axes count from the end of the resulting shape. Values and dtype are unchanged.
  """
  x = as_expr(a)
  try:
    shape = np.expand_dims(np.broadcast_to(np.empty(()), x.shape), axis=axis).shape
  except (ValueError, IndexError) as exc:
    raise ValueError(f"expand_dims: {exc}") from exc
  return x.reshape(shape)


def broadcast_to(array: ExprLike, shape: int | tuple[int, ...], subok: bool = False) -> Expr:
  """Broadcast to a fixed shape using NumPy's trailing-axis rules, retaining the dtype.

  Each source extent must equal its target or be one. ``subok`` has no effect on expressions.
  """
  x = as_expr(array)
  try:
    shape = np.broadcast_to(np.broadcast_to(np.empty(()), x.shape), shape).shape
  except (ValueError, IndexError) as exc:
    raise ValueError(f"broadcast_to: {exc}") from exc
  if shape == x.shape:
    return x
  return where(_uniform(True, shape, dtype=dtypes.bool_, lowering=x.lowering), x, zeros_like(x))


def _shape_axes(axis: int | tuple[int, ...], ndim: int, helper: str) -> tuple[int, ...]:
  axes = (axis,) if isinstance(axis, int | np.integer) else tuple(axis)
  if any(not isinstance(i, int | np.integer) for i in axes):
    raise TypeError(f"{helper} axes must be integers")
  if any(i < -ndim or i >= ndim for i in axes):
    raise IndexError(f"{helper} axis {axis} out of bounds for rank {ndim}")
  axes = tuple(int(i) % ndim for i in axes)
  if len(set(axes)) != len(axes):
    raise ValueError(f"{helper} axes must not repeat")
  return axes


def flip(m: ExprLike, axis: int | tuple[int, ...] | None = None) -> Expr:
  """Reverse entries along the selected axes, or every axis when ``axis`` is ``None``.

  Negative axes count from the end. The result keeps the input's shape and dtype.
  """
  x = as_expr(m)
  axes = tuple(range(len(x.shape))) if axis is None else _shape_axes(axis, len(x.shape), "flip")
  return x[tuple(slice(None, None, -1) if i in axes else slice(None) for i in range(len(x.shape)))]


def pad(array: ExprLike, pad_width: int | tuple[int, int] | Sequence[tuple[int, int]], mode: str = "constant", *, constant_values: float = 0) -> Expr:
  """Pad each axis with a scalar constant, converted to the input's dtype.

  ``pad_width`` is a nonnegative integer, a shared ``(before, after)`` pair, or
  one such pair per axis. Only ``mode='constant'`` and a numerical scalar ``constant_values``
  are supported. The default padding value is zero.
  """
  x = as_expr(array)
  if mode != "constant":
    raise ValueError("pad supports only mode='constant'")
  if isinstance(constant_values, Expr) or np.ndim(constant_values) != 0:
    raise ValueError("pad constant_values must be a numerical scalar")
  try:
    widths = np.asarray(pad_width)
  except ValueError as exc:
    raise ValueError(f"pad: {exc}") from exc
  if widths.dtype.kind not in "iu":
    raise TypeError("pad_width must contain integers")
  if np.any(widths < 0):
    raise ValueError("pad widths must be nonnegative")
  try:
    widths = np.broadcast_to(widths, (len(x.shape), 2))
  except ValueError as exc:
    raise ValueError(f"pad: {exc}") from exc
  for axis, pair in enumerate(widths):
    pieces = []
    before, after = map(int, pair)
    if before:
      pieces.append(_uniform(constant_values, x.shape[:axis] + (before,) + x.shape[axis + 1 :], dtype=x.type.dtype, lowering=x.lowering))
    pieces.append(x)
    if after:
      pieces.append(_uniform(constant_values, x.shape[:axis] + (after,) + x.shape[axis + 1 :], dtype=x.type.dtype, lowering=x.lowering))
    if len(pieces) > 1:
      x = concat(pieces, axis=axis)
  return x


def swapaxes(a: ExprLike, axis1: int, axis2: int) -> Expr:
  """Exchange two axes of ``a``, retaining its dtype. Negative axes count from the end."""
  x = as_expr(a)
  (axis1,) = _shape_axes((axis1,), len(x.shape), "swapaxes")
  (axis2,) = _shape_axes((axis2,), len(x.shape), "swapaxes")
  axes = list(range(len(x.shape)))
  axes[axis1], axes[axis2] = axes[axis2], axes[axis1]
  return x.transpose(tuple(axes))


def moveaxis(a: ExprLike, source: int | tuple[int, ...], destination: int | tuple[int, ...]) -> Expr:
  """Move source axes to destination positions, keeping other axes in their relative order.

  ``source`` and ``destination`` are integers or equally long tuples of distinct axes.
  Negative axes count from the end. The result retains the input's dtype.
  """
  x = as_expr(a)
  source = _shape_axes(source, len(x.shape), "moveaxis")
  destination = _shape_axes(destination, len(x.shape), "moveaxis")
  if len(source) != len(destination):
    raise ValueError("moveaxis source and destination must have the same number of axes")
  axes = [i for i in range(len(x.shape)) if i not in source]
  for dest, src in sorted(zip(destination, source, strict=True)):
    axes.insert(dest, src)
  return x.transpose(tuple(axes))


def matmul(x: Expr, y: Expr, *, sampled: CanonicalPattern | None = None, conditions: tuple[Expr | None, Expr | None] = (None, None)) -> Expr:
  """Matrix product with NumPy's ``matmul`` rules.

  The last two axes of each operand multiply as matrices and leading axes broadcast.
  A vector on the left acts as one row and a vector on the right as one column,
  and that axis is removed from the result.

  ``sampled`` and ``conditions`` serve derivative rules. With two sparse matrices, ``sampled``
  computes only the entries of the given pattern. ``conditions`` then gives either operand a
  Boolean mask with its shape and pattern, and a term ``x[i, k] * y[k, j]`` is computed only where
  both masks hold, so a skipped term adds nothing even when its other factor is infinite.
  """
  if not x.type.dtype.is_floating or not y.type.dtype.is_floating:
    raise TypeError(f"@ takes floating operands, got {x.type.dtype} and {y.type.dtype}; convert with sc.cast")
  if not x.shape or not y.shape or x.shape[-1] != y.shape[-2 if len(y.shape) > 1 else -1]:
    raise ValueError(f"cannot matmul shapes {x.shape} and {y.shape}")
  shape = broadcast_shape(x.shape[:-2], y.shape[:-2])
  shape += (() if len(x.shape) == 1 else (x.shape[-2],)) + (() if len(y.shape) == 1 else (y.shape[-1],))
  attrs = {} if sampled is None else {"sampled": sampled}
  args: tuple[Expr, ...] = (x, y)
  if any(c is not None for c in conditions):
    if sampled is None:
      raise ValueError("MATMUL conditions require a sampled pattern")
    args += tuple(_always(arg) if c is None else c for arg, c in zip(args, conditions, strict=True))
    if any(c.type.dtype != dtypes.bool_ or c.shape != arg.shape or c.type.pattern is not arg.type.pattern for arg, c in zip(args, args[2:])):
      raise ValueError("each MATMUL condition must be Boolean with its operand's shape and pattern")
  return Expr(
    ExprOp.MATMUL,
    args,
    TensorType(shape, dtype=promote_dtype(x, y), diff=diff_any(x, y), pattern=stored_pattern(ExprOp.MATMUL, (x.type, y.type), shape, attrs)),
    attrs=attrs,
    lowering=common_lowering(x, y),
  )


def _always(x: Expr) -> Expr:
  value = Expr.const(np.ones(x.type.storage_shape, dtype=bool), dtype=dtypes.bool_)
  return pack(value, x.type.pattern, shape=x.shape) if x.type.pattern is not None else value


def sampled_conditions(node: Expr) -> tuple[Expr | None, Expr | None]:
  """The condition on each operand of a sampled ``MATMUL``, ``None`` where it always holds."""
  if len(node.args) == 2:
    return None, None
  x, y = (None if c.op == ExprOp.PACK and c.args[0].op == ExprOp.CONST and np.all(c.args[0].value) else c for c in node.args[2:])
  return x, y


def _reduce(x: Expr, kind: str, axis: int | tuple[int, ...] | None = None) -> Expr:
  if axis is not None and not isinstance(axis, int | np.integer | tuple):
    raise TypeError("reduction axis must be an integer or a tuple of integers")
  axes = tuple(range(len(x.shape))) if axis is None else (axis,) if isinstance(axis, int | np.integer) else axis
  if any(isinstance(i, bool | np.bool_) or not isinstance(i, int | np.integer) for i in axes):
    raise TypeError("reduction axes must be integers")
  if any(i < -len(x.shape) or i >= len(x.shape) for i in axes):
    raise ValueError(f"reduction axis out of range for shape {x.shape}")
  axes = tuple(sorted(int(i) % len(x.shape) for i in axes))
  if len(set(axes)) != len(axes):
    raise ValueError("duplicate reduction axis")
  shape = tuple(n for i, n in enumerate(x.shape) if i not in axes)
  attrs = {"kind": kind, "axes": axes}
  type_ = TensorType(
    shape, dtype=x.type.dtype, diff=x.type.diff and not x.type.dtype.is_bool, pattern=stored_pattern(ExprOp.REDUCE, (x.type,), shape, attrs)
  )
  return Expr(
    ExprOp.REDUCE,
    (x,),
    type_,
    attrs=attrs,
    lowering=x.lowering,
  )


def max(x: ExprLike, axis: int | tuple[int, ...] | None = None, *, keepdims: bool = False) -> Expr:
  """Maximum over axes, propagating NaN and splitting derivatives equally at ties. Of two zeros either may come back.

  Axes and ``keepdims`` follow ``Expr.sum``. Structural zeros participate in sparse
  reductions. An empty reduction domain raises ``ValueError`` during construction.
  """
  return _extreme(x, "max", axis, keepdims)


def min(x: ExprLike, axis: int | tuple[int, ...] | None = None, *, keepdims: bool = False) -> Expr:
  """Minimum over axes, with the same shape, NaN and derivative rules as ``sc.max``."""
  return _extreme(x, "min", axis, keepdims)


def any_(x: ExprLike | SparseArray, axis: int | tuple[int, ...] | None = None, *, keepdims: bool = False) -> Expr:
  """Whether any entry is true over the chosen axes, or over all axes by default.

  The input and result are boolean. Axes and ``keepdims`` follow ``Expr.sum``.
  Structural zeros count as false. An empty reduction domain returns false.
  """
  return _logical_reduce(x, "any", axis, keepdims)


def all_(x: ExprLike | SparseArray, axis: int | tuple[int, ...] | None = None, *, keepdims: bool = False) -> Expr:
  """Whether every entry is true over the chosen axes, or over all axes by default.

  The input and result are boolean. Axes and ``keepdims`` follow ``Expr.sum``.
  Structural zeros count as false. An empty reduction domain returns true.
  """
  return _logical_reduce(x, "all", axis, keepdims)


def _logical_reduce(value: ExprLike | SparseArray, kind: str, axis: int | tuple[int, ...] | None, keepdims: bool) -> Expr:
  if isinstance(value, Expr):
    dtype, is_bool = value.type.dtype, value.type.dtype.is_bool
  elif isinstance(value, np.ndarray | np.generic) or _is_scipy_sparse(value):
    dtype = getattr(value, "dtype", None)
    is_bool = dtype == np.dtype(bool)
  else:
    dtype, is_bool = type(value).__name__, isinstance(value, bool)
  if not is_bool:
    raise TypeError(f"{kind} takes boolean values, got {dtype}; convert with sc.cast")
  x = as_expr(value)
  result = _reduce(x, kind, axis)
  return result.reshape(tuple(1 if i in result.attrs["axes"] else n for i, n in enumerate(x.shape))) if keepdims else result


def _extreme(x: ExprLike, kind: str, axis: int | tuple[int, ...] | None, keepdims: bool) -> Expr:
  x = as_expr(x)
  if not x.type.dtype.is_floating:
    raise TypeError(f"extremum reductions take floating values, got {x.type.dtype}; convert with sc.cast")
  result = _reduce(x, kind, axis)
  axes = result.attrs["axes"]
  if any(x.shape[i] == 0 for i in axes):
    raise ValueError("extremum reduction over an empty domain")
  return result.reshape(tuple(1 if i in axes else n for i, n in enumerate(x.shape))) if keepdims else result


def argmax(x: ExprLike, axis: int | None = None, *, keepdims: bool = False) -> Expr:
  """Index of the first maximum or NaN, as nondifferentiable int64 values.

  Floating operands, a single integer axis or ``None``, and ``keepdims`` follow
  NumPy. With ``axis=None`` indices address the flattened logical array. Structural
  zeros participate. An empty reduction domain raises ``ValueError``.
  """
  return _arg_extreme(x, "max", axis, keepdims)


def argmin(x: ExprLike, axis: int | None = None, *, keepdims: bool = False) -> Expr:
  """Index of the first minimum or NaN, with the same rules as ``argmax``."""
  return _arg_extreme(x, "min", axis, keepdims)


def _arg_extreme(x: ExprLike, kind: str, axis: int | None, keepdims: bool) -> Expr:
  x = to_dense(as_expr(x))
  original = x.shape
  flattened = axis is None
  if axis is None:
    x, axis = x.reshape((x.size,)), 0
  else:
    if not isinstance(axis, int | np.integer) or isinstance(axis, bool | np.bool_):
      raise TypeError("arg reduction axis must be an integer or None")
    if not x.shape and axis in (-1, 0):
      x, axis = x.reshape((1,)), 0
  extreme = _extreme(x, kind, axis, True)
  axis = int(axis) % len(x.shape)
  n = x.shape[axis]
  shape = tuple(n if i == axis else 1 for i in range(len(x.shape)))
  indices = Expr.const(np.arange(n, dtype=np.int64).reshape(shape), dtype=dtypes.int64)
  matches = equal(x, extreme) | (not_equal(x, x) & not_equal(extreme, extreme))
  result = _reduce(where(matches, indices, Expr.const(n, dtype=dtypes.int64)), "min", axis)
  if keepdims:
    shape = tuple(1 for _ in original) if flattened or original == () else tuple(1 if i == axis else n for i, n in enumerate(original))
    result = result.reshape(shape)
  return result


def norm_inf(x: ExprLike) -> Expr:
  """Maximum absolute value over every entry, propagating NaN. Returns zero for empty inputs."""
  x = as_expr(x)
  if x.size == 0:
    return Expr.const(0.0, dtype=x.type.dtype, lowering=x.lowering)
  return max(x.abs())


def zeros(shape: int | tuple[int, ...], *, dtype: DType | str = dtypes.float64, lowering: Lowering = "auto") -> Expr:
  """Return a constant tensor of zeros with the given shape and dtype."""
  dtype_eff = as_dtype(dtype)
  return Expr.const(np.zeros(as_shape(shape), dtype=dtype_eff.numpy()), dtype=dtype_eff, lowering=lowering)


def eye(n: int, m: int | None = None, k: int = 0, *, dtype: DType | str = dtypes.float64, lowering: Lowering = "auto") -> Expr:
  """Return a 2D constant identity matrix with ones on diagonal ``k`` and zeros elsewhere."""
  dtype_eff = as_dtype(dtype)
  return Expr.const(np.eye(n, m, k, dtype=dtype_eff.numpy()), dtype=dtype_eff, lowering=lowering)


def clip(x: ExprLike, lo: ExprLike | None = None, hi: ExprLike | None = None) -> Expr:
  """Clamp ``x`` elementwise to ``[lo, hi]``. Either bound may be ``None``."""
  out = as_expr(x)
  if lo is not None:
    out = maximum(out, lo)
  if hi is not None:
    out = minimum(out, hi)
  return out


def norm_1(x: ExprLike) -> Expr:
  """Sum of absolute values over every entry, with slope zero at zero and value zero for empty inputs."""
  return as_expr(x).abs().sum()


def diag(x: ExprLike, k: int = 0) -> Expr:
  """Build a diagonal matrix from a vector, or extract a matrix's diagonal.

  ``k`` selects the diagonal above the main one when positive, below when negative.
  Only rank-one and rank-two inputs are accepted, following ``numpy.diag``.
  """
  x = as_expr(x)
  if not isinstance(k, int | np.integer):
    raise TypeError("diagonal offset must be an integer")
  k = int(k)
  if len(x.shape) == 1:
    n = x.size + abs(k)
    rows = np.arange(x.size, dtype=np.int64) + builtins.max(-k, 0)
    cols = np.arange(x.size, dtype=np.int64) + builtins.max(k, 0)
    return _scatter_zero(x, rows * n + cols, (n, n))
  if len(x.shape) == 2:
    rows, cols = x.shape
    count = builtins.max(0, builtins.min(rows + builtins.min(k, 0), cols - builtins.max(k, 0)))
    i = np.arange(count, dtype=np.int64)
    return gather(x, (i + builtins.max(-k, 0)) * cols + i + builtins.max(k, 0))
  raise ValueError("diag requires a vector or a matrix")


def _triangle(x: ExprLike, k: int, *, upper: bool) -> Expr:
  x = as_expr(x)
  if not isinstance(k, int | np.integer) or isinstance(k, bool):
    raise TypeError("diagonal offset must be an integer")
  k = int(k)
  if len(x.shape) < 2:
    raise ValueError(f"{'triu' if upper else 'tril'} requires an array of rank at least 2, got shape {x.shape}")
  m, n = x.shape[-2], x.shape[-1]
  if x.type.pattern is not None:
    pat = x.type.pattern
    rows = np.asarray(pat.rows, dtype=np.int64)
    cols = np.asarray(pat.cols, dtype=np.int64)
    keep = np.flatnonzero((cols - rows >= k) if upper else (cols - rows <= k)).astype(np.int64)
    new_pat = CanonicalPattern(pat.shape, tuple(int(rows[i]) for i in keep), tuple(int(cols[i]) for i in keep))
    if keep.size == pat.nnz:
      return x
    vals = gather(values(x), Expr.const(keep, dtype=dtypes.int64), axis=-1)
    return pack(vals, new_pat, shape=x.shape)
  if m == 0 or n == 0:
    return x
  r = Expr.const(np.arange(m, dtype=np.int64).reshape((m, 1)), dtype=dtypes.int64)
  c = Expr.const(np.arange(n, dtype=np.int64).reshape((1, n)), dtype=dtypes.int64)
  mask = (c - r >= k) if upper else (c - r <= k)
  return where(mask, x, Expr.const(0, dtype=x.type.dtype, lowering=x.lowering))


def triu(x: ExprLike, k: int = 0) -> Expr:
  """Upper triangle of a matrix (or batch of matrices), zeroing entries below diagonal ``k``. Preserves sparsity."""
  return _triangle(x, k, upper=True)


def tril(x: ExprLike, k: int = 0) -> Expr:
  """Lower triangle of a matrix (or batch of matrices), zeroing entries above diagonal ``k``. Preserves sparsity."""
  return _triangle(x, k, upper=False)


def dot(x: ExprLike, y: ExprLike) -> Expr:
  """Scalar product of two expressions with the same number of entries, whatever their shapes."""
  x, y = _operands(x, y)
  if x.size != y.size:
    raise ValueError(f"dot size mismatch: {x.shape} has {x.size} entries, {y.shape} has {y.size}")
  if x.type.pattern is not None or y.type.pattern is not None:
    if x.shape != y.shape:
      raise ValueError("sparse dot operands must have the same logical shape")
    return (x * y).sum()
  return (x.ravel() * y.ravel()).sum()


def sumsqr(x: ExprLike) -> Expr:
  """Sum of squares of every entry: ``dot(x, x)``, a scalar."""
  x = as_expr(x)
  return dot(x, x)


def norm_2(x: ExprLike) -> Expr:
  """Euclidean norm of every entry, as a scalar."""
  return sumsqr(x).sqrt()


def linear_combination(terms: dict[str, Expr], multipliers: dict[str, Expr], names: list[str]) -> Expr:
  out: Expr | None = None
  for name in names:
    term = dot(multipliers[name], terms[name])
    out = term if out is None else out + term
  return as_expr(0.0) if out is None else out


def _index_array(indices: ArrayLike, upper_bound: int) -> np.ndarray:
  idx = np.asarray(indices, dtype=np.int64)
  if idx.size and (idx.min() < 0 or idx.max() >= upper_bound):
    raise IndexError(f"indices must be in [0, {upper_bound})")
  return idx


def _index_values(node: Expr) -> np.ndarray:
  indices = node.args[1].value
  assert indices is not None
  return index_entries(node.args[0].shape, indices, node.attrs.get("axis"))


def _index_axis(shape: tuple[int, ...], axis: int | None) -> int | None:
  if axis is None:
    return None
  if not -len(shape) <= axis < len(shape):
    raise ValueError(f"index axis {axis} out of bounds for shape {shape}")
  return axis % len(shape)


def gather(x: ExprLike, indices: ExprLike, *, axis: int | None = None, mode: str = "promise_in_bounds", fill_value: float = 0.0) -> Expr:
  """Read ``x`` at int64 ``indices``, preserving the index shape.

  With ``axis=None``, indices address the flattened source. Otherwise, the
  chosen axis is replaced by the index shape, as with NumPy's ``take``.
  ``fill`` returns ``fill_value`` outside the source. ``promise_in_bounds``
  requires every index to lie within the source.
  """
  x = as_expr(x)
  axis = _index_axis(x.shape, axis)
  if mode not in ("fill", "promise_in_bounds"):
    raise ValueError(f"unknown indexing mode {mode!r}")
  idx = indices if isinstance(indices, Expr) else Expr.const(np.asarray(indices, dtype=np.int64), dtype=dtypes.int64)
  if idx.type.dtype != dtypes.int64:
    raise TypeError("indices must have dtype int64")
  if mode == "promise_in_bounds" and idx.value is not None:
    _index_array(idx.value, x.size if axis is None else x.shape[axis])
  shape = index_shape(x.shape, idx.shape, axis)
  pattern = None
  if x.type.pattern is not None:
    if idx.value is None or mode == "fill":
      x = to_dense(x)
    else:
      pattern = stored_pattern(ExprOp.GATHER, (x.type,), shape, indices=index_entries(x.shape, idx.value, axis))
  return Expr(
    ExprOp.GATHER,
    (x, idx),
    TensorType(shape, dtype=x.type.dtype, diff=x.type.diff, pattern=pattern),
    attrs={"axis": axis, "mode": mode, "fill_value": np.asarray(fill_value, dtype=x.type.dtype.numpy()).item()},
    lowering=x.lowering,
  )


def scatter(
  base: ExprLike, indices: ExprLike, values: ExprLike, *, axis: int | None = None, combine: str = "add", mode: str = "promise_in_bounds"
) -> Expr:
  """Update a tensor at flat int64 indices, resolving duplicates in index order.

  ``combine`` is ``set``, ``add``, ``max`` or ``min``. ``fill`` discards
  out-of-range updates. ``axis=None`` addresses the flattened base. With an
  axis, values have the shape a gather at the same indices would return.
  """
  base, values = as_expr(base), as_expr(values)
  if combine not in ("set", "add", "max", "min"):
    raise ValueError(f"unknown scatter combination {combine!r}")
  if mode not in ("fill", "promise_in_bounds"):
    raise ValueError(f"unknown indexing mode {mode!r}")
  idx = indices if isinstance(indices, Expr) else Expr.const(np.asarray(indices, dtype=np.int64), dtype=dtypes.int64)
  if idx.type.dtype != dtypes.int64:
    raise TypeError("indices must have dtype int64")
  axis = _index_axis(base.shape, axis)
  expected = index_shape(base.shape, idx.shape, axis)
  if axis is not None and values.shape != expected:
    raise ValueError(f"scatter values shape {values.shape} must match indexed shape {expected}")
  if int(np.prod(expected, dtype=int)) != values.size:
    raise ValueError(f"scatter has {idx.size} indices but values shape {values.shape} has {values.size} entries")
  if base.type.dtype != values.type.dtype:
    raise TypeError("scatter base and values must have the same dtype")
  if mode == "promise_in_bounds" and idx.value is not None:
    _index_array(idx.value, base.size if axis is None else base.shape[axis])
  if base.type.pattern is not None:
    base = to_dense(base)
  pattern = None
  if values.type.pattern is not None:
    if idx.value is None or mode == "fill" or combine != "add" or base.support != frozenset():
      values = to_dense(values)
    else:
      pattern = stored_pattern(ExprOp.SCATTER, (values.type,), base.shape, indices=index_entries(base.shape, idx.value, axis))
  return Expr(
    ExprOp.SCATTER,
    (base, idx, values),
    TensorType(base.shape, dtype=values.type.dtype, diff=base.type.diff or values.type.diff, pattern=pattern),
    attrs={"axis": axis, "combine": combine, "mode": mode},
    lowering=values.lowering,
  )


def _scatter_zero(
  values: ExprLike, indices: ExprLike, shape: int | tuple[int, ...], *, axis: int | None = None, mode: str = "promise_in_bounds"
) -> Expr:
  values = as_expr(values)
  return scatter(_uniform(0, as_shape(shape), dtype=values.type.dtype, lowering=values.lowering), indices, values, axis=axis, mode=mode)


def segment_sum(values: ExprLike, ids: ExprLike, n: int) -> Expr:
  """Sum flat ``values`` by segment id into a vector of length ``n``.

  Segment ids are int64 values in ``[0, n)``. Empty segments are zero, and
  repeated ids accumulate in input order.
  """
  return _scatter_zero(values, ids, n)


def segment_max(values: ExprLike, ids: ExprLike, n: int, *, fill_value: float = -np.inf) -> Expr:
  """Take the maximum in each segment, using ``fill_value`` for empty segments.

  Out-of-range segment ids are discarded. NaN propagates within a segment.
  Derivatives split equally between tied values, including the initial fill.
  """
  values = as_expr(values)
  return scatter(_uniform(fill_value, (n,), dtype=values.type.dtype), ids, values, combine="max", mode="fill")


def take(x: ExprLike, indices: ExprLike, *, axis: int = -1, mode: str = "fill", fill_value: float = 0.0) -> Expr:
  """Read entries along ``axis``, inserting the shape of the int64 indices.

  Negative indices are out of range. Under ``fill`` they return ``fill_value``.
  """
  return gather(x, indices, axis=axis, mode=mode, fill_value=fill_value)


def dynamic_slice(x: ExprLike, start: ExprLike, size: int, *, axis: int = -1, mode: str = "fill", fill_value: float = 0.0) -> Expr:
  """Read a fixed-size interval with an int64 start that may vary at runtime.

  Positions past either end of the selected axis return ``fill_value`` under
  ``fill``, with the start left unchanged.
  """
  if size < 0:
    raise ValueError("dynamic slice size must be nonnegative")
  start = start if isinstance(start, Expr) else Expr.const(start, dtype=dtypes.int64)
  if start.shape != () or start.type.dtype != dtypes.int64:
    raise TypeError("dynamic slice start must be an int64 scalar")
  indices = start + Expr.const(np.arange(size, dtype=np.int64), dtype=dtypes.int64)
  return take(x, indices, axis=axis, mode=mode, fill_value=fill_value)


def index_add(base: ExprLike, indices: ExprLike, values: ExprLike, *, axis: int = -1, mode: str = "fill") -> Expr:
  """Add updates along ``axis``, summing duplicate indices in input order."""
  return scatter(base, indices, as_expr(values), axis=axis, combine="add", mode=mode)


def index_set(base: ExprLike, indices: ExprLike, values: ExprLike, *, axis: int = -1, mode: str = "fill") -> Expr:
  """Replace entries along ``axis``. The last update to each entry wins."""
  return scatter(base, indices, as_expr(values), axis=axis, combine="set", mode=mode)


def split(x: ExprLike, sections: int | Iterable[int], *, axis: int = 0) -> tuple[Expr, ...]:
  """Split ``x`` along ``axis``, into ``sections`` equal parts or at the given boundaries."""
  x = as_expr(x)
  axis = axis if axis >= 0 else axis + len(x.shape)
  if axis < 0 or axis >= len(x.shape):
    raise ValueError(f"split axis {axis} out of bounds for shape {x.shape}")
  if isinstance(sections, int):
    if sections <= 0 or x.shape[axis] % sections != 0:
      raise ValueError(f"cannot split axis of length {x.shape[axis]} into {sections} equal sections")
    sizes = (x.shape[axis] // sections,) * sections
  else:
    sizes = tuple(int(s) for s in sections)
    if any(s < 0 for s in sizes):
      raise ValueError(f"split sizes {sizes} cannot contain negative entries")
    if sum(sizes) != x.shape[axis]:
      raise ValueError(f"split sizes {sizes} do not sum to axis length {x.shape[axis]}")
  ret: list[Expr] = []
  start = 0
  for size in sizes:
    index = [slice(None)] * len(x.shape)
    index[axis] = slice(start, start + size)
    ret.append(x[tuple(index)])
    start += size
  return tuple(ret)


def stack(xs: Iterable[ExprLike], *, axis: int = 0) -> Expr:
  """Join equally shaped expressions along a new axis, adding one to the rank."""
  exprs = _operands(*xs)
  if not exprs:
    raise ValueError("stack requires at least one expression")
  base = exprs[0].shape
  if any(e.shape != base for e in exprs):
    raise ValueError("stack arguments must have identical shape")
  axis = axis if axis >= 0 else axis + len(base) + 1
  if axis < 0 or axis > len(base):
    raise ValueError(f"stack axis {axis} out of bounds for shape {base}")
  shape = base[:axis] + (len(exprs),) + base[axis:]
  return Expr(
    ExprOp.STACK,
    exprs,
    TensorType(
      shape,
      dtype=promote_dtype(*exprs),
      diff=diff_any(*exprs),
      pattern=stored_pattern(ExprOp.STACK, tuple(e.type for e in exprs), shape, {"axis": axis}),
    ),
    attrs={"axis": axis},
    lowering=common_lowering(*exprs),
  )


def concat(xs: Iterable[ExprLike], *, axis: int = 0) -> Expr:
  """Join expressions along an existing ``axis``. All other dimensions must agree."""
  exprs = _operands(*xs)
  if not exprs:
    raise ValueError("concat requires at least one expression")
  base = exprs[0].shape
  axis = axis if axis >= 0 else axis + len(base)
  if axis < 0 or axis >= len(base):
    raise ValueError(f"concat axis {axis} out of bounds for shape {base}")
  for e in exprs:
    if len(e.shape) != len(base) or any(a != b for i, (a, b) in enumerate(zip(e.shape, base, strict=True)) if i != axis):
      raise ValueError(f"cannot concat shapes {[x.shape for x in exprs]} along axis {axis}")
  shape = base[:axis] + (sum(e.shape[axis] for e in exprs),) + base[axis + 1 :]
  return Expr(
    ExprOp.CONCAT,
    exprs,
    TensorType(
      shape,
      dtype=promote_dtype(*exprs),
      diff=diff_any(*exprs),
      pattern=stored_pattern(ExprOp.CONCAT, tuple(e.type for e in exprs), shape, {"axis": axis}),
    ),
    attrs={"axis": axis},
    lowering=common_lowering(*exprs),
  )


def ravel(x: ExprLike) -> Expr:
  """Flatten ``x`` to rank 1 in row-major order."""
  return as_expr(x).ravel()


def _full_like(value: int | float, x: Expr) -> Expr:
  """A uniform constant with the shape, dtype, lowering hint and stored pattern of ``x``."""
  if x.type.pattern is not None:
    return pack(_uniform(value, x.type.storage_shape, dtype=x.type.dtype, lowering=x.lowering), x.type.pattern, shape=x.shape)
  return _uniform(value, x.shape, dtype=x.type.dtype, lowering=x.lowering)


def zeros_like(x: Expr) -> Expr:
  return _full_like(0, x)


def pack(value: ExprLike, pattern: CanonicalPattern | SparsityPattern, *, shape: tuple[int, ...] | None = None) -> Expr:
  """Build a sparse tensor from its stored values, including explicit zeros.

  A ``SparsityPattern`` takes the values in its own coordinate order, a canonical pattern in
  row-major order. Leading axes of ``value`` are batch axes. ``shape`` defaults to those axes
  followed by the pattern's shape.
  """
  x = as_expr(value)
  if isinstance(pattern, SparsityPattern):
    pattern, permutation = pattern.canonicalize()
    if not x.shape or x.shape[-1] != len(permutation):
      raise ValueError("PACK values' last axis must match the pattern's stored entries")
    indices = np.arange(x.size, dtype=np.int64).reshape(x.shape)[..., permutation]
    x = gather(x, indices)
  if not isinstance(pattern, CanonicalPattern):
    raise TypeError("PACK requires a canonical pattern or SparsityPattern")
  shape = (*x.shape[:-1], *pattern.shape) if shape is None else shape
  type_ = TensorType(shape, x.type.dtype, x.type.diff, pattern)
  return Expr(ExprOp.PACK, (x,), type_, attrs={"pattern": pattern}, lowering=x.lowering)


def values(value: ExprLike | SparseArray) -> Expr:
  """Return a sparse tensor's stored values, in row-major coordinate order, as a dense tensor.

  The result has the storage shape. A dense tensor is returned unchanged.
  """
  x = as_expr(value)
  if x.type.pattern is None:
    return x
  if x.op == ExprOp.PACK:
    return x.args[0]
  return Expr(ExprOp.VALUES, (x,), TensorType(x.type.storage_shape, x.type.dtype, x.type.diff), lowering=x.lowering)


def to_dense(value: ExprLike | SparseArray) -> Expr:
  """Return a dense tensor with zeros outside the pattern. A dense tensor is returned unchanged."""
  x = as_expr(value)
  if x.type.pattern is None:
    return x
  return _scatter_zero(values(x).ravel(), stored_indices(x.type), x.size).reshape(x.shape)


def from_dense(value: ExprLike, pattern: CanonicalPattern | SparsityPattern) -> Expr:
  """Keep the entries of a dense tensor inside ``pattern`` as a sparse tensor and drop the others."""
  x = as_expr(value)
  if x.type.pattern is not None:
    raise ValueError("from_dense requires a dense tensor")
  canonical = pattern.canonicalize()[0] if isinstance(pattern, SparsityPattern) else pattern
  type_ = TensorType(x.shape, x.type.dtype, x.type.diff, canonical)
  return pack(gather(x, stored_indices(type_).reshape(type_.storage_shape)), canonical, shape=x.shape)


def sparsify(value: ExprLike) -> Expr:
  """Store only the entries that ``Expr.support`` says may be nonzero.

  Batch axes share one pattern, covering the entries of every batch entry. A sparse tensor is
  returned unchanged.
  """
  x = as_expr(value)
  if x.type.pattern is not None:
    return x
  if len(x.shape) < 2:
    raise ValueError("sparsify requires at least two axes")
  matrix_size = x.shape[-2] * x.shape[-1]
  entries = range(matrix_size) if x.support is None else sorted({i % matrix_size for i in x.support})
  return from_dense(
    x, CanonicalPattern((x.shape[-2], x.shape[-1]), tuple(i // x.shape[-1] for i in entries), tuple(i % x.shape[-1] for i in entries))
  )


def format_expr(outputs: Expr | Iterable[Expr]) -> str:
  """Render a graph as a topological dump with stable ``%0``, ``%1``, ... names.

  For the stable assembly form meant for diffs and tests, use ``render_expr_assembly``.
  """
  outs = (outputs,) if isinstance(outputs, Expr) else tuple(outputs)
  nodes = topo(outs)
  loc = {e.id: i for i, e in enumerate(nodes)}
  lines: list[str] = []
  for i, e in enumerate(nodes):
    lhs = f"%{i}"
    if e.op == ExprOp.INPUT:
      rhs = f"input {e.name}"
    elif e.op == ExprOp.CONST:
      assert e.value is not None
      rhs = f"const {np.array2string(e.value, threshold=6)}"
    elif e.op == ExprOp.CALL:
      callee = e.attrs["callee"]
      rhs = f"call {callee.name}[{e.attrs['output']}]({', '.join(f'%{loc[a.id]}' for a in e.args)})"
    elif e.op == ExprOp.COND:
      branches = ", ".join(fn.name for fn in e.attrs["branches"])
      rhs = f"cond [{branches}][{e.attrs['output']}]({', '.join(f'%{loc[a.id]}' for a in e.args)})"
    elif e.op == ExprOp.LOOP:
      cond = e.attrs["cond"]
      n_carry = e.attrs["n_carry"]
      outers = e.args[n_carry : n_carry + len(e.attrs["starts"])]
      bindings = ", ".join(
        [f"%{loc[a.id]}" for a in e.args[:n_carry]]
        + [f"%{loc[a.id]}[{s}::{st}]" for a, s, st in zip(outers, e.attrs["starts"], e.attrs["strides"], strict=True)]
      )
      trip = f" trip=%{loc[e.args[-1].id]}" if len(e.args) > n_carry + len(outers) else ""
      head = f"loop[{e.attrs['length']}{', reverse' if e.attrs['reverse'] else ''}{', index' if e.attrs['index'] else ''}]"
      rhs = f"{head} {e.attrs['callee'].name}[{e.attrs['output']}]({bindings}){trip}" + (f" while {cond.name}" if cond is not None else "")
    else:
      rhs = f"{e.op.value}({', '.join(f'%{loc[a.id]}' for a in e.args)})"
    lines.append(f"{lhs} = {rhs} : {_type_text(e.type)}")
  lines.append("outputs " + ", ".join(f"%{loc[e.id]}" for e in outs))
  return "\n".join(lines)


def substitute_many(exprs: Sequence[Expr], replacements: Mapping[Expr, Expr]) -> tuple[Expr, ...]:
  """Replace expressions simultaneously across multiple roots in one traversal."""
  if not replacements:
    return tuple(exprs)
  for source, replacement in replacements.items():
    if source.shape != replacement.shape or source.type.dtype != replacement.type.dtype or source.type.pattern is not replacement.type.pattern:
      raise ValueError(
        f"cannot substitute {source.name or source.op} {_type_text(source.type)} with "
        f"{replacement.name or replacement.op} {_type_text(replacement.type)}"
      )
  rebuilt = {source.id: replacement for source, replacement in replacements.items()}
  for node in topo(exprs):
    if node.id in rebuilt:
      continue
    args = tuple(rebuilt[arg.id] for arg in node.args)
    rebuilt[node.id] = node if all(before is after for before, after in zip(node.args, args, strict=True)) else node._rebuild(args, node.lowering)
  return tuple(rebuilt[expr.id] for expr in exprs)


def substitute(expr: Expr, replacements: Mapping[Expr, Expr]) -> Expr:
  """Replace expressions simultaneously and rebuild only their changed ancestors."""
  return substitute_many((expr,), replacements)[0]


def topo(outputs: Iterable[Expr]) -> list[Expr]:
  seen: set[int] = set()
  ret: list[Expr] = []
  stack = [(out, False) for out in reversed(tuple(outputs))]
  while stack:
    expr, visited = stack.pop()
    if expr.id in seen:
      continue
    if visited:
      seen.add(expr.id)
      ret.append(expr)
      continue
    stack.append((expr, True))
    stack.extend((arg, False) for arg in reversed(expr.args) if arg.id not in seen)
  return ret
