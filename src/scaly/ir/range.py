"""Range dialect vocabulary: ``RangeOp``, ``RangeNode``, typed range domains, interning, and the builders.

The verify rules are ``ir/range_spec.py`` and the printer is ``ir/text.py``.

A ``RangeNode`` is a frozen, hash-consed ``(op, args, attrs, dtype)`` node, like ``Expr`` and
``ProgramNode``, so ``ir/match.py`` rewrites it. A node is a scalar value parameterized by the free
``RANGE`` nodes below it, except ``STORE``, which writes a value into a buffer at every point of
its ranges. Scalar compute reuses the scalar subset of ``ProgramOp``; ``RangeOp`` adds the rest.
Integer arithmetic on nodes uses Python's operators and builds nodes without simplifying them.
"""

from __future__ import annotations

import math
import weakref
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Any

import numpy as np

from .layout import SparseLayout
from .match import toposort as toposort
from .program import SCALAR_OPS, ProgramOp, _attrs_key, _frozen_attrs
from .types import DType, as_dtype, dtypes


class RangeOp(StrEnum):
  """The ops Range IR adds to the scalar ``ProgramOp`` subset."""

  PARAM = "param"  # a buffer: a function input or output, or private storage
  CONST = "const"  # a scalar ``value`` or a static read-only table ``values``
  RANGE = "range"  # an index variable over a ``RangeDomain``
  INDEX = "index"  # read ``source`` at one flat integer position
  REDUCE = "reduce"  # combine ``body`` over ``ranges`` with ``kind``
  STORE = "store"  # write ``value`` at ``position`` into ``dest`` over ``ranges``
  CALL = "call"
  CARRIED_LOOP = "carried_loop"
  SPARSE_CONTRACT = "sparse_contract"


# the ops that hand work to another body, and all the ops that write storage
CONTROL = frozenset({RangeOp.CALL, RangeOp.CARRIED_LOOP})
STATEMENTS = CONTROL | {RangeOp.STORE, RangeOp.SPARSE_CONTRACT}


class AxisType(StrEnum):
  """How a range runs after scalarization and scheduling.

  ``LOOP``, ``REDUCE`` and ``CARRIED`` are scalar loops over output points, over the terms of their
  ``REDUCE`` and over sequential steps. ``VECTOR`` runs the range in SIMD lanes, kept through to C;
  on a reduction range it combines partial accumulators, one per lane. ``UNROLL`` writes each point
  out as its own scalar expressions, which ``scalarize`` does before bufferization.
  """

  LOOP = "loop"
  REDUCE = "reduce"
  CARRIED = "carried"
  VECTOR = "vector"
  UNROLL = "unroll"


@dataclass(frozen=True, slots=True)
class Dense:
  """``0 <= r < length``."""

  length: int


@dataclass(frozen=True, slots=True)
class Compressed:
  """``ptr[outer] <= r < ptr[outer + 1]``, with ``outer`` the range node's only argument."""

  ptr: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class SparseSlot:
  """The stored entries of ``layout``'s pattern in its declared order: ``0 <= s < nnz``."""

  layout: SparseLayout


@dataclass(frozen=True, slots=True)
class Mapped:
  """Independent invocations over ``0 <= m < length``."""

  length: int


@dataclass(frozen=True, slots=True)
class Carried:
  """Bounded steps, optionally stopped by a trip or condition; a promoted sum has no carry dependency left."""

  length: int
  trip: bool = False
  cond: bool = False


type RangeDomain = Dense | Compressed | SparseSlot | Mapped | Carried

_CACHE: weakref.WeakValueDictionary[tuple[Any, ...], RangeNode] = weakref.WeakValueDictionary()


@dataclass(frozen=True, slots=True, weakref_slot=True, eq=False, init=False)
class RangeNode:
  """One Range IR node. Structurally equal nodes are the same object."""

  op: RangeOp | ProgramOp
  args: tuple[RangeNode, ...] = ()
  attrs: Mapping[str, Any] = field(default_factory=dict)
  dtype: DType = field(kw_only=True)

  def __new__(cls, op: RangeOp | ProgramOp, args: tuple[RangeNode, ...] = (), attrs: Mapping[str, Any] | None = None, *, dtype: DType) -> RangeNode:
    attrs = attrs or {}
    attrs_key = _attrs_key(attrs)
    key = (type(op), op, tuple(weakref.ref(a) for a in args), attrs_key, dtype)
    if (cached := _CACHE.get(key)) is not None:
      return cached
    node = object.__new__(cls)
    for name, value in (("op", op), ("args", tuple(args)), ("attrs", _frozen_attrs(attrs, attrs_key)), ("dtype", dtype)):
      object.__setattr__(node, name, value)
    _CACHE[key] = node
    return node

  def __repr__(self) -> str:  # pragma: no cover - cosmetic
    return f"RangeNode({self.op.value}, {len(self.args)} args{f' {dict(self.attrs)}' if self.attrs else ''})"

  def __add__(self, other: RangeNode | int) -> RangeNode:
    return alu(ProgramOp.ADD, self, as_node(other))

  def __radd__(self, other: int) -> RangeNode:
    return alu(ProgramOp.ADD, as_node(other), self)

  def __sub__(self, other: RangeNode | int) -> RangeNode:
    return alu(ProgramOp.SUB, self, as_node(other))

  def __rsub__(self, other: int) -> RangeNode:
    return alu(ProgramOp.SUB, as_node(other), self)

  def __mul__(self, other: RangeNode | int) -> RangeNode:
    return alu(ProgramOp.MUL, self, as_node(other))

  def __rmul__(self, other: int) -> RangeNode:
    return alu(ProgramOp.MUL, as_node(other), self)

  def __floordiv__(self, other: RangeNode | int) -> RangeNode:
    """C division, which is floor division on the nonnegative positions it is used for."""
    return alu(ProgramOp.DIV, self, as_node(other))

  def __mod__(self, other: RangeNode | int) -> RangeNode:
    return alu(ProgramOp.MOD, self, as_node(other))

  def __lt__(self, other: RangeNode | int) -> RangeNode:
    return alu(ProgramOp.LT, self, as_node(other))

  def __ge__(self, other: RangeNode | int) -> RangeNode:
    return alu(ProgramOp.LE, as_node(other), self)


@dataclass(frozen=True, slots=True)
class RangeGraph:
  """A procedure or nested graph's parameters, stores, invariant prologue and lowering hints."""

  inputs: tuple[RangeNode, ...]
  outputs: tuple[RangeNode, ...]
  stores: tuple[RangeNode, ...]
  hoisted: tuple[RangeNode, ...] = ()
  lowering: str = "auto"
  sparse: bool = False
  auto_scalarize: bool = True
  scalar_kernel: bool = False
  name: str = ""
  refused: tuple[tuple[str, str], ...] = ()
  """Pairs of a function with a ``scalar`` hint and an operation, with its reason, that the hint could not write out."""

  @property
  def roots(self) -> tuple[RangeNode, ...]:
    """The prologue and result stores in execution order."""
    return (*self.hoisted, *self.stores)

  def with_roots(self, roots: Sequence[RangeNode]) -> RangeGraph:
    """Replace the roots, preserving the split between prologue and result stores; ``self`` when none changes."""
    if len(roots) == len(self.roots) and all(a is b for a, b in zip(roots, self.roots)):
      return self
    split = len(self.hoisted)
    return replace(self, hoisted=tuple(roots[:split]), stores=tuple(roots[split:]))


def nested_args(n: RangeNode) -> tuple[RangeNode, ...]:
  """The arguments of ``n``, its loop axis and the roots of its body, condition and branches."""
  if n.op not in CONTROL:
    return n.args
  graphs = (*n.attrs.get("branches", ()), n.attrs.get("body"), n.attrs.get("cond"))
  return (*n.args, *(r for g in graphs if g is not None for r in g.roots), *((n.attrs["range"],) if "range" in n.attrs else ()))


def fresh_ids(roots: Iterable[RangeNode]) -> Iterator[int]:
  """Numbers for new ranges, above that of every range below ``roots``, in nested graphs too."""
  last = max((n.attrs["id"] for n in toposort(roots, nested_args) if n.op == RangeOp.RANGE), default=-1)
  return iter(range(last + 1, 1 << 62))


def effectful(root: RangeNode, known: dict[RangeNode, bool]) -> bool:
  """Whether computing ``root`` runs a call with effects, such as a print. ``known`` keeps the answers of earlier calls."""

  for n in toposort((root,), nested_args, done=known):
    calls = n.op == RangeOp.CALL and n.attrs["kind"] in {"print", "extern", "call"} and not n.attrs.get("pure")
    known[n] = calls or any(known[c] for c in nested_args(n))
  return known[root]


def map_subgraphs(attrs: dict[str, Any], visit: Callable[[RangeGraph, str], RangeGraph]) -> None:
  """Rewrite the body, condition and branches of a control node in place on an attribute copy."""
  for key in ("body", "cond"):
    if (graph := attrs.get(key)) is not None:
      attrs[key] = visit(graph, key)
  if "branches" in attrs:
    attrs["branches"] = tuple(visit(g, "branches") for g in attrs["branches"])


def const(value: int | float | bool, dtype: DType = dtypes.int64) -> RangeNode:
  """A scalar constant, stored with ``dtype``'s NumPy value."""
  if not (
    type(value) is int
    and dtype is dtypes.int64
    and -(1 << 63) <= value < 1 << 63
    or type(value) is float
    and dtype is dtypes.float64
    or type(value) is bool
    and dtype is dtypes.bool_
  ):
    value = np.asarray(value).astype(dtype.numpy()).item()
  return RangeNode(RangeOp.CONST, attrs={"value": value}, dtype=dtype)


def as_node(x: RangeNode | int) -> RangeNode:
  return x if isinstance(x, RangeNode) else const(x)


def table(values: np.ndarray) -> RangeNode:
  """A static read-only table, read with ``index``. Its entries are kept as bytes, which hash fast."""
  values = np.ascontiguousarray(values).reshape(-1)
  return RangeNode(RangeOp.CONST, attrs={"values": values.tobytes()}, dtype=as_dtype(values.dtype.name))


# How two terms of each kind of reduction combine.
REDUCTIONS = {
  "add": ProgramOp.ADD,
  "sub": ProgramOp.SUB,
  "max": ProgramOp.MAXIMUM,
  "min": ProgramOp.MINIMUM,
  "any": ProgramOp.OR,
  "all": ProgramOp.AND,
}


def param(name: str, size: int, dtype: DType, kind: str, entries: tuple[int, int] | None = None) -> RangeNode:
  """A flat buffer of ``size`` entries: ``kind`` is ``input``, ``output`` or ``private``. ``entries`` bounds what an input holds."""
  attrs = {"name": name, "size": size, "kind": kind, **({"entries": entries} if entries else {})}
  return RangeNode(RangeOp.PARAM, attrs=attrs, dtype=dtype)


def range_(uid: int, domain: RangeDomain, *args: RangeNode, axis_type: AxisType = AxisType.LOOP) -> RangeNode:
  """The index variable ``uid`` over ``domain``; a lowering numbers its ranges so that no two are the same."""
  return RangeNode(RangeOp.RANGE, args, {"id": uid, "domain": domain, "axis_type": axis_type}, dtype=dtypes.int64)


def index(source: RangeNode, position: RangeNode | int) -> RangeNode:
  return RangeNode(RangeOp.INDEX, (source, as_node(position)), dtype=source.dtype)


def reduce(kind: str, body: RangeNode, ranges: Iterable[RangeNode], start: RangeNode | None = None) -> RangeNode:
  """``body`` combined by ``kind`` over ``ranges`` in order, into ``start`` or else the identity of ``kind``."""
  ranges = tuple(ranges)
  start = identity(kind, body.dtype) if start is None else start
  return RangeNode(RangeOp.REDUCE, (start, body, *ranges), {"kind": kind}, dtype=body.dtype) if ranges else body


def identity(kind: str, dtype: DType) -> RangeNode:
  if kind == "add":
    return const(0, dtype)
  if kind in {"any", "all"}:
    return const(kind == "all", dtype)
  if dtype.is_integer:
    info = np.iinfo(dtype.numpy())
    return const(info.min if kind == "max" else info.max, dtype)
  return const(-math.inf if kind == "max" else math.inf, dtype)


def store(
  dest: RangeNode, position: RangeNode, value: RangeNode, ranges: Iterable[RangeNode], *, combine: str | None = None, guard: bool = False
) -> RangeNode:
  """Write ``value`` at ``position`` of ``dest``'s buffer at every point of ``ranges``, outermost first.

  ``combine`` is the reduction (``add``, ``max`` or ``min``) of the entry there and ``value``, one point after
  another, and ``guard`` drops the points with a negative position. Such a store is an update (`is_update`).
  """
  attrs = {**({"combine": combine} if combine else {}), **({"guard": True} if guard else {})}
  return RangeNode(RangeOp.STORE, (dest, position, value, *ranges), attrs, dtype=value.dtype)


def is_update(node: RangeNode) -> bool:
  """Whether ``node`` is a store whose entries depend on what its buffer held or on its order."""
  return node.op == RangeOp.STORE and ("combine" in node.attrs or "guard" in node.attrs)


def sparse_contract(regions: Iterable[RangeNode], *, outer: int = 0, result: int = 0) -> RangeNode:
  """Run store regions in order inside their shared ``outer`` ranges, returning ``result``'s buffer.

  The regions bind their complete ranges, including the shared prefix. Together they describe
  initialization, stored-entry accumulation and extraction without exposing partial writes to readers.
  """
  regions = tuple(regions)
  return RangeNode(RangeOp.SPARSE_CONTRACT, regions, {"outer": outer, "result": result}, dtype=regions[result].dtype)


_PREDICATES = frozenset({ProgramOp.LT, ProgramOp.LE, ProgramOp.EQ, ProgramOp.NE, ProgramOp.AND, ProgramOp.OR, ProgramOp.NOT, ProgramOp.ISFINITE})


def alu(op: ProgramOp, *args: RangeNode, dtype: DType | None = None) -> RangeNode:
  """A scalar ``ProgramOp`` on nodes. The dtype follows the op unless given, as a ``CAST`` must."""
  assert op in SCALAR_OPS, op
  if dtype is None:
    dtype = dtypes.bool_ if op in _PREDICATES else args[-1].dtype if op == ProgramOp.SELECT else args[0].dtype
  return RangeNode(op, args, dtype=dtype)


def domain_of(rng: RangeNode) -> RangeDomain:
  return rng.attrs["domain"]


def length(domain: RangeDomain) -> int | None:
  """The static trip count, ``None`` for a ``Compressed`` range."""
  return domain.length if isinstance(domain, (Dense, Mapped, Carried)) else domain.layout.pattern.nnz if isinstance(domain, SparseSlot) else None
