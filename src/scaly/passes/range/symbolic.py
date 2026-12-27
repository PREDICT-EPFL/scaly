"""Symbolic integer algebra on Range IR: exact bounds, evaluation, and the simplification rules.

Every integer or Boolean node has exact interval bounds ``(vmin, vmax)`` computed bottom-up from
its range domains and constant tables. ``simplify`` rewrites with a small ``PatternMatcher``: a node
whose bounds pin one value becomes that constant; sums become canonical affine combinations;
``divandmod`` removes a division or remainder whenever bounds and coefficients allow, which is what
keeps a split range ``f = C * q + r`` free of ``/`` and ``%``; and an integer expression of one
box that reads constant tables is evaluated into an affine expression, a tiled map with recursively
compressed inner maps, or one compact table.
"""

from __future__ import annotations

import math
import weakref
from collections.abc import Callable, Container, Iterable, Mapping, Sequence
from functools import reduce
from itertools import pairwise
from typing import Any, overload

import numpy as np

from ...ir.match import Pattern, PatternMatcher, rewrite
from ...ir.program import ProgramOp
from ...ir.range import (
  CONTROL,
  REDUCTIONS,
  STATEMENTS,
  Carried,
  Compressed,
  RangeNode,
  RangeOp,
  alu,
  const,
  domain_of,
  index,
  length,
  table,
  toposort,
)
from ...ir.types import dtypes
from .index_map import affine

type Bound = int | float

TABULATE_LIMIT = 1 << 24
"""The largest box a static position is evaluated over."""
_BOUNDS: weakref.WeakKeyDictionary[RangeNode, tuple[Bound, Bound]] = weakref.WeakKeyDictionary()
_RANGES: weakref.WeakKeyDictionary[RangeNode, frozenset[RangeNode]] = weakref.WeakKeyDictionary()
_TABLES: weakref.WeakKeyDictionary[RangeNode, np.ndarray] = weakref.WeakKeyDictionary()
# how many points of an index, or steps of a loop, the compiler works out one by one
WORK_LIMIT = 65536
_DISTINCT: weakref.WeakKeyDictionary[RangeNode, bool] = weakref.WeakKeyDictionary()
_FACTS: weakref.WeakKeyDictionary[RangeNode, tuple[bool, int]] = weakref.WeakKeyDictionary()
_BOXES: weakref.WeakKeyDictionary[RangeNode, dict[tuple, weakref.ref[RangeNode]]] = weakref.WeakKeyDictionary()
_BUFFERS: weakref.WeakKeyDictionary[RangeNode, RangeNode] = weakref.WeakKeyDictionary()
_COMPARE: dict[ProgramOp, Callable[[Bound, Bound, Bound, Bound], bool | None]] = {
  ProgramOp.LT: lambda a0, a1, b0, b1: True if a1 < b0 else False if a0 >= b1 else None,
  ProgramOp.LE: lambda a0, a1, b0, b1: True if a1 <= b0 else False if a0 > b1 else None,
  ProgramOp.EQ: lambda a0, a1, b0, b1: True if a0 == a1 == b0 == b1 else False if a1 < b0 or b1 < a0 else None,
  ProgramOp.NE: lambda a0, a1, b0, b1: False if a0 == a1 == b0 == b1 else True if a1 < b0 or b1 < a0 else None,
}
_EVAL: dict[ProgramOp, Callable[..., np.ndarray]] = {
  ProgramOp.ADD: np.add,
  ProgramOp.SUB: np.subtract,
  ProgramOp.MUL: np.multiply,
  ProgramOp.NEG: np.negative,
  ProgramOp.DIV: lambda a, b: a // b + (((a < 0) != (b < 0)) & (a % b != 0)),  # C truncation
  ProgramOp.MOD: np.fmod,
  ProgramOp.LT: np.less,
  ProgramOp.LE: np.less_equal,
  ProgramOp.EQ: np.equal,
  ProgramOp.NE: np.not_equal,
  ProgramOp.AND: np.logical_and,
  ProgramOp.OR: np.logical_or,
  ProgramOp.NOT: np.logical_not,
  ProgramOp.SELECT: np.where,
  ProgramOp.MINIMUM: np.minimum,
  ProgramOp.MAXIMUM: np.maximum,
}


def values(node: RangeNode) -> np.ndarray:
  """The entries of a constant table."""
  if (cached := _TABLES.get(node)) is None:
    cached = _TABLES[node] = np.frombuffer(node.attrs["values"], dtype=node.dtype.numpy())
  return cached


def distinct(node: RangeNode) -> bool:
  """Whether no two entries of a constant table are equal."""
  if (cached := _DISTINCT.get(node)) is None:
    table = values(node)
    cached = _DISTINCT[node] = len(np.unique(table)) == len(table)
  return cached


def is_table(node: RangeNode) -> bool:
  return node.op == RangeOp.CONST and "values" in node.attrs


def is_const(node: RangeNode) -> bool:
  return node.op == RangeOp.CONST and "value" in node.attrs


def scalar_args(node: RangeNode) -> tuple[RangeNode, ...]:
  """Follow scalar operands without walking into the buffer an index reads."""
  return node.args[1:] if node.op == RangeOp.INDEX else node.args


def _is_buffer_read(node: RangeNode) -> bool:
  return node.op == RangeOp.INDEX and not is_table(node.args[0])


class ScalarReads:
  """The buffer reads below scalar values.

  A value with one reading operand stands for that operand, so a statement's reads take one walk of
  the reads and the values that combine several, however many statements share them.
  """

  def __init__(self, order: Sequence[RangeNode] = ()) -> None:
    self.stand_in: dict[RangeNode, RangeNode | None] = {}
    self.below: dict[RangeNode, tuple[RangeNode, ...]] = {}
    self._add(order)

  def _add(self, order: Sequence[RangeNode]) -> None:
    for node in order:
      below = () if node.op in STATEMENTS else tuple(dict.fromkeys(r for a in scalar_args(node) if (r := self.stand_in.get(a)) is not None))
      if _is_buffer_read(node) or len(below) > 1:
        self.stand_in[node], self.below[node] = node, below
      else:
        self.stand_in[node] = below[0] if below else None

  def __call__(self, values: Sequence[RangeNode]) -> list[RangeNode]:
    """The distinct reads below ``values``."""
    if any(v not in self.stand_in for v in values):
      self._add(toposort(values, scalar_args, done=self.stand_in))
    found, seen = [], set()
    pending = [n for v in values if (n := self.stand_in[v]) is not None]
    while pending:
      node = pending.pop()
      if node not in seen:
        seen.add(node)
        if _is_buffer_read(node):
          found.append(node)
        pending.extend(self.below[node])
    return found


def buffer_of(node: RangeNode) -> RangeNode:
  """The ``PARAM`` holding the storage a node writes or reads."""
  chain = []
  while node.op in STATEMENTS:
    if (buffer := _BUFFERS.get(node)) is not None:
      break
    chain.append(node)
    if node.op in CONTROL:
      node = dict(node.attrs["outputs"])[node.attrs["output"]]
      continue
    node = node.args[node.attrs["result"] if node.op == RangeOp.SPARSE_CONTRACT else 0]
  else:
    buffer = node
  for statement in chain:
    _BUFFERS[statement] = buffer
  return buffer


def statement_order(roots: Iterable[RangeNode], done: Container[RangeNode] = ()) -> list[RangeNode]:
  """The order the statements below ``roots`` run in: what a store writes is computed before the stores it adds to,
  so that an update comes after the other reads of the buffer whose place it may take."""
  return toposort(roots, lambda n: (*n.args[1:], n.args[0]) if n.op == RangeOp.STORE else n.args, done)


def _bottom_up[T](
  node: RangeNode,
  cache: weakref.WeakKeyDictionary[RangeNode, T],
  compute: Callable[[RangeNode], T],
  below: Callable[[RangeNode], tuple[RangeNode, ...]] | None = None,
) -> T:
  """``compute(node)``, cached, after every node below it; iterative, so a deep graph cannot overflow the stack."""
  if (hit := cache.get(node)) is None:
    for n in toposort((node,), below, done=cache) if node.args else (node,):
      cache[n] = compute(n)
    hit = cache[node]
  return hit


def ranges(node: RangeNode) -> frozenset[RangeNode]:
  """The free ranges ``node`` depends on: those not bound by a ``REDUCE`` or ``STORE`` inside it."""
  return frozenset({node}) if node.op == RangeOp.RANGE else _bottom_up(node, _RANGES, _free, _free_args)


def _free_args(node: RangeNode) -> tuple[RangeNode, ...]:
  return () if node.op in STATEMENTS else node.args


def _free(node: RangeNode) -> frozenset[RangeNode]:
  # A range's own entry stays empty: holding the range in its weak cache entry would keep it alive.
  # A compressed range's bounds depend on its outer range, which the REDUCE binding it depends on.
  if node.op == RangeOp.RANGE or node.op in STATEMENTS:
    return frozenset()
  free = frozenset().union(*map(_own, node.args))
  if node.op != RangeOp.REDUCE:
    return free
  return free - set(node.args[2:]) | frozenset().union(*(_own(a) for r in node.args[2:] for a in r.args))


def _own(node: RangeNode) -> frozenset[RangeNode]:
  return frozenset({node}) if node.op == RangeOp.RANGE else _RANGES[node]


def bounds(node: RangeNode) -> tuple[Bound, Bound]:
  """Exact interval bounds of an integer or Boolean node, ``(-inf, inf)`` when unknown."""
  return _bottom_up(node, _BOUNDS, _bounds, _bound_args)


def _bound_args(node: RangeNode) -> tuple[RangeNode, ...]:
  if "bounds" in node.attrs:
    return ()
  if _table_read(node):
    return node.args[1:]
  return node.args if node.op in _EVAL and not node.dtype.is_floating else ()


def _bounds(node: RangeNode) -> tuple[Bound, Bound]:
  if "bounds" in node.attrs:
    return node.attrs["bounds"]
  unknown: tuple[Bound, Bound] = (0, 1) if node.dtype == dtypes.bool_ else (-math.inf, math.inf)
  op, args = node.op, node.args
  if is_const(node):
    return (node.attrs["value"],) * 2
  if op == RangeOp.RANGE:
    domain = domain_of(node)
    if isinstance(domain, Compressed):
      return domain.ptr[0], domain.ptr[-1] - 1
    n = length(domain)
    assert n is not None
    return 0, n - 1
  if op == RangeOp.INDEX and "entries" in args[0].attrs:
    return args[0].attrs["entries"]
  if op == RangeOp.INDEX and is_table(args[0]):
    data = values(args[0])
    lo, hi = bounds(args[1])
    window = data[max(int(lo) if lo > -math.inf else 0, 0) : (int(hi) + 1 if hi < math.inf else len(data))]
    window = window if len(window) else data
    return (window.min().item(), window.max().item()) if len(window) else unknown
  if op not in _EVAL or node.dtype.is_floating:
    return unknown
  b = [bounds(a) for a in args]
  if op == ProgramOp.ADD:
    return b[0][0] + b[1][0], b[0][1] + b[1][1]
  if op == ProgramOp.SUB:
    return b[0][0] - b[1][1], b[0][1] - b[1][0]
  if op == ProgramOp.NEG:
    return -b[0][1], -b[0][0]
  if op == ProgramOp.MUL:
    products = [_times(x, y) for x in b[0] for y in b[1]]
    return min(products), max(products)
  if op in (ProgramOp.DIV, ProgramOp.MOD):
    (x0, x1), d = b[0], _divisor(node)
    if d is None or x0 < 0:
      return unknown
    if op == ProgramOp.MOD:
      return (x0, x1) if x1 < d else (0, d - 1)
    return x0 // d, (x1 // d if x1 < math.inf else math.inf)
  if op in _COMPARE:
    if args[0] is args[1] and not args[0].dtype.is_floating:
      value = int(op in (ProgramOp.LE, ProgramOp.EQ))
      return value, value
    decided = _COMPARE[ProgramOp(op)](*b[0], *b[1])
    return unknown if decided is None else (int(decided), int(decided))
  if op == ProgramOp.AND:
    return min(b[0][0], b[1][0]), min(b[0][1], b[1][1])
  if op == ProgramOp.OR:
    return max(b[0][0], b[1][0]), max(b[0][1], b[1][1])
  if op == ProgramOp.NOT:
    return 1 - b[0][1], 1 - b[0][0]
  if op == ProgramOp.SELECT:
    if b[0][0] == b[0][1]:
      return b[1] if b[0][0] else b[2]
    return min(b[1][0], b[2][0]), max(b[1][1], b[2][1])
  if op == ProgramOp.MINIMUM:
    return min(b[0][0], b[1][0]), min(b[0][1], b[1][1])
  return max(b[0][0], b[1][0]), max(b[0][1], b[1][1])


def _times(x: Bound, y: Bound) -> Bound:
  return 0 if x == 0 or y == 0 else x * y


def _divisor(node: RangeNode) -> int | None:
  d = node.args[1]
  return d.attrs["value"] if is_const(d) and d.attrs["value"] > 0 else None


def static(node: RangeNode) -> bool:
  """Whether ``node`` depends on nothing but its ranges and constants, so ``evaluate`` can compute it."""
  return _facts(node)[0]


def reads_table(node: RangeNode) -> bool:
  """Whether the index expression reads a constant table."""
  return _facts(node)[1] > 0


def _facts(node: RangeNode) -> tuple[bool, int]:
  """Whether ``node`` is static, and the length of the longest constant table it reads (0 for none)."""
  return _bottom_up(node, _FACTS, _fact)


def _fact(node: RangeNode) -> tuple[bool, int]:
  if node.op in (RangeOp.CONST, RangeOp.RANGE):
    return True, 0
  facts = [_FACTS[a] for a in node.args]
  own = node.op in _EVAL and not node.dtype.is_floating or _table_read(node)
  longest = max((f[1] for f in facts), default=0)
  return own and all(f[0] for f in facts), max(longest, len(values(node.args[0]))) if _table_read(node) else longest


def _table_read(node: RangeNode) -> bool:
  return node.op == RangeOp.INDEX and is_table(node.args[0])


def evaluate(node: RangeNode, env: Mapping[RangeNode, np.ndarray]) -> np.ndarray:
  """The value of a ``static`` node at every point of ``env``, which maps its ranges to broadcastable arrays.

  A loop with a varying trip count is evaluated over its longest trip, and a table read past its end there
  gives an arbitrary entry: no trip reaches those points.
  """
  memo: dict[RangeNode, np.ndarray] = {}
  for n in toposort((node,), lambda n: () if n.op == RangeOp.RANGE else n.args):
    if n.op == RangeOp.RANGE:
      memo[n] = np.asarray(env[n])
    elif is_const(n):
      memo[n] = np.asarray(n.attrs["value"], dtype=n.dtype.numpy())
    elif is_table(n):
      memo[n] = values(n)
    elif n.op == RangeOp.INDEX:
      memo[n] = memo[n.args[0]].take(memo[n.args[1]], mode="clip")
    else:
      memo[n] = np.asarray(_EVAL[ProgramOp(n.op)](*(memo[a] for a in n.args)))
  return memo[node]


# --- boxes ------------------------------------------------------------------------------------

type Box = tuple[int, tuple[tuple[RangeNode, int, int], ...]]
"""An affine write box: the position of its first point, and each axis with its stride and size, largest stride first."""


def box_of(nodes: Sequence[RangeNode]) -> tuple[tuple[RangeNode, ...], tuple[int, ...]]:
  """The free ranges of ``nodes`` in creation order and the shape of the box their bounds span."""
  free = tuple(sorted(frozenset().union(*map(ranges, nodes)), key=lambda r: r.attrs["id"]))
  return free, tuple(int(bounds(r)[1]) + 1 - int(bounds(r)[0]) for r in free)


def tabulate(nodes: Sequence[RangeNode], free: tuple[RangeNode, ...], shape: tuple[int, ...]) -> list[np.ndarray]:
  """Static ``nodes`` evaluated at every point of the box ``box_of`` gives as ``free`` and ``shape``."""
  grid = np.indices(shape, sparse=True) if shape else ()
  env = {r: g + int(bounds(r)[0]) for r, g in zip(free, grid, strict=True)}
  return [np.broadcast_to(evaluate(n, env), shape) for n in nodes]


def box_position(free: Sequence[RangeNode]) -> RangeNode:
  """A point's row-major position in the box of ``free``."""
  out: RangeNode = const(0)
  for r in free:
    lo, hi = bounds(r)
    out = out * int(hi - lo + 1) + (r - int(lo))
  return out


def affine_box(position: RangeNode, loops: Sequence[RangeNode]) -> Box | None:
  """``position`` as an invertible affine box over ``loops``, possibly reversed or gapped between its axes."""
  terms, offset = linear(position)
  if set(terms) != set(loops):
    return None
  span = 0
  axes: list[tuple[RangeNode, int, int]] = []
  # Of two axes with one stride, the one with a single step is the inner one.
  for rng, stride in sorted(terms.items(), key=lambda pair: (abs(pair[1]), length(domain_of(pair[0])) or 0)):
    size = length(domain_of(rng))
    if size is None or isinstance(domain_of(rng), Carried) and rng.args or abs(stride) <= span:
      return None
    span += abs(stride) * max(size - 1, 0)
    if stride < 0:
      offset += stride * (size - 1)
    axes.insert(0, (rng, stride, size))
  return offset, tuple(axes)


@overload
def box_coords(box: Box, at: int) -> dict[RangeNode, int] | None: ...
@overload
def box_coords(box: Box, at: RangeNode, memo: dict[RangeNode, RangeNode] | None = None) -> dict[RangeNode, RangeNode]: ...
def box_coords(box: Box, at: int | RangeNode, memo: dict[RangeNode, RangeNode] | None = None) -> dict[RangeNode, Any] | None:
  """The coordinates of the point ``box`` writes at position ``at``.

  An integer ``at`` gives integers, or ``None`` when no point is written there. An expression
  gives expressions, right wherever ``at`` is a written position.
  """
  offset, axes = box
  exact = isinstance(at, int)
  rest = at - offset if exact else simplify(alu(ProgramOp.MAXIMUM, at - offset, const(0)), memo)
  coords = {}
  for axis, stride, size in axes:
    coord, rest = rest // abs(stride), rest % abs(stride)
    if exact and not 0 <= coord < size:
      return None
    if not exact:
      # A larger stride need not be a multiple of the smaller axes' extents.
      coord = coord % size if size else const(0)
    coords[axis] = size - 1 - coord if stride < 0 else coord
  return coords if not exact or rest == 0 else None


# --- simplification ---------------------------------------------------------------------------


def _key(node: RangeNode) -> tuple:
  """A deterministic order on nodes for canonical sums: ranges by creation, then structure down to the buffers read."""
  if node.op == RangeOp.RANGE:
    return (0, node.attrs["id"])
  if node.op in STATEMENTS:
    node = buffer_of(node)
  attrs = next(((name, node.attrs[name]) for name in ("value", "name", "values", "kind") if name in node.attrs), ("", 0))
  return (1, node.op.value, attrs, tuple(map(_key, node.args)))


def linear(node: RangeNode) -> tuple[dict[RangeNode, int], int]:
  """``node`` as ``sum(coefficient * term) + constant`` over terms that are not sums or scalings."""
  if is_const(node):
    return {}, node.attrs["value"]
  op, args = node.op, node.args
  if op in (ProgramOp.ADD, ProgramOp.SUB):
    (ta, ca), (tb, cb) = linear(args[0]), linear(args[1])
    sign = 1 if op == ProgramOp.ADD else -1
    terms = dict(ta)
    for t, c in tb.items():
      terms[t] = terms.get(t, 0) + sign * c
    return {t: c for t, c in terms.items() if c}, ca + sign * cb
  if op == ProgramOp.NEG:
    terms, c = linear(args[0])
    return {t: -k for t, k in terms.items()}, -c
  if op == ProgramOp.MUL and (is_const(args[0]) or is_const(args[1])):
    scale, other = (args[0].attrs["value"], args[1]) if is_const(args[0]) else (args[1].attrs["value"], args[0])
    terms, c = linear(other)
    return {t: scale * k for t, k in terms.items() if scale * k}, scale * c
  return {node: 1}, 0


def stride(node: RangeNode, axis: RangeNode) -> int | None:
  """The exact affine stride along ``axis``, or ``None`` when an axis-dependent term is not affine."""
  terms, _ = linear(node)
  return None if any(axis in ranges(term) for term in terms if term is not axis) else terms.get(axis, 0)


def _end(node: RangeNode, last: bool) -> RangeNode | None:
  """The highest (``last``) or lowest value of ``node`` over its loops, in terms of values that no loop changes."""
  while free := ranges(node):
    terms, constant = linear(node)
    # A loop goes before the ones its own bound depends on.
    r = next((r for r in terms if r in free and not any(r in ranges(q) for q in (*free, *terms) if q is not r)), None)
    if r is None or isinstance(domain_of(r), Compressed):
      return None
    scale = terms.pop(r)
    node = combine(terms, constant)
    if (scale > 0) == last:
      node = node + scale * ((r.args[0] if r.args else const(length(domain_of(r)) or 0)) - 1)
  return node


def apart(a: RangeNode, b: RangeNode) -> bool:
  """Whether no entry that ``a`` reaches in its loops is one that ``b`` reaches in its own."""
  for low, high in ((a, b), (b, a)):
    below, above = _end(low, True), _end(high, False)
    if below is not None and above is not None and bounds(simplify(below - above))[1] < 0:
      return True
  return False


def combine(terms: Mapping[RangeNode, int], constant: int) -> RangeNode:
  """Build a canonical affine sum, terms in ``_key`` order and the constant last."""
  out: RangeNode | None = None
  for term in sorted(terms, key=_key):
    c = terms[term]
    piece = term if c == 1 else term * c
    out = piece if out is None else out + piece
  if out is None:
    return const(constant)
  return out + constant if constant else out


def _recombine(terms: dict[RangeNode, int]) -> tuple[dict[RangeNode, int], int]:
  """``(x // d) * d + x % d -> x``: fold each matching quotient and remainder pair back into ``x``."""
  extra = 0
  for rem in [t for t in terms if t.op == ProgramOp.MOD and _divisor(t) is not None]:
    x, d, c = rem.args[0], _divisor(rem), terms[rem]
    assert d is not None
    quotient = RangeNode(ProgramOp.DIV, rem.args, dtype=rem.dtype)
    if terms.get(quotient) == c * d:
      del terms[rem], terms[quotient]
      inner, k = linear(x)
      for t, ct in inner.items():
        terms[t] = terms.get(t, 0) + c * ct
      extra += c * k
  return {t: c for t, c in terms.items() if c}, extra


def _canonical(node: RangeNode) -> RangeNode | None:
  terms, c = linear(node)
  terms, extra = _recombine(dict(terms))
  return combine(terms, c + extra)


def _divandmod(node: RangeNode) -> RangeNode | None:
  d = _divisor(node)
  x = node.args[0]
  if d is None:
    return None
  is_div = node.op == ProgramOp.DIV
  if d == 1:
    return x if is_div else const(0)
  if bounds(x)[0] < 0:
    return None
  if bounds(x)[1] < d:
    return const(0) if is_div else x
  if is_div and x.op == ProgramOp.DIV and (inner := _divisor(x)) is not None:
    return x.args[0] // (inner * d)
  terms, c = linear(x)
  g = reduce(math.gcd, terms.values(), math.gcd(d, c))
  if g > 1:
    reduced = combine({t: k // g for t, k in terms.items()}, c // g)
    return reduced // (d // g) if is_div else (reduced % (d // g)) * g
  moved = {t: k // d for t, k in terms.items() if k % d == 0}
  if not moved and c < d:
    return None
  rest = combine({t: k for t, k in terms.items() if t not in moved}, c % d)
  if bounds(rest)[0] < 0:
    return None
  return combine(moved, c // d) + rest // d if is_div else rest % d


def _floored(node: RangeNode) -> RangeNode | None:
  """Division that rounds down is C's where the dividend cannot be negative."""
  if _divisor(node) is None or bounds(node.args[0])[0] < 0:
    return None
  return alu(ProgramOp.DIV if node.op == ProgramOp.FLOORDIV else ProgramOp.MOD, *node.args)


def _promised(node: RangeNode) -> RangeNode | None:
  """A cast that promises bounds its operand now has by itself."""
  (low, high), (a, b) = bounds(node), bounds(node.args[0])
  return node.args[0] if node.args[0].dtype == node.dtype and low <= a and b <= high else None


def _pinned(node: RangeNode) -> RangeNode | None:
  lo, hi = bounds(node)
  if lo != hi or not math.isfinite(lo):
    return None
  return const(lo, node.dtype)


def _select(node: RangeNode) -> RangeNode | None:
  cond, a, b = node.args
  if is_const(cond):
    return a if cond.attrs["value"] else b
  if a.op == RangeOp.INDEX and b.op == RangeOp.INDEX and a.args[0] is b.args[0]:
    return index(a.args[0], alu(ProgramOp.SELECT, cond, a.args[1], b.args[1]))
  if node.attrs.get("support") and a.op == ProgramOp.SELECT and a.args[0] is cond:
    return a  # which has to stay, unlike a select that only states a support
  yes = a.args[1] if a.op == ProgramOp.SELECT and a.args[0] is cond else a
  no = b.args[2] if b.op == ProgramOp.SELECT and b.args[0] is cond else b
  if (yes, no) != (a, b):
    return RangeNode(node.op, (cond, yes, no), node.attrs, dtype=node.dtype)
  if node.dtype == dtypes.int64 and a is not b:  # what both positions share stays outside, where its strides show
    (left, p), (right, q) = linear(a), linear(b)
    if shared := {t: k for t, k in left.items() if right.get(t) == k}:
      rest = [combine({t: k for t, k in terms.items() if t not in shared}, c) for terms, c in ((left, p), (right, q))]
      return combine(shared, 0) + alu(ProgramOp.SELECT, cond, *rest)
  return a if a is b else None


def _extremum(node: RangeNode) -> RangeNode | None:
  (a0, a1), (b0, b1) = map(bounds, node.args)
  first = a1 <= b0 if node.op == ProgramOp.MINIMUM else b1 <= a0
  second = b1 <= a0 if node.op == ProgramOp.MINIMUM else a1 <= b0
  return node.args[0] if first else node.args[1] if second else None


def _logic(node: RangeNode) -> RangeNode | None:
  a, b = node.args
  neutral = 1 if node.op == ProgramOp.AND else 0
  return b if is_const(a) and a.attrs["value"] == neutral else a if is_const(b) and b.attrs["value"] == neutral else None


def flat(coords: Sequence[RangeNode], shape: Sequence[int]) -> RangeNode:
  """The row-major position of ``coords`` in ``shape``."""
  out: RangeNode = const(0)
  for coord, n in zip(coords, shape, strict=True):
    out = out * n + coord
  return out


def unflat(position: RangeNode, shape: Sequence[int]) -> tuple[RangeNode, ...]:
  """The coordinates of a row-major ``position`` in ``shape``."""
  if math.prod(shape) == 0:
    return tuple(const(0) for _ in shape)
  coords = []
  stride = math.prod(shape)
  for n in shape:
    stride //= n
    coords.append((position // stride) % n)
  return tuple(coords)


def from_box(data: np.ndarray, free: tuple[RangeNode, ...]) -> RangeNode:
  """An exact affine box, a tiled map with recursively compressed inner maps, or a compact table."""
  if not free:
    return _from_box(data, free)
  known = _BOXES.setdefault(free[0], {})
  key = (data.tobytes(), data.shape, data.dtype.str, free[1:])
  if (ref := known.get(key)) is not None and (out := ref()) is not None:
    return out
  out = _from_box(data, free)
  known[key] = weakref.ref(out)
  return out


def source_map(chosen: np.ndarray, present: np.ndarray, free: tuple[RangeNode, ...]) -> RangeNode:
  """The source each target reads: ``chosen`` where ``present``, and elsewhere any valid one, since a mask discards its value."""
  chosen = np.where(present, chosen, chosen[present].min() if present.any() else 0)
  if present.any() and not present.all():
    for axis in range(chosen.ndim):
      along = chosen.max(axis=axis, keepdims=True)
      if ((along == chosen) | ~present).all():
        return from_box(along.squeeze(axis), free[:axis] + free[axis + 1 :])
  return from_box(chosen, free)


def combine_value(kind: str, start: RangeNode | None, value: RangeNode) -> RangeNode:
  """One source combined into ``start`` by a scatter or reduction of kind ``kind``; ``set`` overwrites it."""
  if start is None or kind == "set":
    return value
  return alu(REDUCTIONS[kind], start, value)


def _from_box(data: np.ndarray, free: tuple[RangeNode, ...]) -> RangeNode:
  if data.dtype == bool:
    if data.all() or not data.any():
      return const(bool(data.all()), dtypes.bool_)
  elif (amap := affine(data)) is not None:
    base, strides = amap
    return combine(
      {r: s for r, s in zip(free, strides, strict=True) if s}, base - sum(s * int(bounds(r)[0]) for r, s in zip(free, strides, strict=True))
    )
  for axis, r in enumerate(free):
    if data.shape[axis] < 2:
      continue
    along = np.moveaxis(data, axis, 0)
    base = along[0]
    step = along[1].astype(np.int64) - base
    predicted = base + np.arange(len(along)).reshape((-1,) + (1,) * base.ndim) * step
    if np.array_equal(along, predicted) and (data.dtype != bool or not step.any()):
      inner = free[:axis] + free[axis + 1 :]
      value = from_box(base, inner)
      return value if not step.any() else value + (r - int(bounds(r)[0])) * from_box(step, inner)
  if data.ndim == 1:
    return _tiled(data, free[0] - int(bounds(free[0])[0]))
  if data.ndim == 2 and data.size:
    grid = np.arange(data.shape[1])
    present = data != 0
    stop = np.where(present, grid + 1, 0).max(axis=1)
    first = np.where(present, grid, data.shape[1]).min(axis=1)
    width = int((stop - first).max())
    start = stop - width
    if width > 0 and (start >= 0).all():
      base = data[np.arange(len(data)), start]
      step = data[np.arange(len(data)), start + 1].astype(np.int64) - base if width > 1 else np.zeros(len(data), dtype=np.int64)
      hit = (grid >= start[:, None]) & (grid < stop[:, None])
      predicted = np.where(hit, base[:, None] + (grid - start[:, None]) * step[:, None], 0)
      if np.array_equal(data, hit if data.dtype == bool else predicted):
        row, col = free
        col = col - int(bounds(col)[0])
        lo = from_box(start, (row,))
        mask = alu(ProgramOp.AND, col >= lo, col < lo + width)
        if data.dtype == bool:
          return mask
        value = from_box(base, (row,)) + (col - lo) * from_box(step, (row,))
        return alu(ProgramOp.SELECT, mask, value, const(0))
  return index(table(np.ascontiguousarray(data).reshape(-1)), simplify(box_position(free)))


def _tiled(data: np.ndarray, at: RangeNode) -> RangeNode:
  """Compress a table on its own domain before composing it with ``at``."""
  at = simplify(at)
  if data.dtype == bool:
    if data.all() or not data.any():
      return const(bool(data.all()), dtypes.bool_)
  elif (amap := affine(data)) is not None:
    base, (stride,) = amap
    return at * stride + base
  size = data.size
  widths = sorted({d for k in range(1, math.isqrt(size) + 1) if size % k == 0 for d in (k, size // k)} - {size})
  for width in widths:
    rows = data.reshape(-1, width).astype(np.int64)
    step = int(rows[1, 0]) - int(rows[0, 0])
    if (
      (size >= 32 or len(rows) >= 3 or step == 0)
      and (data.dtype != bool or step == 0)
      and np.array_equal(rows, rows[0] + np.arange(len(rows))[:, None] * step)
    ):
      value = _tiled(data[:width], at % width)
      return value if not step else value + (at // width) * step
  return index(table(data), at)


def fold_table(node: RangeNode) -> RangeNode | None:
  """Compress static table reads and affine compositions on the box of their ranges.

  A table never grows. On larger boxes, up to 65,536 points, a position or a condition folds when it is affine or needs a
  smaller table. Other dtypes use exact bit palettes, preserving signed zeros and NaN payloads without floating-point arithmetic.
  """
  if node.dtype not in (dtypes.int64, dtypes.bool_) and not _table_read(node) or node.op in (RangeOp.CONST, RangeOp.RANGE):
    return None
  if _table_read(node) and node.dtype in (dtypes.int64, dtypes.bool_):
    tiled = _tiled(values(node.args[0]), node.args[1])
    if tiled is not node:
      return tiled
  is_static, longest = _facts(node)
  if not is_static:
    return None
  free = ranges(node)
  if not longest and (node.dtype != dtypes.int64 or node.op not in _SCALARS or all(t.op == RangeOp.RANGE for t in linear(node)[0])):
    return None
  if not free:
    return const(evaluate(node, {}).item(), node.dtype)
  ordered, shape = box_of((node,))
  n = math.prod(shape)
  if n > max(longest, WORK_LIMIT) or n > longest and node.dtype not in (dtypes.int64, dtypes.bool_):
    return None
  (data,) = tabulate((node,), ordered, shape)
  if node.dtype not in (dtypes.int64, dtypes.bool_):
    bits = np.ascontiguousarray(data).view(f"u{data.dtype.itemsize}")
    unique, inverse = np.unique(bits, return_inverse=True)
    if len(unique) >= data.size:
      return None
    return index(table(unique.view(data.dtype)), from_box(inverse.reshape(shape).astype(np.int64), ordered))
  out = from_box(data, ordered)
  affine_position = node.dtype == dtypes.int64 and affine(data) is not None
  return out if n <= longest or affine_position or _facts(out)[1] < longest else None


def _rule(op: object, predicate: Callable[[RangeNode], bool], rule: Callable[[RangeNode], RangeNode | None]) -> Pattern[RangeNode]:
  """A pattern whose ``rule`` declines with ``None``; the matcher expects the node itself."""
  return Pattern(op, predicate, lambda n: n if (out := rule(n)) is None else out)


_SCALARS = (ProgramOp.ADD, ProgramOp.SUB, ProgramOp.MUL, ProgramOp.NEG)
SIMPLIFY: PatternMatcher[RangeNode] = PatternMatcher(
  [
    _rule(None, lambda n: n.op not in (RangeOp.CONST, RangeOp.RANGE) and not n.dtype.is_floating, _pinned),
    _rule(None, lambda n: True, fold_table),
    *(_rule(op, lambda n: n.dtype == dtypes.int64, _canonical) for op in _SCALARS),
    *(_rule(op, lambda n: n.dtype == dtypes.int64, _divandmod) for op in (ProgramOp.DIV, ProgramOp.MOD)),
    *(_rule(op, lambda n: n.dtype == dtypes.int64, _floored) for op in (ProgramOp.FLOORDIV, ProgramOp.FLOORMOD)),
    _rule(ProgramOp.CAST, lambda n: "bounds" in n.attrs, _promised),
    *(_rule(op, lambda n: not n.dtype.is_floating, _extremum) for op in (ProgramOp.MINIMUM, ProgramOp.MAXIMUM)),
    *(_rule(op, lambda n: True, _logic) for op in (ProgramOp.AND, ProgramOp.OR)),
    _rule(ProgramOp.SELECT, lambda n: True, _select),
  ]
)


def rebuild(node: RangeNode, args: tuple[RangeNode, ...]) -> RangeNode:
  # An absent sparse entry adds nothing, while a zero chosen at run time still adds its sign.
  attrs = node.attrs
  if node.op == ProgramOp.ADD and node.dtype.is_floating:
    for old, a, b in ((node.args[0], args[0], args[1]), (node.args[1], args[1], args[0])):
      if old.op == ProgramOp.SELECT and is_const(a) and a.attrs["value"] == 0:
        if old.attrs.get("absent"):
          return b
        if not static(old.args[0]):
          attrs = {**attrs, "strict": True}
  return RangeNode(node.op, args, attrs, dtype=node.dtype)


def replace_ranges(
  node: RangeNode, mapping: Mapping[RangeNode, RangeNode], *, memo: dict[RangeNode, RangeNode] | None = None, prune_selects: bool = False
) -> RangeNode:
  """Replace nodes, keeping producer stores bound.

  A memo simplifies changed nodes. For constant reads, prune selects on a range replaced by a literal before visiting their branches.
  """
  if not mapping:
    return node

  def below(n: RangeNode) -> tuple[RangeNode, ...]:
    if n.op == RangeOp.STORE and n is not node:
      return ()
    if prune_selects and n.op == ProgramOp.SELECT and not n.attrs:
      cond, yes, no = n.args
      if cond.op == ProgramOp.LT and cond not in mapping:
        left, right = cond.args
        if left.op == RangeOp.RANGE and (value := mapping.get(left)) is not None and is_const(value) and is_const(right) and right not in mapping:
          return (yes if value.attrs["value"] < right.attrs["value"] else no,)
    if memo is not None:
      if n.op == ProgramOp.SELECT and (cond := mapping.get(n.args[0])) is not None and is_const(cond):
        return (n.args[1 if cond.attrs["value"] else 2],)
      if n.op in (RangeOp.INDEX, RangeOp.STORE):
        return n.args[1:]
    return n.args

  moved = dict(mapping)
  for n in toposort((node,), below, done=moved):
    children = below(n)
    if n.op == RangeOp.STORE and n is not node:
      moved[n] = n
    elif n.op == ProgramOp.SELECT and len(children) == 1:
      moved[n] = moved[children[0]]
    else:
      args = tuple(moved[a] for a in children)
      if memo is not None and n.op in (RangeOp.INDEX, RangeOp.STORE):
        args = (n.args[0], *args)
      result = n if args == n.args else rebuild(n, args)
      moved[n] = simplify(result, memo) if memo is not None and result is not n else result
  return moved[node]


def specialize(node: RangeNode, facts: Mapping[RangeNode, RangeNode], *, memo: dict[RangeNode, RangeNode] | None = None) -> RangeNode:
  """Substitute the facts of a branch or interval and simplify up to reads of named values."""
  return replace_ranges(node, facts, memo={} if memo is None else memo)


def intervals(axis: RangeNode, conditions: Sequence[RangeNode], size: int, limit: int) -> list[tuple[int, int, dict[RangeNode, RangeNode]]]:
  """Find runs with fixed predicate values, within the caller's budget for copying the body."""
  if not size:
    return []
  cuts = {0, size}
  labels: dict[RangeNode, int | np.ndarray] = {}
  for cond in conditions:
    if cond.op == ProgramOp.LT and cond.args[0] is axis and is_const(cond.args[1]):
      label = int(cond.args[1].attrs["value"])
      changes = {label} if 0 < label < size else set()
    else:
      (label,) = tabulate((cond,), (axis,), (size,))
      changes = set((np.flatnonzero(label[1:] != label[:-1]) + 1).tolist())
    if len(cuts | changes) <= limit + 1:
      labels[cond] = label
      cuts.update(changes)
  return [
    (start, stop, {cond: const(start < label if isinstance(label, int) else bool(label[start]), dtypes.bool_) for cond, label in labels.items()})
    for start, stop in pairwise(sorted(cuts))
  ]


def substitute(node: RangeNode, mapping: Mapping[RangeNode, RangeNode], *, memo: dict[RangeNode, RangeNode] | None = None) -> RangeNode:
  """Replace nodes in a scalar expression, then simplify."""
  return simplify(replace_ranges(node, mapping), memo)


def simplify(node: RangeNode, memo: dict[RangeNode, RangeNode] | None = None) -> RangeNode:
  """Apply the rules until none fires below ``node``, up to the statements whose results it reads."""
  return rewrite(node, SIMPLIFY, rebuild=rebuild, revisit=True, memo=memo, leaf=lambda n: n.op in STATEMENTS)
