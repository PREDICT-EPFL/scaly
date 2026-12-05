"""Schedule rolled Range IR axes for vector and scalar execution on one target."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from collections import Counter
from dataclasses import dataclass, replace
from functools import cache
import math
from typing import Literal

from ...ad.rules import ELEMENTWISE
from ...ir.range import (
  AxisType,
  Carried,
  Compressed,
  Dense,
  Mapped,
  RangeGraph,
  RangeNode,
  RangeOp,
  SparseSlot,
  const,
  domain_of,
  index,
  length,
  param,
  range_,
  toposort,
)
from ...ir.program import ProgramOp
from ...utils.names import NameScope
from .symbolic import bounds, combine, flat, is_const, linear, ranges, simplify, static, stride, substitute

_COSTLY = frozenset({ProgramOp.DIV}) | frozenset(row.program for row in ELEMENTWISE.values() if row.expensive)


def _expensive(n: RangeNode) -> bool:
  return n.op == RangeOp.REDUCE or n.dtype.is_floating and n.op in _COSTLY


@dataclass(frozen=True, slots=True)
class ScheduleTarget:
  """What the scheduler targets.

  ``vector_width`` is the SIMD width in lanes, ``"auto"`` to let the C compiler's target choose it.
  ``vector_libm`` names the vector math library C may call. ``frame_budget`` is the stack, in bytes,
  that private buffers may take. ``scalarize_budget`` caps the scalar operations a scalarized nest
  and stores a graph may write out, and ``unroll_budget`` the arithmetic and result stores of a static carried loop.
  """

  vector_width: Literal["auto", 1, 2, 4, 8] = 1
  vector_libm: str = "none"
  frame_budget: int = 65536
  scalarize_budget: int = 4096
  unroll_budget: int = 256

  @property
  def width(self) -> int:
    """Width for static scheduling decisions. Auto vector loops use the C target's lane count."""
    return 4 if self.vector_width == "auto" else self.vector_width


def _local_args(node: RangeNode) -> tuple[RangeNode, ...]:
  return node.args[1:] if node.op == RangeOp.INDEX else node.args


def _product(value: RangeNode) -> tuple[RangeNode, RangeNode] | None:
  if (
    value.op == RangeOp.REDUCE
    and value.dtype.is_floating
    and value.attrs["kind"] == "add"
    and len(value.args) == 3
    and isinstance(domain_of(value.args[2]), Dense)
    and value.args[1].op == ProgramOp.MUL
  ):
    a, b = value.args[1].args
    if a.op == b.op == RangeOp.INDEX:
      return a, b
  return None


def _store_product(value: RangeNode) -> tuple[RangeNode, tuple[RangeNode, RangeNode]] | None:
  for n in toposort((value,), lambda a: () if a.op == RangeOp.REDUCE else _local_args(a)):
    if (operands := _product(n)) is not None:
      return n, operands
  return None


def _owner(n: RangeNode) -> RangeNode:
  while n.op == RangeOp.STORE:
    n = n.args[0]
  return n


def _nested(attrs, visit, active: bool, strides: tuple[int, ...] = ()) -> None:
  outer_vector = "range" in attrs and attrs["range"].attrs["axis_type"] == AxisType.VECTOR
  for key in ("body", "cond"):
    if attrs.get(key) is not None:
      attrs[key] = visit(attrs[key], active or outer_vector, strides if key == "body" else ())
  if "branches" in attrs:
    attrs["branches"] = tuple(visit(g, active, ()) for g in attrs["branches"])


def schedule(stores: RangeGraph, target: ScheduleTarget, *, names: NameScope, templates: Callable[[str], RangeGraph] | None = None) -> RangeGraph:
  """``stores`` with each range given the axis type ``target`` favours."""

  def children(n: RangeNode) -> tuple[RangeNode, ...]:
    graphs = (*n.attrs.get("branches", ()), *(n.attrs[key] for key in ("body", "cond") if n.attrs.get(key) is not None))
    return (*n.args, *(a for g in graphs for a in (*g.hoisted, *g.stores)), *((n.attrs["range"],) if "range" in n.attrs else ()))

  uid = max((n.attrs["id"] for n in toposort((*stores.hoisted, *stores.stores), children) if n.op == RangeOp.RANGE), default=-1)

  def fresh(size: int) -> RangeNode:
    nonlocal uid
    uid += 1
    return range_(uid, Dense(size))

  def materialize(
    value: RangeNode, axes: Sequence[RangeNode], coords: Sequence[RangeNode], name: str, attrs: dict[str, object] | None = None
  ) -> RangeNode:
    sizes = [length(domain_of(r)) or 0 for r in axes]
    buf = param(names.allocate(name), math.prod(sizes), value.dtype, "private")
    at = simplify(flat(axes, sizes))
    written = RangeNode(RangeOp.STORE, (buf, at, value, *axes), attrs, dtype=value.dtype)
    return index(written, at if coords is axes else simplify(flat(coords, sizes)))

  @cache
  def graph(g: RangeGraph, active: bool, *, prepare: bool) -> RangeGraph:
    roots = run((*g.hoisted, *g.stores), active, prepare)
    return replace(g, hoisted=tuple(roots[: len(g.hoisted)]), stores=tuple(roots[len(g.hoisted) :]))

  @cache
  def translate(a: RangeNode, b: RangeNode, axis: RangeNode) -> RangeNode | None:
    if a is b:
      return a
    if a.dtype == axis.dtype:
      (ta, ca), (tb, cb) = linear(a), linear(b)
      if ta == tb:
        return simplify(a + axis * (cb - ca))
    if a.op != b.op or a.attrs != b.attrs or a.op in (RangeOp.CONST, RangeOp.STORE, RangeOp.PARAM, RangeOp.REDUCE):
      return None
    moved = []
    for x, y in zip(a.args, b.args, strict=True):
      value = translate(x, y, axis)
      if value is None:
        return None
      moved.append(value)
    return RangeNode(a.op, tuple(moved), a.attrs, dtype=a.dtype)

  def split(n: RangeNode) -> RangeNode:
    dest, position, value, *loops = n.args
    scalar = toposort((position, value), lambda a: () if a.op == RangeOp.STORE else a.args)
    for r in loops:
      size = length(domain_of(r))
      if not isinstance(domain_of(r), Dense) or not size:
        continue
      divisors = [
        a.args[1].attrs["value"]
        for a in scalar
        if a.op in (ProgramOp.DIV, ProgramOp.MOD) and a.args[0] is r and is_const(a.args[1]) and 1 < a.args[1].attrs["value"] < size
      ]
      width = math.lcm(*divisors)
      if not divisors or width >= size or size % width:
        continue
      vector = r.attrs["axis_type"] == AxisType.VECTOR
      if vector and width < target.width and value.op == RangeOp.INDEX:
        continue
      outer, inner = fresh(size // width), fresh(width)
      if vector and (width >= target.width or target.vector_width == "auto"):
        inner = RangeNode(inner.op, inner.args, {**r.attrs, "id": inner.attrs["id"], "domain": domain_of(inner)}, dtype=inner.dtype)
      mapping = {r: outer * width + inner}
      moved = RangeNode(
        n.op,
        (dest, substitute(position, mapping), substitute(value, mapping), *(a for q in loops for a in ((outer, inner) if q is r else (q,)))),
        n.attrs,
        dtype=n.dtype,
      )
      return split(moved)
    return n

  def place_invariants(n: RangeNode) -> RangeNode:
    if not any(map(_expensive, toposort(n.args[1:3], _local_args))):
      return n
    # Splitting a flat coordinate can expose invariance that range propagation could not see.
    dest, position, value, *loops = split(n).args
    costly = set()
    for a in toposort((position, value), _local_args):
      if _expensive(a) or a.dtype.is_floating and any(b in costly for b in _local_args(a)):
        costly.add(a)

    pending = [(a, tuple(loops)) for a in (position, value)]
    seen = set()
    placements: dict[RangeNode, tuple[RangeNode, ...]] = {}
    while pending:
      a, enclosing = pending.pop()
      if (a, enclosing) in seen:
        continue
      seen.add((a, enclosing))
      if a in costly:
        free = ranges(a)
        needed = tuple(r for r in enclosing if r in free)
        if (
          needed
          and len(needed) == len(free)
          and any(r not in free and length(domain_of(r)) != 1 for r in enclosing[: enclosing.index(needed[-1])])
          and all(isinstance(d := domain_of(r), Dense) and d.length > 0 for r in enclosing)
        ):
          placements.setdefault(a, needed)
          enclosing = needed
      if a.op == RangeOp.REDUCE:
        start, body, *axes = a.args
        pending.extend(((start, enclosing), (body, (*enclosing, *axes))))
      else:
        pending.extend((arg, enclosing) for arg in _local_args(a))
    if not placements:
      return n

    placed: dict[RangeNode, RangeNode] = {}
    for a in toposort(placements, _local_args):
      if a not in placements:
        continue
      axes = placements[a]
      copied = [fresh(r.attrs["domain"].length) for r in axes]
      moved = substitute(substitute(a, placed), dict(zip(axes, copied, strict=True)))
      placed[a] = materialize(moved, copied, axes, "t_invariant")
    return RangeNode(n.op, (dest, substitute(position, placed), substitute(value, placed), *loops), n.attrs, dtype=n.dtype)

  def run(roots: Sequence[RangeNode], active: bool, prepare: bool) -> list[RangeNode]:
    order = toposort(roots)
    uses = Counter(a for n in order for a in n.args)
    regions = {a for n in order if n.op in (RangeOp.SPARSE_CONTRACT, RangeOp.SCATTER_ADD) for a in n.args}
    names.occupied.update(n.attrs["name"] for n in order if n.op == RangeOp.PARAM)
    rewritten = {}
    for n in order:
      args, attrs = tuple(rewritten[a] for a in n.args), dict(n.attrs)
      if n.op in (RangeOp.CALL, RangeOp.CARRIED_LOOP):
        _nested(attrs, lambda g, vector, _: graph(g, vector, prepare=prepare), active)
      result = RangeNode(n.op, args, attrs, dtype=n.dtype)
      if prepare:
        rewritten[n] = place_invariants(result) if n.op == RangeOp.STORE and n not in regions else result
        continue
      if n.op == RangeOp.STORE:
        result = split(result)
        previous = result.args[0]
        if (
          len(result.args) == 4
          and previous.op == RangeOp.STORE
          and len(previous.args) == 4
          and uses[n.args[0]] == 1
          and n.args[0] not in roots
          and domain_of(previous.args[3]) == domain_of(result.args[3])
        ):
          a, b = previous.args[3], result.args[3]
          size = length(domain_of(a))
          at = substitute(result.args[1], {b: a})
          if size is not None and stride(previous.args[1], a) == stride(at, a) == 1 and simplify(at - previous.args[1]) is const(size):
            axis = fresh(2)
            value = translate(previous.args[2], substitute(result.args[2], {b: a}), axis)
            if value is not None:
              result = RangeNode(n.op, (previous.args[0], simplify(previous.args[1] + axis * size), value, axis, a), n.attrs, dtype=n.dtype)
      rewritten[n] = contraction(result, active) if n.op == RangeOp.STORE and n not in regions else result
    return [rewritten[n] for n in roots]

  def copy(read: RangeNode, loops: Sequence[RangeNode], contiguous: RangeNode) -> RangeNode:
    axes = [r for r in loops if r in ranges(read.args[1]) and r is not contiguous] + [contiguous]
    mapping = {
      r: RangeNode(r.op, r.args, {**r.attrs, "axis_type": AxisType.LOOP}, dtype=r.dtype) for r in axes if r.attrs["axis_type"] == AxisType.REDUCE
    }
    return materialize(substitute(read, mapping), [mapping.get(r, r) for r in axes], axes, "t_transpose")

  def contraction(n: RangeNode, active: bool) -> RangeNode:
    dest, position, value, *loops = n.args
    product = _store_product(value)
    if product is None or not loops or any(not isinstance(domain_of(r), Dense) for r in loops):
      return n
    reduction, operands = product
    k = reduction.args[2]
    if k.attrs["axis_type"] != AxisType.REDUCE:
      return n
    row = loops[-1]
    vectors = [r for r in loops if r.attrs["axis_type"] == AxisType.VECTOR]
    candidates = vectors if not active else [row] if (length(domain_of(row)) or 0) >= target.width else []
    j = _outer_axis(n, reduction, operands, candidates)
    attrs = dict(n.attrs)
    term = reduction
    if not active and (j is not None or not vectors):
      contiguous = k if j is None else j
      replacements = {}
      for read in operands:
        at = read.args[1]
        reuse = math.prod(length(domain_of(r)) or 0 for r in loops if r is not j and stride(at, r) == 0)
        if reuse >= 4 and abs(stride(at, contiguous) or 0) > 1 and ranges(at) <= set((*loops, k)):
          replacements[read] = copy(read, (*loops, k), contiguous)
      if replacements:
        term = substitute(reduction, replacements)
    if j is not None:
      attrs["outer_reduction"] = True
      if value is reduction:
        return RangeNode(n.op, (dest, position, term, *loops), attrs, dtype=n.dtype)
      value = substitute(value, {reduction: materialize(term, loops, loops, "t_product", attrs)})
      return RangeNode(n.op, (dest, position, value, *loops), n.attrs, dtype=n.dtype)
    elif _block_rows(operands, k, row) and row.attrs["axis_type"] == AxisType.LOOP and stride(position, row) == 1:
      attrs["output_batch"] = 4
      if value is not reduction:
        attrs["reduction_axis"] = k.attrs["id"]
    if term is not reduction:
      value = substitute(value, {reduction: term})
    return RangeNode(n.op, (dest, position, value, *loops), attrs, dtype=n.dtype)

  prepared = graph(stores, False, prepare=True)
  return graph(_vectorize(prepared, target, templates), False, prepare=False)


def _outer_reduction(operands: tuple[RangeNode, RangeNode], k: RangeNode, j: RangeNode) -> bool:
  a, b = operands
  # A self-product reuses a transposed tile across rows.
  return any(abs(stride(read.args[1], k) or 0) > 1 for read in operands) or (
    a.args[0] is b.args[0] and any(stride(x.args[1], j) == 0 and abs(stride(y.args[1], j) or 0) > 1 for x, y in (operands, operands[::-1]))
  )


def _outer_axis(store: RangeNode, reduction: RangeNode, operands: tuple[RangeNode, RangeNode], candidates: Sequence[RangeNode]) -> RangeNode | None:
  for r in candidates:
    if r in ranges(reduction) and stride(store.args[1], r) == 1 and _outer_reduction(operands, reduction.args[2], r):
      if not any(a.op == RangeOp.INDEX and _owner(a.args[0]) is _owner(store.args[0]) for a in toposort((reduction,), _local_args)):
        return r
  return None


def _block_rows(operands: tuple[RangeNode, RangeNode], k: RangeNode, row: RangeNode) -> bool:
  return (
    (length(domain_of(row)) or 0) >= 4
    and (length(domain_of(k)) or 0) >= 8
    and k.attrs["axis_type"] == AxisType.REDUCE
    and sum(stride(read.args[1], row) == 0 for read in operands) == 1
  )


def _vectorize(stores: RangeGraph, target: ScheduleTarget, templates: Callable[[str], RangeGraph] | None) -> RangeGraph:
  if target.vector_width == 1:
    return stores
  width = target.width
  mapped_width = 2 if target.vector_width == "auto" else width

  @cache
  def graph(g: RangeGraph, active: bool = False, input_strides: tuple[int, ...] = ()) -> RangeGraph:
    roots = run((*g.hoisted, *g.stores), active, dict(zip(g.inputs, input_strides)) if input_strides else {})
    return replace(g, hoisted=tuple(roots[: len(g.hoisted)]), stores=tuple(roots[len(g.hoisted) :]))

  @cache
  def blendable(condition: RangeNode) -> bool:
    predicates = toposort((condition,), lambda n: tuple(a for a in n.args if a.dtype.is_bool) if isinstance(n.op, ProgramOp) else ())
    return any(
      n.op == RangeOp.INDEX
      and n.args[0].op == RangeOp.PARAM
      and n.args[0].attrs["kind"] == "input"
      or isinstance(n.op, ProgramOp)
      and any(a.dtype.is_floating for a in n.args)
      for n in predicates
    )

  def constant_predicate(node: RangeNode) -> bool:
    return all(
      isinstance(n.op, ProgramOp) or n.op == RangeOp.CONST or n.op == RangeOp.INDEX and n.args[0].op == RangeOp.CONST for n in local(node)
    ) and static(node)

  @cache
  def eligible(value: RangeNode) -> bool:
    pending, seen = [(value, False)], set()
    while pending:
      n, predicate = pending.pop()
      if (n, predicate) in seen:
        continue
      seen.add((n, predicate))
      if (
        n.op in (RangeOp.CARRIED_LOOP, RangeOp.SCATTER_ADD, RangeOp.SPARSE_CONTRACT)
        or n.op == RangeOp.CALL
        and not n.attrs.get("pure")
        or n.dtype.is_floating
        and n.dtype != value.dtype
        or n.op == ProgramOp.CAST
        and n.dtype.is_floating
        or not n.dtype.is_floating
        and not predicate
        and any(a.dtype.is_floating for a in n.args)
        and not constant_predicate(n)
        or n.op == RangeOp.REDUCE
        and n.attrs["kind"] in {"max", "min"}
      ):
        return False
      if n.op == ProgramOp.SELECT and n.dtype.is_floating:
        condition = n.args[0]
        predicate = blendable(condition)
        if not predicate and not constant_predicate(condition):
          return False
        pending.append((condition, predicate and isinstance(condition.op, ProgramOp)))
        pending.extend((a, False) for a in n.args[1:])
      else:
        pending.extend((a, predicate and a.dtype.is_bool and isinstance(a.op, ProgramOp)) for a in _local_args(n))
    return value.dtype.is_floating

  def independent(store: RangeNode, r: RangeNode) -> bool:
    position, loops = store.args[1], store.args[3:]
    if any(n.op == RangeOp.INDEX and _owner(n.args[0]) is _owner(store.args[0]) and n.args[1] is not position for n in local(store.args[2])):
      return False
    step = stride(position, r)
    if step is None or step <= 0:
      return False
    at = loops.index(r)
    residual = substitute(position, {a: const(0) for a in loops[: at + 1]})
    low, high = bounds(residual)
    span = length(domain_of(r))
    return high - low < step or (
      step == 1 and span is not None and all((s := stride(position, a)) is not None and s % span == 0 for a in loops[at + 1 :])
    )

  @cache
  def local(value: RangeNode) -> list[RangeNode]:
    return toposort((value,), _local_args)

  def choose(n: RangeNode, candidates: list[RangeNode]) -> RangeNode | None:
    _, position, value, *loops = n.args
    contiguous = next((r for r in candidates if stride(position, r) == 1), None)
    product = _store_product(value)
    reduction, operands = product if product is not None else (value, None)
    if operands is not None and contiguous is not None and operands[0].args[0] is operands[1].args[0]:
      return contiguous
    for inner in local(value):
      reads = _product(inner)
      if reads is None:
        continue
      k = inner.args[2]
      for r in candidates:
        if r is loops[-1]:
          continue
        if any(
          stride(shared.args[1], r) == 0
          and (stride(data.args[1], r) or 0) > 0
          and stride(data.args[1], k) == 1
          and (stride(shared.args[1], k) == 1 or (length(domain_of(r)) or 0) > (length(domain_of(loops[-1])) or 0))
          for data, shared in (reads, reads[::-1])
        ):
          return r
    if operands is not None and contiguous is not None and _outer_reduction(operands, reduction.args[2], contiguous):
      return contiguous
    if operands is not None and _block_rows(operands, reduction.args[2], loops[-1]):
      candidates = [r for r in candidates if r is not loops[-1]]
      if contiguous is loops[-1]:
        contiguous = None
    if contiguous is not None:
      return contiguous
    reads = [a.args[1] for a in local(value) if a.op == RangeOp.INDEX]
    return next((r for r in reversed(candidates) if any(stride(at, r) == 1 for at in reads)), candidates[-1] if candidates else None)

  def mapped(attrs) -> bool:
    g = attrs["body"]
    nodes = toposort((*g.hoisted, *g.stores))
    stores = [n for n in nodes if n.op == RangeOp.STORE]
    if (
      any(n.op in (RangeOp.CALL, RangeOp.CARRIED_LOOP) for n in nodes)
      or any(isinstance(domain_of(r), (Compressed, Carried)) for n in nodes if n.op == RangeOp.REDUCE for r in n.args[2:])
      or any(not eligible(s.args[2]) for s in stores)
      or len({n.dtype for n in nodes if n.dtype.is_floating}) != 1
      or any(not buf.dtype.is_floating for buf in g.outputs)
    ):
      return False
    shared = {buf for buf, step in zip(g.inputs, attrs["strides"], strict=True) if step == 0}
    if any(_product(n) is not None or n.op == RangeOp.INDEX and n.args[0] in shared for n in nodes):
      return True
    hoisted = set(toposort(g.hoisted))
    return not any(
      s not in hoisted
      and not any(a.op == RangeOp.REDUCE for a in local(s.args[2]))
      and any(stride(s.args[1], r) == 1 and (length(domain_of(r)) or 0) >= 2 * width for r in s.args[3:])
      for s in stores
    )

  def run(roots: Sequence[RangeNode], active: bool, input_strides: dict[RangeNode, int]) -> list[RangeNode]:
    order = toposort(roots)
    selected: set[RangeNode] = set()
    frozen: set[RangeNode] = set()
    conflicts: dict[RangeNode, set[RangeNode]] = {}
    for n in order:
      if n.op == RangeOp.STORE:
        for r in n.args[3:]:
          conflicts.setdefault(r, set()).update(a for a in n.args[3:] if a is not r)
      if n.op in (RangeOp.SPARSE_CONTRACT, RangeOp.SCATTER_ADD):
        frozen.update(r for r in toposort(n.args) if r.op == RangeOp.RANGE)
      elif n.op == RangeOp.STORE:
        if not eligible(n.args[2]):
          frozen.update(n.args[3:])
        for reduction in local(n.args[2]):
          if reduction.op == RangeOp.REDUCE:
            for r in reduction.args[2:]:
              if isinstance(domain_of(r), (Compressed, Carried)) and r.args:
                frozen.update(set(n.args[3:]) & ranges(r.args[0]))
    if not active:
      for n in order:
        if n.op != RangeOp.STORE or not eligible(n.args[2]):
          continue
        if n.args[2].op == RangeOp.INDEX:
          source = n.args[2].args[0]
          # The C preparation folds scalar callee layout copies into the callee's accesses.
          if n.args[0].attrs.get("kind") == "private" or (
            source.op == RangeOp.CALL and source.attrs.get("pure") and templates is not None and templates(source.attrs["callee"]).scalar_kernel
          ):
            continue
        candidates = [
          r
          for r in n.args[3:]
          if r not in frozen
          and r.attrs["axis_type"] == AxisType.LOOP
          and not conflicts[r] & selected
          and isinstance(domain_of(r), (Dense, Mapped, SparseSlot))
          and (length(domain_of(r)) or 0) >= (mapped_width if isinstance(domain_of(r), Mapped) else width)
          and independent(n, r)
        ]
        if candidates and (chosen := choose(n, candidates)) is not None:
          selected.add(chosen)
      for n in order:
        if n.op != RangeOp.REDUCE or not eligible(n.args[1]) or ranges(n) & selected:
          continue
        if n.attrs.get("ordered") and not n.attrs.get("promoted"):
          continue
        loops = n.args[2:]
        if len(loops) == 1 and loops[0].attrs["axis_type"] == AxisType.REDUCE:
          r = loops[0]
          domain = domain_of(r)
          if isinstance(domain, (Compressed, Carried)) or not ranges(n) and (length(domain) or 0) >= 2 * width:
            selected.add(r)
    staged: dict[RangeNode, int] = {}
    for n in order:
      if n.op != RangeOp.STORE:
        continue
      loops = n.args[3:]
      product = _store_product(n.args[2])
      candidates = (
        tuple(r for r in loops if r in selected) if not active else loops[-1:] if loops and (length(domain_of(loops[-1])) or 0) >= width else ()
      )
      outer = product is not None and _outer_axis(n, *product, candidates) is not None
      for value in local(n.args[2]):
        operands = _product(value)
        if operands is None:
          continue
        k = value.args[2]
        if k in selected or outer and product is not None and value is product[0]:
          continue
        for read, other in (operands, operands[::-1]):
          at, other_at = read.args[1], other.args[1]
          if stride(at, k) != 1:
            continue
          batch_strides = [stride(at, r) or 0 for r in selected & ranges(at) if stride(other_at, r) == 0]
          if input_strides.get(other.args[0], 0) == 0:
            batch_strides.append(input_strides.get(read.args[0], 0))
          reuse = math.prod(length(domain_of(r)) or 0 for r in loops if r not in selected and stride(at, r) == 0 and stride(other_at, r) != 0)
          if any(
            step > 1 and (reuse >= 32 or width >= 8 and (step & (step - 1) == 0 or step * read.dtype.numpy().itemsize % 4096 == 0))
            for step in batch_strides
          ):
            staged[read] = k.attrs["id"]
    offsets: dict[RangeNode, RangeNode] = {}
    for n in order:
      if n.op != RangeOp.REDUCE or not n.attrs.get("promoted"):
        continue
      for r in n.args[2:]:
        if r not in selected or not isinstance(domain_of(r), Carried) or not r.args:
          continue
        for read in local(n.args[1]):
          if read.op != RangeOp.INDEX:
            continue
          position = read.args[1]
          while position.op == ProgramOp.CAST and position.dtype == position.args[0].dtype:
            position = position.args[0]
          terms, offset = linear(position)
          if terms.get(r) == 1 and not any(r in ranges(t) for t in terms if t is not r):
            origin = simplify(combine({t: c for t, c in terms.items() if t is not r}, offset))
            if origin.op == RangeOp.INDEX:
              offsets[r] = origin
              break
    rewritten: dict[RangeNode, RangeNode] = {}
    for node in toposort(roots, lambda n: (*n.args, offsets[n]) if n in offsets else n.args):
      attrs = dict(node.attrs)
      args = tuple(rewritten[a] for a in node.args)
      if node in staged:
        attrs["stage_read"] = staged[node]
      if node.op == RangeOp.RANGE and node in selected:
        if node in offsets:
          args = (*args, rewritten[offsets[node]])
        attrs.update(axis_type=AxisType.VECTOR, vector_width=width if node.attrs["axis_type"] == AxisType.REDUCE else target.vector_width)
      elif node.op == RangeOp.REDUCE and node.attrs.get("promoted") and any(r in selected for r in node.args[2:]):
        attrs["ordered"] = False
        if attrs["kind"] == "sub":
          attrs["kind"] = "add"
          args = (args[0], RangeNode(ProgramOp.NEG, (args[1],), dtype=node.dtype), *args[2:])
      elif node.op in (RangeOp.CALL, RangeOp.CARRIED_LOOP):
        strides = ()
        if (
          not active
          and node.op == RangeOp.CALL
          and attrs["kind"] == "loop"
          and isinstance(domain_of(r := attrs["range"]), Mapped)
          and attrs["length"] >= mapped_width
          and mapped(attrs)
        ):
          attrs["range"] = RangeNode(r.op, r.args, {**r.attrs, "axis_type": AxisType.VECTOR, "vector_width": target.vector_width}, dtype=r.dtype)
          strides = tuple(attrs["strides"])
        _nested(attrs, graph, active, strides)
      rewritten[node] = RangeNode(node.op, args, attrs, dtype=node.dtype)
    return [rewritten[root] for root in roots]

  return graph(stores)
