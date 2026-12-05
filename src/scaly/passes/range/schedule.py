"""Schedule rolled Range IR axes for vector and scalar execution on one target."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from collections import Counter
from dataclasses import dataclass, replace
from functools import cache
import math
from typing import Literal, cast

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
  store,
  toposort,
)
from ...ir.program import ProgramOp
from ...utils.names import NameScope
from .symbolic import bounds, combine, flat, is_const, is_table, linear, ranges, simplify, static, stride, substitute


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


def schedule(stores: RangeGraph, target: ScheduleTarget, *, names: NameScope, templates: Callable[[str], RangeGraph] | None = None) -> RangeGraph:
  """``stores`` with each range given the axis type ``target`` favours."""
  return _contractions(_affine_nests(_vectorize(stores, target, templates), target), target, names)


def _affine_nests(stores: RangeGraph, target: ScheduleTarget) -> RangeGraph:
  def children(n: RangeNode) -> tuple[RangeNode, ...]:
    graphs = (*n.attrs.get("branches", ()), *(n.attrs[key] for key in ("body", "cond") if n.attrs.get(key) is not None))
    return (*n.args, *(a for g in graphs for a in (*g.hoisted, *g.stores)), *((n.attrs["range"],) if "range" in n.attrs else ()))

  uid = max((n.attrs["id"] for n in toposort((*stores.hoisted, *stores.stores), children) if n.op == RangeOp.RANGE), default=-1)
  graphs: dict[tuple[RangeGraph, bool], RangeGraph] = {}

  def fresh(size: int) -> RangeNode:
    nonlocal uid
    uid += 1
    return range_(uid, Dense(size))

  def graph(g: RangeGraph, active: bool) -> RangeGraph:
    if (g, active) not in graphs:
      roots = run((*g.hoisted, *g.stores), active)
      graphs[g, active] = replace(g, hoisted=tuple(roots[: len(g.hoisted)]), stores=tuple(roots[len(g.hoisted) :]))
    return graphs[g, active]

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

  def split(n: RangeNode, active: bool) -> RangeNode:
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
      if not active and r.attrs["axis_type"] == AxisType.VECTOR and width < (4 if target.vector_width == "auto" else target.vector_width):
        continue
      outer, inner = fresh(size // width), fresh(width)
      if r.attrs["axis_type"] in (AxisType.VECTOR, AxisType.UNROLL):
        inner = RangeNode(inner.op, inner.args, {**r.attrs, "id": inner.attrs["id"], "domain": domain_of(inner)}, dtype=inner.dtype)
      if r.attrs["axis_type"] == AxisType.UNROLL:
        outer = RangeNode(outer.op, outer.args, {**outer.attrs, "axis_type": AxisType.UNROLL}, dtype=outer.dtype)
      mapping = {r: outer * width + inner}
      moved = RangeNode(
        n.op,
        (dest, substitute(position, mapping), substitute(value, mapping), *(a for q in loops for a in ((outer, inner) if q is r else (q,)))),
        n.attrs,
        dtype=n.dtype,
      )
      return split(moved, active)
    return n

  def run(roots: Sequence[RangeNode], active: bool) -> list[RangeNode]:
    order = toposort(roots)
    uses = Counter(a for n in order for a in n.args)
    rewritten = {}
    for n in order:
      args, attrs = tuple(rewritten[a] for a in n.args), dict(n.attrs)
      if n.op in (RangeOp.CALL, RangeOp.CARRIED_LOOP):
        nested = active or attrs.get("range") is not None and attrs["range"].attrs["axis_type"] == AxisType.VECTOR
        for key in ("body", "cond"):
          if attrs.get(key) is not None:
            attrs[key] = graph(attrs[key], nested)
        if "branches" in attrs:
          attrs["branches"] = tuple(graph(g, active) for g in attrs["branches"])
      result = RangeNode(n.op, args, attrs, dtype=n.dtype)
      if n.op == RangeOp.STORE:
        result = split(result, active)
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
      rewritten[n] = result
    return [rewritten[n] for n in roots]

  return graph(stores, False)


def _contractions(stores: RangeGraph, target: ScheduleTarget, names: NameScope) -> RangeGraph:
  graphs: dict[tuple[RangeGraph, bool], RangeGraph] = {}

  def graph(g: RangeGraph, active: bool) -> RangeGraph:
    if (g, active) not in graphs:
      roots = run((*g.hoisted, *g.stores), active)
      graphs[g, active] = replace(g, hoisted=tuple(roots[: len(g.hoisted)]), stores=tuple(roots[len(g.hoisted) :]))
    return graphs[g, active]

  def place_reductions(n: RangeNode) -> RangeNode:
    dest, position, value, *loops = n.args
    pending = [(value, tuple(loops))]
    seen = set()
    candidates = {}
    while pending:
      a, enclosing = pending.pop()
      if (a, enclosing) in seen:
        continue
      seen.add((a, enclosing))
      if a.op == RangeOp.REDUCE:
        free = ranges(a)
        required = tuple(r for r in enclosing if r in free)
        if (
          required
          and len(required) == len(free)
          and any(r not in free and length(domain_of(r)) != 1 for r in enclosing[: enclosing.index(required[-1])])
          and all(isinstance(domain := domain_of(r), Dense) and domain.length > 0 for r in (*enclosing, *a.args[2:]))
          and all(r.attrs["axis_type"] in (AxisType.LOOP, AxisType.REDUCE) for r in enclosing)
          and all(r.attrs["axis_type"] == AxisType.REDUCE for r in a.args[2:])
        ):
          candidates[a] = required
        pending.extend(((a.args[0], enclosing), (a.args[1], (*enclosing, *a.args[2:]))))
      elif a.op == RangeOp.INDEX:
        pending.append((a.args[1], enclosing))
      elif a.op not in (RangeOp.STORE, RangeOp.PARAM, RangeOp.CALL, RangeOp.CARRIED_LOOP):
        pending.extend((arg, enclosing) for arg in a.args)
    if not candidates:
      return n
    replacements = {}
    for a in toposort(candidates, lambda a: a.args[1:] if a.op == RangeOp.INDEX else a.args):
      if a not in candidates:
        continue
      axes = candidates[a]
      extents = [cast(Dense, domain_of(r)).length for r in axes]
      at = simplify(flat(axes, extents))
      copied = [range_(r.attrs["id"], domain_of(r)) for r in axes]
      mapping = dict(zip(axes, copied, strict=True))
      moved = substitute(substitute(a, replacements), mapping)
      temp = param(names.allocate("t_reduction"), math.prod(extents), a.dtype, "private")
      replacements[a] = index(store(temp, substitute(at, mapping), moved, copied), at)
    return RangeNode(n.op, (dest, position, substitute(value, replacements), *loops), n.attrs, dtype=n.dtype)

  def copy(read: RangeNode, loops: Sequence[RangeNode], contiguous: RangeNode) -> RangeNode:
    axes = [r for r in loops if r in ranges(read.args[1]) and r is not contiguous] + [contiguous]
    sizes = []
    for r in axes:
      size = length(domain_of(r))
      assert size is not None
      sizes.append(size)
    buf = param(names.allocate("t_transpose"), math.prod(sizes), read.dtype, "private")
    mapping = {
      r: RangeNode(r.op, r.args, {**r.attrs, "axis_type": AxisType.LOOP}, dtype=r.dtype) for r in axes if r.attrs["axis_type"] == AxisType.REDUCE
    }
    position = simplify(flat(axes, sizes))
    copied = store(buf, substitute(position, mapping), substitute(read, mapping), [mapping.get(r, r) for r in axes])
    return index(copied, position)

  def contraction(n: RangeNode, active: bool) -> RangeNode:
    dest, position, value, *loops = n.args
    if not loops or value.op != RangeOp.REDUCE or len(value.args) != 3 or value.args[1].op != ProgramOp.MUL or not n.dtype.is_floating:
      return n
    k = value.args[2]
    operands = value.args[1].args
    if (
      not isinstance(reduction := domain_of(k), Dense)
      or any(a.op != RangeOp.INDEX for a in operands)
      or any(not isinstance(domain_of(r), Dense) or r.attrs["axis_type"] == AxisType.UNROLL for r in loops)
    ):
      return n
    inner = loops[-1]
    size = length(domain_of(inner))
    assert size is not None
    if (
      (active or any(r.attrs["axis_type"] == AxisType.VECTOR for r in loops[:-1]))
      and size >= 4
      and reduction.length >= 8
      and inner.attrs["axis_type"] == AxisType.LOOP
      and k.attrs["axis_type"] == AxisType.REDUCE
      and value.attrs["kind"] == "add"
      and stride(position, inner) == 1
      and any(
        is_table(weight.args[0]) and stride(data.args[1], inner) == 0 and stride(data.args[1], k) == 1 for data, weight in (operands, operands[::-1])
      )
    ):
      return RangeNode(n.op, n.args, {**n.attrs, "output_batch": 4}, dtype=n.dtype)
    if len(loops) < 2 or any(is_table(a.args[0]) for a in operands):
      return n
    width = 1 if active else 4 if target.vector_width == "auto" else target.vector_width
    vector = width > 1 and size >= width and stride(position, inner) == 1 and any(r.attrs["axis_type"] == AxisType.VECTOR for r in loops)
    attrs = dict(n.attrs)
    if vector:
      value = substitute(
        value, {a: RangeNode(a.op, a.args, {key: v for key, v in a.attrs.items() if key != "stage_read"}, dtype=a.dtype) for a in operands}
      )
      mapping = {}
      for r in loops:
        axis = AxisType.VECTOR if r is inner else AxisType.LOOP
        mapping[r] = RangeNode(
          r.op, r.args, {**r.attrs, "axis_type": axis, **({"vector_width": target.vector_width} if r is inner else {})}, dtype=r.dtype
        )
      position, value = substitute(position, mapping), substitute(value, mapping)
      loops = [mapping[r] for r in loops]
      inner, k = loops[-1], value.args[2]
      operands = value.args[1].args
      attrs["outer_reduction"] = True
    elif size >= 4:
      attrs["output_batch"] = 4
    replacements = {}
    for read in operands:
      at = read.args[1]
      if not ranges(at) <= set((*loops, k)):
        continue
      if vector and (stride(at, inner) or 0) > 1 and any(stride(at, r) == 0 for r in loops[:-1]):
        replacements[read] = copy(read, (*loops, k), inner)
      elif not active and not vector and width == 1 and (stride(at, k) or 0) > 1 and stride(at, inner) == 0:
        replacements[read] = copy(read, loops, k)
    value = substitute(value, replacements) if replacements else value
    return RangeNode(n.op, (dest, position, value, *loops), attrs, dtype=n.dtype)

  def run(roots: Sequence[RangeNode], active: bool) -> list[RangeNode]:
    order = toposort(roots)
    regions = {a for n in order if n.op in (RangeOp.SPARSE_CONTRACT, RangeOp.SCATTER_ADD) for a in n.args}
    names.occupied.update(n.attrs["name"] for n in order if n.op == RangeOp.PARAM)
    rewritten = {}
    for n in order:
      args, attrs = tuple(rewritten[a] for a in n.args), dict(n.attrs)
      if n.op in (RangeOp.CALL, RangeOp.CARRIED_LOOP):
        nested = active or attrs.get("range") is not None and attrs["range"].attrs["axis_type"] == AxisType.VECTOR
        for key in ("body", "cond"):
          if attrs.get(key) is not None:
            attrs[key] = graph(attrs[key], nested)
        if "branches" in attrs:
          attrs["branches"] = tuple(graph(g, active) for g in attrs["branches"])
      result = RangeNode(n.op, args, attrs, dtype=n.dtype)
      if n.op == RangeOp.STORE:
        result = contraction(place_reductions(result) if n not in regions else result, active)
      rewritten[n] = result
    return [rewritten[n] for n in roots]

  return graph(stores, False)


def _vectorize(stores: RangeGraph, target: ScheduleTarget, templates: Callable[[str], RangeGraph] | None) -> RangeGraph:
  if target.vector_width == 1:
    return stores
  width = 4 if target.vector_width == "auto" else target.vector_width
  graphs: dict[tuple[RangeGraph, bool, tuple[int, ...]], RangeGraph] = {}

  def graph(g: RangeGraph, active: bool = False, input_strides: tuple[int, ...] = ()) -> RangeGraph:
    key = g, active, input_strides
    if key not in graphs:
      roots = run((*g.hoisted, *g.stores), active, dict(zip(g.inputs, input_strides)) if input_strides else {})
      graphs[key] = replace(g, hoisted=tuple(roots[: len(g.hoisted)]), stores=tuple(roots[len(g.hoisted) :]))
    return graphs[key]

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
        and not (static(n) and all(r.attrs["axis_type"] == AxisType.UNROLL for r in ranges(n)))
        or n.op == RangeOp.REDUCE
        and n.attrs["kind"] in {"max", "min"}
        and any(r.attrs["axis_type"] != AxisType.UNROLL for r in n.args[2:])
      ):
        return False
      if n.op == ProgramOp.SELECT and n.dtype.is_floating:
        condition = n.args[0]
        predicate = blendable(condition)
        if not predicate and not (static(condition) and all(r.attrs["axis_type"] == AxisType.UNROLL for r in ranges(condition))):
          return False
        pending.append((condition, predicate and isinstance(condition.op, ProgramOp)))
        pending.extend((a, False) for a in n.args[1:])
      else:
        pending.extend((a, predicate and a.dtype.is_bool and isinstance(a.op, ProgramOp)) for a in n.args)
      if n.attrs.get("pure") and templates is not None:
        g = templates(n.attrs["callee"])
        if g.scalar_kernel:
          return False
        pending.extend((a, False) for a in (*g.hoisted, *g.stores))
    return value.dtype.is_floating

  def independent(store: RangeNode, r: RangeNode) -> bool:
    def owner(n: RangeNode) -> RangeNode:
      while n.op == RangeOp.STORE:
        n = n.args[0]
      return n

    position, loops = store.args[1], store.args[3:]
    if any(
      n.op == RangeOp.INDEX and owner(n.args[0]) is owner(store.args[0]) and n.args[1] is not position
      for n in toposort((store.args[2],), lambda n: n.args[1:] if n.op == RangeOp.INDEX else n.args)
    ):
      return False
    step = stride(position, r)
    if step is None or step <= 0:
      return False
    at = loops.index(r)
    residual = substitute(position, {a: const(0) for a in loops[: at + 1]})
    low, high = bounds(residual)
    return high - low < step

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
        for reduction in toposort((n.args[2],)):
          if reduction.op == RangeOp.REDUCE:
            for r in reduction.args[2:]:
              if isinstance(domain_of(r), (Compressed, Carried)) and r.args:
                frozen.update(set(n.args[3:]) & ranges(r.args[0]))
    if not active:
      for n in order:
        if n.op != RangeOp.STORE or not eligible(n.args[2]) or n.args[2].op == RangeOp.INDEX and n.args[0].attrs.get("kind") == "private":
          continue
        candidates = [
          r
          for r in n.args[3:]
          if r not in frozen
          and r.attrs["axis_type"] == AxisType.LOOP
          and not conflicts[r] & selected
          and isinstance(domain_of(r), (Dense, Mapped, SparseSlot))
          and (length(domain_of(r)) or 0) >= (2 if target.vector_width == "auto" and isinstance(domain_of(r), Mapped) else width)
          and independent(n, r)
        ]
        if candidates:
          reductions = [a for a in toposort((n.args[2],)) if a.op == RangeOp.REDUCE]
          chosen = candidates[0] if reductions else candidates[-1]
          if not any(
            isinstance(domain_of(r), (Compressed, Carried)) and chosen in ranges(r.args[0]) for a in reductions for r in a.args[2:] if r.args
          ):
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
      if n.op != RangeOp.REDUCE or len(n.args) != 3 or n.args[1].op != ProgramOp.MUL:
        continue
      a, b = n.args[1].args
      k = n.args[2]
      if k.attrs["axis_type"] == AxisType.UNROLL or not isinstance(domain_of(k), Dense) or a.op != RangeOp.INDEX or b.op != RangeOp.INDEX:
        continue
      for read, other in ((a, b), (b, a)):
        if is_table(read.args[0]) or stride(read.args[1], k) != 1:
          continue
        axes = ranges(read.args[1]) & selected
        strided = any((stride(read.args[1], r) or 0) > 1 and stride(other.args[1], r) == 0 for r in axes)
        strided |= input_strides.get(read.args[0], 0) > 1 and input_strides.get(other.args[0], 0) == 0
        if strided:
          staged[read] = k.attrs["id"]
    offsets: dict[RangeNode, RangeNode] = {}
    for n in order:
      if n.op != RangeOp.REDUCE or not n.attrs.get("promoted"):
        continue
      for r in n.args[2:]:
        if r not in selected or not isinstance(domain_of(r), Carried) or not r.args:
          continue
        for read in toposort((n.args[1],), lambda n: n.args[1:] if n.op == RangeOp.INDEX else n.args):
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
        attrs.update(axis_type=AxisType.VECTOR, vector_width=target.vector_width)
      elif node.op == RangeOp.REDUCE and node.attrs.get("promoted") and any(r in selected for r in node.args[2:]):
        attrs["ordered"] = False
        if attrs["kind"] == "sub":
          attrs["kind"] = "add"
          args = (args[0], RangeNode(ProgramOp.NEG, (args[1],), dtype=node.dtype), *args[2:])
      elif node.op in (RangeOp.CALL, RangeOp.CARRIED_LOOP):
        mapped = node.op == RangeOp.CALL and attrs["kind"] == "loop" and isinstance(domain_of(attrs["range"]), Mapped)
        outer_vector = False
        if (
          mapped
          and not active
          and attrs["range"].attrs["axis_type"] != AxisType.UNROLL
          and attrs["length"] >= (2 if target.vector_width == "auto" else width)
        ):
          g = attrs["body"]
          nodes = toposort((*g.hoisted, *g.stores))
          wide_inner = any(
            s.op == RangeOp.STORE
            and not any(a.op == RangeOp.REDUCE for a in toposort((s.args[2],)))
            and any(stride(s.args[1], r) == 1 and (length(domain_of(r)) or 0) >= 2 * width for r in s.args[3:])
            for s in nodes
          )
          outer_vector = (
            not wide_inner
            and all(n.op not in (RangeOp.CALL, RangeOp.CARRIED_LOOP) for n in nodes)
            and all(not isinstance(domain_of(r), (Compressed, Carried)) for n in nodes if n.op == RangeOp.REDUCE for r in n.args[2:])
          )
          outer_vector = (
            outer_vector
            and all(eligible(n.args[2]) for n in nodes if n.op == RangeOp.STORE)
            and len({n.dtype for n in nodes if n.dtype.is_floating}) == 1
            and all(buf.dtype.is_floating for buf in g.outputs)
          )
          if outer_vector:
            r = attrs["range"]
            attrs["range"] = RangeNode(r.op, r.args, {**r.attrs, "axis_type": AxisType.VECTOR, "vector_width": target.vector_width}, dtype=r.dtype)
        for key in ("body", "cond"):
          if attrs.get(key) is not None:
            strides = tuple(attrs["strides"]) if key == "body" and outer_vector else ()
            attrs[key] = graph(attrs[key], active or outer_vector, strides)
        if "branches" in attrs:
          attrs["branches"] = tuple(graph(g, active) for g in attrs["branches"])
      rewritten[node] = RangeNode(node.op, args, attrs, dtype=node.dtype)
    return [rewritten[root] for root in roots]

  return graph(stores)
