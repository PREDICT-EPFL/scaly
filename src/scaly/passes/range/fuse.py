"""Compute what a loop's stages read and what reads its stages inside the loop's own body.

A scan or map body is a graph of values, so a store can move into it without any proof about
memory: a store that reads the loop's results one stage at a time becomes another result of the
body, and a store the loop reads one slice at a time becomes a local value of the body. What stays
outside is a copy of the new result, which buffer sharing removes, and the rows no stage computes.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cache
from typing import Any, NamedTuple

import numpy as np

from ...ir.program import ProgramOp
from ...ir.range import (
  CONTROL,
  STATEMENTS,
  AxisType,
  Carried,
  Dense,
  Mapped,
  RangeGraph,
  RangeNode,
  RangeOp,
  alu,
  const,
  domain_of,
  effectful,
  index,
  length,
  map_subgraphs,
  param,
  range_,
  store,
  toposort,
  fresh_ids,
)
from .symbolic import (
  affine_box,
  bounds,
  box_coords,
  box_of,
  combine,
  from_box,
  intervals,
  is_const,
  is_table,
  linear,
  ranges,
  replace_ranges,
  scalar_args,
  simplify,
  specialize,
  static,
  substitute,
  tabulate,
)


@dataclass(frozen=True)
class _Rows:
  """Entries ``base + stride * k + e``, for ``0 <= e < width``, that step ``k`` computes as ``local[e]``."""

  local: RangeNode
  stride: int
  width: int
  base: int
  entries: tuple[tuple[RangeNode, Sequence[RangeNode]], ...] = ()


class _Moved(NamedTuple):
  """The stores that moved into a loop, their row that its first step computes, and where the loop keeps the rows."""

  group: tuple[RangeNode, ...]
  start: int
  rows: _Rows


def _scalar_nodes(stmt: RangeNode) -> list[RangeNode]:
  return toposort(stmt.args[1:3], scalar_args)


def _row(position: RangeNode, axis: RangeNode, rows: _Rows) -> int | None:
  """The ``s`` for which ``position`` reads row ``axis + s`` of ``rows`` at every point, or None."""
  terms, constant = linear(position)
  if terms.pop(axis, 0) != (rows.stride if length(domain_of(axis)) != 1 else 0) or any(axis in ranges(t) for t in terms):
    return None
  low, high = bounds(combine(terms, constant - rows.base))
  if low < -(2**40) or high > 2**40:
    return None
  shift = int(low) // rows.stride
  return shift if int(high) - shift * rows.stride < rows.width else None


def _next(stmt: RangeNode, readers: Mapping[RangeNode, Sequence[RangeNode]], roots: Sequence[RangeNode]) -> RangeNode | None:
  """The store that writes into ``stmt`` when nothing else reads it."""
  if stmt in roots or len(found := readers[stmt]) != 1:
    return None
  return found[0] if found[0].op == RangeOp.STORE and found[0].args[0] is stmt else None


def _fills(entries: Sequence[tuple[RangeNode, Sequence[RangeNode]]], width: int) -> bool:
  """Whether the positions ``entries`` gives over its loops are all of ``range(width)``."""
  filled = np.zeros(width, dtype=bool)
  for position, loops in entries:
    if not static(position) or any(r.args for r in loops):
      return False
    filled[tabulate((position,), *box_of((position,)))[0]] = True
  return bool(filled.all())


def row_tables(value: RangeNode, k: RangeNode) -> RangeNode:
  """``value`` with every quotient that is the same at each ``k`` read from a table, and its remainder written with it."""

  def rule(n: RangeNode) -> RangeNode | None:
    if n.op not in (ProgramOp.DIV, ProgramOp.MOD) or k not in ranges(n) or not static(n):
      return None
    top, divisor = n.args
    terms, constant = linear(top)
    step = terms.pop(k, 0)
    rest = combine(terms, constant)
    if not is_const(divisor) or k in ranges(rest):
      return None
    size, by = length(domain_of(k)), divisor.attrs["value"]
    assert size is not None
    free, shape = box_of((rest,))
    ends = (alu(ProgramOp.DIV, rest + shift, divisor) for shift in (0, step * (size - 1)))
    at, quotient, last = tabulate((rest, *ends), free, shape)
    if not np.array_equal(quotient, last):
      return None
    return from_box(quotient, free) if n.op == ProgramOp.DIV else step * k + from_box(at - by * quotient, free)

  memo: dict[RangeNode, RangeNode] = {}
  for n in toposort((value,), scalar_args):
    args = tuple(memo.get(a, a) for a in n.args)
    new = n if args == n.args else simplify(RangeNode(n.op, args, n.attrs, dtype=n.dtype))
    memo[n] = rule(new) or new
  return simplify(memo[value])


class _Outside(Exception):
  """The loop's body cannot compute a value: a map body does not know its step, and no body knows another step's rows."""


class _Loop:
  """One loop being extended: its body's new inputs, new results and local values."""

  def __init__(self, siblings: dict[int, RangeNode], fresh: Callable[[], str], ids: Iterator[int]):
    self.siblings, self.fresh, self.ids = siblings, fresh, ids
    self.node = next(iter(siblings.values()))
    self.attrs = dict(self.node.attrs)
    self.body: RangeGraph = self.attrs["body"]
    self.steps = self.attrs["length"]
    self.args = list(self.node.args)
    self.inputs = list(self.body.inputs)
    self.slices: dict[tuple[RangeNode, int, int, int], RangeNode] = {}
    self.results: list[tuple[RangeNode, RangeNode]] = []
    self.locals: dict[RangeNode, RangeNode] = {}
    self.k = range_(next(ids), Dense(self.steps))
    nc = self.attrs["n_carry"]
    self.rows = {
      node: _Rows(self.body.stores[j], size, size, 0)
      for j, node in siblings.items()
      if nc <= j < self.attrs["count_output"] and (size := self.attrs["sizes"][j]) > 0
    }

  def step(self) -> RangeNode:
    """The step number inside the body, given to a body that did not have it."""
    nc = self.attrs["n_carry"]
    if not self.attrs["index"]:
      if isinstance(domain_of(self.attrs["range"]), Mapped):
        raise _Outside
      self.attrs["index"] = True
      self.inputs.insert(nc, param(self.fresh(), 1, self.k.dtype, "input"))
    return index(self.inputs[nc], 0)

  def slice(self, source: RangeNode, position: RangeNode) -> RangeNode:
    """``source[position]`` inside the body: the part of ``source`` that step ``k`` reads becomes an argument."""
    terms, constant = linear(position)
    stride = terms.pop(self.k, 0)
    rest = combine(terms, constant)
    size = _size(source)
    if stride < 0 or self.k in ranges(rest):
      stride, rest, low, high = 0, position, 0, size - 1
    else:
      low, high = (int(b) if abs(b) < 2**40 else None for b in bounds(rest))
      last = size - 1 - stride * (self.steps - 1)
      low, high = max(low or 0, 0), last if high is None else min(high, last)
      if high < low:
        stride, rest, low, high = 0, position, 0, size - 1
    key = source, low, high, stride
    if key not in self.slices:
      self.slices[key] = param(self.fresh(), high - low + 1, source.dtype, "input")
    return index(self.slices[key], simplify(self.inside(rest) - low))

  def move(self, value: RangeNode) -> RangeNode | None:
    """``inside(value)``, or None where the body cannot compute it."""
    slices = dict(self.slices)
    try:
      return self.inside(value)
    except _Outside:
      self.slices = slices
      return None

  def inside(self, value: RangeNode) -> RangeNode:
    """``value``, whose only outer axis is ``k``, over the body's own values."""
    memo: dict[RangeNode, RangeNode] = {}
    for n in toposort((value,), lambda n: () if n.op == RangeOp.INDEX and not is_table(n.args[0]) else n.args):
      if n is self.k:
        memo[n] = self.step()
      elif n.op == RangeOp.INDEX and not is_table(n.args[0]):
        source, position = n.args
        rows = self.rows.get(source)
        if rows is None:
          memo[n] = self.slice(source, position)
        else:
          terms, constant = linear(position)
          terms.pop(self.k, None)
          if _row(position, self.k, rows) != 0:
            raise _Outside
          memo[n] = index(rows.local, simplify(self.inside(combine(terms, constant - rows.base))))
      elif n.args and any(memo.get(a, a) is not a for a in n.args):
        args = tuple(memo.get(a, a) for a in n.args)
        # Simplifying one read of a range must not change its bound, or the reduction would bind another range.
        memo[n] = RangeNode(n.op, tuple(map(simplify, args)) if n.op == RangeOp.RANGE else args, n.attrs, dtype=n.dtype)
    return memo.get(value, value)

  def finish(self) -> dict[int, RangeNode]:
    """The loop with its new arguments and results, by its new result number."""
    attrs, body = self.attrs, self.body
    # A custom reverse rule's residuals count as results of a loop that does not compute them.
    count, nc = len(body.outputs), attrs["n_carry"]
    extra = count + len(self.results) - attrs["count_output"]
    stores = [substitute_values(s, self.locals) for s in body.stores]
    added = [substitute_values(s, self.locals) for s, _ in self.results]
    outputs = [out for _, out in self.results]
    first, tail = nc + attrs["index"], len(self.args)
    kept = [i for i in range(tail - nc) if self.inputs[first + i] not in self.locals]
    inputs = (*self.inputs[:first], *(self.inputs[first + i] for i in kept))
    args = (*self.args[:nc], *(self.args[nc + i] for i in kept), *(source for source, *_ in self.slices))
    attrs["body"] = replace(body, inputs=(*inputs, *self.slices.values()), outputs=(*body.outputs, *outputs), stores=(*stores, *added))
    attrs["starts"] = (*(attrs["starts"][i] for i in kept), *(low for _, low, _, _ in self.slices))
    attrs["strides"] = (*(attrs["strides"][i] for i in kept), *(stride for *_, stride in self.slices))
    attrs["sizes"] = (*attrs["sizes"], *(out.attrs["size"] for out in outputs))
    move = {j: j if j < count else j + extra for j, _ in attrs["outputs"]}
    buffers = [(move[j], buf) for j, buf in attrs["outputs"]]
    buffers += [(count + i, param(self.fresh(), out.attrs["size"] * self.steps, out.dtype, "private")) for i, out in enumerate(outputs)]
    attrs["count_output"] = count + len(outputs)
    attrs["outputs"] = tuple(sorted(buffers))
    return {j: RangeNode(self.node.op, args, {**attrs, "output": j, "size": buf.attrs["size"]}, dtype=buf.dtype) for j, buf in buffers}


def _as_store(loop: RangeNode, ids: Iterator[int]) -> RangeNode | None:
  """A loop that carries nothing as one store over its steps, when each step computes its only result from its arguments alone."""
  attrs, body = loop.attrs, loop.attrs["body"]
  if attrs["n_carry"] or attrs["cond"] is not None or len(attrs["outputs"]) != 1 or "opaque" in (body.lowering, attrs["lowering"]):
    return None
  if any(effectful(r, {}) for r in body.roots):  # a result that nothing reads may still have to run
    return None
  ((slot, dest),), steps = attrs["outputs"], attrs["length"]
  root, size = body.stores[slot], attrs["sizes"][slot]
  if root.attrs or root.args[0].op != RangeOp.PARAM or any(n.op in STATEMENTS or n.op == ProgramOp.PRINT for n in toposort(root.args[1:])):
    return None
  indexed, count = attrs["index"], len(attrs["starts"])
  slices = dict(zip(body.inputs[indexed:], zip(loop.args, attrs["starts"], attrs["strides"]), strict=False))
  k = range_(next(ids), Dense(steps))
  if len(loop.args) > count:  # the steps past a runtime count leave zeros
    stop = simplify(alu(ProgramOp.MINIMUM, alu(ProgramOp.MAXIMUM, index(loop.args[count], 0), const(0)), const(steps)))
    k = range_(next(ids), Carried(steps, trip=True), stop)
    rest = [range_(next(ids), Carried(steps, trip=True), simplify(const(steps) - stop)), *([range_(next(ids), Dense(size))] if size > 1 else [])]
    dest = store(dest, simplify((rest[0] + stop) * size + (rest[1] if size > 1 else 0)), const(0, loop.dtype), rest)
  roots, moved = _renumber(root.args[1:], set(), ids), {}
  for n in toposort(roots):
    args = tuple(moved[a] for a in n.args)
    if n.op == RangeOp.INDEX and n.args[0] in slices:
      source, start, stride = slices[n.args[0]]
      moved[n] = index(source, simplify(args[1] + k * stride + start))
    elif n.op == RangeOp.INDEX and indexed and n.args[0] is body.inputs[0]:
      moved[n] = k
    else:
      moved[n] = RangeNode(n.op, args, n.attrs, dtype=n.dtype)
  position, value, *loops = (moved[r] for r in roots)
  return store(dest, simplify(k * size + position), simplify(value), [k, *loops])


def _size(source: RangeNode) -> int:
  while source.op == RangeOp.STORE:
    source = source.args[0]
  return source.attrs["size"]


def substitute_values(root: RangeNode, mapping: dict[RangeNode, RangeNode]) -> RangeNode:
  """``root`` with whole nodes replaced, statements included."""
  if not mapping:
    return root
  memo = dict(mapping)
  for n in toposort((root,), done=set(mapping)):
    args = tuple(memo.get(a, a) for a in n.args)
    memo[n] = n if args == n.args else RangeNode(n.op, args, n.attrs, dtype=n.dtype)
  return memo[root]


def _axis(stmt: RangeNode, start: int, stop: int, ids: Iterator[int]) -> RangeNode:
  """An axis over the rows ``[start, stop)`` of ``stmt``: its own outer axis when they are all of them."""
  outer = stmt.args[3]
  return outer if start == 0 and stop == length(domain_of(outer)) else range_(next(ids), Dense(stop - start))


def _run(stmt: RangeNode, start: int, stop: int, axis: RangeNode) -> tuple[RangeNode, RangeNode]:
  """The position and value of ``stmt`` with its outer axis replaced by ``axis + start``, for ``start <= outer < stop``."""
  outer = stmt.args[3]
  if axis is outer:
    return stmt.args[1], stmt.args[2]
  at = const(start) if stop - start == 1 else axis + start
  memo: dict[RangeNode, RangeNode] = {}
  facts = {outer: at}
  return specialize(stmt.args[1], facts, memo=memo), specialize(stmt.args[2], facts, memo=memo)


def _renumber(roots: Sequence[RangeNode], keep: set[RangeNode], ids: Iterator[int]) -> list[RangeNode]:
  """``roots`` with every bound axis given a new number, so that none is an axis of the body they move into."""
  axes = [n for n in toposort(roots, lambda n: n.args if n.op == RangeOp.RANGE else scalar_args(n)) if n.op == RangeOp.RANGE and n not in keep]
  mapping: dict[RangeNode, RangeNode] = {}
  for r in axes:
    args = tuple(replace_ranges(a, mapping) for a in r.args)
    mapping[r] = RangeNode(r.op, args, {**r.attrs, "id": next(ids)}, dtype=r.dtype)
  return [mapping.get(n) or replace_ranges(n, mapping) for n in roots]


def fuse(g: RangeGraph, fresh: Callable[[], str]) -> RangeGraph:
  """Move the stores around every loop of a fixed number of steps into its body, including inside nested graphs."""
  ids = fresh_ids(g.roots)

  @cache
  def graph(g: RangeGraph) -> RangeGraph:
    roots = list(g.roots)
    done: set[str] = set()
    while True:
      order, once = toposort(roots), set(toposort(roots[: len(g.hoisted)]))
      loops: dict[str, dict[int, RangeNode]] = defaultdict(dict)
      for n in order:
        if n.op in CONTROL and n.attrs["kind"] == "loop" and isinstance(d := domain_of(n.attrs["range"]), (Mapped, Carried)):
          if d.length > isinstance(d, Carried) and not (isinstance(d, Carried) and d.cond):
            loops[n.attrs["invocation"]][n.attrs["output"]] = n
      invocation = next((i for i in loops if i not in done), None)
      if invocation is None:
        break
      done.add(invocation)
      loop = next(iter(loops[invocation].values()))
      if loop.op == RangeOp.CARRIED_LOOP and (nest := _as_store(loop, ids)) is not None:
        roots = [substitute_values(r, {loop: nest}) for r in roots]
        continue
      if (
        not (isinstance(d := domain_of(loop.attrs["range"]), Carried) and d.trip)
        and (mapping := extend(loops[invocation], order, once, roots)) is not None
      ):
        roots = [substitute_values(r, mapping) for r in roots]
    order = toposort(roots)
    nested: dict[RangeNode, RangeNode] = {}
    for n in order:
      args = tuple(nested[a] for a in n.args)
      attrs = n.attrs
      if n.op in CONTROL:
        attrs = dict(attrs)
        map_subgraphs(attrs, lambda b, _: graph(b))
      nested[n] = n if args == n.args and attrs is n.attrs else RangeNode(n.op, args, attrs, dtype=n.dtype)
    return g.with_roots([nested[r] for r in roots])

  def extend(
    siblings: dict[int, RangeNode], order: list[RangeNode], once: set[RangeNode], roots: list[RangeNode]
  ) -> dict[RangeNode, RangeNode] | None:
    loop = _Loop(siblings, fresh, ids)
    if loop.body.lowering == "opaque" or loop.attrs["lowering"] == "opaque" or any(effectful(r, {}) for r in loop.body.roots):
      return None
    frozen = set(toposort([a for n in order if n.op == RangeOp.SPARSE_CONTRACT for a in n.args]))
    after = set(siblings.values())
    for n in order:
      if any(a in after for a in n.args):
        after.add(n)
    # A loop of the prologue cannot compute what depends on the step of the enclosing one.
    allowed = once if loop.node in once else set(order)
    readers: dict[RangeNode, list[RangeNode]] = defaultdict(list)
    for n in order:
      for a in n.args:
        readers[a].append(n)
    moved: dict[RangeNode, _Moved] = {}
    for stmt in order:
      if (
        not movable(loop, stmt, after, allowed)
        or stmt in frozen
        or (last := _next(stmt, readers, roots)) is not None
        and movable(loop, last, after, allowed)
      ):
        continue
      # Stores into one array that nothing reads before the last of them can fill each row together.
      chain = [stmt]
      while (previous := chain[0].args[0]) not in moved and movable(loop, previous, after, allowed) and _next(previous, readers, roots) is chain[0]:
        chain.insert(0, previous)
      for group in [tuple(chain), *((s,) for s in chain)][len(chain) == 1 :]:
        if any(read(loop, s) for s in group) and (found := sink(loop, group)) is not None:
          moved[group[-1]] = found
          if len(group) == len(chain):
            break
    pulled = pull(loop, order, roots)
    if not moved and not pulled:
      return None
    new = loop.finish()
    count = len(loop.body.outputs)
    extra = loop.attrs["count_output"] - loop.node.attrs["count_output"]
    mapping = {node: new[j if j < count else j + extra] for j, node in siblings.items()}
    for i, (last, (group, start, rows)) in enumerate(moved.items()):
      # What is left outside: the rows no step computes, then a copy of the rows the steps computed.
      result, dest = new[count + i], substitute_values(group[0].args[0], mapping)
      for stmt in group:
        size = length(domain_of(stmt.args[3]))
        assert size is not None
        for a, b in ((0, start), (start + loop.steps, size)):
          if a < b:
            axis = range_(next(ids), Dense(b - a))
            position, value = _run(stmt, a, b, axis)
            dest = store(dest, position, substitute_values(value, mapping), [*([axis] if b - a > 1 else []), *stmt.args[4:]])
      k = range_(next(ids), Dense(loop.steps))
      for entries, loops in rows.entries:
        dest = store(dest, simplify(k * rows.stride + entries + rows.base), index(result, simplify(k * rows.width + entries)), [k, *loops])
      mapping[last] = dest
    return mapping

  def movable(loop: _Loop, stmt: RangeNode, after: set[RangeNode], allowed: set[RangeNode]) -> bool:
    """Whether ``stmt`` is a store over rows that reads nothing computed after the loop started but rows of the loop."""
    if stmt.op != RangeOp.STORE or stmt.attrs or stmt not in allowed or any(isinstance(domain_of(r), (Mapped, Carried)) for r in stmt.args[3:]):
      return False
    if loop.steps > 1:
      if len(stmt.args) == 3:
        return False
      outer, *loops = stmt.args[3:]
      if not isinstance(domain_of(outer), Dense) or outer.attrs["axis_type"] != AxisType.LOOP or any(outer in r.args for r in loops):
        return False
    sources = {n.args[0] for n in _scalar_nodes(stmt) if n.op == RangeOp.INDEX and n.args[0] in after}
    return sources <= loop.rows.keys() if sources else 1 < loop.steps == length(domain_of(stmt.args[3]))

  def read(loop: _Loop, stmt: RangeNode) -> bool:
    return any(n.op == RangeOp.INDEX and n.args[0] in loop.rows for n in _scalar_nodes(stmt))

  def sink(loop: _Loop, group: Sequence[RangeNode]) -> _Moved | None:
    """Give ``loop`` one more result, whose row is what the stores of ``group`` write at one step."""
    group = tuple(split(stmt, loop.steps) for stmt in group)
    starts = {first_row(loop, stmt) for stmt in group}
    if len(starts) > 1 or (start := starts.pop()) is None:
      return None
    stop = start + loop.steps
    parts, strides, lows, highs = [], set(), [], []
    for stmt in group:
      axis = _axis(stmt, start, stop, ids)
      position, value = _run(stmt, start, stop, axis)
      terms, constant = linear(position)
      strides.add(terms.pop(axis, 0))
      if any(axis in ranges(t) for t in terms):
        return None
      low, high = bounds(combine(terms, constant))
      lows, highs = [*lows, low], [*highs, high]
      if len(group) == 1 and value.op == RangeOp.INDEX and (source := loop.rows.get(value.args[0])) is not None:
        read, offset = linear(value.args[1])
        if read.pop(axis, 0) == source.stride and read == terms and high - low + 1 == source.width and offset - constant == source.base - low:
          return None  # a copy of whole rows, which storage sharing removes
      parts.append((axis, terms, constant, value, stmt.args[4:]))
    stride, base, width = strides.pop(), min(lows), max(highs) - min(lows) + 1
    if loop.steps == 1:
      stride = width
    if strides or not 0 <= base < 2**40 or not 0 < width <= stride:
      return None
    base, width = int(base), int(width)
    out = param(fresh(), width, group[0].dtype, "output")
    result, entries = out, []
    for axis, terms, constant, value, loops in parts:
      value, local, *inner = _renumber((substitute(value, {axis: loop.k}), simplify(combine(terms, constant - base)), *loops), {loop.k}, ids)
      if (value := loop.move(value)) is None:
        return None
      result = store(result, local, value, inner)
      entries.append((local, inner))
    if _fills(entries, width):
      e = range_(next(ids), Dense(width))
      entries = [(e, [e])]
    elif len(group) > 1:
      return None
    loop.results.append((result, out))
    rows = _Rows(result, stride, width, base, tuple(entries))
    if entries[0][0].op == RangeOp.RANGE or affine_box(*entries[0]) is not None:
      loop.rows[group[-1]] = rows
    return _Moved(group, start, rows)

  def split(stmt: RangeNode, steps: int) -> RangeNode:
    """``stmt`` with an outer axis that counts rows, where its outer axis runs over ``steps`` rows of several entries."""
    if steps == 1:
      return store(stmt.args[0], stmt.args[1], stmt.args[2], [range_(next(ids), Dense(1)), *stmt.args[3:]])
    outer, *loops = stmt.args[3:]
    size = length(domain_of(outer))
    assert size is not None
    if size % steps or size == steps:
      return stmt
    k, e = range_(next(ids), Dense(steps)), range_(next(ids), Dense(size // steps))
    position, value = (row_tables(substitute(n, {outer: k * (size // steps) + e}), k) for n in stmt.args[1:3])
    return store(stmt.args[0], position, value, [k, e, *loops])

  def first_row(loop: _Loop, stmt: RangeNode) -> int | None:
    """The row of ``stmt`` that the first step computes, when each later step computes the next one from its own rows alone."""
    outer = stmt.args[3]
    size = length(domain_of(outer))
    assert size is not None
    if not read(loop, stmt):
      return 0
    tests = [n for n in _scalar_nodes(stmt) if n.op == ProgramOp.LT and n.args[0] is outer and is_const(n.args[1])]
    for start, stop, _ in intervals(outer, tests, size, size):
      axis = _axis(stmt, start, stop, ids)
      reads = [n for n in toposort(_run(stmt, start, stop, axis), scalar_args) if n.op == RangeOp.INDEX and n.args[0] in loop.rows]
      shifts = {_row(n.args[1], axis, loop.rows[n.args[0]]) for n in reads}
      if len(shifts) == 1 and (shift := shifts.pop()) is not None and shift <= 0 and start - shift + loop.steps <= stop:
        return start - shift
    return None

  def pull(loop: _Loop, order: list[RangeNode], roots: list[RangeNode]) -> bool:
    readers: dict[RangeNode, int] = defaultdict(int)
    seen: set[str] = set()
    for n in order:
      if n.op in CONTROL:
        if n.attrs["invocation"] in seen:
          continue
        seen.add(n.attrs["invocation"])
      for a in n.args:
        readers[a] += 1
    attrs = loop.attrs
    first = attrs["n_carry"] + loop.node.attrs["index"]
    found = False
    for i, (start, step) in enumerate(zip(loop.node.attrs["starts"], loop.node.attrs["strides"], strict=True)):
      source, formal = loop.node.args[attrs["n_carry"] + i], loop.body.inputs[first + i]
      size = formal.attrs["size"]
      if source.op != RangeOp.STORE or source in roots or readers[source] != 1 or step < size or source.args[0].op == RangeOp.STORE:
        continue
      if (box := affine_box(source.args[1], source.args[3:])) is None or any(not isinstance(domain_of(r), Dense) for r in source.args[3:]):
        continue
      e = range_(next(ids), Dense(size))
      value = substitute(source.args[2], box_coords(box, loop.k * step + e + start))
      if loop.k not in ranges(value):
        continue  # every step reads the same row
      (value, e2) = _renumber((value, e), {loop.k}, ids)
      if (value := loop.move(value)) is None:
        continue
      loop.locals[formal] = store(param(fresh(), size, source.dtype, "private"), e2, value, [e2])
      found = True
    return found

  return graph(g)


def drop_unread(g: RangeGraph) -> RangeGraph:
  """Remove the results of every loop that nothing reads, and what only they needed, including inside nested graphs."""

  @cache
  def graph(g: RangeGraph) -> RangeGraph:
    order = toposort(g.roots)
    effects: dict[RangeNode, bool] = {}
    read: dict[str, set[int]] = defaultdict(set)
    for n in order:
      if n.op in CONTROL and n.attrs["kind"] == "loop":
        read[n.attrs["invocation"]].add(n.attrs["output"])
    new: dict[RangeNode, RangeNode] = {}
    for n in order:
      args, attrs = n.args, n.attrs
      if n.op in CONTROL:
        attrs = dict(attrs)
        if attrs["kind"] == "loop" and not effectful(n, effects):
          args = trim(args, attrs, read[attrs["invocation"]])
        map_subgraphs(attrs, lambda b, _: graph(b))
      args = tuple(new[a] for a in args)
      new[n] = n if args == n.args and attrs is n.attrs else RangeNode(n.op, args, attrs, dtype=n.dtype)
    return g.with_roots([new[r] for r in g.roots])

  def trim(args: tuple[RangeNode, ...], attrs: dict[str, Any], read: set[int]) -> tuple[RangeNode, ...]:
    body, cond, nc, count = attrs["body"], attrs["cond"], attrs["n_carry"], attrs["count_output"]
    kept = [j for j in range(len(body.outputs)) if j < nc or j in read]
    if len(kept) < count:
      # The slots after the results are the step count and the trajectories of the carries.
      number = {j: i for i, j in enumerate((*kept, *range(count, count + 1 + nc)))}
      private = {buf: param(buf.attrs["name"], buf.attrs["size"], buf.dtype, "private") for j, buf in enumerate(body.outputs) if j not in kept}
      body = body.with_roots([substitute_values(root, private) for root in body.roots])
      body = replace(body, outputs=tuple(body.outputs[j] for j in kept), stores=tuple(body.stores[j] for j in kept))
      attrs["sizes"] = tuple(attrs["sizes"][j] for j in kept)
      attrs["outputs"] = tuple((number[j], buf) for j, buf in attrs["outputs"] if j in number)
      attrs["output"], attrs["count_output"] = number[attrs["output"]], len(kept)
    first, graphs = nc + attrs["index"], {"body": body, **({} if cond is None else {"cond": cond})}
    used = {key: set(toposort(g.roots)) for key, g in graphs.items()}
    slices = [i for i in range(len(body.inputs) - first) if any(g.inputs[first + i] in used[key] for key, g in graphs.items())]
    attrs.update({key: replace(g, inputs=(*g.inputs[:first], *(g.inputs[first + i] for i in slices))) for key, g in graphs.items()})
    attrs["starts"], attrs["strides"] = (tuple(attrs[key][i] for i in slices) for key in ("starts", "strides"))
    return (*args[:nc], *(args[nc + i] for i in slices), *args[nc + len(body.inputs) - first :])

  return graph(g)
