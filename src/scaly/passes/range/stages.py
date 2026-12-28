"""Give every map the stages its readers want, so that one loop computes all that a stage writes.

The maps of a transcribed problem run over ranges of stages that differ at the ends, and what is read from
them is often laid out by kind before stage. Stores follow the order of the stages that read them, maps
are cut where readers or arguments change stages, and maps over the same stages can join before `fuse`.
Joined maps compute a statement they share once.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence, Set
from dataclasses import dataclass, replace
from functools import cache
from typing import NamedTuple

import numpy as np

from ...ir.program import ProgramOp
from ...ir.range import (
  CONTROL,
  Compressed,
  Dense,
  Mapped,
  RangeGraph,
  RangeNode,
  RangeOp,
  SparseSlot,
  alu,
  const,
  domain_of,
  effectful,
  fresh_ids,
  index,
  is_update,
  length,
  map_subgraphs,
  param,
  range_,
  store,
  table,
  toposort,
)
from .fuse import _Loop, _renumber, row_tables, substitute_values
from .inline_stores import read_store
from .schedule import ScheduleTarget, lane_eligible
from .symbolic import (
  TABULATE_LIMIT,
  affine_box,
  bounds,
  box_coords,
  box_of,
  buffer_of,
  combine,
  evaluate,
  from_box,
  is_const,
  linear,
  ranges,
  replace_ranges,
  scalar_args,
  simplify,
  source_map,
  static,
  substitute,
  tabulate,
)


class _Read(NamedTuple):
  """One read of ``source``: a scalar read inside the store ``by``, or its slice argument number ``slot``."""

  by: RangeNode
  node: RangeNode | None
  slot: int = -1


class _Window(NamedTuple):
  start: int
  steps: int


type _Slice = tuple[RangeNode, int, int, int]
type _Rule = Callable[[list[RangeNode], set[RangeNode], set[RangeNode], Callable[[], str], Iterator[int]], dict[RangeNode, RangeNode] | None]


def order_by_stage(g: RangeGraph, fresh: Callable[[], str]) -> RangeGraph:
  """Write every store of map results in the order of the stages that read it, including inside nested graphs."""
  return _rewrite(g, fresh, (_fill, _tile, _by_stage))


def align_maps(g: RangeGraph, fresh: Callable[[], str]) -> RangeGraph:
  """Cut and join maps so that each runs over the stages its readers want, including inside nested graphs.

  Splitting stores can expose regular reads under a mask. Order those pieces too before cutting maps.
  """
  return _rewrite(g, fresh, (_join, _fill, _by_stage, _cut, _local_args, _cut, _join, _forward))


def _rewrite(g: RangeGraph, fresh: Callable[[], str], rewrites: Sequence[_Rule]) -> RangeGraph:
  ids = fresh_ids(g.roots)

  @cache
  def graph(g: RangeGraph) -> RangeGraph:
    roots = list(g.roots)
    if any(map(_is_map, toposort(roots))):
      for rewrite in rewrites:
        done: set[RangeNode] = set()
        while (mapping := rewrite(roots, set(toposort(roots[: len(g.hoisted)])), done, fresh, ids)) is not None:
          roots = [substitute_values(r, mapping) for r in roots]
    order = toposort(roots)
    nested: dict[RangeNode, RangeNode] = {}
    for n in order:
      args, attrs = tuple(nested[a] for a in n.args), n.attrs
      if n.op in CONTROL:
        attrs = dict(attrs)
        map_subgraphs(attrs, lambda b, _: graph(b))
      nested[n] = n if args == n.args and attrs is n.attrs else RangeNode(n.op, args, attrs, dtype=n.dtype)
    return g.with_roots([nested[r] for r in roots])

  return graph(g)


def _fill(
  roots: list[RangeNode], once: set[RangeNode], done: set[RangeNode], fresh: Callable[[], str], ids: Iterator[int]
) -> dict[RangeNode, RangeNode] | None:
  """Let the entries of a map that a mask leaves out move with the stages as the others do, since nothing reads them."""
  for stmt in toposort(roots):
    if stmt.op != RangeOp.STORE or stmt in done:
      continue
    done.add(stmt)
    mapping: dict[RangeNode, RangeNode] = {}
    for chosen in toposort(stmt.args[1:], scalar_args):
      if chosen.op != ProgramOp.SELECT or not static(chosen.args[0]):
        continue
      mask, value, other = chosen.args
      moved: dict[RangeNode, RangeNode] = {}
      for n in toposort((value,), scalar_args):
        if n.op == RangeOp.INDEX and _is_map(n.args[0]) and static(n.args[1]):
          free, shape = box_of((n.args[1], mask))
          if any(r.args for r in free) or np.prod(shape, dtype=float) > TABULATE_LIMIT:
            continue
          position, present = tabulate((n.args[1], mask), free, shape)
          if present.any() and not present.all() and (at := simplify(_moving(position, present, free))) is not n.args[1]:
            moved[n] = index(n.args[0], at)
      if moved:  # the same read may also stand outside the mask, which now hides more than zeros
        attrs = {k: v for k, v in chosen.attrs.items() if k != "support"}
        mapping[chosen] = RangeNode(chosen.op, (mask, substitute(value, moved), other), attrs, dtype=chosen.dtype)
    if mapping:
      dest, at, value, *loops = stmt.args
      done.add(new := RangeNode(stmt.op, (dest, at, substitute(value, mapping), *loops), stmt.attrs, dtype=stmt.dtype))
      return {stmt: new}
  return None


def _moving(chosen: np.ndarray, present: np.ndarray, free: tuple[RangeNode, ...]) -> RangeNode:
  """The source each entry reads, where the entries that are not ``present`` take the same steps as the others."""
  for axis, r in enumerate(free):
    at, there = np.moveaxis(chosen, axis, 0), np.moveaxis(present, axis, 0)
    steps = np.unique(np.diff(at, axis=0)[:, there[0]])
    if len(steps) == 1 and (there == there[0]).all():
      return _moving(at[0], there[0], free[:axis] + free[axis + 1 :]) + (r - int(bounds(r)[0])) * int(steps[0])
  return source_map(chosen, present, free)


def _tile(
  roots: list[RangeNode], once: set[RangeNode], done: set[RangeNode], fresh: Callable[[], str], ids: Iterator[int]
) -> dict[RangeNode, RangeNode] | None:
  """Loop over the rows, then the entries of a row, where a store finds what it reads of a map with ``/`` and ``%``."""
  for stmt in toposort(roots):
    if stmt.op != RangeOp.STORE or stmt.attrs or len(stmt.args) == 3 or any(r.args for r in stmt.args[3:]):
      continue
    if not any(_is_map(n.args[0]) for n in _scalar_reads(stmt)):
      continue
    dest, position, value, *loops = stmt.args
    widths: dict[RangeNode, int] = {}
    for n in toposort((position, value), scalar_args):
      if n.op in (ProgramOp.DIV, ProgramOp.MOD) and n.args[0] in loops and is_const(n.args[1]):
        widths[n.args[0]] = math.lcm(widths.get(n.args[0], 1), int(n.args[1].attrs["value"]))
    for r, width in widths.items():
      size = length(domain_of(r))
      if size is not None and isinstance(domain_of(r), (Dense, SparseSlot)) and 1 < width < size and size % width == 0:
        row, entry = range_(next(ids), Dense(size // width)), range_(next(ids), Dense(width))
        position, value = (replace_ranges(n, {r: row * width + entry}) for n in (position, value))
        loops = [q for s in loops for q in ((row, entry) if s is r else (s,))]
    position, value = (row_tables(n, loops[0]) for n in (position, value))
    if (new := store(dest, position, value, loops)) is not stmt:
      return {stmt: new}
  return None


def _by_stage(
  roots: list[RangeNode], once: set[RangeNode], done: set[RangeNode], fresh: Callable[[], str], ids: Iterator[int]
) -> dict[RangeNode, RangeNode] | None:
  """Write a store of map results once for each loop that reads it, in the order of that loop's steps."""
  order = toposort(roots)
  reads, whole = _reads(order, roots)
  effects: dict[RangeNode, bool] = {}
  for stmt in reversed(order):
    if stmt.op != RangeOp.STORE or stmt in whole or stmt in once or not reads[stmt] or buffer_of(stmt) in done:
      continue
    pieces = [stmt]
    while pieces[-1].args[0].op == RangeOp.STORE:
      pieces.append(pieces[-1].args[0])
    if any(is_update(p) or affine_box(p.args[1], p.args[3:]) is None for p in pieces):
      continue
    before = [w for p in pieces for w in _map_windows(p)]
    aligned = None not in before
    if before and aligned and len(pieces) == 1 or (frames := _frames(reads[stmt])) is None or before and aligned and len(frames) == 1:
      continue
    mapping: dict[RangeNode, RangeNode] = {}
    follows = not before and len(pieces) > 1 and len(frames) > 1
    for frame in frames:
      offsets = np.array(sorted(frame.offsets))
      width = len(offsets)
      k, e = (range_(next(ids), Dense(n)) if n > 1 else const(0) for n in (frame.steps, width))
      memo: dict[RangeNode, RangeNode] = {}
      at = simplify(k * frame.stride + index(table(offsets), e), memo)
      value = (_stage_slice(stmt, at) if before and not effectful(stmt, effects) else None) or read_store(stmt, at, memo)
      if k not in ranges(value):
        follows |= frame.steps > 1  # one row serves every step
        k = const(0)
      loops = [r for r in (k, e) if r.op == RangeOp.RANGE]
      done.add(buffer := param(fresh(), (frame.steps if loops[:1] == [k] else 1) * width, stmt.dtype, "private"))
      moved = store(buffer, simplify(k * width + e), value, loops)
      follows |= any(_walks(n, k) for n in _scalar_reads(moved) if _is_map(n.args[0]))
      for node, (axis, rest, data) in frame.reads.items():
        place = from_box(np.searchsorted(offsets, data), rest)
        mapping[node] = index(moved, simplify(place if axis is None or k.op == RangeOp.CONST else axis * width + place))
    # The new order helps only when a loop then steps through a map, or needs one row instead of one per step.
    if follows:
      return mapping
    done.add(buffer_of(stmt))
  return None


@dataclass
class _Frame:
  """Entries of a store that one loop of ``steps`` reads: ``offsets`` at its first step, ``stride`` further at each next one."""

  steps: int
  stride: int
  offsets: set[int]
  reads: dict[RangeNode, tuple[RangeNode | None, tuple[RangeNode, ...], np.ndarray]]

  def entries(self) -> np.ndarray:
    return (np.arange(self.steps)[:, None] * self.stride + np.array(sorted(self.offsets))).ravel()


def _frames(reads: Sequence[_Read]) -> list[_Frame] | None:
  """The entries each loop reads, or None when a read moves irregularly or two loops read the same entry."""
  frames: list[_Frame] = []
  for read in reads:
    if read.node is None or not static(position := read.node.args[1]):
      return None
    free, shape = box_of((position,))
    if np.prod(shape, dtype=float) > TABULATE_LIMIT:
      return None
    (data,) = tabulate((position,), free, shape)
    axis = _stage_axis(read.by)
    steps, stride, rest = 1, 0, free
    if axis is not None and axis in free and shape[free.index(axis)] > 1:
      moved = np.moveaxis(data, free.index(axis), 0)
      step = np.diff(moved, axis=0)
      if (step == step.flat[0]).all() and step.flat[0] > 0:
        steps, stride, data, rest = moved.shape[0], int(step.flat[0]), moved[0], tuple(r for r in free if r is not axis)
    frame = _Frame(steps, stride, set(data.ravel().tolist()), {read.node: (axis if steps > 1 else None, rest, data)})
    for other in [f for f in frames if (f.steps, f.stride) == (steps, stride) and not f.offsets.isdisjoint(frame.offsets)]:
      frames.remove(other)
      frame.offsets |= other.offsets
      frame.reads |= other.reads
    frames.append(frame)
  entries = np.concatenate([f.entries() for f in frames])
  return frames if len(np.unique(entries)) == len(entries) else None


def _walks(read: RangeNode, k: RangeNode) -> bool:
  """Whether ``read`` moves on by one row of a map at each step of ``k``, also inside a sum over the entries of a row."""
  source, position = read.args
  nodes = [r for r in toposort((position,)) if r.op == RangeOp.RANGE]
  loops, sums = [r for r in nodes if not r.args], [r for r in nodes if r.args]
  if k not in loops or not static(position) or any(not isinstance(domain_of(q), Compressed) or not ranges(q.args[0]) <= set(loops) for q in sums):
    return False
  shape = [length(domain_of(r)) or 0 for r in loops]
  if np.prod(shape, dtype=float) > TABULATE_LIMIT:
    return False
  env, filled = dict(zip(loops, np.indices(shape), strict=True)), np.ones(shape, dtype=bool)
  for q in sums:  # the first entry of each row stands for the others
    assert isinstance(domain := domain_of(q), Compressed)
    ptr, rows = np.asarray(domain.ptr), evaluate(q.args[0], env)
    filled &= ptr[rows + 1] > ptr[rows]
    env[q] = np.minimum(ptr[rows], ptr[-1] - 1)
  row = evaluate(position, env) // source.attrs["sizes"][source.attrs["output"]] - env[k]
  row = np.moveaxis(np.where(filled, row, -1), loops.index(k), 0)
  return bool((row == row[0]).all())


def _cut(
  roots: list[RangeNode], once: set[RangeNode], done: set[RangeNode], fresh: Callable[[], str], ids: Iterator[int]
) -> dict[RangeNode, RangeNode] | None:
  """Run a map once for each range of steps that its readers want, and not at the steps nothing reads."""
  order = toposort(roots)
  reads, whole = _reads(order, roots)
  for outs in _maps(order, once):
    attrs = next(iter(outs.values())).attrs
    wanted = {n: [(r, _window(r, attrs["sizes"][j])) for r in reads[n]] for j, n in outs.items()}
    windows = {w for found in wanted.values() for _, w in found}
    if None in windows or any(n in whole for n in outs.values()) or not windows or windows == {_Window(0, attrs["length"])}:
      continue
    ordered = sorted(w for w in windows if w is not None)
    if any(a.start + a.steps > b.start for a, b in zip(ordered, ordered[1:])):
      continue
    # A cut pays where a loop can then fill an output or the argument of a map. A private array holds every stage,
    # whichever loop fills it.
    pays = any(w.steps > 1 and (r.node is None or buffer_of(r.by).attrs["kind"] == "output") for found in wanted.values() for r, w in found if w)
    copied = (len(ordered) - 1) * len(toposort(attrs["body"].roots))
    if copied and (not pays or copied > ScheduleTarget.copied_body_nodes):
      continue
    pieces: dict[_Window, dict[int, RangeNode]] = {}
    for w in ordered:
      new = {
        **attrs,
        "invocation": fresh(),
        "length": w.steps,
        "range": range_(next(ids), Mapped(w.steps), axis_type=attrs["range"].attrs["axis_type"]),
        "starts": tuple(a + b * w.start for a, b in zip(attrs["starts"], attrs["strides"], strict=True)),
        "outputs": tuple((j, param(fresh(), attrs["sizes"][j] * w.steps, buf.dtype, "private")) for j, buf in attrs["outputs"]),
      }
      node = next(iter(outs.values()))
      pieces[w] = {j: RangeNode(node.op, node.args, {**new, "output": j, "size": buf.attrs["size"]}, dtype=buf.dtype) for j, buf in new["outputs"]}
    mapping: dict[RangeNode, RangeNode] = {}
    sliced: dict[str, dict[int, tuple[RangeNode, int]]] = defaultdict(dict)
    for j, n in outs.items():
      for read, w in wanted[n]:
        assert w is not None
        if read.node is not None:
          mapping[read.node] = index(pieces[w][j], simplify(read.node.args[1] - w.start * attrs["sizes"][j]))
        else:
          sliced[read.by.attrs["invocation"]][read.slot] = pieces[w][j], w.start * attrs["sizes"][j]
    for n in order:
      if n.op in CONTROL and n.attrs["invocation"] in sliced:
        args, starts = list(n.args), list(n.attrs["starts"])
        for slot, (piece, shift) in sliced[n.attrs["invocation"]].items():
          args[n.attrs["n_carry"] + slot], starts[slot] = piece, starts[slot] - shift
        mapping[n] = RangeNode(n.op, tuple(args), {**n.attrs, "starts": tuple(starts)}, dtype=n.dtype)
    return mapping
  return None


def _join(
  roots: list[RangeNode], once: set[RangeNode], done: set[RangeNode], fresh: Callable[[], str], ids: Iterator[int]
) -> dict[RangeNode, RangeNode] | None:
  """Run two maps over the same steps as one when they fill the same rows, or when one reads the other at its own step.

  Two maps that read the same slices also join when their readers want the same steps and lanes can run both bodies or neither.
  """
  order = toposort(roots)
  maps = {next(iter(outs.values())).attrs["invocation"]: outs for outs in _maps(order, once)}
  reads, whole = _reads(order, roots)
  feeds: dict[str, set[tuple[RangeNode, int]]] = defaultdict(set)
  for key, outs in maps.items():
    for j, n in outs.items():
      attrs = n.attrs
      for read in reads[n]:
        if read.node is not None and (axis := _stage_axis(read.by)) and _window(read, attrs["sizes"][j]) == _Window(0, attrs["length"]):
          along, written = (linear(position)[0].get(axis, 0) for position in (read.node.args[1], read.by.args[1]))
          if along:
            feeds[key].add((buffer_of(read.by), written * attrs["sizes"][j] // along))
  below: dict[RangeNode, set[str]] = {}
  for n in order:
    below[n] = set().union(*(below[a] for a in n.args), {n.attrs["invocation"]} if n.op in CONTROL else ())

  @cache
  def prologue(body: RangeGraph) -> set[RangeNode]:
    return set(toposort(body.hoisted))

  @cache
  def demand(key: str) -> tuple[Set[_Slice], set[int], bool]:
    """The slices a map reads, the steps its readers want, and whether lanes can run its body."""
    outs = maps[key]
    first = next(iter(outs.values()))
    full = _Window(0, first.attrs["length"])
    steps: set[int] = set()
    for j, n in outs.items():
      for w in [full] if n in whole else [_window(read, n.attrs["sizes"][j]) or full for read in reads[n]]:
        steps.update(range(w.start, w.start + w.steps))
    stores = [n for n in toposort(first.attrs["body"].roots) if n.op == RangeOp.STORE]
    return _slices(first).keys(), steps, all(lane_eligible(n.args[2], mapped_body=True) for n in stores)

  keys = list(maps)
  for i, a in enumerate(keys):
    for b in keys[i + 1 :]:
      first, second = (next(iter(maps[key].values())) for key in (a, b))
      if first.attrs["length"] != second.attrs["length"] or _kind(maps[a]) != _kind(maps[b]):
        continue
      consumer = second.attrs["body"]
      direct = {
        s: n
        for s, n in enumerate(second.args)
        if n in maps[a].values()
        and consumer.inputs[s] not in prologue(consumer)
        and _window(_Read(second, None, s), n.attrs["sizes"][n.attrs["output"]]) == _Window(0, first.attrs["length"])
      }
      if any(a in below[n] for s, n in enumerate(second.args) if s not in direct) or any(b in below[n] for n in first.args):
        continue
      if not direct and feeds[a].isdisjoint(feeds[b]) and demand(a) != demand(b):
        continue
      return _joined(maps[a], maps[b], direct, fresh, ids)
  return None


def _slices(node: RangeNode) -> dict[_Slice, RangeNode]:
  """The slices of its arguments that each step of a map reads, as (argument, start, stride, size), with the input that takes each."""
  attrs = node.attrs
  return {
    (arg, start, stride, formal.attrs["size"]): formal
    for arg, formal, start, stride in zip(node.args, attrs["body"].inputs, attrs["starts"], attrs["strides"], strict=True)
  }


def _joined(
  a: dict[int, RangeNode], b: dict[int, RangeNode], direct: dict[int, RangeNode], fresh: Callable[[], str], ids: Iterator[int]
) -> dict[RangeNode, RangeNode]:
  first, second = (next(iter(outs.values())) for outs in (a, b))
  one, two = first.attrs, second.attrs
  body, other = one["body"], two["body"]
  slices = _slices(first)
  args, inputs, starts, strides = list(first.args), list(body.inputs), list(one["starts"]), list(one["strides"])
  copy: dict[RangeNode, RangeNode] = {}
  for s, (arg, formal, start, stride) in enumerate(zip(second.args, other.inputs, two["starts"], two["strides"], strict=True)):
    if s in direct:
      result = body.stores[direct[s].attrs["output"]]
      size = formal.attrs["size"]
      if size == direct[s].attrs["sizes"][direct[s].attrs["output"]]:
        copy[formal] = result
      else:
        entry = range_(next(ids), Dense(size))
        copy[formal] = store(param(fresh(), size, formal.dtype, "private"), entry, index(result, entry + start), [entry])
    elif (same := slices.get((arg, start, stride, formal.attrs["size"]))) is not None:
      copy[formal] = same
    else:
      copy[formal] = _fresh_param(formal, fresh)
      args, inputs, starts, strides = [*args, arg], [*inputs, copy[formal]], [*starts, start], [*strides, stride]
  # The bodies may be of one function, so everything that has a name gets a new one.
  invocations: dict[str, str] = defaultdict(fresh)
  known, reusable = {_unnamed(n): n for n in _values(body)}, set(_values(other))
  for n in toposort(other.roots):
    if n in copy:
      continue
    new, attrs = tuple(copy[x] for x in n.args), n.attrs
    if n.op == RangeOp.PARAM:
      copy[n] = _fresh_param(n, fresh)
      continue
    if n.op == RangeOp.RANGE:
      attrs = {**attrs, "id": next(ids)}
    elif n.op in CONTROL:
      for _, buf in attrs["outputs"]:
        copy.setdefault(buf, _fresh_param(buf, fresh))
      attrs = {**attrs, "invocation": invocations[attrs["invocation"]], "outputs": tuple((j, copy[buf]) for j, buf in attrs["outputs"])}
    copy[n] = RangeNode(n.op, new, attrs, dtype=n.dtype)
    if n in reusable:
      copy[n] = known.get(_unnamed(copy[n]), copy[n])
  count, hoisted, roots = len(body.outputs), len(other.hoisted), [copy[r] for r in other.roots]
  graph = replace(
    body,
    inputs=tuple(inputs),
    outputs=(*body.outputs, *(copy[o] for o in other.outputs)),
    stores=(*body.stores, *roots[hoisted:]),
    hoisted=(*body.hoisted, *roots[:hoisted]),
    sparse=body.sparse or other.sparse,
  )
  attrs = {
    **one,
    "invocation": fresh(),
    "body": graph,
    "starts": tuple(starts),
    "strides": tuple(strides),
    "sizes": (*one["sizes"], *two["sizes"]),
    "count_output": one["count_output"] + two["count_output"],
    "outputs": (*one["outputs"], *((count + j, buf) for j, buf in two["outputs"])),
  }
  new = {j: RangeNode(first.op, tuple(args), {**attrs, "output": j, "size": buf.attrs["size"]}, dtype=buf.dtype) for j, buf in attrs["outputs"]}
  return {**{n: new[j] for j, n in a.items()}, **{n: new[count + j] for j, n in b.items()}}


def _values(body: RangeGraph) -> list[RangeNode]:
  """The statements of ``body``, other than its roots, whose buffer no other statement goes on to update."""
  order = toposort(body.roots)
  taken = {*body.roots, *(n.args[0] for n in order if n.op == RangeOp.STORE)}
  return [n for n in order if n.op == RangeOp.STORE and n.args[0].op == RangeOp.PARAM and n not in taken]


def _unnamed(stmt: RangeNode) -> RangeNode:
  """``stmt`` without the names of its buffer and ranges, the same node for two statements that compute the same."""
  dest = _fresh_param(stmt.args[0], str)
  return _renumber([RangeNode(stmt.op, (dest, *stmt.args[1:]), stmt.attrs, dtype=stmt.dtype)], set(), fresh_ids(()))[0]


def _fresh_param(buffer: RangeNode, fresh: Callable[[], str]) -> RangeNode:
  return param(fresh(), buffer.attrs["size"], buffer.dtype, buffer.attrs["kind"], buffer.attrs.get("entries"))


def _choose(cond: RangeNode, yes: RangeNode, no: RangeNode) -> RangeNode:
  """Keep operations that both pieces perform outside the choice, including reads of the same value."""

  @cache
  def choose(a: RangeNode, b: RangeNode) -> RangeNode:
    if a is b:
      return a
    if a.op == b.op == RangeOp.INDEX and a.attrs == b.attrs and a.args[0] is b.args[0] and static(a.args[1]) and static(b.args[1]):
      return index(a.args[0], choose(a.args[1], b.args[1]))
    if a.op == b.op and a.attrs == b.attrs and a.dtype == b.dtype and isinstance(a.op, ProgramOp):
      args = tuple(zip(a.args, b.args, strict=True))
      if all(x.dtype == y.dtype for x, y in args):
        return RangeNode(a.op, tuple(choose(x, y) for x, y in args), a.attrs, dtype=a.dtype)
    return alu(ProgramOp.SELECT, cond, a, b)

  return choose(yes, no)


def _copied_value(source: RangeNode) -> RangeNode | None:
  """The source of a whole copy, which keeps the same positions."""
  dest, at, value, *axes = source.args
  if dest.op == RangeOp.PARAM and value.op == RangeOp.INDEX and value.args[1] is at and axes == [at] and length(domain_of(at)) == dest.attrs["size"]:
    return value.args[0]
  return None


def _stage_slice(source: RangeNode, position: RangeNode, shared: Set[RangeNode] = frozenset()) -> RangeNode | None:
  """Read a static slice of a store chain, recovering a regular read across the pieces that wrote it."""
  free, shape = box_of((position,))
  if any(r.args for r in free) or math.prod(shape) > TABULATE_LIMIT:
    return None
  (requested,) = tabulate((position,), free, shape)
  left = np.ones(shape, dtype=bool)
  value = None
  first = source
  while source.op == RangeOp.STORE and (source is first or source not in shared):
    dest, at, body, *axes = source.args
    if is_update(source) or not static(at) or any(r.args for r in axes):
      return None
    if (copied := _copied_value(source)) is not None:
      source = copied
      continue
    own, dims = box_of((at,))
    if set(own) != set(axes) or math.prod(dims) > TABULATE_LIMIT:
      return None
    (written,) = tabulate((at,), own, dims)
    order = np.argsort(written, axis=None)
    keys = written.ravel()[order]
    if not keys.size or (np.diff(keys) == 0).any():
      return None
    at = np.minimum(np.searchsorted(keys, requested), len(keys) - 1)
    here = left & (keys[at] == requested)
    if here.any():
      coords = np.unravel_index(order[at], dims) if own else ()
      facts = {r: _moving(coord + int(bounds(r)[0]), here, free) for r, coord in zip(own, coords, strict=True)}
      part = simplify(substitute(body, facts))
      value = part if value is None else _choose(from_box(here, free), part, value)
      left &= ~here
      if not left.any():
        return value
    source = dest
  return None


def _disjoint_slices(reads: Sequence[_Read]) -> bool:
  """Whether distinct map arguments ask for separate parts of a value."""
  spans = []
  for read in reads:
    if read.node is not None:
      return False
    attrs = read.by.attrs
    start, stride = attrs["starts"][read.slot], attrs["strides"][read.slot]
    stop = start + stride * (attrs["length"] - 1)
    size = attrs["body"].inputs[attrs["n_carry"] + attrs["index"] + read.slot].attrs["size"]
    spans.append((min(start, stop), max(start, stop) + size))
  spans.sort()
  return all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))


def _local_args(
  roots: list[RangeNode], once: set[RangeNode], done: set[RangeNode], fresh: Callable[[], str], ids: Iterator[int]
) -> dict[RangeNode, RangeNode] | None:
  """Make a map compute the private argument slices that several stores assemble from mapped results."""
  order = toposort(roots)
  reads, whole = _reads(order, roots)
  mapped: set[RangeNode] = set()
  seen, shared = set(roots), set(roots)
  for node in order:
    if _is_map(node) or any(arg in mapped for arg in node.args):
      mapped.add(node)
    for arg in node.args:
      if arg.op == RangeOp.STORE:
        if arg in seen:
          shared.add(arg)
        seen.add(arg)

  @cache
  def projects_pieces(arg: RangeNode) -> bool:
    if arg in whole or not _disjoint_slices(reads[arg]):
      return False
    writer = arg
    while writer.op == RangeOp.STORE and (copied := _copied_value(writer)) is not None:
      writer = copied
    return writer.op == RangeOp.STORE and writer.args[0].op == RangeOp.STORE

  effects: dict[RangeNode, bool] = {}
  for outs in _maps(order, once):
    loop = _Loop(outs, fresh, ids)
    for arg, formal, start, step in zip(loop.node.args, loop.body.inputs, loop.attrs["starts"], loop.attrs["strides"], strict=True):
      if arg.op != RangeOp.STORE or arg not in mapped or step < formal.attrs["size"] or not projects_pieces(arg) or effectful(arg, effects):
        continue
      size = formal.attrs["size"]
      e = range_(next(ids), Dense(size))
      value = _stage_slice(arg, simplify(loop.k * step + e + start), shared)
      if value is None or not any(_is_map(n.args[0]) for n in toposort((value,), scalar_args) if n.op == RangeOp.INDEX):
        continue
      if (value := loop.move(value)) is not None:
        loop.locals[formal] = store(param(fresh(), size, formal.dtype, "private"), e, value, [e])
    if loop.locals:
      joined = loop.finish()
      return {n: joined[j] for j, n in outs.items()}
  return None


def _forward(
  roots: list[RangeNode], once: set[RangeNode], done: set[RangeNode], fresh: Callable[[], str], ids: Iterator[int]
) -> dict[RangeNode, RangeNode] | None:
  """Give a map one row of an argument whose rows are the same at every step."""
  order = toposort(roots)
  for outs in _maps(order, once):
    first = next(iter(outs.values()))
    attrs = first.attrs
    args, starts, strides = list(first.args), list(attrs["starts"]), list(attrs["strides"])
    for i, (source, formal) in enumerate(zip(first.args, attrs["body"].inputs, strict=True)):
      if source.op != RangeOp.STORE or is_update(source) or source.args[0].op == RangeOp.STORE or source.args[0].attrs["kind"] != "private":
        continue
      if (box := affine_box(source.args[1], source.args[3:])) is None:
        continue
      size = formal.attrs["size"]
      k, e = (range_(next(ids), Dense(n)) if n > 1 else const(0) for n in (attrs["length"], size))
      value = substitute(source.args[2], box_coords(box, simplify(k * strides[i] + e + starts[i])))
      if k not in ranges(value) and size < source.args[0].attrs["size"]:
        args[i] = store(param(fresh(), size, source.dtype, "private"), e, value, [e] if size > 1 else [])
        starts[i] = strides[i] = 0
    if args != list(first.args):
      new = {**attrs, "starts": tuple(starts), "strides": tuple(strides)}
      return {n: RangeNode(n.op, tuple(args), {**new, "output": j, "size": n.attrs["size"]}, dtype=n.dtype) for j, n in outs.items()}
  return None


def _is_map(n: RangeNode) -> bool:
  return n.op == RangeOp.CALL and n.attrs["kind"] == "loop" and isinstance(domain_of(n.attrs["range"]), Mapped) and all(n.attrs["sizes"])


def _maps(order: Sequence[RangeNode], once: set[RangeNode]) -> list[dict[int, RangeNode]]:
  """The outputs of every map that only computes values, by output number."""
  found: dict[str, dict[int, RangeNode]] = defaultdict(dict)
  for n in order:
    if _is_map(n) and n not in once:
      found[n.attrs["invocation"]][n.attrs["output"]] = n
  effects: dict[RangeNode, bool] = {}
  return [
    outs
    for outs in found.values()
    if not (first := next(iter(outs.values()))).attrs["index"]
    and "opaque" not in (first.attrs["lowering"], first.attrs["body"].lowering)
    and not any(effectful(r, effects) for r in first.attrs["body"].roots)
  ]


def _kind(outs: dict[int, RangeNode]) -> tuple[str, str, bool]:
  """What two maps need in common to run as one: their hints, and whether a call or a loop in the body keeps them out of lanes."""
  attrs = next(iter(outs.values())).attrs
  return attrs["lowering"], attrs["body"].lowering, any(n.op in CONTROL for n in toposort(attrs["body"].roots))


def _reads(order: Sequence[RangeNode], roots: Sequence[RangeNode]) -> tuple[dict[RangeNode, list[_Read]], set[RangeNode]]:
  """The reads of every statement's result, and the statements that something else needs whole."""
  found: dict[RangeNode, list[_Read]] = defaultdict(list)
  whole = set(roots)
  seen: set[tuple[str, int]] = set()
  for n in order:
    if n.op == RangeOp.STORE:
      whole.add(n.args[0])
      for m in _scalar_reads(n):
        found[m.args[0]].append(_Read(n, m))
    elif n.op in CONTROL and n.attrs["kind"] == "loop":
      nc = n.attrs["n_carry"]
      for i, a in enumerate(n.args):
        if (key := (n.attrs["invocation"], i)) in seen:
          continue
        seen.add(key)
        if nc <= i < nc + len(n.attrs["starts"]):
          found[a].append(_Read(n, None, i - nc))
        else:
          whole.add(a)
    elif n.op not in (RangeOp.INDEX, RangeOp.RANGE, RangeOp.REDUCE, RangeOp.CONST, RangeOp.PARAM) and isinstance(n.op, RangeOp):
      whole.update(n.args)
  return found, whole


def _scalar_reads(stmt: RangeNode) -> list[RangeNode]:
  return [n for n in toposort(stmt.args[1:], scalar_args) if n.op == RangeOp.INDEX]


def _stage_axis(stmt: RangeNode) -> RangeNode | None:
  return stmt.args[3] if len(stmt.args) > 3 and isinstance(domain_of(stmt.args[3]), Dense) else None


def _window(read: _Read, size: int) -> _Window | None:
  """The rows of ``size`` entries that ``read`` reads, one after another at the steps of its loop or all in one row."""
  if read.node is None:
    attrs = read.by.attrs
    start, step = attrs["starts"][read.slot], attrs["strides"][read.slot]
    width = attrs["body"].inputs[attrs["n_carry"] + attrs["index"] + read.slot].attrs["size"]
    if step not in (0, size) or start // size != (start + width - 1) // size:
      return None
    return _Window(start // size, attrs["length"] if step else 1)
  axis = _stage_axis(read.by)
  terms, constant = linear(read.node.args[1])
  steps, inside = 1, 0
  # The first loop of a store counts the rows, or their entries one after another.
  if axis is not None and (along := terms.get(axis, 0)) > 0 and size % along == 0 and (count := length(domain_of(axis)) or 0) * along % size == 0:
    del terms[axis]
    steps, inside = count * along // size, size - along
    if any(axis in ranges(t) for t in terms):
      return None
  low, high = bounds(combine(terms, constant))
  return _Window(int(low // size), steps) if 0 <= low <= high < 2**40 and low // size == (high + inside) // size else None


def _map_windows(stmt: RangeNode) -> list[_Window | None]:
  """The steps of each map result that ``stmt`` reads."""
  return [_window(_Read(stmt, n), m.attrs["sizes"][m.attrs["output"]]) for n in _scalar_reads(stmt) if _is_map(m := n.args[0])]
