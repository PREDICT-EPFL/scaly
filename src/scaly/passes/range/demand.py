"""Find which entries are read and when, so that only those are computed."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from functools import cache, partial, reduce

import numpy as np

from ...ir.program import ProgramOp
from ...ir.range import (
  CONTROL,
  STATEMENTS,
  AxisType,
  Carried,
  Dense,
  RangeGraph,
  RangeNode,
  RangeOp,
  alu,
  const,
  domain_of,
  effectful,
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
from ...ir.types import dtypes
from .symbolic import (
  WORK_LIMIT,
  ScalarReads,
  apart,
  bounds,
  box_of,
  buffer_of,
  from_box,
  is_const,
  ranges,
  scalar_args,
  simplify,
  specialize,
  statement_order,
  static,
  substitute,
  tabulate,
)

_WHEN = -2  # the id of every range that is a test, so that two of the same test are the same range
_ALWAYS, _NEVER = const(True, dtypes.bool_), const(False, dtypes.bool_)


def invocation(node: RangeNode) -> RangeNode | str:
  """All the results of a call or loop run together."""
  return node.attrs["invocation"] if node.op in CONTROL else node


def _not(cond: RangeNode) -> RangeNode:
  if cond is _ALWAYS or cond is _NEVER:
    return _NEVER if cond is _ALWAYS else _ALWAYS
  return cond.args[0] if cond.op == ProgramOp.NOT else alu(ProgramOp.NOT, cond)


def _leaves(op: ProgramOp, node: RangeNode) -> list[RangeNode]:
  """The terms of a nested ``and`` or ``or``."""
  return [t for t in toposort((node,), lambda n: n.args if n.op == op else ()) if t.op != op]


def _logic(op: ProgramOp, left: RangeNode, right: RangeNode) -> RangeNode:
  identity, absorbing = (_ALWAYS, _NEVER) if op == ProgramOp.AND else (_NEVER, _ALWAYS)
  if left is right or right is identity:
    return left
  if left is identity:
    return right
  if left is absorbing or right is absorbing or left is _not(right):
    return absorbing
  if op == ProgramOp.OR:  # a or (a and b) is a: a longer test would read more than it saves
    cases = {frozenset(_leaves(ProgramOp.AND, case)): case for case in _leaves(op, left)}
    for case in _leaves(op, right):
      terms = frozenset(_leaves(ProgramOp.AND, case))
      if not any(other <= terms for other in cases):
        cases = {**{other: c for other, c in cases.items() if not terms < other}, terms: case}
    return reduce(partial(alu, op), cases.values())
  return alu(op, left, right)


def _branch_value(value: RangeNode, cond: RangeNode, truth: bool) -> RangeNode:
  return specialize(value, {cond: const(truth, dtypes.bool_), _not(cond): const(not truth, dtypes.bool_)})


def choice(node: RangeNode) -> tuple[RangeNode, RangeNode, RangeNode] | None:
  """A condition that holds or not for a whole run of a store's inner loops, and the values written in either case."""
  if node.op == RangeOp.STORE and not is_update(node) and len(node.args) > 3:
    value = node.args[2]
    if value.op == ProgramOp.SELECT:
      cond, yes, no = value.args
      free = ranges(cond)
      if (
        not free
        or free <= set(node.args[3:-1])
        and all(isinstance(d := domain_of(r), Dense) and d.length and r.attrs["axis_type"] == AxisType.LOOP for r in node.args[3:])
      ):
        return cond, _branch_value(yes, cond, True), _branch_value(no, cond, False)
  return None


type Entries = frozenset[int] | None
_EMPTY: frozenset[int] = frozenset()


def _union(left: Entries, right: Entries) -> Entries:
  return None if left is None or right is None else left | right


def _grid(at: RangeNode, axes: tuple[RangeNode, ...]) -> np.ndarray | None:
  if not static(at):
    return None
  shape = tuple(max(0, int(hi - lo + 1)) for lo, hi in map(bounds, axes))
  if math.prod(shape) > WORK_LIMIT:
    return None
  try:
    return tabulate((at,), axes, shape)[0]
  except IndexError:  # an empty table has no entry for a point of the box that the loops never reach
    return None


def _entries(at: RangeNode) -> Entries:
  if is_const(at):
    return frozenset((int(at.attrs["value"]),))
  if not static(at):
    return None
  # A loop whose length varies reaches only part of its box.
  trips = {r: r.args[0] for r in ranges(at) if isinstance(d := domain_of(r), Carried) and d.trip and static(r.args[0])}
  axes, _ = box_of((at, *trips.values()))
  if (data := _grid(at, axes)) is None:
    return None
  reached = np.ones(data.shape, dtype=bool)
  for r, trip in trips.items():
    if (last := _grid(trip, axes)) is not None:
      reached &= np.moveaxis(np.moveaxis(last, axes.index(r), -1) > np.arange(data.shape[axes.index(r)]), -1, axes.index(r))
  return frozenset(map(int, np.unique(data[reached])))


def _affine(data: np.ndarray, axes: Sequence[RangeNode]) -> RangeNode | None:
  zero = (0,) * data.ndim
  base = int(data[zero])
  predicted = np.full(data.shape, base, dtype=np.int64)
  value = const(base)
  for dim, (n, axis) in enumerate(zip(data.shape, axes, strict=True)):
    if n < 2:
      continue
    unit = (*zero[:dim], 1, *zero[dim + 1 :])
    stride = int(data[unit]) - base
    if stride:
      predicted += stride * np.arange(n).reshape((*((1,) * dim), n, *((1,) * (data.ndim - dim - 1))))
      value = value + stride * axis
  return simplify(value) if np.array_equal(predicted, data) else None


def _cut(store: RangeNode, live: np.ndarray, readers: frozenset[RangeNode] | None) -> RangeNode:
  """``store`` writing only its ``live`` points: a smaller box, one shorter loop when each row is an interval, or a list of places.

  ``readers`` are the positions it is read at, or ``None`` when some are unknown.
  """
  loops = store.args[3:]
  kept = [np.flatnonzero(live.any(tuple(k for k in range(live.ndim) if k != axis))) for axis in range(live.ndim)]
  shifts = {
    r: range_(r.attrs["id"], Dense(len(k))) + int(k[0])
    for r, k in zip(loops, kept, strict=True)
    if isinstance(d := domain_of(r), Dense) and k[-1] - k[0] + 1 == len(k) < d.length
  }
  if shifts:
    live = live[tuple(slice(int(k[0]), int(k[-1]) + 1) if r in shifts else slice(None) for r, k in zip(loops, kept, strict=True))]
    store = _along(store, shifts, tuple(next(iter(ranges(shifts[r]))) if r in shifts else r for r in loops))
    loops = store.args[3:]
  if live.all():
    return store
  *outer, axis = loops
  # An interval with affine bounds can become one shorter loop without testing each point.
  trip = live.shape[-1]
  counts = np.count_nonzero(live, axis=-1)
  starts = np.where(counts, np.argmax(live, axis=-1), 0)
  columns = np.arange(trip)
  offset, stop = _affine(starts, outer), _affine(counts, outer)
  uid = axis.attrs["id"]
  if offset is not None and stop is not None and np.array_equal(live, (starts[..., None] <= columns) & (columns < (starts + counts)[..., None])):
    r = range_(uid, Dense(int(stop.attrs["value"]))) if is_const(stop) else range_(uid, Carried(trip, trip=True), stop)
    return _along(store, {axis: r + offset if offset is not const(0) else r}, (*outer, r))
  value = store.args[2]
  if value.op == RangeOp.INDEX or readers is None:  # a list of places costs more than the copies it saves
    return store
  # A product runs faster whole than a tenth of it does entry by entry. Another value stays a box
  # when its readers go over the whole box, since they then choose its entries with a mask.
  dense = any(isinstance(domain_of(r), Dense) for n in toposort((value,), scalar_args) if n.op == RangeOp.REDUCE for r in n.args[2:])
  if 10 * np.count_nonzero(live) <= live.size if dense else sum(math.prod(box_of((at,))[1]) for at in readers) < live.size:
    r = range_(uid, Dense(int(np.count_nonzero(live))))
    return _along(store, {a: index(table(k), r) for a, k in zip(loops, np.nonzero(live), strict=True)}, (r,))
  return store


def _along(store: RangeNode, mapping: dict[RangeNode, RangeNode], loops: tuple[RangeNode, ...]) -> RangeNode:
  dest, at, value = store.args[:3]
  return RangeNode(store.op, (dest, specialize(at, mapping), specialize(value, mapping), *loops), store.attrs, dtype=store.dtype)


def _terms(node: RangeNode) -> list[RangeNode] | None:
  """The terms of an ``and`` in the order to test them, when a loop among them may stop early."""
  if node.op != ProgramOp.AND or ranges(node):
    return None
  leaves = _leaves(ProgramOp.AND, node)
  loops = [t for t in leaves if any(n.op == RangeOp.REDUCE for n in toposort((t,), scalar_args))]
  if not any(n.op == RangeOp.REDUCE and n.attrs["kind"] == "all" for n in toposort(loops, scalar_args)):
    return None
  cheap = [t for t in leaves if t not in loops]
  # When one test fails early and another late, the first entry of each finds that out before any loop runs.
  firsts = [
    substitute(t.args[1], dict.fromkeys(t.args[2:], const(0)))
    for t in loops
    if len(loops) > 1 and t.op == RangeOp.REDUCE and all(isinstance(domain_of(r), Dense) and length(domain_of(r)) for r in t.args[2:])
  ]
  return [reduce(partial(alu, ProgramOp.AND), terms) for terms in (cheap, firsts) if terms] + loops


class InputDemand:
  """Which entries each internal procedure reads from its formal inputs."""

  def __init__(self, template: Callable[[str], RangeGraph | None]) -> None:
    self.template = template
    self.summary = cache(self._summary)

  def _summary(self, graph: RangeGraph) -> tuple[Entries, ...]:
    entries, _ = _read_entries(graph, self, cut=False)
    return tuple(entries.get(n, _EMPTY) for n in graph.inputs)

  def arguments(self, node: RangeNode) -> tuple[Entries, ...]:
    attrs = node.attrs
    kind = attrs["kind"]
    if kind == "call" and (graph := self.template(attrs["callee"])) is not None:
      return self.summary(graph)
    if kind == "cond":
      groups = [self.summary(graph) for graph in attrs["branches"]]
      return (None, *(_join(parts) for parts in zip(*groups, strict=True)))
    if kind == "loop":
      nc, count = attrs["n_carry"], max(1, attrs["length"])
      first = nc + attrs["index"]
      groups = [self.summary(attrs["body"])]
      if attrs["cond"] is not None:
        groups.append(self.summary(attrs["cond"]))
      wanted = [_join(parts) for parts in zip(*(group[first:] for group in groups), strict=True)]
      windows: list[Entries] = []
      for entries, start, step in zip(wanted, attrs["starts"], attrs["strides"], strict=True):
        if entries is None or step and count * len(entries) > WORK_LIMIT:
          windows.append(None)
        else:
          windows.append(frozenset(start + step * i + e for i in range(count if step and entries else 1) for e in entries))
      return (*(None,) * nc, *windows, *(None,) * (len(node.args) - nc - len(windows)))
    return (None,) * len(node.args)


def _join(groups: Sequence[Entries]) -> Entries:
  entries: Entries = _EMPTY
  for group in groups:
    entries = _union(entries, group)
  return entries


def _read_entries(
  g: RangeGraph, inputs: InputDemand, *, cut: bool, reshape: bool = False
) -> tuple[dict[RangeNode, Entries], dict[RangeNode, RangeNode]]:
  """The entries read of each buffer version, and what each private store becomes when it writes only those (with ``cut``)."""
  entries: dict[RangeNode, Entries] = {}
  stores: dict[RangeNode, RangeNode] = {}
  order = toposort(g.roots)
  regions = {a for n in order if n.op == RangeOp.SPARSE_CONTRACT for a in n.args}
  formals = set(g.inputs)
  reads = ScalarReads()
  effects: dict[RangeNode, bool] = {}
  places: dict[RangeNode, frozenset[RangeNode] | None] = {}  # the positions read, where they are all known

  def read(source: RangeNode, coords: Entries, at: frozenset[RangeNode] | None = None) -> None:
    if source.op == RangeOp.CONST or not cut and source not in formals:
      return
    entries[source] = _union(entries.get(source, _EMPTY), coords)
    if cut:
      known = places.get(source, frozenset())
      places[source] = None if at is None or known is None else known | at

  for root in g.roots:
    read(root, None)
  for stmt in reversed(order):
    if stmt.op in CONTROL:
      for arg, coords in zip(stmt.args, inputs.arguments(stmt), strict=True):
        read(arg, coords)
    if stmt.op not in (RangeOp.STORE, RangeOp.SPARSE_CONTRACT) or stmt in regions:
      continue
    # Every reader comes before its store in this walk, so what one version is read at is not needed after it.
    coords, found = entries.pop(stmt, _EMPTY), places.pop(stmt, None)
    before: Entries = None
    if stmt.op == RangeOp.STORE and cut and buffer_of(stmt).attrs["kind"] == "private" and not effectful(stmt.args[2], effects):
      dest, at, _, *loops = stmt.args
      if coords is None and dest.op == RangeOp.STORE and (size := buffer_of(dest).attrs["size"]) <= WORK_LIMIT:
        coords = frozenset(range(size))
      if coords == _EMPTY:
        dead = True
      elif coords is not None and not loops and is_const(at):
        position = int(at.attrs["value"])
        dead = position not in coords
        if not is_update(stmt):
          before = coords.difference((position,))
      else:
        written = _grid(at, tuple(loops)) if coords and all(not r.args for r in loops) else None
        if written is None:
          dead = found is not None and all(apart(place, at) for place in found)
          if not is_update(stmt):
            before = coords
        else:
          live = np.isin(written, tuple(coords or ()))
          dead = not np.any(live)
          if not dead and coords is not None and not is_update(stmt):
            before = coords.difference(map(int, written[live]))
            if reshape and not np.all(live) and not stmt.attrs:
              stores[stmt] = _cut(stmt, live, found)
      if dead:
        stores[stmt] = dest
        read(dest, coords, found)
        continue
    new = stores.get(stmt, stmt)
    for write in new.args if new.op == RangeOp.SPARSE_CONTRACT else (new,):
      read(write.args[0], before, None if found is None else found | {write.args[1]} if is_update(write) else found)
      for n in reads((*write.args[1:3], *(a for r in write.args[3:] for a in r.args))):
        source, position = n.args
        if source.op != RangeOp.CONST and (cut or source in formals):
          read(source, _entries(position), frozenset((position,)))
  return entries, stores


def _rebuild(g: RangeGraph, become: Callable[[RangeNode], RangeNode], nested: Callable[[RangeNode, RangeGraph], RangeGraph]) -> RangeGraph:
  """``g`` with each node replaced by what it becomes, written in terms of the nodes of ``g``, and with its nested graphs rewritten."""
  new: dict[RangeNode, RangeNode] = {}
  for n in toposort(tuple(map(become, g.roots)), lambda n: tuple(map(become, n.args))):
    attrs = n.attrs
    if n.op in CONTROL:
      attrs = dict(attrs)
      map_subgraphs(attrs, lambda b, _, n=n: nested(n, b))
    args = tuple(new[become(a)] for a in n.args)
    if n.op == RangeOp.INDEX and args[0].op == RangeOp.PARAM and args[0].attrs["kind"] == "private":
      new[n] = const(0, n.dtype)  # nothing writes the entry, so the read never runs
    else:
      new[n] = n if args == n.args and attrs is n.attrs else RangeNode(n.op, args, attrs, dtype=n.dtype)
  return g.with_roots([new[become(r)] for r in g.roots])


def _compact(g: RangeGraph) -> RangeGraph:
  """``g`` with each private buffer holding only the entries that are written, where every position stays as simple."""
  sites: dict[RangeNode, list[RangeNode]] = {}
  kept_whole: set[RangeNode] = set()
  nodes = toposort(g.roots)
  for n in nodes:
    if n.op in CONTROL or n.op == RangeOp.SPARSE_CONTRACT:
      kept_whole.update(map(buffer_of, (n, *n.args)))
    elif n.op in (RangeOp.STORE, RangeOp.INDEX) and (buffer := buffer_of(n.args[0])).op == RangeOp.PARAM and buffer.attrs["kind"] == "private":
      sites.setdefault(buffer, []).append(n)
  new: dict[RangeNode, RangeNode] = {}
  for buffer, uses in sites.items():
    size = buffer.attrs["size"]
    if buffer in kept_whole or not 1 < size <= WORK_LIMIT:
      continue
    axes = {n.args[1]: box_of((n.args[1],))[0] for n in uses}
    grids = {at: _grid(at, free) for at, free in axes.items()}
    written = np.zeros(size, dtype=bool)
    if any(grid is None or grid.size and not 0 <= grid.min() <= grid.max() < size for grid in grids.values()):
      continue
    for n in uses:
      if n.op == RangeOp.STORE:
        written[grids[n.args[1]]] = True
    if written.all() or not written.any():
      continue
    rank = np.cumsum(written) - 1
    moved = {at: from_box(rank[grid], axes[at]) for at, grid in grids.items()}
    if not all(written[grids[at]].all() for at in moved):
      continue
    new[buffer] = param(buffer.attrs["name"], int(written.sum()), buffer.dtype, "private")
    for n in uses:
      new[n] = RangeNode(n.op, (n.args[0], moved[n.args[1]], *n.args[2:]), n.attrs, dtype=n.dtype)
  return _rebuild(g, lambda n: new.get(n, n), lambda _, b: b) if new else g


def write_what_is_read(g: RangeGraph, inputs: InputDemand, *, reshape: bool = False) -> RangeGraph:
  """Write only the entries of private buffers that something reads, including inside nested graphs."""

  @cache
  def graph(g: RangeGraph) -> RangeGraph:
    _, stores = _read_entries(g, inputs, cut=True, reshape=reshape)

    def become(n: RangeNode) -> RangeNode:
      while n in stores and stores[n] is n.args[0]:
        n = n.args[0]
      return stores.get(n, n)

    new = _rebuild(g, become, lambda _, b: graph(b))
    return _compact(new) if reshape else new

  return graph(g)


def when(test: RangeNode) -> RangeNode:
  """A range of one step while ``test`` holds, and of none otherwise. The statement that has it runs only then."""
  return range_(_WHEN, Carried(1, trip=True), test)


def test_of(node: RangeNode) -> RangeNode | None:
  """The test that must hold for a statement to run."""
  tests = [a.args[0] for a in node.args if a.op == RangeOp.RANGE and a.attrs["id"] == _WHEN]
  assert len(tests) < 2, "a statement has one test"
  return tests[0] if tests else None


def always(node: RangeNode) -> RangeNode:
  """The statement without its test."""
  args = tuple(a for a in node.args if a.op != RangeOp.RANGE or a.attrs["id"] != _WHEN)
  return node if args == node.args else RangeNode(node.op, args, node.attrs, dtype=node.dtype)


def run_when_needed(g: RangeGraph, fresh: Callable[[], str]) -> RangeGraph:
  """Run each private statement only when a statement that runs reads it, and test the terms of an ``and`` one after another."""

  @cache
  def graph(g: RangeGraph) -> RangeGraph:
    flags: dict[RangeNode, RangeNode] = {}
    buffers: set[RangeNode] = set()

    def flag(n: RangeNode) -> RangeNode:
      # An ``and`` over loops becomes a flag that each later term updates while it still holds.
      if n not in flags:
        flags[n] = n
        if (terms := _terms(n)) is not None:
          flags[n] = param(fresh(), 1, dtypes.bool_, "private")
          buffers.add(flags[n])
          for k, term in enumerate(terms):
            flags[n] = index(store(flags[n].args[0] if k else flags[n], const(0), term, (when(flags[n]),) if k else ()), 0)
      return flags[n]

    # Lanes run together, so a body that runs in lanes cannot leave work out.
    g = _rebuild(g, flag, lambda n, b: b if n.attrs["kind"] == "loop" and n.attrs["range"].attrs["axis_type"] == AxisType.VECTOR else graph(b))
    needed = _needed(g, buffers)
    if not needed:
      return g

    def become(n: RangeNode) -> RangeNode:
      if (test := needed.get(invocation(n))) is None:
        return n
      if n.op == RangeOp.STORE:
        held = test if (own := test_of(n)) is None else _logic(ProgramOp.AND, test, own)
        dest, at, value, *loops = always(n).args
        return RangeNode(n.op, (dest, at, _branch_value(value, test, True), when(held), *loops), n.attrs, dtype=n.dtype)
      return RangeNode(n.op, (*n.args, when(test)), n.attrs, dtype=n.dtype)

    return _rebuild(g, become, lambda _, b: b)

  return graph(g)


def _needed(g: RangeGraph, flags: set[RangeNode]) -> dict[RangeNode | str, RangeNode]:
  """The test under which each private statement of ``g`` is read, for those that are not always read. ``flags`` holds the buffers of the flags."""
  statements = [n for n in statement_order(g.stores, set(statement_order(g.hoisted))) if n.op in STATEMENTS]
  first = {invocation(n): j for j, n in reversed(list(enumerate(statements)))}
  needed: dict[RangeNode | str, RangeNode] = {}
  tests: dict[RangeNode | str, RangeNode] = {}
  readers = ScalarReads()

  @cache
  def pure(node: RangeNode) -> bool:
    if node.attrs.get("pure"):
      return True
    kind = node.attrs["kind"]
    if kind not in {"loop", "cond"}:
      return False
    graphs: tuple[RangeGraph, ...] = node.attrs["branches"] if kind == "cond" else (node.attrs["body"], node.attrs["cond"])
    return all(pure(n) for graph in graphs if graph is not None for n in toposort(graph.roots) if n.op in CONTROL)

  def read(source: RangeNode, when: RangeNode) -> None:
    if source.op in STATEMENTS:
      key = invocation(source)
      needed[key] = _logic(ProgramOp.OR, needed.get(key, _NEVER), when)

  def reads(values: Sequence[RangeNode], when: RangeNode) -> None:
    for n in readers(values):
      read(n.args[0], when)

  def before(when: RangeNode, j: int) -> RangeNode:
    """What is known of ``when`` before statement ``j`` runs. A term that is not known yet may still hold."""
    known: dict[RangeNode, RangeNode] = {}
    means: dict[RangeNode, tuple[RangeNode, ...]] = {}

    def below(n: RangeNode) -> tuple[RangeNode, ...]:
      if n not in means:
        means[n] = n.args if n.op in (ProgramOp.AND, ProgramOp.OR) else ()
        if n.op == RangeOp.INDEX and n.args[0].op == RangeOp.STORE and first.get(n.args[0], -1) >= j:
          if buffer_of(n.args[0]) in flags:  # it held until this term, and the term holds
            dest, _, value, *_ = n.args[0].args
            means[n] = (value,) if dest in flags else (index(dest, 0), value)
      return means[n]

    for n in toposort((when,), below):
      if args := below(n):
        known[n] = known[args[0]] if len(args) == 1 else _logic(ProgramOp.OR if n.op == ProgramOp.OR else ProgramOp.AND, *(known[a] for a in args))
      else:
        nodes = toposort((n,), scalar_args)
        ready = all(a.op != RangeOp.REDUCE and (a.op != RangeOp.INDEX or first.get(invocation(a.args[0]), -1) < j) for a in nodes)
        known[n] = n if ready else _ALWAYS
    return known[when]

  for root in g.stores:  # what the graph returns is read outside it, whatever tests the reads inside it
    read(root, _ALWAYS)
  for j in reversed(range(len(statements))):
    stmt = statements[j]
    key = invocation(stmt)
    if first[key] != j:
      continue
    test = needed.get(key, _ALWAYS)
    if test is not _ALWAYS and (stmt.op == RangeOp.STORE or stmt.op in CONTROL and pure(stmt)):
      test = before(test, j)
    else:
      test = _ALWAYS
    if test is not _ALWAYS:
      tests[key] = test
      reads((test,), _ALWAYS)
    if stmt.op in CONTROL:
      for arg in stmt.args:
        read(arg, test)
      continue
    for write in stmt.args if stmt.op == RangeOp.SPARSE_CONTRACT else (stmt,):
      dest, at, value, *loops = write.args
      read(dest, test)
      reads((at, *(a for r in loops for a in r.args)), test)
      held = test if (own := test_of(write)) is None else _logic(ProgramOp.AND, test, own)
      value = _branch_value(value, test, True) if test is not _ALWAYS else value
      if stmt is write and (cases := choice(write)) is not None and not ranges(cases[0]):
        cond, yes, no = cases
        reads((cond,), held)
        reads((yes,), _logic(ProgramOp.AND, held, cond))
        reads((no,), _logic(ProgramOp.AND, held, _not(cond)))
      else:
        reads((value,), held)
  return tests
