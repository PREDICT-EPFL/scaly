"""Bufferization: Range IR stores become the statements of one program procedure.

Each ``STORE`` becomes a loop nest over its ranges that stores its value, in dependency order. A
private buffer is declared before its first write and a constant table before its first read. A
``REDUCE`` becomes an accumulator and its loops, placed in the outermost loop that binds every range
it depends on, so a reduction that does not vary along an inner loop runs once outside it.
"""

from __future__ import annotations

from collections import ChainMap, Counter
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from functools import cache

import numpy as np

from ...ir import program as p
from ...ir.expr import print_pieces
from ...ir.program import ProgramNode, ProgramOp, RangeKind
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
  length,
  store as range_store,
  table,
  toposort,
)
from ...ir.types import dtypes
from ...utils.names import NameScope
from ..arith import constant
from ..lowering.schedule import combine_reduction, extreme_keeps_left
from ..program.vector import LaneBuilder
from ..program.scheduling import ScalarNameAllocator, schedule_values
from .expand import enters_loop
from .symbolic import bounds, evaluate_integer, is_table, linear, ranges, stride, substitute, values

_KINDS = {AxisType.LOOP: RangeKind.GLOBAL, AxisType.REDUCE: RangeKind.REDUCE}
_COMPOUND = frozenset({RangeOp.SPARSE_CONTRACT, RangeOp.SCATTER_ADD})


@dataclass(frozen=True, slots=True)
class _Scope:
  """The statements of one loop body, the ranges bound around it, and the values already lowered there."""

  bound: frozenset[RangeNode]
  statements: list[ProgramNode]
  lowered: ChainMap[RangeNode, ProgramNode]
  staged: dict[RangeNode, ProgramNode] = field(default_factory=dict)


def bufferize(stores: Sequence[RangeNode], names: NameScope, buffers: dict[str, ProgramNode], *, lanes: LaneBuilder) -> list[ProgramNode]:
  """The statements that run ``stores`` and every store they read, given the parameter ``buffers`` by name."""
  return _Bufferize(names, buffers, lanes=lanes).run(stores)


def _operands(node: RangeNode) -> tuple[RangeNode, ...]:
  """The nodes whose values lowering ``node`` reads; a reduction lowers its body inside its own loops."""
  return (node.args[1],) if node.op == RangeOp.INDEX else () if node.op in (RangeOp.RANGE, RangeOp.REDUCE) else node.args


class _Bufferize:
  def __init__(self, names: NameScope, buffers: dict[str, ProgramNode], *, lanes: LaneBuilder, lane_mode: bool = False) -> None:
    self.names, self.buffers = names, dict(buffers)
    self.lanes = lanes
    self.active: RangeNode | None = None
    self.lane_mode = lane_mode
    self.scalars = ScalarNameAllocator(names)
    self.top = _Scope(frozenset(), [], ChainMap())
    self.tables: dict[RangeNode, ProgramNode] = {}
    self.vars: dict[RangeNode, str] = {}
    self.done: set[RangeNode] = set()
    self.called: set[str] = set()
    self.initial_fills: dict[tuple[str, int], RangeNode] = {}
    self.cond_aliases: dict[str, dict[int, int]] = {}

  def run(self, stores: Sequence[RangeNode]) -> list[ProgramNode]:
    forwarded = set()
    order = toposort(stores)
    writes: dict[RangeNode, list[RangeNode]] = {}
    for node in order:
      if node.op == RangeOp.STORE:
        writes.setdefault(_root(node), []).append(node)
    # A private result copied into a contiguous piece of an output that nothing else writes is
    # computed in that piece. Outputs are taken not to overlap the inputs.
    for node in order:
      if node.op != RangeOp.STORE or node.args[2].op != RangeOp.INDEX or is_table(node.args[2].args[0]):
        continue
      dest, position, (source, at), loops = node.args[0], node.args[1], node.args[2].args, node.args[3:]
      target, buf = _root(dest), _root(source)
      if target.attrs["kind"] != "output" or buf.attrs["kind"] != "private" or buf.attrs["name"] in self.buffers:
        continue
      offset = 0 if at is position and buf.attrs["size"] == target.attrs["size"] else _offset(position, at, loops, buf.attrs["size"])
      if offset is None or not all(_disjoint(other.args[1], offset, buf.attrs["size"]) for other in writes[target] if other is not node):
        continue
      self.buffers[buf.attrs["name"]] = _view(self.buffer(target), p.const_int(offset)) if offset else self.buffer(target)
      forwarded.add(node)
    readers = _readers(order)
    for node in order:
      if node.op == RangeOp.CALL and node.attrs["kind"] == "cond":
        self.bind_cond(node, readers)
      if node.op != RangeOp.CARRIED_LOOP:
        continue
      count = Counter(node.args[: node.attrs["n_carry"]])
      for j, initial in enumerate(node.args[: node.attrs["n_carry"]]):
        if initial.op != RangeOp.STORE:
          continue
        dest, position, value, *loops = initial.args
        if (
          dest.op == RangeOp.PARAM
          and dest.attrs["kind"] == "private"
          and dest.attrs["name"] not in self.buffers
          and writes[dest] == [initial]
          and readers[dest] == count[initial]
          and initial not in stores
          and value.op == RangeOp.CONST
          and "value" in value.attrs
          and _offset(position, position, loops, dest.attrs["size"]) == 0
        ):
          self.initial_fills[node.attrs["invocation"], j] = value
          forwarded.add(initial)
    # A private initial value only its in-place loop reads is computed in the loop's result.
    for node in order:
      if node.op != RangeOp.CARRIED_LOOP:
        continue
      outputs = dict(node.attrs["outputs"])
      for j in node.attrs.get("in_place", ()):
        if j in node.attrs.get("takes_initial", ()) or (node.attrs["invocation"], j) in self.initial_fills:
          continue
        initial = _root(node.args[j])
        if j in outputs and initial.attrs["kind"] == "private" and readers[initial] == 1 and initial.attrs["name"] not in self.buffers:
          self.buffers[initial.attrs["name"]] = self.buffer(outputs[j])
    destinations = {n.args[0] for n in order if n.op in (RangeOp.STORE, RangeOp.SCATTER_ADD)}
    mutations = _mutations(order)
    borrowed: dict[RangeNode, RangeNode] = {}
    last_read: dict[RangeNode, int] | None = None
    for node in order:
      if node.op != RangeOp.STORE or node in stores or node in destinations:
        continue
      dest, position, value, *loops = node.args
      if (
        dest.op == RangeOp.PARAM
        and dest.attrs["kind"] == "private"
        and value.op == RangeOp.INDEX
        and value.args[1] is position
        and len(loops) == 1
        and position is loops[0]
        and length(domain_of(position)) == dest.attrs["size"]
        and dest.attrs["name"] not in self.buffers
        and writes[dest] == [node]
        and dest not in mutations
      ):
        source = value.args[0]
        if is_table(source):
          if len(values(source)) != dest.attrs["size"]:
            continue
          backing = self.table(source)
        else:
          root = _root(source)
          if root.attrs["size"] != dest.attrs["size"] or source.op not in (RangeOp.PARAM, RangeOp.STORE):
            continue
          if root.attrs["kind"] != "input" and root not in borrowed and root.attrs["name"] in self.buffers:
            continue
          if root.attrs["kind"] == "output":
            continue
          base = borrowed.get(root, root)
          if base in mutations:
            if last_read is None:
              last_read = _last_reads(order)
            if last_read.get(dest, -1) > mutations[base]:
              continue
          backing = self.buffer(root)
          borrowed[dest] = base
        self.buffers[dest.attrs["name"]] = backing
        forwarded.add(node)
    borrowed_bases = set(borrowed.values())
    for node in order:
      if node.op != RangeOp.SCATTER_ADD:
        continue
      dest, position, value, *_ = node.args[0].args
      if value.op == RangeOp.INDEX and value.args[1] is position and not is_table(value.args[0]):
        source = _root(value.args[0])
        if source.attrs["kind"] == "private" and readers[source] == 1 and source.attrs["name"] not in self.buffers and source not in borrowed_bases:
          self.buffers[source.attrs["name"]] = self.buffer(dest)
    regions = {a for n in order if n.op in _COMPOUND for a in n.args}
    for node in order:
      if node in self.done or node in forwarded:
        continue
      if node.op in _COMPOUND:
        self.compound(node)
      elif node.op == RangeOp.STORE and node not in regions:
        self.store(node)
      elif node.op in (RangeOp.CALL, RangeOp.CARRIED_LOOP):
        self.control(node)
      self.done.add(node)
    return self.share(self.top.statements)

  def bind_cond(self, node: RangeNode, readers: Counter[RangeNode]) -> None:
    invocation = node.attrs["invocation"]
    if invocation in self.cond_aliases:
      return
    aliases = self.cond_aliases[invocation] = {}
    branches = node.attrs["branches"]
    for j, output in node.attrs["outputs"]:
      for graph in branches:
        keep = _passthrough(graph, j)
        if keep is None:
          continue
        source = _root(node.args[keep + 1])
        if source.attrs["kind"] == "private" and readers[source] == 1 and source.attrs["name"] not in self.buffers:
          self.buffers[source.attrs["name"]] = self.buffer(output)
          aliases[j] = keep
          break

  def share(self, statements: Sequence[ProgramNode]) -> list[ProgramNode]:
    """Name shared values in consecutive stores that do not read an earlier store's destination."""
    result: list[ProgramNode] = []
    stores: list[ProgramNode] = []
    written: set[str] = set()

    def flush() -> None:
      if stores:
        declarations, values_ = schedule_values([a for s in stores for a in (s.args[0].args[0], s.args[1])], self.scalars)
        result.extend(declarations)
        for at, s in enumerate(stores):
          view = ProgramNode(s.args[0].op, (values_[2 * at],), s.args[0].attrs, dtype=s.args[0].dtype)
          result.append(p.store(view, values_[2 * at + 1]))
        stores.clear()
        written.clear()

    for stmt in statements:
      if stmt.op == ProgramOp.STORE:
        reads = {n.args[0].attrs["buffer"] for n in p.walk_program(stmt) if n.op == ProgramOp.LOAD}
        if reads & written:
          flush()
        stores.append(stmt)
        written.add(stmt.args[0].attrs["buffer"])
      else:
        flush()
        if stmt.op == ProgramOp.FOR:
          stmt = ProgramNode(stmt.op, (stmt.args[0], *self.share(stmt.args[1:])), stmt.attrs, dtype=stmt.dtype)
        result.append(stmt)
    flush()
    return result

  def buffer(self, node: RangeNode) -> ProgramNode:
    """The buffer a ``PARAM``, or a chain of stores writing one, refers to, declared at first use if private."""
    node = _root(node)
    name = node.attrs["name"]
    if name not in self.buffers:
      self.buffers[name] = p.buffer(name, node.dtype, (node.attrs["size"],), address_space="private")
      self.top.statements.append(self.buffers[name])
    return self.buffers[name]

  def table(self, node: RangeNode) -> ProgramNode:
    if node not in self.tables:
      data = values(node)
      buf = p.const_buffer(self.names.allocate("k", generated=True), node.dtype, (len(data),), data.tolist())
      if node.dtype.is_integer:
        buf = ProgramNode(buf.op, buf.args, {**buf.attrs, "index_table": True}, dtype=buf.dtype)
      self.tables[node] = buf
      self.top.statements.append(buf)
    return self.tables[node]

  def store(self, node: RangeNode, scopes: list[_Scope] | None = None, *, skip: int = 0, combine: str = "set", guard: bool = False) -> None:
    """Write ``node``'s value over its loops; ``guard`` drops the writes at a negative position."""
    dest, position, value, *loops = node.args
    if (
      combine == "set"
      and value.op == RangeOp.INDEX
      and value.args[1] is position
      and not is_table(value.args[0])
      and _view(self.buffer(value.args[0]), p.const_int(0)) == _view(self.buffer(dest), p.const_int(0))
    ):
      return
    scopes = [self.top] if scopes is None else scopes
    if node.attrs.get("outer_reduction"):
      start, body, *reductions = value.args
      self.store(range_store(dest, position, start, loops), scopes)
      self.nest(reductions, scopes, lambda inner: self.store(range_store(dest, position, body, loops), inner, combine=value.attrs["kind"]))
      return
    if "output_batch" in node.attrs:
      self.nest(loops[:-1], scopes, lambda inner: self.batched(node, inner))
      return
    target = self.buffer(dest)

    def store(scopes: list[_Scope]) -> None:
      at, stored = self.lower(position, scopes), self.lower(value, scopes)
      if combine != "set":
        stored = combine_reduction(p.load(self.view(target, at, position)), stored, combine)
      statement = p.store(self.view(target, at, position), stored)
      if guard:
        statement = p.if_(ProgramNode(ProgramOp.LE, (p.const_int(0), at), dtype=dtypes.bool_), [statement])
      scopes[-1].statements.append(statement)

    self.nest(loops[skip:], scopes, store)

  def batched(self, node: RangeNode, scopes: list[_Scope]) -> None:
    dest, position, value, *loops = node.args
    start, body, k = value.args
    r, width = loops[-1], node.attrs["output_batch"]
    size = length(domain_of(r))
    assert size is not None
    stop = size // width * width
    target = self.buffer(dest)
    for first, last, count in ((0, stop, width), (stop, size, 1)):
      if first == last:
        continue
      name = self.names.allocate("i")
      statements: list[ProgramNode] = []
      outputs = [
        _Scope(scopes[-1].bound | {r}, statements, scopes[-1].lowered.new_child({r: p.add(p.var(name), p.const_int(j))})) for j in range(count)
      ]
      accumulators = [self.names.allocate("acc") for _ in outputs]
      for acc, scope in zip(accumulators, outputs, strict=True):
        statements.append(p.assign(acc, self.lower(start, [*scopes, scope]), node.dtype, declare=True))
      enclosing = _Scope(scopes[-1].bound, statements, scopes[-1].lowered.new_child())

      def update(inner: list[_Scope]) -> None:
        shared = {a: self.lower(a, inner) for a in body.args if r not in ranges(a)}
        for acc, scope in zip(accumulators, outputs, strict=True):
          term_scope = _Scope(inner[-1].bound | {r}, inner[-1].statements, scope.lowered.new_child({**shared, k: p.var(self.vars[k])}))
          term = self.lower(body, [*scopes, scope, term_scope])
          assignment = p.assign(acc, combine_reduction(p.var(acc, node.dtype), term, value.attrs["kind"]), node.dtype)
          if self.active is not None or self.lane_mode:
            assignment = ProgramNode(assignment.op, assignment.args, {**assignment.attrs, "ordered_reduction": True}, dtype=assignment.dtype)
          inner[-1].statements.append(assignment)

      self.nest((k,), [*scopes, enclosing], update)
      for acc, scope in zip(accumulators, outputs, strict=True):
        statements.append(p.store(self.view(target, self.lower(position, [*scopes, scope]), position), p.var(acc, node.dtype)))
      scopes[-1].statements.append(p.for_(p.range_(name, first, last, step=count), statements))

  def compound(self, node: RangeNode) -> None:
    if node.op == RangeOp.SCATTER_ADD:
      dest, position, value, *_ = node.args[0].args
      if node.attrs.get("in_place") and value.op == RangeOp.INDEX and value.args[1] is position and dest.attrs["name"] not in self.buffers:
        self.buffers[dest.attrs["name"]] = self.buffer(value.args[0])
      self.store(node.args[0])
      if not self.lane_mode and value is const(0, value.dtype) and value.dtype.is_floating:
        loop = self.top.statements[-1]
        self.top.statements[-1] = ProgramNode(loop.op, loop.args, {**loop.attrs, "zero_fill": True}, dtype=loop.dtype)
      self.store(node.args[1], combine=node.attrs["combine"], guard=node.attrs["mode"] == "fill")
      return
    outer = node.attrs["outer"]

    def regions(scopes: list[_Scope]) -> None:
      for region in node.args:
        self.store(region, scopes, skip=outer)

    self.nest(node.args[0].args[3 : 3 + outer], [self.top], regions)

  def nest(self, loops: Sequence[RangeNode], scopes: list[_Scope], body) -> None:
    """Run ``body`` inside a loop per range of ``loops``, outermost first."""
    if not loops:
      body(scopes)
      return
    r, outer = loops[0], scopes[-1]
    domain = domain_of(r)
    if isinstance(domain, Compressed):
      ptr = self.table(table(np.asarray(domain.ptr, dtype=np.int64)))
      start = self.lower(r.args[0], scopes)
      bounds = p.load(p.view(ptr, [start])), p.load(p.view(ptr, [p.add(start, p.const_int(1))]))
    else:
      n = length(domain)
      assert n is not None
      bounds = 0, n
      if isinstance(domain, Carried) and r.args:
        bounds = 0, self.lower(r.args[0], scopes)
    self.vars[r] = self.names.allocate("r" if r.attrs["axis_type"] == AxisType.REDUCE else "i")
    vector = r.attrs["axis_type"] == AxisType.VECTOR
    rng = p.range_(self.vars[r], *bounds, kind=RangeKind.GLOBAL if vector else _KINDS[r.attrs["axis_type"]])
    inner = _Scope(outer.bound | {r}, [], outer.lowered.new_child())
    previous = self.active
    if vector:
      self.active = r
    self.nest(loops[1:], [*scopes, inner], body)
    self.active = previous
    if vector:
      self.vector(r, rng, inner.statements, outer.statements)
    else:
      outer.statements.append(p.for_(rng, inner.statements))

  def view(self, buf: ProgramNode, at: ProgramNode, position: RangeNode | None = None) -> ProgramNode:
    view = _view(buf, at)
    if self.active is not None and position is not None:
      step = stride(position, self.active)
    elif (
      self.lane_mode
      and position is not None
      and any(
        n.op == RangeOp.INDEX and not is_table(n.args[0]) and self.buffer(n.args[0]).attrs.get("lane_stride", 0) != 0
        for n in toposort((position,), _operands)
      )
    ):
      step = None
    else:
      step = view.attrs.get("lane_stride", 0)
    attrs = {**view.attrs, "lane_layout": "contiguous" if step == 1 else "strided" if step is not None else "gather"}
    if step is not None:
      attrs["lane_stride"] = step
    else:
      attrs.pop("lane_stride", None)
    return ProgramNode(view.op, view.args, attrs, dtype=view.dtype) if self.active is not None or self.lane_mode else view

  def vector(
    self, r: RangeNode, rng: ProgramNode, body: list[ProgramNode], statements: list[ProgramNode], *, local: Sequence[ProgramNode] = ()
  ) -> None:
    count = length(domain_of(r))
    assert count is not None
    dtype = next(n.dtype for n in p.walk_program(p.block(*body)) if n.op in (ProgramOp.STORE, ProgramOp.ASSIGN) and n.dtype.is_floating)
    owners = {
      buf.attrs["name"]: (buf.attrs["name"], 0)
      for buf in (*local, *p.walk_program(p.block(*body)))
      if buf.op == ProgramOp.BUFFER and "values" not in buf.attrs
    }
    result, promoted = self.lanes.build(
      rng,
      self.share([*local, *body]),
      count,
      dtype,
      r.attrs["vector_width"],
      self.names,
      lambda view: view.attrs.get("lane_stride"),
      local_owners=owners,
      single_group=True,
    )
    self.top.statements.extend(
      ProgramNode(buf.op, buf.args, {**buf.attrs, "chunk_scope": result.attrs["vector_helper"]}, dtype=buf.dtype) for buf in promoted
    )
    statements.append(result)

  def lower(self, node: RangeNode, scopes: list[_Scope]) -> ProgramNode:
    """``node`` as a program value inside the innermost of ``scopes``, after the values it reads."""
    for n in toposort((node,), _operands, scopes[-1].lowered):
      depth = next(k for k, scope in enumerate(scopes) if ranges(n) <= scope.bound)
      for k in range(depth + 1, len(scopes)):
        if any(
          isinstance(domain_of(r), Compressed) or isinstance(domain_of(r), Carried) and r.args or length(domain_of(r)) == 0
          for r in scopes[k].bound - scopes[k - 1].bound
        ):
          depth = k
      lowered = scopes[depth].lowered
      if n.op == RangeOp.REDUCE:
        lowered[n] = self.reduce(n, scopes[: depth + 1])
      elif n.op == RangeOp.RANGE:
        lowered[n] = p.var(self.vars[n])
      elif n.op == RangeOp.CONST:
        lowered[n] = constant(n.attrs["value"], n.dtype)
      elif n.op == RangeOp.INDEX:
        if "stage_read" in n.attrs:
          lowered[n] = self.staged_read(n, scopes[: depth + 1])
        else:
          source, position = n.args
          lowered[n] = p.load(self.view(self.table(source) if is_table(source) else self.buffer(source), lowered[position], position))
      else:
        lowered[n] = ProgramNode(ProgramOp(n.op), tuple(lowered[a] for a in n.args), dtype=n.dtype)
      if depth < len(scopes) - 1 and n.op not in (RangeOp.RANGE, RangeOp.CONST, RangeOp.REDUCE):
        name = self.names.allocate("v")
        scopes[depth].statements.append(p.assign(name, lowered[n], n.dtype, declare=True))
        lowered[n] = p.var(name, n.dtype)
    return scopes[-1].lowered[node]

  def staged_read(self, node: RangeNode, scopes: list[_Scope]) -> ProgramNode:
    k = next(r for r in ranges(node) if r.attrs["id"] == node.attrs["stage_read"])
    depth = next(i for i, scope in enumerate(scopes) if ranges(node) - {k} <= scope.bound)
    scope = scopes[depth]
    if node not in scope.staged:
      size = length(domain_of(k))
      assert size is not None
      buf = p.buffer(self.names.allocate("t"), node.dtype, (size,), address_space="private")
      scope.statements.append(buf)
      scope.staged[node] = buf
      raw = RangeNode(node.op, node.args, {key: value for key, value in node.attrs.items() if key != "stage_read"}, dtype=node.dtype)
      copy_axis = RangeNode(k.op, k.args, {**k.attrs, "axis_type": AxisType.LOOP}, dtype=k.dtype)
      raw = substitute(raw, {k: copy_axis})

      def copy(inner: list[_Scope]) -> None:
        value = self.lower(raw, inner)
        inner[-1].statements.append(p.store(self.view(buf, self.lower(copy_axis, inner), copy_axis), value))

      self.nest((copy_axis,), scopes[: depth + 1], copy)
    return p.load(self.view(scope.staged[node], self.lower(k, scopes), k))

  def fresh(self, graph: RangeGraph) -> RangeGraph:
    formal = set((*graph.inputs, *graph.outputs))
    rewritten = {}
    invocations = {}
    for node in toposort(
      (*graph.hoisted, *graph.stores),
      lambda n: (*n.args, *(buf for _, buf in n.attrs.get("outputs", ())), *((n.attrs["range"],) if "range" in n.attrs else ())),
    ):
      attrs = dict(node.attrs)
      if node.op == RangeOp.PARAM and node not in formal:
        attrs["name"] = self.names.allocate(attrs["name"])
      if node.op in (RangeOp.CALL, RangeOp.CARRIED_LOOP):
        invocation = attrs["invocation"]
        if invocation not in invocations:
          invocations[invocation] = self.names.allocate(invocation)
        attrs["invocation"] = invocations[invocation]
        attrs["outputs"] = tuple((slot, rewritten[buf]) for slot, buf in attrs["outputs"])
        if "range" in attrs:
          attrs["range"] = rewritten[attrs["range"]]
      rewritten[node] = RangeNode(node.op, tuple(rewritten[a] for a in node.args), attrs, dtype=node.dtype)
    return replace(graph, hoisted=tuple(rewritten[s] for s in graph.hoisted), stores=tuple(rewritten[s] for s in graph.stores))

  def inline(self, graph: RangeGraph, inputs: Sequence[ProgramNode], outputs: Sequence[ProgramNode], *, hoist: bool = False) -> list[ProgramNode]:
    bindings = {buf.attrs["name"]: actual for buf, actual in zip((*graph.inputs, *graph.outputs), (*inputs, *outputs), strict=True)}
    child = _Bufferize(self.names, {**self.buffers, **bindings}, lanes=self.lanes, lane_mode=self.lane_mode)
    child.done = set(self.done)
    child.called = set(self.called)
    statements = child.run(graph.hoisted if hoist else graph.stores)
    self.buffers.update({name: buf for name, buf in child.buffers.items() if name not in bindings})
    self.top.statements.extend(s for s in statements if s.op == ProgramOp.BUFFER)
    if hoist:
      self.done.update(child.done)
      self.called.update(child.called)
    return [s for s in statements if s.op != ProgramOp.BUFFER]

  def control(self, node: RangeNode) -> None:
    invocation = node.attrs["invocation"]
    if invocation in self.called:
      return
    self.called.add(invocation)
    for j, buf in node.attrs["outputs"]:
      if j in node.attrs.get("takes_initial", ()) and buf.attrs["name"] not in self.buffers:
        self.buffers[buf.attrs["name"]] = self.buffer(node.args[j])
    outputs = {i: self.buffer(buf) for i, buf in node.attrs["outputs"]}
    kind = node.attrs["kind"]
    if kind == "loop":
      self.loop(node, outputs)
      return
    inputs = [self.buffer(arg) for arg in node.args]
    if kind == "print":
      pieces = print_pieces(node.attrs["format"])
      text, vals = [pieces[0]], []
      for buf, shape, after in zip(inputs, node.attrs["shapes"], pieces[1:], strict=True):
        size = int(np.prod(shape))
        vals += [p.load(_view(buf, p.const_int(i))) for i in range(size)]
        if not shape:
          text.append(after)
        elif not size:
          text[-1] += "[]" + after
        else:
          text[-1] += "["
          text += [", "] * (size - 1) + ["]" + after]
      text[-1] += "\n"
      self.top.statements.append(p.print_(text, vals))
      self.copy(outputs[0], 0, inputs[0], 0, node.attrs["size"])
    elif kind == "cond":
      selector = p.load(_view(inputs[0], p.const_int(0)))
      bodies = []
      aliases = self.cond_aliases[node.attrs["invocation"]]
      for graph in node.attrs["branches"]:
        graph = self.fresh(graph)
        scratch = {i for i in aliases if _passthrough(graph, i) != aliases[i]}
        outs = [
          outputs[i] if i in outputs and i not in scratch else self.scratch(buf.dtype, buf.attrs["size"]) for i, buf in enumerate(graph.outputs)
        ]
        body = self.inline(graph, inputs[1:], outs)
        for i in sorted(scratch):
          body += self.copy_statements(outputs[i], 0, outs[i], 0, graph.outputs[i].attrs["size"])
        bodies.append(body)
      body = bodies[-1]
      for i in reversed(range(len(bodies) - 1)):
        flag = (
          ProgramNode(ProgramOp.NOT, (selector,), dtype=dtypes.bool_)
          if selector.dtype.is_bool
          else ProgramNode(ProgramOp.LE, (selector, constant(i, selector.dtype)), dtype=dtypes.bool_)
        )
        body = [p.if_(flag, bodies[i], body)]
      self.top.statements.extend(body)
    else:
      self.top.statements.append(
        ProgramNode(
          ProgramOp.CALL,
          (*inputs, *outputs.values()),
          {
            "callee": node.attrs["callee"],
            "n_in": len(inputs),
            "n_out": len(outputs),
            "returns": (),
            **({"external": True} if kind == "extern" else {}),
          },
          dtype=dtypes.float64,
        )
      )

  def scratch(self, dtype, size: int) -> ProgramNode:
    buf = p.buffer(self.names.allocate("t"), dtype, (max(size, 1),), address_space="private")
    self.top.statements.append(buf)
    return buf

  def copy(self, dest: ProgramNode, dest_at: ProgramNode | int, source: ProgramNode, source_at: ProgramNode | int, size: int) -> None:
    self.top.statements.extend(self.copy_statements(dest, dest_at, source, source_at, size))

  def copy_statements(
    self, dest: ProgramNode, dest_at: ProgramNode | int, source: ProgramNode, source_at: ProgramNode | int, size: int
  ) -> list[ProgramNode]:
    if not size or _view(dest, _integer(dest_at)) == _view(source, _integer(source_at)):
      return []
    name = self.names.allocate("i")
    i = p.var(name)
    return [
      p.for_(p.range_(name, 0, size), [p.store(_view(dest, p.add(_integer(dest_at), i)), p.load(_view(source, p.add(_integer(source_at), i))))])
    ]

  def loop(self, node: RangeNode, outputs: dict[int, ProgramNode]) -> None:
    attrs = node.attrs
    if attrs["range"].attrs["axis_type"] == AxisType.VECTOR:
      self.mapped(node, [self.buffer(arg) for arg in node.args], outputs)
      return
    graph, cond = self.fresh(attrs["body"]), attrs["cond"]
    if cond is not None:
      cond = self.fresh(cond)
    nc, length_, indexed = attrs["n_carry"], attrs["length"], attrs["index"]
    starts, strides = attrs["starts"], attrs["strides"]
    sizes, carry_sizes = attrs["sizes"], attrs["carry_sizes"]
    count_slot, trajectories = attrs["count_output"], attrs["trajectories"]
    tail = [self.buffer(arg) for arg in node.args[nc:]]
    early = cond is not None or len(tail) > len(starts)
    count = p.const_int(length_)
    if len(tail) > len(starts):
      trip = p.load(_view(tail[-1], p.const_int(0)))
      count = ProgramNode(ProgramOp.MINIMUM, (ProgramNode(ProgramOp.MAXIMUM, (trip, p.const_int(0)), dtype=dtypes.int64), count), dtype=dtypes.int64)
    name = self.names.allocate("i_loop" if isinstance(domain_of(attrs["range"]), Carried) else "it")
    it = p.var(name)
    k = p.sub(p.sub(count, p.const_int(1)), it) if attrs["reverse"] else it
    used = set(toposort((*graph.hoisted, *graph.stores)))
    replaced = {j for j in range(nc) if j not in trajectories and graph.inputs[j] not in used}
    in_place = set(attrs.get("in_place", ())) | replaced
    enters = bool(replaced) and enters_loop(node)
    cond_reads = set() if cond is None else set(toposort(cond.stores))

    def slot(j: int, arg: RangeNode) -> ProgramNode:
      if j not in in_place:
        return self.scratch(arg.dtype, (length_ + 1 if j in trajectories else 2) * carry_sizes[j])
      if j in attrs.get("takes_initial", ()):
        return self.buffer(arg)
      return outputs[j] if j in outputs else self.scratch(arg.dtype, carry_sizes[j])

    slots = [slot(j, arg) for j, arg in enumerate(node.args[:nc])]
    fills: dict[str, tuple[int, ProgramNode]] = {}

    def at(j: int, t: ProgramNode) -> ProgramNode:
      if j in in_place:
        return p.const_int(0)
      offset = p.sub(count, t) if attrs["reverse"] else t
      if j not in trajectories and t.op == ProgramOp.CONST_INT:
        return p.const_int((t.attrs["value"] % 2) * carry_sizes[j])
      return p.mul(offset if j in trajectories else p.mod(t, p.const_int(2)), p.const_int(carry_sizes[j]))

    for j, buf in enumerate(slots):
      if enters and j in replaced and (cond is None or cond.inputs[j] not in cond_reads):
        continue
      start = at(j, p.const_int(0))
      if (fill := self.initial_fills.get((attrs["invocation"], j))) is not None:
        axis = self.names.allocate("i")
        position = p.add(start, p.var(axis))
        fill_loop = p.for_(p.range_(axis, 0, carry_sizes[j]), [p.store(_view(buf, position), constant(fill.attrs["value"], fill.dtype))])
        self.top.statements.append(fill_loop)
        if (
          not early
          and j in in_place
          and carry_sizes[j] > 1
          and buf.op == ProgramOp.BUFFER
          and fill.dtype.is_floating
          and fill is const(0, fill.dtype)
        ):
          fills[buf.attrs["name"]] = carry_sizes[j], fill_loop
      else:
        self.copy(buf, start, self.buffer(node.args[j]), 0, carry_sizes[j])
    step = self.scratch(dtypes.int64, 1) if indexed else None
    fixed = [*[_view(slots[j], at(j, p.const_int(0))) for j in range(nc)], *([] if step is None else [step])]
    fixed += [_view(buf, p.const_int(start)) for buf, start in zip(tail[: len(starts)], starts, strict=True)]
    outs = [
      _view(slots[j], at(j, p.add(it, p.const_int(1))))
      if j < nc
      else _view(outputs[j], p.mul(k, p.const_int(sizes[j])))
      if nc <= j and j in outputs
      else self.scratch(buf.dtype, size)
      for j, (buf, size) in enumerate(zip(graph.outputs, sizes, strict=True))
    ]
    if graph.hoisted:
      self.top.statements.extend(self.inline(graph, fixed, outs, hoist=True))
    ins = [_view(slots[j], at(j, it)) for j in range(nc)]
    body = []
    if step is not None:
      body.append(p.store(_view(step, p.const_int(0)), k))
      ins.append(step)
    ins += [
      _view(buf, p.add(p.const_int(start), p.mul(p.const_int(stride), k)))
      for buf, start, stride in zip(tail[: len(starts)], starts, strides, strict=True)
    ]
    if cond is not None:
      flags = [self.scratch(buf.dtype, buf.attrs["size"]) for buf in cond.outputs]
      body += self.inline(cond, ins, flags)
      body.append(p.break_if(ProgramNode(ProgramOp.NOT, (p.load(_view(flags[0], p.const_int(0))),), dtype=dtypes.bool_)))
    body += self.inline(graph, ins, outs)
    rng = p.range_(name, 0, count, carried=isinstance(domain_of(attrs["range"]), Carried))
    if isinstance(domain_of(attrs["range"]), Mapped):
      rng = ProgramNode(rng.op, rng.args, {**rng.attrs, "mapped": True}, dtype=rng.dtype)
    loop = p.for_(rng, body, exit_var=cond is not None)
    if fills:
      tables = tuple(buf for buf in self.buffers.values() if buf.op == ProgramOp.BUFFER and "values" in buf.attrs)
      dead = _overwritten_fills((*tables, *self.top.statements), loop, fills)
      self.top.statements[:] = [stmt for stmt in self.top.statements if stmt not in dead]
    self.top.statements.append(loop)
    taken = it if cond is not None else count
    for j in range(nc):
      if j in outputs:
        self.copy(outputs[j], 0, slots[j], at(j, taken), carry_sizes[j])
    if count_slot in outputs:
      self.top.statements.append(p.store(_view(outputs[count_slot], p.const_int(0)), taken))
    for j in trajectories:
      self.copy(outputs[count_slot + 1 + j], 0, slots[j], carry_sizes[j] if attrs["reverse"] else 0, length_ * carry_sizes[j])
    if early:
      for j, buf in outputs.items():
        if j < nc or j == count_slot:
          continue
        size = carry_sizes[j - count_slot - 1] if j > count_slot else sizes[j]
        zname = self.names.allocate("i")
        zi = p.var(zname)
        self.top.statements.append(
          p.for_(p.range_(zname, p.mul(taken, p.const_int(size)), length_ * size), [p.store(_view(buf, zi), constant(0, buf.dtype))])
        )

  def mapped(self, node: RangeNode, inputs: list[ProgramNode], outputs: dict[int, ProgramNode]) -> None:
    attrs, start = node.attrs, len(self.top.statements)
    name = self.names.allocate("it")
    it = p.var(name)
    graph = self.fresh(attrs["body"])

    def argument(buf: ProgramNode, offset: ProgramNode, step: int) -> ProgramNode:
      view = _view(buf, offset)
      return ProgramNode(view.op, view.args, {**view.attrs, "lane_stride": step}, dtype=view.dtype)

    ins = [
      argument(buf, p.add(p.const_int(offset), p.mul(it, p.const_int(step))), step)
      for buf, offset, step in zip(inputs, attrs["starts"], attrs["strides"], strict=True)
    ]
    outs = [
      argument(outputs[j], p.mul(it, p.const_int(size)), size) if j in outputs else self.scratch(buf.dtype, size)
      for j, (buf, size) in enumerate(zip(graph.outputs, attrs["sizes"], strict=True))
    ]
    previous = self.lane_mode
    self.lane_mode = True
    body = self.inline(graph, ins, outs)
    self.lane_mode = previous
    local = self.top.statements[start:]
    del self.top.statements[start:]
    rng = p.range_(name, 0, attrs["length"])
    rng = ProgramNode(rng.op, rng.args, {**rng.attrs, "mapped": True}, dtype=rng.dtype)
    self.vector(attrs["range"], rng, body, self.top.statements, local=local)

  def partial_reduce(self, node: RangeNode, scopes: list[_Scope]) -> ProgramNode:
    start, body, r = node.args
    domain = domain_of(r)
    width = 4 if r.attrs["vector_width"] == "auto" else r.attrs["vector_width"]
    kind = node.attrs["kind"]
    if isinstance(domain, Compressed):
      ptr = self.table(table(np.asarray(domain.ptr, dtype=np.int64)))
      at = self.lower(r.args[0], scopes)
      first, stop = p.load(p.view(ptr, [at])), p.load(p.view(ptr, [p.add(at, p.const_int(1))]))
    else:
      first = p.const_int(0)
      n = length(domain)
      assert n is not None
      stop = self.lower(r.args[0], scopes) if r.args else p.const_int(n)
      if len(r.args) == 2:
        first = self.lower(r.args[1], scopes)
        stop = p.add(first, stop)
    end = p.add(first, p.mul(p.div(p.sub(stop, first), p.const_int(width)), p.const_int(width)))
    block = self.names.allocate("r")
    name = self.names.allocate("acc")
    acc = p.var(name, node.dtype)
    statements = scopes[-1].statements
    statements.append(p.assign(name, self.lower(start, scopes), node.dtype, declare=True))
    partials = [self.names.allocate("acc") for _ in range(width)]
    identity = constant({"add": 0, "max": -float("inf"), "min": float("inf")}[kind], node.dtype)
    statements.extend(p.assign(n, identity, node.dtype, declare=True) for n in partials)
    best_index = self.names.allocate("best") if kind != "add" else None
    lane_indices = [self.names.allocate("best") for _ in partials] if best_index is not None else []
    if best_index is not None:
      statements.extend(p.assign(n, p.const_int(-1), declare=True) for n in [best_index, *lane_indices])
    updates = []
    for lane, partial in enumerate(partials):
      at = p.add(p.var(block), p.const_int(lane))
      inner = _Scope(
        scopes[-1].bound | {r},
        [],
        scopes[-1].lowered.new_child({r: p.sub(at, first) if len(r.args) == 2 else at}),
      )
      term = self.lower(body, [*scopes, inner])
      updates.extend(inner.statements)
      value = p.var(partial, node.dtype)
      if best_index is not None:
        term_name = self.names.allocate("term")
        updates.append(p.assign(term_name, term, declare=True))
        term = p.var(term_name, node.dtype)
        index = lane_indices[lane]
        keep = extreme_keeps_left(value, term, kind)
        updates.append(p.assign(index, ProgramNode(ProgramOp.SELECT, (keep, p.var(index), at), dtype=dtypes.int64)))
      updates.append(p.assign(partial, combine_reduction(value, term, kind), node.dtype))
    statements.append(p.for_(p.range_(block, first, end, step=width, kind=RangeKind.REDUCE), updates))
    for lane, partial in enumerate(partials):
      value = p.var(partial, node.dtype)
      if best_index is None:
        statements.append(p.assign(name, combine_reduction(acc, value, kind), node.dtype))
        continue
      # Compare in input order so equal extrema keep the later value and NaNs keep the earlier one.
      index = p.var(lane_indices[lane])
      earlier = ProgramNode(ProgramOp.LT, (index, p.var(best_index)), dtype=dtypes.bool_)
      keep_partial = extreme_keeps_left(value, acc, kind)
      replace_acc = ProgramNode(ProgramOp.NOT, (extreme_keeps_left(acc, value, kind),), dtype=dtypes.bool_)
      take = ProgramNode(ProgramOp.SELECT, (earlier, keep_partial, replace_acc), dtype=dtypes.bool_)
      statements.append(p.if_(take, [p.assign(name, value), p.assign(best_index, index)]))
    tail = self.names.allocate("r")
    inner = _Scope(scopes[-1].bound | {r}, [], scopes[-1].lowered.new_child({r: p.sub(p.var(tail), first) if len(r.args) == 2 else p.var(tail)}))
    term = self.lower(body, [*scopes, inner])
    statements.append(
      p.for_(p.range_(tail, end, stop, kind=RangeKind.REDUCE), [*inner.statements, p.assign(name, combine_reduction(acc, term, kind), node.dtype)])
    )
    return acc

  def reduce(self, node: RangeNode, scopes: list[_Scope]) -> ProgramNode:
    start, body, *loops = node.args
    if any(r.attrs["axis_type"] == AxisType.VECTOR for r in loops):
      return self.partial_reduce(node, scopes)
    kind = node.attrs["kind"]
    name = self.names.allocate("acc")
    acc = p.var(name, node.dtype)
    scopes[-1].statements.append(p.assign(name, self.lower(start, scopes), node.dtype, declare=True))

    def update(inner: list[_Scope]) -> None:
      declarations, (term,) = schedule_values([self.lower(body, inner)], self.scalars)
      assignment = p.assign(name, combine_reduction(acc, term, kind))
      if self.active is not None or self.lane_mode:
        assignment = ProgramNode(assignment.op, assignment.args, {**assignment.attrs, "ordered_reduction": True}, dtype=assignment.dtype)
      inner[-1].statements.extend([*declarations, assignment])

    self.nest(loops, scopes, update)
    return acc


def _root(node: RangeNode) -> RangeNode:
  """The ``PARAM`` holding the storage a node writes or reads."""
  while node.op == RangeOp.STORE or node.op in _COMPOUND:
    node = node.args[node.attrs["result"]] if node.op == RangeOp.SPARSE_CONTRACT else node.args[0]
  if node.op in (RangeOp.CALL, RangeOp.CARRIED_LOOP):
    node = dict(node.attrs["outputs"])[node.attrs["output"]]
  return node


def _readers(order: Sequence[RangeNode]) -> Counter[RangeNode]:
  """How many reads, and calls taking it whole, each buffer has among ``order``."""
  count: Counter[RangeNode] = Counter()
  invocations = set()
  for node in order:
    for arg in node.args:
      if arg.op == RangeOp.INDEX and not is_table(arg.args[0]):
        count[_root(arg.args[0])] += 1
    if node.op in (RangeOp.CALL, RangeOp.CARRIED_LOOP) and node.attrs["invocation"] not in invocations:
      invocations.add(node.attrs["invocation"])
      count.update(_root(arg) for arg in node.args)
  return count


def _mutations(order: Sequence[RangeNode]) -> dict[RangeNode, int]:
  """The last read position before each proved update can change an earlier buffer version."""
  mutations: dict[RangeNode, int] = {}
  for i, node in enumerate(order):
    if node.op == RangeOp.CARRIED_LOOP:
      for j in node.attrs.get("takes_initial", ()):
        mutations.setdefault(_root(node.args[j]), i - 1)
    elif node.op == RangeOp.SCATTER_ADD and node.attrs.get("in_place"):
      _, position, value, *_ = node.args[0].args
      if value.op == RangeOp.INDEX and value.args[1] is position and not is_table(value.args[0]):
        # A single update evaluates its right-hand side before writing its target.
        single = all(length(domain_of(r)) == 1 for r in node.args[1].args[3:])
        mutations.setdefault(_root(value.args[0]), i if single else i - 1)
  return mutations


def _last_reads(order: Sequence[RangeNode]) -> dict[RangeNode, int]:
  last: dict[RangeNode, int] = {}
  regions = {arg: i for i, node in enumerate(order) if node.op in _COMPOUND for arg in node.args}
  invoked = set()
  for i, node in enumerate(order):
    if node.op == RangeOp.STORE:
      for read in toposort(node.args[1:3], lambda n: n.args[1:] if n.op == RangeOp.INDEX else n.args):
        if read.op == RangeOp.INDEX and not is_table(read.args[0]):
          buf = _root(read.args[0])
          last[buf] = max(last.get(buf, -1), regions.get(node, i))
    elif node.op in (RangeOp.CALL, RangeOp.CARRIED_LOOP) and node.attrs["invocation"] not in invoked:
      invoked.add(node.attrs["invocation"])
      for arg in node.args:
        buf = _root(arg)
        last[buf] = max(last.get(buf, -1), i)
  return last


def _overwritten_fills(prefix: Sequence[ProgramNode], loop: ProgramNode, candidates: dict[str, tuple[int, ProgramNode]]) -> set[ProgramNode]:
  """Prove each carried step reads only slots already written and the steps write every slot."""
  pending = {name: np.zeros(size, dtype=bool) for name, (size, _) in candidates.items()}
  tables: dict[str, np.ndarray] = {}
  scalars = set()
  dead: set[ProgramNode] = set()
  budget = 1 << 24

  @cache
  def references(node: ProgramNode) -> set[str]:
    return {
      n.attrs["buffer"] if n.op == ProgramOp.VIEW else n.attrs["name"]
      for n in p.walk_program(node)
      if n.op in (ProgramOp.VIEW, ProgramOp.VAR, ProgramOp.BUFFER)
    }

  @cache
  def mutations(node: ProgramNode) -> set[str]:
    targets = set()
    for n in p.walk_program(node):
      if n.op == ProgramOp.ASSIGN:
        targets.add(n.attrs["target"])
      elif n.op in (ProgramOp.STORE, ProgramOp.STORE_PAIR):
        targets.add(n.args[0].attrs["buffer"])
      elif n.op == ProgramOp.CALL:
        targets.update(references(n))
        targets.update(n.attrs["returns"])
      elif n.op == ProgramOp.FOR and n.attrs.get("exit_var"):
        targets.add(n.args[0].attrs["name"])
    return targets

  def value(node: ProgramNode, local: dict[str, np.ndarray]) -> np.ndarray | None:
    op = node.op
    if op == ProgramOp.VAR:
      return local.get(node.attrs["name"])
    if op == ProgramOp.CONST_INT:
      number = node.attrs["value"]
      return np.asarray(number, dtype=np.int64) if -(1 << 63) <= number < 1 << 63 else None
    if op == ProgramOp.LOAD:
      view = node.args[0]
      name = view.attrs["buffer"]
      at = value(view.args[0], local)
      if name in pending and not _covered(pending[name], at):
        del pending[name]
      if at is None:
        return None
      if name in local and np.all(at == 0):
        return local[name]
      if name in tables and _in_buffer(at, len(tables[name])):
        return tables[name][at]
      return None
    operands = [value(arg, local) for arg in node.args]
    if node.dtype.is_floating or any(arg is None for arg in operands):
      return None
    return evaluate_integer(op, [arg for arg in operands if arg is not None], node.dtype)

  def trip(stmt: ProgramNode, local: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray] | None:
    rng = stmt.args[0]
    start, stop, step = [value(arg, local) for arg in rng.args]
    if (
      start is None
      or stop is None
      or step is None
      or not np.all(step == 1)
      or references(rng.args[1]) & mutations(stmt)
      or references(rng.args[2]) & mutations(stmt)
      or stmt.attrs.get("exit_var")
      or "vector_helper" in stmt.attrs
    ):
      return None
    if any(a.dtype.kind != "i" or np.any((a < -(1 << 40)) | (a > 1 << 40)) for a in (start, stop)):
      return None
    start, stop = (np.asarray(a, dtype=np.int64) for a in (start, stop))
    return start, np.maximum(stop - start, 0)

  def forget(stmt: ProgramNode, local: dict[str, np.ndarray]) -> None:
    for name in mutations(stmt):
      local.pop(name, None)

  def skip(stmt: ProgramNode, local: dict[str, np.ndarray]) -> None:
    for name in references(stmt):
      pending.pop(name, None)
    forget(stmt, local)

  def run(stmts: Sequence[ProgramNode], local: dict[str, np.ndarray], width: int = 1, writes: dict[str, list[np.ndarray]] | None = None) -> None:
    nonlocal budget
    for stmt in stmts:
      if not pending:
        return
      if stmt.op == ProgramOp.FOR:
        domain = trip(stmt, local)
        if domain is None:
          skip(stmt, local)
          continue
        start, count = domain
        axis = stmt.args[0].attrs["name"]
        if count.ndim == 0 and count == 1:
          local[axis] = start
          run(stmt.args[1:], local, width, writes)
          local.pop(axis, None)
          continue
        count = np.broadcast_to(count, (width,))
        total = int(count.sum())
        if not total:
          continue
        budget -= total
        if total > 1 << 18 or budget < 0:
          skip(stmt, local)
          continue
        # The batch reads the state at entry. Its stores become visible to later statements
        # only once every iteration has run. Locally assigned indices are private to each lane.
        forget(stmt, local)
        parent = np.repeat(np.arange(width), count)
        inner = {name: data if data.ndim == 0 else data[parent] for name, data in local.items()}
        first = np.cumsum(count) - count
        inner[axis] = np.broadcast_to(start, (width,))[parent] + (np.arange(total) - first[parent])
        batch = {} if writes is None else writes
        run(stmt.args[1:], inner, total, batch)
        if writes is None:
          for name, indices in batch.items():
            if name in pending:
              for at in indices:
                pending[name][at] = True
      elif stmt.op == ProgramOp.IF:
        flag = value(stmt.args[0], local)
        if flag is None or not (np.all(flag) or not np.any(flag)):
          skip(stmt, local)
        else:
          run(stmt.args[1 if np.any(flag) else 2].args, local, width, writes)
      elif stmt.op == ProgramOp.ASSIGN:
        data = value(stmt.args[0], local)
        target = stmt.attrs["target"]
        local.pop(target, None)
        if data is not None and stmt.attrs.get("declare"):
          local[target] = data.astype(stmt.dtype.numpy(), copy=False)
      elif stmt.op == ProgramOp.STORE:
        view, rhs = stmt.args
        name = view.attrs["buffer"]
        at, data = value(view.args[0], local), value(rhs, local)
        if name in pending:
          if at is None or not _in_buffer(at, len(pending[name])):
            del pending[name]
          elif writes is None:
            pending[name][at] = True
          else:
            writes.setdefault(name, []).append(at)
        if name in scalars:
          local.pop(name, None)
          if at is not None and data is not None and np.all(at == 0):
            local[name] = data.astype(view.dtype.numpy(), copy=False)
      else:
        skip(stmt, local)

  # A fill may be observed by hoisted code before the loop. Also collect immutable integer
  # tables, including tables materialized by a single static store loop before the carry.
  loop_writes = mutations(loop)
  fills = {fill: name for name, (_, fill) in candidates.items()}
  seen_fills: set[str] = set()
  for stmt in prefix:
    if stmt.op == ProgramOp.BUFFER:
      name = stmt.attrs["name"]
      if not stmt.dtype.is_floating:
        if "values" in stmt.attrs:
          tables[name] = np.asarray(stmt.attrs["values"], dtype=stmt.dtype.numpy())
        elif stmt.attrs["shape"] == (1,):
          scalars.add(name)
      continue
    for name in references(stmt) & seen_fills:
      pending.pop(name, None)
    if stmt in fills:
      seen_fills.add(fills[stmt])
    for name in mutations(stmt):
      tables.pop(name, None)
    if stmt.op == ProgramOp.FOR and len(stmt.args) == 2 and stmt.args[1].op == ProgramOp.STORE:
      view, rhs = stmt.args[1].args
      name = view.attrs["buffer"]
      if not view.dtype.is_floating and name not in loop_writes and (domain := trip(stmt, {})) is not None:
        start, count = domain
        if 0 < count <= 1 << 18:
          local = {stmt.args[0].attrs["name"]: np.arange(int(start), int(start + count))}
          at, data = value(view.args[0], local), value(rhs, local)
          if at is not None and data is not None and np.array_equal(at, np.arange(int(count))):
            tables[name] = np.broadcast_to(data, at.shape).astype(view.dtype.numpy(), copy=True)

  domain = trip(loop, {})
  if not pending or domain is None or any(n.op == ProgramOp.BREAK_IF for n in p.walk_program(loop)):
    return dead
  start, count = domain
  if count > 1 << 14:
    return dead
  for step in range(int(start), int(start + count)):
    run(loop.args[1:], {loop.args[0].attrs["name"]: np.asarray(step)})
    for name, written in tuple(pending.items()):
      if written.all():
        dead.add(candidates[name][1])
        del pending[name]
    if not pending:
      break
  return dead


def _in_buffer(at: np.ndarray, size: int) -> bool:
  return at.dtype.kind in "iu" and 0 <= at.min() and at.max() < size


def _covered(written: np.ndarray, at: np.ndarray | None) -> bool:
  if at is None or not _in_buffer(at, len(written)):
    return False
  return bool(written[at.min() : at.max() + 1].all() or written[at].all())


def _passthrough(graph: RangeGraph, slot: int) -> int | None:
  """The input returned unchanged in this result, even when its copy loop was unrolled."""
  node = graph.stores[slot]
  source = None
  while node.op == RangeOp.STORE:
    dest, position, value, *loops = node.args
    if value.op != RangeOp.INDEX or value.args[1] is not position or value.args[0] not in graph.inputs:
      return None
    if any(length(domain_of(r)) == 0 for r in loops):
      return None
    if source is not None and value.args[0] is not source:
      return None
    source = value.args[0]
    node = dest
  return graph.inputs.index(source) if source is not None and source.attrs["size"] == graph.outputs[slot].attrs["size"] else None


def _offset(position: RangeNode, at: RangeNode, loops: Sequence[RangeNode], size: int) -> int | None:
  """The constant ``c`` with ``position == at + c``, when ``at`` runs over ``0..size-1`` once in row-major order of ``loops``."""
  if not all(isinstance(domain_of(r), (Dense, SparseSlot)) for r in loops):
    return None
  terms, start = linear(at)
  written, offset = linear(position)
  if start != 0 or terms != written or set(terms) != set(loops):
    return None
  expected = 1
  for r in sorted(loops, key=terms.__getitem__):
    if terms[r] != expected:
      return None
    expected *= length(domain_of(r)) or 0
  return offset if expected == size else None


def _disjoint(position: RangeNode, start: int, size: int) -> bool:
  low, high = bounds(position)
  return high < start or low >= start + size


def _integer(value: ProgramNode | int) -> ProgramNode:
  return p.const_int(value) if isinstance(value, int) else value


def _view(buf: ProgramNode, at: ProgramNode) -> ProgramNode:
  if buf.op == ProgramOp.VIEW:
    if at == p.const_int(0):
      return buf
    return ProgramNode(ProgramOp.VIEW, (at if buf.args[0] == p.const_int(0) else p.add(buf.args[0], at),), buf.attrs, dtype=buf.dtype)
  return p.view(buf, [at])
