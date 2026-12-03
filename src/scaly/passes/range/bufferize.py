"""Bufferization: Range IR stages become the statements of one program procedure.

Each ``STAGE`` becomes a loop nest over its ranges that stores its value, in dependency order. A
private buffer is declared before its first write and a constant table before its first read. A
``REDUCE`` becomes an accumulator and its loops, placed in the outermost loop that binds every range
it depends on, so a reduction that does not vary along an inner loop runs once outside it.
"""

from __future__ import annotations

from collections import ChainMap
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ...ir import program as p
from ...ir.expr import print_pieces
from ...ir.program import ProgramNode, ProgramOp, RangeKind
from ...ir.range import AxisType, Carried, Compressed, Mapped, RangeGraph, RangeNode, RangeOp, const, domain_of, length, table, toposort
from ...ir.types import dtypes
from ...utils.names import NameScope
from ..arith import constant
from ..lowering.schedule import combine_reduction
from ..program.scheduling import ScalarNameAllocator, schedule_values
from .symbolic import is_table, ranges, values

_KINDS = {AxisType.LOOP: RangeKind.GLOBAL, AxisType.REDUCE: RangeKind.REDUCE}
_COMPOUND = frozenset({RangeOp.SPARSE_CONTRACT, RangeOp.SCATTER_ADD})


@dataclass(frozen=True, slots=True)
class _Scope:
  """The statements of one loop body, the ranges bound around it, and the values already lowered there."""

  bound: frozenset[RangeNode]
  statements: list[ProgramNode]
  lowered: ChainMap[RangeNode, ProgramNode]


def bufferize(stages: Sequence[RangeNode], names: NameScope, buffers: dict[str, ProgramNode]) -> list[ProgramNode]:
  """The statements that run ``stages`` and every stage they read, given the parameter ``buffers`` by name."""
  return _Bufferize(names, buffers).run(stages)


def _operands(node: RangeNode) -> tuple[RangeNode, ...]:
  """The nodes whose values lowering ``node`` reads; a reduction lowers its body inside its own loops."""
  return (node.args[1],) if node.op == RangeOp.INDEX else () if node.op in (RangeOp.RANGE, RangeOp.REDUCE) else node.args


class _Bufferize:
  def __init__(self, names: NameScope, buffers: dict[str, ProgramNode]) -> None:
    self.names, self.buffers = names, dict(buffers)
    self.scalars = ScalarNameAllocator(names)
    self.top = _Scope(frozenset(), [], ChainMap())
    self.tables: dict[RangeNode, ProgramNode] = {}
    self.vars: dict[RangeNode, str] = {}
    self.done: set[RangeNode] = set()
    self.called: set[str] = set()

  def run(self, stages: Sequence[RangeNode]) -> list[ProgramNode]:
    forwarded = set()
    for stage in stages:
      if stage.op != RangeOp.STAGE:
        continue
      dest, position, value, *_ = stage.args
      if dest.op == RangeOp.PARAM and dest.attrs["kind"] == "output" and value.op == RangeOp.INDEX:
        source, at = value.args
        if source.op in (RangeOp.CALL, RangeOp.CARRIED_LOOP) and at is position:
          buf = dict(source.attrs["outputs"])[source.attrs["output"]]
          if buf.attrs["size"] == dest.attrs["size"] and buf.attrs["name"] not in self.buffers:
            self.buffers[buf.attrs["name"]] = self.buffer(dest)
            forwarded.add(stage)
    order = toposort(stages)
    regions = {a for n in order if n.op in _COMPOUND for a in n.args}
    for node in order:
      if node in self.done or node in forwarded:
        continue
      if node.op in _COMPOUND:
        self.compound(node)
      elif node.op == RangeOp.STAGE and node not in regions:
        self.stage(node)
      elif node.op in (RangeOp.CALL, RangeOp.CARRIED_LOOP):
        self.control(node)
      self.done.add(node)
    return self.share(self.top.statements)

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
    """The buffer a ``PARAM``, or a chain of stages writing one, refers to, declared at first use if private."""
    while node.op == RangeOp.STAGE or node.op in _COMPOUND:
      node = node.args[node.attrs["result"]] if node.op == RangeOp.SPARSE_CONTRACT else node.args[0]
    if node.op in (RangeOp.CALL, RangeOp.CARRIED_LOOP):
      node = dict(node.attrs["outputs"])[node.attrs["output"]]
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

  def stage(self, node: RangeNode, scopes: list[_Scope] | None = None, *, skip: int = 0, combine: str = "set") -> None:
    dest, position, value, *loops = node.args
    target = self.buffer(dest)

    def store(scopes: list[_Scope]) -> None:
      at, stored = self.lower(position, scopes), self.lower(value, scopes)
      if combine != "set":
        stored = combine_reduction(p.load(_view(target, at)), stored, combine)
      scopes[-1].statements.append(p.store(_view(target, at), stored))

    self.nest(loops[skip:], [self.top] if scopes is None else scopes, store)

  def compound(self, node: RangeNode) -> None:
    if node.op == RangeOp.SCATTER_ADD:
      self.stage(node.args[0])
      value = node.args[0].args[2]
      if value is const(0, value.dtype) and value.dtype.is_floating:
        loop = self.top.statements[-1]
        self.top.statements[-1] = ProgramNode(loop.op, loop.args, {**loop.attrs, "zero_fill": True}, dtype=loop.dtype)
      self.stage(node.args[1], combine=node.attrs["combine"])
      return
    outer = node.attrs["outer"]

    def regions(scopes: list[_Scope]) -> None:
      for region in node.args:
        self.stage(region, scopes, skip=outer)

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
    rng = p.range_(self.vars[r], *bounds, kind=_KINDS[r.attrs["axis_type"]])
    inner = _Scope(outer.bound | {r}, [], outer.lowered.new_child())
    self.nest(loops[1:], [*scopes, inner], body)
    outer.statements.append(p.for_(rng, inner.statements))

  def lower(self, node: RangeNode, scopes: list[_Scope]) -> ProgramNode:
    """``node`` as a program value inside the innermost of ``scopes``, after the values it reads."""
    lowered = scopes[-1].lowered
    for n in toposort((node,), _operands, lowered):
      if n.op == RangeOp.REDUCE:
        depth = next(k for k, scope in enumerate(scopes) if ranges(n) <= scope.bound)
        scopes[depth].lowered[n] = self.reduce(n, scopes[: depth + 1])
      elif n.op == RangeOp.RANGE:
        lowered[n] = p.var(self.vars[n])
      elif n.op == RangeOp.CONST:
        lowered[n] = constant(n.attrs["value"], n.dtype)
      elif n.op == RangeOp.INDEX:
        source, position = n.args
        lowered[n] = p.load(_view(self.table(source) if is_table(source) else self.buffer(source), lowered[position]))
      else:
        lowered[n] = ProgramNode(ProgramOp(n.op), tuple(lowered[a] for a in n.args), dtype=n.dtype)
    return lowered[node]

  def inline(self, graph: RangeGraph, inputs: Sequence[ProgramNode], outputs: Sequence[ProgramNode], *, hoist: bool = False) -> list[ProgramNode]:
    bindings = {buf.attrs["name"]: actual for buf, actual in zip((*graph.inputs, *graph.outputs), (*inputs, *outputs), strict=True)}
    child = _Bufferize(self.names, {**self.buffers, **bindings})
    child.done = set(self.done)
    child.called = set(self.called)
    statements = child.run(graph.hoisted if hoist else graph.stages)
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
    outputs = {i: self.buffer(buf) for i, buf in node.attrs["outputs"]}
    inputs = [self.buffer(arg) for arg in node.args]
    kind = node.attrs["kind"]
    if kind == "loop":
      self.loop(node, inputs, outputs)
    elif kind == "print":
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
      for graph in node.attrs["branches"]:
        outs = [outputs[i] if i in outputs else self.scratch(buf.dtype, buf.attrs["size"]) for i, buf in enumerate(graph.outputs)]
        bodies.append(self.inline(graph, inputs[1:], outs))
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
    if not size:
      return []
    name = self.names.allocate("i")
    i = p.var(name)
    return [
      p.for_(p.range_(name, 0, size), [p.store(_view(dest, p.add(_integer(dest_at), i)), p.load(_view(source, p.add(_integer(source_at), i))))])
    ]

  def loop(self, node: RangeNode, inputs: list[ProgramNode], outputs: dict[int, ProgramNode]) -> None:
    attrs = node.attrs
    graph, cond = attrs["body"], attrs["cond"]
    nc, length_, indexed = attrs["n_carry"], attrs["length"], attrs["index"]
    starts, strides = attrs["starts"], attrs["strides"]
    sizes, carry_sizes = attrs["sizes"], attrs["carry_sizes"]
    count_slot, trajectories = attrs["count_output"], attrs["trajectories"]
    early = cond is not None or len(inputs) > nc + len(starts)
    count = p.const_int(length_)
    if len(inputs) > nc + len(starts):
      trip = p.load(_view(inputs[-1], p.const_int(0)))
      count = ProgramNode(ProgramOp.MINIMUM, (ProgramNode(ProgramOp.MAXIMUM, (trip, p.const_int(0)), dtype=dtypes.int64), count), dtype=dtypes.int64)
    name = self.names.allocate("i_loop" if isinstance(domain_of(attrs["range"]), Carried) else "it")
    it = p.var(name)
    k = p.sub(p.sub(count, p.const_int(1)), it) if attrs["reverse"] else it
    slots = [self.scratch(buf.dtype, (length_ + 1 if j in trajectories else 2) * carry_sizes[j]) for j, buf in enumerate(inputs[:nc])]

    def at(j: int, t: ProgramNode) -> ProgramNode:
      offset = p.sub(count, t) if attrs["reverse"] else t
      if j not in trajectories and t.op == ProgramOp.CONST_INT:
        return p.const_int((t.attrs["value"] % 2) * carry_sizes[j])
      return p.mul(offset if j in trajectories else p.mod(t, p.const_int(2)), p.const_int(carry_sizes[j]))

    for j, buf in enumerate(slots):
      self.copy(buf, at(j, p.const_int(0)), inputs[j], 0, carry_sizes[j])
    step = self.scratch(dtypes.int64, 1) if indexed else None
    fixed = [*[_view(slots[j], at(j, p.const_int(0))) for j in range(nc)], *([] if step is None else [step])]
    fixed += [_view(buf, p.const_int(start)) for buf, start in zip(inputs[nc : nc + len(starts)], starts, strict=True)]
    scratch = [self.scratch(buf.dtype, size) for buf, size in zip(graph.outputs, sizes, strict=True)]
    if graph.hoisted:
      self.top.statements.extend(self.inline(graph, fixed, scratch, hoist=True))
    ins = [_view(slots[j], at(j, it)) for j in range(nc)]
    body = []
    if step is not None:
      body.append(p.store(_view(step, p.const_int(0)), k))
      ins.append(step)
    ins += [
      _view(buf, p.add(p.const_int(start), p.mul(p.const_int(stride), k)))
      for buf, start, stride in zip(inputs[nc : nc + len(starts)], starts, strides, strict=True)
    ]
    if cond is not None:
      flags = [self.scratch(buf.dtype, buf.attrs["size"]) for buf in cond.outputs]
      body += self.inline(cond, ins, flags)
      body.append(p.break_if(ProgramNode(ProgramOp.NOT, (p.load(_view(flags[0], p.const_int(0))),), dtype=dtypes.bool_)))
    body += self.inline(graph, ins, scratch)
    for j in range(nc):
      body += self.copy_statements(slots[j], at(j, p.add(it, p.const_int(1))), scratch[j], 0, carry_sizes[j])
    for j in range(nc, len(graph.outputs)):
      if j in outputs:
        body += self.copy_statements(outputs[j], p.mul(k, p.const_int(sizes[j])), scratch[j], 0, sizes[j])
    rng = p.range_(name, 0, count, carried=isinstance(domain_of(attrs["range"]), Carried))
    if isinstance(domain_of(attrs["range"]), Mapped):
      rng = ProgramNode(rng.op, rng.args, {**rng.attrs, "mapped": True}, dtype=rng.dtype)
    self.top.statements.append(p.for_(rng, body, exit_var=cond is not None))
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

  def reduce(self, node: RangeNode, scopes: list[_Scope]) -> ProgramNode:
    start, body, *loops = node.args
    kind = node.attrs["kind"]
    name = self.names.allocate("acc")
    acc = p.var(name, node.dtype)
    scopes[-1].statements.append(p.assign(name, self.lower(start, scopes), node.dtype, declare=True))

    def update(inner: list[_Scope]) -> None:
      declarations, (term,) = schedule_values([self.lower(body, inner)], self.scalars)
      combined = p.sub(acc, term) if kind == "sub" else combine_reduction(acc, term, kind)
      inner[-1].statements.extend([*declarations, p.assign(name, combined)])

    self.nest(loops, scopes, update)
    return acc


def _integer(value: ProgramNode | int) -> ProgramNode:
  return p.const_int(value) if isinstance(value, int) else value


def _view(buf: ProgramNode, at: ProgramNode) -> ProgramNode:
  if buf.op == ProgramOp.VIEW:
    return ProgramNode(ProgramOp.VIEW, (p.add(buf.args[0], at),), buf.attrs, dtype=buf.dtype)
  return p.view(buf, [at])
