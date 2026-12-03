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
from ...ir.program import ProgramNode, ProgramOp, RangeKind
from ...ir.range import AxisType, Compressed, RangeNode, RangeOp, const, domain_of, length, table, toposort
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

  def run(self, stages: Sequence[RangeNode]) -> list[ProgramNode]:
    order = toposort(stages)
    regions = {a for n in order if n.op in _COMPOUND for a in n.args}
    for node in order:
      if node.op in _COMPOUND:
        self.compound(node)
      elif node.op == RangeOp.STAGE and node not in regions:
        self.stage(node)
    return self.top.statements

  def buffer(self, node: RangeNode) -> ProgramNode:
    """The buffer a ``PARAM``, or a chain of stages writing one, refers to, declared at first use if private."""
    while node.op == RangeOp.STAGE or node.op in _COMPOUND:
      node = node.args[node.attrs["result"]] if node.op == RangeOp.SPARSE_CONTRACT else node.args[0]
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
        stored = combine_reduction(p.load(p.view(target, [at])), stored, combine)
      declarations, (at, stored) = schedule_values([at, stored], self.scalars)
      scopes[-1].statements.extend([*declarations, p.store(p.view(target, [at]), stored)])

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
        lowered[n] = p.load(p.view(self.table(source) if is_table(source) else self.buffer(source), [lowered[position]]))
      else:
        lowered[n] = ProgramNode(ProgramOp(n.op), tuple(lowered[a] for a in n.args), dtype=n.dtype)
    return lowered[node]

  def reduce(self, node: RangeNode, scopes: list[_Scope]) -> ProgramNode:
    start, body, *loops = node.args
    kind = node.attrs["kind"]
    name = self.names.allocate("acc")
    acc = p.var(name, node.dtype)
    scopes[-1].statements.append(p.assign(name, self.lower(start, scopes), node.dtype, declare=True))

    def update(inner: list[_Scope]) -> None:
      declarations, (term,) = schedule_values([self.lower(body, inner)], self.scalars)
      inner[-1].statements.extend([*declarations, p.assign(name, combine_reduction(acc, term, kind))])

    self.nest(loops, scopes, update)
    return acc
