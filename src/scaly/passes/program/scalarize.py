"""Expand small procedures into shared scalar values before buffer fusion and workspace packing."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from ...ir import program as p
from ...ir.program import ProgramNode, ProgramOp, walk_program
from ...ir.support import Support
from ...utils.names import NameScope, c_ident
from ..arith import CONSTANTS, constant, fold_program
from ._common import name_scope
from .fold_reorders import fold_reorders
from .scheduling import ScalarNameAllocator, schedule_values


AUTO_SCALAR_OPS_PER_PROC = 4096
AUTO_SCALAR_GROWTH_PER_PROGRAM = 16_384
AUTO_EXPANSION_WORK_PER_PROC = 65_536


class _InputValues(dict[int, ProgramNode | None]):
  def __init__(self, buffer: ProgramNode) -> None:
    super().__init__()
    self.buffer = buffer

  def __missing__(self, index: int) -> ProgramNode:
    values = self.buffer.attrs.get("values")
    value = constant(values[index], self.buffer.dtype) if values is not None else p.load(p.view(self.buffer, [p.const_int(index)]))
    self[index] = value
    return value


@dataclass(slots=True)
class _Pointer:
  values: list[ProgramNode | None] | dict[int, ProgramNode | None]
  offset: int = 0
  support: Support = None


class _DataDependent(Exception):
  """An address, range bound or branch selector that does not fold to a constant."""


class _OverBudget(Exception):
  pass


@dataclass(slots=True)
class _Budget:
  """The operations a static loop may still compute, and the work it may still do, before expansion gives up.

  Each operation of a stored or assigned value counts once, the first time the loop reaches it, and
  only when it is not a constant after unrolling: index arithmetic and masked entries fold away, a
  value moved through work buffers and carries is one local in the generated code, and an expression
  nested in one store costs each of its operations. A read costs nothing of its own, since it
  reaches the code only as an operand or as a stored value. Each store the expansion leaves in the
  code is charged apart, so a value copied into many results costs every copy. Work counts every
  statement, range trip and allocated element, and is charged before it is done.
  """

  values: int
  work: int = AUTO_EXPANSION_WORK_PER_PROC
  seen: set[ProgramNode] = field(default_factory=set)

  def spend(self, value: ProgramNode) -> None:
    pending = [value]
    while pending:
      node = pending.pop()
      if node.op in CONSTANTS or node.op in (ProgramOp.VAR, ProgramOp.LOAD) or node in self.seen:
        continue
      self.seen.add(node)
      self.values -= 1
      pending.extend(node.args)
    if self.values < 0:
      raise _OverBudget

  def charge(self, work: int) -> None:
    self.work -= work
    if self.work < 0:
      raise _OverBudget


class _Frame:
  def __init__(
    self,
    proc: ProgramNode,
    pointers: list[_Pointer],
    procs: dict[str, ProgramNode],
    folded: dict[tuple[ProgramNode, tuple[ProgramNode, ...]], ProgramNode],
    *,
    strict: bool = False,
    budget: _Budget | None = None,
  ) -> None:
    self.strict = strict
    self.budget = budget
    self.procs = procs
    self.folded = folded
    self.buffers = {
      param.attrs["name"]: _Pointer(ptr.values, ptr.offset, param.attrs.get("support"))
      for param, ptr in zip(proc.args[: proc.attrs["param_count"]], pointers, strict=True)
    }
    self.variables: dict[str, ProgramNode] = {}

  def pointer(self, node: ProgramNode) -> _Pointer:
    if node.op == ProgramOp.BUFFER:
      return self.buffers[node.attrs["name"]]
    ptr = self.buffers[node.attrs["buffer"]]
    index = self.scalar(node.args[0], {})
    if index.op != ProgramOp.CONST_INT:
      raise _DataDependent
    offset = index.attrs["value"]
    return _Pointer(ptr.values, ptr.offset + offset)

  def scalar(self, node: ProgramNode, memo: dict[ProgramNode, ProgramNode]) -> ProgramNode:
    stack = [(node, False)]
    while stack:
      n, ready = stack.pop()
      if n in memo:
        continue
      if n.op in CONSTANTS:
        memo[n] = n
      elif n.op == ProgramOp.VAR:
        memo[n] = self.variables[n.attrs["name"]]
      elif n.op == ProgramOp.LOAD:
        ptr = self.pointer(n.args[0])
        value = ptr.values[ptr.offset]
        assert value is not None, "scalarization read an uninitialized buffer element"
        memo[n] = value
      elif ready:
        args = tuple(memo[a] for a in n.args)
        key = n, args
        value = self.folded.get(key)
        if value is None:
          attrs = {**n.attrs, "strict": True} if self.strict and n.dtype.is_floating else n.attrs
          value = self.folded[key] = fold_program(ProgramNode(n.op, args, attrs, dtype=n.dtype))
        memo[n] = value
      else:
        stack.append((n, True))
        stack.extend((a, False) for a in reversed(n.args) if a not in memo)
    return memo[node]

  def run(self, body: tuple[ProgramNode, ...]) -> None:
    for stmt in body:
      if self.budget is not None:
        self.budget.charge(1)
      if stmt.op == ProgramOp.BUFFER:
        if "alias_of" in stmt.attrs:
          src = self.buffers[stmt.attrs["alias_of"]]
          ptr = _Pointer(src.values, src.offset + stmt.attrs["alias_offset"])
        else:
          if self.budget is not None:
            self.budget.charge(math.prod(stmt.attrs["shape"]))
          values = stmt.attrs.get("values")
          ptr = _Pointer([constant(v, stmt.dtype) for v in values] if values is not None else [None] * math.prod(stmt.attrs["shape"]))
        ptr.support = stmt.attrs.get("support")
        self.buffers[stmt.attrs["name"]] = ptr
      elif stmt.op == ProgramOp.STORE:
        ptr = self.pointer(stmt.args[0])
        base = self.buffers[stmt.args[0].attrs["buffer"]]
        value = ptr.values[ptr.offset] = (
          constant(0, stmt.dtype) if base.support is not None and ptr.offset - base.offset not in base.support else self.scalar(stmt.args[1], {})
        )
        if self.budget is not None:
          self.budget.spend(value)
      elif stmt.op == ProgramOp.ASSIGN:
        value = self.variables[stmt.attrs["target"]] = self.scalar(stmt.args[0], {})
        if self.budget is not None:
          self.budget.spend(value)
      elif stmt.op == ProgramOp.FOR:
        rng = stmt.args[0]
        start, stop, step = (self._constant(a) for a in rng.args)
        if self.budget is not None:
          self.budget.charge(len(range(start, stop, step)))
        for i in range(start, stop, step):
          self.variables[rng.attrs["name"]] = p.const_int(i)
          self.run(stmt.args[1:])
      elif stmt.op == ProgramOp.IF:
        self.run(stmt.args[1 if self._constant(stmt.args[0]) else 2].args)
      elif stmt.op == ProgramOp.CALL:
        callee = self.procs[stmt.attrs["callee"]]
        frame = _Frame(callee, [self.pointer(a) for a in stmt.args], self.procs, self.folded, strict=self.strict, budget=self.budget)
        frame.run(callee.args[callee.attrs["param_count"] :])
      else:
        raise NotImplementedError(f"scalarization does not support {stmt.op}")

  def _constant(self, node: ProgramNode) -> int:
    value = self.scalar(node, {})
    if value.op not in CONSTANTS:
      raise _DataDependent
    return value.attrs["value"]


def expand_static_loop(
  params: list[ProgramNode],
  body: list[ProgramNode],
  results: list[tuple[ProgramNode, int]],
  procs: dict[str, ProgramNode],
  names: NameScope,
  *,
  budget: int | None = None,
) -> list[ProgramNode]:
  """Interpret an ordered static loop, preserving floating arithmetic and writing through mutable storage.

  Bounds and branches inside the loop must fold to constants at each step. With ``budget``, the
  distinct operations that are not constants in the values the carried range stores or assigns
  through every callee, and the stores of the results, are counted, and ``_OverBudget`` is raised
  once they exceed it or once the interpretation's work exceeds ``AUTO_EXPANSION_WORK_PER_PROC``.
  Their sum bounds the code the expansion generates: its operations, and one store per result.
  """
  proc = p.proc("static_loop", params, body)
  frame = _Frame(proc, [_Pointer(_InputValues(buf)) for buf in params], procs, {}, strict=True)
  loop_budget = None if budget is None else _Budget(budget)
  for stmt in body:
    carried = stmt.op == ProgramOp.FOR and stmt.args[0].attrs.get("carried")
    frame.budget = loop_budget if carried else None
    frame.run((stmt,))
  buffers = {buf.attrs["name"]: buf for buf in (*params, *body) if buf.op == ProgramOp.BUFFER}
  targets, values = [], []
  for buf, size in results:
    if not size:
      continue
    ptr = frame.buffers[buf.attrs["name"]]
    offset = 0
    while "alias_of" in buf.attrs:
      offset += buf.attrs["alias_offset"]
      buf = buffers[buf.attrs["alias_of"]]
    for at in range(size):
      value = ptr.values[ptr.offset + at]
      assert value is not None
      targets.append(p.view(buf, [p.const_int(offset + at)]))
      values.append(value)
      # Every result is a store in the generated code, whatever its value cost.
      if loop_budget is not None:
        loop_budget.values -= 1
  if loop_budget is not None and loop_budget.values < 0:
    raise _OverBudget
  declarations, values = schedule_values(values, ScalarNameAllocator(names))
  return [
    *(stmt for stmt in body if stmt.op == ProgramOp.BUFFER),
    *declarations,
    *(p.store(target, value) for target, value in zip(targets, values, strict=True)),
  ]


def _scalarize_proc(proc: ProgramNode, procs: dict[str, ProgramNode]) -> ProgramNode:
  params = proc.args[: proc.attrs["param_count"]]
  if any(param.attrs.get("intent") == "inout" for param in params):
    raise NotImplementedError("scalarize refuses inout parameters")
  n_in = proc.attrs["input_count"]
  pointers = [
    _Pointer([p.load(p.view(param, [p.const_int(i)])) if k < n_in else None for i in range(math.prod(param.attrs["shape"]))])
    for k, param in enumerate(params)
  ]
  frame = _Frame(proc, pointers, procs, {})
  frame.run(proc.args[len(params) :])
  outputs: list[tuple[ProgramNode, ProgramNode]] = []
  for param, ptr in zip(params[n_in:], pointers[n_in:], strict=True):
    for i in range(math.prod(param.attrs["shape"])):
      value = ptr.values[i]
      assert value is not None, "scalarization left an output element uninitialized"
      outputs.append((p.view(param, [p.const_int(i)]), value))
  names = ScalarNameAllocator({c_ident(param.attrs["name"]) for param in params})
  declarations, values = schedule_values([value for _, value in outputs], names)
  body = [*declarations, *(p.store(target, value) for (target, _), value in zip(outputs, values, strict=True))]
  return ProgramNode(proc.op, (*params, *body), {**proc.attrs, "scalarized": True}, dtype=proc.dtype)


def _scalar_cost(proc: ProgramNode) -> tuple[int, int]:
  """The scalar operations a procedure emits, and those plus its statements, counting products repeated at their uses."""
  ops = statements = 0
  stack = list(proc.args[proc.attrs["param_count"] :])
  while stack:
    node = stack.pop()
    ops += node.op in p.SCALAR_OPS - {*CONSTANTS, ProgramOp.VAR, ProgramOp.LOAD}
    statements += node.op in {ProgramOp.ASSIGN, ProgramOp.STORE}
    stack.extend(node.args)
  return ops, ops + statements


def scalarize_program(prog: ProgramNode) -> ProgramNode:
  """Expand selected procedures, bounded under auto and only through eligible pure callees."""
  procs = {pr.attrs["name"]: pr for pr in prog.args[: prog.attrs["proc_count"]]}
  expansion_work: dict[str, int | None] = {}

  def work(stmt: ProgramNode) -> int | None:
    total = 0
    stack = [(stmt, 1)]
    while stack:
      node, factor = stack.pop()
      if node.op == ProgramOp.CALL:
        callee_work = expansion_work.get(node.attrs["callee"])
        if callee_work is None:
          return None
        total += factor * callee_work
      elif node.op == ProgramOp.FOR:
        rng = node.args[0]
        if rng.attrs.get("carried") or any(a.op != ProgramOp.CONST_INT for a in rng.args):
          return None
        start, stop, step = (a.attrs["value"] for a in rng.args)
        if step <= 0:
          return None
        stack.extend((s, factor * len(range(start, stop, step))) for s in node.args[1:])
      elif node.op == ProgramOp.BUFFER:
        total += factor * math.prod(node.attrs["shape"])
      elif node.op in (ProgramOp.STORE, ProgramOp.ASSIGN):
        total += factor
      else:
        return None
    return total

  scalar_growth = 0
  replacements: dict[str, ProgramNode] = {}
  for name, proc in procs.items():
    body_work = [work(stmt) for stmt in proc.args[proc.attrs["param_count"] :]]
    param_work = sum(math.prod(param.attrs["shape"]) for param in proc.args[: proc.attrs["param_count"]])
    total_work = param_work + sum(value for value in body_work if value is not None)
    mode = proc.attrs.get("scalarize_mode", "disabled")
    eligible = (
      mode != "disabled"
      and all(value is not None for value in body_work)
      and not any(param.attrs.get("intent") == "inout" for param in proc.args[: proc.attrs["param_count"]])
    )
    if eligible and proc.attrs["lowering"] == "auto" and total_work > AUTO_EXPANSION_WORK_PER_PROC:
      eligible = False
    if not eligible:
      expansion_work[name] = None
      continue
    if mode == "inline":
      expansion_work[name] = total_work
      continue
    try:
      candidate = _scalarize_proc(proc, procs)
    except _DataDependent:
      expansion_work[name] = None
      continue
    ops, growth = _scalar_cost(candidate)
    if proc.attrs["lowering"] == "auto" and (ops > AUTO_SCALAR_OPS_PER_PROC or scalar_growth + growth > AUTO_SCALAR_GROWTH_PER_PROGRAM):
      expansion_work[name] = None
      continue
    replacements[name] = candidate
    expansion_work[name] = total_work
    scalar_growth += growth
  args = [replacements.get(pr.attrs.get("name"), pr) for pr in prog.args]
  if args and args[-1].attrs.get("fold_reorders"):
    root, specialized = fold_reorders(args, set(replacements), name_scope(prog))
    # Each specialization adds its body; an original that nothing calls any more gives its own back.
    called = {node.attrs["callee"] for pr in (*args[:-1], root) for node in walk_program(pr) if node.op == ProgramOp.CALL}
    stems = {pr.attrs["reordered_from"] for pr in specialized} - called
    copies = sum(_scalar_cost(pr)[1] for pr in specialized) - sum(_scalar_cost(pr)[1] for pr in args[:-1] if pr.attrs["name"] in stems)
    if (specialized or root.args != args[-1].args) and scalar_growth + copies <= AUTO_SCALAR_GROWTH_PER_PROGRAM:
      args = [*args[:-1], *specialized, root]
      return ProgramNode(prog.op, tuple(args), {**prog.attrs, "proc_count": len(args)}, dtype=prog.dtype)
  return ProgramNode(prog.op, tuple(args), prog.attrs, dtype=prog.dtype)
