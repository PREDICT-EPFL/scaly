"""Measure storage and work in lowered programs."""

from __future__ import annotations

from collections import Counter
from math import prod

from scaly.ir.program import ProgramNode, ProgramOp, walk_program
from scaly.passes.range import lower_function, main_proc


def loop_carry_storage(fun) -> list[list[int]]:
  """Sizes of the final carry and any carry-sized scratch accessed in each rolled loop."""
  seen = {}
  lower_function(fun, observe=seen.__setitem__)
  proc = main_proc(seen["lowered"])
  carry = proc.args[proc.attrs["input_count"]]
  size = prod(carry.attrs["shape"])
  sizes = {
    buf.attrs["name"]: prod(buf.attrs["shape"])
    for buf in walk_program(proc)
    if buf.op == ProgramOp.BUFFER
    and buf.dtype == carry.dtype
    and (buf is carry or buf.attrs["address_space"] == "private")
    and prod(buf.attrs["shape"]) >= size
  }
  return [
    sorted(sizes[name] for name in {n.attrs["buffer"] for n in walk_program(loop) if n.op == ProgramOp.VIEW} & sizes.keys())
    for loop in walk_program(proc)
    if loop.op == ProgramOp.FOR and loop.args[0].attrs.get("carried")
  ]


_INTEGER = {
  ProgramOp.ADD: lambda a, b: a + b,
  ProgramOp.SUB: lambda a, b: a - b,
  ProgramOp.MUL: lambda a, b: a * b,
  ProgramOp.DIV: lambda a, b: a // b,
  ProgramOp.MOD: lambda a, b: a % b,
  ProgramOp.MINIMUM: min,
  ProgramOp.MAXIMUM: max,
  ProgramOp.EQ: lambda a, b: a == b,
}


def executed(program: ProgramNode) -> Counter[ProgramOp]:
  """How often each floating-point op, and each store, runs in one call of ``program``'s main procedure.

  Loop bounds may read constant tables at the indices of enclosing loops, as compressed loops do.
  Each statement's expression is counted as a tree, a call counts its callee once per call, and both
  branches of an ``if`` count unless it only compares the step of a loop, so the result bounds what any input runs.
  """
  procs = {proc.attrs["name"]: proc for proc in program.args if proc.op == ProgramOp.PROC}
  tables = {n.attrs["name"]: n.attrs["values"] for n in walk_program(program) if n.op == ProgramOp.BUFFER and n.attrs["address_space"] == "constant"}
  counts: Counter[ProgramOp] = Counter()

  def value(node: ProgramNode, env: dict[str, int]) -> int:
    if node.op == ProgramOp.CONST_INT:
      return int(node.attrs["value"])
    if node.op == ProgramOp.VAR:
      return env[node.attrs["name"]]
    if node.op == ProgramOp.CAST:
      return value(node.args[0], env)
    if node.op == ProgramOp.LOAD:
      view = node.args[0]
      return int(tables[view.attrs["buffer"]][value(view.args[0], env)])
    return _INTEGER[node.op](*(value(a, env) for a in node.args))

  def expression(node: ProgramNode, times: int) -> None:
    if node.dtype.is_floating and node.op not in (ProgramOp.LOAD, ProgramOp.VAR, ProgramOp.CONST_FLOAT, ProgramOp.VIEW):
      counts[node.op] += times
    for arg in node.args:
      if arg.op != ProgramOp.VIEW:
        expression(arg, times)

  def statements(body: tuple[ProgramNode, ...], env: dict[str, int]) -> None:
    for stmt in body:
      if stmt.op == ProgramOp.FOR:
        rng = stmt.args[0]
        start, stop, step = (value(a, env) for a in rng.args)
        for i in range(start, stop, step):
          statements(stmt.args[1:], {**env, rng.attrs["name"]: i})
      elif stmt.op == ProgramOp.BLOCK:
        statements(stmt.args, env)
      elif stmt.op == ProgramOp.IF:
        expression(stmt.args[0], 1)
        test, *arms = stmt.args
        if test.op == ProgramOp.EQ and all(a.op == ProgramOp.CONST_INT or a.op == ProgramOp.VAR and a.attrs["name"] in env for a in test.args):
          arms = arms[:1] if value(test, env) else arms[1:]
        statements(tuple(arms), env)
      elif stmt.op == ProgramOp.CALL and stmt.attrs["callee"] in procs:
        run(procs[stmt.attrs["callee"]])
      elif stmt.op in (ProgramOp.STORE, ProgramOp.ASSIGN):
        if stmt.op != ProgramOp.ASSIGN:
          counts[ProgramOp.STORE] += 1 if stmt.op == ProgramOp.STORE else 2
        for arg in stmt.args:
          if arg.op != ProgramOp.VIEW:
            expression(arg, 1)

  def run(proc: ProgramNode) -> None:
    statements(proc.args, {})

  run(program.args[int(program.attrs["proc_count"]) - 1])
  return counts
