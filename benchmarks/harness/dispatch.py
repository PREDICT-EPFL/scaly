"""Static counts of the mapped dispatch loops in a rendered function's Program IR."""

from __future__ import annotations

import operator
from collections.abc import Callable, Mapping
from types import MappingProxyType

import numpy as np

from scaly.function.concrete import ConcreteFunction
from scaly.ir.expr import is_map, topo
from scaly.ir.program import ProgramNode, ProgramOp, walk_program

_ARITHMETIC_OPS = frozenset(
  {
    ProgramOp.ADD,
    ProgramOp.SUB,
    ProgramOp.MUL,
    ProgramOp.DIV,
    ProgramOp.MOD,
    ProgramOp.NEG,
    ProgramOp.SIN,
    ProgramOp.COS,
    ProgramOp.TAN,
    ProgramOp.ASIN,
    ProgramOp.ACOS,
    ProgramOp.ATAN,
    ProgramOp.SINH,
    ProgramOp.COSH,
    ProgramOp.TANH,
    ProgramOp.ERF,
    ProgramOp.EXP,
    ProgramOp.LOG,
    ProgramOp.SQRT,
    ProgramOp.ABS,
    ProgramOp.FLOOR,
    ProgramOp.CEIL,
    ProgramOp.POW,
    ProgramOp.ATAN2,
    ProgramOp.MINIMUM,
    ProgramOp.MAXIMUM,
  }
)


_INTEGER_OPS: dict[ProgramOp, Callable[[int, int], int]] = {ProgramOp.ADD: operator.add, ProgramOp.SUB: operator.sub, ProgramOp.MUL: operator.mul}


def _integer(node: ProgramNode, env: Mapping[str, int]) -> int | None:
  if node.op == ProgramOp.CONST_INT:
    return int(node.attrs["value"])
  if node.op == ProgramOp.VAR:
    return env.get(node.attrs["name"])
  if (op := _INTEGER_OPS.get(ProgramOp(node.op))) is None:
    return None
  left, right = (_integer(a, env) for a in node.args)
  return None if left is None or right is None else op(left, right)


def _static_trip_count(rng: ProgramNode, env: Mapping[str, int] = MappingProxyType({})) -> int | None:
  """The trips of a loop whose bounds depend on nothing but the enclosing loops in ``env``."""
  start, stop, step = (_integer(a, env) for a in rng.args)
  if start is None or stop is None or step is None or step <= 0:
    return None
  return max(0, -(-(stop - start) // step))


def dispatch_metrics(fun: ConcreteFunction, prog: ProgramNode) -> tuple[int | str, int | str, int | str]:
  """Return the retained mapped range trip count, workspace, and arithmetic per iteration.

  A function mapped over several lengths groups its dispatch loops by trip count and reports the
  family whose trip count times per-iteration arithmetic is largest; the arithmetic column is that family's per-iteration figure
  and the workspace is the maximum over every dispatch.
  """
  vmaps = [node for node in topo(fun.outputs) if is_map(node)]
  trip_counts = {int(node.attrs["length"]) for node in vmaps}
  if not vmaps:
    return "", "", ""
  mapped_callees = {str(node.attrs["callee"].name) for node in vmaps}
  proc_count = int(prog.attrs.get("proc_count", 0))
  procs = {proc.attrs["name"]: proc for proc in prog.args[:proc_count]}
  arithmetic_cache: dict[str, int] = {}
  workspace_cache: dict[str, int] = {}

  def arithmetic(node: ProgramNode, env: Mapping[str, int] = MappingProxyType({})) -> int:
    if node.op == ProgramOp.FOR and "vector_helper" in node.attrs:
      return int(node.attrs["vector_count"]) * sum(arithmetic(child, env) for child in node.args[1].args[1:])
    if node.op == ProgramOp.FOR:
      rng, *body = node.args
      count = _static_trip_count(rng, env)
      if count is None:
        raise LookupError("dynamic loop has no static arithmetic count")
      name = rng.attrs["name"]
      bounds = (a for child in body for n in walk_program(child) if n.op == ProgramOp.RANGE for a in walk_program(n))
      if not any(a.op == ProgramOp.VAR and a.attrs["name"] == name for a in bounds):
        return count * sum(arithmetic(child, env) for child in body)
      first, step = (_integer(a, env) or 0 for a in (rng.args[0], rng.args[2]))
      return sum(arithmetic(child, {**env, name: first + step * k}) for k in range(count) for child in body)
    if node.op == ProgramOp.CALL:
      callee = str(node.attrs["callee"])
      if callee not in procs:
        raise LookupError(f"callee {callee!r} has no Program IR procedure")
      return proc_arithmetic(callee)
    return (1 if node.op in _ARITHMETIC_OPS and node.dtype.is_floating else 0) + sum(arithmetic(child, env) for child in node.args)

  def proc_arithmetic(name: str) -> int:
    if name not in arithmetic_cache:
      proc = procs[name]
      param_count = int(proc.attrs["param_count"])
      arithmetic_cache[name] = 0
      arithmetic_cache[name] = sum(arithmetic(stmt) for stmt in proc.args[param_count:])
    return arithmetic_cache[name]

  def calls(node: ProgramNode) -> set[str]:
    found = {str(node.attrs["callee"])} if node.op == ProgramOp.CALL else set()
    for child in node.args:
      found.update(calls(child))
    return found

  def proc_workspace(name: str) -> int:
    if name not in workspace_cache:
      proc = procs[name]
      param_count = int(proc.attrs["param_count"])
      body = proc.args[param_count:]
      own = 0
      callees: set[str] = set()
      for stmt in body:
        callees.update(calls(stmt))
        if stmt.op != ProgramOp.BUFFER or stmt.attrs.get("address_space") != "private":
          continue
        if stmt.dtype.is_floating:
          size = 1
          for dim in stmt.attrs["shape"]:
            size *= int(dim)
          own += size or 1
      if callees - procs.keys():
        raise LookupError("callee has no Program IR procedure")
      workspace_cache[name] = own
      workspace_cache[name] = own + max((proc_workspace(callee) for callee in callees), default=0)
    return workspace_cache[name]

  dispatches: dict[int, list[str]] = {}
  fused: dict[int, int] = {}
  root = procs[fun.name]
  declarations = {node.attrs["name"]: node for node in walk_program(root) if node.op == ProgramOp.BUFFER}
  fused_workspace = 0
  for stmt in root.args[int(root.attrs["param_count"]) :]:
    retained_call = stmt.op == ProgramOp.FOR and stmt.args[-1].op == ProgramOp.CALL
    if stmt.op == ProgramOp.FOR and not retained_call and (stmt.args[0].attrs.get("mapped") or stmt.attrs.get("vector_mapped")):
      count = int(stmt.attrs["vector_count"]) if stmt.attrs.get("vector_mapped") else _static_trip_count(stmt.args[0])
      body = stmt.args[1].args[1:] if stmt.attrs.get("vector_mapped") else stmt.args[1:]
      if count is not None:
        try:
          fused[count] = fused.get(count, 0) + sum(arithmetic(child) for child in body)
          owners = {node.attrs["buffer"] for node in walk_program(stmt) if node.op == ProgramOp.VIEW}
          scratch = sum(
            int(np.prod(declarations[name].attrs["shape"]))
            for name in owners
            if name in declarations and declarations[name].dtype.is_floating and declarations[name].attrs.get("address_space") == "private"
          )
          fused_workspace = max(fused_workspace, scratch + max((proc_workspace(name) for name in calls(stmt)), default=0))
        except LookupError:
          return "", "", ""
      continue
    call, count = None, 1
    if stmt.op == ProgramOp.FOR and stmt.args[-1].op == ProgramOp.CALL and all(node.op == ProgramOp.ASSIGN for node in stmt.args[1:-1]):
      call, count = stmt.args[-1], _static_trip_count(stmt.args[0])
    elif stmt.op == ProgramOp.CALL:
      call = stmt
    if call is not None and count in trip_counts:
      callee = str(call.attrs["callee"])
      origin = procs[callee].attrs.get("hoisted_from", callee) if callee in procs else callee
      if origin in mapped_callees:
        dispatches.setdefault(count, []).append(callee)
  if not dispatches and not fused:
    return "", "", ""
  try:
    work = dict(fused)
    for count, callees in dispatches.items():
      work[count] = work.get(count, 0) + sum(proc_arithmetic(callee) for callee in callees)
    workspace = max(fused_workspace, max((proc_workspace(callee) for callees in dispatches.values() for callee in callees), default=0))
  except LookupError:
    return "", "", ""
  trip_count = max(work, key=lambda count: count * work[count])
  return trip_count, workspace, work[trip_count]
