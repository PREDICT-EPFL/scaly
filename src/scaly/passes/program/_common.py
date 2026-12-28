"""Shared Program IR traversal and procedure helpers for optimization passes."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from ...ir.match import Pattern, rewrite
from ...ir.program import ProgramNode, ProgramOp, entry_procs, walk_program
from ...utils.names import c_ident, NameScope

type Rebuild = Callable[[ProgramNode, tuple[ProgramNode, ...]], ProgramNode]


def rebuild_program(node: ProgramNode, args: tuple[ProgramNode, ...]) -> ProgramNode:
  """The program-dialect adapter for ``ir.match.rewrite``: ``node`` with new ``args``."""
  return ProgramNode(node.op, args, node.attrs, dtype=node.dtype)


def substitute_var(node: ProgramNode, name: str, replacement: ProgramNode, rebuild: Rebuild = rebuild_program) -> ProgramNode:
  """Replace each variable named ``name`` below ``node``."""
  pattern = Pattern(ProgramOp.VAR, lambda n: n.attrs["name"] == name, lambda _n: replacement)
  return rewrite(node, [pattern], rebuild=rebuild, fixpoint=False)


def trip_count(rng: ProgramNode) -> int | None:
  """Return a static range's iteration count, or ``None`` for dynamic or invalid ranges."""
  start, stop, step = rng.args
  if any(node.op != ProgramOp.CONST_INT for node in (start, stop, step)):
    return None
  span = int(stop.attrs["value"]) - int(start.attrs["value"])
  stride = int(step.attrs["value"])
  return max(0, -(-span // stride)) if stride > 0 else None


def prints(node: ProgramNode) -> bool:
  """Whether ``node`` holds a print, which has to run each time its statement does."""
  return any(n.op == ProgramOp.PRINT for n in walk_program(node))


def _proc_parts(proc: ProgramNode) -> tuple[list[ProgramNode], list[ProgramNode]]:
  """Split a PROC into (params, body statements)."""
  pc = int(proc.attrs["param_count"])
  return list(proc.args[:pc]), list(proc.args[pc:])


def _rebuild_proc(proc: ProgramNode, params: list[ProgramNode], body: list[ProgramNode], **extra_attrs: object) -> ProgramNode:
  attrs = {**proc.attrs, "param_count": len(params), **extra_attrs}
  return ProgramNode(ProgramOp.PROC, (*params, *body), attrs, dtype=proc.dtype)


def _map_procs(prog: ProgramNode, fn: Callable[[ProgramNode], ProgramNode]) -> ProgramNode:
  """Apply a per-PROC transform to every proc."""
  return ProgramNode(ProgramOp.PROGRAM, tuple(fn(pr) for pr in prog.args), prog.attrs, dtype=prog.dtype)


def _size_of(shape: tuple[int, ...]) -> int:
  n = 1
  for d in shape:
    n *= int(d)
  return n or 1


def _call_arg_buffer(arg: ProgramNode) -> str | None:
  if arg.op == ProgramOp.BUFFER:
    return arg.attrs["name"]
  if arg.op == ProgramOp.VIEW:
    return arg.attrs["buffer"]
  return None


@dataclass(frozen=True)
class BufferRefs:
  """Buffer names read and written directly or through calls by one statement."""

  loads: frozenset[str]
  stores: frozenset[str]
  call_inputs: frozenset[str]
  call_outputs: frozenset[str]

  @property
  def reads(self) -> frozenset[str]:
    return self.loads | self.call_inputs

  @property
  def writes(self) -> frozenset[str]:
    return self.stores | self.call_outputs

  @property
  def call_args(self) -> frozenset[str]:
    return self.call_inputs | self.call_outputs


def buffer_refs(stmt: ProgramNode) -> BufferRefs:
  """Return direct and call-mediated buffer references."""
  loads: set[str] = set()
  stores: set[str] = set()
  call_inputs: set[str] = set()
  call_outputs: set[str] = set()
  for n in walk_program(stmt):
    if n.op == ProgramOp.LOAD:
      loads.add(n.args[0].attrs["buffer"])
    elif n.op == ProgramOp.STORE:
      stores.add(n.args[0].attrs["buffer"])
    elif n.op == ProgramOp.CALL:
      n_in, n_out = n.attrs.get("n_in"), n.attrs.get("n_out")
      for k, a in enumerate(n.args):
        name = _call_arg_buffer(a)
        if name is not None:
          if n_in is None or k < n_in:
            call_inputs.add(name)
          if k in n.attrs.get("inout", ()) or n_in is None or n_out is None or n_in <= k < n_in + n_out:
            call_outputs.add(name)
  return BufferRefs(frozenset(loads), frozenset(stores), frozenset(call_inputs), frozenset(call_outputs))


def name_scope(prog: ProgramNode) -> NameScope:
  """Seed the program name authority with the declarations already in the IR."""
  names = {
    c_ident(n.attrs[key])
    for n in walk_program(prog)
    for key in ("name", "target", "callee", "vector_helper", "lane_width", "lane_vector")
    if key in n.attrs
  }
  names.update(f"{c_ident(n.attrs['name'])}_raw" for n in walk_program(prog) if n.op == ProgramOp.PROC)
  return NameScope(names)


def prune_procedures(prog: ProgramNode) -> ProgramNode:
  """Keep the procedures reachable from the entry procedures, and the constant tables they read."""
  procs = prog.args
  if not procs:
    return prog
  table = {proc.attrs["name"]: proc for proc in procs}
  reachable: set[str] = set()
  pending = [proc.attrs["name"] for proc in entry_procs(prog)]
  while pending:
    name = pending.pop()
    if name in reachable or name not in table:
      continue
    reachable.add(name)
    pending.extend(n.attrs["callee"] for n in walk_program(table[name]) if n.op == ProgramOp.CALL)
  kept = []
  for proc in (proc for proc in procs if proc.attrs["name"] in reachable):
    refs = buffer_refs(proc)
    args = tuple(n for n in proc.args if n.op != ProgramOp.BUFFER or "values" not in n.attrs or n.attrs["name"] in refs.reads)
    kept.append(proc if len(args) == len(proc.args) else ProgramNode(proc.op, args, proc.attrs, dtype=proc.dtype))
  if len(kept) == len(procs) and all(a is b for a, b in zip(kept, procs, strict=True)):
    return prog
  return ProgramNode(ProgramOp.PROGRAM, tuple(kept), {**prog.attrs, "proc_count": len(kept)}, dtype=prog.dtype)
