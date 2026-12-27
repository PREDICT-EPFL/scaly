"""Merge internal procedures that are equal up to their local names, redirecting their calls to one definition."""

from __future__ import annotations

from collections import Counter

from ...ir.match import Pattern, rewrite
from ...ir.program import ProgramNode, ProgramOp, walk_program
from ._common import rebuild_program

# The attributes that hold a name declared inside the procedure, by op. A VAR may also name a global,
# such as a lane-width macro, which stays as it is.
_LOCAL_NAMES = {
  ProgramOp.BUFFER: ("name", "chunk_scope"),
  ProgramOp.VIEW: ("buffer",),
  ProgramOp.VAR: ("name",),
  ProgramOp.ASSIGN: ("target",),
  ProgramOp.RANGE: ("name",),
  ProgramOp.FOR: ("vector_helper",),
}


def _declared(proc: ProgramNode) -> set[str]:
  return {
    n.attrs[key]
    for n in walk_program(proc)
    if n.op in (ProgramOp.BUFFER, ProgramOp.RANGE, ProgramOp.ASSIGN, ProgramOp.FOR)
    for key in ("name", "target", "vector_helper")
    if key in n.attrs
  }


def _canonical(proc: ProgramNode) -> ProgramNode:
  """``proc`` without its name and with its local names numbered in order of first use."""
  local = _declared(proc)
  numbered: dict[str, str] = {}

  def rename(n: ProgramNode) -> ProgramNode:
    keys = [key for key in _LOCAL_NAMES.get(n.op, ()) if n.attrs.get(key) in local]
    if not keys:
      return n
    return ProgramNode(n.op, n.args, {**n.attrs, **{key: numbered.setdefault(n.attrs[key], f"%{len(numbered)}") for key in keys}}, dtype=n.dtype)

  body = rewrite(proc, [Pattern(None, lambda _n: True, rename)], rebuild=rebuild_program, fixpoint=False)
  return ProgramNode(ProgramOp.PROC, body.args, {**body.attrs, "name": ""}, dtype=body.dtype)


def _shape(proc: ProgramNode) -> tuple[object, ...]:
  """What two equal procedures share whatever their names and callees: how many parameters and statements, and the parameter types."""
  return (len(proc.args), *((a.dtype, a.attrs["shape"]) for a in proc.args[: int(proc.attrs["param_count"])]))


def merge_procedures(prog: ProgramNode) -> ProgramNode:
  """Call one definition of each set of procedures whose bodies, parameters and attributes agree up to local names.

  The entry procedure and the procedures of named functions are kept. Any other procedure is dropped
  when it equals one of them or an earlier procedure, and its calls go there. Every procedure stays
  defined before its callers, as C requires.
  """
  procs = prog.args
  if len(procs) < 2:
    return prog
  table = {pr.attrs["name"]: pr for pr in procs}
  exported = {procs[-1].attrs["name"], *(symbol for _, symbol in prog.attrs.get("function_symbols", ()))}
  target: dict[str, str] = {}
  done: dict[str, ProgramNode] = {}
  first: dict[ProgramNode, str] = {}
  gave_way: list[str] = []
  shapes = Counter(map(_shape, procs))

  def redirect(n: ProgramNode) -> ProgramNode:
    if n.attrs["callee"] not in target:
      return n
    return ProgramNode(n.op, n.args, {**n.attrs, "callee": target[n.attrs["callee"]]}, dtype=n.dtype)

  calls = [Pattern(ProgramOp.CALL, lambda _n: True, redirect)]

  def visit(name: str) -> None:
    if name in done or name not in table:
      return
    done[name] = table[name]
    callees = {n.attrs["callee"] for n in walk_program(table[name]) if n.op == ProgramOp.CALL}
    for callee in sorted(callees):
      visit(callee)
    proc = rewrite(table[name], calls, rebuild=rebuild_program, fixpoint=False) if callees & target.keys() else table[name]
    done[name] = proc
    if shapes[_shape(proc)] < 2:
      return
    key = _canonical(proc)
    kept = first.setdefault(key, name)
    if kept == name or name in exported and kept in exported:
      return
    if name in exported:
      target.update({old: name for old, new in target.items() if new == kept} | {kept: name})
      first[key] = name
      gave_way.append(kept)
    else:
      target[name] = kept

  for pr in procs:
    visit(pr.attrs["name"])
  if not target:
    return prog
  # The kept procedure is defined where the first of its equals was, before all their callers. One visited before it
  # may still call the procedure it replaces.
  names = dict.fromkeys(target.get(pr.attrs["name"], pr.attrs["name"]) for pr in procs)
  kept = tuple(rewrite(done[name], calls, rebuild=rebuild_program, fixpoint=False) for name in names)
  merged = ProgramNode(ProgramOp.PROGRAM, kept, {**prog.attrs, "proc_count": len(kept)}, dtype=prog.dtype)
  # Its callers were compared while they called it, so they may only now equal others. Each round drops a procedure.
  return merge_procedures(merged) if gave_way else merged
