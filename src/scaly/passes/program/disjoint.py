"""Find the pointer parameters that no other pointer of their procedure can overlap, which C states with ``restrict``."""

from __future__ import annotations

from collections import Counter

from ...ir.program import ProgramNode, ProgramOp, walk_program
from ._common import _proc_parts, _rebuild_proc


def mark_disjoint(prog: ProgramNode) -> ProgramNode:
  """Record ``disjoint`` on every procedure: the numbers of such parameters.

  A caller passes the entry buffers that do not overlap. A procedure's parameter is disjoint when every
  call gives it a buffer that the call passes once, and that is itself disjoint in the caller.
  """
  names = {proc.attrs["name"]: [b.attrs["name"] for b in _proc_parts(proc)[0]] for proc in prog.args}
  disjoint = {name: set(range(len(params))) for name, params in names.items()}
  for proc in reversed(prog.args):
    params = {name: i for i, name in enumerate(names[proc.attrs["name"]])}
    for call in (n for n in walk_program(proc) if n.op == ProgramOp.CALL and n.attrs["callee"] in names):
      passed = [a.attrs["buffer"] if a.op == ProgramOp.VIEW else a.attrs["name"] for a in call.args]
      times = Counter(passed)
      disjoint[call.attrs["callee"]] -= {
        i for i, name in enumerate(passed) if times[name] > 1 or name in params and params[name] not in disjoint[proc.attrs["name"]]
      }
  procs = [_rebuild_proc(proc, *_proc_parts(proc), disjoint=tuple(sorted(disjoint[proc.attrs["name"]]))) for proc in prog.args]
  return ProgramNode(prog.op, tuple(procs), prog.attrs, dtype=prog.dtype)
