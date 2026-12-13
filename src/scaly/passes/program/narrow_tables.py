"""Store constant index tables at the narrowest width that holds their entries.

Runs after ``pack_masks``, which recognises the index tables it packs by their ``int64`` loads.
"""

from __future__ import annotations

from collections.abc import Sequence

from ...ir.match import Pattern, rewrite
from ...ir.program import ProgramNode, ProgramOp, walk_program
from ...ir.types import DType, dtypes
from ._common import _map_procs, buffer_refs, rebuild_program


def narrow_tables(prog: ProgramNode) -> ProgramNode:
  """Narrow each proc's index tables, widening every load back to the table's dtype before it is used."""
  return _map_procs(prog, _narrow)


def _storage(values: Sequence[int]) -> DType:
  low, high = min(values), max(values)
  if 0 <= low and high <= 0xFF:
    return dtypes.uint8
  if -(1 << 31) <= low and high < 1 << 31:
    return dtypes.int32
  return dtypes.int64


def _narrow(proc: ProgramNode) -> ProgramNode:
  # A callee reads its parameters at their declared dtype, so a table passed to a call keeps its own.
  called = buffer_refs(proc).call_args
  storage = {
    n.attrs["name"]: dtype
    for n in walk_program(proc)
    if n.op == ProgramOp.BUFFER and n.attrs.get("index_table") and n.attrs["name"] not in called and (dtype := _storage(n.attrs["values"])) != n.dtype
  }
  if not storage:
    return proc
  patterns = [
    Pattern(ProgramOp.BUFFER, lambda n: n.attrs["name"] in storage, lambda n: ProgramNode(n.op, n.args, n.attrs, dtype=storage[n.attrs["name"]])),
    Pattern(ProgramOp.VIEW, lambda n: n.attrs["buffer"] in storage, lambda n: ProgramNode(n.op, n.args, n.attrs, dtype=storage[n.attrs["buffer"]])),
    Pattern(
      ProgramOp.LOAD,
      lambda n: n.args[0].attrs["buffer"] in storage,
      lambda n: ProgramNode(ProgramOp.CAST, (ProgramNode(n.op, n.args, n.attrs, dtype=n.args[0].dtype),), {"index_table": True}, dtype=n.dtype),
    ),
  ]
  return rewrite(proc, patterns, rebuild=rebuild_program, fixpoint=False)
