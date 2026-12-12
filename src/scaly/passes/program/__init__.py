"""The Program IR passes that prepare a bufferized program for C, in order, and their observer interface.

``passes.range.lower_function`` runs ``fold_reorders`` when enabled, before ``PASS_PIPELINE``.
"""

from __future__ import annotations

from collections.abc import Callable, Set

from ...ir.program import ProgramNode
from ...ir.program_spec import verify_program
from ._common import prune_procedures
from .coalesce_stores import coalesce_stores
from .hoist_reciprocals import hoist_reciprocals
from .pack_masks import pack_masks
from .pack_workspace import pack_workspace
from .prepare_scalar import prepare_scalar_expressions

PassFn = Callable[[ProgramNode], ProgramNode]
ProgramObserver = Callable[[str, ProgramNode], None]
PASS_PIPELINE: tuple[tuple[str, PassFn], ...] = (
  ("prune_procedures", prune_procedures),
  ("pack_masks", pack_masks),
  ("hoist_reciprocals", hoist_reciprocals),
  ("pack_workspace", pack_workspace),
  ("coalesce_stores", coalesce_stores),
  ("prepare_scalar", prepare_scalar_expressions),
)
SHIPPED_PIPELINE = PASS_PIPELINE
"""The pipeline as scaly ships it. The JIT index holds libraries built by this one only."""


def optimize_program(
  prog: ProgramNode,
  observe: ProgramObserver | None = None,
  *,
  reciprocal: bool = False,
  frame_budget: int = 65536,
  scheduled: Set[ProgramNode] = frozenset(),
) -> ProgramNode:
  """Run the C-preparation passes in their declared order; ``hoist_reciprocals`` only when ``reciprocal``."""
  verify_program(prog)
  for name, fn in PASS_PIPELINE:
    if name == "hoist_reciprocals" and not reciprocal:
      continue
    if name == "pack_workspace":
      prog = pack_workspace(prog, frame_budget=frame_budget)
    elif name == "prepare_scalar":
      prog = prepare_scalar_expressions(prog, scheduled=scheduled)
    else:
      prog = fn(prog)
    if observe is not None:
      observe(f"pass:{name}", prog)
  verify_program(prog)
  return prog


__all__ = ["PASS_PIPELINE", "ProgramObserver", "optimize_program"]
