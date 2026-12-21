"""The Program IR passes that prepare a bufferized program for C, in order, their observer interface and the pass timer.

``passes.range.lower_function`` runs ``fold_reorders`` when enabled, before ``PASS_PIPELINE``.
"""

from __future__ import annotations

from collections.abc import Callable, Set
from time import perf_counter
from typing import Any

from ...ir.program import ProgramNode
from ...ir.program_spec import verify_program
from ...utils.env import (
  _demanded_coords_enabled,
  _demanded_coords_vector_enabled,
  _drop_dead_fills_enabled,
  _restrict_internal_level,
  _sink_partial_stores_enabled,
  _split_static_pieces_enabled,
)
from ._common import prune_procedures
from .coalesce_stores import coalesce_stores
from .demanded_coords import drop_dead_fills, restrict_demanded_coords
from .hoist_reciprocals import hoist_reciprocals
from .merge_procedures import merge_procedures
from .narrow_tables import narrow_tables
from .pack_masks import pack_masks
from .pack_workspace import pack_workspace
from .prepare_scalar import prepare_scalar_expressions
from .restrict_internal import private_parameters, restrict_internal
from .static_pieces import split_static_pieces

PassFn = Callable[[ProgramNode], ProgramNode]
ProgramObserver = Callable[[str, ProgramNode], None]
PASS_PIPELINE: tuple[tuple[str, PassFn], ...] = (
  ("prune_procedures", prune_procedures),
  ("merge_procedures", merge_procedures),
  ("pack_masks", pack_masks),
  ("hoist_reciprocals", hoist_reciprocals),
  ("pack_workspace", pack_workspace),
  ("coalesce_stores", coalesce_stores),
  ("prepare_scalar", prepare_scalar_expressions),
  ("narrow_tables", narrow_tables),
)
SHIPPED_PIPELINE = PASS_PIPELINE
"""The pipeline as scaly ships it. The JIT index holds libraries built by this one only."""


class PassTimer:
  """Seconds spent in each pass, summed by name over every run and excluding the passes run inside it."""

  def __init__(self) -> None:
    self.seconds: dict[str, float] = {}
    self._nested: list[float] = []

  def run[T](self, name: str, fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
    self._nested.append(0.0)
    start = perf_counter()
    try:
      return fn(*args, **kwargs)
    finally:
      elapsed = perf_counter() - start
      self.seconds[name] = self.seconds.get(name, 0.0) + elapsed - self._nested.pop()
      if self._nested:
        self._nested[-1] += elapsed


def optimize_program(
  prog: ProgramNode,
  observe: ProgramObserver | None = None,
  *,
  reciprocal: bool = False,
  frame_budget: int = 65536,
  scheduled: Set[ProgramNode] = frozenset(),
  timer: PassTimer | None = None,
) -> ProgramNode:
  """Run the C-preparation passes in their declared order; ``hoist_reciprocals`` only when ``reciprocal``.

  ``timer`` records the time of each pass and of the verification around them.
  """
  timed = (timer or PassTimer()).run
  scalar_demand, vector_demand = _demanded_coords_enabled(), _demanded_coords_vector_enabled()
  timed("verify_program", verify_program, prog)
  for name, fn in PASS_PIPELINE:
    if name == "hoist_reciprocals" and not reciprocal:
      continue
    if name == "pack_masks" and _split_static_pieces_enabled():
      prog = timed("static_pieces", split_static_pieces, prog)
      if observe is not None:
        observe("pass:static_pieces", prog)
    if name == "pack_workspace" and (scalar_demand or vector_demand):
      prog = timed("demanded_coords", lambda pr: restrict_demanded_coords(pr, scalar=scalar_demand, vector=vector_demand), prog)
      if observe is not None:
        observe("pass:demanded_coords", prog)
    if name == "pack_workspace" and _drop_dead_fills_enabled():
      prog = timed("drop_dead_fills", lambda pr: drop_dead_fills(pr, private_parameters(pr)), prog)
      if observe is not None:
        observe("pass:drop_dead_fills", prog)
    if name == "pack_workspace":
      prog = timed(name, pack_workspace, prog, frame_budget=frame_budget)
    elif name == "prepare_scalar":
      prog = timed(name, prepare_scalar_expressions, prog, scheduled=scheduled)
    else:
      prog = timed(name, fn, prog)
    if observe is not None:
      observe(f"pass:{name}", prog)
  restrict_level, sink = _restrict_internal_level(), _sink_partial_stores_enabled()
  if restrict_level or sink:
    prog = timed("restrict_internal", restrict_internal, prog, public=restrict_level == "public", qualify=bool(restrict_level), sink=sink)
    if observe is not None:
      observe("pass:restrict_internal", prog)
  timed("verify_program", verify_program, prog)
  return prog


__all__ = ["PASS_PIPELINE", "PassTimer", "ProgramObserver", "optimize_program"]
