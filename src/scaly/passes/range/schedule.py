"""Pre-bufferization scheduling: each range becomes a vector, scalarized or looped axis for one target.

``schedule`` sees every stage's whole nest before bufferization and gives each range its
``AxisType``: ``VECTOR`` to run it in SIMD lanes, ``UNROLL`` to have ``expand_unroll`` write out its
points, or a scalar ``LOOP``, ``REDUCE`` or ``CARRIED`` loop. ``ScheduleTarget`` holds every width,
budget and cost knob these choices read.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
import math
from typing import Literal

from ...ir.range import AxisType, Carried, Compressed, Dense, Mapped, RangeGraph, RangeNode, RangeOp, SparseSlot, domain_of, length, toposort
from ...ir.program import ProgramOp
from ..lowering import calls
from .expand import _Budget, _Dynamic, _Evaluator, _static_loop
from .symbolic import is_const, is_table, ranges, static, values


@dataclass(frozen=True, slots=True)
class ScheduleTarget:
  """What the scheduler targets.

  ``vector_width`` is the SIMD width in lanes, ``"auto"`` to let the C compiler's target choose it.
  ``vector_libm`` names the vector math library C may call. ``frame_budget`` is the stack, in bytes,
  that private buffers may take. ``scalarize_budget`` caps the scalar operations a scalarized nest
  may write out, and ``unroll_budget`` the scalar operations and result stores of a static carried loop.
  """

  vector_width: Literal["auto", 1, 2, 4, 8] = 1
  vector_libm: str = "none"
  frame_budget: int = 65536
  scalarize_budget: int = 4096
  unroll_budget: int = 256


def schedule(stages: Sequence[RangeNode], target: ScheduleTarget) -> list[RangeNode]:
  """``stages`` with each range given the axis type ``target`` favours."""
  return _unroll(stages, target)


def _unroll(stages: Sequence[RangeNode], target: ScheduleTarget) -> list[RangeNode]:
  """Select bounded scalar expansion, leaving dense uniform axes for vector scheduling."""
  graphs: dict[RangeGraph, RangeGraph] = {}

  def graph(g: RangeGraph) -> RangeGraph:
    if g not in graphs:
      roots = run((*g.hoisted, *g.stages))
      graphs[g] = replace(g, hoisted=tuple(roots[: len(g.hoisted)]), stages=tuple(roots[len(g.hoisted) :]))
    return graphs[g]

  def run(roots: Sequence[RangeNode]) -> list[RangeNode]:
    order = toposort(roots)
    root_set = set(roots)
    hint = roots[0].attrs.get("lowering", "auto") if roots else "auto"
    allowed = hint not in {"block", "opaque"}
    enabled = allowed and (hint == "scalar" or all(r.attrs.get("auto_scalarize", True) for r in roots))
    width = 4 if target.vector_width == "auto" else target.vector_width
    sparse = any(s.attrs.get("sparse") for s in roots)
    templates = {n: graph(n.attrs["scalar_body"]) for n in order if "scalar_body" in n.attrs}
    bounded = {}
    for n in order:
      if n.op == RangeOp.CARRIED_LOOP and allowed and n.attrs.get("lowering") not in {"block", "opaque"}:
        budget = None if n.attrs.get("lowering") == "scalar" else min(target.unroll_budget, calls.STATIC_LOOP_BUDGET)
        bounded[n] = _static_loop(n, budget) is not None
    scalar_kernel = sparse or any(bounded.values()) or any(s.attrs.get("scalar_kernel") for g in templates.values() for s in g.stages)
    selected: set[RangeNode] = set()
    frozen = set()
    for n in order:
      if n.op == RangeOp.SPARSE_CONTRACT and len(n.args) > 1:
        frozen.update(r for r in toposort(n.args) if r.op == RangeOp.RANGE)
      elif n.op == RangeOp.SCATTER_ADD and not static(n.args[1].args[1]):
        frozen.update(n.args[1].args[3:])
    work = 0
    for node in order:
      if node.op not in (RangeOp.STAGE, RangeOp.REDUCE):
        continue
      loops = node.args[3 if node.op == RangeOp.STAGE else 2 :]
      sizes = []
      for r in loops:
        domain = domain_of(r)
        sizes.append(max((b - a for a, b in zip(domain.ptr, domain.ptr[1:])), default=0) if isinstance(domain, Compressed) else length(domain))
      count = math.prod(n for n in sizes if n is not None)
      if not count:
        continue
      scalar = toposort(
        node.args[1:3] if node.op == RangeOp.STAGE else node.args[:2],
        lambda n: () if n.op in (RangeOp.STAGE, RangeOp.INDEX, RangeOp.CALL, RangeOp.CARRIED_LOOP) else n.args,
      )
      cost = count * (1 + sum(not isinstance(n.op, RangeOp) for n in scalar))
      work += cost
      loop_result = any(bounded.values()) and node.op == RangeOp.STAGE and any(bounded.get(n) for n in toposort((node.args[2],)))
      if not (enabled or allowed and loop_result) or hint != "scalar" and work > target.scalarize_budget:
        continue
      candidates = []
      for rng in loops:
        if rng in frozen:
          continue
        domain = domain_of(rng)
        if isinstance(domain, Carried) and (domain.trip or domain.cond):
          continue
        if isinstance(domain, Compressed) and not static(rng.args[0]):
          continue
        n = length(domain)
        constant_heavy = any(
          value.op == ProgramOp.SELECT
          and static(value.args[0])
          and rng in ranges(value.args[0])
          and any(is_const(a) and a.attrs["value"] == 0 for a in value.args[1:])
          or value.op == RangeOp.INDEX
          and is_table(value.args[0])
          and rng in ranges(value.args[1])
          and (value.args[0].dtype.is_integer or (values(value.args[0]) == 0).any())
          for value in scalar
        )
        if (
          hint == "scalar"
          or scalar_kernel
          or constant_heavy
          or width == 1
          or isinstance(domain, (SparseSlot, Compressed))
          or isinstance(domain, Dense)
          and n is not None
          and n < width
        ):
          candidates.append(rng)
      if node.op != RangeOp.REDUCE or len(candidates) == len(loops):
        selected.update(candidates)
    for r in order:
      if r in selected and isinstance(domain_of(r), Compressed) and not ranges(r.args[0]) <= selected:
        selected.remove(r)
    rewritten: dict[RangeNode, RangeNode] = {}
    for node in order:
      attrs = dict(node.attrs)
      if node in root_set:
        attrs["scalar_kernel"] = scalar_kernel
      args = tuple(rewritten[a] for a in node.args)
      if node.op in (RangeOp.CALL, RangeOp.CARRIED_LOOP):
        if node in templates:
          attrs["scalar_body"] = templates[node]
        if node.op == RangeOp.CARRIED_LOOP:
          rng = attrs["range"]
          if bounded.get(node):
            rng = RangeNode(rng.op, rng.args, {**rng.attrs, "axis_type": AxisType.UNROLL}, dtype=rng.dtype)
          attrs["range"] = rng
        for key in ("body", "cond"):
          if attrs.get(key) is not None:
            attrs[key] = graph(attrs[key])
        if "branches" in attrs:
          attrs["branches"] = tuple(graph(g) for g in attrs["branches"])
        if node.op == RangeOp.CALL and attrs["kind"] == "loop" and isinstance(domain_of(attrs["range"]), Mapped) and enabled:
          rng = attrs["range"]
          if attrs.get("lowering") not in {"block", "opaque"} and (
            hint == "scalar" or attrs["length"] * (1 + sum(attrs["sizes"])) <= target.scalarize_budget and (width == 1 or attrs["length"] < width)
          ):
            attrs["range"] = RangeNode(rng.op, rng.args, {**rng.attrs, "axis_type": AxisType.UNROLL}, dtype=rng.dtype)
            try:
              _Evaluator(_Budget(None if hint == "scalar" else target.scalarize_budget), inline=True).loop(
                RangeNode(node.op, args, attrs, dtype=node.dtype)
              )
            except _Dynamic:
              attrs["range"] = rng
      elif node.op == RangeOp.RANGE and node in selected:
        attrs["axis_type"] = AxisType.UNROLL
      rewritten[node] = RangeNode(node.op, args, attrs, dtype=node.dtype)
    result = [rewritten[root] for root in roots]
    if enabled and hint != "scalar":
      budget = _Budget(target.scalarize_budget)
      evaluator = _Evaluator(budget, inline=True)
      try:
        for root in result:
          evaluator.array(root)
      except _Dynamic:
        pass
      if budget.remaining is not None and budget.remaining < 0 or budget.work < 0:
        axes = {rewritten[r]: r.attrs["axis_type"] for r in selected}
        restored: dict[RangeNode, RangeNode] = {}
        for node in toposort(result):
          attrs = {**node.attrs, "axis_type": axes[node]} if node in axes else node.attrs
          if node.op == RangeOp.CALL and attrs["kind"] == "loop" and isinstance(domain_of(attrs["range"]), Mapped):
            rng = attrs["range"]
            attrs = {**attrs, "range": RangeNode(rng.op, rng.args, {**rng.attrs, "axis_type": AxisType.LOOP}, dtype=rng.dtype)}
          restored[node] = RangeNode(node.op, tuple(restored[a] for a in node.args), attrs, dtype=node.dtype)
        result = [restored[root] for root in result]
    return result

  return run(stages)
