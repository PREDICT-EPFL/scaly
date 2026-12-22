"""The loop compiler: lower a function through Range IR into a verified, C-ready program with ``lower_function``.

A function's normalized expressions become Range IR stores (``rangeify``), inexpensive private stores are
substituted at their reads (``inline_stores``), small and sparse ranges are written out (``scalarize``),
remaining ranges are scheduled (``schedule``), and the stores become a program procedure (``bufferize``).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import replace
from functools import cache, partial
from typing import Literal

from ...function.concrete import ConcreteFunction
from ...function.extern import _Extern
from ...function.model import Function, as_concrete
from ...ir import program as p
from ...ir.program import ProgramNode, ProgramOp, walk_program
from ...ir.range import RangeGraph, RangeNode
from ...ir.support import Support
from ...utils.env import _assume_disjoint_arguments_enabled, _fuse_clip_dual_enabled, _fuse_into_scans_enabled
from ...utils.names import c_ident
from ...ir.range_spec import spec_expanded, verify_range
from .functions import ExprObserver, LoweringError, _function_names, _normalize_function, main_proc, workspace_dtype
from ..program import PassTimer, ProgramObserver, optimize_program
from ..program.fold_reorders import fold_reorders as fold_program_reorders
from ..program.scheduling import remove_empty_loops
from ..program.vector import LaneBuilder
from .bufferize import _Fusion, bufferize
from .scalarize import scalarize
from .rangeify import Graphs, rangeify
from .inline_stores import inline_stores
from .schedule import ScheduleTarget, schedule


def lower_function(
  fun: Function | ConcreteFunction,
  observe: ProgramObserver | None = None,
  observe_expr: ExprObserver | None = None,
  *,
  observe_range: Callable[[str, Sequence[RangeNode]], None] | None = None,
  reciprocal: bool = False,
  vector_width: Literal["auto", 1, 2, 4, 8] = 1,
  frame_budget: int = 65536,
  reserved_names: Iterable[str] = (),
  fold_reorders: bool = True,
  timer: PassTimer | None = None,
) -> ProgramNode:
  """Lower ``fun`` into a verified ``PROGRAM``: every lowered callee ``PROC``, then ``fun``'s main ``PROC`` last.

  ``observe_range`` sees the stores after each Range IR pass, under the pass's name.
  ``vector_width`` guides scheduling and ``frame_budget`` caps stack storage.
  ``fold_reorders`` folds callee boundary reorders into scalar accesses.
  ``timer`` records the time of each pass and verification over every function lowered.
  """
  lower = partial(
    _lower_function,
    fun,
    reciprocal=reciprocal,
    vector_width=vector_width,
    frame_budget=frame_budget,
    reserved_names=tuple(reserved_names),
    fold_reorders=fold_reorders,
    timer=timer or PassTimer(),
  )
  if not (_fuse_clip_dual_enabled() or _fuse_into_scans_enabled()):
    return lower(observe, observe_expr, observe_range, None)
  fusion = _Fusion(_assume_disjoint_arguments_enabled())
  if fusion.assume_disjoint:
    return lower(observe, observe_expr, observe_range, fusion)

  events: list[Callable[[], None]] = []

  def defer[T](observer: Callable[[str, T], None] | None) -> Callable[[str, T], None] | None:
    if observer is None:
      return None

    def record(name: str, item: T) -> None:
      events.append(partial(observer, name, item))

    return record

  observers = defer(observe), defer(observe_expr), defer(observe_range)
  candidate = lower(*observers, fusion)
  if fusion.changed:
    # Private allocations may spill into caller memory. Both schedules must keep them off it.
    if main_proc(candidate).attrs.get("workspace_layout"):
      return lower(observe, observe_expr, observe_range, None)
    candidate_events = events[:]
    events.clear()
    baseline = lower(*observers, None)
    if main_proc(baseline).attrs.get("workspace_layout"):
      candidate = baseline
    else:
      events = candidate_events
  for event in events:
    event()
  return candidate


def _lower_function(
  fun: Function | ConcreteFunction,
  observe: ProgramObserver | None,
  observe_expr: ExprObserver | None,
  observe_range: Callable[[str, Sequence[RangeNode]], None] | None,
  fusion: _Fusion | None,
  *,
  reciprocal: bool,
  vector_width: Literal["auto", 1, 2, 4, 8],
  frame_budget: int,
  reserved_names: Iterable[str],
  fold_reorders: bool,
  timer: PassTimer,
) -> ProgramNode:
  timed = timer.run
  target = ScheduleTarget(vector_width=vector_width)
  fun = as_concrete(fun)
  names, symbols, residuals = _function_names(fun, reserved_names)
  procs = []
  lanes = LaneBuilder(
    names.child(c_ident(name) for fn in symbols if isinstance(fn, ConcreteFunction) for name in (*fn.input_names, *fn.output_names))
  )
  lowered: set[str] = set()
  functions = {symbol: (fn, None) for fn, symbol in symbols.items() if not isinstance(fn, _Extern)}
  variants: dict[ConcreteFunction, dict[tuple[Support, ...], str]] = {}
  nested: Graphs = {}
  templates: dict[str, RangeGraph] = {}
  contexts = {}
  verified = {}
  scheduled: set[ProgramNode] = set()

  @cache
  def normalize(fn: ConcreteFunction) -> ConcreteFunction:
    return timed("normalize", _normalize_function, fn, residuals=fn in residuals)

  def specialize(callee: ConcreteFunction, arguments: tuple[Support, ...]) -> str:
    arguments = tuple(
      arg.support if support is not None and len(support) == arg.size else support for arg, support in zip(callee.inputs, arguments, strict=True)
    )
    if arguments == tuple(arg.support for arg in callee.inputs):
      return symbols[callee]
    cache = variants.setdefault(callee, {})
    if arguments not in cache:
      if len(cache) >= 32:
        return symbols[callee]
      cache[arguments] = names.procedure(f"{symbols[callee]}_support")
      functions[cache[arguments]] = callee, arguments
    return cache[arguments]

  def template(symbol: str) -> RangeGraph:
    if symbol in templates:
      return templates[symbol]
    original, arguments = functions[symbol]
    normalized = normalize(original)
    if observe_expr is not None:
      observe_expr("normalized", normalized)
    scope = names.child()
    inputs = [scope.allocate(name) for name in normalized.input_names]
    outputs = [scope.allocate(name) for name in normalized.output_names]
    params = [
      p.buffer(name, e.type.dtype, e.type.storage_shape or (1,))
      for name, e in zip((*inputs, *outputs), (*normalized.inputs, *normalized.outputs), strict=True)
    ]
    graph = timed(
      "rangeify",
      rangeify,
      normalized,
      inputs,
      outputs,
      lambda: scope.allocate("t"),
      symbols=symbols,
      residuals=residuals,
      scalarize=original is not fun or normalized._effective_lowering == "scalar",
      argument_support=arguments,
      specialize=specialize,
      graphs=nested,
      normalize=normalize,
    )
    graph = replace(graph, auto_scalarize=original is not fun)
    for name, run in (
      ("rangeify", lambda g: g),
      ("inline_stores", inline_stores),
      ("scalarize", lambda g: scalarize(g, target, templates=template)),
    ):
      graph = timed(name, run, graph)
      if observe_range is not None and original is fun:
        observe_range(name, graph.stores)
      timed("verify_range", verify_range, graph, spec_expanded if name == "scalarize" else None, _checked=verified)
    templates[symbol] = graph
    contexts[symbol] = normalized, scope, params
    return graph

  def lower(symbol: str) -> None:
    original, _ = functions[symbol]
    if symbol in lowered:
      return
    lowered.add(symbol)
    graph = template(symbol)
    normalized, scope, params = contexts[symbol]
    graph = timed("schedule", schedule, graph, target, names=scope, templates=template)
    if observe_range is not None and original is fun:
      observe_range("schedule", graph.stores)
    timed("verify_range", verify_range, graph, spec_expanded, _checked=verified)
    body = remove_empty_loops(
      timed(
        "bufferize",
        bufferize,
        graph.stores,
        scope,
        {buf.attrs["name"]: buf for buf in params},
        lanes=lanes,
        fold_reorders=folds_into_callee if original is fun and fold_reorders else None,
        scheduled=scheduled,
        procedure=branch,
        fusion=fusion,
      )
    )
    lower_callees(body)
    proc = p.proc(symbol, params, body)
    procs.append(
      ProgramNode(
        ProgramOp.PROC,
        proc.args,
        {
          **proc.attrs,
          "input_count": len(graph.inputs),
          "lowering": normalized._effective_lowering,
          **({"scalarized": True} if graph.scalar_kernel and all(n.op in {ProgramOp.STORE, ProgramOp.ASSIGN} for n in body) else {}),
          **({"noinline": True} if original.role == "forward" else {}),
          **({"fold_reorders": True} if original is fun and fold_reorders else {}),
        },
        dtype=proc.dtype,
      )
    )

  def lower_callees(body: list[ProgramNode]) -> None:
    for stmt in walk_program(p.block(*body)):
      if stmt.op == ProgramOp.CALL and stmt.attrs["callee"] in functions:
        lower(stmt.attrs["callee"])

  def branch(symbol: str, name: str, params: list[ProgramNode], body: list[ProgramNode], input_count: int) -> None:
    names.occupied.update((name, f"{name}_raw"))
    body = remove_empty_loops(body)
    lower_callees(body)
    proc = p.proc(name, params, body)
    noinline = {"noinline": True} if functions[symbol][0].role == "forward" else {}
    procs.append(ProgramNode(ProgramOp.PROC, proc.args, {**proc.attrs, "input_count": input_count, **noinline}, dtype=proc.dtype))

  def folds_into_callee(symbol: str) -> bool:
    return functions[symbol][0].role != "forward" and template(symbol).scalar_kernel

  lower(symbols[fun])
  prog = p.program(procs)
  if procs and procs[-1].attrs.get("fold_reorders"):
    root, specialized = timed("fold_reorders", fold_program_reorders, procs, {pr.attrs["name"] for pr in procs if pr.attrs.get("scalarized")}, names)
    prog = p.program([*procs[:-1], *specialized, root])
    cleaned = []
    for pr in prog.args:
      referenced = set()
      for node in walk_program(pr):
        if node.op == ProgramOp.VIEW:
          referenced.add(node.attrs["buffer"])
        elif node.op == ProgramOp.CALL:
          referenced.update(a.attrs["name"] for a in node.args if a.op == ProgramOp.BUFFER)
      args = tuple(n for n in pr.args if n.op != ProgramOp.BUFFER or "values" not in n.attrs or n.attrs["name"] in referenced)
      cleaned.append(ProgramNode(pr.op, args, pr.attrs, dtype=pr.dtype))
    prog = p.program(cleaned)
  externs = tuple(fn for fn in symbols if isinstance(fn, _Extern))
  prog = ProgramNode(
    prog.op,
    prog.args,
    {**prog.attrs, "function_symbols": tuple(symbols.items()), "workspace_dtype": workspace_dtype(fun), **({"externs": externs} if externs else {})},
    dtype=prog.dtype,
  )
  if lanes.unswitch_counts:
    prog = ProgramNode(prog.op, prog.args, {**prog.attrs, "unswitch_counts": tuple(sorted(lanes.unswitch_counts.items()))}, dtype=prog.dtype)
  if observe is not None:
    observe("lowered", prog)
  return optimize_program(prog, observe, reciprocal=reciprocal, frame_budget=frame_budget, scheduled=scheduled, timer=timer)


__all__ = ["LoweringError", "ScheduleTarget", "lower_function", "main_proc", "workspace_dtype"]
