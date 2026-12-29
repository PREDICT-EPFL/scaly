"""The loop compiler: lower a function through Range IR into a verified, C-ready program with ``lower_function``.

A function's normalized expressions become Range IR stores (``rangeify``). Stores whose loops change their
work part way are cut (``split_stores``), inexpensive private stores are substituted at their reads
(``inline_stores``), maps are given the stages their readers want (``stages``), and stores with the same loops
share one (``fuse``). Small and sparse ranges are written
out (``scalarize``) and stores that nothing reads are dropped (``demand``). The remaining ranges are scheduled
(``schedule``), private work runs only when it is read (``demand``), and the stores become a program procedure
(``bufferize``).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import replace
from functools import cache, partial
from pathlib import Path
from typing import Literal
import warnings

from ...function.concrete import ConcreteFunction
from ...function.extern import _Extern
from ...function.model import Function, as_concrete
from ...ir import program as p
from ...ir.program import ProgramNode, ProgramOp, walk_program
from ...ir.range import RangeGraph, RangeNode
from ...ir.support import Support
from ...ir.range_spec import spec_expanded, verify_range
from ...utils.names import NameScope
from .functions import ExprObserver, LoweringError, _WorkObserver, _function_names, _normalize_function, main_proc
from ..program import PassTimer, ProgramObserver, optimize_program
from ..program.vector import lower_vectors
from .bufferize import bufferize
from .demand import InputDemand, run_when_needed, write_what_is_read
from .scalarize import scalarize
from .rangeify import Graphs, rangeify
from .fuse import drop_unread, fuse
from .stages import align_maps, order_by_stage
from .inline_stores import inline_stores
from .split_stores import split_stores
from .schedule import ScheduleTarget, schedule


def lower_function(
  fun: Function | ConcreteFunction | Sequence[Function | ConcreteFunction],
  observe: ProgramObserver | None = None,
  observe_expr: ExprObserver | None = None,
  *,
  observe_range: Callable[[str, Sequence[RangeNode]], None] | None = None,
  observe_work: _WorkObserver | None = None,
  reciprocal: bool = False,
  vector_width: Literal["auto", 1, 2, 4, 8] = 1,
  frame_budget: int = 65536,
  reserved_names: Iterable[str] = (),
  timer: PassTimer | None = None,
) -> ProgramNode:
  """Lower ``fun`` into a verified ``PROGRAM``: every lowered callee ``PROC``, then ``fun``'s main ``PROC`` last.

  Several functions share one program, whose ``entries`` attribute names their procedures in the order given.
  ``observe_range`` sees the stores after each Range IR pass, under the pass's name.
  ``vector_width`` guides scheduling and ``frame_budget`` caps stack storage.
  ``timer`` records the time of each pass and verification over every function lowered.
  """
  timer = timer or PassTimer()
  timed = timer.run
  target = ScheduleTarget(vector_width=vector_width)
  given = tuple(map(as_concrete, fun if isinstance(fun, Sequence) else (fun,)))
  entries, names, symbols, residuals = _function_names(given, reserved_names)
  work_names = None if observe_work is None else NameScope(symbols.values())
  procs = []
  lowered: set[str] = set()
  functions = {symbol: (fn, None) for fn, symbol in symbols.items() if not isinstance(fn, _Extern)}
  variants: dict[ConcreteFunction, dict[tuple[Support, ...], str]] = {}
  nested: Graphs = {}
  templates: dict[str, RangeGraph] = {}
  contexts = {}
  verified = {}
  scheduled: set[ProgramNode] = set()
  refused: dict[str, tuple[tuple[str, str], ...]] = {}  # by procedure, what the functions hinted ``scalar`` keep as loops

  @cache
  def normalize(fn: ConcreteFunction) -> ConcreteFunction:
    if work_names is not None:
      symbol = symbols.get(fn) or work_names.allocate(f"{fn.name}_merged")
      return timed("normalize", _normalize_function, fn, residuals=fn in residuals, observe_work=observe_work, symbol=symbol)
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
      argument_support=arguments,
      specialize=specialize,
      graphs=nested,
      normalize=normalize,
    )
    graph = replace(graph, auto_scalarize=original not in entries, outline=original.outline)
    local = partial(scope.allocate, "s")
    for name, run in (
      ("rangeify", lambda g: g),
      ("inline_stores", lambda g: inline_stores(split_stores(g))),
      ("stages", lambda g: align_maps(split_stores(inline_stores(order_by_stage(g, local)), inlined=True, mapped=True), local)),
      ("fuse", lambda g: drop_unread(split_stores(inline_stores(fuse(g, local)), inlined=True))),
      ("scalarize", lambda g: write_what_is_read(scalarize(g, target, templates=template), inputs_read)),
    ):
      graph = timed(name, run, graph)
      if observe_range is not None and original in entries:
        observe_range(name, graph.stores)
      timed("verify_range", verify_range, graph, spec_expanded if name == "scalarize" else None, _checked=verified)
    templates[symbol] = graph
    contexts[symbol] = normalized, scope, params
    return graph

  inputs_read = InputDemand(lambda symbol: template(symbol) if symbol in functions else None)

  def lower(symbol: str) -> None:
    original, _ = functions[symbol]
    if symbol in lowered:
      return
    lowered.add(symbol)
    graph = template(symbol)
    normalized, scope, params = contexts[symbol]
    graph = timed("schedule", schedule, graph, target, names=scope, templates=template)
    graph = timed("demand", run_when_needed, graph, lambda: scope.allocate("ok"))
    if observe_range is not None and original in entries:
      observe_range("schedule", graph.stores)
    timed("verify_range", verify_range, graph, spec_expanded, _checked=verified)
    body = timed(
      "bufferize",
      bufferize,
      graph.stores,
      scope,
      {buf.attrs["name"]: buf for buf in params},
      scheduled=scheduled,
      procedure=branch,
    )
    lower_callees(body)
    refused[symbol] = graph.refused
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
          **({"noinline": True} if original.role == "forward" or original.outline else {}),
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
    lower_callees(body)
    proc = p.proc(name, params, body)
    noinline = {"noinline": True} if functions[symbol][0].role == "forward" else {}
    procs.append(ProgramNode(ProgramOp.PROC, proc.args, {**proc.attrs, "input_count": input_count, **noinline}, dtype=proc.dtype))

  @cache
  def loops(name: str) -> bool:
    """Whether ``name`` runs a loop, itself or in a procedure it calls that no ``block`` hint keeps."""
    return any(
      n.op == ProgramOp.FOR or n.op == ProgramOp.CALL and (callee := n.attrs["callee"]) in finished and callee not in kept and loops(callee)
      for n in walk_program(finished[name])
    )

  for entry in entries:
    lower(symbols[entry])
  finished = {proc.attrs["name"]: proc for proc in procs}
  kept = {
    name for name, proc in finished.items() if proc.attrs.get("lowering") in {"block", "opaque"} or (name in functions and functions[name][0].outline)
  }
  left: dict[str, dict[str, None]] = {}
  for symbol, operations in refused.items():
    if operations and loops(symbol):  # a later pass can drop the loop of a refused operation
      for name, operation in operations:
        left.setdefault(name, {})[operation] = None
  for name, operations in left.items():
    message = f"the `.scalar()` hint of function {name!r} left loops in its code, for {', '.join(operations)}"
    warnings.warn(message, skip_file_prefixes=(str(Path(__file__).parents[2]),))
  prog = p.program(procs)
  prog = timed("lower_vectors", lower_vectors, prog, names.occupied)
  externs = tuple(fn for fn in symbols if isinstance(fn, _Extern))
  prog = ProgramNode(
    prog.op,
    prog.args,
    {
      **prog.attrs,
      # Not the called copy of an entry, which can then merge with it where the two are equal.
      "function_symbols": tuple((fn, symbol) for fn, symbol in symbols.items() if fn in entries or fn not in given),
      **({"externs": externs} if externs else {}),
      **({"entries": tuple(symbols[entry] for entry in entries)} if len(entries) > 1 else {}),
    },
    dtype=prog.dtype,
  )
  if observe is not None:
    observe("lowered", prog)
  return optimize_program(prog, observe, reciprocal=reciprocal, frame_budget=frame_budget, scheduled=scheduled, timer=timer)


__all__ = ["LoweringError", "ScheduleTarget", "lower_function", "main_proc"]
