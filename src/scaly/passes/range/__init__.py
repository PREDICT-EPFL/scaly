"""The Range IR loop compiler, built beside the default lowering, and its entry point ``lower_function_range``.

Internal: nothing public calls it, and tests reach it with ``pytest --range-ir``. A function's
normalized expressions become Range IR stores (``rangeify``), inexpensive private stores are
substituted at their reads (``inline_stores``), each range is vectorized, scalarized or looped
(``schedule``), scalarized ranges are written out (``expand_unroll``), the stores become one program
procedure (``bufferize``), and the program passes that prepare C finish it.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import replace
from typing import Literal

from ...function.concrete import ConcreteFunction
from ...function.extern import _Extern
from ...function.model import Function, as_concrete
from ...ir import program as p
from ...ir.program import ProgramNode, ProgramOp, walk_program
from ...ir.program_spec import verify_program
from ...ir.range import RangeGraph, RangeNode
from ...ir.support import Support
from ...utils.names import c_ident
from ...ir.range_spec import spec_expanded, verify_range
from ..lowering.ctx import ExprObserver, _function_names, _normalize_function, workspace_dtype
from ..program import ProgramObserver
from ..program._common import prune_procedures
from ..program.coalesce_stores import coalesce_stores
from ..program.hoist_reciprocals import hoist_reciprocals
from ..program.name_products import name_products
from ..program.pack_masks import pack_masks
from ..program.pack_workspace import pack_workspace
from ..program.vector import LaneBuilder
from ..program.prepare_scalar import prepare_scalar_expressions
from ..program.scalarize import _fold_reorders
from .bufferize import bufferize
from .expand import expand_unroll
from .rangeify import Graphs, Unsupported, rangeify
from .inline_stores import inline_stores
from .schedule import ScheduleTarget, schedule


def lower_function_range(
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
) -> ProgramNode:
  """Lower ``fun`` into a verified ``PROGRAM`` through Range IR, as ``lower_function`` does by default.

  ``observe_range`` sees the stores after each Range IR pass, under the pass's name.
  ``vector_width`` and ``frame_budget`` describe the target ``schedule`` chooses for. ``fold_reorders`` permits the renderer to fold callee boundary reorders.
  """
  target = ScheduleTarget(vector_width=vector_width, frame_budget=frame_budget)
  fun = as_concrete(fun)
  names, symbols, residuals, _ = _function_names(fun, reserved_names)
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
    normalized = _normalize_function(original, residuals=original in residuals)
    if observe_expr is not None:
      observe_expr("normalized", normalized)
    scope = names.child()
    inputs = [scope.allocate(name) for name in normalized.input_names]
    outputs = [scope.allocate(name) for name in normalized.output_names]
    params = [
      p.buffer(name, e.type.dtype, e.type.storage_shape or (1,))
      for name, e in zip((*inputs, *outputs), (*normalized.inputs, *normalized.outputs), strict=True)
    ]
    graph = rangeify(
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
    )
    graph = replace(graph, auto_scalarize=original is not fun)
    for name, run in (
      ("rangeify", lambda g: g),
      ("inline_stores", inline_stores),
      ("schedule", lambda g: schedule(g, target, names=scope, templates=template)),
      ("expand_unroll", lambda g: expand_unroll(g, templates=template)),
    ):
      graph = run(graph)
      if observe_range is not None and original is fun:
        observe_range(name, graph.stores)
      verify_range(graph, spec_expanded if name == "expand_unroll" else None, templates=template)
    templates[symbol] = graph
    contexts[symbol] = normalized, scope, params
    return graph

  def lower(original: ConcreteFunction, arguments: tuple[Support, ...] | None = None, symbol: str | None = None) -> None:
    symbol = symbols[original] if symbol is None else symbol
    if symbol in lowered:
      return
    lowered.add(symbol)
    graph = template(symbol)
    normalized, scope, params = contexts[symbol]
    body = bufferize(graph.stores, scope, {buf.attrs["name"]: buf for buf in params}, lanes=lanes)
    for stmt in walk_program(p.block(*body)):
      if stmt.op == ProgramOp.CALL and stmt.attrs["callee"] in functions:
        callee, arguments = functions[stmt.attrs["callee"]]
        lower(callee, arguments, stmt.attrs["callee"])
    proc = p.proc(symbol, params, body)
    procs.append(
      ProgramNode(
        ProgramOp.PROC,
        proc.args,
        {
          **proc.attrs,
          "input_count": len(graph.inputs),
          "lowering": normalized._effective_lowering,
          "scalarize_mode": "disabled",
          **(
            {"scalarized": True}
            if all(n.op in {ProgramOp.STORE, ProgramOp.ASSIGN} for n in body) and (normalized._effective_lowering == "scalar" or original is not fun)
            else {}
          ),
          **({"noinline": True} if original.role == "forward" else {}),
          **({"fold_reorders": True} if original is fun and fold_reorders else {}),
        },
        dtype=proc.dtype,
      )
    )

  lower(fun)
  prog = p.program(procs)
  if procs and procs[-1].attrs.get("fold_reorders"):
    # Move this helper when https://github.com/PREDICT-EPFL/scaly/issues/562 retires scalarize.py.
    root, specialized = _fold_reorders(
      procs[-1], {pr.attrs["name"]: pr for pr in procs}, {pr.attrs["name"] for pr in procs if pr.attrs.get("scalarized")}, names
    )
    prog = p.program([*procs[:-1], *specialized, root])
    cleaned = []
    for pr in prog.args:
      referenced = {n.attrs["buffer"] for n in walk_program(pr) if n.op == ProgramOp.VIEW}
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
  passes: list[tuple[str, Callable[[ProgramNode], ProgramNode]]] = [
    ("prune_procedures", prune_procedures),
    ("pack_masks", pack_masks),
    *([("hoist_reciprocals", hoist_reciprocals)] if reciprocal else []),
    ("pack_workspace", lambda prog: pack_workspace(prog, frame_budget=frame_budget)),
    ("name_products", name_products),
    ("coalesce_stores", coalesce_stores),
    ("prepare_scalar", prepare_scalar_expressions),
  ]
  if observe is not None:
    observe("lowered", prog)
  verify_program(prog)
  for name, run in passes:
    prog = run(prog)
    if observe is not None:
      observe(f"pass:{name}", prog)
  verify_program(prog)
  return prog


__all__ = ["ScheduleTarget", "Unsupported", "lower_function_range"]
