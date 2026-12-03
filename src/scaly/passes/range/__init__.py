"""The Range IR loop compiler, built beside the default lowering, and its entry point ``lower_function_range``.

Internal: nothing public calls it, and tests reach it with ``pytest --range-ir``. A function's
normalized expressions become Range IR stages (``rangeify``), the stages become one program
procedure (``bufferize``), and the program passes that prepare C finish it.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence

from ...function.concrete import ConcreteFunction
from ...function.model import Function, as_concrete
from ...ir import program as p
from ...ir.program import ProgramNode, ProgramOp
from ...ir.program_spec import verify_program
from ...ir.range import RangeNode
from ...ir.range_spec import verify_range
from ..lowering.ctx import ExprObserver, _function_names, _normalize_function, workspace_dtype
from ..program import ProgramObserver
from ..program._common import prune_procedures
from ..program.coalesce_stores import coalesce_stores
from ..program.hoist_reciprocals import hoist_reciprocals
from ..program.name_products import name_products
from ..program.pack_masks import pack_masks
from ..program.pack_workspace import pack_workspace
from ..program.prepare_scalar import prepare_scalar_expressions
from .bufferize import bufferize
from .rangeify import Unsupported, rangeify


def lower_function_range(
  fun: Function | ConcreteFunction,
  observe: ProgramObserver | None = None,
  observe_expr: ExprObserver | None = None,
  *,
  observe_range: Callable[[str, Sequence[RangeNode]], None] | None = None,
  reciprocal: bool = False,
  vector_width: int | str = 1,
  frame_budget: int = 65536,
  reserved_names: Iterable[str] = (),
  fold_reorders: bool = True,
) -> ProgramNode:
  """Lower ``fun`` into a verified ``PROGRAM`` through Range IR, as ``lower_function`` does by default.

  ``observe_range`` sees the stages after each Range IR pass, under the pass's name.
  ``vector_width`` is the target's SIMD width. No stage is vectorized yet, so every width emits
  scalar loops. ``fold_reorders`` concerns callees, which Range IR does not lower yet.
  """
  del vector_width, fold_reorders
  fun = as_concrete(fun)
  names, symbols, _, _ = _function_names(fun, reserved_names)
  if len(symbols) > 1:
    raise Unsupported("calls to other functions land in #559")
  symbol = symbols[fun]
  fun = _normalize_function(fun)
  if observe_expr is not None:
    observe_expr("normalized", fun)
  scope = names.child()
  inputs = [scope.allocate(name) for name in fun.input_names]
  outputs = [scope.allocate(name) for name in fun.output_names]
  params = [
    p.buffer(name, e.type.dtype, e.type.storage_shape or (1,)) for name, e in zip((*inputs, *outputs), (*fun.inputs, *fun.outputs), strict=True)
  ]
  stages = rangeify(fun, inputs, outputs, lambda: scope.allocate("t"))
  if observe_range is not None:
    observe_range("rangeify", stages)
  verify_range(stages)
  body = bufferize(stages, scope, {buf.attrs["name"]: buf for buf in params})
  proc = p.proc(symbol, params, body)
  proc = ProgramNode(
    ProgramOp.PROC,
    proc.args,
    {**proc.attrs, "input_count": len(inputs), "lowering": fun._effective_lowering, "scalarize_mode": "disabled"},
    dtype=proc.dtype,
  )
  prog = p.program([proc])
  prog = ProgramNode(
    prog.op, prog.args, {**prog.attrs, "function_symbols": tuple(symbols.items()), "workspace_dtype": workspace_dtype(fun)}, dtype=prog.dtype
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


__all__ = ["Unsupported", "lower_function_range"]
