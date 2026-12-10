"""Name, normalize and type the functions one lowering reaches, and the errors lowering raises."""

from __future__ import annotations

from collections.abc import Callable, Iterable

from ...function.concrete import ConcreteFunction
from ...function.extern import _Extern
from ...function.tree import flat_tree
from ...ir.expr import ExprOp, callees_of
from ...ir.layout import sparse_layout
from ...ir.match import Pattern, rewrite
from ...ir.program import ProgramNode, ProgramOp
from ...ir.types import DType, dtypes
from ...utils.names import NameScope
from ..expr import cse_many, simplify


ExprObserver = Callable[[str, ConcreteFunction], None]


class LoweringError(NotImplementedError):
  """The lowerer (or Program-IR renderer) does not yet cover this op / case."""


def main_proc(program_node: ProgramNode) -> ProgramNode:
  """Return the main (last) PROC inside a lowered PROGRAM."""
  if program_node.op != ProgramOp.PROGRAM:
    raise TypeError(f"main_proc expects a PROGRAM, got {program_node.op}")
  pc = int(program_node.attrs.get("proc_count", 0))
  if pc <= 0:
    raise ValueError("lowered program contains no procs")
  return program_node.args[pc - 1]


def _normalize_function(fun: ConcreteFunction, *, residuals: bool = False) -> ConcreteFunction:
  """Simplify the body and drop its derivative rules; a called procedure also writes its residuals."""
  results = fun.results if residuals else fun.outputs
  outputs = tuple(rewrite(out, (Pattern(ExprOp.STOP_GRADIENT, lambda e: True, lambda e: e.args[0]),), revisit=True) for out in results)
  for _ in range(4):
    normalized = cse_many(simplify(output) for output in outputs)
    if all(new is old for new, old in zip(normalized, outputs, strict=True)):
      break
    outputs = normalized
  if len(outputs) == len(fun.outputs):
    return fun._replace(outputs=outputs, rules=None)
  extra = len(outputs) - len(fun.outputs)
  layouts = (
    *fun.output_tree.layouts,
    *(sparse_layout(out.type.pattern, "csr") if out.type.pattern is not None else None for out in outputs[len(fun.outputs) :]),
  )
  return fun._replace(
    outputs=outputs,
    output_tree=flat_tree(fun.result_names, tuple(out.type for out in outputs), layouts=layouts),
    output_coloring_widths=(*fun.output_coloring_widths, *(None,) * extra),
    rules=None,
  )


def _function_names(
  root: ConcreteFunction, reserved_names: Iterable[str] = ()
) -> tuple[NameScope, dict[ConcreteFunction, str], frozenset[ConcreteFunction], dict[ConcreteFunction, frozenset[frozenset[int]]]]:
  """Name every reachable function, find those whose residuals some call reads, and the argument
  positions each map or loop of a function holds the same at every trip."""

  names = NameScope(reserved_names)
  symbols: dict[ConcreteFunction, str] = {}
  functions: list[ConcreteFunction] = []
  seen: set[ConcreteFunction] = set()
  residuals: set[ConcreteFunction] = set()
  broadcasts: dict[ConcreteFunction, frozenset[frozenset[int]]] = {}

  external_symbols: dict[str, _Extern] = {}

  def visit(function: ConcreteFunction) -> None:
    if isinstance(function, _Extern):
      previous = external_symbols.setdefault(function.name, function)
      if (previous.library, previous.signature) != (function.library, function.signature):
        raise ValueError(f"conflicting external declarations for C symbol {function.name!r}")
      symbols[function] = function.name
      names.occupied.add(function.name)
      _check_float64_leaves(function, "an external C function")
      return
    if function in seen:
      return
    seen.add(function)
    functions.append(function)
    for node in function.nodes:
      for callee in callees_of(node):
        if callee is node.attrs.get("callee") and len(callee.outputs) <= node.attrs["output"] < len(callee.results):
          residuals.add(callee)
        if node.op == ExprOp.LOOP and 0 in node.attrs["strides"]:
          # A loop's body takes its carries and its step number before the sliced arguments.
          first = node.attrs["n_carry"] + node.attrs["index"]
          fixed = frozenset(first + k for k, stride in enumerate(node.attrs["strides"]) if stride == 0)
          broadcasts[callee] = broadcasts.get(callee, frozenset()) | {fixed}
        visit(callee)

  visit(root)
  if workspace_dtype(root) == dtypes.float32 and (needs := next((fn for fn in external_symbols.values() if fn.workspace), None)):
    raise LoweringError(f"external C function {needs.name!r} needs a double workspace, and {root.name!r} with only float32 leaves has a float one")
  symbols[root] = names.claim(root.name)
  names.occupied.add(f"{symbols[root]}_FRAME_BYTES")
  for function in functions:
    if function not in symbols:
      symbols[function] = names.procedure(function.name)
  return names, symbols, frozenset(residuals), broadcasts


def workspace_dtype(fun: ConcreteFunction) -> DType:
  """The unit of ``fun``'s entry pointers and workspace: float64 or float32 when every leaf has
  that dtype, otherwise uint8 for untyped pointers and a byte-addressed workspace."""
  found = {leaf.type.dtype for leaf in (*fun.inputs, *fun.outputs)}
  if found <= {dtypes.float64}:
    return dtypes.float64
  return dtypes.float32 if found == {dtypes.float32} else dtypes.uint8


def _check_float64_leaves(fun: ConcreteFunction, needs: str) -> None:
  for side, names, leaves in (("input", fun.input_names, fun.inputs), ("output", fun.output_names, fun.outputs)):
    for name, leaf in zip(names, leaves, strict=True):
      if leaf.type.dtype != dtypes.float64:
        raise LoweringError(f"function {fun.name!r} {side} leaf {name!r} has dtype {leaf.type.dtype}; {needs} needs float64 leaves")
