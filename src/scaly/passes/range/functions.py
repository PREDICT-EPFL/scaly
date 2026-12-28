"""Name, normalize and type the functions one lowering reaches, and the errors lowering raises."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

from ...function.concrete import ConcreteFunction
from ...function.extern import _Extern
from ...function.spec import flat_spec
from ...ir.expr import Expr, ExprOp, callees_of, topo
from ...ir.layout import sparse_layout
from ...ir.match import Pattern, _CountingMatcher, rewrite
from ...ir.program import ProgramNode, ProgramOp
from ...ir.types import DType, dtypes
from ...utils.names import NameScope
from ..expr import SIMPLIFY_PATTERNS, _cse_many, _simplify_many


ExprObserver = Callable[[str, ConcreteFunction], None]


@dataclass(frozen=True)
class PassWork:
  """Deterministic work for a compiler pass phase and function.

  ``function`` gives the allocated symbol or a report label for a body created during lowering.

  At phase entry, ``input_nodes`` counts the distinct nodes reachable from all results and
  ``result_nodes`` sums the reachable count for each result separately.
  ``visits`` counts nodes processed by the phase, including newly visited replacements. ``revisits`` is the part of
  that total spent processing the same node again in another walk of this phase.
  ``matcher_attempts`` counts candidate rules tested. ``rewrites`` counts replacements accepted
  by the matcher or nodes merged by common-subexpression elimination.

  Normalization uses round 0 to strip stop-gradient markers and rounds 1 onward for
  simplification and common-subexpression elimination.
  """

  pass_name: str
  function: str
  phase: str
  round: int
  input_nodes: int
  result_nodes: int
  visits: int
  revisits: int
  matcher_attempts: int
  rewrites: int


_WorkObserver = Callable[[PassWork], None]


def _rewrite_work(symbol: str, phase: str, round_: int, roots: tuple[Expr, ...], matcher: _CountingMatcher[Expr]) -> PassWork:
  return PassWork(
    "normalize",
    symbol,
    phase,
    round_,
    len(topo(roots)),
    sum(len(topo((root,))) for root in roots),
    matcher.visits,
    matcher.visits - len(matcher.seen),
    matcher.attempts,
    matcher.rewrites,
  )


class LoweringError(NotImplementedError):
  """A function could not be lowered or rendered as C."""


def main_proc(program_node: ProgramNode) -> ProgramNode:
  """Return the main (last) PROC inside a lowered PROGRAM."""
  if program_node.op != ProgramOp.PROGRAM:
    raise TypeError(f"main_proc expects a PROGRAM, got {program_node.op}")
  pc = int(program_node.attrs.get("proc_count", 0))
  if pc <= 0:
    raise ValueError("lowered program contains no procs")
  return program_node.args[pc - 1]


def _normalize_function(
  fun: ConcreteFunction, *, residuals: bool = False, observe_work: _WorkObserver | None = None, symbol: str = ""
) -> ConcreteFunction:
  """Simplify the body and drop its derivative rules; a called procedure also writes its residuals."""
  results = fun.results if residuals else fun.outputs
  strip = (Pattern[Expr](ExprOp.STOP_GRADIENT, lambda e: True, lambda e: e.args[0]),)
  strip_matcher = strip if observe_work is None else _CountingMatcher(strip)
  nodes = fun.nodes if residuals or not (fun.rules and fun.rules.residuals) else topo(results)
  outputs = tuple(rewrite(out, strip_matcher, revisit=True) for out in results) if any(n.op == ExprOp.STOP_GRADIENT for n in nodes) else results
  if observe_work is not None and isinstance(strip_matcher, _CountingMatcher):
    observe_work(_rewrite_work(symbol, "strip_stop_gradient", 0, results, strip_matcher))
    strip_matcher.seen.clear()
  for round_ in range(1, 5):
    matcher = SIMPLIFY_PATTERNS if observe_work is None else _CountingMatcher(SIMPLIFY_PATTERNS)
    simplified = _simplify_many(outputs, matcher)
    if observe_work is not None and isinstance(matcher, _CountingMatcher):
      observe_work(_rewrite_work(symbol, "simplify", round_, outputs, matcher))
      matcher.seen.clear()
      result_nodes = sum(len(topo((root,))) for root in simplified)
      normalized = _cse_many(
        simplified,
        lambda visits, merges: observe_work(PassWork("normalize", symbol, "cse", round_, visits, result_nodes, visits, 0, 0, merges)),
      )
    else:
      normalized = _cse_many(simplified)
    if all(new is old for new, old in zip(normalized, outputs, strict=True)):
      break
    outputs = normalized
  if len(outputs) == len(fun.outputs):
    return fun._replace(outputs=outputs, rules=None)
  extra = len(outputs) - len(fun.outputs)
  layouts = (
    *fun.output_spec.layouts,
    *(sparse_layout(out.type.pattern, "csr") if out.type.pattern is not None else None for out in outputs[len(fun.outputs) :]),
  )
  return fun._replace(
    outputs=outputs,
    output_spec=flat_spec(fun.result_names, tuple(out.type for out in outputs), layouts=layouts),
    output_coloring_widths=(*fun.output_coloring_widths, *(None,) * extra),
    rules=None,
  )


def _function_names(
  entries: tuple[ConcreteFunction, ...], reserved_names: Iterable[str]
) -> tuple[
  tuple[ConcreteFunction, ...], NameScope, dict[ConcreteFunction | _Extern, str], frozenset[ConcreteFunction | _Extern], frozenset[ConcreteFunction]
]:
  """Name reachable functions and find those that a call reaches and those whose residuals a caller reads.

  A function that also writes its residuals has other parameters than its entry. The first result, the
  entries to lower, holds a copy without rules in its place.
  """

  names = NameScope(reserved_names)
  symbols: dict[ConcreteFunction | _Extern, str] = {}
  functions: list[ConcreteFunction] = []
  seen: set[ConcreteFunction] = set()
  called: set[ConcreteFunction | _Extern] = set()
  residuals: set[ConcreteFunction] = set()
  external_symbols: dict[str, _Extern] = {}

  def visit(function: ConcreteFunction | _Extern) -> None:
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
        if (
          isinstance(callee, ConcreteFunction)
          and callee is node.attrs.get("callee")
          and len(callee.outputs) <= node.attrs["output"] < len(callee.results)
        ):
          residuals.add(callee)
        called.add(callee)
        visit(callee)

  for entry in entries:
    visit(entry)
  if workspace_dtype(*entries) == dtypes.float32 and (needs := next((fn for fn in external_symbols.values() if fn.workspace), None)):
    raise LoweringError(
      f"external C function {needs.name!r} needs a double workspace, and {entries[0].name!r} with only float32 leaves has a float one"
    )
  entries = tuple(entry._replace(rules=None) if entry in residuals else entry for entry in entries)
  for entry in entries:
    symbols[entry] = names.claim(entry.name)
    if len(entries) > 1:
      names.claim(f"{entry.name}_raw")  # other entries may call it
  for function in functions:
    if function not in symbols:
      symbols[function] = names.procedure(function.name)
  return entries, names, symbols, frozenset(called), frozenset(residuals)


def workspace_dtype(*funs: ConcreteFunction) -> DType:
  """The unit of the entry pointers and workspace of ``funs``: float64 or float32 when every leaf has
  that dtype, otherwise uint8 for untyped pointers and a byte-addressed workspace."""
  found = {leaf.type.dtype for fun in funs for leaf in (*fun.inputs, *fun.outputs)}
  if found <= {dtypes.float64}:
    return dtypes.float64
  return dtypes.float32 if found == {dtypes.float32} else dtypes.uint8


def _check_float64_leaves(fun: ConcreteFunction | _Extern, needs: str) -> None:
  for side, names, leaves in (("input", fun.input_names, fun.inputs), ("output", fun.output_names, fun.outputs)):
    for name, leaf in zip(names, leaves, strict=True):
      if leaf.type.dtype != dtypes.float64:
        raise LoweringError(f"function {fun.name!r} {side} leaf {name!r} has dtype {leaf.type.dtype}; {needs} needs float64 leaves")
