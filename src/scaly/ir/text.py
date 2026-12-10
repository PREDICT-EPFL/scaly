"""Stable textual forms of the three IR dialects: an assembly listing for each, plus the program
debug dump. The expression dialect's debug dump — ``format_expr`` — stays in ``ir/expr.py``,
where ``Expr.debug`` can reach it without this module's imports.

This is deliberately a printer, not a parser.  The goal is an MLIR/LLVM-like
stable textual form that can be diffed, copied out of the visualizer, and used
in tests/debugging without coupling it to C syntax. Presentation — graph JSON, colors,
labels — is ``viz/graph.py``.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Iterable, Mapping, Set
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from .expr import Expr, ExprOp, _pattern_text, callees_of, topo
from .program import BINARY_FN_OPS, SCALAR_OPS, UNARY_FN_OPS, ProgramNode, ProgramOp
from .range import Carried, Compressed, Dense, Mapped, RangeDomain, RangeNode, RangeOp, toposort
from .types import CanonicalPattern, TensorType, dtypes

if TYPE_CHECKING:
  from ..function.concrete import ConcreteFunction
  from ..function.model import Function


def type_asm(t: TensorType) -> str:
  shape = "x".join(str(d) for d in t.shape)
  dims = f"{shape}x" if shape else ""
  diff = " diff" if t.diff else ""
  return f"tensor<{dims}{t.dtype.name}{diff}{_pattern_text(t.pattern)}>"


def _memref_asm(n: ProgramNode) -> str:
  shape = "x".join(str(d) for d in n.attrs.get("shape", ()))
  dims = f"{shape}x" if shape else ""
  space = n.attrs.get("address_space")
  space_suffix = f", {space}" if space and space != "global" else ""
  return f"memref<{dims}{n.dtype.name}{space_suffix}>"


def _value_asm(v: Any) -> str:
  if isinstance(v, CanonicalPattern):
    return f"pattern<{v.shape[0]}x{v.shape[1]} nnz={v.nnz} digest={v.digest[:12]}>"
  if isinstance(v, np.ndarray):
    return np.array2string(v, threshold=8, separator=", ")
  if isinstance(v, str):
    return json.dumps(v)
  if isinstance(v, tuple):
    return "[" + ", ".join(_value_asm(x) for x in v) + "]"
  if isinstance(v, list):
    return "[" + ", ".join(_value_asm(x) for x in v) + "]"
  if isinstance(v, Mapping):
    return "{" + ", ".join(f"{k}={_value_asm(val)}" for k, val in sorted(v.items())) + "}"
  if hasattr(v, "name") and v.__class__.__name__ == "ConcreteFunction":
    return "@" + v.name
  return str(v)


def _attrs_asm(attrs: Mapping[str, Any], *, skip: Set[str] = frozenset()) -> str:
  items = [(k, v) for k, v in sorted(attrs.items()) if k not in skip]
  if not items:
    return ""
  return " {" + ", ".join(f"{k}={_value_asm(v)}" for k, v in items) + "}"


# ---------------------------------------------------------------------------
# Expression dialect assembly.
# ---------------------------------------------------------------------------


def render_expr_assembly(obj: Function | ConcreteFunction | Expr | Iterable[Expr], *, name: str | None = None) -> str:
  """Render the expression ``Expr`` dialect as a compact SSA assembly listing.

  When given a ``ConcreteFunction``, the listing is a ``expr.module`` containing every transitive expression
  callee body before the requested function. This mirrors what C rendering eventually needs.
  """
  if callable(instantiate := getattr(obj, "instantiate", None)):
    obj = instantiate()
  # The ConcreteFunction case is duck-typed on the surface ``_render_function_module`` actually uses:
  # ``ir`` is below ``function`` in the import-layer order, so it cannot import ``ConcreteFunction`` at runtime.
  # It is tested first so an object that is both a ConcreteFunction and iterable still renders as an
  # ``expr.module`` rather than a bare region.
  if all(hasattr(obj, attr) for attr in ("outputs", "name", "input_names", "output_names")):
    return _render_function_module(cast("ConcreteFunction", obj))
  if isinstance(obj, Expr):
    return _render_expr_region((obj,), name=name)
  if isinstance(obj, Iterable):
    return _render_expr_region(tuple(cast("Iterable[Expr]", obj)), name=name)
  raise TypeError(f"render_expr_assembly expects a ConcreteFunction, an Expr, or an iterable of Expr, got {type(obj).__name__}")


def _expr_callees(fun: ConcreteFunction) -> list[ConcreteFunction]:
  seen: set[int] = set()
  ordered: list[ConcreteFunction] = []

  def visit(fn: ConcreteFunction) -> None:
    if id(fn) in seen:
      return
    seen.add(id(fn))
    for node in topo(fn.outputs):
      for callee in callees_of(node):
        visit(callee)
    ordered.append(fn)

  visit(fun)
  return ordered


def _render_function_module(fun: ConcreteFunction) -> str:
  lines = ["expr.module {"]
  for fn in _expr_callees(fun):
    body = _render_function_expr_assembly(fn).splitlines()
    lines += ["  " + line for line in body]
  lines.append("}")
  return "\n".join(lines)


def _render_function_expr_assembly(fun: ConcreteFunction) -> str:
  ins = ", ".join(f"%{n}: {type_asm(e.type)}" for n, e in zip(fun.input_names, fun.inputs, strict=True))
  outs = ", ".join(f"%{n}: {type_asm(e.type)}" for n, e in zip(fun.output_names, fun.outputs, strict=True))
  if not fun.nodes:
    return f"expr.extern @{fun.name}({ins}) -> ({outs})"
  lines = [f"expr.func @{fun.name}({ins}) -> ({outs}) {{"]
  body = _render_expr_region(fun.outputs).splitlines()
  lines += ["  " + line for line in body]
  lines.append("}")
  return "\n".join(lines)


def _render_expr_region(outputs: Iterable[Expr], *, name: str | None = None) -> str:
  outs = tuple(outputs)
  nodes = topo(outs)
  loc = {e.id: i for i, e in enumerate(nodes)}
  lines: list[str] = [f"expr.region @{name} {{"] if name else []
  pad = "  " if name else ""
  for i, e in enumerate(nodes):
    args = ", ".join(f"%{loc[a.id]}" for a in e.args)
    op = e.op
    attrs = dict(e.attrs)
    if op == ExprOp.INPUT:
      attrs = {**attrs, "name": e.name, "lowering": e.lowering}
    elif op == ExprOp.CONST:
      attrs = {**attrs, "value": e.value, "lowering": e.lowering}
    elif op == ExprOp.COND:
      attrs["branches"] = tuple(fn.name for fn in callees_of(e))
    elif callees_of(e):
      callee = attrs.get("callee")
      attrs = {**attrs, "callee": getattr(callee, "name", callee)}
    text_args = f"({args})" if args else ""
    lines.append(f"{pad}%{i} = expr.{op.value}{text_args}{_attrs_asm(attrs)} : {type_asm(e.type)}")
  lines.append(f"{pad}expr.return " + ", ".join(f"%{loc[e.id]}" for e in outs))
  if name:
    lines.append("}")
  return "\n".join(lines)


# ---------------------------------------------------------------------------
# Range dialect assembly.
# ---------------------------------------------------------------------------


_LINES = frozenset(
  {RangeOp.RANGE, RangeOp.REDUCE, RangeOp.STORE, RangeOp.CONST, RangeOp.CALL, RangeOp.CARRIED_LOOP, RangeOp.SPARSE_CONTRACT, RangeOp.SCATTER_ADD}
)


def render_range_assembly(stores: Iterable[RangeNode], *, name: str | None = None) -> str:
  """Render Range IR stores as a ``range.func`` listing whose signature is their input and output buffers.

  Every other buffer, each table, range, reduction and store, and each scalar read by two or more
  nodes gets a line; the other scalars print where they are read. Values are numbered in order of
  first appearance, skipping the names of buffers, so the listing does not depend on range ids or
  object identity.
  """
  nodes = toposort(tuple(stores))
  uses = Counter(arg for node in nodes for arg in node.args)
  buffers = {f"%{n.attrs['name']}" for n in nodes if n.op == RangeOp.PARAM}
  text: dict[RangeNode, str] = {}
  parts: dict[RangeNode, list[str | RangeNode]] = {}
  counts: Counter[str] = Counter()
  params: list[RangeNode] = []
  body: list[str] = []
  for n in nodes:
    if n.op == RangeOp.PARAM:
      text[n] = f"%{n.attrs['name']}"
      if n.attrs["kind"] == "private":
        body.append(f"  {text[n]} = range.param : {_param_asm(n)}")
      else:
        params.append(n)
      continue
    parts[n] = _range_asm(n, text)
    if n.op == RangeOp.CONST and "values" not in n.attrs:
      text[n] = _join(n, parts)
      continue
    if n.op in _LINES or uses[n] > 1:
      prefix = "r" if n.op == RangeOp.RANGE else "k" if n.op == RangeOp.CONST else ""
      while (ref := f"%{prefix}{counts[prefix]}") in buffers:
        counts[prefix] += 1
      counts[prefix] += 1
      body.append(f"  {ref} = {_join(n, parts)} : {n.dtype.name}")
      text[n] = ref
  signature = ", ".join(f"{text[n]}: {_param_asm(n)}" for n in sorted(params, key=lambda n: n.attrs["kind"] != "input"))
  return "\n".join([f"range.func{f' @{name}' if name else ''}({signature}) {{", *body, "}"])


def _join(n: RangeNode, parts: dict[RangeNode, list[str | RangeNode]]) -> str:
  """``n`` written out with each operand it inlines in place, taking every inlined node's parts out of ``parts``."""
  out: list[str] = []
  stack: list[str | RangeNode] = [n]
  while stack:
    if isinstance(top := stack.pop(), str):
      out.append(top)
    else:
      stack.extend(reversed(parts.pop(top)))
  return "".join(out)


def _param_asm(n: RangeNode) -> str:
  return f"param<{n.attrs['size']}x{n.dtype.name}, {n.attrs['kind']}>"


def _array_asm(values: np.ndarray) -> str:
  """``values``, abbreviated past eight entries, with their count and digest so that no two arrays print alike."""
  if values.size <= 8:
    return _value_asm(values)
  return f"{_value_asm(values)} size={values.size} digest={hashlib.sha256(values.tobytes()).hexdigest()[:12]}"


def _domain_asm(domain: RangeDomain) -> str:
  if isinstance(domain, Dense):
    return f"dense<{domain.length}>"
  if isinstance(domain, Mapped):
    return f"mapped<{domain.length}>"
  if isinstance(domain, Carried):
    return f"carried<{domain.length}, trip={domain.trip}, cond={domain.cond}>"
  if isinstance(domain, Compressed):
    return f"compressed<{_array_asm(np.asarray(domain.ptr))}>"
  layout = domain.layout
  order = f" order={_array_asm(np.asarray(layout.order))}" if layout.format == "coo" else ""
  return f"slot<{layout.format}, {_value_asm(layout.pattern)}{order}>"


def _range_asm(n: RangeNode, text: Mapping[RangeNode, str]) -> list[str | RangeNode]:
  """``n`` written out in pieces, given the ``text`` of its operands that have one; each other operand is a piece, written out in its place later."""

  def operand(arg: RangeNode) -> str | RangeNode:
    return text.get(arg, arg)

  def over(ranges: Iterable[RangeNode]) -> str:
    return f"over ({', '.join(text[r] for r in ranges)})"

  if n.op == RangeOp.CONST:
    if "values" in n.attrs:
      return [f"range.const dense<{_array_asm(np.frombuffer(n.attrs['values'], n.dtype.numpy()))}>"]
    value = n.attrs["value"]
    literal = ("true" if value else "false") if n.dtype.is_bool else repr(value)
    return [literal if n.dtype in (dtypes.int64, dtypes.float64, dtypes.bool_) else f"{literal}:{n.dtype.name}"]
  if n.op == RangeOp.RANGE:
    outer = ["(", operand(n.args[0]), ")"] if n.args else []
    return [f"range.range {_domain_asm(n.attrs['domain'])}", *outer, f" {{axis={n.attrs['axis_type'].value}}}"]
  if n.op == RangeOp.INDEX:
    return ["range.index ", operand(n.args[0]), "[", operand(n.args[1]), "]"]
  if n.op == RangeOp.REDUCE:
    start, value, *ranges = n.args
    return [f"range.reduce {n.attrs['kind']}(", operand(start), ", ", operand(value), f") {over(ranges)}"]
  if n.op == RangeOp.STORE:
    dest, position, value, *ranges = n.args
    return ["range.store ", operand(dest), "[", operand(position), "] = ", operand(value), f" {over(ranges)}" if ranges else ""]
  if n.op in (RangeOp.CALL, RangeOp.CARRIED_LOOP):
    rng = n.attrs.get("range")
    domain = f" over {_domain_asm(rng.attrs['domain'])} {{axis={rng.attrs['axis_type'].value}}}" if rng is not None else ""
    target = n.attrs.get("callee", n.attrs["kind"])
    graphs = (*n.attrs.get("branches", ()), n.attrs.get("body"), n.attrs.get("cond"))
    nested = "".join("\n" + render_range_assembly((*g.hoisted, *g.stores)) for g in graphs if g is not None)
    args = [part for arg in n.args for part in (", ", operand(arg))][1:]
    in_place = "".join(f" {key}={n.attrs[key]}" for key in ("in_place", "takes_initial") if key in n.attrs)
    return [f"range.{n.op.value} @{target}(", *args, f") result={n.attrs['output']}{in_place}{domain}{nested}"]
  if n.op in (RangeOp.SPARSE_CONTRACT, RangeOp.SCATTER_ADD):
    keys = ("outer", "result") if n.op == RangeOp.SPARSE_CONTRACT else ("combine", "mode", *(("in_place",) if "in_place" in n.attrs else ()))
    args = [part for arg in n.args for part in (", ", operand(arg))][1:]
    return [f"range.{n.op.value} (", *args, ") {" + ", ".join(f"{k}={n.attrs[k]}" for k in keys) + "}"]
  if n.op == ProgramOp.CAST:
    return [f"range.cast<{n.dtype.name}>(", operand(n.args[0]), ")"]
  return [f"range.{n.op.value}(", *[part for arg in n.args for part in (", ", operand(arg))][1:], ")"]


# ---------------------------------------------------------------------------
# Program dialect assembly.
# ---------------------------------------------------------------------------


def render_program_assembly(root: ProgramNode) -> str:
  """Render Program IR as structured assembly with explicit control-flow constructs."""
  lines: list[str] = []
  _render_program_node(root, 0, lines)
  return "\n".join(lines)


def _render_program_node(n: ProgramNode, indent: int, lines: list[str]) -> None:
  pad = "  " * indent
  if n.op == ProgramOp.PROGRAM:
    lines.append(f"{pad}prog.module{_attrs_asm(n.attrs, skip={'proc_count'})} {{")
    for sub in n.args:
      _render_program_node(sub, indent + 1, lines)
    lines.append(f"{pad}}}")
  elif n.op == ProgramOp.PROC:
    pc = int(n.attrs["param_count"])
    params = ", ".join(
      f"%{p.attrs['name']}: {_memref_asm(p)}" + _attrs_asm({"intent": p.attrs["intent"]} if "intent" in p.attrs else {}) for p in n.args[:pc]
    )
    attrs = _attrs_asm(n.attrs, skip={"name", "param_count"})
    lines.append(f"{pad}prog.proc @{n.attrs['name']}({params}){attrs} {{")
    for stmt in n.args[pc:]:
      _render_stmt(stmt, indent + 1, lines)
    lines.append(f"{pad}}}")
  else:
    lines.append(f"{pad}// expected prog.module/prog.proc, got prog.{n.op.value}")


def _render_stmt(n: ProgramNode, indent: int, lines: list[str]) -> None:
  pad = "  " * indent
  if n.op == ProgramOp.BUFFER:
    name = n.attrs["name"]
    if n.attrs.get("address_space") == "constant" and "values" in n.attrs:
      rhs = f" = dense<{_value_asm(n.attrs['values'])}>"
    elif "alias_of" in n.attrs:
      rhs = f" = prog.alias %{n.attrs['alias_of']} offset {n.attrs['alias_offset']}"
    elif "workspace_offset" in n.attrs:
      rhs = f" = prog.workspace offset {n.attrs['workspace_offset']}"
    else:
      rhs = ""
    lines.append(f"{pad}%{name} = prog.buffer : {_memref_asm(n)}{rhs}")
  elif n.op == ProgramOp.BLOCK:
    for stmt in n.args:
      _render_stmt(stmt, indent, lines)
  elif n.op == ProgramOp.FOR:
    rng = n.args[0]
    var = rng.attrs["name"]
    start, stop, step = (_render_scalar(a) for a in rng.args)
    markers = (", carried" if rng.attrs.get("carried") else "") + (", exit_var" if n.attrs.get("exit_var") else "")
    lines.append(f"{pad}prog.for %{var} = {start} to {stop} step {step} {{kind={rng.attrs['kind'].value}{markers}}} {{")
    for stmt in n.args[1:]:
      _render_stmt(stmt, indent + 1, lines)
    lines.append(f"{pad}}}")
  elif n.op == ProgramOp.STORE:
    lines.append(f"{pad}prog.store {_render_scalar(n.args[1])}, {_render_view(n.args[0])} : {n.dtype.name}")
  elif n.op == ProgramOp.STORE_PAIR:
    lines.append(f"{pad}prog.store_pair {_render_scalar(n.args[1])}, {_render_scalar(n.args[2])}, {_render_view(n.args[0])} : {n.dtype.name}")
  elif n.op == ProgramOp.ASSIGN:
    lines.append(f"{pad}%{n.attrs['target']} = prog.assign {_render_scalar(n.args[0])} : {n.dtype.name}{_attrs_asm(n.attrs, skip={'target'})}")
  elif n.op == ProgramOp.CALL:
    args = ", ".join(_render_call_arg(a) for a in n.args)
    rets = n.attrs.get("returns", ())
    ret_prefix = f"{', '.join('%' + r for r in rets)} = " if rets else ""
    lines.append(f"{pad}{ret_prefix}prog.call @{n.attrs['callee']}({args}){_attrs_asm(n.attrs, skip={'callee', 'returns'})}")
  elif n.op == ProgramOp.PRINT:
    lines.append(f"{pad}prog.print({', '.join(_render_scalar(a) for a in n.args)}){_attrs_asm(n.attrs)}")
  elif n.op == ProgramOp.IF:
    lines.append(f"{pad}prog.if {_render_scalar(n.args[0])} {{")
    _render_stmt(n.args[1], indent + 1, lines)
    lines.append(f"{pad}}} else {{")
    _render_stmt(n.args[2], indent + 1, lines)
    lines.append(f"{pad}}}")
  elif n.op == ProgramOp.BREAK_IF:
    lines.append(f"{pad}prog.break_if {_render_scalar(n.args[0])}")
  else:
    lines.append(f"{pad}// stmt {n.op.value}: {_render_scalar(n) if n.op in SCALAR_OPS else _attrs_asm(n.attrs)}")


def _render_call_arg(n: ProgramNode) -> str:
  if n.op == ProgramOp.BUFFER:
    return f"%{n.attrs['name']}"
  if n.op == ProgramOp.VIEW:
    return _render_view(n)
  return _render_scalar(n)


def _render_view(v: ProgramNode) -> str:
  if v.op != ProgramOp.VIEW:
    return f"<not-view:{v.op.value}>"
  idx = ", ".join(_render_scalar(a) for a in v.args)
  return f"%{v.attrs['buffer']}[{idx}]"


def _render_scalar(n: ProgramNode) -> str:
  if n.op == ProgramOp.CONST_INT:
    return str(n.attrs["value"])
  if n.op == ProgramOp.CONST_FLOAT:
    return f"{n.attrs['value']:g}"
  if n.op == ProgramOp.VAR:
    return f"%{n.attrs['name']}"
  if n.op == ProgramOp.VIEW:
    return _render_view(n)
  if n.op == ProgramOp.LOAD:
    return f"prog.load {_render_view(n.args[0])}"
  if n.op in (ProgramOp.ADD, ProgramOp.SUB, ProgramOp.MUL, ProgramOp.DIV, ProgramOp.MOD):
    return f"prog.{n.op.value}({_render_scalar(n.args[0])}, {_render_scalar(n.args[1])})"
  if n.op == ProgramOp.NEG:
    return f"prog.neg({_render_scalar(n.args[0])})"
  if n.op in UNARY_FN_OPS:
    return f"prog.{n.op.value}({_render_scalar(n.args[0])})"
  if n.op in BINARY_FN_OPS:
    return f"prog.{n.op.value}({_render_scalar(n.args[0])}, {_render_scalar(n.args[1])})"
  if n.op == ProgramOp.CAST:
    return f"prog.cast<{n.dtype}>({_render_scalar(n.args[0])})"
  if n.op in SCALAR_OPS:
    return f"prog.{n.op.value}({', '.join(_render_scalar(a) for a in n.args)})"
  return f"<prog.{n.op.value}>"


# ---------------------------------------------------------------------------
# Program dialect pretty printer: backend-neutral debug dump, decoupled from C syntax.
# ---------------------------------------------------------------------------


def format_program(root: ProgramNode, indent: int = 0) -> str:
  lines: list[str] = []
  _format_node(root, indent, lines)
  return "\n".join(lines)


def _format_node(n: ProgramNode, indent: int, lines: list[str]) -> None:
  pad = "  " * indent
  if n.op == ProgramOp.PROGRAM:
    lines.append(f"{pad}program")
    for sub in n.args:
      _format_node(sub, indent + 1, lines)
  elif n.op == ProgramOp.PROC:
    params = ", ".join(f"{p.attrs['name']}:{p.dtype.name}{p.attrs['shape']}" for p in n.args[: n.attrs["param_count"]])
    lines.append(f"{pad}proc {n.attrs['name']}({params}):")
    for sub in n.args[n.attrs["param_count"] :]:
      _format_node(sub, indent + 1, lines)
  elif n.op == ProgramOp.BLOCK:
    for sub in n.args:
      _format_node(sub, indent, lines)
  elif n.op == ProgramOp.FOR:
    rng = n.args[0]
    kind = rng.attrs["kind"].value
    start = _format_scalar(rng.args[0])
    stop = _format_scalar(rng.args[1])
    step = _format_scalar(rng.args[2])
    markers = (", carried" if rng.attrs.get("carried") else "") + (", exit_var" if n.attrs.get("exit_var") else "")
    lines.append(f"{pad}for {rng.attrs['name']} in [{start}, {stop}) step {step} kind={kind}{markers}:")
    for sub in n.args[1:]:
      _format_node(sub, indent + 1, lines)
  elif n.op == ProgramOp.STORE:
    target = _format_view(n.args[0])
    value = _format_scalar(n.args[1])
    lines.append(f"{pad}{target} <- {value}")
  elif n.op == ProgramOp.STORE_PAIR:
    target = _format_view(n.args[0])
    lines.append(f"{pad}{target} <- pair({_format_scalar(n.args[1])}, {_format_scalar(n.args[2])})")
  elif n.op == ProgramOp.ASSIGN:
    declaration = f"{n.dtype.name} " if n.attrs.get("declare") else ""
    lines.append(f"{pad}{declaration}{n.attrs['target']} = {_format_scalar(n.args[0])}")
  elif n.op == ProgramOp.CALL:
    args = ", ".join(_format_scalar_or_view(a) for a in n.args)
    rets = n.attrs.get("returns", ())
    ret_prefix = f"{', '.join(rets)} = " if rets else ""
    lines.append(f"{pad}{ret_prefix}call {n.attrs['callee']}({args})")
  elif n.op == ProgramOp.PRINT:
    pieces = n.attrs["pieces"]
    parts = [json.dumps(pieces[0]), *(f"{_format_scalar(a)} {json.dumps(piece)}" for a, piece in zip(n.args, pieces[1:], strict=True))]
    lines.append(f"{pad}print {' '.join(parts)}")
  elif n.op == ProgramOp.IF:
    lines.append(f"{pad}if {_format_scalar(n.args[0])}:")
    _format_node(n.args[1], indent + 1, lines)
    lines.append(f"{pad}else:")
    _format_node(n.args[2], indent + 1, lines)
  elif n.op == ProgramOp.BREAK_IF:
    lines.append(f"{pad}break_if {_format_scalar(n.args[0])}")
  else:
    # fallback for unknown / scalar at statement scope
    lines.append(f"{pad}{n.op.value}")


def _format_view(v: ProgramNode) -> str:
  if v.op != ProgramOp.VIEW:
    return v.op.value
  idx = ", ".join(_format_scalar(a) for a in v.args)
  return f"{v.attrs['buffer']}[{idx}]"


def _format_scalar(n: ProgramNode) -> str:
  if n.op == ProgramOp.CONST_INT:
    return str(n.attrs["value"])
  if n.op == ProgramOp.CONST_FLOAT:
    return f"{n.attrs['value']:g}"
  if n.op == ProgramOp.VAR:
    return str(n.attrs["name"])
  if n.op == ProgramOp.LOAD:
    return _format_view(n.args[0])
  if n.op in (ProgramOp.ADD, ProgramOp.SUB, ProgramOp.MUL, ProgramOp.DIV, ProgramOp.MOD):
    sym = {ProgramOp.ADD: "+", ProgramOp.SUB: "-", ProgramOp.MUL: "*", ProgramOp.DIV: "/", ProgramOp.MOD: "%"}[n.op]
    return f"({_format_scalar(n.args[0])} {sym} {_format_scalar(n.args[1])})"
  if n.op == ProgramOp.NEG:
    return f"(-{_format_scalar(n.args[0])})"
  if n.op in UNARY_FN_OPS:
    return f"{n.op.value}({_format_scalar(n.args[0])})"
  if n.op in BINARY_FN_OPS:
    return f"{n.op.value}({_format_scalar(n.args[0])}, {_format_scalar(n.args[1])})"
  if n.op == ProgramOp.CAST:
    return f"cast<{n.dtype}>({_format_scalar(n.args[0])})"
  if n.op in SCALAR_OPS:
    return f"{n.op.value}({', '.join(_format_scalar(a) for a in n.args)})"
  return f"<{n.op.value}>"


def _format_scalar_or_view(n: ProgramNode) -> str:
  if n.op == ProgramOp.VIEW:
    return _format_view(n)
  return _format_scalar(n)
