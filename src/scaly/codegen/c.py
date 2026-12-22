"""Render lowered Program IR to standalone C with typed or CasADi-compatible entry points."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence

import math

import numpy as np

from .abi import (
  ALIGNAS,
  WORKSPACE_MEMBERS,
  abi_status_defines,
  buffer_idents,
  buffer_structs,
  c_api_signature,
  c_ident,
  pointer_signature,
  wrapper_param_idents,
)
from .casadi import casadi_defines, render_casadi_queries
from ..ad.rules import ELEMENTWISE
from ..function.concrete import ConcreteFunction
from ..passes.range import LoweringError, main_proc
from ..passes.arith import SIGNED_WRAP_OPS
from ..ir import program as p
from ..ir.expr import OP_INFO
from ..ir.match import Pattern, rewrite
from ..ir.program import walk_program, ProgramNode, ProgramOp
from ..ir.types import DType, dtypes
from ..passes.program._common import name_scope, buffer_refs, rebuild_program, substitute_var
from ..passes.program.pack_workspace import WORKSPACE_ALIGNMENT, extern_workspace
from ..passes.program.vector import LaneCaptures, lane_captures
from ..utils.names import NameScope
from .toolchain import CDialect, VectorLibm

# Scalar ProgramOp -> C spelling, from the elementwise table. Operators render inline, libm ops as
# calls, and templates by substituting the operands.
_TEMPLATE_C = {r.program: r.c for r in ELEMENTWISE.values() if "{" in r.c}
_OPERATORS = {op: r for op, r in ELEMENTWISE.items() if not r.c.isidentifier() and "{" not in r.c}
_PREFIX = {r.program: r.c for op, r in _OPERATORS.items() if OP_INFO[op].arity == 1}
_BIN_SYM = {ProgramOp.MOD: "%"} | {r.program: r.c for op, r in _OPERATORS.items() if OP_INFO[op].arity == 2}
_UNARY_C = {r.program: r.c for op, r in ELEMENTWISE.items() if OP_INFO[op].arity == 1 and r.c.isidentifier()}
_BINARY_C = {r.program: r.c for op, r in ELEMENTWISE.items() if OP_INFO[op].arity == 2 and r.c.isidentifier()}
_VECTOR_BINARY = _BINARY_C | {ProgramOp.MINIMUM: "fmin", ProgramOp.MAXIMUM: "fmax"}
_VECTOR_COMPARE = {ProgramOp.LT, ProgramOp.LE, ProgramOp.EQ, ProgramOp.NE}
_INTEGER_C = {r.program: r.c_integer for r in ELEMENTWISE.values() if r.c_integer is not None}
# printf conversion and argument by dtype. Float64 round-trips with 17 significant digits, float32 with 9.
_PRINTF = {
  "float64": ("%.17g", "{}"),
  "float32": ("%.9g", "(double)({})"),
  "int32": ("%lld", "(long long)({})"),
  "int64": ("%lld", "(long long)({})"),
  "bool": ("%s", '(({}) ? "True" : "False")'),
}
# NumPy's floor division and remainder of int64, without C's traps: a zero divisor gives 0, and
# INT64_MIN // -1 wraps. Narrower integers convert to and from int64.
_FLOOR_HELPERS = {
  ProgramOp.FLOORDIV: [
    "static inline int64_t scaly_floordiv(int64_t x, int64_t y) {",
    "  if (y == 0) return 0;",
    "  if (y == -1) return (int64_t)(0 - (uint64_t)x);",
    "  return x / y - (x % y != 0 && (x < 0) != (y < 0));",
    "}",
  ],
  ProgramOp.FLOORMOD: [
    "static inline int64_t scaly_floormod(int64_t x, int64_t y) {",
    "  if (y == 0 || y == -1) return 0;",
    "  int64_t r = x % y;",
    "  return r != 0 && (r < 0) != (y < 0) ? r + y : r;",
    "}",
  ],
}
_EXTREMA_HELPERS = {ProgramOp.MINIMUM: "<", ProgramOp.MAXIMUM: ">"}
_IEEE_EXTREMA = {ProgramOp.MINIMUM: "minimum", ProgramOp.MAXIMUM: "maximum"}
# Predicates and NaN-propagating extrema require the compiler to keep nonfinite values.
_FAST_MATH_GUARD = [
  "#if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__",
  '#error "Scaly nonfinite-value semantics cannot be compiled with -ffast-math or -ffinite-math-only"',
  "#endif",
]
# Defining SCALY_PRINTF before this point reroutes prints, and ``-DSCALY_PRINTF(...)=`` removes them.
_PRINTF_DEFINES = ["#ifndef SCALY_PRINTF", "#include <stdio.h>", "#define SCALY_PRINTF printf", "#endif"]
_BUFFER_RANGE_CHECK = [
  "typedef struct { uintptr_t start; size_t bytes; } SCALY_BUFFER_RANGE;",
  "static inline bool SCALY_RANGES_OVERLAP(SCALY_BUFFER_RANGE a, SCALY_BUFFER_RANGE b) {",
  "  if (!a.bytes || !b.bytes) return false;",
  "  return a.start <= b.start ? b.start - a.start < a.bytes : a.start - b.start < b.bytes;",
  "}",
  "static inline bool SCALY_BUFFERS_DISJOINT(const SCALY_BUFFER_RANGE* ranges, size_t count, size_t first_output) {",
  "  // The workspace is first. Compare each input with it and each output with all earlier ranges.",
  "  for (size_t i = 1; i < count; ++i) {",
  "    size_t checks = i < first_output ? 1 : i;",
  "    for (size_t j = 0; j < checks; ++j) {",
  "      if (SCALY_RANGES_OVERLAP(ranges[i], ranges[j])) return false;",
  "    }",
  "  }",
  "  return true;",
  "}",
]


def _includes(
  extra: tuple[str, ...] = (), *, dialect: CDialect = "gnu", prog: ProgramNode | None = None, vector_libm: VectorLibm = "none"
) -> list[str]:
  # Vector types for coalesced stores (``_emit_body``): ``aligned(8)`` because the ABI only
  # promises double alignment, ``may_alias`` because they access plain double storage.
  nodes = [] if prog is None else list(walk_program(prog))
  ops = {n.op for n in nodes}
  ieee_extrema = sorted({(n.op, n.dtype.bits) for n in nodes if n.attrs.get("ieee_extrema")})
  nonfinite = any(
    n.attrs.get("bitwise")
    or n.dtype.is_floating
    and n.op in _EXTREMA_HELPERS
    or n.op == ProgramOp.ISFINITE
    or n.op == ProgramOp.NE
    and n.args[0] is n.args[1]
    and n.args[0].dtype.is_floating
    for n in nodes
  )
  return [
    "#include <math.h>",
    "#include <stddef.h>",
    "#include <stdint.h>",
    *(["#include <string.h>"] if any(n.attrs.get("zero_fill") for n in nodes) else []),
    *extra,
    *(
      ["#if defined(__cplusplus) || defined(_MSC_VER)", "#define SCALY_RESTRICT __restrict", "#else", "#define SCALY_RESTRICT restrict", "#endif"]
      if any(n.attrs.get("restrict_params") or n.attrs.get("restrict_captures") for n in nodes)
      else []
    ),
    *(_FAST_MATH_GUARD if nonfinite else []),
    *(_PRINTF_DEFINES if ProgramOp.PRINT in ops else []),
    *(line for op, helper in _FLOOR_HELPERS.items() if op in ops for line in helper),
    *(
      line
      for op, comparison in _EXTREMA_HELPERS.items()
      for dtype in sorted({n.dtype for n in nodes if n.op == op and n.dtype.is_floating}, key=lambda dtype: dtype.bits)
      for line in [
        f"static inline {dtype.c_type} {_BINARY_C[op]}{'f' if dtype.bits == 32 else ''}({dtype.c_type} x, {dtype.c_type} y) {{",
        f"  return x != x ? x : (x {comparison} y ? x : y);",
        "}",
      ]
    ),
    *(["#ifndef __has_builtin", "#define __has_builtin(x) 0", "#endif"] if ieee_extrema else []),
    *(line for op, bits in ieee_extrema for line in _ieee_extremum(f"scaly_ieee_{_IEEE_EXTREMA[op]}", "float" if bits == 32 else "double", op, bits)),
    *(
      ["#if defined(__GNUC__)", "#define SCALY_UNLIKELY(x) __builtin_expect((x), 0)", "#else", "#define SCALY_UNLIKELY(x) (x)", "#endif"]
      if any(n.attrs.get("unlikely") for n in nodes)
      else []
    ),
    *([_VECTOR_TYPEDEF] if dialect == "gnu" else []),
    *_lane_defines(nodes, dialect=dialect, vector_libm=vector_libm),
  ]


def _ieee_extremum(name: str, ctype: str, op: ProgramOp, bits: int, width: str | None = None) -> list[str]:
  operation = _IEEE_EXTREMA[op]
  builtin = f"__builtin_elementwise_{operation}"
  suffix = "f" if bits == 32 else ""
  scalar = f"{_BINARY_C[op]}{suffix}"
  fallback = (
    [f"  return {scalar}(x, y);"]
    if width is None
    else [
      f"  {ctype} result;",
      f"  for (int i = 0; i < {width}; ++i) result[i] = {scalar}(x[i], y[i]);",
      "  return result;",
    ]
  )
  return [
    f"static inline {ctype} {name}{suffix}({ctype} x, {ctype} y) {{",
    f"#if __has_builtin({builtin})",
    f"  return {builtin}(x, y);",
    "#else",
    *fallback,
    "#endif",
    "}",
  ]


# Width 4 measured slower than scalar stores under GCC on the chain M=5 Hessian.
_VECTOR_TYPEDEF = "typedef double double2 __attribute__((vector_size(16), aligned(8), may_alias));"


def render_program_c(
  prog: ProgramNode, fun: ConcreteFunction, *, casadi: bool = False, dialect: CDialect = "gnu", vector_libm: VectorLibm = "none"
) -> str:
  """Render ``fun``'s lowered PROGRAM to a standalone translation unit."""
  proc = main_proc(prog)
  pc = int(prog.attrs.get("proc_count", 1))
  callees = list(prog.args[: pc - 1])
  adapters, staging = casadi_extern_adapters(prog) if casadi else ([], 0)
  lines: list[str] = [
    *_includes(("#include <stdlib.h>",) if staging else (), dialect="c" if casadi else dialect, prog=prog, vector_libm=vector_libm),
    "",
    *entry_types(fun, proc, casadi=casadi),
    *abi_status_defines(),
    "",
    *(casadi_defines() + [""] if casadi else []),
    "#ifdef __cplusplus",
    'extern "C" {',
    "#endif",
    "",
  ]
  lines += extern_declarations(prog)
  lines += adapters
  reserved_names = _c_reserved_names(prog)
  for callee in callees:
    lines += _render_raw_callee(
      callee, dialect=dialect, vector_libm=vector_libm, reserved_names=reserved_names, byte_workspace=casadi, staging=bool(staging)
    )
    lines.append("")
  lines += _render_entry(proc, fun, casadi=casadi, dialect=dialect, vector_libm=vector_libm, external_staging=staging)
  if casadi:
    lines += ["", *render_casadi_queries(fun, int(proc.attrs.get("sz_w", 0)))]
  else:
    lines += ["", *render_typed_entry(fun, proc)]
  lines += ["", "#ifdef __cplusplus", "}", "#endif"]
  return "\n".join(lines).rstrip() + "\n"


def extern_declarations(prog: ProgramNode) -> list[str]:
  """The concrete pointer signatures of the external symbols reached by this program."""
  declarations = []
  for fn in prog.attrs.get("externs", ()):
    scratch = [f"{dtype.c_type}*" for dtype, _ in extern_workspace(fn)] if hasattr(fn, "workspace_layout") else ["double*"]
    params = [*(f"const {e.type.dtype.c_type}*" for e in fn.inputs), *(f"{e.type.dtype.c_type}*" for e in fn.outputs), *scratch]
    declaration = f"void {fn.name}({', '.join(params)});"
    if declaration not in declarations:
      declarations.append(declaration)
  return [*declarations, ""] if declarations else []


def casadi_extern_adapters(prog: ProgramNode) -> tuple[list[str], int]:
  """Marshal byte-backed arguments into typed memory for external C functions."""
  lines: list[str] = []
  largest = 0
  for fn in prog.attrs.get("externs", ()):
    inputs, outputs = fn.input_spec.types, fn.output_spec.types
    layout = extern_workspace(fn)
    declarations = [
      *(f"const unsigned char* in{i}" for i in range(len(inputs))),
      *(f"unsigned char* out{i}" for i in range(len(outputs))),
      "unsigned char* storage",
    ]
    lines += [f"static inline void SCALY_EXTERN_{fn.name}({', '.join(declarations)}) {{"]
    offset = 0
    arguments = []
    for i, leaf in enumerate((*inputs, *outputs)):
      dtype, count = leaf.dtype, leaf.storage_size
      name = f"arg{i}"
      lines.append(f"  {dtype.c_type}* {name} = ({dtype.c_type}*)(storage + {offset});")
      arguments.append(name)
      offset += _padded_bytes(dtype.itemsize * max(1, count))
      if i < len(inputs):
        if count:
          lines.append(f"  for (size_t k = 0; k < {count}; ++k) {name}[k] = SCALY_LOAD_{dtype.name}(in{i} + k * sizeof(*{name}));")
        else:
          lines.append(f"  (void)in{i};")
    for dtype, count in layout:
      arguments.append(f"({dtype.c_type}*)(storage + {offset})")
      offset += _padded_bytes(dtype.itemsize * count)
    if not layout and not hasattr(fn, "workspace_layout"):
      arguments.append("NULL")
    lines.append(f"  {fn.name}({', '.join(arguments)});")
    for i, leaf in enumerate(outputs):
      name = f"arg{i + len(inputs)}"
      if leaf.storage_size:
        lines.append(f"  memcpy(out{i}, {name}, {leaf.storage_size} * sizeof(*{name}));")
      else:
        lines.append(f"  (void)out{i};")
    lines += ["}", ""]
    largest = max(largest, offset)
  return lines, largest


def _padded_bytes(size: int) -> int:
  return -(-size // WORKSPACE_ALIGNMENT) * WORKSPACE_ALIGNMENT


def _staging_allocation(size: int) -> list[str]:
  if not size:
    return []
  mask = WORKSPACE_ALIGNMENT - 1
  return [
    f"  void* SCALY_EXTERN_ALLOCATION = malloc({size} + {mask});",
    "  if (!SCALY_EXTERN_ALLOCATION) return SCALY_ERR_ALLOC_WORK;",
    f"  unsigned char* SCALY_EXTERN_STORAGE = (unsigned char*)(((uintptr_t)SCALY_EXTERN_ALLOCATION + {mask}) & ~(uintptr_t){mask});",
  ]


def entry_types(fun: ConcreteFunction, proc: ProgramNode, *, casadi: bool) -> list[str]:
  layout = proc.attrs.get("workspace_layout", ())
  return [
    "#include <stdbool.h>",
    *ALIGNAS,
    *buffer_structs(fun, layout),
    *(_byte_accessors() if casadi else []),
    "#ifdef SCALY_DEBUG_BUFFERS",
    *([] if casadi else ["#include <stdlib.h>", "static inline void SCALY_ABORT_ON_ERROR(int status) { if (status) abort(); }"]),
    *_BUFFER_RANGE_CHECK,
    "#endif",
    "",
  ]


def _native_workspace_args(proc: ProgramNode) -> list[str]:
  return [f"({dtype.c_type}*)w->{WORKSPACE_MEMBERS[dtype]}" for dtype, _ in proc.attrs.get("workspace_layout", ())]


def render_typed_entry(fun: ConcreteFunction, proc: ProgramNode, *, entry_setup: Sequence[str] = ()) -> list[str]:
  symbol = c_ident(fun.name)
  inputs, outputs = buffer_idents(fun)
  ins, outs, _ = wrapper_param_idents(fun, inputs, outputs, type_prefix=f"{symbol}_")
  params = [
    *(f"(const {expr.type.dtype.c_type}*){name}->data" for name, expr in zip(ins, fun.inputs, strict=True)),
    *(f"({expr.type.dtype.c_type}*){name}->data" for name, expr in zip(outs, fun.outputs, strict=True)),
  ]
  workspace = _native_workspace_args(proc)
  args = ", ".join(f"{name} ? {name}->data : NULL" for name in ins) or "NULL"
  results = ", ".join(f"{name} ? {name}->data : NULL" for name in outs) or "NULL"
  return [
    c_api_signature(fun) + " {",
    "#ifdef SCALY_DEBUG_BUFFERS",
    f"  const void* arg[] = {{{args}}};",
    f"  void* res[] = {{{results}}};",
    f"  SCALY_ABORT_ON_ERROR({symbol}_abi(arg, res, w));",
    "#else",
    *([] if workspace else ["  (void)w;"]),
    *entry_setup,
    f"  SCALY_KERNEL_{symbol}({', '.join([*params, *workspace])});",
    "#endif",
    "}",
  ]


def entry_prologue(fun: ConcreteFunction, sz_w: int, *, casadi: bool, options_count: int = 0) -> list[str]:
  """The pointer entry's signature and status checks."""
  lines = [
    pointer_signature(fun, casadi=casadi, solver_options=bool(options_count)) + " {",
    *(["  (void)iw;", "  (void)mem;"] if casadi else []),
    "  if (!arg || !res) return SCALY_ERR_NULL_ABI;",
    "  if (!w) return SCALY_ERR_NULL_WORK;" if sz_w else "  (void)w;",
  ]
  if options_count:
    lines += [
      "  if (!solver_options) return SCALY_ERR_NULL_INPUT;",
      *(f"  if (!solver_options[{i}]) return SCALY_ERR_NULL_INPUT;" for i in range(options_count)),
    ]
  lines += [f"  if (!arg[{i}]) return SCALY_ERR_NULL_INPUT;" for i, expr in enumerate(fun.inputs) if expr.type.storage_size]
  lines += [f"  if (!res[{i}]) return SCALY_ERR_NULL_RESULT;" for i, expr in enumerate(fun.outputs) if expr.type.storage_size]
  spans = [
    f"    {{(uintptr_t){ptr}[{i}], {size}}},"
    for ptr, leaves in (("arg", fun.inputs), ("res", fun.outputs))
    for i, leaf in enumerate(leaves)
    if (size := leaf.type.storage_size * leaf.type.dtype.itemsize)
  ]
  first_output = 1 + sum(bool(leaf.type.storage_size) for leaf in fun.inputs)
  lines += [
    "#ifdef SCALY_DEBUG_BUFFERS",
    "  const SCALY_BUFFER_RANGE SCALY_RANGES[] = {",
    f"    {{(uintptr_t)w, {sz_w}}},",
    *spans,
    "  };",
    f"  if (!SCALY_BUFFERS_DISJOINT(SCALY_RANGES, {len(spans) + 1}, {first_output})) return SCALY_ERR_OVERLAP;",
    "#endif",
  ]
  return lines


def _render_entry(
  proc: ProgramNode,
  fun: ConcreteFunction,
  *,
  casadi: bool = False,
  dialect: CDialect = "gnu",
  vector_libm: VectorLibm = "none",
  options_count: int = 0,
  entry_setup: Sequence[str] = (),
  external_staging: int = 0,
) -> list[str]:
  """Emit the root kernel and its pointer-array entry, or emit the CasADi byte kernel."""
  param_count = int(proc.attrs["param_count"])
  body = list(proc.args[param_count:])
  sz_w = int(proc.attrs.get("sz_w", 0))  # set by passes/program/pack_workspace.py
  symbol = c_ident(fun.name)
  prologue = entry_prologue(fun, sz_w, casadi=casadi, options_count=options_count)
  if not casadi:
    params = [
      *(f"(const {expr.type.dtype.c_type}*)arg[{i}]" for i, expr in enumerate(fun.inputs)),
      *(f"({expr.type.dtype.c_type}*)res[{i}]" for i, expr in enumerate(fun.outputs)),
      *_native_workspace_args(proc),
    ]
    return [
      *_render_raw_callee(proc, dialect=dialect, vector_libm=vector_libm, name=f"SCALY_KERNEL_{symbol}"),
      "",
      *prologue,
      *entry_setup,
      f"  SCALY_KERNEL_{symbol}({', '.join(params)});",
      "  return SCALY_SUCCESS;",
      "}",
    ]
  ptr_expr = _BytePointers(staging=bool(external_staging))
  helpers, captures = _render_vector_helpers(proc, dialect=dialect, vector_libm=vector_libm, byte_workspace=True)
  lines = [
    *helpers,
    *prologue,
    *_staging_allocation(external_staging),
    *entry_setup,
  ]
  for i, param in enumerate(proc.args[:param_count]):
    const = "const " if i < len(fun.inputs) else ""
    leaf = f"arg[{i}]" if i < len(fun.inputs) else f"res[{i - len(fun.inputs)}]"
    ptr_expr[param.attrs["name"]] = f"(({const}unsigned char*){leaf})"
  offset = 0
  for dtype, count in proc.attrs.get("workspace_layout", ()):
    lines.append(f"  unsigned char* {_workspace_pointer(dtype)} = (unsigned char*)w + {offset};")
    if external_staging:
      lines.append(f"  (void){_workspace_pointer(dtype)};")
    offset += count * dtype.itemsize
  _emit_local_buffers(body, lines, ptr_expr, indent=2)
  _emit_body(body, ptr_expr, lines, indent=2, dialect=dialect, captures=captures)
  lines += [*(["  free(SCALY_EXTERN_ALLOCATION);"] if external_staging else []), "  return SCALY_SUCCESS;", "}"]
  return lines


def _c_reserved_names(prog: ProgramNode) -> NameScope:
  return name_scope(prog)


def _render_raw_callee(
  proc: ProgramNode,
  *,
  dialect: CDialect = "gnu",
  vector_libm: VectorLibm = "none",
  reserved_names: NameScope | None = None,
  byte_workspace: bool = False,
  staging: bool = False,
  name: str | None = None,
) -> list[str]:
  """Render a private procedure with a pointer per leaf and per workspace array.

  Inputs are const-qualified unless they are explicitly inout. In CasADi mode
  the pointers address bytes and loads and stores copy the element representations.

  Callees stay inline unless lowering marks them ``noinline``, which it does for forward-AD helpers;
  see internal/notes/macos_clang_call_miscompile.md.
  """
  param_count = int(proc.attrs["param_count"])
  input_count = int(proc.attrs.get("input_count", 0))
  params = list(proc.args[:param_count])
  body = list(proc.args[param_count:])
  ptr_expr: dict[str, str] = _BytePointers(staging=staging) if byte_workspace else {}
  ptr_expr.update((pp.attrs["name"], c_ident(pp.attrs["name"])) for pp in params)
  restricted = proc.attrs.get("restrict_params", ())
  layout = proc.attrs.get("workspace_layout", ())
  param_decls = ", ".join(
    [
      *(
        f"{'const ' if i < input_count and pp.attrs.get('intent') != 'inout' else ''}"
        f"{'unsigned char' if byte_workspace else pp.dtype.c_type}* {'SCALY_RESTRICT ' if i in restricted else ''}{c_ident(pp.attrs['name'])}"
        for i, pp in enumerate(params)
      ),
      *(["unsigned char* SCALY_EXTERN_STORAGE"] if staging else []),
      *(
        f"{'unsigned char' if byte_workspace else dtype.c_type}* {'SCALY_RESTRICT ' if i in restricted else ''}{_workspace_pointer(dtype)}"
        for i, (dtype, _) in enumerate(layout, start=param_count)
      ),
    ]
  )
  proc_name = proc.attrs["name"]
  noinline = bool(proc.attrs.get("noinline"))
  qualifier = ("static __attribute__((noinline))" if dialect == "gnu" else "static") if noinline else "static inline"
  raw_name = name or f"{c_ident(proc_name)}_raw"
  implementation = (
    (reserved_names if reserved_names is not None else _c_reserved_names(proc)).allocate(f"{raw_name}_impl")
    if noinline and dialect == "c"
    else raw_name
  )
  out, captures = _render_vector_helpers(proc, dialect=dialect, vector_libm=vector_libm, byte_workspace=byte_workspace)
  out += [
    f"{qualifier} void {implementation}({param_decls or 'void'}) {{",
  ]
  nodes = list(walk_program(proc))
  referenced = {n.attrs["buffer"] for n in nodes if n.op == ProgramOp.VIEW}
  referenced.update(a.attrs["name"] for n in nodes if n.op == ProgramOp.CALL for a in n.args if a.op == ProgramOp.BUFFER)
  out.extend(f"  (void){ptr_expr[pp.attrs['name']]};" for pp in params if pp.attrs["name"] not in referenced)
  if staging:
    out.append("  (void)SCALY_EXTERN_STORAGE;")
    out.extend(f"  (void){_workspace_pointer(dtype)};" for dtype, _ in proc.attrs.get("workspace_layout", ()))
  _emit_local_buffers(body, out, ptr_expr, indent=2)
  _emit_body(body, ptr_expr, out, indent=2, dialect=dialect, captures=captures)
  out.append("}")
  if implementation != raw_name:
    out.append(f"static void (*volatile {raw_name})({param_decls}) = {implementation};")
  return out


class _BytePointers(dict[str, str]):
  """Buffer expressions for a CasADi procedure. Every array is addressed as bytes."""

  def __init__(self, *, staging: bool = False) -> None:
    super().__init__()
    self.staging = staging


def _workspace_pointer(dtype: DType) -> str:
  return f"SCALY_W_{WORKSPACE_MEMBERS[dtype]}"


def _advance(pointer: str, offset: str | int, dtype: DType, byte_workspace: bool) -> str:
  if str(offset) == "0":
    return pointer
  return f"({pointer} + ({offset}) * sizeof({dtype.c_type}))" if byte_workspace else f"({pointer} + {offset})"


def _byte_accessors() -> list[str]:
  return [
    "#include <string.h>",
    "#if defined(__GNUC__)",
    "#define SCALY_BYTE_INLINE static inline __attribute__((unused))",
    "#else",
    "#define SCALY_BYTE_INLINE static inline",
    "#endif",
    *(
      line
      for dtype in WORKSPACE_MEMBERS
      for line in (
        f"SCALY_BYTE_INLINE {dtype.c_type} SCALY_LOAD_{dtype.name}(const unsigned char* p) {{",
        f"  {dtype.c_type} value;",
        "  memcpy(&value, p, sizeof value);",
        "  return value;",
        "}",
        f"SCALY_BYTE_INLINE void SCALY_STORE_{dtype.name}(unsigned char* p, {dtype.c_type} value) {{",
        "  memcpy(p, &value, sizeof value);",
        "}",
      )
    ),
    "#undef SCALY_BYTE_INLINE",
  ]


def _emit_local_buffers(body: list[ProgramNode], lines: list[str], ptr_expr: dict[str, str], indent: int) -> None:
  pad = " " * indent
  byte_workspace = isinstance(ptr_expr, _BytePointers)
  seen: set[str] = set()
  for stmt in body:
    if stmt.op != ProgramOp.BUFFER or stmt.attrs["name"] in seen:
      continue
    seen.add(stmt.attrs["name"])
    name = c_ident(stmt.attrs["name"])
    size = 1
    for d in stmt.attrs["shape"]:
      size *= int(d)
    size = size or 1
    kind = "unsigned char" if byte_workspace else stmt.dtype.c_type
    if byte_workspace:
      ptr_expr[stmt.attrs["name"]] = name
    if stmt.attrs.get("address_space") == "constant" and "values" in stmt.attrs:
      fmt = (lambda v: _c_int(int(v))) if stmt.dtype.is_integer or stmt.dtype.is_bool else (lambda v: _c_float(v, stmt.dtype))
      values = ", ".join(fmt(v) for v in stmt.attrs["values"])
      lines.append(f"{pad}static const {stmt.dtype.c_type} {name}[{size}] = {{{values}}};")
      if byte_workspace:
        ptr_expr[stmt.attrs["name"]] = f"((const unsigned char*){name})"
    elif "workspace_offset" in stmt.attrs:
      offset = int(stmt.attrs["workspace_offset"])
      window = _advance(_workspace_pointer(stmt.dtype), offset, stmt.dtype, byte_workspace)
      lines.append(f"{pad}{kind}* {name} = {window};")
    else:
      lines.append(f"{pad}{stmt.dtype.c_type} {name}[{size}];")
      if byte_workspace:
        ptr_expr[stmt.attrs["name"]] = f"((unsigned char*){name})"


def _has_integer_data(body: list[ProgramNode]) -> bool:
  """Detect signed data without visiting address and range expressions."""
  pending = list(body)
  seen: set[ProgramNode] = set()
  while pending:
    node = pending.pop()
    if node in seen or node.op in (ProgramOp.VIEW, ProgramOp.RANGE):
      continue
    seen.add(node)
    if node.op == ProgramOp.LOAD and node.args[0].attrs.get("index_table") or node.op == ProgramOp.CAST and node.attrs.get("index_table"):
      continue
    if node.dtype.is_integer and not node.dtype.is_unsigned and node.op in (ProgramOp.CAST, ProgramOp.SELECT, ProgramOp.LOAD):
      return True
    pending.extend(node.args)
  return False


def _emit_body(
  body: list[ProgramNode],
  ptr_expr: dict[str, str],
  lines: list[str],
  indent: int,
  *,
  dialect: CDialect = "gnu",
  integer_data: bool | None = None,
  captures: Mapping[ProgramNode, LaneCaptures],
) -> None:
  """Render Program statements in order. ``captures`` holds each lane helper call's arguments."""
  if integer_data is None:
    integer_data = _has_integer_data(body)
  for stmt in body:
    if stmt.op == ProgramOp.BUFFER:
      continue
    _emit_statement(
      stmt,
      ptr_expr,
      lines,
      indent,
      dialect=dialect,
      integer_data=integer_data,
      captures=captures,
    )


def _emit_statement(
  stmt: ProgramNode,
  ptr_expr: dict[str, str],
  lines: list[str],
  indent: int,
  *,
  dialect: CDialect = "gnu",
  integer_data: bool,
  captures: Mapping[ProgramNode, LaneCaptures],
) -> None:
  pad = " " * indent
  byte_workspace = isinstance(ptr_expr, _BytePointers)
  if stmt.op == ProgramOp.BLOCK:
    _emit_body(
      list(stmt.args),
      ptr_expr,
      lines,
      indent,
      dialect=dialect,
      integer_data=integer_data,
      captures=captures,
    )
  elif stmt.op == ProgramOp.FOR and "vector_helper" in stmt.attrs:
    # A helper nested in another helper's scalar body was rewritten with that body, so it is read here.
    _emit_vector_calls(stmt, captures.get(stmt) or lane_captures(list(walk_program(stmt))), ptr_expr, lines, indent)
  elif stmt.op == ProgramOp.FOR:
    rng = stmt.args[0]
    if stmt.attrs.get("zero_fill"):
      assert len(stmt.args) == 2 and stmt.args[1].op == ProgramOp.STORE
      assert stmt.args[1].args[1].op in (ProgramOp.CONST_INT, ProgramOp.CONST_FLOAT) and stmt.args[1].args[1].attrs["value"] == 0
      target = _emit_view(stmt.args[1].args[0], ptr_expr, {rng.attrs["name"]: "0"})
      count = _emit_scalar(rng.args[1], ptr_expr)
      lines.append(f"{pad}memset({'' if byte_workspace else '&'}{target}, 0, {count} * sizeof({stmt.args[1].dtype.c_type}));")
      return
    name = c_ident(rng.attrs["name"])
    start = _emit_scalar(rng.args[0], ptr_expr, index=True)
    stop = _emit_scalar(rng.args[1], ptr_expr, index=True)
    step = _emit_scalar(rng.args[2], ptr_expr, index=True)
    incr = f"++{name}" if step == "1" else f"{name} += {step}"
    if stmt.attrs.get("exit_var"):
      lines.append(f"{pad}long long {name} = {start};")
    declaration = "" if stmt.attrs.get("exit_var") else "long long "
    hints = []
    if stmt.attrs.get("extrema_vector"):
      hints.extend(("vectorize(enable)", "interleave_count(2)"))
    if stmt.attrs.get("extrema_no_unroll"):
      hints.append("unroll(disable)")
    if count := stmt.attrs.get("unroll_count"):
      hints.append(f"unroll_count({count})")
    if hints:
      lines.extend(("#if defined(__clang__)", "#pragma clang loop " + " ".join(hints), "#endif"))
    lines.append(f"{pad}for ({declaration}{name} = {start}; {name} < {stop}; {incr}) {{")
    _emit_body(
      list(stmt.args[1:]),
      ptr_expr,
      lines,
      indent + 2,
      dialect=dialect,
      integer_data=integer_data,
      captures=captures,
    )
    lines.append(f"{pad}}}")
  elif stmt.op == ProgramOp.IF:
    test = _emit_scalar(stmt.args[0], ptr_expr)
    if stmt.attrs.get("unlikely"):
      test = f"SCALY_UNLIKELY({test})"
    lines.append(f"{pad}if ({test}) {{")
    _emit_body(list(stmt.args[1].args), ptr_expr, lines, indent + 2, dialect=dialect, integer_data=integer_data, captures=captures)
    if stmt.args[2].args:
      lines.append(f"{pad}}} else {{")
      _emit_body(list(stmt.args[2].args), ptr_expr, lines, indent + 2, dialect=dialect, integer_data=integer_data, captures=captures)
    lines.append(f"{pad}}}")
  elif stmt.op == ProgramOp.BREAK_IF:
    lines.append(f"{pad}if ({_emit_scalar(stmt.args[0], ptr_expr)}) break;")
  elif stmt.op == ProgramOp.STORE:
    target = _emit_view(stmt.args[0], ptr_expr)
    if byte_workspace:
      value = _emit_scalar(stmt.args[1], ptr_expr)
      lines.append(f"{pad}SCALY_STORE_{stmt.dtype.name}({target}, {value});")
    else:
      _emit_assignment(target, [stmt.args[1]], ptr_expr, lines, indent)
  elif stmt.op == ProgramOp.STORE_PAIR:
    view = stmt.args[0]
    ptr = ptr_expr.get(view.attrs["buffer"], c_ident(view.attrs["buffer"]))
    index = _emit_scalar(view.args[0], ptr_expr, index=True)
    if byte_workspace:
      for offset, value in enumerate(stmt.args[1:]):
        target = _advance(ptr, f"({index}) + {offset}", stmt.dtype, True)
        lines.append(f"{pad}SCALY_STORE_{stmt.dtype.name}({target}, {_emit_scalar(value, ptr_expr)});")
    elif dialect == "c":
      for offset, value in enumerate(stmt.args[1:]):
        _emit_assignment(f"{ptr}[({index}) + {offset}]", [value], ptr_expr, lines, indent)
    else:
      target = f"*(double2*)({ptr}{f' + {index}' if index != '0' else ''})"
      _emit_assignment(target, list(stmt.args[1:]), ptr_expr, lines, indent)
  elif stmt.op == ProgramOp.ASSIGN:
    declaration = f"{stmt.dtype.c_type} " if stmt.attrs.get("declare") else ""
    _emit_assignment(c_ident(stmt.attrs["target"]), [stmt.args[0]], ptr_expr, lines, indent, declaration, index=not integer_data)
  elif stmt.op == ProgramOp.CALL:
    n_in, n_out = int(stmt.attrs["n_in"]), int(stmt.attrs["n_out"])
    ptrs = [_emit_call_arg(a, ptr_expr) for a in stmt.args[: n_in + n_out]]
    if isinstance(ptr_expr, _BytePointers) and stmt.attrs.get("external"):
      ptrs.append("SCALY_EXTERN_STORAGE")
      lines.append(f"{pad}SCALY_EXTERN_{stmt.attrs['callee']}({', '.join(ptrs)});")
      return
    if isinstance(ptr_expr, _BytePointers) and ptr_expr.staging:
      ptrs.append("SCALY_EXTERN_STORAGE")
    offsets = stmt.attrs.get("workspace_offsets", ())
    ptrs.extend(_advance(_workspace_pointer(dtype), offset, dtype, byte_workspace) for dtype, offset in offsets)
    if stmt.attrs.get("external") and not offsets and not stmt.attrs.get("typed_extern_workspace"):
      ptrs.append("NULL")
    symbol = stmt.attrs["callee"] if stmt.attrs.get("external") else f"{c_ident(stmt.attrs['callee'])}_raw"
    lines.append(f"{pad}{symbol}({', '.join(ptrs)});")
  elif stmt.op == ProgramOp.PRINT:
    pieces = [piece.replace("%", "%%") for piece in stmt.attrs["pieces"]]
    fmt = pieces[0] + "".join(_PRINTF[a.dtype.name][0] + piece for a, piece in zip(stmt.args, pieces[1:], strict=True))
    values = [_PRINTF[a.dtype.name][1].format(_emit_scalar(a, ptr_expr)) for a in stmt.args]
    lines.append(f"{pad}SCALY_PRINTF({', '.join([_c_string(fmt), *values])});")
  else:
    raise LoweringError(f"Program IR C renderer: statement op {stmt.op} not yet handled")


def _emit_assignment(
  target: str,
  values: list[ProgramNode],
  ptr_expr: dict[str, str],
  lines: list[str],
  indent: int,
  declaration: str = "",
  *,
  index: bool = False,
) -> None:
  """Render one scalar or paired assignment."""
  pad = " " * indent
  parts = [_emit_scalar(value, ptr_expr, index=index) for value in values]
  rhs = parts[0] if len(parts) == 1 else f"(double2){{{', '.join(parts)}}}"
  lines.append(f"{pad}{declaration}{target} = {rhs};")


def _emit_call_arg(node: ProgramNode, ptr_expr: dict[str, str]) -> str:
  """A CALL argument is a whole BUFFER (its pointer) or a VIEW (pointer + offset)."""
  if node.op == ProgramOp.BUFFER:
    return ptr_expr.get(node.attrs["name"], c_ident(node.attrs["name"]))
  if node.op == ProgramOp.VIEW:
    ptr = ptr_expr.get(node.attrs["buffer"], c_ident(node.attrs["buffer"]))
    idx = _emit_scalar(node.args[0], ptr_expr, index=True)
    return _advance(ptr, idx, node.dtype, isinstance(ptr_expr, _BytePointers))
  raise LoweringError(f"unsupported CALL arg op {node.op}")


def _emit_view(view: ProgramNode, ptr_expr: dict[str, str], var_expr: dict[str, str] | None = None) -> str:
  if view.op != ProgramOp.VIEW:
    raise LoweringError(f"expected a VIEW, got {view.op}")
  ptr = ptr_expr.get(view.attrs["buffer"], c_ident(view.attrs["buffer"]))
  idx = _emit_scalar(view.args[0], ptr_expr, var_expr, index=True)
  if isinstance(ptr_expr, _BytePointers):
    return _advance(ptr, idx, view.dtype, True)
  return f"{ptr}[{idx}]"


def _c_string(text: str) -> str:
  """A C string literal holding ``text`` as UTF-8. ``?`` is escaped so no trigraph forms under ``-std=c11``."""
  out = []
  for byte in text.encode():
    if chr(byte) in '"\\?':
      out.append("\\" + chr(byte))
    elif byte == 10:
      out.append("\\n")
    elif 32 <= byte < 127:
      out.append(chr(byte))
    else:
      out.append(f"\\{byte:03o}")
  return '"' + "".join(out) + '"'


def _c_int(value: int) -> str:
  return "(-9223372036854775807LL - 1)" if value == -(1 << 63) else str(value)


def _c_float(value: float, dtype: DType) -> str:
  if dtype == dtypes.float32:
    value = np.asarray(value).astype(np.float32).item()
    if not math.isfinite(value):
      return f"((float){'-INFINITY' if value < 0 else 'INFINITY' if math.isinf(value) else 'NAN'})"
    text = f"{value:.9g}"
    return text + ("" if "." in text or "e" in text else ".0") + "f"
  if math.isnan(value):
    return "((double)NAN)"
  if math.isinf(value):
    return "((double)(-INFINITY))" if value < 0 else "((double)INFINITY)"
  return "-0.0" if value == 0 and math.copysign(1, value) < 0 else f"{value:.17g}"


def _emit_scalar(n: ProgramNode, ptr_expr: dict[str, str], var_expr: dict[str, str] | None = None, *, index: bool = False) -> str:
  """Render a prepared scalar tree bottom up."""
  text: dict[int, str] = {}
  stack = [(n, False)]
  while stack:
    node, ready = stack.pop()
    if id(node) in text:
      continue
    op = node.op
    if not ready and op not in {ProgramOp.LOAD, ProgramOp.CONST_INT, ProgramOp.CONST_FLOAT, ProgramOp.VAR}:
      stack.append((node, True))
      stack.extend((a, False) for a in reversed(node.args) if id(a) not in text)
      continue
    args = [text[id(a)] for a in node.args] if ready else []
    if op == ProgramOp.CONST_INT:
      s = _c_int(node.attrs["value"])
    elif op == ProgramOp.CONST_FLOAT:
      value = node.attrs["value"]
      s = _c_float(value, node.dtype)
      if math.isfinite(value) and "." not in s and "e" not in s:
        s += ".0"
    elif op == ProgramOp.VAR:
      s = (var_expr or {}).get(node.attrs["name"], c_ident(node.attrs["name"]))
    elif op == ProgramOp.LOAD:
      s = (var_expr or {}).get(f"@load{id(node)}")
      if s is None:
        s = _emit_view(node.args[0], ptr_expr, var_expr)
        if isinstance(ptr_expr, _BytePointers):
          s = f"SCALY_LOAD_{node.dtype.name}({s})"
    elif not index and node.dtype.is_integer and not node.dtype.is_unsigned and op in SIGNED_WRAP_OPS:
      # Compiler indices are bounded by static shapes. User arithmetic wraps before every use,
      # including a comparison or another operation without an intervening store.
      unsigned = [f"((uint{node.dtype.bits}_t)({a}))" for a in args]
      value = f"0 - {unsigned[0]}" if op == ProgramOp.NEG else f"{unsigned[0]} {_BIN_SYM[op]} {unsigned[1]}"
      s = f"(({node.dtype.c_type})({value}))"
    elif op in _PREFIX:
      s = f"({_PREFIX[op]}{args[0]})"
    elif op in _INTEGER_C and node.dtype.is_integer:
      s = _INTEGER_C[op].format(*args, type=node.dtype.c_type)
    elif op in _TEMPLATE_C:
      s = _TEMPLATE_C[op].format(*args, type=node.dtype.c_type)
    elif node.attrs.get("bitwise"):
      s = f"({args[0]} {'&' if op == ProgramOp.AND else '|'} {args[1]})"
    elif op in _BIN_SYM:
      s = f"({args[0]} {_BIN_SYM[op]} {args[1]})"
    elif op in _UNARY_C:
      s = f"{_UNARY_C[op]}{'f' if node.dtype == dtypes.float32 else ''}({args[0]})"
    elif op in _BINARY_C:
      name = f"scaly_ieee_{_IEEE_EXTREMA[op]}" if node.attrs.get("ieee_extrema") else _BINARY_C[op]
      s = f"{name}{'f' if node.dtype == dtypes.float32 else ''}({args[0]}, {args[1]})"
    elif op == ProgramOp.BIT_SELECT:
      zero = "0.0f" if node.dtype.bits == 32 else "0.0"
      word = _emit_scalar(node.args[0], ptr_expr, var_expr, index=True)
      bit = _emit_scalar(node.args[1], ptr_expr, var_expr, index=True)
      s = f"(((((int64_t)({word})) >> ({bit})) & 1) ? {args[2]} : {zero})"
    else:
      raise LoweringError(f"Program IR C renderer: scalar op {op} not yet handled")
    text[id(node)] = s
  return text[id(n)]


def _lane_defines(nodes: list[ProgramNode], *, dialect: CDialect, vector_libm: VectorLibm = "none") -> list[str]:
  ranges = [n for n in nodes if n.op == ProgramOp.RANGE and "vector_width" in n.attrs]
  if not ranges:
    return []
  vector_width = ranges[0].attrs["vector_width"]
  lines = (
    [f"#define SCALY_VECTOR_WIDTH {vector_width}"]
    if vector_width != "auto"
    else [
      "#ifndef SCALY_VECTOR_WIDTH",
      "#if defined(__AVX512F__)",
      "#define SCALY_VECTOR_WIDTH 8",
      "#elif defined(__AVX__) || (defined(__ARM_FEATURE_SVE_BITS) && __ARM_FEATURE_SVE_BITS >= 256)",
      "#define SCALY_VECTOR_WIDTH 4",
      "#elif defined(__SSE2__) || defined(__aarch64__)",
      "#define SCALY_VECTOR_WIDTH 2",
      "#else",
      "#define SCALY_VECTOR_WIDTH 1",
      "#endif",
      "#endif",
      "#if SCALY_VECTOR_WIDTH != 1 && SCALY_VECTOR_WIDTH != 2 && SCALY_VECTOR_WIDTH != 4 && SCALY_VECTOR_WIDTH != 8",
      '#error "SCALY_VECTOR_WIDTH must be 1, 2, 4 or 8"',
      "#endif",
    ]
  )
  lines += [
    "#if defined(__AVX512F__)",
    "#define SCALY_REGISTER_SLOTS 256",
    "#elif defined(__AVX__) || defined(__aarch64__)",
    "#define SCALY_REGISTER_SLOTS 64",
    "#elif defined(__SSE2__)",
    "#define SCALY_REGISTER_SLOTS 32",
    "#else",
    "#define SCALY_REGISTER_SLOTS 16",
    "#endif",
  ]
  # The operations in each lane vector type's helper bodies, with whether each is floating.
  helper_ops: dict[str, set[tuple[ProgramOp, bool]]] = defaultdict(set)
  helper_extrema: dict[str, set[ProgramOp]] = defaultdict(set)
  if dialect == "gnu":
    for n in nodes:
      if n.op == ProgramOp.FOR and "vector_helper" in n.attrs:
        vec = n.args[1].args[0].attrs["lane_vector"]
        for m in walk_program(n.args[1]):
          if m.attrs.get("ieee_extrema"):
            helper_extrema[vec].add(m.op)
          else:
            helper_ops[vec].add((m.op, m.dtype.is_floating))
  for width, rng in {rng.attrs["lane_width"]: rng for rng in ranges}.items():
    caps = rng.attrs["lane_caps"]
    cap = f"(SCALY_REGISTER_SLOTS == 256 ? {caps[3]} : SCALY_REGISTER_SLOTS == 64 ? {caps[2]} : SCALY_REGISTER_SLOTS == 32 ? {caps[1]} : {caps[0]})"
    lines.append(f"#define {width} (SCALY_VECTOR_WIDTH < {cap} ? SCALY_VECTOR_WIDTH : {cap})")
    if dialect == "gnu":
      # Values and parameters use the natural type: aarch64 GCC 13.1 and 14 to 16.1 crash on a by-value
      # parameter whose vector type carries both ``aligned`` and ``may_alias``. ``_mem`` is the
      # under-aligned aliasing view for loads and stores through scalar buffers.
      vec = rng.attrs["lane_vector"]
      dtype = rng.attrs["lane_dtype"]
      scalar, size = dtype.c_type, dtype.itemsize
      lines.append(f"typedef {scalar} {vec} __attribute__((vector_size({size} * {width})));")
      lines.append(f"typedef {vec} {vec}_mem __attribute__((aligned({size}), may_alias));")
      # One store per width: the full chunk is one vector store, the tail copies only its valid lanes.
      lines += [
        f"static inline __attribute__((always_inline, unused)) void {vec}_st({scalar}* p, {vec} v, long long n) {{",
        f"  if (n == {width}) *({vec}_mem*)p = v;",
        "  else for (long long i = 0; i < n; ++i) p[i] = v[i];",
        "}",
      ]
      ops = helper_ops[vec]
      if any(op == ProgramOp.BIT_SELECT or op == ProgramOp.SELECT and floating for op, floating in ops):
        lines.append(f"typedef int{dtype.bits}_t {vec}_i{dtype.bits} __attribute__((vector_size({size} * {width})));")
      operations = {op for op, floating in ops if op in _UNARY_C or op in _VECTOR_BINARY and floating}
      math = [line for op in sorted(operations) for line in _vector_math(vec, vec, width, op, vector_libm, dtype)]
      if math and vector_libm == "glibc":
        # The wrappers declare the libmvec symbols; a C++ build must see them with C linkage.
        math = ["#ifdef __cplusplus", 'extern "C" {', "#endif", *math, "#ifdef __cplusplus", "}", "#endif"]
      lines += math
      for op in sorted(helper_extrema[vec]):
        lines += _ieee_extremum(f"{vec}_ieee_{_IEEE_EXTREMA[op]}", vec, op, dtype.bits, width)
  return lines


def _vector_width(stmt: ProgramNode) -> str:
  return stmt.args[1].args[0].attrs["lane_width"]


def _emit_vector_calls(stmt: ProgramNode, captures: LaneCaptures, ptr_expr: dict[str, str], lines: list[str], indent: int) -> None:
  pad = " " * indent
  helper = stmt.attrs["vector_helper"]
  outer = c_ident(stmt.args[0].attrs["name"])
  count, width = stmt.attrs["vector_count"], _vector_width(stmt)
  buffers, variables, accumulators = captures
  args = [
    f"{'(unsigned char*)' if isinstance(ptr_expr, _BytePointers) else ''}&{c_ident(n.attrs['buffer'])}"
    if n.attrs["buffer"] in accumulators
    else ptr_expr.get(n.attrs["buffer"], c_ident(n.attrs["buffer"]))
    for n in buffers
  ]
  args += [c_ident(n.attrs["name"]) for n in variables]
  suffix = ", " + ", ".join(args) if args else ""
  if stmt.attrs.get("demanded_vector"):
    limit = _emit_scalar(stmt.args[0].args[1], ptr_expr, index=True)
    remainder = f"({limit} % {width})"
    lines += [
      f"{pad}for (long long {outer} = 0; {outer} <= {limit} - {width}; {outer} += {width}) {{",
      f"{pad}  {helper}({outer}, {width}{suffix});",
      f"{pad}}}",
      f"{pad}if ({remainder}) {helper}({limit} - {remainder}, {remainder}{suffix});",
    ]
    return
  if stmt.attrs.get("vector_single"):
    lines.append(f"{pad}{helper}(0, {count}{suffix});")
    return
  lines += [
    f"{pad}for (long long {outer} = 0; {outer} <= {count} - {width}; {outer} += {width}) {{",
    f"{pad}  {helper}({outer}, {width}{suffix});",
    f"{pad}}}",
    f"#if ({count} % {width}) != 0",
    f"{pad}{helper}({count} - {count} % {width}, {count} % {width}{suffix});",
    "#endif",
  ]


def _render_vector_helpers(
  proc: ProgramNode, *, dialect: CDialect, vector_libm: VectorLibm, byte_workspace: bool = False
) -> tuple[list[str], dict[ProgramNode, LaneCaptures]]:
  """Render ``proc``'s lane helpers, and return each helper call's captures for ``_emit_body``."""
  lines: list[str] = []
  captures: dict[ProgramNode, LaneCaptures] = {}
  for stmt in reversed(list(walk_program(proc))):
    if stmt.op != ProgramOp.FOR or "vector_helper" not in stmt.attrs:
      continue
    helper = stmt.attrs["vector_helper"]
    vector = stmt.args[1]
    nodes = list(walk_program(stmt))
    scope = NameScope(c_ident(n.attrs[key]) for n in nodes for key in ("name", "buffer", "target") if key in n.attrs)
    valid, start, lane = scope.allocate("n"), scope.allocate("i"), scope.allocate("k")
    body = list(vector.args[1:])
    for name, short in ((stmt.args[0].attrs["name"], start), (vector.args[0].attrs["name"], lane)):
      body = [substitute_var(n, name, p.var(short)) for n in body]
    width, vec = _vector_width(stmt), vector.args[0].attrs["lane_vector"]
    captures[stmt] = buffers, variables, accumulators = lane_captures(nodes)
    writes = buffer_refs(stmt).writes | accumulators.keys()
    if accumulators:
      patterns = [
        Pattern(ProgramOp.VAR, lambda n: n.attrs["name"] in accumulators, lambda n: p.load(accumulators[n.attrs["name"]])),
        Pattern(
          ProgramOp.ASSIGN,
          lambda n: bool(n.attrs.get("ordered_reduction")) and n.attrs["target"] in accumulators,
          lambda n: ProgramNode(ProgramOp.STORE, (accumulators[n.attrs["target"]], n.args[0]), {"ordered_reduction": True}, dtype=n.dtype),
        ),
      ]
      body = [rewrite(n, patterns, rebuild=rebuild_program, fixpoint=False) for n in body]
    restricted = dict(proc.attrs.get("restrict_captures", ())).get(helper, ())
    params = [f"long long {start}", f"long long {valid}"]
    params += [
      f"{'const ' if n.attrs['buffer'] not in writes else ''}{'unsigned char' if byte_workspace else n.dtype.c_type}* "
      f"{'SCALY_RESTRICT ' if n.attrs['buffer'] in restricted else ''}{c_ident(n.attrs['buffer'])}"
      for n in buffers
    ]
    params += [f"{n.dtype.c_type} {c_ident(n.attrs['name'])}" for n in variables]
    qualifier = "static inline __attribute__((always_inline))" if dialect == "gnu" else "static inline"
    lines.append(f"{qualifier} void {helper}({', '.join(params)}) {{")
    # Range bounds hold no BUFFER, so these are the vector body's declarations in walk order.
    local_buffers = [n for n in reversed(nodes) if n.op == ProgramOp.BUFFER]
    ptr_expr = _BytePointers() if byte_workspace else {}
    _emit_local_buffers(local_buffers, lines, ptr_expr, 2)
    if dialect == "c" or byte_workspace:
      lines.append(f"  for (long long {lane} = 0; {lane} < {valid}; ++{lane}) {{")
      _emit_body(body, ptr_expr, lines, 4, dialect="c", captures={})
      lines.append("  }")
    else:
      _emit_vector_body(body, vec, start, lane, width, lines, scope, valid, vector.args[0].attrs["lane_dtype"])
    lines.append("}")
  return lines, captures


def _vector_math(helper: str, vec: str, width: str, op: ProgramOp, vector_libm: VectorLibm, dtype: DType) -> list[str]:
  name = _UNARY_C.get(op, _VECTOR_BINARY.get(op, ""))
  function = _UNARY_C.get(op, _BINARY_C.get(op, "")) + ("f" if dtype.bits == 32 else "")
  binary = op in _VECTOR_BINARY
  params = f"{vec} x, {vec} y" if binary else f"{vec} x"
  args = "x[i], y[i]" if binary else "x[i]"
  lines = [f"static inline __attribute__((always_inline)) {vec} {helper}_{name}({params}) {{"]
  glibc = (
    dtype.bits == 64
    and vector_libm == "glibc"
    and op in {ProgramOp.SIN, ProgramOp.COS, ProgramOp.TAN, ProgramOp.EXP, ProgramOp.LOG, ProgramOp.POW, ProgramOp.TANH}
  )
  if glibc:
    lines += [
      f"#if {width} > 1",
      "#if !defined(__x86_64__) || !defined(__GLIBC__)",
      '#error "vector_libm=glibc requires x86-64 glibc and -lmvec"',
      "#endif",
    ]
    if op == ProgramOp.TANH:
      lines += ["#if !__GLIBC_PREREQ(2, 35)", '#error "vector_libm=glibc tanh requires glibc >= 2.35 and -lmvec"', "#endif"]
    for index, (w, abi, feature) in enumerate(((8, "e", "__AVX512F__"), (4, "d", "__AVX__"), (2, "b", "__SSE2__"))):
      symbol = f"_ZGV{abi}N{w}{'vv' if binary else 'v'}_{function}"
      lines += [
        f"#{'if' if index == 0 else 'elif'} {width} == {w}",
        f"#ifndef {feature}",
        f'#error "vector_libm=glibc width {w} requires {feature} and -lmvec"',
        "#endif",
        f"  extern {vec} {symbol}({vec}{', ' + vec if binary else ''});",
        f"  return {symbol}(x{', y' if binary else ''});",
      ]
    lines += ["#endif", "#else"]
  scalar = f"{function}({args})"
  lines += [f"  {vec} result;", f"  for (int i = 0; i < {width}; ++i) result[i] = {scalar};", "  return result;"]
  if glibc:
    lines.append("#endif")
  lines.append("}")
  return lines


def _emit_vector_body(
  body: list[ProgramNode], vec: str, start: str, lane: str, width: str, lines: list[str], scope: NameScope, valid_count: str, dtype: DType
) -> None:
  vector_vars: set[str] = set()
  integer_data = _has_integer_data(body)
  # A loop can update each lane differently even when the initial value is uniform.
  lane_updates = {
    n.attrs["target"] for n in walk_program(p.block(*body)) if n.op == ProgramOp.ASSIGN and not n.dtype.is_floating and not n.attrs.get("declare")
  }
  lane_vars: dict[str, str] = {}
  per_lane = {lane}
  clamp = p.add(p.var(start), p.var(lane))
  # The first lane is always valid, so the vector access starts at the chunk's start, unclamped.
  unclamped = [Pattern(ProgramOp.MINIMUM, lambda n: n.args[0] is clamp, lambda _n: p.var(start))]

  def varies(node: ProgramNode) -> bool:
    return any(n.op == ProgramOp.VAR and n.attrs["name"] in per_lane for n in walk_program(node))

  def first_lane() -> dict[str, str]:
    return {**{key: value.replace(f"[{lane}]", "[0]") for key, value in lane_vars.items()}, lane: "0"}

  def expression(root: ProgramNode) -> str:
    text: dict[ProgramNode, str] = {}
    lane_bits: dict[str, str] = {}
    lane_hits: dict[tuple[str, str], str] = {}
    stack = [(root, False)]
    while stack:
      node, ready = stack.pop()
      if node in text:
        continue
      if not ready and node.op == ProgramOp.BIT_SELECT:
        # Only the value is a vector; the word and the bit are integer lane arrays or scalars.
        stack.append((node, True))
        stack.append((node.args[2], False))
        continue
      operands = node.args
      if node.op == ProgramOp.SELECT and (operands[0].op not in _VECTOR_COMPARE or operands[0].args[0].dtype != dtype):
        operands = operands[1:]
      if not ready and node.op not in (ProgramOp.LOAD, ProgramOp.VAR, ProgramOp.CONST_FLOAT, ProgramOp.CONST_INT):
        stack.append((node, True))
        stack.extend((a, False) for a in reversed(operands))
        continue
      if node.op == ProgramOp.BIT_SELECT:
        word_node, bit_node, value_node = node.args
        # A word that is the same in every lane, as pack_masks emits it, is read once and broadcast.
        uniform = not varies(word_node)
        word_text = _emit_scalar(word_node, {}, first_lane() if uniform else lane_vars, index=True)
        bit_text = _emit_scalar(bit_node, {}, lane_vars, index=True)
        if dtype.bits == 32:
          hit = scope.allocate("kh")
          lines.append(f"  {vec}_i{dtype.bits} {hit};")
          lines.append(
            f"  for (int {lane} = 0; {lane} < {width}; ++{lane}) {hit}[{lane}] = -(int32_t)((((uint64_t)({word_text})) >> ({bit_text})) & 1);"
          )
          text[node] = f"(({vec})((({vec}_i{dtype.bits}){text[value_node]}) & {hit}))"
          continue
        if bit_text not in lane_bits:
          lane_bits[bit_text] = scope.allocate("kb")
          lines.append(f"  {vec}_i{dtype.bits} {lane_bits[bit_text]};")
          lines.append(f"  for (int {lane} = 0; {lane} < {width}; ++{lane}) {lane_bits[bit_text]}[{lane}] = {bit_text};")
        if (word_text, bit_text) not in lane_hits:
          word, hit = scope.allocate("kw"), scope.allocate("kh")
          lane_hits[word_text, bit_text] = hit
          if uniform:
            lines.append(f"  {vec}_i{dtype.bits} {word} = ({vec}_i{dtype.bits}){{}} + (int{dtype.bits}_t)({word_text});")
          else:
            lines.append(f"  {vec}_i{dtype.bits} {word};")
            lines.append(f"  for (int {lane} = 0; {lane} < {width}; ++{lane}) {word}[{lane}] = (int{dtype.bits}_t)({word_text});")
          lines.append(f"  {vec}_i{dtype.bits} {hit} = (({word} >> {lane_bits[bit_text]}) & 1) == 1;")
        text[node] = f"(({vec})((({vec}_i{dtype.bits}){text[value_node]}) & {lane_hits[word_text, bit_text]}))"
        continue
      args = [text[a] for a in operands] if ready else []
      if node.op == ProgramOp.LOAD:
        name = scope.allocate("l", suffixes=("s",))
        view = node.args[0]
        if view.attrs.get("lane_stride") == 1:
          first = _emit_view(rewrite(view, unclamped, rebuild=rebuild_program, fixpoint=False), {}, first_lane())
          if view.attrs.get("lane_local"):
            lines.append(f"  {vec} {name} = *(const {vec}_mem*)(&{first});")
          else:
            lines.append(f"  {vec} {name};")
            lines.append(f"  if ({valid_count} == {width}) {name} = *(const {vec}_mem*)(&{first});")
            lines.append(f"  else for (long long {lane} = 0; {lane} < {width}; ++{lane}) {name}[{lane}] = {_emit_view(view, {}, lane_vars)};")
        elif not varies(view):
          # Subtracting +0.0 is exact for every value, so the compiler folds it to a plain broadcast; adding 0.0 is not.
          lines.append(f"  {vec} {name} = ({dtype.c_type}){_emit_view(view, {}, first_lane())} - ({vec}){{}};")
        else:
          lines.append(f"  {dtype.c_type} {name}s[{width}];")
          lines.append(f"  for (long long {lane} = 0; {lane} < {width}; ++{lane}) {name}s[{lane}] = {_emit_view(view, {}, lane_vars)};")
          lines.append(f"  {vec} {name} = *(const {vec}_mem*){name}s;")
        value = name
      elif node.op == ProgramOp.VAR and node.attrs["name"] in vector_vars:
        value = c_ident(node.attrs["name"])
      elif node.op in (ProgramOp.VAR, ProgramOp.CONST_FLOAT, ProgramOp.CONST_INT):
        value = scope.allocate("b")
        lines.append(f"  {vec} {value};")
        lines.append(f"  for (int {lane} = 0; {lane} < {width}; ++{lane}) {value}[{lane}] = {_emit_scalar(node, {})};")
      elif node.op == ProgramOp.NEG:
        value = f"(-{args[0]})"
      elif node.op == ProgramOp.SELECT:
        mask_type, mask = f"{vec}_i{dtype.bits}", scope.allocate("ks")
        if len(args) == 3:
          lines.append(f"  {mask_type} {mask} = ({mask_type}){args[0]};")
        else:
          pred = _emit_scalar(node.args[0], {}, lane_vars, index=not integer_data)
          lines.append(f"  {mask_type} {mask};")
          lines.append(f"  for (int {lane} = 0; {lane} < {width}; ++{lane}) {mask}[{lane}] = -(int{dtype.bits}_t)({pred} != 0);")
        yes, no = args[-2:]
        value = f"(({vec})((({mask_type}){yes} & {mask}) | (({mask_type}){no} & ~{mask})))"
      elif node.op in _BIN_SYM:
        value = f"({args[0]} {_BIN_SYM[node.op]} {args[1]})"
      elif node.op in _UNARY_C or node.op in _VECTOR_BINARY:
        math_op = (
          f"ieee_{_IEEE_EXTREMA[node.op]}{'f' if dtype.bits == 32 else ''}"
          if node.attrs.get("ieee_extrema")
          else _UNARY_C.get(node.op, _VECTOR_BINARY.get(node.op))
        )
        value = f"{vec}_{math_op}({', '.join(args)})"
      else:
        raise LoweringError(f"unsupported vector scalar op {node.op}")
      text[node] = value
    return text[root]

  def emit(statements: list[ProgramNode]) -> None:
    for stmt in statements:
      if stmt.op == ProgramOp.BUFFER:
        continue
      if stmt.op == ProgramOp.FOR:
        rng = stmt.args[0]
        name = c_ident(rng.attrs["name"])
        start, stop, step = (_emit_scalar(n, {}, index=True) for n in rng.args)
        lines.append(f"  for (long long {name} = {start}; {name} < {stop}; {name} += {step}) {{")
        first = len(lines)
        emit(list(stmt.args[1:]))
        for i in range(first, len(lines)):
          lines[i] = "  " + lines[i]
        lines.append("  }")
      elif stmt.op == ProgramOp.ASSIGN:
        name = c_ident(stmt.attrs["target"])
        if stmt.dtype.is_floating:
          value = expression(stmt.args[0])
          lines.append(f"  {vec + ' ' if stmt.attrs.get('declare') else ''}{name} = {value};")
          vector_vars.add(stmt.attrs["target"])
          lane_vars[stmt.attrs["target"]] = f"{name}[{lane}]"
          per_lane.add(stmt.attrs["target"])
        elif stmt.attrs["target"] in lane_updates or varies(stmt.args[0]):
          if stmt.attrs.get("declare"):
            lines.append(f"  {stmt.dtype.c_type} {name}[{width}];")
          value = _emit_scalar(stmt.args[0], {}, lane_vars, index=not integer_data)
          lines.append(f"  for (long long {lane} = 0; {lane} < {width}; ++{lane}) {name}[{lane}] = {value};")
          lane_vars[stmt.attrs["target"]] = f"{name}[{lane}]"
          per_lane.add(stmt.attrs["target"])
        else:
          lines.append(f"  {stmt.dtype.c_type} {name} = {_emit_scalar(stmt.args[0], {}, lane_vars, index=not integer_data)};")
      elif stmt.op == ProgramOp.STORE and stmt.attrs.get("ordered_reduction"):
        target, value = stmt.args
        staged = dict(lane_vars)
        for node in walk_program(value):
          if node.op == ProgramOp.LOAD and node.args[0] is not target:
            loaded = expression(node)
            staged[f"@load{id(node)}"] = f"{loaded}[{lane}]"
        destination = _emit_view(target, {}, staged)
        rhs = _emit_scalar(value, {}, staged)
        lines.append(f"  for (long long {lane} = 0; {lane} < {valid_count}; ++{lane}) {destination} = {rhs};")
      elif stmt.op in (ProgramOp.STORE, ProgramOp.STORE_PAIR):
        for offset, root in enumerate(stmt.args[1:]):
          value = expression(root)
          view = stmt.args[0]
          pointer = c_ident(view.attrs["buffer"])
          if view.attrs.get("lane_stride") == 1:
            first = _emit_scalar(rewrite(view.args[0], unclamped, rebuild=rebuild_program, fixpoint=False), {}, first_lane(), index=True)
            if view.attrs.get("lane_local"):
              lines.append(f"  *({vec}_mem*)(&{pointer}[({first}) + {offset}]) = {value};")
            else:
              lines.append(f"  {vec}_st(&{pointer}[({first}) + {offset}], {value}, {valid_count});")
          else:
            name = scope.allocate("r")
            index = _emit_scalar(view.args[0], {}, lane_vars, index=True)
            valid = width if view.attrs.get("lane_local") else valid_count
            lines.append(f"  {vec} {name} = {value};")
            lines.append(f"  for (long long {lane} = 0; {lane} < {valid}; ++{lane}) {pointer}[({index}) + {offset}] = {name}[{lane}];")
      else:
        raise LoweringError(f"unsupported vector statement {stmt.op}")

  emit(body)
