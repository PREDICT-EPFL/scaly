"""Generated entry signatures, buffer and workspace declarations, and status codes."""

from __future__ import annotations

from collections.abc import Iterator

from ..function.spec import _Spec, _Tuple
from ..function.concrete import ConcreteFunction
from ..function.model import Function, as_concrete
from ..ir.layout import DenseLayout, SparseLayout
from ..ir.types import DType, dtypes
from ..passes.program.pack_workspace import WORKSPACE_ALIGNMENT, WorkspaceLayout
from ..solvers.graph import solver_stats_symbols
from ..utils.names import c_ident as c_ident, header_macros, NameScope

WORKSPACE_MEMBERS = {dtypes.float64: "f64", dtypes.float32: "f32", dtypes.int64: "i64", dtypes.int32: "i32", dtypes.bool_: "b", dtypes.uint8: "u8"}
ALIGNAS = [
  "#ifndef SCALY_ALIGNAS",
  "#ifdef __cplusplus",
  "#define SCALY_ALIGNAS(n) alignas(n)",
  "#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L",
  "#define SCALY_ALIGNAS(n) _Alignas(n)",
  "#elif defined(__GNUC__)",
  "#define SCALY_ALIGNAS(n) __attribute__((aligned(n)))",
  "#else",
  "#define SCALY_ALIGNAS(n)",
  "#endif",
  "#endif",
]
BUFFER_CONTRACT = [
  "/* Keep the workspace private to the call and disjoint from all inputs and outputs.",
  " * Each output must be disjoint from every input and every other output.",
  " * Read-only inputs may overlap.",
  " * Use the reported workspace byte count and the stored byte range of each",
  " * input and output leaf, including leaves in pointer arrays or grouped structs.",
  " * Compile the source with -DSCALY_DEBUG_BUFFERS to check these ranges. */",
]

# The status codes every generated entry returns (docs/how_it_works/generated_interface.md).
ABI_STATUS = {
  "SCALY_SUCCESS": 0,
  "SCALY_ERR_NULL_ABI": 1,
  "SCALY_ERR_NULL_WORK": 2,
  "SCALY_ERR_NULL_RESULT": 3,
  "SCALY_ERR_NULL_INPUT": 4,
  "SCALY_ERR_ALLOC_WORK": 5,
  "SCALY_ERR_OVERLAP": 6,
}


def abi_status_defines(*, guarded: bool = False) -> list[str]:
  """``ABI_STATUS`` as C defines: plain for a generated source, ``#ifndef``-guarded for a header,
  which several generated modules may include into one translation unit."""
  if not guarded:
    return [f"#define {name} {code}" for name, code in ABI_STATUS.items()]
  return [line for name, code in ABI_STATUS.items() for line in (f"#ifndef {name}", f"#define {name} {code}", "#endif")]


def buffer_idents(fun: ConcreteFunction) -> tuple[list[str], list[str]]:
  """The identifiers the typed wrappers use for ``fun``'s inputs and outputs. A name is ``c_ident``
  of itself, with ``_in``/``_out`` appended when the same name is both an input and an output (a
  solver ConcreteFunction's warm start and solution), and a trailing underscore when it would shadow the
  entry the wrapper calls, its workspace, its option context or a macro of its header."""
  symbol = c_ident(fun.name)
  shared = set(fun.input_names) & set(fun.output_names)
  names = NameScope(
    (symbol, f"{symbol}_with_options", "arg", "res", "workspace", "workspace_t", "solver_options", "call", "sz_arg", "sz_res", "workspace_bytes"),
    header=True,
  )
  names.occupied.update((*header_macros(symbol, solvers=solver_stats_symbols(fun)), f"{symbol}_abi"))

  def ident(name: str, suffix: str) -> str:
    out = c_ident(name + suffix if name in shared else name)
    if names.contains(out):
      out += "_"
    return names.allocate(out, suffixes=("_t",))

  return [ident(n, "_in") for n in fun.input_names], [ident(n, "_out") for n in fun.output_names]


def header_macros_of(fun: ConcreteFunction, *, casadi: bool = False) -> set[str]:
  """``header_macros`` of ``fun``'s generated header."""
  leaves = tuple(zip(sum(buffer_idents(fun), []), (*fun.input_spec.layouts, *fun.output_spec.layouts), strict=True))
  return header_macros(
    c_ident(fun.name),
    sparse=(ident for ident, layout in leaves if isinstance(layout, SparseLayout)),
    column_major=(ident for ident, layout in leaves if isinstance(layout, DenseLayout)),
    solvers=solver_stats_symbols(fun),
    casadi=casadi,
  )


def wrapper_param_idents(
  fun: ConcreteFunction, inputs: list[str], outputs: list[str], *, type_prefix: str, casadi: bool = False
) -> tuple[list[str], list[str], str]:
  """Allocate typed-wrapper parameters without hiding entry points, local arrays, typedefs or macros."""
  symbol = c_ident(fun.name)
  names = NameScope(
    (
      *header_macros_of(fun, casadi=casadi),
      symbol,
      f"{symbol}_with_options",
      "arg",
      "res",
      "w",
      "solver_options",
      "scaly_solver_option",
      *(dtype.c_type for dtype in dtypes.all()),
      f"{type_prefix}workspace_t",
      *(f"{type_prefix}{ident}_t" for ident in (*inputs, *outputs)),
    ),
    header=True,
  )
  return [names.allocate(n) for n in inputs], [names.allocate(n) for n in outputs], names.allocate("workspace")


def grouped_wrapper(fun: ConcreteFunction) -> list[str]:
  """Expose named tuples on the exported C entry, reusing the flat buffers and pointer ABI."""

  def members(spec: _Spec) -> Iterator[_Spec]:
    if isinstance(spec, _Tuple) and spec.struct is None:
      for part in spec.parts:
        yield from members(part)
    else:
      yield spec

  inputs, outputs = tuple(members(fun.input_spec)), tuple(members(fun.output_spec))
  if not any(isinstance(part, _Tuple) for part in (*inputs, *outputs)):
    return []
  symbol = c_ident(fun.name)
  in_ids, out_ids = buffer_idents(fun)
  macros = header_macros_of(fun)
  types = NameScope((*macros, f"{symbol}_workspace_t", *(f"{symbol}_{n}_t" for n in (*in_ids, *out_ids))), header=True)
  params = types.child(("arg", "res", "workspace", f"{symbol}_abi", *(dtype.c_type for dtype in dtypes.all())))
  definitions: list[str] = []
  records: dict[tuple, str] = {}
  signature: list[str] = []

  def describe(spec: _Spec, ids: Iterator[str]) -> tuple[str, str, list[str]]:
    # Paths are relative to the member, in ABI order. Anonymous tuples splice into the enclosing level.
    if not isinstance(spec, _Tuple):
      ident = next(ids)
      return spec.names[0], f"{symbol}_{ident}_t", ["data"]
    assert spec.struct is not None
    scope = types.child()
    fields, paths, keys = [], [], []
    parts = (part for child in spec.parts for part in members(child))
    for part, field_name in zip(parts, spec.fields, strict=True):
      _, type_name, suffixes = describe(part, ids)
      field = scope.allocate(field_name)
      fields.append(f"  {type_name} {field};")
      paths.extend(f"{field}.{suffix}" for suffix in suffixes)
      keys.append((field, type_name if isinstance(part, _Tuple) else (part.types, part.layouts)))
    key = spec.struct, tuple(keys)
    if key not in records:
      records[key] = types.allocate(f"{symbol}_{spec.struct}_t")
      definitions.extend(["", "typedef struct {", *fields, f"}} {records[key]};"])
    return spec.parameter, records[key], paths

  # Allocate every typedef before a parameter can shadow one later in the signature.
  ids = iter((*in_ids, *out_ids))
  buffers = [describe(part, ids) for part in (*inputs, *outputs)]
  args: list[str] = []
  results: list[str] = []
  for i, (name, type_name, suffixes) in enumerate(buffers):
    param = params.allocate(name)
    qualifier = "const " if i < len(inputs) else ""
    signature.append(f"{qualifier}{type_name} *{param}")
    paths = args if i < len(inputs) else results
    paths.extend(f"{param} ? {param}->{suffix} : NULL" for suffix in suffixes)
  signature.append(f"{symbol}_workspace_t *workspace")
  return [
    *definitions,
    "",
    f"static inline int {symbol}_grouped({', '.join(signature)}) {{",
    f"  const void *arg[] = {{{', '.join(args) or 'NULL'}}};",
    f"  void *res[] = {{{', '.join(results) or 'NULL'}}};",
    f"  return {symbol}_abi(arg, res, workspace);",
    "}",
  ]


def c_api_signature(fun: Function | ConcreteFunction, symbol: str | None = None) -> str:
  """The typed C entry signature, with one parameter per leaf and a workspace pointer."""
  fun = as_concrete(fun)
  symbol = symbol or c_ident(fun.name)
  inputs, outputs = buffer_idents(fun)
  ins, outs, _ = wrapper_param_idents(fun, inputs, outputs, type_prefix=f"{symbol}_")
  params = [
    *(f"const {symbol}_{ident}_t* {name}" for ident, name in zip(inputs, ins, strict=True)),
    *(f"{symbol}_{ident}_t* {name}" for ident, name in zip(outputs, outs, strict=True)),
    f"{symbol}_workspace_t* w",
  ]
  return f"void {symbol}({', '.join(params)})"


def pointer_signature(fun: ConcreteFunction, *, casadi: bool = False, solver_options: bool = False) -> str:
  """The pointer-array entry for the JIT and C++ wrappers, or the CasADi entry."""
  symbol = c_ident(fun.name)
  options = ", const scaly_solver_option* const* solver_options" if solver_options else ""
  if casadi:
    suffix = "_with_options" if solver_options else ""
    return f"int {symbol}{suffix}(const double** arg, double** res, casadi_int* iw, void* w, int mem{options})"
  suffix = "_abi_with_options" if solver_options else "_abi"
  return f"int {symbol}{suffix}(const void* const* arg, void* const* res, {symbol}_workspace_t* w{options})"


def leaf_c_type(dtype: DType) -> str:
  """The C type a leaf's values cross the entry as. A bool leaf is C's ``bool``, one byte holding 0
  or 1, which the kernel reads and writes as ``uint8_t``."""
  return "bool" if dtype.is_bool else dtype.c_type


def workspace_members(layout: WorkspaceLayout) -> list[str]:
  """The typed workspace fields in layout order."""
  return [f"  SCALY_ALIGNAS({WORKSPACE_ALIGNMENT}) {leaf_c_type(dtype)} {WORKSPACE_MEMBERS[dtype]}[{count}];" for dtype, count in layout] or [
    "  unsigned char unused;"
  ]


def buffer_structs(fun: ConcreteFunction, layout: WorkspaceLayout) -> list[str]:
  """The same type definitions for standalone source and the C and C++ headers."""
  symbol = c_ident(fun.name)
  guard = f"SCALY_TYPES_{symbol}"
  return [
    f"#ifndef {guard}",
    f"#define {guard}",
    *(
      f"typedef struct {{ SCALY_ALIGNAS(16) {leaf_c_type(e.type.dtype)} data[{max(1, e.type.storage_size)}]; }} {symbol}_{ident}_t;"
      for ident, e in zip(sum(buffer_idents(fun), []), (*fun.inputs, *fun.outputs), strict=True)
    ),
    "typedef struct {",
    *workspace_members(layout),
    f"}} {symbol}_workspace_t;",
    "#endif",
  ]


def sparse_layout_tables(layout: SparseLayout) -> tuple[tuple[str, tuple[int, ...]], ...]:
  """The local index tables in a sparse leaf's declared value order, without value permutations."""
  if layout.format == "coo":
    tables = (("rows", layout.rows), ("cols", layout.cols))
  elif layout.format == "csr":
    tables = (("csr_row_ptr", layout.indptr), ("csr_col_ind", layout.indices))
  else:
    tables = (("csc_col_ptr", layout.indptr), ("csc_row_ind", layout.indices))
  return tuple((name, tuple(map(int, values))) for name, values in tables)
