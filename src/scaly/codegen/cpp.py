"""The C++ header (``lang="cpp"``): the guarded ``Buffer<T, Ns...>`` template with inline aligned
storage and a ``constexpr`` shape, and one namespace per function holding the buffer aliases,
``constexpr`` sizes and sparsity tables, and ``call``. It declares the same C kernel the C header
does (``docs/how_it_works/generated_interface.md``)."""

from __future__ import annotations


from .abi import (
  ALIGNAS,
  BUFFER_CONTRACT,
  ModuleTypes,
  abi_status_defines,
  buffer_idents,
  buffer_structs,
  c_api_signature,
  c_ident,
  header_macros_of,
  leaf_c_type,
  pointer_signature,
  sparse_layout_tables,
  wrapper_param_idents,
)
from .casadi import CASADI_QUERIES, casadi_declarations, casadi_defines
from .solver import solver_options_c_defs, solver_options_declarations
from ..function.concrete import ConcreteFunction
from ..ir.layout import DenseLayout, LeafLayout, SparseLayout
from ..ir.types import DType
from ..passes.program.pack_workspace import WorkspaceLayout
from ..solvers.graph import solver_stats_symbols
from ..solvers.stats import stats_c_defs
from ..utils.names import NameScope

BUFFER_TEMPLATE = """#ifndef SCALY_BUFFER_HPP
#define SCALY_BUFFER_HPP
// A fixed-shape, row-major, 16-byte aligned buffer with inline storage: an aggregate to place on
// the stack, in a static, or behind make_unique. shape is the Expr shape; data is its flattening.
template <typename T, std::size_t... Ns>
struct alignas(16) Buffer {
  static constexpr std::size_t ndim = sizeof...(Ns);
  static constexpr std::array<std::size_t, ndim> shape = {Ns...};
  static constexpr std::size_t size = (Ns * ... * std::size_t{1});
  T data[size > 0 ? size : 1];
  T* ptr() { return data; }
  const T* ptr() const { return data; }
  template <typename... I> T& operator()(I... idx) { return data[offset(idx...)]; }
  template <typename... I> const T& operator()(I... idx) const { return data[offset(idx...)]; }
  template <typename... I> static constexpr std::size_t offset(I... idx) {
    static_assert(sizeof...(I) == ndim, "Buffer: one index per dimension");
    const std::size_t index[] = {static_cast<std::size_t>(idx)..., 0};
    std::size_t off = 0;
    for (std::size_t k = 0; k < ndim; ++k) {
      assert(index[k] < shape[k]);
      off = off * shape[k] + index[k];
    }
    return off;
  }
};
#endif"""


COLUMN_MAJOR_BUFFER_TEMPLATE = """#ifndef SCALY_COLUMN_MAJOR_BUFFER_HPP
#define SCALY_COLUMN_MAJOR_BUFFER_HPP
template <typename T, std::size_t... Ns>
struct alignas(16) ColumnMajorBuffer {
  static constexpr std::size_t ndim = sizeof...(Ns);
  static constexpr std::array<std::size_t, ndim> shape = {Ns...};
  static constexpr std::size_t size = (Ns * ... * std::size_t{1});
  T data[size > 0 ? size : 1];
  T* ptr() { return data; }
  const T* ptr() const { return data; }
  template <typename... I> T& operator()(I... idx) { return data[offset(idx...)]; }
  template <typename... I> const T& operator()(I... idx) const { return data[offset(idx...)]; }
  template <typename... I> static constexpr std::size_t offset(I... idx) {
    static_assert(sizeof...(I) == sizeof...(Ns), "Buffer: one index per dimension");
    const std::size_t index[] = {static_cast<std::size_t>(idx)..., 0};
    std::size_t off = 0;
    for (std::size_t k = 0; k < ndim; ++k) {
      const std::size_t axis = ndim >= 2 && k >= ndim - 2 ? 2 * ndim - 3 - k : k;
      assert(index[axis] < shape[axis]);
      off = off * shape[axis] + index[axis];
    }
    return off;
  }
};
#endif"""


def _buffer_alias(ident: str, dtype: DType, shape: tuple[int, ...], layout: LeafLayout = None) -> str:
  dims = "".join(f", {d}" for d in shape)
  return f"using {ident}_t = {'ColumnMajorBuffer' if isinstance(layout, DenseLayout) else 'Buffer'}<{leaf_c_type(dtype)}{dims}>;"


def _std_array(name: str, values: tuple[int, ...], size: str) -> str:
  return f"constexpr std::array<int, {size}> {name} = {{{', '.join(str(v) for v in values)}}};"


def render_cpp_header(fun: ConcreteFunction, backends: tuple[str, ...], layout: WorkspaceLayout, sz_w: int, frame_bytes: int, *, casadi: bool) -> str:
  """The ``.hpp`` for ``fun``. The kernel symbols are declared ``extern "C"`` inside the function's
  namespace, since a namespace and a function cannot share the global name. C linkage keeps the
  symbol unmangled, so ``f::f`` is the same entry a C caller reaches as ``f``."""
  symbol = c_ident(fun.name)
  column_major = any(isinstance(layout, DenseLayout) for layout in (*fun.input_spec.layouts, *fun.output_spec.layouts))
  if column_major and symbol == "ColumnMajorBuffer":
    raise ValueError("exported C++ identifier 'ColumnMajorBuffer' clashes with the buffer template; give the function a distinct name")
  inputs, outputs = buffer_idents(fun)
  input_params, output_params, workspace = wrapper_param_idents(fun, inputs, outputs, type_prefix="", casadi=casadi)
  params = (
    [f"const {i}_t& {p}" for i, p in zip(inputs, input_params, strict=True)]
    + [f"{o}_t& {p}" for o, p in zip(outputs, output_params, strict=True)]
    + [f"workspace_t& {workspace}"]
  )
  arg_init = ", ".join(f"{p}.ptr()" for p in input_params) or "nullptr"
  res_init = ", ".join(f"{p}.ptr()" for p in output_params) or "nullptr"
  pointee = "double" if casadi else "void"
  integers = any(leaf.type.dtype.is_integer for leaf in (*fun.inputs, *fun.outputs)) or any(dtype.is_integer for dtype, _ in layout)
  lines = [
    "#pragma once",
    "",
    "#include <array>",
    "#include <cassert>",
    "#include <cstddef>",
    *(["#include <stdint.h>"] if integers else []),
    *(["#include <cstdint>", "", *stats_c_defs(), *solver_options_c_defs()] if backends else []),
    "",
    *abi_status_defines(guarded=True),
    *(["", *casadi_defines()] if casadi else []),
    "",
    f"#define {symbol}_SZ_ARG {len(fun.inputs)}",
    f"#define {symbol}_SZ_RES {len(fun.outputs)}",
    *([f"#define {symbol}_SZ_IW 0"] if casadi else []),
    f"#define {symbol}_WORKSPACE_BYTES {sz_w}",
    f"#define {symbol}_FRAME_BYTES {frame_bytes}",
    "",
    *ALIGNAS,
    *buffer_structs(fun, layout, ModuleTypes(several=False)),
    "",
    BUFFER_TEMPLATE,
    *(["", COLUMN_MAJOR_BUFFER_TEMPLATE] if column_major else []),
    "",
    f"namespace {symbol} {{",
    BUFFER_CONTRACT,
    *([] if casadi else ['extern "C" ' + c_api_signature(fun) + ";"]),
    'extern "C" ' + pointer_signature(fun, casadi=casadi) + ";",
    *(decl if decl.startswith("#") else 'extern "C" ' + decl for decl in solver_options_declarations(fun, casadi=casadi)),
    *(f'extern "C" int {s}_stats(scaly_solver_stats* out);' for s in solver_stats_symbols(fun)),
    *(f'extern "C" {decl}' for decl in (casadi_declarations(symbol) if casadi else [])),
    "",
    *(
      ["// Sparse aliases use storage shapes; leaf metadata gives their mathematical shapes."]
      if any(isinstance(layout, SparseLayout) for layout in (*fun.input_spec.layouts, *fun.output_spec.layouts))
      else []
    ),
    *(_buffer_alias(i, e.type.dtype, e.type.storage_shape, layout) for i, e, layout in zip(inputs, fun.inputs, fun.input_spec.layouts, strict=True)),
    *(
      _buffer_alias(o, e.type.dtype, e.type.storage_shape, layout) for o, e, layout in zip(outputs, fun.outputs, fun.output_spec.layouts, strict=True)
    ),
    f"using workspace_t = ::{symbol}_workspace_t;",
    f"constexpr int sz_arg = {symbol}_SZ_ARG;",
    f"constexpr int sz_res = {symbol}_SZ_RES;",
    *([f"constexpr int sz_iw = {symbol}_SZ_IW;"] if casadi else []),
    f"constexpr std::size_t workspace_bytes = {symbol}_WORKSPACE_BYTES;",
    "",
  ]
  for runtime in (False, True) if backends else (False,):
    suffix = "_with_options" if runtime else ""
    entry = f"{symbol}{suffix}" if casadi else f"{symbol}_abi{suffix}"
    tail = f"nullptr, &{workspace}, 0" if casadi else f"&{workspace}"
    call_params = [*params, *(("const scaly_solver_option* const* solver_options",) if runtime else ())]
    lines += [
      f"inline int call({', '.join(call_params)}) {{",
      f"  const {pointee}* arg[sz_arg > 0 ? sz_arg : 1] = {{{arg_init}}};",
      f"  {pointee}* res[sz_res > 0 ? sz_res : 1] = {{{res_init}}};",
      f"  return {entry}(arg, res, {tail}{', solver_options' if runtime else ''});",
      "}",
    ]
  names = NameScope(
    (
      symbol,
      "std",
      "workspace_t",
      "call",
      "sz_arg",
      "sz_res",
      *(("sz_iw",) if casadi else ()),
      "workspace_bytes",
      *(f"{n}_t" for n in (*inputs, *outputs)),
      *(f"{symbol}_{query}" for query in CASADI_QUERIES if casadi),
      f"{symbol}_abi",
      *((f"{symbol}_with_options", f"{symbol}_abi_with_options") if backends else ()),
      *(f"{s}_{suffix}" for s in solver_stats_symbols(fun) for suffix in ("stats", "default_options")),
    ),
    header=True,
  )
  names.occupied.update(header_macros_of(fun, casadi=casadi))
  for ident, type_, leaf_layout in zip(
    (*inputs, *outputs), (*fun.input_spec.types, *fun.output_spec.types), (*fun.input_spec.layouts, *fun.output_spec.layouts), strict=True
  ):
    if not isinstance(leaf_layout, SparseLayout):
      continue
    lines += [
      "",
      f"namespace {names.allocate(ident + '_' if names.contains(ident) else ident)} {{",
      f"constexpr int nrow = {leaf_layout.pattern.shape[0]};",
      f"constexpr int ncol = {leaf_layout.pattern.shape[1]};",
      f"constexpr int nnz = {leaf_layout.pattern.nnz};",
      f"constexpr int ndim = {type_.ndim};",
      f"constexpr std::size_t storage_size = {type_.storage_size};",
      _std_array("shape", type_.shape, "ndim"),
      *(_std_array(name, values, str(len(values))) for name, values in sparse_layout_tables(leaf_layout)),
      "}",
    ]
  lines += [f"}}  // namespace {symbol}"]
  return "\n".join(lines) + "\n"
