"""Lower the Functions of one module once and package their generated C, header and external build requirements."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from scaly.codegen.external import LibraryBuild, export_libraries, libraries_of, link_flags, prepare_library
from scaly.function.extern import CLibrary
from scaly.codegen.toolchain import find_c_compiler, BuildRecipe, CPU_LEVELS, CDialect, CpuLevel, VectorLibm, VectorWidth
from scaly.codegen.abi import (
  ALIGNAS,
  BUFFER_CONTRACT,
  ModuleTypes,
  abi_status_defines,
  buffer_idents,
  buffer_structs,
  c_api_signature,
  c_ident,
  check_module_names,
  declared_idents,
  grouped_wrapper,
  header_macros_of,
  pointer_signature,
  sparse_layout_tables,
  wrapper_param_idents,
)
from scaly.codegen.c import (
  casadi_extern_adapters,
  entry_types,
  extern_declarations,
  _c_reserved_names,
  _includes,
  _render_entry,
  _render_raw_callee,
  render_program_c,
  render_typed_entry,
)
from scaly.codegen.casadi import (
  casadi_declarations,
  casadi_defines,
  casadi_layout,
  render_casadi_queries,
)
from scaly.codegen.cpp import render_cpp_header
from scaly.codegen.solver import (
  prepare_solver_calls,
  solver_options_c_defs,
  render_solver_defaults,
  solver_options_declarations,
)
from scaly.ir.layout import DenseLayout, SparseLayout
from scaly.ir.program import ProgramNode, entry_procs
from scaly.solvers.graph import solver_functions, solver_stats_symbols
from scaly.function.concrete import ConcreteFunction
from scaly.function.model import Function, as_concrete
from scaly.passes.range import lower_function, main_proc
from scaly.passes.program._common import prune_procedures
from scaly.passes.program import PassTimer, ProgramObserver
from scaly.passes.range.functions import _WorkObserver
from scaly.passes.program.pack_workspace import WorkspaceLayout
from scaly.solvers.graph import solver_backends_used
from scaly.solvers.solver import Solver
from scaly.solvers.stats import stats_c_defs

if TYPE_CHECKING:
  from collections.abc import Callable

  from scaly.ir.range import RangeNode


@dataclass(frozen=True)
class CModule:
  """One rendered module: the header and the ``.c`` to write, plus what a consumer needs to
  compile and call them. ``funs`` are its public entries and ``name`` the stem of its file names.
  ``body`` is the translation unit. ``program`` is the optimized Program IR that produced it.
  ``workspace_size`` is the caller's scratch capacity in bytes, enough for any one entry, and ``backends``
  lists the solver plugins that the module calls. ``lang`` picks the header language (``"c"`` or
  ``"cpp"``), and ``casadi`` selects the CasADi-compatible interface.

  ``header``, ``source`` and ``link_flags`` are rendered on first access. The JIT compiles ``body``
  and asks for none of them. For a big sparse function the header alone is larger than the source.
  """

  funs: tuple[ConcreteFunction, ...]
  name: str
  header_name: str
  source_name: str
  body: str
  program: ProgramNode
  workspace_size: int
  backends: tuple[str, ...]
  lang: str = "c"
  casadi: bool = False
  recipe: BuildRecipe = BuildRecipe()

  _libraries: tuple[CLibrary, ...] = ()

  @property
  def fun(self) -> ConcreteFunction:
    """The Function of a module that has only one."""
    (fun,) = self.funs
    return fun

  @property
  def workspace_sizes(self) -> dict[str, int]:
    """The scratch each entry needs in bytes, by Function name. The header reports it as ``<name>_WORKSPACE_BYTES``."""
    return {fun.name: _workspace_bytes(proc) for fun, proc in zip(self.funs, entry_procs(self.program), strict=True)}

  @cached_property
  def _library_builds(self) -> tuple[LibraryBuild, ...]:
    if not self._libraries:
      return ()
    compiler = find_c_compiler()
    if compiler is None:
      raise RuntimeError("external libraries need a C compiler")
    return tuple(prepare_library(library, compiler.command) for library in self._libraries)

  @cached_property
  def frame_bytes(self) -> int:
    """Largest estimated procedure frame in bytes, including inlined arrays.

    A positive frame budget includes the scalar-spill allowance. At zero the
    estimate counts only arrays. External C and solver frames are outside it.
    """
    return _frame_bytes(self.program)

  @cached_property
  def header(self) -> str:
    return self.recipe.comment(self.source_name) + _render_header(self.funs, self.backends, self.program, lang=self.lang, casadi=self.casadi)

  @cached_property
  def source(self) -> str:
    """The ``.c`` as written: ``body`` behind an include of the paired C header. A C++ header
    cannot be included from C, so under ``lang="cpp"`` the kernel is ``body`` alone."""
    if self.lang == "cpp":
      return self.body
    include = self.header_name.replace("\\", "\\\\").replace('"', '\\"')
    recipe = self.recipe.comment(self.source_name)
    return recipe + f'#include "{include}"\n\n' + self.body.removeprefix(recipe)

  @cached_property
  def link_flags(self) -> tuple[str, ...]:
    """Resolved external-library and math linker flags for the current toolchain."""
    return (*self.recipe.link_flags, *link_flags(self._library_builds))


class RenderObserver(Protocol):
  """One render's callbacks: normalized expressions, each Program stage, the C, and the outcome. ``scaly.viz.VisualizationRecording`` is the implementation in this repository."""

  def add_normalized_expr(self, name: str, fun: ConcreteFunction) -> None: ...
  def add_program(self, name: str, root: ProgramNode) -> None: ...
  def add_code(self, source: str) -> None: ...
  def finish(self, *, error: str | None = None) -> None: ...


_RENDER_OBSERVERS: list[Callable[[ConcreteFunction], RenderObserver | None]] = []


def register_render_observer(begin: Callable[[ConcreteFunction], RenderObserver | None]) -> None:
  """Watch every source render. ``begin`` is called with the function about to be rendered and
  returns an observer, or ``None`` to sit that render out. The JIT also calls it to ask whether a
  render would be watched, and renders a watched function rather than load its library from the
  index, so an observer records nothing before its first callback.

  Codegen owns this hook so that visualization depends on codegen and not the other way round.
  """
  _RENDER_OBSERVERS.append(begin)


@dataclass(frozen=True, slots=True)
class _RenderCtx:
  """One lowering of ``funs`` and the facts every artifact reads off it."""

  funs: tuple[ConcreteFunction, ...]
  prog: ProgramNode
  backends: tuple[str, ...]
  workspace_size: int
  recipe: BuildRecipe
  libraries: tuple[CLibrary, ...]


def _workspace_bytes(entry: ProgramNode) -> int:
  return int(entry.attrs.get("sz_w", 0))


def _lower(
  funs: tuple[ConcreteFunction, ...],
  observe: ProgramObserver | None = None,
  observe_expr: Callable[[str, ConcreteFunction], None] | None = None,
  *,
  recipe: BuildRecipe = BuildRecipe(),
  observe_range: Callable[[str, Sequence[RangeNode]], None] | None = None,
  observe_work: _WorkObserver | None = None,
  timer: PassTimer | None = None,
  casadi: bool = False,
) -> _RenderCtx:
  """Lower ``funs`` once and record the packed scratch capacity in bytes."""
  if len(funs) > 1:
    check_module_names(funs)
  backends = tuple(dict.fromkeys(backend for fun in funs for backend in solver_backends_used(fun)))
  macros = {macro for fun in funs for macro in header_macros_of(fun, casadi=casadi)}
  reserved = (
    *(f"{c_ident(fun.name)}_{suffix}" for fun in funs for suffix in ("abi", "abi_with_options")),
    *macros,
    *(
      f"{c_ident(fn.name)}_{suffix}"
      for fun in funs
      for fn in solver_functions(fun)
      for suffix in ("solve", "stats", "set_options", "default_options")
    ),
  )
  prepared: tuple[ConcreteFunction, ...]
  if backends:
    if len(funs) > 1:
      host = next(fun for fun in funs if solver_backends_used(fun))
      raise ValueError(f"a module of several Functions cannot call a solver plugin, as {host.name!r} does; export that Function on its own")
    host, libraries = (timer or PassTimer()).run("solver_oracles", prepare_solver_calls, funs[0], recipe)
    prepared = (host,)
  else:
    prepared, libraries = funs, tuple(dict.fromkeys(library for fun in funs for library in libraries_of(fun)))
  prog = lower_function(
    prepared,
    reserved_names=reserved,
    observe=observe,
    observe_expr=observe_expr,
    observe_range=observe_range,
    observe_work=observe_work,
    timer=timer,
    reciprocal=recipe.reciprocal,
    vector_width=recipe.vector_width,
    frame_budget=recipe.frame_budget,
  )
  declared = macros.union(*(declared_idents(fun, several=len(funs) > 1) for fun in funs))
  if clash := declared & {fn.name for fn in prog.attrs.get("externs", ())}:
    raise ValueError(f"external C symbol {min(clash)!r} clashes with a name of the generated header; give it a distinct name")
  return _RenderCtx(funs, prog, backends, max(map(_workspace_bytes, entry_procs(prog))), recipe, libraries)


def _c_array(values: tuple[int, ...]) -> str:
  return "{" + ", ".join(str(v) for v in values) + "}"


def _typed_wrappers(fun: ConcreteFunction, symbol: str, *, casadi: bool) -> list[str]:
  """Typed wrappers that return the status from the pointer entry."""
  params: list[str] = []
  arg_values: list[str] = []
  res_values: list[str] = []
  lines = [""]
  inputs, outputs = buffer_idents(fun)
  input_params, output_params, workspace = wrapper_param_idents(fun, inputs, outputs, type_prefix=f"{symbol}_", casadi=casadi)
  for ident, param in zip(inputs, input_params, strict=True):
    params.append(f"const {symbol}_{ident}_t* {param}")
    arg_values.append(f"{param}->data")
  for ident, param in zip(outputs, output_params, strict=True):
    params.append(f"{symbol}_{ident}_t* {param}")
    res_values.append(f"{param}->data")
  params.append(f"{symbol}_workspace_t* {workspace}")
  pointee = "double" if casadi else "void"
  for runtime in (False, True) if solver_backends_used(fun) else (False,):
    suffix = "_with_options" if runtime else ""
    entry = f"{symbol}{suffix}" if casadi else f"{symbol}_abi{suffix}"
    tail = f"NULL, {workspace}, 0" if casadi else workspace
    call_params = [*params, *(("const scaly_solver_option* const* solver_options",) if runtime else ())]
    lines += [
      f"static inline int {symbol}_call{suffix}({', '.join(call_params)}) {{",
      f"  const {pointee}* arg[{symbol}_SZ_ARG > 0 ? {symbol}_SZ_ARG : 1] = {{{', '.join(arg_values) or 'NULL'}}};",
      f"  {pointee}* res[{symbol}_SZ_RES > 0 ? {symbol}_SZ_RES : 1] = {{{', '.join(res_values) or 'NULL'}}};",
      f"  return {entry}(arg, res, {tail}{', solver_options' if runtime else ''});",
      "}",
    ]
  return lines


def _sparse_leaf_tables(fun: ConcreteFunction, symbol: str) -> list[str]:
  lines: list[str] = []
  inputs, outputs = buffer_idents(fun)
  for ident, type_, layout in zip(
    (*inputs, *outputs), (*fun.input_spec.types, *fun.output_spec.types), (*fun.input_spec.layouts, *fun.output_spec.layouts), strict=True
  ):
    if isinstance(layout, DenseLayout):
      lines.append(f"#define {symbol}_{ident}_COLUMN_MAJOR 1")
      continue
    if not isinstance(layout, SparseLayout):
      continue
    prefix = f"{symbol}_{ident}"
    lines += [
      f"#define {prefix}_NROW {layout.pattern.shape[0]}",
      f"#define {prefix}_NCOL {layout.pattern.shape[1]}",
      f"#define {prefix}_NNZ {layout.pattern.nnz}",
      f"#define {prefix}_NDIM {type_.ndim}",
      f"#define {prefix}_STORAGE_SIZE {type_.storage_size}",
      f"static const int {prefix}_shape[{type_.ndim}] = {_c_array(type_.shape)};",
      *(f"static const int {prefix}_{name}[{len(values)}] = {_c_array(values)};" for name, values in sparse_layout_tables(layout) if values),
    ]
  comment = (
    "// Leaf layout metadata."
    if any(isinstance(layout, DenseLayout) for layout in (*fun.input_spec.layouts, *fun.output_spec.layouts))
    else "// Sparse leaf metadata: one local pattern shared by all batch entries."
  )
  return ["", comment, *lines] if lines else []


def _frame_bytes(prog: ProgramNode) -> int:
  return max((int(pr.attrs["frame_bytes"]) for pr in prog.args), default=0)


def _render_header(funs: tuple[ConcreteFunction, ...], backends: tuple[str, ...], prog: ProgramNode, *, lang: str, casadi: bool) -> str:
  entries = entry_procs(prog)
  layouts: list[WorkspaceLayout] = [proc.attrs["workspace_layout"] for proc in entries]
  # Pruned to one entry, the program holds only the frames that entry reaches.
  frames = [
    _frame_bytes(prune_procedures(ProgramNode(prog.op, prog.args, {**prog.attrs, "entries": (proc.attrs["name"],)}, dtype=prog.dtype)))
    for proc in entries
  ]
  if lang == "cpp":
    return render_cpp_header(funs[0], backends, layouts[0], _workspace_bytes(entries[0]), frames[0], casadi=casadi)
  used_dtypes = {leaf.type.dtype for fun in funs for leaf in (*fun.inputs, *fun.outputs)} | {dtype for layout in layouts for dtype, _ in layout}
  lines = [
    "#pragma once",
    "",
    *(["#include <stdbool.h>"] if any(dtype.is_bool for dtype in used_dtypes) else []),
    "#include <stddef.h>",
    *(["#include <stdint.h>"] if any(dtype.is_integer for dtype in used_dtypes) and not backends else []),
    *(["#include <stdint.h>", "", *stats_c_defs(), *solver_options_c_defs()] if backends else []),
    "",
    *abi_status_defines(guarded=True),
    *(["", *casadi_defines()] if casadi else []),
    "",
    *ALIGNAS,
  ]
  types = ModuleTypes(several=len(funs) > 1)
  for fun, proc, layout, frame_bytes in zip(funs, entries, layouts, frames, strict=True):
    lines += _header_entry(fun, layout, types, _workspace_bytes(proc), frame_bytes, casadi=casadi)
  return "\n".join(lines) + "\n"


def _header_entry(fun: ConcreteFunction, layout: WorkspaceLayout, types: ModuleTypes, sz_w: int, frame_bytes: int, *, casadi: bool) -> list[str]:
  """What the C header declares for one entry."""
  symbol = c_ident(fun.name)
  lines = [
    "",
    *buffer_structs(fun, layout, types),
    "",
    f"#define {symbol}_SZ_ARG {len(fun.inputs)}",
    f"#define {symbol}_SZ_RES {len(fun.outputs)}",
    *([f"#define {symbol}_SZ_IW 0"] if casadi else []),
    f"#define {symbol}_WORKSPACE_BYTES {sz_w}",
    f"#define {symbol}_FRAME_BYTES {frame_bytes}",
    "",
    "#ifdef __cplusplus",
    'extern "C" {',
    "#endif",
    BUFFER_CONTRACT,
    *([] if casadi else [c_api_signature(fun) + ";"]),
    pointer_signature(fun, casadi=casadi) + ";",
    *solver_options_declarations(fun, casadi=casadi),
    *(f"int {solver_symbol}_stats(scaly_solver_stats* out);" for solver_symbol in solver_stats_symbols(fun)),
    *(casadi_declarations(symbol) if casadi else []),
    "#ifdef __cplusplus",
    "}",
    "#endif",
  ]
  lines += _typed_wrappers(fun, symbol, casadi=casadi)
  if not casadi:
    lines += grouped_wrapper(fun, types)
  return [*lines, *_sparse_leaf_tables(fun, symbol)]


def _render_source(ctx: _RenderCtx, *, casadi: bool) -> str:
  return (
    _render_solver_bearing_source(ctx, casadi=casadi)
    if ctx.backends
    else render_program_c(ctx.prog, *ctx.funs, casadi=casadi, dialect=ctx.recipe.dialect, vector_libm=ctx.recipe.vector_libm)
  )


def _render_solver_bearing_source(ctx: _RenderCtx, *, casadi: bool) -> str:
  (fun,), prog = ctx.funs, ctx.prog
  count = int(prog.attrs["proc_count"])
  solvers = solver_functions(fun)
  adapters, staging = casadi_extern_adapters(prog) if casadi else ([], 0)
  lines = [
    *_includes(
      ("#include <stdlib.h>",) if staging else (), prog=prog, dialect="c" if casadi else ctx.recipe.dialect, vector_libm=ctx.recipe.vector_libm
    ),
    "",
    *entry_types(prog, fun, casadi=casadi),
    *abi_status_defines(),
    "",
    *stats_c_defs(),
    *solver_options_c_defs(),
    "",
    *(casadi_defines() + [""] if casadi else []),
    "#ifdef __cplusplus",
    'extern "C" {',
    "#endif",
    "",
    *extern_declarations(prog),
    *adapters,
  ]
  for fn in solvers:
    symbol = c_ident(fn.name)
    lines.extend(
      [
        f"void {symbol}_set_options(const scaly_solver_option* options);",
        f"int {symbol}_stats(scaly_solver_stats* out);",
      ]
    )
  for proc in prog.args[: count - 1]:
    lines.extend(
      [
        *_render_raw_callee(
          proc,
          dialect=ctx.recipe.dialect,
          vector_libm=ctx.recipe.vector_libm,
          reserved_names=_c_reserved_names(prog),
          byte_workspace=casadi,
          staging=bool(staging),
        ),
        "",
      ]
    )
  entry = _render_entry(
    main_proc(prog),
    fun,
    casadi=casadi,
    dialect=ctx.recipe.dialect,
    vector_libm=ctx.recipe.vector_libm,
    options_count=len(solvers),
    entry_setup=[f"  {c_ident(fn.name)}_set_options(solver_options[{i}]);" for i, fn in enumerate(solvers)],
    external_staging=staging,
  )
  lines.extend(entry)
  symbol = c_ident(fun.name)
  lines += ["", *render_solver_defaults(fun)]
  lines += [
    pointer_signature(fun, casadi=casadi) + " {",
    f"  const scaly_solver_option* options[] = {{ {', '.join(f'{c_ident(fn.name)}_default_options()' for fn in solvers)} }};",
    f"  return {symbol}_with_options(arg, res, iw, w, mem, options);" if casadi else f"  return {symbol}_abi_with_options(arg, res, w, options);",
    "}",
  ]
  if casadi:
    lines.extend(["", *render_casadi_queries(fun, ctx.workspace_size)])
  else:
    lines.extend(
      [
        "",
        *render_typed_entry(
          fun, main_proc(prog), entry_setup=[f"  {c_ident(fn.name)}_set_options({c_ident(fn.name)}_default_options());" for fn in solvers]
        ),
      ]
    )
  lines.extend(["", "#ifdef __cplusplus", "}", "#endif"])
  return "\n".join(lines).rstrip() + "\n"


def _render_observed(funs: tuple[ConcreteFunction, ...], *, casadi: bool, recipe: BuildRecipe, source_name: str) -> tuple[_RenderCtx, str]:
  """Lower and render ``funs`` under the registered observers: one lowering, one source, and the
  expression, Program, code, and outcome sequence ``scaly.viz`` records."""
  observers = [obs for fun in funs for begin in _RENDER_OBSERVERS if (obs := begin(fun)) is not None]

  def observe(name: str, root: ProgramNode) -> None:
    for obs in observers:
      obs.add_program(name, root)

  def observe_expr(name: str, normalized: ConcreteFunction) -> None:
    for obs in observers:
      obs.add_normalized_expr(name, normalized)

  try:
    if casadi:
      funs = tuple(map(casadi_layout, funs))
    ctx = _lower(funs, observe if observers else None, observe_expr if observers else None, recipe=recipe, casadi=casadi)
    source = recipe.comment(source_name) + _render_source(ctx, casadi=casadi)
  except Exception as exc:
    for obs in observers:
      obs.finish(error=repr(exc))
    raise
  for obs in observers:
    obs.add_code(source)
    obs.finish()
  return ctx, source


def render_c_source(
  fun: Function | ConcreteFunction,
  *,
  casadi: bool = False,
  vector_width: VectorWidth = "auto",
  dialect: CDialect = "gnu",
  vector_libm: VectorLibm = "none",
  reciprocal: bool = False,
  cpu: CpuLevel = "generic",
  frame_budget: int = 65536,
) -> str:
  """Render a standalone C implementation of ``fun`` and its callees. ``casadi`` selects
  the CasADi 3.8 compatible symbols.

  Raises ``LoweringError`` if the function cannot be lowered or rendered as C.
  """
  fun = as_concrete(fun)
  recipe = BuildRecipe(cpu=cpu, vector_width=vector_width, dialect=dialect, vector_libm=vector_libm, reciprocal=reciprocal, frame_budget=frame_budget)
  return _render_observed((fun,), casadi=casadi, recipe=recipe, source_name=f"{c_ident(fun.name)}.c")[1]


def _check_lang(lang: str) -> None:
  if lang not in ("c", "cpp"):
    raise ValueError(f"lang must be 'c' or 'cpp', got {lang!r}")


def render_c_api_header(
  fun: Function | ConcreteFunction,
  *,
  lang: str = "c",
  casadi: bool = False,
  vector_width: VectorWidth = "auto",
  dialect: CDialect = "gnu",
  vector_libm: VectorLibm = "none",
  reciprocal: bool = False,
  cpu: CpuLevel = "generic",
  frame_budget: int = 65536,
) -> str:
  """Render the public header for ``fun``, including typed buffers, workspace bytes and sparse layout tables.
  With ``casadi=True``, declare the CasADi-compatible entry and its queries.
  """
  fun = as_concrete(fun)
  _check_lang(lang)
  if casadi:
    fun = casadi_layout(fun)
  ctx = _lower(
    (fun,),
    recipe=BuildRecipe(
      cpu=cpu, vector_width=vector_width, dialect=dialect, vector_libm=vector_libm, reciprocal=reciprocal, frame_budget=frame_budget
    ),
    casadi=casadi,
  )
  return ctx.recipe.comment(f"{c_ident(fun.name)}.c") + _render_header(ctx.funs, ctx.backends, ctx.prog, lang=lang, casadi=casadi)


def render_c_module(
  fun: Function | ConcreteFunction | Sequence[Function | ConcreteFunction],
  *,
  name: str | None = None,
  header_name: str | None = None,
  source_name: str | None = None,
  lang: str = "c",
  casadi: bool = False,
  vector_width: VectorWidth = "auto",
  dialect: CDialect = "gnu",
  vector_libm: VectorLibm = "none",
  reciprocal: bool = False,
  cpu: CpuLevel = "generic",
  frame_budget: int = 65536,
) -> CModule:
  """Render ``fun`` into its header / ``.c`` pair from a single lowering. The kernel is always C.
  ``lang`` picks the header a caller includes (``f.h`` or ``f.hpp``) and ``casadi`` adds the
  CasADi 3.8 compatible symbols to both.

  A sequence of Functions becomes one module with every Function as a public entry. ``name`` is the stem
  of its file names, by default the name of the Function when there is one. Procedures that the entries
  share are defined once. Buffers of one shape, dtype and layout are one C type under each Function's own
  names, and so are structs of one name with the same fields. Such a module has only the C interface: ``lang="cpp"``, ``casadi=True`` and calls to solver
  plugins raise ``ValueError``.
  """
  funs = tuple(map(as_concrete, fun if isinstance(fun, Sequence) else (fun,)))
  _check_lang(lang)
  if not funs:
    raise ValueError("a module needs at least one Function")
  if len(funs) > 1 and (casadi or lang == "cpp"):
    raise ValueError(f"a module of several Functions has only the C interface, not {'casadi=True' if casadi else 'lang="cpp"'}")
  if len(funs) > 1 and name is None:
    raise ValueError("a module of several Functions needs a name for its files; pass name=")
  name = c_ident(funs[0].name if name is None else name)
  source_name = f"{name}.c" if source_name is None else source_name
  ctx, body = _render_observed(
    funs,
    casadi=casadi,
    recipe=BuildRecipe(
      cpu=cpu, vector_width=vector_width, dialect=dialect, vector_libm=vector_libm, reciprocal=reciprocal, frame_budget=frame_budget
    ),
    source_name=source_name,
  )
  return CModule(
    funs=ctx.funs,
    name=name,
    header_name=f"{name}.{'hpp' if lang == 'cpp' else 'h'}" if header_name is None else header_name,
    source_name=source_name,
    body=body,
    program=ctx.prog,
    workspace_size=ctx.workspace_size,
    backends=ctx.backends,
    lang=lang,
    casadi=casadi,
    recipe=ctx.recipe,
    _libraries=ctx.libraries,
  )


def workspace_size(
  fun: Function | ConcreteFunction,
  *,
  casadi: bool = False,
  vector_width: VectorWidth = "auto",
  dialect: CDialect = "gnu",
  vector_libm: VectorLibm = "none",
  reciprocal: bool = False,
  cpu: CpuLevel = "generic",
  frame_budget: int = 65536,
) -> int:
  """Bytes of caller scratch ``fun`` needs, including padding. The header reports this as
  ``<name>_WORKSPACE_BYTES``. Use ``CModule.workspace_size`` when the module is already rendered.
  """
  fun = as_concrete(fun)
  if casadi:
    fun = casadi_layout(fun)
  return _lower(
    (fun,),
    recipe=BuildRecipe(
      cpu=cpu, vector_width=vector_width, dialect=dialect, vector_libm=vector_libm, reciprocal=reciprocal, frame_budget=frame_budget
    ),
    casadi=casadi,
  ).workspace_size


def write_module(
  fun: Function | ConcreteFunction | Solver | Sequence[Function | ConcreteFunction | Solver],
  out_dir: Path,
  *,
  name: str | None = None,
  lang: str = "c",
  casadi: bool = False,
  vector_width: VectorWidth = "auto",
  dialect: CDialect = "gnu",
  vector_libm: VectorLibm = "none",
  reciprocal: bool = False,
  cpu: CpuLevel = "generic",
  frame_budget: int = 65536,
) -> CModule:
  """Write ``fun``'s header / ``.c`` into ``out_dir`` and return the module. A ``Solver`` renders its ``function``.

  A sequence of Functions becomes one header and one source called ``name``, as in ``render_c_module``.
  """
  module = render_c_module(
    [f.function if isinstance(f, Solver) else f for f in (fun if isinstance(fun, Sequence) else (fun,))],
    name=name,
    lang=lang,
    casadi=casadi,
    vector_width=vector_width,
    dialect=dialect,
    vector_libm=vector_libm,
    reciprocal=reciprocal,
    cpu=cpu,
    frame_budget=frame_budget,
  )
  out_dir.mkdir(parents=True, exist_ok=True)
  (out_dir / module.header_name).write_text(module.header)
  (out_dir / module.source_name).write_text(module.source)
  if module._libraries:
    manifest = {
      "source": module.source_name,
      "compile_flags": ["-O2", *module.recipe.release_flags],
      "link": ["m", *(["mvec"] if module.recipe.vector_libm == "glibc" else [])],
      "libraries": export_libraries(module._libraries, out_dir),
    }
    (out_dir / f"{module.name}.build.json").write_text(json.dumps(manifest, indent=2) + "\n")
  return module


def main(argv: list[str] | None = None) -> None:
  parser = argparse.ArgumentParser(
    prog="scaly_codegen", description="Render one or several Functions to a header/source pair: a C kernel and a C or C++ header."
  )
  parser.add_argument(
    "targets",
    metavar="target",
    nargs="+",
    help="module:attribute naming a Function, concrete instance or Solver, or a zero-argument factory returning one; several share one module",
  )
  parser.add_argument("--name", help="stem of the file names, required with several targets (default: the function's name)")
  parser.add_argument("-o", "--out-dir", type=Path, default=Path(), help="directory to write into (default: cwd)")
  parser.add_argument(
    "--lang", choices=("c", "cpp"), default="c", help="header language: C structs and f_call (f.h), or C++ Buffer types in a namespace (f.hpp)"
  )
  parser.add_argument(
    "--casadi",
    action="store_true",
    help="also export the CasADi 3.8 compatible symbols (f_n_in, f_sparsity_out, f_work, ...) and hand sparse outputs over in compressed-column order",
  )
  parser.add_argument("--cpu", choices=CPU_LEVELS, default="generic", help="CPU baseline; native is host-local")
  parser.add_argument("--vector-width", choices=("auto", "1", "2", "4", "8"), default="auto")
  parser.add_argument("--dialect", choices=("gnu", "c"), default="gnu")
  parser.add_argument("--vector-libm", choices=("none", "glibc"), default="none")
  parser.add_argument("--reciprocal", action="store_true", help="allow reciprocal multiplication, including changed rounding and overflow")
  parser.add_argument("--frame-budget", type=int, default=65536, help="estimated frame budget in bytes; zero spills all buffers")
  args = parser.parse_args(argv)
  for target in args.targets:
    if not target.partition(":")[2]:
      parser.error(f"target {target!r} is not module:attribute")
  cwd = str(Path.cwd())
  sys.path.insert(0, cwd)
  try:
    funs = []
    for target in args.targets:
      module_name, _, attr = target.partition(":")
      fun = getattr(importlib.import_module(module_name), attr)
      funs.append(fun if isinstance(fun, Function | ConcreteFunction | Solver) else fun())
    module = write_module(
      funs,
      args.out_dir,
      name=args.name,
      lang=args.lang,
      casadi=args.casadi,
      cpu=args.cpu,
      vector_width="auto" if args.vector_width == "auto" else int(args.vector_width),  # ty: ignore[invalid-argument-type]
      dialect=args.dialect,
      vector_libm=args.vector_libm,
      reciprocal=args.reciprocal,
      frame_budget=args.frame_budget,
    )
  finally:
    sys.path.remove(cwd)
  print(args.out_dir / module.header_name)
  print(args.out_dir / module.source_name)
  sizes = module.workspace_sizes
  print(f"sz_w: {module.workspace_size if len(sizes) == 1 else ' '.join(f'{name}={size}' for name, size in sizes.items())}")
  print(f"frame_bytes: {module.frame_bytes}")
  print(module.recipe.comment(module.source_name).rstrip())
  if module._libraries:
    print("build manifest: " + str(args.out_dir / f"{module.name}.build.json"))
  flags = module.recipe.link_flags
  if flags:
    print("link flags: " + " ".join(flags))


if __name__ == "__main__":
  main()
