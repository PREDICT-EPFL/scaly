"""Frozen C library build descriptions and concrete external function declarations."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Mapping, Sequence, overload

from ..ir.expr import Expr, ExprOp
from ..utils.names import NameScope, c_ident
from .concrete import ConcreteFunction
from .annotated import _read_spec
from .spec import _Spec, _Tuple


if TYPE_CHECKING:
  from typing_extensions import TypeForm
  from .annotated import Dual, Tup, _Dispatch, _SymbolicCall


def _files(value: Mapping[str, str] | Sequence[tuple[str, str]]) -> tuple[tuple[str, str], ...]:
  items = tuple(sorted(dict(value).items()))
  for name, source in items:
    if not name or Path(name).is_absolute() or ".." in Path(name).parts or "\\" in name or not isinstance(source, str):
      raise ValueError("library files need relative names without '..' and C source text")
  return items


@dataclass(frozen=True, slots=True)
class CLibrary:
  """Describe C sources compiled separately from a generated Scaly translation unit.

  ``sources`` and ``headers`` map relative file names to their text. The description copies them
  into immutable tuples. ``include_dirs`` names additional header directories. ``defines`` maps
  macro names to values, or ``None`` for a macro without a value. ``compile_flags`` uses clang's
  dialect and applies only to these sources. ``link`` contains library names such as ``"m"``,
  resolved by the selected toolchain, searching ``library_dirs`` before system directories.
  ``versions`` records user-supplied dependency versions.
  Source, headers, flags and resolved library content all contribute to the JIT cache key.
  """

  name: str
  sources: Mapping[str, str] | tuple[tuple[str, str], ...] = ()
  headers: Mapping[str, str] | tuple[tuple[str, str], ...] = ()
  include_dirs: tuple[str, ...] = ()
  library_dirs: tuple[str, ...] = ()
  defines: Mapping[str, str | int | None] | tuple[tuple[str, str | int | None], ...] = ()
  compile_flags: tuple[str, ...] = ()
  link: tuple[str, ...] = ()
  versions: Mapping[str, str] | tuple[tuple[str, str], ...] = ()

  def __post_init__(self) -> None:
    if not self.name:
      raise ValueError("CLibrary needs a non-empty name")
    for name in ("include_dirs", "library_dirs", "compile_flags", "link"):
      if isinstance(getattr(self, name), str):
        raise TypeError(f"CLibrary {name} needs a sequence of strings, not a bare string")
    object.__setattr__(self, "sources", _files(self.sources))
    object.__setattr__(self, "headers", _files(self.headers))
    if set(dict(self.sources)) & set(dict(self.headers)):
      raise ValueError("library source and header file names must be distinct")
    object.__setattr__(self, "include_dirs", tuple(str(Path(directory).resolve()) for directory in self.include_dirs))
    object.__setattr__(self, "library_dirs", tuple(str(Path(directory).resolve()) for directory in self.library_dirs))
    object.__setattr__(self, "defines", tuple(sorted((name, None if value is None else str(value)) for name, value in dict(self.defines).items())))
    object.__setattr__(self, "compile_flags", tuple(self.compile_flags))
    object.__setattr__(self, "link", tuple(self.link))
    object.__setattr__(self, "versions", tuple(sorted(dict(self.versions).items())))
    for name in self.link:
      if not name or name.startswith("-") or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_+-." for c in name):
        raise ValueError(f"link needs library names, not linker flags or paths: {name!r}")


@dataclass(frozen=True, eq=False)
class _Extern[Parameters, Result]:
  library: CLibrary
  name: str
  input_spec: _Spec
  output_spec: _Spec
  workspace: int
  nodes: ClassVar[tuple[Expr, ...]] = ()
  descriptor: ClassVar[None] = None
  rules: ClassVar[None] = None

  if TYPE_CHECKING:

    def _declarations(self) -> tuple[Parameters, Result]: ...

    __call__ = _Dispatch()
    symbolic_call = _SymbolicCall()

  @cached_property
  def inputs(self) -> tuple[Expr, ...]:
    return self.input_spec.flatten_symbolic(self.input_spec.symbols(), self.name)

  @cached_property
  def outputs(self) -> tuple[Expr, ...]:
    return self.output_spec.flatten_symbolic(self.output_spec.symbols(), self.name)

  @property
  def results(self) -> tuple[Expr, ...]:
    return self.outputs

  @property
  def input_names(self) -> tuple[str, ...]:
    return self.input_spec.names

  @property
  def output_names(self) -> tuple[str, ...]:
    return self.output_spec.names

  @property
  def signature(self) -> tuple:
    return self.input_spec.types, self.input_spec.layouts, self.output_spec.types, self.output_spec.layouts, self.workspace

  def _call(self, actuals: Sequence[Expr]) -> tuple[Expr, ...]:
    return tuple(
      Expr(
        ExprOp.EXTERN,
        tuple(actuals),
        replace(out.type, diff=out.type.diff and any(arg.type.diff for arg in actuals)),
        attrs={"callee": self, "output": i},
      )
      for i, out in enumerate(self.outputs)
    )

  @cached_property
  def _function(self) -> ConcreteFunction:
    return ConcreteFunction.build(f"{self.name}_extern", self.input_spec, self.inputs, self.output_spec, self._call(self.inputs))

  if not TYPE_CHECKING:

    def symbolic_call(self, *args: Any) -> Any:
      return self.output_spec.unflatten(self._call(self.input_spec.flatten_symbolic(args, self.name)))

    def __call__(self, *args: Any) -> Any:
      return self.symbolic_call(*args) if self.input_spec.is_symbolic(args) else self._function(*args)


# fmt: off
@overload
def extern[R: Dual[Any, Any]](library: CLibrary, symbol: str, *, inputs: tuple[()], outputs: TypeForm[R], workspace: int = 0) -> _Extern[Tup[()], R]: ...
@overload
def extern[A: Dual[Any, Any], R: Dual[Any, Any]](library: CLibrary, symbol: str, *, inputs: tuple[TypeForm[A]], outputs: TypeForm[R], workspace: int = 0) -> _Extern[Tup[A], R]: ...
@overload
def extern[A: Dual[Any, Any], B: Dual[Any, Any], R: Dual[Any, Any]](library: CLibrary, symbol: str, *, inputs: tuple[TypeForm[A], TypeForm[B]], outputs: TypeForm[R], workspace: int = 0) -> _Extern[Tup[A, B], R]: ...
@overload
def extern[A: Dual[Any, Any], B: Dual[Any, Any], C: Dual[Any, Any], R: Dual[Any, Any]](library: CLibrary, symbol: str, *, inputs: tuple[TypeForm[A], TypeForm[B], TypeForm[C]], outputs: TypeForm[R], workspace: int = 0) -> _Extern[Tup[A, B, C], R]: ...
@overload
def extern[A: Dual[Any, Any], B: Dual[Any, Any], C: Dual[Any, Any], D: Dual[Any, Any], R: Dual[Any, Any]](library: CLibrary, symbol: str, *, inputs: tuple[TypeForm[A], TypeForm[B], TypeForm[C], TypeForm[D]], outputs: TypeForm[R], workspace: int = 0) -> _Extern[Tup[A, B, C, D], R]: ...
@overload
def extern[A: Dual[Any, Any], B: Dual[Any, Any], C: Dual[Any, Any], D: Dual[Any, Any], E: Dual[Any, Any], R: Dual[Any, Any]](library: CLibrary, symbol: str, *, inputs: tuple[TypeForm[A], TypeForm[B], TypeForm[C], TypeForm[D], TypeForm[E]], outputs: TypeForm[R], workspace: int = 0) -> _Extern[Tup[A, B, C, D, E], R]: ...
@overload
def extern[A: Dual[Any, Any], B: Dual[Any, Any], C: Dual[Any, Any], D: Dual[Any, Any], E: Dual[Any, Any], F: Dual[Any, Any], R: Dual[Any, Any]](library: CLibrary, symbol: str, *, inputs: tuple[TypeForm[A], TypeForm[B], TypeForm[C], TypeForm[D], TypeForm[E], TypeForm[F]], outputs: TypeForm[R], workspace: int = 0) -> _Extern[Tup[A, B, C, D, E, F], R]: ...
@overload
def extern[A: Dual[Any, Any], B: Dual[Any, Any], C: Dual[Any, Any], D: Dual[Any, Any], E: Dual[Any, Any], F: Dual[Any, Any], G: Dual[Any, Any], R: Dual[Any, Any]](library: CLibrary, symbol: str, *, inputs: tuple[TypeForm[A], TypeForm[B], TypeForm[C], TypeForm[D], TypeForm[E], TypeForm[F], TypeForm[G]], outputs: TypeForm[R], workspace: int = 0) -> _Extern[Tup[A, B, C, D, E, F, G], R]: ...
@overload
def extern[A: Dual[Any, Any], B: Dual[Any, Any], C: Dual[Any, Any], D: Dual[Any, Any], E: Dual[Any, Any], F: Dual[Any, Any], G: Dual[Any, Any], H: Dual[Any, Any], R: Dual[Any, Any]](library: CLibrary, symbol: str, *, inputs: tuple[TypeForm[A], TypeForm[B], TypeForm[C], TypeForm[D], TypeForm[E], TypeForm[F], TypeForm[G], TypeForm[H]], outputs: TypeForm[R], workspace: int = 0) -> _Extern[Tup[A, B, C, D, E, F, G, H], R]: ...
@overload
def extern[S, N, R: Dual[Any, Any]](library: CLibrary, symbol: str, *, inputs: tuple[TypeForm[Dual[S, N]], ...], outputs: TypeForm[R], workspace: int = 0) -> _Extern[Dual[tuple[S, ...], tuple[N, ...]], R]: ...
# fmt: on
def extern(library: CLibrary, symbol: str, *, inputs: tuple[Any, ...], outputs: Any, workspace: int = 0) -> _Extern[Any, Any]:
  """Declare a concrete external C function and return its callable.

  Supply one annotation per positional parameter and a result annotation. Every leaf must have a concrete shape, dtype and stored pattern. The C symbol
  returns ``void`` and takes one ``const T*`` per input leaf, one ``T*`` per output leaf, then
  ``double* w`` with ``workspace`` doubles of scratch, or ``NULL`` when ``workspace=0``.
  Leaves follow each spec's flatten order. Sparse buffers use their declared layout.
  The generated calling convention currently supports float64 leaves only.

  Calls must be deterministic and reentrant: read-only inputs, fully written outputs, no retained
  pointers, hidden state or aliased buffers. Report failure as an ordinary output. A symbolic call
  builds one EXTERN node per output, sharing one invocation. A numerical call compiles a wrapper.
  Active differentiation raises unless a wrapping Function has ``sc.custom_derivative`` rules.
  """
  if not isinstance(library, CLibrary):
    raise TypeError("extern needs a CLibrary")
  if c_ident(symbol) != symbol or NameScope().reserved(symbol):
    raise ValueError(f"extern needs a non-reserved C symbol, got {symbol!r}")
  if type(workspace) is not int or workspace < 0:
    raise ValueError("extern workspace must be a nonnegative number of doubles")
  parameters = _Tuple(tuple(_read_spec(hint, f"in{i}", symbol) for i, hint in enumerate(inputs)))
  result = _read_spec(outputs, symbol, symbol, output=True)
  if parameters.has_holes or result.has_holes:
    raise ValueError("extern signatures must be concrete, without shape holes")
  if not result.size:
    raise ValueError("extern needs at least one output")
  return _Extern(library, symbol, parameters, result, workspace)
