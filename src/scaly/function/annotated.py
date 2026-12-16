"""Read tensor and tuple annotations into function specs."""

from __future__ import annotations

import inspect
from types import FrameType
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import (
  TYPE_CHECKING,
  Annotated,
  Any,
  Mapping,
  Protocol,
  TypeAliasType,
  cast,
  get_args,
  get_origin,
  get_type_hints,
  overload,
)

import numpy as np

from ..ir.expr import Expr, Inv
from ..ir.layout import Layout as BufferLayout
from ..ir.types import TensorType, as_shape, dtypes
from .spec import SparseArray, NumericalArray, _Spec, _Tuple, _Hole, _Leaf, _pattern_hole

if TYPE_CHECKING:
  from typing_extensions import TypeForm


@dataclass(frozen=True, slots=True)
class Layout:
  """Set the buffer order of an annotated tensor, including an explicit sparse coordinate order."""

  order: BufferLayout


ColumnMajor = Layout("column-major")
"""Store each dense matrix by column."""
RowMajor = Layout("row-major")
"""Store each dense matrix by row."""
CSR = Layout("csr")
"""Store sparse entries by row."""
CSC = Layout("csc")
"""Store sparse entries by column."""


type Scalar32 = Annotated[Expr[np.ndarray], TensorType((), dtypes.float32)]
"""A float32 scalar."""
type VectorXf = Annotated[Expr[np.ndarray], _Hole(dtype=dtypes.float32, shape_hole=True, rank=1)]
"""A dense float32 vector of any size."""
type Vector1f = Annotated[VectorXf, 1]
"""A dense float32 vector of shape (1,)."""
type Vector2f = Annotated[VectorXf, 2]
"""A dense float32 vector of shape (2,)."""
type Vector3f = Annotated[VectorXf, 3]
"""A dense float32 vector of shape (3,)."""
type Vector4f = Annotated[VectorXf, 4]
"""A dense float32 vector of shape (4,)."""
type Vector5f = Annotated[VectorXf, 5]
"""A dense float32 vector of shape (5,)."""
type MatrixXf = Annotated[Expr[np.ndarray], _Hole(dtype=dtypes.float32, shape_hole=True, rank=2)]
"""A dense float32 matrix of any size."""
type Matrix22f = Annotated[MatrixXf, (2, 2)]
"""A dense float32 matrix of shape (2, 2)."""
type Matrix33f = Annotated[MatrixXf, (3, 3)]
"""A dense float32 matrix of shape (3, 3)."""
type Matrix44f = Annotated[MatrixXf, (4, 4)]
"""A dense float32 matrix of shape (4, 4)."""
type Scalar64 = Annotated[Expr[np.ndarray], TensorType((), dtypes.float64)]
"""A float64 scalar."""
type VectorXd = Annotated[Expr[np.ndarray], _Hole(dtype=dtypes.float64, shape_hole=True, rank=1)]
"""A dense float64 vector of any size."""
type Vector1d = Annotated[VectorXd, 1]
"""A dense float64 vector of shape (1,)."""
type Vector2d = Annotated[VectorXd, 2]
"""A dense float64 vector of shape (2,)."""
type Vector3d = Annotated[VectorXd, 3]
"""A dense float64 vector of shape (3,)."""
type Vector4d = Annotated[VectorXd, 4]
"""A dense float64 vector of shape (4,)."""
type Vector5d = Annotated[VectorXd, 5]
"""A dense float64 vector of shape (5,)."""
type MatrixXd = Annotated[Expr[np.ndarray], _Hole(dtype=dtypes.float64, shape_hole=True, rank=2)]
"""A dense float64 matrix of any size."""
type Matrix22d = Annotated[MatrixXd, (2, 2)]
"""A dense float64 matrix of shape (2, 2)."""
type Matrix33d = Annotated[MatrixXd, (3, 3)]
"""A dense float64 matrix of shape (3, 3)."""
type Matrix44d = Annotated[MatrixXd, (4, 4)]
"""A dense float64 matrix of shape (4, 4)."""
type DenseTensor = Annotated[Expr[np.ndarray], _Hole(shape_hole=True, dtype_hole=True)]
"""A dense tensor whose shape and dtype come from the call."""
type SparseTensor = Annotated[Expr[SparseArray], _Hole(shape_hole=True, dtype_hole=True, pattern_hole=True, sparse_only=True)]
"""A SciPy sparse tensor. Its shape, dtype and stored pattern can be bound by the call."""
type AnyTensor = Annotated[Expr[NumericalArray], _Hole(shape_hole=True, dtype_hole=True, pattern_hole=True)]
"""A tensor whose shape, dtype and stored pattern are bound together at each specialization."""


class CStruct:
  """Mark a tuple for the grouped C entry without changing its Python signature."""


class Parameter:
  """Set ``diff=False`` on a runtime input with ``Annotated[State, sc.Parameter]``.

  Explicit derivative requests still work. Use ``stop_gradient`` to block derivatives.
  """


class HasSym[S](Protocol):
  """Anything whose symbolic interpretation is ``S``."""

  @property
  def __sym__(self) -> Inv[S]: ...


class HasNum[N](Protocol):
  """Anything whose numerical interpretation is ``N``."""

  @property
  def __num__(self) -> Inv[N]: ...


class Dual[S, N](HasSym[S], HasNum[N], Protocol):
  """The symbolic and numerical interpretations of a declaration."""


if TYPE_CHECKING:

  class _Invalid:
    """The projection of an unsupported tuple declaration."""

  # One case per width: the projection of a tuple is the tuple of its items' projections.
  # fmt: off
  class _TupSym:
    @overload
    def __get__(self, inst: Tup[()], owner: Any = None) -> Inv[tuple[()]]: ...
    @overload
    def __get__[A](self, inst: Tup[HasSym[A]], owner: Any = None) -> Inv[tuple[A]]: ...
    @overload
    def __get__[A, B](self, inst: Tup[HasSym[A], HasSym[B]], owner: Any = None) -> Inv[tuple[A, B]]: ...
    @overload
    def __get__[A, B, C](self, inst: Tup[HasSym[A], HasSym[B], HasSym[C]], owner: Any = None) -> Inv[tuple[A, B, C]]: ...
    @overload
    def __get__[A, B, C, D](self, inst: Tup[HasSym[A], HasSym[B], HasSym[C], HasSym[D]], owner: Any = None) -> Inv[tuple[A, B, C, D]]: ...
    @overload
    def __get__[A, B, C, D, E](self, inst: Tup[HasSym[A], HasSym[B], HasSym[C], HasSym[D], HasSym[E]], owner: Any = None) -> Inv[tuple[A, B, C, D, E]]: ...
    @overload
    def __get__[A, B, C, D, E, F](self, inst: Tup[HasSym[A], HasSym[B], HasSym[C], HasSym[D], HasSym[E], HasSym[F]], owner: Any = None) -> Inv[tuple[A, B, C, D, E, F]]: ...
    @overload
    def __get__[A, B, C, D, E, F, G](self, inst: Tup[HasSym[A], HasSym[B], HasSym[C], HasSym[D], HasSym[E], HasSym[F], HasSym[G]], owner: Any = None) -> Inv[tuple[A, B, C, D, E, F, G]]: ...
    @overload
    def __get__[A, B, C, D, E, F, G, H](self, inst: Tup[HasSym[A], HasSym[B], HasSym[C], HasSym[D], HasSym[E], HasSym[F], HasSym[G], HasSym[H]], owner: Any = None) -> Inv[tuple[A, B, C, D, E, F, G, H]]: ...
    @overload
    def __get__(self, inst: object, owner: Any = None) -> _Invalid: ...
    def __get__(self, inst: Any, owner: Any = None) -> Any: ...

  class _TupNum:
    @overload
    def __get__(self, inst: Tup[()], owner: Any = None) -> Inv[tuple[()]]: ...
    @overload
    def __get__[A](self, inst: Tup[HasNum[A]], owner: Any = None) -> Inv[tuple[A]]: ...
    @overload
    def __get__[A, B](self, inst: Tup[HasNum[A], HasNum[B]], owner: Any = None) -> Inv[tuple[A, B]]: ...
    @overload
    def __get__[A, B, C](self, inst: Tup[HasNum[A], HasNum[B], HasNum[C]], owner: Any = None) -> Inv[tuple[A, B, C]]: ...
    @overload
    def __get__[A, B, C, D](self, inst: Tup[HasNum[A], HasNum[B], HasNum[C], HasNum[D]], owner: Any = None) -> Inv[tuple[A, B, C, D]]: ...
    @overload
    def __get__[A, B, C, D, E](self, inst: Tup[HasNum[A], HasNum[B], HasNum[C], HasNum[D], HasNum[E]], owner: Any = None) -> Inv[tuple[A, B, C, D, E]]: ...
    @overload
    def __get__[A, B, C, D, E, F](self, inst: Tup[HasNum[A], HasNum[B], HasNum[C], HasNum[D], HasNum[E], HasNum[F]], owner: Any = None) -> Inv[tuple[A, B, C, D, E, F]]: ...
    @overload
    def __get__[A, B, C, D, E, F, G](self, inst: Tup[HasNum[A], HasNum[B], HasNum[C], HasNum[D], HasNum[E], HasNum[F], HasNum[G]], owner: Any = None) -> Inv[tuple[A, B, C, D, E, F, G]]: ...
    @overload
    def __get__[A, B, C, D, E, F, G, H](self, inst: Tup[HasNum[A], HasNum[B], HasNum[C], HasNum[D], HasNum[E], HasNum[F], HasNum[G], HasNum[H]], owner: Any = None) -> Inv[tuple[A, B, C, D, E, F, G, H]]: ...
    @overload
    def __get__(self, inst: object, owner: Any = None) -> _Invalid: ...
    def __get__(self, inst: Any, owner: Any = None) -> Any: ...
  # fmt: on


class Tup[*Ts](tuple[*Ts]):
  """A tuple of one to eight declarations in a function signature.

  Callers pass and receive plain tuples. A body returns one with ``tup``.
  A single output leaf defaults to the function name, even inside a tuple.
  Multiple leaves default to ``out0``, ``out1`` and so on in flat order.
  """

  # fmt: off
  @staticmethod
  @overload
  def of[A](a: TypeForm[A], /, *, name: str | None = None, c_struct: bool = False) -> TypeForm[Tup[A]]: ...
  @staticmethod
  @overload
  def of[A, B](a: TypeForm[A], b: TypeForm[B], /, *, name: str | None = None, c_struct: bool = False) -> TypeForm[Tup[A, B]]: ...
  @staticmethod
  @overload
  def of[A, B, C](a: TypeForm[A], b: TypeForm[B], c: TypeForm[C], /, *, name: str | None = None, c_struct: bool = False) -> TypeForm[Tup[A, B, C]]: ...
  @staticmethod
  @overload
  def of[A, B, C, D](a: TypeForm[A], b: TypeForm[B], c: TypeForm[C], d: TypeForm[D], /, *, name: str | None = None, c_struct: bool = False) -> TypeForm[Tup[A, B, C, D]]: ...
  @staticmethod
  @overload
  def of[A, B, C, D, E](a: TypeForm[A], b: TypeForm[B], c: TypeForm[C], d: TypeForm[D], e: TypeForm[E], /, *, name: str | None = None, c_struct: bool = False) -> TypeForm[Tup[A, B, C, D, E]]: ...
  @staticmethod
  @overload
  def of[A, B, C, D, E, F](a: TypeForm[A], b: TypeForm[B], c: TypeForm[C], d: TypeForm[D], e: TypeForm[E], f: TypeForm[F], /, *, name: str | None = None, c_struct: bool = False) -> TypeForm[Tup[A, B, C, D, E, F]]: ...
  @staticmethod
  @overload
  def of[A, B, C, D, E, F, G](a: TypeForm[A], b: TypeForm[B], c: TypeForm[C], d: TypeForm[D], e: TypeForm[E], f: TypeForm[F], g: TypeForm[G], /, *, name: str | None = None, c_struct: bool = False) -> TypeForm[Tup[A, B, C, D, E, F, G]]: ...
  @staticmethod
  @overload
  def of[A, B, C, D, E, F, G, H](a: TypeForm[A], b: TypeForm[B], c: TypeForm[C], d: TypeForm[D], e: TypeForm[E], f: TypeForm[F], g: TypeForm[G], h: TypeForm[H], /, *, name: str | None = None, c_struct: bool = False) -> TypeForm[Tup[A, B, C, D, E, F, G, H]]: ...
  @staticmethod
  @overload
  def of[S, N](*items: TypeForm[Dual[S, N]], name: str | None = None, c_struct: bool = False) -> TypeForm[Dual[tuple[S, ...], tuple[N, ...]]]: ...
  @staticmethod
  @overload
  def of(*items: TypeForm[Dual[Any, Any]], name: str | None = None, c_struct: bool = False) -> TypeForm[Dual[tuple[Any, ...], tuple[Any, ...]]]: ...
  # fmt: on
  @staticmethod
  def of(*items: Any, name: str | None = None, c_struct: bool = False) -> Any:
    """Build a tuple annotation. The name prefixes leaf names and c_struct requests a grouped C argument."""
    declaration = cast(Any, Tup)[items]
    if name is not None:
      declaration = cast(Any, Annotated)[declaration, name]
    return cast(Any, Annotated)[declaration, CStruct] if c_struct else declaration

  if TYPE_CHECKING:
    __sym__ = _TupSym()
    __num__ = _TupNum()


if TYPE_CHECKING:

  class _AppendSym:
    @overload
    def __get__[*Ss, S](self, inst: Append[tuple[*Ss], Any, HasSym[S]], owner: Any = None) -> Inv[tuple[*Ss, S]]: ...
    @overload
    def __get__(self, inst: object, owner: Any = None) -> _Invalid: ...
    def __get__(self, inst: Any, owner: Any = None) -> Any: ...

  class _AppendNum:
    @overload
    def __get__[*Ns, N](self, inst: Append[Any, tuple[*Ns], HasNum[N]], owner: Any = None) -> Inv[tuple[*Ns, N]]: ...
    @overload
    def __get__(self, inst: object, owner: Any = None) -> _Invalid: ...
    def __get__(self, inst: Any, owner: Any = None) -> Any: ...


class Append[Symbolic, Numerical, Last]:
  """Add a seed or multiplier to both argument lists of a derivative."""

  if TYPE_CHECKING:

    def _symbolic(self) -> Symbolic: ...
    def _numerical(self) -> Numerical: ...
    def _last(self) -> Last: ...

    __sym__ = _AppendSym()
    __num__ = _AppendNum()


def tup[*Ts](*items: *Ts) -> Tup[*Ts]:
  """Return ``items`` as the tuple a body annotated ``-> Tup[...]`` returns."""
  return cast(Tup[*Ts], items)


def _unalias(hint: Any, seen: set[TypeAliasType] | None = None) -> Any:
  # get_type_hints preserves aliases declared with the type statement.
  while isinstance(hint, TypeAliasType) and hint is not NumericalArray and hint is not SparseArray:
    if seen is None:
      seen = set()
    if hint in seen:
      raise TypeError(f"recursive function annotation {hint}")
    seen.add(hint)
    hint = hint.__value__
  return hint


def _leaf(annotation: Any, metadata: tuple[Any, ...], name: str, what: str, output: bool) -> _Spec:
  if get_origin(annotation) is not Expr:
    raise TypeError(f"{what}: annotate {name!r} as Expr[np.ndarray], Expr[NumericalArray] or a Tup of them, got {annotation!r}")
  (storage,) = get_args(annotation)
  storage = _unalias(storage)
  if storage not in (np.ndarray, NumericalArray, SparseArray):
    raise TypeError(f"Expr storage must be np.ndarray, SparseArray or NumericalArray, got {storage!r}")
  dense = storage is np.ndarray
  shape: Any = None
  template: _Hole | None = None
  layout: Layout | None = None
  label = None
  parameter = False
  for item in metadata:
    if item is Parameter:
      if output:
        raise TypeError(f"{what}: Parameter applies only to inputs")
      parameter = True
    elif isinstance(item, Layout):
      if layout is not None:
        raise TypeError(f"{what}: multiple layouts for {name!r}")
      layout = item
    elif isinstance(item, str):
      if label is not None:
        raise TypeError(f"{what}: multiple names for {name!r}")
      label = item
    elif isinstance(item, _Hole):
      template = item
    elif isinstance(item, int | tuple | TensorType):
      if shape is not None:
        raise TypeError(f"{what}: multiple shapes for {name!r}")
      shape = item
    else:
      raise TypeError(f"{what}: {name!r} has unsupported metadata {item!r}; use a shape, a TensorType, a name or a Layout")
  if label is not None:
    name = label
  if storage is SparseArray and template is None:
    template = _Hole(shape_hole=True, pattern_hole=True, sparse_only=True)
  order = layout.order if layout else None
  if isinstance(shape, TensorType):
    if template is not None and not template.dtype_hole and not template.sparse_only:
      raise TypeError(f"{what}: {name!r} already fixes its dtype, supply only a shape")
    if template is not None and template.sparse_only and shape.pattern is None:
      raise TypeError(f"{what}: {name!r} requires a TensorType with a stored pattern")
    decl = shape
    if not dense and template is None and shape.pattern is None:
      decl = _Hole(shape.shape, shape.dtype, shape.diff, pattern_hole=True)
  elif shape is None:
    decl = template
    if decl is None and (output or not dense):
      decl = _Hole(shape_hole=True, dtype_hole=dense, pattern_hole=not dense)
  else:
    dims = as_shape(shape)
    if template is not None:
      template.check_rank(name, dims)
    if template is not None and (template.dtype_hole or template.sparse_only):
      decl = replace(template, shape=dims, shape_hole=False)
    elif not dense:
      decl = _Hole(dims, pattern_hole=True)
    else:
      decl = TensorType(dims, template.dtype) if template is not None else TensorType(dims)
  if dense and decl is not None and (decl.pattern is not None or _pattern_hole(decl)):
    raise TypeError(f"{what}: {name!r} is sparse; annotate it Expr[NumericalArray]")
  if parameter:
    decl = replace(decl or _Hole(shape_hole=True), diff=False)
  return _Leaf(name, decl, layout=order)


def _read_spec(annotation: Any, name: str, what: str, *, output: bool = False, offset: int = 0) -> _Spec:
  alias = None
  metadata: tuple[Any, ...] = ()
  seen: set[TypeAliasType] = set()
  while True:
    if isinstance(annotation, TypeAliasType) and alias is None:
      alias = annotation.__name__.lower()
    annotation = _unalias(annotation, seen)
    if get_origin(annotation) is not Annotated:
      break
    annotation, *rest = get_args(annotation)
    metadata = (*rest, *metadata)
  if get_origin(annotation) is Tup or annotation is Tup:
    label = None
    grouped = False
    for item in metadata:
      if item is CStruct and not grouped:
        grouped = True
      elif isinstance(item, str) and item and label is None:
        label = item
      else:
        raise TypeError(f"{what}: a Tup accepts one nonempty name and one CStruct marker")
    items = get_args(annotation)
    if not items:
      raise TypeError(f"{what}: {name!r} is an empty Tup")
    if len(items) > 8:
      raise TypeError(f"Tup takes 1 to 8 items, got {len(items)}; nest for more")
    parts = []
    fields = []
    for i, item in enumerate(items):
      child = f"item{i}" if label else (name if len(items) == 1 else f"out{offset}") if output else f"{name}_{i}"
      part = _read_spec(item, child, what, output=output, offset=offset)
      if grouped:
        if isinstance(part, _Tuple):
          fields.append(part.struct or "")
        elif part.names[0] != child:
          fields.append(part.names[0])
        elif isinstance(item, TypeAliasType) and item.__module__ != __name__:
          fields.append(item.__name__.lower())
        else:
          fields.append(f"item{i}")
      parts.append(part)
      offset += part.size
    if label:
      parts = [part.relabel(label + "_") for part in parts]
    return _Tuple(tuple(parts), struct=(label or alias or name) if grouped else None, fields=tuple(fields))
  return _leaf(annotation, metadata, name, what, output)


def annotation_scope(frame: FrameType) -> Callable[[Callable[..., Any]], Mapping[str, Any]]:
  """Supply local aliases only for bodies defined in the decorating module."""
  module, localns = frame.f_globals, frame.f_locals
  return lambda fn: localns if getattr(fn, "__globals__", None) is module else {}


def signature(fn: Callable[..., Any], name: str, localns: Mapping[str, Any]) -> tuple[tuple[_Spec, ...], Any] | None:
  """Read positional inputs, leaving the return annotation to the respective decorator."""
  parameters = inspect.signature(fn).parameters
  try:
    hints = get_type_hints(fn, localns=dict(localns), include_extras=True)
  except NameError as exc:
    raise TypeError(f"{name}: cannot resolve annotation {exc.name!r}; define it in the decorating scope or at module level") from exc
  if not hints:
    return None
  if len(parameters) > 8:
    raise TypeError(f"{name}: annotated functions take at most 8 parameters; nest more in Tup")
  specs = []
  for parameter in parameters.values():
    if parameter.kind not in (parameter.POSITIONAL_ONLY, parameter.POSITIONAL_OR_KEYWORD) or parameter.default is not parameter.empty:
      raise TypeError(f"{name}: parameter {parameter.name!r} must be positional and have no default")
    if parameter.name not in hints:
      raise TypeError(f"{name}: parameter {parameter.name!r} needs an annotation")
    specs.append(_read_spec(hints[parameter.name], parameter.name, name))
  return tuple(specs), hints.get("return")


def declarations(fn: Callable[..., Any], name: str, localns: Mapping[str, Any]) -> tuple[_Spec, _Spec | None] | None:
  """Build the function specs. A missing return annotation leaves outputs to tracing."""
  declared = signature(fn, name, localns)
  if declared is None:
    return None
  inputs, result = declared
  return _Tuple(inputs), None if result is None else _read_spec(result, name, name, output=True)
