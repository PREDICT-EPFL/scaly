"""Annotated function signatures: ``Tup``, ``tup`` and the reader that turns annotations into trees."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING, Annotated, Any, Mapping, Protocol, TypeAliasType, cast, get_args, get_origin, get_type_hints, overload

import numpy as np

from ..ir.expr import Expr, Inv
from ..ir.layout import SparseLayout
from ..ir.types import TensorType, as_shape, dtypes
from .tree import NumericalArray, Tree, _G, _Hole, _Leaf, _pattern_hole, arg, parameter_list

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
type AnyTensor = Annotated[Expr[NumericalArray], _Hole(shape_hole=True, dtype_hole=True, pattern_hole=True)]
"""A tensor whose shape, dtype and stored pattern are bound together at each specialization."""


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


class Dual[S, N](Protocol):
  """A declaration read two ways: ``S`` in a symbolic call and ``N`` in a numerical one."""

  @property
  def __sym__(self) -> Inv[S]: ...
  @property
  def __num__(self) -> Inv[N]: ...


if TYPE_CHECKING:

  class _Invalid:
    """What a tuple of more than eight items, or of an item without two interpretations, projects to."""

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
  """A tuple in a ``@function`` annotation: a group of its items.

  Callers pass and receive plain tuples. A body returns one with ``tup``.
  A single output leaf defaults to the function name, even inside a tuple.
  Multiple leaves default to ``out0``, ``out1`` and so on in flat order.
  """

  if TYPE_CHECKING:
    __sym__ = _TupSym()
    __num__ = _TupNum()


if TYPE_CHECKING:

  class _AppendSym:
    @overload
    def __get__[*Ss, S](self, inst: Append[Tree[tuple[*Ss], Any], HasSym[S]], owner: Any = None) -> Inv[tuple[*Ss, S]]: ...
    @overload
    def __get__(self, inst: object, owner: Any = None) -> _Invalid: ...
    def __get__(self, inst: Any, owner: Any = None) -> Any: ...

  class _AppendNum:
    @overload
    def __get__[*Ns, N](self, inst: Append[Tree[Any, tuple[*Ns]], HasNum[N]], owner: Any = None) -> Inv[tuple[*Ns, N]]: ...
    @overload
    def __get__(self, inst: object, owner: Any = None) -> _Invalid: ...
    def __get__(self, inst: Any, owner: Any = None) -> Any: ...


class Append[Parameters, Last]:
  """The parameters of a ``Tree`` parameter list followed by one more, as a seeded derivative takes them.

  It exists for the checker only: ty cannot unpack a parameter list it reads through ``Dual``, but
  it can unpack the ``Tree`` a transform projects that list to.
  """

  if TYPE_CHECKING:

    def _parameters(self) -> Parameters: ...
    def _last(self) -> Last: ...

    __sym__ = _AppendSym()
    __num__ = _AppendNum()


def tup[*Ts](*items: *Ts) -> Tup[*Ts]:
  """Return ``items`` as the tuple a body annotated ``-> Tup[...]`` returns."""
  return cast(Tup[*Ts], items)


def _unalias(hint: Any, seen: set[TypeAliasType] | None = None) -> Any:
  # get_type_hints preserves aliases declared with the type statement.
  while isinstance(hint, TypeAliasType) and hint is not NumericalArray:
    if seen is None:
      seen = set()
    if hint in seen:
      raise TypeError(f"recursive function annotation {hint}")
    seen.add(hint)
    hint = hint.__value__
  return hint


def _is_dense(storage: Any) -> bool:
  storage = _unalias(storage)
  if storage is np.ndarray:
    return True
  if storage is NumericalArray:
    return False
  raise TypeError(f"Expr storage must be np.ndarray or NumericalArray, got {storage!r}")


def _leaf(annotation: Any, name: str, what: str, output: bool) -> Tree[Any, Any]:
  metadata: tuple[Any, ...] = ()
  seen: set[TypeAliasType] = set()
  while get_origin(annotation) is Annotated:
    annotation, *rest = get_args(annotation)
    annotation = _unalias(annotation, seen)
    metadata = (*rest, *metadata)
  if get_origin(annotation) is Tup:
    raise TypeError(f"{what}: apply metadata to the individual leaves of Tup {name!r}")
  if get_origin(annotation) is not Expr:
    raise TypeError(f"{what}: annotate {name!r} as Expr[np.ndarray], Expr[NumericalArray] or a Tup of them, got {annotation!r}")
  (storage,) = get_args(annotation)
  dense = _is_dense(storage)
  shape: Any = None
  template: _Hole | None = None
  declared: Tree[Any, Any] | None = None
  label = None
  parameter = False
  for item in metadata:
    if item is Parameter:
      if output:
        raise TypeError(f"{what}: Parameter applies only to inputs")
      parameter = True
    elif isinstance(item, _Leaf):
      if any(part is Parameter for part in metadata):
        raise TypeError(f"{what}: cannot combine Parameter with sc.arg for {name!r}. Set diff=False on its TensorType")
      if len(metadata) != 1 and not (len(metadata) == 2 and template is not None and template.dtype_hole):
        raise TypeError(f"{what}: an sc.arg leaf already declares the name and shape of {name!r}")
      declared = item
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
      raise TypeError(f"{what}: {name!r} has unsupported metadata {item!r}; use a shape, a TensorType, a name or an sc.arg leaf")
  if label is not None:
    name = label
  if declared is not None:
    leaf = declared
  elif template is not None and not isinstance(shape, TensorType):
    if shape is None:
      leaf = _Leaf(name, template)
    else:
      dims = as_shape(shape)
      template.check_rank(name, dims)
      leaf = _Leaf(name, TensorType(dims, template.dtype), dtype=... if template.dtype_hole else None, pattern=... if template.pattern_hole else None)
  elif template is not None and not template.dtype_hole:
    raise TypeError(f"{what}: {name!r} already fixes its dtype, supply only a shape")
  elif dense:
    leaf = arg(name, shape)
  else:
    pattern = isinstance(shape, TensorType) and shape.pattern is not None
    leaf = arg(name, shape) if pattern else arg(name, shape, pattern=...)
  if dense and output and leaf.decls[0] is None:
    # A shapeless output tree would otherwise accept sparse storage too.
    return _Leaf(leaf.names[0], _Hole(shape_hole=True, dtype_hole=True), layout=leaf._layout_decls[0])
  if dense and (_pattern_hole(leaf.decls[0]) or isinstance(leaf.layouts[0], SparseLayout)):
    raise TypeError(f"{what}: {name!r} is sparse; annotate it Expr[NumericalArray]")
  if parameter:
    return _Leaf(name, replace(leaf.decls[0] or _Hole(shape_hole=True), diff=False))
  return leaf


def _tree(annotation: Any, name: str, what: str, *, output: bool = False, offset: int = 0) -> Tree[Any, Any]:
  annotation = _unalias(annotation)
  if get_origin(annotation) is Tup or annotation is Tup:
    items = get_args(annotation)
    if not items:
      raise TypeError(f"{what}: {name!r} is an empty Tup")
    parts = []
    for i, item in enumerate(items):
      child = (name if len(items) == 1 else f"out{offset}") if output else f"{name}_{i}"
      part = _tree(item, child, what, output=output, offset=offset)
      parts.append(part)
      offset += part.size
    return _G(tuple(parts))
  return _leaf(annotation, name, what, output)


def signature(fn: Callable[..., Any], name: str, localns: Mapping[str, Any]) -> tuple[tuple[Tree[Any, Any], ...], Any] | None:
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
  trees = []
  for parameter in parameters.values():
    if parameter.kind not in (parameter.POSITIONAL_ONLY, parameter.POSITIONAL_OR_KEYWORD) or parameter.default is not parameter.empty:
      raise TypeError(f"{name}: parameter {parameter.name!r} must be positional and have no default")
    if parameter.name not in hints:
      raise TypeError(f"{name}: parameter {parameter.name!r} needs an annotation")
    trees.append(_tree(hints[parameter.name], parameter.name, name))
  return tuple(trees), hints.get("return")


def declarations(fn: Callable[..., Any], name: str, localns: Mapping[str, Any]) -> tuple[Tree[Any, Any], Tree[Any, Any] | None] | None:
  """Build the function trees. A missing return annotation leaves outputs to tracing."""
  declared = signature(fn, name, localns)
  if declared is None:
    return None
  inputs, result = declared
  return parameter_list(inputs), None if result is None else _tree(result, name, name, output=True)
