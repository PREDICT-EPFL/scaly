"""Read tensor and tuple annotations into function specs."""

from __future__ import annotations

import inspect
import re
import sys
from types import FrameType
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import (
  TYPE_CHECKING,
  Annotated,
  Any,
  Literal,
  Protocol,
  TypeAliasType,
  cast,
  get_args,
  get_origin,
  get_type_hints,
  overload,
)

import numpy as np

from ..ir.expr import Expr, Inv, is_named_tuple_type, reads_differently
from ..ir.layout import Layout as BufferLayout
from ..ir.types import TensorType, as_shape, dtypes
from .spec import (
  Array,
  SparseArray,
  NumericalArray,
  _Spec,
  _Tuple,
  _Variadic,
  _Hole,
  _Leaf,
  _pattern_hole,
)

if TYPE_CHECKING:
  from typing_extensions import TypeForm


@dataclass(frozen=True, slots=True)
class Layout:
  """Set the buffer order of an annotated tensor, including an explicit sparse coordinate order."""

  order: BufferLayout


type DerivativeLayout = BufferLayout | Layout


ColumnMajor = Layout("column-major")
"""Store each dense matrix by column."""
RowMajor = Layout("row-major")
"""Store each dense matrix by row."""
CSR = Layout("csr")
"""Store sparse entries by row."""
CSC = Layout("csc")
"""Store sparse entries by column."""


type Scalar32 = Annotated[Expr[Array], TensorType((), dtypes.float32)]
"""A float32 scalar."""
type VectorXf = Annotated[Expr[Array], _Hole(dtype=dtypes.float32, shape_hole=True, rank=1)]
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
type MatrixXf = Annotated[Expr[Array], _Hole(dtype=dtypes.float32, shape_hole=True, rank=2)]
"""A dense float32 matrix of any size."""
type Matrix22f = Annotated[MatrixXf, (2, 2)]
"""A dense float32 matrix of shape (2, 2)."""
type Matrix33f = Annotated[MatrixXf, (3, 3)]
"""A dense float32 matrix of shape (3, 3)."""
type Matrix44f = Annotated[MatrixXf, (4, 4)]
"""A dense float32 matrix of shape (4, 4)."""
type Scalar64 = Annotated[Expr[Array], TensorType((), dtypes.float64)]
"""A float64 scalar."""
type VectorXd = Annotated[Expr[Array], _Hole(dtype=dtypes.float64, shape_hole=True, rank=1)]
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
type MatrixXd = Annotated[Expr[Array], _Hole(dtype=dtypes.float64, shape_hole=True, rank=2)]
"""A dense float64 matrix of any size."""
type Matrix22d = Annotated[MatrixXd, (2, 2)]
"""A dense float64 matrix of shape (2, 2)."""
type Matrix33d = Annotated[MatrixXd, (3, 3)]
"""A dense float64 matrix of shape (3, 3)."""
type Matrix44d = Annotated[MatrixXd, (4, 4)]
"""A dense float64 matrix of shape (4, 4)."""
type DenseTensor = Annotated[Expr[Array], _Hole(shape_hole=True, dtype_hole=True)]
"""A dense tensor whose shape and dtype come from the call."""
type SparseTensor = Annotated[Expr[SparseArray], _Hole(shape_hole=True, dtype_hole=True, pattern_hole=True, sparse_only=True)]
"""A SciPy sparse tensor. Its shape, dtype and stored pattern can be bound by the call."""
type AnyTensor = Annotated[Expr[NumericalArray], _Hole(shape_hole=True, dtype_hole=True, pattern_hole=True)]
"""A tensor whose shape, dtype and stored pattern are bound together at each specialization."""


class CStruct:
  """Mark a tuple for the grouped C entry without changing its Python signature."""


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
  # ty cannot infer a TypeVarTuple through HasSym or HasNum. Match fixed arities before the dynamic fallback.
  # fmt: off
  class _SeededSym:
    @overload
    def __get__[Z](self, inst: Seeded[HasSym[tuple[()]], HasSym[Z]], owner: Any = None) -> Inv[tuple[Z]]: ...
    @overload
    def __get__[A, Z](self, inst: Seeded[HasSym[tuple[A]], HasSym[Z]], owner: Any = None) -> Inv[tuple[A, Z]]: ...
    @overload
    def __get__[A, B, Z](self, inst: Seeded[HasSym[tuple[A, B]], HasSym[Z]], owner: Any = None) -> Inv[tuple[A, B, Z]]: ...
    @overload
    def __get__[A, B, C, Z](self, inst: Seeded[HasSym[tuple[A, B, C]], HasSym[Z]], owner: Any = None) -> Inv[tuple[A, B, C, Z]]: ...
    @overload
    def __get__[A, B, C, D, Z](self, inst: Seeded[HasSym[tuple[A, B, C, D]], HasSym[Z]], owner: Any = None) -> Inv[tuple[A, B, C, D, Z]]: ...
    @overload
    def __get__[A, B, C, D, E, Z](self, inst: Seeded[HasSym[tuple[A, B, C, D, E]], HasSym[Z]], owner: Any = None) -> Inv[tuple[A, B, C, D, E, Z]]: ...
    @overload
    def __get__[A, B, C, D, E, F, Z](self, inst: Seeded[HasSym[tuple[A, B, C, D, E, F]], HasSym[Z]], owner: Any = None) -> Inv[tuple[A, B, C, D, E, F, Z]]: ...
    @overload
    def __get__[A, B, C, D, E, F, G, Z](self, inst: Seeded[HasSym[tuple[A, B, C, D, E, F, G]], HasSym[Z]], owner: Any = None) -> Inv[tuple[A, B, C, D, E, F, G, Z]]: ...
    @overload
    def __get__[A, B, C, D, E, F, G, H, Z](self, inst: Seeded[HasSym[tuple[A, B, C, D, E, F, G, H]], HasSym[Z]], owner: Any = None) -> Inv[tuple[A, B, C, D, E, F, G, H, Z]]: ...
    @overload
    def __get__[A, Z](self, inst: Seeded[HasSym[tuple[A, ...]], HasSym[Z]], owner: Any = None) -> Inv[tuple[A | Z, ...]]: ...
    @overload
    def __get__(self, inst: object, owner: Any = None) -> _Invalid: ...
    def __get__(self, inst: Any, owner: Any = None) -> Any: ...

  class _SeededNum:
    @overload
    def __get__[Z](self, inst: Seeded[HasNum[tuple[()]], HasNum[Z]], owner: Any = None) -> Inv[tuple[Z]]: ...
    @overload
    def __get__[A, Z](self, inst: Seeded[HasNum[tuple[A]], HasNum[Z]], owner: Any = None) -> Inv[tuple[A, Z]]: ...
    @overload
    def __get__[A, B, Z](self, inst: Seeded[HasNum[tuple[A, B]], HasNum[Z]], owner: Any = None) -> Inv[tuple[A, B, Z]]: ...
    @overload
    def __get__[A, B, C, Z](self, inst: Seeded[HasNum[tuple[A, B, C]], HasNum[Z]], owner: Any = None) -> Inv[tuple[A, B, C, Z]]: ...
    @overload
    def __get__[A, B, C, D, Z](self, inst: Seeded[HasNum[tuple[A, B, C, D]], HasNum[Z]], owner: Any = None) -> Inv[tuple[A, B, C, D, Z]]: ...
    @overload
    def __get__[A, B, C, D, E, Z](self, inst: Seeded[HasNum[tuple[A, B, C, D, E]], HasNum[Z]], owner: Any = None) -> Inv[tuple[A, B, C, D, E, Z]]: ...
    @overload
    def __get__[A, B, C, D, E, F, Z](self, inst: Seeded[HasNum[tuple[A, B, C, D, E, F]], HasNum[Z]], owner: Any = None) -> Inv[tuple[A, B, C, D, E, F, Z]]: ...
    @overload
    def __get__[A, B, C, D, E, F, G, Z](self, inst: Seeded[HasNum[tuple[A, B, C, D, E, F, G]], HasNum[Z]], owner: Any = None) -> Inv[tuple[A, B, C, D, E, F, G, Z]]: ...
    @overload
    def __get__[A, B, C, D, E, F, G, H, Z](self, inst: Seeded[HasNum[tuple[A, B, C, D, E, F, G, H]], HasNum[Z]], owner: Any = None) -> Inv[tuple[A, B, C, D, E, F, G, H, Z]]: ...
    @overload
    def __get__[A, Z](self, inst: Seeded[HasNum[tuple[A, ...]], HasNum[Z]], owner: Any = None) -> Inv[tuple[A | Z, ...]]: ...
    @overload
    def __get__(self, inst: object, owner: Any = None) -> _Invalid: ...
    def __get__(self, inst: Any, owner: Any = None) -> Any: ...
  # fmt: on

  class _SeededBare:
    @overload
    def __get__(self, inst: Seeded[_BareParams[Any], Any], owner: Any = None) -> Literal[True]: ...
    @overload
    def __get__(self, inst: object, owner: Any = None) -> Literal[False]: ...
    def __get__(self, inst: Any, owner: Any = None) -> Any: ...


class Seeded[Parameters, Last]:
  """Add a seed or multiplier to both argument lists of a derivative."""

  if TYPE_CHECKING:

    def _parameters(self) -> Parameters: ...
    def _last(self) -> Last: ...

    _bare = _SeededBare()
    __sym__ = _SeededSym()
    __num__ = _SeededNum()


if TYPE_CHECKING:
  type _SymTree = Expr[Any] | tuple[_SymTree, ...]

  class _SymEmit(Protocol):
    def _emit(self) -> tuple[_SymTree, ...]: ...

  # One case per width: a symbolic-only parameter list accepts Exprs, plain tuples and NamedTuples of them,
  # and exposes no numerical interpretation.
  # fmt: off
  class _SymbolicSym:
    @overload
    def __get__(self, inst: Symbolic[()], owner: Any = None) -> Inv[tuple[()]]: ...
    @overload
    def __get__[A: _SymTree](self, inst: Symbolic[A], owner: Any = None) -> Inv[tuple[A]]: ...
    @overload
    def __get__[A: _SymTree, B: _SymTree](self, inst: Symbolic[A, B], owner: Any = None) -> Inv[tuple[A, B]]: ...
    @overload
    def __get__[A: _SymTree, B: _SymTree, C: _SymTree](self, inst: Symbolic[A, B, C], owner: Any = None) -> Inv[tuple[A, B, C]]: ...
    @overload
    def __get__[A: _SymTree, B: _SymTree, C: _SymTree, D: _SymTree](self, inst: Symbolic[A, B, C, D], owner: Any = None) -> Inv[tuple[A, B, C, D]]: ...
    @overload
    def __get__[A: _SymTree, B: _SymTree, C: _SymTree, D: _SymTree, E: _SymTree](self, inst: Symbolic[A, B, C, D, E], owner: Any = None) -> Inv[tuple[A, B, C, D, E]]: ...
    @overload
    def __get__[A: _SymTree, B: _SymTree, C: _SymTree, D: _SymTree, E: _SymTree, F: _SymTree](self, inst: Symbolic[A, B, C, D, E, F], owner: Any = None) -> Inv[tuple[A, B, C, D, E, F]]: ...
    @overload
    def __get__[A: _SymTree, B: _SymTree, C: _SymTree, D: _SymTree, E: _SymTree, F: _SymTree, G: _SymTree](self, inst: Symbolic[A, B, C, D, E, F, G], owner: Any = None) -> Inv[tuple[A, B, C, D, E, F, G]]: ...
    @overload
    def __get__[A: _SymTree, B: _SymTree, C: _SymTree, D: _SymTree, E: _SymTree, F: _SymTree, G: _SymTree, H: _SymTree](self, inst: Symbolic[A, B, C, D, E, F, G, H], owner: Any = None) -> Inv[tuple[A, B, C, D, E, F, G, H]]: ...
    @overload
    def __get__[A: _SymTree, B: _SymTree, C: _SymTree, D: _SymTree, E: _SymTree, F: _SymTree, G: _SymTree, H: _SymTree, I: _SymTree](self, inst: Symbolic[A, B, C, D, E, F, G, H, I], owner: Any = None) -> Inv[tuple[A, B, C, D, E, F, G, H, I]]: ...
    @overload
    def __get__[A: _SymTree, B: _SymTree, C: _SymTree, D: _SymTree, E: _SymTree, F: _SymTree, G: _SymTree, H: _SymTree, I: _SymTree, J: _SymTree](self, inst: Symbolic[A, B, C, D, E, F, G, H, I, J], owner: Any = None) -> Inv[tuple[A, B, C, D, E, F, G, H, I, J]]: ...
    @overload
    def __get__[A: _SymTree, B: _SymTree, C: _SymTree, D: _SymTree, E: _SymTree, F: _SymTree, G: _SymTree, H: _SymTree, I: _SymTree, J: _SymTree, K: _SymTree](self, inst: Symbolic[A, B, C, D, E, F, G, H, I, J, K], owner: Any = None) -> Inv[tuple[A, B, C, D, E, F, G, H, I, J, K]]: ...
    @overload
    def __get__[A: _SymTree, B: _SymTree, C: _SymTree, D: _SymTree, E: _SymTree, F: _SymTree, G: _SymTree, H: _SymTree, I: _SymTree, J: _SymTree, K: _SymTree, L: _SymTree](self, inst: Symbolic[A, B, C, D, E, F, G, H, I, J, K, L], owner: Any = None) -> Inv[tuple[A, B, C, D, E, F, G, H, I, J, K, L]]: ...
    @overload
    def __get__(self, inst: _SymEmit, owner: Any = None) -> Inv[tuple[_SymTree, ...]]: ...
    @overload
    def __get__(self, inst: object, owner: Any = None) -> _Invalid: ...
    def __get__(self, inst: Any, owner: Any = None) -> Any: ...
  # fmt: on


class Symbolic[*Ts]:
  """The parameter list of a ``@sc.function(symbolic_only=True)`` declaration.

  Write it when annotating a variable or helper that accepts a symbolic-only function,
  for example ``step: sc.Function[sc.Symbolic[State], State]``.
  """

  if TYPE_CHECKING:

    def _accept(self, *args: *Ts) -> None: ...
    def _emit(self) -> tuple[*Ts]: ...

    __sym__ = _SymbolicSym()


class Bare[*Ts]:
  """The parameter list of a ``@sc.function(bare=True)`` declaration.

  Symbolic calls check the body's parameter types ``*Ts``, while numerical calls accept any array
  arguments. Write it when annotating a bare function parameter, such as
  ``fn: sc.Function[sc.Bare[sc.Expr], sc.AnyTensor]``.
  """

  if TYPE_CHECKING:

    @property
    def _bare(self) -> Literal[True]: ...
    def _accept(self, *args: *Ts) -> None: ...
    def _emit(self) -> tuple[*Ts]: ...

    @property
    def __sym__(self) -> Inv[tuple[*Ts]]: ...
    @property
    def __num__(self) -> Inv[Any]: ...


type BareResult[S] = Dual[S, Any]


if TYPE_CHECKING:

  class _BareParams[S](HasSym[S], Protocol):
    @property
    def _bare(self) -> Literal[True]: ...

  class _TypedCallable[Parameters, Result](Protocol):
    """Any callable carrying declared parameter and result types (``Function``, ``ConcreteFunction``, ``_Extern``)."""

    def _declarations(self) -> tuple[Parameters, Result]: ...

  class _Calls[SI, NI, SO, NO]:
    """A callable's dispatch once its parameter and result declarations are read both ways."""

    @overload
    def __call__[*Ns](self: _Calls[SI, tuple[*Ns], SO, NO], *args: *Ns) -> NO: ...
    @overload
    def __call__[*Ss](self: _Calls[tuple[*Ss], NI, SO, NO], *args: *Ss) -> SO: ...
    def __call__(self, *args: Any) -> Any: ...

  class _BareCalls[SI, SO, NO]:
    """A bare function's call: symbolic arguments match the body's signature, other calls stay open."""

    @overload
    def __call__[*Ss](self: _BareCalls[tuple[*Ss], SO, NO], *args: *Ss) -> SO: ...
    @overload
    def __call__(self, *args: Any) -> NO: ...
    def __call__(self, *args: Any) -> Any: ...

  class _Single[I, O]:
    def __call__[*Ts](self: _Single[tuple[*Ts], O], *args: *Ts) -> O: ...

  # A declaration without two interpretations, such as a parameter annotated ``np.ndarray``, falls
  # through to ``object``, which no call matches. A symbolic-only function has ``HasSym`` parameters
  # without ``HasNum`` and accepts only symbolic arguments.
  class _Dispatch:
    @overload
    def __get__[SI, SO, NO](self, instance: _TypedCallable[_BareParams[SI], Dual[SO, NO]], owner: object = None) -> _BareCalls[SI, SO, NO]: ...
    @overload
    def __get__[SI](self, instance: _TypedCallable[_BareParams[SI], object], owner: object = None) -> _BareCalls[SI, Any, Any]: ...
    @overload
    def __get__[SI, NI, SO, NO](self, instance: _TypedCallable[Dual[SI, NI], Dual[SO, NO]], owner: object = None) -> _Calls[SI, NI, SO, NO]: ...
    @overload
    def __get__[SI, NI](self, instance: _TypedCallable[Dual[SI, NI], object], owner: object = None) -> _Calls[SI, NI, Any, Any]: ...
    @overload
    def __get__[SI, SO: _SymTree](self, instance: _TypedCallable[HasSym[SI], SO], owner: object = None) -> _Single[SI, SO]: ...
    @overload
    def __get__(self, instance: object, owner: object = None) -> object: ...
    def __get__(self, instance: object, owner: object = None) -> object: ...

  class _SymbolicCall:
    @overload
    def __get__[SI, SO](self, instance: _TypedCallable[HasSym[SI], HasSym[SO]], owner: object = None) -> _Single[SI, SO]: ...
    @overload
    def __get__[SI, SO: _SymTree](self, instance: _TypedCallable[HasSym[SI], SO], owner: object = None) -> _Single[SI, SO]: ...
    @overload
    def __get__(self, instance: object, owner: object = None) -> object: ...
    def __get__(self, instance: object, owner: object = None) -> object: ...

  class _NumericalCall:
    @overload
    def __get__[NI, NO](self, instance: _TypedCallable[HasNum[NI], HasNum[NO]], owner: object = None) -> _Single[NI, NO]: ...
    @overload
    def __get__(self, instance: object, owner: object = None) -> object: ...
    def __get__(self, instance: object, owner: object = None) -> object: ...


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


_LAYOUT_NAMES = {"csr": "CSR", "csc": "CSC", "column-major": "ColumnMajor", "row-major": "RowMajor"}


def _alias_name(alias: TypeAliasType) -> str:
  return re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", "_", alias.__name__).lower()


def _leaf(annotation: Any, metadata: tuple[Any, ...], name: str, what: str, output: bool, *, symbolic_only: bool = False) -> _Spec:
  if symbolic_only and annotation is Expr:
    label = None
    layout: Layout | None = None
    for item in metadata:
      if isinstance(item, Layout):
        if layout is not None:
          raise TypeError(f"{what}: multiple layouts for {name!r}")
        layout = item
      elif isinstance(item, str):
        label = item
      else:
        raise TypeError(f"{what}: {name!r} has unsupported metadata {item!r}; use a name or a Layout with sc.Expr")
    order = layout.order if layout else "csr"
    return _Leaf(label or name, _Hole(shape_hole=True, dtype_hole=True, pattern_hole=True), layout=order)
  if get_origin(annotation) is not Expr:
    target = "the return value" if output else repr(name)
    if get_origin(annotation) is tuple or annotation is tuple:
      raise TypeError(f"{what}: annotate {target} with sc.Tup[...] instead of tuple[...]")
    hint = (
      " Use @sc.function(symbolic_only=True) for symbolic-only functions or @sc.function(bare=True) to ignore annotations."
      if annotation is Expr
      else ""
    )
    raise TypeError(f"{what}: annotate {target} with a tensor type such as sc.Vector3d or sc.AnyTensor, got {annotation!r}.{hint}")
  (storage,) = get_args(annotation)
  storage = _unalias(storage)
  if storage not in (np.ndarray, NumericalArray, SparseArray):
    raise TypeError(f"Expr storage must be np.ndarray, SparseArray or NumericalArray, got {storage!r}")
  dense = storage is np.ndarray
  shape: Any = None
  template: _Hole | None = None
  layout: Layout | None = None
  label = None
  for item in metadata:
    if isinstance(item, Layout):
      if layout is not None:
        raise TypeError(f"{what}: multiple layouts for {name!r}")
      layout = item
    elif isinstance(item, str):
      label = item
    elif isinstance(item, _Hole):
      template = item
    elif isinstance(item, int | tuple | TensorType):
      if shape is not None:
        raise TypeError(f"{what}: multiple shapes for {name!r}. To supply a TensorType, start with sc.DenseTensor or sc.SparseTensor")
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
      raise TypeError(f"{what}: {name!r} already fixes its dtype. Supply only a shape or use sc.DenseTensor with a TensorType")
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
    raise TypeError(f"{what}: {name!r} is sparse; annotate it with sc.SparseTensor or sc.AnyTensor")
  if symbolic_only and order is None and (_pattern_hole(decl) or (decl is not None and decl.pattern is not None)):
    order = "csr"
  return _Leaf(name, decl, layout=order)


def _read_named(
  cls: Any,
  metadata: tuple[Any, ...],
  name: str,
  what: str,
  *,
  output: bool,
  top: bool,
  localns: Mapping[str, Any] | None,
  localns_owner: str | None,
) -> _Spec:
  """Read a ``NamedTuple`` class in a symbolic-only signature: one leaf or nested group per field."""
  label = None
  for item in metadata:
    if item is CStruct:
      raise TypeError(f"{what}: symbolic-only functions do not export C structs; use sc.Tup with sc.CStruct on @sc.function")
    if isinstance(item, str) and item:
      label = item
    else:
      raise TypeError(f"{what}: a NamedTuple accepts only a nonempty name in Annotated")
  if not cls._fields:
    raise TypeError(f"{what}: {cls.__name__} has no fields")
  if getattr(cls, "_field_defaults", None):
    raise TypeError(f"{what}: {cls.__name__} gives defaults to {tuple(cls._field_defaults)}; fields of a NamedTuple in a signature have none")
  if overridden := reads_differently(cls):
    raise TypeError(f"{what}: {cls.__name__} overrides {overridden}; a NamedTuple in a signature keeps the tuple's own")
  module = sys.modules.get(cls.__module__)
  globalns = vars(module) if module is not None else None
  cls_owner = cls.__qualname__.rpartition(".")[0]
  use_locals = localns is not None and "<locals>" in cls.__qualname__ and localns_owner is not None and cls_owner == localns_owner
  try:
    hints = get_type_hints(cls, globalns=globalns, localns=dict(localns) if use_locals else None, include_extras=True)
  except NameError as exc:
    raise TypeError(f"{what}: cannot resolve annotation {exc.name!r} of {cls.__name__}; define it in the same scope or at module level") from exc
  if set(hints) != set(cls._fields):
    raise TypeError(f"{what}: declare {cls.__name__} with one symbolic annotation per field, as in 'class {cls.__name__}(NamedTuple): x: sc.Expr'")
  prefix = "" if top and label is None else f"{label or name}_"
  parts = []
  for field in cls._fields:
    try:
      part = _read_spec(
        hints[field],
        prefix + field,
        what,
        output=output,
        offset=None,
        symbolic_only=True,
        localns=localns,
        localns_owner=localns_owner,
      )
    except TypeError as exc:
      raise TypeError(f"{exc} (field {field!r} of {cls.__name__})") from None
    parts.append(part)
  return _Tuple(tuple(parts), parameter=label or ("result" if output else name), cls=cls)


def _read_spec(
  annotation: Any,
  name: str,
  what: str,
  *,
  output: bool = False,
  offset: int | None = 0,
  in_struct: bool = False,
  symbolic_only: bool = False,
  localns: Mapping[str, Any] | None = None,
  localns_owner: str | None = None,
) -> _Spec:
  alias = None
  metadata: tuple[Any, ...] = ()
  seen: set[TypeAliasType] = set()
  while True:
    if isinstance(annotation, TypeAliasType) and alias is None:
      alias = _alias_name(annotation)
    annotation = _unalias(annotation, seen)
    if get_origin(annotation) is not Annotated:
      break
    annotation, *rest = get_args(annotation)
    for item in rest:
      if isinstance(item, str) and item in _LAYOUT_NAMES:
        raise TypeError(f"{what}: use sc.{_LAYOUT_NAMES[item]} for layout {item!r}, without quotes")
    metadata = (*rest, *metadata)
  if is_named_tuple_type(annotation):
    if not symbolic_only:
      raise TypeError(f"{what}: NamedTuple {annotation.__name__!r} is symbolic-only; use @sc.function(symbolic_only=True) or sc.Tup[...]")
    return _read_named(
      annotation,
      metadata,
      name,
      what,
      output=output,
      top=output and offset == 0 and name == what,
      localns=localns,
      localns_owner=localns_owner,
    )
  if symbolic_only and (get_origin(annotation) is tuple or annotation is tuple):
    target = "the return value" if output else repr(name)
    label = None
    for item in metadata:
      if isinstance(item, str) and item:
        label = item
      else:
        raise TypeError(f"{what}: a tuple in a symbolic-only function accepts only a nonempty name in Annotated")
    if annotation is tuple:
      raise TypeError(f"{what}: annotate tuple elements for {target}, e.g. tuple[sc.Expr, sc.Expr] or tuple[sc.Expr, ...]")
    items = get_args(annotation)
    if items == ((),):
      return _Tuple((), parameter=label or ("result" if output else name))
    if len(items) == 2 and items[1] is Ellipsis:
      elem = items[0]
      prefix = label or ("out" if output and offset == 0 and name == what else name)
      # Validate the element annotation at decoration time.
      _read_spec(elem, f"{prefix}_0", what, output=output, offset=None, symbolic_only=True, localns=localns, localns_owner=localns_owner)
      return _Variadic(
        lambda child: _read_spec(elem, child, what, output=output, offset=None, symbolic_only=True, localns=localns, localns_owner=localns_owner),
        prefix,
        parameter=label or ("result" if output else name),
      )
    if label:
      offset = None
    parts = []
    for i, item in enumerate(items):
      child = str(i) if label else (name if len(items) == 1 else f"out{offset}") if output and offset is not None else f"{name}_{i}"
      part = _read_spec(item, child, what, output=output, offset=offset, symbolic_only=True, localns=localns, localns_owner=localns_owner)
      parts.append(part)
      if offset is not None:
        offset = None if part.is_variadic else offset + part.size
    if label:
      parts = [part.relabel(label + "_") for part in parts]
    return _Tuple(tuple(parts), parameter=label or ("result" if output else name))
  if get_origin(annotation) is Tup or annotation is Tup:
    label = None
    grouped = False
    for item in metadata:
      if item is CStruct and not grouped:
        grouped = True
      elif isinstance(item, str) and item:
        label = item
      else:
        raise TypeError(f"{what}: a Tup accepts a nonempty name and one CStruct marker")
    if symbolic_only and grouped:
      raise TypeError(f"{what}: symbolic-only functions do not export C structs; use sc.Tup with sc.CStruct on @sc.function")
    items = get_args(annotation)
    if not items:
      raise TypeError(f"{what}: {name!r} is an empty Tup")
    if len(items) > 8:
      raise TypeError(f"Tup takes 1 to 8 items, got {len(items)}; nest for more")
    if label:
      offset = None
    parts = []
    fields = []
    for i, item in enumerate(items):
      child = str(i) if label else (name if len(items) == 1 else f"out{offset}") if output and offset is not None else f"{name}_{i}"
      part = _read_spec(
        item,
        child,
        what,
        output=output,
        offset=offset,
        in_struct=grouped or in_struct,
        symbolic_only=symbolic_only,
        localns=localns,
        localns_owner=localns_owner,
      )
      if grouped or in_struct:
        if isinstance(part, _Tuple):
          fields.extend((part.struct,) if part.struct else part.fields)
        elif part.names[0] != child:
          fields.append(part.names[0])
        elif isinstance(item, TypeAliasType) and item.__module__ != __name__:
          fields.append(_alias_name(item))
        else:
          fields.append(f"item{i}")
      parts.append(part)
      if offset is not None:
        offset = None if part.is_variadic else offset + part.size
    if label:
      parts = [part.relabel(label + "_") for part in parts]
    return _Tuple(
      tuple(parts), struct=(alias or label or name) if grouped else None, parameter=label or ("result" if output else name), fields=tuple(fields)
    )
  return _leaf(annotation, metadata, name, what, output, symbolic_only=symbolic_only)


def annotation_scope(frame: FrameType) -> Callable[[Callable[..., Any]], Mapping[str, Any]]:
  """Use local aliases only in the scope that defined the body."""
  module = frame.f_globals
  localns: Mapping[str, Any] = frame.f_locals
  if "__qualname__" in frame.f_locals:
    merged = dict(frame.f_locals)
    parent = frame.f_back
    while parent is not None and parent.f_globals is module and parent.f_code.co_name != "<module>":
      for k, v in parent.f_locals.items():
        merged.setdefault(k, v)
      parent = parent.f_back
    localns = merged
  code = frame.f_code
  arguments = code.co_varnames[: code.co_argcount + code.co_kwonlyargcount]

  def scope(fn: Callable[..., Any]) -> Mapping[str, Any]:
    owner = getattr(fn, "__qualname__", "").rpartition(".")[0].removesuffix(".<locals>")
    if owner != code.co_qualname or getattr(fn, "__globals__", None) is not module:
      return {}
    # A body passed into another invocation of the same factory has the same qualified name.
    return {} if any(localns.get(arg) is fn for arg in arguments) else localns

  return scope


def signature(
  fn: Callable[..., Any],
  name: str,
  localns: Mapping[str, Any],
  *,
  symbolic_only: bool = False,
  skip_first: bool = False,
) -> tuple[tuple[_Spec, ...], Any] | None:
  """Read positional inputs, leaving the return annotation to the respective decorator."""
  parameters = list(inspect.signature(fn).parameters.values())
  first: inspect.Parameter | None = None
  if skip_first:
    if not parameters:
      raise TypeError(f"{name}: bound method requires at least one parameter")
    first = parameters.pop(0)
    if first.kind not in (first.POSITIONAL_ONLY, first.POSITIONAL_OR_KEYWORD):
      raise TypeError(f"{name}: bound method receiver {first.name!r} must be positional")
  try:
    hints = get_type_hints(fn, localns=dict(localns), include_extras=True)
  except NameError as exc:
    raise TypeError(f"{name}: cannot resolve annotation {exc.name!r}; define it in the decorating scope or at module level") from exc
  if first is not None:
    hints.pop(first.name, None)
  if not hints:
    return None
  if not symbolic_only and len(parameters) > 8:
    raise TypeError(f"{name}: annotated functions take at most 8 parameters; nest more in Tup")
  owner = getattr(fn, "__qualname__", "").rpartition(".")[0] if localns else None
  specs = []
  for parameter in parameters:
    if parameter.kind not in (parameter.POSITIONAL_ONLY, parameter.POSITIONAL_OR_KEYWORD) or parameter.default is not parameter.empty:
      raise TypeError(f"{name}: parameter {parameter.name!r} must be positional and have no default")
    if parameter.name not in hints:
      raise TypeError(f"{name}: parameter {parameter.name!r} needs an annotation")
    specs.append(_read_spec(hints[parameter.name], parameter.name, name, symbolic_only=symbolic_only, localns=localns, localns_owner=owner))
  return tuple(specs), hints.get("return")


def declarations(
  fn: Callable[..., Any],
  name: str,
  localns: Mapping[str, Any],
  *,
  symbolic_only: bool = False,
  skip_first: bool = False,
) -> tuple[_Spec, _Spec | None] | None:
  """Build the function specs. A missing return annotation leaves outputs to tracing."""
  declared = signature(fn, name, localns, symbolic_only=symbolic_only, skip_first=skip_first)
  if declared is None:
    return None
  inputs, result = declared
  owner = getattr(fn, "__qualname__", "").rpartition(".")[0] if localns else None
  return (
    _Tuple(inputs),
    None if result is None else _read_spec(result, name, name, output=True, symbolic_only=symbolic_only, localns=localns, localns_owner=owner),
  )
