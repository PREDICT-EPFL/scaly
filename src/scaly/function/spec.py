"""Runtime metadata for flattening arguments and rebuilding function results."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from types import GenericAlias
from typing import TYPE_CHECKING, Any, Literal, Self, cast, dataclass_transform

import numpy as np
from scipy import sparse

from ..ir.expr import Expr, ExprOp, Inv
from ..ir.layout import DenseLayout, Layout, LeafLayout, SparseArray, SparseLayout, sparse_layout
from ..ir.types import TensorType, as_shape

type ShapeDecl = int | tuple[int, ...] | TensorType | None
type LeafDecl = TensorType | None
type Array = np.ndarray
type NumericalArray = Array | SparseArray
type _DenseNumerical = Array | _Struct[Any] | tuple[_DenseNumerical, ...]


@dataclass(frozen=True, slots=True)
class _Hole(TensorType):
  """A leaf declaration whose shape, dtype or stored pattern is supplied by a binding.

  A bare ``None`` declaration is the plain shape hole; this class carries every other combination.
  The fields it leaves open hold ``TensorType``'s defaults and are not read.
  """

  shape_hole: bool = False
  dtype_hole: bool = False
  pattern_hole: bool = False
  rank: int | None = None

  def check_rank(self, name: str, shape: tuple[int, ...]) -> None:
    if self.rank is not None and len(shape) != self.rank:
      raise TypeError(f"{name!r} expects rank {self.rank}, got shape {shape}")


def _is_hole(decl: LeafDecl) -> bool:
  return decl is None or isinstance(decl, _Hole)


def _shape_hole(decl: LeafDecl) -> bool:
  return decl is None or isinstance(decl, _Hole) and decl.shape_hole


def _dtype_hole(decl: LeafDecl) -> bool:
  return isinstance(decl, _Hole) and decl.dtype_hole


def _pattern_hole(decl: LeafDecl) -> bool:
  return isinstance(decl, _Hole) and decl.pattern_hole


@dataclass_transform(frozen_default=True)
class _Struct[N]:
  """The two interpretations exposed by a generated record declaration."""

  _scaly_spec: _Tuple

  if TYPE_CHECKING:

    @property
    def __sym__(self) -> Inv[Self]: ...
    @property
    def __num__(self) -> Inv[N]: ...
  else:
    __class_getitem__ = classmethod(GenericAlias)


def _items(value: Any) -> tuple[Any, ...]:
  return tuple(getattr(value, f.name) for f in fields(value)) if isinstance(value, _Struct) else value


def _leaves(value: Any) -> list[Any]:
  """Every tensor leaf of ``value``, without consulting a declared structure."""
  if isinstance(value, (tuple, _Struct)):
    return [leaf for item in _items(value) for leaf in _leaves(item)]
  return [value]


class _Spec:
  """The ordered tensor names, types, layouts and nesting of a parameter or result.

  A leaf is passed directly. Tuples and records preserve their structure even with a single field.
  """

  names: tuple[str, ...]
  decls: tuple[LeafDecl, ...]
  layouts: tuple[LeafLayout, ...]
  _layout_decls: tuple[Layout, ...]

  def __setattr__(self, name: str, value: Any) -> None:
    if name in self.__dict__:
      raise AttributeError(f"spec attribute {name!r} is read-only")
    object.__setattr__(self, name, value)

  def __delattr__(self, name: str) -> None:
    raise AttributeError(f"spec attribute {name!r} is read-only")

  @property
  def has_holes(self) -> bool:
    """Whether any leaf needs binding."""
    return any(_is_hole(decl) for decl in self.decls)

  @property
  def shapes(self) -> tuple[tuple[int, ...], ...]:
    """The leaf shapes in C-signature order."""
    if any(_shape_hole(decl) for decl in self.decls):
      raise TypeError(f"spec {self.names} has inferred shapes; resolve them by tracing first")
    return tuple(cast(TensorType, decl).shape for decl in self.decls)

  @property
  def types(self) -> tuple[TensorType, ...]:
    """The leaf tensor types in C-signature order."""
    if self.has_holes:
      raise TypeError(f"spec {self.names} has shape, dtype or pattern holes; resolve them by tracing first")
    return cast(tuple[TensorType, ...], self.decls)

  @property
  def size(self) -> int:
    """The number of leaves."""
    return len(self.names)

  def symbols(self, *, diff: bool | None = None) -> Any:
    """Create named input expressions with this spec's structure."""
    raise NotImplementedError

  def relabel(self, prefix: str) -> _Spec:
    """Return the same structure with ``prefix`` added to every leaf name."""
    raise NotImplementedError

  def with_types(self, types: tuple[TensorType, ...]) -> _Spec:
    """Return the same structure with resolved leaf types."""
    raise NotImplementedError

  def resolved(self, traced: tuple[TensorType, ...]) -> tuple[TensorType, ...]:
    """Check traced output types against this declaration and resolve inferred shapes."""
    if len(traced) != self.size:
      raise TypeError(f"declared {self.size} outputs {self.names}, body returned {len(traced)}")
    for name, decl, actual in zip(self.names, self.decls, traced, strict=True):
      if decl is not None and (
        not _shape_hole(decl)
        and decl.shape != actual.shape
        or not _dtype_hole(decl)
        and decl.dtype != actual.dtype
        or not _pattern_hole(decl)
        and decl.pattern is not actual.pattern
      ):
        raise TypeError(f"{name!r} declared with type {decl}, traced type {actual}")
    return traced

  def index(self, name: str) -> int:
    """Return the flat index for ``name``, or raise with the declared choices."""
    if name not in self.names:
      raise ValueError(f"unknown name {name!r}; declared {self.names}")
    return self.names.index(name)

  def is_symbolic(self, value: Any, /) -> bool:
    """Check leaf kinds before validating nesting against the signature."""
    leaves = _leaves(value)
    return bool(leaves) and all(isinstance(leaf, Expr) for leaf in leaves)

  def is_numerical(self, value: Any, /) -> bool:
    """An empty call is numerical."""
    return not any(isinstance(leaf, Expr) for leaf in _leaves(value))

  def flatten_symbolic(self, value: Any, what: str, *, allow_scalar: bool = False) -> tuple[Expr, ...]:
    """Validate and flatten a symbolic value."""
    raise NotImplementedError

  def flatten_numerical(self, value: Any, what: str) -> tuple[Array, ...]:
    """Validate and flatten a numerical value."""
    raise NotImplementedError

  def unflatten(self, values: tuple[Any, ...]) -> Any:
    """Rebuild this spec's structure from flat values."""
    raise NotImplementedError


class _Leaf(_Spec):
  """One named tensor, passed and returned unpacked."""

  def __init__(
    self,
    name: str,
    shape: ShapeDecl = None,
    /,
    *,
    layout: Layout = None,
  ) -> None:
    if not isinstance(name, str) or not name:
      raise ValueError("expected a non-empty tensor name")
    self.names = (name,)
    if shape is None:
      decl = None
    elif isinstance(shape, TensorType):
      decl = shape
    else:
      decl = TensorType(as_shape(shape))
    declared_shape = None if decl is None or _shape_hole(decl) else decl.shape
    self.decls = (decl,)
    self._layout_decls = (layout,)
    if _pattern_hole(decl):
      if layout not in (None, "csc", "csr"):
        raise ValueError("a pattern hole needs a 'csc' or 'csr' layout")
      self.layouts = (None,)
    elif decl is None or decl.pattern is None:
      if layout is None or layout == "row-major":
        self.layouts = (None,)
      elif isinstance(layout, DenseLayout) or layout == "column-major":
        self.layouts = (None if declared_shape is not None and len(declared_shape) < 2 else DenseLayout(declared_shape),)
      else:
        raise ValueError("dense layout must be 'row-major' or 'column-major'")
    else:
      self.layouts = (sparse_layout(decl.pattern, "csc" if layout is None else layout),)

  def symbols(self, *, diff: bool | None = None) -> Expr:
    type_ = self.types[0]
    if diff is not None:
      type_ = replace(type_, diff=diff)
    return Expr(ExprOp.INPUT, type=type_, name=self.names[0])

  def relabel(self, prefix: str) -> _Leaf:
    return _Leaf(prefix + self.names[0], self.decls[0], layout=self.layouts[0] or self._layout_decls[0])

  def with_types(self, types: tuple[TensorType, ...]) -> _Leaf:
    if len(types) != 1:
      raise ValueError(f"leaf expects one resolved type, got {len(types)}")
    decl = self.decls[0]
    if isinstance(decl, _Hole):
      decl.check_rank(self.names[0], types[0].shape)
    layout = self.layouts[0] or self._layout_decls[0]
    if _pattern_hole(self.decls[0]) and types[0].pattern is None:
      layout = None
    return _Leaf(self.names[0], types[0], layout=layout)

  def flatten_symbolic(self, value: Expr, what: str, *, allow_scalar: bool = False) -> tuple[Expr, ...]:
    if not isinstance(value, Expr):
      raise ValueError(f"{what}: expected an Expr for {self.names[0]!r}, got {type(value).__name__}")
    decl = self.decls[0]
    if decl is not None and not _shape_hole(decl) and value.shape != decl.shape and not (allow_scalar and value.shape == ()):
      raise ValueError(f"{what}: expected shape {decl.shape} for {self.names[0]!r}, got {value.shape}")
    if decl is not None and not _dtype_hole(decl) and value.type.dtype != decl.dtype:
      raise ValueError(f"{what}: expected dtype {decl.dtype} for {self.names[0]!r}, got {value.type.dtype}")
    if decl is not None and not _pattern_hole(decl) and value.type.pattern is not decl.pattern:
      raise ValueError(f"{what}: different stored pattern for {self.names[0]!r}")
    return (value,)

  def flatten_numerical(self, value: NumericalArray, what: str) -> tuple[Array, ...]:
    if isinstance(value, Expr):
      raise ValueError(f"{what}: expected a numerical value for {self.names[0]!r}, got Expr")
    dtype = self.types[0].dtype
    layout = self.layouts[0]
    if isinstance(layout, SparseLayout):
      return (layout.numerical_values(value, self.shapes[0], dtype.numpy()),)
    if sparse.issparse(value):
      raise ValueError(f"{what}: sparse argument for dense leaf {self.names[0]!r}")
    array = np.asarray(value)
    if not np.can_cast(array.dtype, dtype.numpy(), "same_kind"):
      raise TypeError(f"{what}: cannot cast {array.dtype} to {dtype} for {self.names[0]!r}")
    array = array.astype(dtype.numpy(), copy=False)
    if array.shape != self.shapes[0]:
      raise ValueError(f"{what}: expected shape {self.shapes[0]} for {self.names[0]!r}, got {array.shape}")
    return (layout.numerical_values(array, self.shapes[0], dtype.numpy()) if layout is not None else np.require(array, requirements="C"),)

  def unflatten(self, values: tuple[Any, ...]) -> Any:
    if len(values) != 1:
      raise ValueError(f"leaf expects one flat value, got {len(values)}")
    return values[0]


class _Tuple(_Spec):
  def __init__(self, parts: tuple[_Spec, ...], *, record: type[_Struct] | None = None) -> None:
    self.record = record
    self.parts = parts
    self.names = tuple(name for part in parts for name in part.names)
    self.decls = tuple(decl for part in parts for decl in part.decls)
    self.layouts = tuple(layout for part in parts for layout in part.layouts)
    self._layout_decls = tuple(layout for part in parts for layout in part._layout_decls)
    if len(set(self.names)) != len(self.names):
      raise ValueError(f"duplicate names in {self.names}")

  def with_parts(self, parts: tuple[_Spec, ...]) -> _Tuple:
    return _Tuple(parts, record=self.record)

  def pack(self, items: tuple[Any, ...]) -> Any:
    return items if self.record is None else self.record(*items)

  def unpack(self, value: Any, what: str) -> tuple[Any, ...]:
    matches = isinstance(value, tuple) if self.record is None else type(value) is self.record
    if matches:
      items = _items(value)
      if len(items) == len(self.parts):
        return items
    raise ValueError(f"{what}: value does not have the declared structure of {self.names}")

  def symbols(self, *, diff: bool | None = None) -> Any:
    return self.pack(tuple(part.symbols(diff=diff) for part in self.parts))

  def relabel(self, prefix: str) -> _Tuple:
    return self.with_parts(tuple(part.relabel(prefix) for part in self.parts))

  def with_types(self, types: tuple[TensorType, ...]) -> _Tuple:
    out: list[_Spec] = []
    offset = 0
    for part in self.parts:
      out.append(part.with_types(types[offset : offset + part.size]))
      offset += part.size
    return self.with_parts(tuple(out))

  def flatten_symbolic(self, value: Any, what: str, *, allow_scalar: bool = False) -> tuple[Expr, ...]:
    value = self.unpack(value, what)
    return tuple(expr for part, item in zip(self.parts, value, strict=True) for expr in part.flatten_symbolic(item, what, allow_scalar=allow_scalar))

  def flatten_numerical(self, value: Any, what: str) -> tuple[Array, ...]:
    value = self.unpack(value, what)
    return tuple(array for part, item in zip(self.parts, value, strict=True) for array in part.flatten_numerical(item, what))

  def unflatten(self, values: tuple[Any, ...]) -> Any:
    out: list[Any] = []
    offset = 0
    for part in self.parts:
      out.append(part.unflatten(values[offset : offset + part.size]))
      offset += part.size
    return self.pack(tuple(out))


def _flat_leaves(names: tuple[str, ...], types: tuple[LeafDecl, ...], layouts: tuple[LeafLayout, ...] | None) -> tuple[_Spec, ...]:
  if len(names) != len(types):
    raise ValueError(f"expected {len(types)} names, got {len(names)}")
  return tuple(_Leaf(name, type_, layout=layout) for name, type_, layout in zip(names, types, layouts or (None,) * len(types), strict=True))


def flat_spec(names: tuple[str, ...], types: tuple[LeafDecl, ...], *, layouts: tuple[LeafLayout, ...] | None = None) -> _Spec:
  """Build the private flat spec used by dynamic ``Function.factory`` results."""
  leaves = _flat_leaves(names, types, layouts)
  return leaves[0] if len(leaves) == 1 else _Tuple(leaves)


def inferred_outputs(value: Any, name: str, sparse_layout: Literal["csr"] | None = None) -> _Spec:
  """Read output nesting and tensor types from a symbolic trace; sparse leaves take ``sparse_layout``, or ``"csc"``."""
  leaves = _leaves(value)
  if any(not isinstance(leaf, Expr) for leaf in leaves):
    raise TypeError("function body must return expressions, optionally nested in tuples or records")
  names = iter((name,) if len(leaves) == 1 else (f"out{i}" for i in range(len(leaves))))

  def build(item: Any) -> _Spec:
    if isinstance(item, (tuple, _Struct)):
      return _Tuple(tuple(build(part) for part in _items(item)), record=type(item) if isinstance(item, _Struct) else None)
    return _Leaf(next(names), item.type, layout=sparse_layout if item.type.pattern is not None else None)

  return build(value)


def append_parameter(params: _Spec, spec: _Spec, /) -> _Tuple:
  """Append one parameter while preserving each existing parameter's nesting."""
  return _Tuple((*cast(_Tuple, params).parts, spec))


def flat_parameters(names: tuple[str, ...], types: tuple[TensorType, ...], *, layouts: tuple[LeafLayout, ...] | None = None) -> _Tuple:
  """Build a parameter list with one tensor per parameter."""
  return _Tuple(_flat_leaves(names, types, layouts))
