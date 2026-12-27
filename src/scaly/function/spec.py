"""Runtime metadata for flattening arguments and rebuilding function results."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import cached_property
import inspect
from typing import Any, Literal, cast

import numpy as np

from ..ir.expr import Expr, ExprOp, is_named_tuple, reads_differently
from ..ir.layout import _is_scipy_sparse, DenseLayout, Layout, LeafLayout, SparseArray, SparseLayout, sparse_layout
from ..ir.types import TensorType

type LeafDecl = TensorType | None
type Array = np.ndarray
type NumericalArray = Array | SparseArray
type _DenseNumerical = Array | tuple[_DenseNumerical, ...]


@dataclass(frozen=True, slots=True)
class _Hole(TensorType):
  """A leaf declaration whose shape, dtype or stored pattern is supplied by a binding.

  A bare ``None`` declaration is the plain shape hole; this class carries every other combination.
  The fields it leaves open hold ``TensorType``'s defaults and are not read.
  """

  shape_hole: bool = False
  dtype_hole: bool = False
  pattern_hole: bool = False
  sparse_only: bool = False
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


def named(value: Any) -> Any:
  """The named tuple class of ``value``, or ``None`` for a plain tuple. A class that no longer reads as its fields is refused."""
  if not is_named_tuple(value):
    return None
  if overridden := reads_differently(type(value)):
    raise TypeError(f"{type(value).__name__} overrides {overridden}; a named tuple given to or returned by a function keeps the tuple's own")
  return type(value)


def record(cls: Any, parts: Any) -> Any:
  return tuple(parts) if cls is None else cls(*parts)


def like(value: Any, parts: Any) -> Any:
  """``parts`` as the tuple class of ``value``: a named tuple keeps its class and its field names."""
  return record(named(value), parts)


def classes(value: Any) -> Any:
  """The named tuple classes in ``value``, or ``None``. Equality of tuples ignores them."""
  if not isinstance(value, tuple):
    return None
  parts = tuple(classes(part) for part in value)
  nt = is_named_tuple(value)
  return (type(value) if nt else tuple, *parts) if nt or any(part is not None for part in parts) else None


def clash(a: Any, b: Any) -> str | None:
  """Name two different named tuple classes standing at one position of ``a`` and ``b``, if any."""
  if not isinstance(a, tuple) or not isinstance(b, tuple):
    return None
  if is_named_tuple(a) and is_named_tuple(b) and type(a) is not type(b):
    return f"{type(a).__name__} and {type(b).__name__}"
  return next((found for x, y in zip(a, b) if (found := clash(x, y))), None)


def _leaves(value: Any) -> list[Any]:
  """Every tensor leaf of ``value``, without consulting a declared structure."""
  if isinstance(value, tuple):
    return [leaf for item in tuple.__iter__(value) for leaf in _leaves(item)]
  return [value]


def _map_leaves(spec: _Spec | None, value: Any, what: str, leaf: Callable[[_Spec | None, Any], Any], *, rebuild: bool = True) -> Any:
  if isinstance(spec, _Tuple):
    parts = (_map_leaves(part, item, what, leaf, rebuild=rebuild) for part, item in zip(spec.parts, spec.unpack(value, what), strict=True))
    if rebuild:
      return record(spec.cls, parts)
    for _ in parts:
      pass
    return None
  if spec is None and isinstance(value, tuple):
    return like(value, (_map_leaves(None, item, what, leaf) for item in tuple.__iter__(value)))
  return leaf(spec, value)


class _Spec:
  """The ordered tensor names, types, layouts and nesting of a parameter or result.

  A leaf is passed directly. Tuples preserve their structure even with a single field.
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
  def is_variadic(self) -> bool:
    """Whether this spec contains a variable-length tuple whose arity comes from each call."""
    return False

  def materialize(self, value: Any, what: str) -> _Spec:
    """Resolve any variadic tuples in this spec against ``value``."""
    return self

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

  @cached_property
  def has_records(self) -> bool:
    return isinstance(self, _Tuple) and (self.cls is not None or any(part.has_records for part in self.parts))

  @cached_property
  def _leaf_specs(self) -> tuple[_Leaf, ...]:
    if isinstance(self, _Tuple):
      return tuple(leaf for part in self.parts for leaf in part._leaf_specs)
    assert isinstance(self, _Leaf)
    return (self,)

  def symbols(self, *, diff: bool | None = None, trace: object | None = None) -> Any:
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

  def flatten_symbolic(self, value: Any, what: str, *, allow_scalar: bool = False) -> tuple[Expr, ...]:
    """Validate and flatten a symbolic value."""
    raise NotImplementedError

  def flatten_numerical(self, value: Any, what: str) -> tuple[Array, ...]:
    """Validate and flatten a numerical value."""
    values: list[Array] = []

    def collect(spec: _Spec | None, item: Any) -> None:
      assert isinstance(spec, _Leaf)
      values.append(spec._numerical_value(item, what))

    _map_leaves(self, value, what, collect, rebuild=False)
    return tuple(values)

  def _numerical_values(self, values: tuple[Any, ...], what: str) -> tuple[Array, ...]:
    return tuple(leaf._numerical_value(value, what) for leaf, value in zip(self._leaf_specs, values, strict=True))

  def unflatten(self, values: tuple[Any, ...]) -> Any:
    """Rebuild this spec's structure from flat values."""
    raise NotImplementedError


class _Leaf(_Spec):
  """One named tensor, passed and returned unpacked."""

  def __init__(
    self,
    name: str,
    decl: LeafDecl = None,
    /,
    *,
    layout: Layout = None,
  ) -> None:
    if not isinstance(name, str) or not name:
      raise ValueError("expected a non-empty tensor name")
    self.names = (name,)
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

  def symbols(self, *, diff: bool | None = None, trace: object | None = None) -> Expr:
    type_ = self.types[0]
    if diff is not None:
      type_ = replace(type_, diff=diff)
    return Expr(ExprOp.INPUT, type=type_, name=self.names[0], attrs={"_trace": trace} if trace is not None else None)

  def relabel(self, prefix: str) -> _Leaf:
    return _Leaf(prefix + self.names[0], self.decls[0], layout=self.layouts[0] or self._layout_decls[0])

  def with_types(self, types: tuple[TensorType, ...]) -> _Leaf:
    if len(types) != 1:
      raise ValueError(f"leaf expects one resolved type, got {len(types)}")
    decl = self.decls[0]
    if isinstance(decl, _Hole):
      decl.check_rank(self.names[0], types[0].shape)
      if decl.sparse_only and types[0].pattern is None:
        raise TypeError(f"{self.names[0]!r} requires a sparse tensor with a stored pattern")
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

  @cached_property
  def _numerical_type(self) -> tuple[TensorType, np.dtype]:
    type_ = self.types[0]
    return type_, type_.dtype.numpy()

  def _numerical_value(self, value: NumericalArray, what: str) -> Array:
    if isinstance(value, Expr):
      raise ValueError(f"{what}: expected a numerical value for {self.names[0]!r}, got Expr")
    type_, dtype = self._numerical_type
    shape = type_.shape
    layout = self.layouts[0]
    if isinstance(layout, SparseLayout):
      return layout.numerical_values(value, shape, dtype)
    if _is_scipy_sparse(value):
      raise ValueError(f"{what}: sparse argument for dense leaf {self.names[0]!r}")
    array = np.asarray(value)
    if array.dtype != dtype:
      if not np.can_cast(array.dtype, dtype, "same_kind"):
        raise TypeError(f"{what}: cannot cast {array.dtype} to {type_.dtype} for {self.names[0]!r}")
      array = array.astype(dtype, copy=False)
    if array.shape != shape:
      raise ValueError(f"{what}: expected shape {shape} for {self.names[0]!r}, got {array.shape}")
    if layout is not None:
      return layout.numerical_values(array, shape, dtype)
    return array if array.flags.c_contiguous else np.ascontiguousarray(array)

  def unflatten(self, values: tuple[Any, ...]) -> Any:
    if len(values) != 1:
      raise ValueError(f"leaf expects one flat value, got {len(values)}")
    return values[0]


class _Tuple(_Spec):
  def __init__(
    self, parts: tuple[_Spec, ...], *, struct: str | None = None, parameter: str = "", fields: tuple[str, ...] = (), cls: Any = None
  ) -> None:
    self.cls = cls
    self.struct = struct
    self.parameter = parameter
    self.fields = fields
    self.parts = parts
    self._variadic = any(part.is_variadic for part in parts)
    if self._variadic:
      self.names = ()
      self.decls = ()
      self.layouts = ()
      self._layout_decls = ()
    else:
      self.names = tuple(name for part in parts for name in part.names)
      self.decls = tuple(decl for part in parts for decl in part.decls)
      self.layouts = tuple(layout for part in parts for layout in part.layouts)
      self._layout_decls = tuple(layout for part in parts for layout in part._layout_decls)
      if len(set(self.names)) != len(self.names):
        raise ValueError(f"duplicate names in {self.names}")

  @property
  def is_variadic(self) -> bool:
    return self._variadic

  def materialize(self, value: Any, what: str) -> _Tuple:
    if not self._variadic:
      return self
    items = self.unpack(value, what)
    return _Tuple(
      tuple(part.materialize(item, what) for part, item in zip(self.parts, items, strict=True)),
      struct=self.struct,
      parameter=self.parameter,
      fields=self.fields,
      cls=self.cls,
    )

  def with_parts(self, parts: tuple[_Spec, ...]) -> _Tuple:
    return _Tuple(parts, struct=self.struct, parameter=self.parameter, fields=self.fields, cls=self.cls)

  def unpack(self, value: Any, what: str) -> tuple[Any, ...]:
    if self.cls is not None and type(value) is not self.cls:
      raise ValueError(f"{what}: expected {self.cls.__name__} for {self.parameter!r}, got {type(value).__name__}")
    if isinstance(value, tuple) and len(value) == len(self.parts):
      return tuple(tuple.__iter__(value)) if self.cls is not None else value
    raise ValueError(f"{what}: value does not have the declared structure of {self.names or self.parameter}")

  def symbols(self, *, diff: bool | None = None, trace: object | None = None) -> Any:
    return record(self.cls, (part.symbols(diff=diff, trace=trace) for part in self.parts))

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

  def unflatten(self, values: tuple[Any, ...]) -> Any:
    out: list[Any] = []
    offset = 0
    for part in self.parts:
      out.append(part.unflatten(values[offset : offset + part.size]))
      offset += part.size
    return record(self.cls, out)


class _Variadic(_Spec):
  """A variable-length ``tuple[T, ...]`` declaration whose arity is materialized from each symbolic call."""

  def __init__(self, make_part: Callable[[str], _Spec], prefix: str, *, parameter: str = "") -> None:
    self._make_part = make_part
    self._prefix = prefix
    self.parameter = parameter or prefix
    self.names = ()
    self.decls = ()
    self.layouts = ()
    self._layout_decls = ()

  @property
  def is_variadic(self) -> bool:
    return True

  def materialize(self, value: Any, what: str) -> _Tuple:
    if not isinstance(value, tuple) or is_named_tuple(value):
      raise ValueError(f"{what}: expected a tuple for {self.parameter!r}, got {type(value).__name__}")
    parts = tuple(self._make_part(f"{self._prefix}_{i}").materialize(item, what) for i, item in enumerate(value))
    return _Tuple(parts, parameter=self.parameter)


def _flat_leaves(names: tuple[str, ...], types: tuple[LeafDecl, ...], layouts: tuple[LeafLayout, ...] | None) -> tuple[_Spec, ...]:
  if len(names) != len(types):
    raise ValueError(f"expected {len(types)} names, got {len(names)}")
  return tuple(_Leaf(name, type_, layout=layout) for name, type_, layout in zip(names, types, layouts or (None,) * len(types), strict=True))


def flat_spec(names: tuple[str, ...], types: tuple[LeafDecl, ...], *, layouts: tuple[LeafLayout, ...] | None = None) -> _Spec:
  """Build the private flat spec used by dynamic ``Function.factory`` results."""
  leaves = _flat_leaves(names, types, layouts)
  return leaves[0] if len(leaves) == 1 else _Tuple(leaves)


def inferred_input_spec(
  skeleton: tuple[Any, ...],
  fn: Callable[..., Any],
  *,
  layout: Literal["csr"] | None = None,
  use_param_names: bool = True,
) -> _Tuple:
  """Build a ``_Tuple`` input spec from a type ``skeleton``, naming leaves from ``fn`` and ``NamedTuple`` fields."""
  param_names: tuple[str, ...] = ()
  if use_param_names:
    try:
      params = tuple(inspect.signature(fn).parameters.values())
      if len(params) == len(skeleton) and all(p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) for p in params):
        param_names = tuple(p.name for p in params)
    except (TypeError, ValueError):
      pass
  used: set[str] = set()
  fallback = 0

  def unique(candidate: str | None) -> str:
    nonlocal fallback
    if candidate and candidate not in used:
      chosen = candidate
    else:
      while f"in{fallback}" in used:
        fallback += 1
      chosen = f"in{fallback}"
      fallback += 1
    used.add(chosen)
    return chosen

  def build(item: Any, prefix: str | None = None) -> _Spec:
    if isinstance(item, tuple):
      cls = named(item)
      if cls is not None:
        base = f"{prefix}_" if prefix else ""
        return _Tuple(
          tuple(build(part, f"{base}{field}") for field, part in zip(cls._fields, tuple.__iter__(item), strict=True)),
          cls=cls,
        )
      if prefix is not None:
        return _Tuple(tuple(build(part, f"{prefix}_{i}") for i, part in enumerate(item)))
      return _Tuple(tuple(build(part, None) for part in item))
    return _Leaf(unique(prefix), item, layout=layout if item.pattern is not None else None)

  if param_names:
    return _Tuple(tuple(build(part, pname) for pname, part in zip(param_names, skeleton, strict=True)))
  return cast(_Tuple, build(skeleton))


def inferred_outputs(value: Any, name: str, sparse_layout: Literal["csr"] | None = None) -> _Spec:
  """Read output nesting and tensor types from a symbolic trace; sparse leaves take ``sparse_layout``, or ``"csc"``."""
  leaves = _leaves(value)
  if any(not isinstance(leaf, Expr) for leaf in leaves):
    raise TypeError("function body must return expressions, optionally nested in tuples")
  single = len(leaves) == 1
  used: set[str] = set()
  fallback = 0

  def unique(candidate: str | None) -> str:
    nonlocal fallback
    if candidate and candidate not in used:
      chosen = candidate
    elif single and name not in used:
      chosen = name
    else:
      while f"out{fallback}" in used:
        fallback += 1
      chosen = f"out{fallback}"
      fallback += 1
    used.add(chosen)
    return chosen

  def build(item: Any, prefix: str | None = None) -> _Spec:
    if isinstance(item, tuple):
      cls = named(item)
      if cls is not None:
        base = "" if prefix is None else f"{prefix}_"
        return _Tuple(
          tuple(build(part, f"{base}{field}") for field, part in zip(cls._fields, tuple.__iter__(item), strict=True)),
          cls=cls,
        )
      if prefix is not None:
        return _Tuple(tuple(build(part, f"{prefix}_{i}") for i, part in enumerate(item)))
      return _Tuple(tuple(build(part, f"out{i}" if is_named_tuple(part) else None) for i, part in enumerate(item)))
    return _Leaf(unique(prefix), item.type, layout=sparse_layout if item.type.pattern is not None else None)

  return build(value)


def append_parameter(params: _Spec, spec: _Spec, /) -> _Tuple:
  """Append one parameter while preserving each existing parameter's nesting."""
  return _Tuple((*cast(_Tuple, params).parts, spec))


def flat_parameters(names: tuple[str, ...], types: tuple[TensorType, ...], *, layouts: tuple[LeafLayout, ...] | None = None) -> _Tuple:
  """Build a parameter list with one tensor per parameter."""
  return _Tuple(_flat_leaves(names, types, layouts))
