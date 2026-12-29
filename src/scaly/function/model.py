"""Function declarations and their cached concrete instances."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property, partial
import hashlib
import inspect
from typing import TYPE_CHECKING, Any, Literal, cast, overload

import numpy as np

from ..ir.expr import Expr
from ..ir.layout import _is_scipy_sparse, bind_sparse
from ..ir.types import CanonicalPattern, DType, TensorType, as_shape, dtypes
from .concrete import ConcreteFunction, DerivSpec
from .annotated import _read_spec
from .spec import (
  classes,
  inferred_input_spec,
  is_named_tuple,
  _Spec,
  _Tuple,
  _Hole,
  _Leaf,
  _dtype_hole,
  _is_hole,
  _pattern_hole,
  _shape_hole,
  _leaves,
  _map_leaves,
  flat_spec,
)

if TYPE_CHECKING:
  from typing_extensions import TypeForm
  from ..solvers.stats import SolverStats
  from .annotated import Bare, Dual, HasSym, Symbolic, Tup, _Dispatch, _NumericalCall, _SymbolicCall

  class _Instances:
    @overload
    def __get__[P: HasSym[Any], R](self, instance: Function[P, R], owner: object = None) -> dict[Any, ConcreteFunction[P, R]]: ...
    @overload
    def __get__(self, instance: object, owner: object = None) -> dict[Any, ConcreteFunction[Any, Any]]: ...
    def __get__(self, instance: object, owner: object = None) -> dict[Any, ConcreteFunction[Any, Any]]: ...

  class _Sparsity[SI, NI]:
    """``Function.sparsity`` once the parameters are read both ways."""

    @overload
    def __call__(self, *, of: str | None = None) -> CanonicalPattern | None: ...
    @overload
    def __call__[*Ns](self: _Sparsity[SI, tuple[*Ns]], *args: *Ns, of: str | None = None) -> CanonicalPattern | None: ...
    @overload
    def __call__[*Ss](self: _Sparsity[tuple[*Ss], NI], *args: *Ss, of: str | None = None) -> CanonicalPattern | None: ...
    def __call__(self, *args: Any, of: str | None = None) -> CanonicalPattern | None: ...

  class _SymSparsity[SI]:
    """``Function.sparsity`` for a symbolic-only function."""

    @overload
    def __call__(self, *, of: str | None = None) -> CanonicalPattern | None: ...
    @overload
    def __call__[*Ss](self: _SymSparsity[tuple[*Ss]], *args: *Ss, of: str | None = None) -> CanonicalPattern | None: ...
    def __call__(self, *args: Any, of: str | None = None) -> CanonicalPattern | None: ...

  class _SparsityOf:
    @overload
    def __get__[SI, NI](self, instance: Function[Dual[SI, NI], Any], owner: object = None) -> _Sparsity[SI, NI]: ...
    @overload
    def __get__[SI](self, instance: Function[HasSym[SI], Any], owner: object = None) -> _SymSparsity[SI]: ...
    @overload
    def __get__(self, instance: object, owner: object = None) -> object: ...
    def __get__(self, instance: object, owner: object = None) -> object: ...


def _structure(value: Any) -> Any:
  return tuple(_structure(part) for part in tuple.__iter__(value)) if isinstance(value, tuple) else "leaf"


def _types(skeleton: Any) -> tuple[TensorType, ...]:
  return tuple(_leaves(skeleton))


def _validate_skeleton(spec: _Spec, skeleton: Any, what: str) -> tuple[TensorType, ...]:
  if isinstance(spec, _Tuple):
    items = spec.unpack(skeleton, what)
    return tuple(t for part, item in zip(spec.parts, items, strict=True) for t in _validate_skeleton(part, item, what))
  if not isinstance(skeleton, TensorType):
    raise ValueError(f"{what}: value does not have the declared structure of {spec.names}")
  decl = spec.decls[0]
  if isinstance(decl, _Hole):
    decl.check_rank(spec.names[0], skeleton.shape)
    if decl.sparse_only and skeleton.pattern is None:
      raise TypeError(f"{spec.names[0]!r} requires a sparse tensor with a stored pattern")
  expected = (
    TensorType(skeleton.shape)
    if decl is None
    else TensorType(
      skeleton.shape if decl.shape_hole else decl.shape,
      skeleton.dtype if decl.dtype_hole else decl.dtype,
      decl.diff,
      skeleton.pattern if decl.pattern_hole else decl.pattern,
    )
    if isinstance(decl, _Hole)
    else decl
  )
  actual = replace(skeleton, diff=expected.diff)
  if actual != expected:
    raise TypeError(f"{what}: binding type {actual} contradicts declaration {expected}")
  return (actual,)


def _check_bare_leaf(value: Any, what: str) -> None:
  if not isinstance(value, (Expr, np.ndarray, np.generic, int, float)) and not _is_scipy_sparse(value):
    raise TypeError(f"{what}: bare function leaves must be Expr, ndarray, SciPy sparse or numeric scalars; use np.asarray or annotate the parameter")


# The instance-name token of a dtype bound to a dtype hole. When every dtype hole binds float64 the
# name has no dtype token, as for a plain shape hole. Otherwise every dtype hole has one, float64
# included, so the tokens say which leaf bound which dtype.
_DTYPE_TOKENS = {"float32": "f32", "float64": "f64", "int32": "i32", "int64": "i64", "bool": "b", "uint8": "u8"}


def _bound_dtype(value: Any) -> DType:
  """The dtype a dtype hole binds from an expression, a NumPy or SciPy array, or a Python value."""
  if isinstance(value, Expr):
    return value.type.dtype
  return dtypes.from_name((value if type(value) is np.ndarray or _is_scipy_sparse(value) else np.asarray(value)).dtype.name)


def _mangle(
  name: str,
  skeleton: Any,
  types: tuple[TensorType, ...],
  decls: tuple[TensorType | None, ...] | None = None,
  named_tree: Any = None,
) -> str:
  tokens = []
  bare = decls is None
  decls = decls if decls is not None else (None,) * len(types)
  dtype_tokens = any((bare or _dtype_hole(decl)) and type_.dtype != dtypes.float64 for decl, type_ in zip(decls, types, strict=True))
  for decl, type_ in zip(decls, types, strict=True):
    if _shape_hole(decl):
      tokens.append("x".join(map(str, type_.shape)) if type_.shape else "s")
    if (bare or _dtype_hole(decl)) and dtype_tokens:
      tokens.append(_DTYPE_TOKENS[type_.dtype.name])
    if _pattern_hole(decl) or decl is None and type_.pattern is not None:
      tokens.append(f"p{type_.pattern.digest[:8]}" if type_.pattern is not None else "pdense")
  shapes = "_".join(tokens)
  nesting = hashlib.sha256((repr(_structure(skeleton)) + ("" if classes(skeleton) is None else repr(named_tree))).encode()).hexdigest()[:6]
  return "_".join(part for part in (name, shapes, f"t{nesting}") if part)


@dataclass(frozen=True, eq=False, repr=False)
class Function[Parameters, Result]:
  """A Python body and declarations, traced once for each binding of its shape, dtype and pattern holes.

  Calling with symbolic leaves embeds the selected instance in a graph. Numerical leaves
  evaluate its compiled code. Each call takes one positional argument per declared parameter.
  ``instantiate`` returns the concrete graph for inspection or ahead-of-time compilation.
  """

  # ``Parameters`` and ``Result`` are read two ways, symbolically and numerically, to type a call.

  name: str
  _fn: Callable[..., Any]
  inputs: _Spec | None
  outputs: _Spec | None
  symbolic_only: bool = False
  outline: bool = False
  if TYPE_CHECKING:

    def _declarations(self) -> tuple[Parameters, Result]: ...

    instances: _Instances = field(init=False)
  else:
    instances: dict[Any, ConcreteFunction[Any, Any]] = field(init=False, default_factory=dict)
  _argument_cache: dict[Any, ConcreteFunction[Any, Any]] = field(init=False, default_factory=dict)
  _instance_names: dict[str, Any] = field(init=False, default_factory=dict)
  _record_tags: dict[type, tuple[str, int]] = field(init=False, default_factory=dict)
  _record_counts: dict[tuple[str, str, tuple[str, ...]], int] = field(init=False, default_factory=dict)

  def _class_tag(self, cls: type) -> tuple[str, int]:
    tag = self._record_tags.get(cls)
    if tag is None:
      sig = (cls.__module__, cls.__qualname__, getattr(cls, "_fields", ()))
      index = self._record_counts.get(sig, 0)
      self._record_counts[sig] = index + 1
      tag = (f"{cls.__module__}.{cls.__qualname__}", index)
      self._record_tags[cls] = tag
    return tag

  def _named(self, value: Any) -> Any:
    if not isinstance(value, tuple):
      return None
    tag = self._class_tag(type(value)) if is_named_tuple(value) else None
    return (tag, getattr(value, "_fields", ()), *(self._named(part) for part in tuple.__iter__(value)))

  # fmt: off
  @staticmethod
  @overload
  def build[R](body: Callable[..., Any], inputs: tuple[()], outputs: TypeForm[R] | None = None, name: str | None = None) -> Function[Tup[()], R]: ...
  @staticmethod
  @overload
  def build[A, R](body: Callable[..., Any], inputs: tuple[TypeForm[A]], outputs: TypeForm[R] | None = None, name: str | None = None) -> Function[Tup[A], R]: ...
  @staticmethod
  @overload
  def build[A, B, R](body: Callable[..., Any], inputs: tuple[TypeForm[A], TypeForm[B]], outputs: TypeForm[R] | None = None, name: str | None = None) -> Function[Tup[A, B], R]: ...
  @staticmethod
  @overload
  def build[A, B, C, R](body: Callable[..., Any], inputs: tuple[TypeForm[A], TypeForm[B], TypeForm[C]], outputs: TypeForm[R] | None = None, name: str | None = None) -> Function[Tup[A, B, C], R]: ...
  @staticmethod
  @overload
  def build[A, B, C, D, R](body: Callable[..., Any], inputs: tuple[TypeForm[A], TypeForm[B], TypeForm[C], TypeForm[D]], outputs: TypeForm[R] | None = None, name: str | None = None) -> Function[Tup[A, B, C, D], R]: ...
  @staticmethod
  @overload
  def build[A, B, C, D, E, R](body: Callable[..., Any], inputs: tuple[TypeForm[A], TypeForm[B], TypeForm[C], TypeForm[D], TypeForm[E]], outputs: TypeForm[R] | None = None, name: str | None = None) -> Function[Tup[A, B, C, D, E], R]: ...
  @staticmethod
  @overload
  def build[A, B, C, D, E, F, R](body: Callable[..., Any], inputs: tuple[TypeForm[A], TypeForm[B], TypeForm[C], TypeForm[D], TypeForm[E], TypeForm[F]], outputs: TypeForm[R] | None = None, name: str | None = None) -> Function[Tup[A, B, C, D, E, F], R]: ...
  @staticmethod
  @overload
  def build[A, B, C, D, E, F, G, R](body: Callable[..., Any], inputs: tuple[TypeForm[A], TypeForm[B], TypeForm[C], TypeForm[D], TypeForm[E], TypeForm[F], TypeForm[G]], outputs: TypeForm[R] | None = None, name: str | None = None) -> Function[Tup[A, B, C, D, E, F, G], R]: ...
  @staticmethod
  @overload
  def build[A, B, C, D, E, F, G, H, R](body: Callable[..., Any], inputs: tuple[TypeForm[A], TypeForm[B], TypeForm[C], TypeForm[D], TypeForm[E], TypeForm[F], TypeForm[G], TypeForm[H]], outputs: TypeForm[R] | None = None, name: str | None = None) -> Function[Tup[A, B, C, D, E, F, G, H], R]: ...
  @staticmethod
  @overload
  def build[S, N, R](body: Callable[..., Any], inputs: tuple[TypeForm[Dual[S, N]], ...], outputs: TypeForm[R] | None = None, name: str | None = None) -> Function[Dual[tuple[S, ...], tuple[N, ...]], R]: ...
  # fmt: on
  @staticmethod
  def build(body: Callable[..., Any], inputs: tuple[Any, ...], outputs: Any = None, name: str | None = None) -> Function[Any, Any]:
    """Trace a Python callable with one annotation per positional parameter. Omit outputs to infer them from the body."""
    name = name or getattr(body, "__name__", "fn")
    if not isinstance(inputs, tuple):
      raise TypeError(f"{name}: inputs must be a tuple of annotations, e.g. (sc.Vector3d,) for one argument")
    parameters = tuple(inspect.signature(body).parameters.values())
    if len(parameters) != len(inputs) or any(p.kind not in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) for p in parameters):
      raise TypeError(f"{name}: declare one annotation per positional parameter, got {len(inputs)} declarations for {len(parameters)} parameters")
    specs = _Tuple(tuple(_read_spec(hint, p.name, name) for p, hint in zip(parameters, inputs, strict=True)))
    return _traced(Function(name, body, specs, None if outputs is None else _read_spec(outputs, name, name, output=True)))

  def _build(self, types: tuple[TensorType, ...]) -> ConcreteFunction[Any, Any]:
    assert self.inputs is not None
    inputs = self.inputs.with_types(types)
    skeleton = inputs.unflatten(types)
    name = _mangle(self.name, skeleton, types, self.inputs.decls, self._named(skeleton)) if self.inputs.has_holes else self.name
    return ConcreteFunction._trace(
      name,
      self._fn,
      inputs,
      self.outputs,
      output_name=self.name,
      output_layout="csr" if self.symbolic_only else None,
      symbolic_only=self.symbolic_only,
      outline=self.outline,
    )

  def _build_materialized(self, spec: _Spec, skeleton: Any) -> ConcreteFunction[Any, Any]:
    types = _types(skeleton)
    inputs = spec.with_types(types)
    name = _mangle(self.name, skeleton, types, None, self._named(skeleton))
    return ConcreteFunction._trace(
      name,
      self._fn,
      inputs,
      self.outputs,
      output_name=self.name,
      output_layout="csr" if self.symbolic_only else None,
      symbolic_only=self.symbolic_only,
      outline=self.outline,
    )

  def _build_bare(self, skeleton: Any, canonical: bool) -> ConcreteFunction[Any, Any]:
    layout: Literal["csr"] | None = "csr" if canonical or self.symbolic_only else None
    inputs = inferred_input_spec(skeleton, self._fn, layout=layout, use_param_names=self.symbolic_only)
    name = _mangle(self.name, skeleton, _types(skeleton), None, self._named(skeleton)) + ("_csr" if canonical and not self.symbolic_only else "")
    return ConcreteFunction._trace(
      name,
      self._fn,
      inputs,
      self.outputs,
      output_name=self.name,
      output_layout=layout,
      symbolic_only=self.symbolic_only,
      outline=self.outline,
    )

  def _key_classes(self, skeleton: Any) -> Any:
    """The named tuple classes that select an instance when inputs are inferred or variadic."""
    return classes(skeleton) if self.inputs is None or self.inputs.is_variadic else None

  def _key(self, key: Any, skeleton: Any) -> Any:
    cls_tree = self._key_classes(skeleton)
    return key if cls_tree is None else (key, cls_tree)

  def _cache(self, key: Any, build: Callable[[], ConcreteFunction[Any, Any]]) -> ConcreteFunction[Parameters, Result]:
    if key not in self.instances:
      instance = build()
      if instance.name in self._instance_names and self._instance_names[instance.name] != key:
        raise ValueError(f"{self.name}: instance name collision for {instance.name!r}")
      self._instance_names[instance.name] = key
      self.instances[key] = instance
    return self.instances[key]

  if TYPE_CHECKING:

    def _parameters(self) -> Parameters: ...
    def _result(self) -> Result: ...

    __call__ = _Dispatch()
    symbolic_call = _SymbolicCall()
    numerical_call = _NumericalCall()

  def instantiate(self, shapes: tuple[int | tuple[int, ...] | TensorType, ...] | None = None, /) -> ConcreteFunction[Parameters, Result]:
    """Bind input shape holes in flat leaf order and return the cached graph instance.

    A fully declared function needs no arguments. Bare functions must be bound by calling them.
    ``TensorType`` bindings must agree with the declaration's dtype and differentiability. A dtype
    or pattern hole is bound only by a ``TensorType``.
    """
    if self.inputs is None:
      raise TypeError(f"{self.name}: a bare or unannotated function has no declared leaves to bind; call it instead")
    if self.inputs.is_variadic:
      raise TypeError(f"{self.name}: a function with variadic tuple parameters has no fixed leaves to bind; call it instead")
    if shapes is None:
      if self.inputs.has_holes:
        raise TypeError(f"{self.name} has shape holes, dtype holes or pattern holes in {self.inputs.names}; pass types to bind them")
      types = self.inputs.types
    else:
      if len(shapes) != self.inputs.size:
        raise TypeError(f"{self.name}: declared {self.inputs.size} leaves, got {len(shapes)} bindings")
      for decl, shape in zip(self.inputs.decls, shapes, strict=True):
        if not isinstance(shape, TensorType) and (_pattern_hole(decl) or _dtype_hole(decl)):
          raise TypeError(f"{self.name}: a {'pattern' if _pattern_hole(decl) else 'dtype'} hole needs a TensorType binding")
      types = tuple(
        shape
        if isinstance(shape, TensorType)
        else TensorType(as_shape(shape), decl.dtype, decl.diff, decl.pattern)
        if decl is not None
        else TensorType(as_shape(shape))
        for decl, shape in zip(self.inputs.decls, shapes, strict=True)
      )
      for decl, type_ in zip(self.inputs.decls, types, strict=True):
        expected = (
          TensorType(type_.shape)
          if decl is None
          else TensorType(
            type_.shape if decl.shape_hole else decl.shape,
            type_.dtype if decl.dtype_hole else decl.dtype,
            decl.diff,
            type_.pattern if decl.pattern_hole else decl.pattern,
          )
          if isinstance(decl, _Hole)
          else decl
        )
        if expected != type_:
          raise TypeError(f"{self.name}: binding type {type_} contradicts declaration {expected}")
    return self._cache(self._instance_key(types), lambda: self._build(types))

  def _instance_key(self, types: tuple[TensorType, ...]) -> Any:
    layouts = (() if self.inputs is None else self.inputs.with_types(types).layouts) + (() if self.outputs is None else self.outputs.layouts)
    return (types, layouts) if any(layout is not None for layout in layouts) else types

  @cached_property
  def _fixed_call_instance(self) -> ConcreteFunction[Any, Any] | None:
    if self.inputs is None or self.inputs.is_variadic or self.inputs.has_holes or self.inputs.has_records:
      return None
    instance = self.instantiate()
    actual = instance.input_spec
    if not instance.symbolic_only and not actual.has_records and self.inputs.types == actual.types:
      if _structure(self.inputs.unflatten(self.inputs.types)) != _structure(actual.unflatten(actual.types)):
        return None
      return instance
    return None

  def _resolve(self, args: tuple[Any, ...], what: str) -> ConcreteFunction[Any, Any]:
    return self._prepare_arguments(args, what)[0]

  def _prepare_arguments(
    self, args: tuple[Any, ...], what: str, *, fixed: ConcreteFunction[Any, Any] | None = None
  ) -> tuple[ConcreteFunction[Any, Any], tuple[Any, ...]]:
    if self.symbolic_only and any(not isinstance(leaf, Expr) for leaf in _leaves(args)):
      raise TypeError(f"{what}: symbolic-only function requires Expr inputs; wrap numerical constants in scaly.const")
    spec_root = self.inputs
    if spec_root is not None and spec_root.is_variadic:
      spec_root = spec_root.materialize(args, what)
    if isinstance(spec_root, _Tuple) and len(args) != len(spec_root.parts):
      raise ValueError(f"{what}: expected {len(spec_root.parts)} arguments, got {len(args)}")
    prepared = []
    canonical = []

    def bind(spec: _Spec | None, value: Any) -> Any:
      if spec is None:
        _check_bare_leaf(value, what)
      decl = None if spec is None else spec.decls[0]
      name = "input" if spec is None else spec.names[0]
      infer_dtype = spec is None or _dtype_hole(decl)
      if infer_dtype and not isinstance(value, Expr) and not _is_scipy_sparse(value):
        value = np.asarray(value)
      dtype = _bound_dtype(value) if infer_dtype else dtypes.float64 if decl is None else decl.dtype
      if isinstance(value, Expr):
        shape = value.shape
        if value.type.dtype != dtype:
          raise ValueError(f"{what}: expected dtype {dtype} for {name!r}, got {value.type.dtype}")
        if decl is not None and not _pattern_hole(decl) and value.type.pattern is not decl.pattern:
          raise ValueError(f"{what}: different stored pattern for {name!r}")
      else:
        shape = value.shape if type(value) is np.ndarray else np.shape(value)
        if decl is not None and decl.pattern is not None and shape != decl.shape and shape == decl.storage_shape:
          shape = decl.shape
      if decl is not None and not _shape_hole(decl) and shape != decl.shape:
        raise ValueError(f"{what}: expected shape {decl.shape} for {name!r}, got {shape}")
      if fixed is not None:
        prepared.append(value)
        return None
      if spec is None or _pattern_hole(decl):
        pattern = value.type.pattern if isinstance(value, Expr) else None
        if _is_scipy_sparse(value):
          pattern, value = bind_sparse(value, dtype.numpy())
          canonical.append(len(prepared))
        prepared.append(value)
        return TensorType(shape, dtype, True if decl is None else decl.diff, pattern)
      if isinstance(decl, _Hole):
        prepared.append(value)
        return TensorType(shape, dtype, decl.diff, decl.pattern)
      prepared.append(value)
      return TensorType(shape) if decl is None else decl

    skeleton = _map_leaves(spec_root, args, what, bind, rebuild=fixed is None)
    if fixed is not None:
      return fixed, tuple(prepared)
    instance = self._bind(skeleton, what, canonical=self.symbolic_only)
    for index in canonical:
      layout = instance.input_spec.layouts[index]
      assert layout is not None
      prepared[index] = prepared[index][..., layout.permutation]
    return instance, cast(tuple[Any, ...], instance.input_spec.unflatten(tuple(prepared)))

  def _evaluate(self, args: tuple[Any, ...], *, numerical: bool = False) -> Any:
    fixed = self._fixed_call_instance if self.instances else None
    what = f"{self.name}.numerical_call" if numerical else self.name
    instance, prepared = self._prepare_arguments(args, what, fixed=fixed)
    if fixed is not None:
      return instance._evaluate(prepared, flat=True, numerical=numerical)
    return instance.numerical_call(*prepared) if numerical else instance(*prepared)

  def _bind(self, skeleton: Any, what: str, *, canonical: bool = False) -> ConcreteFunction[Any, Any]:
    """Select the instance for ``skeleton``.

    With ``canonical``, a bare instance stores its sparse leaves in canonical (CSR) order at both
    boundaries. A loop body or condition takes it: the loop alternates the carry between buffers
    without reordering it, and no outside caller reads the body's own order.
    """
    if self.inputs is not None and self.inputs.is_variadic:
      spec_root = self.inputs.materialize(skeleton, what)
      bound_types = _validate_skeleton(spec_root, skeleton, what)
      skeleton = spec_root.unflatten(bound_types)
      key = self._key(skeleton, skeleton)
      if key not in self._argument_cache:
        self._argument_cache[key] = self._cache(key, lambda: self._build_materialized(spec_root, skeleton))
      return self._argument_cache[key]
    if self.inputs is not None:
      bound_types = _validate_skeleton(self.inputs, skeleton, what)
      skeleton = self.inputs.unflatten(bound_types)
    canonical = (canonical or self.symbolic_only) and self.inputs is None and any(type_.pattern is not None for type_ in _types(skeleton))
    key = self._key((skeleton, "csr") if canonical and not self.symbolic_only else skeleton, skeleton)
    if key not in self._argument_cache:
      instance = self._cache(key, lambda: self._build_bare(skeleton, canonical)) if self.inputs is None else self.instantiate(_types(skeleton))
      self._argument_cache[key] = instance
    return self._argument_cache[key]

  if not TYPE_CHECKING:

    def __call__(self, *args: Any) -> Any:
      """Bind open input types and call the instance. An empty call evaluates numerically unless symbolic-only."""
      if self.symbolic_only:
        return self.symbolic_call(*args)
      return self._evaluate(args)

    def symbolic_call(self, *args: Any) -> Any:
      """Embed a symbolic call, including the zero-input case."""
      instance, prepared = self._prepare_arguments(args, f"{self.name}.symbolic_call")
      return instance.symbolic_call(*prepared)

    def numerical_call(self, *args: Any) -> Any:
      """Bind shapes, compile the instance, and evaluate its numerical outputs."""
      if self.symbolic_only:
        raise TypeError(f"{self.name}: symbolic-only function cannot be called numerically; call it inside a @sc.function")
      return self._evaluate(args, numerical=True)

  @classmethod
  def _from_instance[P, R](cls, instance: ConcreteFunction[P, R]) -> Function[P, R]:
    function = cast(
      Function[P, R],
      cls(
        instance.name,
        cast(Callable[..., Any], instance.symbolic_call),
        instance.input_spec,
        instance.output_spec,
        symbolic_only=instance.symbolic_only,
        outline=instance.outline,
      ),
    )
    function._cache(function._instance_key(instance.input_spec.types), lambda: instance)
    return function

  def factory(self, name: str, inputs: Sequence[str], outputs: Sequence[str | DerivSpec], aux: Any = None) -> Function:
    """Derive named outputs once per binding, with one parameter per selected input leaf.

    Shape templates must include every open source input in ``inputs``. Fixed source inputs
    may be omitted when the requested outputs do not depend on them. Seeds use ``fwd:<input>``
    and weights use ``lam:<output>``, as in ``ConcreteFunction.factory``.
    """
    if self.inputs is None or not self.inputs.has_holes:
      return Function._from_instance(self.instantiate().factory(name, inputs, outputs, aux))
    input_names, requests = tuple(inputs), tuple(outputs)
    combinations = {key: tuple(value) for key, value in (aux or {}).items()}
    source_inputs = self.inputs
    declarations = dict(zip(source_inputs.names, source_inputs.decls, strict=True))
    missing = [key for key, decl in declarations.items() if _is_hole(decl) and key not in input_names]
    if missing:
      raise ValueError(f"factory inputs must bind open source inputs: {missing}")

    def declaration(key: str) -> TensorType | None:
      if key in declarations:
        return declarations[key]
      if key.startswith("fwd:") and key[4:] in declarations:
        return declarations[key[4:]]
      if key.startswith("lam:"):
        decl = None if self.outputs is None else self.outputs.decls[self.outputs.index(key[4:])]
        return _Hole(shape_hole=True, dtype_hole=True, pattern_hole=True) if decl is None and layouts.get(key) in (None, "csc", "csr") else decl
      raise ValueError(f"unknown factory input: {key!r}")

    input_layouts = dict(zip(source_inputs.names, source_inputs._layout_decls, strict=True))
    output_layouts = {} if self.outputs is None else dict(zip(self.outputs.names, self.outputs._layout_decls, strict=True))
    layouts = {**input_layouts, **{f"fwd:{k}": v for k, v in input_layouts.items()}, **{f"lam:{k}": v for k, v in output_layouts.items()}}
    parameters = _Tuple(tuple(_Leaf(key, declaration(key), layout=layouts.get(key)) for key in input_names))
    output_names = tuple(request if isinstance(request, str) else request.output_name for request in requests)

    def source_skeleton(skeleton: Any) -> Any:
      bindings = dict(zip(input_names, _types(skeleton), strict=True))
      return source_inputs.unflatten(tuple(bindings[key] if _is_hole(decl) else decl for key, decl in declarations.items()))

    return lift(
      self,
      parameters,
      flat_spec(output_names, (None,) * len(output_names)),
      lambda concrete: concrete.factory(derived_name(self, concrete, name, name), input_names, requests, combinations),
      name=name,
      source_skeleton=source_skeleton,
    )

  if TYPE_CHECKING:
    sparsity = _SparsityOf()
  else:

    def sparsity(self, *args: Any, of: str | None = None) -> CanonicalPattern | None:
      """Return a sparse output's stored pattern without numerical evaluation or compilation.

      Pass the same arguments as a call to select its binding. Fully specified functions also
      accept no arguments. ``of`` selects an output by name and is required for multiple outputs.
      Dense outputs return ``None``. A batched sparse output returns the pattern its matrices share.
      """
      instance = self._resolve(args, f"{self.name}.sparsity") if args or self.inputs is None else self.instantiate()
      if of is None:
        if len(instance.output_names) != 1:
          raise ValueError(f"of must be specified; declared {instance.output_names}")
        of = instance.output_names[0]
      return instance.outputs[instance.output_spec.index(of)].type.pattern

  def compile(self) -> None:
    """Compile a fully specified function ahead of its first numerical call."""
    if self.symbolic_only:
      raise TypeError(f"{self.name}: symbolic-only function cannot be compiled standalone; call it inside a @sc.function")
    self.instantiate().compile()

  def recompile(self) -> None:
    """Drop a fully specified function's compiled handle so its next numerical call uses another cache path."""
    if self.symbolic_only:
      raise TypeError(f"{self.name}: symbolic-only function cannot be compiled standalone; call it inside a @sc.function")
    self.instantiate().recompile()

  def with_device(self, device: Any) -> Function[Any, Any]:
    """Return a fully specified function with the requested device placement."""
    if self.symbolic_only:
      raise TypeError(f"{self.name}: symbolic-only function cannot be compiled standalone; call it inside a @sc.function")
    return Function._from_instance(self.instantiate().with_device(device))

  def solver_stats(self, name: str | None = None) -> SolverStats:
    """Return the latest statistics for a solver in the fully specified graph."""
    if self.symbolic_only:
      raise TypeError(f"{self.name}: symbolic-only function has no standalone solver statistics")
    return self.instantiate().solver_stats(name)

  if TYPE_CHECKING:

    @overload
    def __get__(self, instance: None, owner: type | None = None) -> Function[Parameters, Result]: ...
    @overload
    def __get__[Obj, *Ps](
      self: Function[Symbolic[Obj, *Ps], Result], instance: Obj, owner: type[Obj] | None = None
    ) -> Function[Symbolic[*Ps], Result]: ...
    @overload
    def __get__[Obj, *Ps](self: Function[Tup[Obj, *Ps], Result], instance: Obj, owner: type[Obj] | None = None) -> Function[Tup[*Ps], Result]: ...
    @overload
    def __get__[Obj, *Ps](self: Function[Bare[Obj, *Ps], Result], instance: Obj, owner: type[Obj] | None = None) -> Function[Bare[*Ps], Result]: ...
    @overload
    def __get__(self, instance: object, owner: type | None = None) -> Function[Any, Result]: ...
    def __get__(self, instance: Any, owner: type | None = None) -> Any: ...
  else:

    def __get__(self, instance: Any, owner: type | None = None) -> Function[Any, Any]:
      if instance is None or self.inputs is not None:
        return self
      return _bind_method(
        self,
        instance,
        self.name,
        self._fn,
        None,
        self.outputs,
        symbolic_only=self.symbolic_only,
        outline=self.outline,
      )


_BOUND_METHODS_ATTR = "_scaly_bound_methods"


def _bind_method(
  descriptor: object,
  instance: Any,
  name: str,
  fn: Callable[..., Any],
  inputs: _Spec | None,
  outputs: _Spec | None,
  *,
  symbolic_only: bool,
  outline: bool,
) -> Function[Any, Any]:
  inst_dict = getattr(instance, "__dict__", None)
  cache: dict[object, Function[Any, Any]] | None = None
  if isinstance(inst_dict, dict):
    cache = inst_dict.get(_BOUND_METHODS_ATTR)
    if cache is None:
      cache = {}
      inst_dict[_BOUND_METHODS_ATTR] = cache
    cached = cache.get(descriptor)
    if cached is not None:
      return cached
  bound_fn = partial(fn, instance)
  bound_inputs = inputs if inputs is not None else (_Tuple(()) if not inspect.signature(bound_fn).parameters else None)
  bound = _traced(Function(name, bound_fn, bound_inputs, outputs, symbolic_only=symbolic_only, outline=outline))
  if cache is not None:
    cache[descriptor] = bound
  return bound


@dataclass(frozen=True, eq=False, repr=False)
class _MethodFunction:
  """Descriptor binding an annotated ``@sc.function`` method per instance without retaining dead instances."""

  name: str
  _fn: Callable[..., Any]
  inputs: _Spec | None
  outputs: _Spec | None
  symbolic_only: bool = False
  outline: bool = False

  def __get__(self, instance: Any, owner: type | None = None) -> Any:
    if instance is None:
      return self
    return _bind_method(
      self,
      instance,
      self.name,
      self._fn,
      self.inputs,
      self.outputs,
      symbolic_only=self.symbolic_only,
      outline=self.outline,
    )

  def __call__(self, instance: Any, *args: Any, **kwargs: Any) -> Any:
    return self.__get__(instance, type(instance))(*args, **kwargs)


def as_concrete[P, R](function: Function[P, R] | ConcreteFunction[P, R]) -> ConcreteFunction[P, R]:
  """Resolve a fully specified declaration at a graph consumer's boundary."""
  return function.instantiate() if isinstance(function, Function) else function


def _traced[F: Function[Any, Any]](function: F) -> F:
  """Trace a fully declared function where it is defined, so errors in its body surface there."""
  if function.inputs is not None and not function.inputs.is_variadic and not function.inputs.has_holes:
    function.instantiate()
  return function


@dataclass(frozen=True, eq=False, repr=False)
class _Derived(Function[Any, Any]):
  _source: Function[Any, Any] = field(kw_only=True)
  _transform: Callable[[ConcreteFunction[Any, Any]], ConcreteFunction[Any, Any]] = field(kw_only=True)
  _source_skeleton: Callable[[Any], Any] = field(kw_only=True)
  _transformed: dict[ConcreteFunction[Any, Any], ConcreteFunction[Any, Any]] = field(init=False, default_factory=dict)

  def _transformed_instance(self, skeleton: Any) -> ConcreteFunction[Any, Any]:
    source_skeleton = self._source_skeleton(skeleton)
    declared = self._source.inputs
    if (
      self.inputs is None
      and declared is not None
      and not declared.is_variadic
      and _structure(declared.unflatten(declared.decls)) == _structure(source_skeleton)
    ):
      source_skeleton = declared.unflatten(
        tuple(
          type_ if _dtype_hole(decl) else replace(type_, dtype=dtypes.float64 if decl is None else decl.dtype)
          for decl, type_ in zip(declared.decls, _types(source_skeleton), strict=True)
        )
      )
    source = self._source._bind(source_skeleton, self.name)
    if source not in self._transformed:
      self._transformed[source] = self._transform(source)
    return self._transformed[source]

  def _bind(self, skeleton: Any, what: str, *, canonical: bool = False) -> ConcreteFunction[Any, Any]:
    """Give each seed or multiplier whose dtype the declaration leaves open the bound source's dtype.

    The arguments of the source alone select its instance, so an open seed dtype takes the dtype
    of the leaf it seeds, as a declared one would. A numerical seed is then converted as for any
    declared leaf, and a symbolic seed of another dtype is rejected by the instance. The transform
    fixes the layouts, so ``canonical`` is ignored.
    """
    cache_key = self._key(skeleton, skeleton)
    if cache_key in self._argument_cache:
      return super()._bind(skeleton, what)
    declared = self.inputs
    if declared is not None and declared.is_variadic:
      if cache_key not in self._argument_cache:
        self._argument_cache[cache_key] = self._cache(cache_key, lambda: self._derive(skeleton))
      return self._argument_cache[cache_key]
    structure = _structure(skeleton)
    if declared is not None and _structure(declared.unflatten(declared.decls)) != structure:
      raise ValueError(f"{what}: value does not have the declared structure of {declared.names}")
    input_spec = self._transformed_instance(skeleton).input_spec
    expected = input_spec.types
    types = _types(skeleton)
    if len(expected) == len(types) and types != expected:
      if declared is None and _structure(input_spec.unflatten(expected)) != structure:
        return super()._bind(skeleton, what)
      spec = input_spec if declared is None else declared
      decls = (None,) * len(types) if declared is None else declared.decls
      bound = spec.unflatten(
        tuple(
          replace(type_, dtype=want.dtype)
          if (decl is None or _dtype_hole(decl)) and type_.shape == want.shape and type_.dtype != want.dtype
          else type_
          for decl, type_, want in zip(decls, types, expected, strict=True)
        )
      )
      if bound != skeleton:
        self._argument_cache[cache_key] = super()._bind(bound, what)
    return super()._bind(skeleton, what)

  def _derive(self, skeleton: Any) -> ConcreteFunction[Any, Any]:
    instance = self._transformed_instance(skeleton)
    expected = instance.input_spec.unflatten(instance.input_spec.types)

    def compatible(left: Any, right: Any) -> bool:
      if isinstance(left, tuple):
        return (
          isinstance(right, tuple)
          and len(left) == len(right)
          and all(compatible(a, b) for a, b in zip(tuple.__iter__(left), tuple.__iter__(right), strict=True))
        )
      return isinstance(right, TensorType) and left.shape == right.shape and left.dtype == right.dtype and left.pattern is right.pattern

    if not compatible(expected, skeleton):
      raise ValueError(f"{self.name}: seed or argument types do not match the bound source instance")
    return instance

  def _build(self, types: tuple[TensorType, ...]) -> ConcreteFunction[Any, Any]:
    assert self.inputs is not None
    return self._derive(self.inputs.unflatten(types))

  def _build_bare(self, skeleton: Any, canonical: bool) -> ConcreteFunction[Any, Any]:
    return self._derive(skeleton)


def lift(
  source: Function[Any, Any],
  inputs: _Spec | None,
  outputs: _Spec | None,
  transform: Callable[[ConcreteFunction[Any, Any]], ConcreteFunction[Any, Any]],
  *,
  name: str,
  source_skeleton: Callable[[Any], Any] = lambda skeleton: skeleton,
) -> Function[Any, Any]:
  """Apply a concrete graph transform once for each source binding."""
  return _traced(
    _Derived(
      name,
      source._fn,
      inputs,
      outputs,
      symbolic_only=source.symbolic_only,
      _source=source,
      _transform=transform,
      _source_skeleton=source_skeleton,
    )
  )


def derived_name(source: Function, concrete: ConcreteFunction, requested: str | None, default: str) -> str:
  """Give explicit derivative names the source's deterministic specialization suffix."""
  if requested is None:
    return default
  if source.inputs is None or source.inputs.has_holes or source.inputs.is_variadic:
    skeleton = concrete.input_spec.unflatten(concrete.input_spec.types)
    return _mangle(
      requested,
      skeleton,
      concrete.input_spec.types,
      None if source.inputs is None or source.inputs.is_variadic else source.inputs.decls,
      source._named(skeleton),
    )
  return requested
