"""Typed mapped callables, carried loops, conditional calls, argument markers and affine views."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from collections.abc import Callable, Iterator
from itertools import repeat
from typing import TYPE_CHECKING, Any, Literal, cast, overload

import numpy as np
from scipy import sparse

from ..ir.expr import Expr, ExprLike, ExprOp, as_expr, common_lowering, stop_gradient, pack, values
from ..ir.expr_spec import loop_result_type
from ..ir.layout import bind_sparse
from ..ir.types import CanonicalPattern, DType, TensorType
from .model import Function, _Derived, _bound_dtype, _check_bare_leaf, _traced, as_concrete
from .spec import (
  clash,
  classes,
  is_named_tuple,
  like,
  record,
  _Spec,
  _Tuple,
  _Variadic,
  _Hole,
  _Leaf,
  _dtype_hole,
  _leaves,
  _pattern_hole,
)
from .concrete import ConcreteFunction

if TYPE_CHECKING:
  from .annotated import Dual, HasNum, HasSym, Symbolic, _SymTree


type _Callee[SO] = Function[object, HasSym[SO]] | ConcreteFunction[Any, Any, SO, Any]
type _DualCalleeOf[SO] = Function[HasNum[Any], HasSym[SO]] | ConcreteFunction[Any, Any, SO, Any]
type _DualCallee = Function[HasNum[Any], Any] | ConcreteFunction[Any, Any, Any, Any]


def _mapped_call(callee: _Callee[Any], length: int, inputs: Any, output: int = 0) -> Expr:
  """Create an independent ``ExprOp.LOOP`` node: ``length`` independent calls of ``callee``.

  ``inputs`` holds one ``(outer, start, stride)`` per callee input, in order. The i-th call reads
  ``outer[start + i*stride : start + i*stride + formal.type.storage_size]`` from a rank-1 ``outer``, and
  ``stride=0`` broadcasts one slice to every call. The verifier refuses a window that reads past its
  outer when the function holding the node is built. Formals and outputs may be rank-2; the node
  has shape ``(length * callee.results[output].type.storage_size,)``, with the calls' results concatenated flat.
  Internal compact sparse windows use canonical pattern order; lowering applies the callee leaf's layout.
  """
  callee = as_concrete(callee)
  out_expr = callee.results[output]
  outers = tuple(as_expr(outer) for outer, _, _ in inputs)
  diff = out_expr.type.diff and any(o.type.diff for o in outers)
  return Expr(
    ExprOp.LOOP,
    outers,
    TensorType((length * out_expr.type.storage_size,), out_expr.type.dtype, diff=diff),
    attrs={
      "callee": callee,
      "output": int(output),
      "length": int(length),
      "starts": tuple(int(start) for _, start, _ in inputs),
      "strides": tuple(int(stride) for _, _, stride in inputs),
      "n_carry": 0,
      "cond": None,
      "index": False,
      "reverse": False,
    },
    lowering=common_lowering(*outers) if outers else "auto",
  )


def _stacked(result: Expr, out: Expr, length: int) -> Expr:
  shape = (length, *out.shape)
  return result.reshape(shape) if out.type.pattern is None else pack(result.reshape((length, *out.type.storage_shape)), out.type.pattern, shape=shape)


def _mapped_output(callee: ConcreteFunction, length: int, specs: Any, output: int) -> Expr:
  return _stacked(_mapped_call(callee, length, specs, output), callee.outputs[output], length)


@dataclass(frozen=True)
class _Broadcast:
  value: Any


@dataclass(frozen=True)
class _Window:
  value: Any
  start: int
  stride: int


def broadcast[T](value: T, /) -> T:
  """Mark one tensor argument, or each tensor of a ``NamedTuple``, to be passed whole to every mapped iteration."""
  return cast(T, _map_leaves(value, _Broadcast) if is_named_tuple(value) else _Broadcast(value))


def window[T](value: T, start: int, stride: int, /) -> T:
  """Mark rank-1 windows whose width comes from the callee's declared shape.

  Iteration ``i`` reads at ``start + i * stride``. For a shape hole, use a leading-axis
  view or explicitly instantiate the callee to specify the window width.
  """
  start, stride = int(start), int(stride)
  if start < 0 or stride < 0:
    raise ValueError("window start and stride must be non-negative")
  return cast(T, _map_leaves(value, lambda leaf: _Window(leaf, start, stride)) if is_named_tuple(value) else _Window(value, start, stride))


def _batch_spec(spec: _Spec, length: int) -> _Spec:
  if isinstance(spec, _Variadic):
    return _Variadic(lambda child: _batch_spec(spec._make_part(child), length), spec._prefix, parameter=spec.parameter)
  if isinstance(spec, _Tuple):
    return spec.with_parts(tuple(_batch_spec(part, length) for part in spec.parts))
  decl = spec.decls[0]
  layout = spec._layout_decls[0] if spec.has_holes else spec.layouts[0]
  if isinstance(decl, _Hole) and decl.rank is not None:
    decl = replace(decl, rank=decl.rank + 1)
  return _Leaf(spec.names[0], None if decl is None else replace(decl, shape=(length, *decl.shape)), layout=layout)


def _view_window(value: Expr, length: int, width: int, *, repeated: bool = False) -> tuple[Expr, int, int]:
  base = value
  movements = []
  stopped = False
  while base.op in (ExprOp.SLICE, ExprOp.RESHAPE, ExprOp.TRANSPOSE, ExprOp.STOP_GRADIENT):
    if base.op == ExprOp.STOP_GRADIENT:
      stopped = True
    else:
      movements.append(base)
    base = base.args[0]
  if stopped:
    base = stop_gradient(base)
  if all(node.op == ExprOp.RESHAPE for node in movements):
    return base if len(base.shape) == 1 else base.ravel(), 0, 0 if repeated else width
  count = 1 if repeated else length
  if count == 0 or width == 0:
    return value if len(value.shape) == 1 else value.ravel(), 0, 0 if repeated else width
  coords = list(np.unravel_index(np.arange(count * width), value.shape)) if value.shape else []
  for node in movements:
    src = node.args[0]
    if node.op == ExprOp.SLICE:
      selected = iter(coords)
      coords = [
        np.full(count * width, item if item >= 0 else dim + item, dtype=np.int64)
        if isinstance(item, int)
        else item.indices(dim)[0] + item.indices(dim)[2] * next(selected)
        for dim, item in zip(src.shape, node.attrs["index"], strict=True)
      ]
    elif node.op == ExprOp.RESHAPE:
      flat = np.ravel_multi_index(tuple(coords), node.shape) if node.shape else np.zeros(count * width, dtype=np.int64)
      coords = list(np.unravel_index(flat, src.shape)) if src.shape else []
    else:
      coords = [coords[node.attrs["axes"].index(dim)] for dim in range(len(src.shape))]
  indices = np.ravel_multi_index(tuple(coords), base.shape) if base.shape else np.zeros(count * width, dtype=np.int64)
  rows = indices.reshape(count, width)
  if count > 0 and width > 0:
    start = int(rows[0, 0])
    stride = 0 if repeated or count == 1 else int(rows[1, 0] - start)
    expected = start + np.arange(count)[:, None] * stride + np.arange(width)
    if stride >= 0 and np.array_equal(rows, expected):
      return base if len(base.shape) == 1 else base.ravel(), start, stride
  return value if len(value.shape) == 1 else value.ravel(), 0, 0 if repeated else width


def _map_arguments(
  source: Function, length: int, name: str, args: tuple[Any, ...], canonical: bool = False
) -> tuple[ConcreteFunction, list[Any], list[tuple[int, int]], Any]:
  """Bind ``source`` to per-iteration slices of ``args`` and return each slice's flat outer, start and stride.

  ``canonical`` binds a bare ``source`` with its sparse leaves in canonical order, as a loop body.
  """
  actuals = []
  layouts = []
  canonical_inputs: dict[int, np.ndarray] = {}

  def resolve(spec: _Spec | None, value: Any) -> Any:
    if isinstance(spec, _Tuple):
      return record(spec.cls, (resolve(part, item) for part, item in zip(spec.parts, spec.unpack(value, name), strict=True)))
    if spec is None and isinstance(value, tuple):
      return like(value, (resolve(None, item) for item in tuple.__iter__(value)))
    decl = None if spec is None else spec.decls[0]
    marker = value if isinstance(value, (_Broadcast, _Window)) else None
    value = marker.value if marker is not None else value
    if spec is None:
      _check_bare_leaf(value, name)
    is_expr = isinstance(value, Expr)
    actual: Any = value if is_expr or sparse.issparse(value) else np.asarray(value)
    if spec is None and (sparse.issparse(actual) or is_expr and actual.type.pattern is not None):
      decl = _Hole(shape_hole=True, pattern_hole=True)
    infer_dtype = spec is None or _dtype_hole(decl)
    dtype = _bound_dtype(actual) if infer_dtype else TensorType(()).dtype if decl is None else decl.dtype
    repeated = isinstance(marker, _Broadcast)
    canonical = None
    if isinstance(decl, _Hole) and not decl.pattern_hole:
      decl = None if decl.shape_hole else TensorType(decl.shape, dtype, decl.diff, decl.pattern)
    if _pattern_hole(decl):
      assert isinstance(decl, _Hole)
      if isinstance(marker, _Window):
        raise TypeError("window cannot bind a pattern hole; instantiate the callee first")
      pattern, canonical = bind_sparse(actual, dtype.numpy()) if sparse.issparse(actual) else (actual.type.pattern if is_expr else None, None)
      if decl.shape_hole and pattern is None:
        decl = None
      else:
        shape = (
          actual.shape[1:]
          if decl.shape_hole and not repeated and len(actual.shape) > 2 and actual.shape[0] == length
          else actual.shape
          if decl.shape_hole
          else decl.shape
        )
        decl = TensorType(shape, dtype, decl.diff, pattern)
      if canonical is not None:
        canonical_inputs[len(actuals)] = canonical
        actual = cast(Any, canonical)
    pattern = None if decl is None else decl.pattern
    if isinstance(marker, _Window):
      if decl is None:
        raise TypeError("window needs a declared slice shape; instantiate the callee or use a leading-axis view")
      if len(actual.shape) != 1:
        raise ValueError("window needs a rank-1 outer tensor")
      shape, start, stride = decl.shape, marker.start, marker.stride
    else:
      actual_size = actual.type.storage_size if is_expr else actual.size
      if repeated:
        shape = decl.shape if decl is not None and pattern is not None and actual.shape == decl.storage_shape else actual.shape
      elif actual.shape and actual.shape[0] == length and (decl is None or actual.shape[1:] == decl.shape):
        shape = actual.shape[1:]
      elif decl is not None and pattern is not None and actual.shape == (length, *decl.storage_shape):
        shape = decl.shape
      elif decl is not None and len(actual.shape) == 1 and actual_size == length * decl.storage_size:
        shape = decl.shape
      elif decl is not None and (actual.shape == decl.shape or actual.shape == decl.storage_shape):
        shape, repeated = decl.shape, True
      elif decl is not None and actual_size == decl.storage_size:
        shape, repeated = decl.shape, True
      else:
        raise ValueError(f"{name}: cannot map shape {actual.shape}; use leading axis {length}, broadcast, or window")
      width = decl.storage_size if decl is not None else int(np.prod(shape, dtype=int))
      if is_expr:
        if actual.type.pattern is not pattern:
          raise ValueError(f"{name}: different stored pattern")
        outer = values(actual) if pattern is not None else actual.reshape(shape if repeated else (length, *shape))
        actual, start, stride = _view_window(outer, length, width, repeated=repeated)
      else:
        if pattern is not None and canonical is None:
          layout = cast(_Leaf, spec).layouts[0]
          assert layout is not None and decl is not None
          actual = layout.numerical_values(actual, shape if repeated else (length, *shape), decl.dtype.numpy())
        actual = actual.reshape(-1)
        start, stride = 0, 0 if repeated else width
    if decl is not None and shape != decl.shape:
      raise ValueError(f"{name}: expected slice shape {decl.shape}, got {shape}")
    width = decl.storage_size if decl is not None else int(np.prod(shape, dtype=int))
    if length > 0 and start + (length - 1) * stride + width > actual.size:
      raise ValueError("vmap window reads past outer tensor")
    if isinstance(actual, Expr) and actual.type.dtype != dtype:
      raise ValueError(f"{name}: expected dtype {dtype}, got {actual.type.dtype}")
    if isinstance(marker, _Window) and isinstance(actual, Expr) and pattern is not None:
      layout = cast(_Leaf, spec).layouts[0]
      assert layout is not None and decl is not None
      if not np.array_equal(layout.permutation, np.arange(pattern.nnz)):
        slots = np.arange(width).reshape(decl.storage_shape)[..., layout.inverse_permutation].reshape(-1)
        actual = actual.gather(start + np.arange(length)[:, None] * stride + slots).ravel()
        start, stride = 0, width
    actuals.append(actual)
    layouts.append((start, stride))
    return TensorType(shape, dtype, True if decl is None else decl.diff, pattern)

  spec_root = source.inputs.materialize(args, name) if source.inputs is not None and source.inputs.is_variadic else source.inputs
  skeleton = resolve(spec_root, args)
  concrete = source._bind(skeleton, name, canonical=canonical or source.symbolic_only)
  for index, stored in canonical_inputs.items():
    layout = concrete.input_spec.layouts[index]
    assert layout is not None
    actuals[index] = stored[..., layout.permutation].reshape(-1)
  return concrete, actuals, layouts, skeleton


@dataclass(frozen=True, eq=False, repr=False)
class _Mapped(_Derived):
  _length: int = field(kw_only=True)

  def _arguments(self, args: tuple[Any, ...]) -> tuple[ConcreteFunction, list[Any], list[tuple[int, int]], Any]:
    return _map_arguments(self._source, self._length, self.name, args)

  def _mapped_instance(self, skeleton: Any) -> ConcreteFunction:
    return self._bind(_map_leaves(skeleton, lambda t: replace(t, shape=(self._length, *t.shape))), self.name)

  if not TYPE_CHECKING:

    def __call__(self, *args: Any) -> Any:
      if self.symbolic_only:
        return self.symbolic_call(*args)
      leaves = [leaf.value if isinstance(leaf, (_Broadcast, _Window)) else leaf for leaf in _leaves(args)]
      if leaves and all(isinstance(leaf, Expr) for leaf in leaves):
        return self.symbolic_call(*args)
      if any(isinstance(leaf, Expr) for leaf in leaves):
        raise TypeError(f"{self.name}: cannot mix symbolic and numerical leaves")
      return self.numerical_call(*args)

    def sparsity(self, *args: Any, of: str | None = None) -> CanonicalPattern | None:
      """Return the callee's per-iteration pattern for each leading output slice.

      Arguments use the same leading-axis, broadcast and window rules as a mapped call.
      Nested maps keep the underlying matrix pattern, applied independently at each iteration.
      """
      if not args and self.inputs is not None:
        return self._source.sparsity(of=of)
      concrete, _, _, _ = self._arguments(args)
      return self._source.sparsity(*concrete.input_spec.symbols(), of=of)

    def symbolic_call(self, *args: Any) -> Any:
      if self.symbolic_only and any(not isinstance(leaf.value if isinstance(leaf, (_Broadcast, _Window)) else leaf, Expr) for leaf in _leaves(args)):
        raise TypeError(f"{self.name}: symbolic-only function requires Expr inputs; wrap numerical constants in scaly.const")
      concrete, actuals, layouts, skeleton = self._arguments(args)
      if not all(isinstance(actual, Expr) for actual in actuals):
        raise ValueError(f"{self.name}: symbolic_call needs Expr leaves")
      self._mapped_instance(skeleton)
      specs = [(actual, *layout) for actual, layout in zip(actuals, layouts, strict=True)]
      outputs = tuple(_mapped_output(concrete, self._length, specs, i) for i in range(len(concrete.outputs)))
      return concrete.output_spec.unflatten(outputs)

    def numerical_call(self, *args: Any) -> Any:
      if self.symbolic_only:
        raise TypeError(f"{self.name}: symbolic-only function cannot be called numerically; call it inside a @sc.function")
      concrete, actuals, layouts, skeleton = self._arguments(args)

      if any(isinstance(actual, Expr) for actual in actuals):
        raise ValueError(f"{self.name}: numerical_call needs numerical leaves")
      mapped = self._mapped_instance(skeleton)
      arrays = []
      for actual, (start, stride), formal in zip(actuals, layouts, concrete.inputs, strict=True):
        slices = [actual[start + i * stride : start + i * stride + formal.type.storage_size] for i in range(self._length)]
        arrays.append(np.asarray(slices, dtype=actual.dtype).reshape((self._length, *formal.type.storage_shape)))

      return mapped.numerical_call(*mapped.input_spec.unflatten(tuple(arrays)))


@overload
def vmap[P, R](callee: Function[P, R], length: int, /) -> Function[P, R]: ...
@overload
def vmap[SI, NI, SO, NO](callee: ConcreteFunction[SI, NI, SO, NO], length: int, /) -> Function[Dual[SI, NI], Dual[SO, NO]]: ...
def vmap(callee: Function[Any, Any] | ConcreteFunction[Any, Any, Any, Any], length: int, /) -> Function[Any, Any]:
  """Map independent calls over a leading axis, preserving the signature.

  Each output leaf has shape ``(length, *callee_shape)``. Use ``broadcast`` for a whole
  shared tensor and ``window`` for rank-1 overlapping slices of a declared width.
  For a bare ``@sc.function(bare=True)`` callee, the mapped arguments supply the input dtypes.
  Affine views are read from their base in place. Other views preserve their element order.
  """
  if not isinstance(callee, Function | ConcreteFunction):
    raise TypeError("vmap callee must be an scaly Function")
  length = int(length)
  if length < 0:
    raise ValueError("vmap length must be non-negative")
  source = Function._from_instance(callee) if isinstance(callee, ConcreteFunction) else callee

  def strip_axis(t: TensorType) -> TensorType:
    if not t.shape or t.shape[0] != length:
      raise ValueError(f"vmap needs leading axis {length}, got {t.shape}")
    return replace(t, shape=t.shape[1:])

  def transform(concrete: ConcreteFunction) -> ConcreteFunction:
    if length in concrete._memo.maps:
      return concrete._memo.maps[length]
    inputs = _batch_spec(concrete.input_spec, length)
    outputs = _batch_spec(concrete.output_spec, length)

    def body(*args):
      actuals = inputs.flatten_symbolic(args, "vmap inputs")
      specs = [
        (
          values(actual).ravel() if actual.type.pattern is not None else actual if len(actual.shape) == 1 else actual.ravel(),
          0,
          formal.type.storage_size,
        )
        for actual, formal in zip(actuals, concrete.inputs, strict=True)
      ]
      results = tuple(_mapped_output(concrete, length, specs, i) for i in range(len(concrete.outputs)))
      return outputs.unflatten(results)

    concrete._memo.maps[length] = ConcreteFunction._trace(
      f"{concrete.name}_vmap{length}", body, inputs, outputs, symbolic_only=concrete.symbolic_only
    )
    return concrete._memo.maps[length]

  mapped = _Mapped(
    f"{source.name}_vmap{length}",
    source._fn,
    None if source.inputs is None else _batch_spec(source.inputs, length),
    None if source.outputs is None else _batch_spec(source.outputs, length),
    symbolic_only=source.symbolic_only,
    _source=source,
    _transform=transform,
    _source_skeleton=lambda skeleton: _map_leaves(skeleton, strip_axis),
    _length=length,
  )
  return _traced(mapped)


def _cond_node(branches: tuple[ConcreteFunction, ...], args: tuple[Expr, ...], output: int) -> Expr:
  type_ = branches[0].outputs[output].type
  diff = type_.dtype.is_floating and any(branch.outputs[output].type.diff for branch in branches) and any(arg.type.diff for arg in args[1:])
  return Expr(ExprOp.COND, args, replace(type_, diff=diff), attrs={"branches": branches, "output": output}, lowering=common_lowering(*args))


# fmt: off
@overload
def cond[SO: _SymTree](selector: ExprLike, branches: tuple[Function[Symbolic[()], SO], ...]) -> SO: ...
@overload
def cond[A, SO: _SymTree](selector: ExprLike, branches: tuple[Function[Symbolic[A], SO], ...], a: A, /) -> SO: ...
@overload
def cond[A, B, SO: _SymTree](selector: ExprLike, branches: tuple[Function[Symbolic[A, B], SO], ...], a: A, b: B, /) -> SO: ...
@overload
def cond[A, B, C, SO: _SymTree](selector: ExprLike, branches: tuple[Function[Symbolic[A, B, C], SO], ...], a: A, b: B, c: C, /) -> SO: ...
@overload
def cond[A, B, C, D, SO: _SymTree](selector: ExprLike, branches: tuple[Function[Symbolic[A, B, C, D], SO], ...], a: A, b: B, c: C, d: D, /) -> SO: ...
@overload
def cond[A, B, C, D, E, SO: _SymTree](selector: ExprLike, branches: tuple[Function[Symbolic[A, B, C, D, E], SO], ...], a: A, b: B, c: C, d: D, e: E, /) -> SO: ...
@overload
def cond[A, B, C, D, E, F, SO: _SymTree](selector: ExprLike, branches: tuple[Function[Symbolic[A, B, C, D, E, F], SO], ...], a: A, b: B, c: C, d: D, e: E, f: F, /) -> SO: ...
@overload
def cond[A, B, C, D, E, F, G, SO: _SymTree](selector: ExprLike, branches: tuple[Function[Symbolic[A, B, C, D, E, F, G], SO], ...], a: A, b: B, c: C, d: D, e: E, f: F, g: G, /) -> SO: ...
@overload
def cond[A, B, C, D, E, F, G, H, SO: _SymTree](selector: ExprLike, branches: tuple[Function[Symbolic[A, B, C, D, E, F, G, H], SO], ...], a: A, b: B, c: C, d: D, e: E, f: F, g: G, h: H, /) -> SO: ...
@overload
def cond[SO](selector: ExprLike, branches: tuple[_DualCalleeOf[SO], ...], *operands: Any) -> SO: ...
# fmt: on
def cond(selector: ExprLike, branches: tuple[Any, ...], *operands: Any) -> Any:
  """Call the branch selected by a scalar boolean or integer, with ``operands`` as its inputs.

  False selects branch zero and True selects branch one. A boolean requires exactly two
  branches. Integer selectors clamp to ``[0, len(branches) - 1]``. Only the selected branch
  runs, including its prints. Branches must have matching input and output structures,
  shapes, dtypes and stored patterns. Results follow the first branch's result structure.
  Branches written with ``@sc.function(bare=True)`` take their input dtypes from ``operands``.
  Python scalar operands bind the dtype that ``np.asarray`` gives them.
  The selector has no derivative. Derivatives follow the selected branch. Structural
  sparsity is the union of the branches.
  """
  if not isinstance(branches, tuple) or not branches or not all(isinstance(fn, Function | ConcreteFunction) for fn in branches):
    raise TypeError("cond branches must be a nonempty tuple of scaly Functions")
  selector = selector if isinstance(selector, Expr) else Expr.const(np.asarray(selector))
  if selector.shape or not (selector.type.dtype.is_bool or selector.type.dtype.is_integer):
    raise TypeError("cond selector must be a boolean or integer scalar")
  if selector.type.dtype.is_bool and len(branches) != 2:
    raise ValueError("a boolean cond selector requires two branches")
  concrete = []
  actuals = None
  for fn in branches:
    source = Function._from_instance(fn) if isinstance(fn, ConcreteFunction) else fn
    branch, prepared = source._prepare_arguments(_symbolic(_hole_constants(operands, _dtype_holes(source))), "cond")
    leaves = branch.input_spec.flatten_symbolic(prepared, "cond")
    if actuals is None:
      actuals = tuple(leaves)
    elif tuple(leaves) != actuals:
      raise ValueError("cond branches must have matching input structures")
    if concrete and branch.output_spec.unflatten(tuple(range(len(branch.outputs)))) != concrete[0].output_spec.unflatten(
      tuple(range(len(concrete[0].outputs)))
    ):
      raise ValueError("cond branches must have matching output structures")
    if concrete and (found := clash(branch.output_spec.unflatten(branch.outputs), concrete[0].output_spec.unflatten(concrete[0].outputs))):
      raise ValueError(f"cond branches must return one named tuple class, got {found}")
    if concrete and any(
      (out.shape, out.type.dtype, out.type.pattern) != (ref.shape, ref.type.dtype, ref.type.pattern)
      for out, ref in zip(branch.outputs, concrete[0].outputs, strict=True)
    ):
      raise ValueError("cond branches must have matching output shapes, dtypes and stored patterns")
    concrete.append(branch)
  assert actuals is not None
  functions = tuple(concrete)
  results = tuple(_cond_node(functions, (selector, *actuals), i) for i in range(len(functions[0].outputs)))
  return functions[0].output_spec.unflatten(results)


def _loop_node(callee: ConcreteFunction, cond: ConcreteFunction | None, args: tuple[Expr, ...], attrs: dict[str, Any], output: int) -> Expr:
  """Create result ``output`` of an ``ExprOp.LOOP`` node; ``attrs`` holds every attribute but the functions and ``output``."""
  attrs = {**attrs, "callee": callee, "cond": cond, "output": output}
  type_ = loop_result_type(attrs, output)
  assert type_ is not None
  diff = type_.dtype.is_floating and any(arg.type.diff for arg in args)
  return Expr(ExprOp.LOOP, args, replace(type_, diff=diff), attrs=attrs, lowering=common_lowering(*args) if args else "auto")


def _map_leaves(item: Any, fn: Callable[[Any], Any]) -> Any:
  if isinstance(item, tuple):
    return like(item, (_map_leaves(part, fn) for part in tuple.__iter__(item)))
  return fn(item)


def _dtype_holes(source: Function) -> Iterator[DType | None]:
  """The declared dtype of each flat input leaf of ``source``, or ``None`` where the call supplies it."""
  if source.inputs is None or source.inputs.is_variadic:
    return repeat(None)
  return (None if _dtype_hole(decl) else TensorType(()).dtype if decl is None else decl.dtype for decl in source.inputs.decls)


def _hole_constants(item: Any, holes: Iterator[DType | None]) -> Any:
  """Make each leaf with an open dtype a constant of the dtype ``np.asarray`` gives it.

  A Python ``bool`` at a declared leaf becomes a constant of the declared dtype, as a direct call
  converts it, rather than a ``bool`` constant.
  """
  if isinstance(item, tuple):
    return _map_leaves(item, lambda part: _hole_constants(part, holes))
  if isinstance(item, _Broadcast):
    return _Broadcast(_hole_constants(item.value, holes))
  if isinstance(item, _Window):
    return _Window(_hole_constants(item.value, holes), item.start, item.stride)
  dtype = next(holes, False)
  if isinstance(item, Expr) or sparse.issparse(item):
    return item
  if dtype is None:
    return Expr.const(np.asarray(item))
  return Expr.const(item, dtype=dtype) if isinstance(item, bool) and isinstance(dtype, DType) else item


def _symbolic(item: Any) -> Any:
  """Convert loop slices to expressions and preserve their markers."""
  if isinstance(item, tuple):
    return _map_leaves(item, _symbolic)
  if isinstance(item, _Broadcast):
    return _Broadcast(_symbolic(item.value))
  if isinstance(item, _Window):
    return _Window(_symbolic(item.value), item.start, item.stride)
  return item if isinstance(item, Expr) else Expr.const(item)


def _loop(
  body: _Callee[Any],
  cond: _Callee[Any] | None,
  init: Any,
  xs: tuple[Any, ...],
  length: int,
  trip: Expr | int | None,
  index: bool,
  reverse: bool,
  what: str,
  max_trajectory: int | None = None,
) -> tuple[Any, tuple[Any, ...], Expr]:
  if not isinstance(body, Function | ConcreteFunction) or cond is not None and not isinstance(cond, Function | ConcreteFunction):
    raise TypeError(f"{what} body and condition must be scaly Functions")
  length = int(length)
  if length < 0:
    raise ValueError(f"{what}: {'max_iter' if cond is not None else 'length'} must be non-negative")
  if max_trajectory is not None and max_trajectory < 0:
    raise ValueError(f"{what}: max_trajectory must be non-negative")
  source = Function._from_instance(body) if isinstance(body, ConcreteFunction) else body
  holes = _dtype_holes(source)
  several = isinstance(init, tuple) and not is_named_tuple(init)  # a named tuple is one carry
  inits = _hole_constants(init if several else (init,), holes)
  leaves = [as_expr(leaf) for leaf in _leaves(inits)]
  step = (broadcast(Expr.const(np.int64(0))),) if index else ()
  if index:
    next(holes, None)
  callee, actuals, layouts, _ = _map_arguments(
    source, length, what, (*_map_leaves(inits, broadcast), *step, *_symbolic(_hole_constants(xs, holes))), canonical=True
  )
  n_carry, skip = len(leaves), len(leaves) + int(index)
  outers = tuple(actuals[skip:])
  trips = () if trip is None else (trip if isinstance(trip, Expr) else Expr.const(np.int64(trip)),)
  if cond is not None:
    cond = Function._from_instance(cond) if isinstance(cond, ConcreteFunction) else cond
    cond = cond._bind(callee.input_spec.unflatten(callee.input_spec.types), what, canonical=True)
  attrs = {
    "n_carry": n_carry,
    "length": length,
    "starts": tuple(start for start, _ in layouts[skip:]),
    "strides": tuple(stride for _, stride in layouts[skip:]),
    "index": bool(index),
    "reverse": bool(reverse),
  }
  if max_trajectory is not None:
    attrs["max_trajectory"] = int(max_trajectory)
  args = (*leaves, *outers, *trips)
  parts = callee.output_spec.parts if isinstance(callee.output_spec, _Tuple) and callee.output_spec.cls is None else (callee.output_spec,)
  if sum(part.size for part in parts[: len(inits)]) != n_carry:
    parts = (callee.output_spec,)
  if sum(part.size for part in parts[: len(inits)]) != n_carry:
    raise ValueError(f"{what}: the body must return its {n_carry} carry leaves first")
  carried = _Tuple(cast(_Tuple, callee.input_spec).parts[: len(inits)])
  returned = _Tuple(tuple(parts[: len(inits)])).unflatten(tuple(range(n_carry)))
  if returned != carried.unflatten(tuple(range(n_carry))) and (classes(returned), classes(carried.unflatten(tuple(range(n_carry))))) != (None, None):
    raise ValueError(f"{what}: the body must return its carries in the structure it takes them")
  if found := clash(carried.unflatten(tuple(range(n_carry))), returned):
    raise ValueError(f"{what}: the body must return the named tuple class it carries, got {found}")
  n_ys = len(callee.outputs) - n_carry
  finals = tuple(_loop_node(callee, cond, args, attrs, i) for i in range(n_carry))
  ys = tuple(_stacked(_loop_node(callee, cond, args, attrs, n_carry + i), callee.outputs[n_carry + i], length) for i in range(n_ys))
  carry = carried.unflatten(finals)
  stacked = _Tuple(tuple(parts[len(inits) :])).unflatten(ys)
  return carry if several else carry[0], stacked, _loop_node(callee, cond, args, attrs, len(callee.results))


@overload
def scan[S: _SymTree, Y1: _SymTree, *Ys](
  body: Function[Symbolic[S], tuple[S, Y1, *Ys]],
  init: S,
  xs: tuple[()] = (),
  *,
  length: int,
  trip: Expr | int | None = None,
  index: Literal[False] = False,
  reverse: bool = False,
  max_trajectory: int | None = None,
) -> tuple[S, tuple[Y1, *Ys]]: ...


@overload
def scan[S: _SymTree, Y1: _SymTree, *Ys, *Xs](
  body: Function[Symbolic[S, *Xs], tuple[S, Y1, *Ys]],
  init: S,
  xs: tuple[*Xs],
  *,
  length: int,
  trip: Expr | int | None = None,
  index: Literal[False] = False,
  reverse: bool = False,
  max_trajectory: int | None = None,
) -> tuple[S, tuple[Y1, *Ys]]: ...


@overload
def scan[S: _SymTree, Y1: _SymTree, *Ys](
  body: Function[Symbolic[S, Expr[Any]], tuple[S, Y1, *Ys]],
  init: S,
  xs: tuple[()] = (),
  *,
  length: int,
  trip: Expr | int | None = None,
  index: Literal[True],
  reverse: bool = False,
  max_trajectory: int | None = None,
) -> tuple[S, tuple[Y1, *Ys]]: ...


@overload
def scan[S: _SymTree, Y1: _SymTree, *Ys, *Xs](
  body: Function[Symbolic[S, Expr[Any], *Xs], tuple[S, Y1, *Ys]],
  init: S,
  xs: tuple[*Xs],
  *,
  length: int,
  trip: Expr | int | None = None,
  index: Literal[True],
  reverse: bool = False,
  max_trajectory: int | None = None,
) -> tuple[S, tuple[Y1, *Ys]]: ...


@overload
def scan[S: _SymTree](
  body: Function[Symbolic[S], S],
  init: S,
  xs: tuple[()] = (),
  *,
  length: int,
  trip: Expr | int | None = None,
  index: Literal[False] = False,
  reverse: bool = False,
  max_trajectory: int | None = None,
) -> tuple[S, tuple[()]]: ...


@overload
def scan[S: _SymTree, *Xs](
  body: Function[Symbolic[S, *Xs], S],
  init: S,
  xs: tuple[*Xs],
  *,
  length: int,
  trip: Expr | int | None = None,
  index: Literal[False] = False,
  reverse: bool = False,
  max_trajectory: int | None = None,
) -> tuple[S, tuple[()]]: ...


@overload
def scan[S: _SymTree](
  body: Function[Symbolic[S, Expr[Any]], S],
  init: S,
  xs: tuple[()] = (),
  *,
  length: int,
  trip: Expr | int | None = None,
  index: Literal[True],
  reverse: bool = False,
  max_trajectory: int | None = None,
) -> tuple[S, tuple[()]]: ...


@overload
def scan[S: _SymTree, *Xs](
  body: Function[Symbolic[S, Expr[Any], *Xs], S],
  init: S,
  xs: tuple[*Xs],
  *,
  length: int,
  trip: Expr | int | None = None,
  index: Literal[True],
  reverse: bool = False,
  max_trajectory: int | None = None,
) -> tuple[S, tuple[()]]: ...


@overload
def scan[C1: _SymTree, C2: _SymTree, Y1: _SymTree, *Ys](
  body: Function[Symbolic[C1, C2], tuple[C1, C2, Y1, *Ys]],
  init: tuple[C1, C2],
  xs: tuple[()] = (),
  *,
  length: int,
  trip: Expr | int | None = None,
  index: Literal[False] = False,
  reverse: bool = False,
  max_trajectory: int | None = None,
) -> tuple[tuple[C1, C2], tuple[Y1, *Ys]]: ...


@overload
def scan[C1: _SymTree, C2: _SymTree, Y1: _SymTree, *Ys, *Xs](
  body: Function[Symbolic[C1, C2, *Xs], tuple[C1, C2, Y1, *Ys]],
  init: tuple[C1, C2],
  xs: tuple[*Xs],
  *,
  length: int,
  trip: Expr | int | None = None,
  index: Literal[False] = False,
  reverse: bool = False,
  max_trajectory: int | None = None,
) -> tuple[tuple[C1, C2], tuple[Y1, *Ys]]: ...


@overload
def scan[C1: _SymTree, C2: _SymTree, Y1: _SymTree, *Ys](
  body: Function[Symbolic[C1, C2, Expr[Any]], tuple[C1, C2, Y1, *Ys]],
  init: tuple[C1, C2],
  xs: tuple[()] = (),
  *,
  length: int,
  trip: Expr | int | None = None,
  index: Literal[True],
  reverse: bool = False,
  max_trajectory: int | None = None,
) -> tuple[tuple[C1, C2], tuple[Y1, *Ys]]: ...


@overload
def scan[C1: _SymTree, C2: _SymTree, Y1: _SymTree, *Ys, *Xs](
  body: Function[Symbolic[C1, C2, Expr[Any], *Xs], tuple[C1, C2, Y1, *Ys]],
  init: tuple[C1, C2],
  xs: tuple[*Xs],
  *,
  length: int,
  trip: Expr | int | None = None,
  index: Literal[True],
  reverse: bool = False,
  max_trajectory: int | None = None,
) -> tuple[tuple[C1, C2], tuple[Y1, *Ys]]: ...


@overload
def scan[C1: _SymTree, C2: _SymTree](
  body: Function[Symbolic[C1, C2], tuple[C1, C2]],
  init: tuple[C1, C2],
  xs: tuple[()] = (),
  *,
  length: int,
  trip: Expr | int | None = None,
  index: Literal[False] = False,
  reverse: bool = False,
  max_trajectory: int | None = None,
) -> tuple[tuple[C1, C2], tuple[()]]: ...


@overload
def scan[C1: _SymTree, C2: _SymTree, *Xs](
  body: Function[Symbolic[C1, C2, *Xs], tuple[C1, C2]],
  init: tuple[C1, C2],
  xs: tuple[*Xs],
  *,
  length: int,
  trip: Expr | int | None = None,
  index: Literal[False] = False,
  reverse: bool = False,
  max_trajectory: int | None = None,
) -> tuple[tuple[C1, C2], tuple[()]]: ...


@overload
def scan[C1: _SymTree, C2: _SymTree](
  body: Function[Symbolic[C1, C2, Expr[Any]], tuple[C1, C2]],
  init: tuple[C1, C2],
  xs: tuple[()] = (),
  *,
  length: int,
  trip: Expr | int | None = None,
  index: Literal[True],
  reverse: bool = False,
  max_trajectory: int | None = None,
) -> tuple[tuple[C1, C2], tuple[()]]: ...


@overload
def scan[C1: _SymTree, C2: _SymTree, *Xs](
  body: Function[Symbolic[C1, C2, Expr[Any], *Xs], tuple[C1, C2]],
  init: tuple[C1, C2],
  xs: tuple[*Xs],
  *,
  length: int,
  trip: Expr | int | None = None,
  index: Literal[True],
  reverse: bool = False,
  max_trajectory: int | None = None,
) -> tuple[tuple[C1, C2], tuple[()]]: ...


@overload
def scan(
  body: _DualCalleeOf[Expr],
  init: Expr,
  xs: tuple[Any, ...] = (),
  *,
  length: int,
  trip: Expr | int | None = None,
  index: bool = False,
  reverse: bool = False,
  max_trajectory: int | None = None,
) -> tuple[Expr, tuple[()]]: ...


@overload
def scan[Y](
  body: _DualCalleeOf[tuple[Expr, Y]],
  init: Expr,
  xs: tuple[Any, ...] = (),
  *,
  length: int,
  trip: Expr | int | None = None,
  index: bool = False,
  reverse: bool = False,
  max_trajectory: int | None = None,
) -> tuple[Expr, tuple[Y]]: ...


@overload
def scan(
  body: _DualCallee,
  init: Any,
  xs: tuple[Any, ...] = (),
  *,
  length: int,
  trip: Expr | int | None = None,
  index: bool = False,
  reverse: bool = False,
  max_trajectory: int | None = None,
) -> tuple[Any, tuple[Any, ...]]: ...


def scan(
  body: Any,
  init: Any,
  xs: tuple[Any, ...] = (),
  *,
  length: int,
  trip: Expr | int | None = None,
  index: bool = False,
  reverse: bool = False,
  max_trajectory: int | None = None,
) -> tuple[Any, tuple[Any, ...]]:
  """Run ``body`` for ``length`` steps, threading a carry and stacking per-step outputs.

  ``body`` takes one parameter per entry of ``init`` (one carry when ``init`` is not a plain
  tuple, including a ``NamedTuple``), then the step number as an int64 scalar when ``index`` is
  true, then one parameter per entry of ``xs``. It returns the new carries first, each with its
  input's shape and dtype, followed by any per-step outputs. Each entry of ``xs`` is sliced per
  step as ``vmap`` slices its arguments: a leading axis of ``length``, ``broadcast`` for a value
  shared by every step, or ``window``.
  For a body written with ``@sc.function(symbolic_only=True)`` or ``@sc.function(bare=True)``,
  carries and slices supply open input shapes, dtypes and sparse patterns.

  Returns ``(carry, ys)``: the final carry, shaped like ``init``, and a tuple of the per-step
  outputs, each with a leading axis of ``length``. ``trip``, an int64 scalar, runs only the first
  ``max(0, min(trip, length))`` steps. The unused entries of the stacked outputs are zero. With ``reverse``
  the steps run from the last to the first, and step ``k`` still reads slice ``k`` and writes
  output ``k``. Forward derivatives follow the same steps as the primal loop. Reverse derivatives
  store the entering carries and traverse the steps backwards. ``max_trajectory`` limits the number
  of stored carry elements using the static length even when ``trip`` is smaller. ``None`` leaves it unlimited.
  Exceeding the limit raises ``ValueError`` and suggests ``sc.custom_derivative``.
  Derivative loops do not inherit the limit.
  """
  carry, ys, _ = _loop(body, None, init, tuple(xs), length, trip, index, reverse, "scan", max_trajectory=max_trajectory)
  return carry, ys


@overload
def while_loop[S: _SymTree](
  cond: Function[Symbolic[S], Expr[Any]],
  body: Function[Symbolic[S], S],
  init: S,
  *,
  max_iter: int,
  params: tuple[()] = (),
  index: Literal[False] = False,
  max_trajectory: int | None = None,
) -> tuple[S, Expr]: ...


@overload
def while_loop[S: _SymTree, *Ps](
  cond: Function[Symbolic[S, *Ps], Expr[Any]],
  body: Function[Symbolic[S, *Ps], S],
  init: S,
  *,
  max_iter: int,
  params: tuple[*Ps],
  index: Literal[False] = False,
  max_trajectory: int | None = None,
) -> tuple[S, Expr]: ...


@overload
def while_loop[S: _SymTree](
  cond: Function[Symbolic[S, Expr[Any]], Expr[Any]],
  body: Function[Symbolic[S, Expr[Any]], S],
  init: S,
  *,
  max_iter: int,
  params: tuple[()] = (),
  index: Literal[True],
  max_trajectory: int | None = None,
) -> tuple[S, Expr]: ...


@overload
def while_loop[S: _SymTree, *Ps](
  cond: Function[Symbolic[S, Expr[Any], *Ps], Expr[Any]],
  body: Function[Symbolic[S, Expr[Any], *Ps], S],
  init: S,
  *,
  max_iter: int,
  params: tuple[*Ps],
  index: Literal[True],
  max_trajectory: int | None = None,
) -> tuple[S, Expr]: ...


@overload
def while_loop[C1: _SymTree, C2: _SymTree](
  cond: Function[Symbolic[C1, C2], Expr[Any]],
  body: Function[Symbolic[C1, C2], tuple[C1, C2]],
  init: tuple[C1, C2],
  *,
  max_iter: int,
  params: tuple[()] = (),
  index: Literal[False] = False,
  max_trajectory: int | None = None,
) -> tuple[tuple[C1, C2], Expr]: ...


@overload
def while_loop[C1: _SymTree, C2: _SymTree, *Ps](
  cond: Function[Symbolic[C1, C2, *Ps], Expr[Any]],
  body: Function[Symbolic[C1, C2, *Ps], tuple[C1, C2]],
  init: tuple[C1, C2],
  *,
  max_iter: int,
  params: tuple[*Ps],
  index: Literal[False] = False,
  max_trajectory: int | None = None,
) -> tuple[tuple[C1, C2], Expr]: ...


@overload
def while_loop[C1: _SymTree, C2: _SymTree](
  cond: Function[Symbolic[C1, C2, Expr[Any]], Expr[Any]],
  body: Function[Symbolic[C1, C2, Expr[Any]], tuple[C1, C2]],
  init: tuple[C1, C2],
  *,
  max_iter: int,
  params: tuple[()] = (),
  index: Literal[True],
  max_trajectory: int | None = None,
) -> tuple[tuple[C1, C2], Expr]: ...


@overload
def while_loop[C1: _SymTree, C2: _SymTree, *Ps](
  cond: Function[Symbolic[C1, C2, Expr[Any], *Ps], Expr[Any]],
  body: Function[Symbolic[C1, C2, Expr[Any], *Ps], tuple[C1, C2]],
  init: tuple[C1, C2],
  *,
  max_iter: int,
  params: tuple[*Ps],
  index: Literal[True],
  max_trajectory: int | None = None,
) -> tuple[tuple[C1, C2], Expr]: ...


@overload
def while_loop(
  cond: _DualCalleeOf[Expr],
  body: _DualCalleeOf[Expr],
  init: Expr,
  *,
  max_iter: int,
  params: tuple[Any, ...] = (),
  index: bool = False,
  max_trajectory: int | None = None,
) -> tuple[Expr, Expr]: ...


@overload
def while_loop(
  cond: _DualCallee,
  body: _DualCallee,
  init: Any,
  *,
  max_iter: int,
  params: tuple[Any, ...] = (),
  index: bool = False,
  max_trajectory: int | None = None,
) -> tuple[Any, Expr]: ...


def while_loop(
  cond: Any,
  body: Any,
  init: Any,
  *,
  max_iter: int,
  params: tuple[Any, ...] = (),
  index: bool = False,
  max_trajectory: int | None = None,
) -> tuple[Any, Expr]:
  """Apply ``body`` to a carry while ``cond`` holds, at most ``max_iter`` times.

  ``body`` and ``cond`` take the same parameters: one per entry of ``init`` (one carry when
  ``init`` is not a tuple), then the step number as an int64 scalar when ``index`` is true, then
  one per entry of ``params``, which every step reads whole. ``cond`` returns a bool scalar and is
  evaluated before each step. ``body`` returns the new carries, each with its input's shape and
  dtype. Returns ``(carry, count)``: the final carry, shaped like ``init``, and the number of
  steps taken as an int64 scalar. Forward derivatives take the same steps, with the condition
  evaluated on primal carries. Reverse derivatives traverse exactly the steps taken backwards.

  A condition or body written with ``@sc.function(bare=True)`` takes its input dtypes and sparse patterns
  from the values passed to the loop.

  ``max_trajectory`` limits stored carry elements using ``max_iter`` times the stored carry
  size, even when the loop exits early. Each nested loop has its own limit. ``None`` leaves
  storage unlimited. Exceeding the limit raises ``ValueError`` and suggests ``sc.custom_derivative``.
  Derivative loops do not inherit the limit.
  """
  carry, ys, count = _loop(
    body, cond, init, _map_leaves(tuple(params), broadcast), max_iter, None, index, False, "while_loop", max_trajectory=max_trajectory
  )
  if ys:
    raise ValueError("while_loop: the body must return only its carries")
  return carry, count
