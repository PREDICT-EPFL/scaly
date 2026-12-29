"""Typed mapped callables, carried loops, conditional calls, argument markers and affine views."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from collections.abc import Callable, Iterable, Iterator, Sequence
from itertools import repeat
from typing import TYPE_CHECKING, Any, Literal, cast, overload

import numpy as np

from ..ir.expr import (
  Expr,
  ExprLike,
  ExprOp,
  as_expr,
  check_prints_reach,
  common_lowering,
  pack,
  pause_tracking_created,
  recording_prints,
  stop_gradient,
  substitute_many,
  topo,
  trace_scope,
  tracking_created,
  values,
)
from ..ir.expr_spec import loop_result_type
from ..ir.layout import _is_scipy_sparse, bind_sparse
from ..ir.types import CanonicalPattern, DType, TensorType
from .model import Function, _Derived, _bound_dtype, _check_bare_leaf, _traced, _validate_skeleton, as_concrete
from .spec import (
  clash,
  classes,
  inferred_input_spec,
  inferred_outputs,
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
  from .annotated import Dual, HasNum, HasSym, Symbolic, _BareParams, _SymTree


type _Callee[SO] = Function[object, HasSym[SO]] | ConcreteFunction[object, HasSym[SO]]
type _DualCalleeOf[SO] = Function[HasNum[Any], HasSym[SO]] | ConcreteFunction[HasNum[Any], HasSym[SO]]
type _DualCallee = Function[HasNum[Any], Any] | ConcreteFunction[HasNum[Any], Any]
type _BareCondCallee[SO] = Function[_BareParams[Any], HasSym[SO]] | ConcreteFunction[_BareParams[Any], HasSym[SO]]
type _CondCallee[SI, SO] = Function[Dual[SI, Any], HasSym[SO]] | ConcreteFunction[Dual[SI, Any], HasSym[SO]] | _BareCondCallee[SO]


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


def _resolve_mapped_args(
  spec_root: _Spec | None, length: int, name: str, args: tuple[Any, ...]
) -> tuple[Any, list[Any], list[tuple[int, int]], dict[int, np.ndarray]]:
  """Resolve per-iteration slice types, flat outers and ``(start, stride)`` windows for ``args``."""
  actuals: list[Any] = []
  layouts: list[tuple[int, int]] = []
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
    actual: Any = value if is_expr or _is_scipy_sparse(value) else np.asarray(value)
    if spec is None and (_is_scipy_sparse(actual) or is_expr and actual.type.pattern is not None):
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
      pattern, canonical = bind_sparse(actual, dtype.numpy()) if _is_scipy_sparse(actual) else (actual.type.pattern if is_expr else None, None)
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

  skeleton = resolve(spec_root, args)
  return skeleton, actuals, layouts, canonical_inputs


def _map_arguments(source: Function, length: int, name: str, args: tuple[Any, ...]) -> tuple[ConcreteFunction, list[Any], list[tuple[int, int]], Any]:
  """Bind ``source`` to per-iteration slices of ``args`` and return each slice's flat outer, start and stride."""
  spec_root = source.inputs.materialize(args, name) if source.inputs is not None and source.inputs.is_variadic else source.inputs
  skeleton, actuals, layouts, canonical_inputs = _resolve_mapped_args(spec_root, length, name, args)
  concrete = source._bind(skeleton, name, canonical=source.symbolic_only)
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


def vmap[P, R](callee: Function[P, R] | ConcreteFunction[P, R], length: int, /) -> Function[P, R]:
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


def _is_closure(fn: Any) -> bool:
  return callable(fn) and not isinstance(fn, Function | ConcreteFunction)


def _closure_name(fn: Callable[..., Any], fallback: str) -> str:
  raw = getattr(fn, "__name__", "")
  return raw if raw and raw != "<lambda>" else fallback


@dataclass(frozen=True, slots=True)
class _TracedClosure:
  name: str
  base_spec: _Tuple
  input_exprs: tuple[Expr, ...]
  output_spec: _Spec
  output_exprs: tuple[Expr, ...]
  captures: tuple[Expr, ...]


def _capture_leaves(base_names: tuple[str, ...], captures: Sequence[Expr]) -> tuple[_Leaf, ...]:
  used = set(base_names)
  leaves: list[_Leaf] = []
  for i, cap in enumerate(captures):
    base = cap.name if cap.name and cap.name.isidentifier() and cap.name not in used else f"cap{i}"
    cname = base
    suffix = 0
    while cname in used:
      cname = f"cap{i}_{suffix}"
      suffix += 1
    used.add(cname)
    leaves.append(_Leaf(cname, cap.type, layout="csr" if cap.type.pattern is not None else None))
  return tuple(leaves)


def _trace_capturing(fn: Callable[..., Any], base_spec: _Tuple, name: str) -> _TracedClosure:
  """Trace an inline Python callable in its own ``tracking_created`` scope and collect outer captures."""
  with tracking_created() as created, trace_scope(isolate_top_level=True) as trace_tag:
    symbolic_inputs = base_spec.symbols(trace=trace_tag)
    input_exprs = base_spec.flatten_symbolic(symbolic_inputs, f"{name} inputs")
    with recording_prints() as prints:
      symbolic_outputs = fn(*cast(tuple[Any, ...], symbolic_inputs))
  output_spec = inferred_outputs(symbolic_outputs, name, sparse_layout="csr")
  try:
    output_exprs = output_spec.flatten_symbolic(symbolic_outputs, f"{name} outputs")
  except ValueError as exc:
    raise TypeError(str(exc)) from exc
  check_prints_reach(prints, output_exprs, f"function {name!r}")
  declared = {e.id for e in input_exprs}
  has_local: dict[int, bool] = {}
  for node in topo(output_exprs):
    if node.op == ExprOp.INPUT:
      has_local[node.id] = node.id in declared
    elif node.op == ExprOp.CONST:
      has_local[node.id] = False
    else:
      has_local[node.id] = any(has_local[a.id] for a in node.args)

  captures: list[Expr] = []
  seen: set[int] = set()
  stack = list(reversed(output_exprs))
  while stack:
    node = stack.pop()
    if node.id in seen or node.op == ExprOp.CONST or node.id in declared:
      continue
    seen.add(node.id)
    if node.id not in created and not has_local[node.id]:
      captures.append(node)
      continue
    stack.extend(reversed(node.args))
  return _TracedClosure(name, base_spec, input_exprs, output_spec, output_exprs, tuple(captures))


def _finalize_captured(traced: _TracedClosure, all_captures: Sequence[Expr]) -> ConcreteFunction[Any, Any]:
  with pause_tracking_created():
    cap_leaves = _capture_leaves(traced.base_spec.names, all_captures)
    full_spec = _Tuple((*traced.base_spec.parts, *cap_leaves)) if cap_leaves else traced.base_spec
    canonical_all = full_spec.flatten_symbolic(full_spec.symbols(), f"{traced.name} inputs")
    cap_by_id = {cap.id: sym for cap, sym in zip(all_captures, canonical_all[len(traced.input_exprs) :], strict=True)}
    replacements = {
      **dict(zip(traced.input_exprs, canonical_all[: len(traced.input_exprs)], strict=True)),
      **{cap: cap_by_id[cap.id] for cap in traced.captures},
    }
    rewritten = substitute_many(traced.output_exprs, replacements)
    output_types = traced.output_spec.resolved(tuple(expr.type for expr in rewritten))
    return ConcreteFunction.build(traced.name, full_spec, canonical_all, traced.output_spec.with_types(output_types), rewritten)


def _pad_concrete_with_captures(callee: ConcreteFunction[Any, Any], all_captures: Sequence[Expr]) -> ConcreteFunction[Any, Any]:
  """Append ignored capture parameters to an already-traced ``ConcreteFunction`` so it matches a sibling closure."""
  if not all_captures:
    return callee
  with pause_tracking_created():
    base_spec = cast(_Tuple, callee.input_spec)
    cap_leaves = _capture_leaves(base_spec.names, all_captures)
    full_spec = _Tuple((*base_spec.parts, *cap_leaves))
    canonical_all = full_spec.flatten_symbolic(full_spec.symbols(), f"{callee.name} inputs")
    outputs = callee._call(canonical_all[: len(callee.inputs)])[: len(callee.outputs)]
    return ConcreteFunction.build(f"{callee.name}_cap", full_spec, canonical_all, callee.output_spec, outputs)


def _unique_captures(groups: Iterable[Sequence[Expr]]) -> list[Expr]:
  seen: set[int] = set()
  out: list[Expr] = []
  for group in groups:
    for expr in group:
      if expr.id not in seen:
        seen.add(expr.id)
        out.append(expr)
  return out


def _closure_expr_key(fn: Callable[..., Any]) -> tuple[Any, ...] | None:
  """Cache key of outer ``Expr`` ids held in ``fn``'s closure, or ``None`` if a mutable cell could change."""
  closure = getattr(fn, "__closure__", None)
  if not closure:
    return ()
  key: list[Any] = []

  def walk(val: Any) -> bool:
    if isinstance(val, Expr):
      key.append(val.id)
      return True
    if isinstance(val, tuple):
      return all(walk(item) for item in tuple.__iter__(val))
    if isinstance(val, (int, float, bool, str, bytes, type(None), np.ndarray, np.generic, type, Function, ConcreteFunction)):
      return True
    if callable(val) and not isinstance(val, _Outlined):
      return True
    return False

  for cell in closure:
    try:
      val = cell.cell_contents
    except ValueError:
      return None
    if not walk(val):
      return None
  return tuple(key)


class _Outlined:
  """Symbolic-only callable that outlines its body into one shared ``ConcreteFunction`` and captures outer ``Expr``s."""

  def __init__(
    self,
    fn: Callable[..., Any],
    name: str,
    inputs: _Spec | None = None,
    outputs: _Spec | None = None,
  ) -> None:
    self._fn = fn
    self.name = name
    self.inputs = inputs
    self.outputs = outputs
    self._call_cache: dict[Any, tuple[ConcreteFunction[Any, Any], tuple[Expr, ...]]] = {}
    self._graph_cache: dict[Any, ConcreteFunction[Any, Any]] = {}
    self._bound_cache: dict[int, _Outlined] = {}

  def __get__(self, instance: Any, owner: Any = None) -> Any:
    if instance is None:
      return self
    bound = self._bound_cache.get(id(instance))
    if bound is None:
      bound = _Outlined(cast(Any, self._fn).__get__(instance, owner), self.name, self.inputs, self.outputs)
      self._bound_cache[id(instance)] = bound
    return bound

  def __call__(self, *args: Any) -> Any:
    actuals = _leaves(args)
    if any(not isinstance(leaf, Expr) for leaf in actuals):
      raise TypeError(f"{self.name}: outlined function requires Expr inputs; wrap numerical constants in scaly.const")
    skeleton = cast(tuple[Any, ...], _map_leaves(args, lambda leaf: leaf.type))
    cls_tree = classes(skeleton)
    closure_key = _closure_expr_key(self._fn)
    cache_key = (skeleton, cls_tree, closure_key) if closure_key is not None else None
    if cache_key is not None and cache_key in self._call_cache:
      concrete, captures = self._call_cache[cache_key]
    else:
      if self.inputs is not None:
        spec = self.inputs.materialize(args, self.name) if self.inputs.is_variadic else self.inputs
        types = _validate_skeleton(spec, skeleton, self.name)
        base_spec = cast(_Tuple, spec.with_types(types))
      else:
        base_spec = inferred_input_spec(skeleton, self._fn, layout="csr", use_param_names=True)
      traced = _trace_capturing(self._fn, base_spec, self.name)
      if self.outputs is not None:
        out_skeleton = _map_leaves(traced.output_spec.unflatten(traced.output_exprs), lambda leaf: leaf.type)
        out_spec = self.outputs.materialize(out_skeleton, self.name) if self.outputs.is_variadic else self.outputs
        _validate_skeleton(out_spec, out_skeleton, self.name)
      captures = traced.captures
      candidate = _finalize_captured(traced, captures)
      graph_key = (
        candidate.input_spec.types,
        candidate.output_spec.types,
        candidate.outputs,
        classes(candidate.output_spec.unflatten(candidate.outputs)),
      )
      concrete = self._graph_cache.setdefault(graph_key, candidate)
      if cache_key is not None:
        self._call_cache[cache_key] = (concrete, captures)
    results = concrete._call((*actuals, *captures))[: len(concrete.outputs)]
    return concrete.output_spec.unflatten(results)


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
# The fixed tuple widths check arity, while operands may mix symbolic leaves and numerical constants.
@overload
def cond[SO](selector: ExprLike, branches: tuple[_CondCallee[tuple[()], SO], ...]) -> SO: ...
@overload
def cond[SO](selector: ExprLike, branches: tuple[_CondCallee[tuple[Any], SO], ...], a: Any, /) -> SO: ...
@overload
def cond[SO](selector: ExprLike, branches: tuple[_CondCallee[tuple[Any, Any], SO], ...], a: Any, b: Any, /) -> SO: ...
@overload
def cond[SO](selector: ExprLike, branches: tuple[_CondCallee[tuple[Any, Any, Any], SO], ...], a: Any, b: Any, c: Any, /) -> SO: ...
@overload
def cond[SO](selector: ExprLike, branches: tuple[_CondCallee[tuple[Any, Any, Any, Any], SO], ...], a: Any, b: Any, c: Any, d: Any, /) -> SO: ...
@overload
def cond[SO](selector: ExprLike, branches: tuple[_CondCallee[tuple[Any, Any, Any, Any, Any], SO], ...], a: Any, b: Any, c: Any, d: Any, e: Any, /) -> SO: ...
@overload
def cond[SO](selector: ExprLike, branches: tuple[_CondCallee[tuple[Any, Any, Any, Any, Any, Any], SO], ...], a: Any, b: Any, c: Any, d: Any, e: Any, f: Any, /) -> SO: ...
@overload
def cond[SO](selector: ExprLike, branches: tuple[_CondCallee[tuple[Any, Any, Any, Any, Any, Any, Any], SO], ...], a: Any, b: Any, c: Any, d: Any, e: Any, f: Any, g: Any, /) -> SO: ...
@overload
def cond[SO](selector: ExprLike, branches: tuple[_CondCallee[tuple[Any, Any, Any, Any, Any, Any, Any, Any], SO], ...], a: Any, b: Any, c: Any, d: Any, e: Any, f: Any, g: Any, h: Any, /) -> SO: ...
@overload
def cond[SO, *Rest](selector: ExprLike, branches: tuple[_CondCallee[tuple[Any, Any, Any, Any, Any, Any, Any, Any, Any, *Rest], SO], ...], a: Any, b: Any, c: Any, d: Any, e: Any, f: Any, g: Any, h: Any, i: Any, /, *rest: *Rest) -> SO: ...
@overload
def cond[SO](selector: ExprLike, branches: tuple[_BareCondCallee[SO], ...], *operands: Any) -> SO: ...
@overload
def cond[SO: _SymTree](selector: ExprLike, branches: tuple[Callable[[], SO], ...]) -> SO: ...
@overload
def cond[A: _SymTree, SO: _SymTree](selector: ExprLike, branches: tuple[Callable[[A], SO], ...], a: A, /) -> SO: ...
@overload
def cond[A: _SymTree, B: _SymTree, SO: _SymTree](selector: ExprLike, branches: tuple[Callable[[A, B], SO], ...], a: A, b: B, /) -> SO: ...
@overload
def cond[A: _SymTree, B: _SymTree, C: _SymTree, SO: _SymTree](selector: ExprLike, branches: tuple[Callable[[A, B, C], SO], ...], a: A, b: B, c: C, /) -> SO: ...
@overload
def cond[A: _SymTree, B: _SymTree, C: _SymTree, D: _SymTree, SO: _SymTree](selector: ExprLike, branches: tuple[Callable[[A, B, C, D], SO], ...], a: A, b: B, c: C, d: D, /) -> SO: ...
@overload
def cond[A: _SymTree, B: _SymTree, C: _SymTree, D: _SymTree, E: _SymTree, SO: _SymTree](selector: ExprLike, branches: tuple[Callable[[A, B, C, D, E], SO], ...], a: A, b: B, c: C, d: D, e: E, /) -> SO: ...
@overload
def cond[A: _SymTree, B: _SymTree, C: _SymTree, D: _SymTree, E: _SymTree, F: _SymTree, SO: _SymTree](selector: ExprLike, branches: tuple[Callable[[A, B, C, D, E, F], SO], ...], a: A, b: B, c: C, d: D, e: E, f: F, /) -> SO: ...
@overload
def cond[A: _SymTree, B: _SymTree, C: _SymTree, D: _SymTree, E: _SymTree, F: _SymTree, G: _SymTree, SO: _SymTree](selector: ExprLike, branches: tuple[Callable[[A, B, C, D, E, F, G], SO], ...], a: A, b: B, c: C, d: D, e: E, f: F, g: G, /) -> SO: ...
@overload
def cond[A: _SymTree, B: _SymTree, C: _SymTree, D: _SymTree, E: _SymTree, F: _SymTree, G: _SymTree, H: _SymTree, SO: _SymTree](selector: ExprLike, branches: tuple[Callable[[A, B, C, D, E, F, G, H], SO], ...], a: A, b: B, c: C, d: D, e: E, f: F, g: G, h: H, /) -> SO: ...
# fmt: on
def cond(selector: ExprLike, branches: tuple[Any, ...], *operands: Any) -> Any:
  """Call the branch selected by a scalar boolean or integer, with ``operands`` as its inputs.

  False selects branch zero and True selects branch one. A boolean requires exactly two
  branches. Integer selectors clamp to ``[0, len(branches) - 1]``. Only the selected branch
  runs, including its prints. Branches must have matching input and output structures,
  shapes, dtypes and stored patterns. Results follow the first branch's result structure.
  Branches may be Scaly Functions or inline Python callables. Inline callables capture
  pre-existing outer expressions they read, while branch-local expressions stay inside the
  branch.
  Branches written with ``@sc.function(bare=True)`` take their input dtypes from ``operands``.
  Python scalar operands bind the dtype that ``np.asarray`` gives them.
  The selector has no derivative. Derivatives follow the selected branch. Structural
  sparsity is the union of the branches.
  """
  if not isinstance(branches, tuple) or not branches or not all(isinstance(fn, Function | ConcreteFunction) or callable(fn) for fn in branches):
    raise TypeError("cond branches must be a nonempty tuple of scaly Functions or callables")
  selector = selector if isinstance(selector, Expr) else Expr.const(np.asarray(selector))
  if selector.shape or not (selector.type.dtype.is_bool or selector.type.dtype.is_integer):
    raise TypeError("cond selector must be a boolean or integer scalar")
  if selector.type.dtype.is_bool and len(branches) != 2:
    raise ValueError("a boolean cond selector requires two branches")
  first_decorated = next((Function._from_instance(fn) if isinstance(fn, ConcreteFunction) else fn for fn in branches if not _is_closure(fn)), None)
  closure_operands = cast(
    tuple[Any, ...], _symbolic(_hole_constants(operands, repeat(None) if first_decorated is None else _dtype_holes(first_decorated)))
  )
  operand_skeleton = cast(tuple[Any, ...], _map_leaves(closure_operands, lambda leaf: leaf.type))
  actuals: tuple[Expr, ...] | None = None
  traced: list[_TracedClosure | ConcreteFunction[Any, Any]] = []
  for i, fn in enumerate(branches):
    if _is_closure(fn):
      leaves = tuple(_leaves(closure_operands))
      if actuals is None:
        actuals = leaves
      elif leaves != actuals:
        raise ValueError("cond branches must have matching input structures")
      bname = _closure_name(fn, f"cond_branch{i}")
      base_spec = inferred_input_spec(operand_skeleton, fn, layout="csr", use_param_names=True)
      traced.append(_trace_capturing(fn, base_spec, bname))
    else:
      source = Function._from_instance(fn) if isinstance(fn, ConcreteFunction) else fn
      branch, prepared = source._prepare_arguments(_symbolic(_hole_constants(operands, _dtype_holes(source))), "cond")
      leaves = tuple(branch.input_spec.flatten_symbolic(prepared, "cond"))
      if actuals is None:
        actuals = leaves
      elif leaves != actuals:
        raise ValueError("cond branches must have matching input structures")
      traced.append(branch)
  assert actuals is not None
  all_captures = _unique_captures(entry.captures for entry in traced if isinstance(entry, _TracedClosure))
  concrete = [
    _finalize_captured(entry, all_captures) if isinstance(entry, _TracedClosure) else _pad_concrete_with_captures(entry, all_captures)
    for entry in traced
  ]
  all_actuals = (*actuals, *all_captures)

  for branch in concrete[1:]:
    if branch.output_spec.unflatten(tuple(range(len(branch.outputs)))) != concrete[0].output_spec.unflatten(tuple(range(len(concrete[0].outputs)))):
      raise ValueError("cond branches must have matching output structures")
    if found := clash(branch.output_spec.unflatten(branch.outputs), concrete[0].output_spec.unflatten(concrete[0].outputs)):
      raise ValueError(f"cond branches must return one named tuple class, got {found}")
    if any(
      (out.shape, out.type.dtype, out.type.pattern) != (ref.shape, ref.type.dtype, ref.type.pattern)
      for out, ref in zip(branch.outputs, concrete[0].outputs, strict=True)
    ):
      raise ValueError("cond branches must have matching output shapes, dtypes and stored patterns")
  functions = tuple(concrete)
  results = tuple(_cond_node(functions, (selector, *all_actuals), i) for i in range(len(functions[0].outputs)))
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
  if isinstance(item, Expr) or _is_scipy_sparse(item):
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
  body: Any,
  cond: Any | None,
  init: Any,
  xs: tuple[Any, ...],
  length: int,
  trip: Expr | int | None,
  index: bool,
  reverse: bool,
  what: str,
  max_trajectory: int | None = None,
) -> tuple[Any, tuple[Any, ...], Expr]:
  body_closure = _is_closure(body)
  cond_closure = cond is not None and _is_closure(cond)
  if not (isinstance(body, Function | ConcreteFunction) or body_closure) or (
    cond is not None and not (isinstance(cond, Function | ConcreteFunction) or cond_closure)
  ):
    raise TypeError(f"{what} body and condition must be scaly Functions or callables")
  length = int(length)
  if length < 0:
    raise ValueError(f"{what}: {'max_iter' if cond is not None else 'length'} must be non-negative")
  if max_trajectory is not None and max_trajectory < 0:
    raise ValueError(f"{what}: max_trajectory must be non-negative")
  several = isinstance(init, tuple) and not is_named_tuple(init)  # a named tuple is one carry
  source = None if body_closure else (Function._from_instance(body) if isinstance(body, ConcreteFunction) else body)
  holes = repeat(None) if source is None else _dtype_holes(source)
  inits = _hole_constants(init if several else (init,), holes)
  leaves = [as_expr(leaf) for leaf in _leaves(inits)]
  step = (broadcast(Expr.const(np.int64(0))),) if index else ()
  if index:
    next(holes, None)
  mapped_args = (*_map_leaves(inits, broadcast), *step, *_symbolic(_hole_constants(xs, holes)))
  spec_root = (
    None
    if source is None
    else (source.inputs.materialize(mapped_args, what) if source.inputs is not None and source.inputs.is_variadic else source.inputs)
  )
  skeleton, actuals, layouts, _ = _resolve_mapped_args(spec_root, length, what, mapped_args)
  n_carry, skip = len(leaves), len(leaves) + int(index)
  body_traced: _TracedClosure | None = None
  body_concrete: ConcreteFunction[Any, Any] | None = None
  if body_closure:
    body_spec = inferred_input_spec(skeleton, body, layout="csr", use_param_names=True)
    body_traced = _trace_capturing(body, body_spec, _closure_name(body, f"{what}_body"))
  else:
    assert source is not None
    body_concrete = source._bind(skeleton, what, canonical=True)
  cond_skeleton = body_concrete.input_spec.unflatten(body_concrete.input_spec.types) if body_concrete is not None else skeleton
  cond_traced: _TracedClosure | None = None
  cond_concrete: ConcreteFunction[Any, Any] | None = None
  if cond is not None:
    if cond_closure:
      cond_spec = inferred_input_spec(cond_skeleton, cond, layout="csr", use_param_names=True)
      cond_traced = _trace_capturing(cond, cond_spec, _closure_name(cond, f"{what}_cond"))
    else:
      cond_source = Function._from_instance(cond) if isinstance(cond, ConcreteFunction) else cond
      cond_concrete = cond_source._bind(cond_skeleton, what, canonical=True)
  all_captures = _unique_captures(entry.captures for entry in (body_traced, cond_traced) if entry is not None)
  if body_traced is not None:
    callee = _finalize_captured(body_traced, all_captures)
  else:
    assert body_concrete is not None
    callee = _pad_concrete_with_captures(body_concrete, all_captures)
  cond_fn: ConcreteFunction[Any, Any] | None = None
  if cond_traced is not None:
    cond_fn = _finalize_captured(cond_traced, all_captures)
  elif cond_concrete is not None:
    cond_fn = _pad_concrete_with_captures(cond_concrete, all_captures)
  cap_windows = [
    _view_window(values(cap) if cap.type.pattern is not None else cap, length, cap.type.storage_size, repeated=True) for cap in all_captures
  ]
  outers = (*actuals[skip:], *(outer for outer, _, _ in cap_windows))
  outer_layouts = [*layouts[skip:], *((start, stride) for _, start, stride in cap_windows)]
  trips = () if trip is None else (trip if isinstance(trip, Expr) else Expr.const(np.int64(trip)),)
  attrs = {
    "n_carry": n_carry,
    "length": length,
    "starts": tuple(start for start, _ in outer_layouts),
    "strides": tuple(stride for _, stride in outer_layouts),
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
  for i, initial in enumerate(leaves):
    enters_sparse = initial.type.pattern is not None
    leaves_sparse = callee.outputs[i].type.pattern is not None
    if enters_sparse != leaves_sparse:
      name = callee.name if source is None else source.name
      if enters_sparse:
        change, fix = "sparse and leaves dense", "Use sc.sparsify() and keep the original stored pattern."
      else:
        change, fix = "dense and leaves sparse", "Use .to_dense() on the returned carry."
      raise TypeError(f"{what}: body {name!r} carry {i} ({callee.input_names[i]!r}) enters {change}. {fix}")
  n_ys = len(callee.outputs) - n_carry
  finals = tuple(_loop_node(callee, cond_fn, args, attrs, i) for i in range(n_carry))
  ys = tuple(_stacked(_loop_node(callee, cond_fn, args, attrs, n_carry + i), callee.outputs[n_carry + i], length) for i in range(n_ys))
  carry = carried.unflatten(finals)
  stacked = _Tuple(tuple(parts[len(inits) :])).unflatten(ys)
  return carry if several else carry[0], stacked, _loop_node(callee, cond_fn, args, attrs, len(callee.results))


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


@overload
def scan[S: _SymTree, Y1: _SymTree, *Ys](
  body: Callable[[S], tuple[S, Y1, *Ys]],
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
  body: Callable[[S, *Xs], tuple[S, Y1, *Ys]],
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
  body: Callable[[S, Expr[Any]], tuple[S, Y1, *Ys]],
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
  body: Callable[[S, Expr[Any], *Xs], tuple[S, Y1, *Ys]],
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
  body: Callable[[S], S],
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
  body: Callable[[S, *Xs], S],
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
  body: Callable[[S, Expr[Any]], S],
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
  body: Callable[[S, Expr[Any], *Xs], S],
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
  body: Callable[[C1, C2], tuple[C1, C2, Y1, *Ys]],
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
  body: Callable[[C1, C2, *Xs], tuple[C1, C2, Y1, *Ys]],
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
  body: Callable[[C1, C2, Expr[Any]], tuple[C1, C2, Y1, *Ys]],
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
  body: Callable[[C1, C2, Expr[Any], *Xs], tuple[C1, C2, Y1, *Ys]],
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
  body: Callable[[C1, C2], tuple[C1, C2]],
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
  body: Callable[[C1, C2, *Xs], tuple[C1, C2]],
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
  body: Callable[[C1, C2, Expr[Any]], tuple[C1, C2]],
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
  body: Callable[[C1, C2, Expr[Any], *Xs], tuple[C1, C2]],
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
def scan[Y1: _SymTree, *Ys, *Xs](
  body: Callable[[Expr[Any], *Xs], tuple[Y1, *Ys]],
  init: tuple[()],
  xs: tuple[*Xs],
  *,
  length: int,
  trip: Expr | int | None = None,
  index: Literal[True],
  reverse: bool = False,
  max_trajectory: int | None = None,
) -> tuple[tuple[()], tuple[Y1, *Ys]]: ...


@overload
def scan[Y1: _SymTree, *Ys, *Xs](
  body: Callable[[*Xs], tuple[Y1, *Ys]],
  init: tuple[()],
  xs: tuple[*Xs],
  *,
  length: int,
  trip: Expr | int | None = None,
  index: Literal[False] = False,
  reverse: bool = False,
  max_trajectory: int | None = None,
) -> tuple[tuple[()], tuple[Y1, *Ys]]: ...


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
  carries and slices supply open input shapes, dtypes and sparse patterns. ``body`` may also be an
  inline Python callable, which captures pre-existing outer expressions it reads as extra loop
  inputs.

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


@overload
def while_loop[S: _SymTree](
  cond: Callable[[S], Expr[Any]],
  body: Callable[[S], S],
  init: S,
  *,
  max_iter: int,
  params: tuple[()] = (),
  index: Literal[False] = False,
  max_trajectory: int | None = None,
) -> tuple[S, Expr]: ...


@overload
def while_loop[S: _SymTree, P1: _SymTree](
  cond: Callable[[S, P1], Expr[Any]],
  body: Callable[[S, P1], S],
  init: S,
  *,
  max_iter: int,
  params: tuple[P1],
  index: Literal[False] = False,
  max_trajectory: int | None = None,
) -> tuple[S, Expr]: ...


@overload
def while_loop[S: _SymTree, P1: _SymTree, P2: _SymTree](
  cond: Callable[[S, P1, P2], Expr[Any]],
  body: Callable[[S, P1, P2], S],
  init: S,
  *,
  max_iter: int,
  params: tuple[P1, P2],
  index: Literal[False] = False,
  max_trajectory: int | None = None,
) -> tuple[S, Expr]: ...


@overload
def while_loop[S: _SymTree, P1: _SymTree, P2: _SymTree, P3: _SymTree](
  cond: Callable[[S, P1, P2, P3], Expr[Any]],
  body: Callable[[S, P1, P2, P3], S],
  init: S,
  *,
  max_iter: int,
  params: tuple[P1, P2, P3],
  index: Literal[False] = False,
  max_trajectory: int | None = None,
) -> tuple[S, Expr]: ...


@overload
def while_loop[S: _SymTree, P1: _SymTree, P2: _SymTree, P3: _SymTree, P4: _SymTree](
  cond: Callable[[S, P1, P2, P3, P4], Expr[Any]],
  body: Callable[[S, P1, P2, P3, P4], S],
  init: S,
  *,
  max_iter: int,
  params: tuple[P1, P2, P3, P4],
  index: Literal[False] = False,
  max_trajectory: int | None = None,
) -> tuple[S, Expr]: ...


@overload
def while_loop[S: _SymTree, P1: _SymTree, P2: _SymTree, P3: _SymTree, P4: _SymTree, P5: _SymTree, *Ps](
  cond: Callable[[S, P1, P2, P3, P4, P5, *Ps], Expr[Any]],
  body: Callable[[S, P1, P2, P3, P4, P5, *Ps], S],
  init: S,
  *,
  max_iter: int,
  params: tuple[P1, P2, P3, P4, P5, *Ps],
  index: Literal[False] = False,
  max_trajectory: int | None = None,
) -> tuple[S, Expr]: ...


@overload
def while_loop[S: _SymTree](
  cond: Callable[[S, Expr[Any]], Expr[Any]],
  body: Callable[[S, Expr[Any]], S],
  init: S,
  *,
  max_iter: int,
  params: tuple[()] = (),
  index: Literal[True],
  max_trajectory: int | None = None,
) -> tuple[S, Expr]: ...


@overload
def while_loop[S: _SymTree, *Ps](
  cond: Callable[[S, Expr[Any], *Ps], Expr[Any]],
  body: Callable[[S, Expr[Any], *Ps], S],
  init: S,
  *,
  max_iter: int,
  params: tuple[*Ps],
  index: Literal[True],
  max_trajectory: int | None = None,
) -> tuple[S, Expr]: ...


@overload
def while_loop[C1: _SymTree, C2: _SymTree](
  cond: Callable[[C1, C2], Expr[Any]],
  body: Callable[[C1, C2], tuple[C1, C2]],
  init: tuple[C1, C2],
  *,
  max_iter: int,
  params: tuple[()] = (),
  index: Literal[False] = False,
  max_trajectory: int | None = None,
) -> tuple[tuple[C1, C2], Expr]: ...


@overload
def while_loop[C1: _SymTree, C2: _SymTree, *Ps](
  cond: Callable[[C1, C2, *Ps], Expr[Any]],
  body: Callable[[C1, C2, *Ps], tuple[C1, C2]],
  init: tuple[C1, C2],
  *,
  max_iter: int,
  params: tuple[*Ps],
  index: Literal[False] = False,
  max_trajectory: int | None = None,
) -> tuple[tuple[C1, C2], Expr]: ...


@overload
def while_loop[C1: _SymTree, C2: _SymTree](
  cond: Callable[[C1, C2, Expr[Any]], Expr[Any]],
  body: Callable[[C1, C2, Expr[Any]], tuple[C1, C2]],
  init: tuple[C1, C2],
  *,
  max_iter: int,
  params: tuple[()] = (),
  index: Literal[True],
  max_trajectory: int | None = None,
) -> tuple[tuple[C1, C2], Expr]: ...


@overload
def while_loop[C1: _SymTree, C2: _SymTree, *Ps](
  cond: Callable[[C1, C2, Expr[Any], *Ps], Expr[Any]],
  body: Callable[[C1, C2, Expr[Any], *Ps], tuple[C1, C2]],
  init: tuple[C1, C2],
  *,
  max_iter: int,
  params: tuple[*Ps],
  index: Literal[True],
  max_trajectory: int | None = None,
) -> tuple[tuple[C1, C2], Expr]: ...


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
  ``init`` is not a plain tuple, including a ``NamedTuple``), then the step number as an int64
  scalar when ``index`` is true, then one per entry of ``params``, which every step reads whole.
  ``cond`` returns a bool scalar and is evaluated before each step. ``body`` returns the new
  carries, each with its input's shape and dtype. Returns ``(carry, count)``: the final carry,
  shaped like ``init``, and the number of steps taken as an int64 scalar. Forward derivatives take
  the same steps, with the condition evaluated on primal carries. Reverse derivatives traverse
  exactly the steps taken backwards.

  A condition or body written with ``@sc.function(symbolic_only=True)`` or
  ``@sc.function(bare=True)`` takes its open input shapes, dtypes and sparse patterns from the
  values passed to the loop. Either or both may also be inline Python callables, which capture
  pre-existing outer expressions they read as extra loop inputs.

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
