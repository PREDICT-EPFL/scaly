"""The ergonomic frontend: function construction and named derivative wrappers."""

from __future__ import annotations

import inspect
import sys
from collections.abc import Callable, Mapping
from typing import Any, Literal, Protocol, cast, overload

import numpy as np

from ..ad.derivatives import gradient as _gradient_expr
from ..ad.derivatives import hessian as _hessian_expr
from ..ad.derivatives import jacobian as _jacobian_expr
from ..ad.sparse import Triangle
from ..ad.sparse import sparse_hessian as _expr_sparse_hessian
from ..ad.sparse import sparse_jacobian as _expr_sparse_jacobian
from ..ir.expr import Expr, substitute
from ..ir.types import SparsityPattern
from .annotated import AnyTensor, Bare, BareResult, DenseTensor, DerivativeLayout, Seeded, Symbolic, Tup, annotation_scope, declarations
from .concrete import ConcreteFunction, CustomRules
from .factory import Adj, Fwd, Grad, Hess, Jac, SpHess, SpJac
from .model import Function, _MethodFunction, _traced, derived_name, lift
from .spec import _Spec, _DenseNumerical, _Tuple, _Hole, _Leaf, append_parameter


class _Named(Protocol):
  """An annotated decorator with an explicit function name."""

  def __call__[*Ps, R](self, fn: Callable[[*Ps], R], /) -> Function[Tup[*Ps], R]: ...


class _BareDecorator(Protocol):
  """What ``@function(bare=True)`` returns. A body without parameters counts as fully declared."""

  @overload
  def __call__(self, fn: Callable[[], Expr], /) -> Function[Tup[()], AnyTensor]: ...
  @overload
  def __call__[SO](self, fn: Callable[[], SO], /) -> Function[Tup[()], BareResult[SO]]: ...
  @overload
  def __call__[*Ss, SO](self, fn: Callable[[*Ss], SO], /) -> Function[Bare[*Ss], BareResult[SO]]: ...


class _SymbolicOnly(Protocol):
  """What ``@function(symbolic_only=True)`` returns: symbolic-only functions supporting ``NamedTuple`` and ``sc.Expr``."""

  def __call__[*Ps, R](self, fn: Callable[[*Ps], R], /) -> Function[Symbolic[*Ps], R]: ...


@overload
def function[*Ps, R](fn: Callable[[*Ps], R], /) -> Function[Tup[*Ps], R]: ...
@overload
def function(label: str, /, *, outline: bool = False) -> _Named: ...
@overload
def function(*, outline: Literal[True]) -> _Named: ...
@overload
def function(*, bare: Literal[True], outline: bool = False) -> _BareDecorator: ...
@overload
def function(*, symbolic_only: Literal[True], outline: bool = False) -> _SymbolicOnly: ...
@overload
def function(label: str, /, *, symbolic_only: Literal[True], outline: bool = False) -> _SymbolicOnly: ...
def function(
  body: Callable[..., Any] | str | None = None,
  /,
  *,
  bare: bool = False,
  symbolic_only: bool = False,
  outline: bool = False,
) -> Any:
  """Trace a body once for each combination of input shapes, dtypes and sparsity patterns.

  Use ``@function`` or ``@function("name")`` to read the signature. Omit the return
  annotation to infer outputs during tracing. With no annotations, the first call
  determines the input structure too. Use ``@function(bare=True)`` to ignore annotations,
  or ``@function(symbolic_only=True)`` (optionally with a name) for graph-internal functions
  that accept ``sc.Expr``, plain tuples and ``NamedTuple`` records and are called symbolically only.

  Pass ``outline=True`` to keep the function as its own C procedure at every call site:
  ``scalarize`` will not expand calls to it into callers, and C codegen marks it ``noinline``.
  This is orthogonal to ``.scalar()`` / ``.block()``, which govern the function's own body.
  """
  if bare and symbolic_only:
    raise TypeError("choose bare=True or symbolic_only=True, not both")
  frame = sys._getframe(1)
  in_class = "__qualname__" in frame.f_locals
  if body is None:
    if bare:
      return lambda fn: _bare(fn, None, outline=outline)
    if symbolic_only:
      scope = annotation_scope(frame)
      return lambda fn: _symbolic_only(fn, None, scope(fn), in_class=in_class, outline=outline)
    if outline:
      scope = annotation_scope(frame)
      return lambda fn: _annotated(fn, None, scope(fn), in_class=in_class, outline=True)
    raise TypeError(
      "use @sc.function to read annotations, @sc.function(symbolic_only=True) for symbolic-only functions, or @sc.function(bare=True) to ignore them"
    )
  if bare:
    raise TypeError("use @sc.function(bare=True) without a body or name")
  scope = annotation_scope(frame)
  if isinstance(body, str):
    if symbolic_only:
      return lambda fn: _symbolic_only(fn, body, scope(fn), in_class=in_class, outline=outline)
    return lambda fn: _annotated(fn, body, scope(fn), in_class=in_class, outline=outline)
  if symbolic_only:
    raise TypeError("use @sc.function(symbolic_only=True) or @sc.function('name', symbolic_only=True)")
  if outline:
    raise TypeError("use @sc.function(outline=True) or @sc.function('name', outline=True)")
  return _annotated(body, None, scope(body), in_class=in_class, outline=False)


def _is_method_receiver(fn: Callable[..., Any]) -> bool:
  params = tuple(inspect.signature(fn).parameters.values())
  if not params or params[0].kind not in (params[0].POSITIONAL_ONLY, params[0].POSITIONAL_OR_KEYWORD):
    return False
  return params[0].name not in getattr(fn, "__annotations__", {})


def _bare(fn: Callable[..., Any], name: str | None = None, *, outline: bool = False) -> Function[Any, Any]:
  inputs = None if inspect.signature(fn).parameters else _Tuple(())
  return _traced(Function(name or getattr(fn, "__name__", "fn"), fn, inputs, None, outline=outline))


def _symbolic_only(
  fn: Callable[..., Any],
  name: str | None,
  localns: Mapping[str, Any],
  *,
  in_class: bool = False,
  outline: bool = False,
) -> Any:
  function_name = name or getattr(fn, "__name__", "fn")
  if in_class and _is_method_receiver(fn):
    declared = declarations(fn, function_name, localns, symbolic_only=True, skip_first=True)
    if declared is not None:
      return _MethodFunction(function_name, fn, *declared, symbolic_only=True, outline=outline)
  else:
    declared = declarations(fn, function_name, localns, symbolic_only=True)
  if declared is None:
    inputs = None if inspect.signature(fn).parameters else _Tuple(())
    return _traced(Function(function_name, fn, inputs, None, symbolic_only=True, outline=outline))
  return _traced(Function(function_name, fn, *declared, symbolic_only=True, outline=outline))


def _annotated(
  fn: Callable[..., Any],
  name: str | None,
  localns: Mapping[str, Any],
  *,
  in_class: bool = False,
  outline: bool = False,
) -> Any:
  function_name = name or getattr(fn, "__name__", "fn")
  if in_class and _is_method_receiver(fn):
    declared = declarations(fn, function_name, localns, skip_first=True)
    if declared is not None:
      return _MethodFunction(function_name, fn, *declared, outline=outline)
  else:
    declared = declarations(fn, function_name, localns)
  if declared is None:
    return _bare(fn, function_name, outline=outline)
  return _traced(Function(function_name, fn, *declared, outline=outline))


def _expr_wrt(
  operation: str,
  args: tuple[Expr | str, ...],
  wrt: Expr | str | None,
  of: str | None,
  name: str | None,
) -> Expr:
  if name is not None:
    raise TypeError(f"{operation} Expr form does not accept name")
  if of is not None or len(args) > 1 or (args and wrt is not None):
    raise TypeError(f"the Expr form is {operation}(expr, wrt)")
  candidate = wrt if wrt is not None else (args[0] if args else None)
  if not isinstance(candidate, Expr):
    raise TypeError(f"the Expr form is {operation}(expr, wrt)")
  return candidate


def _function_names(operation: str, args: tuple[Expr | str, ...], wrt: Expr | str | None, of: str | None) -> tuple[str | None, str | None]:
  if len(args) == 2 and wrt is None and of is None:
    function_of, function_wrt = args
  elif len(args) == 1 and wrt is not None and of is None:
    function_of, function_wrt = args[0], wrt
  elif not args:
    function_of, function_wrt = of, wrt
  else:
    raise TypeError(f"the Function form is {operation}(fn, of, wrt)")
  if (function_of is not None and not isinstance(function_of, str)) or (function_wrt is not None and not isinstance(function_wrt, str)):
    raise TypeError(f"the Function form is {operation}(fn, of, wrt)")
  return function_of, function_wrt


def _typed_result(result: ConcreteFunction[Any, Any], input_spec: _Spec) -> ConcreteFunction:
  output_spec = _Leaf(result.output_names[0], result.outputs[0].type, layout=result.output_spec.layouts[0])
  return result._replace(input_spec=input_spec, output_spec=output_spec)


def _declared(source: Function[Any, Any], of: str | None, wrt: str | None) -> tuple[_Spec | None, _Spec | None]:
  inputs, outputs = source.inputs, source.outputs
  if inputs is not None and inputs.is_variadic:
    inputs = None
  if outputs is not None and outputs.is_variadic:
    outputs = None
  if inputs is not None and not inputs.has_holes:
    concrete = source.instantiate()
    inputs, outputs = concrete.input_spec, concrete.output_spec
  if inputs is not None and wrt is not None:
    inputs.index(wrt)
  if outputs is not None and of is not None:
    outputs.index(of)
  return inputs, outputs


def _unseeded(
  source: Function[Any, Any] | ConcreteFunction[Any, Any],
  name: str | None,
  of: str | None,
  wrt: str | None,
  kind: type[Jac] | type[Grad] | type[Hess] | type[SpJac] | type[SpHess],
  *,
  triangle: Triangle = "full",
  layout: DerivativeLayout = "csc",
) -> Function[Any, Any]:
  source = Function._from_instance(source) if isinstance(source, ConcreteFunction) else source
  inputs, outputs = _declared(source, of, wrt)
  if inputs is not None:
    wrt = _unique_name(inputs.names, wrt, "wrt")
  if outputs is not None:
    of = _unique_name(outputs.names, of, "of")

  def transform(concrete: ConcreteFunction) -> ConcreteFunction:
    output = _unique_name(concrete.output_names, of, "of")
    variable = _unique_name(concrete.input_names, wrt, "wrt")
    spec = (
      SpHess(output, variable, triangle=triangle, layout=layout)
      if kind is SpHess
      else SpJac(output, variable, layout=layout)
      if kind is SpJac
      else kind(output, variable)
    )
    instance_name = derived_name(source, concrete, name, f"{concrete.name}_{spec.output_name}")
    key = (instance_name, spec)
    if key in concrete._memo.derivatives:
      return concrete._memo.derivatives[key]
    result = concrete.factory(instance_name, list(concrete.input_names), [spec])
    concrete._memo.derivatives[key] = _typed_result(result, concrete.input_spec)
    return concrete._memo.derivatives[key]

  declaration = None if of is None or wrt is None else _Leaf(kind(of, wrt).output_name)
  public_name = name or (f"{source.name}_{kind(of, wrt).output_name}" if of is not None and wrt is not None else f"{source.name}_{kind.kind}")
  return lift(source, inputs, declaration, transform, name=public_name)


def _unique_name(names: tuple[str, ...], requested: str | None, role: str) -> str:
  if requested is not None:
    if requested not in names:
      raise ValueError(f"unknown name {requested!r}; declared {names}")
    return requested
  if len(names) != 1:
    raise ValueError(f"{role} must be specified; declared {names}")
  return names[0]


class _Source[P, R](Protocol):
  def _declarations(self) -> tuple[P, R]: ...


class _DenseValue(Protocol):
  @property
  def value(self) -> _DenseNumerical: ...


class _Dense(Protocol):
  @property
  def __num__(self) -> _DenseValue: ...


@overload
def jacobian(source: Expr, wrt: Expr) -> Expr: ...


@overload
def jacobian[P, R](
  source: _Source[P, R],
  of: str | None = None,
  wrt: str | None = None,
  *,
  name: str | None = None,
) -> Function[P, DenseTensor]: ...


def jacobian(
  source: Expr | Function | ConcreteFunction,
  *args: Expr | str,
  wrt: Expr | str | None = None,
  of: str | None = None,
  name: str | None = None,
) -> Expr | Function:
  """Build a dense Jacobian for an Expr or a named Function output.

  For an expression source, ``wrt`` must be an independent input.
  """
  if isinstance(source, Expr):
    return _jacobian_expr(source, _expr_wrt("jacobian", args, wrt, of, name))
  if not isinstance(source, Function | ConcreteFunction):
    raise TypeError("jacobian source must be an Expr or Function")
  function_of, function_wrt = _function_names("jacobian", args, wrt, of)
  return _unseeded(source, name, function_of, function_wrt, Jac)


@overload
def gradient(source: Expr, wrt: Expr) -> Expr: ...


@overload
def gradient[P: _Dense, R](
  source: _Source[P, R],
  of: str | None = None,
  wrt: str | None = None,
  *,
  name: str | None = None,
) -> Function[P, DenseTensor]: ...


@overload
def gradient[P, R](
  source: _Source[P, R],
  of: str | None = None,
  wrt: str | None = None,
  *,
  name: str | None = None,
) -> Function[P, AnyTensor]: ...


def gradient(
  source: Expr | Function | ConcreteFunction,
  *args: Expr | str,
  wrt: Expr | str | None = None,
  of: str | None = None,
  name: str | None = None,
) -> Expr | Function:
  """Build a gradient for an Expr or a named Function output.

  For an expression source, ``wrt`` must be an independent input.
  """
  if isinstance(source, Expr):
    return _gradient_expr(source, _expr_wrt("gradient", args, wrt, of, name))
  if not isinstance(source, Function | ConcreteFunction):
    raise TypeError("gradient source must be an Expr or Function")
  function_of, function_wrt = _function_names("gradient", args, wrt, of)
  return _unseeded(source, name, function_of, function_wrt, Grad)


@overload
def hessian(source: Expr, wrt: Expr) -> Expr: ...


@overload
def hessian[P, R](
  source: _Source[P, R],
  of: str | None = None,
  wrt: str | None = None,
  *,
  name: str | None = None,
) -> Function[P, DenseTensor]: ...


def hessian(
  source: Expr | Function | ConcreteFunction,
  *args: Expr | str,
  wrt: Expr | str | None = None,
  of: str | None = None,
  name: str | None = None,
) -> Expr | Function:
  """Build a Hessian for an Expr or a named Function output.

  For an expression source, ``wrt`` must be an independent input.
  """
  if isinstance(source, Expr):
    return _hessian_expr(source, _expr_wrt("hessian", args, wrt, of, name))
  if not isinstance(source, Function | ConcreteFunction):
    raise TypeError("hessian source must be an Expr or Function")
  function_of, function_wrt = _function_names("hessian", args, wrt, of)
  return _unseeded(source, name, function_of, function_wrt, Hess)


@overload
def sparse_jacobian(source: Expr, wrt: Expr) -> Expr: ...


@overload
def sparse_jacobian[P, R](
  source: _Source[P, R],
  of: str | None = None,
  wrt: str | None = None,
  *,
  name: str | None = None,
  layout: DerivativeLayout = "csc",
) -> Function[P, AnyTensor]: ...


def sparse_jacobian(
  source: Expr | Function | ConcreteFunction,
  *args: Expr | str,
  wrt: Expr | str | None = None,
  of: str | None = None,
  name: str | None = None,
  layout: DerivativeLayout = "csc",
) -> Expr | Function:
  """Build a sparse Jacobian that stores only its structural nonzeros, for an Expr or a named Function output.

  For an expression source, ``wrt`` must be an independent input, and the result is a sparse
  tensor of shape ``(source.size, wrt.size)``. For a Function, the output is a sparse leaf whose
  values are stored in ``layout``: ``"csc"`` (the default), ``"csr"``, or a ``SparsityPattern``
  listing the same coordinates in the order the caller wants.
  """
  if isinstance(source, Expr):
    if layout != "csc":
      raise TypeError("sparse_jacobian Expr form does not accept layout")
    return _expr_sparse_jacobian(source, _expr_wrt("sparse_jacobian", args, wrt, of, name))
  if not isinstance(source, Function | ConcreteFunction):
    raise TypeError("sparse_jacobian source must be an Expr or Function")
  function_of, function_wrt = _function_names("sparse_jacobian", args, wrt, of)
  return _unseeded(source, name, function_of, function_wrt, SpJac, layout=layout)


@overload
def sparse_hessian(source: Expr, wrt: Expr, *, triangle: Triangle = "full") -> Expr: ...


@overload
def sparse_hessian[P, R](
  source: _Source[P, R],
  of: str | None = None,
  wrt: str | None = None,
  *,
  name: str | None = None,
  triangle: Triangle = "full",
  layout: DerivativeLayout = "csc",
) -> Function[P, AnyTensor]: ...


def sparse_hessian(
  source: Expr | Function | ConcreteFunction,
  *args: Expr | str,
  wrt: Expr | str | None = None,
  of: str | None = None,
  name: str | None = None,
  triangle: Triangle = "full",
  layout: DerivativeLayout = "csc",
) -> Expr | Function:
  """Build a sparse Hessian that stores only its structural nonzeros, for an Expr or a named scalar Function output.

  For an expression source, ``wrt`` must be an independent input, and the result is a sparse
  tensor of shape ``(wrt.size, wrt.size)``. ``triangle`` selects the stored entries: ``"full"``
  keeps the whole symmetric pattern, while ``"lower"`` and ``"upper"`` keep one triangle with the
  diagonal. For a Function, the output is a sparse leaf whose values are stored in ``layout``, as
  for ``sparse_jacobian``.
  """
  if isinstance(source, Expr):
    if layout != "csc":
      raise TypeError("sparse_hessian Expr form does not accept layout")
    return _expr_sparse_hessian(source, _expr_wrt("sparse_hessian", args, wrt, of, name), triangle=triangle)
  if not isinstance(source, Function | ConcreteFunction):
    raise TypeError("sparse_hessian source must be an Expr or Function")
  function_of, function_wrt = _function_names("sparse_hessian", args, wrt, of)
  return _unseeded(source, name, function_of, function_wrt, SpHess, triangle=triangle, layout=layout)


def _seeded(
  source: Function | ConcreteFunction,
  of: str | None,
  wrt: str | None,
  name: str | None,
  kind: str,
  aux_name: str = "gamma",
  triangle: Triangle = "full",
  layout: DerivativeLayout = "csc",
) -> Function:
  source = Function._from_instance(source) if isinstance(source, ConcreteFunction) else source
  inputs, outputs = _declared(source, of, wrt)
  if inputs is not None:
    wrt = _unique_name(inputs.names, wrt, "wrt")
  if kind in ("fwd", "adj") and outputs is not None:
    of = _unique_name(outputs.names, of, "of")

  def multipliers(spec: _Spec) -> _Spec:
    if isinstance(spec, _Tuple):
      return spec.with_parts(tuple(multipliers(part) for part in spec.parts))
    layout = spec._layout_decls[0]
    decl = spec.decls[0] or _Hole(shape_hole=True, dtype_hole=True, pattern_hole=layout in (None, "csc", "csr"))
    return _Leaf("lam:" + spec.names[0], decl, layout=layout)

  if kind == "fwd":
    seed = (
      None if inputs is None or wrt is None else _Leaf(f"fwd:{wrt}", inputs.decls[inputs.index(wrt)], layout=inputs._layout_decls[inputs.index(wrt)])
    )
  elif kind == "adj":
    seed = (
      None
      if outputs is None or of is None
      else multipliers(_Leaf(of, outputs.decls[outputs.index(of)], layout=outputs._layout_decls[outputs.index(of)]))
    )
  else:
    seed = None if outputs is None else multipliers(outputs)
  seeded = None if inputs is None or seed is None else append_parameter(inputs, seed)

  def transform(concrete: ConcreteFunction) -> ConcreteFunction:
    variable = _unique_name(concrete.input_names, wrt, "wrt")
    if kind in ("fwd", "adj"):
      output = _unique_name(concrete.output_names, of, "of")
      seed_name = f"fwd:{variable}" if kind == "fwd" else f"lam:{output}"
      seed_type = (
        concrete.inputs[concrete.input_spec.index(variable)].type if kind == "fwd" else concrete.outputs[concrete.output_spec.index(output)].type
      )
      seed_layout = (
        concrete.input_spec.layouts[concrete.input_spec.index(variable)]
        if kind == "fwd"
        else concrete.output_spec.layouts[concrete.output_spec.index(output)]
      )
      seed_spec = _Leaf(seed_name, seed_type, layout=seed_layout)
      spec = Fwd(output, variable) if kind == "fwd" else Adj(output, variable)
      factory_inputs = [*concrete.input_names, seed_name]
      aux = None
    else:
      output_names = list(concrete.output_names)
      seed_spec = concrete.output_spec.relabel("lam:")
      spec = Hess(aux_name, variable) if kind == "hess" else SpHess(aux_name, variable, triangle=triangle, layout=layout)
      factory_inputs = [*concrete.input_names, *seed_spec.names]
      aux = {aux_name: output_names}
    instance_name = derived_name(source, concrete, name, f"{concrete.name}_{spec.output_name}")
    key = (instance_name, spec)
    if key not in concrete._memo.derivatives:
      result = concrete.factory(instance_name, factory_inputs, [spec], aux=aux)
      concrete._memo.derivatives[key] = _typed_result(result, append_parameter(concrete.input_spec, seed_spec))
    return concrete._memo.derivatives[key]

  spec_name = (
    None
    if wrt is None or (kind in ("fwd", "adj") and of is None)
    else (
      Fwd(cast(str, of), wrt).output_name
      if kind == "fwd"
      else Adj(cast(str, of), wrt).output_name
      if kind == "adj"
      else Hess(aux_name, wrt).output_name
      if kind == "hess"
      else SpHess(aux_name, wrt).output_name
    )
  )
  return lift(
    source,
    seeded,
    None if spec_name is None else _Leaf(spec_name),
    transform,
    name=name or (f"{source.name}_{spec_name}" if spec_name else f"{source.name}_{kind}"),
    source_skeleton=lambda skeleton: skeleton[:-1],
  )


# A seed's numerical type is dense when every source input is, and the result's when the source's output is.
# fmt: off
@overload
def forward[P: _Dense, R: _Dense](fn: _Source[P, R], of: str | None = None, wrt: str | None = None, *, name: str | None = None) -> Function[Seeded[P, DenseTensor], DenseTensor]: ...
@overload
def forward[P: _Dense, R](fn: _Source[P, R], of: str | None = None, wrt: str | None = None, *, name: str | None = None) -> Function[Seeded[P, DenseTensor], AnyTensor]: ...
@overload
def forward[P, R: _Dense](fn: _Source[P, R], of: str | None = None, wrt: str | None = None, *, name: str | None = None) -> Function[Seeded[P, AnyTensor], DenseTensor]: ...
@overload
def forward[P, R](fn: _Source[P, R], of: str | None = None, wrt: str | None = None, *, name: str | None = None) -> Function[Seeded[P, AnyTensor], AnyTensor]: ...
# fmt: on
def forward(fn: Function | ConcreteFunction, of: str | None = None, wrt: str | None = None, *, name: str | None = None) -> Function:
  """Create a forward derivative with one seed parameter shaped and typed as ``wrt``."""
  return _seeded(fn, of, wrt, name, "fwd")


# The seed is shaped as the output and the result as the input, so their densities swap.
# fmt: off
@overload
def adjoint[P: _Dense, R: _Dense](fn: _Source[P, R], of: str | None = None, wrt: str | None = None, *, name: str | None = None) -> Function[Seeded[P, DenseTensor], DenseTensor]: ...
@overload
def adjoint[P, R: _Dense](fn: _Source[P, R], of: str | None = None, wrt: str | None = None, *, name: str | None = None) -> Function[Seeded[P, DenseTensor], AnyTensor]: ...
@overload
def adjoint[P: _Dense, R](fn: _Source[P, R], of: str | None = None, wrt: str | None = None, *, name: str | None = None) -> Function[Seeded[P, AnyTensor], DenseTensor]: ...
@overload
def adjoint[P, R](fn: _Source[P, R], of: str | None = None, wrt: str | None = None, *, name: str | None = None) -> Function[Seeded[P, AnyTensor], AnyTensor]: ...
# fmt: on
def adjoint(fn: Function | ConcreteFunction, of: str | None = None, wrt: str | None = None, *, name: str | None = None) -> Function:
  """Create an adjoint derivative with one seed parameter shaped and typed as ``of``."""
  return _seeded(fn, of, wrt, name, "adj")


def lagrangian_hessian[P, R](
  fn: Function[P, R], wrt: str | None = None, *, name: str | None = None, aux_name: str = "gamma"
) -> Function[Seeded[P, R], DenseTensor]:
  """Create the dense weighted Hessian with one multiplier parameter matching the result structure."""
  return _seeded(fn, None, wrt, name, "hess", aux_name)


def sparse_lagrangian_hessian[P, R](
  fn: Function[P, R],
  wrt: str | None = None,
  *,
  name: str | None = None,
  aux_name: str = "gamma",
  triangle: Triangle = "full",
  layout: DerivativeLayout = "csc",
) -> Function[Seeded[P, R], AnyTensor]:
  """Create the sparse weighted Hessian with multipliers matching the result structure, stored in ``layout``."""
  return _seeded(fn, None, wrt, name, "sphess", aux_name, triangle, layout)


type _Rule = Function[Any, Any] | ConcreteFunction[Any, Any]


type _Sparsity = Callable[[str, str, tuple[int, int]], SparsityPattern | np.ndarray]


def _as_function[P, R](fn: Function[P, R] | ConcreteFunction[P, R], caller: str) -> Function[P, R]:
  if not isinstance(fn, Function | ConcreteFunction):
    raise TypeError(f"{caller} needs a Function; wrap an extern call in a Function first")
  return Function._from_instance(fn) if isinstance(fn, ConcreteFunction) else fn


def nondifferentiable[P, R](fn: Function[P, R] | ConcreteFunction[P, R]) -> Function[P, R]:
  """Return ``fn`` marked non-differentiable: active derivatives through calls to it raise ``NotImplementedError``."""
  source = _as_function(fn, "sc.nondifferentiable")
  return lift(source, source.inputs, source.outputs, lambda c: c._replace(rules=CustomRules(refuse_derivative=True)), name=source.name)


def custom_derivative[P, R](
  fn: Function[P, R] | ConcreteFunction[P, R],
  *,
  jvp: _Rule | None = None,
  fwd: _Rule | None = None,
  bwd: _Rule | None = None,
  tangent: _Rule | None = None,
  sparsity: _Sparsity | None = None,
) -> Function[P, R]:
  """Return ``fn`` with derivative rules that replace differentiating its body.

  ``jvp(*inputs, *directions)`` is the forward rule, the product of the Jacobian with a direction.
  It takes ``fn``'s parameters and then one direction per parameter, and returns the change of
  each output along that direction, in ``fn``'s output structure. Several directions apply the
  rule to each direction in one mapped loop, and a direction the rule never reads is never computed.

  ``fwd`` and ``bwd`` form the reverse rule, the product of output weights with the Jacobian.
  ``fwd(*inputs)`` returns ``(outputs, residuals)``, and the outputs become ``fn``'s.
  ``bwd(residuals, weights)`` takes one weight per output and returns one weighted derivative per
  parameter of ``fn``. A call computes its outputs and residuals together, so the reverse rule
  reuses them instead of computing them again, and a second derivative still differentiates them.

  ``tangent(residuals, directions)`` is the forward rule that reads the residuals of ``fwd``
  instead of the inputs, such as a factorization and the solution it gave. It takes one direction
  per parameter of ``fn``, a lone direction unwrapped as ``bwd`` returns a lone derivative, and
  returns the change of each output, as ``jvp`` does. Every direction reuses the residuals of the
  one call, and an input the rule reads goes in the residuals. ``tangent`` without ``fwd``, or
  with ``jvp``, raises ``TypeError``. ``fwd`` is given with ``bwd``, ``tangent`` or both.

  A mode without a rule, forward or reverse, differentiates the body. Rules may be shape templates,
  which take the shapes of each call of ``fn``. ``sparsity(of, wrt, shape)`` gives the Jacobian pattern of output
  ``of`` in input ``wrt``, as a ``SparsityPattern`` or a boolean mask of ``shape``, which is
  ``(of.size, wrt.size)``. Without it, the pattern of a function with rules is dense.
  """
  if tangent is not None and fwd is None:
    raise TypeError("custom_derivative: tangent= needs fwd=, whose residuals it reads")
  if tangent is not None and jvp is not None:
    raise TypeError("custom_derivative takes jvp= or tangent=, not both")
  if bwd is not None and fwd is None:
    raise TypeError("custom_derivative takes bwd together with fwd")
  if fwd is not None and bwd is None and tangent is None:
    raise TypeError("custom_derivative takes fwd together with bwd, tangent or both")
  if jvp is None and fwd is None and sparsity is None:
    raise TypeError("custom_derivative needs at least one of jvp, fwd and bwd, or sparsity")
  return _custom_derivative(fn, jvp=jvp, fwd=fwd, bwd=bwd, tangent=tangent, sparsity=sparsity)


def _custom_derivative[P, R](fn: Function[P, R] | ConcreteFunction[P, R], **rules: Any) -> Function[P, R]:
  source = _as_function(fn, "sc.custom_derivative")
  return lift(source, source.inputs, source.outputs, lambda concrete: _with_rules(concrete, **rules), name=source.name)


def _with_rules(
  concrete: ConcreteFunction[Any, Any],
  jvp: _Rule | None = None,
  fwd: _Rule | None = None,
  bwd: _Rule | None = None,
  tangent: _Rule | None = None,
  sparsity: _Sparsity | None = None,
  residual_tangent_outputs: tuple[int | None, ...] = (),
) -> ConcreteFunction[Any, Any]:
  def bind(rule: _Rule, skeleton: tuple[Any, ...], label: str) -> ConcreteFunction[Any, Any]:
    return (Function._from_instance(rule) if isinstance(rule, ConcreteFunction) else rule)._bind(skeleton, f"{concrete.name}: {label} rule")

  def check(label: str, got: tuple[Expr, ...], want: tuple[Expr, ...]) -> None:
    if [(e.shape, e.type.dtype, e.type.pattern) for e in got] != [(e.shape, e.type.dtype, e.type.pattern) for e in want]:
      raise TypeError(f"{concrete.name}: the {label} rule returns types {[e.type for e in got]}, expected {[e.type for e in want]}")

  parameters = concrete.input_spec.unflatten(concrete.input_spec.types)
  outputs, residuals, jvp_rule, bwd_rule, tangent_rule = concrete.outputs, (), None, None, None
  if jvp is not None:
    jvp_rule = bind(jvp, (*parameters, *parameters), "jvp")
    check("jvp", jvp_rule.outputs, concrete.outputs)
  if fwd is not None:
    fwd_rule = bind(fwd, parameters, "fwd")
    spec = fwd_rule.output_spec
    if not isinstance(spec, _Tuple) or len(spec.parts) != 2:
      raise TypeError(f"{concrete.name}: the fwd rule must return (outputs, residuals)")
    check("fwd", fwd_rule.outputs[: spec.parts[0].size], concrete.outputs)
    results = tuple(substitute(out, dict(zip(fwd_rule.inputs, concrete.inputs, strict=True))) for out in fwd_rule.outputs)
    outputs, residuals = results[: len(concrete.outputs)], results[len(concrete.outputs) :]
    stored = spec.parts[1].unflatten(spec.parts[1].types)
    if bwd is not None:
      bwd_rule = bind(bwd, (stored, concrete.output_spec.unflatten(concrete.output_spec.types)), "bwd")
      check("bwd", bwd_rule.outputs, concrete.inputs)
    if tangent is not None:
      # One direction per parameter, structured as ``bwd`` returns its weighted derivatives: a lone parameter's direction is not wrapped.
      tangent_rule = bind(tangent, (stored, parameters[0] if len(parameters) == 1 else parameters), "tangent")
      check("tangent", tangent_rule.outputs, concrete.outputs)
  blocks = None
  if sparsity is not None:
    blocks = tuple(
      tuple(_declared_pattern(sparsity(of, wrt, (out.size, inp.size)), (out.size, inp.size), of, wrt) for wrt, inp in concrete.input_map().items())
      for of, out in concrete.output_map().items()
    )
  forward_results = ()
  if residual_tangent_outputs:
    assert all(i is None or 0 <= i < len(outputs) and residual is outputs[i] for residual, i in zip(residuals, residual_tangent_outputs, strict=True))
    n = len(outputs)
    forward_results = (*range(n), *(n + j if i is None else i for j, i in enumerate(residual_tangent_outputs)))
  return concrete._replace(outputs=outputs, rules=CustomRules(jvp_rule, bwd_rule, residuals, blocks, tangent_rule, forward_results))


def _declared_pattern(value: SparsityPattern | np.ndarray, shape: tuple[int, int], of: str, wrt: str) -> SparsityPattern:
  pattern = value if isinstance(value, SparsityPattern) else SparsityPattern.from_mask(np.asarray(value, dtype=bool))
  if pattern.shape != shape:
    raise ValueError(f"declared a pattern of shape {pattern.shape} for {of!r} in {wrt!r}, expected {shape}")
  return pattern
