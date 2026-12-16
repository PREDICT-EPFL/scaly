"""The ergonomic frontend: function construction and named derivative wrappers."""

from __future__ import annotations

import inspect
import sys
from collections.abc import Callable, Mapping
from typing import Any, Protocol, cast, overload

import numpy as np

from ..ad.derivatives import gradient as _gradient_expr
from ..ad.derivatives import hessian as _hessian_expr
from ..ad.derivatives import jacobian as _jacobian_expr
from ..ad.sparse import Triangle
from ..ad.sparse import sparse_hessian as _expr_sparse_hessian
from ..ad.sparse import sparse_jacobian as _expr_sparse_jacobian
from ..ir.expr import Expr, substitute
from ..ir.layout import Layout
from ..ir.types import SparsityPattern
from .annotated import Append, Dual, Tup, declarations
from .concrete import ConcreteFunction, CustomRules
from .factory import Adj, Fwd, Grad, Hess, Jac, SpHess, SpJac
from .model import Function, _traced, derived_name, lift
from .tree import Array, NumericalArray, Tree, _DenseNumerical, _G, append_parameter, arg, parameter_list


class _Named(Protocol):
  """An annotated decorator with an explicit function name."""

  def __call__[*Ps, R](self, fn: Callable[[*Ps], R], /) -> Function[Tup[*Ps], R]: ...


class _Bare(Protocol):
  """What ``@function()`` returns. A body without parameters counts as fully declared."""

  @overload
  def __call__(self, fn: Callable[[], Expr], /) -> Function[Tree[tuple[()], tuple[()]], Tree[Expr, NumericalArray]]: ...
  @overload
  def __call__[SO](self, fn: Callable[[], SO], /) -> Function[Tree[tuple[()], tuple[()]], Tree[SO, Any]]: ...
  @overload
  def __call__[*Ss, SO](self, fn: Callable[[*Ss], SO], /) -> Function[Tree[tuple[*Ss], Any], Tree[SO, Any]]: ...


@overload
def function[*Ps, R](fn: Callable[[*Ps], R], /) -> Function[Tup[*Ps], R]: ...
@overload
def function(label: str, /) -> _Named: ...
@overload
def function() -> _Bare: ...
def function(body: Callable[..., Any] | str | None = None, /) -> Any:
  """Trace an annotated body once per binding of its shape, dtype and sparsity holes.

  Use ``@function`` or ``@function("name")`` to read the signature. Omit the return
  annotation to infer outputs during tracing. With no annotations, the first call
  determines the input structure too. ``@function()`` always uses this bare mode.
  """
  if body is None:
    return _bare
  if isinstance(body, str):
    localns = sys._getframe(1).f_locals
    return lambda fn: _annotated(fn, body, localns)
  return _annotated(body, None, sys._getframe(1).f_locals)


def _bare(fn: Callable[..., Any], name: str | None = None) -> Function[Any, Any]:
  inputs = None if inspect.signature(fn).parameters else parameter_list(())
  return _traced(Function(name or getattr(fn, "__name__", "fn"), fn, inputs, None))


def _annotated(fn: Callable[..., Any], name: str | None, localns: Mapping[str, Any]) -> Function[Any, Any]:
  function_name = name or getattr(fn, "__name__", "fn")
  declared = declarations(fn, function_name, localns)
  if declared is None:
    return _bare(fn, function_name)
  return _traced(Function(function_name, fn, *declared))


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


def _typed_result[SI, NI](result: ConcreteFunction[Any, Any, Any, Any], input_tree: Tree[SI, NI]) -> ConcreteFunction[SI, NI, Expr, NumericalArray]:
  output_tree = arg(result.output_names[0], result.outputs[0].type, layout=result.output_tree.layouts[0])
  return result._with_trees(input_tree, output_tree)


def _declared(source: Function[Any, Any], of: str | None, wrt: str | None) -> tuple[Tree[Any, Any] | None, Tree[Any, Any] | None]:
  inputs, outputs = source.inputs, source.outputs
  if inputs is not None and not inputs.has_holes:
    concrete = source.instantiate()
    inputs, outputs = concrete.input_tree, concrete.output_tree
  if inputs is not None and wrt is not None:
    inputs.index(wrt)
  if outputs is not None and of is not None:
    outputs.index(of)
  return inputs, outputs


def _unseeded(
  source: Function[Any, Any] | ConcreteFunction[Any, Any, Any, Any],
  name: str | None,
  of: str | None,
  wrt: str | None,
  kind: type[Jac] | type[Grad] | type[Hess] | type[SpJac] | type[SpHess],
  *,
  triangle: Triangle = "full",
  layout: Layout = "csc",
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
    concrete._memo.derivatives[key] = cast(Any, _typed_result(result, concrete.input_tree))
    return concrete._memo.derivatives[key]

  declaration = None if of is None or wrt is None else arg(kind(of, wrt).output_name)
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


@overload
def jacobian(source: Expr, wrt: Expr) -> Expr: ...


@overload
def jacobian[SI, NI, SO, NO](
  source: Function[Dual[SI, NI], Dual[SO, NO]] | ConcreteFunction[SI, NI, SO, NO],
  of: str | None = None,
  wrt: str | None = None,
  *,
  name: str | None = None,
) -> Function[Tree[SI, NI], Expr[Array]]: ...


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
def gradient[SI, NI: _DenseNumerical, SO, NO](
  source: Function[Dual[SI, NI], Dual[SO, NO]] | ConcreteFunction[SI, NI, SO, NO],
  of: str | None = None,
  wrt: str | None = None,
  *,
  name: str | None = None,
) -> Function[Tree[SI, NI], Expr[Array]]: ...


@overload
def gradient[SI, NI, SO, NO](
  source: Function[Dual[SI, NI], Dual[SO, NO]] | ConcreteFunction[SI, NI, SO, NO],
  of: str | None = None,
  wrt: str | None = None,
  *,
  name: str | None = None,
) -> Function[Tree[SI, NI], Expr[NumericalArray]]: ...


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
def hessian[SI, NI, SO, NO](
  source: Function[Dual[SI, NI], Dual[SO, NO]] | ConcreteFunction[SI, NI, SO, NO],
  of: str | None = None,
  wrt: str | None = None,
  *,
  name: str | None = None,
) -> Function[Tree[SI, NI], Expr[Array]]: ...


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
def sparse_jacobian[SI, NI, SO, NO](
  source: Function[Dual[SI, NI], Dual[SO, NO]] | ConcreteFunction[SI, NI, SO, NO],
  of: str | None = None,
  wrt: str | None = None,
  *,
  name: str | None = None,
  layout: Layout = "csc",
) -> Function[Tree[SI, NI], Expr[NumericalArray]]: ...


def sparse_jacobian(
  source: Expr | Function | ConcreteFunction,
  *args: Expr | str,
  wrt: Expr | str | None = None,
  of: str | None = None,
  name: str | None = None,
  layout: Layout = "csc",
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
def sparse_hessian[SI, NI, SO, NO](
  source: Function[Dual[SI, NI], Dual[SO, NO]] | ConcreteFunction[SI, NI, SO, NO],
  of: str | None = None,
  wrt: str | None = None,
  *,
  name: str | None = None,
  triangle: Triangle = "full",
  layout: Layout = "csc",
) -> Function[Tree[SI, NI], Expr[NumericalArray]]: ...


def sparse_hessian(
  source: Expr | Function | ConcreteFunction,
  *args: Expr | str,
  wrt: Expr | str | None = None,
  of: str | None = None,
  name: str | None = None,
  triangle: Triangle = "full",
  layout: Layout = "csc",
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
  layout: Layout = "csc",
) -> Function:
  source = Function._from_instance(source) if isinstance(source, ConcreteFunction) else source
  inputs, outputs = _declared(source, of, wrt)
  if inputs is not None:
    wrt = _unique_name(inputs.names, wrt, "wrt")
  if kind in ("fwd", "adj") and outputs is not None:
    of = _unique_name(outputs.names, of, "of")

  def multipliers(tree: Tree) -> Tree:
    if isinstance(tree, _G):
      return _G(tuple(multipliers(part) for part in tree.parts), public=False)
    layout = tree._layout_decls[0]
    pattern = ... if tree.decls[0] is None and layout in (None, "csc", "csr") else None
    return arg("lam:" + tree.names[0], tree.decls[0], layout=layout, pattern=pattern, dtype=... if tree.decls[0] is None else None)

  if kind == "fwd":
    seed = (
      None if inputs is None or wrt is None else arg(f"fwd:{wrt}", inputs.decls[inputs.index(wrt)], layout=inputs._layout_decls[inputs.index(wrt)])
    )
  elif kind == "adj":
    seed = (
      None
      if outputs is None or of is None
      else multipliers(arg(of, outputs.decls[outputs.index(of)], layout=outputs._layout_decls[outputs.index(of)]))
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
        concrete.inputs[concrete.input_tree.index(variable)].type if kind == "fwd" else concrete.outputs[concrete.output_tree.index(output)].type
      )
      seed_layout = (
        concrete.input_tree.layouts[concrete.input_tree.index(variable)]
        if kind == "fwd"
        else concrete.output_tree.layouts[concrete.output_tree.index(output)]
      )
      seed_tree = arg(seed_name, seed_type, layout=seed_layout)
      spec = Fwd(output, variable) if kind == "fwd" else Adj(output, variable)
      factory_inputs = [*concrete.input_names, seed_name]
      aux = None
    else:
      output_names = list(concrete.output_names)
      seed_tree = concrete.output_tree.relabel("lam:")
      spec = Hess(aux_name, variable) if kind == "hess" else SpHess(aux_name, variable, triangle=triangle, layout=layout)
      factory_inputs = [*concrete.input_names, *seed_tree.names]
      aux = {aux_name: output_names}
    instance_name = derived_name(source, concrete, name, f"{concrete.name}_{spec.output_name}")
    key = (instance_name, spec)
    if key not in concrete._memo.derivatives:
      result = concrete.factory(instance_name, factory_inputs, [spec], aux=aux)
      concrete._memo.derivatives[key] = _typed_result(result, append_parameter(concrete.input_tree, seed_tree))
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
    None if spec_name is None else arg(spec_name),
    transform,
    name=name or (f"{source.name}_{spec_name}" if spec_name else f"{source.name}_{kind}"),
    source_skeleton=lambda skeleton: skeleton[:-1],
  )


type _Source[SI, NI, SO, NO] = Function[Dual[SI, NI], Dual[SO, NO]] | ConcreteFunction[SI, NI, SO, NO]


# A seed's numerical type is dense when every source input is, and the result's when the source's output is.
# fmt: off
@overload
def forward[SI, NI: _DenseNumerical, SO, NO: _DenseNumerical](fn: _Source[SI, NI, SO, NO], of: str | None = None, wrt: str | None = None, *, name: str | None = None) -> Function[Append[Tree[SI, NI], Expr[Array]], Expr[Array]]: ...
@overload
def forward[SI, NI: _DenseNumerical, SO, NO](fn: _Source[SI, NI, SO, NO], of: str | None = None, wrt: str | None = None, *, name: str | None = None) -> Function[Append[Tree[SI, NI], Expr[Array]], Expr[NumericalArray]]: ...
@overload
def forward[SI, NI, SO, NO: _DenseNumerical](fn: _Source[SI, NI, SO, NO], of: str | None = None, wrt: str | None = None, *, name: str | None = None) -> Function[Append[Tree[SI, NI], Expr[NumericalArray]], Expr[Array]]: ...
@overload
def forward[SI, NI, SO, NO](fn: _Source[SI, NI, SO, NO], of: str | None = None, wrt: str | None = None, *, name: str | None = None) -> Function[Append[Tree[SI, NI], Expr[NumericalArray]], Expr[NumericalArray]]: ...
# fmt: on
def forward(fn: Function | ConcreteFunction, of: str | None = None, wrt: str | None = None, *, name: str | None = None) -> Function:
  """Create a forward derivative with one seed parameter shaped and typed as ``wrt``."""
  return _seeded(fn, of, wrt, name, "fwd")


# The seed is shaped as the output and the result as the input, so their densities swap.
# fmt: off
@overload
def adjoint[SI, NI: _DenseNumerical, SO, NO: _DenseNumerical](fn: _Source[SI, NI, SO, NO], of: str | None = None, wrt: str | None = None, *, name: str | None = None) -> Function[Append[Tree[SI, NI], Expr[Array]], Expr[Array]]: ...
@overload
def adjoint[SI, NI, SO, NO: _DenseNumerical](fn: _Source[SI, NI, SO, NO], of: str | None = None, wrt: str | None = None, *, name: str | None = None) -> Function[Append[Tree[SI, NI], Expr[Array]], Expr[NumericalArray]]: ...
@overload
def adjoint[SI, NI: _DenseNumerical, SO, NO](fn: _Source[SI, NI, SO, NO], of: str | None = None, wrt: str | None = None, *, name: str | None = None) -> Function[Append[Tree[SI, NI], Expr[NumericalArray]], Expr[Array]]: ...
@overload
def adjoint[SI, NI, SO, NO](fn: _Source[SI, NI, SO, NO], of: str | None = None, wrt: str | None = None, *, name: str | None = None) -> Function[Append[Tree[SI, NI], Expr[NumericalArray]], Expr[NumericalArray]]: ...
# fmt: on
def adjoint(fn: Function | ConcreteFunction, of: str | None = None, wrt: str | None = None, *, name: str | None = None) -> Function:
  """Create an adjoint derivative with one seed parameter shaped and typed as ``of``."""
  return _seeded(fn, of, wrt, name, "adj")


def lagrangian_hessian[SI, NI, SO, NO](
  fn: Function[Dual[SI, NI], Dual[SO, NO]], wrt: str | None = None, *, name: str | None = None, aux_name: str = "gamma"
) -> Function[Append[Tree[SI, NI], Tree[SO, NO]], Expr[Array]]:
  """Create the dense weighted Hessian with one multiplier parameter matching the output tree."""
  return _seeded(fn, None, wrt, name, "hess", aux_name)


def sparse_lagrangian_hessian[SI, NI, SO, NO](
  fn: Function[Dual[SI, NI], Dual[SO, NO]],
  wrt: str | None = None,
  *,
  name: str | None = None,
  aux_name: str = "gamma",
  triangle: Triangle = "full",
  layout: Layout = "csc",
) -> Function[Append[Tree[SI, NI], Tree[SO, NO]], Expr[NumericalArray]]:
  """Create the sparse weighted Hessian with multipliers matching the output tree, stored in ``layout``."""
  return _seeded(fn, None, wrt, name, "sphess", aux_name, triangle, layout)


type _Rule = Function[Any, Any] | ConcreteFunction[Any, Any, Any, Any]


type _Sparsity = Callable[[str, str, tuple[int, int]], SparsityPattern | np.ndarray]


@overload
def custom_derivative[P, R](
  fn: Function[P, R],
  *,
  jvp: _Rule | None = None,
  fwd: _Rule | None = None,
  bwd: _Rule | None = None,
  tangent: _Rule | None = None,
  sparsity: _Sparsity | None = None,
) -> Function[P, R]: ...


@overload
def custom_derivative[SI, NI, SO, NO](
  fn: ConcreteFunction[SI, NI, SO, NO],
  *,
  jvp: _Rule | None = None,
  fwd: _Rule | None = None,
  bwd: _Rule | None = None,
  tangent: _Rule | None = None,
  sparsity: _Sparsity | None = None,
) -> Function[Tree[SI, NI], Tree[SO, NO]]: ...


def custom_derivative(
  fn: Function[Any, Any] | ConcreteFunction[Any, Any, Any, Any],
  *,
  jvp: _Rule | None = None,
  fwd: _Rule | None = None,
  bwd: _Rule | None = None,
  tangent: _Rule | None = None,
  sparsity: _Sparsity | None = None,
) -> Function[Any, Any]:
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
  if not isinstance(fn, Function | ConcreteFunction):
    raise TypeError("sc.custom_derivative needs a Function; wrap an extern call in a Function first")
  source = Function._from_instance(fn) if isinstance(fn, ConcreteFunction) else fn
  return lift(source, source.inputs, source.outputs, lambda concrete: _with_rules(concrete, jvp, fwd, bwd, tangent, sparsity), name=source.name)


def _with_rules(
  concrete: ConcreteFunction[Any, Any, Any, Any],
  jvp: _Rule | None,
  fwd: _Rule | None,
  bwd: _Rule | None,
  tangent: _Rule | None,
  sparsity: Callable[[str, str, tuple[int, int]], SparsityPattern | np.ndarray] | None,
) -> ConcreteFunction[Any, Any, Any, Any]:
  def bind(rule: _Rule, skeleton: tuple[Any, ...], label: str) -> ConcreteFunction[Any, Any, Any, Any]:
    return (Function._from_instance(rule) if isinstance(rule, ConcreteFunction) else rule)._bind(skeleton, f"{concrete.name}: {label} rule")

  def check(label: str, got: tuple[Expr, ...], want: tuple[Expr, ...]) -> None:
    if [(e.shape, e.type.dtype, e.type.pattern) for e in got] != [(e.shape, e.type.dtype, e.type.pattern) for e in want]:
      raise TypeError(f"{concrete.name}: the {label} rule returns types {[e.type for e in got]}, expected {[e.type for e in want]}")

  parameters = concrete.input_tree.unflatten(concrete.input_tree.types)
  outputs, residuals, jvp_rule, bwd_rule, tangent_rule = concrete.outputs, (), None, None, None
  if jvp is not None:
    jvp_rule = bind(jvp, (*parameters, *parameters), "jvp")
    check("jvp", jvp_rule.outputs, concrete.outputs)
  if fwd is not None:
    fwd_rule = bind(fwd, parameters, "fwd")
    tree = fwd_rule.output_tree
    if not isinstance(tree, _G) or len(tree.parts) != 2:
      raise TypeError(f"{concrete.name}: the fwd rule must return (outputs, residuals)")
    check("fwd", fwd_rule.outputs[: tree.parts[0].size], concrete.outputs)
    results = tuple(substitute(out, dict(zip(fwd_rule.inputs, concrete.inputs, strict=True))) for out in fwd_rule.outputs)
    outputs, residuals = results[: len(concrete.outputs)], results[len(concrete.outputs) :]
    stored = tree.parts[1].unflatten(tree.parts[1].types)
    if bwd is not None:
      bwd_rule = bind(bwd, (stored, concrete.output_tree.unflatten(concrete.output_tree.types)), "bwd")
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
  return concrete._replace(outputs=outputs, rules=CustomRules(jvp_rule, bwd_rule, residuals, blocks, tangent_rule))


def _declared_pattern(value: SparsityPattern | np.ndarray, shape: tuple[int, int], of: str, wrt: str) -> SparsityPattern:
  pattern = value if isinstance(value, SparsityPattern) else SparsityPattern.from_mask(np.asarray(value, dtype=bool))
  if pattern.shape != shape:
    raise ValueError(f"declared a pattern of shape {pattern.shape} for {of!r} in {wrt!r}, expected {shape}")
  return pattern
