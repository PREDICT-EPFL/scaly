"""Typed backend-free optimal-control problem declarations and their stacked NLP form."""

from __future__ import annotations

import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING, Any, Protocol, cast, overload

import numpy as np

from ..ad.sparse import Triangle, _Compact, _sparse_hessian, _sparse_jacobian, sparse_hessian
from ..function.annotated import Dual, annotation_scope, signature
from ..function.api import gradient
from ..function.concrete import ConcreteFunction
from ..function.model import as_concrete
from ..function.spec import Array, _Leaf, _Spec, _Tuple, append_parameter, flat_spec
from ..ir.expr import (
  Expr,
  ExprLike,
  ExprOp,
  as_expr,
  check_prints_reach,
  concat,
  pause_tracking_created,
  promote_dtype,
  recording_prints,
  substitute,
  trace_scope,
)
from ..ir.layout import SparseLayout
from ..ir.types import SparsityPattern, TensorType
from ..passes.expr import simplify_cse_fixpoint
from ._oracle import collect_free_inputs
from .stages import StageLayout

if TYPE_CHECKING:
  from .ocp import StageFunctions


NO_LB: Expr = Expr.const(float("-inf"))
"""A scalar expression that leaves one variable block unbounded below."""

NO_UB: Expr = Expr.const(float("inf"))
"""A scalar expression that leaves one variable block unbounded above."""


@dataclass(frozen=True, slots=True)
class Bounded:
  """A named constraint group with an optional lower and upper bound."""

  expr: Expr
  lo: Expr | None = None
  hi: Expr | None = None
  name: str | None = None


def bounded(expr: Expr, lo: ExprLike | None = None, hi: ExprLike | None = None, *, name: str | None = None) -> Bounded:
  """Declare a lower- and/or upper-bounded inequality group.

  A numerical bound converts to the expression's dtype when NumPy's ``same_kind`` rule allows it,
  as the arguments of a numerical call do. An expression bound must have the expression's dtype.
  """
  if lo is None and hi is None:
    raise ValueError("bounded needs at least one of lo / hi")
  expr = as_expr(expr)
  dtype = expr.type.dtype

  def limit(bound: ExprLike | None) -> Expr | None:
    if bound is None or isinstance(bound, Expr):
      return bound
    array = np.asarray(bound)
    if not np.can_cast(array.dtype, dtype.numpy(), "same_kind"):
      raise TypeError(f"cannot cast bound of dtype {array.dtype} to {dtype}")
    return Expr.const(array, dtype=dtype)

  lo, hi = limit(lo), limit(hi)
  promote_dtype(expr, *(bound for bound in (lo, hi) if bound is not None))
  return Bounded(expr, lo, hi, name)


@dataclass(frozen=True, slots=True)
class ProblemSpec[SymbolicVars]:
  """The objective, constraint groups, and box bounds returned by a problem body.

  ``lb`` and ``ub`` have the nesting of the decision variables. Scalar expression leaves broadcast over
  their variable blocks. Use ``NO_LB`` or ``NO_UB`` for an open side of one leaf.
  """

  minimize: Expr
  eq: tuple[Expr, ...] = ()
  ineq: tuple[Bounded, ...] = ()
  lb: SymbolicVars | None = None
  ub: SymbolicVars | None = None


@dataclass(frozen=True)
class Problem[V: Dual[Any, Any], P: Dual[Any, Any]]:
  """A traced backend-free problem and its variable and parameter declarations."""

  name: str
  _spec: ProblemSpec[Any]
  vars: _Spec
  params: _Spec
  _var_symbols: tuple[Expr, ...] = field(repr=False)
  _param_symbols: tuple[Expr, ...] = field(repr=False)
  stage_layout: StageLayout | None = None
  stage_functions: StageFunctions | None = None

  if TYPE_CHECKING:

    def _variables(self) -> V: ...
    def _parameters(self) -> P: ...

  @property
  def spec[S, N](self: Problem[Dual[S, N], Any]) -> ProblemSpec[S]:
    """The traced objective and constraints with bounds shaped like the decision variables."""
    return self._spec

  def __post_init__(self) -> None:
    if self.stage_functions is None:
      return
    dynamics = as_concrete(self.stage_functions.dynamics)
    nx, nu = (type_.size for type_ in dynamics.input_spec.types[:2])
    layout = self.stage_layout
    if layout is None or layout.N < 1 or layout.nx != (nx,) * (layout.N + 1) or layout.nu != (nu,) * layout.N + (0,):
      raise ValueError("stage Functions require a matching layout with uniform state/control sizes and no terminal controls")

  @property
  def n_eq(self) -> int:
    """The total number of scalar equality constraints."""
    return sum(expr.size for expr in self.spec.eq)

  @property
  def n_ineq(self) -> int:
    """The total number of scalar bounded inequality constraints."""
    return sum(group.expr.size for group in self.spec.ineq)

  @cached_property
  def _nlp(self) -> _NlpForm:
    return _NlpForm(self)


def _concat_vec(exprs: tuple[Expr, ...]) -> Expr | None:
  if not exprs:
    return None
  vectors = tuple(expr if len(expr.shape) == 1 else expr.ravel() for expr in exprs)
  return vectors[0] if len(vectors) == 1 else concat(vectors)


def _oracle(name: str, input_spec: _Spec, inputs: tuple[Expr, ...], output: str, derivative: _Compact) -> ConcreteFunction:
  """A sparse derivative oracle storing its values in the order they are computed, which plugins read as a coordinate list."""
  leaf = derivative.leaf()
  output_spec = _Leaf(output, leaf.type, layout=derivative.sparsity)
  return ConcreteFunction.build(name, input_spec, inputs, output_spec, (leaf,), output_coloring_widths=(derivative.coloring_width,))


def _value_order(fn: ConcreteFunction) -> SparsityPattern:
  """The coordinates of ``fn``'s sparse output in the order its values are stored."""
  layout = fn.output_spec.layouts[0]
  assert isinstance(layout, SparseLayout)
  return SparsityPattern(layout.pattern.shape, tuple(map(int, layout.rows)), tuple(map(int, layout.cols)))


def _bound(expr: Expr | None, shape: tuple[int, ...], fill: float) -> Expr:
  if expr is None:
    return Expr.const(np.full(shape, fill))
  if expr.shape == shape:
    return expr
  if expr.shape == ():
    return Expr.const(np.zeros(shape)) + expr
  raise TypeError(f"bound has shape {expr.shape}, expected scalar or {shape}")


@dataclass(frozen=True, eq=False)
class _NlpForm:
  """A problem with its variable blocks stacked into one vector ``x``, the form NLP and QP solvers take.

  Each part is derived when first read, so a QP never builds the Lagrangian Hessian.
  """

  problem: Problem[Any, Any]
  _hessians: dict[Triangle, ConcreteFunction] = field(init=False, default_factory=dict)

  @cached_property
  def var_sizes(self) -> tuple[int, ...]:
    return tuple(expr.size for expr in self.problem._var_symbols)

  @cached_property
  def x_name(self) -> str:
    name = "_".join(self.problem.vars.names)
    while name in self.problem.params.names:
      name = "_" + name
    return name

  @cached_property
  def x(self) -> Expr:
    return Expr(ExprOp.INPUT, type=TensorType((sum(self.var_sizes),)), name=self.x_name)

  @cached_property
  def _replacements(self) -> dict[Expr, Expr]:
    replacements: dict[Expr, Expr] = {}
    offset = 0
    for original, size in zip(self.problem._var_symbols, self.var_sizes, strict=True):
      block = self.x if offset == 0 and size == self.x.size else self.x[offset : offset + size]
      replacements[original] = block if original.shape == (size,) else block.reshape(original.shape)
      offset += size
    return replacements

  def _stacked(self, expr: Expr) -> Expr:
    return substitute(expr, self._replacements)

  @cached_property
  def f(self) -> Expr:
    return self._stacked(self.problem.spec.minimize)

  @cached_property
  def equalities(self) -> tuple[Expr, ...]:
    return tuple(self._stacked(expr) for expr in self.problem.spec.eq)

  @cached_property
  def inequalities(self) -> tuple[Expr, ...]:
    return tuple(self._stacked(inequality.expr) for inequality in self.problem.spec.ineq)

  @cached_property
  def h(self) -> Expr | None:
    return _concat_vec(tuple(expr for expr in self.equalities if expr.size))

  @cached_property
  def g_ineq(self) -> Expr | None:
    return _concat_vec(tuple(expr for expr in self.inequalities if expr.size))

  @cached_property
  def g(self) -> Expr | None:
    return _concat_vec(tuple(expr for expr in (self.h, self.g_ineq) if expr is not None))

  @cached_property
  def base(self) -> ConcreteFunction:
    problem, f, g = self.problem, self.f, self.g
    input_spec = _Tuple((_Leaf(self.x_name, self.x.type), problem.params))
    output_spec: _Spec = _Leaf("f", f.type) if g is None else _Tuple((_Leaf("f", f.type), _Leaf("g", g.type)))
    outputs = (f,) if g is None else (f, g)
    return ConcreteFunction.build(f"{problem.name}_base", input_spec, (self.x, *problem._param_symbols), output_spec, outputs)

  @cached_property
  def grad(self) -> ConcreteFunction:
    return gradient(self.base, "f", self.x_name, name=f"{self.problem.name}_grad").instantiate()

  @cached_property
  def jac(self) -> ConcreteFunction | None:
    if self.g is None:
      return None
    jac = _sparse_jacobian(self.g, self.x)
    return _oracle(f"{self.problem.name}_jac", self.base.input_spec, (self.x, *self.problem._param_symbols), f"spjac_g_{self.x_name}", jac)

  @cached_property
  def jac_sparsity(self) -> SparsityPattern:
    return SparsityPattern.empty((0, self.x.size)) if self.jac is None else _value_order(self.jac)

  @cached_property
  def _multipliers(self) -> tuple[_Spec, tuple[Expr, ...]]:
    declaration = self.base.output_spec.relabel("lam:")
    return declaration, tuple(declaration.flatten_symbolic(declaration.symbols(), f"{self.problem.name} multipliers"))

  @cached_property
  def hess_full(self) -> _Compact:
    """The full sparse Hessian of the Lagrangian ``lam:f * f + lam:g . g``."""
    multipliers = self._multipliers[1]
    lagrangian = multipliers[0] * self.f
    if self.g is not None:
      lagrangian = lagrangian + (multipliers[1] * self.g).sum()
    return _sparse_hessian(lagrangian, self.x)

  def hess(self, triangle: Triangle) -> ConcreteFunction:
    """The Lagrangian Hessian oracle that stores ``triangle`` of the matrix."""
    if triangle not in self._hessians:
      declaration, multipliers = self._multipliers
      self._hessians[triangle] = _oracle(
        f"{self.problem.name}_hess_{triangle}",
        append_parameter(self.base.input_spec, declaration),
        (self.x, *self.problem._param_symbols, *multipliers),
        f"sphess_gamma_{self.x_name}_{self.x_name}",
        self.hess_full.triangle(triangle),
      )
    return self._hessians[triangle]

  @cached_property
  def cost_hessian(self) -> Expr:
    return sparse_hessian(simplify_cse_fixpoint(self.f), self.x)

  @cached_property
  def bounds(self) -> ConcreteFunction:
    """The variable bounds and, when there are inequalities, their bounds, from the parameters."""
    problem = self.problem
    lower_ineq: list[Expr] = []
    upper_ineq: list[Expr] = []
    for inequality, expr in zip(problem.spec.ineq, self.inequalities, strict=True):
      if not expr.size:
        continue
      lower_ineq.append(_bound(None if inequality.lo is None else self._stacked(inequality.lo), expr.shape, -np.inf).ravel())
      upper_ineq.append(_bound(None if inequality.hi is None else self._stacked(inequality.hi), expr.shape, np.inf).ravel())
    variable_bounds: list[Expr] = []
    for side, declared, fill in (("lb", problem.spec.lb, -np.inf), ("ub", problem.spec.ub, np.inf)):
      if declared is None:
        variable_bounds.append(Expr.const(np.full(self.x.size, fill)))
        continue
      leaves = problem.vars.flatten_symbolic(declared, f"{problem.name} {side}")
      stacked = _concat_vec(
        tuple(_bound(self._stacked(expr), original.shape, fill).ravel() for expr, original in zip(leaves, problem._var_symbols, strict=True))
      )
      assert stacked is not None
      variable_bounds.append(stacked)
    if self.g_ineq is None:
      outputs, names = tuple(variable_bounds), ("x_lb", "x_ub")
    else:
      l_ineq, u_ineq = _concat_vec(tuple(lower_ineq)), _concat_vec(tuple(upper_ineq))
      assert l_ineq is not None and u_ineq is not None
      outputs, names = (*variable_bounds, l_ineq, u_ineq), ("x_lb", "x_ub", "l_ineq", "u_ineq")
    return ConcreteFunction._from_exprs(f"{problem.name}_bounds", problem._param_symbols, outputs, problem.params.names, names)


def _normalize_spec[SV](spec: ProblemSpec[SV], vars: _Spec) -> ProblemSpec[SV]:
  if not isinstance(spec, ProblemSpec):
    raise TypeError(f"problem body must return ProblemSpec, got {type(spec).__name__}")
  minimize = as_expr(spec.minimize)
  if minimize.size != 1:
    raise TypeError(f"cost must be scalar, got shape {minimize.shape}")
  if minimize.shape:
    minimize = minimize.reshape(())

  eq = tuple(as_expr(expr) for expr in spec.eq)
  for expr in eq:
    if len(expr.shape) > 1:
      raise TypeError(f"equality constraints must be scalar or rank-1, got shape {expr.shape}")

  ineq = tuple(bounded(group.expr, group.lo, group.hi, name=group.name) for group in spec.ineq)
  for group in ineq:
    if len(group.expr.shape) > 1:
      raise TypeError(f"inequality constraints must be scalar or rank-1, got shape {group.expr.shape}")

  bounds: list[SV | None] = []
  for side, value in (("lb", spec.lb), ("ub", spec.ub)):
    if value is None:
      bounds.append(None)
      continue
    try:
      leaves = vars.flatten_symbolic(value, f"problem {side}", allow_scalar=True)
    except ValueError as exc:
      raise TypeError(str(exc)) from exc
    bounds.append(
      cast(
        SV,
        vars.unflatten(
          tuple(
            expr if expr.shape == type_.shape else Expr.const(np.zeros(type_.shape)) + expr for expr, type_ in zip(leaves, vars.types, strict=True)
          )
        ),
      )
    )

  return ProblemSpec(minimize, eq, ineq, bounds[0], bounds[1])


def _spec_exprs[SV](spec: ProblemSpec[SV], vars: _Spec) -> tuple[Expr, ...]:
  exprs: list[Expr] = [spec.minimize, *spec.eq]
  for group in spec.ineq:
    exprs.append(group.expr)
    if group.lo is not None:
      exprs.append(group.lo)
    if group.hi is not None:
      exprs.append(group.hi)
  if spec.lb is not None:
    exprs.extend(vars.flatten_symbolic(spec.lb, "problem lb"))
  if spec.ub is not None:
    exprs.extend(vars.flatten_symbolic(spec.ub, "problem ub"))
  return tuple(exprs)


def _substitute_spec[SV](spec: ProblemSpec[SV], vars: _Spec, replacements: dict[Expr, Expr]) -> ProblemSpec[SV]:
  def sub(expr: Expr | None) -> Expr | None:
    return None if expr is None else substitute(expr, replacements)

  ineq = tuple(Bounded(cast(Expr, sub(group.expr)), sub(group.lo), sub(group.hi), group.name) for group in spec.ineq)
  lb = spec.lb
  if lb is not None:
    lb = cast(SV, vars.unflatten(tuple(sub(expr) for expr in vars.flatten_symbolic(lb, "problem lb"))))
  ub = spec.ub
  if ub is not None:
    ub = cast(SV, vars.unflatten(tuple(sub(expr) for expr in vars.flatten_symbolic(ub, "problem ub"))))
  return ProblemSpec(
    cast(Expr, sub(spec.minimize)),
    tuple(cast(Expr, sub(expr)) for expr in spec.eq),
    ineq,
    lb,
    ub,
  )


type _InferredParams = Dual[Expr[Any] | tuple[Expr[Any], ...], Array | tuple[Array, ...]]


class _NamedProblem(Protocol):
  @overload
  def __call__[V: Dual[Any, Any], P: Dual[Any, Any]](self, fn: Callable[[V, P], ProblemSpec[Any]], /) -> Problem[V, P]: ...
  @overload
  def __call__[V: Dual[Any, Any]](self, fn: Callable[[V], ProblemSpec[Any]], /) -> Problem[V, _InferredParams]: ...


@overload
def problem[V: Dual[Any, Any], P: Dual[Any, Any]](fn: Callable[[V, P], ProblemSpec[Any]], /) -> Problem[V, P]: ...
@overload
def problem[V: Dual[Any, Any]](fn: Callable[[V], ProblemSpec[Any]], /) -> Problem[V, _InferredParams]: ...
@overload
def problem(label: str, /) -> _NamedProblem: ...
def problem(body: Callable[..., ProblemSpec[Any]] | str | None = None, /) -> Any:
  """Trace a problem from its annotated decision variables and optional parameters.

  Each argument can be a tensor or a nested Tup with fully specified leaves.
  With one argument, free symbolic inputs become parameters in discovery order.
  Use ``@problem("name")`` to override the function name.
  """
  if body is None:
    raise TypeError('use @sc.problem without parentheses or @sc.problem("name")')
  scope = annotation_scope(sys._getframe(1))
  if isinstance(body, str):
    return lambda fn: _declared_problem(fn, body, scope(fn))
  return _declared_problem(body, getattr(body, "__name__", "problem"), scope(body))


def _declared_problem(fn: Callable[..., ProblemSpec[Any]], name: str, localns: Mapping[str, Any]) -> Problem[Any, Any]:
  declared = signature(fn, name, localns)
  if declared is None or len(declared[0]) not in (1, 2):
    raise TypeError(f"{name}: annotate one decision argument and optionally one parameter argument")
  inputs, _ = declared
  for declaration in inputs:
    if declaration.has_holes:
      raise TypeError(
        f"{name}: problem variables and parameters require concrete shapes, dtypes and storage patterns, got holes in {declaration.names}"
      )
  for leaf, tensor in zip(inputs[0].names, inputs[0].types, strict=True):
    if not tensor.diff:
      raise TypeError(f"{name}: decision variable {leaf!r} must be differentiable. Move parameters to the second argument")
  return _trace_problem(fn, inputs[0], inputs[1] if len(inputs) == 2 else None, name)


def _trace_problem(fn: Callable[..., ProblemSpec[Any]], vars: _Spec, params: _Spec | None, name: str | None) -> Problem[Any, Any]:
  problem_name = name or getattr(fn, "__name__", "problem")
  with pause_tracking_created(), trace_scope() as trace_tag:
    symbolic_vars = vars.symbols(diff=True, trace=trace_tag)
    var_exprs = vars.flatten_symbolic(symbolic_vars, f"{problem_name} variables")
    resolved_vars = vars.with_types(tuple(expr.type for expr in var_exprs))

    if params is not None:
      symbolic_params = params.symbols(diff=False, trace=trace_tag)
      param_exprs = params.flatten_symbolic(symbolic_params, f"{problem_name} parameters")
      resolved_params = params.with_types(tuple(expr.type for expr in param_exprs))
      with recording_prints() as prints:
        spec = _normalize_spec(fn(symbolic_vars, symbolic_params), vars)
      check_prints_reach(prints, _spec_exprs(spec, vars), f"problem {problem_name!r}")
      declared = {expr.id for expr in (*var_exprs, *param_exprs)}
      undeclared = [expr.name or f"%{expr.id}" for expr in collect_free_inputs(_spec_exprs(spec, vars)) if expr.id not in declared]
      if undeclared:
        if trace_tag is not None:
          raise ValueError(
            f"problem {problem_name!r} captures undeclared symbolic inputs: {undeclared} from an enclosing scope; "
            "pass them through the parameter argument"
          )
        raise ValueError(f"problem {problem_name!r} has undeclared symbolic inputs: {undeclared}")
      if trace_tag is not None:
        canonical_vars = vars.flatten_symbolic(vars.symbols(diff=True), f"{problem_name} variables")
        canonical_params = params.flatten_symbolic(params.symbols(diff=False), f"{problem_name} parameters")
        replacements = {
          **dict(zip(var_exprs, canonical_vars, strict=True)),
          **dict(zip(param_exprs, canonical_params, strict=True)),
        }
        spec = _substitute_spec(spec, vars, replacements)
        var_exprs, param_exprs = canonical_vars, canonical_params
      return Problem(problem_name, spec, resolved_vars, resolved_params, var_exprs, param_exprs)

    with recording_prints() as prints:
      spec = _normalize_spec(fn(symbolic_vars), vars)
    check_prints_reach(prints, _spec_exprs(spec, vars), f"problem {problem_name!r}")
    free = tuple(expr for expr in collect_free_inputs(_spec_exprs(spec, vars)) if expr.id not in {var.id for var in var_exprs})
    if any(expr.name is None for expr in free):
      raise ValueError(f"problem {problem_name!r} has unnamed inferred parameters")
    if overlap := [expr.name for expr in free if expr.name in vars.names]:
      raise ValueError(f"problem {problem_name!r} captures symbolic inputs matching variable names: {overlap}; declare a second parameter argument")
    inferred_params = flat_spec(
      cast(tuple[str, ...], tuple(expr.name for expr in free)),
      tuple(TensorType(expr.shape, expr.type.dtype, diff=False) for expr in free),
    )
    param_exprs = inferred_params.flatten_symbolic(inferred_params.symbols(diff=False), f"{problem_name} parameters")
    replacements = dict(zip(free, param_exprs, strict=True))
    if trace_tag is not None:
      canonical_vars = vars.flatten_symbolic(vars.symbols(diff=True), f"{problem_name} variables")
      replacements.update(zip(var_exprs, canonical_vars, strict=True))
      var_exprs = canonical_vars
    return Problem(problem_name, _substitute_spec(spec, vars, replacements), resolved_vars, inferred_params, var_exprs, param_exprs)
