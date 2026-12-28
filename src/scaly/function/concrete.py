"""Concrete expression graphs, numerical calls, and the dependency-light DerivSpec base for named expression-dialect graphs."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import cached_property
import hashlib
from typing import TYPE_CHECKING, Any, Callable, ClassVar, Literal, Mapping, Sequence, cast


from ..ir.expr import (
  Expr,
  ExprOp,
  check_prints_reach,
  linear_combination,
  pause_tracking_created,
  recording_prints,
  substitute_many,
  topo,
  trace_scope,
)
from ..ir.expr_spec import verify_expr
from ..ir.layout import LeafLayout, sparse_layout
from ..ir.match import _apply_lowering
from ..ir.types import DeviceSpec, Lowering, SparsityPattern, TensorType, dtypes
from .annotated import Layout
from .spec import NumericalArray, _Spec, _leaves, flat_spec, flat_parameters, inferred_outputs

if TYPE_CHECKING:
  from .annotated import _Dispatch, _NumericalCall, _SymbolicCall
  from ..ir.support import Support
  from ..ad.helpers import HelperKey
  from ..codegen.jit import CompiledFunction
  from ..solvers.model import SolverDescriptor
  from ..solvers.stats import SolverStats


def _jit():
  """The one sanctioned frontend->backend seam: calling a ``ConcreteFunction`` JIT-compiles it.

  Deferred so the frontend does not import the backend at module scope (see the import-layer table
  in ``docs/how_it_works/architecture.md``); every other use of the backend from here goes through it.
  """
  from ..codegen import jit

  return jit


def _input_hint_bindings(nodes: Sequence[Expr], inputs: Sequence[Expr]) -> dict[Expr, Expr]:
  """Keep a hint on an input use while binding it to the original declaration."""
  hinted = [node for node in nodes if node.op == ExprOp.INPUT and node.lowering != "auto" and node not in inputs]
  if not hinted:
    return {}
  declared = {expr.with_lowering("auto"): expr for expr in inputs}
  return {node: _apply_lowering(original, node.lowering) for node in hinted if (original := declared.get(node.with_lowering("auto"))) is not None}


@dataclass(frozen=True, slots=True)
class DerivSpec:
  """Base class for typed requests passed to ConcreteFunction.factory."""

  kind: ClassVar[str]
  of: str
  wrt: str

  @property
  def output_name(self) -> str:
    return f"{self.kind}_{self.of}_{self.wrt}"

  def build(self, inputs: Mapping[str, Expr], outputs: Mapping[str, Expr]) -> tuple[Expr, int | None]:
    raise NotImplementedError

  def _in(self, inputs: Mapping[str, Expr], name: str) -> Expr:
    if name not in inputs:
      raise ValueError(f"unknown factory input {name!r} in output {self}")
    return inputs[name]

  def _out(self, outputs: Mapping[str, Expr], name: str) -> Expr:
    if name not in outputs:
      raise ValueError(f"unknown factory output {name!r} in output {self}")
    return outputs[name]


Role = Literal["forward", "adjoint"]
"""What built a derived helper Function: a forward-mode or an adjoint call rule."""

type _JVP = tuple[ConcreteFunction[Any, Any], tuple[int, ...], tuple[int, ...]]
type _JVPMany = tuple[ConcreteFunction[Any, Any], tuple[int, ...], tuple[int, ...], tuple[int, ...]]
type _VmapAdjoint = tuple[ConcreteFunction[Any, Any], tuple[int, ...]]


@dataclass(frozen=True, eq=False)
class CustomRules:
  """Derivative rules a function carries in place of its body's derivative, set by ``sc.custom_derivative``.

  ``jvp`` takes the inputs and then one tangent per input, flat, and returns one tangent per
  output. ``bwd`` takes the residuals and then one cotangent per output and returns one cotangent
  per input. ``residuals`` are expressions over the function's own inputs; a call computes them
  with its outputs, as the results after them. ``sparsity`` holds the declared pattern of each
  output in each input, ``[output][input]``, or ``None`` for dense. ``tangent`` takes the residuals
  and then one tangent per input, flat, and returns one tangent per output; at most one of ``jvp``
  and ``tangent`` is set.
  ``forward_results`` maps each result to the index used for its tangent, with an empty tuple
  when every result uses its own index.
  """

  jvp: ConcreteFunction | None = None
  bwd: ConcreteFunction | None = None
  residuals: tuple[Expr, ...] = ()
  sparsity: tuple[tuple[SparsityPattern, ...], ...] | None = None
  tangent: ConcreteFunction | None = None
  forward_results: tuple[int, ...] = ()

  @cached_property
  def adjoint_key(self) -> tuple[str, ...]:
    """Keep naming independent of residual tangent sharing in reverse mode."""
    patterns = "" if self.sparsity is None else hashlib.sha1(repr(self.sparsity).encode()).hexdigest()[:10]
    names = (self.jvp.name if self.jvp else "", self.bwd.name if self.bwd else "", patterns)
    return (*names, self.tangent.name) if self.tangent else names

  @cached_property
  def key(self) -> tuple[str, ...]:
    """A deterministic identity for the names of forward helpers."""
    return (*self.adjoint_key, repr(self.forward_results)) if self.forward_results else self.adjoint_key

  def tangent_output(self, result: int) -> int:
    """Resolve a saved output to the index used for its tangent."""
    return self.forward_results[result] if result < len(self.forward_results) else result


@dataclass
class _Memo:
  """State computed from a ConcreteFunction and cached beside it, never part of its definition."""

  supports: dict[tuple[Support, ...], dict[Expr, Support]] = field(default_factory=dict)
  compiled: CompiledFunction | None = None
  derivatives: dict[tuple[str, DerivSpec], ConcreteFunction[Any, Any]] = field(default_factory=dict)
  maps: dict[int, ConcreteFunction[Any, Any]] = field(default_factory=dict)
  helpers: dict[HelperKey, ConcreteFunction[Any, Any] | _JVP | _JVPMany | _VmapAdjoint] = field(default_factory=dict)


@dataclass(frozen=True, eq=False, repr=False)
class ConcreteFunction[Parameters, Result]:
  """A named expression graph: named inputs, named outputs, and the computation between them.

  ``ConcreteFunction`` is the unit of composition, differentiation and compilation. Calling ``fn(inputs)``
  with ``Expr`` leaves puts one call node in a larger graph. Lowering may still inline a small
  callee when it expands a procedure into scalar code. ``fn.factory(...)`` derives a new
  ``ConcreteFunction`` carrying the requested derivatives. Calling ``fn(inputs)`` with array leaves lowers
  it, renders C, compiles and caches a shared library, and calls it through the pointer entry that
  every generated function shares.

  Each parameter takes one argument, including a tuple passed as a unit. Empty calls evaluate numerically; ``symbolic_call()`` embeds a zero-input graph.
  A single-output result is a bare leaf.

  Input and output names matter beyond display. Derivatives are requested by name, and the
  generated C symbols are built from them.

  A ConcreteFunction is immutable. Use ``@scaly.function(...)`` to build one from a Python body,
  or ``ConcreteFunction.build`` from expressions already in hand.
  """

  if TYPE_CHECKING:

    def _declarations(self) -> tuple[Parameters, Result]: ...

    __call__ = _Dispatch()
    symbolic_call = _SymbolicCall()
    numerical_call = _NumericalCall()

  name: str
  input_spec: _Spec
  inputs: tuple[Expr, ...]
  output_spec: _Spec
  outputs: tuple[Expr, ...]
  output_coloring_widths: tuple[int | None, ...]
  device: DeviceSpec
  descriptor: SolverDescriptor | None = None
  role: Role | None = None
  rules: CustomRules | None = None
  symbolic_only: bool = False
  _memo: _Memo = field(init=False, repr=False, default_factory=_Memo)

  @classmethod
  def build(
    cls,
    name: str,
    input_spec: _Spec,
    inputs: Sequence[Expr],
    output_spec: _Spec,
    outputs: Sequence[Expr],
    *,
    output_coloring_widths: Sequence[int | None] | None = None,
    device: DeviceSpec | str | None = None,
    descriptor: SolverDescriptor | None = None,
    role: Role | None = None,
    symbolic_only: bool = False,
  ) -> ConcreteFunction[Any, Any]:
    """Build a function from a signature and the expressions at its leaves.

    ``inputs`` are the ``INPUT`` expressions of ``input_spec``'s leaves and ``outputs`` the
    expressions of ``output_spec``'s leaves, both in flat leaf order. Every input the outputs
    depend on must be among ``inputs``.
    """
    return cls(
      name,
      input_spec,
      tuple(inputs),
      output_spec,
      tuple(outputs),
      tuple(output_coloring_widths) if output_coloring_widths is not None else (None,) * len(outputs),
      DeviceSpec.parse(device),
      descriptor,
      role,
      symbolic_only=symbolic_only,
    )

  @classmethod
  def _trace(
    cls,
    name: str,
    fn: Callable[..., Any],
    inputs: _Spec,
    outputs: _Spec | None,
    output_name: str | None = None,
    output_layout: Literal["csr"] | None = None,
    symbolic_only: bool = False,
  ) -> ConcreteFunction[Any, Any]:
    with pause_tracking_created(), trace_scope() as trace_tag:
      symbolic_inputs = inputs.symbols(trace=trace_tag)
      input_exprs = inputs.flatten_symbolic(symbolic_inputs, f"{name} inputs")
      with recording_prints() as prints:
        symbolic_outputs = fn(*cast(tuple[Any, ...], symbolic_inputs))
      if outputs is None:
        outputs = inferred_outputs(symbolic_outputs, output_name or name, output_layout)
      elif outputs.is_variadic:
        outputs = outputs.materialize(symbolic_outputs, f"{name} outputs")
      try:
        output_exprs = outputs.flatten_symbolic(symbolic_outputs, f"{name} outputs")
      except ValueError as exc:
        raise TypeError(str(exc)) from exc
      nodes = topo(output_exprs)
      hints = _input_hint_bindings(nodes, input_exprs)
      declared = set(input_exprs) | hints.keys()
      missing = [e.name or f"%{e.id}" for e in nodes if e.op == ExprOp.INPUT and e not in declared]
      if missing:
        if trace_tag is not None:
          raise ValueError(
            f"function {name!r} captures undeclared symbolic inputs: {missing} from an enclosing scope; "
            "pass them as arguments or use an inline callable in sc.cond, sc.scan or sc.while_loop"
          )
        raise ValueError(f"function {name!r} has undeclared symbolic inputs: {missing}")
      if hints:
        output_exprs = substitute_many(output_exprs, hints)
      if trace_tag is not None:
        canonical_inputs = inputs.flatten_symbolic(inputs.symbols(), f"{name} inputs")
        output_exprs = substitute_many(output_exprs, dict(zip(input_exprs, canonical_inputs, strict=True)))
      else:
        canonical_inputs = input_exprs
      check_prints_reach(prints, output_exprs, f"function {name!r}")
      output_types = outputs.resolved(tuple(expr.type for expr in output_exprs))
      return cls.build(name, inputs, canonical_inputs, outputs.with_types(output_types), output_exprs, symbolic_only=symbolic_only)

  @classmethod
  def _from_exprs(
    cls,
    name: str,
    inputs: Sequence[Expr],
    outputs: Sequence[Expr],
    input_names: Sequence[str],
    output_names: Sequence[str],
    output_coloring_widths: Sequence[int | None] | None = None,
    role: Role | None = None,
    *,
    input_layouts: tuple[LeafLayout, ...] | None = None,
    output_layouts: tuple[LeafLayout, ...] | None = None,
    symbolic_only: bool = False,
  ) -> ConcreteFunction[Any, Any]:
    if role is not None:
      if input_layouts is None:
        input_layouts = tuple(sparse_layout(expr.type.pattern, "csr") if expr.type.pattern is not None else None for expr in inputs)
      if output_layouts is None:
        output_layouts = tuple(sparse_layout(expr.type.pattern, "csr") if expr.type.pattern is not None else None for expr in outputs)
    input_spec = flat_parameters(tuple(input_names), tuple(expr.type for expr in inputs), layouts=input_layouts)
    output_spec = flat_spec(tuple(output_names), tuple(expr.type for expr in outputs), layouts=output_layouts)
    return cls.build(
      name,
      input_spec,
      inputs,
      output_spec,
      outputs,
      output_coloring_widths=output_coloring_widths,
      role=role,
      symbolic_only=symbolic_only,
    )

  def __post_init__(self) -> None:
    name = self.name
    if not all(isinstance(part, tuple) for part in (self.inputs, self.outputs, self.output_coloring_widths)):
      raise TypeError(f"function {name!r}: construct ConcreteFunction through ConcreteFunction.build")
    non_inputs = [expr.name or f"%{expr.id}" for expr in self.inputs if expr.op != ExprOp.INPUT]
    if non_inputs:
      raise ValueError(f"function {name!r} declares non-input expressions as inputs: {non_inputs}")
    if hints := _input_hint_bindings(self.nodes, self.inputs):
      results = substitute_many(self.results, hints)
      output_count = len(self.outputs)
      object.__setattr__(self, "outputs", results[:output_count])
      if self.rules is not None:
        object.__setattr__(self, "rules", replace(self.rules, residuals=results[output_count:]))
      self.__dict__.pop("nodes")
    verify_expr((*self.inputs, *self.results))
    for expr in (*self.inputs, *self.results):
      if expr.type.dtype not in dtypes.all():
        raise ValueError(f"function {name!r} cannot lower dtype {expr.type.dtype} (input/output '{expr.name or '<?>'}').")

    def layout(types: Sequence[TensorType]) -> list[tuple[Any, ...]]:
      return [(type_.shape, type_.dtype, type_.pattern) for type_ in types]

    if layout(self.input_spec.types) != layout([expr.type for expr in self.inputs]):
      raise ValueError(f"function {name!r}: input spec {self.input_spec.names} does not match the input expressions")
    if layout(self.output_spec.types) != layout([expr.type for expr in self.outputs]):
      raise ValueError(f"function {name!r}: output spec {self.output_spec.names} does not match the output expressions")
    if len(self.output_coloring_widths) != len(self.outputs):
      raise ValueError(f"expected {len(self.outputs)} output coloring widths, got {len(self.output_coloring_widths)}")
    if len(set(self.input_names)) != len(self.input_names):
      raise ValueError(f"duplicate input names in {self.input_names}")
    if len(set(self.output_names)) != len(self.output_names):
      raise ValueError(f"duplicate output names in {self.output_names}")
    declared = {e.id for e in self.inputs}
    missing = [e.name or f"%{e.id}" for e in self.nodes if e.op == ExprOp.INPUT and e.id not in declared]
    if missing:
      raise ValueError(f"function {name!r} has undeclared symbolic inputs: {missing}")

  def __repr__(self) -> str:
    return f"ConcreteFunction({self.name!r}, {self.input_names}->{self.output_names})"

  @property
  def input_names(self) -> tuple[str, ...]:
    """The input leaf names in C-signature order."""
    return self.input_spec.names

  @property
  def output_names(self) -> tuple[str, ...]:
    """The output leaf names in C-signature order."""
    return self.output_spec.names

  def _replace(self, **changes: Any) -> ConcreteFunction[Any, Any]:
    """The one copy path: a validated copy with ``changes`` applied and no compiled or derived state."""
    return replace(self, **changes)

  def with_device(self, device: DeviceSpec | str) -> ConcreteFunction[Any, Any]:
    """Return a copy of this ConcreteFunction placed on ``device``."""
    if self.symbolic_only:
      raise TypeError(f"{self.name}: symbolic-only function cannot be compiled standalone; call it inside a @sc.function")
    return self._replace(device=DeviceSpec.parse(device))

  def input_map(self) -> dict[str, Expr]:
    """The symbolic input leaves keyed by their declared names, in declaration order."""
    return dict(zip(self.input_names, self.inputs, strict=True))

  def output_map(self) -> dict[str, Expr]:
    """The output expressions keyed by their declared names, in declaration order."""
    return dict(zip(self.output_names, self.outputs, strict=True))

  @property
  def results(self) -> tuple[Expr, ...]:
    """Everything one call computes: the outputs, then the residuals of a custom reverse rule."""
    return self.outputs if self.rules is None else (*self.outputs, *self.rules.residuals)

  @property
  def result_names(self) -> tuple[str, ...]:
    """The output names, then the first of ``res:0``, ``res:1``, ... that no output takes, one per residual."""
    free = [name for name in (f"res:{k}" for k in range(len(self.results))) if name not in self.output_names]
    return (*self.output_names, *free[: len(self.results) - len(self.outputs)])

  @cached_property
  def nodes(self) -> tuple[Expr, ...]:
    """Every expression node the results reach, each after its operands."""
    return tuple(topo(self.results))

  @property
  def input_shapes(self) -> tuple[tuple[int, ...], ...]:
    """The input leaf shapes in C-signature order."""
    return tuple(expr.shape for expr in self.inputs)

  @property
  def output_shapes(self) -> tuple[tuple[int, ...], ...]:
    """The output leaf shapes in C-signature order."""
    return tuple(expr.shape for expr in self.outputs)

  if not TYPE_CHECKING:

    def __call__(self, *args: Any) -> Any:
      """Call one argument per parameter, dispatching on symbolic or numerical leaves.

      An empty call evaluates numerically unless the function is symbolic-only. Use ``symbolic_call()`` to embed a zero-input call.
      """
      if self.symbolic_only:
        return self._symbolic(args)
      return self._evaluate(args)

    def symbolic_call(self, *args: Any) -> Any:
      """Embed a call using one symbolic argument per declared parameter."""
      return self._symbolic(args)

    def numerical_call(self, *args: Any) -> Any:
      """Compile and evaluate one numerical argument per declared parameter."""
      if self.symbolic_only:
        raise TypeError(f"{self.name}: symbolic-only function cannot be called numerically; call it inside a @sc.function")
      return self._evaluate(args, numerical=True)

  def _symbolic(self, args: tuple[Any, ...]) -> Any:
    actuals = self.input_spec.flatten_symbolic(args, f"{self.name}.symbolic_call")
    return self.output_spec.unflatten(self._call(actuals)[: len(self.outputs)])

  def _call(self, actuals: Sequence[Expr]) -> tuple[Expr, ...]:
    """One ``CALL`` node per result, all of one invocation."""
    actual_diff = any(arg.type.diff for arg in actuals)
    return tuple(
      Expr(ExprOp.CALL, tuple(actuals), replace(out.type, diff=out.type.diff and actual_diff), attrs={"callee": self, "output": i})
      for i, out in enumerate(self.results)
    )

  def _evaluate(self, args: tuple[Any, ...], *, flat: bool = False, numerical: bool = False) -> Any:
    if not numerical:
      leaves = _leaves(args)
      symbolic = sum(isinstance(leaf, Expr) for leaf in leaves)
      if symbolic:
        if symbolic == len(leaves):
          return self._symbolic(self.input_spec.unflatten(args) if flat else args)
        raise TypeError(f"{self.name}: inputs mix Expr and numerical leaves; wrap numerical constants in scaly.const for a symbolic call")
    what = f"{self.name}.numerical_call"
    buffers = self.input_spec._numerical_values(args, what) if flat else self.input_spec.flatten_numerical(args, what)
    return self.output_spec.unflatten(tuple(self._compile()._run_prepared(buffers)))

  def compile(self) -> None:
    """Compile ahead of the first numerical call, or reuse the cached library."""
    if self.symbolic_only:
      raise TypeError(f"{self.name}: symbolic-only function cannot be compiled standalone; call it inside a @sc.function")
    self._compile()

  def _compile(self) -> CompiledFunction:
    """Lazily JIT-compile this function and cache the handle."""
    if self._memo.compiled is None:
      self._memo.compiled = _jit().CompiledFunction(self)
    return self._memo.compiled

  def _flat_numerical_call(self, *args: Any) -> tuple[NumericalArray, ...]:
    """Evaluate from flat leaves and return flat leaves, without the declared nesting.

    Nothing outside ``function/`` should reach for it; a caller holding flat leaves has
    ``input_spec.unflatten`` to restore the declared nesting.
    """
    return tuple(self._compile().run(list(args)))

  def recompile(self) -> None:
    """Drop the compiled handle so the next numerical call uses another cache path."""
    if self.symbolic_only:
      raise TypeError(f"{self.name}: symbolic-only function cannot be compiled standalone; call it inside a @sc.function")
    jit = _jit()
    self._memo.compiled = None
    jit.invalidate_cache(self)

  def solver_stats(self, name: str | None = None) -> SolverStats:
    """Return the latest stats for a solver reached by this compiled function."""
    if self.symbolic_only:
      raise TypeError(f"{self.name}: symbolic-only function has no standalone solver statistics")
    jit = _jit()
    if self._memo.compiled is None:
      raise jit.JitError(f"function {self.name!r} has not been compiled or run")
    return self._memo.compiled.solver_stats(name)

  @cached_property
  def _effective_lowering(self) -> Lowering:
    """The hint that selects this ConcreteFunction's procedure: ``block`` or ``opaque`` anywhere wins, then ``scalar``, else ``auto``."""
    hints = {n.lowering for n in (*self.inputs, *self.nodes)}
    return "block" if hints & {"block", "opaque"} else "scalar" if "scalar" in hints else "auto"

  def _inherit_lowering(self, derived: Expr, lowering: Lowering | None = None) -> Expr:
    """Apply this ConcreteFunction's effective lowering policy to a derived expression."""
    policy = self._effective_lowering if lowering is None else lowering
    return _apply_lowering(derived, policy)

  def factory(
    self, name: str, inputs: Sequence[str], outputs: Sequence[str | DerivSpec], aux: Mapping[str, Sequence[str]] | None = None
  ) -> ConcreteFunction:
    """Build a new ``ConcreteFunction`` whose outputs mix this function's outputs and derivatives of them.

    Args:
      name: the new function's name, which also names its generated C symbols.
      inputs: the input names, in order. Besides the declared inputs, ``"fwd:<input>"`` names the
        seed of a forward derivative and ``"lam:<output>"`` the weight of an adjoint or of an
        ``aux`` combination.
      outputs: output names and ``DerivSpec`` requests such as ``Grad("cost", "x")``. A request's
        output is named ``{kind}_{of}_{wrt}``.
      aux: extra outputs usable by name in ``outputs`` and in requests. Each maps a new name to a
        list of output names and stands for their sum weighted by the matching ``"lam:<output>"``
        inputs, as in a Lagrangian.

    Returns:
      A ``ConcreteFunction`` with the selected inputs and the requested outputs.

    Raises:
      ValueError: if a name in ``inputs``, ``outputs`` or ``aux`` is unknown, or an ``aux`` name
        shadows an output.
    """
    in_expr = self.input_map()
    # A function with rules differentiates through a call of itself, which is where AD reads them.
    out_expr = dict(zip(self.output_names, self._call(self.inputs) if self.rules else self.outputs))
    aux = aux or {}

    duals: dict[str, Expr] = {}
    for out_name, out in out_expr.items():
      duals[out_name] = Expr(ExprOp.INPUT, type=out.type, name=f"lam:{out_name}")
    seeds: dict[str, Expr] = {}
    for in_name, inp in in_expr.items():
      seeds[in_name] = Expr(ExprOp.INPUT, type=inp.type, name=f"fwd:{in_name}")

    all_inputs = dict(in_expr)
    all_inputs.update({f"lam:{k}": v for k, v in duals.items()})
    all_inputs.update({f"fwd:{k}": v for k, v in seeds.items()})
    input_layouts = dict(zip(self.input_names, self.input_spec.layouts, strict=True))
    output_layouts = dict(zip(self.output_names, self.output_spec.layouts, strict=True))
    layouts = {**input_layouts, **{f"fwd:{k}": v for k, v in input_layouts.items()}, **{f"lam:{k}": v for k, v in output_layouts.items()}}
    all_outputs = dict(out_expr)
    for aux_name, names in aux.items():
      if aux_name in out_expr:
        raise ValueError(f"factory aux output {aux_name!r} shadows an existing output")
      unknown = [n for n in names if n not in out_expr]
      if unknown:
        raise ValueError(f"unknown factory aux outputs for {aux_name!r}: {unknown}")
      all_outputs[aux_name] = linear_combination(out_expr, duals, list(names))

    unknown_inputs = [s for s in inputs if s not in all_inputs]
    if unknown_inputs:
      raise ValueError(f"unknown factory inputs: {unknown_inputs}")
    ret_inputs = [all_inputs[s] for s in inputs]
    ret_outputs: list[Expr] = []
    ret_output_names: list[str] = []
    ret_coloring_widths: list[int | None] = []
    ret_layouts: list[LeafLayout] = []
    for spec in outputs:
      if isinstance(spec, str):
        if spec not in all_outputs:
          raise ValueError(f"unknown factory output {spec!r}")
        output, output_name, coloring_width = all_outputs[spec], spec, None
      else:
        output, coloring_width = spec.build(all_inputs, all_outputs)
        output_name = spec.output_name
      ret_outputs.append(output)
      ret_output_names.append(output_name)
      ret_coloring_widths.append(coloring_width)
      layout = output_layouts.get(spec) if isinstance(spec, str) else None
      if not isinstance(spec, str):
        if spec.kind == "fwd":
          layout = output_layouts.get(spec.of)
        elif spec.kind in {"adj", "grad"}:
          layout = input_layouts.get(spec.wrt)
        elif output.type.pattern is not None:
          declared = cast(Any, spec).layout
          layout = sparse_layout(output.type.pattern, declared.order if isinstance(declared, Layout) else declared)
      ret_layouts.append(layout)
    return ConcreteFunction._from_exprs(
      name,
      ret_inputs,
      ret_outputs,
      inputs,
      ret_output_names,
      output_coloring_widths=ret_coloring_widths,
      input_layouts=tuple(layouts[key] for key in inputs),
      output_layouts=tuple(ret_layouts),
      symbolic_only=self.symbolic_only,
    )
