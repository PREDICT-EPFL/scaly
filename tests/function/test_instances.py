"""Shape template bindings, concrete graph identity, and lifted derivative instances."""

from __future__ import annotations

import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError
from functools import wraps
from pathlib import Path
from threading import Event
from typing import Annotated, Any, NamedTuple, Protocol

import numpy as np
import pytest
from scipy import sparse

import scaly as sc
from scaly.function.concrete import ConcreteFunction
from scaly.codegen import render_c_module, render_c_source
from scaly.function.model import Function
from scaly.function.spec import NumericalArray


def test_warm_numeric_calls_skip_binding_and_keep_fresh_results(monkeypatch) -> None:
  class Pair(NamedTuple):
    a: np.ndarray
    b: np.ndarray

  @sc.function(bare=True)
  def bare(pair):
    return pair._replace(a=pair.a + pair.b)

  fixed = sc.Function.build(lambda pair: sc.tup(pair[0] + pair[1], pair[1]), (sc.Tup[sc.Vector2d, sc.Vector2d],))
  sample = Pair(np.arange(2.0), np.arange(2.0) + 2)
  functions = (bare, fixed, fixed.with_device("host"))
  for function in functions:
    np.testing.assert_array_equal(function(sample if function is bare else tuple(sample))[0], sample.a + sample.b)
  concrete = fixed.instantiate()
  concrete.recompile()
  np.testing.assert_array_equal(fixed(tuple(sample))[0], sample.a + sample.b)

  original = Function._bind

  def bind(function, *args, **kwargs):
    if function is not bare:
      pytest.fail("fixed numerical call built a type skeleton")
    return original(function, *args, **kwargs)

  monkeypatch.setattr(Function, "_bind", bind)

  def evaluate(i: int):
    value = Pair(sample.a + i, sample.b)
    for function in functions:
      result = function(value if function is bare else tuple(value))
      np.testing.assert_array_equal(result[0], value.a + value.b)
      result[0].fill(-1)
      result[1].fill(-1)
    np.testing.assert_array_equal(value.b, [2, 3])

  with ThreadPoolExecutor(max_workers=4) as pool:
    list(pool.map(evaluate, range(16)))


def test_bare_record_preserves_custom_constructor_on_repeated_calls() -> None:
  class Box(NamedTuple):
    value: np.ndarray

  class OffsetBox(Box):
    def __new__(cls, value):
      return Box.__new__(cls, value + 1 if isinstance(value, np.ndarray) else value)

  class OffsetRecord(tuple):
    _fields = Box._fields
    _asdict = Box._asdict
    _make = Box._make
    value = property(lambda self: self[0])

    def __new__(cls, value):
      return tuple.__new__(cls, (value + 1 if isinstance(value, np.ndarray) else value,))

  @sc.function(bare=True)
  def get(box):
    return box.value

  for box in (OffsetBox, OffsetRecord):
    value = box(np.arange(2.0))
    for _ in range(2):
      np.testing.assert_array_equal(get(value), value.value + 1)


def test_bare_named_tuple_keeps_a_replaced_constructor(monkeypatch) -> None:
  class Box(NamedTuple):
    value: np.ndarray

  @sc.function(bare=True)
  def get(box):
    return box.value

  x = np.arange(2.0)
  original = Box.__new__

  def offset(cls, value):
    return original(cls, value + 1 if type(value) is np.ndarray else value)

  monkeypatch.setattr(Box, "__new__", staticmethod(offset))
  box = Box(x)
  for _ in range(2):
    np.testing.assert_array_equal(get(box), x + 2)


def test_bare_named_tuple_keeps_a_wrapped_constructor(monkeypatch) -> None:
  class Box(NamedTuple):
    value: np.ndarray

  @sc.function(bare=True)
  def get(box):
    return box.value

  original = Box.__new__

  @wraps(original)
  def scale(cls, value):
    return original(cls, value * 10 if type(value) is np.ndarray else value)

  monkeypatch.setattr(Box, "__new__", staticmethod(scale))
  box = Box(np.ones(2))
  for _ in range(3):
    np.testing.assert_array_equal(get(box), [100, 100])


def test_warm_numeric_record_constructor_can_return_none(capfd) -> None:
  class Result(NamedTuple):
    value: Any

  class DiscardNumeric(Result):
    def __new__(cls, value):
      if isinstance(value, np.ndarray):
        return None
      return Result.__new__(cls, value)

  @sc.function(bare=True)
  def discard(x):
    return DiscardNumeric(sc.print("native evaluation {}", x))

  x = np.array(1.0)
  assert discard(x) is None
  assert capfd.readouterr().out.count("native evaluation") == 1
  instance = discard._resolve((x,), discard.name)
  for evaluate in (discard, discard.numerical_call, instance, instance.numerical_call):
    assert evaluate(x) is None
    assert capfd.readouterr().out.count("native evaluation") == 1


def test_warm_bare_call_during_a_concurrent_binding() -> None:
  @sc.function(bare=True)
  def twice(x):
    return x + x

  x = np.arange(2.0)
  twice(x)
  start, done = Event(), Event()

  def bind_new_shape() -> None:
    assert start.wait(5)
    try:
      twice.symbolic_call(sc.sym("second", 3))
    finally:
      done.set()

  def pause(frame, event, called) -> None:
    # Pause at the concrete call, or at the former dictionary lookup if it comes back.
    if (frame.f_code.co_name == "_try_numerical" and event == "c_call" and called is next) or (
      frame.f_code.co_name == "_evaluate" and event == "call" and isinstance(frame.f_locals["self"], ConcreteFunction)
    ):
      start.set()
      assert done.wait(5)

  with ThreadPoolExecutor(max_workers=1) as pool:
    binding = pool.submit(bind_new_shape)
    previous = sys.getprofile()
    sys.setprofile(pause)
    try:
      np.testing.assert_array_equal(twice(x), 2 * x)
    finally:
      sys.setprofile(previous)
      start.set()
    binding.result()
  assert len(twice.instances) == 2


def test_shape_bindings_trace_once_and_share_symbolic_and_numerical_instances() -> None:
  traces = []

  @sc.function
  def cost(x: sc.Expr[np.ndarray], p: sc.Scalar64) -> sc.Scalar64:
    traces.append(x.shape)
    return (x * x).sum() * p

  assert not cost.instances
  first = cost.instantiate((3, ()))
  np.testing.assert_array_equal(cost(np.arange(3.0), np.array(2.0)), 10.0)
  assert cost.symbolic_call(sc.sym("actual", 3), sc.const(2.0)).attrs["callee"] is first
  assert cost.instantiate((sc.TensorType((3,)), sc.TensorType(()))) is first
  assert traces == [(3,)]
  second = cost.instantiate((4, ()))
  assert first is not second and first.name != second.name
  assert "__" not in first.name
  assert traces == [(3,), (4,)]
  with pytest.raises(TypeError, match="shape holes"):
    cost.instantiate()
  with pytest.raises(TypeError, match="contradicts"):
    cost.instantiate((3, 1))
  with pytest.raises(ValueError, match="expected shape"):
    cost(np.ones(3), np.ones(1))


def test_fixed_declarations_keep_names_and_fail_at_the_decorator() -> None:
  @sc.function("fixed")
  def fixed(x: sc.Vector2d) -> Annotated[sc.Vector2d, "y"]:
    return x * x

  assert fixed.instantiate().name == "fixed"
  assert fixed.instantiate() is fixed.instantiate((2,))
  with pytest.raises(TypeError, match="expected shape"):
    sc.Function.build(lambda x: x, (Annotated[sc.Vector2d, "x"],), outputs=Annotated[sc.Vector3d, "y"])


def test_functions_are_frozen_and_fully_declared_ones_trace_where_defined() -> None:
  traces = []

  @sc.function("frozen")
  def frozen(x: sc.Vector3d) -> Annotated[sc.Vector3d, "y"]:
    traces.append(x.shape)
    return x.sin()

  derived, mapped = sc.jacobian(frozen), sc.vmap(frozen, 4)
  assert traces == [(3,)] and len(derived.instances) == 1 and len(mapped.instances) == 1
  for function in (frozen, derived, mapped):
    with pytest.raises(FrozenInstanceError):
      function.name = "renamed"  # ty: ignore[invalid-assignment]
  instance = frozen.instantiate()
  wrapped = Function._from_instance(instance)
  assert wrapped.instantiate() is instance and wrapped.instances == {instance.input_spec.types: instance}
  assert traces == [(3,)]


def test_bare_structure_is_part_of_the_binding_and_name() -> None:
  @sc.function(bare=True)
  def first(value):
    return value[0] if isinstance(value, tuple) else value

  flat = first.symbolic_call(sc.sym("flat", 2)).attrs["callee"]
  nested = first.symbolic_call((sc.sym("nested", 2),)).attrs["callee"]
  assert flat is not nested and flat.name != nested.name
  np.testing.assert_array_equal(first(np.arange(2.0)), np.arange(2.0))
  assert len(first.instances) == 2
  with pytest.raises(TypeError, match="bare function leaves"):
    first([1.0, 2.0])
  with pytest.raises(TypeError, match="call it instead"):
    first.instantiate((2,))
  values = np.arange(2, dtype=np.int32)
  result = first(values)
  assert result.dtype == np.int32
  np.testing.assert_array_equal(result, values)
  symbolic = first.symbolic_call(sc.sym("integer", 2, dtype=sc.dtypes.int32, diff=False))
  assert symbolic.type.dtype == sc.dtypes.int32
  assert symbolic.attrs["callee"] is not flat and len(first.instances) == 3
  assert first(False).dtype == np.bool_


def test_specializations_generate_distinct_procedures() -> None:
  @sc.function
  def square(x: sc.Expr[np.ndarray]) -> Annotated[sc.AnyTensor, "y"]:
    return x * x

  @sc.function
  def host(x: sc.Vector5d) -> Annotated[sc.Scalar64, "y"]:
    return square(x[:2]).sum() + square(x[2:]).sum()

  source = render_c_source(host, vector_width=1)
  assert all(instance.name in source for instance in square.instances.values())
  np.testing.assert_array_equal(host(np.arange(5.0)), 30.0)
  with pytest.raises(TypeError, match="shape holes"):
    render_c_module(square)


def test_duplicate_generated_identifiers_keep_distinct_calls() -> None:
  @sc.function("same")
  def left(x: sc.Vector2d) -> Annotated[sc.Vector2d, "y"]:
    return x * x

  @sc.function("same")
  def right(x: sc.Vector2d) -> Annotated[sc.Vector2d, "y"]:
    return x + 2.0

  @sc.function
  def host(x: sc.Vector2d) -> Annotated[sc.Vector2d, "y"]:
    return left(x) + right(x)

  np.testing.assert_array_equal(host(np.array([2.0, 3.0])), [8.0, 14.0])


type _Parameters = sc.Dual[tuple[sc.Expr], tuple[np.ndarray]]


class _Derivative(Protocol):
  def __call__(
    self, fn: sc.Function[sc.Dual[tuple[sc.Expr], tuple[np.ndarray]], sc.Dual[sc.Expr, np.ndarray]], /, *, name: str | None = None
  ) -> sc.Function[_Parameters, sc.Expr[np.ndarray]] | sc.Function[_Parameters, sc.Expr[NumericalArray]]: ...


_DERIVATIVES: tuple[_Derivative, ...] = (sc.gradient, sc.jacobian, sc.hessian, sc.sparse_jacobian, sc.sparse_hessian)


@pytest.mark.parametrize("operation", _DERIVATIVES)
def test_unseeded_derivatives_bind_and_keep_declared_output_names(operation: _Derivative) -> None:
  @sc.function
  def cost(x: sc.Expr[np.ndarray]) -> Annotated[sc.Scalar64, "f"]:
    return (x * x).sum()

  derivative = operation(cost, name="derived")
  two = derivative.instantiate((2,))
  three = derivative.instantiate((3,))
  assert two.name != three.name
  assert derivative.outputs is not None
  assert two.output_names == derivative.outputs.names
  assert operation(cost, name="derived").instantiate((2,)) is two
  assert operation(cost).instantiate((2,)).input_spec.types == cost.instantiate((2,)).input_spec.types
  values = derivative(np.array([2.0, 3.0]))
  values = sparse.coo_array(values).toarray() if operation in (sc.sparse_jacobian, sc.sparse_hessian) else values
  assert isinstance(values, np.ndarray)
  assert np.all(np.isfinite(values))
  if operation is sc.gradient:
    second = sc.jacobian(sc.gradient(cost, name="derived"), "grad_f_x", "x")
    np.testing.assert_array_equal(second(np.array([2.0, 3.0])), 2.0 * np.eye(2))


def test_seeded_derivative_defaults_preserve_whole_leaf_types() -> None:
  @sc.function
  def square(x: Annotated[sc.DenseTensor, sc.TensorType((2,), diff=False)]) -> Annotated[sc.AnyTensor, "y"]:
    return x * x

  forward = sc.forward(square)
  adjoint = sc.adjoint(square)
  assert sc.forward(square).instantiate() is forward.instantiate()
  assert sc.adjoint(square).instantiate() is adjoint.instantiate()
  assert forward.instantiate().input_spec.types[-1] == square.instantiate().input_spec.types[0]
  assert adjoint.instantiate().input_spec.types[-1] == square.instantiate().output_spec.types[0]
  np.testing.assert_array_equal(forward(np.array([2.0, 3.0]), np.ones(2)), [4.0, 6.0])


def test_seeded_templates_and_lagrangian_multiplier_structure() -> None:
  @sc.function
  def problem(x: sc.Expr[np.ndarray]) -> sc.Tup[Annotated[sc.Scalar64, "f"], Annotated[sc.AnyTensor, "g"]]:
    return sc.tup((x * x).sum(), x * x * x)

  x = np.array([2.0, 3.0])
  np.testing.assert_array_equal(sc.forward(problem, "g", "x")(x, np.ones(2)), 3.0 * x * x)
  np.testing.assert_array_equal(sc.adjoint(problem, "g", "x")(x, np.ones(2)), 3.0 * x * x)
  for operation in (sc.lagrangian_hessian, sc.sparse_lagrangian_hessian):
    derivative = operation(problem, "x")
    result = derivative(x, (np.array(2.0), np.array([1.0, 2.0])))
    expected = np.diag(4.0 + 6.0 * np.array([1.0, 2.0]) * x)
    np.testing.assert_array_equal(sparse.coo_array(result).toarray(), expected)
    with pytest.raises(ValueError, match="seed or argument types"):
      derivative(x, (np.array(2.0), np.ones(3)))


def test_template_cache_hit_in_another_process(tmp_path: Path) -> None:
  script = tmp_path / "template.py"
  script.write_text(
    "import sys\nimport numpy as np\nimport scaly as sc\nfrom scaly.codegen import jit\n"
    'import numpy as np\nfrom typing import Annotated\n@sc.function\ndef square(x: sc.Expr[np.ndarray]) -> Annotated[sc.AnyTensor, "y"]:\n  return x * x\n'
    'if len(sys.argv) > 1:\n  original = jit.subprocess.run\n  def refuse(command, **kwargs):\n    if "-shared" in command or "-dynamiclib" in command:\n      raise AssertionError("unexpected compilation")\n    return original(command, **kwargs)\n  jit.subprocess.run = refuse\n'
    "np.testing.assert_array_equal(square(np.arange(3.0)), [0.0, 1.0, 4.0])\n"
    "print(square.instantiate((3,))._compile().cache_key)\n"
  )
  env = {**os.environ, "SCALY_CACHE_DIR": str(tmp_path / "cache")}
  first = subprocess.run([sys.executable, str(script)], env=env, capture_output=True, text=True, check=True)
  second = subprocess.run([sys.executable, str(script), "cached"], env=env, capture_output=True, text=True, check=True)
  assert first.stdout == second.stdout

  cold = subprocess.run(
    [sys.executable, str(script), "cached"], env={**env, "SCALY_CACHE_DIR": str(tmp_path / "cold")}, capture_output=True, text=True
  )
  assert cold.returncode != 0 and "unexpected compilation" in cold.stderr


@pytest.mark.parametrize("template_first", [False, True])
def test_derivative_names_do_not_depend_on_concrete_or_template_call_history(template_first) -> None:
  @sc.function
  def cost(x: sc.Expr[np.ndarray]) -> Annotated[sc.Scalar64, "f"]:
    return (x * x).sum()

  concrete = cost.instantiate((2,))
  if template_first:
    template = sc.gradient(cost, name="derived").instantiate((2,))
    fixed = sc.gradient(concrete, name="derived").instantiate()
  else:
    fixed = sc.gradient(concrete, name="derived").instantiate()
    template = sc.gradient(cost, name="derived").instantiate((2,))
  assert fixed.name == "derived"
  assert template.name.startswith("derived_2_t")
  assert fixed is not template


def test_bare_zero_parameter_body_is_fully_declared() -> None:
  traces = []

  @sc.function(bare=True)
  def zero() -> sc.Expr:
    traces.append(None)
    return sc.const(2.0)

  assert traces == [None]
  instance = zero.instantiate()
  assert instance.name == "zero"
  assert list(zero.instances.values()) == [instance]
  assert zero() == np.array(2.0)
  assert zero.symbolic_call().attrs["callee"] is instance
  assert traces == [None]

  with pytest.raises(ZeroDivisionError):

    @sc.function(bare=True)
    def broken() -> sc.Expr:
      raise ZeroDivisionError


def test_bare_variadic_body_stays_bare() -> None:
  @sc.function(bare=True)
  def total(*xs: sc.Expr) -> sc.Expr:
    return sc.const(0.0) if not xs else xs[0] + xs[-1]

  assert total.inputs is None and not total.instances
  np.testing.assert_array_equal(total(np.ones(2), np.ones(2)), 2.0 * np.ones(2))  # ty: ignore[no-matching-overload]
  assert total.symbolic_call().attrs["callee"].name.startswith("total_t")

  @sc.function(bare=True)
  def scaled(*, gain: float = 2.0) -> sc.Expr:
    return sc.const(gain)

  assert scaled.inputs is None and not scaled.instances


def test_concrete_symbolic_call_checks_dtype() -> None:
  @sc.function
  def identity(x: sc.Vector2d) -> Annotated[sc.Vector2d, "y"]:
    return x

  with pytest.raises(ValueError, match="expected dtype"):
    identity.instantiate().symbolic_call(sc.sym("integer", 2, dtype=sc.dtypes.int64, diff=False))


def test_numerical_call_accepts_same_kind_casts_only() -> None:
  @sc.function
  def twice(x: sc.Vector2d) -> Annotated[sc.Vector2d, "y"]:
    return 2 * x

  np.testing.assert_array_equal(twice(np.arange(2)), [0.0, 2.0])
  np.testing.assert_array_equal(twice(np.array([True, False])), [2.0, 0.0])
  for bad in [np.array([1 + 1j, 2]), np.array(["1", "2"]), np.array([1.0, None])]:
    with pytest.raises(TypeError, match="cannot cast"):
      twice(bad)


def test_partial_declaration_names_encode_only_holes_and_detect_collisions(monkeypatch) -> None:
  from importlib import import_module

  model = import_module("scaly.function.model")

  def declare():
    return sc.Function.build(
      lambda x, p: x,
      (
        Annotated[sc.Expr[np.ndarray], "x"],
        Annotated[sc.Vector4d, "p"],
      ),
      outputs=Annotated[sc.AnyTensor, "y"],
      name="partial",
    )

  first, second = declare(), declare()
  name = first.instantiate((3, 4)).name
  second.instantiate((5, 4))
  assert second.instantiate((3, 4)).name == name
  assert name.startswith("partial_3_t")
  monkeypatch.setattr(model, "_mangle", lambda *args: "collision")
  collision = declare()
  collision.instantiate((2, 4))
  with pytest.raises(ValueError, match="instance name collision"):
    collision.instantiate((3, 4))


def test_cli_requires_an_explicit_template_binding(tmp_path, monkeypatch) -> None:
  from scaly.codegen.aot import main

  module = tmp_path / "template_export.py"
  module.write_text(
    'import scaly as sc\nimport numpy as np\nfrom typing import Annotated\n@sc.function\ndef square(x: sc.Expr[np.ndarray]) -> Annotated[sc.AnyTensor, "y"]:\n  return x * x\n'
    "bound = square.instantiate((2,))\n"
  )
  monkeypatch.syspath_prepend(str(tmp_path))
  with pytest.raises(TypeError, match="shape holes"):
    main(["template_export:square", "-o", str(tmp_path / "unbound")])
  main(["template_export:bound", "-o", str(tmp_path / "bound")])
  assert len(tuple((tmp_path / "bound").glob("*.c"))) == 1


def test_factory_templates_flatten_reordered_inputs_and_bind_seed_shapes() -> None:
  traces = []

  @sc.function
  def model(
    pair: sc.Tup[Annotated[sc.Expr[np.ndarray], "x"], Annotated[sc.Scalar64, "p"]], unused: sc.Vector1d
  ) -> sc.Tup[Annotated[sc.Scalar64, "f"], Annotated[sc.AnyTensor, "g"]]:
    x, p = pair
    traces.append(x.shape)
    return sc.tup(p * sc.sumsqr(x), x * x)

  combined = model.factory(
    "combined",
    ["p", "x", "fwd:x"],
    ["f", sc.factory.Grad("f", "x"), sc.factory.Fwd("g", "x"), sc.factory.SpJac("g", "x")],
  )
  assert traces == [] and not combined.instances
  for size in (2, 3):
    x, p, seed = np.arange(1.0, size + 1), np.array(3.0), np.full(size, 2.0)
    value, grad, forward, compact = combined(p, x, seed)
    np.testing.assert_array_equal(value, 3.0 * np.dot(x, x))
    np.testing.assert_array_equal(grad, 6.0 * x)
    np.testing.assert_array_equal(forward, 4.0 * x)
    np.testing.assert_array_equal(compact.toarray(), np.diag(2.0 * x))
    pattern = combined.sparsity(p, x, seed, of="spjac_g_x")
    assert pattern is not None and pattern.shape == (size, size) and pattern.nnz == size
    instance = combined.instantiate(((), size, size))
    assert instance.name.startswith(f"combined_{size}_t")
    assert combined.symbolic_call(sc.const(3.0), sc.sym("actual", size), sc.const(seed))[0].attrs["callee"] is instance
  assert traces == [(2,), (3,)]
  with pytest.raises(ValueError, match="seed or argument types"):
    combined(np.array(3.0), np.ones(2), np.ones(3))
  with pytest.raises(ValueError, match="bind open source inputs"):
    model.factory("missing", ["p"], ["f"])
  with pytest.raises(ValueError, match="unknown factory input"):
    model.factory("unknown", ["x", "unknown"], ["f"])


def test_factory_templates_snapshot_requests_and_infer_auxiliary_weight_shapes() -> None:
  @sc.function
  def model(x: sc.Expr[np.ndarray]):
    return sc.sumsqr(x), x * x * x

  inputs = ["x", "lam:out0", "lam:out1"]
  outputs = ["gamma", sc.factory.SpHess("gamma", "x")]
  aux = {"gamma": ["out0", "out1"]}
  combined = model.factory("weighted", inputs, outputs, aux)
  inputs.clear()
  outputs.clear()
  aux["gamma"].clear()
  x, weight, multipliers = np.array([2.0, 3.0]), np.array(2.0), np.array([1.0, 2.0])
  gamma, hessian = combined(x, weight, multipliers)
  np.testing.assert_array_equal(gamma, weight * np.dot(x, x) + np.dot(multipliers, x**3))
  np.testing.assert_array_equal(hessian.toarray(), np.diag(2.0 * weight + 6.0 * multipliers * x))
  assert combined.sparsity(x, weight, multipliers, of="gamma") is None
  pattern = combined.sparsity(x, weight, multipliers, of="sphess_gamma_x_x")
  assert pattern is not None and pattern.nnz == 2
  with pytest.raises(ValueError, match="seed or argument types"):
    combined(x, weight, np.ones(3))
  with pytest.raises(ValueError, match="of must be specified"):
    combined.sparsity(x, weight, multipliers)
  with pytest.raises(ValueError, match="unknown name"):
    combined.sparsity(x, weight, multipliers, of="missing")


def test_sparsity_queries_bind_shapes_without_compiling_or_evaluating(monkeypatch) -> None:
  from scaly.function.concrete import ConcreteFunction

  traces = []

  @sc.function
  def model(x: sc.Expr[np.ndarray]) -> Annotated[sc.AnyTensor, "y"]:
    traces.append(x.shape)
    return x * x

  def forbid(*args, **kwargs):
    raise AssertionError("metadata query compiled or evaluated the function")

  monkeypatch.setattr(ConcreteFunction, "_compile", forbid)
  monkeypatch.setattr(ConcreteFunction, "numerical_call", forbid)
  derivative = sc.sparse_jacobian(model)
  two = derivative.sparsity(np.ones(2))
  three = derivative.sparsity(sc.sym("point", 3))
  assert two is not None and two.shape == (2, 2) and two.nnz == 2
  assert three is not None and three.shape == (3, 3) and three.nnz == 3
  assert derivative.sparsity(np.zeros(2)) is two
  mapped = sc.vmap(derivative, 2)
  assert mapped.sparsity(np.ones((2, 2))) is two
  assert mapped.sparsity(sc.broadcast(np.ones(2))) is two
  assert sc.vmap(mapped, 3).sparsity(np.ones((3, 2, 2))) is two
  assert model.sparsity(np.ones(2)) is None
  assert traces == [(2,), (3,)]
  with pytest.raises(TypeError, match="shape holes"):
    derivative.sparsity()


def test_sparsity_queries_cover_fixed_bare_and_zero_input_functions() -> None:
  @sc.function
  def model(x: sc.Vector2d):
    return x * x

  derivative = sc.sparse_jacobian(model)
  assert derivative.sparsity() is derivative.sparsity(np.ones(2))
  assert sc.vmap(derivative, 3).sparsity() is derivative.sparsity()
  assert sc.vmap(derivative, 3).sparsity(sc.window(np.ones(4), 0, 1)) is derivative.sparsity()
  batch = np.arange(6.0).reshape((3, 2))
  mapped_derivative = sc.vmap(derivative, 3)
  pattern = mapped_derivative.sparsity(batch)
  assert pattern is not None
  np.testing.assert_array_equal(sparse.coo_array(mapped_derivative(batch)).toarray(), np.stack([np.diag(2.0 * point) for point in batch]))
  assert model.sparsity() is None
  with pytest.raises(ValueError, match="expected shape"):
    derivative.sparsity(np.ones(3))

  @sc.function(bare=True)
  def bare(x: sc.Expr) -> sc.Expr:
    return x * x

  pattern = sc.sparse_jacobian(bare).sparsity(np.ones(2))
  assert pattern is not None and pattern.nnz == 2

  @sc.function(bare=True)
  def constant() -> sc.Expr:
    return sc.const(2.0)

  assert constant.sparsity() is None

  mapped = sc.vmap(model, 3)
  assert mapped.sparsity(np.arange(6.0)) is None
  assert mapped.sparsity(sc.broadcast(np.ones(2))) is None
  assert mapped.sparsity(sc.window(sc.sym("windows", 4), 0, 1)) is None
