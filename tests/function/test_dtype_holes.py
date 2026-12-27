"""Dtype holes bind each leaf's dtype from the call, alongside shape and pattern holes."""

from typing import Annotated, Any

import numpy as np
import pytest
from scipy import sparse

import scaly as sc
from scaly.codegen import render_c_source

f32, f64, i64 = sc.dtypes.float32, sc.dtypes.float64, sc.dtypes.int64


def test_a_dtype_hole_can_have_a_fixed_shape() -> None:
  identity = sc.Function.build(lambda x: x, inputs=(Annotated[sc.DenseTensor, 3],), outputs=sc.DenseTensor)
  assert identity.inputs is not None and identity.inputs.has_holes and identity.inputs.shapes == ((3,),)
  with pytest.raises(TypeError, match="has shape, dtype or pattern holes"):
    identity.inputs.types
  assert identity(np.ones(3, dtype=np.float32)).dtype == np.float32


def test_each_dtype_traces_once_and_shares_symbolic_and_numerical_instances() -> None:
  traces = []

  @sc.function
  def double(x: sc.DenseTensor) -> sc.DenseTensor:
    traces.append(x.type.dtype)
    return x * 2 + 1

  for dtype in (np.float32, np.float64, np.int64, np.float32):
    value = np.arange(3, dtype=dtype)
    result = double(value)
    assert result.dtype == dtype
    np.testing.assert_array_equal(result, value * dtype(2) + dtype(1))
  assert traces == [f32, f64, i64]
  names = sorted(instance.name for instance in double.instances.values())
  assert names == sorted(["double_3_f32_t772c30", "double_3_t772c30", "double_3_i64_t772c30"])
  symbol = sc.sym("y", 3, dtype=f32)
  instance = double.symbolic_call(symbol).attrs["callee"]
  assert instance.name == "double_3_f32_t772c30" and len(double.instances) == 3


def test_float64_instances_keep_the_names_of_a_plain_shape_hole() -> None:
  holed: Any = sc.Function.build(lambda x: x * 2, (Annotated[sc.DenseTensor, "x"],), name="same")
  plain: Any = sc.Function.build(lambda x: x * 2, (Annotated[sc.Expr[np.ndarray], "x"],), name="same")
  holed(np.ones((2, 3)))
  plain(np.ones((2, 3)))
  assert [i.name for i in holed.instances.values()] == [i.name for i in plain.instances.values()] == ["same_2x3_t772c30"]
  fixed: Any = sc.Function.build(lambda x: x * 2, (Annotated[sc.DenseTensor, (2, 3), "x"],))
  fixed(np.ones((2, 3), np.float32))
  fixed(np.ones((2, 3)))
  assert sorted(i.name for i in fixed.instances.values()) == ["<lambda>_f32_t772c30", "<lambda>_t772c30"]


def test_dense_expr_defaults_to_float64() -> None:
  plain: Any = sc.Function.build(lambda x: x * 2, (Annotated[sc.Expr[np.ndarray], "x"],))
  assert plain(np.ones(2, np.float32)).dtype == np.float64
  assert plain(np.arange(2)).dtype == np.float64
  assert len(plain.instances) == 1


@pytest.mark.parametrize(("value", "dtype"), [(2.5, np.float64), (3, np.int64), (True, np.bool_), ([1.0, 2.0], np.float64)])
def test_python_values_bind_like_np_asarray(value: Any, dtype: type) -> None:
  identity: Any = sc.Function.build(lambda x: x, (Annotated[sc.DenseTensor, "x"],))
  result = identity(value)
  assert result.dtype == np.asarray(value).dtype == dtype
  np.testing.assert_array_equal(result, np.asarray(value))


def test_mixed_float_leaves_raise_unless_the_body_casts() -> None:
  matrix, vector = np.eye(2, dtype=np.float32) * 3, np.array([1.0, 2.0])
  mixed: Any = sc.Function.build(
    lambda A, b: A @ b,
    (
      Annotated[sc.DenseTensor, "A"],
      Annotated[sc.DenseTensor, "b"],
    ),
  )
  with pytest.raises(TypeError, match="mixed dtypes float32 and float64; convert one with sc.cast"):
    mixed(matrix, vector)
  assert not mixed.instances
  cast: Any = sc.Function.build(
    lambda A, b: A @ sc.cast(b, A.type.dtype),
    (
      Annotated[sc.DenseTensor, "A"],
      Annotated[sc.DenseTensor, "b"],
    ),
  )
  result = cast(matrix, vector)
  assert result.dtype == np.float32
  np.testing.assert_array_equal(result, matrix @ vector.astype(np.float32))
  instance = next(iter(cast.instances.values()))
  assert instance.input_spec.types == (sc.TensorType((2, 2), f32), sc.TensorType((2,), f64))


def test_an_integer_binding_matches_a_concrete_integer_leaf() -> None:
  def body(n: sc.Expr, x: sc.Expr) -> sc.Expr:
    return (sc.cast(n, f64) * x).sum()

  holed: Any = sc.Function.build(
    body,
    (
      Annotated[sc.DenseTensor, "n"],
      Annotated[sc.Expr[np.ndarray], "x"],
    ),
    outputs=Annotated[sc.Scalar64, "y"],
  )
  fixed: Any = sc.Function.build(
    body,
    (
      Annotated[sc.DenseTensor, sc.TensorType((3,), i64), "n"],
      Annotated[sc.Vector3d, "x"],
    ),
    outputs=Annotated[sc.Scalar64, "y"],
  )
  n, x = np.array([1, 2, 3]), np.array([0.5, 1.0, 2.0])
  assert holed(n, x) == fixed(n, x) == 8.5
  assert next(iter(holed.instances.values())).input_spec.types == fixed.instantiate().input_spec.types
  for wrt, expected in (("x", n.astype(float)), ("n", np.zeros(3, np.int64))):
    holed_grad, fixed_grad = sc.gradient(holed, wrt=wrt)(n, x), sc.gradient(fixed, wrt=wrt)(n, x)
    assert holed_grad.dtype == fixed_grad.dtype == expected.dtype
    np.testing.assert_array_equal(holed_grad, expected)
    np.testing.assert_array_equal(fixed_grad, expected)
  mixing: Any = sc.Function.build(
    lambda n, x: n * x,
    (
      Annotated[sc.DenseTensor, "n"],
      Annotated[sc.Expr[np.ndarray], "x"],
    ),
  )
  with pytest.raises(TypeError, match="mixed dtypes int64 and float64"):
    mixing(n, x)


def test_float32_values_and_derivatives_follow_numpy() -> None:
  @sc.function
  def energy(x: sc.DenseTensor) -> Annotated[sc.DenseTensor, (), "y"]:
    return (x.sin() * x).sum()

  x = np.linspace(-1, 1, 5, dtype=np.float32)
  value = energy(x)
  grad = sc.gradient(energy)(x)
  assert value.dtype == grad.dtype == np.float32
  np.testing.assert_allclose(value, np.sum(np.sin(x) * x), rtol=1e-6)
  np.testing.assert_allclose(grad, np.cos(x) * x + np.sin(x), rtol=1e-6)
  assert len(energy.instances) == 1


def test_the_generated_entry_takes_the_bound_c_type() -> None:
  scale: Any = sc.Function.build(lambda x: x * 2, (Annotated[sc.DenseTensor, "x"],))
  instance = scale.instantiate((sc.TensorType((4,), f32),))
  source = render_c_source(instance, vector_width=1)
  assert "(const float* __restrict x, float* __restrict " in source and "const double*" not in source
  with pytest.raises(TypeError, match="a dtype hole needs a TensorType binding"):
    scale.instantiate(((4,),))
  assert scale(np.ones(4, np.float32)).dtype == np.float32 and len(scale.instances) == 1


def test_dtype_and_pattern_holes_bind_together() -> None:
  type Matrix = Annotated[sc.AnyTensor, (2, 3)]

  @sc.function
  def double(x: Matrix) -> Matrix:
    return x * 2

  source = sparse.coo_array((np.array([1.0, 2.0], np.float32), ([0, 1], [2, 0])), shape=(2, 3))
  result = double(source)
  assert not isinstance(result, np.ndarray)
  assert result.dtype == np.float32
  np.testing.assert_array_equal(result.toarray(), source.toarray() * 2)
  (instance,) = double.instances.values()
  assert instance.input_spec.types[0].dtype == f32 and "_f32_" in instance.name and "_p" in instance.name


@pytest.mark.parametrize("inputs", [(), (Annotated[sc.DenseTensor, "x"],)], ids=["bare", "declared"])
def test_open_dtypes_bind_through_vmap(inputs: tuple[Any, ...]) -> None:
  def body(x: sc.Expr) -> sc.Expr:
    return x * 3

  scale: Any = sc.Function.build(body, inputs) if inputs else sc.function(bare=True)(body)
  mapped: Any = sc.vmap(scale, 4)
  values = np.arange(8, dtype=np.float32).reshape(4, 2)
  result = mapped(values)
  assert result.dtype == np.float32
  np.testing.assert_array_equal(result, values * 3)
  symbol = sc.sym("v", (4, 2), dtype=f32)
  assert mapped.symbolic_call(symbol).type.dtype == f32
  shared = mapped(sc.broadcast(np.arange(2, dtype=np.int64)))
  assert shared.dtype == np.int64
  np.testing.assert_array_equal(shared, np.broadcast_to(np.arange(2) * 3, (4, 2)))
  assert sorted(instance.name.split("_")[2] for instance in scale.instances.values()) == ["f32", "i64"]


def test_dtype_holes_bind_through_scan() -> None:
  step: Any = sc.Function.build(
    lambda c, x: (c + x, c * x),
    (
      Annotated[sc.DenseTensor, "c"],
      Annotated[sc.DenseTensor, "x"],
    ),
  )

  @sc.function
  def run(c0: Annotated[sc.DenseTensor, sc.TensorType((2,), f32)], xs: Annotated[sc.DenseTensor, sc.TensorType((3, 2), f32)]):
    return sc.scan(step, c0, (xs,), length=3)

  c0, xs = np.array([1.0, -1.0], np.float32), np.arange(6, dtype=np.float32).reshape(3, 2)
  carry, (ys,) = run(c0, xs)
  expected_c, expected_y = c0.copy(), []
  for x in xs:
    expected_y.append(expected_c * x)
    expected_c = expected_c + x
  assert carry.dtype == ys.dtype == np.float32
  np.testing.assert_array_equal(carry, expected_c)
  np.testing.assert_array_equal(ys, np.stack(expected_y))
  (instance,) = step.instances.values()
  assert instance.input_spec.types == (sc.TensorType((2,), f32), sc.TensorType((2,), f32))


def test_outputs_may_leave_their_dtype_to_the_trace() -> None:
  half: Any = sc.Function.build(lambda x: x / 2, (Annotated[sc.DenseTensor, "x"],), outputs=Annotated[sc.DenseTensor, 2, "y"])
  assert half(np.ones(2, np.float32)).dtype == np.float32
  fixed: Any = sc.Function.build(lambda x: x / 2, (Annotated[sc.DenseTensor, "x"],), outputs=Annotated[sc.Vector2d, "y"])
  assert fixed(np.ones(2)).dtype == np.float64
  with pytest.raises(TypeError, match="expected dtype float64 for 'y', got float32"):
    fixed(np.ones(2, np.float32))


def test_a_name_records_which_leaf_bound_each_dtype() -> None:
  type Vector = Annotated[sc.DenseTensor, 2]

  @sc.function
  def pair(x: Vector, y: Vector) -> sc.Tup[Vector, Vector]:
    return sc.tup(x, y)

  a, b = np.ones(2, np.float32), np.ones(2)
  pair(a, b)
  pair(b, a)
  pair(b, b)
  assert sorted(i.name for i in pair.instances.values()) == ["pair_f32_f64_t9e26d8", "pair_f64_f32_t9e26d8", "pair_t9e26d8"]


def test_python_loop_values_bind_like_np_asarray() -> None:
  step: Any = sc.Function.build(lambda c: c + 1, (Annotated[sc.DenseTensor, (), "c"],))
  below: Any = sc.Function.build(lambda c: c < 4, (Annotated[sc.DenseTensor, (), "c"],))
  add: Any = sc.Function.build(
    lambda c, x: (c + x,),
    (
      Annotated[sc.DenseTensor, (), "c"],
      Annotated[sc.DenseTensor, (), "x"],
    ),
  )

  @sc.function(bare=True)
  def loops() -> Any:
    counted, _ = sc.scan(step, 1, length=3)
    looped, _ = sc.while_loop(below, step, 1, max_iter=10)
    summed, _ = sc.scan(add, np.int64(1), (sc.broadcast(2),), length=2)
    return counted, looped, summed

  results: Any = loops()
  assert [np.asarray(r).dtype for r in results] == [np.int64] * 3
  assert [int(r) for r in results] == [4, 4, 5]


def test_seeds_and_multipliers_take_the_bound_source_types() -> None:
  square: Any = sc.Function.build(lambda x: x * x, (Annotated[sc.DenseTensor, "x"],), outputs=Annotated[sc.AnyTensor, "y"], name="square")
  a = np.array([2.0, 3.0], np.float32)
  for seed in (a, a.astype(np.float64)):
    for result in (
      sc.adjoint(square)(a, seed),
      square.factory("pull", ["x", "lam:y"], [sc.factory.Adj("y", "x")])(a, seed),
      sc.forward(square)(a, seed),
      square.factory("push", ["x", "fwd:x"], [sc.factory.Fwd("y", "x")])(a, seed),
    ):
      assert np.asarray(result).dtype == np.float32
      np.testing.assert_array_equal(result, 2 * a * a)
  hessian: Any = sc.lagrangian_hessian(square)
  np.testing.assert_array_equal(hessian(a, np.ones(2)), np.diag([2.0, 2.0]))
  symbolic = sc.adjoint(square).symbolic_call(sc.sym("x", 2, dtype=f32), sc.sym("lam", 2, dtype=f32))
  assert symbolic.type.dtype == f32
  with pytest.raises(ValueError, match="expected dtype float32"):
    sc.adjoint(square).symbolic_call(sc.sym("x", 2, dtype=f32), sc.sym("lam", 2))


@pytest.mark.parametrize(("inputs", "dtype"), [((), np.float32), ((Annotated[sc.Expr[np.ndarray], "x"],), np.float64)], ids=["bare", "declared"])
def test_inferred_derivative_signatures_use_source_dtypes(inputs: tuple[Any, ...], dtype: type) -> None:
  def square_body(x: sc.Expr) -> sc.Expr:
    return x * x

  square = sc.Function.build(square_body, inputs) if inputs else sc.function(bare=True)(square_body)

  a = np.array([2.0, 3.0], np.float32)
  seed = np.ones(2, np.float64)
  for derivative, expected in (
    (sc.forward(square), 2 * a),
    (sc.adjoint(square), 2 * a),
    (sc.lagrangian_hessian(square), 2 * np.eye(2)),
  ):
    result = derivative(a, seed)
    assert result.dtype == dtype
    np.testing.assert_array_equal(result, expected)
    with pytest.raises(ValueError, match=f"expected dtype {dtype.__name__}"):
      derivative.symbolic_call(sc.sym("x", 2, dtype=f32), sc.sym("seed", 2))
