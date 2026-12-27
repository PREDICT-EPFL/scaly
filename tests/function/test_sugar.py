"""Typed mapped calls, template slices, and affine view reads."""

from __future__ import annotations

from typing import Annotated
import numpy as np
from scipy import sparse
import pytest

import scaly as sc
from scaly.function.sugar import _loop_node, _mapped_call
from scaly.ir.expr import invocation_key, is_map, topo
from scaly.codegen import render_c_source


def test_mapped_template_keeps_parameter_and_nested_output_specs() -> None:
  traces = []

  @sc.function
  def stage(
    inputs: sc.Tup[Annotated[sc.Expr[np.ndarray], "x"], Annotated[sc.Scalar64, "p"]],
  ) -> sc.Tup[Annotated[sc.AnyTensor, "y"], sc.Tup[Annotated[sc.Scalar64, "cost"]]]:
    x, p = inputs
    traces.append(x.shape)
    return sc.tup(x * p, sc.tup((x * x).sum()))

  mapped = sc.vmap(stage, 3)
  x = np.arange(6.0).reshape(3, 2)
  values, (cost,) = mapped((x, sc.broadcast(np.array(2.0))))
  np.testing.assert_array_equal(values, 2.0 * x)
  np.testing.assert_array_equal(cost, np.sum(x * x, axis=1))
  symbolic, (symbolic_cost,) = mapped((sc.sym("x", (3, 2)), sc.broadcast(sc.const(2.0))))
  assert symbolic.shape == (3, 2) and symbolic_cost.shape == (3,)
  assert symbolic.args[0].op == sc.ExprOp.LOOP
  assert symbolic.args[0].attrs["n_carry"] == 0
  assert symbolic.args[0].attrs["cond"] is None
  assert "VMAP" not in sc.ExprOp.__members__
  assert not any(node.op == sc.ExprOp.CALL for node in topo([symbolic, symbolic_cost]))
  assert mapped.instantiate(((3, 2), (3,))).output_shapes == ((3, 2), (3,))
  assert traces == [(2,)]


@pytest.mark.parametrize("length", [0, 4])
def test_a_scan_without_carries_uses_the_map_derivatives(length: int) -> None:
  @sc.function
  def stage(x: sc.Vector2d) -> sc.Tup[Annotated[sc.Vector2d, "y"], Annotated[sc.Scalar64, "cost"]]:
    return sc.tup(x.sin() + x * x, (x * x * x).sum())

  @sc.function
  def scanned(x: Annotated[sc.MatrixXd, (length, 2)]):
    _, (y, cost) = sc.scan(stage, (), (x,), length=length)
    return y, cost

  @sc.function
  def unrolled(x: Annotated[sc.MatrixXd, (length, 2)]):
    return (
      sc.stack([stage(x[k])[0] for k in range(length)]) if length else sc.const(np.empty((0, 2))),
      sc.stack([stage(x[k])[1] for k in range(length)]) if length else sc.const(np.empty(0)),
    )

  x = np.arange(length * 2.0).reshape(length, 2) / 7
  y, cost = scanned(x)
  np.testing.assert_allclose(y, np.sin(x) + x * x)
  np.testing.assert_allclose(cost, np.sum(x**3, axis=1))
  for output in ("out0", "out1"):
    for derivative in (sc.jacobian, sc.sparse_jacobian):
      actual, expected = derivative(scanned, output, "x")(x), derivative(unrolled, output, "x")(x)
      np.testing.assert_allclose(sparse.coo_array(actual).toarray(), sparse.coo_array(expected).toarray())
  loss = sc.Function.build(lambda x: scanned(x)[1].sum(), (Annotated[sc.Expr[np.ndarray], (length, 2), "x"],), outputs=Annotated[sc.Scalar64, "loss"])
  np.testing.assert_allclose(sc.hessian(loss)(x), np.diag(6 * x.reshape(-1)))


def test_affine_views_equal_explicit_ir_windows_and_emit_identical_c() -> None:
  @sc.function
  def stage(x: sc.Vector2d, u: sc.Scalar64) -> Annotated[sc.Vector2d, "y"]:
    return x * x + u

  z = sc.sym("z", 12)
  Z = z.reshape((4, 3))
  viewed = sc.vmap(stage, 4)(Z[:, :2], Z[:, 2]).ravel()
  explicit = _mapped_call(stage, 4, [(z, 0, 3), (z, 2, 3)])
  assert viewed.args[0].args[0] is explicit  # output reshapes retain the original LOOP node
  left = sc.Function.build(
    lambda x: sc.vmap(stage, 4)(x.reshape((4, 3))[:, :2], x.reshape((4, 3))[:, 2]).ravel(),
    (Annotated[sc.Expr[np.ndarray], 12, "z"],),
    outputs=Annotated[sc.Expr[np.ndarray], 8, "y"],
    name="views",
  )
  right = sc.Function.build(
    lambda x: _mapped_call(stage, 4, [(x, 0, 3), (x, 2, 3)]),
    (Annotated[sc.Expr[np.ndarray], 12, "z"],),
    outputs=Annotated[sc.Expr[np.ndarray], 8, "y"],
    name="views",
  )
  assert render_c_source(left) == render_c_source(right)


def test_a_map_and_its_trip_count_share_one_invocation() -> None:
  @sc.function
  def stage(x: sc.Scalar64) -> Annotated[sc.Scalar64, "y"]:
    return x * x

  @sc.function
  def host(x: sc.Vector3d) -> sc.Tup[Annotated[sc.Vector3d, "y"], Annotated[sc.Scalar64, "count"]]:
    mapped = _mapped_call(stage, 3, [(x, 0, 1)])
    count = _loop_node(mapped.attrs["callee"], None, mapped.args, dict(mapped.attrs), 1)
    assert is_map(mapped) and not is_map(count)
    assert invocation_key(mapped) == invocation_key(count)
    return sc.tup(mapped.with_lowering("block"), sc.cast(count, "float64"))

  y, count = host(np.arange(3.0))
  np.testing.assert_array_equal(y, [0.0, 1.0, 4.0])
  assert count == 3
  from scaly.ir.program import ProgramOp, walk_program
  from scaly.passes.range import lower_function

  assert sum(node.op == ProgramOp.FOR for node in walk_program(lower_function(host))) == 1


@pytest.mark.parametrize("kind", ["index", "reverse", "trip", "condition"])
def test_a_no_carry_loop_with_step_control_keeps_its_loop_rules(kind: str) -> None:
  @sc.function
  def square(x: sc.Scalar64) -> Annotated[sc.Scalar64, "y"]:
    return x * x

  @sc.function
  def indexed(k: Annotated[sc.DenseTensor, sc.TensorType((), sc.dtypes.int64)], x: sc.Scalar64) -> Annotated[sc.Scalar64, "y"]:
    return x * x + k.cast(sc.dtypes.float64)

  @sc.function
  def positive(x: sc.Scalar64) -> Annotated[sc.DenseTensor, sc.TensorType((), sc.dtypes.bool_), "go"]:
    return x > 0

  @sc.function
  def host(x: sc.Vector4d) -> sc.Tup[Annotated[sc.Vector4d, "y"], Annotated[sc.Vector4d, "dy"]]:
    _, (y,) = sc.scan(
      indexed if kind == "index" else square, (), (x,), length=4, index=kind == "index", reverse=kind == "reverse", trip=2 if kind == "trip" else None
    )
    node = next(node for node in topo((y,)) if node.op == sc.ExprOp.LOOP)
    if kind == "condition":
      node = _loop_node(node.attrs["callee"], positive.instantiate(), node.args, dict(node.attrs), 0)
      y = node
    assert not is_map(node)
    (rev,) = sc.vjp((y,), (x,), (sc.const(np.ones(4)),))
    return sc.tup(y, rev + sc.jvp(y, x, sc.const(np.ones(4))))

  x = np.array([1.0, 2.0, -3.0, 4.0])
  expected = x * x + np.arange(4) if kind == "index" else np.array([1.0, 4.0, 0.0, 0.0]) if kind in {"trip", "condition"} else x * x
  y, dy = host(x)
  np.testing.assert_array_equal(y, expected)
  np.testing.assert_array_equal(dy, [4.0, 8.0, 0.0, 0.0] if kind in {"trip", "condition"} else 4 * x)


@pytest.mark.parametrize("kind", ["transpose", "negative", "gapped", "nested_slice"])
def test_views_and_their_derivatives_match_numpy(kind: str) -> None:
  @sc.function
  def square(x: sc.Expr[np.ndarray]) -> Annotated[sc.AnyTensor, "y"]:
    return x * x

  def view(x):
    if kind == "transpose":
      return x.reshape((2, 3)).T
    if kind == "negative":
      return x[::-1].reshape((3, 2))
    if kind == "gapped":
      return x.reshape((3, 2))[:, ::2]
    return x[1:][1:].reshape((2, 2))

  n = 2 if kind == "nested_slice" else 3

  @sc.function
  def mapped(x: Annotated[sc.VectorXd, 6]) -> Annotated[sc.AnyTensor, "y"]:
    return sc.vmap(square, n)(view(x)).ravel()

  x = np.arange(1.0, 7.0)
  expected = view(x).reshape(-1)
  np.testing.assert_array_equal(mapped(x), expected * expected)
  indices = view(np.arange(6)).reshape(-1)
  jac = np.zeros((indices.size, 6))
  jac[np.arange(indices.size), indices] = 2.0 * expected
  np.testing.assert_array_equal(sc.jacobian(mapped)(x), jac)
  np.testing.assert_array_equal(
    sc.hessian(sc.Function.build(lambda z: mapped(z).sum(), (Annotated[sc.Expr[np.ndarray], 6, "x"],), outputs=Annotated[sc.Scalar64, "f"]))(x),
    np.diag(np.bincount(indices, minlength=6) * 2.0),
  )


def test_overlapping_windows_broadcast_and_sparse_derivatives_match_unrolled() -> None:
  @sc.function
  def stage(x: sc.Vector2d, p: sc.Vector2d) -> Annotated[sc.Vector2d, "y"]:
    return x * x + p

  @sc.function
  def mapped(z: sc.Vector5d, p: sc.Vector2d) -> Annotated[sc.MatrixXd, (4, 2), "y"]:
    return sc.vmap(stage, 4)(sc.window(z, 0, 1), sc.broadcast(p))

  @sc.function
  def unrolled(z: sc.Vector5d, p: sc.Vector2d) -> Annotated[sc.MatrixXd, (4, 2), "y"]:
    return sc.stack([stage(z[i : i + 2], p) for i in range(4)])

  z, p = np.arange(5.0), np.array([2.0, 3.0])
  np.testing.assert_array_equal(mapped(z, p), unrolled(z, p))
  np.testing.assert_array_equal(sc.jacobian(mapped, "y", "z")(z, p), sc.jacobian(unrolled, "y", "z")(z, p))
  np.testing.assert_array_equal(sparse.coo_array(sc.sparse_jacobian(mapped, "y", "z")(z, p)).toarray(), sc.jacobian(unrolled, "y", "z")(z, p))


def test_zero_length_and_zero_parameter_maps() -> None:
  @sc.function
  def identity(x: sc.Vector2d) -> Annotated[sc.Vector2d, "y"]:
    return x

  assert sc.vmap(identity, 0)(np.empty((0, 2))).shape == (0, 2)

  @sc.function
  def constant() -> Annotated[sc.Scalar64, "value"]:
    return sc.const(2.0)

  np.testing.assert_array_equal(sc.vmap(constant, 3)(), np.full(3, 2.0))
  assert sc.vmap(constant, 3).symbolic_call().shape == (3,)


def test_windows_must_fit_inside_their_tensor() -> None:
  @sc.function("window_pair")
  def pair(x: sc.Vector2d) -> Annotated[sc.AnyTensor, "y"]:
    return x * x

  mapped = sc.vmap(pair, 4)
  np.testing.assert_array_equal(mapped(sc.window(np.arange(8.0), 0, 2)), np.arange(8.0).reshape(4, 2) ** 2)
  with pytest.raises(ValueError, match="reads past outer tensor"):
    mapped(sc.window(np.arange(7.0), 0, 2))
  with pytest.raises(ValueError, match="reads past outer tensor"):
    mapped.symbolic_call(sc.window(sc.sym("z", 8), 1, 2))
  # A NumPy stride must not wrap around in the bounds arithmetic.
  with pytest.raises(ValueError, match="reads past outer tensor"):
    mapped(sc.window(np.arange(8.0), 0, np.int8(64)))  # ty: ignore[invalid-argument-type]
  with pytest.raises(ValueError, match="reads past outer tensor"):
    sc.vmap(pair, np.int8(100))(sc.window(np.arange(8.0), 0, 2))  # ty: ignore[invalid-argument-type]


def test_bare_map_and_resolution_errors() -> None:
  @sc.function(bare=True)
  def square(x: sc.Expr) -> sc.Expr:
    return x * x

  np.testing.assert_array_equal(sc.vmap(square, 2)(np.arange(4.0).reshape(2, 2)), [[0.0, 1.0], [4.0, 9.0]])
  with pytest.raises(TypeError, match="declared slice shape"):
    sc.vmap(square, 2)(sc.window(np.ones(5), 0, 1))
  with pytest.raises(ValueError, match="cannot map shape"):
    sc.vmap(square, 2)(np.ones(3))
  with pytest.raises(ValueError, match="non-negative"):
    sc.window(np.ones(3), 0, -1)
  with pytest.raises(ValueError, match="non-negative"):
    sc.vmap(square, -1)
  with pytest.raises(ValueError, match="Expr leaves"):
    sc.vmap(square, 2).symbolic_call(np.ones((2, 3)))  # ty: ignore[invalid-argument-type]


def test_repeated_maps_share_instances_and_derivatives() -> None:
  @sc.function
  def square(x: sc.Vector2d) -> Annotated[sc.Vector2d, "y"]:
    return x * x

  left, right = sc.vmap(square, 3), sc.vmap(square, 3)
  assert left.instantiate() is right.instantiate()
  assert sc.jacobian(left).instantiate() is sc.jacobian(right).instantiate()

  @sc.function
  def host(x: Annotated[sc.MatrixXd, (3, 2)]) -> Annotated[sc.MatrixXd, (6, 6), "y"]:
    return sc.jacobian(left)(x) + sc.jacobian(right)(x)

  np.testing.assert_array_equal(host(np.ones((3, 2))), 4.0 * np.eye(6))


def test_sparse_map_coloring_survives_output_shape_wrappers() -> None:
  @sc.function
  def square(x: sc.Vector2d) -> Annotated[sc.Vector2d, "y"]:
    return x * x

  widths = []
  for n in (2, 8, 32):

    @sc.function
    def host(x: Annotated[sc.VectorXd, 2 * n]) -> Annotated[sc.MatrixXd, (n, 2), "y"]:
      return sc.vmap(square, n)(x)

    derivative = sc.sparse_jacobian(host)
    widths.append(derivative.instantiate().output_coloring_widths[0])
    direct = sc.sparse_jacobian(sc.vmap(square, n))
    assert direct.instantiate().output_coloring_widths[0] == 1
    np.testing.assert_array_equal(sparse.coo_array(direct(np.arange(2.0 * n).reshape(n, 2))).toarray(), np.diag(2.0 * np.arange(2.0 * n)))
    np.testing.assert_array_equal(sparse.coo_array(derivative(np.arange(2.0 * n))).toarray(), np.diag(2.0 * np.arange(2.0 * n)))
  assert widths == [1, 1, 1]
