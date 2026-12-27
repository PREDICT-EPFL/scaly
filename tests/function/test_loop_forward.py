"""Forward loop derivatives agree with unrolled graphs and finite differences."""

from typing import Annotated
import numpy as np
import pytest

import scaly as sc
from scaly.function.concrete import ConcreteFunction
from tests.passes.range.counting import loop_carry_storage


def evaluate(inputs, outputs, point):
  fn = ConcreteFunction._from_exprs("loop_forward", inputs, outputs, [x.name for x in inputs], [f"out{i}" for i in range(len(outputs))])
  return fn(*point)


@pytest.mark.parametrize(("length", "reverse"), [(0, False), (1, False), (4, False), (4, True)])
def test_scan_forward_matches_unrolled(length, reverse):
  @sc.function
  def step(c: sc.Vector2d, x: sc.Scalar64, p: sc.Vector2d):
    return (c * p + x).sin(), c * x

  c, xs, p = sc.sym("c", 2), sc.sym("xs", length), sc.sym("p", 2)
  final, (ys,) = sc.scan(step, c, (xs, sc.broadcast(p)), length=length, reverse=reverse)
  ref, rows = c, [None] * length
  for k in reversed(range(length)) if reverse else range(length):
    ref, rows[k] = step(ref, xs[k], p)
  stacked = sc.stack(rows) if length else sc.const(np.zeros((0, 2)))
  point = [np.array([0.2, -0.4]), np.linspace(0.1, 0.3, length), np.array([0.7, 0.9])]
  for wrt in (c, xs, p):
    for actual, expected in ((final, ref), (ys, stacked)):
      got, want = evaluate([c, xs, p], [sc.jacobian(actual, wrt), sc.jacobian(expected, wrt)], point)
      np.testing.assert_allclose(got, want, atol=1e-12)


def check_derivatives(inputs, outputs, point):
  from scaly.ad.derivatives import finite_difference

  for k, wrt in enumerate(inputs):
    if not wrt.type.dtype.is_floating:
      continue
    for out in outputs:
      seed = sc.const(np.ones(wrt.shape), dtype=wrt.type.dtype)
      jac, single = evaluate(inputs, [sc.jacobian(out, wrt), sc.jvp(out, wrt, seed)], point)

      def at(value):
        return evaluate(inputs, [out], [*point[:k], value, *point[k + 1 :]])

      fd = finite_difference(at, point[k]).reshape(out.size, wrt.size)
      np.testing.assert_allclose(jac, fd, rtol=2e-5, atol=2e-7)
      np.testing.assert_allclose(single.reshape(-1), jac @ np.ones(wrt.size), atol=1e-11)


@pytest.mark.parametrize("bound,limit", [(0, 5.0), (6, -1.0), (6, 2.5), (6, 100.0)])
def test_while_primal_steps(bound, limit):
  @sc.function
  def cond(c: sc.Vector2d, p: sc.Vector2d, limit: sc.Scalar64) -> Annotated[sc.DenseTensor, sc.TensorType((), sc.dtypes.bool_), "go"]:
    return c[1] < limit

  @sc.function
  def step(c: sc.Vector2d, p: sc.Vector2d, limit: sc.Scalar64):
    return sc.stack([c[0].sin() * p[0] + p[1], c[1] + 1.0])

  c, p, lim = sc.sym("c", 2), sc.sym("p", 2), sc.sym("limit", ())
  out, count = sc.while_loop(cond, step, c, max_iter=bound, params=(p, lim))
  steps = min(bound, max(0, int(np.ceil(limit))))
  ref = c
  for _ in range(steps):
    ref = step(ref, p, lim)
  point = [np.array([0.2, 0.0]), np.array([0.7, 0.1]), np.array(limit)]
  jac, expected = evaluate([c, p, lim], [sc.jacobian(out, c), sc.jacobian(ref, c)], point)
  np.testing.assert_allclose(jac, expected, atol=1e-12)
  check_derivatives([c, p, lim], [out], point)


@pytest.mark.parametrize(("reverse", "trip"), [(False, 0), (False, 3), (True, 3), (False, 9), (True, 9)])
def test_trip_index_windows_mixed_carries_and_trajectories(reverse, trip):
  from scaly.function.model import as_concrete
  from scaly.function.sugar import _loop_node

  i64 = sc.TensorType((), sc.dtypes.int64)
  boolean = sc.TensorType((), sc.dtypes.bool_)

  @sc.function
  def step(
    c: sc.Vector2d,
    n: Annotated[sc.Expr[np.ndarray], i64],
    b: Annotated[sc.Expr[np.ndarray], boolean],
    k: Annotated[sc.Expr[np.ndarray], i64],
    x: sc.Scalar64,
    p: sc.Vector2d,
  ):
    cn = sc.where(b, c * p + x, c + p * x) + 0.01 * k.cast(sc.dtypes.float64)
    return cn, n + 1, ~b, c * x

  c, x, p, t = sc.sym("c", 2), sc.sym("xs", 10), sc.sym("p", 2), sc.sym("trip", ())
  body = as_concrete(step)
  attrs = dict(n_carry=3, length=4, starts=(1, 0), strides=(2, 0), index=True, reverse=reverse)
  args = (c, sc.const(np.int64(0)), sc.const(np.bool_(True)), x, p, t.cast(sc.dtypes.int64))
  out = [_loop_node(body, None, args, attrs, i) for i in (0, 3, 5)]
  check_derivatives([c, x, p, t], out, [np.array([0.2, -0.3]), np.linspace(0.1, 0.5, 10), np.array([0.7, 0.8]), np.array(float(trip) + 0.25)])
  tangent = sc.jvp(out[0], c, sc.const(np.ones(2)))
  from scaly.ir.expr import topo, ExprOp

  loop = next(node for node in topo((tangent,)) if node.op == ExprOp.LOOP)
  assert loop.attrs["n_carry"] == 4


@pytest.mark.parametrize("kind", ["scan", "while"])
def test_nested_loop_and_loop_inside_map(kind):
  boolean = sc.TensorType((), sc.dtypes.bool_)

  @sc.function
  def inner(c: sc.Vector2d, p: sc.Vector2d):
    return (c * p).sin() + 0.1

  @sc.function
  def cond(c: sc.Vector2d, p: sc.Vector2d) -> Annotated[sc.Expr[np.ndarray], boolean, "go"]:
    return c[0] < 0.9

  @sc.function
  def outer(c: sc.Vector2d, p: sc.Vector2d):
    if kind == "scan":
      return sc.scan(inner, c, (sc.broadcast(p),), length=3)[0]
    return sc.while_loop(cond, inner, c, max_iter=3, params=(p,))[0]

  @sc.function
  def nested(x: sc.Vector2d, p: sc.Vector2d):
    return sc.scan(outer, x, (sc.broadcast(p),), length=2)[0]

  xs, p = sc.sym("xs", (3, 2)), sc.sym("p", 2)
  y = sc.vmap(nested, 3)(xs, sc.broadcast(p))
  check_derivatives([xs, p], [y], [np.array([[0.2, 0.3], [0.4, -0.1], [1.0, 0.5]]), np.array([0.7, 0.8])])


@pytest.mark.parametrize("dtype", [sc.dtypes.int64, sc.dtypes.bool_])
def test_nonfloating_carry_with_floating_stacked_output(dtype):
  """Port of devrush test_loop_edge_cases.py's non-float scan carry test."""

  @sc.function
  def step(c: Annotated[sc.DenseTensor, sc.TensorType((), dtype)], x: sc.Scalar64):
    if dtype == sc.dtypes.int64:
      return c + 1, x * c.cast(sc.dtypes.float64)
    return ~c, sc.where(c, x, -x)

  c, x = sc.sym("c", ()), sc.sym("xs", 4)
  _, (ys,) = sc.scan(step, c.cast(dtype), (x,), length=4)
  init = np.array(2.0) if dtype == sc.dtypes.int64 else np.array(1.0)
  jac = evaluate([c, x], [sc.jacobian(ys, x)], [init, np.arange(4.0)])
  np.testing.assert_array_equal(jac, np.diag([2.0, 3.0, 4.0, 5.0] if dtype == sc.dtypes.int64 else [1.0, -1.0, 1.0, -1.0]))


def test_symbolic_seeds_and_forward_over_forward():
  """Port of devrush test_multiseed_loops.py's arbitrary seeds and nested forward tests."""
  from scaly.ad.forward import jvp_many

  @sc.function
  def step(c: sc.Vector2d, x: sc.Scalar64):
    return (c + x).sin()

  c, x, s = sc.sym("c", 2), sc.sym("xs", 3), sc.sym("seeds", (3, 2))
  out, _ = sc.scan(step, c, (x,), length=3)
  deriv = jvp_many(out, c, s)
  jac = sc.jacobian(out, c)
  got, want = evaluate(
    [c, x, s], [deriv, s @ jac.T], [np.array([0.2, 0.4]), np.array([0.1, 0.3, 0.2]), np.array([[1.0, 2.0], [0.0, 0.0], [-0.5, 0.7]])]
  )
  np.testing.assert_allclose(got, want, atol=1e-12)
  check_derivatives([c, x], [jac], [np.array([0.2, 0.4]), np.array([0.1, 0.3, 0.2])])


def test_tangent_support_and_sparsity_follow_loop_fixed_point():
  @sc.function
  def shift(c: sc.Vector3d, x: sc.Scalar64):
    return sc.stack([c[1], c[0] * x, c[2]])

  c, x = sc.sym("c", 3), sc.sym("xs", 4)
  final, _ = sc.scan(shift, c, (x,), length=4)
  tangent = sc.jvp(final, c, sc.const(np.array([1.0, 0.0, 0.0])))
  assert tangent.support == frozenset({0, 1})
  pattern = sc.jacobian_sparsity(tangent, x)
  assert set(pattern.rows) == {0, 1}
  check_derivatives([c, x], [final], [np.array([0.2, 0.3, 0.0]), np.array([0.4, 0.5, 0.6, 0.7])])


@pytest.mark.parametrize("shape", [(), (2, 2)])
def test_matrix_slices_and_shared_initial_dependency(shape):
  """Port devrush's carry ranks and shared dependency cases to leading-axis slices."""

  @sc.function
  def step(c: Annotated[sc.DenseTensor, sc.TensorType(shape)], a: sc.Matrix22d, b: sc.Scalar64):
    return (c * a[0, 0]).sin() + a[1, 1] * b, (c * c).sum()

  p = sc.sym("p", 16)
  init = p[: max(1, int(np.prod(shape)))].reshape(shape)
  final, (ys,) = sc.scan(step, init, (p.reshape((4, 2, 2)), sc.window(p, 1, 2)), length=4)
  check_derivatives([p], [final, ys], [np.linspace(0.01, 0.1, 16)])


@pytest.mark.parametrize("dtype", [sc.dtypes.int64, sc.dtypes.bool_])
def test_custom_jvp_with_nonfloating_stacked_output(dtype):
  flag_type = sc.TensorType((), dtype)

  @sc.function
  def raw(
    c: sc.Scalar64, x: sc.Scalar64
  ) -> sc.Tup[Annotated[sc.Scalar64, "cn"], Annotated[sc.Expr[np.ndarray], flag_type, "flag"], Annotated[sc.Scalar64, "y"]]:
    return sc.tup((c * x).sin(), (x > 0.0).cast(dtype), c * c * x)

  @sc.function
  def raw_jvp(
    c: sc.Scalar64, x: sc.Scalar64, dc: sc.Scalar64, dx: sc.Scalar64
  ) -> sc.Tup[Annotated[sc.Scalar64, "dcn"], Annotated[sc.Expr[np.ndarray], flag_type, "dflag"], Annotated[sc.Scalar64, "dy"]]:
    return sc.tup((c * x).cos() * (dc * x + c * dx), sc.const(np.zeros((), dtype=dtype.numpy()), dtype=dtype), 2 * c * x * dc + c * c * dx)

  body = sc.custom_derivative(raw, jvp=raw_jvp)
  c, xs = sc.sym("c", ()), sc.sym("xs", 3)
  final, (_, ys) = sc.scan(body, c, (xs,), length=3)
  ref, rows = c, []
  for k in range(3):
    ref, _, y = raw(ref, xs[k])
    rows.append(y)
  point = [np.array(0.3), np.array([0.5, -0.6, 0.7])]
  for actual, expected in ((final, ref), (ys, sc.stack(rows))):
    for wrt in (c, xs):
      got, want = evaluate([c, xs], [sc.jacobian(actual, wrt), sc.jacobian(expected, wrt)], point)
      np.testing.assert_allclose(got, want, atol=1e-12)
  check_derivatives([c, xs], [final, ys], point)


def test_runtime_index_update_through_an_in_place_scan():
  @sc.function
  def step(carry: sc.Vector4d, pivot: Annotated[sc.DenseTensor, sc.TensorType((), sc.dtypes.int64)], scale: sc.Scalar64):
    return sc.scatter(carry, pivot, sc.gather(carry, pivot) * scale, combine="set")

  initial, pivot, scale = sc.sym("initial", 4), sc.sym("pivot", ()), sc.sym("scale", ())
  index = pivot.cast(sc.dtypes.int64)
  final, _ = sc.scan(step, initial, (sc.broadcast(index), sc.broadcast(scale)), length=3)
  reference = initial
  for _ in range(3):
    reference = step(reference, index, scale)
  point = [np.array([0.2, 0.4, 0.6, 0.8]), np.array(1.25), np.array(0.7)]
  got, want, primal = evaluate([initial, pivot, scale], [sc.jacobian(final, initial), sc.jacobian(reference, initial), final], point)
  np.testing.assert_allclose(got, want, atol=1e-12)
  expected = point[0].copy()
  expected[1] *= 0.7**3
  np.testing.assert_allclose(primal, expected, atol=1e-12)
  run = ConcreteFunction._from_exprs("runtime_update", [initial, pivot, scale], [final], ["initial", "pivot", "scale"], ["final"])
  assert loop_carry_storage(run) == [[4]]


@pytest.mark.parametrize("rolled", [False, True], ids=["static", "rolled"])
@pytest.mark.parametrize("inside", [False, True], ids=["incoming", "created_inside_body"])
def test_select_activity_across_carry(inside, rolled):
  @sc.function
  def step(carry: sc.Vector2d, k: Annotated[sc.DenseTensor, sc.TensorType((), sc.dtypes.int64)]):
    if inside:
      return sc.where(sc.equal(k, 0), sc.where(carry > 0, carry, 0), carry.sqrt())
    return carry.sqrt()

  x = sc.sym("x", 2)
  init = x if inside else sc.where(x > 0, x, 0)
  final, _ = sc.scan(step, init, length=2, index=True, trip=2 if rolled else None)
  reference = init
  for k in range(2):
    reference = step(reference, sc.const(np.int64(k)))
  tangent = sc.jvp(final, x, sc.const(np.ones(2)))
  got, want, many, after = evaluate(
    [x],
    [tangent, sc.jvp(reference, x, sc.const(np.ones(2))), sc.jacobian(final, x), sc.jvp(final.sqrt(), x, sc.const(np.ones(2)))],
    [np.array([-1.0, 16.0])],
  )
  expected = [0.0, 0.125 if inside else 0.03125]
  np.testing.assert_allclose(want, expected, atol=1e-12)
  np.testing.assert_allclose(got, expected, atol=1e-12)
  np.testing.assert_allclose(many, np.diag(expected), atol=1e-12)
  np.testing.assert_allclose(after, [0.0, expected[1] / (2 * np.sqrt(4.0 if inside else 2.0))], atol=1e-12)


def test_while_loop_select_activity_and_second_forward_derivative():
  @sc.function
  def cond(
    a: sc.Vector2d, b: sc.Vector2d, k: Annotated[sc.DenseTensor, sc.TensorType((), sc.dtypes.int64)]
  ) -> Annotated[sc.DenseTensor, sc.TensorType((), sc.dtypes.bool_), "go"]:
    return k < 2

  @sc.function
  def step(a: sc.Vector2d, b: sc.Vector2d, k: Annotated[sc.DenseTensor, sc.TensorType((), sc.dtypes.int64)]):
    return b.sqrt(), a.sqrt()

  x = sc.sym("x", 2)
  (final, _), _ = sc.while_loop(cond, step, (sc.where(x > 0, x, 0), sc.const(np.ones(2))), max_iter=4, index=True)
  first = sc.jvp(final, x, sc.const(np.ones(2)))
  second = sc.jvp(first, x, sc.const(np.ones(2)))
  got, got_second = evaluate([x], [first, second], [np.array([-1.0, 16.0])])
  np.testing.assert_allclose(got, [0.0, 0.03125], atol=1e-12)
  np.testing.assert_allclose(got_second, [0.0, -3.0 / 2048.0], atol=1e-12)


def test_select_activity_on_slices_and_stacked_outputs():
  @sc.function
  def step(carry: sc.Scalar64, u: sc.Scalar64):
    return (carry + u).sqrt(), u.sqrt()

  x = sc.sym("x", 2)
  final, (ys,) = sc.scan(step, sc.const(0.0), (sc.where(x > 0, x, 0),), length=2, trip=2)
  jac, stacked = evaluate([x], [sc.jacobian(final, x), sc.jacobian(ys.sqrt(), x)], [np.array([-1.0, 16.0])])
  np.testing.assert_allclose(jac, [[0.0, 0.125]], atol=1e-12)
  np.testing.assert_allclose(stacked, [[0.0, 0.0], [0.0, 0.03125]], atol=1e-12)


def test_zero_valued_active_tangent_keeps_its_activity():
  @sc.function
  def step(carry: sc.Vector3d, k: Annotated[sc.DenseTensor, sc.TensorType((), sc.dtypes.int64)]):
    return sc.where(sc.equal(k, 0), carry * carry, carry.sqrt())

  x = sc.sym("x", 3)
  init = sc.where(x >= 0, x, 0)
  final, _ = sc.scan(step, init, length=2, index=True, trip=2)
  reference = step(step(init, sc.const(np.int64(0))), sc.const(np.int64(1)))
  got, want = evaluate([x], [sc.jvp(final, x, sc.const(np.ones(3))), sc.jvp(reference, x, sc.const(np.ones(3)))], [np.array([0.0, -1.0, 2.0])])
  np.testing.assert_allclose(got, want, equal_nan=True)
  np.testing.assert_allclose(got, [np.nan, 0.0, 1.0], equal_nan=True)
