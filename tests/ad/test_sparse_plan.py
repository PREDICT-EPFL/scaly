"""Which rows of a sparse Jacobian are computed in reverse, and that they equal forward mode's."""

from typing import Annotated

import numpy as np
import pytest

import scaly as sc
from scaly.ad import sparse as ad_sparse
from scaly.ad.derivatives import finite_difference, forward_jacobian
from scaly.ad.reverse import sweep_vjp
from scaly.codegen import render_c_module
from scaly.function.concrete import ConcreteFunction
from scaly.ir.expr import Expr, ExprOp, callees_of, topo
from scaly.ir.program import ProgramOp
from scaly.ir.types import CanonicalPattern
from tests.passes.range.counting import executed


def _evaluate(inputs, outputs, point):
  fn = ConcreteFunction._from_exprs("sparse_plan", inputs, outputs, [x.name for x in inputs], [f"out{i}" for i in range(len(outputs))])
  return fn(*point)


@pytest.fixture
def plans(monkeypatch):
  """The (reverse sweeps, forward directions) of each Jacobian the test builds."""
  chosen = []
  plan = ad_sparse._plan

  def record(blocks, result, mode):
    decided = plan(blocks, result, mode)
    chosen.append((len(decided.seeds), decided.directions - len(decided.seeds)))
    return decided

  monkeypatch.setattr(ad_sparse, "_plan", record)
  return chosen


def _rollout(u):
  @sc.function
  def step(c: sc.Vector2d, u: sc.Scalar64):
    return sc.stack([c[0] + 0.1 * c[1], c[1] + 0.1 * (u - c[0].sin())])

  return sc.scan(step, sc.const([0.1, 0.0]), (u,), length=u.size)[0]


def _network(rows):
  rng = np.random.default_rng(0)
  weights = [rng.normal(size=shape) for shape in ((6, 12), (rows, 6))]
  return lambda x: sc.const(weights[1]) @ (sc.const(weights[0]) @ x).tanh()


def _mapped(rows):
  @sc.function
  def stage(x: Annotated[sc.VectorXd, 8], u: Annotated[sc.VectorXd, 4]):
    return _network(rows)(sc.concat([x, u]))

  return lambda z: sc.vmap(stage, 3)(z[:24].reshape((3, 8)), z[24:].reshape((3, 4))).ravel()


@sc.function
def _local(x: sc.Vector2d):
  return x.sin() * x[::-1]


@sc.function
def _mixed_stage(x: Annotated[sc.VectorXd, 12]):
  return sc.concat([x.sin(), sc.sumsqr(x).reshape((1,))])


@sc.function
def _wide_stage(x: Annotated[sc.VectorXd, 20]):
  return (x.sin() * x[::-1]).sum()


@pytest.mark.parametrize(
  ("build", "n", "expected"),
  [
    (_rollout, 16, (2, 0)),
    (_rollout, 8, (0, 8)),
    (lambda x: sc.concat([x.sin(), sc.sumsqr(x).reshape((1,))]), 16, (1, 1)),
    (lambda x: sc.concat([sc.vmap(_local, 10)(x.reshape((10, 2))).ravel(), (x * x).sum().reshape((1,))]), 20, (1, 2)),
    (_mapped(2), 36, (2, 0)),
    (_mapped(3), 36, (0, 12)),
    (lambda x: sc.vmap(_mixed_stage, 3)(x.reshape((3, 12))).ravel(), 36, (1, 1)),
  ],
  ids=["terminal state", "short rollout", "diagonal and dense row", "stages and budget", "wide stage", "square stage", "mixed stage"],
)
def test_long_rows_use_reverse_sweeps_when_they_need_fewer_passes(plans, build, n, expected):
  x = sc.sym("x", n)
  y = build(x)
  point = np.linspace(-0.8, 0.9, n)
  jac = sc.to_dense(sc.sparse_jacobian(y, x))
  assert plans == [expected]
  actual, forward = _evaluate([x], [jac, forward_jacobian(y, x)], [point])
  np.testing.assert_allclose(actual, forward, rtol=1e-12, atol=1e-13)
  np.testing.assert_allclose(actual, finite_difference(lambda v: _evaluate([x], [y], [v]), point), rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize(
  ("build", "n", "expected"),
  [
    (_rollout, 33, (2, 0)),
    (_rollout, 32, None),
    (lambda x: sc.sumsqr(x), 17, (1, 0)),
    (lambda x: sc.sumsqr(x), 16, None),
    (lambda x: sc.vmap(_wide_stage, 3)(x.reshape((3, 20))), 60, (1, 0)),
  ],
)
def test_a_dense_jacobian_with_few_rows_is_computed_in_reverse(plans, build, n, expected):
  """The last case has three rows in all, but its stages share one sweep instead of being unrolled."""
  x = sc.sym("x", n)
  y = build(x)
  jac = sc.jacobian(y, x)
  assert plans == ([] if expected is None else [expected])
  actual, forward = _evaluate([x], [jac, forward_jacobian(y, x)], [np.linspace(-0.8, 0.9, n)])
  np.testing.assert_allclose(actual, forward, rtol=1e-12, atol=1e-13)


@pytest.mark.parametrize(
  ("build", "n", "forward", "reverse"),
  [
    (_network(5), 12, (0, 12), (5, 0)),
    (lambda x: sc.concat([x.sin(), sc.const([1.0]), sc.sumsqr(x).reshape((1,))]), 16, (0, 16), (2, 0)),
    (_mapped(3), 36, (0, 12), (3, 0)),
    (lambda x: sc.concat([sc.vmap(_local, 10)(x.reshape((10, 2))).ravel(), (x * x).sum().reshape((1,))]), 20, (0, 20), (3, 0)),
  ],
  ids=["dense", "diagonal, constant and dense row", "stages", "stages and budget"],
)
def test_a_jacobian_can_be_forced_into_one_mode(plans, build, n, forward, reverse):
  x = sc.sym("x", n)
  y = build(x)
  jacs = [sc.to_dense(sc.sparse_jacobian(y, x, mode="forward")), sc.to_dense(sc.sparse_jacobian(y, x, mode="reverse"))]
  assert plans == [forward, reverse]
  jacs.append(sc.jacobian(y, x, mode="reverse"))
  assert plans[2:] == [reverse]
  jacs.append(sc.jacobian(y, x, mode="forward"))
  assert len(plans) == 3
  *forced, reference = _evaluate([x], [*jacs, forward_jacobian(y, x)], [np.linspace(-0.8, 0.9, n)])
  for jac in forced:
    np.testing.assert_allclose(jac, reference, rtol=1e-12, atol=1e-13)


@pytest.mark.parametrize("derivative", [sc.jacobian, sc.sparse_jacobian])
def test_a_function_jacobian_takes_a_mode(plans, derivative):
  @sc.function
  def model(x: Annotated[sc.VectorXd, 3]):
    return sc.concat([x.sin(), sc.sumsqr(x).reshape((1,))])

  point = np.array([0.1, 0.2, 0.3])
  expected = np.vstack([np.diag(np.cos(point)), 2 * point])
  for mode in ("reverse", "forward"):
    jac = derivative(model, mode=mode)(point)
    np.testing.assert_allclose(jac if derivative is sc.jacobian else jac.toarray(), expected, rtol=1e-14)
  assert plans[0] == (2, 0)
  assert plans[1:] == ([] if derivative is sc.jacobian else [(0, 3)])
  x = sc.sym("x", 3)
  with pytest.raises(ValueError, match="mode must be one of"):
    derivative(model, wrt="x", of="model", mode="backward")
  with pytest.raises(ValueError, match="mode must be one of"):
    derivative(x.sin(), x, mode="backward")


def test_a_dense_jacobian_computes_each_reverse_row_once():
  w, x = sc.sym("w", (3, 64)), sc.sym("x", 64)
  fn = ConcreteFunction._from_exprs("rows", [w, x], [sc.jacobian(w @ x, x)], ["w", "x"], ["jac"])
  assert executed(render_c_module(fn).program)[ProgramOp.MUL] <= 4 * w.size
  point = np.random.default_rng(0).normal(size=(3, 64))
  np.testing.assert_array_equal(fn(point, np.zeros(64)), point)


def test_a_dense_jacobian_of_a_linear_row_is_a_constant():
  z = sc.sym("z", 8)
  weights = np.random.default_rng(0).normal(size=(6, 8))
  jac = sc.jacobian(sc.const(np.arange(6.0)) @ (sc.const(weights) @ z), z, mode="reverse")
  assert jac.op == ExprOp.CONST
  np.testing.assert_allclose(np.asarray(jac.value), (np.arange(6.0) @ weights)[None], rtol=1e-14)


def test_a_dense_jacobian_of_an_independent_output_keeps_the_output_dtype():
  x, y = sc.sym("x", 5, dtype="float32"), sc.sym("y", dtype="float64")
  assert sc.jacobian(y, x).type.dtype == sc.dtypes.float64


def test_a_dense_jacobian_of_sparse_operands_places_its_reverse_rows(plans):
  inputs = CanonicalPattern((12, 2), tuple(range(12)), tuple(i % 2 for i in range(12)))
  results = CanonicalPattern((2, 3), (0, 1), (2, 0))
  x = Expr(ExprOp.INPUT, type=sc.TensorType((12, 2), pattern=inputs), name="x")
  entries = sc.values(x)
  y = sc.pack(sc.stack([sc.sumsqr(entries), entries.sin().sum()]), results)
  v = sc.sym("v", 12)
  jac = ConcreteFunction._from_exprs("jac", [x], [sc.jacobian(y, x, mode="reverse"), forward_jacobian(y, x)], ["x"], ["a", "b"]).symbolic_call(
    sc.pack(v, inputs)
  )
  assert plans == [(2, 0)]
  actual, forward = _evaluate([v], jac, [np.linspace(-1.0, 1.0, 12)])
  assert np.count_nonzero(actual) == 24
  np.testing.assert_allclose(actual, forward, rtol=1e-14)


def test_reverse_rows_of_sparse_operands_and_their_derivatives_match_forward(plans):
  n = 24
  inputs = CanonicalPattern((n, 2), tuple(range(n)), tuple(i % 2 for i in range(n)))
  results = CanonicalPattern((n + 1, 3), tuple(range(n + 1)), tuple((i + 1) % 3 for i in range(n + 1)))
  v = sc.sym("v", n)
  x = Expr(ExprOp.INPUT, type=sc.TensorType((n, 2), pattern=inputs), name="x")

  def build(entries):
    return sc.concat([(entries.sin() * entries).sum().reshape((1,)), entries[::-1].cos()])

  jac = sc.values(sc.sparse_jacobian(sc.pack(build(sc.values(x)), results), x))
  assert plans == [(1, 1)]

  packed = ConcreteFunction._from_exprs("sparse_operands", [x], [jac], ["x"], ["jac"]).symbolic_call(sc.pack(v, inputs))
  weights = sc.const(np.linspace(1.0, 2.0, packed.size))
  dense = sc.jacobian(build(v), v)
  coordinates = sc.jacobian_sparsity(sc.pack(build(sc.values(x)), results), x).canonicalize()[0]
  entries = (
    np.searchsorted(np.ravel_multi_index((results.rows, results.cols), results.shape), coordinates.rows) * n + np.asarray(coordinates.cols) // 2
  )
  reference = dense.reshape((dense.size,)).gather(entries)
  got = _evaluate([v], [packed, reference, sc.gradient(packed @ weights, v), sc.gradient(reference @ weights, v)], [np.linspace(-1.0, 1.0, n)])
  np.testing.assert_allclose(got[0], got[1], rtol=1e-12, atol=1e-13)
  np.testing.assert_allclose(got[2], got[3], rtol=1e-12, atol=1e-13)


def _singular_scan(x):
  @sc.function
  def step(c: sc.Vector2d, u: sc.Scalar64):
    return sc.stack([c[0] + u.sqrt(), c[1] + u])

  return sc.scan(step, sc.const([0.0, 0.0]), (x,), length=x.size)[0]


def _unused_final_carry(x):
  """Each step adds the square root of the step before, so the last one reaches no output."""

  @sc.function
  def step(total: sc.Scalar64, root: sc.Scalar64, u: sc.Scalar64):
    return sc.tup(total + root + u, u.sqrt())

  (total, _), _ = sc.scan(step, (sc.const(0.0), sc.const(0.0)), (x[::-1],), length=x.size)
  return total.reshape((1,))


def test_reverse_rows_ignore_infinite_partials_of_other_rows(plans):
  x = sc.sym("x", 12)
  jac = sc.to_dense(sc.sparse_jacobian(_singular_scan(x), x))
  assert plans == [(2, 0)]
  with np.errstate(divide="ignore"):
    expected = np.stack([0.5 / np.sqrt(np.arange(12.0)), np.ones(12)])
  np.testing.assert_allclose(_evaluate([x], [jac], [np.arange(12.0)]), expected, rtol=1e-15)


def test_a_reverse_row_of_stacked_outputs_ignores_infinite_partials_of_the_others(plans):
  @sc.function
  def step(total: sc.Scalar64, u: sc.Scalar64):
    return total + u, sc.stack([total + u, u.sqrt()])

  x = sc.sym("x", 12)
  _, (stacked,) = sc.scan(step, sc.const(0.0), (x,), length=12)
  jac = sc.to_dense(sc.sparse_jacobian(stacked[-1, :1], x))
  assert plans == [(1, 0)]
  np.testing.assert_array_equal(_evaluate([x], [jac], [np.arange(12.0)]), np.ones((1, 12)))


def test_a_reverse_row_ignores_a_carry_the_loop_ends_without_using(plans):
  x = sc.sym("x", 12)
  jac = sc.to_dense(sc.sparse_jacobian(_unused_final_carry(x), x))
  assert plans == [(1, 0)]
  expected = np.ones(12)
  expected[1:] += 0.5 / np.sqrt(np.arange(1.0, 12.0))
  np.testing.assert_allclose(_evaluate([x], [jac], [np.arange(12.0)])[0], expected, rtol=1e-15)


@pytest.mark.parametrize("left", [False, True])
def test_reverse_matmul_skips_infinite_coefficients_of_unselected_rows(left):
  x, a = sc.sym("x", (2, 2)), sc.sym("a", (3, 2, 2))
  y = x @ a if left else a @ x
  rows = []
  for entry in range(y.size):
    selected = sc.const((np.arange(y.size) == entry).reshape(y.shape))
    (adjoint,) = sweep_vjp((y,), (x,), (sc.where(selected, sc.const(np.ones(y.shape)), 0.0),))
    rows.append(adjoint.ravel())
  coefficient = np.broadcast_to([[1.0, np.inf], [2.0, 3.0]] if left else [[1.0, 2.0], [np.inf, 3.0]], a.shape)
  expected = np.zeros((*y.shape, 2, 2))
  for index in np.ndindex(*y.shape):
    *lead, i, j = index
    for k in range(2):
      expected[(*index, *((i, k) if left else (k, j)))] = coefficient[(*lead, *((k, j) if left else (i, k)))]
  got = _evaluate([x, a], [sc.stack(rows)], [np.ones((2, 2)), coefficient])
  np.testing.assert_array_equal(got, expected.reshape(y.size, 4))


def test_reverse_mode_is_refused_where_it_would_change_the_derivative(plans):
  leaf = Annotated[sc.VectorXd, 16]

  @sc.function
  def total(x: leaf):
    return sc.sumsqr(x)

  @sc.function(bare=True)
  def push(x, dx):
    return (3 * x * dx).sum()

  @sc.function(bare=True)
  def save(x):
    return sc.sumsqr(x), x

  @sc.function(bare=True)
  def pull(x, dy):
    return 5 * x * dy

  x = sc.sym("x", 16)
  point = np.linspace(0.1, 1.0, 16)
  for custom, factor in ((sc.custom_derivative(total, jvp=push), 3), (sc.custom_derivative(total, fwd=save, bwd=pull), 2)):

    @sc.function
    def nested(x: leaf):
      return custom(x).reshape((1,))

    jac = sc.to_dense(sc.sparse_jacobian(nested(x), x))
    np.testing.assert_allclose(_evaluate([x], [jac], [point])[0], factor * point)

    mapped = sc.vmap(custom, 1)(x.reshape((1, 16))).ravel()
    jac = sc.to_dense(sc.sparse_jacobian(mapped, x))
    np.testing.assert_allclose(_evaluate([x], [jac], [point])[0], factor * point)

  narrow = sc.sym("narrow", 16, dtype="float32")
  widened = (sc.cast(narrow, sc.dtypes.float64) * (1 / 3)).sum().reshape((1,))
  jac = sc.to_dense(sc.sparse_jacobian(widened, narrow))
  np.testing.assert_array_equal(_evaluate([narrow], [jac], [np.zeros(16, dtype=np.float32)]), np.full((1, 16), 1 / 3))

  scale = 1.0 + 2.0**-26
  narrowed = (sc.cast(x * scale, sc.dtypes.float32) - sc.cast(x, sc.dtypes.float32)).sum().reshape((1,))
  jac = sc.to_dense(sc.sparse_jacobian(narrowed, x))
  np.testing.assert_array_equal(_evaluate([x], [jac], [point]), np.zeros((1, 16)))
  assert plans == [(0, 16)] * 6


@pytest.mark.parametrize(("limit", "expected"), [(16, (1, 0)), (15, (0, 16))])
def test_reverse_mode_respects_a_loops_trajectory_limit(plans, limit, expected):
  x = sc.sym("x", 16)
  final, _ = sc.scan(lambda c, u: (c + u).sin(), sc.const(0.0), (x,), length=16, max_trajectory=limit)
  jac = sc.to_dense(sc.sparse_jacobian(final.reshape((1,)), x))
  assert plans == [expected]
  actual, forward = _evaluate([x], [jac, forward_jacobian(final.reshape((1,)), x)], [np.linspace(-1.0, 1.0, 16)])
  np.testing.assert_allclose(actual, forward, rtol=1e-12)


@pytest.mark.parametrize("n", [4, 5])
def test_integer_and_boolean_values_are_refused_whatever_the_mode(n):
  x = sc.sym("x", n, dtype="int64")
  with pytest.raises(TypeError, match="have no tangent"):
    sc.sparse_jacobian(sc.cast(x, sc.dtypes.float64).sum().reshape((1,)), x)
  y = sc.sym("y", n)
  with pytest.raises(TypeError, match="have no tangent"):
    sc.jacobian(y[0] > 0.0, y)
  with pytest.raises(TypeError, match="have no tangent"):
    sc.jacobian(y[0] > 0.0, y, mode="reverse")


def test_a_long_row_overflows_where_its_gradient_does():
  x = sc.sym("x", 65)
  total = (((x * 1e-200) * 1e200) * 1e200).sum()
  jac, grad = _evaluate([x], [sc.to_dense(sc.sparse_jacobian(total.reshape((1,)), x)), sc.gradient(total, x)], [np.ones(65)])
  np.testing.assert_array_equal(jac[0], grad)
  assert np.isinf(grad).all()
  row = total.reshape((1,))
  forced = [sc.jacobian(row, x, mode="forward"), sc.to_dense(sc.sparse_jacobian(row, x, mode="forward"))]
  np.testing.assert_allclose(_evaluate([x], forced, [np.ones(65)]), np.full((2, 1, 65), 1e200), rtol=1e-14)


def test_a_forced_reverse_jacobian_follows_the_gradient_where_the_modes_differ():
  @sc.function
  def total(x: Annotated[sc.VectorXd, 3]):
    return sc.sumsqr(x)

  @sc.function(bare=True)
  def save(x):
    return sc.sumsqr(x), x

  @sc.function(bare=True)
  def pull(x, dy):
    return 5 * x * dy

  x = sc.sym("x", 3)
  custom = sc.custom_derivative(total, fwd=save, bwd=pull)
  point = np.array([1.0, 2.0, 3.0])
  for derivative in (sc.jacobian, sc.sparse_jacobian):
    jacs = [sc.to_dense(derivative(custom(x).reshape((1,)), x, mode=mode)) for mode in ("forward", "reverse")]
    np.testing.assert_allclose(np.concatenate(_evaluate([x], jacs, [point])), [2 * point, 5 * point])

  final, _ = sc.scan(lambda c, u: (c + u).sin(), sc.const(0.0), (x,), length=3, max_trajectory=2)
  for derivative in (sc.jacobian, sc.sparse_jacobian):
    with pytest.raises(ValueError, match="max_trajectory"):
      derivative(final.reshape((1,)), x, mode="reverse")


@pytest.mark.parametrize("left", [False, True])
@pytest.mark.parametrize("stored", [False, True])
@pytest.mark.parametrize("batched", [False, True])
def test_a_reverse_product_skips_the_zeros_of_a_constant(plans, left, stored, batched):
  """One output is always zero, where the square root has an infinite partial. It is the first, and
  in a second batch entry the last."""
  n = 8
  coefficient = np.ones((n, 2))
  coefficient[:, 0] = 0.0
  if batched:
    coefficient = np.stack([coefficient, coefficient[:, ::-1]])
  x = sc.sym("x", n)
  positive = sc.where(x > 0.0, x, 0.0)
  if stored:
    positive = sc.pack(positive, CanonicalPattern((n, n), tuple(range(n)), tuple(range(n))))
  y = sc.const(coefficient.swapaxes(-1, -2)) @ positive if left else positive @ sc.const(coefficient)
  jac = sc.to_dense(sc.sparse_jacobian(y.sqrt().sum().reshape((1,)), x))
  assert plans == [(1, 0)]
  point = np.arange(1.0, n + 1)
  expected = (1.0 if batched else 0.5) / np.sqrt(point if stored else np.full(n, point.sum()))
  np.testing.assert_allclose(_evaluate([x], [jac], [point])[0], expected, rtol=1e-15)


def test_a_masked_product_is_inactive_where_only_a_zero_connects_an_input():
  x, choose = sc.sym("x", 6), sc.sym("choose", ())
  coefficient = np.array([[1.0, 0.0]] + [[0.0, 1.0]] * 5)
  y = sc.where(sc.stack([choose > 0.0, choose <= 0.0]), x.sqrt() @ sc.const(coefficient), 0.0).sum()
  (adjoint,) = sweep_vjp((y,), (x,), (sc.const(1.0),))
  np.testing.assert_allclose(_evaluate([x, choose], [adjoint], [np.array([0.0] + [4.0] * 5), -1.0]), [0.0] + [0.25] * 5)


@pytest.mark.parametrize("sweep_first", [False, True])
@pytest.mark.parametrize("structure", ["call", "vmap", "cond", "scan"])
def test_only_the_sweeps_of_a_jacobian_keep_conditions_on_dense_products(sweep_first, structure):
  """An ordinary gradient of a rectifier keeps the plain product, also when a sweep went through the same callee."""

  @sc.function
  def layer(x: Annotated[sc.VectorXd, 6], w: Annotated[sc.MatrixXd, (6, 5)]):
    return sc.maximum(x @ w, 0.0).sum()

  x, w = sc.sym("x", (2, 6)), sc.sym("w", (6, 5))
  rows = {
    "call": lambda: sc.stack([layer(x[0], w), layer(x[1], w)]),
    "vmap": lambda: sc.vmap(layer, 2)(x, w),
    "cond": lambda: sc.stack([sc.cond(x[i, 0] > 0.0, (layer, lambda x, w: layer(x, w) + 1.0), x[i], w) for i in range(2)]),
    "scan": lambda: sc.scan(lambda total, row: (total + layer(row, w), layer(row, w)), sc.const(0.0), (x,), length=2)[1][0],
  }[structure]()
  total = sc.where(rows > 0.0, rows, 0.0).sum()

  def conditioned(expr):
    found, pending = 0, [expr]
    while pending:
      for node in topo((pending.pop(),)):
        found += node.op == ExprOp.MATMUL and len(node.args) > 2
        pending.extend(result for callee in callees_of(node) for result in callee.results)
    return found

  build = {False: lambda: sc.gradient(total, w), True: lambda: sc.jacobian(total, w, mode="reverse")}
  built = {sweep: build[sweep]() for sweep in (sweep_first, not sweep_first)}
  assert not conditioned(built[False]) and conditioned(built[True])
  rng = np.random.default_rng(0)
  xv, wv = rng.normal(size=(2, 6)), rng.normal(size=(6, 5))
  grad, jac = _evaluate([x, w], [built[False], built[True]], [xv, wv])
  expected = xv.T @ (xv @ wv > 0.0)
  np.testing.assert_allclose(jac, expected.reshape(1, 30), rtol=1e-13)
  np.testing.assert_allclose(grad, expected, rtol=1e-13)


def test_a_masked_product_keeps_its_width_in_a_second_derivative():
  n = 12
  a, b, z, x = sc.sym("a", (n, n)), sc.sym("b", (n, n)), sc.sym("z", (n, n)), sc.sym("x", n)
  product = sc.where(z > 0.0, a @ (b * x.reshape((n, 1))), 0.0)
  (adjoint,) = sweep_vjp((product,), (a,), (sc.const(np.ones((n, n))),))
  assert max(node.size for node in topo((adjoint,))) <= n * n
  expected = lambda z, b, x: (z > 0.0).astype(float) @ (b * x[:, None]).T
  rng = np.random.default_rng(0)
  zv, bv, xv = rng.normal(size=(n, n)), rng.normal(size=(n, n)), rng.normal(size=n)
  np.testing.assert_allclose(_evaluate([z, b, x], [adjoint], [zv, bv, xv]), expected(zv, bv, xv), rtol=1e-13)


def test_second_derivatives_of_a_masked_product_match_its_unrolled_form():
  x = sc.sym("x", 9)
  a, b = x.sin().reshape((3, 3)), (x * x).reshape((3, 3))
  chosen = a > 0.0
  unrolled = sc.stack([sc.stack([sc.stack([a[i, k] * b[k, j] for k in range(3)]).sum() for j in range(3)]) for i in range(3)])
  outputs = []
  for product in (a @ b, unrolled):
    (grad,) = sweep_vjp((sc.sumsqr(sc.where(chosen, product, 0.0)),), (x,), (sc.const(1.0),))
    outputs += [sc.jacobian(grad, x), sc.gradient(grad @ sc.const(np.arange(1.0, 10.0)), x)]
  hessian, product, expected, expected_product = _evaluate([x], outputs, [np.linspace(-2.0, 2.5, 9)])
  np.testing.assert_allclose(hessian, expected, rtol=1e-12, atol=1e-13)
  np.testing.assert_allclose(product, expected_product, rtol=1e-12, atol=1e-13)
