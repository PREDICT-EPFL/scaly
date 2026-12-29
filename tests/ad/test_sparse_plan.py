"""Which rows of a sparse Jacobian are computed in reverse, and that they equal forward mode's."""

from typing import Annotated

import numpy as np
import pytest

import scaly as sc
from scaly.ad import sparse as ad_sparse
from scaly.ad.derivatives import finite_difference
from scaly.function.concrete import ConcreteFunction
from scaly.ir.expr import Expr, ExprOp
from scaly.ir.types import CanonicalPattern


def _evaluate(inputs, outputs, point):
  fn = ConcreteFunction._from_exprs("sparse_plan", inputs, outputs, [x.name for x in inputs], [f"out{i}" for i in range(len(outputs))])
  return fn(*point)


@pytest.fixture
def plans(monkeypatch):
  """The (reverse sweeps, forward directions) of each Jacobian the test builds."""
  chosen = []
  plan = ad_sparse._plan

  def record(blocks, result):
    decided = plan(blocks, result)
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
  actual, forward = _evaluate([x], [jac, sc.jacobian(y, x)], [point])
  np.testing.assert_allclose(actual, forward, rtol=1e-12, atol=1e-13)
  np.testing.assert_allclose(actual, finite_difference(lambda v: _evaluate([x], [y], [v]), point), rtol=1e-6, atol=1e-8)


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


@sc.function
def _singular(x: Annotated[sc.VectorXd, 12]):
  return sc.stack([x.sqrt().sum(), x.sum()])


@sc.function
def _smooth(x: Annotated[sc.VectorXd, 12]):
  return sc.stack([x.sum(), 2.0 * x.sum()])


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


@pytest.mark.parametrize(
  "build",
  [
    _singular,
    _singular_scan,
    lambda x: sc.cond(x[1] > 0.0, (_smooth, _singular), x),
    lambda x: sc.const([[1.0, 0.0], [0.0, 1.0]]) @ sc.stack([x.sqrt().sum(), x.sum()]),
    lambda x: sc.vmap(_singular, 1)(x.reshape((1, 12))).ravel(),
  ],
  ids=["call", "scan", "cond", "matmul", "map"],
)
def test_reverse_rows_ignore_infinite_partials_of_other_rows(plans, build):
  x = sc.sym("x", 12)
  jac = sc.to_dense(sc.sparse_jacobian(build(x), x))
  assert plans == [(2, 0)]
  with np.errstate(divide="ignore"):
    expected = np.stack([0.5 / np.sqrt(np.arange(12.0)), np.ones(12)])
  np.testing.assert_allclose(_evaluate([x], [jac], [np.arange(12.0)]), expected, rtol=1e-15)


def test_a_reverse_row_ignores_a_carry_the_loop_ends_without_using(plans):
  x = sc.sym("x", 12)
  jac = sc.to_dense(sc.sparse_jacobian(_unused_final_carry(x), x))
  assert plans == [(1, 0)]
  expected = np.ones(12)
  expected[1:] += 0.5 / np.sqrt(np.arange(1.0, 12.0))
  np.testing.assert_allclose(_evaluate([x], [jac], [np.arange(12.0)])[0], expected, rtol=1e-15)


@pytest.mark.parametrize("batch", [(), (3,)])
@pytest.mark.parametrize("left", [False, True])
def test_reverse_matmul_skips_infinite_coefficients_of_unselected_rows(batch, left):
  x, a = sc.sym("x", (2, 2)), sc.sym("a", (*batch, 2, 2))
  y = x @ a if left else a @ x
  rows = []
  for entry in range(y.size):
    selected = sc.const((np.arange(y.size) == entry).reshape(y.shape))
    (adjoint,) = sc.vjp((y,), (x,), (sc.where(selected, sc.const(np.ones(y.shape)), 0.0),))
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

  narrow = sc.sym("narrow", 16, dtype="float32")
  widened = (sc.cast(narrow, sc.dtypes.float64) * (1 / 3)).sum().reshape((1,))
  jac = sc.to_dense(sc.sparse_jacobian(widened, narrow))
  np.testing.assert_array_equal(_evaluate([narrow], [jac], [np.zeros(16, dtype=np.float32)]), np.full((1, 16), 1 / 3))
  assert plans == [(0, 16)] * 3


@pytest.mark.parametrize(("limit", "expected"), [(16, (1, 0)), (15, (0, 16))])
def test_reverse_mode_respects_a_loops_trajectory_limit(plans, limit, expected):
  x = sc.sym("x", 16)
  final, _ = sc.scan(lambda c, u: (c + u).sin(), sc.const(0.0), (x,), length=16, max_trajectory=limit)
  jac = sc.to_dense(sc.sparse_jacobian(final.reshape((1,)), x))
  assert plans == [expected]
  actual, forward = _evaluate([x], [jac, sc.jacobian(final.reshape((1,)), x)], [np.linspace(-1.0, 1.0, 16)])
  np.testing.assert_allclose(actual, forward, rtol=1e-12)


def test_a_float32_output_of_a_float64_input_keeps_its_dtype(plans):
  x = sc.sym("x", 16)
  jac = sc.sparse_jacobian(sc.sumsqr(sc.cast(x, sc.dtypes.float32)).reshape((1,)), x)
  assert plans == [(1, 0)]
  assert jac.type.dtype == sc.dtypes.float32
  point = np.linspace(-1.0, 1.0, 16)
  np.testing.assert_allclose(_evaluate([x], [sc.to_dense(jac)], [point])[0], 2 * point, rtol=1e-6)


def test_a_long_row_overflows_where_its_gradient_does():
  x = sc.sym("x", 65)
  total = (((x * 1e-200) * 1e200) * 1e200).sum()
  jac, grad = _evaluate([x], [sc.to_dense(sc.sparse_jacobian(total.reshape((1,)), x)), sc.gradient(total, x)], [np.ones(65)])
  np.testing.assert_array_equal(jac[0], grad)
  assert np.isinf(grad).all()
