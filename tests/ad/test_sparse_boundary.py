"""Sparse derivatives retain stored coordinates through calls and mapped helpers."""

from typing import Annotated
import numpy as np
import pytest
from scipy import sparse

import scaly as sc
from scaly.ad.forward import jvp, jvp_many
from scaly.ad.derivatives import gradient
from scaly.ad.reverse import vjp
from scaly.ad.sparse import _sparse_hessian as sparse_hessian, _sparse_jacobian as sparse_jacobian
from scaly.ad.sparsity import jacobian_sparsity
from scaly.function.concrete import ConcreteFunction
from scaly.function.sugar import _mapped_call, vmap
from scaly.ir import expr as e
from scaly.ir.layout import SparseLayout
from scaly.ir.types import CanonicalPattern, TensorType, stored_indices


def _input(name, pattern, batch=()):
  return e.Expr(e.ExprOp.INPUT, type=TensorType((*batch, *pattern.shape), pattern=pattern), name=name)


def _evaluate(name, inputs, outputs, values):
  names = []
  for x in inputs:
    assert x.name is not None
    names.append(x.name)
  fn = ConcreteFunction._from_exprs(name, inputs, outputs, names, [f"out{i}" for i in range(len(outputs))])
  actuals = [
    sparse.coo_array((value.reshape(-1), np.unravel_index(stored_indices(x.type), x.shape)), shape=x.shape) if x.type.pattern is not None else value
    for x, value in zip(inputs, values, strict=True)
  ]
  results: list[np.ndarray] = []
  for result in fn._flat_numerical_call(*actuals):
    assert isinstance(result, np.ndarray)
    results.append(result)
  return results


@pytest.mark.parametrize("mapped", [False, True])
def test_sparse_call_seed_and_adjoint_storage_match_numpy(mapped):
  pattern = CanonicalPattern((3, 4), (0, 1, 2), (3, 0, 2))
  formal = _input("sparse_ad_formal", pattern)
  assert formal.name is not None
  callee = ConcreteFunction._from_exprs("sparse_ad_body", [formal], [formal.sin()], [formal.name], ["y"])
  shape = (2,) if mapped else ()
  x = _input("sparse_ad_outer", pattern, shape)
  call = vmap(callee, 2).symbolic_call(x) if mapped else callee.symbolic_call(x)
  seed_values = e.Expr.const(np.arange(1.0, x.type.storage_size + 1).reshape(x.type.storage_shape))
  seed = e.pack(seed_values, pattern, shape=x.shape)
  tangent = jvp(call, x, seed)
  cotangent = e.pack(seed_values * 2, pattern, shape=x.shape)
  adjoint = vjp((call,), (x,), (cotangent,))[0]
  assert tangent.type.pattern is pattern and adjoint.type.pattern is pattern
  xval = np.arange(x.type.storage_size, dtype=float).reshape(x.type.storage_shape) / 5
  got = _evaluate(f"sparse_ad_call_{mapped}", [x], [e.values(tangent), e.values(adjoint)], [xval])
  expected = np.cos(xval) * np.arange(1.0, x.type.storage_size + 1).reshape(x.type.storage_shape)
  np.testing.assert_allclose(got[0], expected)
  np.testing.assert_allclose(got[1], expected * 2)


def test_sparse_seed_batches_and_compact_jacobian_use_stored_columns():
  pattern = CanonicalPattern((100_000, 100_000), (0, 20, 99_999), (1, 50, 99_998))
  x = _input("sparse_ad_large", pattern)
  result = e.values(x.sin())
  seeds = e.pack(e.Expr.const(np.eye(3)), pattern, shape=(3, *x.shape))
  tangent = jvp_many(result, x, seeds)
  compact = sparse_jacobian(result, x)
  assert compact.sparsity.shape == (3, 10_000_000_000)
  assert compact.sparsity.nnz == 3 and compact.coloring_width == 1
  got = _evaluate("sparse_ad_large", [x], [tangent, compact.values], [np.array([0.2, -0.5, 1.2])])
  np.testing.assert_allclose(got[0], np.diag(np.cos([0.2, -0.5, 1.2])))
  np.testing.assert_allclose(got[1], np.cos([0.2, -0.5, 1.2]))


def test_sparse_mapped_multiseeds_and_incidence_use_stored_windows():
  pattern = CanonicalPattern((3, 4), (0, 1, 2), (3, 0, 2))
  formal = _input("sparse_ad_many_formal", pattern)
  assert formal.name is not None
  callee = ConcreteFunction._from_exprs("sparse_ad_many_body", [formal], [formal.sin()], [formal.name], ["y"])
  x = _input("sparse_ad_many_outer", pattern, (2,))
  result = vmap(callee, 2).symbolic_call(x)
  seed_values = np.array([[[1, -2, 0.5], [3, 2, 1]], [[0, 0, 0], [0, 0, 0]], [[-1, 4, 2], [-3, 1, 0.5]]], dtype=float)
  seeds = e.pack(e.Expr.const(seed_values), pattern, shape=(3, *x.shape))
  tangent = jvp_many(result, x, seeds)
  compact = sparse_jacobian(e.values(result), x)
  xval = np.arange(6, dtype=float).reshape(2, 3) / 5
  got = _evaluate("sparse_ad_many", [x], [e.values(tangent), compact.values], [xval])
  np.testing.assert_allclose(got[0], seed_values * np.cos(xval))
  np.testing.assert_allclose(got[1], np.cos(xval).reshape(-1))
  assert compact.sparsity.rows == tuple(range(6))
  assert compact.sparsity.cols == (3, 4, 10, 15, 16, 22)


def test_sparse_union_intersection_and_broadcast_adjoint_match_numpy():
  pattern = CanonicalPattern((2, 3), (0, 1, 1), (2, 0, 2))
  other = CanonicalPattern((2, 3), (0, 1), (0, 2))
  x, z = _input("sparse_ad_union_x", pattern), _input("sparse_ad_union_z", other)
  scale = e.Expr.sym("sparse_ad_scale")
  result = (x.sin() + z) * x * scale
  cot = e.pack(e.Expr.const([1.0, 2.0, 3.0]), pattern)
  dx, dz, ds = vjp((result,), (x, z, scale), (cot,))
  assert dx.type.pattern is pattern and dz.type.pattern is other
  xv, zv = np.array([0.2, -0.5, 1.2]), np.array([2.0, 3.0])
  got = _evaluate("sparse_ad_union", [x, z, scale], [e.values(dx), e.values(dz), ds], [xv, zv, np.array(0.7)])
  coefficient = np.array([0.0, 0.0, zv[1]])
  expected_dx = (np.sin(xv) + coefficient + xv * np.cos(xv)) * [1, 2, 3] * 0.7
  np.testing.assert_allclose(got[0], expected_dx)
  np.testing.assert_allclose(got[1], [0, xv[2] * 3 * 0.7])
  np.testing.assert_allclose(got[2], np.sum((np.sin(xv) + coefficient) * xv * [1, 2, 3]))


def test_sparse_gradient_and_hessian_keep_logical_coordinates_without_dense_storage():
  pattern = CanonicalPattern((100_000, 100_000), (0, 20, 99_999), (1, 50, 99_998))
  x = _input("sparse_ad_quadratic", pattern)
  objective = (x * x).sum()
  grad = gradient(objective, x)
  hess = sparse_hessian(objective, x)
  assert grad.type.pattern is pattern
  entries = [1, 2_000_050, 9_999_999_998]
  assert hess.sparsity.rows == hess.sparsity.cols == tuple(entries)
  got = _evaluate("sparse_ad_quadratic", [x], [e.values(grad), hess.values], [np.array([0.2, -0.5, 1.2])])
  np.testing.assert_allclose(got[0], [0.4, -1, 2.4])
  np.testing.assert_allclose(got[1], [2, 2, 2])


@pytest.mark.parametrize(("n", "layout", "triangle"), [(72, "csr", "full"), (72, "csc", "upper"), (72, "csr", "lower"), (32, "csc", "full")])
def test_sparse_input_arrow_hessian_recovers_in_stored_coordinates(monkeypatch, n, layout, triangle):
  from scaly.ad import sparse as ad_sparse

  pattern = CanonicalPattern((n, 2), tuple(range(n)), tuple(i % 2 for i in range(n)))
  leaf = Annotated[sc.AnyTensor, TensorType(pattern.shape, pattern=pattern), sc.Layout(layout)]

  @sc.function(f"sparse_input_arrow_{triangle}")
  def loss(x: leaf):
    z = sc.values(x)
    hub, tail = z[1], z[2:-1]
    return hub * sc.where(tail > 0, tail.sin(), 0.0).sum() + sc.sumsqr(z[1:-1])

  build = ad_sparse._sparse_jacobian_colored

  def count_directions(expr, wrt, sparsity, colors, recovery_indices=None):
    assert max(colors) + 1 == (2 if n == 72 else n - 2)
    return build(expr, wrt, sparsity, colors, recovery_indices)

  monkeypatch.setattr(ad_sparse, "_sparse_jacobian_colored", count_directions)
  point = np.linspace(-0.3, 0.8, n)
  coordinates = pattern.rows, pattern.cols
  x = sparse.coo_array((point, coordinates), shape=pattern.shape)
  compact = sc.sparse_hessian(loss, triangle=triangle, layout=sc.Layout(layout))
  dense = sc.hessian(loss)
  reference = dense(x)
  expected = {"full": reference, "upper": np.triu(reference), "lower": np.tril(reference)}[triangle]
  actual = compact(x)
  assert isinstance(actual, sparse.csr_array | sparse.csc_array)
  assert actual.format == layout
  np.testing.assert_allclose(actual.toarray(), expected, rtol=1e-12, atol=1e-12)

  if n == 72 and triangle == "full":

    @sc.function
    def total(x: leaf):
      return sc.values(compact(x)).sum()

    epsilon = 1e-6
    direction = np.eye(n)
    plus = [dense(sparse.coo_array((point + epsilon * d, coordinates), shape=pattern.shape)).sum() for d in direction]
    minus = [dense(sparse.coo_array((point - epsilon * d, coordinates), shape=pattern.shape)).sum() for d in direction]
    expected_gradient = (np.asarray(plus) - np.asarray(minus)) / (2 * epsilon)
    gradient = sparse.coo_array(sc.gradient(total)(x)).toarray()
    np.testing.assert_allclose(gradient[coordinates], expected_gradient, rtol=1e-6, atol=1e-7)


def test_sparse_input_hessian_keeps_mixed_precision_orientations():
  n = 65
  pattern = CanonicalPattern((n, 2), tuple(range(n)), tuple(i % 2 for i in range(n)))
  leaf = Annotated[sc.AnyTensor, TensorType(pattern.shape, pattern=pattern)]

  @sc.function
  def loss(x: leaf):
    z = sc.values(x)
    return 1e40 * z[0] * sc.cast(sc.cast(z[1:], sc.dtypes.float32).sum(), sc.dtypes.float64)

  x = sparse.coo_array((np.zeros(n), (pattern.rows, pattern.cols)), shape=pattern.shape)
  expected = sc.hessian(loss)(x)
  assert expected[0, 3] == 1e40
  assert np.isinf(expected[3, 0])
  for triangle in ("full", "upper"):
    numerical = sparse.coo_array(sc.sparse_hessian(loss, triangle=triangle)(x)).toarray()
    np.testing.assert_array_equal(numerical, expected if triangle == "full" else np.triu(expected))


@pytest.mark.parametrize("shape", [(), (3,), (2, 1)])
def test_sparse_forward_broadcast_keeps_seed_axis_separate(shape):
  import scaly as sc

  pattern = CanonicalPattern((2, 3), (0, 1), (0, 1))
  leaf = Annotated[sc.Expr[np.ndarray], shape, "v"]
  fn = sc.Function.build(lambda v: sc.const([3.0, 7.0], pattern=pattern) * v, (leaf,), name="sparse_broadcast_seed")
  actual = np.arange(np.prod(shape), dtype=float).reshape(shape) if shape else np.array(2.0)
  dense = np.zeros(pattern.shape)
  dense[pattern.rows, pattern.cols] = [3.0, 7.0]
  expected = np.stack([(dense * direction.reshape(shape)).reshape(-1) for direction in np.eye(actual.size)], axis=1)
  np.testing.assert_allclose(sc.jacobian(fn)(actual), expected)


@pytest.mark.parametrize("shape", [(2, 3), (100_000, 100_000)])
@pytest.mark.parametrize("mapped", [False, True])
@pytest.mark.parametrize("declared", [False, True])
def test_custom_sparse_rules_bound_relations_by_storage_without_losing_zero_rows(mapped, declared, shape):
  import scaly as sc

  pattern = CanonicalPattern(shape, (0, 1), (0, 1))
  leaf = Annotated[sc.AnyTensor, TensorType(pattern.shape, pattern=pattern), "x", sc.CSR]
  primal = sc.Function.build(lambda x: x * sc.const([1.0, 0.0], pattern=pattern), (leaf,), name="sparse_custom_primal")
  rule = sc.Function.build(
    lambda x, dx: 3 * x * dx,
    (
      leaf,
      Annotated[sc.AnyTensor, TensorType(pattern.shape, pattern=pattern), "dx", sc.CSR],
    ),
    name="sparse_custom_rule",
  )
  domain = (0, shape[1] + 1)
  size = int(np.prod(shape))
  declared_pattern = sc.SparsityPattern((size, size), domain, domain)
  ruled = sc.custom_derivative(primal, jvp=rule, sparsity=(lambda *_: declared_pattern) if declared else None)
  fn = sc.vmap(ruled, 2) if mapped else ruled
  data = np.array([[2.0, 5.0], [7.0, 11.0]]) if mapped else np.array([2.0, 5.0])
  logical_size = (2 * size if mapped else size) ** 2
  if logical_size > np.iinfo(np.int64).max:
    with pytest.raises(ValueError, match=rf"logical size {logical_size}.*int64.*#447"):
      sc.sparse_jacobian(fn)
    return
  derivative = sc.sparse_jacobian(fn)
  output_pattern = derivative.sparsity()
  assert output_pattern is not None
  evaluated = derivative(data)
  assert isinstance(evaluated, sparse.csc_array)
  result = evaluated.tocoo()
  entries = np.array([*domain, *(i + size for i in domain)]) if mapped else np.array(domain)
  assert output_pattern.shape == ((2 * size, 2 * size) if mapped else (size, size))
  assert np.isin(output_pattern.rows, entries).all() and np.isin(output_pattern.cols, entries).all()
  rows = np.searchsorted(entries, result.row)
  cols = np.searchsorted(entries, result.col)
  actual = sparse.coo_array((result.data, (rows, cols)), shape=(len(entries), len(entries))).toarray()
  np.testing.assert_allclose(actual, np.diag(3 * data.reshape(-1)))


def test_empty_sparse_mapped_windows_keep_outer_gradient_and_hessian_shapes():
  import scaly as sc

  pattern = CanonicalPattern((2, 3), (), ())
  stage = sc.Function.build(lambda x: x.sin(), (Annotated[sc.AnyTensor, TensorType(pattern.shape, pattern=pattern), "x"],), name="empty_sparse_stage")
  loss = sc.Function.build(
    lambda raw: sc.vmap(stage, 2)(sc.window(raw, 0, 3)).sum(), (Annotated[sc.Expr[np.ndarray], 6, "raw"],), name="empty_sparse_window_loss"
  )
  data = np.arange(6.0)
  grad = sc.gradient(loss)(data)
  assert grad.shape == data.shape
  np.testing.assert_array_equal(grad, np.zeros(6))
  np.testing.assert_array_equal(sc.hessian(loss)(data), np.zeros((6, 6)))


def test_sparse_tangent_broadcast_preserves_seeds_and_shared_pattern_batches():
  pattern = CanonicalPattern((2, 3), (0, 1), (0, 1))
  x = _input("sparse_broadcast_tangent", pattern)
  result = x * e.Expr.const(np.array([2.0, -3.0]).reshape(2, 1, 1))
  seeds = np.arange(10, dtype=float).reshape(5, 2)
  tangent = jvp_many(result, x, e.pack(e.Expr.const(seeds), pattern))
  got = _evaluate("sparse_broadcast_batches", [x], [e.values(tangent)], [np.array([3.0, 7.0])])[0]
  expected = seeds[:, None, :] * np.array([2.0, -3.0])[None, :, None]
  np.testing.assert_allclose(got, expected)


@pytest.mark.parametrize(
  "batch,length,stride,empty",
  [((), 20, 3, False), ((), 3, 0, False), ((2, 3), 3, 7, False), ((2, 3), 3, 0, False), ((), 0, 3, False), ((), 3, 3, True), ((0,), 3, 3, False)],
)
def test_declared_layout_window_jacobian_keeps_local_coloring(monkeypatch, batch, length, stride, empty):
  pattern = CanonicalPattern((3, 4), (), ()) if empty else CanonicalPattern((3, 4), (0, 0, 1, 2, 2), (0, 3, 1, 0, 2))
  order = sc.SparsityPattern(pattern.shape, (2, 0, 2, 0, 1), (2, 0, 0, 3, 1)) if not empty else sc.SparsityPattern(pattern.shape, (), ())
  weights = np.arange(1.0, 13.0).reshape(pattern.shape)
  leaf = Annotated[sc.AnyTensor, TensorType((*batch, *pattern.shape), pattern=pattern), "x", sc.Layout(order)]
  stage = sc.Function.build(lambda x: (sc.to_dense(x.sin()) * weights).sum(), (leaf,), name="layout_window_stage")
  leaf = stage.instantiate().input_spec
  declared = leaf.layouts[0]
  assert isinstance(declared, SparseLayout)
  if pattern.nnz:
    assert not np.array_equal(declared.permutation, declared.inverse_permutation)
  width = leaf.types[0].storage_size
  size = 1 + max(0, length - 1) * stride + width
  raw = sc.sym("layout_window_raw", size)
  result = sc.vmap(stage, length)(sc.window(raw, 1, stride)).ravel()

  def reject_global_coloring(*args, **kwargs):
    pytest.fail("declared-layout window fell back to global coloring")

  monkeypatch.setattr("scaly.ad.sparse._colored", reject_global_coloring)
  compact = sparse_jacobian(result, raw)
  data = np.linspace(-0.8, 0.9, size)
  expected = np.zeros((length, size))
  coefficients = np.broadcast_to(weights[declared.rows, declared.cols], leaf.types[0].storage_shape).reshape(-1)
  for iteration in range(length):
    columns = 1 + iteration * stride + np.arange(width)
    expected[iteration, columns] = coefficients * np.cos(data[columns])
  np.testing.assert_array_equal(compact.sparsity.to_mask(), expected != 0)
  actual, dense = _evaluate("layout_window_jac", [raw], [sc.to_dense(compact.leaf()), sc.jacobian(result, raw)], [data])
  np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-13)
  np.testing.assert_allclose(actual, dense, rtol=1e-13, atol=1e-13)
  assert compact.coloring_width == (width if length and width else 0)


def test_gathered_mapped_columns_accumulate_within_and_across_formals(monkeypatch):
  stage = sc.Function.build(
    lambda x, y: sc.stack([x.sin().sum() + y.sin().sum(), x[0] * y[1] + x[2] * y[0]]),
    (
      Annotated[sc.Vector3d, "x"],
      Annotated[sc.Vector3d, "y"],
    ),
    name="gathered_columns_stage",
  )
  raw = sc.sym("gathered_columns_raw", 6)
  indices = np.array([[4, 1, 4], [2, 0, 3]])
  actual = raw.reshape((2, 3)).gather(indices).ravel()
  result = _mapped_call(stage, 2, [(actual, 0, 3), (raw, 1, 2)])
  reference = sc.stack([stage(raw.gather(columns), raw[1 + i * 2 : 4 + i * 2]) for i, columns in enumerate(indices)])

  def reject_global_coloring(*args, **kwargs):
    pytest.fail("constant gather fell back to global coloring")

  monkeypatch.setattr("scaly.ad.sparse._colored", reject_global_coloring)
  compact = sparse_jacobian(result, raw)
  np.testing.assert_array_equal(compact.sparsity.to_mask(), jacobian_sparsity(reference, raw).to_mask())
  data = np.linspace(-0.8, 0.9, raw.size)
  actual, dense = _evaluate("gathered_columns_jac", [raw], [sc.to_dense(compact.leaf()), sc.jacobian(reference, raw)], [data])
  np.testing.assert_allclose(actual, dense, rtol=1e-13, atol=1e-13)


def test_repeated_gather_count_does_not_imply_full_jacobian_coverage():
  stage = sc.Function.build(
    lambda x, y: x.sin().sum() + 3 * y.sum(),
    (
      Annotated[sc.Vector2d, "x"],
      Annotated[sc.Vector1d, "y"],
    ),
    name="gathered_cover_stage",
  )
  raw = sc.sym("gathered_cover_raw", 2)
  result = _mapped_call(stage, 1, [(raw.gather([0, 0]), 0, 2), (raw, 1, 1)])
  compact = sparse_jacobian(result, raw)
  actual, dense = _evaluate("gathered_cover_jac", [raw], [sc.to_dense(compact.leaf()), sc.jacobian(result, raw)], [np.array([0.3, -0.2])])
  np.testing.assert_array_equal(compact.sparsity.to_mask(), [[True, True]])
  np.testing.assert_allclose(actual, [[2 * np.cos(0.3), 3]], rtol=1e-13, atol=1e-13)
  np.testing.assert_allclose(actual, dense, rtol=1e-13, atol=1e-13)
