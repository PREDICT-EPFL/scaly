"""Exact nonsmooth conventions and public extremum builders against NumPy."""

from itertools import combinations
from typing import Annotated

import numpy as np
import pytest

import scaly as sc
from scaly.codegen import render_c_module
from scaly.ir.program import ProgramOp, walk_program
from scaly.ir.types import CanonicalPattern, TensorType, stored_indices
from tests.passes.range.counting import executed


@pytest.mark.parametrize("kind", ["max", "min"])
@pytest.mark.parametrize("shape", [(), (4,), (2, 3, 4), (1, 3, 1), (0, 3)])
@pytest.mark.parametrize("lowering", ["scalar", "block"])
def test_builders_numpy(kind, shape, lowering):
  axes = [a for count in range(len(shape) + 1) for a in combinations(range(len(shape)), count) if all(shape[i] for i in a)]
  build = sc.max if kind == "max" else sc.min
  reference = np.max if kind == "max" else np.min
  cases = [(a, k) for a in axes for k in (False, True)]

  def f_body(x):
    return tuple(tuple(build(x, tuple(i - len(shape) for i in a), keepdims=k).with_lowering(lowering) for k in (False, True)) for a in axes)

  f = sc.Function.build(
    f_body,
    (Annotated[sc.Expr[np.ndarray], shape, "x"],),
    outputs=sc.Tup.of(*(sc.Tup.of(Annotated[sc.AnyTensor, f"y{i}a"], Annotated[sc.AnyTensor, f"y{i}b"]) for i in range(len(axes)))),
    name="f",
  )

  data = np.random.default_rng(65).normal(size=shape)
  for nan in (False, True):
    if nan and data.size:
      data.flat[data.size // 2] = np.nan
    for actual, (axis, keepdims) in zip((v for pair in f(data) for v in pair), cases, strict=True):
      np.testing.assert_equal(actual, reference(data, axis=axis, keepdims=keepdims))


@pytest.mark.parametrize(
  "build", [lambda x: x.abs(), lambda x: x.floor(), lambda x: x.ceil(), lambda x: sc.maximum(x, 0), lambda x: sc.minimum(x, 0)]
)
def test_exact_partials(build):
  point = np.array([-1.0, 0.0, 1.0])
  expected = {"abs": [-1, 0, 1], "floor": [0, 0, 0], "ceil": [0, 0, 0], "maximum": [0, 0.5, 1], "minimum": [1, 0.5, 0]}

  @sc.function
  def f(x: sc.Vector3d) -> sc.Tup[Annotated[sc.AnyTensor, "t"], Annotated[sc.AnyTensor, "g"]]:
    y = build(x)
    return sc.tup(sc.jvp(y, x, sc.const(np.ones(3))), sc.gradient(y.sum(), x))

  op = build(sc.sym("x", 3)).op.value
  for actual in f(point):
    np.testing.assert_equal(actual, expected[op])


@pytest.mark.parametrize("kind", ["max", "min"])
@pytest.mark.parametrize("sparse", [False, True])
def test_ties_and_sparse_zeros(kind, sparse):
  pattern = CanonicalPattern((2, 3), (0, 0, 1), (0, 1, 2))
  shape = (pattern.nnz,) if sparse else pattern.shape
  build = sc.max if kind == "max" else sc.min

  @sc.function
  def f(
    x: Annotated[sc.DenseTensor, sc.TensorType(shape)],
  ) -> sc.Tup[Annotated[sc.AnyTensor, "y"], Annotated[sc.AnyTensor, "t"], Annotated[sc.AnyTensor, "g"], Annotated[sc.AnyTensor, "j"]]:
    source = sc.pack(x, pattern) if sparse else x
    y = build(source, 1)
    return sc.tup(y, sc.jvp(y, x, sc.const(np.ones(shape))), sc.gradient(y.sum(), x), sc.sparse_jacobian(y, x).to_dense())

  point = np.zeros(shape)
  y, t, g, j = map(np.asarray, f(point))
  np.testing.assert_equal(y, [0, 0])
  np.testing.assert_allclose(g, np.full(shape, 1 / 3))
  np.testing.assert_allclose(t, [2 / 3, 1 / 3] if sparse else [1, 1])
  np.testing.assert_allclose(np.asarray(j).sum(axis=0).reshape(shape), g)


@pytest.mark.parametrize("kind", ["max", "min"])
@pytest.mark.parametrize("shape", [(), (1,), (2, 3, 4), (0, 3)])
def test_arg_numpy(kind, shape):
  build = sc.argmax if kind == "max" else sc.argmin
  reference = np.argmax if kind == "max" else np.argmin
  axes = ([None] if np.prod(shape) else []) + [i for i, n in enumerate(shape) if n]
  cases = [(a, k) for a in axes for k in (False, True)]

  def f_body(x):
    return tuple(sc.cast(build(x, axis=a, keepdims=k), "float64") for a, k in cases)

  f = sc.Function.build(
    f_body, (Annotated[sc.Expr[np.ndarray], shape, "x"],), outputs=sc.Tup.of(*(Annotated[sc.AnyTensor, f"y{i}"] for i in range(len(cases)))), name="f"
  )

  data = np.zeros(shape)
  for nan in (False, True):
    if nan and data.size:
      data.flat[-1] = np.nan
    for actual, (axis, keepdims) in zip(f(data), cases, strict=True):
      np.testing.assert_equal(actual, reference(data, axis=axis, keepdims=keepdims))
  x = sc.sym("x", shape)
  for axis, _ in cases:
    assert not build(x, axis=axis).type.diff
    assert build(x, axis=axis).type.dtype == sc.dtypes.int64


@pytest.mark.parametrize("build", [lambda x: sc.max(x, 1), lambda x: sc.min(x, 1), lambda x: sc.argmax(x, 1), lambda x: sc.argmin(x, 1)])
def test_empty_domain_rejected(build):
  with pytest.raises(ValueError, match="empty"):
    build(sc.sym("x", (3, 0)))


def test_norms_nan_and_zero():
  @sc.function
  def f(x: sc.Vector3d) -> sc.Tup[Annotated[sc.AnyTensor, "inf"], Annotated[sc.AnyTensor, "one"]]:
    return sc.tup(sc.norm_inf(x), sc.norm_1(x))

  for data in (np.array([-3.0, 2.0, 0.0]), np.zeros(3), np.array([1.0, np.nan, 2.0])):
    a, b = f(data)
    np.testing.assert_equal(a, np.max(np.abs(data)))
    np.testing.assert_equal(b, np.sum(np.abs(data)))


@pytest.mark.parametrize("kind", ["max", "min"])
@pytest.mark.parametrize("sparse", [False, True])
def test_unchosen_nan_partial(kind, sparse):
  build = sc.max if kind == "max" else sc.min
  sign = 1 if kind == "max" else -1

  @sc.function
  def f(x: sc.Vector2d) -> sc.Tup[Annotated[sc.AnyTensor, "t"], Annotated[sc.AnyTensor, "g"]]:
    source = sc.pack(x, CanonicalPattern((2, 2), (0, 1), (0, 1))) if sparse else x
    y = build(sign * source.sqrt())
    return sc.tup(sc.jvp(y, x, sc.const(np.ones(2))), sc.gradient(y, x))

  t, g = f(np.array([0.0, 4.0]))
  np.testing.assert_equal(t, sign * 0.25)
  np.testing.assert_equal(g, [0, sign * 0.25])


@pytest.mark.parametrize("build,reference", [(sc.maximum, np.maximum), (sc.minimum, np.minimum)])
@pytest.mark.parametrize("lowering", ["scalar", "block"])
def test_elementwise_nan_in_either_operand(build, reference, lowering):
  @sc.function
  def f(x: Annotated[sc.MatrixXd, (2, 64)]) -> Annotated[sc.AnyTensor, "y"]:
    return build(x[0], x[1]).with_lowering(lowering)

  data = np.tile([[-1.0], [2.0]], (1, 64))
  data[0, ::3] = np.nan
  data[1, 1::3] = np.nan
  np.testing.assert_equal(f(data), reference(*data))


@pytest.mark.parametrize("kind", ["max", "min"])
@pytest.mark.parametrize("lowering", ["scalar", "block"])
def test_sparse_public_builders_nan_axes_and_indices(kind, lowering):
  from scipy import sparse

  pattern = CanonicalPattern((3, 4), (0, 0, 1, 2), (0, 2, 1, 3))
  build, arg, ref, aref = (sc.max, sc.argmax, np.max, np.argmax) if kind == "max" else (sc.min, sc.argmin, np.min, np.argmin)
  axes = [None, 0, -1, ()]

  def f_body(x):
    source = sc.pack(x, pattern).with_lowering(lowering)
    return tuple(
      (build(source, axis=axis, keepdims=True), sc.cast(arg(source, axis=axis if axis != () else 1, keepdims=True), "float64")) for axis in axes
    )

  f = sc.Function.build(
    f_body,
    (Annotated[sc.Expr[np.ndarray], pattern.nnz, "x"],),
    outputs=sc.Tup.of(*(sc.Tup.of(Annotated[sc.AnyTensor, f"v{i}"], Annotated[sc.AnyTensor, f"a{i}"]) for i in range(4))),
    name="f",
  )

  for data in (np.array([-1.0, 2.0, 0.0, -3.0]), np.array([np.nan, 2.0, 0.0, np.nan])):
    dense = sparse.coo_array((data, (pattern.rows, pattern.cols)), shape=pattern.shape).toarray()
    for (value, index), axis in zip(f(data), axes, strict=True):
      np.testing.assert_equal(
        sparse.coo_array(value).toarray() if sparse.issparse(value) else np.asarray(value), ref(dense, axis=axis, keepdims=True)
      )
      np.testing.assert_equal(index, aref(dense, axis=axis if axis != () else 1, keepdims=True))


def test_sparse_leading_axis_tangent_keeps_pattern():
  pattern = CanonicalPattern((2, 3), (0, 1), (0, 2))

  @sc.function
  def f(x: sc.Matrix22d) -> sc.Tup[Annotated[sc.AnyTensor, "t"], Annotated[sc.AnyTensor, "g"]]:
    y = sc.max(sc.pack(x, pattern, shape=(2, 2, 3)), 0)
    return sc.tup(sc.to_dense(sc.jvp(y, x, sc.const(np.ones(x.shape)))), sc.gradient(y.sum(), x))

  t, g = map(np.asarray, f(np.array([[1.0, 2.0], [3.0, 2.0]])))
  np.testing.assert_equal(t, [[1, 0, 0], [0, 0, 1]])
  np.testing.assert_equal(g, [[0, 0.5], [1, 0.5]])


@pytest.mark.parametrize("name", ["abs", "floor", "ceil"])
def test_zero_partial_masks_an_infinite_inner_partial(name):
  @sc.function
  def f(x: sc.Vector2d) -> sc.Tup[Annotated[sc.AnyTensor, "t"], Annotated[sc.AnyTensor, "g"]]:
    y = getattr(x.sqrt(), name)().sum()
    return sc.tup(sc.jvp(y, x, sc.const(np.ones(2))), sc.gradient(y, x))

  t, g = map(np.asarray, f(np.array([0.0, 4.0])))
  np.testing.assert_equal(t, 0.25 if name == "abs" else 0)
  np.testing.assert_equal(g, [0, 0.25] if name == "abs" else [0, 0])


def test_nonzero_ties_in_composed_extrema():
  @sc.function
  def f(x: sc.Vector5d) -> sc.Tup[Annotated[sc.AnyTensor, "t"], Annotated[sc.AnyTensor, "g"], Annotated[sc.AnyTensor, "h"]]:
    y = sc.maximum(x, 1).sum() + sc.max(x) + sc.min(x)
    return sc.tup(sc.jvp_many(y, x, sc.const(np.eye(5))), sc.gradient(y, x), sc.hessian(y, x))

  t, g, h = map(np.asarray, f(np.array([1.0, 3.0, 3.0, -2.0, -2.0])))
  np.testing.assert_equal(t, [0.5, 1.5, 1.5, 0.5, 0.5])
  np.testing.assert_equal(g, t)
  np.testing.assert_equal(h, np.zeros((5, 5)))


def test_tied_norm_inf_through_a_transposed_view():
  @sc.function
  def f(x: Annotated[sc.MatrixXd, (2, 3)]) -> sc.Tup[Annotated[sc.AnyTensor, "g"], Annotated[sc.AnyTensor, "h"]]:
    y = sc.norm_inf(x.T[:, ::-1])
    return sc.tup(sc.gradient(y, x), sc.hessian(y, x))

  g, h = map(np.asarray, f(np.array([[-3.0, 1.0, 3.0], [2.0, -3.0, 0.0]])))
  np.testing.assert_allclose(g, [[-1 / 3, 0, 1 / 3], [0, -1 / 3, 0]])
  np.testing.assert_equal(h, np.zeros((6, 6)))


@pytest.mark.parametrize("kind", ["max", "min"])
@pytest.mark.parametrize("sparse", [False, True])
def test_outer_where_mask_survives_extremum_reduction(kind, sparse):
  build = sc.max if kind == "max" else sc.min

  @sc.function
  def f(x: sc.Vector2d, p: sc.Scalar64) -> sc.Tup[Annotated[sc.AnyTensor, "t"], Annotated[sc.AnyTensor, "g"]]:
    source = sc.pack(x, CanonicalPattern((2, 2), (0, 1), (0, 1))) if sparse else x
    y = sc.where(p > 0, build(source.sqrt(), axis=1 if sparse else None), 0).sum()
    return sc.tup(sc.jvp(y, x, sc.const(np.ones(2))), sc.gradient(y, x))

  t, g = map(np.asarray, f(np.zeros(2), np.array(-1.0)))
  np.testing.assert_equal(t, 0)
  np.testing.assert_equal(g, np.zeros(2))


@pytest.mark.parametrize("kind", ["max", "min"])
def test_outer_sparse_where_mask_survives_leading_axis_extremum(kind):
  pattern = CanonicalPattern((2, 3), (0, 1), (0, 2))
  build = sc.max if kind == "max" else sc.min

  @sc.function
  def f(x: sc.Matrix22d, p: Annotated[sc.MatrixXd, (2, 1)]) -> sc.Tup[Annotated[sc.AnyTensor, "t"], Annotated[sc.AnyTensor, "g"]]:
    source = sc.pack(x, pattern, shape=(2, 2, 3))
    y = build(source.sqrt(), 0)
    cost = sc.where(p > 0, y, 0).sum()
    return sc.tup(sc.jvp(cost, x, sc.const(np.ones(x.shape))), sc.gradient(cost, x))

  tangent, gradient = map(np.asarray, f(np.zeros((2, 2)), -np.ones((2, 1))))
  np.testing.assert_equal(tangent, 0)
  np.testing.assert_equal(gradient, np.zeros((2, 2)))
  tangent, gradient = map(np.asarray, f(np.array([[0.0, 4.0], [0.0, 9.0]]), np.array([[-1.0], [1.0]])))
  expected = [[0, 0], [0, 1 / 6]] if kind == "max" else [[0, 1 / 4], [0, 0]]
  np.testing.assert_allclose(gradient, expected)
  np.testing.assert_allclose(tangent, np.sum(expected))


def _stored_extremum_jacobian(data, pattern, shape, kind, axes):
  """The extremum and its Jacobian with respect to the stored entries, which count absent entries as tied zeros."""
  logical = stored_indices(TensorType(shape, pattern=pattern))
  dense = np.zeros(shape)
  dense.flat[logical] = data.reshape(-1)
  reference = np.max if kind == "max" else np.min
  extremum = reference(dense, axis=axes, keepdims=True)
  chosen = dense == extremum
  weight = chosen / chosen.sum(axis=axes, keepdims=True)
  coordinates = np.unravel_index(logical, shape)
  rows = np.ravel_multi_index(tuple(np.zeros_like(c) if i in axes else c for i, c in enumerate(coordinates)), extremum.shape)
  jacobian = np.zeros((extremum.size, len(logical)))
  jacobian[rows, np.arange(len(logical))] = weight.flat[logical]
  return extremum, jacobian


@pytest.mark.parametrize("kind", ["max", "min"])
@pytest.mark.parametrize("keepdims", [False, True])
def test_sparse_extremum_derivatives_match_numpy(kind, keepdims):
  pattern = CanonicalPattern((3, 4), (0, 0, 0, 0, 1, 1), (0, 1, 2, 3, 0, 2))
  shape = (2, *pattern.shape)
  axes_cases = [a for count in range(4) for a in combinations(range(3), count)]
  build = sc.max if kind == "max" else sc.min
  seeds = np.eye(2 * pattern.nnz).reshape(-1, 2, pattern.nnz)
  weights = {}

  def f_body(x):
    source = sc.pack(x, pattern, shape=shape)
    results = []
    for axes in axes_cases:
      y = build(source, axes, keepdims=keepdims)
      weights[axes] = np.random.default_rng(len(weights)).normal(size=y.shape)
      results.append((sc.to_dense(y), sc.to_dense(sc.jvp_many(y, x, sc.const(seeds))), sc.gradient((y * sc.const(weights[axes])).sum(), x)))
    return tuple(results)

  f = sc.Function.build(
    f_body,
    (Annotated[sc.Expr[np.ndarray], (2, pattern.nnz), "x"],),
    outputs=sc.Tup.of(
      *(
        sc.Tup.of(Annotated[sc.AnyTensor, f"y{i}"], Annotated[sc.AnyTensor, f"t{i}"], Annotated[sc.AnyTensor, f"g{i}"])
        for i in range(len(axes_cases))
      )
    ),
    name="f",
  )

  rng = np.random.default_rng(384)
  for data in (rng.integers(-1, 2, size=(2, pattern.nnz)).astype(float), np.zeros((2, pattern.nnz)), rng.normal(size=(2, pattern.nnz))):
    for (y, t, g), axes in zip(f(data), axes_cases, strict=True):
      extremum, jacobian = _stored_extremum_jacobian(data, pattern, shape, kind, axes)
      expected_shape = extremum.shape if keepdims else np.squeeze(extremum, axis=axes).shape
      np.testing.assert_equal(np.asarray(y), extremum.reshape(expected_shape))
      np.testing.assert_allclose(np.asarray(t).reshape(len(seeds), -1).T, jacobian, rtol=1e-15)
      np.testing.assert_allclose(np.asarray(g).reshape(-1), jacobian.T @ weights[axes].reshape(-1), rtol=1e-14, atol=1e-15)


def _derivative_cost(n, axis, mode):
  diagonal = CanonicalPattern((n, n), tuple(range(n)), tuple(range(n)))

  @sc.function(f"extremum_cost_{axis}_{mode}_{n}")
  def f(
    x: Annotated[sc.Expr[np.ndarray], n], v: Annotated[sc.Expr[np.ndarray], n]
  ) -> Annotated[sc.Expr[np.ndarray], n if mode == "reverse" else (), "d"]:
    y = sc.max(sc.pack(x, diagonal), axis)
    if mode == "forward":
      return (sc.jvp(y, x, v) * 1.0).sum()
    return sc.gradient((y * sc.const(np.ones(y.shape))).sum() if y.shape else y, x) * v

  module = render_c_module(f, vector_width=1)
  tables = sum(int(np.prod(node.attrs["shape"])) for node in walk_program(module.program) if node.op == ProgramOp.BUFFER and "values" in node.attrs)
  return sum(executed(module.program).values()), tables, module.workspace_size


@pytest.mark.parametrize("axis", [1, None])
@pytest.mark.parametrize("mode", ["forward", "reverse"])
def test_sparse_extremum_derivative_cost_follows_stored_entries(axis, mode):
  small, large = _derivative_cost(32, axis, mode), _derivative_cost(128, axis, mode)
  for a, b in zip(small, large, strict=True):
    assert b <= 4 * a + 64, (small, large)


def test_masked_dense_seed_of_a_sparse_input_keeps_its_mask():
  pattern = CanonicalPattern((2, 2), (0, 1), (0, 1))

  @sc.function
  def f(
    x: Annotated[sc.AnyTensor, TensorType(pattern.shape, pattern=pattern)], v: sc.Matrix22d, p: sc.Expr[np.ndarray]
  ) -> Annotated[sc.AnyTensor, "t"]:
    return sc.jvp(sc.max(x).sqrt(), x, sc.where(p > 0, v, 0.0))

  np.testing.assert_equal(f(np.zeros(2), np.ones((2, 2)), np.array(-1.0)), 0.0)
