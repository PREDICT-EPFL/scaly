"""Axis reductions and diagonal builders against NumPy, including empty domains."""

import warnings
from itertools import combinations
from typing import Annotated

import numpy as np
import pytest

import scaly as sc
from scaly.codegen import render_c_source
from scaly.ir.expr import _reduce
from scaly.ir.program import ProgramOp, walk_program
from scaly.ir.types import CanonicalPattern
from scaly.passes.program._common import trip_count
from scaly.passes.range import lower_function
from tests.passes.range.counting import executed


def _subsets(rank):
  return [axes for count in range(rank + 1) for axes in combinations(range(rank), count)]


@pytest.mark.parametrize("shape", [(), (4,), (2, 3, 4), (2, 0, 3), (1, 3, 1)])
@pytest.mark.parametrize("lowering", ["scalar", "block"])
def test_sum_mean_every_axis_subset(shape, lowering):
  axes_cases = _subsets(len(shape))
  cases = [(keepdims, mean) for keepdims in (False, True) for mean in (False, True)]

  def f_body(x):
    return tuple(
      tuple(
        (x.mean if mean else x.sum)(tuple(axis - len(shape) for axis in axes), keepdims=keepdims).with_lowering(lowering) for keepdims, mean in cases
      )
      for axes in axes_cases
    )

  f = sc.Function.build(
    f_body,
    (Annotated[sc.Expr[np.ndarray], shape, "x"],),
    outputs=sc.Tup.of(*(sc.Tup.of(*(Annotated[sc.AnyTensor, f"out{i}_{j}"] for j in range(4))) for i in range(len(axes_cases)))),
    name="f",
  )

  data = np.arange(np.prod(shape), dtype=float).reshape(shape) / 7 - 2
  with warnings.catch_warnings():
    warnings.simplefilter("ignore", RuntimeWarning)
    for results, axes in zip(f(data), axes_cases, strict=True):
      for actual, (keepdims, mean) in zip(results, cases, strict=True):
        expected = (np.mean if mean else np.sum)(data, axis=axes, keepdims=keepdims)
        # The output tree is built at run time, so its leaves are typed as possibly sparse.
        actual = np.asarray(actual)
        assert actual.shape == expected.shape
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("dtype", ["int32", "int64", "bool", "float32"])
def test_mean_dtype_matches_numpy(dtype):
  @sc.function
  def f(x: Annotated[sc.DenseTensor, sc.TensorType((2, 3, 4), dtype=sc.dtypes.from_name(dtype))]):
    return x.mean(axis=(0, 2)), x.mean(axis=(0, 2), keepdims=True), x.mean(axis=()), x[:, :0, :].mean(axis=(1, 2), keepdims=True)

  data = (np.arange(24).reshape(2, 3, 4) % 7 - 3).astype(dtype)
  with warnings.catch_warnings():
    warnings.simplefilter("ignore", RuntimeWarning)
    expected = (data.mean(axis=(0, 2)), data.mean(axis=(0, 2), keepdims=True), data.mean(axis=()), data[:, :0, :].mean(axis=(1, 2), keepdims=True))
  for actual, reference in zip(f(data), expected, strict=True):
    assert actual.dtype == reference.dtype
    assert actual.shape == reference.shape
    np.testing.assert_allclose(actual, reference, rtol=1e-6)

  numerator = f.instantiate().outputs[0].args[0]
  if dtype != "float32":
    assert numerator.op == sc.ExprOp.CAST
    assert numerator.type.dtype == sc.dtypes.float64
    numerator = numerator.args[0]
  assert numerator.op == sc.ExprOp.REDUCE
  assert numerator.type.dtype == ("int64" if dtype == "bool" else dtype)


@pytest.mark.parametrize("dtype", ["bool", "int32"])
def test_sparse_bool_and_integer_means_match_numpy(dtype):
  from scipy import sparse

  pattern = CanonicalPattern((3, 4), (0, 0, 1, 2, 2), (0, 3, 1, 1, 2))
  cases = [(axis, keepdims) for axis in (None, 0, 1, ()) for keepdims in (False, True)]

  def f_body(x):
    return tuple(sc.to_dense(x.mean(axis, keepdims=keepdims)) for axis, keepdims in cases)

  f = sc.Function.build(
    f_body,
    (Annotated[sc.AnyTensor, sc.TensorType(pattern.shape, dtype=sc.dtypes.from_name(dtype), pattern=pattern), "x"],),
    outputs=sc.Tup.of(*(Annotated[sc.AnyTensor, f"m{i}"] for i in range(len(cases)))),
    name="f",
  )

  data = np.array([1, 0, -3, 2, 5]).astype(dtype)
  source = sparse.coo_array((data, (pattern.rows, pattern.cols)), shape=pattern.shape)
  dense = source.toarray()
  for actual, (axis, keepdims) in zip(f(source), cases, strict=True):
    expected = dense.mean(axis=axis, keepdims=keepdims)
    np.testing.assert_allclose(np.asarray(actual), expected, rtol=1e-15)


@pytest.mark.parametrize("shape", [(4,), (0,), (2, 4), (4, 2), (0, 3)])
@pytest.mark.parametrize("offset", [-1, 0, 1])
def test_diag_numpy(shape, offset):
  @sc.function
  def f(x: Annotated[sc.DenseTensor, sc.TensorType(shape)]) -> Annotated[sc.AnyTensor, "y"]:
    return sc.diag(x, k=offset)

  data = np.arange(np.prod(shape), dtype=float).reshape(shape)
  np.testing.assert_array_equal(f(data), np.diag(data, k=offset))


@pytest.mark.parametrize("shape", [(2, 3, 4), (2, 0, 3), (1, 3, 1)])
@pytest.mark.parametrize("kind", ["max", "min"])
@pytest.mark.parametrize("lowering", ["scalar", "block"])
def test_internal_extrema_every_axis_subset(shape, kind, lowering):
  axes = _subsets(len(shape))

  def f_body(x):
    return tuple(_reduce(x, kind, axis).with_lowering(lowering) for axis in axes)

  f = sc.Function.build(
    f_body,
    (Annotated[sc.Expr[np.ndarray], shape, "x"],),
    outputs=sc.Tup.of(*(Annotated[sc.AnyTensor, f"out{i}"] for i in range(len(axes)))),
    name="f",
  )

  data = np.random.default_rng(66).normal(size=shape)
  for actual, axis in zip(f(data), axes, strict=True):
    expected = (np.max if kind == "max" else np.min)(data, axis=axis, initial=-np.inf if kind == "max" else np.inf)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("shape", [(2, 4, 5), (0, 4, 5), (4, 0)])
@pytest.mark.parametrize("kind", ["add", "max", "min", "mean"])
@pytest.mark.parametrize("lowering", ["scalar", "block"])
def test_sparse_reductions_every_axis_subset(shape, kind, lowering):
  from scipy import sparse

  rows, cols = np.nonzero(np.random.default_rng(66).random(shape[-2:]) < 0.4)
  pattern = CanonicalPattern(shape[-2:], tuple(map(int, rows)), tuple(map(int, cols)))
  axes = _subsets(len(shape))

  def f_body(x):
    return tuple((x.mean(axis) if kind == "mean" else _reduce(x, kind, axis)).with_lowering(lowering) for axis in axes)

  f = sc.Function.build(
    f_body,
    (Annotated[sc.AnyTensor, sc.TensorType(shape, pattern=pattern), "x", sc.CSC],),
    outputs=sc.Tup.of(*(Annotated[sc.AnyTensor, f"out{i}"] for i in range(len(axes)))),
    name="f",
  )

  data = np.random.default_rng(165).normal(size=(*shape[:-2], pattern.nnz))
  dense = np.zeros(shape)
  dense[..., pattern.rows, pattern.cols] = data
  with warnings.catch_warnings():
    warnings.simplefilter("ignore", RuntimeWarning)
    for actual, axis in zip(f(data[..., np.lexsort((pattern.rows, pattern.cols))]), axes, strict=True):
      if kind in {"add", "mean"}:
        expected = (np.sum if kind == "add" else np.mean)(dense, axis=axis)
      else:
        expected = (np.max if kind == "max" else np.min)(dense, axis=axis, initial=-np.inf if kind == "max" else np.inf)
      np.testing.assert_allclose(sparse.coo_array(actual).toarray() if sparse.issparse(actual) else np.asarray(actual), expected, atol=1e-12)


@pytest.mark.parametrize("kind", ["add", "max"])
def test_sparse_reductions_keep_loaded_bounds_and_linear_tables(kind):
  from scipy import sparse

  n = 41
  rows = (0, 0, 1, 3, 3, 7, 20, 40)
  cols = (0, 8, 3, 1, 4, 9, 2, 40)
  pattern = CanonicalPattern((n, n), rows, cols)

  @sc.function
  def f(x: Annotated[sc.AnyTensor, sc.TensorType(pattern.shape, pattern=pattern), sc.CSC]) -> Annotated[sc.AnyTensor, "y"]:
    return _reduce(x, kind, 1).block()

  observed = {}
  lower_function(f, observe=observed.__setitem__)
  nodes = list(walk_program(observed["lowered"]))
  if kind == "add":
    assert executed(observed["lowered"])[ProgramOp.ADD] == pattern.nnz - len(set(rows))
  else:
    assert any(node.op == ProgramOp.RANGE and any(bound.op == ProgramOp.LOAD for bound in node.args[:2]) for node in nodes)
  tables = [node for node in nodes if node.op == ProgramOp.BUFFER and "values" in node.attrs]
  assert sum(np.prod(node.attrs["shape"]) for node in tables) <= 5 * (pattern.nnz + n)
  for sign in (-1, 1):
    values = sign * np.arange(1.0, pattern.nnz + 1)
    source = sparse.coo_array((values, (pattern.rows, pattern.cols)), shape=pattern.shape)
    dense = source.toarray()
    expected = np.sum(dense, axis=1) if kind == "add" else np.max(dense, axis=1)
    np.testing.assert_array_equal(f(source), expected)


@pytest.mark.parametrize("kind", ["max", "min"])
@pytest.mark.parametrize("shape", [(3, 4), (3, 0)])
def test_sparse_extrema_without_stored_entries(kind, shape):
  pattern = CanonicalPattern(shape, (), ())

  @sc.function
  def f(
    x: Annotated[sc.AnyTensor, sc.TensorType(shape, pattern=pattern)],
  ) -> sc.Tup[Annotated[sc.AnyTensor, "full"], Annotated[sc.AnyTensor, "rows"]]:
    return sc.tup(_reduce(x, kind), _reduce(x, kind, 1))

  full, rows = f(np.empty(0))
  expected = 0 if shape[1] else -np.inf if kind == "max" else np.inf
  np.testing.assert_array_equal(full, expected)
  np.testing.assert_array_equal(rows, np.full(3, expected))


@pytest.mark.parametrize("lowering", ["scalar", "block"])
def test_sparse_extrema_full_partial_and_absent_rows(lowering):
  pattern = CanonicalPattern((4, 3), (0, 0, 0, 1, 1, 3), (0, 1, 2, 0, 1, 2))

  @sc.function
  def f(x: Annotated[sc.AnyTensor, sc.TensorType(pattern.shape, pattern=pattern)]) -> Annotated[sc.AnyTensor, "y"]:
    return _reduce(x, "max", 1).with_lowering(lowering)

  data = -1 * np.array([1.0, 2.0, 3.0, 4.0, 5.0, 0.0])
  np.testing.assert_array_equal(f(data), [-1, 0, 0, 0])


@pytest.mark.xfail(strict=True, reason="no issue yet: a rolled store does not narrow to its known support")
def test_reverse_broadcast_evaluates_only_the_known_support():
  n = 40
  mask = np.eye(n)
  mask[0, :] = 1

  @sc.function("supported_broadcast")
  def f(v: Annotated[sc.VectorXd, n]) -> Annotated[sc.AnyTensor, "cost"]:
    y = (sc.const(mask) * v).block()
    return (y.sin() * y).sum()

  grad = sc.gradient(f, of="cost", wrt="v")
  observed = {}
  lower_function(grad, observe=observed.__setitem__)
  work = []

  def count(node, iterations=1):
    if node.op == ProgramOp.FOR:
      extent = trip_count(node.args[0])
      assert extent is not None
      iterations *= extent
    if node.op in {ProgramOp.SIN, ProgramOp.COS}:
      work.append(iterations)
    for arg in node.args:
      count(arg, iterations)

  count(observed["pass:prune_procedures"])
  assert work == [int(mask.sum())] * 2
  data = np.linspace(-0.7, 0.9, n)
  y = mask * data
  np.testing.assert_allclose(grad(data), ((np.sin(y) + y * np.cos(y)) * mask).sum(axis=0), atol=1e-12)


@pytest.mark.parametrize("kind", ["add", "max", "min"])
@pytest.mark.parametrize("lowering", ["scalar", "block"])
def test_dense_known_support_reductions_match_numpy(kind, lowering):
  shape = (2, 3, 4)
  mask = (np.random.default_rng(66).random(shape) < 0.3).astype(float)
  axes = _subsets(len(shape))

  def f_body(x):
    return tuple(_reduce(x * sc.const(mask), kind, axis).with_lowering(lowering) for axis in axes)

  f = sc.Function.build(
    f_body, (Annotated[sc.Expr[np.ndarray], shape, "x"],), outputs=sc.Tup.of(*(Annotated[sc.AnyTensor, f"y{i}"] for i in range(len(axes)))), name="f"
  )

  data = np.random.default_rng(67).normal(size=shape)
  for actual, axis in zip(f(data), axes, strict=True):
    expected = np.sum(data * mask, axis=axis) if kind == "add" else (np.max if kind == "max" else np.min)(data * mask, axis=axis)
    np.testing.assert_allclose(np.asarray(actual), expected, atol=1e-12)


@pytest.mark.parametrize("lowering", ["block", "scalar"])
def test_no_axis_sum_matches_numpy_up_to_the_sign_of_zero(lowering):
  @sc.function(f"zero_{lowering}")
  def f(x: sc.Vector3d) -> Annotated[sc.AnyTensor, "y"]:
    return x.sum(()).with_lowering(lowering)

  data = np.array([-0.0, 0.0, 1.0])
  np.testing.assert_array_equal(np.asarray(f(data)), data.sum(axis=()))


@pytest.mark.parametrize("shape", [(), (2, 3, 4), (2, 0, 3)])
def test_boolean_reductions_match_numpy(shape):
  axes = [None, ()] if not shape else [None, (), -2, (0, -1)]

  @sc.function
  def f(x: Annotated[sc.DenseTensor, sc.TensorType(shape, dtype=sc.dtypes.bool_)]):
    return tuple((sc.any(x, axis), x.all(axis, keepdims=True)) for axis in axes)

  mixed = np.zeros(shape, dtype=bool)
  if mixed.ndim and mixed.size:
    mixed[:, 0, :] = True
    mixed[0, :, 0] = True
  for data in (np.ones(shape, dtype=bool), mixed):
    for (some, every), axis in zip(f(data), axes, strict=True):
      np.testing.assert_array_equal(some, np.any(data, axis=axis), strict=True)
      np.testing.assert_array_equal(every, np.all(data, axis=axis, keepdims=True), strict=True)


@pytest.mark.parametrize("shape", [(5, 3), (5, 0), (0, 5, 3)])
def test_sparse_boolean_reductions_count_structural_zeros(shape):
  rows, cols = ((0, 0, 0, 1, 1, 3, 3, 3, 4), (0, 1, 2, 0, 2, 0, 1, 2, 1)) if shape[-1] else ((), ())
  pattern = CanonicalPattern(shape[-2:], rows, cols)
  axes = [None, -1, 0, ()]

  @sc.function
  def f(x: Annotated[sc.AnyTensor, sc.TensorType(shape, dtype=sc.dtypes.bool_, pattern=pattern), sc.CSR]):
    return tuple((x.any(axis).to_dense(), sc.all(x, axis).to_dense()) for axis in axes)

  values = np.ones((*shape[:-2], pattern.nnz), dtype=bool)
  dense = np.zeros(shape, dtype=bool)
  if pattern.nnz:
    values[..., -2:] = False
    dense[..., rows, cols] = values
  for (some, every), axis in zip(f(values), axes, strict=True):
    np.testing.assert_array_equal(some, np.any(dense, axis=axis), strict=True)
    np.testing.assert_array_equal(every, np.all(dense, axis=axis), strict=True)


def test_boolean_reduction_conditions_in_while_loop_and_vmap():
  @sc.function
  def usable(d: sc.Vector4d) -> sc.Scalar64:
    ok = sc.all(sc.isfinite(d)) & ~sc.any(d <= 0.0)
    return sc.where(ok, 1.0, 0.0)

  @sc.function
  def run(data: Annotated[sc.MatrixXd, (4, 4)]):
    _, count = sc.while_loop(lambda d: usable(d) > 0.0, lambda d: d - 1.0, data[0], max_iter=5)
    return sc.vmap(usable, 4)(data), count

  data = np.array([[7.0, 6.0, 2.0, 8.0], [1.0, 0.0, 2.0, 4.0], [1.0, np.inf, 2.0, 4.0], [1.0, 2.0, np.nan, 4.0]])
  mapped, count = run(data)
  expected = np.all(np.isfinite(data), axis=1) & ~np.any(data <= 0.0, axis=1)
  np.testing.assert_array_equal(mapped, expected.astype(float))
  current, steps = data[0], 0
  while steps < 5 and np.all(np.isfinite(current)) and not np.any(current <= 0.0):
    current, steps = current - 1.0, steps + 1
  assert count == steps


def test_boolean_reductions_compose_in_boolean_c():
  @sc.function
  def f(
    x: Annotated[sc.DenseTensor, sc.TensorType((64,), dtype=sc.dtypes.bool_)],
    y: Annotated[sc.DenseTensor, sc.TensorType((64,), dtype=sc.dtypes.bool_)],
  ):
    return sc.all(x).block() & sc.any(y).block()

  x = np.ones(64, dtype=bool)
  y = np.arange(64) == 63
  np.testing.assert_array_equal(f(x, y), np.all(x) & np.any(y))

  assert "double" not in render_c_source(f)


def test_boolean_reductions_reject_numeric_operands():
  for name in ("any", "all"):
    reduce = getattr(sc, name)
    for data in (sc.const(1), np.array([0], dtype=np.int64), np.array([1.0]), np.array([1], dtype=np.float16), np.array([1], dtype=np.uint8)):
      with pytest.raises(TypeError, match="[Bb]ool"):
        reduce(data)
