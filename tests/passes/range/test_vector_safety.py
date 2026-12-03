"""Differential checks for dense vector precision, tails and reduction accumulators."""

import numpy as np
import pytest

import scaly as sc
from scaly.ir.program import ProgramOp, RangeKind, walk_program
from scaly.passes.range import lower_function_range
from tests.codegen.test_float32 import _run_raw


@pytest.mark.parametrize("dtype", [sc.dtypes.float32, sc.dtypes.float64])
@pytest.mark.parametrize("dialect", ["gnu", "c"])
def test_dense_vectors_keep_their_dtype_and_tail(tmp_path, dtype, dialect):
  @sc.function(sc.arg("x", sc.TensorType((19,), dtype)), outputs=sc.arg("y"))
  def fn(x):
    return (x * 2 + x).block()

  program = lower_function_range(fn, vector_width=4)
  lanes = [n for n in walk_program(program) if n.op == ProgramOp.RANGE and n.attrs["kind"] == RangeKind.VECTOR]
  assert lanes and all(n.attrs["lane_dtype"] == dtype for n in lanes)
  x = np.arange(-9, 10, dtype=dtype.numpy()) * 0.25
  out = np.full_like(x, np.nan)
  _run_raw(program, tmp_path, [x], [out], dialect=dialect)
  np.testing.assert_array_equal(out, x * 2 + x)


@pytest.mark.parametrize("dtype", [sc.dtypes.float32, sc.dtypes.float64])
def test_dense_sum_splits_typed_accumulators_and_remainder(tmp_path, dtype):
  @sc.function(sc.arg("x", sc.TensorType((19,), dtype)), outputs=sc.arg("y"))
  def fn(x):
    return x.sum().block()

  program = lower_function_range(fn, vector_width=4)
  reductions = [n for n in walk_program(program) if n.op == ProgramOp.FOR and n.args[0].attrs["kind"] == RangeKind.REDUCE]
  reductions.sort(key=lambda n: n.args[0].args[2].attrs["value"], reverse=True)
  assert [n.args[0].args[2].attrs["value"] for n in reductions] == [4, 1]
  assert len(reductions[0].args[1:]) == 4
  assert all(n.dtype == dtype for n in reductions[0].args[1:])
  x = np.random.default_rng(560).uniform(0.1, 1.0, 19).astype(dtype.numpy())
  out = np.full(1, np.nan, dtype=dtype.numpy())
  _run_raw(program, tmp_path, [x], [out])
  np.testing.assert_array_max_ulp(out[0], x.sum(dtype=dtype.numpy()), maxulp=4)


def test_runtime_index_reverse_keeps_inlined_casts_scalar(tmp_path, range_ir):
  from scaly.codegen import render_c_module
  from scaly.function.concrete import ConcreteFunction

  @sc.function(sc.arg("carry", 4), sc.arg("pivot", sc.TensorType((), sc.dtypes.int64)), sc.arg("scale"))
  def step(carry, pivot, scale):
    return sc.scatter(carry, pivot, sc.gather(carry, pivot) * scale, combine="set")

  initial, pivot, scale = sc.sym("initial", 4), sc.sym("pivot"), sc.sym("scale")
  final, _ = sc.scan(step, initial, (sc.broadcast(pivot.cast(sc.dtypes.int64)), sc.broadcast(scale)), length=3)
  derivatives = sc.vjp((sc.sumsqr(final),), (initial, scale), (sc.const(1.0),))
  fn = ConcreteFunction._from_exprs(
    "index_reverse", [initial, pivot, scale], [final, *derivatives], ["initial", "pivot", "scale"], ["final", "di", "ds"]
  )
  module = render_c_module(fn, lanes="auto")
  x = np.array([0.2, 0.4, 0.6, 0.8])
  actual = [np.empty(4), np.empty(4), np.empty(1)]
  _run_raw(module.program, tmp_path, [x, np.array(1.25), np.array(0.7)], actual)
  final, di = x.copy(), 2 * x
  final[1] *= 0.7**3
  di[1] *= 0.7**6
  for got, expected in zip(actual, (final, di, np.array([6 * x[1] ** 2 * 0.7**5])), strict=True):
    np.testing.assert_allclose(got, expected, rtol=1e-14, atol=1e-14)
