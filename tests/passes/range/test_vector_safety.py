"""Differential checks for dense vector precision, tails and reduction accumulators."""

from typing import Annotated
import numpy as np
import pytest

import scaly as sc
from scaly.ir.program import ProgramNode, ProgramOp, RangeKind, walk_program
from scaly.passes.program.vector import lower_vectors
from scaly.passes.range import lower_function
from scaly.utils.names import NameScope
from tests.codegen.test_float32 import _run_raw


@pytest.mark.parametrize("dtype", [sc.dtypes.float32, sc.dtypes.float64])
@pytest.mark.parametrize("dialect", ["gnu", "c"])
def test_dense_vectors_keep_their_dtype_and_tail(tmp_path, dtype, dialect):
  @sc.function
  def fn(x: Annotated[sc.DenseTensor, sc.TensorType((19,), dtype)]) -> Annotated[sc.AnyTensor, "y"]:
    return (x * 2 + x).block()

  program = lower_function(fn, vector_width=4)
  lanes = [n for n in walk_program(program) if n.op == ProgramOp.RANGE and n.attrs["kind"] == RangeKind.VECTOR]
  assert lanes and all(n.attrs["lane_dtype"] == dtype for n in lanes)
  x = np.arange(-9, 10, dtype=dtype.numpy()) * 0.25
  out = np.full_like(x, np.nan)
  _run_raw(program, tmp_path, [x], [out], dialect=dialect)
  np.testing.assert_array_equal(out, x * 2 + x)


@pytest.mark.parametrize("dtype", [sc.dtypes.float32, sc.dtypes.float64])
def test_dense_sum_splits_typed_accumulators_and_remainder(tmp_path, dtype):
  @sc.function
  def fn(x: Annotated[sc.DenseTensor, sc.TensorType((19,), dtype)]) -> Annotated[sc.AnyTensor, "y"]:
    return x.sum().block()

  program = lower_function(fn, vector_width=4)
  reductions = [n for n in walk_program(program) if n.op == ProgramOp.FOR and n.args[0].attrs["kind"] == RangeKind.REDUCE]
  reductions.sort(key=lambda n: n.args[0].args[2].attrs["value"], reverse=True)
  assert [n.args[0].args[2].attrs["value"] for n in reductions] == [4, 1]
  assert len(reductions[0].args[1:]) == 4
  assert all(n.dtype == dtype for n in reductions[0].args[1:])
  x = np.random.default_rng(560).uniform(0.1, 1.0, 19).astype(dtype.numpy())
  out = np.full(1, np.nan, dtype=dtype.numpy())
  _run_raw(program, tmp_path, [x], [out])
  np.testing.assert_array_max_ulp(out[0], x.sum(dtype=dtype.numpy()), maxulp=4)


@pytest.mark.parametrize("dialect", ["gnu", "c"])
def test_mapped_scatter_uses_each_items_runtime_index(tmp_path, dialect):
  @sc.function
  def step(x: sc.Vector1d, i: Annotated[sc.DenseTensor, sc.TensorType((1,), sc.dtypes.int64)]):
    return sc.scatter(sc.const(np.zeros(5)), i, x).block()

  @sc.function
  def mapped(x: Annotated[sc.MatrixXd, (4, 1)], i: Annotated[sc.DenseTensor, sc.TensorType((4, 1), sc.dtypes.int64)]):
    return sc.vmap(step, 4)(x, i)

  x = np.arange(1.0, 5.0).reshape(4, 1)
  i = np.arange(4, dtype=np.int64).reshape(4, 1)
  actual = np.full((4, 5), np.nan)
  _run_raw(lower_function(mapped, vector_width=4), tmp_path, [x, i], [actual], dialect=dialect)
  expected = np.zeros_like(actual)
  np.put_along_axis(expected, i, x, axis=1)
  np.testing.assert_array_equal(actual, expected)


def test_a_deep_chain_of_locals_can_supply_a_lane_index(tmp_path):
  from scaly.ir import program as p

  dtype = sc.dtypes.float64
  x, out = p.buffer("x", dtype, (4,)), p.buffer("out", dtype, (12,))
  i = p.var("i")
  value = p.load(p.view(x, (i,)))
  body = []
  for k in range(1200):
    name = f"v{k}"
    body.append(p.assign(name, value, declare=True))
    value = p.var(name, dtype)
  column = ProgramNode(ProgramOp.CAST, (value,), dtype=sc.dtypes.int64)
  position = p.add(p.mul(i, p.const_int(3)), column)
  body.append(p.store(p.view(out, (position,)), value))
  loop = p.for_(p.range_("i", 0, 4), body)
  loop = ProgramNode(loop.op, loop.args, {**loop.attrs, "vector_pending": 2, "registers": (), "register_lanes": 0}, dtype=loop.dtype)
  program = lower_vectors(p.program([p.proc("kernel", [x, out], [loop])]))

  values = np.array([1.0, 2.0, 2.0, 1.0])
  actual = np.zeros((4, 3))
  expected = np.zeros_like(actual)
  expected[np.arange(4), values.astype(np.int64)] = values
  _run_raw(program, tmp_path, [values], [actual])
  np.testing.assert_array_equal(actual, expected)


def test_runtime_index_reverse_keeps_inlined_casts_scalar(tmp_path):
  from scaly.codegen import render_c_module
  from scaly.function.concrete import ConcreteFunction

  @sc.function
  def step(carry: sc.Vector4d, pivot: Annotated[sc.DenseTensor, sc.TensorType((), sc.dtypes.int64)], scale: sc.Expr[np.ndarray]):
    return sc.scatter(carry, pivot, sc.gather(carry, pivot) * scale, combine="set")

  initial, pivot, scale = sc.sym("initial", 4), sc.sym("pivot"), sc.sym("scale")
  final, _ = sc.scan(step, initial, (sc.broadcast(pivot.cast(sc.dtypes.int64)), sc.broadcast(scale)), length=3)
  derivatives = sc.vjp((sc.sumsqr(final),), (initial, scale), (sc.const(1.0),))
  fn = ConcreteFunction._from_exprs(
    "index_reverse", [initial, pivot, scale], [final, *derivatives], ["initial", "pivot", "scale"], ["final", "di", "ds"]
  )
  module = render_c_module(fn, vector_width="auto")
  x = np.array([0.2, 0.4, 0.6, 0.8])
  actual = [np.empty(4), np.empty(4), np.empty(1)]
  _run_raw(module.program, tmp_path, [x, np.array(1.25), np.array(0.7)], actual)
  final, di = x.copy(), 2 * x
  final[1] *= 0.7**3
  di[1] *= 0.7**6
  for got, expected in zip(actual, (final, di, np.array([6 * x[1] ** 2 * 0.7**5])), strict=True):
    np.testing.assert_allclose(got, expected, rtol=1e-14, atol=1e-14)


def test_shared_store_nests_choose_one_vector_axis(tmp_path):
  from scaly.ir import program as p, range as r
  from scaly.passes.range.bufferize import bufferize
  from scaly.passes.range.scalarize import scalarize
  from scaly.passes.range.schedule import ScheduleTarget, schedule

  dtype = sc.dtypes.float64
  x, y = r.param("x", 45, dtype, "input"), r.param("y", 81, dtype, "output")
  temporary = r.param("t", 81, dtype, "private")
  i, j = r.range_(1, r.Dense(9)), r.range_(2, r.Dense(9))
  k = r.range_(3, r.Dense(5), axis_type=r.AxisType.REDUCE)
  position = i * 9 + j
  initial = r.store(temporary, position, r.const(0.0, dtype), (i, j))
  total = r.reduce("add", r.index(x, i * 5 + k), (k,))
  updated = r.store(initial, position, total, (i, j))
  root = r.store(y, position, r.index(updated, position), (i, j))
  target = ScheduleTarget(vector_width=4)
  graph = scalarize(r.RangeGraph((), (), (root,), auto_scalarize=False), target)
  stages = schedule(graph, target, names=NameScope()).stores
  params = [p.buffer("x", dtype, (45,)), p.buffer("y", dtype, (81,))]
  statements = bufferize(stages, NameScope(("x", "y")), dict(zip(("x", "y"), params, strict=True)))
  program = p.program([p.proc("kernel", params, statements)])
  assert any("vector_pending" in n.attrs for n in walk_program(program))
  program = lower_vectors(program)
  assert any("vector_helper" in n.attrs for n in walk_program(program))
  for chunk in (n for n in walk_program(program) if n.op == ProgramOp.FOR and "vector_helper" in n.attrs):
    assert not any(n.op == ProgramOp.FOR and "vector_helper" in n.attrs for n in walk_program(chunk.args[1]))
  values = np.random.default_rng(560).normal(size=(9, 5))
  out = np.full((9, 9), np.nan)
  _run_raw(program, tmp_path, [values], [out])
  np.testing.assert_allclose(out, np.repeat(values.sum(axis=1)[:, None], 9, axis=1), rtol=1e-14, atol=1e-14)


@pytest.mark.parametrize("dialect", ["gnu", "c"])
def test_mapped_mixed_float_outputs_keep_their_precision(tmp_path, dialect):
  @sc.function
  def piece(
    x: Annotated[sc.DenseTensor, sc.TensorType((3,), sc.dtypes.float32)],
  ) -> sc.Tup[Annotated[sc.AnyTensor, "a"], Annotated[sc.AnyTensor, "b"]]:
    return sc.tup(x * 2, sc.const(np.ones(3, dtype=np.float64)))

  @sc.function
  def mapped(
    x: Annotated[sc.DenseTensor, sc.TensorType((9, 3), sc.dtypes.float32)],
  ) -> sc.Tup[Annotated[sc.AnyTensor, "a"], Annotated[sc.AnyTensor, "b"]]:
    return sc.tup(*sc.vmap(piece, 9)(x))

  program = lower_function(mapped, vector_width=4)
  for chunk in (n for n in walk_program(program) if n.op == ProgramOp.FOR and "vector_helper" in n.attrs):
    assert len({n.dtype for n in walk_program(chunk) if n.op == ProgramOp.STORE and n.dtype.is_floating}) == 1
  values = np.arange(27, dtype=np.float32).reshape(9, 3) * 0.25
  actual = [np.full((9, 3), np.nan, dtype=dtype) for dtype in (np.float32, np.float64)]
  _run_raw(program, tmp_path, [values], actual, dialect=dialect)
  np.testing.assert_array_equal(actual[0], values * 2)
  np.testing.assert_array_equal(actual[1], np.ones((9, 3)))
