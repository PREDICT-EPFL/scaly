"""Range IR reduction accumulators and contraction schedules, checked against ordered references."""

from __future__ import annotations

from typing import Annotated

import numpy as np
import pytest
from scipy import sparse

import scaly as sc
import scaly.codegen.aot as aot
from scaly.codegen import jit, render_c_module
from scaly.codegen.toolchain import BuildRecipe
from scaly.ir import program as p
from scaly.ir.expr import ExprOp
from scaly.ir.program import ProgramOp, RangeKind, walk_program
from scaly.ir.types import CanonicalPattern, TensorType, dtypes
from scaly.passes.program.vector import lower_vectors
from scaly.passes.range import lower_function, main_proc
from scaly.utils.names import NameScope
from tests.passes.range.counting import executed
from tests.passes.range.test_fusion import _check, _privates
from tests.passes.range.test_fusion import _function as _named_function
from tests.passes.range.test_schedule_lowering import _function


def _lowered(fn, *, vector_width=1):
  seen = {}
  aot.lower_function(fn, vector_width=vector_width, observe=seen.__setitem__)
  return main_proc(seen["lowered"])


def test_scheduling_reads_a_value_once_across_the_stores_that_share_it(monkeypatch: pytest.MonkeyPatch) -> None:
  from importlib import import_module

  from scaly.ir import range as r
  from scaly.passes.range.schedule import ScheduleTarget, schedule

  schedule_pass = import_module("scaly.passes.range.schedule")
  visits = 0
  sort = schedule_pass.toposort

  def counted(*args, **kwargs):
    nonlocal visits
    nodes = sort(*args, **kwargs)
    visits += len(nodes)
    return nodes

  monkeypatch.setattr(schedule_pass, "toposort", counted)
  lane_checks = 0
  lane_eligible = schedule_pass.lane_eligible

  def count_lane_checks(*args, **kwargs):
    nonlocal lane_checks
    lane_checks += 1
    return lane_eligible(*args, **kwargs)

  monkeypatch.setattr(schedule_pass, "lane_eligible", count_lane_checks)
  source, result = r.param("x", 1, dtypes.float64, "input"), r.param("y", 40, dtypes.float64, "output")
  value = r.index(source, r.const(0))
  for _ in range(200):
    value = r.alu(ProgramOp.SIN, value)
  stores = tuple(r.store(result, r.const(i), value, ()) for i in range(40))
  schedule(r.RangeGraph((source,), (result,), stores), ScheduleTarget(vector_width=4), names=NameScope(("x", "y")))
  assert visits <= 8 * len(sort(stores))
  assert lane_checks == 0


def test_a_dot_inside_a_reduction_runs_once_per_point(isolated_cache):
  rows, cols, inner, terms = 3, 7, 11, 17

  @sc.function
  def nested(
    x: Annotated[sc.MatrixXd, (rows, terms)],
    w: Annotated[sc.MatrixXd, (terms, inner)],
    y: Annotated[sc.MatrixXd, (cols, inner)],
    t_reduction: sc.Scalar64,
  ):
    return ((x @ w)[:, None, :] * y[None, :, :]).sum(axis=-1).block()

  counts = executed(lower_function(nested))
  assert counts[ProgramOp.MUL] == rows * inner * (terms + cols)
  rng = np.random.default_rng(1)
  x, w, y = (rng.normal(size=shape) for shape in ((rows, terms), (terms, inner), (cols, inner)))
  np.testing.assert_allclose(nested(x, w, y, np.array(0.0)), (x @ w) @ y.T, atol=1e-12)


@pytest.mark.parametrize("lanes", [1, 4])
@pytest.mark.parametrize("divide", [False, True], ids=["dot", "coefficient"])
def test_a_dot_leaves_unrelated_loops_exposed_by_an_affine_split(tmp_path, lanes, divide):
  from scaly.ir import range as r
  from scaly.ir.range_spec import verify_range
  from scaly.passes.range.bufferize import bufferize
  from scaly.passes.range.schedule import ScheduleTarget, schedule
  from tests.codegen.test_float32 import _run_raw

  dtype = dtypes.float64
  a, w, b = [r.param(name, size, dtype, "input") for name, size in (("a", 44), ("weights", 88), ("b", 80))]
  out = r.param("out", 8, dtype, "output")
  seed = r.range_(0, r.Dense(8))
  row, col, k = [r.range_(i, r.Dense(size), axis_type=r.AxisType.REDUCE) for i, size in enumerate((5, 8, 11), 1)]
  dot = r.reduce("add", r.alu(ProgramOp.MUL, r.index(a, (seed // 2) * 11 + k), r.index(w, k * 8 + col)), (k,))
  scale = r.index(a, (seed // 2) * 11)
  coefficient = r.alu(ProgramOp.DIV, r.index(a, (seed // 2) * 11 + col), r.const(1.0, dtype) + scale * scale) if divide else dot
  weight = r.index(b, (seed % 2 * 5 + row) * 8 + col)
  total = r.reduce("add", r.reduce("add", r.alu(ProgramOp.MUL, coefficient, weight), (col,)), (row,))
  root = r.store(out, seed, total, (seed,))
  names = NameScope(("a", "weights", "b", "out"))
  graph = schedule(r.RangeGraph((a, w, b), (out,), (root,)), ScheduleTarget(vector_width=lanes), names=names)
  verify_range(graph)

  placements = [
    n
    for n in r.toposort(graph.stores)
    if n.op == r.RangeOp.STORE and (n.args[2].op == ProgramOp.DIV if divide else n.args[2].op == r.RangeOp.REDUCE and n.args[2].args[2:] == (k,))
  ]
  assert len(placements) == 1
  (placed,) = placements
  assert [r.domain_of(axis) for axis in placed.args[3:]] == [r.Dense(4), r.Dense(8)]
  assert placed.attrs.get("reduction_schedule") == (None if divide else "rows")
  assert placed.args[-1].attrs["axis_type"] == (r.AxisType.VECTOR if lanes == 4 else r.AxisType.LOOP)

  buffers = {n.attrs["name"]: p.buffer(n.attrs["name"], dtype, (n.attrs["size"],)) for n in (a, w, b, out)}
  statements = bufferize(graph.stores, names, buffers)
  program = lower_vectors(p.program([p.proc("nested_dot", list(buffers.values()), statements)]))
  if lanes == 1 and divide:
    assert executed(program)[ProgramOp.DIV] == 4 * 8
  elif lanes == 1:
    assert executed(program)[ProgramOp.MUL] == 4 * 8 * 11 + 8 * 5 * 8
  rng = np.random.default_rng(57)
  a_data, w_data, b_data = [rng.integers(-4, 5, size=shape).astype(float) for shape in ((4, 11), (11, 8), (2, 5, 8))]
  actual = np.empty((4, 2))
  _run_raw(program, tmp_path, [a_data, w_data, b_data], [actual])
  if divide:
    expected = (a_data[:, :8] / (1 + a_data[:, :1] ** 2)) @ b_data.sum(axis=1).T
    np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=1e-14)
  else:
    np.testing.assert_array_equal(actual, (a_data @ w_data) @ b_data.sum(axis=1).T)


def test_grouped_outputs_select_the_dot_when_reductions_share_an_axis(tmp_path):
  from scaly.ir import range as r
  from scaly.ir.range_spec import spec_expanded, verify_range
  from scaly.passes.range.bufferize import bufferize
  from scaly.passes.range.schedule import ScheduleTarget, schedule
  from tests.codegen.test_float32 import _run_raw

  dtype = dtypes.float64
  a, w, b = [r.param(name, size, dtype, "input") for name, size in (("a", 32), ("weights", 8), ("b", 64))]
  y = r.param("y", 4, dtype, "output")
  row = r.range_(0, r.Dense(4))
  k = r.range_(1, r.Dense(8), axis_type=r.AxisType.REDUCE)
  q = r.range_(2, r.Dense(2), axis_type=r.AxisType.REDUCE)
  other = r.reduce("add", r.index(b, row * 16 + k * 2 + q), (k, q))
  dot = r.reduce("add", r.index(a, row * 8 + k) * r.index(w, k), (k,))
  original = r.RangeGraph((a, w, b), (y,), (r.store(y, row, other + dot, (row,)),))
  verify_range(original, spec_expanded)
  names = NameScope(("a", "weights", "b", "y"))
  scheduled = schedule(original, ScheduleTarget(vector_width=4), names=names)
  verify_range(scheduled, spec_expanded)
  assert scheduled.stores[0].attrs["reduction_schedule"] == "registers"

  buffers = {n.attrs["name"]: p.buffer(n.attrs["name"], dtype, (n.attrs["size"],)) for n in (a, w, b, y)}
  statements = bufferize(scheduled.stores, names, buffers)
  program = p.program([p.proc("shared_axis", list(buffers.values()), statements)])
  rng = np.random.default_rng(571)
  a_data, w_data, b_data = [rng.integers(-4, 5, size=shape).astype(float) for shape in ((4, 8), (8,), (4, 8, 2))]
  actual = np.full(4, np.nan)
  _run_raw(program, tmp_path, [a_data, w_data, b_data], [actual])
  np.testing.assert_array_equal(actual, b_data.sum(axis=(1, 2)) + a_data @ w_data)


@pytest.mark.parametrize(("rows", "terms"), [(0, 11), (3, 0), (7, 9), (9, 11)])
def test_grouped_outputs_keep_order_with_loaded_bounds(tmp_path, rows, terms):
  from scaly.ir import range as r
  from scaly.ir.range_spec import spec_expanded, verify_range
  from scaly.passes.range.bufferize import bufferize
  from scaly.passes.range.schedule import ScheduleTarget, schedule
  from tests.codegen.test_float32 import _run_raw

  a = r.param("a", 9 * 11, dtypes.float64, "input")
  w = r.param("weights", 11, dtypes.float64, "input")
  counts = r.param("counts", 2, dtypes.int64, "input")
  out = r.param("out", 18, dtypes.float64, "output")
  i = r.range_(0, r.Carried(9, trip=True), r.index(counts, 0))
  k = r.range_(1, r.Carried(11, trip=True), r.index(counts, 1), axis_type=r.AxisType.REDUCE)
  value = r.reduce("add", r.index(a, i * 11 + k) * r.index(w, k), (k,))
  graph = r.RangeGraph((a, w, counts), (out,), (r.store(out, 2 * i, value, (i,)),))
  params = [p.buffer(n.attrs["name"], n.dtype, (n.attrs["size"],)) for n in (a, w, counts, out)]
  names = NameScope(n.attrs["name"] for n in params)
  scheduled = schedule(graph, ScheduleTarget(), names=names)
  verify_range(scheduled, spec_expanded)
  assert scheduled.stores[0].attrs["reduction_schedule"] == "registers"
  body = bufferize(scheduled.stores, names, {n.attrs["name"]: n for n in params})
  (group,) = (n for n in body if n.op == ProgramOp.FOR and n.args[0].args[2] is p.const_int(4))
  (reduction,) = _reductions(group)
  assert sum(n.op == ProgramOp.LOAD and n.args[0].attrs["buffer"] == "weights" for n in walk_program(reduction)) == 1
  program = p.program([p.proc("loaded_group", params, body)])
  a_data = np.random.default_rng(900).integers(-9, 10, size=(9, 11)).astype(float)
  a_data[:, 0], a_data[:, 2] = 1e16, -1e16
  weights = np.ones(11)
  actual = np.full(18, -997.0)
  expected = actual.copy()
  expected[: 2 * rows : 2] = np.cumsum(a_data[:rows, :terms] * weights[:terms], axis=1)[:, -1] if terms else 0
  _run_raw(program, tmp_path, [a_data, weights, np.array([rows, terms], dtype=np.int64)], [actual])
  np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))


def test_rows_that_overlap_are_written_in_order() -> None:
  """The second row starts one entry after the first and its values win."""

  @sc.function
  def overlap(
    at: Annotated[sc.AnyTensor, sc.TensorType((2,), dtype=dtypes.int64)], a: Annotated[sc.MatrixXd, (2, 2)], b: Annotated[sc.MatrixXd, (2, 5)]
  ):
    return sc.scatter(sc.const(np.zeros(7)), at[:, None] + sc.const(np.arange(5))[None, :], (a @ b).block(), combine="set")

  b = np.array([[1.0, 2.0, 3.0, 4.0, 5.0], [0.0] * 5])
  np.testing.assert_array_equal(overlap(np.array([0, 1]), np.array([[1.0, 0.0], [10.0, 0.0]]), b), [1, 10, 20, 30, 40, 50, 0])


@pytest.mark.parametrize("lanes", [1, 4])
@pytest.mark.parametrize("kind", ["terms", "columns", "rows", "skipped"])
def test_only_rows_with_the_same_limits_are_computed_together(tmp_path, lanes, kind):
  """The number of terms or of columns differs from row to row, the number of rows is loaded, or some rows are not written."""
  from scaly.ir import range as r
  from scaly.ir.range_spec import spec_expanded, verify_range
  from scaly.passes.range.bufferize import bufferize
  from scaly.passes.range.schedule import ScheduleTarget, schedule
  from tests.codegen.test_float32 import _run_raw

  dtype = dtypes.float64
  a, b, out = (r.param(name, size, dtype, role) for name, size, role in (("a", 30, "input"), ("b", 20, "input"), ("out", 24, "output")))
  size = {"terms": 5, "columns": 4, "rows": 6, "skipped": 1}[kind]
  limits = r.param("limits", 6, dtypes.int64, "input", entries=(0, size))
  row = r.range_(0, r.Carried(6, trip=True), r.index(limits, 0)) if kind == "rows" else r.range_(0, r.Dense(6))
  limit = r.index(limits, row)
  column = r.range_(1, r.Carried(4, trip=True), limit) if kind == "columns" else r.range_(1, r.Dense(4))
  term = (
    r.range_(2, r.Carried(5, trip=True), limit, axis_type=r.AxisType.REDUCE)
    if kind == "terms"
    else r.range_(2, r.Dense(5), axis_type=r.AxisType.REDUCE)
  )
  value = r.reduce("add", r.index(a, 5 * row + term) * r.index(b, 4 * term + column), (term,))
  position = 4 * row + column
  if kind == "skipped":
    value = r.alu(ProgramOp.SELECT, r.alu(ProgramOp.EQ, limit, r.const(0)), r.const(0.0, dtype), value)
  zero = r.range_(3, r.Dense(24))
  written = r.store(out, position, value, (row, column))
  written = r.RangeNode(written.op, (r.store(out, zero, r.const(0.0, dtype), (zero,)), *written.args[1:]), written.attrs, dtype=written.dtype)
  graph = r.RangeGraph((a, b, limits), (out,), (written,))
  verify_range(graph, spec_expanded)
  names = NameScope(("a", "b", "limits", "out"))
  scheduled = schedule(graph, ScheduleTarget(vector_width=lanes), names=names)
  params = {n.attrs["name"]: p.buffer(n.attrs["name"], n.dtype, (n.attrs["size"],)) for n in (a, b, limits, out)}
  program = lower_vectors(p.program([p.proc("limited", list(params.values()), bufferize(scheduled.stores, names, params))]))
  rng = np.random.default_rng(705)
  x, y = rng.integers(-9, 10, size=(6, 5)).astype(float), rng.integers(-9, 10, size=(5, 4)).astype(float)
  loaded = np.array([5, 0, 1, 3, 4, 2]) % (size + 1) if kind != "rows" else np.full(6, 5)
  expected = np.zeros((6, 4))
  for i in range(6):
    if not (kind == "rows" and i >= loaded[0] or kind == "skipped" and loaded[i] == 0):
      terms, columns = loaded[i] if kind == "terms" else 5, loaded[i] if kind == "columns" else 4
      expected[i, :columns] = x[i, :terms] @ y[:terms, :columns]
  _run_raw(program, tmp_path, [x, y, loaded.astype(np.int64)], [actual := np.full((6, 4), np.nan)])
  np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("lanes", [2, 4, 8, "auto"])
def test_a_sum_leaves_a_loop_it_shares_with_grouped_outputs_out_of_lanes(tmp_path, lanes):
  """Partial sums in registers inside outputs that already run in lanes gave wrong numbers."""
  from scaly.ir import range as r
  from scaly.passes.range.bufferize import bufferize
  from scaly.passes.range.schedule import ScheduleTarget, schedule
  from tests.codegen.test_float32 import _run_raw

  dtype = dtypes.float64
  a, b, out = (r.param(name, size, dtype, kind) for name, size, kind in (("a", 5, "input"), ("b", 8, "input"), ("out", 4, "output")))
  count = r.param("count", 1, dtypes.int64, "input", entries=(0, 5))
  column = r.range_(0, r.Dense(4))
  term = r.range_(1, r.Carried(5, trip=True), r.index(count, 0), axis_type=r.AxisType.REDUCE)
  sums = [r.reduce("add", value, (term,)) for value in (r.index(a, term) * r.index(b, term + column), r.index(a, term))]
  sums = [r.RangeNode(n.op, n.args, {**n.attrs, "promoted": True, "ordered": True}, dtype=n.dtype) for n in sums]
  graph = r.RangeGraph((a, b, count), (out,), (r.store(out, column, sums[0] + sums[1], (column,)),))
  names = NameScope(("a", "b", "count", "out"))
  scheduled = schedule(graph, ScheduleTarget(vector_width=lanes), names=names)
  params = {n.attrs["name"]: p.buffer(n.attrs["name"], n.dtype, (n.attrs["size"],)) for n in (a, b, count, out)}
  body = bufferize(scheduled.stores, names, params)
  program = lower_vectors(p.program([p.proc("shared_loop", list(params.values()), body)]))
  x, y = np.arange(1.0, 6.0), np.arange(8.0) ** 2
  _run_raw(program, tmp_path, [x, y, np.array([4], dtype=np.int64)], [actual := np.full(4, np.nan)])
  np.testing.assert_array_equal(actual, [x[:4] @ y[j : j + 4] + x[:4].sum() for j in range(4)])


def _compile_loaded_start_sum(graph, lanes, tmp_path, inputs, output):
  from scaly.ir.range_spec import spec_expanded, verify_range
  from scaly.passes.range.bufferize import bufferize
  from scaly.passes.range.schedule import ScheduleTarget, schedule
  from tests.codegen.test_float32 import _run_raw

  params = {n.attrs["name"]: p.buffer(n.attrs["name"], n.dtype, (n.attrs["size"],)) for n in (*graph.inputs, *graph.outputs)}
  names = NameScope(params)
  verify_range(graph, spec_expanded)
  scheduled = schedule(graph, ScheduleTarget(vector_width=lanes), names=names)
  verify_range(scheduled, spec_expanded)
  body = bufferize(scheduled.stores, names, params)
  program = lower_vectors(p.program([p.proc("loaded_start", list(params.values()), body)]))
  _run_raw(program, tmp_path, inputs, [output])


@pytest.mark.parametrize(("promoted", "lanes"), [(True, 1), (True, 2), (True, 4), (True, 8), (True, "auto"), (7, 4)])
def test_large_sum_with_loaded_start(tmp_path, lanes, promoted):
  from scaly.ir import range as r

  m, n, k = 3, 20, 513
  f64, i64 = dtypes.float64, dtypes.int64
  a, b = r.param("a", m * k + 10, f64, "input"), r.param("b", k * n, f64, "input")
  ptr = r.param("ptr", m, i64, "input", entries=(0, 10))
  lim, cols = r.param("lim", 1, i64, "input", entries=(0, k)), r.param("cols", 1, i64, "input", entries=(0, n))
  out = r.param("out", m * n, f64, "output")
  row, col = r.range_(0, r.Dense(m)), r.range_(1, r.Carried(n, trip=True), r.index(cols, 0))
  term = r.range_(2, r.Carried(k, trip=True), r.index(lim, 0), axis_type=r.AxisType.REDUCE)
  red = r.reduce("add", r.index(a, r.index(ptr, row) + term) * r.index(b, n * term + col), (term,))
  red = r.RangeNode(red.op, red.args, {**red.attrs, "ordered": True, "promoted": promoted}, dtype=f64)
  graph = r.RangeGraph((a, b, ptr, lim, cols), (out,), (r.store(out, n * row + col, red, (row, col)),))

  rng = np.random.default_rng(720)
  x = rng.integers(-9, 10, size=m * k + 10).astype(float)
  y = rng.integers(-9, 10, size=(k, n)).astype(float)
  starts, terms, columns = np.array([3, 0, 10], dtype=np.int64), 509, 17
  actual = np.full((m, n), np.nan)
  expected = actual.copy()
  expected[:, :columns] = [x[start : start + terms] @ y[:terms, :columns] for start in starts]
  _compile_loaded_start_sum(graph, lanes, tmp_path, [x, y, starts, np.array([terms], dtype=np.int64), np.array([columns], dtype=np.int64)], actual)
  np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize(("promoted", "lanes"), [(True, 1), (True, 2), (True, 4), (True, 8), (True, "auto"), (7, 4)])
def test_sum_with_loaded_start_shares_its_loop(tmp_path, lanes, promoted):
  from scaly.ir import range as r

  f64, i64 = dtypes.float64, dtypes.int64
  a, b = r.param("a", 32, f64, "input"), r.param("b", 16, f64, "input")
  ptr = r.param("ptr", 3, i64, "input", entries=(0, 16))
  lim = r.param("lim", 1, i64, "input", entries=(0, 16))
  out = r.param("out", 4, f64, "output")
  row = r.range_(0, r.Dense(3))
  term = r.range_(1, r.Carried(16, trip=True), r.index(lim, 0), axis_type=r.AxisType.REDUCE)
  first = r.reduce("add", r.index(a, r.index(ptr, row) + term), (term,))
  first = r.RangeNode(first.op, first.args, {**first.attrs, "ordered": True, "promoted": promoted}, dtype=f64)
  second = r.reduce("add", r.index(b, term), (term,))
  graph = r.RangeGraph((a, b, ptr, lim), (out,), (r.store(r.store(out, row, first, (row,)), r.const(3), second, ()),))

  x, y = np.arange(32.0) ** 2, np.arange(16.0) + 1
  starts, terms = np.array([7, 0, 16], dtype=np.int64), 13
  actual = np.full(4, np.nan)
  _compile_loaded_start_sum(graph, lanes, tmp_path, [x, y, starts, np.array([terms], dtype=np.int64)], actual)
  np.testing.assert_array_equal(actual, [*(x[start : start + terms].sum() for start in starts), y[:terms].sum()])


def test_sum_with_loaded_start_reads_an_inner_index(tmp_path):
  from scaly.ir import range as r

  a = r.param("a", 32, dtypes.float64, "input")
  ptr = r.param("ptr", 3, dtypes.int64, "input", entries=(0, 16))
  lim = r.param("lim", 1, dtypes.int64, "input", entries=(0, 16))
  out = r.param("out", 1, dtypes.float64, "output")
  term = r.range_(0, r.Carried(16, trip=True), r.index(lim, 0), axis_type=r.AxisType.REDUCE)
  row = r.range_(1, r.Dense(3), axis_type=r.AxisType.REDUCE)
  inner = r.reduce("add", r.index(a, r.index(ptr, row) + term), (row,))
  outer = r.reduce("add", inner, (term,))
  outer = r.RangeNode(outer.op, outer.args, {**outer.attrs, "ordered": True, "promoted": 7}, dtype=outer.dtype)
  graph = r.RangeGraph((a, ptr, lim), (out,), (r.store(out, r.const(0), outer, ()),))

  x = np.arange(32.0) ** 2
  starts, terms = np.array([3, 0, 16], dtype=np.int64), 13
  actual = np.full(1, np.nan)
  _compile_loaded_start_sum(graph, 4, tmp_path, [x, starts, np.array([terms], dtype=np.int64)], actual)
  np.testing.assert_array_equal(actual, [x[starts[:, None] + np.arange(terms)].sum()])


def test_loaded_start_comes_from_a_sum_over_the_shared_loop(tmp_path):
  from scaly.ir import range as r

  f64, i64 = dtypes.float64, dtypes.int64
  a, b = r.param("a", 32, f64, "input"), r.param("b", 16, f64, "input")
  lim, ptr = r.param("lim", 1, i64, "input", entries=(0, 16)), r.param("ptr", 16, i64, "input", entries=(0, 16))
  out = r.param("out", 1, f64, "output")
  count_buf, start_buf = r.param("count", 1, f64, "private"), r.param("start", 1, i64, "private")
  term = r.range_(0, r.Carried(16, trip=True), r.index(lim, 0), axis_type=r.AxisType.REDUCE)
  zero = r.const(0)
  attrs = {"kind": "add", "ordered": True, "promoted": 7}
  count = r.RangeNode(r.RangeOp.REDUCE, (r.const(0.0, f64), r.index(b, term), term), attrs, dtype=f64)
  slot = r.RangeNode(ProgramOp.CAST, (r.index(r.store(count_buf, zero, count, ()), zero),), dtype=i64)
  start = r.index(r.store(start_buf, zero, r.index(ptr, slot), ()), zero)
  total = r.RangeNode(r.RangeOp.REDUCE, (r.const(0.0, f64), r.index(a, start + term), term), attrs, dtype=f64)
  graph = r.RangeGraph((a, b, lim, ptr), (out,), (r.store(out, zero, total, ()),))

  x, y = np.arange(32.0), np.r_[np.ones(5), np.zeros(11)]
  starts, terms = np.arange(15, -1, -1, dtype=np.int64), 13
  expected_start = starts[int(y[:terms].sum())]
  actual = np.full(1, np.nan)
  _compile_loaded_start_sum(graph, 4, tmp_path, [x, y, np.array([terms], dtype=np.int64), starts], actual)
  np.testing.assert_array_equal(actual, [x[expected_start : expected_start + terms].sum()])


@pytest.mark.parametrize("terms", [0, 5, 17])
def test_a_copied_operand_follows_the_loaded_number_of_terms(tmp_path, terms):
  from scaly.ir import range as r
  from scaly.passes.range.bufferize import bufferize
  from scaly.passes.range.schedule import ScheduleTarget, schedule
  from tests.codegen.test_float32 import _run_raw

  dtype = dtypes.float64
  a, b, out = (r.param(name, size, dtype, role) for name, size, role in (("a", 136, "input"), ("b", 680, "input"), ("out", 320, "output")))
  count = r.param("count", 1, dtypes.int64, "input", entries=(0, 17))
  row, column = r.range_(0, r.Dense(8)), r.range_(1, r.Dense(40))
  term = r.range_(2, r.Carried(17, trip=True), r.index(count, 0), axis_type=r.AxisType.REDUCE)
  value = r.reduce("add", r.index(a, 17 * row + term) * r.index(b, 17 * column + term), (term,))
  graph = r.RangeGraph((a, b, count), (out,), (r.store(out, 40 * row + column, value, (row, column)),))
  names = NameScope(("a", "b", "count", "out"))
  scheduled = schedule(graph, ScheduleTarget(vector_width=4), names=names)
  assert any("stage_read" in n.attrs for n in r.toposort(scheduled.stores))
  params = {n.attrs["name"]: p.buffer(n.attrs["name"], n.dtype, (n.attrs["size"],)) for n in (a, b, count, out)}
  program = lower_vectors(p.program([p.proc("copied", list(params.values()), bufferize(scheduled.stores, names, params))]))
  rng = np.random.default_rng(741)
  x, y = rng.integers(-9, 10, size=(8, 17)).astype(float), rng.integers(-9, 10, size=(40, 17)).astype(float)
  _run_raw(program, tmp_path, [x, y, np.array([terms], dtype=np.int64)], [actual := np.full((8, 40), np.nan)])
  np.testing.assert_array_equal(actual, x[:, :terms] @ y[:, :terms].T)


def _assert_loaded_reduction_lanes(program, dtype, *, groups=1):
  reductions = [
    n
    for n in walk_program(program)
    if n.op == ProgramOp.FOR
    and n.args[0].attrs["kind"] == RangeKind.REDUCE
    and any(a.op == ProgramOp.LOAD for bound in n.args[0].args[:2] for a in walk_program(bound))
  ]
  assert len(reductions) == 2 * groups, "expected a full lane groups loop and a remainder loop per reduction"
  blocks = [n for n in reductions if n.args[0].args[2].attrs["value"] > 1]
  assert len(blocks) == groups
  initial = {n.attrs["target"]: n for n in walk_program(program) if n.op == ProgramOp.ASSIGN and n.attrs.get("declare")}
  for block in blocks:
    _, end, step = block.args[0].args
    (tail,) = [n for n in reductions if n.args[0].args[0] is end]
    assert tail.args[0].args[2] == p.const_int(1)
    updates = [n for n in block.args[1:] if n.op == ProgramOp.ASSIGN and n.dtype.is_floating and not n.attrs.get("declare")]
    names = {n.attrs["target"] for n in updates}
    assert len(updates) == len(names) == step.attrs["value"]
    assert all(n.dtype == initial[n.attrs["target"]].dtype == dtype for n in updates)


@pytest.mark.parametrize("lanes", [2, 4, 8])
@pytest.mark.parametrize("fused", [False, True])
def test_static_scatter_keeps_source_order(lanes, fused, isolated_cache, monkeypatch):
  size = 2 * lanes + 1

  @sc.function
  def scatter(v: Annotated[sc.VectorXd, size]):
    zero = sc.const(np.zeros(6))
    result = sc.scatter(zero, [2], v[:1]) if fused else sc.scatter(zero, [2] * size, v)
    if fused:
      for i in range(1, size):
        result = result + sc.scatter(zero, [2], v[i : i + 1])
    return result.block()

  monkeypatch.setattr(jit, "native_recipe", lambda _: BuildRecipe(cpu="native", vector_width=lanes))
  values = np.zeros(size)
  values[[0, 1, lanes, lanes + 1, 2 * lanes]] = [1e16, 1.0, -1e16, 2.0, 3.0]
  expected = np.zeros(6)
  np.add.at(expected, [2] * size, values)
  np.testing.assert_array_equal(scatter(values), expected)


@pytest.mark.parametrize("lanes", [2, 4, 8])
def test_dense_sum_still_splits_into_lanes(lanes, isolated_cache, monkeypatch):
  size = 2 * lanes + 1

  @sc.function
  def total(x: Annotated[sc.VectorXd, size]):
    return x.sum().block()

  monkeypatch.setattr(jit, "native_recipe", lambda _: BuildRecipe(cpu="native", vector_width=lanes))
  values = np.arange(size, dtype=np.float64)
  np.testing.assert_array_equal(total(values), values.sum())
  reductions = list(_reductions(main_proc(aot.lower_function(total, vector_width=lanes))))
  assert sorted(loop.args[0].args[2].attrs["value"] for loop in reductions) == [lanes]


@pytest.mark.parametrize("dtype", [sc.dtypes.float64, sc.dtypes.float32], ids=["float64", "float32"])
def test_blocked_sum_has_typed_lanes_and_a_remainder(dtype, isolated_cache):
  lengths = np.array([1, 0, *range(2, 18)])
  shape = (len(lengths), int(max(lengths)))
  rows = np.repeat(np.arange(shape[0]), lengths)
  cols = np.concatenate([np.arange(n) for n in lengths])
  pattern = CanonicalPattern(shape, tuple(rows.tolist()), tuple(cols.tolist()))

  @sc.function
  def blocked_sum(
    x: Annotated[sc.AnyTensor, sc.TensorType(shape, dtype, pattern=pattern), sc.CSR],
  ) -> Annotated[sc.AnyTensor, "y"]:
    return x.sum(axis=1).block()

  values = np.random.default_rng(71).uniform(0.1, 1, pattern.nnz).astype(dtype.numpy())
  x = sparse.csr_array((values, (rows, cols)), shape=shape)
  expected = x.toarray().sum(axis=1, dtype=dtype.numpy())
  actual = blocked_sum(x)
  assert isinstance(actual, np.ndarray)
  assert actual.dtype == expected.dtype
  np.testing.assert_array_max_ulp(actual, expected, maxulp=4)
  _assert_loaded_reduction_lanes(aot.lower_function(blocked_sum, vector_width="auto"), dtype)


def test_triangular_row_dots_have_lanes_inside_each_row(isolated_cache):
  n = 18
  rows, cols = np.tril_indices(n, -1)
  pattern = CanonicalPattern((n, n), tuple(rows.tolist()), tuple(cols.tolist()))
  triangle = Annotated[sc.AnyTensor, sc.TensorType(pattern.shape, pattern=pattern), "T", sc.CSR]

  def row_dots_body(T, x):
    return (T.T @ x).block()

  row_dots = sc.Function.build(
    row_dots_body,
    (
      triangle,
      Annotated[sc.Expr[np.ndarray], n, "x"],
    ),
    outputs=Annotated[sc.AnyTensor, "y"],
    name="row_dots",
  )

  rng = np.random.default_rng(72)
  t = sparse.csr_array((rng.uniform(0.01, 0.1, pattern.nnz), (rows, cols)), shape=pattern.shape)
  x = rng.uniform(0.1, 1, n)
  transpose = t.toarray().T
  np.testing.assert_allclose(np.asarray(row_dots(t, x)), transpose @ x, atol=1e-14, rtol=1e-14)
  _assert_loaded_reduction_lanes(aot.lower_function(row_dots, vector_width="auto"), sc.dtypes.float64)


@pytest.mark.parametrize("kind", ["max", "min"])
def test_loaded_extrema_have_lanes_and_propagate_nan(kind, isolated_cache, monkeypatch):
  from scaly.codegen import jit
  from scaly.codegen.toolchain import BuildRecipe

  monkeypatch.setattr(jit, "native_recipe", lambda _compiler: BuildRecipe(cpu="native", vector_width=4))
  lengths = np.array([0, 1, 3, 9, 17, 17])
  shape = (len(lengths), int(max(lengths)))
  rows = np.repeat(np.arange(shape[0]), lengths)
  cols = np.concatenate([np.arange(n) for n in lengths])
  pattern = CanonicalPattern(shape, tuple(rows.tolist()), tuple(cols.tolist()))
  dtype = sc.dtypes.float32

  @sc.function
  def extrema(x: Annotated[sc.AnyTensor, sc.TensorType(shape, dtype, pattern=pattern), sc.CSR]) -> Annotated[sc.AnyTensor, "y"]:
    return getattr(x, kind)(axis=1).block()

  sign = 1 if kind == "max" else -1
  values = sign * (cols - 7).astype(dtype.numpy())
  values[rows == 4] = -sign * (cols[rows == 4] + 1)
  values[(rows == 4) & (cols == 3)] = -0.5 * sign
  values[(rows == 5) & (cols == 1)] = np.nan
  x = sparse.csr_array((values, (rows, cols)), shape=shape)
  for nan_tail in (False, True):
    if nan_tail:
      x.data[(rows == 3) & (cols == 8)] = np.nan
      x.data[(rows == 4) & (cols == 2)] = sign * np.inf
    np.testing.assert_array_equal(extrema(x), getattr(x.toarray(), kind)(axis=1))
  _assert_loaded_reduction_lanes(aot.lower_function(extrema, vector_width=4), dtype, groups=2)


@pytest.mark.parametrize("domain", ["compressed", "carried"])
def test_extrema_of_computed_values_split_into_lanes(tmp_path, domain):
  from scaly.ir import range as r
  from scaly.ir.range_spec import spec_expanded, verify_range
  from scaly.passes.range.bufferize import bufferize
  from scaly.passes.range.schedule import ScheduleTarget, schedule
  from tests.codegen.test_float32 import _run_raw

  dtype = dtypes.float64
  x = r.param("x", 19, dtype, "input")
  stop = r.param("stop", 1, dtypes.int64, "input")
  y = r.param("y", 1, dtype, "output")
  bounds, end = (r.Compressed((0, 17)), r.const(0)) if domain == "compressed" else (r.Carried(19, trip=True), r.index(stop, 0))
  k = r.range_(0, bounds, end, axis_type=r.AxisType.REDUCE)
  value = r.reduce("max", r.alu(ProgramOp.ABS, r.index(x, k)), (k,))
  graph = r.RangeGraph((x, stop), (y,), (r.store(y, r.const(0), value, ()),))
  verify_range(graph, spec_expanded)
  names = NameScope(("x", "stop", "y"))
  scheduled = schedule(graph, ScheduleTarget(vector_width=4), names=names)
  verify_range(scheduled, spec_expanded)
  assert scheduled.stores[0].args[2].args[2].attrs["axis_type"] == r.AxisType.VECTOR

  buffers = {n.attrs["name"]: p.buffer(n.attrs["name"], n.dtype, (n.attrs["size"],)) for n in (x, stop, y)}
  statements = bufferize(scheduled.stores, names, buffers)
  program = p.program([p.proc("loaded_extrema", list(buffers.values()), statements)])
  data = np.arange(-1.0, -20.0, -1.0)
  for bad in (None, 0, 6, 16):
    values = data.copy()
    if bad is not None:
      values[bad] = np.nan
    result = np.zeros(1)
    (folder := tmp_path / str(bad)).mkdir()  # Windows cannot replace a loaded library.
    _run_raw(program, folder, [values, np.array([17], dtype=np.int64)], [result])
    np.testing.assert_array_equal(result[0], np.abs(values[:17]).max())


@pytest.mark.parametrize("lanes", [1, 4])
def test_contracted_scan_subtracts_in_order(lanes, isolated_cache, monkeypatch):
  @sc.function
  def step(carry: Annotated[sc.MatrixXd, (5, 5)], x: sc.Vector5d, y: sc.Vector5d):
    return carry - x[:, None] * y[None, :]

  @sc.function
  def subtract(start: Annotated[sc.MatrixXd, (5, 5)], xs: Annotated[sc.MatrixXd, (8, 5)], ys: Annotated[sc.MatrixXd, (8, 5)]):
    return sc.scan(step, start, (xs, ys), length=8)[0].block()

  monkeypatch.setattr(jit, "native_recipe", lambda _: BuildRecipe(cpu="native", vector_width=lanes))
  start = np.full((5, 5), 100.0)
  xs = ys = np.ones((8, 5))
  expected = start.copy()
  for x, y in zip(xs, ys, strict=True):
    expected -= x[:, None] * y[None, :]
  np.testing.assert_array_equal(subtract(start, xs, ys), expected)


@pytest.mark.parametrize("lanes", [2, 4])
@pytest.mark.parametrize("dtype", [dtypes.float32, dtypes.float64], ids=["float32", "float64"])
@pytest.mark.parametrize("kind", ["max", "min"])
def test_dense_extrema_split_into_lanes(kind, dtype, lanes, isolated_cache, monkeypatch):
  @sc.function
  def extrema(x: Annotated[sc.DenseTensor, TensorType((17,), dtype)]):
    return getattr(x, kind)().block()

  monkeypatch.setattr(jit, "native_recipe", lambda _: BuildRecipe(cpu="native", vector_width=lanes))
  values = np.full(17, -1.0 if kind == "max" else 1.0, dtype=dtype.numpy())
  # Which of two tied zeros is kept is not specified, as in NumPy, so compare values only.
  for pair in [(0.0, -0.0), (-0.0, 0.0), (0.0, np.nan), (np.nan, 0.0), (np.inf, -np.inf)]:
    values[[3, 8]] = pair
    np.testing.assert_array_equal(extrema(values), getattr(np, kind)(values))
  reductions = _reductions(main_proc(aot.lower_function(extrema, vector_width=lanes)))
  assert sorted(loop.args[0].args[2].attrs["value"] for loop in reductions) == [lanes]

  @sc.function
  def masked(x: Annotated[sc.DenseTensor, TensorType((17,), dtype)]):
    return getattr(sc.where(x < 0.5, x.abs(), 0.0), kind)().block()

  reductions = _reductions(main_proc(aot.lower_function(masked, vector_width=lanes)))
  assert sorted(loop.args[0].args[2].attrs["value"] for loop in reductions) == [lanes]
  np.testing.assert_array_equal(masked(values), getattr(np, kind)(np.where(values < 0.5, np.abs(values), 0.0)))


@pytest.mark.parametrize(("rows", "lanes"), [(8, 1), (8, "auto"), (3, "auto"), (4, "auto")])
def test_gram_keeps_a_register_per_sum(monkeypatch, isolated_cache, rows, lanes):
  flags = jit.compile_flags
  monkeypatch.setattr(jit, "compile_flags", lambda recipe=None: (*flags(recipe), "-ffp-contract=off"))
  monkeypatch.setattr(jit, "native_recipe", lambda _: BuildRecipe(cpu="native", vector_width=lanes))
  fn = _function(((rows, 16),), lambda a: a @ a.T)
  a = np.random.default_rng(71).normal(size=(rows, 16))
  proc = _lowered(fn, vector_width=lanes)
  assert _scratch_shapes(proc) == []  # two passes per row do not pay for a copy
  assert max(_accumulator_count(loop) for loop in _reductions(proc)) == min(rows, 8)

  expected = np.zeros((rows, rows))
  for column in a.T:
    expected += column[:, None] * column
  np.testing.assert_array_equal(fn((a,)), expected)


def _scratch_shapes(proc):
  return [n.attrs["shape"] for n in proc.args if n.op == ProgramOp.BUFFER and n.attrs["address_space"] == "private"]


def _accumulator_count(loop):
  return len({n.attrs["target"] for n in loop.args[1:] if n.op == ProgramOp.ASSIGN and not n.attrs.get("declare")})


def _reductions(proc):
  return (n for n in walk_program(proc) if n.op == ProgramOp.FOR and n.args[0].attrs["kind"] == RangeKind.REDUCE)


@pytest.mark.parametrize("lanes", [1, 4])
def test_an_outer_table_read_is_computed_before_the_inner_range(tmp_path, lanes):
  from scaly.ir import range as r
  from scaly.passes.range.bufferize import bufferize
  from scaly.passes.range.schedule import ScheduleTarget, schedule
  from tests.codegen.test_float32 import _run_raw

  dtype = sc.dtypes.float64
  data = np.random.default_rng(560).normal(size=5)
  x, y = r.param("x", 35, dtype, "input"), r.param("y", 35, dtype, "output")
  outer, inner = r.range_(0, r.Dense(5)), r.range_(1, r.Dense(7))
  at = outer * 7 + inner
  invariant = r.alu(ProgramOp.SIN, r.index(r.table(data), outer))
  root = r.store(y, at, r.alu(ProgramOp.MUL, invariant, r.index(x, at)), (outer, inner))
  params = [p.buffer("x", dtype, (35,)), p.buffer("y", dtype, (35,))]
  scope = NameScope(("x", "y"))
  stages = schedule(r.RangeGraph((), (), (root,), auto_scalarize=False), ScheduleTarget(vector_width=lanes), names=scope).stores
  body = bufferize(stages, scope, dict(zip(("x", "y"), params, strict=True)))
  program = lower_vectors(p.program([p.proc("table_read", params, body)]))
  (outer_loop,) = [n for n in body if n.op == ProgramOp.FOR]
  table_read = next(n for n in outer_loop.args[1:] if any(a.op == ProgramOp.SIN for a in walk_program(n)))
  assert table_read.op == ProgramOp.ASSIGN
  assert not any(n.op == ProgramOp.SIN for stmt in outer_loop.args[1:] if stmt.op == ProgramOp.FOR for n in walk_program(stmt))
  values, actual = np.arange(35.0).reshape(5, 7), np.empty((5, 7))
  _run_raw(program, tmp_path, [values], [actual])
  np.testing.assert_allclose(actual, np.sin(data)[:, None] * values, rtol=1e-14, atol=1e-14)


def test_a_store_without_loops_computes_outer_invariant_work_once():
  from scaly.ir import range as r
  from scaly.passes.range.schedule import ScheduleTarget, schedule

  dtype = sc.dtypes.float64
  x, v, y = r.param("x", 30, dtype, "input"), r.param("v", 6, dtype, "input"), r.param("y", 1, dtype, "output")
  i, j = r.range_(0, r.Dense(5)), r.range_(1, r.Dense(6))
  term = r.alu(ProgramOp.MUL, r.index(x, i * 6 + j), r.alu(ProgramOp.SIN, r.index(v, j)))
  root = r.store(y, r.const(0), r.reduce("add", term, (i, j)), ())
  graph = r.RangeGraph((x, v), (y,), (root,), auto_scalarize=False)
  nodes = r.toposort(schedule(graph, ScheduleTarget(vector_width=1), names=NameScope(("x", "v", "y"))).stores)
  # sin(v[j]) fills a buffer once per j before the sum instead of running once per (i, j) inside it.
  (sin,) = [n for n in nodes if n.op == ProgramOp.SIN]
  assert [n.op for n in nodes if sin in n.args] == [r.RangeOp.STORE]


def test_a_possibly_empty_range_keeps_its_invariant_reads_in_the_body(tmp_path):
  from scaly.ir import range as r
  from scaly.passes.range.bufferize import bufferize
  from tests.codegen.test_float32 import _run_raw

  dtype = sc.dtypes.float64
  x, y = r.param("x", 2, dtype, "input"), r.param("y", 3, dtype, "output")
  row = r.range_(0, r.Dense(3))
  k = r.range_(1, r.Compressed((0, 1, 1, 2)), row, axis_type=r.AxisType.REDUCE)
  at = r.index(r.table(np.array([0, 100, 1], dtype=np.int64)), row)
  read = r.index(r.table(np.array([3.0, 7.0])), at)
  root = r.store(y, row, r.reduce("add", r.alu(ProgramOp.MUL, r.index(x, k), read), (k,)), (row,))
  params = [p.buffer("x", dtype, (2,)), p.buffer("y", dtype, (3,))]
  body = bufferize([root], NameScope(("x", "y")), dict(zip(("x", "y"), params, strict=True)))
  program = p.program([p.proc("empty_row", params, body)])
  table = next(n.attrs["name"] for n in body if n.op == ProgramOp.BUFFER and n.dtype.is_floating)
  (outer,) = [n for n in body if n.op == ProgramOp.FOR]
  assert not any(
    n.op == ProgramOp.LOAD and n.args[0].attrs["buffer"] == table for stmt in outer.args[1:] if stmt.op != ProgramOp.FOR for n in walk_program(stmt)
  )
  actual = np.empty(3)
  _run_raw(program, tmp_path, [np.array([2.0, 5.0])], [actual])
  np.testing.assert_array_equal(actual, [6.0, 0.0, 35.0])


def test_adjacent_stores_preserve_shared_scalar_work(tmp_path, monkeypatch):
  from scaly.ir import range as r
  from scaly.passes.range.bufferize import bufferize
  from scaly.passes.range.schedule import ScheduleTarget, schedule
  from tests.codegen.test_float32 import _run_raw

  counts = []
  for depth in (8, 12):
    x, y = r.param("x", 16, sc.dtypes.float64, "input"), r.param("y", 16, sc.dtypes.float64, "output")
    a, b = r.range_(0, r.Dense(8)), r.range_(1, r.Dense(8))

    def expression(at):
      value = r.index(x, at)
      for _ in range(depth):
        value = r.alu(ProgramOp.ADD, r.alu(ProgramOp.SIN, value), value)
      return value

    first = r.store(y, a, expression(a), (a,))
    root = r.store(first, b + 8, expression(b + 8), (b,))
    original, count = r.RangeNode.__new__, 0

    def counted(cls, *args, **kwargs):
      nonlocal count
      count += 1
      return original(cls, *args, **kwargs)

    with monkeypatch.context() as patch:
      patch.setattr(r.RangeNode, "__new__", staticmethod(counted))
      stages = schedule(r.RangeGraph((), (), (root,), auto_scalarize=False), ScheduleTarget(vector_width=1), names=NameScope()).stores
    counts.append(count)
  assert counts[1] <= 2 * counts[0]
  params = [p.buffer("x", sc.dtypes.float64, (16,)), p.buffer("y", sc.dtypes.float64, (16,))]
  body = bufferize(stages, NameScope(("x", "y")), dict(zip(("x", "y"), params, strict=True)))
  program = p.program([p.proc("adjacent_stores", params, body)])
  values, actual = np.arange(16.0) * 0.25, np.empty(16)
  expected = values.copy()
  for _ in range(12):
    expected = np.sin(expected) + expected
  _run_raw(program, tmp_path, [values], [actual])
  np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=1e-14)


def test_integer_gram_keeps_the_transpose_in_place(isolated_cache):
  @sc.function("integer_gram")
  def gram(a: Annotated[sc.DenseTensor, TensorType((8, 16), dtype=dtypes.int64)]) -> Annotated[sc.AnyTensor, "y"]:
    # The public @ operator rejects integer operands, so exercise the lowering through the expression dialect.
    return sc.Expr(ExprOp.MATMUL, (a, a.T), TensorType((8, 8), dtype=a.type.dtype)).block()

  assert _scratch_shapes(_lowered(gram, vector_width=4)) == []
  a = np.random.default_rng(71).integers(-8, 9, size=(8, 16))
  np.testing.assert_array_equal(gram(a), a @ a.T)


@pytest.mark.parametrize("stages", [3, 16])
def test_mapped_gram_can_share_its_function_with_a_direct_call(monkeypatch, isolated_cache, stages):
  from scaly.codegen import jit

  monkeypatch.setattr(jit, "native_recipe", lambda _: BuildRecipe(cpu="native", vector_width=4))

  @sc.function("gram_stage")
  def gram(a: Annotated[sc.MatrixXd, (8, 16)]) -> Annotated[sc.AnyTensor, "y"]:
    return (a @ a.T).block()

  @sc.function("mixed_gram")
  def both(
    inputs: sc.Tup[Annotated[sc.DenseTensor, sc.TensorType((stages, 8, 16)), "batch"], Annotated[sc.MatrixXd, (8, 16), "single"]],
  ) -> sc.Tup[Annotated[sc.AnyTensor, "mapped"], Annotated[sc.AnyTensor, "direct"]]:
    batch, single = inputs
    return sc.tup(sc.vmap(gram, stages)(batch), gram(single))

  seen = {}
  program = aot.lower_function(both, vector_width=4, observe=seen.__setitem__)
  root = main_proc(seen["lowered"])
  mapped = next(n for n in walk_program(root) if n.op == ProgramOp.FOR and (n.args[0].attrs.get("mapped") or n.attrs.get("vector_mapped")))
  direct_call = next(n for n in root.args if n.op == ProgramOp.CALL)
  procs = {n.attrs["name"]: n for n in seen["lowered"].args if n.op == ProgramOp.PROC}
  assert _scratch_shapes(procs[direct_call.attrs["callee"]]) == []
  written = {n.args[0].attrs["buffer"] for n in walk_program(mapped) if n.op == ProgramOp.STORE}
  transpose_shapes = [
    n.attrs["shape"]
    for n in root.args
    if n.op == ProgramOp.BUFFER and n.attrs["address_space"] == "private" and n.attrs["name"] in written and n.attrs["shape"] == (16 * 8,)
  ]
  assert transpose_shapes == []
  assert any(n.op == ProgramOp.FOR and n.attrs.get("vector_mapped") for n in walk_program(main_proc(program))) == (stages == 16)

  rng = np.random.default_rng(71)
  batch, single = (rng.integers(-8, 9, size=shape).astype(float) for shape in ((stages, 8, 16), (8, 16)))
  mapped, direct = both((batch, single))
  np.testing.assert_array_equal(mapped, batch @ batch.swapaxes(-1, -2))
  np.testing.assert_array_equal(direct, single @ single.T)


@pytest.mark.parametrize("batched", [False, True], ids=["left", "right"])
def test_matmul_defers_a_transpose_when_copying_preserves_the_schedule(monkeypatch, isolated_cache, batched):
  from scaly.codegen import jit

  monkeypatch.setattr(jit, "native_recipe", lambda _: BuildRecipe(cpu="native", vector_width=4))
  if batched:
    shapes = ((3, 4, 7), (7, 3, 8))
    fn = _function(shapes, lambda a, b: a @ b.transpose((1, 0, 2)))
  else:
    shapes = ((16, 8),)
    fn = _function(shapes, lambda j: j.T @ j)

  seen = {}
  program = aot.lower_function(fn, vector_width=4, observe=seen.__setitem__)
  assert _scratch_shapes(main_proc(seen["lowered"])) == []
  assert any(_accumulator_count(loop) == 8 for loop in _reductions(main_proc(program)))
  rng = np.random.default_rng(71)
  values = tuple(rng.integers(-8, 9, size=shape).astype(float) for shape in shapes)
  a = values[0]
  expected = a @ values[1].transpose(1, 0, 2) if batched else a.T @ a
  np.testing.assert_array_equal(fn(values), expected)


def test_grouped_products_read_both_transposed_operands_in_place(isolated_cache):
  fn = _function(((16, 6), (9, 16)), lambda a, b: a.T @ b.T)
  proc = _lowered(fn)
  assert _scratch_shapes(proc) == []
  assert _scratch_shapes(_lowered(fn, vector_width=4)) == []
  reductions = list(_reductions(proc))
  assert sorted(_accumulator_count(loop) for loop in reductions) == [1, 8]
  assert all(n.op == ProgramOp.ASSIGN for loop in reductions for n in loop.args[1:])

  rng = np.random.default_rng(71)
  a, b = rng.normal(size=(16, 6)), rng.normal(size=(9, 16))
  np.testing.assert_allclose(np.asarray(fn((a, b))), a.T @ b.T, rtol=1e-14, atol=1e-14)


def test_grouped_products_keep_strided_operands_in_place(isolated_cache):
  k = 64
  product = _function(((4, k), (k, 2 * k)), lambda x, w: x @ w)
  proc = _lowered(product)
  assert _scratch_shapes(proc) == []
  reads = {n.args[0].attrs["buffer"] for loop in _reductions(proc) for n in walk_program(loop) if n.op == ProgramOp.LOAD}
  assert reads == {"x0", "x1"}
  rng = np.random.default_rng(644)
  x, w = rng.normal(size=(4, k)), rng.normal(size=(k, 2 * k))
  np.testing.assert_allclose(np.asarray(product((x, w))), x @ w, rtol=1e-14, atol=1e-14)


def test_matmul_defers_a_left_transpose_that_keeps_unit_reduction_stride() -> None:
  shapes = ((2, 3, 5, 7), (6, 7))
  fn = _named_function("permuted_batch_product", shapes, lambda a, b: a.transpose((1, 0, 2, 3)) @ b.T)
  assert not _privates(_lowered(fn))
  _check(fn, shapes, lambda a, b: a.transpose(1, 0, 2, 3) @ b.T)


def test_demanded_slice_emits_affine_boxes():
  from tests.passes.range.test_nest import _divides, _nests

  picks = np.r_[3:22, 5]
  shape = (5, 18)
  fn = _named_function("demanded_slice", (shape,), lambda x: sc.gather(x[:, 6:12], picks))
  _check(fn, (shape,), lambda x: x[:, 6:12].reshape(-1)[picks])
  proc = _lowered(fn)
  indices = []

  def value(node, env):
    if node.op == ProgramOp.CONST_INT:
      return node.attrs["value"]
    if node.op == ProgramOp.VAR:
      return env[node.attrs["name"]]
    a, b = (value(arg, env) for arg in node.args)
    return {ProgramOp.ADD: lambda: a + b, ProgramOp.MUL: lambda: a * b}[node.op]()

  def reads(node, env):
    if node.op == ProgramOp.FOR:
      rng = node.args[0]
      for k in range(*(value(arg, env) for arg in rng.args)):
        inner = {**env, rng.attrs["name"]: k}
        for stmt in node.args[1:]:
          reads(stmt, inner)
    elif node.op == ProgramOp.LOAD and node.args[0].attrs["buffer"] == "x0":
      at = value(node.args[0].args[0], env)
      indices.append(at // 18 * 6 + at % 18 - 6)
    elif node.op == ProgramOp.ASSIGN:
      env[node.attrs["target"]] = value(node.args[0], env)
    else:
      for arg in node.args:
        reads(arg, env)

  reads(proc, {})
  np.testing.assert_array_equal(np.unique(indices), np.arange(3, 22))
  nests = _nests(proc)
  assert len(nests) == 4
  assert not any(_divides(nest) for nest in nests)


def test_loaded_bound_carried_loop_does_not_split():
  lengths = np.array([2, 1, 4, 1, 2, 2, 3, 3, 1])
  rows = np.repeat(np.arange(9), lengths)
  cols = np.concatenate([np.arange(n) for n in lengths])
  pattern = CanonicalPattern((9, 19), tuple(rows.tolist()), tuple(cols.tolist()))

  # Halving the carry each step keeps the scan a carried loop: it is not a sum Range IR promotes to a reduction.
  @sc.function
  def step(c: sc.AnyTensor, x: sc.Expr[np.ndarray]) -> Annotated[sc.AnyTensor, "cn"]:
    return 0.5 * c + x

  @sc.function
  def row(x: Annotated[sc.VectorXd, 19], trip: Annotated[sc.DenseTensor, TensorType((), dtypes.int64)]):
    return sc.scan(step, sc.const(0.0), (x,), length=19, trip=trip)[0]

  @sc.function
  def loaded_contract(
    x: Annotated[sc.AnyTensor, TensorType(pattern.shape, pattern=pattern), sc.CSR],
  ) -> Annotated[sc.VectorXd, 9, "out"]:
    return sc.vmap(row, 9)(sc.to_dense(x), sc.const(lengths))

  program = aot.lower_function(loaded_contract, vector_width=4)
  x = sparse.csr_array((np.arange(19, dtype=float), (rows, cols)), shape=pattern.shape)
  dense = x.toarray()
  expected = np.zeros(9)
  for k in range(19):
    expected = np.where(k < lengths, 0.5 * expected + dense[:, k], expected)
  np.testing.assert_array_equal(loaded_contract(x), expected)
  loops = [n for n in walk_program(main_proc(program)) if n.op == ProgramOp.FOR and n.args[0].attrs.get("carried")]
  assert loops and all(loop.args[0].args[2] == p.const_int(1) for loop in loops)
  assert not any(n.op == ProgramOp.RANGE and n.attrs["kind"] == RangeKind.VECTOR for loop in loops for n in walk_program(loop))


@pytest.mark.parametrize("lanes", [1, 4])
def test_trisolve_backward_dot_splits_into_lanes(lanes, isolated_cache, monkeypatch):
  from scaly import linalg

  monkeypatch.setattr(jit, "native_recipe", lambda _: BuildRecipe(cpu="native", vector_width=lanes))
  # A hub-first arrow fills its factor in completely, so each backward dot reads a long column of L,
  # and the factor is too large to unroll.
  n = 40
  a = np.eye(n) * n
  a[0, :] = a[:, 0] = 1.0
  a[0, 0] = n
  pattern = sc.SparsityPattern.from_mask(a != 0).canonicalize()[0]

  @sc.function
  def solve(K: Annotated[sc.AnyTensor, sc.TensorType(a.shape, pattern=pattern)], b: Annotated[sc.VectorXd, n]) -> Annotated[sc.VectorXd, n, "x"]:
    return linalg.solve(K, b, assume="pos", ordering="natural")[0]

  b = np.random.default_rng(71).normal(size=n)
  np.testing.assert_allclose(solve(sparse.csc_array(a), b), np.linalg.solve(a, b), rtol=1e-12, atol=1e-12)
  split = [
    n
    for n in _reductions(aot.lower_function(solve, vector_width=lanes))
    if n.args[0].args[0].op == ProgramOp.LOAD and n.args[0].args[2].attrs["value"] > 1
  ]
  assert bool(split) == (lanes > 1)


@pytest.mark.parametrize("columns", [5, 32])
def test_mapped_contraction_stages_input_with_enough_reuse(tmp_path, columns):
  from tests.codegen.test_float32 import _run_raw

  @sc.function
  def piece(a: Annotated[sc.MatrixXd, (3, 9)], b: Annotated[sc.MatrixXd, (columns, 9)]) -> Annotated[sc.MatrixXd, (3, columns), "y"]:
    return (a @ b.T).block()

  @sc.function
  def mapped(
    a: Annotated[sc.DenseTensor, sc.TensorType((16, 3, 9))], b: Annotated[sc.MatrixXd, (columns, 9)]
  ) -> Annotated[sc.DenseTensor, sc.TensorType((16, 3, columns)), "y"]:
    return sc.vmap(piece, 16)(a, sc.broadcast(b))

  module = render_c_module(mapped, vector_width=4)
  views = [n.args[0] for loop in _reductions(main_proc(module.program)) for n in walk_program(loop) if n.op == ProgramOp.LOAD]
  reads = [view for view in views if view.attrs["buffer"] != "b"]
  assert reads and all((view.attrs["buffer"] == "a") == (columns == 5) for view in reads)
  assert all(view.attrs.get("lane_stride") == (27 if columns == 5 else 1) for view in reads)
  shared = [view for view in views if view.attrs["buffer"] == "b"]
  assert shared and all(view.attrs.get("lane_stride") == 0 for view in shared)
  rng = np.random.default_rng(560)
  a, b = [rng.integers(-8, 9, size=shape).astype(float) for shape in ((16, 3, 9), (columns, 9))]
  actual = np.empty((16, 3, columns))
  _run_raw(module.program, tmp_path, [a, b], [actual])
  np.testing.assert_array_equal(actual, a @ b.T)


@pytest.mark.parametrize("guard", [False, True], ids=["plain", "guarded"])
def test_stage_hessian_has_affine_vector_chunks(guard, monkeypatch):
  from scaly.function.model import as_concrete
  from scaly.passes.range import lower_function
  from tests.passes.range.test_inline_stores import _hessian

  fn = _hessian(guard)
  rng = np.random.default_rng(452)
  inputs = [rng.normal(size=x.type.shape) * 0.1 + 0.3 for x in as_concrete(fn).inputs]
  monkeypatch.setattr(jit, "_index_key", lambda fun, compiler: None)
  monkeypatch.setattr(jit, "native_recipe", lambda _: BuildRecipe(cpu="native", vector_width="auto"))
  with monkeypatch.context() as default:
    default.setattr(aot, "lower_function", lower_function)
    expected = _hessian.__wrapped__(guard)(*inputs)
  actual = _hessian.__wrapped__(guard)(*inputs)
  for a, e in zip(actual, expected, strict=True):
    np.testing.assert_allclose(a, e, rtol=1e-13, atol=1e-13)
  program = aot.lower_function(fn, vector_width="auto")
  chunks = [n for n in walk_program(program) if n.op == ProgramOp.FOR and "vector_helper" in n.attrs]
  assert chunks
  assert not any(n.dtype.is_integer and n.op in (ProgramOp.DIV, ProgramOp.MOD) for loop in chunks for n in walk_program(loop))


@pytest.mark.parametrize("activation", [False, True], ids=["dot", "activation"])
def test_mapped_runtime_weights_group_their_output_rows(isolated_cache, activation):
  @sc.function
  def layer(x: Annotated[sc.VectorXd, 512], w: Annotated[sc.MatrixXd, (12, 512)]) -> Annotated[sc.VectorXd, 12, "y"]:
    dot = w @ x
    return (dot.tanh() if activation else dot).block()

  @sc.function
  def mapped(X: Annotated[sc.MatrixXd, (64, 512)], w: Annotated[sc.MatrixXd, (12, 512)]) -> Annotated[sc.MatrixXd, (64, 12), "Y"]:
    return sc.vmap(layer, 64)(X, sc.broadcast(w))

  assert [_accumulator_count(loop) for loop in _reductions(render_c_module(mapped, vector_width=4).program.args[-1])] == [4, 8]
  rng = np.random.default_rng(5)
  X, w = rng.normal(size=(64, 512)), rng.normal(size=(12, 512))
  expected = X @ w.T
  np.testing.assert_allclose(mapped(X, w), np.tanh(expected) if activation else expected, rtol=1e-12, atol=1e-12)


def test_a_mapped_transposed_matvec_walks_contiguous_weight_rows(isolated_cache):
  @sc.function
  def layer(w: Annotated[sc.MatrixXd, (24, 16)], x: Annotated[sc.VectorXd, 24]) -> Annotated[sc.VectorXd, 16, "y"]:
    return (0.5 * (w.T @ x)).block()

  @sc.function
  def mapped(w: Annotated[sc.MatrixXd, (24, 16)], X: Annotated[sc.MatrixXd, (8, 24)]) -> Annotated[sc.MatrixXd, (8, 16), "Y"]:
    return sc.vmap(layer, 8)(sc.broadcast(w), X)

  proc = main_proc(render_c_module(mapped, vector_width=4).program)
  (chunk,) = [n for n in walk_program(proc) if n.op == ProgramOp.FOR and n.attrs.get("vector_mapped")]
  (reduction,) = _reductions(chunk)
  assert reduction.args[0].args == (p.const_int(0), p.const_int(24), p.const_int(1))
  assert _accumulator_count(reduction) == 8
  rng = np.random.default_rng(13)
  w, X = rng.normal(size=(24, 16)), rng.normal(size=(8, 24))
  np.testing.assert_allclose(mapped(w, X), 0.5 * (X @ w), rtol=1e-13, atol=1e-13)


def test_mapped_compressed_store_range_stays_scalar():
  from scaly.ir import range as r
  from scaly.passes.range.schedule import ScheduleTarget, schedule

  x = r.param("x", 2, sc.dtypes.float64, "input")
  group = r.param("group", 1, sc.dtypes.int64, "input")
  y = r.param("y", 4, sc.dtypes.float64, "output")
  i = r.range_(1, r.Compressed((0, 2, 4)), r.index(group, 0))
  elem = r.index(x, r.alu(ProgramOp.MOD, i, r.const(2)))
  val = r.alu(ProgramOp.SELECT, i < 2, elem, r.alu(ProgramOp.NEG, elem))
  body = r.RangeGraph((x, group), (y,), (r.store(y, i, val, (i,)),))

  xs = r.param("xs", 8, sc.dtypes.float64, "input")
  groups = r.param("groups", 4, sc.dtypes.int64, "input")
  out = r.param("out", 16, sc.dtypes.float64, "output")
  call = r.RangeNode(
    r.RangeOp.CALL,
    (xs, groups),
    {
      "invocation": "invoke_compressed",
      "kind": "loop",
      "body": body,
      "cond": None,
      "range": r.range_(0, r.Mapped(4)),
      "length": 4,
      "n_carry": 0,
      "carry_sizes": (),
      "sizes": (2, 1),
      "strides": (2, 1),
      "starts": (0, 0),
      "reverse": False,
      "index": False,
      "trajectories": (),
      "count_output": 1,
      "outputs": ((0, out),),
      "output": 0,
      "size": 16,
    },
    dtype=sc.dtypes.float64,
  )
  scheduled = schedule(r.RangeGraph((xs, groups), (out,), (call,)), ScheduleTarget(vector_width=4), names=NameScope())
  (scheduled_call,) = [n for n in r.toposort(scheduled.roots) if n.op == r.RangeOp.CALL]
  assert scheduled_call.attrs["range"].attrs["axis_type"] == r.AxisType.LOOP


def _strided_sums(proc) -> list:
  """Loads in an innermost loop of a sum that steps them more than one element per trip."""
  found = []

  def visit(stmt, loop) -> None:
    if stmt.op == ProgramOp.FOR:
      innermost = not any(n.op == ProgramOp.FOR for body in stmt.args[1:] for n in walk_program(body))
      sums = any(n.attrs.get("ordered_reduction") for n in stmt.args[1:])
      loop = stmt.args[0] if innermost and sums else None
    elif stmt.op == ProgramOp.LOAD and loop is not None:
      for m in walk_program(stmt):
        if m.op == ProgramOp.MUL and any(a.op == ProgramOp.VAR and a.attrs["name"] == loop.attrs["name"] for a in m.args):
          if any(a.op == ProgramOp.CONST_INT and abs(a.attrs["value"]) > 1 for a in m.args):
            found.append(stmt)
      return
    for child in stmt.args:
      visit(child, loop)

  for stmt in proc.args:
    visit(stmt, None)
  return found


@pytest.mark.parametrize("form", ["strict", "upper", "norm"])
def test_both_products_of_a_symmetric_product_from_its_triangle_are_scheduled(form, isolated_cache):
  from tests.passes.range.test_rangeify import triangle

  n = 40

  @sc.function(f"{form}_product")
  def product(P: Annotated[sc.MatrixXd, (n, n)], x: Annotated[sc.Expr[np.ndarray], n]):
    if form == "strict":
      return P @ x + triangle(P, strict=True).T @ x
    y = P @ x + (P.T @ x - sc.diag(P) * x)
    # The solver's dual residual takes the norm of this product inside one reduction.
    return y.abs().max() if form == "norm" else y

  # a strided product reduces outside contiguous output lanes, never as a strided sum per output
  assert not _strided_sums(_lowered(product, vector_width=4))
  P, x = np.random.default_rng(599).normal(size=(2, n, n))[0], np.random.default_rng(600).normal(size=n)
  upper = P if form == "strict" else np.triu(P)
  expected = P @ x + np.triu(P, 1).T @ x if form == "strict" else upper @ x + upper.T @ x - np.diag(upper) * x
  expected = np.abs(expected).max() if form == "norm" else expected
  np.testing.assert_allclose(product(upper, x), expected, rtol=1e-13, atol=1e-13)


def test_stores_over_different_runtime_trip_counts_stay_apart(tmp_path) -> None:
  from scaly.ir import range as r
  from scaly.passes.range.bufferize import bufferize
  from scaly.passes.range.schedule import ScheduleTarget, schedule
  from tests.codegen.test_float32 import _run_raw

  trip, out = r.param("trip", 2, dtypes.int64, "input"), r.param("out", 8, dtypes.float64, "output")
  a, b = (r.range_(k + 1, r.Carried(4, trip=True), r.index(trip, k)) for k in range(2))
  nine = r.const(9.0, dtypes.float64)
  stores = r.store(r.store(out, a, nine, (a,)), 4 + b, nine, (b,))
  names = NameScope(("trip", "out"))
  graph = schedule(r.RangeGraph((trip,), (out,), (stores,)), ScheduleTarget(), names=names)
  params = (p.buffer("trip", dtypes.int64, (2,)), p.buffer("out", dtypes.float64, (8,)))
  body = bufferize(graph.stores, names, {n.attrs["name"]: n for n in params})
  actual = np.full(8, -1.0)
  _run_raw(p.program((p.proc("kernel", params, body),)), tmp_path, (np.array([2, 1], dtype=np.int64),), (actual,))
  np.testing.assert_array_equal(actual, [9.0, 9.0, -1.0, -1.0, 9.0, -1.0, -1.0, -1.0])
