"""Scalar expansion preserves empty domains and resolves dependent compressed bounds."""

import numpy as np
import scaly as sc

from scaly.ir import range as r
from scaly.ir.program import ProgramOp
from scaly.ir.range_spec import spec_expanded, verify_range
from scaly.ir.types import dtypes
from scaly.passes.range.expand import expand_unroll
from scaly.passes.range.schedule import ScheduleTarget, schedule
from scaly.passes.range import symbolic
from scaly.passes.range import lower_function_range


def test_an_empty_unroll_stage_stays_an_empty_write() -> None:
  axis = r.range_(1, r.Dense(0), axis_type=r.AxisType.UNROLL)
  root = r.stage(r.param("y", 1, dtypes.float64, "output"), axis, r.const(2.0, dtypes.float64), (axis,))
  (expanded,) = expand_unroll((root,))
  verify_range((expanded,), spec_expanded)
  assert r.domain_of(expanded.args[3]) == r.Dense(0)


def test_an_unreachable_empty_table_read_is_not_evaluated() -> None:
  data = r.table(np.empty(0, dtype=np.float64))
  value = r.alu(ProgramOp.SELECT, r.const(False, dtypes.bool_), r.index(data, 0), r.const(3.0, dtypes.float64))
  root = r.stage(r.param("y", 1, dtypes.float64, "output"), r.const(0), value, ())
  (expanded,) = expand_unroll((root,))
  assert expanded.args[2] is r.const(3.0, dtypes.float64)


def test_a_compressed_unroll_waits_for_its_outer_point() -> None:
  outer = r.range_(1, r.Dense(3), axis_type=r.AxisType.UNROLL)
  inner = r.range_(2, r.Compressed((0, 2, 2, 3)), outer, axis_type=r.AxisType.UNROLL)
  value = r.reduce("add", r.index(r.table(np.array([1.0, 2.0, 4.0])), inner), (inner,))
  root = r.stage(r.param("y", 3, dtypes.float64, "output"), outer, value, (outer,))
  (expanded,) = expand_unroll((root,))
  verify_range((expanded,), spec_expanded)
  values = []
  while expanded.op == r.RangeOp.STAGE:
    values.append(expanded.args[2].attrs["value"])
    expanded = expanded.args[0]
  assert values[::-1] == [3.0, 0.0, 4.0]


def test_a_long_stage_chain_keeps_its_earlier_writes() -> None:
  x = r.param("x", 1, dtypes.float64, "input")
  source = r.stage(r.param("t", 1501, dtypes.float64, "private"), r.const(0), r.index(x, 0), ())
  for at in range(1, 1501):
    source = r.stage(source, r.const(at), r.const(float(at), dtypes.float64), ())
  root = r.stage(r.param("y", 1, dtypes.float64, "output"), r.const(0), r.index(source, 0), ())
  (expanded,) = expand_unroll((root,))
  assert expanded.args[2] is r.index(x, 0)


def test_a_constant_zero_mask_expands_even_when_the_axis_fits_vectors() -> None:
  axis = r.range_(1, r.Dense(8))
  x = r.param("x", 8, dtypes.float64, "input")
  value = r.alu(ProgramOp.SELECT, axis < 3, r.index(x, axis), r.const(0.0, dtypes.float64))
  root = r.stage(r.param("y", 8, dtypes.float64, "output"), axis, value, (axis,))
  (expanded,) = expand_unroll(schedule((root,), ScheduleTarget(vector_width=4)))
  verify_range((expanded,), spec_expanded)
  assert all(not n.args[3:] for n in r.toposort((expanded,)) if n.op == r.RangeOp.STAGE)


def test_casting_shared_float_values_keeps_integer_folding_linear(monkeypatch) -> None:
  axis = r.range_(1, r.Dense(3), axis_type=r.AxisType.UNROLL)
  value = r.index(r.param("x", 3, dtypes.float64, "input"), axis)
  for _ in range(12):
    value = r.alu(ProgramOp.MUL, value, value)
  value = r.alu(ProgramOp.ADD, r.alu(ProgramOp.CAST, value, dtype=dtypes.int64), r.const(1))
  root = r.stage(r.param("y", 3, dtypes.int64, "output"), axis, value, (axis,))
  key, visits = symbolic._key, 0

  def counted(node):
    nonlocal visits
    visits += 1
    return key(node)

  monkeypatch.setattr(symbolic, "_key", counted)
  expanded = expand_unroll((root,))
  verify_range(expanded, spec_expanded)
  assert visits <= 4 * len(r.toposort((root,)))


def test_a_fixed_dense_body_keeps_its_loop_above_the_budget() -> None:
  @sc.function(sc.arg("c", 64))
  def step(c):
    return c * 1.1

  @sc.function(sc.arg("x", 64))
  def scan(x):
    return sc.scan(step, x, length=3)[0]

  seen = {}
  lower_function_range(scan, vector_width=4, observe_range=seen.__setitem__)
  (loop,) = [n for n in r.toposort(seen["schedule"]) if n.op == r.RangeOp.CARRIED_LOOP]
  assert loop.attrs["range"].attrs["axis_type"] == r.AxisType.CARRIED


def test_the_budget_counts_reduction_work_at_every_output_point() -> None:
  outer = r.range_(1, r.Dense(3))
  inner = r.range_(2, r.Dense(16), axis_type=r.AxisType.REDUCE)
  value = r.index(r.param("x", 48, dtypes.float64, "input"), outer * 16 + inner)
  for _ in range(4):
    value = r.alu(ProgramOp.SIN, value)
  value = r.alu(ProgramOp.SELECT, inner < 15, value, r.const(0.0, dtypes.float64))
  root = r.stage(r.param("y", 3, dtypes.float64, "output"), outer, r.reduce("add", value, (inner,)), (outer,))
  (scheduled,) = schedule((root,), ScheduleTarget(vector_width=4, scalarize_budget=200))
  assert scheduled.args[3].attrs["axis_type"] == r.AxisType.LOOP
  assert scheduled.args[2].args[2].attrs["axis_type"] == r.AxisType.REDUCE


def test_index_folding_keeps_a_loaded_reduction_range_bound() -> None:
  outer = r.range_(1, r.Dense(2), axis_type=r.AxisType.UNROLL)
  trip = (r.index(r.param("n", 1, dtypes.int64, "input"), 0) + 1) - 1
  trip = r.alu(ProgramOp.MINIMUM, r.alu(ProgramOp.MAXIMUM, trip, r.const(0)), r.const(8))
  inner = r.range_(2, r.Carried(8, trip=True), trip, axis_type=r.AxisType.REDUCE)
  value = r.reduce("add", r.index(r.param("x", 9, dtypes.float64, "input"), inner + 1), (inner,))
  root = r.stage(r.param("y", 2, dtypes.float64, "output"), outer, value, (outer,))
  verify_range(expand_unroll((root,)), spec_expanded)


def test_a_compressed_unroll_keeps_a_runtime_call_as_a_read() -> None:
  x = r.param("x", 3, dtypes.float64, "input")
  call = r.RangeNode(
    r.RangeOp.CALL,
    (x,),
    {"invocation": "invoke", "kind": "call", "callee": "f", "outputs": ((0, r.param("t", 3, dtypes.float64, "private")),), "output": 0, "size": 3},
    dtype=dtypes.float64,
  )
  outer = r.range_(1, r.Dense(2), axis_type=r.AxisType.UNROLL)
  inner = r.range_(2, r.Compressed((0, 2, 3)), outer, axis_type=r.AxisType.UNROLL)
  value = r.reduce("add", r.index(call, inner), (inner,), start=r.index(call, 0))
  root = r.stage(r.param("y", 2, dtypes.float64, "output"), outer, value, (outer,))
  expanded = expand_unroll((root,))
  verify_range(expanded, spec_expanded)
  assert call in r.toposort(expanded)
