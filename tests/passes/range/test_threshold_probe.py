"""Threshold probing preserves scalar stopping tests and their consumers."""

from typing import Annotated

import numpy as np
import pytest

import scaly as sc
from scaly.ir import program as p
from scaly.ir import range as r
from scaly.ir.program import ProgramNode, ProgramOp, walk_program
from scaly.passes.program.vector import LaneBuilder
from scaly.passes.range import lower_function
from scaly.passes.range.bufferize import bufferize
from scaly.utils.names import NameScope
from tests.codegen.test_float32 import _run_raw
from tests.passes.range.test_rangeify import needs_cc

_SWITCH = "SCALY_EXP_PROBE_THRESHOLDS"
_FLAG = sc.TensorType((), sc.dtypes.bool_)


@sc.function
def thresholds(x: Annotated[sc.VectorXd, 17], y: Annotated[sc.VectorXd, 17]):
  done = (sc.norm_inf(x) < 1.0) & (100.0 * sc.norm_inf(y) < 0.3)
  return done, sc.where(done, 7.0, -3.0)


def _probes(program: ProgramNode) -> list[ProgramNode]:
  return [
    n for n in walk_program(program) if n.op == ProgramOp.IF and n.args[0].op == ProgramOp.AND and any(s.op == ProgramOp.FOR for s in n.args[1].args)
  ]


@needs_cc
@pytest.mark.parametrize(
  "position,value",
  [(0, 0.0), (0, 2.0), (1, -2.0), (2, 2.0), (16, 2.0), (1, 1.0), (0, np.nan), (16, np.nan), (1, np.inf)],
)
def test_threshold_probe_matches_full_scan(monkeypatch, position, value):
  monkeypatch.setenv(_SWITCH, "1")
  x, y = np.zeros(17), np.zeros(17)
  x[position] = value
  # 100 * y rounds to 0.3, even though y is strictly below 0.3 / 100.
  for entry in (0.0, 0.0029999999999999996):
    y[1] = entry
    expected = (np.max(np.abs(x)) < 1.0) & (100.0 * np.max(np.abs(y)) < 0.3)
    done, selected = thresholds(x, y)
    assert done == expected
    assert selected == np.where(expected, 7.0, -3.0)
  (probe,) = _probes(lower_function(thresholds, vector_width=1))
  checks = [n for n in walk_program(probe.args[0]) if n.op == ProgramOp.LT]
  assert len(checks) == 4
  assert sum(n.args[0].op == ProgramOp.MUL for n in checks) == 2


@needs_cc
def test_threshold_probe_starts_with_selected_first_row(monkeypatch):
  monkeypatch.setenv(_SWITCH, "1")

  @sc.function
  def thresholds_2d(x0: sc.Vector4d, x: Annotated[sc.MatrixXd, (4, 4)], y: Annotated[sc.MatrixXd, (5, 4)]):
    rows = sc.concat([x0[None, :], x], axis=0)
    return (sc.norm_inf(rows - y) < 1.0) & (sc.norm_inf(y) * 2.0 < 1.0)

  stages: dict[str, ProgramNode] = {}
  lower_function(thresholds_2d, vector_width=4, observe=stages.__setitem__)
  (probe,) = _probes(stages["lowered"])
  inputs = {n.args[0].attrs["buffer"] for n in walk_program(probe.args[0]) if n.op == ProgramOp.LOAD}
  assert inputs == {"x0", "y"}
  for row, col in [(0, 0), (0, 1), (0, 2), (1, 0), (4, 3)]:
    rows = np.zeros((5, 4))
    for value in (0.0, 1.0, np.nan):
      rows[row, col] = value
      y = np.full((5, 4), -0.25)
      assert thresholds_2d(rows[0], rows[1:], y) == ((np.abs(rows - y).max() < 1.0) & (np.abs(y).max() * 2 < 1.0))


@needs_cc
def test_threshold_probe_in_loop_keeps_previous_state_when_done(monkeypatch):
  monkeypatch.setenv(_SWITCH, "1")

  @sc.function
  def go(z: Annotated[sc.VectorXd, 65], done: Annotated[sc.Expr[np.ndarray], _FLAG], target: Annotated[sc.VectorXd, 65]):
    return ~done

  @sc.function
  def step(z: Annotated[sc.VectorXd, 65], done: Annotated[sc.Expr[np.ndarray], _FLAG], target: Annotated[sc.VectorXd, 65]):
    done = (sc.norm_inf(z) < 2.0) & (2.0 * sc.norm_inf(z - target) < 3.0)
    return sc.where(done, z, z * 0.5), done

  @sc.function
  def solve(z: Annotated[sc.VectorXd, 65], target: Annotated[sc.VectorXd, 65]):
    return sc.while_loop(go, step, (z, sc.const(False)), max_iter=5, params=(target,))

  program = lower_function(solve, vector_width=4)
  (probe,) = _probes(program)
  assert any(n.op == ProgramOp.FOR and probe in list(walk_program(n)) for n in walk_program(program))
  for size in (1.0, 6.0, 12.0, 256.0):
    initial = np.linspace(0, size, 65)
    expected = initial.copy()
    for iteration in range(1, 6):
      done = (np.abs(expected).max() < 2) & (2 * np.abs(expected - 0.5).max() < 3)
      if done:
        break
      expected *= 0.5
    (z, flag), steps = solve(initial, np.full(65, 0.5))
    np.testing.assert_array_equal(z, expected)
    assert flag == done
    assert steps == iteration


@needs_cc
@pytest.mark.parametrize("case", ["or", "shared", "dynamic", "negative", "variable", "single", "min", "non_abs"])
def test_threshold_probe_rejects_ineligible_reductions(monkeypatch, tmp_path, case):
  monkeypatch.setenv(_SWITCH, "1")
  dtype = sc.dtypes.float64
  x, y, scale = (r.param(name, size, dtype, "input") for name, size in (("x", 17), ("y", 17), ("scale", 1)))
  stop = r.param("stop", 1, sc.dtypes.int64, "input")
  flag, norm = r.param("flag", 1, sc.dtypes.bool_, "output"), r.param("norm", 1, dtype, "output")
  k = r.range_(0, r.Dense(17), axis_type=r.AxisType.REDUCE)
  j = r.range_(1, r.Carried(17, trip=True), r.index(stop, 0), axis_type=r.AxisType.REDUCE) if case == "dynamic" else k
  a = r.reduce("max", r.alu(ProgramOp.ABS, r.index(x, k)), (k,))
  body = r.index(y, j)
  if case != "non_abs":
    body = r.alu(ProgramOp.ABS, body)
  b = r.reduce("min" if case == "min" else "max", body, (j,))
  if case in {"negative", "variable"}:
    b = r.alu(ProgramOp.MUL, b, r.const(-1.0, dtype) if case == "negative" else r.index(scale, 0))
  # With c = -1, t = -1 and [0, 0, 2, ...], the prefix fails and the full test passes.
  first = r.alu(ProgramOp.LT, a, r.const(1.0, dtype))
  second = r.alu(ProgramOp.LT, b, r.const(-1.0 if case in {"negative", "non_abs"} else 1.0, dtype))
  value = first if case == "single" else r.alu(ProgramOp.OR if case == "or" else ProgramOp.AND, first, second)
  stores = [r.store(flag, r.const(0), value, ())]
  if case == "shared":
    stores.append(r.store(norm, r.const(0), a, ()))
  params = (x, y, scale, stop, flag, norm) if case == "shared" else (x, y, scale, stop, flag)
  names = NameScope(n.attrs["name"] for n in params)
  buffers = {n.attrs["name"]: p.buffer(n.attrs["name"], n.dtype, (n.attrs["size"],)) for n in params}
  program = p.program([p.proc("thresholds_raw", list(buffers.values()), bufferize(stores, names, buffers, lanes=LaneBuilder(names)))])
  x_data, y_data = np.zeros(17), np.full(17, -2.0 if case == "non_abs" else 0.0)
  y_data[1:3] = [-3.0, 2.0 if case != "non_abs" else -3.0]
  if case == "negative":
    y_data[1] = 0.0
  factor, trip = -0.25, 1
  a_ref = np.abs(x_data).max()
  b_ref = np.abs(y_data[:trip] if case == "dynamic" else y_data).max()
  if case == "negative":
    b_ref *= -1.0
  if case == "variable":
    b_ref *= factor
  if case == "min":
    b_ref = np.abs(y_data).min()
  if case == "non_abs":
    b_ref = y_data.max()
  a_pass = a_ref < 1.0
  b_pass = b_ref < (-1.0 if case in {"negative", "non_abs"} else 1.0)
  expect = a_pass if case == "single" else (a_pass | b_pass) if case == "or" else (a_pass & b_pass)
  result = np.empty(1, dtype=bool)
  norm_result = np.empty(1)
  _run_raw(
    program, tmp_path, [x_data, y_data, np.array([factor]), np.array([trip], dtype=np.int64)], [result, norm_result] if case == "shared" else [result]
  )
  assert result.item() == expect
  if case == "shared":
    assert norm_result.item() == a_ref
  assert not _probes(program)


@needs_cc
def test_threshold_probe_switch_partitions_jit_cache(monkeypatch, isolated_cache):
  @sc.function
  def increment(x: sc.Scalar64):
    return x + 1.0

  fun = thresholds.instantiate()
  simple = increment.instantiate()
  monkeypatch.delenv(_SWITCH, raising=False)
  assert not _probes(lower_function(fun, vector_width=1))
  off = fun._compile()
  simple_off = simple._compile()
  monkeypatch.setenv(_SWITCH, "1")
  on = fun._compile()
  simple_on = simple._compile()
  assert on.lib_path != off.lib_path
  assert "if (" in next(on.lib_path.parent.glob("*.c")).read_text()
  assert simple_on.lib_path != simple_off.lib_path
  assert next(simple_on.lib_path.parent.glob("*.c")).read_bytes() == next(simple_off.lib_path.parent.glob("*.c")).read_bytes()
  for count, min_length, checks in ((1, 16, 2), (0, 16, 0), (2, 18, 0)):
    monkeypatch.setenv("SCALY_EXP_PROBE_COUNT", str(count))
    monkeypatch.setenv("SCALY_EXP_PROBE_MIN_LENGTH", str(min_length))
    probes = _probes(lower_function(fun, vector_width=1))
    assert sum(n.op == ProgramOp.LT for probe in probes for n in walk_program(probe.args[0])) == checks
    handle = simple._compile()
    assert handle.lib_path != simple_on.lib_path
    assert next(handle.lib_path.parent.glob("*.c")).read_bytes() == next(simple_off.lib_path.parent.glob("*.c")).read_bytes()
    assert fun(np.zeros(17), np.zeros(17)) == (True, 7.0)
  monkeypatch.delenv(_SWITCH)
  assert fun._compile().lib_path == off.lib_path
