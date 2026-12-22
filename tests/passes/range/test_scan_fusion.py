"""A pointwise consumer uses the scan's emitted row at its logical index."""

import numpy as np
import pytest

import scaly as sc
from scaly.ir import program as p
from scaly.ir import range as r
from scaly.ir.program import ProgramOp, walk_program
from scaly.passes.program.vector import LaneBuilder
from scaly.passes.range.bufferize import _Fusion, bufferize
from scaly.utils.names import NameScope
from tests.codegen.test_float32 import _run_raw
from tests.passes.range.test_local_carries import _locals
from tests.passes.range.test_rangeify import needs_cc

_SWITCH = "SCALY_EXP_FUSE_INTO_SCANS"
_F64 = sc.dtypes.float64
_I64 = sc.dtypes.int64


def _program(case, length, reverse, *, assume_disjoint=True, runtime_bounds=False):
  shifted = case.startswith("shift")
  rows = length + 1 if shifted else length - 1 if case == "future" else length
  prepared = case in ("reverse_producer", "shared_producer", "overwritten_input")
  initial = r.param("initial", 2, _F64, "input")
  stages = r.param("stages", 2 * (length + prepared), _F64, "input")
  old_dual = r.param("old_dual", 2 * rows, _F64, "input")
  lower = r.param("lower", 2 * rows, _F64, "input")
  upper = r.param("upper", 2 * rows, _F64, "input")
  trip = r.param("trip", 1, _I64, "input")
  trajectory = r.param("trajectory", 2 * length, _F64, "output")
  clipped = r.param("clipped", 2 * rows, _F64, "output")
  dual = r.param("dual", 2 * rows, _F64, "output")
  extra = r.param("extra", 2 * length, _F64, "output")
  prior = r.param("prior", 2, _F64, "input")
  stage = r.param("stage", 2, _F64, "input")
  after = r.param("after", 2, _F64, "output")
  emit = r.param("emit", 2, _F64, "output")
  a = r.index(prior, 1) + r.index(stage, 0)
  b = r.index(prior, 0) - r.index(stage, 1)
  carry = r.store(r.store(after, r.const(0), a, ()), r.const(1), b, ())
  emitted = r.store(r.store(emit, r.const(0), a + r.const(1, _F64) if case == "shift_different_successor" else a, ()), r.const(1), b, ())
  body = r.RangeGraph((prior, stage), (after, emit), (carry, emitted))

  seed, stage_data = initial, stages
  if prepared:
    terminal = r.param("terminal", 2, _F64, "private")
    weights = r.table(np.array([1.5, 0.25]))
    lane = r.range_(10, r.Dense(2))
    seed = r.store(terminal, lane, r.index(weights, lane) * r.index(stages, 2 * length + lane), (lane,))
    data = r.param("aliased", 2 * (length + 1), _F64, "input") if case == "overwritten_input" else stages
    stage_axis = r.range_(11, r.Dense(2 * (length + 1)))
    private = r.param("prepared", 2 * (length + 1), _F64, "private")
    stage_data = r.store(private, stage_axis, r.index(data, stage_axis) * r.const(0.5, _F64), (stage_axis,))

  def scan(source, target, uid, name, *, runtime=False):
    axis = r.range_(uid, r.Carried(length, trip=runtime), axis_type=r.AxisType.CARRIED)
    args = (seed, source, trip) if runtime else (seed, source)
    return r.RangeNode(
      r.RangeOp.CARRIED_LOOP,
      args,
      dict(
        body=body,
        cond=None,
        n_carry=1,
        length=length,
        index=False,
        starts=(0,),
        strides=(0 if case == "reads_dual" else 2,),
        range=axis,
        reverse=reverse,
        outputs=((1, target),),
        output=1,
        size=2 * length,
        count_output=2,
        trajectories=(),
        sizes=(2, 2),
        carry_sizes=(2,),
        invocation=name,
        kind="loop",
      ),
      dtype=_F64,
    )

  source = scan(old_dual if case == "reads_dual" else stage_data, trajectory, 0, "emit_rows", runtime=case == "runtime")
  order = [source]
  if case == "cross_scan":
    order.append(scan(source, extra, 1, "read_rows"))
  if case == "shared_producer":
    order.append(scan(stage_data, extra, 1, "read_producer"))

  def axes(uid):
    row = r.range_(uid, r.Dense(rows))
    lane = r.range_(uid + 1, r.Dense(2), axis_type=r.AxisType.VECTOR)
    lane = r.RangeNode(lane.op, lane.args, {**lane.attrs, "vector_width": 2}, dtype=lane.dtype)
    return row, lane

  def total(row, lane, at):
    value = r.index(source, at + 2 if case == "future" else at)
    if shifted:
      successor = r.index(source, r.alu(ProgramOp.MAXIMUM, row - 1, r.const(0)) * 2 + lane)
      seed = r.index(source if case == "shift_reads_successor" else initial, lane)
      value = r.alu(ProgramOp.SELECT, row < r.const(1), seed, successor)
    return value + r.index(old_dual, at)

  cr, cc = axes(2)
  ur, uc = axes(4)
  ca, ua = 2 * cr + cc, 2 * ur + uc
  low_bound = r.index(lower, ca) if runtime_bounds else r.const(-0.0, _F64)
  high_bound = r.index(upper, ca) if runtime_bounds else r.const(1.0, _F64)
  clip = r.alu(ProgramOp.MINIMUM, high_bound, r.alu(ProgramOp.MAXIMUM, low_bound, total(cr, cc, ca)))
  c = r.store(clipped, ca, clip, (cr, cc))
  u = r.store(dual, ua, total(ur, uc, ua) - r.index(c, ua), (ur, uc))
  params = [
    p.buffer(n.attrs["name"], n.dtype, (n.attrs["size"] + extra_cells,))
    for n, extra_cells in (
      (initial, 0),
      (stages, 0),
      (trip, 0),
      *(((lower, 0), (upper, 0)) if runtime_bounds else ()),
      (trajectory, 4 if case == "overwritten_input" else 0),
      (clipped, 2 if case == "future" else 0),
      (dual, 2 if case == "future" else 0),
      (extra, 0),
    )
  ]
  buffers = {n.attrs["name"]: n for n in params}
  buffers["old_dual"] = buffers["dual"]
  if case == "overwritten_input":
    buffers["aliased"] = p.view(buffers["trajectory"], [p.const_int(2)])
  names = NameScope(buffers)
  statements = bufferize((*order, c, u), names, buffers, lanes=LaneBuilder(names), fusion=_Fusion(assume_disjoint))
  return p.program([p.proc("scan_consumer", params, statements)]), rows


def _fused(program):
  return [
    loop
    for loop in walk_program(program)
    if loop.op == ProgramOp.FOR
    and loop.args[0].attrs.get("carried")
    and {"clipped", "dual"}.issubset({stmt.args[0].attrs["buffer"] for stmt in loop.args[1:] if stmt.op == ProgramOp.STORE})
  ]


@needs_cc
@pytest.mark.parametrize(
  "case,length,reverse",
  [("match", 3, True), ("match", 1, True), ("future", 4, False), ("reads_dual", 3, False), ("runtime", 3, False), ("cross_scan", 3, False)],
)
def test_scan_consumer(monkeypatch, tmp_path, case, length, reverse):
  monkeypatch.setenv("SCALY_EXP_FUSE_CLIP_DUAL", "1")
  monkeypatch.setenv("SCALY_EXP_LOCAL_CARRIES", "1")
  initial = np.array([3.0, -0.0])
  staged = np.array([-0.0, 0.0, 0.25, 2.0, 4.0, 0.0, -1.0, 1.0])[: 2 * length]
  staged.view(np.uint64)[-1] = 0x7FF8000000000032
  result = []
  for enabled in (False, True):
    monkeypatch.setenv(_SWITCH, str(int(enabled)))
    program, rows = _program(case, length, reverse)
    trajectory = np.full(2 * length, -0.0)
    clipped, extra = np.zeros(2 * length), np.zeros(2 * length)
    dual = np.resize(np.array([-0.0, 0.0, -0.5, 0.25, 1.0, -1.0]), 2 * length)
    directory = tmp_path / str(enabled)
    directory.mkdir()
    _run_raw(program, directory, (initial, staged, np.array([length - 1], dtype=np.int64)), (trajectory, clipped, dual, extra))
    result.append(tuple(array.tobytes() for array in (trajectory, clipped, dual, extra)))
    assert bool(_fused(program)) == (enabled and case == "match")
    if case == "match":
      assert len(_locals(program)) == 2
  assert result[0] == result[1]


@needs_cc
@pytest.mark.parametrize("case,length", [("reverse_producer", 3), ("reverse_producer", 1), ("shared_producer", 3), ("overwritten_input", 3)])
def test_reverse_scan_producer(monkeypatch, tmp_path, case, length):
  monkeypatch.setenv("SCALY_EXP_FUSE_CLIP_DUAL", "1")
  monkeypatch.setenv("SCALY_EXP_LOCAL_CARRIES", "1")
  stages = np.array([-0.0, 0.0, -3.0, 2.0, 4.0, -2.0, 12.0, -32.0])[: 2 * (length + 1)]
  initial = np.zeros(2)
  outputs = []
  for enabled in (False, True):
    monkeypatch.setenv(_SWITCH, str(int(enabled)))
    program, rows = _program(case, length, True)
    expect_fused = enabled and case == "reverse_producer"
    assert any(n.op == ProgramOp.ASSIGN and n.attrs["target"].startswith("stage") for n in walk_program(program)) == expect_fused
    assert any(n.op == ProgramOp.BUFFER and n.attrs["name"] == "prepared" for n in walk_program(program)) != expect_fused
    if expect_fused:
      assert len(_locals(program)) == 2
    trajectory = np.arange(2 * length + (4 if case == "overwritten_input" else 0), dtype=np.float64)
    clipped, dual, extra = np.zeros(2 * rows), np.zeros(2 * rows), np.zeros(2 * length)
    directory = tmp_path / str(enabled)
    directory.mkdir()
    _run_raw(program, directory, (initial, stages, np.array([length], dtype=np.int64)), (trajectory, clipped, dual, extra))
    if case == "reverse_producer":
      carry = stages[-2:] * np.array([1.5, 0.25])
      expected = np.empty((length, 2))
      for k in reversed(range(length)):
        a, b = 0.5 * stages[2 * k : 2 * k + 2]
        carry = np.array([carry[1] + a, carry[0] - b])
        expected[k] = carry
      np.testing.assert_array_equal(trajectory.view(np.uint64), expected.ravel().view(np.uint64))
    outputs.append(tuple(x.tobytes() for x in (trajectory, clipped, dual, extra)))
  assert outputs[0] == outputs[1]


@needs_cc
@pytest.mark.parametrize("case,length", [("shift", 1), ("shift", 3), ("shift_different_successor", 3), ("shift_reads_successor", 3)])
def test_shift_scan_consumer(monkeypatch, tmp_path, case, length):
  for flag in (_SWITCH, "SCALY_EXP_FUSE_CLIP_DUAL", "SCALY_EXP_LOCAL_CARRIES"):
    monkeypatch.setenv(flag, "1")
  initial = np.array([3.0, -0.75])
  stages = np.array([0.25, 2.0, 4.0, -0.5, 0.125, 1.0])[: 2 * length]
  old_dual = np.arange(2 * (length + 1), dtype=np.float64) / 8 - 0.5
  carry = initial
  successors = []
  for a, b in stages.reshape(-1, 2):
    carry = np.array([carry[1] + a, carry[0] - b])
    successors.append(carry + [1, 0] if case == "shift_different_successor" else carry)
  expected = np.asarray(successors).ravel()
  first = expected[:2] if case == "shift_reads_successor" else initial
  summed = np.r_[first, expected] + old_dual
  clipped_expected = np.clip(summed, -0.0, 1.0)
  for enabled in (False, True):
    monkeypatch.setenv("SCALY_EXP_SHIFT_SCAN_CONSUMERS", str(int(enabled)))
    program, rows = _program(case, length, False)
    folder = tmp_path / str(enabled)
    folder.mkdir()
    trajectory, clipped, dual, extra = np.empty(2 * length), np.empty(2 * rows), old_dual.copy(), np.zeros(2 * length)
    _run_raw(program, folder, (initial, stages, np.array([length], dtype=np.int64)), (trajectory, clipped, dual, extra))
    assert trajectory.tobytes() == expected.tobytes()
    assert clipped.tobytes() == clipped_expected.tobytes()
    assert dual.tobytes() == (summed - clipped_expected).tobytes()
    assert any(n.attrs.get("shifted_consumer") for n in walk_program(program)) == (enabled and case == "shift")


@needs_cc
def test_shift_scan_consumer_reads_bounds_for_the_absolute_row(monkeypatch, tmp_path):
  length = 3
  monkeypatch.setenv("SCALY_EXP_LOCAL_CARRIES", "1")
  monkeypatch.setenv("SCALY_EXP_VECTOR_EXTREMA", "1")
  initial = np.array([-0.0, 0.0])
  stages = np.array([0.0, 0.0, 1.0, -2.0, 3.0, -4.0])
  lower = np.array([0.0, -0.0, -np.inf, np.inf, 3.0, -2.0, np.nan, -1.0])
  upper = np.array([-0.0, 0.0, np.inf, np.inf, -1.0, -np.inf, np.nan, 2.0])
  lower.view(np.uint64)[6] = 0x7FF8000000000032
  upper.view(np.uint64)[6] = 0x7FF8000000000054
  result = []
  for arm, fused, shifted in (("baseline", 0, 0), ("forward", 1, 0), ("shifted", 1, 1)):
    monkeypatch.setenv("SCALY_EXP_FUSE_CLIP_DUAL", str(fused))
    monkeypatch.setenv(_SWITCH, str(fused))
    monkeypatch.setenv("SCALY_EXP_SHIFT_SCAN_CONSUMERS", str(shifted))
    program, rows = _program("shift", length, False, runtime_bounds=True)
    assert bool(_fused(program)) == bool(fused)
    assert any(n.attrs.get("shifted_consumer") for n in walk_program(program)) == bool(shifted)
    path = tmp_path / arm
    path.mkdir()
    outputs = (np.empty(2 * length), np.empty(2 * rows), np.zeros(2 * rows), np.zeros(2 * length))
    _run_raw(program, path, (initial, stages, np.array([length], dtype=np.int64), lower, upper), outputs)
    result.append(tuple(array.tobytes() for array in outputs))
  assert len(set(result)) == 1


@needs_cc
def test_scan_pressure_and_unproven_aliases_keep_the_prepared_input(monkeypatch, tmp_path):
  monkeypatch.setenv(_SWITCH, "1")
  monkeypatch.setenv("SCALY_EXP_FUSE_CLIP_DUAL", "0")
  initial = np.array([3.0, -0.75])
  stages = np.array([0.25, 2.0, 4.0, -0.5, 0.125, 1.0, 2.0, -1.0])
  results = []
  for limit, assume, fused in ((4, True, False), (5, True, True), (5, False, False)):
    monkeypatch.setenv("SCALY_EXP_SCAN_FUSION_LIVE_VALUES", str(limit))
    program, rows = _program("reverse_producer", 3, True, assume_disjoint=assume)
    assert any(n.op == ProgramOp.BUFFER and n.attrs["name"] == "prepared" for n in walk_program(program)) != fused
    directory = tmp_path / f"{limit}-{assume}"
    directory.mkdir()
    trajectory = np.empty(6)
    _run_raw(program, directory, (initial, stages, np.zeros(1, dtype=np.int64)), (trajectory, np.empty(2 * rows), np.zeros(2 * rows), np.empty(6)))
    results.append(trajectory.tobytes())
  assert results[0] == results[1] == results[2]
