"""Clipping and its dual update can share one vector computation across a norm."""

from itertools import product

import numpy as np
import pytest

import scaly as sc
from scaly.ir import program as p
from scaly.ir import range as r
from scaly.ir.program import ProgramNode, ProgramOp, walk_program
from scaly.passes.program.vector import LaneBuilder
from scaly.passes.range import lower_function
from scaly.passes.range.bufferize import _Fusion, bufferize
from scaly.utils.names import NameScope
from tests.codegen.test_float32 import _run_raw
from tests.passes.range.test_rangeify import needs_cc

_SWITCH = "SCALY_EXP_FUSE_CLIP_DUAL"
_F64 = sc.dtypes.float64


def _program(case, *, assume_disjoint=True):
  rows, columns = 8, 5 if case in {"tail", "runtime_tail"} else 4
  size = rows * columns
  prefix = case in {"prefix", "runtime_prefix"}
  runtime_lower = case in {"runtime", "runtime_tail", "runtime_prefix"}
  runtime_upper = runtime_lower or case in {"mixed_bounds", "bound_alias"}
  alias = case == "bound_alias"
  x = r.param("x", columns * (rows - 1 if prefix else rows), _F64, "input")
  first = r.param("first", columns, _F64, "input")
  lower = r.param("lower", size, _F64, "input")
  upper = r.param("upper", size, _F64, "input")
  old = r.param("old", size, _F64, "input")
  temp = r.param("temp", size, _F64, "private")
  clipped = r.param("clipped", size, _F64, "output")
  dual = r.param("dual", size, _F64, "output")
  norm = r.param("norm", 1, _F64, "output")
  extra = r.param("extra", size, _F64, "output")

  def axes(uid, width=2):
    row = r.range_(uid, r.Dense(rows))
    column = r.range_(uid + 1, r.Dense(columns), axis_type=r.AxisType.VECTOR if width else r.AxisType.LOOP)
    if width:
      column = r.RangeNode(column.op, column.args, {**column.attrs, "vector_width": width}, dtype=column.dtype)
    return row, column

  def total(row, column):
    at = row * columns + column
    a = r.index(x, at)
    if prefix:
      # The suffix's physical slice starts at row one. Its inactive prefix address is invalid.
      a = r.alu(ProgramOp.SELECT, row < 1, r.index(first, column), r.index(x, (row - 1) * columns + column))
    b = r.index(old, (at + 1) % size if case == "shift" else at)
    return a + b

  cr, cc = axes(0)
  ur, uc = axes(2, 4 if case == "mixed" else 2)
  tr, tc = axes(4, 0)
  ca, ua, ta = cr * columns + cc, ur * columns + uc, tr * columns + tc
  if prefix or case in {"shared", "shift"}:
    materialized = r.store(temp, ta, total(tr, tc), (tr, tc))
    lo, hi = r.index(materialized, ca), r.index(materialized, ua)
  else:
    lo, hi = total(cr, cc), total(ur, uc)
  floor = r.alu(ProgramOp.MAXIMUM, lo, r.index(lower, ca)) if runtime_lower else r.alu(ProgramOp.MAXIMUM, r.const(-0.0, _F64), lo)
  clip = r.alu(ProgramOp.MINIMUM, r.index(upper, ca) if runtime_upper else r.const(1.0, _F64), floor)
  c = r.store(clipped, ca, clip, (cr, cc))
  k = r.range_(6, r.Dense(size), axis_type=r.AxisType.REDUCE)
  reference = old if case == "old_norm" else c
  reduced = r.reduce("max", r.alu(ProgramOp.ABS, r.index(reference, k)), (k,))
  n = r.store(norm, r.const(0), reduced, ())
  u = r.store(dual, ua, hi - r.index(c, ua), (ur, uc))
  stores = [c, n, u]
  if case == "shared":
    z = r.range_(7, r.Dense(size))
    stores.append(r.store(extra, z, r.alu(ProgramOp.ABS, r.index(materialized, z)), (z,)))

  inputs = (x, first, *((lower,) if runtime_lower else ()), *((upper,) if runtime_upper and not alias else ()))
  params = [
    p.buffer(n.attrs["name"], n.dtype, (n.attrs["size"] + int(alias and n is dual),), address_space="private" if alias else "global")
    for n in (*inputs, clipped, dual, norm, extra)
  ]
  buffers = {n.attrs["name"]: n for n in params}
  if alias:
    # Model two views of one inlined allocation, with every other allocation disjoint.
    buffers["upper"] = buffers["dual"]
    buffers["dual"] = p.view(buffers["dual"], [p.const_int(1)])
  buffers["old"] = buffers["dual"]
  names = NameScope(buffers)
  body = bufferize(stores, names, buffers, lanes=LaneBuilder(names), fusion=_Fusion(assume_disjoint))
  return p.program([p.proc("pair", params, body)]), size, x.attrs["size"], columns


def _fused(program: ProgramNode, targets: frozenset[str] = frozenset({"clipped", "dual"})) -> list[ProgramNode]:
  return [
    stmt
    for stmt in walk_program(program)
    if stmt.op == ProgramOp.FOR
    and "vector_helper" in stmt.attrs
    and targets.issubset({n.args[0].attrs["buffer"] for n in walk_program(stmt) if n.op == ProgramOp.STORE})
  ]


@needs_cc
@pytest.mark.parametrize("case", ["inline", "prefix", "shift", "old_norm", "shared", "mixed", "tail"])
def test_pointwise_pair_fusion(monkeypatch, tmp_path, case):
  result = []
  for enabled in (False, True):
    monkeypatch.setenv(_SWITCH, str(int(enabled)))
    program, size, x_size, columns = _program(case)
    x = np.resize(np.array([-0.0, 0.0, 1.0, -1.0, 4.0, -3.0, np.inf, -np.inf]), x_size)
    x.view(np.uint64)[7] = 0x7FF8000000000032
    first = np.arange(columns, dtype=np.float64) - 2
    first[0] = -0.0
    dual = np.resize(np.array([-0.0, 0.0, 1.0, 1.0, 2.0, -2.0, 0.5, 0.25]), size)
    clipped, norm, extra = np.zeros(size), np.zeros(1), np.zeros(size)
    directory = tmp_path / str(enabled)
    directory.mkdir()
    _run_raw(program, directory, (x, first), (clipped, dual, norm, extra))
    result.append((clipped, dual, norm, extra))
    if enabled and case in {"inline", "prefix", "tail"}:
      assert len(_fused(program)) == (2 if case == "prefix" else 1)
    else:
      assert not _fused(program)
  for baseline, candidate in zip(*result, strict=True):
    np.testing.assert_array_equal(candidate.view(np.uint64), baseline.view(np.uint64))


@needs_cc
@pytest.mark.parametrize("case", ["runtime", "runtime_tail", "runtime_prefix", "mixed_bounds", "bound_alias"])
@pytest.mark.parametrize("extrema", [False, True])
def test_pointwise_pair_fusion_preserves_runtime_bounds(monkeypatch, tmp_path, case, extrema):
  monkeypatch.setenv("SCALY_EXP_VECTOR_EXTREMA", str(int(extrema)))
  output = []
  for enabled in (False, True):
    monkeypatch.setenv(_SWITCH, str(int(enabled)))
    program, size, x_size, columns = _program(case, assume_disjoint=case != "bound_alias")
    x = np.resize([-0.0, 0.0, 3.0, -4.0, 0.0, np.inf, -np.inf, 2.0], x_size)
    x.view(np.uint64)[7::8] = 0x7FF8000000000032
    lower = np.resize([-0.0, 0.0, 4.0, -np.inf, 0.0, np.inf, -3.0, 2.0], size)
    upper = np.resize([0.0, -0.0, -1.0, np.inf, 2.0, np.inf, -np.inf, 2.0], size)
    lower.view(np.uint64)[4::8] = 0x7FF8000000000043
    upper.view(np.uint64)[7::8] = 0x7FF8000000000054
    inputs = (x, np.linspace(-2.0, 1.0, columns))
    if case.startswith("runtime"):
      inputs = (*inputs, lower, upper)
    elif case == "mixed_bounds":
      inputs = (*inputs, upper)
    dual = np.resize([-0.0, 0.0, 1.0, 1.0, 2.0, -2.0, 0.5, 0.25], size + 1)
    clipped, norm, extra = np.full(size + 1, 123.0), np.zeros(1), np.zeros(size)
    path = tmp_path / str(enabled)
    path.mkdir()
    _run_raw(program, path, inputs, (clipped, dual, norm, extra))
    assert len(_fused(program)) == (2 if case == "runtime_prefix" else 1) * (enabled and case != "bound_alias")
    output.append(tuple(array.tobytes() for array in (clipped, dual, norm, extra)))
  assert output[0] == output[1]


@needs_cc
def test_pointwise_pair_fusion_at_iteration_cap(monkeypatch, tmp_path):
  from tests.integration.test_tinympc import safety_filter

  scenario = safety_filter.scenario()
  solver = safety_filter.build(scenario)
  initial = tuple(np.linspace(0.1 * (i + 1), 0.2 * (i + 1), x.size).reshape(x.shape) for i, x in enumerate(solver.zero_state()))
  values = solver.values(x0=np.array([10.0, 0.0, 0.0, 0.0]), xref=np.zeros((scenario.N, 4)), uref=np.zeros((scenario.N - 1, 2)))
  for name in ("SCALY_EXP_PROBE_THRESHOLDS", "SCALY_EXP_LOCAL_CARRIES", "SCALY_EXP_GUARD_IDENTITY_COPIES"):
    monkeypatch.setenv(name, "1")
  result = []
  for setting, clip, scan, assume, frame_budget in (
    ("baseline", False, False, False, 65536),
    ("proof", True, True, False, 65536),
    ("opt-in", True, False, True, 65536),
    ("spilled", False, False, False, 0),
    ("spilled-proof", True, True, False, 0),
  ):
    monkeypatch.setenv(_SWITCH, str(int(clip)))
    monkeypatch.setenv("SCALY_EXP_FUSE_INTO_SCANS", str(int(scan)))
    monkeypatch.setenv("SCALY_EXP_ASSUME_DISJOINT_ARGUMENTS", str(int(assume)))
    program = lower_function(solver.solve, vector_width=2, frame_budget=frame_budget)
    assert len(_fused(program, frozenset({"next_vnew", "next_g"}))) == 2 * assume
    assert len(_fused(program, frozenset({"next_znew", "next_y"}))) == assume
    forward = [n for n in walk_program(program) if n.op == ProgramOp.ASSIGN and n.attrs["target"].startswith("emitted")]
    reverse = [n for n in walk_program(program) if n.op == ProgramOp.ASSIGN and n.attrs["target"].startswith("stage")]
    assert not forward
    assert bool(reverse) == (setting == "proof")

    status, count = np.zeros(1, dtype=np.int32), np.zeros(1, dtype=np.int32)
    outputs = (status, *solver.zero_state(), np.zeros_like(values[1]), np.zeros_like(values[2]), count)
    directory = tmp_path / setting
    directory.mkdir()
    if frame_budget:
      _run_raw(program, directory, (*initial, *values), outputs)
      assert (status[0], count[0]) == (sc.ScalySolveStatus.MAX_ITER, safety_filter.SETTINGS.max_iter)
      result.append(tuple(array.tobytes() for array in outputs))
  assert len(set(result)) == 1


@needs_cc
def test_pointwise_pair_switch_partitions_jit_cache(monkeypatch, isolated_cache):
  @sc.function
  def increment(x: sc.Scalar64):
    return x + 1.0

  fn = increment.instantiate()
  paths = set()
  for switches in product("01", repeat=4):
    names = ("SCALY_EXP_PROBE_THRESHOLDS", "SCALY_EXP_LOCAL_CARRIES", "SCALY_EXP_GUARD_IDENTITY_COPIES", _SWITCH)
    for name, value in zip(names, switches, strict=True):
      monkeypatch.setenv(name, value)
    paths.add(fn._compile().lib_path)
  assert len(paths) == 16


@needs_cc
def test_pointwise_pair_fusion_preserves_overlapping_native_leaves(monkeypatch, tmp_path):
  results = []
  for enabled in (False, True):
    monkeypatch.setenv(_SWITCH, str(int(enabled)))
    program, size, _, columns = _program("inline", assume_disjoint=False)
    assert not _fused(program)
    arena = np.linspace(-2.0, 3.0, size + 1)
    directory = tmp_path / str(enabled)
    directory.mkdir()
    _run_raw(program, directory, (arena[:-1], np.zeros(columns)), (arena[1:], np.ones(size), np.zeros(1), np.empty(size)))
    results.append(arena.tobytes())
  assert results[0] == results[1]
