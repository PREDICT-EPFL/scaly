"""Vector extrema preserve ordered results wherever their bits are observable."""

from typing import Annotated

import numpy as np
import pytest

import scaly as sc
from scaly.function.model import as_concrete
from scaly.ir import program as p
from scaly.ir import range as r
from scaly.ir.program import ProgramOp as P, walk_program
from scaly.ir.types import dtypes
from scaly.passes.program.vector import LaneBuilder
from scaly.passes.range.bufferize import bufferize
from scaly.utils.names import NameScope
from tests.codegen.test_float32 import _run_raw
from tests.passes.range.test_rangeify import needs_cc

_SWITCH = "SCALY_EXP_VECTOR_EXTREMA"
_UNROLL = "SCALY_EXP_EXTREMA_NO_UNROLL"
_F64 = dtypes.float64
_I64 = dtypes.int64
_BOOL = dtypes.bool_


def _program(values, length, *, runtime=False, pointwise=False, vector=False, rows=0):
  source, count = r.param("x", max(length, 1), _F64, "input"), r.param("n", 1, _I64, "input")
  axis = (
    r.range_(0, r.Carried(length, trip=True), r.index(count, 0), axis_type=r.AxisType.REDUCE)
    if runtime
    else r.range_(0, r.Dense(length), axis_type=r.AxisType.VECTOR if vector else r.AxisType.LOOP if pointwise else r.AxisType.REDUCE)
  )
  if vector:
    axis = r.RangeNode(axis.op, axis.args, {**axis.attrs, "vector_width": 2}, dtype=axis.dtype)
  position, domain = axis, axis
  if rows:
    outer = r.range_(0, r.Dense(rows), axis_type=r.AxisType.REDUCE)
    inner = r.range_(1, r.Dense(length // rows), axis_type=r.AxisType.REDUCE)
    position, domain = outer * (length // rows) + inner, (outer, inner)
  stores, outputs = [], []
  for i, value in enumerate(values(r.index(source, position), domain)):
    out = r.param(f"y{i}", length if pointwise else 1, value.dtype, "output")
    stores.append(r.store(out, axis if pointwise else r.const(0), value, (axis,) if pointwise else ()))
    outputs.append(out)
  params = [p.buffer(n.attrs["name"], n.dtype, (n.attrs["size"],)) for n in (source, count, *outputs)]
  buffers = {n.attrs["name"]: n for n in params}
  names = NameScope(buffers)
  body = bufferize(stores, names, buffers, lanes=LaneBuilder(names))
  return p.program([p.proc("extrema", params, body)]), [np.empty(n.attrs["size"], dtype=n.dtype.numpy()) for n in outputs]


@needs_cc
@pytest.mark.parametrize(
  "case, size, vector",
  [("finite", 5, False), ("zeros", 5, True), ("infinity", 5, False), ("lanes", 65, False), ("signaling", 65, True), ("single", 1, False)],
)
def test_absolute_norm(monkeypatch, tmp_path, case, size, vector):
  def values(x, axis):
    norm = r.reduce("max", r.alu(P.ABS, x), (axis,))
    return norm, r.alu(P.LT, norm, r.const(7.0, _F64), dtype=_BOOL)

  x = np.linspace(-6.0, 3.0, size)
  if case == "zeros":
    x[:] = np.resize([-0.0, 0.0], size)
  elif case == "infinity":
    x[-1] = -np.inf
  elif case == "lanes":
    x.view(np.uint64)[[1, 4]] = [0xFFF8000000000111, 0x7FF8000000000222]
  elif case == "signaling":
    x.view(np.uint64)[7] = 0xFFF0000000000055
  results = []
  for enabled in (False, True):
    monkeypatch.setenv(_SWITCH, str(int(enabled)))
    program, outputs = _program(values, size, vector=vector)
    directory = tmp_path / str(enabled)
    directory.mkdir()
    code = _run_raw(program, directory, (x, np.array([size])), outputs)
    assert ("scaly_ieee_maximum" in code) == enabled
    assert ("SCALY_UNLIKELY" in code) == enabled
    results.append([a.tobytes() for a in outputs])
  assert results[0] == results[1]
  if case in ("lanes", "signaling"):
    assert int.from_bytes(results[1][0], "little") == (0x7FF8000000000111 if case == "lanes" else 0x7FF0000000000055)


@needs_cc
def test_only_compared(monkeypatch, tmp_path):
  def values(x, axis):
    norm = r.reduce("max", r.alu(P.ABS, x), (axis,))
    return (r.alu(P.LE, norm, r.const(6.0, _F64), dtype=_BOOL), r.alu(P.NE, norm, r.const(7.0, _F64), dtype=_BOOL))

  x = np.full(17, -6.0)
  x.view(np.uint64)[[3, 10]] = [0x7FF0000000000055, 0x7FF8000000000077]
  results = []
  for enabled in (False, True):
    monkeypatch.setenv(_SWITCH, str(int(enabled)))
    program, outputs = _program(values, len(x))
    directory = tmp_path / str(enabled)
    directory.mkdir()
    code = _run_raw(program, directory, (x, np.array([len(x)])), outputs)
    assert ("scaly_ieee_maximum" in code) == enabled
    assert "SCALY_UNLIKELY" not in code
    results.append([a.item() for a in outputs])
  assert results == [[False, True], [False, True]]


@needs_cc
def test_nested_replay(monkeypatch, tmp_path):
  def values(x, axes):
    return (r.reduce("max", r.alu(P.ABS, x), axes),)

  x = np.arange(15, dtype=np.float64)
  x.view(np.uint64)[[4, 5]] = [0xFFF8000000000033, 0x7FF8000000000044]
  for enabled in (False, True):
    monkeypatch.setenv(_SWITCH, str(int(enabled)))
    program, outputs = _program(values, len(x), rows=3)
    directory = tmp_path / str(enabled)
    directory.mkdir()
    code = _run_raw(program, directory, (x, np.array([len(x)])), outputs)
    assert ("scaly_ieee_maximum" in code) == enabled
    assert outputs[0].view(np.uint64).item() == 0x7FF8000000000033


@needs_cc
@pytest.mark.parametrize("size,runtime", [(19, False), (1, False), (0, False), (19, True)])
def test_boolean_extrema(monkeypatch, tmp_path, size, runtime):
  def values(x, axis):
    pred = r.alu(P.LT, x, r.const(0.0, _F64), dtype=_BOOL)
    number = r.alu(P.CAST, pred, dtype=_F64)
    return r.reduce("min", number, (axis,)), r.reduce("max", number, (axis,))

  x = np.linspace(-1.0, 1.0, max(size, 1))
  results = []
  for enabled in (False, True):
    monkeypatch.setenv(_SWITCH, str(int(enabled)))
    program, outputs = _program(values, size, runtime=runtime)
    directory = tmp_path / str(enabled)
    directory.mkdir()
    code = _run_raw(program, directory, (x, np.array([0 if runtime else size])), outputs)
    assert (" & " in code and " | " in code) == (enabled and size > 0 and not runtime)
    results.append([a.item() for a in outputs])
  assert results[0] == results[1]
  if size == 0 or runtime:
    assert results[1] == [np.inf, -np.inf]


@needs_cc
@pytest.mark.parametrize("case", ["safe", "lanes", "raw", "absolute", "identity", "zero", "infinite"])
def test_clamps(monkeypatch, tmp_path, case):
  def values(x, _axis):
    term = x if case == "raw" else r.alu(P.ABS, x) if case == "absolute" else x * r.const(1.0 if case == "identity" else 1.25, _F64)
    lo = 0.0 if case == "zero" else -np.inf if case == "infinite" else -1.5
    inner = r.alu(P.MAXIMUM, r.const(lo, _F64), term)
    return (r.alu(P.MINIMUM, r.const(1.5, _F64), inner),)

  x = np.array([-0.0, 0.0, -np.inf, np.inf, -1.3, 1.3, 0.0, 0.0, -1.0])
  x.view(np.uint64)[[6, 7]] = [0x7FF0000000000055, 0xFFF8000000000077]
  results = []
  for enabled in (False, True):
    monkeypatch.setenv(_SWITCH, str(int(enabled)))
    program, outputs = _program(values, len(x), pointwise=True, vector=case == "lanes")
    native = [n for n in walk_program(program) if n.attrs.get("ieee_extrema")]
    assert len(native) == (2 if enabled and case in ("safe", "lanes") else 1 if enabled and case in ("zero", "infinite") else 0)
    directory = tmp_path / str(enabled)
    directory.mkdir()
    _run_raw(program, directory, (x, np.array([len(x)])), outputs)
    results.append(outputs[0].tobytes())
  assert results[0] == results[1]


@needs_cc
@pytest.mark.parametrize("ratio", [False, True])
def test_ordered_raw_minimum(monkeypatch, tmp_path, ratio):
  def values(x, axis):
    if ratio:
      direction = r.const(-1.0, _F64)
      active = r.alu(P.LT, direction, r.const(0.0, _F64), dtype=_BOOL)
      x = r.alu(P.SELECT, active, r.alu(P.NEG, r.alu(P.DIV, x, direction)), r.const(np.inf, _F64))
    return (r.reduce("min", x, (axis,)),)

  monkeypatch.setenv(_SWITCH, "1")
  x = np.array([0.0, -0.0])
  program, outputs = _program(values, len(x))
  code = _run_raw(program, tmp_path, (x, np.array([len(x)])), outputs)
  assert "scaly_ieee_minimum" not in code
  assert outputs[0].view(np.uint64).item() == 0x8000000000000000


@needs_cc
def test_unknown_boolean_representation(monkeypatch, tmp_path):
  def values(x, axis):
    flag = r.alu(P.CAST, x, dtype=_BOOL)
    return (r.reduce("min", r.alu(P.CAST, flag, dtype=_F64), (axis,)),)

  monkeypatch.setenv(_SWITCH, "1")
  x = np.array([3.0, 2.0])
  program, outputs = _program(values, len(x))
  code = _run_raw(program, tmp_path, (x, np.array([len(x)])), outputs)
  assert " & " not in code
  assert outputs[0].item() == 2.0


def test_contraction_preserved(monkeypatch):
  def values(x, axis):
    term = x * r.const(1.25, _F64) + x
    return (r.reduce("max", r.alu(P.ABS, term), (axis,)),)

  monkeypatch.setenv(_SWITCH, "1")
  program, _ = _program(values, 11)
  assert not any(n.attrs.get("ieee_extrema") for n in walk_program(program))


def test_unroll_cap(monkeypatch):
  def values(x, axis):
    return (r.reduce("max", r.alu(P.ABS, x), (axis,)),)

  for enabled, cap in ((False, True), (True, False), (True, True)):
    monkeypatch.setenv(_SWITCH, str(int(enabled)))
    monkeypatch.setenv(_UNROLL, str(int(cap)))
    program, _ = _program(values, 65)
    loops = [n for n in walk_program(program) if n.op == P.FOR]
    assert sum(bool(n.attrs.get("extrema_no_unroll")) for n in loops) == (2 if enabled and cap else 0)


@needs_cc
def test_switches_select_distinct_jit_artifacts(monkeypatch):
  @sc.function("jit_vector_extrema")
  def fn(x: Annotated[sc.VectorXd, 65]) -> Annotated[sc.Scalar64, "norm"]:
    return x.abs().max()

  fun = as_concrete(fn)
  paths = set()
  for i, (enabled, cap) in enumerate(((False, "0"), (False, "1"), (True, "0"), (True, "1"), (False, "0"), (True, "short-inner"))):
    monkeypatch.setenv(_SWITCH, str(int(enabled)))
    monkeypatch.setenv(_UNROLL, cap)
    handle = fun._compile()
    if i == 0:
      baseline = handle.lib_path
    if i in (0, 1, 4):
      assert handle.lib_path == baseline
    paths.add(handle.lib_path)
  assert len(paths) == 4


@needs_cc
@pytest.mark.parametrize("inner", [2, 4, 5])
def test_short_inner_extrema_unroll(monkeypatch, tmp_path, inner):
  def values(x, axes):
    return (r.reduce("max", r.alu(P.ABS, x), axes),)

  rows = 19
  size = rows * inner
  x = np.arange(size, dtype=np.float64) - 7
  x.view(np.uint64)[[inner - 1, inner + 1]] = [0x7FF8000000000142, 0x7FF8000000000253]
  monkeypatch.setenv(_SWITCH, "1")
  results = []
  for mode, bound in (("1", 4), ("short-inner", 4), ("short-inner", 2), ("long-only", rows)):
    monkeypatch.setenv(_UNROLL, mode)
    monkeypatch.setenv("SCALY_EXP_EXTREMA_SHORT_AXIS_BOUND", str(bound))
    program, outputs = _program(values, size, rows=rows)
    hinted = [n.args[0].args[1].attrs["value"] for n in walk_program(program) if n.op == P.FOR and n.attrs.get("extrema_no_unroll")]
    assert hinted.count(rows) == (0 if mode == "long-only" else 2)
    assert hinted.count(inner) == (2 if mode == "1" or inner > bound else 0)
    folder = tmp_path / f"{mode}-{bound}"
    folder.mkdir()
    _run_raw(program, folder, (x, np.array([size])), outputs)
    results.append(outputs[0].tobytes())
  assert len(set(results)) == 1
