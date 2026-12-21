"""A conditional copy may skip the identity arm only when it owns those exact bytes."""

from itertools import product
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

_SWITCH = "SCALY_EXP_GUARD_IDENTITY_COPIES"
_State = Annotated[sc.MatrixXd, (8, 4)]
_Control = Annotated[sc.MatrixXd, (8, 2)]
_I64 = Annotated[sc.Expr[np.ndarray], sc.TensorType((), sc.dtypes.int64)]
_Bool = Annotated[sc.Expr[np.ndarray], sc.TensorType((), sc.dtypes.bool_)]


def _loop(identity_on_true):
  @sc.function
  def check(k: _I64, stop_at: _I64):
    return k >= stop_at if identity_on_true else k < stop_at

  @sc.function
  def go(a: _State, b: _Control, k: _I64, done: _Bool, aa: _State, bb: _Control, stop_at: _I64):
    return ~done

  @sc.function
  def step(a: _State, b: _Control, k: _I64, done: _Bool, aa: _State, bb: _Control, stop_at: _I64):
    flag = check(k, stop_at).opaque()
    if identity_on_true:
      return sc.where(flag, a, aa).block(), sc.where(flag, b, bb).block(), k + 1, flag & (k >= 0)
    return sc.where(flag, aa, a).block(), sc.where(flag, bb, b).block(), k + 1, ~flag

  @sc.function(f"identity_copy_{int(identity_on_true)}")
  def loop(a: _State, b: _Control, aa: _State, bb: _Control, stop_at: _I64):
    (x, y, k, _), count = sc.while_loop(go, step, (a, b, sc.const(np.int64(0)), sc.const(False)), max_iter=5, params=(aa, bb, stop_at))
    return (x, y, k), count

  return loop


def _guards(program: ProgramNode) -> list[ProgramNode]:
  return [
    node
    for node in walk_program(program)
    if node.op == ProgramOp.IF and not node.args[2].args and any(stmt.op == ProgramOp.FOR for stmt in node.args[1].args)
  ]


def _bits(shape, payload):
  values = np.arange(np.prod(shape), dtype=np.float64).reshape(shape)
  values.view(np.uint64).flat[:3] = [0x8000000000000000, 0x7FF8000000000000 | payload, 0xFFF8000000000000 | payload]
  return values


@needs_cc
@pytest.mark.parametrize("identity_on_true", [False, True])
def test_carried_identity_copies(monkeypatch, isolated_cache, identity_on_true):
  loop = _loop(identity_on_true)
  a, b, aa, bb = (_bits(shape, payload) for shape, payload in [((8, 4), 9), ((8, 2), 11), ((8, 4), 21), ((8, 2), 23)])
  for stop_at in (0, 2, 5):
    args = a, b, aa, bb, np.array(stop_at, dtype=np.int64)
    monkeypatch.setenv(_SWITCH, "0")
    original, original_count = loop(*args)
    monkeypatch.setenv(_SWITCH, "1")
    actual, count = loop(*args)
    for result, baseline, expected in zip(actual[:2], original[:2], (a, b) if stop_at == 0 else (aa, bb), strict=True):
      np.testing.assert_array_equal(result.view(np.uint64), expected.view(np.uint64))
      np.testing.assert_array_equal(result.view(np.uint64), baseline.view(np.uint64))
    assert count == original_count == min(stop_at + 1, 5)
    assert actual[2] == original[2] == min(stop_at + 1, 5)

  program = lower_function(loop)
  (guard,) = _guards(program)
  assert len(guard.args[1].args) == 2
  assert all(stmt.op == ProgramOp.FOR for stmt in guard.args[1].args)
  assert not any(n.op == ProgramOp.SELECT for n in walk_program(guard))


@needs_cc
@pytest.mark.parametrize("case", ["separate", "per_row", "offset"])
def test_identity_copies_reject_nonidentity_stores(monkeypatch, tmp_path, case):
  monkeypatch.setenv("SCALY_EXP_UNSWITCH_SELECTS", "0")
  monkeypatch.setenv(_SWITCH, "1")
  dtype = sc.dtypes.float64
  old, new, dest = (r.param(name, 32, dtype, kind) for name, kind in (("old", "input"), ("new", "input"), ("dest", "output")))
  flag = r.param("flag", 8 if case == "per_row" else 1, sc.dtypes.bool_, "input")
  local_flag = r.param("local_flag", flag.attrs["size"], flag.dtype, "private")
  row, column = r.range_(0, r.Dense(8)), r.range_(1, r.Dense(4))
  point = row * 4 + column
  offset, loops = (row, (row,)) if case == "per_row" else (r.const(0), ())
  saved = r.store(local_flag, offset, r.alu(ProgramOp.EQ, r.index(flag, offset), r.const(True, flag.dtype)), loops)
  condition = r.index(saved, offset)
  value = r.alu(ProgramOp.SELECT, condition, r.index(old, point), r.index(new, point))
  store = r.store(dest, point, value, (row, column))

  backing = p.buffer("backing", dtype, (33,))
  flags = p.buffer("flag", flag.dtype, (flag.attrs["size"],))
  src = p.buffer("new", dtype, (32,))
  out = p.buffer("dest", dtype, (32,)) if case == "separate" else p.view(backing, [p.const_int(0)])
  old_view = p.view(backing, [p.const_int(1 if case == "offset" else 0)])
  buffers = {"old": old_view, "new": src, "dest": out, "flag": flags}
  parameters = [backing, src, flags, *([out] if case == "separate" else [])]
  names = NameScope((*buffers, "backing"))
  body = bufferize((store,), names, buffers, lanes=LaneBuilder(names))
  program = p.program([p.proc("not_identity", parameters, body)])
  data, updated = _bits((33,), 9), _bits((32,), 11)
  updated[4:] += 100.0
  selector = np.arange(8) % 2 == 0 if case == "per_row" else np.array([True])
  expected = np.where(np.repeat(selector, 4) if case == "per_row" else selector, data[1:] if case == "offset" else data[:32], updated)
  result = np.full(32, -123.0) if case == "separate" else data[:32]
  inputs = (data, updated, selector)
  _run_raw(program, tmp_path, inputs, (result,) if case == "separate" else ())
  np.testing.assert_array_equal(result.view(np.uint64), expected.view(np.uint64))
  assert not _guards(program)
  assert any(n.op == ProgramOp.SELECT for n in walk_program(program))


@needs_cc
def test_identity_copy_switch_partitions_jit_cache(monkeypatch, isolated_cache):
  fn = _loop(True).instantiate()
  paths = {}
  for switches in product("01", repeat=3):
    for name, value in zip(("SCALY_EXP_PROBE_THRESHOLDS", "SCALY_EXP_LOCAL_CARRIES", _SWITCH), switches, strict=True):
      monkeypatch.setenv(name, value)
    paths[switches] = fn._compile().lib_path
    assert bool(_guards(lower_function(fn))) == (switches[-1] == "1")
  assert len(set(paths.values())) == 8
  monkeypatch.setenv(_SWITCH, "0")
  assert fn._compile().lib_path == paths["1", "1", "0"]
