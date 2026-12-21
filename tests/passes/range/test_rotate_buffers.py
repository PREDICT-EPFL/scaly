"""Loop storage rotation preserves both carry versions at every exit."""

from typing import Annotated

import numpy as np
import pytest

import scaly as sc
from scaly.ir.program import ProgramOp, walk_program
from scaly.passes.range import lower_function
from tests.passes.range.test_rangeify import needs_cc

_SWITCH = "SCALY_EXP_ROTATE_BUFFERS"
_Vector = Annotated[sc.MatrixXd, (4, 8)]
_Count = Annotated[sc.Expr[np.ndarray], sc.TensorType((), sc.dtypes.int64)]
_Flag = Annotated[sc.Expr[np.ndarray], sc.TensorType((), sc.dtypes.bool_)]


def _loop(negated):
  @sc.function
  def check(k: _Count, stop_at: _Count):
    return k + 1 >= stop_at

  @sc.function
  def condition(old: _Vector, new: _Vector, k: _Count, done: _Flag, stop_at: _Count):
    return ~done if negated else (~done | (k < 3))

  @sc.function
  def step(old: _Vector, new: _Vector, k: _Count, done: _Flag, stop_at: _Count):
    latest = (old + new + 1.0).block()
    finished = check(k, stop_at).opaque()
    return sc.where(finished, old, latest).block(), latest, k + 1, finished

  @sc.function(f"rotate_carries_{int(negated)}")
  def loop(old: _Vector, new: _Vector, done: _Flag, stop_at: _Count):
    (x, y, _, _), count = sc.while_loop(condition, step, (old, new, sc.const(np.int64(0)), done), max_iter=1000, params=(stop_at,))
    return x, y, count

  return loop


def _rotates(fn):
  return any(n.op == ProgramOp.ASSIGN and n.attrs["target"].startswith("rotate_at") for n in walk_program(lower_function(fn)))


@needs_cc
@pytest.mark.parametrize("negated", [True, False])
def test_rotate_buffer_exits(monkeypatch, isolated_cache, negated):
  loop = _loop(negated).instantiate()
  monkeypatch.setenv("SCALY_EXP_FUSE_INTO_SCANS", "1")
  monkeypatch.setenv(_SWITCH, "0")
  initial = np.arange(32.0).reshape(4, 8) * (2.0**-40)
  previous = -np.arange(32.0).reshape(4, 8) * (2.0**-41)
  cases = [
    (initial, previous, np.array(done), np.array(stop, dtype=np.int64))
    for done, stop in ((True, 1), (False, 1), (False, 2), (False, 3), (False, 1001))
  ]
  baseline = [loop(*args) for args in cases]
  before = loop._compile().lib_path
  assert not _rotates(loop)
  monkeypatch.setenv(_SWITCH, "1")
  assert _rotates(loop) == negated
  assert loop._compile().lib_path != before
  for args, (old, new, count) in zip(cases, baseline, strict=True):
    actual_old, actual_new, actual_count = loop(*args)
    assert actual_count == count
    np.testing.assert_array_equal(actual_old.view(np.uint64), old.view(np.uint64))
    np.testing.assert_array_equal(actual_new.view(np.uint64), new.view(np.uint64))
  assert [int(count) for _, _, count in baseline] == ([0, 1, 2, 3, 1000] if negated else [3, 3, 3, 3, 1000])
