"""Trajectory stores may wait only while a future trip still overwrites them before observation."""

import numpy as np
import pytest

import scaly as sc
from scaly.ir import program as p
from scaly.ir.program import ProgramOp as Op
from scaly.passes.arith import constant
from scaly.passes.program.elide_overwritten_stores import elide_overwritten_stores
from scaly.utils.names import NameScope
from tests.codegen.test_float32 import _run_raw
from tests.passes.range.test_rangeify import needs_cc

_INT = sc.dtypes.int64
_BOOL = sc.dtypes.bool_


def _program(case, optimize):
  stop_at = p.buffer("stop_at", _INT, (1,))
  prediction = p.buffer("prediction", _INT, (4,))
  steps = p.buffer("steps", _INT, (1,))
  stopped = p.buffer("stopped", _BOOL, (1,), address_space="private")
  flag = p.view(stopped, [p.const_int(0)])
  false = constant(False, _BOOL)
  outer, stage = p.var("iteration"), p.var("stage")
  slot = p.view(prediction, [stage])
  first = p.view(prediction, [p.const_int(0 if case != "prefix_overlap" else 3)])
  last = p.view(prediction, [p.const_int(3)])
  # The guard tests stage zero and then the whole trajectory if the prefix permits it.
  cond = p.ProgramNode(Op.LE, (p.load(p.view(stop_at, [p.const_int(0)])), p.load(first)), dtype=_BOOL)
  ends = p.ProgramNode(Op.EQ, (p.load(last), p.add(outer, p.const_int(3))), dtype=_BOOL)
  value = p.assign("prediction_value", p.add(outer, stage), declare=True)
  store = p.store(slot, p.var("prediction_value"))
  scan = [value, store]
  if case == "reassigned_value":
    scan.append(p.assign("prediction_value", p.const_int(-1)))
  body = [p.break_if(p.load(flag))]
  if case == "read_before_overwrite":
    body.append(p.assign("before_overwrite", p.load(last), declare=True))
  body.append(p.for_(p.range_("stage", 0, 4, carried=True), scan))
  if case == "read_in_loop_bound":
    body.append(p.for_(p.range_("reads_last", 0, p.load(last)), [p.assign("temporary", p.const_int(0), declare=True)]))
  body.append(p.if_(cond, [p.store(flag, ends)], [p.store(flag, false)]))
  if optimize:
    names = NameScope(("iteration", "stage", "prediction_value", "stop_at", "stopped", "prediction", "steps"))
    changed = elide_overwritten_stores(body, flag, {"prediction"}, outer, p.const_int(5), names)
    assert (changed is not body) == (case in {"converged", "cap"})
    body = changed
  statements = [
    stopped,
    p.store(flag, false),
    p.for_(p.range_("iteration", 0, 5, carried=True), body, exit_var=True),
    p.store(p.view(steps, [p.const_int(0)]), outer),
  ]
  return p.program([p.proc("copy_trajectory", [stop_at, prediction, steps], statements)])


@needs_cc
@pytest.mark.parametrize("case", ["converged", "cap", "prefix_overlap", "read_before_overwrite", "read_in_loop_bound", "reassigned_value"])
def test_elide_only_unobserved_trajectory_stores(tmp_path, case):
  args = (np.array([50 if case == "cap" else 2], dtype=np.int64),)
  baseline, optimized = tmp_path / "baseline", tmp_path / "optimized"
  baseline.mkdir()
  optimized.mkdir()
  expected, expected_steps = np.zeros(4, dtype=np.int64), np.zeros(1, dtype=np.int64)
  _run_raw(_program(case, False), baseline, args, (expected, expected_steps))
  actual, steps = np.zeros_like(expected), np.zeros_like(expected_steps)
  _run_raw(_program(case, True), optimized, args, (actual, steps))
  np.testing.assert_array_equal(actual, expected)
  np.testing.assert_array_equal(steps, expected_steps)
  if case in {"converged", "cap"}:
    np.testing.assert_array_equal(actual, np.arange(4) + (4 if case == "cap" else 2))
    assert steps[0] == (5 if case == "cap" else 3)
