"""Small carried loops keep their old lanes until the whole step is computed."""

from typing import Annotated

import numpy as np
import pytest

import scaly as sc
from scaly.ir import program as p
from scaly.ir import range as r
from scaly.ir.program import ProgramNode, ProgramOp, walk_program
from scaly.passes.program.vector import LaneBuilder
from scaly.passes.range import lower_function, main_proc
from scaly.passes.range.bufferize import bufferize
from scaly.utils.names import NameScope
from tests.codegen.test_float32 import _run_raw
from tests.passes.range.test_rangeify import needs_cc

_SWITCH = "SCALY_EXP_LOCAL_CARRIES"
_I64 = sc.TensorType((), sc.dtypes.int64)


@sc.function
def butterfly(carry: sc.Vector2d):
  a, b = carry[0], carry[1]
  next_b = a - b
  return sc.stack((a + b, next_b)), sc.stack((a, next_b))


def _scan(length, *, reverse=False, final=True):
  @sc.function(f"butterfly_{length}_{int(reverse)}_{int(final)}")
  def scan(initial: sc.Vector2d):
    carry, emitted = sc.scan(butterfly, initial, length=length, reverse=reverse)
    emitted = tuple(value.block() for value in emitted)
    return (carry.block(), emitted) if final else emitted

  return scan


def _reference(initial, length, reverse=False):
  a, b = initial
  old_a, new_b = np.empty(length), np.empty(length)
  order = reversed(range(length)) if reverse else range(length)
  with np.errstate(invalid="ignore"):
    for k in order:
      old_a[k] = a
      a, b = a + b, a - b
      new_b[k] = b
  return np.array([a, b]), (old_a, new_b)


def _locals(program: ProgramNode) -> list[tuple[ProgramNode, ProgramNode]]:
  return [
    (node, update)
    for node in walk_program(program)
    if node.op == ProgramOp.FOR and node.args[0].attrs.get("carried")
    for update in node.args[1:]
    if update.op == ProgramOp.ASSIGN and update.dtype == sc.dtypes.float64 and not update.attrs.get("declare")
  ]


def _ring(program: ProgramNode) -> bool:
  return any(node.op == ProgramOp.MOD and node.args[1] == p.const_int(2) for node in walk_program(program))


@needs_cc
@pytest.mark.parametrize("length,reverse,final", [(64, False, True), (5, False, True), (5, True, True), (5, False, False), (0, False, True)])
def test_local_carries_match_reference(monkeypatch, isolated_cache, length, reverse, final):
  fn = _scan(length, reverse=reverse, final=final)
  for initial in (np.array([3.0, 1.0]), np.array([-0.0, 0.0]), np.array([np.nan, 1.0]), np.array([np.inf, -np.inf])):
    monkeypatch.setenv(_SWITCH, "0")
    original = fn(initial)
    monkeypatch.setenv(_SWITCH, "1")
    actual = fn(initial)
    carry, emitted = _reference(initial, length, reverse)
    if final:
      np.testing.assert_array_equal(actual[0], carry)
      np.testing.assert_array_equal(actual[0].view(np.uint64), original[0].view(np.uint64))
      actual, original = actual[1], original[1]
    np.testing.assert_array_equal(actual[0], np.stack(emitted, axis=1))
    np.testing.assert_array_equal(actual[0].view(np.uint64), original[0].view(np.uint64))
  program = lower_function(fn)
  updates = _locals(program)
  assert len(updates) == (2 if length else 0)
  assert not _ring(program)
  carry_names = {update.attrs["target"] for _, update in updates}
  write_back = any(
    stmt.op in (ProgramOp.STORE, ProgramOp.STORE_PAIR)
    and any(value.op == ProgramOp.VAR and value.attrs["name"] in carry_names for value in stmt.args[1:])
    for stmt in main_proc(program).args
  )
  assert write_back == bool(length and final)


@needs_cc
def test_local_carries_inside_an_outer_loop(monkeypatch, isolated_cache):
  monkeypatch.setenv(_SWITCH, "1")

  @sc.function
  def outer_step(initial: sc.Vector2d, samples: Annotated[sc.VectorXd, 32]):
    carry, (emitted,) = sc.scan(butterfly, initial + samples[0], length=11, reverse=True)
    return carry.block() + sc.stack((emitted[0, 0], emitted[-1, 1])), (samples * 3.0).block()

  @sc.function
  def nested(initial: sc.Vector2d, samples: Annotated[sc.MatrixXd, (4, 32)]):
    final, (emitted,) = sc.scan(outer_step, initial, (samples,), length=4)
    return final.block(), emitted.block()

  initial = np.array([3.0, 1.0])
  samples = np.arange(128.0).reshape(4, 32)
  expected = initial.copy()
  for row in samples:
    carry, (first, last) = _reference(expected + row[0], 11, reverse=True)
    expected = carry + np.array([first[0], last[-1]])
  final, emitted = nested(initial, samples)
  np.testing.assert_array_equal(final, expected)
  np.testing.assert_array_equal(emitted, samples * 3.0)
  program = lower_function(nested, vector_width=2)
  inner = {loop for loop, _ in _locals(program)}
  assert any(n.op == ProgramOp.FOR and inner.intersection(walk_program(p.block(*n.args[1:]))) for n in walk_program(program))


@needs_cc
def test_local_carries_commit_lanes_together(monkeypatch, isolated_cache):
  monkeypatch.setenv(_SWITCH, "1")

  @sc.function
  def step(carry: sc.Vector2d):
    return sc.stack((carry[1] + 1.0, carry[0] + 2.0)), ()

  @sc.function
  def swap_and_add(initial: sc.Vector2d):
    return sc.scan(step, initial, length=5)[0].block()

  initial = np.array([3.0, 7.0])
  expected = initial.copy()
  for _ in range(5):
    expected = expected[::-1] + np.array([1.0, 2.0])
  np.testing.assert_array_equal(swap_and_add(initial), expected)
  assert len(_locals(lower_function(swap_and_add))) == 2


@needs_cc
def test_local_carries_switch_partitions_jit_cache(monkeypatch, isolated_cache):
  monkeypatch.delenv("SCALY_EXP_LOCAL_CARRY_LANES", raising=False)
  fn = _scan(5).instantiate()
  builds = {}
  for probe in ("0", "1"):
    monkeypatch.setenv("SCALY_EXP_PROBE_THRESHOLDS", probe)
    for local in ("0", "1"):
      monkeypatch.setenv(_SWITCH, local)
      builds[probe, local] = fn._compile().lib_path
      assert bool(_locals(lower_function(fn))) == (local == "1")
  assert len(set(builds.values())) == 4
  monkeypatch.setenv("SCALY_EXP_PROBE_THRESHOLDS", "0")
  monkeypatch.setenv(_SWITCH, "0")
  assert fn._compile().lib_path == builds["0", "0"]
  monkeypatch.setenv(_SWITCH, "1")
  assert fn._compile().lib_path == builds["0", "1"]
  monkeypatch.setenv("SCALY_EXP_LOCAL_CARRY_LANES", "12")
  assert fn._compile().lib_path not in builds.values()


@needs_cc
@pytest.mark.parametrize("case", ["large", "runtime", "gather", "view"])
def test_local_carries_reject_ineligible_scans(monkeypatch, case):
  monkeypatch.setenv(_SWITCH, "1")
  monkeypatch.delenv("SCALY_EXP_LOCAL_CARRY_LANES", raising=False)
  lanes = 9 if case == "large" else 2

  @sc.function
  def add_ends(x: Annotated[sc.VectorXd, lanes]):
    return x + x[-1]

  @sc.function
  def step(carry: Annotated[sc.VectorXd, lanes], k: Annotated[sc.Expr[np.ndarray], _I64]):
    end = sc.gather(carry, k) if case == "gather" else carry[-1]
    next_carry = add_ends(carry).opaque() if case == "view" else carry + end
    if case == "large":
      next_carry = carry + carry[::-1]
    return next_carry, carry[-1]

  @sc.function(f"reject_{case}")
  def scan(initial: Annotated[sc.VectorXd, lanes], trip: Annotated[sc.Expr[np.ndarray], _I64]):
    carry, emitted = sc.scan(step, initial, (sc.broadcast(trip),), length=15, trip=trip if case == "runtime" else None)
    return carry.block(), emitted

  initial = np.arange(1.0, lanes + 1)
  expected = initial.copy()
  trip = 1 if case == "gather" else 5
  emitted = np.zeros(15)
  for k in range(trip if case == "runtime" else 15):
    emitted[k] = expected[-1]
    expected = expected + (expected[::-1] if case == "large" else expected[trip if case == "gather" else -1])
  carry, (trajectory,) = scan(initial, np.array(trip, dtype=np.int64))
  np.testing.assert_array_equal(carry, expected)
  np.testing.assert_array_equal(trajectory, emitted)
  program = lower_function(scan)
  assert not _locals(program)
  assert _ring(program)
  if case == "large":
    monkeypatch.setenv("SCALY_EXP_LOCAL_CARRY_LANES", str(lanes))
    assert len(_locals(lower_function(scan))) == lanes
    actual, (trajectory,) = scan(initial, np.array(trip, dtype=np.int64))
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(trajectory, emitted)


@needs_cc
def test_local_carries_reject_partial_writes(monkeypatch, tmp_path):
  monkeypatch.setenv(_SWITCH, "1")
  dtype = sc.dtypes.float64
  old, new, initial = (r.param(name, 2, dtype, kind) for name, kind in (("old", "input"), ("new", "output"), ("initial", "input")))
  emitted = r.param("emitted", 1, dtype, "output")
  output = r.param("output", 5, dtype, "private")
  result = r.param("result", 5, dtype, "output")
  update = r.store(new, r.const(0), r.index(old, 0) + r.const(1.0, dtype), ())
  emit = r.store(emitted, r.const(0), r.index(old, 0), ())

  # A carried buffer where only the first lane is written and only that lane is observed.
  axis = r.range_(0, r.Carried(5), axis_type=r.AxisType.CARRIED)
  loop = r.RangeNode(
    r.RangeOp.CARRIED_LOOP,
    (initial,),
    dict(
      body=r.RangeGraph((old,), (new, emitted), (update, emit)),
      cond=None,
      n_carry=1,
      length=5,
      index=False,
      starts=(),
      strides=(),
      range=axis,
      reverse=False,
      outputs=((1, output),),
      output=1,
      size=5,
      count_output=2,
      trajectories=(),
      sizes=(2, 1),
      carry_sizes=(2,),
      invocation="partial",
      kind="loop",
    ),
    dtype=dtype,
  )
  point = r.range_(1, r.Dense(5))
  store = r.store(result, point, r.index(loop, point), (point,))
  buffers = {name: p.buffer(name, dtype, (size,)) for name, size in (("initial", 2), ("result", 5))}
  names = NameScope(buffers)
  body = bufferize((store,), names, buffers, lanes=LaneBuilder(names))
  program = p.program([p.proc("partial_carry", tuple(buffers.values()), body)])
  assert not _locals(program)
  assert _ring(program)
  actual = np.empty(5)
  _run_raw(program, tmp_path, (np.array([3.0, 7.0]),), (actual,))
  np.testing.assert_array_equal(actual, np.arange(3.0, 8.0))
