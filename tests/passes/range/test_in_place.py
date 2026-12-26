"""Buffer reuse preserves the functional values of indexed loop updates."""

from typing import Annotated
import math

import numpy as np
import pytest

import scaly as sc
from scaly.codegen import render_c_source
from scaly.ir.program import ProgramOp, walk_program
from scaly.passes.range import lower_function, main_proc
from tests.passes.range.counting import loop_carry_storage


def _loop(body, size, length=3, **kwargs):
  @sc.function
  def run(initial: Annotated[sc.Expr[np.ndarray], size]):
    result, _ = sc.scan(body, initial, length=length, **kwargs)
    return result.with_lowering("block")

  return run


def _check_steps(step, size, *, index=False):
  initial = np.linspace(-1.5, 2.5, size)
  expected = initial
  for k in range(3):
    result = step(expected, np.int64(k)) if index else step(expected)
    expected = np.asarray(result[0] if isinstance(result, tuple) else result)
  fn = _loop(step, size, index=index)
  np.testing.assert_array_equal(fn(initial), expected)
  return fn


def _carried_loops(node):
  return [loop for loop in walk_program(node) if loop.op == ProgramOp.FOR and loop.args[0].attrs.get("carried")]


def _lowered_main(fn):
  seen = {}
  lower_function(fn, observe=seen.__setitem__)
  return main_proc(seen["lowered"])


def test_last_use():
  @sc.function
  def step(carry: Annotated[sc.VectorXd, 8]):
    return sc.scatter(carry, [2, 3], sc.gather(carry, [0, 1]) + 1, combine="set")

  fn = _loop(step, 8)
  expected = np.arange(8.0)
  for _ in range(3):
    expected[[2, 3]] = expected[[0, 1]] + 1
  np.testing.assert_array_equal(fn(np.arange(8.0)), expected)
  assert loop_carry_storage(fn) == [[8]]
  root = main_proc(lower_function(fn))
  assert not any(n.op == ProgramOp.BUFFER and n.attrs["address_space"] == "private" for n in walk_program(root))


def test_same_runtime_index():
  @sc.function
  def step(carry: Annotated[sc.VectorXd, 8], pivot: Annotated[sc.DenseTensor, sc.TensorType((), sc.dtypes.int64)]):
    return sc.scatter(carry, pivot, sc.gather(carry, pivot).floor() + 1, combine="set")

  @sc.function
  def run(initial: Annotated[sc.VectorXd, 8], pivot: sc.Scalar64):
    result, _ = sc.scan(step, initial, (sc.broadcast(pivot.cast(sc.dtypes.int64)),), length=3)
    return result.with_lowering("block")

  expected = np.arange(8.0) + 0.5
  expected[4] = 7
  np.testing.assert_array_equal(run(np.arange(8.0) + 0.5, np.array(4.0)), expected)
  assert loop_carry_storage(run) == [[8]]
  root = _lowered_main(run)
  (loop,) = _carried_loops(root)
  scratch = {n.attrs["name"] for n in walk_program(root) if n.op == ProgramOp.BUFFER and n.attrs["address_space"] == "private"}
  assert not any(n.op == ProgramOp.STORE and n.args[0].attrs["buffer"] in scratch for n in walk_program(loop))


def test_disjoint_later_read():
  @sc.function
  def step(carry: Annotated[sc.VectorXd, 8], j: Annotated[sc.DenseTensor, sc.TensorType((), sc.dtypes.int64)]):
    first = sc.scatter(carry, j, sc.gather(carry, j) + 1, combine="set")
    return sc.scatter(first, j + 4, sc.gather(carry, j + 4) + 2, combine="set")

  fn = _loop(step, 8, index=True)
  expected = np.arange(8.0)
  expected[:3] += 1
  expected[4:7] += 2
  np.testing.assert_array_equal(fn(np.arange(8.0)), expected)
  assert loop_carry_storage(fn) == [[8]]


def test_an_overlapping_later_gather_reads_before_the_update():
  @sc.function
  def step(carry: sc.Vector4d, j: Annotated[sc.DenseTensor, sc.TensorType((), sc.dtypes.int64)]):
    first = sc.scatter(carry, j, sc.const(10.0), combine="set")
    return sc.scatter(first, j + 1, sc.gather(carry, j) + 1, combine="set")

  assert loop_carry_storage(_check_steps(step, 4, index=True)) == [[4]]


def test_unknown_runtime_index_keeps_separate_carry_slots():
  @sc.function
  def step(carry: Annotated[sc.VectorXd, 600], pivot: Annotated[sc.DenseTensor, sc.TensorType((), sc.dtypes.int64)]):
    first = sc.scatter(carry, pivot, sc.gather(carry, pivot) + 1, combine="set")
    return sc.scatter(first, [599], sc.gather(carry, [0]) + 2, combine="set")

  @sc.function
  def run(initial: Annotated[sc.VectorXd, 600], pivot: sc.Scalar64):
    result, _ = sc.scan(step, initial, (sc.broadcast(pivot.cast(sc.dtypes.int64)),), length=3)
    return result.with_lowering("block")

  initial = np.arange(600.0)
  for pivot in (0, 1):
    expected = initial.copy()
    for _ in range(3):
      old_head = expected[0]
      expected[pivot] += 1
      expected[-1] = old_head + 2
    np.testing.assert_array_equal(run(initial, np.array(float(pivot))), expected)
  (storage,) = loop_carry_storage(run)
  assert 1200 in storage


@pytest.mark.parametrize(("length", "reverse"), [(0, False), (1, True), (5, True)])
def test_lengths_and_reverse_preserve_input(length, reverse):
  @sc.function
  def step(carry: Annotated[sc.VectorXd, 8], j: Annotated[sc.DenseTensor, sc.TensorType((), sc.dtypes.int64)]):
    return sc.scatter(carry, j, sc.gather(carry, j) + 1, combine="set")

  fn = _loop(step, 8, length=length, index=True, reverse=reverse)
  initial = np.arange(8.0)
  expected = initial.copy()
  expected[:length] += 1
  np.testing.assert_array_equal(fn(initial), expected)
  np.testing.assert_array_equal(initial, np.arange(8.0))
  assert loop_carry_storage(fn) == ([[8]] if length else [])


def test_repeated_same_indices_materialize_before_writing():
  @sc.function
  def step(carry: sc.Vector4d):
    return sc.scatter(carry, [1, 1], sc.gather(carry, [1, 1]) + 1, combine="add")

  fn = _loop(step, 4)
  expected = np.arange(4.0)
  for _ in range(3):
    np.add.at(expected, [1, 1], expected[[1, 1]] + 1)
  np.testing.assert_array_equal(fn(np.arange(4.0)), expected)
  assert loop_carry_storage(fn) == [[4]]


def test_returning_the_old_carry_stacks_it_before_the_update():
  @sc.function
  def step(carry: sc.Vector4d):
    return sc.scatter(carry, [0], [5.0], combine="set"), carry

  @sc.function
  def run(initial: sc.Vector4d):
    final, (history,) = sc.scan(step, initial, length=3)
    return final.block(), history.block()

  initial = np.arange(4.0)
  updated = np.array([5.0, 1.0, 2.0, 3.0])
  final, history = run(initial)
  np.testing.assert_array_equal(final, updated)
  np.testing.assert_array_equal(history, [initial, updated, updated])
  assert loop_carry_storage(run) == [[4, 4]]
  assert loop_carry_storage(_loop(step, 4)) == [[4]]


@pytest.mark.parametrize("source", ["direct", "reshape", "slice"])
def test_update_source_alias_keeps_large_carry_slots_separate(source):
  def step_of(size):
    @sc.function
    def step(carry: Annotated[sc.VectorXd, size]):
      values = carry if source == "direct" else carry.reshape((2, size // 2)).reshape((size,)) if source == "reshape" else carry[:-1]
      places = [*range(1, size), 0]
      return sc.scatter(carry, places if source != "slice" else places[:-1], values, combine="set")

    return step

  assert loop_carry_storage(_check_steps(step_of(4), 4)) == [[4, 4]]
  (storage,) = loop_carry_storage(_check_steps(step_of(600), 600))
  assert 1200 in storage


def test_alias_created_before_update_is_read_after_it():
  def step_of(size):
    @sc.function
    def step(carry: Annotated[sc.VectorXd, size]):
      old = carry[: size // 2]
      first = sc.scatter(carry, [0], sc.gather(carry, [2]), combine="set")
      return sc.scatter(first, [*range(size // 2, size)], old + 1, combine="set")

    return step

  assert loop_carry_storage(_check_steps(step_of(4), 4)) == [[4, 4]]
  (storage,) = loop_carry_storage(_check_steps(step_of(600), 600))
  assert 1200 in storage


def test_scatter_reuses_a_dead_private_base():
  @sc.function
  def run(x: Annotated[sc.VectorXd, 8]):
    base = x + 1
    return sc.scatter(base, [2, 4], sc.gather(base, [0, 1]) + 2, combine="set")

  expected = np.arange(8.0) + 1
  expected[[2, 4]] = expected[[0, 1]] + 2
  np.testing.assert_array_equal(run(np.arange(8.0)), expected)
  source = render_c_source(run)
  assert "zero_" not in source


def test_scatter_keeps_a_live_private_base():
  @sc.function
  def run(x: sc.Vector4d):
    base = x + 1
    updated = sc.scatter(base, [0], [20.0], combine="set")
    return updated, base

  got = run(np.arange(4.0))
  np.testing.assert_array_equal(got[0], [20, 2, 3, 4])
  np.testing.assert_array_equal(got[1], [1, 2, 3, 4])


def test_inplace_helper_name_does_not_collide_with_user_function():
  @sc.function("step")
  def step(carry: sc.Vector4d):
    return sc.scatter(carry, [0], sc.gather(carry, [0]) + 1, combine="set")

  @sc.function("step_inplace")
  def other(x: sc.Vector4d):
    return x * 3

  @sc.function
  def run(initial: sc.Vector4d):
    result, _ = sc.scan(step, initial, length=3)
    return other(result.block())

  np.testing.assert_array_equal(run(np.arange(4.0)), [9, 3, 6, 9])
  assert loop_carry_storage(run) == [[4]]
  program = lower_function(run)
  names = [proc.attrs["name"] for proc in program.args]
  assert "step_inplace" in names
  assert len(names) == len(set(names))


def test_floor_regression_numpy_result():
  @sc.function
  def step(carry: sc.Vector3d):
    first = sc.scatter(carry, [0], sc.gather(carry, [1]), combine="set")
    return sc.scatter(first, [0], sc.gather(carry.floor(), [0]) + 0.5, combine="set")

  initial = np.array([1.5, 2.5, 3.5])
  expected = initial.copy()
  expected[0] = initial[1]
  expected[0] = np.floor(initial[0]) + 0.5
  run = _loop(step, 3, length=1)
  np.testing.assert_array_equal(run(initial), expected)
  assert loop_carry_storage(run) == [[3]]


def test_same_index_matrix_broadcast():
  @sc.function
  def step(carry: Annotated[sc.MatrixXd, (2, 4)]):
    return sc.scatter(carry, [0, 2], sc.gather(carry, [0, 2], axis=1) + sc.const([[1.0], [2.0]]), axis=1, combine="set")

  fn = _loop(step, (2, 4))
  expected = np.arange(8.0).reshape(2, 4)
  for _ in range(3):
    expected[:, [0, 2]] += [[1], [2]]
  np.testing.assert_array_equal(fn(np.arange(8.0).reshape(2, 4)), expected)
  assert loop_carry_storage(fn) == [[8]]


def test_disjoint_runtime_axis_indices():
  @sc.function
  def step(carry: Annotated[sc.MatrixXd, (2, 8)], j: Annotated[sc.DenseTensor, sc.TensorType((), sc.dtypes.int64)]):
    first = sc.scatter(carry, j, sc.gather(carry, j, axis=1) + 1, axis=1, combine="set")
    return sc.scatter(first, j + 4, sc.gather(carry, j + 4, axis=1) + 2, axis=1, combine="set")

  fn = _loop(step, (2, 8), index=True)
  expected = np.arange(16.0).reshape(2, 8)
  expected[:, :3] += 1
  expected[:, 4:7] += 2
  np.testing.assert_array_equal(fn(np.arange(16.0).reshape(2, 8)), expected)
  assert loop_carry_storage(fn) == [[16]]


def test_unchanged_carry_needs_no_step_copy():
  @sc.function
  def step(carry: Annotated[sc.VectorXd, 8]):
    return carry

  fn = _loop(step, 8)
  np.testing.assert_array_equal(fn(np.arange(8.0)), np.arange(8.0))
  root = main_proc(lower_function(fn))
  (loop,) = _carried_loops(root)
  assert not any(node.op == ProgramOp.STORE for node in walk_program(loop))
  assert not any(node.op == ProgramOp.BUFFER and node.attrs["address_space"] == "private" for node in walk_program(root))


def test_reused_buffer_drops_old_zero_support():
  @sc.function
  def step(x: sc.Vector4d):
    base = x * sc.const([0.0, 1.0, 0.0, 1.0])
    return sc.scatter(base, [0], [5.0], combine="set")

  @sc.function
  def run(x: sc.Vector4d):
    return step(x)

  np.testing.assert_array_equal(run(np.arange(4.0)), [5, 1, 0, 3])


def test_a_float_index_is_read_before_the_update():
  @sc.function
  def step(carry: sc.Vector3d, j: Annotated[sc.DenseTensor, sc.TensorType((), sc.dtypes.int64)]):
    first = sc.scatter(carry, [0], sc.gather(carry, [0]) + 1, combine="set")
    read_index = ((j.cast(sc.dtypes.float64) / 13).exp() <= 3.6976308645666602).cast(sc.dtypes.int64)
    return sc.scatter(first, [2], sc.gather(carry, read_index), combine="set")

  @sc.function("float_index_automatic")
  def automatic(initial: sc.Vector3d):
    return sc.scan(step, initial, length=18, index=True)[0]

  initial = np.array([1.0, 2.0, 3.0])
  expected = initial.copy()
  for j in range(18):
    value = expected[int(math.exp(j / 13) <= 3.6976308645666602)]
    expected[0] += 1
    expected[2] = value
  np.testing.assert_array_equal(automatic(initial), expected)
  rolled = _loop(step, 3, length=18, index=True)
  np.testing.assert_array_equal(rolled(initial), expected)
  assert loop_carry_storage(rolled) == [[3]]


def test_batched_integer_indices_remain_provable():
  @sc.function
  def step(carry: Annotated[sc.VectorXd, 8], j: Annotated[sc.DenseTensor, sc.TensorType((), sc.dtypes.int64)]):
    index = sc.where(j < 3, j, j % 3)
    first = sc.scatter(carry, index, sc.gather(carry, index) + 1, combine="set")
    return sc.scatter(first, index + 4, sc.gather(carry, index + 4) + 2, combine="set")

  fn = _loop(step, 8, length=6, index=True)
  expected = np.arange(8.0)
  expected[:3] += 2
  expected[4:7] += 4
  np.testing.assert_array_equal(fn(np.arange(8.0)), expected)
  assert loop_carry_storage(fn) == [[8]]


def test_large_integer_index_constants_remain_exact():
  @sc.function
  def step(carry: sc.Vector3d, j: Annotated[sc.DenseTensor, sc.TensorType((), sc.dtypes.int64)]):
    first = sc.scatter(carry, [0], sc.gather(carry, [0]) + 1, combine="set")
    read_index = (sc.const(np.int64(9007199254740992)) < j + np.int64(9007199254740993)).cast(sc.dtypes.int64)
    return sc.scatter(first, [2], sc.gather(carry, read_index), combine="set")

  @sc.function("integer_constant_automatic")
  def automatic(initial: sc.Vector3d):
    return sc.scan(step, initial, length=1, index=True)[0].with_lowering("block")

  initial = np.array([1.0, 2.0, 3.0])
  np.testing.assert_array_equal(automatic(initial), [2, 2, 2])
  assert loop_carry_storage(automatic) == [[3]]


def test_print_alias_reads_the_entering_carry():
  @sc.function
  def step(carry: sc.Vector3d):
    printed = sc.print("c={}", carry)
    first = sc.scatter(carry, [0], sc.gather(printed, [2]), combine="set")
    return sc.scatter(first, [1], sc.gather(printed, [0]), combine="set")

  @sc.function
  def automatic(initial: sc.Vector3d):
    return sc.scan(step, initial, length=1)[0]

  np.testing.assert_array_equal(automatic(np.array([1.0, 2.0, 3.0])), [3, 1, 3])
  rolled = _loop(step, 3, length=1)
  np.testing.assert_array_equal(rolled(np.array([1.0, 2.0, 3.0])), [3, 1, 3])
  assert loop_carry_storage(rolled) == [[3, 3]]


def test_print_alias_stacks_the_entering_carry():
  @sc.function
  def step(carry: sc.Vector3d):
    printed = sc.print("{}", carry)
    return sc.scatter(carry, [0], sc.gather(printed, [1]), combine="set"), printed

  @sc.function
  def automatic(initial: sc.Vector3d):
    return sc.scan(step, initial, length=1)

  final, (stacked,) = automatic(np.array([1.0, 2.0, 3.0]))
  np.testing.assert_array_equal(final, [2, 2, 3])
  np.testing.assert_array_equal(stacked, [[1, 2, 3]])
  assert loop_carry_storage(automatic) == [[3]]  # the entering carry is stacked before the step overwrites it


def test_inout_carry_is_not_hoisted():
  @sc.function
  def accumulate(carry: sc.Vector4d, x: sc.Vector2d):
    return sc.scatter(carry, [0, 1], sc.gather(carry, [0, 1]) + x, combine="set")

  @sc.function
  def run(initial: sc.Vector4d, xs: Annotated[sc.MatrixXd, (3, 2)]):
    return sc.scan(accumulate, initial, (xs,), length=3)[0].with_lowering("block")

  initial, xs = np.arange(4.0), np.arange(6.0).reshape(3, 2)
  expected = initial.copy()
  expected[:2] += xs.sum(axis=0)
  np.testing.assert_array_equal(run(initial, xs), expected)
  assert loop_carry_storage(run) == [[4]]


def test_disjointness_keeps_steps_separate():
  @sc.function
  def step(carry: sc.Vector3d, j: Annotated[sc.DenseTensor, sc.TensorType((), sc.dtypes.int64)]):
    index = j % 2
    first = sc.scatter(carry, index, sc.gather(carry, index) + 1, combine="set")
    return sc.scatter(first, [2], sc.gather(carry, 1 - index).reshape((1,)), combine="set")

  fn = _loop(step, 3, length=6, index=True)
  expected = np.arange(3.0)
  for j in range(6):
    old = expected.copy()
    expected[j % 2] += 1
    expected[2] = old[1 - j % 2]
  np.testing.assert_array_equal(fn(np.arange(3.0)), expected)
  assert loop_carry_storage(fn) == [[3]]


def test_a_used_trajectory_preserves_the_entering_carry():
  from scaly.function.concrete import ConcreteFunction
  from scaly.function.model import as_concrete
  from scaly.function.sugar import _loop_node

  @sc.function
  def step(carry: sc.Vector3d):
    return sc.scatter(carry, [0], [2.0], combine="set")

  initial = sc.sym("initial", 3)
  attrs = {"n_carry": 1, "length": 2, "starts": (), "strides": (), "index": False, "reverse": False}
  callee = as_concrete(step)
  final = _loop_node(callee, None, (initial,), attrs, 0).block()
  trajectory = _loop_node(callee, None, (initial,), attrs, 2).block()
  run = ConcreteFunction._from_exprs("saved_trajectory", [initial], [final, trajectory], ["initial"], ["final", "trajectory"])
  initial_value = np.array([3.0, 4.0, 5.0])
  expected = initial_value.copy()
  history = []
  for _ in range(2):
    history.append(expected.copy())
    expected[0] = 2.0
  got, saved = run(initial_value)
  np.testing.assert_array_equal(got, expected)
  np.testing.assert_array_equal(saved, np.concatenate(history))
  assert loop_carry_storage(run) == [[9]]


@pytest.mark.parametrize("hint", ["auto", "block"])
def test_static_unroll_matches_rolled_in_place(hint):
  @sc.function
  def step(carry: sc.Vector4d, j: Annotated[sc.DenseTensor, sc.TensorType((), sc.dtypes.int64)]):
    return sc.scatter(carry, j, sc.gather(carry, j) + 2, combine="set")

  @sc.function(f"carry_unroll_{hint}")
  def run(initial: sc.Vector4d):
    final, _ = sc.scan(step, initial, length=4, index=True)
    return final.with_lowering(hint)

  initial = np.arange(4.0)
  np.testing.assert_array_equal(run(initial), initial + 2)
  program = lower_function(run)
  carried = any(node.op == ProgramOp.RANGE and node.attrs.get("carried") for node in walk_program(program))
  assert carried == (hint == "block")
  assert loop_carry_storage(run) == ([[4]] if hint == "block" else [])


def test_a_scalar_hinted_loop_reads_the_entering_carry():
  @sc.function
  def step(carry: sc.Vector3d):
    printed = sc.print("{}", carry)
    first = sc.scatter(carry, [0], sc.gather(printed, [2]), combine="set")
    return sc.scatter(first, [1], sc.gather(printed, [0]), combine="set")

  @sc.function
  def run(initial: sc.Vector3d):
    final, _ = sc.scan(step, initial, length=2)
    return final.with_lowering("scalar")

  np.testing.assert_array_equal(run(np.array([1.0, 2.0, 3.0])), [3, 3, 3])
  assert loop_carry_storage(run) == [[3, 3]]


def test_dynamic_index_keeps_an_in_place_loop_rolled():
  @sc.function
  def step(carry: sc.Vector4d, pivot: Annotated[sc.DenseTensor, sc.TensorType((), sc.dtypes.int64)]):
    return sc.scatter(carry, pivot, sc.gather(carry, pivot) + 1, combine="set")

  @sc.function
  def run(initial: sc.Vector4d, pivot: sc.Scalar64):
    return sc.scan(step, initial, (sc.broadcast(pivot.cast(sc.dtypes.int64)),), length=3)[0]

  np.testing.assert_array_equal(run(np.arange(4.0), np.array(2.0)), [0, 1, 5, 3])
  assert loop_carry_storage(run) == [[4]]


# A carry threaded through an inner loop, as a left-looking factorization threads its work column:
# the inner loop proves its own carry in place, so the outer body's carry runs in the same buffer.

_INDEX = sc.TensorType((), sc.dtypes.int64)


@sc.function
def _bump(v: Annotated[sc.VectorXd, 8], t: Annotated[sc.Expr[np.ndarray], _INDEX], j: Annotated[sc.Expr[np.ndarray], _INDEX]):
  return sc.scatter(v, t + j, sc.gather(v, t + j) + 1.0, combine="set")


def _threaded(after):
  """``v[j:2j] += 1`` by an inner loop of run-time trip count ``j``, then ``after(old, new, j)``."""

  @sc.function
  def step(v: Annotated[sc.VectorXd, 8], j: Annotated[sc.Expr[np.ndarray], _INDEX]):
    bumped, _ = sc.scan(_bump, v, (sc.broadcast(j),), length=4, trip=j, index=True)
    return after(v, bumped, j)

  return _loop(step, 8, length=4, index=True)


def _threaded_reference(after) -> np.ndarray:
  v = np.arange(8.0)
  for j in range(4):
    bumped = v.copy()
    bumped[j : 2 * j] += 1
    v = after(v, bumped, j)
  return v


def test_inner_loop_threads_the_carry_in_place():
  def after(old, new, j):
    pivot = sc.gather(new, j)  # a run-time read of the new version, stored before the update
    return sc.scatter(new, j, pivot * 2.0, combine="set")

  def reference(old, new, j):
    new[j] *= 2.0
    return new

  fn = _threaded(after)
  np.testing.assert_array_equal(fn(np.arange(8.0)), _threaded_reference(reference))
  root = main_proc(lower_function(fn))
  outer, inner = _carried_loops(root)
  assert inner in walk_program(outer)
  assert not any(
    node.op == ProgramOp.BUFFER and node.attrs.get("address_space") == "private" and node.attrs["shape"] == (8,) for node in walk_program(root)
  )
  carry = root.args[root.attrs["input_count"]].attrs["name"]
  assert any(n.op == ProgramOp.LOAD and n.args[0].attrs["buffer"] == carry for n in walk_program(inner))
  (destination,) = [n.args[0] for n in walk_program(inner) if n.op == ProgramOp.STORE and n.args[0].attrs["buffer"] == carry]
  assert destination.dtype.is_floating


def test_an_old_carry_read_after_the_inner_loop_keeps_its_value():
  def after(old, new, j):
    return sc.scatter(new, j, sc.gather(old, j + 4) * 2.0, combine="set")  # reads the old version afterwards

  def reference(old, new, j):
    new[j] = old[j + 4] * 2.0
    return new

  fn = _threaded(after)
  np.testing.assert_array_equal(fn(np.arange(8.0)), _threaded_reference(reference))
  assert loop_carry_storage(fn) == [[8], [8]]


@sc.function
def _bump_at(v: sc.Vector4d, i: Annotated[sc.Expr[np.ndarray], _INDEX]):
  return sc.scatter(v, i, sc.gather(v, i) + 1.0, combine="set")


def test_a_hinted_copy_of_the_inner_result_keeps_the_update():
  """``updated.block()`` is the same loop result as ``updated`` under another node: lowering may give
  it the buffer, so the enclosing carry must not count on the loop writing its own."""

  @sc.function
  def step(v: sc.Vector4d, trip: Annotated[sc.Expr[np.ndarray], _INDEX]):
    updated, _ = sc.scan(_bump_at, v, length=4, trip=trip, index=True)
    return updated, updated.block().sum()

  @sc.function
  def run(v: sc.Vector4d, trip: Annotated[sc.Expr[np.ndarray], _INDEX]):
    return sc.scan(step, v, (sc.broadcast(trip),), length=2)

  carry, (sums,) = run(np.array([0.0, 1.0, 2.0, 3.0]), np.array(3, dtype=np.int64))
  np.testing.assert_array_equal(carry, [2.0, 3.0, 4.0, 3.0])
  np.testing.assert_array_equal(sums, [9.0, 12.0])


def test_a_hinted_copy_read_after_a_later_loop_keeps_the_old_value():
  """A read of ``middle.block()`` after the second loop reads ``middle``, which that loop must not overwrite."""

  @sc.function
  def step(s: sc.Scalar64, v: sc.Vector4d, trip: Annotated[sc.Expr[np.ndarray], _INDEX]):
    middle, _ = sc.scan(_bump_at, v, length=4, trip=trip, index=True)
    hinted = middle.block()
    before = sc.gather(hinted, trip - 1)
    final, _ = sc.scan(_bump_at, middle, length=4, trip=trip + (before > 0).cast(sc.dtypes.int64) - 1, index=True)
    return before, final, hinted.sum()

  @sc.function
  def run(v: sc.Vector4d, trip: Annotated[sc.Expr[np.ndarray], _INDEX]):
    return sc.scan(step, (sc.const(0.0), v), (sc.broadcast(trip),), length=2)

  (_, carry), (sums,) = run(np.array([0.0, 1.0, 2.0, 3.0]), np.array(3, dtype=np.int64))
  np.testing.assert_array_equal(carry, [4.0, 5.0, 6.0, 3.0])
  np.testing.assert_array_equal(sums, [9.0, 15.0])
