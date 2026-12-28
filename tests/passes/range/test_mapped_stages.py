"""Mapped stages share scalar values, align through input offsets, and keep memory ordering."""

from typing import Annotated
from scaly.ir.expr import _scatter_zero

import numpy as np
import pytest

from scaly.function.concrete import ConcreteFunction
from scaly.function.sugar import _mapped_call
import scaly as sc
from scaly.ir.program import ProgramOp
from scaly.ir.range import RangeOp, toposort
from scaly.passes.range import ScheduleTarget, lower_function, main_proc, symbolic
from scaly.ir.program import walk_program
from tests.passes.range.counting import executed


def _function(name, inputs, outputs):
  return ConcreteFunction._from_exprs(name, inputs, outputs, [x.name for x in inputs], [f"out{i}" for i in range(len(outputs))])


def _body(proc):
  return proc.args[proc.attrs["param_count"] :]


def _assert_fused(prog):
  proc = main_proc(prog)
  assert not any(n.op == ProgramOp.CALL for n in walk_program(proc))
  assert not any(n.op == ProgramOp.BUFFER and n.attrs.get("address_space") == "private" for n in _body(proc))
  assert proc.attrs["sz_w"] == 0
  assert all(n.args[0].attrs.get("mapped") for n in _body(proc) if n.op == ProgramOp.FOR)


def test_transpose_gather_discards_unused_scalar_outputs():
  length = 31
  x = sc.sym("x", 2)
  stage = _function("range_stage", [x], [sc.stack([x[0].sin() + x[1] ** 2, x[0].cos(), x[1].exp(), x[0] * x[1]])])
  z = sc.sym("z", 2 * length + 3)
  mapped = _mapped_call(stage, length, [(z, 1, 2)])
  moved = mapped.reshape((length, 2, 2)).transpose((1, 0, 2)).reshape((4 * length,))
  selected = sc.gather(moved, np.arange(2 * length))
  fn = _function("range_selected", [z], [selected])
  prog = lower_function(fn)
  _assert_fused(prog)
  assert not any(n.op == ProgramOp.EXP for n in walk_program(prog))
  data = np.linspace(-0.8, 0.9, z.size)
  stage_data = data[1 : 1 + 2 * length].reshape(length, 2)
  expected = np.stack([np.sin(stage_data[:, 0]) + stage_data[:, 1] ** 2, np.cos(stage_data[:, 0])], axis=1).reshape(-1)
  np.testing.assert_allclose(fn(data), expected, rtol=1e-14, atol=1e-14)


def test_an_entry_that_depends_on_no_stage_does_not_keep_the_stages_whole():
  """A terminal cost's Hessian entries sit beside the stage blocks and read no stage. They are stored
  once beside the fused range, which still computes only the stage values the output reads."""
  x = sc.sym("x", 2)
  stage = _function("range_terminal_stage", [x], [sc.stack([x[0].sin() + x[1] ** 2, x[0].cos(), x[1].exp(), x[0] * x[1]])])
  z = sc.sym("z", 11)
  mapped = _mapped_call(stage, 4, [(z, 1, 2)])
  selected = sc.gather(mapped.reshape((4, 2, 2)).transpose((1, 0, 2)).reshape((16,)), np.arange(8))
  fn = _function("range_terminal", [z], [_scatter_zero(selected, np.arange(8), (10,)) + _scatter_zero(z[-2:] * z[-1], np.array([8, 9]), (10,))])
  prog = lower_function(fn)
  body = _body(main_proc(prog))
  assert not any(n.op == ProgramOp.CALL for n in walk_program(prog))
  assert not any(n.op == ProgramOp.BUFFER and n.attrs.get("address_space") == "private" for n in body)
  assert main_proc(prog).attrs["sz_w"] == 0
  assert [n.args[0].attrs.get("mapped", False) for n in body if n.op == ProgramOp.FOR] == [True, False]
  assert not any(n.op == ProgramOp.EXP for n in walk_program(prog))
  data = np.linspace(-0.8, 0.9, 11)
  stages = data[1:9].reshape(4, 2)
  expected = np.stack([np.sin(stages[:, 0]) + stages[:, 1] ** 2, np.cos(stages[:, 0])], axis=1).reshape(-1)
  np.testing.assert_allclose(fn(data), np.concatenate([expected, data[-2:] * data[-1]]), rtol=1e-14, atol=1e-14)


def test_shared_consumers_schedule_expensive_scalar_once():
  x = sc.sym("x", 1)
  stage = _function("range_shared_stage", [x], [x.sin()])
  z = sc.sym("z", 12)
  mapped = _mapped_call(stage, 12, [(z, 0, 1)])
  fn = _function("range_shared", [z], [mapped + mapped * mapped, mapped * 3])
  prog = lower_function(fn)
  _assert_fused(prog)
  proc = main_proc(prog)
  assert sum(n.op == ProgramOp.SIN for n in walk_program(proc)) == 1
  data = np.linspace(-1, 1, 12)
  expected = np.sin(data)
  first, second = fn(data)
  np.testing.assert_allclose(first, expected + expected * expected)
  np.testing.assert_allclose(second, expected * 3)


def test_shifted_ranges_align_through_input_offsets():
  x = sc.sym("x", 2)
  first = _function("range_offset_first", [x], [x.sin()])
  second = _function("range_offset_second", [x], [x * x])
  z = sc.sym("z", 14)
  a = _mapped_call(first, 7, [(z, 0, 2)])
  b = _mapped_call(second, 6, [(z, 2, 2)])
  out = a + _scatter_zero(b, np.arange(2, 14), (14,))
  fn = _function("range_offsets", [z], [out])
  _assert_fused(lower_function(fn))
  data = np.linspace(-0.9, 0.8, 14)
  expected = np.sin(data)
  expected[2:] += data[2:] ** 2
  np.testing.assert_allclose(fn(data), expected)


def test_cross_stage_consumer_keeps_materialized_producer():
  x = sc.sym("x", 1)
  stage = _function("range_divergent_stage", [x], [x.sin()])
  z = sc.sym("z", 9)
  mapped = _mapped_call(stage, 9, [(z, 0, 1)])
  fn = _function("range_divergent", [z], [mapped[:-1] + mapped[1:]])
  prog = lower_function(fn)
  (scratch,) = [n for n in _body(main_proc(prog)) if n.op == ProgramOp.BUFFER and n.attrs["address_space"] == "private"]
  assert scratch.attrs["shape"] == (9,)
  assert executed(prog)[ProgramOp.SIN] == 9
  data = np.linspace(-0.5, 1.2, 9)
  np.testing.assert_allclose(fn(data), np.sin(data[:-1]) + np.sin(data[1:]))


def test_shifted_maps_share_the_work_of_their_overlapping_input():
  length = 40
  row = sc.sym("row", 3)
  stage = _function("overlap_energy", [row], [row * row.sum()])
  x = sc.sym("x", (length, 3))
  shared = sc.vmap(stage, length)(x).sin()
  first, second = (sc.vmap(stage, length - 1)(part) for part in (shared[:-1], shared[1:]))
  fn = _function("shared_shifted_input", [x], [first, second])
  assert executed(lower_function(fn))[ProgramOp.SIN] == x.size
  data = np.linspace(-0.7, 0.8, x.size).reshape(x.shape)

  def energy(values):
    return values * values.sum(axis=1, keepdims=True)

  expected = energy(np.sin(energy(data)))
  np.testing.assert_allclose(fn(data), (expected[:-1], expected[1:]))


def test_shifted_arguments_of_one_map_share_their_input():
  length = 16
  row, next_row = sc.sym("row", 3), sc.sym("next_row", 3)
  encode = _function("shift_encode", [row], [row * row.sum()])
  encode_last = _function("shift_encode_last", [row], [row * row.sum() + row.cos()])
  step = _function("shift_step", [row, next_row], [row * row.sum() - next_row])
  x = sc.sym("x", (length + 1, 3))
  shared = sc.concat([sc.vmap(encode, length)(x[:-1]).tanh(), sc.vmap(encode_last, 1)(x[-1:]).tanh()])
  fn = _function("shifted_arguments", [x], [sc.vmap(step, length)(shared[:-1], shared[1:])])
  assert executed(lower_function(fn))[ProgramOp.TANH] == x.size
  data = np.linspace(-0.7, 0.8, x.size).reshape(x.shape)
  values = data * data.sum(axis=1, keepdims=True)
  values[-1] += np.cos(data[-1])
  values = np.tanh(values)
  np.testing.assert_allclose(fn(data), values[:-1] * values[:-1].sum(axis=1, keepdims=True) - values[1:])


@pytest.mark.parametrize(("objective_size", "max_stores"), [(2, 8), (22, 3)])
def test_sparse_hessian_lower_triangle_has_only_surviving_stage_stores(objective_size, max_stores):
  x = sc.sym("x", 2)
  stage = _function("range_hess_stage", [x], [sc.stack([x[0] * x[1] + x[0].sin() + x[1] ** 3])])
  length = 11

  @sc.function("range_hess_base")
  def base(z: Annotated[sc.VectorXd, 2 * length]) -> sc.Tup[Annotated[sc.Scalar64, "f"], Annotated[sc.VectorXd, length, "g"]]:
    return sc.tup((z[:objective_size] * z[:objective_size]).sum(), sc.vmap(stage, length)(z).ravel())

  hess = base.factory("range_hess", ["z", "lam:f", "lam:g"], [sc.factory.SpHess("gamma", "z", triangle="lower")], aux={"gamma": ["f", "g"]})
  prog = lower_function(hess)
  _assert_fused(prog)
  assert sum(n.op == ProgramOp.STORE for n in walk_program(main_proc(prog))) <= max_stores
  data = np.linspace(-0.7, 1.1, 2 * length)
  multipliers = np.linspace(-0.3, 0.8, length)
  objective_weight = np.array(0.9)
  expected = np.zeros((2 * length, 2 * length))
  expected[np.arange(objective_size), np.arange(objective_size)] = 2 * objective_weight
  for k, weight in enumerate(multipliers):
    expected[2 * k : 2 * k + 2, 2 * k : 2 * k + 2] += weight * np.array([[-np.sin(data[2 * k]), 1], [1, 6 * data[2 * k + 1]]])
  np.testing.assert_allclose(hess(*(data, objective_weight, multipliers)).toarray(), np.tril(expected), rtol=1e-13, atol=1e-14)


def test_discarded_callee_outputs_do_not_materialize_reused_scratch():
  x = sc.sym("x", 2)
  stage = _function("range_multiple_outputs", [x], [x.sin(), x.exp()])
  z = sc.sym("z", 12)
  mapped = _mapped_call(stage, 6, [(z, 0, 2)], output=0)
  fn = _function("range_one_output", [z], [mapped])
  prog = lower_function(fn)
  _assert_fused(prog)
  assert not any(n.op == ProgramOp.EXP for n in walk_program(prog))
  data = np.linspace(-0.5, 1.2, 12)
  np.testing.assert_allclose(fn(data), np.sin(data))


def _stencil_gradient(length, measurement):
  x = sc.sym("x", 2)
  step = _function("stencil_step", [x], [x.sin() + x * x])
  z = sc.sym("z", (length, 2))
  residual = z[1:] - sc.vmap(step, length - 1)(z[:-1])
  cost = (residual * residual).sum()
  if measurement:
    cost = cost + (z[:, 0] * z[:, 0]).sum()
  return _function("stencil_grad", [z], [sc.gradient(cost, z)])


def test_stencil_rewrite_work_is_independent_of_stage_count(monkeypatch):
  original = symbolic.SIMPLIFY.rewrite
  counts = []
  for length in (64, 4096):
    calls = []

    def counted(*args):
      calls.append(None)
      return original(*args)

    monkeypatch.setattr(symbolic.SIMPLIFY, "rewrite", counted)
    lower_function(_stencil_gradient(length, False))
    counts.append(len(calls))
  assert counts[0] > 0
  assert counts[0] == counts[1]


@pytest.mark.parametrize("measurement", [False, True])
def test_stencil_gradient_matches_numpy(measurement):
  data = np.linspace(-0.7, 0.8, 18).reshape(9, 2)
  residual = data[1:] - (np.sin(data[:-1]) + data[:-1] ** 2)
  expected = np.zeros_like(data)
  expected[1:] += 2 * residual
  expected[:-1] -= 2 * residual * (np.cos(data[:-1]) + 2 * data[:-1])
  if measurement:
    expected[:, 0] += 2 * data[:, 0]
  np.testing.assert_allclose(_stencil_gradient(9, measurement)(data), expected)


def _maps_and_arrays(fn):
  """The number of steps of each mapped loop, and the size of each private array."""
  nodes = list(walk_program(main_proc(lower_function(fn))))
  steps = [n.args[0].args[1].attrs["value"] for n in nodes if n.op == ProgramOp.FOR and n.args[0].attrs.get("mapped")]
  return sorted(steps), [n.attrs["shape"] for n in nodes if n.op == ProgramOp.BUFFER and n.attrs.get("address_space") == "private"]


def _nine_stages():
  x = sc.sym("x", 2)
  return sc.sym("z", (9, 2)), _function("cut_sin", [x], [x.sin() * x]), _function("cut_cos", [x], [x.cos() + x])


@pytest.mark.parametrize("budget", [None, 0])
def test_a_map_is_cut_where_an_output_changes_from_one_map_to_another(budget, monkeypatch):
  if budget is not None:
    monkeypatch.setattr(ScheduleTarget, "copied_body_nodes", budget)
  z, sin, cos = _nine_stages()
  first, second = sc.vmap(sin, 9)(z), sc.vmap(cos, 5)(z[:5])
  fn = _function(f"cut_output_{budget}", [z], [sc.concat([(first[:8] * 2).ravel(), second.ravel(), (first[8:] * 3).ravel()])])
  assert _maps_and_arrays(fn) == (([5, 8], []) if budget is None else ([5, 9], [(18,)]))
  data = np.linspace(-0.7, 0.8, 18).reshape(9, 2)
  rows = np.sin(data) * data
  np.testing.assert_allclose(fn(data), np.concatenate([(rows[:8] * 2).ravel(), (np.cos(data) + data)[:5].ravel(), rows[8] * 3]))


def test_a_map_is_cut_where_another_map_reads_a_part_of_its_stages():
  z, sin, cos = _nine_stages()
  first = sc.vmap(sin, 9)(z)
  fn = _function("cut_argument", [z], [sc.concat([sc.vmap(cos, 8)(first[:8]).ravel(), (first[8:] * 3).ravel()])])
  assert _maps_and_arrays(fn) == ([8], [])
  data = np.linspace(-0.7, 0.8, 18).reshape(9, 2)
  rows = np.sin(data) * data
  np.testing.assert_allclose(fn(data), np.concatenate([(np.cos(rows) + rows)[:8].ravel(), rows[8] * 3]))


def test_a_mask_changes_nothing_of_the_same_read_outside_it():
  x = sc.sym("x", 7)
  z = sc.sym("z", (9, 7))
  rows = sc.vmap(_function("masked_stage", [x], [x.sin() * x]), 9)(z)
  mask = np.tile([True, False, True, True, False, True, False], (9, 1))
  fn = _function("masked", [z], [sc.where(sc.const(mask), rows * 3, 0.0) + rows])
  data = np.linspace(-0.7, 0.8, 63).reshape(9, 7)
  np.testing.assert_allclose(fn(data), np.sin(data) * data * np.where(mask, 4, 1))


def test_a_mask_that_states_where_a_value_is_zero_stays_once_it_hides_others():
  """The Hessian of one stage is diagonal, and its zeros are not read."""
  x, z, v = sc.sym("x", 3), sc.sym("z", 3), sc.sym("v", 3)
  w = sc.sym("w", 12)
  rows = sc.vmap(_function("shared_argument", [x], [x.sin()]), 4)(sc.broadcast(z)).ravel()
  fn = _function("hessian_times_vector", [z, w, v], [sc.hessian((w * rows * rows).sum(), z) @ v])
  at, weights, along = np.array([0.3, -0.7, 1.1]), np.arange(1.0, 13.0), np.array([1.0, -2.0, 0.5])
  np.testing.assert_allclose(fn(at, weights, along), 2 * np.cos(2 * at) * weights.reshape(4, 3).sum(axis=0) * along)


def test_masked_entries_added_into_one_place_all_count():
  x, z, places = sc.sym("x", 2), sc.sym("z", (4, 2)), sc.sym("places", 8, dtype="int64")
  mask = np.tile([True, False], (4, 1))
  entries = sc.where(sc.const(mask), sc.vmap(_function("added_stage", [x], [x.sin()]), 4)(z), 0.0).ravel()
  fn = _function("masked_scatter", [z, places], [sc.scatter(sc.const(np.array([10.0, 20.0])), places, entries, mode="fill")])
  data = np.arange(1.0, 9.0).reshape(4, 2) / 8
  np.testing.assert_allclose(fn(data, np.array([9, 0, 0, 0, 0, 0, 0, 0])), [10 + np.sin(data[1:, 0]).sum(), 20])  # 9 is outside


def test_what_a_mask_leaves_out_still_has_a_place_in_the_map():
  z = sc.sym("z", (9, 4))
  x = sc.sym("x", 4)
  rows = sc.vmap(_function("reversed_stage", [x], [x.sin() * x]), 9)(z)[::-1].reshape((9, 2, 2))
  mask = np.tile([[True, False], [False, False]], (9, 1, 1))
  fn = _function("reversed", [z], [sc.where(sc.const(mask), rows, 0.0)])
  states = {}
  lower_function(fn, observe_range=states.__setitem__)
  reads = [n for n in toposort(states["stages"]) if n.op == RangeOp.INDEX and n.args[0].op == RangeOp.CALL]
  assert reads
  for n in reads:
    ((at,), size) = symbolic.tabulate((n.args[1],), *symbolic.box_of((n.args[1],))), n.args[0].attrs["size"]
    assert 0 <= at.min() <= at.max() < size


def test_a_map_whose_steps_are_read_one_by_one_stays_whole():
  z, sin, _ = _nine_stages()
  rows = sc.vmap(sin, 9)(z)
  assert _maps_and_arrays(_function("cut_single", [z], [sc.concat([rows[0] * 2, rows[4] + 1, rows[8] * rows[8]])]))[0] == [9]


def test_a_map_joins_one_that_hands_a_part_of_its_rows_to_a_call():
  x = sc.sym("x", 1)
  down, up = _function("part_down", [x], [-x]), _function("part_up", [x], [x + 1])
  choice = _function("part_choice", [x], [sc.cond(x[0] > 0, (down, up), x)])
  rows = _function("part_rows", [x], [sc.concat([sc.cond(x[0] > 0, (down, up), x), 5 * x])])
  z = sc.sym("z", 4)
  fn = _function("part", [z], [_mapped_call(choice, 4, [(_mapped_call(rows, 4, [(z, 0, 1)]), 0, 2)])])
  np.testing.assert_allclose(fn(np.array([-3.0, 1.0, -2.0, 2.0])), [4.0, 3.0, 3.0, 4.0])


def test_a_partial_row_read_in_a_map_prologue_keeps_its_producer():
  wide, narrow = sc.sym("wide", 3), sc.sym("narrow", 2)
  producer = _function("prologue_producer", [wide], [(wide.sin() * wide.exp()).block()])
  consumer = _function("prologue_consumer", [narrow], [(narrow.sin() * narrow.exp()).sum().block()])
  z = sc.sym("z", (1, 3))
  rows = sc.vmap(producer, 1)(z)
  result = sc.vmap(consumer, 1)(sc.window(rows.ravel(), 1, 0))
  fn = _function("partial_row_prologue", [z], [rows, result])
  data = np.array([[-0.7, 0.3, 0.5]])
  expected = np.sin(data) * np.exp(data)
  part = expected[:, 1:]
  actual_rows, actual_result = fn(data)
  np.testing.assert_allclose(actual_rows, expected)
  np.testing.assert_allclose(actual_result, (np.sin(part) * np.exp(part)).sum(axis=1))


def test_two_block_gathers_upstream_of_map_still_fuse():
  length = 8
  x = sc.sym("x", 2)
  step = _function("upstream_step", [x], [x.sin()])
  z = sc.sym("z", (length, 2))
  a, b = sc.sym("a", 2 * length), sc.sym("b", 2 * length)
  mapped = sc.vmap(step, length)(z)
  indices = np.repeat([0, 1], length)
  extra = (sc.gather(a, indices) + sc.gather(b, indices)).reshape((length, 2))
  result = mapped * extra
  fn = _function("upstream_values", [z, a, b], [result])
  _assert_fused(lower_function(fn))
  data = np.linspace(-0.7, 0.8, 2 * length).reshape(length, 2)
  av, bv = np.linspace(0.2, 0.6, 2 * length), np.linspace(-0.8, -0.3, 2 * length)
  expected = np.sin(data) * (av[indices] + bv[indices]).reshape(length, 2)
  np.testing.assert_allclose(fn(data, av, bv), expected)


def test_signed_zero_constants_preserve_atan2_quadrants():
  a = sc.sym("a", 1)
  stage = _function("zero_stage", [a], [a])
  x = sc.sym("x", 5)
  zeros = np.array([0.0, -0.0, 0.0, -0.0, 0.0])
  result = sc.const(zeros).atan2(sc.vmap(stage, 5)(x).ravel())
  fn = _function("signed_zero", [x], [result])
  data = -np.ones(5)
  np.testing.assert_allclose(fn(data), np.arctan2(zeros, data))


def test_a_store_that_reads_nothing_of_a_map_stays_outside_its_loop():
  z, sin, _ = _nine_stages()
  p = sc.sym("p", (9, 2))
  nodes = walk_program(main_proc(lower_function(_function("beside", [z, p], [sc.vmap(sin, 9)(z) * 2, p.exp()]))))
  (loop,) = [n for n in nodes if n.op == ProgramOp.FOR and n.args[0].attrs.get("mapped")]
  assert not any(n.op == ProgramOp.EXP for n in walk_program(loop))
