"""Mapped stages share scalar values, align through input offsets, and keep memory ordering."""

from typing import Annotated
from scaly.ir.expr import _scatter_zero

import numpy as np
import pytest

from scaly.function.concrete import ConcreteFunction
from scaly.function.sugar import _mapped_call
import scaly as sc
from scaly.ir.program import ProgramOp
from scaly.passes.range import lower_function, main_proc, symbolic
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


@pytest.mark.xfail(strict=True, reason="#619: the selected stage entries go straight to the packed output")
@pytest.mark.parametrize("length", [4, 31])
def test_transpose_gather_discards_unused_scalar_outputs(length):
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


@pytest.mark.xfail(strict=True, reason="#619: packing keeps independent entries beside the mapped stage writes")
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
  _assert_fused(prog)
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


@pytest.mark.xfail(strict=True, reason="#619: the second map reads each stage directly from the first")
def test_chained_mapped_stages_share_their_scalar_values():
  x = sc.sym("x", 2)
  first = _function("range_first", [x], [x.sin()])
  second = _function("range_second", [x], [x * x + 2])
  z = sc.sym("z", 14)
  mapped = _mapped_call(first, 7, [(z, 0, 2)])
  result = _mapped_call(second, 7, [(mapped, 0, 2)])
  fn = _function("range_chained", [z], [result])
  _assert_fused(lower_function(fn))
  data = np.linspace(-1.3, 0.7, 14)
  np.testing.assert_allclose(fn(data), np.sin(data) ** 2 + 2)


@pytest.mark.xfail(strict=True, reason="#619: stage windows are aligned and the boundary stage peeled")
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


@pytest.mark.xfail(strict=True, reason="#619: each stage writes only the entries the lower triangle keeps")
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
  assert sum(n.op in {ProgramOp.STORE, ProgramOp.STORE_PAIR} for n in walk_program(main_proc(prog))) <= max_stores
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


@pytest.mark.xfail(strict=True, reason="#619: consumer stage ranges align with the producer's")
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
