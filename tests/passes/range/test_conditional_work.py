"""Conditional demand of range statements, checked against NumPy."""

from __future__ import annotations

from typing import Annotated

import numpy as np
import pytest

import scaly as sc
from scaly.ir.program import ProgramOp, walk_program
from tests.passes.range.test_fusion import _function, _lowered, needs_cc

_Vector = Annotated[sc.VectorXd, 16]


@sc.function
def _pair(x: _Vector):
  return sc.tup(x.sin().block(), x.cos().block())


@needs_cc
def test_the_unconditional_result_keeps_a_multi_result_call_live() -> None:
  @sc.function
  def choose(x: _Vector, flag: sc.Scalar64):
    a, b = _pair(x)
    return sc.tup((a + 2.0).block(), sc.where(flag > 0.0, b + 1.0, x).block())

  proc = _lowered(choose)
  assert any(n.op == ProgramOp.CALL for n in proc.args)
  x = np.linspace(-1.0, 1.0, 16)
  for flag in (-1.0, 1.0, np.nan):
    a, b = choose.numerical_call(x, flag)
    np.testing.assert_allclose(a, np.sin(x) + 2.0)
    np.testing.assert_allclose(b, np.cos(x) + 1.0 if flag > 0 else x)


@needs_cc
def test_two_conditional_readers_join_their_demand_with_or() -> None:
  @sc.function
  def choose(x: _Vector, left: sc.Scalar64, right: sc.Scalar64):
    a, b = _pair(x)
    return sc.tup(sc.where(left > 0.0, a + 1.0, x).block(), sc.where(right > 0.0, b + 1.0, x).block())

  proc = _lowered(choose)
  guards = [n for n in proc.args if n.op == ProgramOp.IF and any(s.op == ProgramOp.CALL for s in walk_program(n))]
  assert len(guards) == 1
  assert guards[0].args[0].op == ProgramOp.OR
  x = np.linspace(-1.0, 1.0, 16)
  for left, right in ((-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)):
    a, b = choose.numerical_call(x, left, right)
    np.testing.assert_allclose(a, np.sin(x) + 1.0 if left > 0 else x)
    np.testing.assert_allclose(b, np.cos(x) + 1.0 if right > 0 else x)


@needs_cc
def test_two_short_circuit_readers_keep_the_call_under_either_prefix() -> None:
  @sc.function
  def check(x: _Vector, left: sc.Scalar64, right: sc.Scalar64):
    a, b = _pair(x)
    return sc.tup((left > 0.0) & (a.max() < 0.8), (right > 0.0) & (b.min() > 0.0))

  proc = _lowered(check)
  (guard,) = (n for n in proc.args if n.op == ProgramOp.IF and any(s.op == ProgramOp.CALL for s in walk_program(n)))
  assert guard.args[0].op == ProgramOp.OR
  x = np.linspace(-1.0, 1.0, 16)
  for left, right in ((-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)):
    expected = left > 0 and np.sin(x).max() < 0.8, right > 0 and np.cos(x).min() > 0
    np.testing.assert_equal(check.numerical_call(x, left, right), expected)


@needs_cc
def test_invariant_choice_specializes_each_arm_and_keeps_prints(capfd) -> None:
  @sc.function
  def choose(x: _Vector, flag: sc.Scalar64):
    yes = flag > 0.0
    printed = sc.print("flag={}", flag)
    return sc.where(yes, x + sc.where(yes, printed, -2.0), x).block()

  proc = _lowered(choose)
  assert any(n.op == ProgramOp.PRINT for n in proc.args)
  assert all(n.op != ProgramOp.SELECT for n in walk_program(proc))
  x = np.linspace(-1.0, 1.0, 16)
  for flag in (-1.0, 1.0):
    np.testing.assert_allclose(choose.numerical_call(x, flag), x + flag if flag > 0 else x)
  assert capfd.readouterr().out.splitlines() == ["flag=-1", "flag=1"]


@needs_cc
def test_extremum_conjunction_short_circuits_each_loop_and_preserves_rounding() -> None:
  def check(a: sc.Expr, b: sc.Expr, limits: sc.Expr) -> sc.Expr:
    return (0.1 * a.max() < limits[0]) & (b.min() >= limits[1]) & (limits[2] > 0.0)

  fn = _function("bounded_extrema", ((4, 8), (16,), (3,)), check)
  proc = _lowered(fn)
  loops = [n for n in walk_program(proc) if n.op == ProgramOp.FOR and n.args[0].attrs.get("carried")]
  assert len(loops) == 3 and all(n.args[-1].op == ProgramOp.BREAK_IF for n in loops)
  assert any(n.op == ProgramOp.IF and any(s.op == ProgramOp.BREAK_IF for s in walk_program(n)) for n in proc.args)
  first = next(n for n in proc.args if n.op == ProgramOp.STORE)
  assert first.args[1].op == ProgramOp.LT  # the term without a loop
  a = np.full((4, 8), 0.1)
  b = np.full(16, 2.0)
  tie = 0.1 * a.max()
  following = np.nextafter(tie, np.inf)
  for changed_a, changed_b, limits in (
    (a, b, [tie, 2.0, 1.0]),
    (a, b, [following, 2.0, 1.0]),
    (a, b, [following, 2.0, 0.0]),
    (np.where(np.eye(4, 8), np.nan, a), b, [following, 2.0, 1.0]),
    (a, np.where(np.arange(16) == 15, np.nan, b), [following, 2.0, 1.0]),
    (a, b, [np.nan, 2.0, 1.0]),
  ):
    threshold, lower, enabled = limits
    expected = 0.1 * changed_a.max() < threshold and changed_b.min() >= lower and enabled > 0.0
    np.testing.assert_equal(fn((changed_a, changed_b, np.asarray(limits))), expected)


@needs_cc
def test_a_shared_extremum_and_an_opposite_comparison_keep_full_reductions() -> None:
  def check(a: sc.Expr, b: sc.Expr, limit: sc.Expr) -> sc.Expr:
    largest = a.max()
    return sc.stack([largest, sc.where(largest < limit[0], 1.0, 0.0), sc.where(b.max() > limit[0], 1.0, 0.0)])

  fn = _function("shared_extremum", ((16,), (16,), (1,)), check)
  assert all(n.op != ProgramOp.BREAK_IF for n in walk_program(_lowered(fn)))
  a, b = np.linspace(-1.0, 1.0, 16), np.linspace(-2.0, 2.0, 16)
  for threshold in (0.0, 1.0, 1.5, np.nan):
    np.testing.assert_equal(fn((a, b, np.array([threshold]))), [a.max(), a.max() < threshold, b.max() > threshold])


@needs_cc
def test_negated_maximum_uses_the_reversed_bound() -> None:
  fn = _function("negated_extremum", ((16,), (1,)), lambda x, t: -x.max() >= t[0])
  assert any(n.op == ProgramOp.BREAK_IF for n in walk_program(_lowered(fn)))
  for x in (np.linspace(-2.0, 1.0, 16), np.full(16, -np.inf), np.full(16, np.nan)):
    for threshold in (-1.0, 1.0, np.inf):
      np.testing.assert_equal(fn((x, np.array([threshold]))), -x.max() >= threshold)


@needs_cc
@pytest.mark.parametrize(
  ("check", "stops"),
  [
    (lambda x, t: x.max() - 1.0 < t[0], True),
    (lambda x, t: 3.0 - x.max() / 2.0 > t[0], True),
    (lambda x, t: -(x.min() * -0.1) >= t[0], True),
    (lambda x, t: -2.0 * x.min() + 1.0 <= t[0], True),
    (lambda x, t: x.max() >= t[0], False),
    (lambda x, t: x.max() - t[1] < t[0], False),
  ],
)
def test_a_bound_on_an_extremum_stops_early_only_where_every_entry_can_decide_it(check, stops) -> None:
  fn = _function("bound", ((8,), (2,)), check)
  assert any(n.op == ProgramOp.BREAK_IF for n in walk_program(_lowered(fn))) == stops
  entries = np.linspace(-2.0, 2.0, 8)
  for x in (
    entries,
    np.where(entries == 2.0, np.nan, entries),
    np.where(entries == -2.0, -np.inf, entries),
    np.where(entries == 2.0, np.inf, entries),
  ):
    for limits in ((0.0, 0.5), (1.0, -np.inf), (2.0, np.inf), (5.0, np.nan), (np.inf, -np.inf)):
      with np.errstate(invalid="ignore"):
        np.testing.assert_equal(fn((x, np.array(limits))), check(x, np.array(limits)))


@sc.function
def _sines(x: _Vector):
  return x.sin().block()


@sc.function
def _cosines(x: _Vector):
  return x.cos().block()


@needs_cc
def test_a_guard_reads_nothing_that_only_guarded_work_computes() -> None:
  # The later tests also ask for the second call, but only once the first test holds, so they are no part of its guard.
  # A guard that did test them would read the first call's result, which would then have to run always.
  @sc.function
  def check(x: _Vector, left: sc.Scalar64, scale: sc.Scalar64):
    a = _sines(x)
    return (left > 0.0) & ((a * scale).max() < 0.8) & (_cosines(a).min() > 0.0)

  proc = _lowered(check)
  calls = [n for n in proc.args if any(s.op == ProgramOp.CALL for s in walk_program(n))]
  assert [n.op for n in calls] == [ProgramOp.IF, ProgramOp.IF]
  x = np.linspace(-1.0, 1.0, 16)
  for left, scale in ((-1.0, 0.5), (1.0, 0.5), (1.0, 3.0), (1.0, np.nan)):
    expected = left > 0 and (np.sin(x) * scale).max() < 0.8 and np.cos(np.sin(x)).min() > 0
    np.testing.assert_equal(check.numerical_call(x, left, scale), expected)


@needs_cc
def test_a_conjunction_of_loops_tests_the_first_entry_of_each_before_any_loop() -> None:
  """A test that fails only in its last loop would otherwise run every loop before it."""

  @sc.function
  def small(x: Annotated[sc.VectorXd, 40], y: Annotated[sc.VectorXd, 40], z: Annotated[sc.VectorXd, 40]):
    return (x.abs().max() < 1.0) & (y.abs().max() < 1.0) & (z.abs().max() < 1.0)

  proc = _lowered(small)
  before = proc.args[: next(k for k, n in enumerate(proc.args) if any(s.op == ProgramOp.FOR for s in walk_program(n)))]
  assert {n.args[0].attrs["buffer"] for n in walk_program(before[-1]) if n.op == ProgramOp.LOAD} >= {"x", "y", "z"}
  for bad in (None, 0, 39):
    for which in range(3):
      points = [np.full(40, 0.5) for _ in range(3)]
      if bad is not None:
        points[which][bad] = -2.0
      assert bool(small.numerical_call(*points)) == (bad is None)


@needs_cc
def test_a_flag_read_under_a_condition_keeps_its_earlier_terms() -> None:
  @sc.function
  def choose(x: _Vector, v: _Vector, a: sc.Scalar64, b: sc.Scalar64):
    small = (a > 0.0) & (v.max() < 9.0)
    return sc.where(b > 0.0, x + sc.where(small, 100.0, 0.0), v).block()

  x = np.linspace(-1.0, 1.0, 16)
  for a in (-1.0, 1.0):
    for b in (-1.0, 1.0):
      for v in (x, x + 10.0):
        np.testing.assert_array_equal(choose.numerical_call(x, v, a, b), np.where(b > 0, x + 100.0 * (a > 0 and v.max() < 9), v))


@needs_cc
def test_a_guard_tests_the_entry_that_is_read_and_not_the_one_last_written() -> None:
  Index = Annotated[sc.DenseTensor, sc.TensorType((), sc.dtypes.int64)]

  @sc.function
  def choose(x: _Vector, s: sc.Scalar64, t: sc.Scalar64, i: Index, j: Index):
    a = _sines(x)
    mask = sc.scatter(x > 0.0, i, s > 0.0, axis=0, combine="set")
    return sc.tup(sc.where(t > 0.0, a, x).block(), sc.where(sc.gather(mask, j, axis=0), a + 1.0, x).block())

  x = np.linspace(-1.0, 1.0, 16)
  for s in (-1.0, 1.0):
    for t in (-1.0, 1.0):
      for i, j in ((3, 3), (3, 12), (12, 3), (12, 12)):
        held = s > 0 if i == j else x[j] > 0
        first, second = choose.numerical_call(x, s, t, np.int64(i), np.int64(j))
        np.testing.assert_allclose(first, np.sin(x) if t > 0 else x)
        np.testing.assert_allclose(second, np.sin(x) + 1.0 if held else x)


@needs_cc
def test_a_loop_computes_a_result_that_its_own_body_reads_under_a_condition() -> None:
  @sc.function
  def stage(x: _Vector) -> _Vector:
    return x.sin().block()

  @sc.function
  def choose(xs: Annotated[sc.MatrixXd, (4, 16)], flag: sc.Scalar64):
    ys = sc.vmap(stage, 4)(xs)
    return sc.tup(sc.where(flag > 0.0, ys, xs), ys.sum(axis=0))

  proc = _lowered(choose)
  guarded = {n for test in walk_program(proc) if test.op == ProgramOp.IF for n in walk_program(test)}
  assert [n in guarded for n in walk_program(proc) if n.op == ProgramOp.SIN] == [False]
  xs = np.linspace(-1.0, 1.0, 64).reshape(4, 16)
  for flag in (-1.0, 1.0):
    first, second = choose.numerical_call(xs, flag)
    np.testing.assert_allclose(first, np.sin(xs) if flag > 0 else xs)
    np.testing.assert_allclose(second, np.sin(xs).sum(axis=0))


@needs_cc
def test_a_product_that_only_one_side_reads_runs_only_on_that_side() -> None:
  Square = Annotated[sc.MatrixXd, (8, 8)]

  @sc.function
  def once(A: Square, x: Annotated[sc.VectorXd, 8], y: Annotated[sc.VectorXd, 8], on: sc.Scalar64):
    return sc.where(on > 0.0, (A @ x).tanh(), y)

  @sc.function
  def rows(A: Square, B: Square, y: Square, on: Annotated[sc.VectorXd, 8]):
    return sc.where(on[:, None] > 0.0, B @ A, y)

  for fun in (once, rows):
    nodes = list(walk_program(_lowered(fun)))
    (branch,) = [n for n in nodes if n.op == ProgramOp.IF]
    assert not any(n.op == ProgramOp.SELECT for n in nodes)
    yes, no = (any(n.op == ProgramOp.MUL and n.dtype.is_floating for n in walk_program(arm)) for arm in branch.args[1:])
    assert yes and not no
  A, B, y = np.random.default_rng(0).normal(size=(3, 8, 8))
  on = np.array([1.0, -1.0, 0.0, np.nan, 2.0, 1.0, -3.0, 1.0])
  np.testing.assert_allclose(rows.numerical_call(A, B, y, on), np.where(on[:, None] > 0, B @ A, y), rtol=1e-14)
  for flag in on:
    np.testing.assert_allclose(once.numerical_call(A, y[0], y[1], flag), np.tanh(A @ y[0]) if flag > 0 else y[1], rtol=1e-14)
