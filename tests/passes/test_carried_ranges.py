"""Carried ranges survive optimizations that assume independent trips."""

import numpy as np
import pytest

import scaly as sc
from scaly.function.sugar import _loop
from scaly.ir import program as p
from scaly.ir.program import ProgramNode, ProgramOp, walk_program
from scaly.ir.program_spec import verify_program
from scaly.ir.types import dtypes
from scaly.passes.lowering import lower_function, main_proc
from scaly.passes.program.fuse_ranges import fuse_ranges
from scaly.passes.program.fold_arith import fold_arith
from scaly.passes.program.hoist_invariant import hoist_invariant
from scaly.passes.program.scalarize import scalarize_program
from scaly.passes.program.unroll_unit_loops import unroll_unit_loops
from scaly.passes.program.widen_ranges import widen_ranges


def _step(size, *, scalar=False):
  @sc.function(sc.arg("h", size), sc.arg("x", size), outputs=sc.arg("h_next", size))
  def step(h, x):
    h_next = (h * x).sin() + h
    return h_next.scalar() if scalar else h_next

  return step


def _carried_loop(program):
  root = main_proc(program)
  (loop,) = [n for n in walk_program(root) if n.op == ProgramOp.FOR and n.args[0].attrs.get("carried")]
  assert loop in root.args
  assert "lanes" not in loop.args[0].attrs
  return loop


def _loop_body(program, loop):
  # The body call follows the optional condition and break.
  call = [n for n in loop.args[1:] if n.op == ProgramOp.CALL][-1]
  return next(proc for proc in program.args if proc.attrs["name"] == call.attrs["callee"])


def _assert_body_lanes(run):
  stages = {}
  program = lower_function(run, observe=stages.__setitem__, lanes=4)
  loop, original = _carried_loop(program), _carried_loop(stages["lowered"])
  assert loop.args[0] is original.args[0]
  assert [n.op for n in loop.args[1:]] == [n.op for n in original.args[1:]]
  body = _loop_body(program, loop)
  assert any(
    n.op == ProgramOp.FOR and n.args[0].attrs.get("lanes") == 4 and any(value.op == ProgramOp.SIN for value in walk_program(n))
    for n in walk_program(body)
  ), "the per-trip sine has no four-lane range"
  return loop


def test_scan_vectorizes_inside_one_trip(isolated_cache):
  @sc.function(sc.arg("h", 64), sc.arg("x", 64), outputs=sc.group(sc.arg("h_next", 64), sc.arg("y", 64)))
  def step(h, x):
    h_next = (h * x).sin() + h
    return h_next, h_next

  @sc.function(sc.arg("y", 64), outputs=sc.arg("z", 64))
  def post(y):
    return 2.0 * y

  @sc.function(sc.arg("h0", 64), sc.arg("xs", (20, 64)))
  def run(h0, xs):
    # A mapped consumer of the stacked outputs has the scan's length, and fusion must not merge it into the carried range.
    carry, (ys,) = sc.scan(step, h0, (xs,), length=20)
    return carry, sc.vmap(post, 20)(ys)

  rng = np.random.default_rng(71)
  h0, xs = rng.uniform(-0.5, 0.5, 64), rng.uniform(-0.1, 0.1, (20, 64))
  expected, steps = h0, []
  for x in xs:
    expected = np.sin(expected * x) + expected
    steps.append(expected)
  carry, doubled = run(h0, xs)
  np.testing.assert_allclose(carry, expected, atol=1e-14, rtol=1e-14)
  np.testing.assert_allclose(doubled, 2.0 * np.array(steps), atol=1e-14, rtol=1e-14)
  loop = _assert_body_lanes(run)
  assert loop.args[0].args == (p.const_int(0), p.const_int(20), p.const_int(1))


def test_conditional_loop_with_runtime_trip_count_vectorizes_inside_one_trip(isolated_cache):
  step = _step(64)

  @sc.function(sc.arg("h", 64), sc.arg("x", 64))
  def cond(h, x):
    return x[0] > 0.0

  @sc.function(sc.arg("h0", 64), sc.arg("xs", (20, 64)), sc.arg("trip", sc.TensorType((), dtypes.int64)))
  def run(h0, xs, trip):
    carry, _, count = _loop(step, cond, h0, (xs,), 20, trip, False, False, "scan", ())
    return carry, count

  rng = np.random.default_rng(72)
  h0, xs = rng.uniform(-0.5, 0.5, 64), rng.uniform(0.0, 0.1, (20, 64))
  xs[7, 0] = -1.0
  for trip in (-1, 4, 25):
    expected, steps = h0, 0
    for x in xs[: max(0, trip)]:
      if x[0] <= 0.0:
        break
      expected = np.sin(expected * x) + expected
      steps += 1
    carry, count = run(h0, xs, np.array(trip, dtype=np.int64))
    np.testing.assert_allclose(carry, expected, atol=1e-14, rtol=1e-14)
    assert count == steps
  loop = _assert_body_lanes(run)
  assert loop.attrs.get("exit_var") and any(n.op == ProgramOp.BREAK_IF for n in walk_program(loop))
  assert any(n.op == ProgramOp.LOAD for n in walk_program(loop.args[0].args[1]))


def test_scan_whose_body_is_a_map_vectorizes_inside_one_trip(isolated_cache):
  @sc.function(sc.arg("h"), sc.arg("x"), outputs=sc.arg("h_next"))
  def entry(h, x):
    return (h * x).sin() + h

  @sc.function(sc.arg("h", 64), sc.arg("x", 64), outputs=sc.arg("h_next", 64))
  def step(h, x):
    return sc.vmap(entry, 64)(h, x)

  @sc.function(sc.arg("h0", 64), sc.arg("xs", (20, 64)))
  def run(h0, xs):
    return sc.scan(step, h0, (xs,), length=20)[0]

  rng = np.random.default_rng(73)
  h0, xs = rng.uniform(-0.5, 0.5, 64), rng.uniform(-0.1, 0.1, (20, 64))
  expected = h0
  for x in xs:
    expected = np.sin(expected * x) + expected
  np.testing.assert_allclose(run(h0, xs), expected, atol=1e-14, rtol=1e-14)
  _assert_body_lanes(run)


@pytest.mark.parametrize("size,scalar,lanes", [(3, False, 4), (64, True, 4), (64, False, 1)])
def test_scan_keeps_scalar_body_when_vectorization_is_unwanted(size, scalar, lanes):
  step = _step(size, scalar=scalar)

  @sc.function(sc.arg("h0", size), sc.arg("xs", (40, size)))
  def run(h0, xs):
    return sc.scan(step, h0, (xs,), length=40)[0]

  program = lower_function(run, lanes=lanes)
  body = _loop_body(program, _carried_loop(program))
  assert body.attrs.get("scalarized")


def _range(name, count):
  rng = p.range_(name, 0, count)
  return ProgramNode(rng.op, rng.args, {**rng.attrs, "carried": True}, dtype=rng.dtype)


def _exit_loop(rng, body):
  loop = p.for_(rng, body)
  return ProgramNode(loop.op, loop.args, {**loop.attrs, "exit_var": True}, dtype=loop.dtype)


def _proc(name, params, body, **attrs):
  raw = p.proc(name, params, body)
  return ProgramNode(raw.op, raw.args, {**raw.attrs, **attrs}, dtype=raw.dtype)


def test_scalarization_refuses_carried_work_and_its_callers():
  x, y = (p.buffer(name, dtypes.float64, (1,)) for name in ("x", "y"))
  at = lambda buf: p.view(buf, [p.const_int(0)])
  loop = p.for_(_range("i", 3), [p.store(at(y), p.mul(p.load(at(y)), p.load(at(x))))])
  callee = _proc("step", [x, y], [p.store(at(y), p.const_float(1)), loop], input_count=1, scalarize_mode="procedure", lowering="scalar")
  call = ProgramNode(ProgramOp.CALL, (x, y), {"callee": "step", "n_in": 1, "n_out": 1}, dtype=dtypes.float64)
  root = _proc("root", [x, y], [call], input_count=1, scalarize_mode="procedure", lowering="scalar")
  prog = p.program([callee, root])
  assert scalarize_program(prog) is prog


@pytest.mark.parametrize("count", [0, 1])
def test_unrolling_keeps_exit_variable_even_without_a_break(count):
  out = p.buffer("out", dtypes.int64, (1,))
  loop = _exit_loop(_range("i", count), [])
  prog = p.program([p.proc("root", [out], [loop, p.store(p.view(out, [p.const_int(0)]), p.var("i"))])])
  assert unroll_unit_loops(prog) is prog


@pytest.mark.parametrize("nested", [False, True])
def test_widening_refuses_carried_trips_and_enclosing_ranges(nested):
  x, y = (p.buffer(name, dtypes.float64, (16,)) for name in ("x", "y"))
  i = p.var("i")
  store = p.store(p.view(y, [i]), p.load(p.view(x, [i])))
  loop = p.for_(p.range_("i", 0, 16), [p.for_(_range("j", 1), [store])]) if nested else p.for_(_range("i", 16), [store])
  prog = p.program([p.proc("root", [x, y], [loop])])
  result = widen_ranges(prog, lanes=2)
  assert result is prog
  assert not any(n.op == ProgramOp.RANGE and "lanes" in n.attrs for n in walk_program(result))


@pytest.mark.parametrize("carried", ["producer", "consumer"])
def test_range_fusion_refuses_carried_seeds_and_consumers(carried):
  x, y = (p.buffer(name, dtypes.float64, (5,)) for name in ("x", "y"))
  tmp = p.buffer("tmp", dtypes.float64, (5,), address_space="private")
  a, b = (p.buffer(name, dtypes.float64, (1,)) for name in ("a", "b"))
  stage = _proc("stage", [a, b], [p.store(p.view(b, [p.const_int(0)]), p.load(p.view(a, [p.const_int(0)])))], input_count=1, scalarized=True)
  i = p.var("i")
  call = ProgramNode(ProgramOp.CALL, (p.view(x, [i]), p.view(tmp, [i])), {"callee": "stage", "n_in": 1, "n_out": 1}, dtype=dtypes.float64)
  producer = p.for_(_range("i", 5) if carried == "producer" else p.range_("i", 0, 5), [call])
  consumer = p.for_(_range("i", 5) if carried == "consumer" else p.range_("i", 0, 5), [p.store(p.view(y, [i]), p.load(p.view(tmp, [i])))])
  prog = p.program([stage, _proc("root", [x, y], [tmp, producer, consumer], input_count=1)])
  assert fuse_ranges(prog) is prog


def _hoist_program(*, nested=False, effect=False, scalar=False):
  x, weights, out = (p.buffer(name, dtypes.float64, (1,)) for name in ("x", "weights", "out"))
  temp = p.buffer("temp", dtypes.float64, (1,), address_space="private")
  at = lambda buf: p.view(buf, [p.const_int(0)])
  fixed = p.store(at(temp), p.mul(p.load(at(weights)), p.load(at(weights))))
  result = p.store(at(out), p.mul(p.load(at(temp)), p.load(at(x))))
  body = [temp, fixed, result]
  if nested:
    state = p.buffer("state", dtypes.float64, (1,), address_space="private")
    count = p.buffer("count", dtypes.int64, (1,), address_space="private")
    loop = _exit_loop(_range("j", 3), [p.store(at(state), p.mul(p.load(at(state)), p.load(at(weights))))])
    # The exit variable is also a scalar dependency, invisible to buffer-only invariant analysis.
    result = p.store(p.view(out, [p.sub(p.load(at(count)), p.const_int(3))]), p.mul(p.load(at(state)), p.load(at(x))))
    body = [temp, state, count, fixed, p.store(at(state), p.load(at(temp))), loop, p.store(at(count), p.var("j")), result]
    if scalar:
      carry = p.var("carry", dtypes.float64)
      loop = _exit_loop(_range("j", 3), [p.assign("carry", p.mul(carry, p.load(at(weights))))])
      result = p.store(p.view(out, [p.sub(p.load(at(count)), p.const_int(3))]), p.mul(carry, p.load(at(x))))
      body = [temp, count, fixed, p.assign("carry", p.load(at(temp)), declare=True), loop, p.store(at(count), p.var("j")), result]
  if effect:
    body.insert(1, p.print_(["weight=", "\n"], [p.load(at(weights))]))
  stage = _proc("stage", [x, weights, out], body, input_count=2)
  xs, ys = (p.buffer(name, dtypes.float64, (4,)) for name in ("xs", "ys"))
  call = ProgramNode(
    ProgramOp.CALL, (p.view(xs, [p.var("i")]), weights, p.view(ys, [p.var("i")])), {"callee": "stage", "n_in": 2, "n_out": 1}, dtype=dtypes.float64
  )
  loop = _exit_loop(_range("i", 4), [call])
  root = _proc("root", [xs, weights, ys], [loop], input_count=2)
  return p.program([stage, root]), loop


def test_hoisting_a_pure_prologue_preserves_the_carried_loop_attributes():
  prog, loop = _hoist_program()
  result = hoist_invariant(prog)
  verify_program(result)
  final_loop = next(n for n in walk_program(result.args[-1]) if n.op == ProgramOp.FOR)
  assert result is not prog
  assert final_loop.attrs == loop.attrs and final_loop.args[0] is loop.args[0]
  prologue = next(pr for pr in result.args if "_hoist_" in pr.attrs["name"])
  assert any(n.op == ProgramOp.MUL for n in walk_program(prologue))


@pytest.mark.parametrize("scalar", [False, True])
def test_hoisting_keeps_carried_work_and_exit_variable_users_in_the_body(scalar):
  prog, _ = _hoist_program(nested=True, scalar=scalar)
  result = hoist_invariant(prog)
  verify_program(result)
  assert result is not prog
  prologue = next(pr for pr in result.args if "_hoist_" in pr.attrs["name"])
  variant = next(pr for pr in result.args if "_hoisted_" in pr.attrs["name"])
  assert not any(n.op == ProgramOp.RANGE and n.attrs.get("carried") for n in walk_program(prologue))
  assert not any(n.op == ProgramOp.VAR and n.attrs["name"] == "j" for n in walk_program(prologue))
  assert not any(n.op == ProgramOp.ASSIGN and n.attrs["target"] == "carry" for n in walk_program(prologue))
  assert any(n.op == ProgramOp.RANGE and n.attrs.get("carried") for n in walk_program(variant))


def test_hoisting_keeps_effects_in_the_carried_body():
  prog, _ = _hoist_program(effect=True)
  assert hoist_invariant(prog) is prog


def test_index_folding_keeps_carried_coordinates_unsplit():
  out = p.buffer("out", dtypes.int64, (16,))
  i, j = p.var("i"), p.var("j")
  value = p.div(j, p.const_int(2))
  store = p.store(p.view(out, [p.add(p.mul(i, p.const_int(8)), j)]), value)
  carried = _exit_loop(_range("j", 8), [store])
  outer = p.for_(p.range_("i", 0, 2), [carried])
  prog = p.program([p.proc("root", [out], [outer])])
  assert fold_arith(prog) is prog
