"""Scalar expansion preserves empty domains and resolves dependent compressed bounds."""

from typing import Annotated
import re

import numpy as np
import pytest
import scaly as sc

from scaly import linalg
from scaly.codegen import render_c_module
from scaly.function.concrete import ConcreteFunction
from scaly.ir import range as r
from scaly.ir.program import ProgramOp, walk_program
from scaly.ir.range_spec import spec_expanded, verify_range
from scaly.ir.types import dtypes
from scaly.passes.program.vector import lower_vectors
from scaly.passes.range.scalarize import scalarize
from scaly.passes.range.schedule import ScheduleTarget, schedule
from scaly.passes.range import symbolic
from scaly.passes.range import lower_function
from scaly.utils.names import NameScope
from tests.linalg.test_sparse import _pattern, _symmetric, _values
from tests.linalg.test_sparse_unrolled import _results, _routine, _stage_matrix
from tests.linalg.test_symbolic import _banded


def test_an_empty_unroll_store_stays_an_empty_write() -> None:
  axis = r.range_(1, r.Dense(0), axis_type=r.AxisType.UNROLL)
  root = r.store(r.param("y", 1, dtypes.float64, "output"), axis, r.const(2.0, dtypes.float64), (axis,))
  (expanded,) = scalarize(r.RangeGraph((), (), (root,)), ScheduleTarget()).stores
  verify_range((expanded,), spec_expanded)
  assert r.domain_of(expanded.args[3]) == r.Dense(0)


def test_an_unreachable_empty_table_read_is_not_evaluated() -> None:
  data = r.table(np.empty(0, dtype=np.float64))
  value = r.alu(ProgramOp.SELECT, r.const(False, dtypes.bool_), r.index(data, 0), r.const(3.0, dtypes.float64))
  root = r.store(r.param("y", 1, dtypes.float64, "output"), r.const(0), value, ())
  (expanded,) = scalarize(r.RangeGraph((), (), (root,)), ScheduleTarget()).stores
  assert expanded.args[2] is r.const(3.0, dtypes.float64)


def test_a_compressed_unroll_waits_for_its_outer_point() -> None:
  outer = r.range_(1, r.Dense(3), axis_type=r.AxisType.UNROLL)
  inner = r.range_(2, r.Compressed((0, 2, 2, 3)), outer, axis_type=r.AxisType.UNROLL)
  value = r.reduce("add", r.index(r.table(np.array([1.0, 2.0, 4.0])), inner), (inner,))
  root = r.store(r.param("y", 3, dtypes.float64, "output"), outer, value, (outer,))
  (expanded,) = scalarize(r.RangeGraph((), (), (root,)), ScheduleTarget()).stores
  verify_range((expanded,), spec_expanded)
  values = []
  while expanded.op == r.RangeOp.STORE:
    values.append(expanded.args[2].attrs["value"])
    expanded = expanded.args[0]
  assert values[::-1] == [3.0, 0.0, 4.0]


@pytest.mark.parametrize("ordered", [False, True], ids=["unroll-outer", "ordered-unroll-inner"])
def test_a_reduction_expands_its_explicit_unroll_with_a_rolled_axis(tmp_path, ordered) -> None:
  from scaly.ir import program as p
  from scaly.passes.range.bufferize import bufferize
  from tests.codegen.test_float32 import _run_raw

  dtype = dtypes.float64
  x, y = r.param("x", 6, dtype, "input"), r.param("y", 1, dtype, "output")
  outer, inner = (r.AxisType.REDUCE, r.AxisType.UNROLL) if ordered else (r.AxisType.UNROLL, r.AxisType.REDUCE)
  i = r.range_(1, r.Dense(2), axis_type=outer)
  j = r.range_(2, r.Dense(3), axis_type=inner)
  value = r.RangeNode(r.RangeOp.REDUCE, (r.const(0, dtype), r.index(x, i * 3 + j), i, j), {"kind": "add", "ordered": ordered}, dtype=dtype)
  root = r.store(y, r.const(0), value, ())
  graph = r.RangeGraph((x,), (y,), (root,), auto_scalarize=False)
  verify_range(graph)
  expanded = scalarize(graph, ScheduleTarget())
  verify_range(expanded, spec_expanded)

  buffers = {"x": p.buffer("x", dtype, (6,)), "y": p.buffer("y", dtype, (1,))}
  names = NameScope(buffers)
  statements = bufferize(expanded.stores, names, buffers)
  program = p.program([p.proc("mixed_reduce", list(buffers.values()), statements)])
  data = np.array([1e16, 0.0, 0.0, -1e16, 2.0, 3.0])
  actual = np.full(1, np.nan)
  _run_raw(program, tmp_path, [data], [actual])
  expected = 0.0
  for entry in data:
    expected += entry
  assert actual[0] == expected


def test_a_long_store_chain_keeps_its_earlier_writes() -> None:
  x = r.param("x", 1, dtypes.float64, "input")
  source = r.store(r.param("t", 1501, dtypes.float64, "private"), r.const(0), r.index(x, 0), ())
  for at in range(1, 1501):
    source = r.store(source, r.const(at), r.const(float(at), dtypes.float64), ())
  root = r.store(r.param("y", 1, dtypes.float64, "output"), r.const(0), r.index(source, 0), ())
  (expanded,) = scalarize(r.RangeGraph((), (), (root,)), ScheduleTarget()).stores
  assert expanded.args[2] is r.index(x, 0)


def test_a_static_zero_mask_scalarizes_a_dense_store() -> None:
  axis = r.range_(1, r.Dense(8))
  x = r.param("x", 8, dtypes.float64, "input")
  value = r.alu(ProgramOp.SELECT, axis < 3, r.index(x, axis), r.const(0.0, dtypes.float64))
  root = r.store(r.param("y", 8, dtypes.float64, "output"), axis, value, (axis,))
  (expanded,) = scalarize(r.RangeGraph((), (), (root,)), ScheduleTarget()).stores
  verify_range((expanded,), spec_expanded)
  assert all(not n.args[3:] for n in r.toposort((expanded,)) if n.op == r.RangeOp.STORE)


def test_casting_shared_float_values_keeps_integer_folding_linear(monkeypatch) -> None:
  axis = r.range_(1, r.Dense(3), axis_type=r.AxisType.UNROLL)
  value = r.index(r.param("x", 3, dtypes.float64, "input"), axis)
  for _ in range(12):
    value = r.alu(ProgramOp.MUL, value, value)
  value = r.alu(ProgramOp.ADD, r.alu(ProgramOp.CAST, value, dtype=dtypes.int64), r.const(1))
  root = r.store(r.param("y", 3, dtypes.int64, "output"), axis, value, (axis,))
  key, visits = symbolic._key, 0

  def counted(node):
    nonlocal visits
    visits += 1
    return key(node)

  monkeypatch.setattr(symbolic, "_key", counted)
  expanded = scalarize(r.RangeGraph((), (), (root,)), ScheduleTarget()).stores
  verify_range(expanded, spec_expanded)
  assert visits <= 4 * len(r.toposort((root,)))


def test_a_fixed_dense_body_keeps_its_loop_above_the_budget() -> None:
  @sc.function
  def step(c: Annotated[sc.VectorXd, 64]):
    return c * 1.1

  @sc.function
  def scan(x: Annotated[sc.VectorXd, 64]):
    return sc.scan(step, x, length=3)[0]

  seen = {}
  lower_function(scan, vector_width=4, observe_range=seen.__setitem__)
  (loop,) = [n for n in r.toposort(seen["schedule"]) if n.op == r.RangeOp.CARRIED_LOOP]
  assert loop.attrs["range"].attrs["axis_type"] == r.AxisType.CARRIED


def test_a_static_loop_does_not_pay_for_its_producer(isolated_cache) -> None:
  @sc.function
  def step(c: sc.AnyTensor):
    return c * 1.01

  @sc.function
  def run(x: Annotated[sc.VectorXd, 600]):
    return sc.scan(step, x.sin().sum(), length=3)[0]

  seen = {}
  lower_function(run, observe_range=seen.__setitem__)
  assert not any(n.op == r.RangeOp.CARRIED_LOOP for n in r.toposort(seen["scalarize"]))
  x = np.linspace(-1.0, 2.0, 600)
  np.testing.assert_allclose(run(x), np.sin(x).sum() * 1.01**3, rtol=1e-14, atol=1e-14)


def test_a_static_loop_keeps_effects_in_unread_arguments(capfd, isolated_cache) -> None:
  @sc.function
  def step(carry: sc.Expr[np.ndarray], unused: sc.Expr[np.ndarray]):
    return carry * 2

  @sc.function
  def run(carry: sc.Expr[np.ndarray], p: sc.Expr[np.ndarray]):
    return sc.scan(step, carry, (sc.broadcast(sc.print("LAZY_EFFECT {}", p)),), length=2)[0]

  assert run(np.array(3.0), np.array(17.0)) == 12.0
  assert capfd.readouterr().out == "LAZY_EFFECT 17\n"


def test_a_flattened_loop_input_keeps_its_producers_axes() -> None:
  size = 24

  @sc.function
  def step(
    carry: sc.Expr[np.ndarray],
    step: Annotated[sc.DenseTensor, sc.TensorType((), sc.dtypes.int64)],
    entries: Annotated[sc.VectorXd, size * size],
  ):
    at = step * size
    return 0.5 * carry + sc.gather(entries, at + step) + sc.gather(entries, at + (step + 1) % size)

  @sc.function
  def run(x: Annotated[sc.MatrixXd, (size, size)], diagonal: Annotated[sc.VectorXd, size]):
    flat = (x + sc.diag(diagonal)).reshape((size * size,))
    return sc.scan(step, sc.const(0.0), (sc.broadcast(flat),), length=size, index=True)[0]

  seen = {}
  lower_function(run, observe_range=seen.__setitem__)
  (loop,) = [n for n in r.toposort(seen["rangeify"]) if n.op == r.RangeOp.CARRIED_LOOP]
  producer = r.toposort((loop.args[1],))
  assert any(len(n.args[3:]) == 2 and all(r.domain_of(axis) == r.Dense(size) for axis in n.args[3:]) for n in producer if n.op == r.RangeOp.STORE)
  assert all(symbolic.values(n).size <= size for n in producer if symbolic.is_table(n))
  x = np.arange(size * size, dtype=float).reshape((size, size))
  diagonal = np.arange(size, dtype=float)
  expected = 0.0
  for i, value in enumerate(np.diag(x) + diagonal):
    expected = 0.5 * expected + value + x[i, (i + 1) % size]
  assert run(x, diagonal) == expected


def test_scalarize_leaves_only_rolled_ranges_for_schedule() -> None:
  @sc.function
  def step(c: sc.Vector3d):
    return c * c * 0.5 + 1.0

  @sc.function
  def run(x: sc.Vector3d, y: Annotated[sc.VectorXd, 64]):
    return sc.scan(step, x, length=4)[0].sum() * y

  seen = {}
  lower_function(run, vector_width=4, observe_range=seen.__setitem__)
  assert list(seen) == ["rangeify", "inline_stores", "fuse", "scalarize", "schedule"]
  for name in ("scalarize", "schedule"):
    verify_range(r.RangeGraph((), (), tuple(seen[name])), spec_expanded)
    assert not any(n.op == r.RangeOp.CARRIED_LOOP for n in r.toposort(seen[name]))
  scalar = seen["scalarize"]
  lower_function(run, vector_width=1, observe_range=seen.__setitem__)
  assert seen["scalarize"] == scalar


def test_the_budget_counts_reduction_work_at_every_output_point() -> None:
  outer = r.range_(1, r.Dense(3))
  inner = r.range_(2, r.Dense(16), axis_type=r.AxisType.REDUCE)
  value = r.index(r.param("x", 48, dtypes.float64, "input"), outer * 16 + inner)
  for _ in range(4):
    value = r.alu(ProgramOp.SIN, value)
  value = r.alu(ProgramOp.SELECT, inner < 15, value, r.const(0.0, dtypes.float64))
  root = r.store(r.param("y", 3, dtypes.float64, "output"), outer, r.reduce("add", value, (inner,)), (outer,))
  (scheduled,) = scalarize(r.RangeGraph((), (), (root,)), ScheduleTarget(scalarize_budget=200)).stores
  assert scheduled.args[3].attrs["axis_type"] == r.AxisType.LOOP
  assert scheduled.args[2].args[2].attrs["axis_type"] == r.AxisType.REDUCE


def test_a_long_reduction_in_a_callee_stays_a_loop() -> None:
  """Each term waits for the one before, so writing out more of them only makes the code longer."""

  @sc.function
  def below(x: Annotated[sc.MatrixXd, (40, 40)]):
    return x.abs().max() < 1.0

  @sc.function
  def outer(x: Annotated[sc.MatrixXd, (40, 40)]):
    return below(x + 1.0)

  nodes = [n.op for n in walk_program(lower_function(outer))]
  assert ProgramOp.FOR in nodes and nodes.count(ProgramOp.ABS) < 10


def test_callers_that_reorder_the_arguments_of_one_callee_share_it() -> None:
  Square = Annotated[sc.MatrixXd, (32, 32)]

  @sc.function
  def shared(x: Square):
    return x.sin()

  @sc.function
  def first(x: Square):
    return shared(x.T) + 1.0

  @sc.function
  def second(x: Square):
    return shared(x.T) + 2.0

  @sc.function
  def third(x: Square):
    return shared(x.T) + 3.0

  @sc.function
  def fun(x: Square):
    return first(x) + second(x + 1.0) + third(x + 2.0)

  assert render_c_module(fun).source.count("sin(") <= 32 * 32


def test_a_reduction_that_reads_a_runtime_call_stays_rolled() -> None:
  source = r.RangeNode(
    r.RangeOp.CALL,
    (r.param("x", 4740, dtypes.float64, "input"),),
    {
      "invocation": "invoke",
      "kind": "call",
      "callee": "f",
      "outputs": ((0, r.param("t", 4740, dtypes.float64, "private")),),
      "output": 0,
      "size": 4740,
    },
    dtype=dtypes.float64,
  )
  for rows, cols in ((3, 3), (79, 60)):
    outer = r.range_(1, r.Dense(rows))
    inner = r.range_(2, r.Dense(cols), axis_type=r.AxisType.REDUCE)
    value = r.alu(ProgramOp.MUL, r.index(source, outer * cols + inner), r.const(2.0, dtypes.float64))
    root = r.store(r.param("y", rows, dtypes.float64, "output"), outer, r.reduce("add", value, (inner,)), (outer,))
    (scheduled,) = scalarize(r.RangeGraph((), (), (root,)), ScheduleTarget()).stores
    verify_range((scheduled,), spec_expanded)
    assert scheduled.args[3].attrs["axis_type"] == r.AxisType.LOOP
    assert scheduled.args[2].args[2].attrs["axis_type"] == r.AxisType.REDUCE

  forced = r.RangeGraph((), (), (root,), lowering="scalar")
  assert any(n.op == r.RangeOp.CALL for n in r.toposort(scalarize(forced, ScheduleTarget(vector_width=1)).stores))


def test_scalarization_leaves_over_budget_stores_rolled(tmp_path) -> None:
  from scaly.ir import program as p
  from scaly.passes.range.bufferize import bufferize
  from tests.codegen.test_float32 import _run_raw

  for size, compressed in ((2048, False), (2049, False), (2049, True)):
    axis = r.range_(1, r.Dense(size), axis_type=r.AxisType.LOOP)
    x, y = r.param("x", size, dtypes.float64, "input"), r.param("y", size, dtypes.float64, "output")
    if compressed:
      inner = r.range_(2, r.Compressed(tuple(range(size + 1))), axis, axis_type=r.AxisType.REDUCE)
      value = r.reduce("add", r.alu(ProgramOp.SIN, r.index(x, inner)), (inner,))
    else:
      value = r.alu(ProgramOp.SIN, r.index(x, axis))
    root = r.store(y, axis, value, (axis,))
    (expanded,) = scalarize(r.RangeGraph((), (), (root,)), ScheduleTarget(vector_width=1)).stores
    verify_range((expanded,), spec_expanded)
    assert bool(expanded.args[3:]) == (size > 2048)
    params = [p.buffer("x", dtypes.float64, (size,)), p.buffer("y", dtypes.float64, (size,))]
    body = bufferize((expanded,), NameScope(("x", "y")), dict(zip(("x", "y"), params, strict=True)))
    program = p.program([p.proc("bounded", params, body)])
    values, actual = np.linspace(-1, 1, size), np.empty(size)
    directory = tmp_path / f"{size}-{compressed}"
    directory.mkdir()
    _run_raw(program, directory, [values], [actual])
    np.testing.assert_allclose(actual, np.sin(values), rtol=1e-15, atol=1e-15)


@pytest.mark.parametrize("call", [False, True], ids=["stores", "call"])
def test_a_stage_that_runs_out_of_budget_stays_rolled(tmp_path, monkeypatch, call) -> None:
  import scaly.passes.range as pr
  from tests.codegen.test_float32 import _run_raw
  from tests.passes.range.counting import executed

  def inner(a):
    v = a
    for _ in range(8):
      v = v[::-1] * v + a
    return v

  def stage(x, y, inner):
    a = (x * y + x) * (y * x - y)
    b = a[::-1] * a
    if call:
      return b[::-1] * b + inner(b) * a
    c = b[::-1] * b + a
    d = c[::-1] * c + b
    return d[::-1] * d + c

  mapped = sc.Function.build(
    lambda x, y: stage(x, y, sc.Function.build(inner, (Annotated[sc.Expr[np.ndarray], 8, "a"],))),
    (
      Annotated[sc.Expr[np.ndarray], 8, "x"],
      Annotated[sc.Expr[np.ndarray], 8, "y"],
    ),
  )
  kernel = sc.Function.build(
    lambda x, y: sc.vmap(mapped, 4)(x, y).block(),
    (
      Annotated[sc.Expr[np.ndarray], (4, 8), "x"],
      Annotated[sc.Expr[np.ndarray], (4, 8), "y"],
    ),
  )
  x, y = np.random.default_rng(0).uniform(-1.0, 1.0, size=(2, 4, 8))
  expected = np.stack([stage(a, b, inner) for a, b in zip(x, y, strict=True)])

  def multiplies(budget: int) -> int:
    monkeypatch.setattr(pr, "ScheduleTarget", lambda **kw: ScheduleTarget(**kw, scalarize_budget=budget))
    program = lower_function(kernel, vector_width=1)
    (directory := tmp_path / str(budget)).mkdir()
    _run_raw(program, directory, [x, y], [actual := np.full((4, 8), np.nan)])
    np.testing.assert_allclose(actual, expected, rtol=1e-13)
    return executed(program)[ProgramOp.MUL]

  # The call's stage is 232 operations written out, each counted once however many entries read it.
  rolled, full = (416, 384) if call else (192, 192)
  assert [multiplies(budget) for budget in (1, 200, 230, 240, 4096)] == [rolled] * 3 + [full] * 2


def test_an_explicit_unroll_over_the_budget_keeps_its_producer_expanded() -> None:
  x, y, t = (r.param(name, 4, dtypes.float64, kind) for name, kind in (("x", "input"), ("y", "output"), ("t", "private")))
  i, j = r.range_(0, r.Dense(4)), r.range_(1, r.Dense(4), axis_type=r.AxisType.UNROLL)
  square = r.store(t, i, r.index(x, i) * r.index(x, i), (i,))
  root = r.store(y, j, r.index(square, 0) + r.index(x, j), (j,))
  expanded = scalarize(r.RangeGraph((x,), (y,), (root,)), ScheduleTarget(scalarize_budget=16))
  assert not any(n.op == r.RangeOp.STORE and n.args[3:] for n in r.toposort(expanded.roots))


def test_nested_graphs_share_the_expansion_growth_limit() -> None:
  branches = []
  for i in range(5):
    x, y = r.param(f"x{i}", 2048, dtypes.float64, "input"), r.param(f"y{i}", 2048, dtypes.float64, "output")
    axis = r.range_(i, r.Dense(2048), axis_type=r.AxisType.LOOP)
    root = r.store(y, axis, r.alu(ProgramOp.SIN, r.index(x, axis)), (axis,))
    branches.append(r.RangeGraph((x,), (y,), (root,)))
  call = r.RangeNode(
    r.RangeOp.CALL,
    (r.param("selector", 1, dtypes.int64, "input"), r.param("x", 2048, dtypes.float64, "input")),
    {
      "invocation": "invoke",
      "kind": "cond",
      "branches": tuple(branches),
      "branch_symbols": tuple(f"branch_{i}" for i in range(5)),
      "outputs": ((0, r.param("t", 2048, dtypes.float64, "private")),),
      "output": 0,
      "size": 2048,
    },
    dtype=dtypes.float64,
  )
  axis = r.range_(6, r.Dense(2048))
  root = r.store(r.param("y", 2048, dtypes.float64, "output"), axis, r.index(call, axis), (axis,))
  (expanded,) = scalarize(r.RangeGraph((), (), (root,)), ScheduleTarget(vector_width=1)).stores
  verify_range((expanded,), spec_expanded)
  (call,) = [n for n in r.toposort((expanded,)) if n.op == r.RangeOp.CALL]
  assert [bool(g.stores[0].args[3:]) for g in call.attrs["branches"]] == [False, False, False, False, True]


def _cond(invocation: str, branches: tuple[r.RangeGraph, ...], args: tuple[r.RangeNode, ...]) -> r.RangeNode:
  size = branches[0].outputs[0].attrs["size"]
  attrs = {"invocation": invocation, "kind": "cond", "branches": branches, "branch_symbols": ("branch",) * len(branches), "output": 0, "size": size}
  attrs["outputs"] = ((0, r.param(f"{invocation}_t", size, dtypes.float64, "private")),)
  return r.RangeNode(r.RangeOp.CALL, args, attrs, dtype=dtypes.float64)


def _copy_store(dest: r.RangeNode, call: r.RangeNode, axis_id: int) -> r.RangeNode:
  axis = r.range_(axis_id, r.Dense(dest.attrs["size"]))
  return r.store(dest, axis, r.index(call, axis), (axis,))


def _loop(invocation: str, body: r.RangeGraph, x: r.RangeNode) -> r.RangeNode:
  size = x.attrs["size"]
  attrs = {
    "invocation": invocation, "kind": "loop", "body": body, "cond": None, "range": r.range_(100, r.Mapped(1)), "length": 1, "n_carry": 0,
    "carry_sizes": (), "sizes": (size,), "starts": (0,), "strides": (size,), "reverse": False, "index": False, "trajectories": (),
    "count_output": 1, "outputs": ((0, r.param(f"{invocation}_t", size, dtypes.float64, "private")),), "output": 0, "size": size,
  }  # fmt: skip
  return r.RangeNode(r.RangeOp.CALL, (x,), attrs, dtype=dtypes.float64)


@pytest.mark.parametrize("shared_by", ["bodies", "calls"])
def test_loop_body_copies_spend_the_growth_limit_and_branch_copies_share_one_expansion(shared_by: str) -> None:
  x, y = r.param("x", 2048, dtypes.float64, "input"), r.param("y", 2048, dtypes.float64, "output")
  axis = r.range_(0, r.Dense(2048), axis_type=r.AxisType.LOOP)
  branch = r.RangeGraph((x,), (y,), (r.store(y, axis, r.alu(ProgramOp.SIN, r.index(x, axis)), (axis,)),))
  selector = r.param("selector", 1, dtypes.int64, "input")
  if shared_by == "bodies":
    calls = [_loop(f"invoke{i}", branch, x) for i in range(5)]
  else:
    calls = [_cond(f"invoke{i}", (branch,), (selector, x)) for i in range(5)]
  roots = tuple(_copy_store(r.param(f"y{i}", 2048, dtypes.float64, "output"), call, 2 + i) for i, call in enumerate(calls))
  expanded = scalarize(r.RangeGraph((), (), roots), ScheduleTarget(vector_width=1)).stores
  verify_range(expanded, spec_expanded)
  calls = sorted((n for n in r.toposort(expanded) if n.op == r.RangeOp.CALL), key=lambda n: n.attrs["invocation"])
  rolled = [bool((n.attrs["body"] if shared_by == "bodies" else n.attrs["branches"][0]).stores[0].args[3:]) for n in calls]
  assert rolled == ([False] * 4 + [True] if shared_by == "bodies" else [False] * 5)


@pytest.mark.parametrize("work", ["small", "arithmetic", "carried"])
def test_cond_uses_the_callers_budget_and_keeps_passthrough_rolled(isolated_cache, work) -> None:
  size = {"small": 8, "arithmetic": 2050, "carried": 800}[work]

  @sc.function
  def square(x: Annotated[sc.VectorXd, 8]):
    return x * x

  @sc.function
  def copy(x: Annotated[sc.VectorXd, 8]):
    return x

  @sc.function
  def update(x: Annotated[sc.VectorXd, 8]):
    return square(x) + 1.0

  @sc.function
  def step(c: Annotated[sc.VectorXd, size]):
    return c.sin() * 0.5 + 1.0

  @sc.function
  def kernel(x: Annotated[sc.VectorXd, 8], other: Annotated[sc.VectorXd, size], choose: sc.Scalar64):
    result = sc.scan(step, other, length=2)[0] if work == "carried" else other.sin()
    return sc.cond(choose > 0, (copy, update), x), result.block()

  seen = {}
  lower_function(kernel, vector_width=4, observe_range=seen.__setitem__)
  (conditional,) = [n for n in r.toposort(seen["scalarize"]) if n.op == r.RangeOp.CALL and n.attrs["kind"] == "cond"]
  unchanged, changed = conditional.attrs["branches"]
  assert any(n.op == r.RangeOp.CALL and n.attrs.get("pure") for n in r.toposort(changed.roots)) == (work != "small")
  assert [len(n.args[3:]) for n in unchanged.stores] == [1]

  x, other = np.arange(8.0), np.linspace(-1.0, 1.0, size)
  expected_other = np.sin(other)
  if work == "carried":
    expected_other = np.sin(expected_other * 0.5 + 1.0) * 0.5 + 1.0
  for flag, expected in ((0.0, x), (1.0, x * x + 1.0)):
    actual, computed = kernel(x, other, np.array(flag))
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_allclose(computed, expected_other, atol=1e-15)


def test_mapped_vectorization_preserves_the_scalarization_growth_cap() -> None:
  from scaly.codegen.c import _render_raw_callee
  from scaly.ir import program as p
  from scaly.passes.range.bufferize import bufferize

  roots, params = [], []
  for j in range(9):
    x, y = r.param(f"x{j}", 12, dtypes.float64, "input"), r.param(f"y{j}", 12, dtypes.float64, "output")
    a, b = r.param(f"a{j}", 3, dtypes.float64, "input"), r.param(f"b{j}", 3, dtypes.float64, "output")
    axis = r.range_(j + 1, r.Dense(3))
    terms = [r.alu(ProgramOp.SIN, r.index(a, axis) + r.const((k + 333 * j) * 0.001, dtypes.float64)) for k in range(333)]
    while len(terms) > 1:
      terms = [terms[k] + terms[k + 1] if k + 1 < len(terms) else terms[k] for k in range(0, len(terms), 2)]
    value = r.alu(ProgramOp.SELECT, axis < 2, terms[0], r.const(0.0, dtypes.float64))
    g = r.RangeGraph((a,), (b,), (r.store(b, axis, value, (axis,)),))
    call = r.RangeNode(
      r.RangeOp.CALL,
      (x,),
      {
        "invocation": f"invoke{j}",
        "kind": "loop",
        "body": g,
        "cond": None,
        "range": r.range_(100 + j, r.Mapped(4)),
        "length": 4,
        "n_carry": 0,
        "carry_sizes": (),
        "sizes": (3,),
        "starts": (0,),
        "strides": (3,),
        "reverse": False,
        "index": False,
        "trajectories": (),
        "count_output": 1,
        "outputs": ((0, r.param(f"t{j}", 12, dtypes.float64, "private")),),
        "output": 0,
        "size": 12,
      },
      dtype=dtypes.float64,
    )
    out = r.range_(200 + j, r.Dense(12))
    root = r.store(y, out, r.index(call, out), (out,))
    roots.append(root)
    params.extend((p.buffer(f"x{j}", dtypes.float64, (12,)), p.buffer(f"y{j}", dtypes.float64, (12,))))
  target = ScheduleTarget(vector_width=4)
  scalar = scalarize(r.RangeGraph((), (), tuple(roots), auto_scalarize=False), target)
  expanded = schedule(scalar, target, names=NameScope()).stores
  verify_range(expanded, spec_expanded)
  maps = [n for n in r.toposort(expanded) if n.op == r.RangeOp.CALL]
  assert [n.attrs["range"].attrs["axis_type"] for n in maps] == [r.AxisType.VECTOR] * 9
  assert [bool(n.attrs["body"].stores[0].args[3:]) for n in maps] == [False] * 8 + [True]
  body = bufferize(expanded, NameScope(buf.attrs["name"] for buf in params), {buf.attrs["name"]: buf for buf in params})
  program = lower_vectors(p.program([p.proc("many", params, body)]))
  _render_raw_callee(program.args[0], dialect="gnu", vector_libm="glibc")


def test_index_folding_keeps_a_loaded_reduction_range_bound() -> None:
  outer = r.range_(1, r.Dense(2), axis_type=r.AxisType.UNROLL)
  trip = (r.index(r.param("n", 1, dtypes.int64, "input"), 0) + 1) - 1
  trip = r.alu(ProgramOp.MINIMUM, r.alu(ProgramOp.MAXIMUM, trip, r.const(0)), r.const(8))
  inner = r.range_(2, r.Carried(8, trip=True), trip, axis_type=r.AxisType.REDUCE)
  value = r.reduce("add", r.index(r.param("x", 9, dtypes.float64, "input"), inner + 1), (inner,))
  root = r.store(r.param("y", 2, dtypes.float64, "output"), outer, value, (outer,))
  verify_range(scalarize(r.RangeGraph((), (), (root,)), ScheduleTarget()).stores, spec_expanded)


def test_a_compressed_unroll_keeps_a_runtime_call_as_a_read() -> None:
  x = r.param("x", 3, dtypes.float64, "input")
  call = r.RangeNode(
    r.RangeOp.CALL,
    (x,),
    {"invocation": "invoke", "kind": "call", "callee": "f", "outputs": ((0, r.param("t", 3, dtypes.float64, "private")),), "output": 0, "size": 3},
    dtype=dtypes.float64,
  )
  outer = r.range_(1, r.Dense(2), axis_type=r.AxisType.UNROLL)
  inner = r.range_(2, r.Compressed((0, 2, 3)), outer, axis_type=r.AxisType.UNROLL)
  value = r.reduce("add", r.index(call, inner), (inner,), start=r.index(call, 0))
  root = r.store(r.param("y", 2, dtypes.float64, "output"), outer, value, (outer,))
  expanded = scalarize(r.RangeGraph((), (), (root,)), ScheduleTarget()).stores
  verify_range(expanded, spec_expanded)
  assert call in r.toposort(expanded)


def test_a_sparse_callee_stays_outlined_when_its_caller_exceeds_the_budget() -> None:
  x = r.param("x", 3, dtypes.float64, "input")
  y = r.param("result", 3, dtypes.float64, "output")
  axis = r.range_(1, r.Dense(3))
  scaled = r.store(y, axis, r.index(x, axis) * r.const(2.0, dtypes.float64), (axis,))
  callee = r.RangeGraph((x,), (y,), (scaled,), sparse=True)
  assert not scalarize(callee, ScheduleTarget(scalarize_budget=1)).scalar_kernel
  callee = scalarize(callee, ScheduleTarget(scalarize_budget=12))
  assert callee.scalar_kernel

  call = r.RangeNode(
    r.RangeOp.CALL,
    (x,),
    {
      "invocation": "invoke",
      "kind": "call",
      "callee": "f",
      "pure": True,
      "outputs": ((0, r.param("t", 3, dtypes.float64, "private")),),
      "output": 0,
      "size": 3,
    },
    dtype=dtypes.float64,
  )
  axis = r.range_(2, r.Dense(17))
  y = r.param("large", 17, dtypes.float64, "output")
  root = r.store(y, axis, r.index(call, axis % 3), (axis,))
  expanded = scalarize(r.RangeGraph((x,), (y,), (root,)), ScheduleTarget(scalarize_budget=12), templates=lambda _: callee)
  assert call in r.toposort(expanded.stores)


def _assert_no_index_tables(proc) -> None:
  nodes = list(walk_program(proc))
  assert not any(n.attrs.get("index_table") for n in nodes)
  assigned = {n.attrs["target"]: n.args[0] for n in nodes if n.op == ProgramOp.ASSIGN}
  for view in nodes:
    if view.op != ProgramOp.VIEW:
      continue
    pending, seen = list(view.args), set()
    while pending:
      node = pending.pop()
      if node in seen:
        continue
      seen.add(node)
      assert node.op != ProgramOp.LOAD
      pending.extend((assigned[node.attrs["name"]],) if node.op == ProgramOp.VAR and node.attrs["name"] in assigned else node.args)


# Sanity ranges on the one static-loop budget: straight-line code at the first order, loops at the second.
@pytest.mark.parametrize("routine,straight,looped", [("cholesky", 12, 18), ("ldl", 10, 15), ("pos", 12, 18), ("sym", 10, 15)])
def test_sparse_factors_and_substitutions_share_the_budget_boundary(routine, straight, looped, isolated_cache) -> None:
  for n in (straight, looped):
    a = _values(_banded(n, 2), np.random.default_rng(22), negative=1 if routine == "sym" else 0)
    fn = _routine(a, routine, "natural")
    module = render_c_module(fn, vector_width=1)
    any_loop = any(node.op == ProgramOp.FOR for proc in module.program.args for node in walk_program(proc))
    assert any_loop == ("for (long long" in module.body) == (n == looped)
    if n == straight:
      assert "static const" not in module.body
      for proc in module.program.args:
        _assert_no_index_tables(proc)
    b = np.linspace(-1.0, 1.0, n)
    values = _results(fn, a, routine, b)
    if routine in ("pos", "sym"):
      np.testing.assert_allclose(values[0], np.linalg.solve(_symmetric(a), b), rtol=1e-12, atol=1e-13)
    elif routine == "cholesky":
      np.testing.assert_allclose(values[0], np.linalg.cholesky(_symmetric(a)), rtol=1e-12, atol=1e-13)
    else:
      np.testing.assert_allclose(values[0] @ np.diag(values[1]) @ values[0].T, _symmetric(a), rtol=1e-12, atol=1e-13)
    assert not values[-1].any()


def test_sparse_stage_substitutions_stay_straight_line_at_every_horizon(isolated_cache) -> None:
  mask = _stage_matrix()
  pattern = _pattern(mask)
  n = mask.shape[0]

  @sc.function
  def stage(c: Annotated[sc.VectorXd, n], k: Annotated[sc.VectorXd, pattern.nnz, "k"], b: Annotated[sc.VectorXd, n, "b"]):
    x, status = linalg.solve(sc.pack(k, pattern), b + 0.5 * c, assume="sym", ordering="amd")
    return x, x, status

  rng = np.random.default_rng(23)
  bodies, sizes = set(), []
  for horizon in (10, 100, 1000):

    @sc.function("horizon")
    def run(ks: Annotated[sc.MatrixXd, (horizon, pattern.nnz)], bs: Annotated[sc.MatrixXd, (horizon, n)]):
      _, (xs, statuses) = sc.scan(stage, sc.const(np.zeros(n)), (ks, bs), length=horizon)
      return xs, statuses

    module = render_c_module(run, vector_width=1)
    (scan,) = [node for node in walk_program(module.program) if node.op == ProgramOp.FOR and node.args[0].attrs.get("carried")]
    for copy in (node for stmt in scan.args[1:] for node in walk_program(stmt) if node.op == ProgramOp.FOR):
      assert all(stmt.op == ProgramOp.STORE and stmt.args[1].op == ProgramOp.LOAD for stmt in copy.args[1:])
    for proc in module.program.args:
      _assert_no_index_tables(proc)
    assert "static const" not in module.body[module.body.index('extern "C"') :]
    name = re.escape(scan.args[0].attrs["name"])
    body = re.search(rf"for \(long long {name} = [^\n]* {{\n(.*?)\n  }}", module.body, re.S)
    assert body is not None
    bodies.add(body.group(1))
    sizes.append(len(module.body))
    matrices = [_values(mask, rng, negative=6) for _ in range(horizon)]
    ks = np.stack([m[np.asarray(pattern.rows), np.asarray(pattern.cols)] for m in matrices])
    bs = rng.normal(size=(horizon, n))
    xs, statuses = run(ks, bs)
    c = np.zeros(n)
    for m, b, x in zip(matrices, bs, xs, strict=True):
      c = np.linalg.solve(_symmetric(m), b + 0.5 * c)
      np.testing.assert_allclose(x, c, rtol=1e-12, atol=1e-13)
    assert not np.asarray(statuses).any()
  assert len(bodies) == 1
  assert max(sizes) - min(sizes) < 0.02 * min(sizes)


@pytest.mark.parametrize("work", ["products", "shared"])
def test_a_repeated_stage_compiles_alike_at_every_horizon(work: str) -> None:
  # A short horizon fits the budget for writing out a called Function, and a long one does not. Every horizon fills the lanes.
  bodies = []
  for stages in (24, 40, 100):
    if work == "products":
      args = sc.sym("a", (stages, 5, 4)), sc.sym("x", 4 * stages), sc.sym("y", 5 * stages)
      value = (args[0] @ args[1].reshape((stages, 4, 1))).reshape((5 * stages,)) - args[2]
    else:
      args = sc.sym("a", (stages, 5, 4)), sc.sym("x", 4)
      value = args[0] @ args[1]
    names = [str(arg.name) for arg in args]
    stage = ConcreteFunction._from_exprs("stages", list(args), [value], names, ["out"])
    host = ConcreteFunction._from_exprs("host", list(args), [stage(*args)], names, ["out"])
    (callee,) = [proc for proc in lower_function(host, vector_width=4).args if proc.attrs["name"].startswith("stages")]
    bodies.append([node.op for node in walk_program(callee)])
  assert bodies[0] == bodies[1] == bodies[2]
