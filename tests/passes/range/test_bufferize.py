"""Range IR bufferization of #561's examples: results written into their destinations and carries updated in place."""

from __future__ import annotations

from typing import Annotated
from importlib import import_module
from collections.abc import Callable
from functools import partial
from typing import Any, Literal

import numpy as np
import pytest

import scaly as sc
from scaly.ir import range as r
from scaly.ir.expr import _scatter_zero
from scaly.ir.program import ProgramNode, ProgramOp, walk_program
from scaly.ir.types import CanonicalPattern
from scaly.passes.range import main_proc
from scaly.passes.range import lower_function
from tests.passes.range.counting import executed, loop_carry_storage
from tests.passes.range.test_rangeify import needs_cc

_I64 = sc.TensorType((), sc.dtypes.int64)
_DIAGONAL = CanonicalPattern((32, 32), tuple(range(32)), tuple(range(32)))


@needs_cc
def test_one_term_reduction_keeps_the_start_value() -> None:
  @sc.function
  def outer(a: Annotated[sc.VectorXd, 5], b: Annotated[sc.MatrixXd, (2, 5)]):
    return b[:, :1] @ a[None, :]

  a = np.array([-0.0, 0.0, 1.0, -2.0, 3.0])
  b = np.array([[2.0] * 5, [-3.0] * 5])
  actual = np.asarray(outer(a, b))
  expected = 0.0 + b[:, :1] * a
  np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))
  assert " < 1;" not in sc.codegen.render_c_source(outer, vector_width=1)


def test_sharing_reuses_read_discovery_across_stores(monkeypatch: pytest.MonkeyPatch) -> None:
  bufferize_pass = import_module("scaly.passes.range.bufferize")
  visits = 0
  sort = bufferize_pass.toposort

  def counted(*args, **kwargs):
    nonlocal visits
    nodes = sort(*args, **kwargs)
    visits += len(nodes)
    return nodes

  monkeypatch.setattr(bufferize_pass, "toposort", counted)
  dtype = sc.dtypes.float64
  source, result = r.param("x", 1, dtype, "input"), r.param("y", 40, dtype, "output")
  value = r.index(source, 0)
  for _ in range(40):
    value = r.alu(ProgramOp.SIN, value)
  stores = tuple(r.store(result, r.const(i), value, ()) for i in range(40))
  sharing = bufferize_pass._Sharing(stores)
  assert [access.statement for _, access in sharing.reads[source]] == list(stores)
  assert visits <= 2 * len(sort(stores))


def test_lane_search_walks_a_branch_shared_by_nested_conds_once(monkeypatch: pytest.MonkeyPatch) -> None:
  # Nodes are interned, so both branches of a cond hold the same nested cond: walking each branch
  # whole doubled the walk at every level, and piqp_scaly's nested branches never finished lowering.
  bufferize_pass = import_module("scaly.passes.range.bufferize")
  visits = 0
  sort = bufferize_pass.toposort

  def counted(*args, **kwargs):
    nonlocal visits
    nodes = sort(*args, **kwargs)
    visits += len(nodes)
    return nodes

  monkeypatch.setattr(bufferize_pass, "toposort", counted)
  dtype = sc.dtypes.float64
  result = r.param("y", 1, dtype, "output")
  node = r.store(result, r.const(0), r.const(0.0, dtype), ())
  for level in range(12):
    other = r.store(result, r.const(0), r.const(float(level + 1), dtype), ())
    branches = (r.RangeGraph((), (), (node,)), r.RangeGraph((), (), (node, other)))
    node = r.RangeNode(r.RangeOp.CALL, (), {"branches": branches, "level": level}, dtype=dtype)
  assert not bufferize_pass._has_vectors(r.RangeGraph((), (), (node,)))
  # Each node once: the first store's four, and at each level the cond, its other store and that store's value
  assert visits == 4 + 3 * 12
  # Lanes in the first branch of a cond two levels down are still found
  lanes = r.range_(1, r.Dense(4), axis_type=r.AxisType.VECTOR)
  vector = r.store(r.param("v", 4, dtype, "output"), lanes, r.const(1.0, dtype), (lanes,))
  for level in range(2):
    branches = (r.RangeGraph((), (), (vector,)), r.RangeGraph((), (), (node,)))
    vector = r.RangeNode(r.RangeOp.CALL, (), {"branches": branches, "level": -1 - level}, dtype=dtype)
  assert bufferize_pass._has_vectors(r.RangeGraph((), (), (node, vector)))


def test_sharing_names_values_without_walking_each_store(monkeypatch: pytest.MonkeyPatch) -> None:
  from scaly.ir import program as p
  from scaly.utils.names import NameScope

  bufferize_pass = import_module("scaly.passes.range.bufferize")
  visits = 0
  walk, sort = p.walk_program, bufferize_pass.toposort

  def walked(*args, **kwargs):
    nonlocal visits
    for node in walk(*args, **kwargs):
      visits += 1
      yield node

  def sorted_(*args, **kwargs):
    nonlocal visits
    nodes = sort(*args, **kwargs)
    visits += len(nodes)
    return nodes

  monkeypatch.setattr(p, "walk_program", walked)
  monkeypatch.setattr(bufferize_pass, "toposort", sorted_)
  dtype = sc.dtypes.float64
  source, result, local = p.buffer("x", dtype, (1,)), p.buffer("y", dtype, (40,)), p.buffer("t", dtype, (40,), address_space="private")
  value = p.load(p.view(source, [p.const_int(0)]))
  for _ in range(200):
    value = ProgramNode(ProgramOp.SIN, (value,), dtype=dtype)
  statements = [local, *(p.store(p.view(local, [p.const_int(i)]), value) for i in range(40))]
  statements += [p.store(p.view(result, [p.const_int(i)]), p.load(p.view(local, [p.const_int(i)]))) for i in range(40)]
  names = NameScope(("x", "y", "t"))
  bufferize_pass._Bufferize(names, {"x": source, "y": result}).share(statements, scoped=True)
  assert visits <= 4 * len(list(walk(p.block(*statements))))


def _privates(prog: ProgramNode) -> list[ProgramNode]:
  return [n for n in walk_program(main_proc(prog)) if n.op == ProgramOp.BUFFER and n.attrs["address_space"] == "private"]


@sc.function("stage")
def stage(x: Annotated[sc.VectorXd, 32]) -> Annotated[sc.VectorXd, 32, "y"]:
  return (x * x + 1.0).sin().block()


@sc.function("other")
def other(x: Annotated[sc.VectorXd, 32]) -> Annotated[sc.VectorXd, 32, "y"]:
  return (x + 2.0).cos().block()


@sc.function("third")
def third(x: Annotated[sc.VectorXd, 32]) -> Annotated[sc.VectorXd, 32, "y"]:
  return (x * 3.0).exp().block()


@sc.function("diagonal")
def diagonal(x: Annotated[sc.VectorXd, 32]) -> Annotated[sc.AnyTensor, sc.TensorType((32, 32), pattern=_DIAGONAL), "d"]:
  return sc.pack(stage(x), _DIAGONAL)


def _np_stage(x):
  return np.sin(x * x + 1.0)


def _np_other(x):
  return np.cos(x + 2.0)


@sc.function("viewed_vmap")
def viewed_vmap(z: Annotated[sc.MatrixXd, (8, 32)]):
  return sc.vmap(stage, 8)(z)


@sc.function("viewed_reshape")
def viewed_reshape(x: Annotated[sc.VectorXd, 32]):
  return stage(x).reshape((4, 8))


@sc.function("viewed_slice")
def viewed_slice(x: Annotated[sc.VectorXd, 32]):
  return sc.concat([stage(x), other(x), third(x)])[32:96]


@sc.function("viewed_concat")
def viewed_concat(x: Annotated[sc.VectorXd, 32]):
  return sc.concat([stage(x), other(x)])


@sc.function("viewed_stack")
def viewed_stack(x: Annotated[sc.VectorXd, 32]):
  return sc.stack([stage(x), other(x)])


@sc.function("viewed_pack")
def viewed_pack(x: Annotated[sc.VectorXd, 32]):
  return sc.pack(stage(x), _DIAGONAL)


@sc.function("viewed_values")
def viewed_values(x: Annotated[sc.VectorXd, 32]):
  return sc.concat([sc.values(diagonal(x)), other(x)])


@sc.function("viewed_cond")
def viewed_cond(s: Annotated[sc.DenseTensor, sc.TensorType((), sc.dtypes.bool_)], x: Annotated[sc.VectorXd, 32]):
  return sc.concat([sc.cond(s, (other, stage), x), other(x)])


# Functions of different arities, called with the arguments the name selects.
_VIEWS: dict[str, tuple[sc.Function[Any, Any], Callable[[np.ndarray], np.ndarray]]] = {
  "vmap": (viewed_vmap, lambda z: _np_stage(z)),
  "reshape": (viewed_reshape, lambda x: _np_stage(x).reshape(4, 8)),
  "slice": (viewed_slice, lambda x: np.concatenate([_np_other(x), np.exp(x * 3.0)])),
  "concat": (viewed_concat, lambda x: np.concatenate([_np_stage(x), _np_other(x)])),
  "stack": (viewed_stack, lambda x: np.stack([_np_stage(x), _np_other(x)])),
  "pack": (viewed_pack, lambda x: np.diag(_np_stage(x))),
  "values": (viewed_values, lambda x: np.concatenate([_np_stage(x), _np_other(x)])),
  "cond": (viewed_cond, lambda x: np.concatenate([_np_stage(x), _np_other(x)])),
}


@needs_cc
@pytest.mark.parametrize("vector_width", [1, 4])
@pytest.mark.parametrize("name", _VIEWS)
def test_a_stored_result_is_written_into_its_output_view(name: str, vector_width: Literal[1, 4]) -> None:
  fn, reference = _VIEWS[name]
  prog = lower_function(fn, vector_width=vector_width)
  assert _privates(prog) == []
  # Vector helpers run a group of lanes per store, so only the scalar build counts stores.
  if name != "cond" and vector_width == 1:
    root = main_proc(prog)
    outputs = [n for n in root.args if n.op == ProgramOp.BUFFER][root.attrs["input_count"] :]
    assert executed(prog)[ProgramOp.STORE] == sum(int(np.prod(n.attrs["shape"])) for n in outputs)
  rng = np.random.default_rng(561)
  x = rng.normal(size=(8, 32) if name == "vmap" else 32)
  args = (np.array(True), x) if name == "cond" else (x,)
  result = fn(*args)
  np.testing.assert_allclose(result.toarray() if hasattr(result, "toarray") else result, reference(x), rtol=1e-14)


_SIZE = 100_000


def _bump(update: str) -> sc.Function:
  @sc.function(f"bump_{update}")
  def bump(carry: Annotated[sc.Expr[np.ndarray], _SIZE], k: Annotated[sc.Expr[np.ndarray], _I64]):
    at = sc.const(np.array([0, 7])) if update == "static" else sc.stack([k, k + 7])
    return sc.index_set(carry, at, sc.const(np.full(2, 3.0))) if update == "set" else sc.index_add(carry, at, sc.const(np.ones(2)))

  return bump


def _scanned(update: str, calls: int = 1) -> sc.Function:
  bump = _bump(update)

  @sc.function(f"scanned_{update}_{calls}")
  def scanned(initial: Annotated[sc.Expr[np.ndarray], _SIZE], ks: Annotated[sc.DenseTensor, sc.TensorType((50,), sc.dtypes.int64)]):
    carry = initial
    for _ in range(calls):
      carry = sc.scan(bump, carry, (ks,), length=50)[0]
    return carry

  return scanned


def _np_scanned(update: str, initial: np.ndarray, ks: np.ndarray, calls: int = 1) -> np.ndarray:
  carry = initial.copy()
  for _ in range(calls):
    for k in ks:
      for at in (0, 7) if update == "static" else (k, k + 7):
        if 0 <= at < _SIZE:
          carry[at] = 3.0 if update == "set" else carry[at] + 1.0
  return carry


@needs_cc
@pytest.mark.parametrize("update", ["add", "set", "static"])
def test_a_fill_mode_update_runs_in_place_and_matches_numpy(update: str) -> None:
  fn = _scanned(update)
  assert loop_carry_storage(fn) == [[_SIZE]]
  # One copy of the initial value into the result, then two writes per step.
  assert executed(lower_function(fn))[ProgramOp.STORE] <= _SIZE + 50 * 4
  rng = np.random.default_rng(376)
  initial = rng.normal(size=_SIZE)
  ks = np.concatenate([rng.integers(0, _SIZE - 7, size=44), [-7, -3, _SIZE - 7, _SIZE - 1, _SIZE, -100]]).astype(np.int64)
  np.testing.assert_array_equal(fn(initial, ks), _np_scanned(update, initial, ks))


_I3 = sc.TensorType((3,), sc.dtypes.int64)


@sc.function("read_values")
def read_values(carry: sc.Vector5d, at: Annotated[sc.DenseTensor, sc.TensorType((5,), sc.dtypes.int64)]):
  return sc.index_set(carry, at, carry + 1.0)


@sc.function("read_indices")
def read_indices(carry: Annotated[sc.Expr[np.ndarray], _I3]):
  return sc.index_set(carry, carry + 1, sc.const(np.array([1, 2, 2])))


@sc.function("read_earlier")
def read_earlier(carry: sc.Vector4d, i: Annotated[sc.Expr[np.ndarray], _I64], at: Annotated[sc.Expr[np.ndarray], _I3]):
  first = sc.index_set(carry, i, 7.0)
  return sc.index_set(first, at, sc.gather(carry, [1, 2, 3]))


@sc.function("scan_read_values")
def scan_read_values(x: sc.Vector5d, at: Annotated[sc.DenseTensor, sc.TensorType((5,), sc.dtypes.int64)]):
  return sc.scan(read_values, x, (sc.broadcast(at),), length=2)[0]


@sc.function("scan_read_indices")
def scan_read_indices(x: Annotated[sc.Expr[np.ndarray], _I3]):
  return sc.scan(read_indices, x, length=1)[0]


@sc.function("scan_read_earlier")
def scan_read_earlier(x: sc.Vector4d, at: Annotated[sc.Expr[np.ndarray], _I3]):
  return sc.scan(read_earlier, x, (sc.broadcast(at),), length=1, index=True)[0]


@needs_cc
@pytest.mark.parametrize(
  ("fn", "args", "expected"),
  [
    (scan_read_values, (np.arange(1.0, 6.0), np.array([1, 2, 3, 4, 0])), [6.0, 7.0, 3.0, 4.0, 5.0]),
    (scan_read_indices, (np.array([0, 0, 1]),), [0, 2, 2]),
    (scan_read_earlier, (np.arange(4.0), np.array([2, 3, 1])), [7.0, 3.0, 1.0, 2.0]),
  ],
  ids=["values", "indices", "earlier"],
)
def test_a_scatter_reading_its_carry_sees_the_values_before_it(fn: sc.Function, args: tuple, expected: list) -> None:
  np.testing.assert_array_equal(fn(*args), expected)


@needs_cc
@pytest.mark.parametrize("case", ["private_alias", "carry", "scatter_sum"])
def test_deferred_reads_keep_the_value_before_an_indexed_write(case: str) -> None:
  def update(carry, alias=False):
    old = sc.gather(carry, [0])
    base = carry.reshape((2, 2)) if alias else carry
    first = sc.scatter(base, [0], old + 1, combine="set")
    return sc.scatter(first.reshape((4,)), [1], old + 2, combine="set")

  @sc.function("shared_before_update")
  def stage(carry: sc.Vector4d):
    return update(carry)

  @sc.function(f"read_before_update_{case}")
  def fn(x: sc.Vector4d):
    if case == "carry":
      return sc.scan(stage, x, length=2)[0].block()
    if case == "scatter_sum":
      base = x + 1
      first = _scatter_zero(base, [1, 0, 3, 2], 4)
      updated = sc.scatter(base, [0], sc.const([99.0]), combine="set")
      return first + _scatter_zero(updated.sum().reshape((1,)), [0], 4)
    return update(x + 1, alias=True)

  x = np.arange(4.0)
  before = x if case == "carry" else x + 1
  expected = before.copy()
  if case == "scatter_sum":
    expected = before[[1, 0, 3, 2]]
    expected[0] += 99 + before[1:].sum()
  else:
    for _ in range(2 if case == "carry" else 1):
      expected[[0, 1]] = expected[0] + np.array([1, 2])
  np.testing.assert_array_equal(fn(x), expected)
  np.testing.assert_array_equal(x, np.arange(4.0))
  if case == "carry":
    assert loop_carry_storage(fn) == [[4]]


@needs_cc
@pytest.mark.parametrize("variant", ["static", "runtime", "index_add", "nested", "fill_control"])
def test_shared_gather_from_earlier_carry_version(variant: str) -> None:
  def update(base, index, value):
    if variant in ("index_add", "fill_control"):
      method = sc.index_add if variant == "index_add" else sc.index_set
      return method(base, index, value, mode="fill" if variant == "fill_control" else "promise_in_bounds")
    return sc.scatter(base, index, value, combine="set")

  def body(carry, j):
    first = update(carry, [3], sc.const([10.0]))
    second = update(first, [2], sc.const([20.0]))
    old = sc.gather(first, [0])
    third = update(second, j if variant == "runtime" else [0], old + 1)
    return update(third, [1], old + 2)

  @sc.function("integration_step_" + variant)
  def step(carry: sc.Vector4d, j: Annotated[sc.Expr[np.ndarray], _I64]):
    return body(carry, j)

  @sc.function("integration_nested_step_" + variant)
  def nested_step(carry: sc.Vector4d):
    return sc.scan(step, carry, length=2, index=True)[0].block()

  @sc.function("integration_run_" + variant)
  def run(x: sc.Vector4d):
    if variant == "nested":
      return sc.scan(nested_step, x, length=2)[0].block()
    return sc.scan(step, x, length=2, index=True)[0].block()

  initial = np.arange(4.0)
  expected = initial.copy()
  for step_index in range(4 if variant == "nested" else 2):
    if variant == "index_add":
      expected[3] += 10
      expected[2] += 20
      old = expected[0].copy()
      expected[0] += old + 1
      expected[1] += old + 2
    else:
      expected[3] = 10
      expected[2] = 20
      old = expected[0].copy()
      expected[step_index if variant == "runtime" else 0] = old + 1
      expected[1] = old + 2
  actual = run(initial)
  np.testing.assert_array_equal(initial, np.arange(4.0))
  np.testing.assert_array_equal(actual, expected)
  if variant == "nested":
    assert loop_carry_storage(run) == [[4], [4]]
  elif variant in ("index_add", "runtime"):  # nothing says that the runtime index misses the entry read
    assert loop_carry_storage(run) == [[4, 4]]
  elif variant != "fill_control":
    assert loop_carry_storage(run) == [[4]]


@needs_cc
def test_gather_before_an_inner_in_place_loop() -> None:
  @sc.function("add_g")
  def add_g(carry: Annotated[sc.VectorXd, 8], j: Annotated[sc.Expr[np.ndarray], _I64], g: sc.Scalar64):
    return sc.index_add(carry, sc.stack([j]), sc.stack([g]))

  @sc.function("spread")
  def spread(carry: Annotated[sc.VectorXd, 8], k: Annotated[sc.Expr[np.ndarray], _I64]):
    g = sc.gather(carry, k)
    return sc.scan(add_g, carry, (sc.broadcast(g),), length=3, index=True)[0], g * 2.0

  @sc.function("spread_scan")
  def run(init: Annotated[sc.VectorXd, 8], ks: Annotated[sc.DenseTensor, sc.TensorType((4,), sc.dtypes.int64)]):
    return sc.scan(spread, init, (ks,), length=4)

  init, ks = np.arange(1.0, 9.0), np.array([0, 2, 1, 5])
  expected = init.copy()
  for k in ks:
    expected[:3] += expected[k]
  carry, (ys,) = run(init, ks)
  np.testing.assert_array_equal(carry, expected)
  np.testing.assert_array_equal(ys, [2, 8, 14, 12])


@needs_cc
def test_broadcast_argument_sharing_the_initial_carry() -> None:
  @sc.function("add_head")
  def add_head(carry: sc.Vector4d, p: sc.Vector4d):
    return sc.index_add(carry, [0, 1], p[0:2])

  @sc.function("add_head_scan")
  def run(x: sc.Vector4d):
    s = (x * x + 1.0).block()
    return sc.scan(add_head, s, (sc.broadcast(s),), length=3)[0]

  x = np.arange(1.0, 5.0)
  expected = x * x + 1.0
  expected[:2] *= 4.0
  np.testing.assert_array_equal(run(x), expected)


@needs_cc
def test_scatter_reads_old_carry_for_each_update() -> None:
  @sc.function("add_previous")
  def add_previous(carry: Annotated[sc.VectorXd, 8], k: Annotated[sc.Expr[np.ndarray], _I64]):
    return sc.index_add(carry, sc.stack([k, k + 1]), carry[:2] * 2.0)

  @sc.function("scan_add_previous")
  def run(init: Annotated[sc.VectorXd, 8], ks: Annotated[sc.Expr[np.ndarray], _I3]):
    return sc.scan(add_previous, init, (ks,), length=3)[0]

  init, ks = np.arange(1.0, 9.0), np.array([1, 0, 2])
  expected = init.copy()
  for k in ks:
    expected[k : k + 2] += expected[:2] * 2.0
  np.testing.assert_array_equal(run(init, ks), expected)


@pytest.mark.parametrize("name", ["swap", "fibonacci"])
@needs_cc
def test_a_scalar_carry_is_read_before_another_carry_overwrites_it(name: str) -> None:
  advance = {"swap": lambda a, b: (b, a), "fibonacci": lambda a, b: (a + b, a)}[name]

  @sc.function(name)
  def step(a: sc.Scalar64, b: sc.Scalar64, unused: sc.Scalar64):
    return sc.tup(*advance(a, b))

  @sc.function(f"{name}_scan")
  def run(a: sc.Scalar64, b: sc.Scalar64, x: sc.Vector4d):
    return sc.scan(step, (a, b), ((x + 1.0).block(),), length=4)[0]

  expected = 5.0, 3.0
  for _ in range(4):
    expected = advance(*expected)
  assert tuple(run(np.array(5.0), np.array(3.0), np.ones(4))) == expected


@needs_cc
def test_a_scan_that_shifts_a_row_in_place_reads_each_entry_first() -> None:
  @sc.function
  def swap(held: sc.Scalar64, entry: sc.Scalar64):
    return sc.tup(entry, held)

  @sc.function
  def push(row: Annotated[sc.VectorXd, 5], count: Annotated[sc.Expr[np.ndarray], _I64], first: sc.Scalar64):
    return sc.scan(swap, first, (row,), length=5, trip=count)[1][0]

  @sc.function
  def run(x: Annotated[sc.VectorXd, 5], count: Annotated[sc.Expr[np.ndarray], _I64]):
    return sc.scan(push, sc.const(np.zeros(5)), (x,), length=5, index=True, trip=count)[0]

  np.testing.assert_array_equal(run(np.arange(1.0, 6.0), np.array(4)), [4.0, 3.0, 2.0, 0.0, 0.0])


@needs_cc
def test_constant_passed_only_as_a_call_argument() -> None:
  @sc.function
  def inner(x: sc.Vector2d) -> Annotated[sc.AnyTensor, "y"]:
    return x + 1.0

  @sc.function
  def outer() -> Annotated[sc.Vector2d, "out"]:
    return inner(sc.const([1.0, 2.0])).opaque()

  np.testing.assert_array_equal(outer(), [2.0, 3.0])


@needs_cc
def test_two_in_place_scans_of_one_body_emit_no_helper_procedure() -> None:
  fn = _scanned("add", calls=2)
  assert loop_carry_storage(fn) == [[_SIZE], [_SIZE]]
  prog = lower_function(fn)
  assert sum(proc.attrs["name"].startswith("bump") for proc in prog.args) == 0
  rng = np.random.default_rng(376)
  initial, ks = rng.normal(size=_SIZE), rng.integers(0, _SIZE - 7, size=50)
  np.testing.assert_array_equal(fn(initial, ks), _np_scanned("add", initial, ks, calls=2))


@sc.function("reverses")
def reverses(carry: Annotated[sc.VectorXd, 600], k: Annotated[sc.Expr[np.ndarray], _I64]):
  return carry[::-1]


@sc.function("reversing_scan")
def reversing_scan(initial: Annotated[sc.VectorXd, 600], ks: Annotated[sc.DenseTensor, sc.TensorType((5,), sc.dtypes.int64)]):
  return sc.scan(reverses, initial, (ks,), length=5)[0]


@needs_cc
def test_reversing_a_carry_uses_two_slots() -> None:
  initial = np.arange(600.0)
  np.testing.assert_array_equal(reversing_scan(initial, np.arange(5, dtype=np.int64)), initial[::-1])
  assert loop_carry_storage(reversing_scan) == [[1200]]


def _bulk_stores(procedure: ProgramNode, value_op: ProgramOp, minimum: int) -> list[ProgramNode]:
  return [
    loop
    for loop in walk_program(procedure)
    if loop.op == ProgramOp.FOR
    and len(loop.args) == 2
    and loop.args[0].args[1].op == ProgramOp.CONST_INT
    and loop.args[0].args[1].attrs["value"] >= minimum
    and loop.args[1].op == ProgramOp.STORE
    and loop.args[1].args[1].op == value_op
  ]


_LDL_N = 64
_LDL_LOWER = np.eye(_LDL_N) * 6.0 + np.eye(_LDL_N, k=-1)
_LDL_LOWER[-1, 0] = 1.0
_LDL_PATTERN = CanonicalPattern((_LDL_N, _LDL_N), *(tuple(map(int, axis)) for axis in np.nonzero(_LDL_LOWER)))
_LDL_TYPE = sc.TensorType(_LDL_PATTERN.shape, pattern=_LDL_PATTERN)


@needs_cc
@pytest.mark.parametrize("vector_width", [1, 4])
def test_sparse_ldl_has_no_bulk_carry_copies(vector_width: Literal[1, 4]) -> None:
  from scipy import sparse

  @sc.function("factor")
  def factor(A: Annotated[sc.AnyTensor, _LDL_TYPE]):
    return sc.linalg.ldl(A, ordering="amd")

  program = lower_function(factor, vector_width=vector_width)
  proc = next(proc for proc in program.args if proc.attrs["name"].startswith("sparse_ldl_amd"))
  assert not _bulk_stores(proc, ProgramOp.LOAD, _LDL_N)
  perm = sc.linalg.permutation(_LDL_PATTERN, ordering="amd")
  expected = (_LDL_LOWER + np.tril(_LDL_LOWER, -1).T)[np.ix_(perm, perm)]
  L, d, status = factor(sparse.csr_array(_LDL_LOWER))
  assert status == 0
  np.testing.assert_allclose((L.toarray() * d) @ L.toarray().T, expected, atol=1e-14)


@needs_cc
def test_fully_overwritten_carry_needs_no_initial_fill() -> None:
  @sc.function("overwrite")
  def overwrite(previous: Annotated[sc.VectorXd, 64], x: Annotated[sc.VectorXd, 64]):
    return ((x + 2.0) * (x - 1.0)).block()

  @sc.function("overwrite_scan")
  def overwrite_scan(x: Annotated[sc.MatrixXd, (3, 64)]):
    return sc.scan(overwrite, sc.const(np.zeros(64)), (x,), length=3)[0]

  prog = lower_function(overwrite_scan)
  assert not _bulk_stores(main_proc(prog), ProgramOp.CONST_FLOAT, 64)
  assert not _bulk_stores(main_proc(prog), ProgramOp.LOAD, 64)
  x = np.arange(192, dtype=float).reshape(3, 64)
  np.testing.assert_array_equal(overwrite_scan(x), (x[-1] + 2.0) * (x[-1] - 1.0))


@needs_cc
@pytest.mark.parametrize("layout", ["csr", "csc"])
def test_same_sparse_order_across_opaque_calls_needs_no_reorder(layout) -> None:
  from scipy import sparse

  @sc.function("sparse_scale")
  def scale(x: Annotated[sc.AnyTensor, _LDL_TYPE, sc.Layout(layout)]) -> Annotated[sc.AnyTensor, _LDL_TYPE, "y", sc.Layout(layout)]:
    return (x * 2.0).opaque()

  @sc.function("sparse_double_call")
  def double_call(
    x: Annotated[sc.AnyTensor, _LDL_TYPE, sc.Layout(layout)],
  ) -> Annotated[sc.AnyTensor, _LDL_TYPE, "z", sc.Layout(layout)]:
    return scale(scale(x).opaque()).opaque()

  proc = main_proc(lower_function(double_call))
  assert not _bulk_stores(proc, ProgramOp.LOAD, _LDL_N)
  x = sparse.csr_array((np.arange(_LDL_PATTERN.nnz, dtype=float), (_LDL_PATTERN.rows, _LDL_PATTERN.cols)), shape=_LDL_PATTERN.shape)
  result = double_call(x)
  assert not isinstance(result, np.ndarray)
  np.testing.assert_array_equal(result.toarray(), 4.0 * x.toarray())


@needs_cc
def test_cond_keeps_a_dead_passthrough_buffer_without_copying() -> None:
  @sc.function("keep")
  def keep(value: Annotated[sc.VectorXd, 64]):
    return value

  @sc.function("change")
  def change(value: Annotated[sc.VectorXd, 64]):
    return (value + 1.0).block()

  @sc.function("refine")
  def refine(flag: Annotated[sc.DenseTensor, sc.TensorType((), sc.dtypes.bool_)], x: Annotated[sc.VectorXd, 64]):
    return sc.cond(flag, (keep, change), (x * x + 2.0).block())

  prog = lower_function(refine)
  branch = next(node for node in walk_program(main_proc(prog)) if node.op == ProgramOp.IF)
  assert branch.args[1].op == ProgramOp.BLOCK
  assert branch.args[1].args == ()
  x = np.arange(64, dtype=float)
  np.testing.assert_array_equal(refine(np.array(False), x), x * x + 2.0)
  np.testing.assert_array_equal(refine(np.array(True), x), x * x + 3.0)


@needs_cc
def test_each_cond_branch_runs_in_its_own_procedure() -> None:
  """A conditional calls one procedure per branch, so a C compiler optimizes each branch as its own function."""

  @sc.function("choose")
  def choose(s: Annotated[sc.Expr[np.ndarray], _I64], x: Annotated[sc.VectorXd, 32]):
    return sc.cond(s, (stage, other, third), x)

  prog = lower_function(choose)

  def branches(chain: ProgramNode) -> list[tuple[ProgramNode, ...]]:
    then, rest = chain.args[1].args, chain.args[2].args
    return [then, *(branches(rest[0]) if len(rest) == 1 and rest[0].op == ProgramOp.IF else [rest])]

  bodies = branches(next(n for n in walk_program(main_proc(prog)) if n.op == ProgramOp.IF))
  assert [[s.op for s in body] for body in bodies] == [[ProgramOp.CALL]] * 3
  assert len({body[0].attrs["callee"] for body in bodies} & {pr.attrs["name"] for pr in prog.args}) == 3
  x = np.linspace(-1.0, 1.0, 32)
  for s, expected in enumerate((np.sin(x * x + 1.0), np.cos(x + 2.0), np.exp(3.0 * x))):
    np.testing.assert_allclose(choose(np.array(s), x), expected, rtol=1e-14)


@needs_cc
def test_a_branch_procedure_reads_the_input_its_output_returns() -> None:
  @sc.function("hold")
  def hold(value: Annotated[sc.VectorXd, 64]):
    return value, value.sin().block()

  @sc.function("shift")
  def shift(value: Annotated[sc.VectorXd, 64]):
    return (value + 1.0).block(), value.cos().block()

  @sc.function("pick")
  def pick(flag: Annotated[sc.DenseTensor, sc.TensorType((), sc.dtypes.bool_)], x: Annotated[sc.VectorXd, 64]):
    return sc.cond(flag, (hold, shift), (x * x + 2.0).block())

  chain = next(n for n in walk_program(main_proc(lower_function(pick))) if n.op == ProgramOp.IF)
  (call,) = chain.args[1].args
  assert call.op == ProgramOp.CALL and (call.attrs["n_in"], call.attrs["n_out"]) == (1, 1)
  x = np.linspace(-1.0, 1.0, 64)
  v = x * x + 2.0
  for flag, expected in ((False, (v, np.sin(v))), (True, (v + 1.0, np.cos(v)))):
    for got, want in zip(pick(np.array(flag), x), expected, strict=True):
      np.testing.assert_allclose(got, want, rtol=1e-14)


@needs_cc
def test_a_caller_parameter_does_not_shadow_a_branch_procedure() -> None:
  @sc.function("hold")
  def hold(x: Annotated[sc.VectorXd, 8]):
    return (x + 1.0).block()

  @sc.function("shift")
  def shift(x: Annotated[sc.VectorXd, 8]):
    return (x * 2.0).block()

  @sc.function("shadow")
  def shadow(flag: Annotated[sc.DenseTensor, sc.TensorType((), sc.dtypes.bool_)], hold_2_raw: Annotated[sc.VectorXd, 8]):
    return sc.cond(flag, (hold, shift), hold_2_raw)

  x = np.arange(8.0)
  np.testing.assert_allclose(shadow(np.array(False), x), x + 1.0)
  np.testing.assert_allclose(shadow(np.array(True), x), x * 2.0)


@needs_cc
def test_scatter_reuses_its_last_use_private_base() -> None:
  @sc.function("update_private")
  def update_private(x: Annotated[sc.VectorXd, 64], at: Annotated[sc.DenseTensor, sc.TensorType((4,), sc.dtypes.int64)], delta: sc.Vector4d):
    return sc.index_add((x * x + 1.0).block(), at, delta)

  assert not _bulk_stores(main_proc(lower_function(update_private)), ProgramOp.LOAD, 64)
  x = np.arange(64, dtype=float)
  delta, at = np.array([1.0, 2.0, 4.0, 8.0]), np.array([2, 2, -1, 64])
  expect = x * x + 1.0
  np.add.at(expect, at[:2], delta[:2])
  np.testing.assert_array_equal(update_private(x, at, delta), expect)


@needs_cc
def test_two_updates_of_one_carry_do_not_share_its_storage() -> None:
  """The second update starts from the carry, so its storage must not show the first update, which it reads."""
  entry = Annotated[sc.DenseTensor, sc.TensorType((1,), sc.dtypes.int64)]
  at = partial(sc.gather, mode="promise_in_bounds")
  put = partial(sc.scatter, combine="set", mode="promise_in_bounds")

  @sc.function
  def step(c: Annotated[sc.VectorXd, 40], t: entry) -> Annotated[sc.VectorXd, 40]:
    first = put(c, t, at(c, t + 1) * 0.5)
    return put(c, t + 3, at(first, t) * 0.25 + first.sum())

  @sc.function
  def run(x: Annotated[sc.VectorXd, 40]) -> Annotated[sc.VectorXd, 40]:
    return sc.scan(step, x, (sc.const(np.arange(7).reshape(7, 1)),), length=7)[0]

  expect = x = np.random.default_rng(0).normal(size=40)
  for t in range(7):
    first, expect = expect.copy(), expect.copy()
    first[t] = expect[t + 1] * 0.5
    expect[t + 3] = first[t] * 0.25 + first.sum()
  np.testing.assert_allclose(run(x), expect, rtol=1e-13)


@needs_cc
def test_call_slice_survives_an_in_place_update_to_its_source() -> None:
  @sc.function
  def combine(before: Annotated[sc.VectorXd, 30], after: Annotated[sc.VectorXd, 32]):
    return (before * 3.0 + after[1:-1]).block()

  @sc.function
  def update(x: Annotated[sc.VectorXd, 32], at: Annotated[sc.DenseTensor, sc.TensorType((30,), sc.dtypes.int64)], delta: Annotated[sc.VectorXd, 30]):
    base = (x + 1.0).block()
    window = base[1:-1]
    return combine(window, sc.index_add(base, at, delta))

  x = np.arange(32.0)
  at = np.arange(1, 31)
  delta = np.arange(30.0, 0.0, -1.0)
  before = x[1:-1] + 1.0
  np.testing.assert_array_equal(update(x, at, delta), before * 3.0 + (before + delta))


def test_vector_map_reads_a_contiguous_window_of_an_entry_input_in_place() -> None:
  @sc.function
  def energy(a: sc.Vector4d):
    return sc.sumsqr(a).block()

  @sc.function
  def mapped(x: Annotated[sc.VectorXd, 34]):
    window = sc.gather(x, np.arange(1, 33)).reshape((8, 4))
    return sc.vmap(energy, 8)(window)

  main = main_proc(lower_function(mapped, vector_width=4))
  (loop,) = (n for n in main.args if n.attrs.get("vector_mapped"))
  assert not any(b.op == ProgramOp.BUFFER and b.attrs["address_space"] == "private" for b in walk_program(main))
  assert {n.args[0].attrs["buffer"] for n in walk_program(loop) if n.op == ProgramOp.LOAD} == {"x"}


@needs_cc
def test_triangular_sweep_does_not_copy_its_carry_to_read_it() -> None:
  from scipy import sparse
  from scipy.sparse.linalg import spsolve_triangular

  size = 512
  matrix = sparse.csr_array(np.eye(size) - 0.2 * np.eye(size, k=-1) + 0.3 * np.eye(size, k=-2))
  rows, cols = matrix.nonzero()
  pattern = CanonicalPattern(matrix.shape, tuple(map(int, rows)), tuple(map(int, cols)))

  @sc.function("triangular")
  def triangular(A: Annotated[sc.AnyTensor, sc.TensorType(matrix.shape, pattern=pattern), sc.CSR], b: Annotated[sc.VectorXd, size]):
    return sc.linalg.solve_triangular(A, b, lower=True, trans=True, unit_diagonal=True)

  program = lower_function(triangular, vector_width=4)
  for proc in program.args:
    for loop in walk_program(proc):
      if loop.op == ProgramOp.FOR and loop.args[0].attrs.get("carried"):
        assert not _bulk_stores(loop, ProgramOp.LOAD, size)
  rhs = np.linspace(0.0, 1.0, size)
  np.testing.assert_allclose(triangular(matrix, rhs), spsolve_triangular(matrix.T, rhs, lower=False, unit_diagonal=True), atol=1e-14)


@needs_cc
@pytest.mark.parametrize("known_first_step", [False, True])
def test_replacement_carry_keeps_its_initial_value_only_if_it_can_take_zero_steps(known_first_step) -> None:
  flag = sc.TensorType((), sc.dtypes.bool_)

  @sc.function("retry_cond")
  def need_retry(carry: Annotated[sc.VectorXd, 64], again: Annotated[sc.Expr[np.ndarray], flag], x: Annotated[sc.VectorXd, 64]):
    return again

  @sc.function("retry_body")
  def retry_body(carry: Annotated[sc.VectorXd, 64], again: Annotated[sc.Expr[np.ndarray], flag], x: Annotated[sc.VectorXd, 64]):
    return (x * x + 1.0).block(), sc.const(False, dtype=sc.dtypes.bool_)

  @sc.function("retry")
  def retry(x: Annotated[sc.VectorXd, 64], again: Annotated[sc.Expr[np.ndarray], flag]):
    init = sc.const(np.zeros(64)), sc.const(True, dtype=sc.dtypes.bool_) if known_first_step else again
    (result, _), _ = sc.while_loop(need_retry, retry_body, init, max_iter=3, params=(x,))
    return result

  prog = lower_function(retry)
  assert bool(_bulk_stores(main_proc(prog), ProgramOp.CONST_FLOAT, 64)) is (not known_first_step)
  x = np.arange(64, dtype=float)
  np.testing.assert_array_equal(retry(x, np.array(True)), x * x + 1.0)
  np.testing.assert_array_equal(retry(x, np.array(False)), x * x + 1.0 if known_first_step else np.zeros(64))


@needs_cc
def test_overwritten_sparse_carry_needs_no_initial_fill() -> None:
  from scipy import sparse

  @sc.function("overwrite_sparse_step")
  def step(previous: Annotated[sc.AnyTensor, _LDL_TYPE], x: Annotated[sc.AnyTensor, _LDL_TYPE]):
    return (x * x).block()

  @sc.function("overwrite_sparse")
  def overwrite_sparse(
    x: Annotated[sc.AnyTensor, _LDL_TYPE, sc.CSR],
  ) -> Annotated[sc.AnyTensor, _LDL_TYPE, "out", sc.CSR]:
    initial = sc.pack(sc.const(np.zeros(_LDL_PATTERN.nnz)), _LDL_PATTERN)
    return sc.scan(step, initial, (sc.broadcast(x),), length=3)[0]

  assert not _bulk_stores(main_proc(lower_function(overwrite_sparse)), ProgramOp.CONST_FLOAT, _LDL_PATTERN.nnz)
  result = overwrite_sparse(sparse.csr_array(_LDL_LOWER))
  assert isinstance(result, sparse.csr_array)
  np.testing.assert_array_equal(result.toarray(), _LDL_LOWER**2)


@needs_cc
def test_a_ping_pong_carry_shares_its_cholesky_pivots() -> None:
  @sc.function("cholesky_step")
  def step(a: Annotated[sc.MatrixXd, (5, 5)]):
    L, _ = sc.linalg.cholesky(a)
    return L @ L.T * 0.5 + sc.const(np.eye(5))

  @sc.function("cholesky_steps")
  def steps(a: Annotated[sc.MatrixXd, (5, 5)]):
    return sc.scan(step, a, length=4)[0].block()

  from scaly.codegen import render_c_module

  assert executed(lower_function(steps))[ProgramOp.SQRT] == 5 * 4
  assert render_c_module(steps).body.count("sqrt(") == 5
  a = np.eye(5) * 4.0 + np.random.default_rng(586).uniform(-0.5, 0.5, (5, 5))
  a = (a + a.T) / 2
  expected = a
  for _ in range(4):
    L = np.linalg.cholesky(expected)
    expected = L @ L.T * 0.5 + np.eye(5)
  np.testing.assert_allclose(steps(a), expected, rtol=1e-14)


@sc.function("shared_stage")
def _shared_stage(x: sc.Vector3d, q: sc.Vector2d) -> Annotated[sc.VectorXd, 6, "y"]:
  a = x[0].sin()
  k = x * a + x[::-1] * x * (q[0] / 6.0)
  b = (k[0] * k[1] + q[1]).cos()
  return sc.concat([k * b, k[::-1] * a])


@sc.function("shared_stages")
def _shared_stages(z: Annotated[sc.MatrixXd, (6, 3)], q: sc.Vector2d):
  return sc.vmap(_shared_stage, 6)(z, sc.broadcast(q))


@needs_cc
@pytest.mark.parametrize("lanes", [1, 4])
def test_a_mapped_stage_computes_what_its_stores_share_once(lanes, monkeypatch, isolated_cache) -> None:
  from scaly.codegen import jit
  from scaly.codegen.toolchain import BuildRecipe

  # Each of the stage's six output stores reads the three elements of ``k``, one addition apiece.
  assert executed(lower_function(_shared_stages))[ProgramOp.ADD] == 6 * (3 + 1)
  monkeypatch.setattr(jit, "native_recipe", lambda _: BuildRecipe(cpu="native", vector_width=lanes))
  _shared_stages.recompile()
  rng = np.random.default_rng(596)
  z, q = rng.uniform(-1.0, 1.0, (6, 3)), rng.uniform(-1.0, 1.0, 2)
  a = np.sin(z[:, :1])
  k = z * a + z[:, ::-1] * z * (q[0] / 6.0)
  b = np.cos(k[:, :1] * k[:, 1:2] + q[1])
  np.testing.assert_allclose(np.asarray(_shared_stages(z, q)), np.concatenate([k * b, k[:, ::-1] * a], axis=1), rtol=1e-14)


@sc.function("gather_stage")
def _gather_stage(x: sc.Vector2d, w: sc.Vector2d, j: Annotated[sc.Expr[np.ndarray], _I64]):
  return sc.stack([sc.gather(x.sin(), j), x[0] + 1.0]), sc.stack([sc.gather(w.cos(), j), w[0] - 1.0])


@sc.function("shared_gathers")
def _shared_gathers(
  x: Annotated[sc.MatrixXd, (6, 2)], w: Annotated[sc.MatrixXd, (6, 2)], j: Annotated[sc.DenseTensor, sc.TensorType((6,), sc.dtypes.int64)]
):
  return sc.vmap(_gather_stage, 6)(x, w, j)


@needs_cc
def test_a_gather_index_two_stores_share_still_differs_across_lanes(monkeypatch, isolated_cache) -> None:
  from scaly.codegen import jit
  from scaly.codegen.toolchain import BuildRecipe

  monkeypatch.setattr(jit, "native_recipe", lambda _: BuildRecipe(cpu="native", vector_width=4))
  x = np.arange(12.0).reshape(6, 2) / 8
  w, j, rows = x + 2.0, np.array([0, 1, 0, 1, 1, 0]), np.arange(6)
  first, second = _shared_gathers(x, w, j)
  np.testing.assert_allclose(np.asarray(first), np.stack([np.sin(x[rows, j]), x[:, 0] + 1.0], axis=1), rtol=1e-14)
  np.testing.assert_allclose(np.asarray(second), np.stack([np.cos(w[rows, j]), w[:, 0] - 1.0], axis=1), rtol=1e-14)


def test_a_vectorized_mapped_stage_runs_its_invariants_once_before_the_map() -> None:
  import re

  from scaly.codegen.c import render_program_c

  prog = lower_function(_shared_stages, vector_width=4)
  (stage,) = (n for n in walk_program(prog) if n.op == ProgramOp.FOR and n.attrs.get("vector_mapped"))
  sixths = [n for n in walk_program(main_proc(prog)) if n.op == ProgramOp.DIV and n.args[1].attrs.get("value") == 6.0]
  assert sixths and not set(sixths) & set(walk_program(stage))
  helper = re.search(rf"void {stage.attrs['vector_helper']}\(.*?\n}}", render_program_c(prog, _shared_stages.instantiate()), re.DOTALL)
  assert helper is not None
  # The stage reads the broadcast ``q[1]`` once per vector iteration and fills no lane from it one by one.
  assert re.findall(r"\bq\[[^\]]*\]", helper.group()) == ["q[1]"]
  assert not re.search(r"\[k\] = q\[", helper.group())
  # Once the stage forwards what it stores, no private buffer is left that nothing reads.
  loaded = {n.args[0].attrs["buffer"] for n in walk_program(prog) if n.op == ProgramOp.LOAD}
  assert all(buf.attrs["name"] in loaded for buf in _privates(prog))


@sc.function("shooting_stage")
def _shooting_stage(x: sc.Vector3d, u: sc.Vector1d, y: sc.Vector3d) -> Annotated[sc.Vector3d, "e"]:
  return y - x - 0.1 * sc.stack([x[1] * u[0], (x[0] * x[2]).sin(), x[1].cos() * u[0]])


def _shooting_hessian(stages: int, written: str = "stages") -> sc.Function:
  """The Lagrangian Hessian of a multiple-shooting problem whose stages overlap, as on ``chain``. Its cost is written as a
  loop over the stages, as one sum of squares, as a sum, or is absent."""

  @sc.function(f"shooting_{stages}_{written}")
  def problem(z: Annotated[sc.VectorXd, 4 * stages + 3]) -> sc.Tup[Annotated[sc.AnyTensor, "f"], Annotated[sc.VectorXd, 3 * stages, "g"]]:
    cost = {"squares": sc.sumsqr(z), "sum": z.sum()}.get(written, sc.const(0.0))
    if written == "stages":
      for k in range(stages):
        cost = cost + sc.sumsqr(z[4 * k + 1 : 4 * k + 4])
    return sc.tup(cost, sc.vmap(_shooting_stage, stages)(sc.window(z, 0, 4), sc.window(z, 3, 4), sc.window(z, 4, 4)).ravel())

  return problem.factory(f"shooting_{stages}_{written}_hess", ["z", "lam:f", "lam:g"], [sc.factory.SpHess("gamma", "z")], aux={"gamma": ["f", "g"]})


def _np_shooting_hessian(z: np.ndarray, lam_f: float, lam_g: np.ndarray, written: str = "stages") -> np.ndarray:
  stages = len(lam_g) // 3
  hess = 2.0 * lam_f * np.eye(len(z)) if written == "squares" else np.zeros((len(z), len(z)))
  for k in range(stages):
    at = 4 * k
    if written == "stages":
      hess[at + 1 : at + 4, at + 1 : at + 4] += 2.0 * lam_f * np.eye(3)
    x, u, (l0, l1, l2) = z[at : at + 3], z[at + 3], -0.1 * lam_g[3 * k : 3 * k + 3]
    t = x[0] * x[2]
    block = np.zeros((4, 4))
    block[1, 3] = block[3, 1] = l0 - l2 * np.sin(x[1])
    block[0, 0], block[2, 2] = -l1 * np.sin(t) * x[2] ** 2, -l1 * np.sin(t) * x[0] ** 2
    block[0, 2] = block[2, 0] = l1 * (np.cos(t) - np.sin(t) * t)
    block[1, 1] = -l2 * np.cos(x[1]) * u
    hess[at : at + 4, at : at + 4] += block
  return hess


@needs_cc
@pytest.mark.parametrize("vector_width", [1, 4])
@pytest.mark.parametrize("written", ["stages", "squares", "sum", "none"])
def test_a_mapped_hessian_packs_each_stage_without_a_horizon_slab(monkeypatch, isolated_cache, written: str, vector_width: Literal[1, 4]) -> None:
  from scaly.codegen import jit
  from scaly.codegen.toolchain import BuildRecipe

  scratch = [
    sorted(int(np.prod(b.attrs["shape"])) for b in _privates(lower_function(_shooting_hessian(n, written), vector_width=vector_width)))
    for n in (8, 16)
  ]
  assert scratch[0] == scratch[1]
  monkeypatch.setattr(jit, "native_recipe", lambda _: BuildRecipe(cpu="native", vector_width=vector_width))
  rng = np.random.default_rng(595)
  z, lam_f, lam_g = rng.normal(size=4 * 9 + 3), 0.7, rng.normal(size=3 * 9)
  result = _shooting_hessian(9, written)(z, lam_f, lam_g)
  np.testing.assert_allclose(result.toarray(), _np_shooting_hessian(z, lam_f, lam_g, written), rtol=1e-13, atol=1e-14)


@sc.function("tracking_step")
def _tracking_step(z: Annotated[sc.VectorXd, 3], znext: Annotated[sc.VectorXd, 3], p: Annotated[sc.VectorXd, 1]) -> Annotated[sc.AnyTensor, "g"]:
  return sc.stack([z[0] + p[0] * z[1].sin() * z[2], z[1] + z[2] * z[0].cos()]) - znext[:2]


@sc.function("tracking_bound")
def _tracking_bound(z: Annotated[sc.VectorXd, 3], ref: Annotated[sc.VectorXd, 2]) -> Annotated[sc.AnyTensor, "h"]:
  return sc.stack([(z[0] - ref[0]) * (z[1] - ref[1]).sin()])


@sc.function("tracking_residual")
def _tracking_residual(z: Annotated[sc.VectorXd, 3], ref: Annotated[sc.VectorXd, 2]) -> Annotated[sc.AnyTensor, "r"]:
  return sc.stack([z[2], ref[1].cos() * (z[0] - ref[0]) + ref[1].sin() * z[1], z[1] - ref[1]])


@sc.function("tracking_five_residuals")
def _tracking_five_residuals(z: Annotated[sc.VectorXd, 3], ref: Annotated[sc.VectorXd, 2]) -> Annotated[sc.AnyTensor, "r"]:
  ahead = ref[1].cos() * (z[0] - ref[0]) + ref[1].sin() * z[1]
  aside = ref[1].cos() * z[1] - ref[1].sin() * (z[0] - ref[0])
  return sc.stack([z[2] - ref[0].tanh(), z[2] * 2.0 - z[0], ahead, aside, z[1] - ref[1]])


_TrackingCost = bool | Literal["split", "five"]


def _tracking_weights(stages: int, terminal: _TrackingCost) -> np.ndarray:
  """The last stage weighs its state more. Without a ``terminal`` cost of its own, the first weighs only its control, as in ``race_cars``."""
  if terminal == "five":
    return np.array([[0.5, 2, 0, 0, 0]] + [[0.5, 2, 3, 4, 5]] * (stages - 1) + [[0.5, 2, 30, 40, 50]])
  weights = np.tile([0.5, 2.0, 3.0], (stages + 1, 1))
  weights[-1, 1:] = 20.0, 30.0
  if terminal is not True:
    weights[0, 1:] = 0.0
  return weights


def _tracking_hessian(stages: int, terminal: _TrackingCost) -> sc.Function:
  """The Lagrangian Hessian of a tracking problem whose dynamics, cost and bounds run over the stages 0..N-1, 0..N and 1..N."""

  @sc.function(f"tracking_{stages}")
  def problem(
    z: Annotated[sc.VectorXd, 3 * (stages + 1)], p: Annotated[sc.VectorXd, 2 * (stages + 1) + 1]
  ) -> sc.Tup[Annotated[sc.AnyTensor, "f"], Annotated[sc.VectorXd, 3 * stages, "g"]]:
    residual = _tracking_five_residuals if terminal == "five" else _tracking_residual
    residuals = sc.vmap(residual, stages + 1)(sc.window(z, 0, 3), sc.window(p, 0, 2))
    steps = sc.vmap(_tracking_step, stages)(sc.window(z, 0, 3), sc.window(z, 3, 3), sc.window(p, 2 * (stages + 1), 0))
    bounds = sc.vmap(_tracking_bound, stages)(sc.window(z, 3, 3), sc.window(p, 2, 2))
    weights = _tracking_weights(stages, terminal)
    if terminal == "split":
      cost = 0.5 * residuals[0, 0] ** 2 + (sc.const(weights[1]) * residuals[1:-1] ** 2).sum() + (sc.const(weights[-1]) * residuals[-1] ** 2).sum()
    elif terminal is True:
      cost = (sc.const(weights[0]) * residuals[:-1] ** 2).sum() + (sc.const(weights[-1]) * residuals[-1] ** 2).sum()
    elif terminal == "five":
      cost = (sc.const(weights) * residuals**2).sum()
    else:
      cost = (sc.const(weights) * residuals * residuals).sum()
    return sc.tup(cost, sc.concat([steps.ravel(), bounds.ravel()]))

  return problem.factory(f"tracking_{stages}_hess", ["z", "p", "lam:f", "lam:g"], [sc.factory.SpHess("gamma", "z")], aux={"gamma": ["f", "g"]})


def _np_tracking_hessian(z: np.ndarray, p: np.ndarray, lam_f: float, lam_g: np.ndarray, terminal: _TrackingCost) -> np.ndarray:
  stages = len(lam_g) // 3
  hess, weights = np.zeros((len(z), len(z))), _tracking_weights(stages, terminal)
  for k in range(stages + 1):
    (a, b, c), ref = z[3 * k : 3 * k + 3], p[2 * k : 2 * k + 2]
    cos, sin = np.cos(ref[1]), np.sin(ref[1])
    rows = np.array(
      [[0, 0, 1], [-1, 0, 2], [cos, sin, 0], [-sin, cos, 0], [0, 1, 0]] if terminal == "five" else [[0, 0, 1], [cos, sin, 0], [0, 1, 0]]
    )
    block = 2.0 * lam_f * rows.T @ np.diag(weights[k]) @ rows
    if k < stages:
      l0, l1 = lam_g[2 * k : 2 * k + 2]
      block[0, 0] -= l1 * c * np.cos(a)
      block[1, 1] -= l0 * p[-1] * np.sin(b) * c
      block[[0, 2], [2, 0]] -= l1 * np.sin(a)
      block[[1, 2], [2, 1]] += l0 * p[-1] * np.cos(b)
    if k > 0:
      multiplier = lam_g[2 * stages + k - 1]
      block[[0, 1], [1, 0]] += multiplier * np.cos(b - ref[1])
      block[1, 1] -= multiplier * (a - ref[0]) * np.sin(b - ref[1])
    hess[3 * k : 3 * k + 3, 3 * k : 3 * k + 3] = block
  return hess


@needs_cc
@pytest.mark.parametrize("vector_width", [1, 4])
@pytest.mark.parametrize("terminal", [False, True, "split", "five"])
def test_mapped_stages_over_shifted_ranges_pack_one_hessian_without_a_horizon_slab(
  monkeypatch, isolated_cache, terminal: _TrackingCost, vector_width: Literal[1, 4]
) -> None:
  from scaly.codegen import jit
  from scaly.codegen.toolchain import BuildRecipe

  scratch = [
    sorted(int(np.prod(b.attrs["shape"])) for b in _privates(lower_function(_tracking_hessian(n, terminal), vector_width=vector_width)))
    for n in (8, 16)
  ]
  monkeypatch.setattr(jit, "native_recipe", lambda _: BuildRecipe(cpu="native", vector_width=vector_width))
  rng = np.random.default_rng(619)
  for n in (8, 16) if isinstance(terminal, str) else (9,):
    args = rng.normal(size=3 * (n + 1)), rng.normal(size=2 * (n + 1) + 1), 0.7, rng.normal(size=3 * n)
    np.testing.assert_allclose(_tracking_hessian(n, terminal)(*args).toarray(), _np_tracking_hessian(*args, terminal), rtol=1e-13, atol=1e-13)
  if isinstance(terminal, str):
    assert sum(scratch[0]) == sum(scratch[1])
  else:
    assert scratch[0] == scratch[1]


def test_a_fused_stage_stores_only_the_entries_its_packing_reads() -> None:
  # Eight stages, each a 21-entry result, packed into 64 entries: writing every result entry would take more.
  assert executed(lower_function(_shooting_hessian(8)))[ProgramOp.STORE] < 8 * 21 + 64


@sc.function("six_stage")
def _six_stage(x: sc.Vector4d) -> Annotated[sc.VectorXd, 6, "y"]:
  return sc.concat([x.sin(), (x[:2] * x[2:]).cos()])


def _np_six_stage(x: np.ndarray) -> np.ndarray:
  return np.concatenate([np.sin(x), np.cos(x[..., :2] * x[..., 2:])], axis=-1)


_PACK, _SECOND = np.array([5, 0, 3]), np.array([1, 1, 4])


@sc.function("mapped_twice")
def _mapped_twice(z: Annotated[sc.MatrixXd, (8, 4)], w: Annotated[sc.MatrixXd, (8, 4)]):
  return (sc.gather(sc.vmap(_six_stage, 8)(z), _PACK, axis=1) * 2.0).ravel(), sc.vmap(_six_stage, 8)(w)


@sc.function("table_again")
def _table_again(z: Annotated[sc.MatrixXd, (8, 4)], w: Annotated[sc.VectorXd, 6]):
  r = sc.vmap(_six_stage, 8)(z)
  return (sc.gather(r, _PACK, axis=1) + sc.gather(r, _SECOND, axis=1)).ravel(), sc.gather(w, _PACK).cos() + sc.gather(w, _SECOND)


@needs_cc
@pytest.mark.parametrize("lanes", [1, 4])
def test_a_stage_function_mapped_twice_keeps_what_its_second_call_needs(lanes, monkeypatch, isolated_cache) -> None:
  from dataclasses import replace

  from scaly.codegen import jit

  native = jit.native_recipe
  monkeypatch.setattr(jit, "native_recipe", lambda command: replace(native(command), vector_width=lanes))
  _mapped_twice.recompile()
  _table_again.recompile()
  z, w = np.random.default_rng(3).normal(size=(2, 8, 4))
  packed, whole = _mapped_twice(z, w)
  np.testing.assert_allclose(np.asarray(packed), 2.0 * _np_six_stage(z)[:, _PACK].ravel(), rtol=1e-14)
  np.testing.assert_allclose(np.asarray(whole), _np_six_stage(w), rtol=1e-14)
  r, w = _np_six_stage(z), w.ravel()[:6]
  packed, picked = _table_again(z, w)
  np.testing.assert_allclose(np.asarray(packed), (r[:, _PACK] + r[:, _SECOND]).ravel(), rtol=1e-14)
  np.testing.assert_allclose(np.asarray(picked), np.cos(w[_PACK]) + w[_SECOND], rtol=1e-14)


@sc.function("square_stage")
def _square_stage(x: sc.Expr[np.ndarray]):
  return (x * x + 1).block()


_RAGGED = np.repeat(np.arange(8), [1, 2, 9, 3, 12, 2, 1, 9])


@sc.function("ragged_sums")
def _ragged_sums(x: Annotated[sc.VectorXd, 8], a: Annotated[sc.VectorXd, len(_RAGGED)]):
  return (sc.vmap(_square_stage, 8)(x) + sc.index_add(sc.const(np.zeros(8)), _RAGGED, a)).block()


@needs_cc
def test_a_sum_whose_length_varies_by_stage_stays_out_of_the_lanes(monkeypatch, isolated_cache) -> None:
  from scaly.codegen import jit
  from scaly.codegen.toolchain import BuildRecipe

  monkeypatch.setattr(jit, "native_recipe", lambda _: BuildRecipe(cpu="native", vector_width=4))
  x, a = np.arange(8.0), np.arange(1.0, len(_RAGGED) + 1)
  np.testing.assert_allclose(np.asarray(_ragged_sums(x, a)), x * x + 1 + np.bincount(_RAGGED, a), rtol=1e-14)


@sc.function("printing_stage")
def _printing_stage(x: sc.Expr[np.ndarray]):
  return 2 * sc.print("stage={}", x)


@sc.function("printing_stages")
def _printing_stages(x: sc.Vector4d, y: sc.Vector4d):
  return sc.vmap(_printing_stage, 4)(x) + sc.print("other={}", y)


@needs_cc
def test_a_fused_store_keeps_the_mapped_calls_prints_first(capfd, isolated_cache) -> None:
  x = np.arange(4.0)
  np.testing.assert_array_equal(_printing_stages(x, x), 3 * x)
  assert capfd.readouterr().out.splitlines()[0] == "stage=0"
