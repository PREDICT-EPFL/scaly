"""Scalar expansion preserves tensor indexing, call boundaries, and derivative values."""

from __future__ import annotations

import math
import tracemalloc

from scaly.ir.expr import _scatter_zero

import numpy as np
from scipy import sparse
import pytest

from scaly.function.sugar import _mapped_call
import scaly as sc
from scaly.codegen.aot import render_c_source
from scaly.ir import program as p
from scaly.ir.program import ProgramNode, ProgramOp, walk_program
from scaly.ir.types import Lowering, dtypes
from scaly.passes.arith import fold_program
from scaly.passes.lowering import lower_function, main_proc
from scaly.passes.program.scalarize import (
  AUTO_EXPANSION_WORK_PER_PROC,
  AUTO_SCALAR_GROWTH_PER_PROGRAM,
  AUTO_SCALAR_OPS_PER_PROC,
  scalarize_program,
)
from scaly.passes.program import scalarize
from scaly.passes.program.coalesce_stores import coalesce_stores
from scaly.passes.program.prepare_scalar import prepare_scalar_expressions
from scaly.passes.program.scheduling import MAX_SCALAR_DEPTH


def _fold(op: ProgramOp, args: tuple[ProgramNode, ...], dtype) -> ProgramNode:
  return fold_program(ProgramNode(op, args, dtype=dtype))


def _body(proc: ProgramNode) -> tuple[ProgramNode, ...]:
  return proc.args[proc.attrs["param_count"] :]


def _assert_scalar(proc: ProgramNode) -> None:
  assert proc.attrs.get("scalarized")
  assert all(n.op not in {ProgramOp.FOR, ProgramOp.CALL, ProgramOp.BUFFER} for stmt in _body(proc) for n in walk_program(stmt))


def _depth(node: ProgramNode) -> int:
  return 1 + max((_depth(arg) for arg in node.args), default=0)


def test_final_preparation_bounds_values_indices_and_call_offsets() -> None:
  x = p.buffer("_h0", dtypes.float64, (4,))
  y = p.buffer("y", dtypes.float64, (4,))
  index = p.const_int(0)
  for _ in range(MAX_SCALAR_DEPTH + 4):
    index = p.add(index, p.const_int(0))
  value = p.load(p.view(x, [index]))
  for _ in range(MAX_SCALAR_DEPTH + 4):
    value = ProgramNode(ProgramOp.SIN, (value,), dtype=value.dtype)
  body = [p.store(p.view(y, [index]), value), p.call("callee", [p.view(x, [index]), y])]
  raw = p.proc("prepared", [x, y], body)
  prepared = prepare_scalar_expressions(p.program([raw])).args[0]
  assert any(stmt.op == ProgramOp.ASSIGN for stmt in _body(prepared))
  assert all(_depth(arg) <= MAX_SCALAR_DEPTH + 1 for stmt in _body(prepared) for arg in stmt.args)


def test_final_preparation_preserves_range_frequency_and_loop_scope() -> None:
  x = p.buffer("x", dtypes.float64, (1,))
  n = p.buffer("n", dtypes.int64, (1,))
  y = p.buffer("y", dtypes.float64, (1,))
  bound = p.load(p.view(x, [p.const_int(0)]))
  bound_int = p.load(p.view(n, [p.const_int(0)]))
  rng = p.range_("i", p.add(bound_int, p.const_int(0)), p.add(bound_int, p.const_int(1)), step=p.add(bound_int, p.const_int(2)))
  value = bound
  for _ in range(MAX_SCALAR_DEPTH + 4):
    value = ProgramNode(ProgramOp.SIN, (value,), dtype=value.dtype)
  loop = p.for_(rng, [p.store(p.view(y, [p.const_int(0)]), value)])
  prepared = prepare_scalar_expressions(p.program([p.proc("loop", [x, n, y], [loop])])).args[0]
  final_loop = _body(prepared)[0]
  assert final_loop.op == ProgramOp.FOR and final_loop.args[0] is rng
  assert any(stmt.op == ProgramOp.ASSIGN for stmt in final_loop.args[1:])


def test_final_preparation_normalizes_names_once_per_procedure(monkeypatch) -> None:
  import scaly.passes.program.prepare_scalar as prepare_module

  calls = 0
  original = prepare_module.c_ident

  def counted(name: str) -> str:
    nonlocal calls
    calls += 1
    return original(name)

  monkeypatch.setattr(prepare_module, "c_ident", counted)
  x = p.buffer("x", dtypes.float64, (1,))
  y = p.buffer("y", dtypes.float64, (300,))
  load = p.load(p.view(x, [p.const_int(0)]))
  repeated = p.add(load, load)
  body = [p.store(p.view(y, [p.const_int(i)]), repeated) for i in range(300)]
  prepare_module.prepare_scalar_expressions(p.program([p.proc("many", [x, y], body)]))
  assert calls < 1000


def test_store_pair_selection_is_explicit_and_respects_dependencies() -> None:
  x = p.buffer("x", dtypes.float64, (4,))
  y = p.buffer("y", dtypes.float64, (4,))
  at = lambda buf, i: p.view(buf, [p.const_int(i)])
  safe = p.proc("safe", [x, y], [p.store(at(y, 0), p.load(at(x, 0))), p.store(at(y, 1), p.load(at(x, 1)))])
  dependent = p.proc("dependent", [y], [p.store(at(y, 2), p.const_float(1)), p.store(at(y, 3), p.load(at(y, 2)))])
  alias = ProgramNode(ProgramOp.BUFFER, (), {**y.attrs, "name": "alias", "alias_of": "y", "alias_offset": 0}, dtype=y.dtype)
  late_alias = p.proc("late_alias", [y], [p.store(at(y, 0), p.const_float(1)), p.store(at(y, 1), p.load(at(alias, 0))), alias])
  result = coalesce_stores(p.program([safe, dependent, late_alias]))
  assert _body(result.args[0])[0].op == ProgramOp.STORE_PAIR
  assert [stmt.op for stmt in _body(result.args[1])] == [ProgramOp.STORE, ProgramOp.STORE]
  assert [stmt.op for stmt in _body(result.args[2])] == [ProgramOp.STORE, ProgramOp.STORE, ProgramOp.BUFFER]


@pytest.mark.parametrize("hint", ["auto", "scalar", "block"])
def test_hint_selects_callee_without_expanding_mapped_horizon(hint: Lowering) -> None:
  @sc.function(sc.arg("x", 3), outputs=sc.arg("out0"), name="hint_stage")
  def stage(x: sc.Expr) -> sc.Expr:
    return (x.sin() + x * x).with_lowering(hint)

  procs = []
  for length in (3, 41):
    fn = sc.function(sc.arg("z", 3 * length), outputs=sc.arg("out0", 3 * length), name="hint_map")(lambda z: _mapped_call(stage, length, [(z, 0, 3)]))
    observed = {}
    prog = lower_function(fn, observe=lambda name, program: observed.__setitem__(name, program))
    callee = observed["pass:scalarize"].args[0]
    if hint in {"auto", "scalar"}:
      _assert_scalar(callee)
    else:
      assert not callee.attrs.get("scalarized")
      assert any(n.op == ProgramOp.FOR for n in _body(callee))
    root = main_proc(prog)
    assert not root.attrs.get("scalarized")
    loops = [s for s in _body(root) if s.op == ProgramOp.FOR]
    assert len(loops) == 1 and loops[0].args[0].args[1].attrs["value"] == length
    data = np.linspace(-0.7, 1.2, 3 * length)
    np.testing.assert_allclose(fn(data), np.sin(data) + data * data, rtol=1e-14, atol=1e-14)
    procs.append(callee)
  assert procs[0] is procs[1]


def test_explicit_scalar_root_and_block_precedence(monkeypatch) -> None:
  monkeypatch.setenv("SCALY_VECTOR_LIBM", "none")
  scalar = sc.function(sc.arg("x", 4), outputs=sc.arg("out0"), name="explicit_scalar")(lambda x: (x.sin() + x * x).scalar())
  _assert_scalar(main_proc(lower_function(scalar)))
  blocked = sc.function(sc.arg("x", 4), outputs=sc.arg("out0"), name="blocked")(lambda x: (x.sin().block() + x * x).scalar())
  assert not main_proc(lower_function(blocked)).attrs.get("scalarized")
  data = np.arange(4, dtype=float) / 3
  np.testing.assert_array_equal(scalar(data), blocked(data))


def test_scalarization_can_be_reapplied_to_its_result() -> None:
  fn = sc.function(sc.arg("x", 3), outputs=sc.arg("out0"), name="repeated_pass")(lambda x: (x.sin() * x.sin()).scalar())
  prog = lower_function(fn)
  _assert_scalar(main_proc(prog))
  assert scalarize_program(prog) is prog


def _policy_proc(name: str, count: int, *, arithmetic: bool = True, lowering: Lowering = "auto") -> ProgramNode:
  x, y = (p.buffer(label, dtypes.float64, (count,)) for label in (f"{name}_x", f"{name}_y"))
  i = p.var(f"{name}_i", dtypes.int64)
  source = p.load(p.view(x, [i]))
  value = p.add(source, p.const_float(1.0)) if arithmetic else source
  loop = p.for_(p.range_(i.attrs["name"], 0, count), [p.store(p.view(y, [i]), value)])
  raw = p.proc(name, [x, y], [loop])
  return ProgramNode(raw.op, raw.args, {**raw.attrs, "input_count": 1, "scalarize_mode": "procedure", "lowering": lowering}, dtype=raw.dtype)


def test_auto_uses_folded_scalar_operations_instead_of_tensor_shape() -> None:
  accepted = scalarize_program(p.program([_policy_proc("accepted", AUTO_SCALAR_OPS_PER_PROC)])).args[0]
  rejected = scalarize_program(p.program([_policy_proc("rejected", AUTO_SCALAR_OPS_PER_PROC + 1)])).args[0]
  explicit = scalarize_program(p.program([_policy_proc("explicit_large", AUTO_SCALAR_OPS_PER_PROC + 1, lowering="scalar")])).args[0]
  _assert_scalar(accepted)
  assert not rejected.attrs.get("scalarized")
  _assert_scalar(explicit)

  @sc.function(sc.arg("x", 64), outputs=sc.arg("out0"), name="costly_stage")
  def stage(x: sc.Expr) -> sc.Expr:
    for _ in range(AUTO_SCALAR_OPS_PER_PROC // 64 + 1):
      x = x.sin()
    return x

  outer = sc.function(sc.arg("x", 64), outputs=sc.arg("out0"), name="costly_outer")(lambda x: stage(x))
  assert not lower_function(outer).args[0].attrs.get("scalarized")


def test_auto_code_growth_counts_output_stores_and_aggregates_across_procs() -> None:
  copy = _policy_proc("large_copy", AUTO_SCALAR_GROWTH_PER_PROGRAM + 1, arithmetic=False)
  assert scalarize_program(p.program([copy])).args[0] is copy
  procs = [_policy_proc(f"aggregate_{i}", 2000) for i in range(5)]
  scalarized = scalarize_program(p.program(procs)).args
  assert all(proc.attrs.get("scalarized") for proc in scalarized[:4])
  assert not scalarized[4].attrs.get("scalarized")

  explicit = _policy_proc("explicit_capacity", 6000, lowering="scalar")
  auto = _policy_proc("auto_after_explicit", 3000)
  scalarized = scalarize_program(p.program([explicit, auto])).args
  _assert_scalar(scalarized[0])
  assert scalarized[1] is auto


def test_auto_counts_shared_post_fold_computation_once(monkeypatch) -> None:
  import scaly.passes.program.scalarize as scalarize

  folds = 0
  original = scalarize.fold_program

  def counted(node):
    nonlocal folds
    folds += 1
    return original(node)

  monkeypatch.setattr(scalarize, "fold_program", counted)
  count = 5000
  x, y = (p.buffer(name, dtypes.float64, (size,)) for name, size in (("shared_x", 1), ("shared_y", count)))
  i = p.var("shared_i", dtypes.int64)
  shared = ProgramNode(ProgramOp.SIN, (p.load(p.view(x, [p.const_int(0)])),), dtype=dtypes.float64)
  loop = p.for_(p.range_(i.attrs["name"], 0, count), [p.store(p.view(y, [i]), p.add(shared, p.const_float(0)))])
  raw = p.proc("shared_computation", [x, y], [loop])
  proc = ProgramNode(raw.op, raw.args, {**raw.attrs, "input_count": 1, "scalarize_mode": "procedure", "lowering": "auto"}, dtype=raw.dtype)
  scalarized = scalarize_program(p.program([proc])).args[0]
  _assert_scalar(scalarized)
  nodes = {node for stmt in _body(scalarized) for node in walk_program(stmt)}
  assert sum(node.op == ProgramOp.SIN for node in nodes) == 1
  assert not any(node.op == ProgramOp.ADD for node in nodes)
  assert folds == 2


def test_auto_preflight_bounds_buffer_materialization() -> None:
  scratch = p.buffer("huge_scratch", dtypes.float64, (AUTO_EXPANSION_WORK_PER_PROC + 1,), address_space="private")
  raw = p.proc("huge_allocation", [], [scratch])
  proc = ProgramNode(raw.op, raw.args, {**raw.attrs, "input_count": 0, "scalarize_mode": "procedure", "lowering": "auto"}, dtype=raw.dtype)
  assert scalarize_program(p.program([proc])).args[0] is proc


def test_auto_rejects_call_when_callee_exceeds_budget() -> None:
  callee = _policy_proc("expensive_callee", AUTO_SCALAR_OPS_PER_PROC + 1)
  x, y = (p.buffer(name, dtypes.float64, (AUTO_SCALAR_OPS_PER_PROC + 1,)) for name in ("caller_x", "caller_y"))
  raw = p.proc("caller", [x, y], [p.call(callee.attrs["name"], [x, y])])
  caller = ProgramNode(raw.op, raw.args, {**raw.attrs, "input_count": 1, "scalarize_mode": "procedure", "lowering": "auto"}, dtype=raw.dtype)
  result = scalarize_program(p.program([callee, caller]))
  assert result.args == (callee, caller)


def test_views_broadcast_gather_and_scatter() -> None:
  @sc.function(sc.arg("x", (3, 4)), outputs=sc.group(sc.arg("out0"), sc.arg("out1")), name="views")
  def fn(x: sc.Expr) -> tuple[sc.Expr, sc.Expr]:
    sliced = x[::-1, 1::2]
    broadcast = sliced + x[1:2, 1::2]
    moved = sc.concat([broadcast.T, sliced.T], axis=1).reshape((12,))
    gathered = sc.gather(moved, np.array([[11, 0, 4], [3, 9, 1]]))
    scattered = _scatter_zero(gathered.reshape((6,)), np.array([3, 1, 4, 0, 5, 2]), (7,))
    return sc.stack([scattered, scattered * 2], axis=1).scalar(), x[1:, :][1:, 1:3]

  _assert_scalar(main_proc(lower_function(fn)))
  data = np.arange(12, dtype=float).reshape(3, 4) / 7
  s = data[::-1, 1::2]
  moved_np = np.concatenate([(s + data[1:2, 1::2]).T, s.T], axis=1).reshape(-1)
  result = np.zeros(7)
  result[[3, 1, 4, 0, 5, 2]] = moved_np[[11, 0, 4, 3, 9, 1]]
  actual, alias = fn(data)
  np.testing.assert_array_equal(actual, np.stack([result, result * 2], axis=1))
  np.testing.assert_array_equal(alias, data[2:, 1:3])


@pytest.mark.default_lowering("Range IR scalarizes with #560")
def test_scalar_constants_cse_and_expression_trees() -> None:
  @sc.function(sc.arg("v0", 3), outputs=sc.arg("out0", 3), name="folded")
  def fn(x: sc.Expr) -> sc.Expr:
    a = sc.gather(x, np.array([2, 0, 2])).sin()
    b = sc.gather(x, np.array([0, 2, 0])).sin()
    masked = a * sc.const([1.0, 0.0, 2.0]) + b * sc.const([0.0, 1.0, 0.0])
    constants = sc.const([0.0, 1.0, 2.0]).sin()
    return (masked + constants).scalar()

  proc = main_proc(lower_function(fn))
  _assert_scalar(proc)
  nodes = {n for s in _body(proc) for n in walk_program(s)}
  assert sum(n.op == ProgramOp.SIN for n in nodes) == 1
  assert all(n.attrs["target"] != "v0" for n in _body(proc) if n.op == ProgramOp.ASSIGN)
  source = render_c_source(fn, lanes=1)
  assert "static const" not in source
  assert source.count("sin(") == 1
  assert any(s.op == ProgramOp.STORE and s.args[1].op == ProgramOp.ADD and s.args[1].args[0].op == ProgramOp.MUL for s in _body(proc))
  data = np.array([0.2, -0.4, 0.9])
  np.testing.assert_allclose(fn(data), np.sin(data[2]) * np.array([1, 1, 2]) + np.sin([0, 1, 2]), rtol=1e-14, atol=1e-14)


@pytest.mark.default_lowering("Range IR scalarizes with #560")
@pytest.mark.parametrize("intermediate", [False, True])
def test_known_zero_entries_skip_arithmetic_and_still_initialize_outputs(intermediate: bool) -> None:
  mask = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
  scale = np.array([[2.0, np.nan, 3.0], [np.inf, 5.0, np.nan]])

  @sc.function(sc.arg("x", (2, 3)), outputs=sc.arg("y", (2, 3)))
  def fn(x):
    product = (x * sc.const(mask)) * sc.const(scale)
    return (product.sin() + 1 if intermediate else product).scalar()

  observed = {}
  lower_function(fn, observe=observed.__setitem__)
  proc = main_proc(observed["pass:scalarize"])
  _assert_scalar(proc)
  stores = [s for s in _body(proc) if s.op == ProgramOp.STORE]
  assert len(stores) == 6
  if not intermediate:
    assert sum(s.args[1].op == ProgramOp.CONST_FLOAT and s.args[1].attrs["value"] == 0 for s in stores) == 3
  for data in (np.arange(6.0).reshape(2, 3) / 7, np.full((2, 3), -0.3)):
    expected = np.zeros((2, 3))
    active = mask != 0
    expected[active] = data[active] * scale[active]
    if intermediate:
      expected = np.sin(expected) + 1
    np.testing.assert_allclose(fn(data), expected, rtol=1e-14, atol=1e-14)


@pytest.mark.default_lowering("Range IR scalarizes and folds known zeros with #560")
def test_known_zeros_in_nested_mapped_calls_use_local_output_coordinates() -> None:
  @sc.function(sc.arg("x", 3), outputs=sc.arg("y"))
  def stage(x):
    return (x * sc.const([1.0, 0.0, 1.0])) * sc.const([2.0, np.nan, 3.0])

  @sc.function(sc.arg("x", 3), outputs=sc.arg("y"))
  def nested(x):
    return stage(x).sin()

  @sc.function(sc.arg("x", 8), outputs=sc.group(sc.arg("mapped", 9), sc.arg("alias", 6)))
  def fn(x):
    mapped = _mapped_call(nested, 3, [(x, 1, 2)])
    return mapped.scalar(), mapped[2:8]

  _assert_scalar(main_proc(lower_function(fn)))
  data = np.linspace(-0.7, 1.1, 8)
  expected = np.zeros((3, 3))
  for i in range(3):
    expected[i, [0, 2]] = np.sin(data[[1 + 2 * i, 3 + 2 * i]] * [2, 3])
  mapped, alias = fn(data)
  np.testing.assert_allclose(mapped, expected.ravel(), rtol=1e-14, atol=1e-14)
  np.testing.assert_allclose(alias, expected.ravel()[2:8], rtol=1e-14, atol=1e-14)


@pytest.mark.default_lowering("Range IR scalarizes and folds known zeros with #560")
def test_known_zero_entries_survive_loop_invariant_hoisting() -> None:
  @sc.function(sc.arg("x", 3), sc.arg("w", 3), outputs=sc.arg("y"))
  def stage(x, w):
    masked = (w * sc.const([1.0, 0.0, 1.0])) * sc.const([2.0, np.nan, 3.0])
    return x + masked

  @sc.function(sc.arg("x", (2, 3)), sc.arg("w", 3), outputs=sc.arg("y", (2, 3)))
  def fn(x: sc.Expr, w: sc.Expr):
    return sc.vmap(stage, 2)(x, sc.broadcast(w)).scalar()

  observed = {}
  lower_function(fn, observe=observed.__setitem__)
  assert any("hoisted_from" in pr.attrs for pr in observed["pass:hoist_invariant"].args)
  _assert_scalar(main_proc(lower_function(fn)))
  data, weights = np.arange(6.0).reshape(2, 3) / 7, np.array([0.3, 0.4, -0.7])
  expected = data + weights * [2, 0, 3]
  np.testing.assert_allclose(fn(data, weights), expected, rtol=1e-14, atol=1e-14)


def test_nested_calls_offsets_multiple_outputs_and_repeated_invocations() -> None:
  inner = sc.function(sc.arg("x", 3), outputs=sc.group(sc.arg("out0"), sc.arg("out1")), name="nested_inner")(lambda x: (x * x, x.sum()))

  @sc.function(sc.arg("z", 7), outputs=sc.group(sc.arg("out0"), sc.arg("out1"), sc.arg("out2"), sc.arg("out3")), name="nested_outer")
  def fn(z: sc.Expr) -> tuple[sc.Expr, sc.Expr, sc.Expr, sc.Expr]:
    a, b = inner(z[1:4])
    c, d = inner(z[3:6])
    again, _ = inner(z[1:4])
    return (a + c + again).scalar(), b + d, a, sc.const([2.0, 3.0])

  _assert_scalar(main_proc(lower_function(fn)))
  data = np.arange(7, dtype=float) / 4
  got = fn(data)
  expected = [2 * data[1:4] ** 2 + data[3:6] ** 2, data[1:4].sum() + data[3:6].sum(), data[1:4] ** 2, [2, 3]]
  for actual, ref in zip(got, expected, strict=True):
    np.testing.assert_array_equal(actual, ref)


def test_block_callee_keeps_its_call_boundary() -> None:
  inner = sc.function(sc.arg("x", 4), outputs=sc.arg("out0"), name="block_inner")(lambda x: x.sin().block())
  fn = sc.function(sc.arg("x", 4), outputs=sc.arg("out0", 4), name="block_outer")(lambda x: (inner(x) * x).scalar())
  prog = lower_function(fn)
  assert not any(pr.attrs.get("scalarized") for pr in prog.args)
  assert any(n.op == ProgramOp.CALL for n in walk_program(main_proc(prog)))
  data = np.linspace(0, 1, 4)
  np.testing.assert_allclose(fn(data), np.sin(data) * data, rtol=1e-14, atol=1e-14)


def test_reductions_keep_left_to_right_order_and_handle_empty_inputs() -> None:
  @sc.function(
    sc.group(sc.arg("x", 4), sc.arg("empty", 0)),
    outputs=sc.group(sc.arg("out0", ()), sc.arg("out1", ()), sc.arg("out2", ()), sc.arg("out3", 0)),
    name="reduce",
  )
  def fn(inputs: tuple[sc.Expr, sc.Expr]) -> tuple[sc.Expr, sc.Expr, sc.Expr, sc.Expr]:
    x, empty = inputs
    return x.sum().scalar(), x @ sc.const(np.ones(4)), empty.sum(), empty

  _assert_scalar(main_proc(lower_function(fn)))
  data = np.array([1e16, 1.0, -1e16, 1.0])
  total, dot, zero, blank = fn((data, np.empty(0)))
  assert total == dot == 1.0
  assert zero == 0.0 and blank.size == 0


def test_repeated_stores_and_aliases_read_the_latest_value() -> None:
  out = p.buffer("out", dtypes.float64, (2,))
  temp = p.buffer("temp", dtypes.float64, (3,), address_space="private")
  alias = p.buffer("alias", dtypes.float64, (1,), address_space="private")
  alias = ProgramNode(alias.op, alias.args, {**alias.attrs, "alias_of": "temp", "alias_offset": 2}, dtype=alias.dtype)
  v = p.view(alias, [p.const_int(0)])
  read = p.load(v)
  assert p.load(v) is read
  raw = p.proc(
    "stores",
    [out],
    [
      temp,
      alias,
      p.store(p.view(temp, [p.const_int(2)]), p.const_float(2)),
      p.for_(p.range_("i", 1, 4), [p.store(v, p.mul(p.load(v), p.const_float(2)))]),
      p.store(p.view(out, [p.const_int(0)]), read),
      p.store(v, p.const_float(99)),
      p.store(p.view(out, [p.const_int(1)]), read),
    ],
  )
  proc = ProgramNode(raw.op, raw.args, {**raw.attrs, "input_count": 0, "scalarize_mode": "procedure", "lowering": "scalar"}, dtype=raw.dtype)
  scalar = scalarize_program(p.program([proc])).args[0]
  _assert_scalar(scalar)
  assert len(_body(scalar)) == 2
  assert [stmt.args[1].attrs["value"] for stmt in _body(scalar)] == [16, 99]


def test_small_nested_maps_expand_inside_a_stage() -> None:
  inner = sc.function(sc.arg("x", 2), outputs=sc.group(sc.arg("out0"), sc.arg("out1")), name="small_map_inner")(lambda x: (x * x, x.sum()))
  stage = sc.function(sc.arg("z", 8), outputs=sc.arg("out0"), name="small_map_stage")(lambda z: _mapped_call(inner, 3, [(z, 1, 2)], output=1))
  outer = sc.function(sc.arg("z", 8), outputs=sc.arg("out0"), name="small_map_outer")(lambda x: stage(x))
  proc = next(pr for pr in lower_function(outer).args if pr.attrs["name"] == stage.name)
  _assert_scalar(proc)
  data = np.arange(8, dtype=float) / 3
  np.testing.assert_array_equal(outer(data), data[1:7].reshape(3, 2).sum(axis=1))


def test_forward_over_reverse_folds_constant_seeds_and_matches_analytic_hessian() -> None:
  link = sc.function(sc.arg("dist", 3), outputs=sc.arg("out0"), name="spring_link")(lambda dist: (1 - 0.3 / sc.norm_2(dist)) * dist)

  def grad(x: sc.Expr, lam: sc.Expr) -> sc.Expr:
    accel = link(x[3:] - x[:3])
    residual = sc.concat([x[:3] + 0.1 * accel, x[3:] - 0.1 * accel])
    return sc.vjp((residual,), (x,), (lam,))[0]

  @sc.function(sc.group(sc.arg("x", 6), sc.arg("lam", 6), sc.arg("seeds", (6, 6))), outputs=sc.arg("out0", (6, 6)), name="spring_symbolic")
  def symbolic(inputs: tuple[sc.Expr, sc.Expr, sc.Expr]) -> sc.Expr:
    x, lam, seeds = inputs
    return sc.jvp_many(grad(x, lam), x, seeds).scalar()

  @sc.function(sc.group(sc.arg("x", 6), sc.arg("lam", 6)), outputs=sc.arg("out0", (6, 6)), name="spring_baked")
  def baked(inputs: tuple[sc.Expr, sc.Expr]) -> sc.Expr:
    x, lam = inputs
    return sc.jvp_many(grad(x, lam), x, sc.const(np.eye(6))).scalar()

  procs = [main_proc(lower_function(fn)) for fn in (symbolic, baked)]
  for proc in procs:
    _assert_scalar(proc)
  arithmetic = lambda pr: sum(n.op in {ProgramOp.ADD, ProgramOp.SUB, ProgramOp.MUL, ProgramOp.DIV} for s in _body(pr) for n in walk_program(s))
  assert arithmetic(procs[1]) < arithmetic(procs[0]) * 2 / 3
  rng = np.random.default_rng(92)
  for _ in range(3):
    xv, lv = rng.normal(size=6), rng.normal(size=6)
    d, w = xv[3:] - xv[:3], 0.1 * (lv[:3] - lv[3:])
    r = np.linalg.norm(d)
    h = 0.3 * ((np.outer(w, d) + np.outer(d, w) + (w @ d) * np.eye(3)) / r**3 - 3 * (w @ d) * np.outer(d, d) / r**5)
    ref = np.block([[h, -h], [-h, h]])
    np.testing.assert_allclose(baked((xv, lv)), ref, rtol=1e-12, atol=1e-14)
    seed_values = rng.normal(size=(6, 6))
    np.testing.assert_allclose(symbolic((xv, lv, seed_values)), seed_values @ ref, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("left,right", [((3,), (3,)), ((5, 3), (3,)), ((3,), (3, 5)), ((5, 3), (3, 4))])
def test_scalar_matmul_matches_numpy(left: tuple[int, ...], right: tuple[int, ...]) -> None:
  fn = sc.function(sc.group(sc.arg("x", left), sc.arg("y", right)), outputs=sc.arg("out0"), name="scalar_mm")(lambda xy: (xy[0] @ xy[1]).scalar())
  _assert_scalar(main_proc(lower_function(fn)))
  rng = np.random.default_rng(8)
  xv, yv = rng.normal(size=left), rng.normal(size=right)
  actual = fn((xv, yv))
  assert isinstance(actual, np.ndarray)
  np.testing.assert_allclose(actual, xv @ yv, rtol=1e-14, atol=1e-14)


def test_deep_scalar_reduction_has_bounded_expression_trees() -> None:
  fn = sc.function(sc.arg("x", 1500), outputs=sc.arg("out0"), name="deep_reduce")(lambda x: x.sum().scalar())
  proc = main_proc(lower_function(fn))
  _assert_scalar(proc)
  assert any(n.op == ProgramOp.ASSIGN for n in _body(proc))
  data = np.arange(1500, dtype=float) / 2
  np.testing.assert_array_equal(fn(data), data.sum())


def test_constant_index_division_uses_c_truncation_without_float_rounding() -> None:
  for x, y in [(-7, 3), (7, -3), (-7, -3), (2**62 + 3, 7)]:
    args = p.const_int(x), p.const_int(y)
    q = _fold(ProgramOp.DIV, args, dtypes.int64).attrs["value"]
    r = _fold(ProgramOp.MOD, args, dtypes.int64).attrs["value"]
    assert x == q * y + r
    assert abs(r) < abs(y)
    assert not r or (r < 0) == (x < 0)


@pytest.mark.parametrize("op,values", [(ProgramOp.DIV, (0.0, 0.0)), (ProgramOp.SQRT, (-1.0,)), (ProgramOp.EXP, (1000.0,)), (ProgramOp.LOG, (0.0,))])
def test_invalid_constant_math_remains_a_runtime_operation(op: ProgramOp, values: tuple[float, ...]) -> None:
  assert _fold(op, tuple(p.const_float(v) for v in values), dtypes.float64).op == op


def test_symbolic_zero_identities_and_known_invalid_constants_have_distinct_semantics() -> None:
  fn = sc.function(sc.arg("x", 4), outputs=sc.arg("out0"), name="symbolic_zero")(lambda x: ((x * 0) + (0 / x)).scalar())
  values = np.array([np.nan, np.inf, -np.inf, 0.0])
  np.testing.assert_array_equal(fn(values), np.zeros(4))
  zero_div_zero = _fold(ProgramOp.DIV, (p.const_float(0), p.const_float(0)), dtypes.float64)
  infinity_times_zero = _fold(ProgramOp.MUL, (p.const_float(math.inf), p.const_float(0)), dtypes.float64)
  assert zero_div_zero.op == ProgramOp.DIV
  assert infinity_times_zero.op == ProgramOp.CONST_FLOAT and math.isnan(infinity_times_zero.attrs["value"])


@pytest.mark.default_lowering("Range IR scalarizes with #560")
def test_unfolded_constant_division_uses_floating_point_in_c() -> None:
  fn = sc.function(sc.arg("x", 1), outputs=sc.arg("out0"), name="invalid_division")(lambda x: (sc.const([0.0, 1.0]) / sc.const([0.0, 0.0])).scalar())
  source = render_c_source(fn, lanes=1)
  assert "(0.0 / 0.0)" not in source and "(1.0 / 0.0)" in source
  result = fn(np.ones(1))
  assert isinstance(result, np.ndarray)
  assert result[0] == 0 and np.isposinf(result[1])


def test_mixed_constant_math_folds_per_element() -> None:
  y = sc.const([0.0, 1.0, 4.0]).sqrt() + sc.const([2.0, 3.0, 4.0]) ** sc.const([0.0, 1.0, 2.0])
  fn = sc.function(sc.arg("x", 3), outputs=sc.arg("out0"), name="constant_math")(lambda x: (x + y).scalar())
  proc = main_proc(lower_function(fn))
  assert not any(n.op in {ProgramOp.SQRT, ProgramOp.POW} for n in walk_program(proc))
  np.testing.assert_array_equal(fn(np.array([2.0, 3.0, 4.0])), [3, 7, 22])
  assert _fold(ProgramOp.SIN, (p.const_float(1.0),), dtypes.float64).attrs["value"] == math.sin(1.0)


def test_final_preparation_reserves_later_scalar_declarations() -> None:
  x = p.buffer("x", dtypes.float64, (1,))
  out = p.buffer("out", dtypes.float64, (2,))
  value = p.load(p.view(x, [p.const_int(0)]))
  for _ in range(MAX_SCALAR_DEPTH + 1):
    value = ProgramNode(ProgramOp.SIN, (value,), dtype=value.dtype)
  body = [
    p.store(p.view(out, [p.const_int(0)]), value),
    p.assign("v0", p.const_float(1), declare=True),
    p.store(p.view(out, [p.const_int(1)]), p.var("v0", dtypes.float64)),
  ]
  prepared = prepare_scalar_expressions(p.program([p.proc("late_names", [x, out], body)]))
  names = [node.attrs["target"] for node in _body(prepared.args[0]) if node.op == ProgramOp.ASSIGN]
  assert len(names) > 1
  assert len(names) == len(set(names))
  assert names[-1] == "v0"


def _tridiagonal() -> tuple[sparse.csc_array, sc.TensorType]:
  a = sparse.csc_array([[4.0, -1.0, 0.0], [-1.0, 4.0, -1.0], [0.0, -1.0, 4.0]])
  pattern, _ = sc.SparsityPattern.from_csc((3, 3), a.indptr.tolist(), a.indices.tolist()).canonicalize()
  return a, sc.TensorType((3, 3), pattern=pattern)


@pytest.mark.default_lowering("Range IR scalarizes and folds known zeros with #560")
@pytest.mark.parametrize("layout", ["csc", "csr"])
def test_layout_copies_move_into_the_expanded_callee_they_feed(layout: str) -> None:
  a, a_type = _tridiagonal()

  @sc.function(sc.arg("A", a_type), sc.arg("x", 3), outputs=sc.group(sc.arg("y"), sc.arg("B", a_type)), name="inner")
  def inner(A, x):
    return A @ x, 2.0 * A

  @sc.function(sc.arg("A", a_type, layout=layout), sc.arg("x", 3), outputs=sc.group(sc.arg("y"), sc.arg("B", a_type, layout=layout)), name="outer")
  def outer(A, x):
    return inner(A, x)

  # The entry reads and writes the declared layout straight from the callee: no copy loop, index
  # table or temporary is left. Without the fold, the copies stay.
  root = main_proc(lower_function(outer))
  assert [stmt.op for stmt in _body(root)] == [ProgramOp.CALL]
  source = render_c_source(outer)
  assert "for (" not in source[source.index('extern "C"') :] and "static const" not in source
  kept = main_proc(lower_function(outer, fold_reorders=False))
  assert any(stmt.op == ProgramOp.FOR for stmt in _body(kept))

  x = np.array([1.0, 2.0, 3.0])
  y, b = outer(a if layout == "csc" else sparse.csr_array(a), x)
  assert isinstance(b, sparse.csc_array | sparse.csr_array)
  np.testing.assert_array_equal(y, a @ x)
  np.testing.assert_array_equal(b.toarray(), 2.0 * a.toarray())


def test_a_layout_copy_two_calls_read_stays() -> None:
  a, a_type = _tridiagonal()

  @sc.function(sc.arg("A", a_type), sc.arg("x", 3), outputs=sc.arg("y"), name="inner")
  def inner(A, x):
    return A @ x

  @sc.function(sc.arg("A", a_type), sc.arg("x", 3), outputs=sc.arg("y"), name="outer")
  def outer(A, x):
    return inner(A, x) + inner(A, 2.0 * x)

  # Each call's own copy folds into one shared specialization; the canonical copy both read stays.
  root = main_proc(lower_function(outer))
  assert [stmt.attrs["callee"] for stmt in _body(root) if stmt.op == ProgramOp.CALL] == ["inner_reordered"] * 2
  assert sum(stmt.op == ProgramOp.FOR for stmt in _body(root)) == 3
  x = np.array([1.0, 2.0, 3.0])
  np.testing.assert_array_equal(outer(a, x), a @ x + a @ (2.0 * x))


def test_a_copy_indexed_by_a_value_known_only_at_run_time_stays() -> None:
  @sc.function(sc.arg("x", 3), outputs=sc.arg("y"), name="inner")
  def inner(x):
    return x.sin() * 2.0

  @sc.function(sc.arg("c", 3), outputs=sc.arg("go", sc.TensorType((), sc.dtypes.bool_)), name="small")
  def small(c):
    return c.sum() < 10.0

  @sc.function(sc.arg("c", 3), outputs=sc.arg("n"), name="double")
  def double(c):
    return c * 2.0

  @sc.function(sc.arg("x", 3), outputs=sc.arg("y"), name="outer")
  def outer(x):
    carry, _ = sc.while_loop(small, double, x, max_iter=8)
    return inner(carry)

  # The copy out of the loop reads the slot the exit step left, so it is not the same at every call.
  x = np.array([1.0, 2.0, 3.0])
  np.testing.assert_allclose(np.asarray(outer(x)), np.sin(2.0 * x) * 2.0, rtol=1e-14, atol=1e-14)


def test_a_second_copy_of_a_callee_counts_against_the_growth_limit(monkeypatch) -> None:
  a, a_type = _tridiagonal()

  @sc.function(sc.arg("A", a_type), sc.arg("x", 3), outputs=sc.arg("y"), name="inner")
  def inner(A, x):
    return A @ x

  @sc.function(sc.arg("A", a_type), sc.arg("xs", (2, 3)), outputs=sc.group(sc.arg("y"), sc.arg("ys")), name="outer")
  def outer(A: sc.Expr, xs: sc.Expr):
    return inner(A, xs[0]), sc.vmap(inner, 2)(sc.broadcast(A), xs)

  # The mapped call keeps the canonical callee, so the specialization adds a second body.
  def callees(prog: ProgramNode) -> set[str]:
    return {node.attrs["callee"] for node in walk_program(main_proc(prog)) if node.op == ProgramOp.CALL}

  assert "inner_reordered" in callees(lower_function(outer))
  # Exactly what the expansions themselves take, so the second copy no longer fits.
  expanded: list[ProgramNode] = []

  def observe(name: str, prog: ProgramNode) -> None:
    if name == "pass:scalarize":
      expanded.extend(pr for pr in prog.args if pr.attrs.get("scalarized"))

  lower_function(outer, observe, fold_reorders=False)
  monkeypatch.setattr(scalarize, "AUTO_SCALAR_GROWTH_PER_PROGRAM", sum(scalarize._scalar_cost(pr)[1] for pr in expanded))
  assert "inner_reordered" not in callees(lower_function(outer))
  xs = np.array([[1.0, 2.0, 3.0], [0.5, -1.0, 2.0]])
  y, ys = outer(a, xs)
  np.testing.assert_array_equal(y, a @ xs[0])
  np.testing.assert_array_equal(ys, xs @ a.toarray().T)


def _reversal_program(case: str) -> ProgramNode:
  """An entry that copies ``base`` into ``tmp`` and calls an expanded reversal on it, around a hazard named by ``case``."""

  def tagged(node: ProgramNode, **extra) -> ProgramNode:
    return ProgramNode(node.op, node.args, {**node.attrs, **extra}, dtype=node.dtype)

  def at(buffer: ProgramNode, index: ProgramNode | int) -> ProgramNode:
    return p.view(buffer, [p.const_int(index) if isinstance(index, int) else index])

  def copy(source: ProgramNode, target: ProgramNode) -> ProgramNode:
    return p.for_(p.range_("i", 0, 3), [p.store(at(target, p.var("i")), p.load(at(source, p.var("i"))))])

  def call(name: str, ins: list[ProgramNode], outs: list[ProgramNode], **extra) -> ProgramNode:
    return tagged(p.call(name, ins + outs), n_in=len(ins), n_out=len(outs), **extra)

  x, y, out = (p.buffer(name, dtypes.float64, (3,)) for name in ("x", "y", "out"))
  base, tmp = (p.buffer(name, dtypes.float64, (3,), address_space="private") for name in ("base", "tmp"))
  arg = p.buffer("arg", dtypes.float64, (3,), intent="inout")
  reverse = tagged(
    p.proc("rev", [x, y], [p.store(at(y, i), p.load(at(x, 2 - i))) for i in range(3)]),
    input_count=1,
    lowering="auto",
    scalarize_mode="procedure",
  )
  mutate = tagged(p.proc("mut", [arg], [p.store(at(arg, 0), p.const_float(9.0))]), input_count=1)
  fill = [p.store(at(base, i), p.const_float(float(i + 1))) for i in range(3)]
  body = {
    "plain": [base, tmp, *fill, copy(base, tmp), call("rev", [tmp], [out])],
    # The source is an alias of the buffer the call writes.
    "alias": [
      base,
      alias := tagged(base, name="alias", alias_of="base", alias_offset=0),
      tmp,
      *fill,
      copy(alias, tmp),
      call("rev", [tmp], [base]),
      copy(base, out),
    ],
    # A call between the copy and its reader updates the source in place.
    "inout": [base, tmp, *fill, copy(base, tmp), call("mut", [at(base, 0)], [], inout=(0,)), call("rev", [tmp], [out])],
    # The call also reads the temporary in another argument's index.
    "index": [
      base,
      tmp,
      *fill,
      copy(base, tmp),
      call("rev", [tmp], [at(out, p.sub(ProgramNode(ProgramOp.CAST, (p.load(at(tmp, 0)),), dtype=dtypes.int64), p.const_int(1)))]),
    ],
    # A nested range counting down, which runs no trip in C.
    "descending": [
      base,
      tmp,
      *fill,
      p.for_(
        p.range_("i", 0, 3),
        [
          p.store(at(tmp, p.var("i")), p.load(at(base, p.var("i")))),
          p.for_(p.range_("j", 2, -1, step=-1), [p.store(at(tmp, p.var("j")), p.load(at(base, p.sub(p.const_int(2), p.var("j")))))]),
        ],
      ),
      call("rev", [tmp], [out]),
    ],
  }[case]
  entry = tagged(p.proc("entry", [out], body), input_count=0, fold_reorders=True)
  return p.program([reverse, mutate, entry])


@pytest.mark.parametrize("case", ["plain", "alias", "inout", "index", "descending"])
def test_a_copy_folds_only_when_nothing_else_reaches_its_buffers(case: str) -> None:
  # The plain copy keeps every index, so the folded call reads ``base`` itself and ``rev`` stays as it is.
  entry = scalarize_program(_reversal_program(case)).args[-1]
  assert any(stmt.op == ProgramOp.FOR for stmt in _body(entry)) == (case != "plain")


def test_a_copy_that_keeps_every_index_passes_its_buffer_to_the_unchanged_callee() -> None:
  """Two calls of one expanded callee, one of them copied element for element into an output: the
  call writes the output itself, and both calls keep the one callee."""

  def tagged(node: ProgramNode, **extra) -> ProgramNode:
    return ProgramNode(node.op, node.args, {**node.attrs, **extra}, dtype=node.dtype)

  def at(buffer: ProgramNode, index: ProgramNode | int) -> ProgramNode:
    return p.view(buffer, [p.const_int(index) if isinstance(index, int) else index])

  def call(ins: list[ProgramNode], outs: list[ProgramNode]) -> ProgramNode:
    return tagged(p.call("double", ins + outs), n_in=len(ins), n_out=len(outs))

  x, y = p.buffer("x", dtypes.float64, (3,)), p.buffer("y", dtypes.float64, (3, 1))
  double = tagged(
    p.proc("double", [x, y], [p.store(at(y, i), p.mul(p.const_float(2.0), p.load(at(x, i)))) for i in range(3)]),
    input_count=1,
    lowering="auto",
    scalarize_mode="procedure",
  )
  given, first, second = (p.buffer(name, dtypes.float64, (3,)) for name in ("given", "first", "second"))
  tmp = p.buffer("tmp", dtypes.float64, (3,), address_space="private")
  copy = p.for_(p.range_("i", 0, 3), [p.store(at(second, p.var("i")), p.load(at(tmp, p.var("i"))))])
  entry = tagged(
    p.proc("entry", [given, first, second], [tmp, call([given], [first]), call([given], [tmp]), copy]), input_count=1, fold_reorders=True
  )

  result = scalarize_program(p.program([double, entry]))
  assert [pr.attrs["name"] for pr in result.args] == ["double", "entry"]
  body = _body(result.args[-1])
  assert [(stmt.attrs["callee"], stmt.args[-1].attrs["name"]) for stmt in body if stmt.op == ProgramOp.CALL] == [
    ("double", "first"),
    ("double", "second"),
  ]
  assert not any(stmt.op in (ProgramOp.FOR, ProgramOp.BUFFER) for stmt in body)


def test_specializations_of_one_callee_count_against_the_growth_limit(monkeypatch) -> None:
  @sc.function(sc.arg("x", 3), name="inner")
  def inner(x):
    return x.sin()

  @sc.function(sc.arg("x", 3), sc.arg("y", 3), outputs=sc.group(sc.arg("a"), sc.arg("b")), name="sliced")
  def sliced(x, y):
    return inner(x)[::-1], inner(y)[::2]

  # Two slicings give two specializations, which together outgrow a limit the callee alone fits.
  def names() -> set[str]:
    return {pr.attrs["name"] for pr in lower_function(sliced).args}

  assert {"inner_reordered", "inner_reordered_2"} <= names()
  monkeypatch.setattr(scalarize, "AUTO_SCALAR_GROWTH_PER_PROGRAM", 6)
  assert "inner" in names() and not any("reordered" in name for name in names())


def test_a_short_copy_into_a_large_buffer_takes_no_memory_of_its_size() -> None:
  @sc.function(sc.arg("x", 2), name="small")
  def small(x):
    return x.sin()

  @sc.function(sc.arg("x", 2), sc.arg("big", 1_000_000), name="joined")
  def joined(x, big):
    return sc.concat([small(x), big])

  lower_function(joined, fold_reorders=False)
  tracemalloc.start()
  try:
    lower_function(joined)
    peak = tracemalloc.get_traced_memory()[1]
  finally:
    tracemalloc.stop()
  assert peak < 4 * 2**20
