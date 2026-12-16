"""Scalar expansion preserves tensor indexing, call boundaries, and derivative values."""

from __future__ import annotations

from typing import Annotated
import math

from scaly.ir.expr import _scatter_zero

import numpy as np
import pytest

from scaly.function.sugar import _mapped_call
import scaly as sc
from scaly.codegen.aot import render_c_source
from scaly.ir import program as p
from scaly.ir.program import ProgramNode, ProgramOp, walk_program
from scaly.ir.types import Lowering, dtypes
from scaly.passes.arith import fold_program
from scaly.passes.range import lower_function, main_proc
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


def test_final_preparation_reuses_bufferize_scheduling(monkeypatch: pytest.MonkeyPatch) -> None:
  import scaly.passes.program.prepare_scalar as prepare_module

  def unexpected(*args, **kwargs):
    pytest.fail("final preparation rescheduled a bufferized statement")

  monkeypatch.setattr(prepare_module, "schedule_values", unexpected)

  @sc.function("scheduled_scalar")
  def scheduled(x: Annotated[sc.DenseTensor, sc.TensorType((5,), dtypes.float32)]):
    return (x.sin() + x).scalar()

  body = _body(main_proc(lower_function(scheduled)))
  assert sum(stmt.op == ProgramOp.STORE for stmt in body) == 5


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
  result = coalesce_stores(p.program([safe, dependent]))
  assert _body(result.args[0])[0].op == ProgramOp.STORE_PAIR
  assert [stmt.op for stmt in _body(result.args[1])] == [ProgramOp.STORE, ProgramOp.STORE]


@pytest.mark.parametrize("hint", ["auto", "scalar", "block"])
def test_hint_selects_callee_without_expanding_mapped_horizon(hint: Lowering) -> None:
  @sc.function("hint_stage")
  def stage(x: sc.Vector3d) -> Annotated[sc.AnyTensor, "out0"]:
    return (x.sin() + x * x).with_lowering(hint)

  bodies = []
  for length in (3, 41):
    fn = sc.Function.build(
      lambda z: _mapped_call(stage, length, [(z, 0, 3)]),
      (Annotated[sc.Expr[np.ndarray], 3 * length, "z"],),
      outputs=Annotated[sc.Expr[np.ndarray], 3 * length, "out0"],
      name="hint_map",
    )
    root = main_proc(lower_function(fn))
    assert not root.attrs.get("scalarized")
    (loop,) = [s for s in _body(root) if s.op == ProgramOp.FOR]
    assert loop.args[0].attrs.get("mapped")
    assert loop.args[0].args[1].attrs["value"] == length
    ops = {n.op for stmt in loop.args[1:] for n in walk_program(stmt)}
    assert (ProgramOp.FOR in ops) == (hint == "block")
    if hint != "block":
      assert not ops.intersection({ProgramOp.BUFFER, ProgramOp.CALL})
      assert not any(n.op == ProgramOp.BUFFER and n.attrs["address_space"] == "private" for n in _body(root))
    bodies.append(loop.args[1:])
    data = np.linspace(-0.7, 1.2, 3 * length)
    np.testing.assert_allclose(fn(data), np.sin(data) + data * data, rtol=1e-14, atol=1e-14)
  assert bodies[0] == bodies[1]


def test_explicit_scalar_root_and_block_precedence(monkeypatch) -> None:
  monkeypatch.setenv("SCALY_VECTOR_LIBM", "none")
  scalar = sc.Function.build(
    lambda x: (x.sin() + x * x).scalar(), (Annotated[sc.Vector4d, "x"],), outputs=Annotated[sc.AnyTensor, "out0"], name="explicit_scalar"
  )
  _assert_scalar(main_proc(lower_function(scalar)))
  blocked = sc.Function.build(
    lambda x: (x.sin().block() + x * x).scalar(), (Annotated[sc.Vector4d, "x"],), outputs=Annotated[sc.AnyTensor, "out0"], name="blocked"
  )
  assert not main_proc(lower_function(blocked)).attrs.get("scalarized")
  data = np.arange(4, dtype=float) / 3
  np.testing.assert_array_equal(scalar(data), blocked(data))


def test_views_broadcast_gather_and_scatter() -> None:
  @sc.function("views")
  def fn(x: Annotated[sc.MatrixXd, (3, 4)]) -> sc.Tup[Annotated[sc.AnyTensor, "out0"], Annotated[sc.AnyTensor, "out1"]]:
    sliced = x[::-1, 1::2]
    broadcast = sliced + x[1:2, 1::2]
    moved = sc.concat([broadcast.T, sliced.T], axis=1).reshape((12,))
    gathered = sc.gather(moved, np.array([[11, 0, 4], [3, 9, 1]]))
    scattered = _scatter_zero(gathered.reshape((6,)), np.array([3, 1, 4, 0, 5, 2]), (7,))
    return sc.tup(sc.stack([scattered, scattered * 2], axis=1).scalar(), x[1:, :][1:, 1:3])

  _assert_scalar(main_proc(lower_function(fn)))
  data = np.arange(12, dtype=float).reshape(3, 4) / 7
  s = data[::-1, 1::2]
  moved_np = np.concatenate([(s + data[1:2, 1::2]).T, s.T], axis=1).reshape(-1)
  result = np.zeros(7)
  result[[3, 1, 4, 0, 5, 2]] = moved_np[[11, 0, 4, 3, 9, 1]]
  actual, alias = fn(data)
  np.testing.assert_array_equal(actual, np.stack([result, result * 2], axis=1))
  np.testing.assert_array_equal(alias, data[2:, 1:3])


def test_scalar_constants_cse_and_expression_trees() -> None:
  @sc.function("folded")
  def fn(x: Annotated[sc.Vector3d, "v0"]) -> Annotated[sc.Vector3d, "out0"]:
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
  source = render_c_source(fn, vector_width=1)
  assert "static const" not in source
  assert source.count("sin(") == 1
  assert any(s.op == ProgramOp.STORE and s.args[1].op == ProgramOp.ADD and s.args[1].args[0].op == ProgramOp.MUL for s in _body(proc))
  data = np.array([0.2, -0.4, 0.9])
  np.testing.assert_allclose(fn(data), np.sin(data[2]) * np.array([1, 1, 2]) + np.sin([0, 1, 2]), rtol=1e-14, atol=1e-14)


@pytest.mark.parametrize("intermediate", [False, True])
def test_known_zero_entries_skip_arithmetic_and_still_initialize_outputs(intermediate: bool) -> None:
  mask = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
  scale = np.array([[2.0, np.nan, 3.0], [np.inf, 5.0, np.nan]])

  @sc.function
  def fn(x: Annotated[sc.MatrixXd, (2, 3)]) -> Annotated[sc.MatrixXd, (2, 3), "y"]:
    product = (x * sc.const(mask)) * sc.const(scale)
    return (product.sin() + 1 if intermediate else product).scalar()

  observed = {}
  lower_function(fn, observe=observed.__setitem__)
  proc = main_proc(observed["lowered"])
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


def test_known_zeros_in_nested_mapped_calls_use_local_output_coordinates() -> None:
  @sc.function
  def stage(x: sc.Vector3d) -> Annotated[sc.AnyTensor, "y"]:
    return (x * sc.const([1.0, 0.0, 1.0])) * sc.const([2.0, np.nan, 3.0])

  @sc.function
  def nested(x: sc.Vector3d) -> Annotated[sc.AnyTensor, "y"]:
    return stage(x).sin()

  @sc.function
  def fn(x: Annotated[sc.VectorXd, 8]) -> sc.Tup[Annotated[sc.VectorXd, 9, "mapped"], Annotated[sc.VectorXd, 6, "alias"]]:
    mapped = _mapped_call(nested, 3, [(x, 1, 2)])
    return sc.tup(mapped.scalar(), mapped[2:8])

  _assert_scalar(main_proc(lower_function(fn)))
  data = np.linspace(-0.7, 1.1, 8)
  expected = np.zeros((3, 3))
  for i in range(3):
    expected[i, [0, 2]] = np.sin(data[[1 + 2 * i, 3 + 2 * i]] * [2, 3])
  mapped, alias = fn(data)
  np.testing.assert_allclose(mapped, expected.ravel(), rtol=1e-14, atol=1e-14)
  np.testing.assert_allclose(alias, expected.ravel()[2:8], rtol=1e-14, atol=1e-14)


def test_known_zero_entries_survive_loop_invariant_hoisting() -> None:
  @sc.function
  def stage(x: sc.Vector3d, w: sc.Vector3d) -> Annotated[sc.AnyTensor, "y"]:
    masked = (w * sc.const([1.0, 0.0, 1.0])) * sc.const([2.0, np.nan, 3.0])
    return x + masked

  @sc.function
  def fn(x: Annotated[sc.MatrixXd, (2, 3)], w: sc.Vector3d) -> Annotated[sc.MatrixXd, (2, 3), "y"]:
    return sc.vmap(stage, 2)(x, sc.broadcast(w)).scalar()

  root = main_proc(lower_function(fn))
  _assert_scalar(root)
  weights_name = root.args[1].attrs["name"]
  weights_reads = [n.args[0] for n in walk_program(root) if n.op == ProgramOp.LOAD and n.args[0].attrs["buffer"] == weights_name]
  assert sorted(view.args[0].attrs["value"] for view in weights_reads) == [0, 2]
  assert sum(n.op == ProgramOp.MUL for n in walk_program(root)) == 2
  data, weights = np.arange(6.0).reshape(2, 3) / 7, np.array([0.3, 0.4, -0.7])
  expected = data + weights * [2, 0, 3]
  np.testing.assert_allclose(fn(data, weights), expected, rtol=1e-14, atol=1e-14)


def test_nested_calls_offsets_multiple_outputs_and_repeated_invocations() -> None:
  inner = sc.Function.build(
    lambda x: (x * x, x.sum()),
    (Annotated[sc.Vector3d, "x"],),
    outputs=sc.Tup.of(Annotated[sc.AnyTensor, "out0"], Annotated[sc.AnyTensor, "out1"]),
    name="nested_inner",
  )

  @sc.function("nested_outer")
  def fn(
    z: Annotated[sc.VectorXd, 7],
  ) -> sc.Tup[Annotated[sc.AnyTensor, "out0"], Annotated[sc.AnyTensor, "out1"], Annotated[sc.AnyTensor, "out2"], Annotated[sc.AnyTensor, "out3"]]:
    a, b = inner(z[1:4])
    c, d = inner(z[3:6])
    again, _ = inner(z[1:4])
    return sc.tup((a + c + again).scalar(), b + d, a, sc.const([2.0, 3.0]))

  _assert_scalar(main_proc(lower_function(fn)))
  data = np.arange(7, dtype=float) / 4
  got = fn(data)
  expected = [2 * data[1:4] ** 2 + data[3:6] ** 2, data[1:4].sum() + data[3:6].sum(), data[1:4] ** 2, [2, 3]]
  for actual, ref in zip(got, expected, strict=True):
    np.testing.assert_array_equal(actual, ref)


def test_block_callee_keeps_its_call_boundary() -> None:
  inner = sc.Function.build(lambda x: x.sin().block(), (Annotated[sc.Vector4d, "x"],), outputs=Annotated[sc.AnyTensor, "out0"], name="block_inner")
  fn = sc.Function.build(
    lambda x: (inner(x) * x).scalar(), (Annotated[sc.Vector4d, "x"],), outputs=Annotated[sc.Vector4d, "out0"], name="block_outer"
  )
  prog = lower_function(fn)
  assert not any(pr.attrs.get("scalarized") for pr in prog.args)
  assert any(n.op == ProgramOp.CALL for n in walk_program(main_proc(prog)))
  data = np.linspace(0, 1, 4)
  np.testing.assert_allclose(fn(data), np.sin(data) * data, rtol=1e-14, atol=1e-14)


def test_reductions_keep_left_to_right_order_and_handle_empty_inputs() -> None:
  @sc.function("reduce")
  def fn(
    inputs: sc.Tup[Annotated[sc.Vector4d, "x"], Annotated[sc.VectorXd, 0, "empty"]],
  ) -> sc.Tup[Annotated[sc.Scalar64, "out0"], Annotated[sc.Scalar64, "out1"], Annotated[sc.Scalar64, "out2"], Annotated[sc.VectorXd, 0, "out3"]]:
    x, empty = inputs
    return sc.tup(x.sum().scalar(), x @ sc.const(np.ones(4)), empty.sum(), empty)

  _assert_scalar(main_proc(lower_function(fn)))
  data = np.array([1e16, 1.0, -1e16, 1.0])
  total, dot, zero, blank = fn((data, np.empty(0)))
  assert total == dot == 1.0
  assert zero == 0.0 and blank.size == 0


def test_small_nested_maps_expand_inside_a_stage() -> None:
  inner = sc.Function.build(
    lambda x: (x * x, x.sum()),
    (Annotated[sc.Vector2d, "x"],),
    outputs=sc.Tup.of(Annotated[sc.AnyTensor, "out0"], Annotated[sc.AnyTensor, "out1"]),
    name="small_map_inner",
  )
  stage = sc.Function.build(
    lambda z: _mapped_call(inner, 3, [(z, 1, 2)], output=1),
    (Annotated[sc.Expr[np.ndarray], 8, "z"],),
    outputs=Annotated[sc.AnyTensor, "out0"],
    name="small_map_stage",
  )
  outer = sc.Function.build(
    lambda x: stage(x), (Annotated[sc.Expr[np.ndarray], 8, "z"],), outputs=Annotated[sc.AnyTensor, "out0"], name="small_map_outer"
  )
  proc = next(pr for pr in lower_function(outer).args if pr.attrs["name"] == stage.name)
  _assert_scalar(proc)
  data = np.arange(8, dtype=float) / 3
  np.testing.assert_array_equal(outer(data), data[1:7].reshape(3, 2).sum(axis=1))


def test_forward_over_reverse_folds_constant_seeds_and_matches_analytic_hessian() -> None:
  link = sc.Function.build(
    lambda dist: (1 - 0.3 / sc.norm_2(dist)) * dist, (Annotated[sc.Vector3d, "dist"],), outputs=Annotated[sc.AnyTensor, "out0"], name="spring_link"
  )

  def grad(x: sc.Expr, lam: sc.Expr) -> sc.Expr:
    accel = link(x[3:] - x[:3])
    residual = sc.concat([x[:3] + 0.1 * accel, x[3:] - 0.1 * accel])
    return sc.vjp((residual,), (x,), (lam,))[0]

  @sc.function("spring_symbolic")
  def symbolic(
    inputs: sc.Tup[Annotated[sc.VectorXd, 6, "x"], Annotated[sc.VectorXd, 6, "lam"], Annotated[sc.MatrixXd, (6, 6), "seeds"]],
  ) -> Annotated[sc.MatrixXd, (6, 6), "out0"]:
    x, lam, seeds = inputs
    return sc.jvp_many(grad(x, lam), x, seeds).scalar()

  @sc.function("spring_baked")
  def baked(inputs: sc.Tup[Annotated[sc.VectorXd, 6, "x"], Annotated[sc.VectorXd, 6, "lam"]]) -> Annotated[sc.MatrixXd, (6, 6), "out0"]:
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
  fn = sc.Function.build(
    lambda xy: (xy[0] @ xy[1]).scalar(),
    (sc.Tup.of(Annotated[sc.Expr[np.ndarray], left, "x"], Annotated[sc.Expr[np.ndarray], right, "y"]),),
    outputs=Annotated[sc.AnyTensor, "out0"],
    name="scalar_mm",
  )
  _assert_scalar(main_proc(lower_function(fn)))
  rng = np.random.default_rng(8)
  xv, yv = rng.normal(size=left), rng.normal(size=right)
  actual = fn((xv, yv))
  assert isinstance(actual, np.ndarray)
  np.testing.assert_allclose(actual, xv @ yv, rtol=1e-14, atol=1e-14)


def test_deep_scalar_reduction_has_bounded_expression_trees() -> None:
  fn = sc.Function.build(
    lambda x: x.sum().scalar(), (Annotated[sc.Expr[np.ndarray], 1500, "x"],), outputs=Annotated[sc.AnyTensor, "out0"], name="deep_reduce"
  )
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
  fn = sc.Function.build(
    lambda x: ((x * 0) + (0 / x)).scalar(), (Annotated[sc.Vector4d, "x"],), outputs=Annotated[sc.AnyTensor, "out0"], name="symbolic_zero"
  )
  values = np.array([np.nan, np.inf, -np.inf, 0.0])
  np.testing.assert_array_equal(fn(values), np.zeros(4))
  zero_div_zero = _fold(ProgramOp.DIV, (p.const_float(0), p.const_float(0)), dtypes.float64)
  infinity_times_zero = _fold(ProgramOp.MUL, (p.const_float(math.inf), p.const_float(0)), dtypes.float64)
  assert zero_div_zero.op == ProgramOp.DIV
  assert infinity_times_zero.op == ProgramOp.CONST_FLOAT and math.isnan(infinity_times_zero.attrs["value"])


def test_unfolded_constant_division_uses_floating_point_in_c() -> None:
  fn = sc.Function.build(
    lambda x: (sc.const([0.0, 1.0]) / sc.const([0.0, 0.0])).scalar(),
    (Annotated[sc.Vector1d, "x"],),
    outputs=Annotated[sc.AnyTensor, "out0"],
    name="invalid_division",
  )
  source = render_c_source(fn, vector_width=1)
  assert "(0.0 / 0.0)" not in source and "(1.0 / 0.0)" in source
  result = fn(np.ones(1))
  assert isinstance(result, np.ndarray)
  assert result[0] == 0 and np.isposinf(result[1])


def test_mixed_constant_math_folds_per_element() -> None:
  y = sc.const([0.0, 1.0, 4.0]).sqrt() + sc.const([2.0, 3.0, 4.0]) ** sc.const([0.0, 1.0, 2.0])
  fn = sc.Function.build(lambda x: (x + y).scalar(), (Annotated[sc.Vector3d, "x"],), outputs=Annotated[sc.AnyTensor, "out0"], name="constant_math")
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
