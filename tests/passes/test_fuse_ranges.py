"""Mapped range fusion preserves scalar sharing, pointer offsets, and memory ordering."""

from collections.abc import Callable
import importlib

from scaly.ir.expr import _scatter_zero

import numpy as np
import pytest

from scaly.function.concrete import ConcreteFunction
from scaly.function.sugar import _mapped_call
import scaly as sc
from scaly.ir import program as p
from scaly.ir.program import ProgramNode, ProgramOp
from scaly.ir.types import dtypes
from scaly.passes.range import lower_function, main_proc
from scaly.ir.program import walk_program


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
  assert any(n.op == ProgramOp.CALL for n in walk_program(main_proc(prog)))
  data = np.linspace(-0.5, 1.2, 9)
  np.testing.assert_allclose(fn(data), np.sin(data[:-1]) + np.sin(data[1:]))


def _raw_program(extra: Callable[[ProgramNode, ProgramNode], list[ProgramNode]] = lambda _x, _tmp: []):
  x = p.buffer("x", dtypes.float64, (5,))
  y = p.buffer("y", dtypes.float64, (5,))
  tmp = p.buffer("tmp", dtypes.float64, (5,), address_space="private")
  a = p.buffer("a", dtypes.float64, (1,))
  b = p.buffer("b", dtypes.float64, (1,))
  callee = p.proc("stage", [a, b], [p.store(p.view(b, [p.const_int(0)]), p.load(p.view(a, [p.const_int(0)])))])
  callee = ProgramNode(callee.op, callee.args, {**callee.attrs, "input_count": 1, "scalarized": True}, dtype=callee.dtype)
  i = p.var("i")
  call = ProgramNode(
    ProgramOp.CALL, (p.view(x, [i]), p.view(tmp, [i])), {"callee": "stage", "n_in": 1, "n_out": 1, "returns": ()}, dtype=dtypes.float64
  )
  mapped = p.for_(p.range_("i", 0, 5), [call])
  copied = p.for_(p.range_("i", 0, 5), [p.store(p.view(y, [i]), p.load(p.view(tmp, [i])))])
  root = p.proc("root", [x, y], [tmp, mapped, *extra(x, tmp), copied])
  root = ProgramNode(root.op, root.args, {**root.attrs, "input_count": 1}, dtype=root.dtype)
  return p.program([callee, root])


@pytest.mark.parametrize(("objective_size", "max_stores"), [(2, 8), (22, 3)])
def test_sparse_hessian_lower_triangle_has_only_surviving_stage_stores(objective_size, max_stores):
  x = sc.sym("x", 2)
  stage = _function("range_hess_stage", [x], [sc.stack([x[0] * x[1] + x[0].sin() + x[1] ** 3])])
  length = 11

  @sc.function(sc.arg("z", 2 * length), outputs=sc.group(sc.arg("f", ()), sc.arg("g", length)), name="range_hess_base")
  def base(z: sc.Expr) -> tuple[sc.Expr, sc.Expr]:
    return (z[:objective_size] * z[:objective_size]).sum(), sc.vmap(stage, length)(z).ravel()

  hess = base.factory("range_hess", ["z", "lam:f", "lam:g"], [sc.factory.SpHess("gamma", "z", triangle="lower")], aux={"gamma": ["f", "g"]})
  observed = {}
  prog = lower_function(hess, observe=lambda name, program: observed.__setitem__(name, program))
  _assert_fused(prog)
  assert sum(n.op in {ProgramOp.STORE, ProgramOp.STORE_PAIR} for n in walk_program(main_proc(prog))) <= max_stores
  with pytest.raises(AssertionError):
    _assert_fused(observed["pass:scalarize"])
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


def test_assembly_rewrite_folds_shared_scalar_graph_once(monkeypatch):
  import importlib

  fusion = importlib.import_module("scaly.passes.program.fuse_ranges")
  source = p.buffer("shared_input", dtypes.float64, (1,))
  load = p.load(p.view(source, [p.const_int(0)]))
  shared = load
  for _ in range(40):
    shared = p.add(p.mul(shared, shared), p.const_float(1.0))
  original = fusion.fold_program
  visits = []

  def counted(node):
    visits.append(node)
    return original(node)

  monkeypatch.setattr(fusion, "fold_program", counted)
  folded = {}
  for index in range(20):
    result = fusion._rewrite(p.add(load, p.const_float(float(index))), {load: shared}, folded)
    assert result is original(p.add(shared, p.const_float(float(index))))
  assert len(visits) <= len(list(walk_program(shared))) + 20


def test_shared_seed_outputs_substitute_their_common_graph_once(monkeypatch):
  import importlib

  fusion = importlib.import_module("scaly.passes.program.fuse_ranges")
  depth, width, length = 40, 32, 5
  a, b = (p.buffer(name, dtypes.float64, (size,)) for name, size in (("a", 1), ("b", width)))
  value = p.load(p.view(a, [p.const_int(0)]))
  body = []
  for k in range(depth):
    body.append(p.assign(f"v{k}", ProgramNode(ProgramOp.SIN, (value,), dtype=dtypes.float64), declare=True))
    value = p.var(f"v{k}", dtypes.float64)
  body.extend(p.store(p.view(b, [p.const_int(k)]), p.add(value, p.const_float(k))) for k in range(width))
  callee = p.proc("shared_seed", [a, b], body)
  callee = ProgramNode(callee.op, callee.args, {**callee.attrs, "input_count": 1, "scalarized": True}, dtype=callee.dtype)
  x = p.buffer("x", dtypes.float64, (length,))
  y = p.buffer("y", dtypes.float64, (length * width,))
  tmp = p.buffer("tmp", dtypes.float64, (length * width,), address_space="private")
  i = p.var("i", dtypes.int64)
  call = ProgramNode(
    ProgramOp.CALL,
    (p.view(x, [i]), p.view(tmp, [p.mul(i, p.const_int(width))])),
    {"callee": "shared_seed", "n_in": 1, "n_out": 1},
    dtype=dtypes.float64,
  )
  mapped = p.for_(p.range_("i", 0, length), [call])
  copied = p.for_(p.range_("i", 0, length * width), [p.store(p.view(y, [i]), p.load(p.view(tmp, [i])))])
  root = p.proc("root", [x, y], [tmp, mapped, copied])
  root = ProgramNode(root.op, root.args, {**root.attrs, "input_count": 1}, dtype=root.dtype)
  original = fusion.rebuild_program
  rebuilds = 0

  def counted(node, args):
    nonlocal rebuilds
    rebuilds += 1
    return original(node, args)

  monkeypatch.setattr(fusion, "rebuild_program", counted)
  result = fusion.fuse_ranges(p.program([callee, root]))
  assert not any(node.op == ProgramOp.CALL for node in walk_program(result.args[-1]))
  assert rebuilds < 8 * (depth + width)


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
  fusion = importlib.import_module("scaly.passes.program.fuse_ranges")
  original = fusion._rewrite
  counts = []
  for length in (64, 4096):
    calls = []

    def counted(*args):
      calls.append(None)
      return original(*args)

    monkeypatch.setattr(fusion, "_rewrite", counted)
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


def _position_dependent_program(case, length=12):
  original = _raw_program()
  callee, root = original.args
  _x, _y, _tmp, mapped, copied = root.args
  x, y = (p.buffer(name, dtypes.float64, (length,)) for name in ("x", "y"))
  tmp = p.buffer("tmp", dtypes.float64, (length,), address_space="private")
  mapped = p.for_(p.range_("i", 0, length), mapped.args[1:])
  copied = p.for_(p.range_("i", 0, length), copied.args[1:])
  extra = p.buffer("extra", dtypes.float64, (length,), address_space="private")
  i = p.var("i")
  read_x = p.load(p.view(x, [p.div(i, p.const_int(4)) if case in {"few_indices", "stage_indices"} else i]))
  if case == "fold_trip_consumer":
    read_x = p.load(p.view(x, [p.mod(i, p.const_int(3))]))
  if case == "shared_trip_consumer":
    read_x = p.load(p.view(x, [p.div(i, p.const_int(length // 2))]))
  read_extra = p.load(p.view(extra, [i]))
  declarations, upstream = [extra], []
  rhs = read_x
  if case == "fold_store":
    zeros = p.const_buffer("zeros", dtypes.float64, (length,), [0.0] * length)
    declarations.append(zeros)
    rhs = p.mul(rhs, p.load(p.view(zeros, [i])))
  if case == "signed_zero":
    zeros = p.const_buffer("zeros", dtypes.float64, (length,), [0.0] * (length // 2) + [-0.0] * (length // 2))
    declarations.append(zeros)
    rhs = p.div(p.const_float(1), p.load(p.view(zeros, [i])))
  if case == "fold_aliases":
    for offset in range(length):
      rhs = p.mul(rhs, p.sub(read_x, p.load(p.view(x, [p.const_int(offset)]))))
  if case == "mixed_trips":
    initialized = p.for_(p.range_("i", 0, length), [p.store(p.view(extra, [i]), p.const_float(0))])
    partial = p.for_(p.range_("i", 0, length // 2), [p.store(p.view(extra, [i]), p.load(p.view(tmp, [i])))])
    prepared = p.buffer("prepared", dtypes.float64, (length,), address_space="private")
    declarations.append(prepared)
    upstream = [initialized, mapped, partial, p.for_(p.range_("i", 0, length), [p.store(p.view(prepared, [i]), p.mul(read_extra, p.const_float(1)))])]
    read_extra = p.load(p.view(prepared, [i]))
  elif case == "fold_aliases":
    # Lowering evaluates a single-use producer inside its consumer.
    declarations, upstream, read_extra = [], [mapped], rhs
  else:
    upstream = [p.for_(p.range_("i", 0, length), [p.store(p.view(extra, [i]), rhs)]), mapped]
  if case == "fold_consumer":
    read_extra = p.mul(read_extra, p.const_float(0))
  if case == "fold_trip_consumer":
    read_extra = p.mul(p.sub(read_extra, read_x), p.load(p.view(x, [p.const_int(length - 1)])))
  if case == "shared_trip_consumer":
    read_extra = p.add(read_extra, read_x)
  if case == "stage_indices":
    read_extra = p.mul(read_extra, p.sub(p.load(p.view(tmp, [i])), p.load(p.view(x, [p.div(i, p.const_int(6))]))))
  copied = p.for_(copied.args[0], [p.store(p.view(y, [i]), p.add(p.load(p.view(tmp, [i])), read_extra))])
  root = ProgramNode(root.op, (x, y, tmp, *declarations, *upstream, copied), root.attrs, dtype=root.dtype)
  return p.program([callee, root])


def test_signed_zero_constants_preserve_atan2_quadrants():
  a = sc.sym("a", 1)
  stage = _function("zero_stage", [a], [a])
  x = sc.sym("x", 5)
  zeros = np.array([0.0, -0.0, 0.0, -0.0, 0.0])
  result = sc.const(zeros).atan2(sc.vmap(stage, 5)(x).ravel())
  fn = _function("signed_zero", [x], [result])
  data = -np.ones(5)
  np.testing.assert_allclose(fn(data), np.arctan2(zeros, data))
