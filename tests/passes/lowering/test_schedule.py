"""Accumulator schedules preserve ordered sums, including empty domains and output tails."""

import numpy as np
import pytest
from scipy import sparse

import scaly as sc
from scaly.codegen.toolchain import BuildRecipe
from scaly.function.sugar import _mapped_call
from scaly.ir import program as p
from scaly.ir.expr import ExprOp
from scaly.ir.program import ProgramOp, RangeKind, walk_program
from scaly.ir.types import CanonicalPattern, TensorType, dtypes
from scaly.passes.lowering import lower_function, main_proc


def _function(shapes, body, lowering="block"):
  @sc.function(sc.group(*(sc.arg(f"x{k}", shape) for k, shape in enumerate(shapes))), outputs=sc.arg("y"), name="accumulator")
  def fn(inputs):
    return body(*inputs).with_lowering(lowering)

  return fn


def _lowered(fn, *, lanes=1):
  seen = {}
  lower_function(fn, lanes=lanes, observe=seen.__setitem__)
  return main_proc(seen["lowered"])


_PRODUCTS = [
  ((3, 7), (7,)),
  ((3, 7), (7, 1)),
  ((5, 0), (0,)),
]


@pytest.mark.parametrize(("sa", "sb"), _PRODUCTS)
@pytest.mark.parametrize("lowering", ["block", "scalar"])
def test_product_matches_numpy(sa, sb, lowering, isolated_cache):
  fn = _function((sa, sb), lambda a, b: a @ b, lowering)
  rng = np.random.default_rng(45)
  a, b = (rng.integers(-8, 9, shape).astype(np.float64) for shape in (sa, sb))
  fn.recompile()
  np.testing.assert_array_equal(fn((a, b)), a @ b)


def test_sum_updates_a_scalar_and_stores_once():
  proc = _lowered(_function(((19,),), lambda x: x.sum()))
  assignments = [n for n in walk_program(proc) if n.op == ProgramOp.ASSIGN]
  assert len(assignments) == 2
  initial, update = sorted(assignments, key=lambda n: not n.attrs.get("declare", False))
  assert initial.attrs["target"] == update.attrs["target"]
  assert initial.args == (p.const_float(0),)
  assert update.args[0].op == ProgramOp.ADD
  assert sum(n.op == ProgramOp.STORE for n in walk_program(proc)) == 1
  assert all(n.args[0].attrs["buffer"] != "y" for n in walk_program(proc) if n.op == ProgramOp.LOAD)


def test_unit_stride_reduction_has_four_independent_accumulators_and_a_tail():
  proc = _lowered(_function(((9, 7), (7,)), lambda a, b: a @ b))
  reductions = [n for n in walk_program(proc) if n.op == ProgramOp.FOR and n.args[0].attrs["kind"] == RangeKind.REDUCE]
  assert sorted(len(loop.args) - 1 for loop in reductions) == [1, 4]
  for loop in reductions:
    updates = list(loop.args[1:])
    assert all(n.op == ProgramOp.ASSIGN and not n.attrs.get("declare") for n in updates)
    assert len({n.attrs["target"] for n in updates}) == len(updates)
    assert not any(n.op == ProgramOp.STORE for n in walk_program(loop))


def _assert_loaded_reduction_lanes(program, dtype, *, groups=1):
  reductions = [
    n
    for n in walk_program(program)
    if n.op == ProgramOp.FOR
    and n.args[0].attrs["kind"] == RangeKind.REDUCE
    and any(a.op == ProgramOp.LOAD for bound in n.args[0].args[:2] for a in walk_program(bound))
  ]
  assert len(reductions) == 2 * groups, "expected a full lane groups loop and a remainder loop per reduction"
  blocks = [n for n in reductions if n.args[0].args[2].attrs["value"] > 1]
  assert len(blocks) == groups
  initial = {n.attrs["target"]: n for n in walk_program(program) if n.op == ProgramOp.ASSIGN and n.attrs.get("declare")}
  for block in blocks:
    start, end, step = block.args[0].args
    assert start.op == ProgramOp.LOAD
    (tail,) = [n for n in reductions if n.args[0].args[0] is end]
    assert tail.args[0].args[1].op == ProgramOp.LOAD
    assert tail.args[0].args[2] == p.const_int(1)
    updates = [n for n in block.args[1:] if n.op == ProgramOp.ASSIGN and not n.attrs.get("declare")]
    names = {n.attrs["target"] for n in updates}
    assert len(updates) == len(names) == step.attrs["value"]
    assert all(n.dtype == initial[n.attrs["target"]].dtype == dtype for n in updates)


@pytest.mark.parametrize("dtype", [sc.dtypes.float64, sc.dtypes.float32], ids=["float64", "float32"])
def test_blocked_sum_has_typed_lanes_and_a_remainder(dtype, isolated_cache):
  lengths = np.array([1, 0, *range(2, 18)])
  shape = (len(lengths), int(max(lengths)))
  rows = np.repeat(np.arange(shape[0]), lengths)
  cols = np.concatenate([np.arange(n) for n in lengths])
  pattern = CanonicalPattern(shape, tuple(rows.tolist()), tuple(cols.tolist()))

  @sc.function(sc.arg("x", sc.TensorType(shape, dtype, pattern=pattern), layout="csr"), outputs=sc.arg("y"))
  def blocked_sum(x):
    return x.sum(axis=1).block()

  values = np.random.default_rng(71).uniform(0.1, 1, pattern.nnz).astype(dtype.numpy())
  x = sparse.csr_array((values, (rows, cols)), shape=shape)
  expected = x.toarray().sum(axis=1, dtype=dtype.numpy())
  actual = blocked_sum(x)
  assert isinstance(actual, np.ndarray)
  assert actual.dtype == expected.dtype
  np.testing.assert_array_max_ulp(actual, expected, maxulp=4)
  _assert_loaded_reduction_lanes(lower_function(blocked_sum, lanes="auto"), dtype)


def test_triangular_row_dots_have_lanes_inside_each_row(isolated_cache):
  n = 18
  rows, cols = np.tril_indices(n, -1)
  pattern = CanonicalPattern((n, n), tuple(rows.tolist()), tuple(cols.tolist()))
  triangle = sc.arg("T", sc.TensorType(pattern.shape, pattern=pattern), layout="csr")

  @sc.function(triangle, sc.arg("x", n), outputs=sc.arg("y"))
  def row_dots(T, x):
    return (T.T @ x).block()

  rng = np.random.default_rng(72)
  t = sparse.csr_array((rng.uniform(0.01, 0.1, pattern.nnz), (rows, cols)), shape=pattern.shape)
  x = rng.uniform(0.1, 1, n)
  transpose = t.toarray().T
  np.testing.assert_allclose(np.asarray(row_dots(t, x)), transpose @ x, atol=1e-14, rtol=1e-14)
  _assert_loaded_reduction_lanes(lower_function(row_dots, lanes="auto"), sc.dtypes.float64)


@pytest.mark.parametrize("kind", ["max", "min"])
def test_loaded_extrema_have_lanes_and_propagate_nan(kind, isolated_cache, monkeypatch):
  from scaly.codegen import jit
  from scaly.codegen.toolchain import BuildRecipe

  monkeypatch.setattr(jit, "native_recipe", lambda _compiler: BuildRecipe(cpu="native", lanes=4))
  lengths = np.array([0, 1, 3, 9, 17, 17])
  shape = (len(lengths), int(max(lengths)))
  rows = np.repeat(np.arange(shape[0]), lengths)
  cols = np.concatenate([np.arange(n) for n in lengths])
  pattern = CanonicalPattern(shape, tuple(rows.tolist()), tuple(cols.tolist()))
  dtype = sc.dtypes.float32

  @sc.function(sc.arg("x", sc.TensorType(shape, dtype, pattern=pattern), layout="csr"), outputs=sc.arg("y"))
  def extrema(x):
    return getattr(x, kind)(axis=1).block()

  sign = 1 if kind == "max" else -1
  values = sign * (cols - 7).astype(dtype.numpy())
  values[rows == 4] = -sign * (cols[rows == 4] + 1)
  values[(rows == 4) & (cols == 3)] = -0.5 * sign
  values[(rows == 5) & (cols == 1)] = np.nan
  x = sparse.csr_array((values, (rows, cols)), shape=shape)
  for nan_tail in (False, True):
    if nan_tail:
      x.data[(rows == 3) & (cols == 8)] = np.nan
      x.data[(rows == 4) & (cols == 2)] = sign * np.inf
    np.testing.assert_array_equal(extrema(x), getattr(x.toarray(), kind)(axis=1))
  _assert_loaded_reduction_lanes(lower_function(extrema, lanes=4), dtype, groups=2)


def test_strided_reduction_precedes_the_contiguous_output_axis():
  proc = _lowered(_function(((7,), (7, 9)), lambda a, b: a @ b))
  reduction = next(n for n in walk_program(proc) if n.op == ProgramOp.FOR and n.args[0].attrs["kind"] == RangeKind.REDUCE)
  output = next(n for n in reduction.args[1:] if n.op == ProgramOp.FOR)
  assert output.args[0].attrs["kind"] == RangeKind.GLOBAL
  assert output.args[0].args[1] == p.const_int(9)
  (update,) = output.args[1:]
  assert update.op == ProgramOp.STORE and update.args[1].op == ProgramOp.ADD
  assert update.args[1].args[0].op == ProgramOp.LOAD and update.args[1].args[0].args[0] is update.args[0]


@pytest.mark.parametrize(
  ("rows", "lanes", "copied"),
  [(8, 1, False), (8, 2, True), (8, 4, True), (8, 8, False), (8, "auto", True), (3, "auto", False), (4, "auto", True)],
)
def test_gram_transpose_switches_the_reduction_schedule(monkeypatch, isolated_cache, rows, lanes, copied):
  from scaly.codegen import jit

  flags = jit.compile_flags
  monkeypatch.setattr(jit, "compile_flags", lambda recipe=None: (*flags(recipe), "-ffp-contract=off"))
  monkeypatch.setattr(jit, "native_recipe", lambda _: BuildRecipe(cpu="native", lanes=lanes))
  fn = _function(((rows, 16),), lambda a: a @ a.T)
  a = np.random.default_rng(71).normal(size=(rows, 16))

  seen = {}
  program = lower_function(fn, lanes=lanes, observe=seen.__setitem__)
  proc = main_proc(seen["lowered"])
  scratch = _scratch_shapes(proc)
  assert scratch == ([(16, rows)] if copied else [])
  assert (
    any(
      n.op == ProgramOp.FOR and n.attrs.get("vector_count") == rows for reduction in _reductions(main_proc(program)) for n in walk_program(reduction)
    )
    == copied
  )

  expected = np.zeros((rows, rows))
  for column in a.T:
    expected += column[:, None] * column
  np.testing.assert_array_equal(fn((a,)), expected)
  if not copied:
    updates = next(_reductions(proc)).args[1:]
    assert len(updates) == (4 if rows >= 4 else 1)
    assert all(n.op == ProgramOp.ASSIGN for n in updates)


def _scratch_shapes(proc):
  return [n.attrs["shape"] for n in proc.args if n.op == ProgramOp.BUFFER and n.attrs["address_space"] == "private"]


def _reductions(proc):
  return (n for n in walk_program(proc) if n.op == ProgramOp.FOR and n.args[0].attrs["kind"] == RangeKind.REDUCE)


def test_integer_gram_keeps_the_transpose_in_place(isolated_cache):
  @sc.function(sc.arg("a", TensorType((8, 16), dtype=dtypes.int64)), outputs=sc.arg("y"), name="integer_gram")
  def gram(a):
    # The public @ operator rejects integer operands, so exercise the lowering through the expression dialect.
    return sc.Expr(ExprOp.MATMUL, (a, a.T), TensorType((8, 8), dtype=a.type.dtype)).block()

  assert _scratch_shapes(_lowered(gram, lanes=4)) == []
  a = np.random.default_rng(71).integers(-8, 9, size=(8, 16))
  np.testing.assert_array_equal(gram(a), a @ a.T)


@pytest.mark.parametrize("stages", [3, 16])
def test_mapped_gram_can_share_its_function_with_a_direct_call(monkeypatch, isolated_cache, stages):
  from scaly.codegen import jit

  monkeypatch.setattr(jit, "native_recipe", lambda _: BuildRecipe(cpu="native", lanes=4))

  @sc.function(sc.arg("a", (8, 16)), outputs=sc.arg("y"), name="gram_stage")
  def gram(a):
    return (a @ a.T).block()

  @sc.function(
    sc.group(sc.arg("batch", (stages, 8, 16)), sc.arg("single", (8, 16))),
    outputs=sc.group(sc.arg("mapped"), sc.arg("direct")),
    name="mixed_gram",
  )
  def both(inputs):
    batch, single = inputs
    return sc.vmap(gram, stages)(batch), gram(single)

  seen = {}
  program = lower_function(both, lanes=4, observe=seen.__setitem__)
  root = main_proc(seen["lowered"])
  mapped = next(n for n in walk_program(root) if n.op == ProgramOp.FOR and n.args[0].attrs.get("mapped"))
  map_call = next(n for n in mapped.args if n.op == ProgramOp.CALL)
  direct_call = next(n for n in root.args if n.op == ProgramOp.CALL)
  procs = {n.attrs["name"]: n for n in seen["lowered"].args if n.op == ProgramOp.PROC}
  assert _scratch_shapes(procs[direct_call.attrs["callee"]]) == [(16, 8)]
  assert _scratch_shapes(procs[map_call.attrs["callee"]]) == ([] if stages == 16 else [(16, 8)])
  assert any(n.op == ProgramOp.FOR and n.attrs.get("vector_mapped") for n in walk_program(main_proc(program))) == (stages == 16)

  rng = np.random.default_rng(71)
  batch, single = (rng.integers(-8, 9, size=shape).astype(float) for shape in ((stages, 8, 16), (8, 16)))
  mapped, direct = both((batch, single))
  np.testing.assert_array_equal(mapped, batch @ batch.swapaxes(-1, -2))
  np.testing.assert_array_equal(direct, single @ single.T)


@pytest.mark.parametrize("batched", [False, True], ids=["left", "right"])
def test_matmul_defers_a_transpose_when_copying_preserves_the_schedule(monkeypatch, isolated_cache, batched):
  from scaly.codegen import jit

  monkeypatch.setattr(jit, "native_recipe", lambda _: BuildRecipe(cpu="native", lanes=4))
  if batched:
    shapes = ((3, 4, 7), (7, 3, 8))
    fn = _function(shapes, lambda a, b: a @ b.transpose((1, 0, 2)))
  else:
    shapes = ((16, 8),)
    fn = _function(shapes, lambda j: j.T @ j)

  seen = {}
  program = lower_function(fn, lanes=4, observe=seen.__setitem__)
  assert _scratch_shapes(main_proc(seen["lowered"])) == []
  reduction = next(_reductions(main_proc(program)))
  assert any(n.op == ProgramOp.FOR and n.attrs.get("vector_count") == 8 for n in walk_program(reduction))
  rng = np.random.default_rng(71)
  values = tuple(rng.integers(-8, 9, size=shape).astype(float) for shape in shapes)
  a = values[0]
  expected = a @ values[1].transpose(1, 0, 2) if batched else a.T @ a
  np.testing.assert_array_equal(fn(values), expected)


def test_reused_left_transpose_is_copied_to_make_the_reduction_contiguous(isolated_cache):
  fn = _function(((16, 6), (9, 16)), lambda a, b: a.T @ b.T)
  proc = _lowered(fn)
  assert _scratch_shapes(proc) == [(6, 16)]
  assert _scratch_shapes(_lowered(fn, lanes=4)) == [(16, 9)]
  reductions = list(_reductions(proc))
  assert sorted(len(loop.args) - 1 for loop in reductions) == [1, 4]
  assert all(n.op == ProgramOp.ASSIGN for loop in reductions for n in loop.args[1:])

  rng = np.random.default_rng(71)
  a, b = rng.normal(size=(16, 6)), rng.normal(size=(9, 16))
  np.testing.assert_allclose(fn((a, b)), a.T @ b.T, rtol=1e-14, atol=1e-14)


def test_sum_of_special_values_matches_numpy(isolated_cache):
  fn = _function(((5,),), lambda x: x.sum())
  rows = [np.full(5, v) for v in (np.nan, np.inf, -np.inf, -0.0, 0.0)]
  for index in (0, 1, 2, 3, 4):
    row = np.ones(5)
    row[index] = np.nan
    rows.append(row)
  for row in rows:
    np.testing.assert_array_equal(fn((row,)), row.sum())


def test_mapped_sums_keep_scalar_accumulators_in_their_procedure(isolated_cache):
  @sc.function(sc.group(sc.arg("x", 3), sc.arg("weights", 3)), outputs=sc.arg("y"), name="sum_stage")
  def stage(inputs):
    x, weights = inputs
    return (x.sum() * weights.exp().sum()).block()

  @sc.function(sc.group(sc.arg("z", 15), sc.arg("weights", 3)), outputs=sc.arg("y"), name="sum_map")
  def fn(inputs):
    z, weights = inputs
    return _mapped_call(stage, 5, [(z, 0, 3), (weights, 0, 0)])

  z, weights = np.linspace(-2, 3, 15), np.array([0.1, 0.3, -0.2])
  fn.recompile()
  np.testing.assert_allclose(np.asarray(fn((z, weights))), z.reshape(5, 3).sum(axis=1) * np.exp(weights).sum(), rtol=1e-14, atol=1e-14)


def test_strided_product_keeps_automatic_scalarization_and_constant_folding(isolated_cache):
  selection = np.zeros((40, 40))
  selection[np.arange(40), np.arange(40) * 7 % 40] = 1

  @sc.function(sc.group(sc.arg("x", (40, 20))), outputs=sc.arg("y"), name="auto_product_stage")
  def stage(inputs):
    return inputs[0].T @ sc.const(selection)

  @sc.function(sc.group(sc.arg("z", 2400)), outputs=sc.arg("y"), name="auto_product_map")
  def fn(inputs):
    return _mapped_call(stage, 3, [(inputs[0], 0, 800)])

  seen = {}
  lower_function(fn, observe=seen.__setitem__)
  expanded = next(proc for proc in seen["pass:scalarize"].args if proc.attrs["name"] == stage.name)
  assert expanded.attrs.get("scalarized")
  assert not any(n.op == ProgramOp.MUL for n in walk_program(expanded) if n.dtype.is_floating)
  values = np.random.default_rng(45).normal(size=2400)
  fn.recompile()
  expected = values.reshape(3, 40, 20).transpose(0, 2, 1) @ selection
  np.testing.assert_array_equal(np.asarray(fn((values,))).reshape(3, 20, 40), expected)


def test_product_keeps_each_outputs_reference_sum_order(isolated_cache):
  fn = _function(((9, 7), (7,)), lambda a, b: a @ b)
  a, b = np.ones((9, 7)), np.ones(7)
  terms = np.array([1e16, 1.0, -1e16, 3.0, -3.0, 2.0, 0.25])
  a[...] = terms
  expected = np.zeros(9)
  for k in range(7):
    expected += a[:, k] * b[k]
  fn.recompile()
  np.testing.assert_array_equal(fn((a, b)), expected)
