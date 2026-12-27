"""Range IR lane schedules for mapped calls, affine nests, seeds and carried bodies."""

from __future__ import annotations

from typing import Annotated
import re

import numpy as np
import pytest

import scaly as sc
import scaly.codegen.aot as aot
from scaly.codegen import jit, render_c_module
from scaly.codegen.toolchain import BuildRecipe
from scaly.ir import program as p
from scaly.ir.program import ProgramOp, RangeKind, walk_program
from scaly.passes.range import main_proc
from scaly.ad.forward import jvp_many
from scaly.function.sugar import _loop
from scaly.ir.types import dtypes
from tests.codegen.test_vectors import _compile_source, _evaluate
from tests.passes.range.test_nest import _compiled, _divides, _nests


def _check(name, shapes, body, reference):
  rng = np.random.default_rng(0)
  values = tuple(rng.integers(-8, 9, s).astype(np.float64) for s in shapes)
  fn = _compiled(name, shapes, body)
  fn.recompile()
  np.testing.assert_array_equal(fn(values), reference(*values))
  return fn


def _lowered(fn):
  return main_proc(aot.lower_function(fn))


def _compile_module(module, tmp_path, dialect, *, defines=()):
  source = (
    module.body
    + f"\nvoid run(double *x, double *y) {{ const void *arg[] = {{x}}; void *res[] = {{y}}; static {module.fun.name}_workspace_t w; "
    + f"{module.fun.name}_abi(arg, res, &w); }}\n"
  )
  return _compile_source(source, tmp_path, dialect=dialect, defines=defines)


@pytest.mark.parametrize("lanes", [2, 4])
@pytest.mark.parametrize("dialect", ["gnu", "c"])
@pytest.mark.parametrize("kind", ["cast", "compare", "isfinite"])
def test_float_values_in_integer_indices_stay_scalar(tmp_path, lanes, dialect, kind):
  from tests.codegen.test_float32 import _run_raw

  @sc.function
  def indexed(x: Annotated[sc.VectorXd, 17], a: Annotated[sc.VectorXd, 16]):
    value = x * x
    integer = value.cast("int64") if kind == "cast" else (value > 1).cast("int64") if kind == "compare" else value.isfinite().cast("int64")
    return (sc.gather(a, integer + sc.const(1, dtype="int64")) + value).block()

  x, a = np.tile([-0.5, 0.0, 1.25, 2.75], 5)[:17], np.arange(16.0)
  if kind == "isfinite":
    x[-2:] = np.nan, np.inf
  value = x * x
  integer = value.astype(np.int64) if kind == "cast" else (value > 1).astype(np.int64) if kind == "compare" else np.isfinite(value).astype(np.int64)
  program = aot.lower_function(indexed, vector_width=lanes)
  actual = np.empty(17)
  _run_raw(program, tmp_path, [x, a], [actual], dialect=dialect)
  np.testing.assert_array_equal(actual, a[integer + 1] + value)


@pytest.mark.parametrize("lanes", [2, 4])
@pytest.mark.parametrize("dialect", ["gnu", "c"])
def test_a_mapped_integer_stage_stays_scalar(tmp_path, lanes, dialect):
  from tests.codegen.test_float32 import _run_raw

  @sc.function
  def stage(x: Annotated[sc.VectorXd, 8], i: Annotated[sc.DenseTensor, sc.TensorType((3,), dtypes.int64)]):
    index = i
    for divisor in (7, 6, 5, 4, 3):
      index = (index + sc.const(1, dtype="int64")) % sc.const(divisor, dtype="int64")
    index = index.block()
    return (sc.gather(x, index) + sc.gather(x, index[::-1])).block()

  @sc.function
  def mapped(x: Annotated[sc.MatrixXd, (9, 8)], i: Annotated[sc.DenseTensor, sc.TensorType((9, 3), dtypes.int64)]):
    return sc.vmap(stage, 9)(x, i)

  x, indices = np.arange(72.0).reshape(9, 8), np.tile(np.array([1, 3, 4], dtype=np.int64), (9, 1))
  index = indices.copy()
  for divisor in (7, 6, 5, 4, 3):
    index = (index + 1) % divisor
  program = aot.lower_function(mapped, vector_width=lanes)
  actual = np.empty((9, 3))
  _run_raw(program, tmp_path, [x, indices], [actual], dialect=dialect)
  np.testing.assert_array_equal(actual, x[np.arange(9)[:, None], index] + x[np.arange(9)[:, None], index[:, ::-1]])


@pytest.mark.parametrize(
  ("shapes", "body", "reference"),
  [
    pytest.param(((7, 9), (7, 1), (7, 9)), lambda a, b, c: a * b + c, lambda a, b, c: a * b + c, id="broadcast_add"),
    pytest.param(((7, 9), (7, 1)), lambda a, b: (a * b) * 2, lambda a, b: (a * b) * 2, id="broadcast_scale"),
  ],
)
def test_fused_reads_lower_to_affine_nests(shapes, body, reference, isolated_cache) -> None:
  fn = _compiled("nest_fused", shapes, body)
  (loop,) = _nests(_lowered(fn))
  assert not _divides(loop)
  rng = np.random.default_rng(0)
  values = tuple(rng.standard_normal(shape) for shape in shapes)
  np.testing.assert_allclose(fn(values), reference(*values), rtol=1e-14, atol=1e-14)


@pytest.mark.parametrize("lanes", [2, 4, 8, "auto"])
@pytest.mark.parametrize("dialect", ["gnu", "c"])
@pytest.mark.parametrize("delta", [-1, 0, 1], ids=["short", "equal", "long"])
def test_nested_slice_and_broadcast_with_lanes_match_numpy(lanes, dialect, delta, isolated_cache, monkeypatch) -> None:
  """Test around the widening threshold of two groups, using four lanes for auto."""
  width = 2 * (4 if lanes == "auto" else lanes) + delta
  recipe = BuildRecipe(cpu="native", vector_width=lanes, dialect=dialect)
  monkeypatch.setattr(jit, "native_recipe", lambda _compiler: recipe)
  sliced = _check("lane_slice", ((7, 3 * width),), lambda a: a[:, width : 2 * width], lambda a: a[:, width : 2 * width])
  broadcast = _check("lane_broadcast", ((7, width), (7, 1)), lambda a, b: a * b, lambda a, b: a * b)
  for fn in (sliced, broadcast):
    module = render_c_module(fn, cpu=recipe.cpu, vector_width=lanes, dialect=dialect)
    if delta >= 0:
      assert "void lanes_1(" in module.body
    assert not _divides(module.program)


def test_widened_derivative_slice_keeps_affine_indices(monkeypatch, isolated_cache) -> None:
  @sc.function
  def derivative(
    x: Annotated[sc.MatrixXd, (4, 18)], seeds: Annotated[sc.DenseTensor, sc.TensorType((24, 4, 18))]
  ) -> Annotated[sc.AnyTensor, "tangent"]:
    return jvp_many(2.5 * x[:, 6:12], x, seeds).block()

  monkeypatch.setattr(jit, "native_recipe", lambda _: BuildRecipe(cpu="native", vector_width=2))
  rng = np.random.default_rng(71)
  x, seeds = rng.normal(size=(4, 18)), rng.normal(size=(24, 4, 18))
  np.testing.assert_array_equal(derivative(x, seeds), 2.5 * seeds[:, :, 6:12])

  proc = main_proc(aot.lower_function(derivative, vector_width=2))
  widened = [n for n in walk_program(proc) if n.op == ProgramOp.FOR and "vector_helper" in n.attrs]
  assert widened
  assert not any(n.dtype.is_integer and n.op in (ProgramOp.DIV, ProgramOp.MOD) for loop in widened for n in walk_program(loop))


@pytest.mark.parametrize("rows", [1, 2, 3, 4, 5, 8])
def test_forward_matvec_widens_seed_axis(rows, monkeypatch, isolated_cache) -> None:
  @sc.function
  def derivative(A: Annotated[sc.MatrixXd, (rows, 5)], x: sc.Vector5d, seeds: Annotated[sc.MatrixXd, (17, 5)]) -> Annotated[sc.AnyTensor, "tangent"]:
    return jvp_many((A @ x).sin(), x, seeds).block()

  monkeypatch.setattr(jit, "native_recipe", lambda _: BuildRecipe(cpu="native", vector_width=4))
  rng = np.random.default_rng(71)
  matrix, x, seeds = rng.normal(size=(rows, 5)), rng.normal(size=5), rng.normal(size=(17, 5))
  np.testing.assert_allclose(np.asarray(derivative(matrix, x, seeds)), (seeds @ matrix.T) * np.cos(matrix @ x), rtol=1e-14, atol=1e-14)

  proc = main_proc(aot.lower_function(derivative, vector_width=4))
  loops = [
    node
    for node in walk_program(proc)
    if node.op == ProgramOp.FOR and any(view.op == ProgramOp.VIEW and view.attrs["buffer"] == "seeds" for view in walk_program(node))
  ]
  assert any(node.attrs.get("vector_count") == len(seeds) or node.args[0].args[2] is p.const_int(4) for node in loops)


def _mapped_matvec(weights, batch, variant):
  rows, terms = weights.shape

  @sc.function
  def layer(x: Annotated[sc.Expr[np.ndarray], terms]) -> Annotated[sc.Expr[np.ndarray], rows, "y"]:
    y = sc.const(weights) @ x
    if variant == "bias":
      y = y + sc.const(np.arange(rows, dtype=np.float64))
    if variant == "tanh":
      y = y.tanh()
    return y.block()

  shape = (terms,) if variant == "broadcast" else (batch, terms)

  @sc.function
  def mapped(X: Annotated[sc.DenseTensor, sc.TensorType(shape)]) -> Annotated[sc.MatrixXd, (batch, rows), "Y"]:
    return sc.vmap(layer, batch)(sc.broadcast(X) if variant == "broadcast" else X)

  return mapped


@pytest.mark.parametrize(
  ("variant", "lanes"),
  [("plain", 4), ("plain", 8), ("plain", "auto"), ("bias", 4), ("tanh", 4), ("broadcast", 4)],
)
def test_mapped_matvec_widens_the_batch_under_the_ordered_reduction(lanes, variant):
  weights = np.random.default_rng(0).normal(size=(12, 512))
  module = render_c_module(_mapped_matvec(weights, 64, variant), vector_width=lanes)
  proc = module.program.args[-1]
  nodes = list(walk_program(proc))
  assert not any(n.op == ProgramOp.CALL for n in nodes)
  mapped_chunks = [n for n in nodes if n.op == ProgramOp.FOR and n.attrs.get("vector_mapped")]
  assert len(mapped_chunks) == 1, "expected one vectorized mapped batch"
  (chunks,) = mapped_chunks
  assert chunks.attrs["vector_count"] == 64
  reductions = [n for n in nodes if n.op == ProgramOp.FOR and n.args[0].attrs["kind"] == RangeKind.REDUCE]
  if variant == "broadcast":
    # The stage reads only the broadcast input, so its product runs once before the map, which copies it into each row.
    assert len(reductions) == 1 and not set(reductions) & set(walk_program(chunks))
    return
  (batch,) = chunks.args[1:]
  assert batch.args[0].attrs["kind"] == RangeKind.VECTOR
  (reduction,) = (n for n in walk_program(batch) if n.op == ProgramOp.FOR and n.args[0].attrs["kind"] == RangeKind.REDUCE)
  terms = (p.const_int(0), p.const_int(512), p.const_int(1))
  assert reduction.args[0].args == terms
  updates = [n for n in reduction.args[1:] if n.attrs.get("ordered_reduction")]
  assert len(updates) == 4
  for update in updates:
    assert update.op == ProgramOp.ASSIGN and not update.attrs.get("declare")
    assert update.args[0].op == ProgramOp.ADD and update.args[0].args[0] is p.var(update.attrs["target"], update.dtype)

  constants = {n.attrs["name"] for n in nodes if n.op == ProgramOp.BUFFER and "values" in n.attrs}
  views = [n.args[0] for n in walk_program(reduction) if n.op == ProgramOp.LOAD]
  weight_reads = [view for view in views if view.attrs["buffer"] in constants]
  input_reads = [view for view in views if view.attrs["buffer"] not in constants]
  assert all(view.attrs.get("lane_layout") != "gather" for view in views)
  assert weight_reads and all(view.attrs["lane_stride"] == 0 for view in weight_reads)

  def source_reads(stmt):
    return [n.args[0] for n in walk_program(stmt) if n.op == ProgramOp.LOAD and n.args[0].attrs["buffer"] == "X"]

  if lanes != 8:
    # Three row blocks of reuse do not pay for copying the batch into lanes at four lanes (#571).
    assert input_reads and input_reads == source_reads(proc)
    assert all(view.attrs.get("lane_stride") == 512 for view in input_reads)
  else:
    assert input_reads and all(view.attrs.get("lane_stride") == 1 for view in input_reads)

  if lanes == 8 and variant == "plain":
    short = render_c_module(_mapped_matvec(weights[:, :4], 8, variant), vector_width=lanes)
    (reduction,) = (n for n in walk_program(short.program) if n.op == ProgramOp.FOR and n.args[0].attrs["kind"] == RangeKind.REDUCE)
    reads = [n.args[0].attrs["lane_stride"] for n in walk_program(reduction) if n.op == ProgramOp.LOAD and n.args[0].attrs.get("lane_stride", 0)]
    assert reads and set(reads) == {4}
    (copy,) = (stmt for stmt in batch.args[1:] if source_reads(stmt))
    assert copy.op == ProgramOp.FOR and copy.args[0].args == terms
    (read,) = source_reads(copy)
    assert source_reads(proc) == [read]
    assert read.attrs.get("lane_stride") == 512
    (write,) = (n.args[0] for n in walk_program(copy) if n.op == ProgramOp.STORE)
    assert all(view.attrs["buffer"] == write.attrs["buffer"] for view in input_reads)


@pytest.mark.parametrize(
  ("dialect", "batch", "lanes", "variant"),
  [
    ("gnu", 65, "auto", "plain"),
    ("c", 65, 4, "plain"),
    ("c", 65, 1, "plain"),
    ("gnu", 65, "auto", "bias"),
    ("gnu", 65, "auto", "tanh"),
    ("gnu", 65, "auto", "broadcast"),
  ],
)
def test_mapped_matvec_matches_numpy_and_keeps_each_rows_sum_order(tmp_path, dialect, batch, lanes, variant):
  rng = np.random.default_rng(0)
  weights = rng.normal(size=(12, 512))
  values = rng.normal(size=512 if variant == "broadcast" else (batch, 512))
  module = render_c_module(_mapped_matvec(weights, batch, variant), vector_width=lanes, dialect=dialect)
  defines = ("-DSCALY_VECTOR_WIDTH=8",) if lanes == "auto" else ()
  function, _ = _compile_module(module, tmp_path, dialect, defines=("-ffp-contract=off", *defines))
  actual = _evaluate(function, values, batch * 12)[: batch * 12].reshape(batch, 12)
  values = np.broadcast_to(values, (batch, 512))
  expected = values @ weights.T
  ordered = np.zeros_like(actual)
  for k in range(512):
    ordered += values[:, k, None] * weights[:, k]
  if variant == "bias":
    expected += np.arange(12)
    ordered += np.arange(12)
  if variant == "tanh":
    np.testing.assert_allclose(actual, np.tanh(expected), rtol=1e-13, atol=1e-12)
    np.testing.assert_allclose(actual, np.tanh(ordered), rtol=1e-15, atol=1e-15)
  else:
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-12)
    np.testing.assert_array_equal(actual, ordered)


def _step(size, *, scalar=False):
  @sc.function
  def step(h: Annotated[sc.VectorXd, size], x: Annotated[sc.VectorXd, size, "x"]) -> Annotated[sc.VectorXd, size, "h_next"]:
    h_next = (h * x).sin() + h
    return h_next.scalar() if scalar else h_next

  return step


def _carried_loop(program):
  root = main_proc(program)
  (loop,) = [n for n in walk_program(root) if n.op == ProgramOp.FOR and n.args[0].attrs.get("carried")]
  assert loop in root.args
  assert "vector_width" not in loop.args[0].attrs
  return loop


def _loop_body(program, loop):
  return p.block(*loop.args[1:])


def _assert_body_lanes(run):
  stages = {}
  program = aot.lower_function(run, observe=stages.__setitem__, vector_width=4)
  loop, original = _carried_loop(program), _carried_loop(stages["lowered"])
  assert loop.args[0] is original.args[0]
  assert [n.op for n in loop.args[1:]] == [n.op for n in original.args[1:]]
  body = _loop_body(program, loop)
  assert any(
    n.op == ProgramOp.FOR and n.args[0].attrs.get("vector_width") == 4 and any(value.op == ProgramOp.SIN for value in walk_program(n))
    for n in walk_program(body)
  ), "the per-trip sine has no four-lane range"
  return loop


def test_scan_vectorizes_inside_one_trip(isolated_cache):
  @sc.function
  def step(
    h: Annotated[sc.VectorXd, 64], x: Annotated[sc.VectorXd, 64]
  ) -> sc.Tup[Annotated[sc.VectorXd, 64, "h_next"], Annotated[sc.VectorXd, 64, "y"]]:
    h_next = (h * x).sin() + h
    return sc.tup(h_next, h_next)

  @sc.function
  def post(y: Annotated[sc.VectorXd, 64]) -> Annotated[sc.VectorXd, 64, "z"]:
    return 2.0 * y

  @sc.function
  def run(h0: Annotated[sc.VectorXd, 64], xs: Annotated[sc.MatrixXd, (20, 64)]):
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

  @sc.function
  def cond(h: Annotated[sc.VectorXd, 64], x: Annotated[sc.VectorXd, 64]):
    return x[0] > 0.0

  @sc.function
  def run(h0: Annotated[sc.VectorXd, 64], xs: Annotated[sc.MatrixXd, (20, 64)], trip: Annotated[sc.DenseTensor, sc.TensorType((), dtypes.int64)]):
    carry, _, count = _loop(step, cond, h0, (xs,), 20, trip, False, False, "scan")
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
  @sc.function
  def entry(h: sc.Expr[np.ndarray], x: sc.Expr[np.ndarray]) -> Annotated[sc.AnyTensor, "h_next"]:
    return (h * x).sin() + h

  @sc.function
  def step(h: Annotated[sc.VectorXd, 64], x: Annotated[sc.VectorXd, 64]) -> Annotated[sc.VectorXd, 64, "h_next"]:
    return sc.vmap(entry, 64)(h, x)

  @sc.function
  def run(h0: Annotated[sc.VectorXd, 64], xs: Annotated[sc.MatrixXd, (20, 64)]):
    return sc.scan(step, h0, (xs,), length=20)[0]

  rng = np.random.default_rng(73)
  h0, xs = rng.uniform(-0.5, 0.5, 64), rng.uniform(-0.1, 0.1, (20, 64))
  expected = h0
  for x in xs:
    expected = np.sin(expected * x) + expected
  np.testing.assert_allclose(run(h0, xs), expected, atol=1e-14, rtol=1e-14)
  _assert_body_lanes(run)


@pytest.mark.parametrize("size,scalar,lanes", [(3, False, 4), (64, True, 4)])
def test_scan_keeps_scalar_body_when_vectorization_is_unwanted(size, scalar, lanes):
  step = _step(size, scalar=scalar)

  @sc.function
  def run(h0: Annotated[sc.VectorXd, size], xs: Annotated[sc.MatrixXd, (40, size)]):
    return sc.scan(step, h0, (xs,), length=40)[0]

  program = aot.lower_function(run, vector_width=lanes)
  body = _loop_body(program, _carried_loop(program))
  assert not any(n.op == ProgramOp.FOR and any(value.op == ProgramOp.SIN for value in walk_program(n)) for n in walk_program(body))


@pytest.mark.parametrize("dialect", ["gnu", "c"])
@pytest.mark.parametrize("lanes", [2, 4])
@pytest.mark.parametrize("shared", [False, True], ids=["distinct_inputs", "shared_input"])
def test_mapped_call_accepts_shared_inputs(tmp_path, dialect, lanes, shared):
  @sc.function
  def inner(read: sc.Vector2d, updated: sc.Vector2d) -> Annotated[sc.Vector2d, "result"]:
    value = read[0] + updated[0] + 7.0
    return sc.stack([value, value]).block()

  @sc.function
  def mapped(x: Annotated[sc.MatrixXd, (9, 2)]) -> Annotated[sc.MatrixXd, (9, 2), "y"]:
    return sc.vmap(inner, 9)(x, x if shared else sc.const(np.zeros((9, 2))))

  module = render_c_module(mapped, vector_width=lanes, dialect=dialect)
  function, _ = _compile_module(module, tmp_path, dialect)
  values = np.arange(18, dtype=np.float64)
  expected = np.repeat(values[::2] * (2 if shared else 1) + 7.0, 2)
  np.testing.assert_array_equal(_evaluate(function, values, 18)[:18], expected)
  assert any(n.op == ProgramOp.FOR and n.attrs.get("vector_mapped") and n.attrs["vector_count"] == 9 for n in walk_program(module.program))


@pytest.mark.parametrize("dialect", ["gnu", "c"])
@pytest.mark.parametrize("lanes", [2, 4])
def test_mapped_call_reads_input_through_int32_indices(tmp_path, dialect, lanes):
  from tests.codegen.test_float32 import _run_raw

  @sc.function
  def inner(a: sc.Vector2d) -> Annotated[sc.Vector2d, "b"]:
    return sc.stack([a[0], a[0]]).block()

  @sc.function
  def mapped(
    x: Annotated[sc.VectorXd, 18], indices: Annotated[sc.DenseTensor, sc.TensorType((9, 2), dtypes.int32)]
  ) -> Annotated[sc.MatrixXd, (9, 2), "y"]:
    return sc.vmap(inner, 9)(sc.gather(x, sc.cast(indices, "int64")))

  program = aot.lower_function(mapped, vector_width=lanes)
  values, indices = np.arange(18, dtype=np.float64), np.arange(18, dtype=np.int32).reshape(9, 2)
  out = np.full((9, 2), np.nan)
  _run_raw(program, tmp_path, [values, indices], [out], dialect=dialect)
  np.testing.assert_array_equal(out.ravel(), np.repeat(values[::2], 2))
  assert any(n.op == ProgramOp.LOAD and n.dtype == dtypes.int32 for n in walk_program(program))
  assert any(n.op == ProgramOp.FOR and n.attrs.get("vector_mapped") for n in walk_program(program))


def test_nested_stores_overlap_between_iterations(tmp_path):
  from tests.codegen.test_float32 import _run_raw

  @sc.function
  def overlap(
    x: Annotated[sc.VectorXd, 16], indices: Annotated[sc.DenseTensor, sc.TensorType((16, 2), dtypes.int64)]
  ) -> Annotated[sc.VectorXd, 17, "y"]:
    return sc.scatter(sc.const(np.zeros(17)), indices, sc.stack([x, x], axis=1), combine="set").block()

  seen = {}
  result = aot.lower_function(overlap, vector_width=4, observe=seen.__setitem__)
  values, out = np.arange(16, dtype=float), np.full(17, np.nan)
  indices = np.arange(16, dtype=np.int64)[:, None] + np.arange(2, dtype=np.int64)
  _run_raw(result, tmp_path, [values, indices], [out])
  np.testing.assert_array_equal(out, np.r_[values, values[-1]])

  def scatter_loops(program):
    return [
      n
      for n in walk_program(program)
      if n.op == ProgramOp.FOR and any(v.op == ProgramOp.LOAD and v.args[0].attrs["buffer"] == "indices" for v in walk_program(n))
    ]

  original = scatter_loops(seen["lowered"])
  scheduled = scatter_loops(result)
  assert original and [n.args[0] for n in scheduled] == [n.args[0] for n in original]
  assert not any("vector_helper" in n.attrs or n.args[0].attrs["kind"] == RangeKind.VECTOR for n in original)


def test_strided_batch_leaves_lanes_on_the_inner_loop(tmp_path):
  @sc.function
  def copy(x: Annotated[sc.VectorXd, 12]) -> Annotated[sc.VectorXd, 12, "y"]:
    return (x + 0.0).block()

  @sc.function
  def batch_copy(x: Annotated[sc.MatrixXd, (16, 12)]) -> Annotated[sc.MatrixXd, (16, 12), "y"]:
    return sc.vmap(copy, 16)(x)

  module = render_c_module(batch_copy, vector_width=4)
  function, _ = _compile_module(module, tmp_path, "gnu")
  values = np.arange(16 * 12, dtype=float).reshape(16, 12)
  np.testing.assert_array_equal(_evaluate(function, values, values.size)[: values.size].reshape(values.shape), values)
  assert [node.attrs["vector_count"] for node in walk_program(module.program) if "vector_helper" in node.attrs] == [12]


def test_flat_copy_with_two_columns_keeps_its_lanes(tmp_path):
  @sc.function
  def copy(x: Annotated[sc.VectorXd, 2000]) -> Annotated[sc.VectorXd, 1000, "y"]:
    return x.reshape((500, 4))[:, :2].ravel().block()

  module = render_c_module(copy, vector_width=4)
  function, _ = _compile_module(module, tmp_path, "gnu")
  values = np.arange(2000, dtype=float)
  np.testing.assert_array_equal(_evaluate(function, values, 1000)[:1000], values.reshape(500, 4)[:, :2].reshape(-1))
  assert [node.attrs["vector_count"] for node in walk_program(module.program) if "vector_helper" in node.attrs] == [1000]


@pytest.mark.parametrize(("size", "period", "lanes", "chunks"), [(64, 2, 4, 32), (64, 8, 4, 8), (6, 2, "auto", 2)])
def test_periodic_arithmetic_uses_affine_vector_chunks(tmp_path, size, period, lanes, chunks):
  from tests.codegen.test_float32 import _run_raw

  slots = np.arange(size) % period

  @sc.function
  def scaled(x: Annotated[sc.VectorXd, size], c: Annotated[sc.Expr[np.ndarray], period]):
    return (x * sc.gather(c, slots)).block()

  program = aot.lower_function(scaled, vector_width=lanes)
  helpers = [n for n in walk_program(program) if "vector_helper" in n.attrs]
  assert [n.attrs["vector_count"] for n in helpers] == [chunks]
  assert not any(n.dtype.is_integer and n.op in (ProgramOp.DIV, ProgramOp.MOD) for h in helpers for n in walk_program(h))
  x, c = np.arange(size, dtype=float), np.arange(1.0, period + 1.0)
  actual = np.empty_like(x)
  _run_raw(program, tmp_path, [x, c], [actual])
  np.testing.assert_array_equal(actual, x * c[slots])


_SELECTS = {
  "where": (lambda x, y: sc.where(x > y, x * 2.0, y - x), lambda x, y: np.where(x > y, x * 2.0, y - x)),
  "clamp": (lambda x, _: sc.where(x > 1.0, 1.0, x), lambda x, _: np.where(x > 1.0, 1.0, x)),
  "bounded_choice": (lambda x, y: sc.where((x > y) & (x < 1.5), x, 2.0 * y), lambda x, y: np.where((x > y) & (x < 1.5), x, 2.0 * y)),
}


@pytest.mark.parametrize("dialect", ["gnu", "c"])
@pytest.mark.parametrize("kind", _SELECTS)
def test_float_selects_blend_lanes(tmp_path, dialect, kind):
  body, reference = _SELECTS[kind]

  @sc.function(f"select_{kind}")
  def select(x: Annotated[sc.VectorXd, 2 * 66]) -> Annotated[sc.VectorXd, 66, "y"]:
    return body(x[:66], x[66:]).block()

  module = render_c_module(select, vector_width=4, dialect=dialect)
  helpers = [n for n in walk_program(module.program) if "vector_helper" in n.attrs]
  assert any(n.op == ProgramOp.SELECT and n.dtype.is_floating for helper in helpers for n in walk_program(helper))
  if dialect == "gnu":
    assert re.search(r"typedef int64_t \w+_vec_i64 __attribute__\(\(vector_size", module.source)
    assert " & ~" in module.source
  else:
    assert re.search(r"^    y\[.*\] = .* \? .* : .*;", module.source, re.MULTILINE)
  function, _ = _compile_module(module, tmp_path, dialect)
  x = np.random.default_rng(3).normal(size=2 * 66)
  x[66:70] = x[:4]
  np.testing.assert_array_equal(_evaluate(function, x, 66)[:66], reference(x[:66], x[66:]))


@pytest.mark.parametrize("dialect", ["gnu", "c"])
@pytest.mark.parametrize("join", ["concat", "stack"])
def test_mapped_join_with_inner_index_predicate_vectorizes(tmp_path, dialect, join):
  @sc.function
  def stage(x: sc.Vector3d):
    joined = sc.concat([x[:1], x[1:] * 2.0]) if join == "concat" else sc.stack([x, x * 2.0], axis=1)
    return (joined * joined).sum(axis=-1).block()

  batch = sc.vmap(stage, 9)
  module = render_c_module(batch, vector_width=4, dialect=dialect)
  (chunks,) = [n for n in walk_program(module.program) if n.op == ProgramOp.FOR and n.attrs.get("vector_mapped")]
  (lanes,) = chunks.args[1:]
  assert lanes.args[0].attrs["vector_width"] == 4
  assert any(n.op == ProgramOp.SELECT and n.dtype.is_floating for n in walk_program(chunks))

  x = np.arange(-13.0, 14.0).reshape(9, 3)
  joined = np.concatenate([x[:, :1], x[:, 1:] * 2.0], axis=1) if join == "concat" else np.stack([x, x * 2.0], axis=2)
  expected = (joined * joined).sum(axis=-1)
  function, _ = _compile_module(module, tmp_path, dialect)
  np.testing.assert_array_equal(_evaluate(function, x, expected.size)[: expected.size].reshape(expected.shape), expected)


def test_mapped_select_with_stage_index_predicate_stays_scalar(tmp_path):
  @sc.function
  def stage(x: sc.Vector3d, i: Annotated[sc.DenseTensor, sc.TensorType((), dtypes.int64)]):
    index = i.cast("int32") + sc.const(1, dtype="int32")
    return sc.where(index % sc.const(3, dtype="int32") < sc.const(2, dtype="int32"), x, -x).block()

  indices = np.arange(9, dtype=np.int64)

  @sc.function
  def batch(x: Annotated[sc.MatrixXd, (9, 3)]):
    return sc.vmap(stage, 9)(x, sc.const(indices))

  module = render_c_module(batch, vector_width=4, dialect="gnu")
  assert not any(n.op == ProgramOp.FOR and n.attrs.get("vector_mapped") for n in walk_program(module.program))
  x = np.arange(1.0, 28.0).reshape(9, 3)
  expected = np.where((indices[:, None] + 1) % 3 < 2, x, -x)
  function, _ = _compile_module(module, tmp_path, "gnu")
  np.testing.assert_array_equal(_evaluate(function, x, x.size)[: x.size].reshape(x.shape), expected)


def test_a_floating_comparison_and_table_mask_stay_scalar(tmp_path):
  mask = np.random.default_rng(8).integers(2, size=66).astype(bool)

  @sc.function
  def select(x: Annotated[sc.VectorXd, 66]) -> Annotated[sc.VectorXd, 66, "y"]:
    return sc.where((x > 0.5) & sc.const(mask), x, -x).block()

  module = render_c_module(select, vector_width=4)
  assert not any("vector_helper" in n.attrs for n in walk_program(module.program))
  function, _ = _compile_module(module, tmp_path, "gnu")
  x = np.linspace(-1.0, 2.0, 66)
  np.testing.assert_array_equal(_evaluate(function, x, 66)[:66], np.where((x > 0.5) & mask, x, -x))


def test_a_scalar_store_does_not_keep_its_readers_scalar():
  @sc.function
  def rounded(x: Annotated[sc.VectorXd, 64]) -> sc.Tup[Annotated[sc.VectorXd, 64, "y"], Annotated[sc.VectorXd, 64, "z"]]:
    y = (x.cast("float32") * 2.0).cast("float64").block()
    return sc.tup(y, (y * 3.0 + 1.0).block())

  loops = [n for n in walk_program(render_c_module(rounded, vector_width=4).program) if n.op == ProgramOp.FOR]
  assert any(n.args[0].attrs["kind"] == RangeKind.VECTOR for n in loops)
  x = np.linspace(-3.0, 3.0, 64)
  y = (x.astype(np.float32) * np.float32(2.0)).astype(np.float64)
  actual_y, actual_z = rounded(x)
  np.testing.assert_array_equal(actual_y, y)
  np.testing.assert_array_equal(actual_z, y * 3.0 + 1.0)


def test_a_mapped_body_with_a_contraction_vectorizes_its_batch():
  @sc.function
  def layer(x: Annotated[sc.VectorXd, 256], w: Annotated[sc.MatrixXd, (4, 256)]) -> Annotated[sc.Vector4d, "y"]:
    hidden = ((x.exp() + 1.0).log()).block()
    return (w @ hidden).block()

  @sc.function
  def cars(X: Annotated[sc.MatrixXd, (8, 256)], w: Annotated[sc.MatrixXd, (4, 256)]) -> Annotated[sc.MatrixXd, (8, 4), "Y"]:
    return sc.vmap(layer, 8)(X, sc.broadcast(w))

  nodes = walk_program(render_c_module(cars, vector_width=4).program)
  assert any(n.op == ProgramOp.FOR and n.attrs.get("vector_mapped") for n in nodes)
  rng = np.random.default_rng(4)
  X, w = rng.normal(size=(8, 256)), rng.normal(size=(4, 256))
  np.testing.assert_allclose(cars(X, w), np.log(np.exp(X) + 1.0) @ w.T, rtol=1e-13, atol=1e-12)


def test_a_column_major_store_vectorizes_its_unit_stride_axis(tmp_path):
  @sc.function
  def scaled(
    x: Annotated[sc.Expr[np.ndarray], (8, 64), sc.ColumnMajor],
  ) -> Annotated[sc.Expr[np.ndarray], (8, 64), "y", sc.ColumnMajor]:
    return (x * 2.0 + 1.0).block()

  module = render_c_module(scaled, vector_width=4)
  assert [node.attrs["vector_count"] for node in walk_program(module.program) if "vector_helper" in node.attrs] == [8]
  function, _ = _compile_module(module, tmp_path, "gnu")
  values = np.arange(512, dtype=float)
  np.testing.assert_array_equal(_evaluate(function, values, 512)[:512], values * 2.0 + 1.0)


@pytest.mark.parametrize("lanes", [2, 4, 8, "auto"])
@pytest.mark.parametrize("dialect", ["gnu", "c"])
@pytest.mark.parametrize(("columns", "sums"), [(7, [2, 4]), (8, [4]), (15, [2, 4, 4]), (24, [4, 4]), (37, [2, 4, 4])])
def test_sums_of_contiguous_reads_fill_four_registers(tmp_path, lanes, dialect, columns, sums) -> None:
  """A group is 16 columns of one row, 8 of two or 4 of four, at every width. The two rows left of six fill two registers."""

  @sc.function
  def update(b: Annotated[sc.MatrixXd, (5, columns)]):
    a = sc.const(np.arange(30.0).reshape(6, 5) - 11)
    return (1 - a @ b).block()

  module = render_c_module(update, vector_width=lanes, dialect=dialect)
  helpers = [n for n in walk_program(module.program) if "vector_helper" in n.attrs]
  assert sorted(len({n.attrs["target"] for n in walk_program(h) if n.attrs.get("ordered_reduction")}) for h in helpers) == sums
  b = np.random.default_rng(3).integers(-9, 10, size=(5, columns)).astype(float)
  for width in (1, 2, 4, 8) if lanes == "auto" else (lanes,):
    (folder := tmp_path / str(width)).mkdir()
    defines = (f"-DSCALY_VECTOR_WIDTH={width}",) if lanes == "auto" else ()
    function, _ = _compile_module(module, folder, dialect, defines=defines)
    actual = _evaluate(function, b, 6 * columns)[: 6 * columns].reshape(6, columns)
    np.testing.assert_array_equal(actual, 1 - (np.arange(30.0).reshape(6, 5) - 11) @ b)


def test_sums_of_strided_reads_stay_scalar() -> None:
  @sc.function
  def product(a: Annotated[sc.MatrixXd, (16, 5)], x: Annotated[sc.VectorXd, 5]):
    return (a @ x).block()

  assert not any("vector_helper" in n.attrs for n in walk_program(render_c_module(product, vector_width=4).program))
