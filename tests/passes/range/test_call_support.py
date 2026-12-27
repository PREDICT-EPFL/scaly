"""Callee support survives mapped and nested procedure boundaries."""

from typing import Annotated
import numpy as np
import pytest
import scaly as sc
from scipy import sparse

from scaly.codegen import render_c_module
from scaly.ir import range as r
from scaly.ir.program import ProgramOp, walk_program
from scaly.ir.range import RangeNode
from scaly.ir.types import CanonicalPattern, dtypes
from scaly.passes.range import lower_function
from scaly.passes.range.symbolic import simplify
from tests.passes.range.counting import executed


def _arithmetic(node):
  if node.op == ProgramOp.FOR:
    start, stop, step = (bound.attrs["value"] for bound in node.args[0].args)
    return len(range(start, stop, step)) * sum(_arithmetic(child) for child in node.args[1:])
  return int(node.dtype.is_floating and node.op in (ProgramOp.ADD, ProgramOp.MUL, ProgramOp.COS)) + sum(_arithmetic(child) for child in node.args)


@pytest.mark.parametrize("distinct_windows", [False, True])
def test_mapped_nested_calls_share_a_support_variant(distinct_windows):
  mask = np.zeros((3, 12, 4))
  mask[:, np.arange(12), np.arange(12) % 4] = 1
  if distinct_windows:
    mask[1] = np.roll(mask[1], 1, axis=1)

  @sc.function("support_inner")
  def inner(x: sc.Vector4d, d: Annotated[sc.MatrixXd, (12, 4)]):
    return (d * x.cos() + d * x).sum(axis=1).block()

  @sc.function("support_middle")
  def middle(x: sc.Vector4d, d: Annotated[sc.MatrixXd, (12, 4)]):
    return inner(x, d).block()

  @sc.function("support_stage")
  def stage(x: sc.Vector4d, d: Annotated[sc.MatrixXd, (12, 4)], e: Annotated[sc.MatrixXd, (12, 4)]):
    return (middle(x, d) + middle(x, e)).block()

  @sc.function("support_host")
  def host(
    x: Annotated[sc.MatrixXd, (3, 4)],
    d: Annotated[sc.DenseTensor, sc.TensorType((3, 12, 4))],
    e: Annotated[sc.DenseTensor, sc.TensorType((3, 12, 4))],
  ):
    return sc.vmap(stage, 3)(x, d * sc.const(mask), e * sc.const(mask)).block()

  rng = np.random.default_rng(225)
  x, d, e = rng.normal(size=(3, 4)), rng.normal(size=(3, 12, 4)), rng.normal(size=(3, 12, 4))
  expected = ((d + e) * mask * (np.cos(x) + x)[:, None, :]).sum(axis=2)
  np.testing.assert_allclose(host(x, d, e), expected, atol=1e-14)
  program = render_c_module(host, vector_width=1).program
  for name in ("support_middle", "support_inner"):
    variants = [proc for proc in program.args if proc.attrs["name"].startswith(name)]
    assert len(variants) == 1
    assert variants[0].attrs["name"].startswith(f"{name}_support")
    calls = [n for n in walk_program(program) if n.op == ProgramOp.CALL and n.attrs["callee"].startswith(name)]
    assert calls and {n.attrs["callee"] for n in calls} == {variants[0].attrs["name"]}
  inner_proc = next(proc for proc in program.args if proc.attrs["name"].startswith("support_inner"))
  assert _arithmetic(inner_proc) <= (120 if distinct_windows else 60)


@pytest.mark.parametrize("lowering", ["block", "opaque"])
def test_distinct_supports_keep_separate_variants_and_full_support_keeps_its_symbol(lowering):
  masks = np.array([[1.0, 0, 0, 0], [0.0, 1, 0, 0]])

  @sc.function("distinct_support_inner")
  def inner(x: sc.Vector4d):
    return getattr(x.sin(), lowering)()

  @sc.function("distinct_support_host")
  def host(x: sc.Matrix44d):
    return sc.stack((inner(x[0] * masks[0]), inner(x[1] * masks[0]), inner(x[2] * masks[1]), inner(x[3]))).block()

  x = np.random.default_rng(225).normal(size=(4, 4))
  np.testing.assert_allclose(host(x), np.sin(x * np.vstack((masks[0], masks[0], masks[1], np.ones(4)))))
  program = render_c_module(host, vector_width=1).program
  procs = [proc for proc in program.args if proc.attrs["name"].startswith("distinct_support_inner")]
  assert len(procs) == 3
  assert sum(proc.attrs["name"] == "distinct_support_inner" for proc in procs) == 1
  calls = [n.attrs["callee"] for n in program.args[-1].args if n.op == ProgramOp.CALL]
  assert len(calls) == 4
  assert calls.count("distinct_support_inner") == 1
  assert len(set(calls)) == 3


def test_call_support_variants_are_bounded_with_a_sound_fallback():
  masks = ((np.arange(1, 35)[:, None] >> np.arange(6)) & 1).astype(float)

  @sc.function("bounded_support_inner")
  def inner(x: Annotated[sc.VectorXd, 6]):
    return x.sin().block()

  @sc.function("bounded_support_host")
  def host(x: Annotated[sc.MatrixXd, (34, 6)]):
    return sc.stack([inner(x[i] * masks[i]) for i in range(34)]).block()

  x = np.random.default_rng(225).normal(size=(34, 6))
  np.testing.assert_allclose(host(x), np.sin(x * masks))
  procs = [proc for proc in render_c_module(host, vector_width=1).program.args if proc.attrs["name"].startswith("bounded_support_inner")]
  assert len(procs) == 33
  assert sum(proc.attrs["name"].startswith("bounded_support_inner_support") for proc in procs) == 32


@pytest.mark.parametrize("kind", ["sum", "max", "min"])
def test_supported_reductions_include_absent_zeros(kind):
  mask = np.array([[0.0, 0, 0, 0], [1.0, 0, 0, 0], [1.0, 1, 1, 1]])

  @sc.function("reduce_support_inner")
  def inner(x: Annotated[sc.MatrixXd, (3, 4)]):
    return getattr(x, kind)(axis=1).block()

  @sc.function("reduce_support_host")
  def host(x: Annotated[sc.MatrixXd, (3, 4)]):
    return inner(x * mask).block()

  x = np.array([[-1.0, -2, -3, -4], [-1.0, -2, -3, -4], [1.0, 2, 3, 4]])
  np.testing.assert_allclose(host(x), getattr(np, kind)(x * mask, axis=1))


@pytest.mark.parametrize("kind", ["max", "min"])
def test_specialized_scalar_sparse_extrema_keep_outer_coordinates(kind):
  pattern = CanonicalPattern((3, 4), (0, 0, 1, 2), (0, 2, 1, 3))
  mask = np.array([1.0, 0, 1, 1])
  axes = (None, 0, -1, ())
  build, arg = (sc.max, sc.argmax) if kind == "max" else (sc.min, sc.argmin)
  reference, arg_reference = (np.max, np.argmax) if kind == "max" else (np.min, np.argmin)

  @sc.function("scalar_support_extrema")
  def inner(x: sc.Vector4d):
    source = sc.pack(x, pattern).scalar()
    return tuple((build(source, axis=axis, keepdims=True), arg(source, axis=axis if axis != () else 1, keepdims=True)) for axis in axes)

  @sc.function("scalar_support_extrema_host")
  def host(x: sc.Vector4d):
    return tuple(tuple(value.block() for value in pair) for pair in inner(x * mask))

  for x in (np.array([-1.0, 2, 0, -3]), np.array([np.nan, 2, 0, np.nan])):
    dense = np.zeros(pattern.shape)
    dense[pattern.rows, pattern.cols] = x * mask
    for (value, index), axis in zip(host(x), axes, strict=True):
      np.testing.assert_equal(value.toarray() if sparse.issparse(value) else value, reference(dense, axis=axis, keepdims=True))
      np.testing.assert_equal(index, arg_reference(dense, axis=axis if axis != () else 1, keepdims=True))


def test_known_zeros_that_do_not_fold_leave_no_run_time_mask():
  """The zeros of the result follow no pattern, so a loop over its entries would need a table as large as the result."""
  rng = np.random.default_rng(42)
  left, right = ((rng.random(shape) < 0.32).astype(float) for shape in ((512, 7), (7, 512)))

  @sc.function
  def product(x: Annotated[sc.MatrixXd, (512, 7)], y: Annotated[sc.MatrixXd, (7, 512)]):
    return (x * left) @ (y * right)

  module = render_c_module(product, vector_width=1)
  assert module.workspace_size == 0
  assert not any(node.op == ProgramOp.SELECT for node in walk_program(module.program))
  assert len(module.source) < 50_000


def test_a_known_zero_does_not_replace_the_select_that_makes_it():
  """The support of a guarded value has the guard's condition, and only the guard keeps ``1 / 0`` out of the result."""
  x, i = r.param("x", 4, dtypes.float64, "input"), r.range_(0, r.Dense(4))
  known, zero = r.index(r.table(np.array([True, False, False, True])), i), r.const(0, dtypes.float64)
  guarded = r.alu(ProgramOp.SELECT, known, r.alu(ProgramOp.DIV, r.const(1, dtypes.float64), r.index(x, i)), zero)
  assert simplify(RangeNode(ProgramOp.SELECT, (known, guarded, zero), {"support": True}, dtype=dtypes.float64)) is guarded


@pytest.mark.parametrize("width", [16, 128])
def test_products_of_any_size_skip_the_columns_known_to_be_zero(width):
  mask = np.zeros(12)
  mask[[1, 2, 3, 8]] = 1

  def layers(x, w, gate):
    d = x * mask
    for _ in range(3):
      d = gate[:, None] * (w @ d) + d
    return d

  formals = (
    Annotated[sc.MatrixXd, (width, 12), "x"],
    Annotated[sc.MatrixXd, (width, width), "w"],
    Annotated[sc.VectorXd, width, "gate"],
  )
  inner = sc.Function.build(layers, formals, name="absent_columns")
  host = sc.Function.build(lambda x, w, gate: inner(x, w, gate), formals, name="absent_columns_host")

  rng = np.random.default_rng(613)
  args = rng.normal(size=(width, 12)), rng.normal(size=(width, width)) / width, rng.normal(size=width)
  np.testing.assert_allclose(host(*args), layers(*args), rtol=1e-12, atol=1e-14)
  counts = executed(lower_function(host))
  assert counts[ProgramOp.SELECT] == 0
  # Three products and gates over the four active columns, after one multiplication by the mask.
  assert counts[ProgramOp.MUL] <= 3 * 4 * width * (width + 1) + 12 * width
