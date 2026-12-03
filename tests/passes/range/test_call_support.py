"""Callee support survives mapped and nested procedure boundaries."""

import numpy as np
import pytest
import scaly as sc
from scipy import sparse

from scaly.codegen import render_c_module
from scaly.ir.program import ProgramOp, walk_program
from scaly.ir.types import CanonicalPattern


def _arithmetic(node):
  if node.op == ProgramOp.FOR:
    start, stop, step = (bound.attrs["value"] for bound in node.args[0].args)
    return len(range(start, stop, step)) * sum(_arithmetic(child) for child in node.args[1:])
  return int(node.dtype.is_floating and node.op in (ProgramOp.ADD, ProgramOp.MUL, ProgramOp.COS)) + sum(_arithmetic(child) for child in node.args)


@pytest.mark.parametrize("distinct_windows", [False, True])
def test_mapped_nested_calls_share_a_support_variant(range_ir, distinct_windows):
  mask = np.zeros((3, 12, 4))
  mask[:, np.arange(12), np.arange(12) % 4] = 1
  if distinct_windows:
    mask[1] = np.roll(mask[1], 1, axis=1)

  @sc.function(sc.arg("x", 4), sc.arg("d", (12, 4)), name="support_inner")
  def inner(x, d):
    return (d * x.cos() + d * x).sum(axis=1).block()

  @sc.function(sc.arg("x", 4), sc.arg("d", (12, 4)), name="support_middle")
  def middle(x, d):
    return inner(x, d).block()

  @sc.function(sc.arg("x", 4), sc.arg("d", (12, 4)), sc.arg("e", (12, 4)), name="support_stage")
  def stage(x, d, e):
    return (middle(x, d) + middle(x, e)).block()

  @sc.function(sc.arg("x", (3, 4)), sc.arg("d", (3, 12, 4)), sc.arg("e", (3, 12, 4)), name="support_host")
  def host(x, d, e):
    return sc.vmap(stage, 3)(x, d * sc.const(mask), e * sc.const(mask)).block()

  rng = np.random.default_rng(225)
  x, d, e = rng.normal(size=(3, 4)), rng.normal(size=(3, 12, 4)), rng.normal(size=(3, 12, 4))
  expected = ((d + e) * mask * (np.cos(x) + x)[:, None, :]).sum(axis=2)
  np.testing.assert_allclose(host(x, d, e), expected, atol=1e-14)
  program = render_c_module(host, lanes=1).program
  for name in ("support_middle", "support_inner"):
    variants = [proc for proc in program.args if proc.attrs["name"].startswith(name)]
    assert len(variants) == 1
    assert variants[0].attrs["name"].startswith(f"{name}_support")
    calls = [n for n in walk_program(program) if n.op == ProgramOp.CALL and n.attrs["callee"].startswith(name)]
    assert calls and {n.attrs["callee"] for n in calls} == {variants[0].attrs["name"]}
  inner_proc = next(proc for proc in program.args if proc.attrs["name"].startswith("support_inner"))
  assert _arithmetic(inner_proc) <= (120 if distinct_windows else 60)


@pytest.mark.parametrize("lowering", ["block", "opaque"])
def test_distinct_supports_keep_separate_variants_and_full_support_keeps_its_symbol(range_ir, lowering):
  masks = np.array([[1.0, 0, 0, 0], [0.0, 1, 0, 0]])

  @sc.function(sc.arg("x", 4), name="distinct_support_inner")
  def inner(x):
    return getattr(x.sin(), lowering)()

  @sc.function(sc.arg("x", (4, 4)), name="distinct_support_host")
  def host(x):
    return sc.stack((inner(x[0] * masks[0]), inner(x[1] * masks[0]), inner(x[2] * masks[1]), inner(x[3]))).block()

  x = np.random.default_rng(225).normal(size=(4, 4))
  np.testing.assert_allclose(host(x), np.sin(x * np.vstack((masks[0], masks[0], masks[1], np.ones(4)))))
  program = render_c_module(host, lanes=1).program
  procs = [proc for proc in program.args if proc.attrs["name"].startswith("distinct_support_inner")]
  assert len(procs) == 3
  assert sum(proc.attrs["name"] == "distinct_support_inner" for proc in procs) == 1
  calls = [n.attrs["callee"] for n in program.args[-1].args if n.op == ProgramOp.CALL]
  assert len(calls) == 4
  assert calls.count("distinct_support_inner") == 1
  assert len(set(calls)) == 3


def test_call_support_variants_are_bounded_with_a_sound_fallback(range_ir):
  masks = ((np.arange(1, 35)[:, None] >> np.arange(6)) & 1).astype(float)

  @sc.function(sc.arg("x", 6), name="bounded_support_inner")
  def inner(x):
    return x.sin().block()

  @sc.function(sc.arg("x", (34, 6)), name="bounded_support_host")
  def host(x):
    return sc.stack([inner(x[i] * masks[i]) for i in range(34)]).block()

  x = np.random.default_rng(225).normal(size=(34, 6))
  np.testing.assert_allclose(host(x), np.sin(x * masks))
  procs = [proc for proc in render_c_module(host, lanes=1).program.args if proc.attrs["name"].startswith("bounded_support_inner")]
  assert len(procs) == 33
  assert sum(proc.attrs["name"].startswith("bounded_support_inner_support") for proc in procs) == 32


@pytest.mark.parametrize("kind", ["sum", "max", "min"])
def test_supported_reductions_include_absent_zeros(range_ir, kind):
  mask = np.array([[0.0, 0, 0, 0], [1.0, 0, 0, 0], [1.0, 1, 1, 1]])

  @sc.function(sc.arg("x", (3, 4)), name="reduce_support_inner")
  def inner(x):
    return getattr(x, kind)(axis=1).block()

  @sc.function(sc.arg("x", (3, 4)), name="reduce_support_host")
  def host(x):
    return inner(x * mask).block()

  x = np.array([[-1.0, -2, -3, -4], [-1.0, -2, -3, -4], [1.0, 2, 3, 4]])
  np.testing.assert_allclose(host(x), getattr(np, kind)(x * mask, axis=1))


@pytest.mark.parametrize("kind", ["max", "min"])
def test_specialized_scalar_sparse_extrema_keep_outer_coordinates(range_ir, kind):
  pattern = CanonicalPattern((3, 4), (0, 0, 1, 2), (0, 2, 1, 3))
  mask = np.array([1.0, 0, 1, 1])
  axes = (None, 0, -1, ())
  build, arg = (sc.max, sc.argmax) if kind == "max" else (sc.min, sc.argmin)
  reference, arg_reference = (np.max, np.argmax) if kind == "max" else (np.min, np.argmin)

  @sc.function(sc.arg("x", 4), name="scalar_support_extrema")
  def inner(x):
    source = sc.pack(x, pattern).scalar()
    return tuple((build(source, axis=axis, keepdims=True), arg(source, axis=axis if axis != () else 1, keepdims=True)) for axis in axes)

  @sc.function(sc.arg("x", 4), name="scalar_support_extrema_host")
  def host(x):
    return tuple(tuple(value.block() for value in pair) for pair in inner(x * mask))

  for x in (np.array([-1.0, 2, 0, -3]), np.array([np.nan, 2, 0, np.nan])):
    dense = np.zeros(pattern.shape)
    dense[pattern.rows, pattern.cols] = x * mask
    for (value, index), axis in zip(host(x), axes, strict=True):
      np.testing.assert_equal(value.toarray() if sparse.issparse(value) else value, reference(dense, axis=axis, keepdims=True))
      np.testing.assert_equal(index, arg_reference(dense, axis=axis if axis != () else 1, keepdims=True))
