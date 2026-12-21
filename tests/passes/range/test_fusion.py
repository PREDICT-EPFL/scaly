"""Fusion decided at lowering: each rule against NumPy, with the work and storage it must leave."""

from __future__ import annotations

import math
from typing import Annotated
from collections.abc import Callable

import numpy as np
import pytest
from scipy import sparse

import scaly as sc
from scaly.codegen.toolchain import find_c_compiler
from scaly.function.sugar import _mapped_call
from scaly.ir.expr import Expr, _scatter_zero
from scaly.ir.types import CanonicalPattern
from scaly.ir.program import ProgramNode, ProgramOp, walk_program
from scaly.passes.range import lower_function, main_proc
from scaly.passes.program._common import trip_count

needs_cc = pytest.mark.skipif(find_c_compiler() is None, reason="no C compiler available for JIT numeric check")


def _function(name: str, shapes: tuple[tuple[int, ...], ...], body: Callable[..., Expr]) -> sc.Function:
  def fn_body(inputs):
    return body(*inputs)

  fn = sc.Function.build(
    fn_body,
    (sc.Tup.of(*(Annotated[sc.Expr[np.ndarray], s, f"x{k}"] for k, s in enumerate(shapes))),),
    outputs=Annotated[sc.AnyTensor, "y"],
    name=name,
  )

  return fn


def _lowered(fn: sc.Function) -> ProgramNode:
  seen: dict[str, ProgramNode] = {}
  lower_function(fn, observe=seen.__setitem__)
  return main_proc(seen["lowered"])


def _privates(proc: ProgramNode) -> list[ProgramNode]:
  return [s for s in proc.args if s.op == ProgramOp.BUFFER and s.attrs["address_space"] == "private" and "values" not in s.attrs]


def _work(proc: ProgramNode, op: ProgramOp) -> int:
  """How many times ``op`` runs, counting each occurrence once per trip of its enclosing loops."""
  total = 0
  stack = [(stmt, 1) for stmt in proc.args]
  while stack:
    node, trips = stack.pop()
    if not any(n.op == op for n in walk_program(node)):
      continue
    if node.op == ProgramOp.FOR:
      count = trip_count(node.args[0])
      assert count is not None
      stack.extend((arg, trips * count) for arg in node.args[1:])
      continue
    total += trips * sum(n.op == op for n in walk_program(node))
  return total


def _check(fn: sc.Function, shapes: tuple[tuple[int, ...], ...], reference: Callable[..., np.ndarray]) -> None:
  rng = np.random.default_rng(69)
  values = tuple(rng.uniform(-1.0, 1.0, s) for s in shapes)
  np.testing.assert_allclose(fn(values), reference(*values), rtol=1e-13, atol=1e-14)


_MOVEMENT = {
  "strided_slice": (((6, 4), (3, 2)), lambda a, b: a[::2, 1:3] * b, lambda a, b: a[::2, 1:3] * b),
  "contiguous_slice": (((5, 2), (4, 2)), lambda a, b: a[1:] + b, lambda a, b: a[1:] + b),
  "gather_transpose": (
    ((3, 4), (5,)),
    lambda a, b: sc.gather(a.T.reshape((12,)), np.array([0, 5, 7, 11, 2])) * b,
    lambda a, b: a.T.reshape(12)[[0, 5, 7, 11, 2]] * b,
  ),
}


@needs_cc
@pytest.mark.parametrize("case", sorted(_MOVEMENT))
def test_movement_is_an_index_remap(case: str) -> None:
  """A transpose, reshape, slice or gather under an elementwise operation is read in place: the
  lowered procedure holds no temporary, and the values match NumPy."""
  shapes, body, reference = _MOVEMENT[case]
  fn = _function(f"remap_{case}", shapes, lambda *xs: body(*xs).sin())
  assert not _privates(_lowered(fn))
  _check(fn, shapes, lambda *xs: np.sin(reference(*xs)))


@needs_cc
def test_empty_reshape_transpose_keeps_the_nonempty_concat_piece() -> None:
  shapes = ((0, 3, 4), (4, 2))
  fn = _function("empty_reshape_concat", shapes, lambda a, b: sc.concat((a.transpose((2, 0, 1)).reshape((4, 0)), b), axis=1))
  assert not _privates(_lowered(fn))
  _check(fn, shapes, lambda a, b: np.concatenate((a.transpose(2, 0, 1).reshape(4, 0), b), axis=1))


@needs_cc
def test_single_consumer_chain_is_one_loop() -> None:
  fn = _function("chain", ((16,), (16,)), lambda x, y: ((x.sin() + y) * y).exp())
  proc = _lowered(fn)
  assert not _privates(proc)
  assert sum(s.op == ProgramOp.FOR for s in proc.args) == 1
  assert _work(proc, ProgramOp.SIN) == 16
  _check(fn, ((16,), (16,)), lambda x, y: np.exp((np.sin(x) + y) * y))


@needs_cc
def test_value_read_by_two_agreeing_consumers_is_computed_once() -> None:
  fn = _function("shared", ((16,),), lambda x: x.sin().exp() + x.sin().cos())
  proc = _lowered(fn)
  assert _work(proc, ProgramOp.SIN) == 16
  assert not _privates(proc)
  assert sum(s.op == ProgramOp.FOR for s in proc.args) == 1
  _check(fn, ((16,),), lambda x: np.exp(np.sin(x)) + np.cos(np.sin(x)))


@needs_cc
@pytest.mark.parametrize("consumer", ["broadcast", "matmul_operand"])
def test_value_read_several_times_per_element_is_stored(consumer: str) -> None:
  """A broadcast operand or a matrix product operand is read more than once per element, so it is
  computed once into storage rather than at each read."""
  if consumer == "broadcast":
    fn = _function("reread_broadcast", ((4,), (3, 4)), lambda x, y: x.sin() * y)
    reference = lambda x, y: np.sin(x) * y
  else:
    fn = _function("reread_matmul", ((4,), (3, 4)), lambda x, y: y @ x.sin())
    reference = lambda x, y: y @ np.sin(x)
  proc = _lowered(fn)
  assert _work(proc, ProgramOp.SIN) == 4
  _check(fn, ((4,), (3, 4)), reference)


@needs_cc
def test_matmul_operand_read_once_is_inlined() -> None:
  """A product reads each entry of a matrix operand once when the other operand is a vector."""
  fn = _function("once_matmul", ((3, 4), (4,)), lambda a, x: a.sin() @ x)
  proc = _lowered(fn)
  assert not _privates(proc)
  assert _work(proc, ProgramOp.SIN) == 12
  _check(fn, ((3, 4), (4,)), lambda a, x: np.sin(a) @ x)


@needs_cc
@pytest.mark.parametrize("width", [None, 5])
def test_folded_matmul_seeds_keep_their_logical_layout(width):
  rows, cols = (0, 0, 1, 2, 2), (0, 3, 2, 1, 3)
  pattern = CanonicalPattern((3, 4), rows, cols)
  weights = np.array([1.5, 2.0, -1.0, 0.75, -0.5])
  shape = (4,) if width is None else (4, width)

  @sc.function(f"folded_seeds_{width}")
  def derivative(x: Annotated[sc.DenseTensor, sc.TensorType(shape)], seeds: Annotated[sc.DenseTensor, sc.TensorType((2, *shape)), "seeds"]):
    w = sc.pack(weights, pattern)
    return sc.jvp_many(w @ x, x, seeds).block()

  w = np.zeros((3, 4))
  w[rows, cols] = weights
  seeds = np.random.default_rng(69).normal(size=(2, *shape))
  expected = np.stack([w @ seed for seed in seeds])
  actual = derivative(np.zeros(shape), seeds)
  np.testing.assert_allclose(actual if width is None else actual.toarray(), expected, atol=1e-14)
  assert not _privates(_lowered(derivative))
  assert not any(n.op in (ProgramOp.DIV, ProgramOp.MOD) for n in walk_program(main_proc(lower_function(derivative))))


@needs_cc
def test_seed_pointwise_maps_share_the_active_pairs():
  mask = np.array([[1, 1, 1, 1], [0, 0, 0, 0], [1, 1, 1, 1]], dtype=float)

  @sc.function("seed_layout_inner")
  def inner(x: sc.Vector4d, d: Annotated[sc.MatrixXd, (3, 4)]):
    return (((d * x.cos()) * (2 + x)) / (1 + x * x)).block()

  @sc.function("seed_layout_map")
  def mapped(x: Annotated[sc.MatrixXd, (2, 4)], d: Annotated[sc.DenseTensor, sc.TensorType((2, 3, 4))]):
    return sc.vmap(inner, 2)(x, d * mask).block()

  rng = np.random.default_rng(69)
  x, d = rng.normal(size=(2, 4)), rng.normal(size=(2, 3, 4))
  np.testing.assert_allclose(mapped(x, d), (d * mask) * (np.cos(x) * (2 + x) / (1 + x * x))[:, None, :], atol=1e-14)
  seen: dict[str, ProgramNode] = {}
  lower_function(mapped, observe=seen.__setitem__)
  root = main_proc(seen["lowered"])
  (loop,) = [n for n in root.args if n.op == ProgramOp.FOR and n.args[0].attrs.get("mapped")]
  writes = {n.args[0].attrs["buffer"] for n in walk_program(loop) if n.op == ProgramOp.STORE}
  assert not any(s.attrs["name"] in writes and np.prod(s.attrs["shape"]) == 12 for s in _privates(root))


@pytest.mark.xfail(strict=True, reason="no issue yet: a rolled store does not narrow to its known support")
@needs_cc
def test_seed_contraction_applies_the_activation_before_storing():
  mask = np.array([[1, 1, 1, 1], [0, 0, 0, 0], [1, 1, 1, 1]], dtype=float)

  @sc.function("seed_activation_inner")
  def inner(x: sc.Vector4d, d: Annotated[sc.MatrixXd, (3, 4)], w: sc.Matrix44d):
    return (sc.jvp_many(w @ (w @ x).sin(), x, d) * x.cos()).block()

  @sc.function("seed_activation_map")
  def mapped(x: Annotated[sc.MatrixXd, (2, 4)], d: Annotated[sc.DenseTensor, sc.TensorType((2, 3, 4))], w: sc.Matrix44d):
    return sc.vmap(inner, 2)(x, d * mask, sc.broadcast(w)).block()

  rng = np.random.default_rng(69)
  x, d, w = rng.normal(size=(2, 4)), rng.normal(size=(2, 3, 4)), rng.normal(size=(4, 4))
  hidden = ((d * mask) @ w.T) * np.cos(x @ w.T)[:, None, :]
  np.testing.assert_allclose(mapped(x, d, w), (hidden @ w.T) * np.cos(x)[:, None, :], atol=1e-14)
  seen: dict[str, ProgramNode] = {}
  lower_function(mapped, observe=seen.__setitem__)
  root = main_proc(seen["lowered"])
  (loop,) = [n for n in root.args if n.op == ProgramOp.FOR and n.args[0].attrs.get("mapped")]
  writes = {n.args[0].attrs["buffer"] for n in walk_program(loop) if n.op == ProgramOp.STORE}
  sizes = [np.prod(s.attrs["shape"]) for s in _privates(root) if s.attrs["name"] in writes]
  assert 12 not in sizes
  assert 8 in sizes


@needs_cc
@pytest.mark.parametrize("expensive", [False, True])
def test_a_libm_call_is_not_duplicated_by_two_reads(expensive: bool) -> None:
  op = (lambda v: v.sin()) if expensive else (lambda v: v * 3.0)
  fn = _function(f"twice_{expensive}", ((8,),), lambda x: op(x) * op(x))
  proc = _lowered(fn)
  if expensive:
    assert _work(proc, ProgramOp.SIN) == 8
    assert not _privates(proc)
  else:
    assert not _privates(proc)
  _check(fn, ((8,),), (lambda x: np.sin(x) ** 2) if expensive else (lambda x: (3 * x) ** 2))


@needs_cc
@pytest.mark.parametrize("agreement", ["same", "coordinates", "domain"])
def test_shared_producer_merges_only_agreeing_consumer_loops(agreement: str) -> None:
  @sc.function("agreement_" + agreement)
  def fn(x: sc.Matrix44d) -> sc.Tup[Annotated[sc.AnyTensor, "a"], Annotated[sc.AnyTensor, "b"], Annotated[sc.AnyTensor, "c"]]:
    shared = x.sin()
    other = shared if agreement == "same" else shared.T if agreement == "coordinates" else shared[:2]
    return sc.tup(shared.exp(), shared.cos(), other * 3.0)

  proc = _lowered(fn)
  assert _work(proc, ProgramOp.SIN) == 16
  if agreement == "same":
    assert not _privates(proc)
    assert sum(s.op == ProgramOp.FOR for s in proc.args) == 1
  else:
    assert len(_privates(proc)) == 1
    assert sum(s.op == ProgramOp.FOR for s in proc.args) > 1
  x = np.random.default_rng(69).uniform(-1, 1, (4, 4))
  shared = np.sin(x)
  other = shared if agreement == "same" else shared.T if agreement == "coordinates" else shared[:2]
  for actual, expected in zip(fn(x), (np.exp(shared), np.cos(shared), other * 3.0), strict=True):
    np.testing.assert_allclose(np.asarray(actual), expected, rtol=1e-13, atol=1e-14)


@needs_cc
def test_agreement_does_not_merge_consumers_across_a_buffer_dependency() -> None:
  @sc.function("agreement_boundary")
  def boundary(x: Annotated[sc.VectorXd, 8]):
    return x.cos().block()

  @sc.function("agreement_dependency")
  def fn(x: Annotated[sc.VectorXd, 8]) -> sc.Tup[Annotated[sc.AnyTensor, "a"], Annotated[sc.AnyTensor, "b"]]:
    shared = x.sin()
    a = shared.exp()
    return sc.tup(a, shared + boundary(a))

  proc = _lowered(fn)
  assert _work(proc, ProgramOp.SIN) == 8
  assert len(_privates(proc)) == 2
  x = np.linspace(-1, 1, 8)
  a, b = fn(x)
  np.testing.assert_allclose(np.asarray(a), np.exp(np.sin(x)), rtol=1e-13)
  np.testing.assert_allclose(np.asarray(b), np.sin(x) + np.cos(np.exp(np.sin(x))), rtol=1e-13)


@needs_cc
def test_agreement_through_shared_gather_computes_only_selected_entries() -> None:
  @sc.function("agreement_gather")
  def fn(x: Annotated[sc.MatrixXd, (3, 4)]) -> sc.Tup[Annotated[sc.AnyTensor, "a"], Annotated[sc.AnyTensor, "b"]]:
    selected = sc.gather(x.sin().T, [0, 5, 7, 11])
    return sc.tup(selected.exp(), selected.cos())

  proc = _lowered(fn)
  assert not _privates(proc)
  assert _work(proc, ProgramOp.SIN) == 4
  assert sum(s.op == ProgramOp.FOR for s in proc.args) == 1
  x = np.arange(12.0).reshape(3, 4) / 12
  selected = np.sin(x).T.reshape(12)[[0, 5, 7, 11]]
  a, b = fn(x)
  np.testing.assert_allclose(np.asarray(a), np.exp(selected), rtol=1e-13)
  np.testing.assert_allclose(np.asarray(b), np.cos(selected), rtol=1e-13)


@needs_cc
def test_agreement_between_two_groups_keeps_the_schedule_acyclic() -> None:
  def fn_body(x):
    p, q = x.sin(), x.cos()
    a, d = p.exp(), q.exp()
    return a, d + p, a + q, d

  fn = sc.Function.build(
    fn_body,
    (Annotated[sc.Expr[np.ndarray], 8, "x"],),
    outputs=sc.Tup.of(*(Annotated[sc.AnyTensor, name] for name in ("a", "b", "c", "d"))),
    name="agreement_groups",
  )

  proc = _lowered(fn)
  assert _work(proc, ProgramOp.SIN) == _work(proc, ProgramOp.COS) == 8
  x = np.linspace(-1, 1, 8)
  p, q = np.sin(x), np.cos(x)
  a, d = np.exp(p), np.exp(q)
  for actual, expected in zip(fn(x), (a, d + p, a + q, d), strict=True):
    np.testing.assert_allclose(np.asarray(actual), expected, rtol=1e-13)


def test_reused_selection_evaluates_exp_once_at_each_selected_entry() -> None:
  def body(x):
    picked = sc.gather(x.exp(), [3, 7])
    return picked * picked

  proc = _lowered(_function("reused_exp_selection", ((1000,),), body))
  assert _work(proc, ProgramOp.EXP) == 2
  assert not _privates(proc)


def test_reused_selection_of_an_input_needs_no_buffer() -> None:
  def body(x):
    picked = sc.gather(x, [3, 7, 9])
    return picked * 3.0 + picked.sin()

  assert not _privates(_lowered(_function("reused_input_selection", ((1000,),), body)))


_SPARSE_FUSION_PATTERN = CanonicalPattern((4, 4), (0, 0, 1, 1, 2, 2, 3, 3), (0, 2, 1, 3, 0, 2, 1, 3))


def _sparse_leaf(name: str, pattern: CanonicalPattern):
  return Annotated[sc.AnyTensor, sc.TensorType(pattern.shape, pattern=pattern), name, sc.CSR]


@needs_cc
@pytest.mark.parametrize("transpose", [False, True], ids=["same_traversal", "transposed"])
def test_sparse_fusion_uses_the_output_stored_traversal(transpose: bool) -> None:
  pattern = _SPARSE_FUSION_PATTERN

  def fn_body(x):
    producer = x.sin().tanh()
    return (producer.T if transpose else producer * 2.0).block()

  fn = sc.Function.build(fn_body, (_sparse_leaf("x", pattern),), outputs=_sparse_leaf("y", pattern), name=f"sparse_fusion_{transpose}")

  values = np.linspace(-1.0, 1.0, pattern.nnz)
  expected = np.zeros(pattern.shape)
  expected[pattern.rows, pattern.cols] = np.tanh(np.sin(values))
  result = fn(values)
  assert isinstance(result, sparse.csr_array)
  actual = result.toarray()
  np.testing.assert_allclose(actual, expected.T if transpose else expected * 2.0)
  proc = _lowered(fn)
  assert _work(proc, ProgramOp.SIN) == pattern.nnz
  assert _work(proc, ProgramOp.TANH) == pattern.nnz
  assert not _privates(proc)
  assert sum(stmt.op == ProgramOp.FOR for stmt in proc.args) == 1


@needs_cc
def test_sparse_fusion_keeps_each_regions_operand_slots() -> None:
  pattern = _SPARSE_FUSION_PATTERN
  subset = CanonicalPattern(pattern.shape, pattern.rows[::2], pattern.cols[::2])

  def fn_body(x, y):
    return sc.maximum(x + y, y).block()

  fn = sc.Function.build(
    fn_body,
    (
      _sparse_leaf("x", pattern),
      _sparse_leaf("y", subset),
    ),
    outputs=_sparse_leaf("z", pattern),
    name="sparse_fusion_regions",
  )

  x = np.linspace(-1.0, 1.0, pattern.nnz)
  y = np.array([3.0, -2.0, 1.5, -0.5])
  left, right = np.zeros(pattern.shape), np.zeros(pattern.shape)
  left[pattern.rows, pattern.cols] = x
  right[subset.rows, subset.cols] = y
  result = fn(x, y)
  assert isinstance(result, sparse.csr_array)
  np.testing.assert_allclose(result.toarray(), np.maximum(left + right, right))
  assert not _privates(_lowered(fn))


@needs_cc
def test_sparse_fusion_keeps_sampled_product_conditions() -> None:
  pattern = _SPARSE_FUSION_PATTERN
  coords = pattern.rows, pattern.cols

  def fn_body(x, y):
    masks = sc.pack(sc.values(x) > 0, pattern), sc.pack(sc.values(y) < 2, pattern)
    return sc.matmul(x.sin().tanh(), y, sampled=pattern, conditions=masks).block()

  fn = sc.Function.build(
    fn_body,
    (
      _sparse_leaf("x", pattern),
      _sparse_leaf("y", pattern),
    ),
    outputs=_sparse_leaf("z", pattern),
    name="sparse_fusion_sampled_conditions",
  )

  x = np.array([0.25, -0.5, -0.75, 0.5, 0.75, 1.0, 0.125, 0.5])
  y = np.array([0.5, 0.25, 0.125, np.inf, 1.0, 2.0, -0.5, np.inf])
  left, right = np.zeros(pattern.shape), np.zeros(pattern.shape)
  left[coords] = np.where(x > 0, np.tanh(np.sin(x)), 0.0)
  right[coords] = np.where(y < 2, y, 0.0)
  expected = np.zeros(pattern.shape)
  expected[coords] = (left @ right)[coords]
  result = fn(x, y)
  assert isinstance(result, sparse.csr_array)
  np.testing.assert_allclose(result.toarray(), expected)
  proc = _lowered(fn)
  assert _work(proc, ProgramOp.SIN) == pattern.nnz
  # The contraction reads the coefficient from storage. Its two pointwise operations share it.
  assert len([buf for buf in _privates(proc) if buf.dtype == sc.dtypes.float64]) == 1


@needs_cc
def test_sparse_fusion_keeps_the_read_before_an_overwriting_scatter() -> None:
  pattern = _SPARSE_FUSION_PATTERN

  def fn_body(x):
    base = x * 1.5
    before = sc.pack(base, pattern).sin()
    updated = sc.scatter(base, np.arange(pattern.nnz), sc.const(np.full(pattern.nnz, 10.0)))
    return ((before * 2.0) * sc.pack(updated, pattern)).block()

  fn = sc.Function.build(
    fn_body, (Annotated[sc.Expr[np.ndarray], pattern.nnz, "x"],), outputs=_sparse_leaf("y", pattern), name="sparse_read_before_scatter"
  )

  x = np.linspace(-1.0, 1.0, pattern.nnz)
  base = 1.5 * x
  result = fn(x)
  assert isinstance(result, sparse.csr_array)
  actual = result.toarray()[pattern.rows, pattern.cols]
  np.testing.assert_allclose(actual, 2 * np.sin(base) * (base + 10))


@needs_cc
def test_sparse_fusion_preserves_scalarized_known_zeros_with_infinity() -> None:
  pattern = _SPARSE_FUSION_PATTERN
  mask = np.ones(pattern.nnz)
  mask[3] = 0
  scale = np.ones(pattern.nnz)
  scale[3] = np.inf

  def stage_body(x, w):
    return ((x * sc.pack(mask, pattern)) * sc.pack(scale, pattern) + w).scalar()

  stage = sc.Function.build(
    stage_body,
    (
      _sparse_leaf("x", pattern),
      _sparse_leaf("w", pattern),
    ),
    outputs=_sparse_leaf("y", pattern),
    name="sparse_known_zero_stage",
  )

  def fn_body(x, w):
    return stage(x, w)

  fn = sc.Function.build(
    fn_body,
    (
      _sparse_leaf("x", pattern),
      _sparse_leaf("w", pattern),
    ),
    outputs=_sparse_leaf("y", pattern),
    name="sparse_known_zero_call",
  )

  x, w = np.linspace(1.0, 2.0, pattern.nnz), np.arange(pattern.nnz, dtype=float)
  expected = x + w
  expected[3] = w[3]
  result = fn(x, w)
  assert isinstance(result, sparse.csr_array)
  np.testing.assert_array_equal(result.toarray()[pattern.rows, pattern.cols], expected)


def test_sampled_product_counts_its_condition_read() -> None:
  a = CanonicalPattern((3, 3), (0, 1, 1, 2), (0, 0, 2, 1))
  b = CanonicalPattern((3, 3), (0, 0, 1, 2), (0, 2, 1, 2))
  output = CanonicalPattern((3, 3), (0, 1, 2), (0, 2, 1))

  def body(v, w):
    condition = sc.pack(v.sin() > 0, a)
    return sc.values(sc.matmul(sc.pack(v, a), sc.pack(w, b), sampled=output, conditions=(condition, None))).block()

  assert _work(_lowered(_function("sampled_condition", ((4,), (4,)), body)), ProgramOp.SIN) == 4


@needs_cc
def test_reduction_evaluates_its_operand_in_the_reduction_loop() -> None:
  fn = _function("reduce_fused", ((5, 6),), lambda x: x.sin().sum(axis=1))
  proc = _lowered(fn)
  assert not _privates(proc)
  assert _work(proc, ProgramOp.SIN) == 30
  _check(fn, ((5, 6),), lambda x: np.sin(x).sum(axis=1))


@needs_cc
@pytest.mark.parametrize("reader", ["reduce", "matmul", "concat"])
def test_non_elementwise_readers_split_transpose_index_divisions(reader: str) -> None:
  def body(x, y):
    moved = x.sin().reshape((2, 6)).T.reshape((12,))
    if reader == "reduce":
      return moved.sum()
    if reader == "matmul":
      return moved.reshape((3, 4)) @ y
    return sc.concat((moved, y))

  def reference(x, y):
    moved = np.sin(x).reshape(2, 6).T.reshape(12)
    if reader == "reduce":
      return moved.sum()
    if reader == "matmul":
      return moved.reshape(3, 4) @ y
    return np.concatenate((moved, y))

  fn = _function("non_elementwise_" + reader, ((3, 4), (4,)), body)
  proc = _lowered(fn)
  assert not [n for n in walk_program(proc) if n.op in (ProgramOp.DIV, ProgramOp.MOD)]
  assert _work(proc, ProgramOp.SIN) == 12
  _check(fn, ((3, 4), (4,)), reference)


@needs_cc
def test_scatter_of_a_mapped_transpose_reads_by_affine_indices() -> None:
  """A scatter whose source is a transposed mapped result splits its flat loop at the divisors of
  the transpose's coordinates, so every index is affine and no quotient remains."""
  stage = _function("delinearize_stage", ((2,),), lambda x: sc.stack([x.sin(), x * x]).reshape((4,)))

  @sc.function("delinearize")
  def fn(z: Annotated[sc.VectorXd, 6]) -> Annotated[sc.AnyTensor, "y"]:
    mapped = _mapped_call(stage, 3, [(z, 0, 2)]).reshape((3, 2, 2)).transpose((1, 0, 2)).reshape((12,))
    return _scatter_zero(mapped, np.arange(12), 12) + _scatter_zero(z * 0.5, np.arange(0, 12, 2), 12)

  proc = _lowered(fn)
  divides = [n for n in walk_program(proc) if n.op in (ProgramOp.DIV, ProgramOp.MOD)]
  assert not divides
  z = np.linspace(-1, 1, 6)
  stages = np.stack([np.concatenate([np.sin(z[2 * i : 2 * i + 2]), z[2 * i : 2 * i + 2] ** 2]) for i in range(3)]).reshape(3, 2, 2)
  expected = stages.transpose(1, 0, 2).reshape(12)
  expected[::2] += 0.5 * z
  np.testing.assert_allclose(np.asarray(fn(z)), expected, rtol=1e-14)


def _carried_loop(proc: ProgramNode) -> ProgramNode:
  (loop,) = [s for s in proc.args if s.op == ProgramOp.FOR and s.args[0].attrs.get("carried")]
  return loop


def test_sparse_fusion_leaves_shared_work_hoistable_in_a_carried_body() -> None:
  pattern = _SPARSE_FUSION_PATTERN

  def step_body(c, w):
    return (c * w.sin()).tanh().block()

  step = sc.Function.build(
    step_body,
    (
      _sparse_leaf("c", pattern),
      _sparse_leaf("w", pattern),
    ),
    outputs=_sparse_leaf("cn", pattern),
    name="sparse_shared_step",
  )

  def fn_body(c0, w):
    return sc.scan(step, c0, (sc.broadcast(w),), length=4)[0].block()

  fn = sc.Function.build(
    fn_body,
    (
      _sparse_leaf("c0", pattern),
      _sparse_leaf("w", pattern),
    ),
    outputs=_sparse_leaf("y", pattern),
    name="sparse_shared_loop",
  )

  root = _lowered(fn)
  loop = _carried_loop(root)
  assert _work(root, ProgramOp.SIN) == pattern.nnz
  assert not any(node.op == ProgramOp.SIN for node in walk_program(loop))
  assert any(node.op == ProgramOp.SIN for stmt in root.args[: root.args.index(loop)] for node in walk_program(stmt))


@needs_cc
def test_loop_operands_are_computed_once_outside_the_carried_range() -> None:
  """A loop reads its operands from buffers, so a value computed for it, whether shared by every step
  or sliced per step, runs once before the carried range and never inside it."""

  @sc.function
  def step(c: sc.Vector3d, w: sc.Vector3d, v: sc.Vector3d) -> sc.Tup[Annotated[sc.Vector3d, "cn"], Annotated[sc.Scalar64, "y"]]:
    return sc.tup(c * w + v, c.sum())

  @sc.function("loop_operands")
  def fn(c0: sc.Vector3d, w: sc.Vector3d, v: Annotated[sc.MatrixXd, (4, 3)]):
    # One used result, so the loop is each operand's only reader.
    return sc.scan(step, c0, (sc.broadcast(w.sin()), v.exp()), length=4)[0].block()

  proc = _lowered(fn)
  loop = _carried_loop(proc)
  assert not any(n.op in (ProgramOp.SIN, ProgramOp.EXP) for n in walk_program(loop))
  assert _work(proc, ProgramOp.SIN) == 3 and _work(proc, ProgramOp.EXP) == 12
  rng = np.random.default_rng(31)
  c0, w, v = rng.uniform(-1, 1, 3), rng.uniform(-1, 1, 3), rng.uniform(-1, 1, (4, 3))
  c = c0
  for k in range(4):
    c = c * np.sin(w) + np.exp(v[k])
  np.testing.assert_allclose(np.asarray(fn(c0, w, v)), c, rtol=1e-14)


@needs_cc
def test_loop_body_fuses_within_one_trip_and_keeps_shared_work_apart() -> None:
  """Evaluate exp(w) once before the scan and fuse the per-step chain into the carry updates."""

  @sc.function
  def step(c: sc.Vector3d, w: sc.Vector3d, v: sc.Vector3d) -> sc.Tup[Annotated[sc.Vector3d, "cn"], Annotated[sc.Scalar64, "y"]]:
    return sc.tup((c * w.exp() + v).sin() * 0.5, c.sum())

  @sc.function("loop_body")
  def fn(c0: sc.Vector3d, w: sc.Vector3d, v: Annotated[sc.MatrixXd, (4, 3)]):
    c, (ys,) = sc.scan(step, c0, (sc.broadcast(w), v), length=4)
    return c.block(), ys

  root = _lowered(fn)
  loop = _carried_loop(root)
  assert _work(root, ProgramOp.EXP) == 3
  assert any(node.op == ProgramOp.EXP for stmt in root.args[: root.args.index(loop)] for node in walk_program(stmt))
  assert not any(node.op == ProgramOp.EXP for node in walk_program(loop))
  fused = [
    stmt for stmt in loop.args[1:] if stmt.op in (ProgramOp.STORE, ProgramOp.ASSIGN) and any(n.op == ProgramOp.SIN for n in walk_program(stmt))
  ]
  assert len(fused) == 3 and all(stmt.args[-1].op == ProgramOp.MUL for stmt in fused)
  assert len(_privates(root)) == (2 if any(stmt.op == ProgramOp.STORE for stmt in fused) else 1)
  rng = np.random.default_rng(32)
  c0, w, v = rng.uniform(-1, 1, 3), rng.uniform(-1, 1, 3), rng.uniform(-1, 1, (4, 3))
  c, ys = c0, []
  for k in range(4):
    ys.append(c.sum())
    c = np.sin(c * np.exp(w) + v[k]) * 0.5
  got = fn(c0, w, v)
  np.testing.assert_allclose(got[0], c, rtol=1e-14)
  np.testing.assert_allclose(got[1], ys, rtol=1e-14)


@needs_cc
def test_automatic_scalarization_preserves_known_zeros_with_infinity() -> None:
  stage = _function("known_zero_stage", ((2,), (2,)), lambda x, w: (x * sc.const([0.0, 1.0])) * sc.const([np.inf, 1.0]) + w)

  @sc.function("known_zero_map")
  def fn(inputs: sc.Tup[Annotated[sc.Vector4d, "z"], Annotated[sc.Vector4d, "v"]]) -> Annotated[sc.Vector4d, "y"]:
    z, v = inputs
    return _mapped_call(stage, 2, [(z, 0, 2), (v, 0, 2)])

  np.testing.assert_array_equal(fn((np.array([1.0, 2.0, 3.0, 4.0]), np.array([5.0, 6.0, 7.0, 8.0]))), [5.0, 8.0, 7.0, 12.0])


# More terms than a scalarized function may write out, so the segment sum lowers to loops.
_PAIRS = np.random.default_rng(576).integers(0, 64, size=(6000, 2))
_SEGMENTS = np.random.default_rng(577).integers(0, 64, size=6000)


@needs_cc
def test_a_segment_sum_reads_each_term_inside_its_segment() -> None:
  """Each pair product is read once, in the run of the segment it adds to, so it needs no buffer even
  though the segment loop does not index it."""
  terms = lambda v: sc.gather(v, _PAIRS[:, 0]) * sc.gather(v, _PAIRS[:, 1])
  fn = _function("segment_terms", ((64,),), lambda x: sc.segment_sum(terms(x * 0.5 + 1.0), sc.const(_SEGMENTS, dtype=sc.dtypes.int64), 64))
  assert all(math.prod(buffer.attrs["shape"]) != len(_PAIRS) for buffer in _privates(_lowered(fn)))
  _check(fn, ((64,),), lambda x: np.bincount(_SEGMENTS, (x * 0.5 + 1.0)[_PAIRS[:, 0]] * (x * 0.5 + 1.0)[_PAIRS[:, 1]], 64))


@needs_cc
def test_a_concatenation_read_inside_segments_is_staged() -> None:
  """Inline, each entry of the concatenation would choose its piece through a table, so it is stored once."""
  pieces = lambda x: sc.concat([x.abs(), sc.gather(x * 2.0, _PAIRS[:, 0])])
  ids = np.concatenate([np.arange(64), _SEGMENTS])
  fn = _function("segment_concat", ((64,),), lambda x: sc.segment_max(pieces(x), sc.const(ids, dtype=sc.dtypes.int64), 64, fill_value=0.0))
  assert any(math.prod(buffer.attrs["shape"]) == len(ids) for buffer in _privates(_lowered(fn)))
  stacked = lambda x: np.concatenate([np.abs(x), (x * 2.0)[_PAIRS[:, 0]]])
  _check(fn, ((64,),), lambda x: np.maximum.reduceat(stacked(x)[np.argsort(ids, kind="stable")], np.searchsorted(np.sort(ids), np.arange(64))))


_PICKS = np.random.default_rng(578).integers(0, 64, size=6000)


@needs_cc
def test_a_gathered_term_inside_segments_is_computed_once_per_entry() -> None:
  """Several segments gather the same entry, so the expensive operand is stored once rather than
  recomputed for every term."""
  fn = _function(
    "segment_gathered", ((64,),), lambda x: sc.segment_sum(sc.gather((x.cos() + 1.0).sin(), _PICKS), sc.const(_SEGMENTS, dtype=sc.dtypes.int64), 64)
  )
  assert any(math.prod(buffer.attrs["shape"]) == 64 for buffer in _privates(_lowered(fn)))
  _check(fn, ((64,),), lambda x: np.bincount(_SEGMENTS, np.sin(np.cos(x) + 1.0)[_PICKS], 64))


def test_a_gathered_coordinate_beside_its_own_run_still_reads_each_segment_once() -> None:
  """``(run, repeats[run])`` is told apart by ``run``, though ``repeats`` repeats entries; ``repeats[run]`` alone is not."""
  from scaly.ir.range import Compressed, Dense, index, range_, table
  from scaly.passes.range.rangeify import _used

  segment = range_(1, Dense(8))
  run = range_(2, Compressed(tuple(range(0, 17, 2))), segment)
  repeats = table(np.array([0, 1] * 8, dtype=np.int64))
  assert segment in _used((run, index(repeats, run)))
  assert segment not in _used((index(repeats, run),))
