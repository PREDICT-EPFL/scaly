"""Fusion decided at lowering: each rule against NumPy, with the work and storage it must leave."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
from scipy import sparse

import scaly as sc
from scaly.codegen.toolchain import find_c_compiler
from scaly.function.sugar import _mapped_call
from scaly.ir import program as p
from scaly.ir.expr import Expr, _scatter_zero
from scaly.ir.types import CanonicalPattern
from scaly.ir.program import ProgramNode, ProgramOp, RangeKind, walk_program
from scaly.passes.lowering import ctx, lower_function, main_proc
from scaly.passes.lowering.schedule import emit_reduction
from scaly.passes.program._common import trip_count
from scaly.utils.names import NameScope

needs_cc = pytest.mark.skipif(find_c_compiler() is None, reason="no C compiler available for JIT numeric check")


def _function(name: str, shapes: tuple[tuple[int, ...], ...], body: Callable[..., Expr]) -> sc.Function:
  @sc.function(sc.group(*(sc.arg(f"x{k}", s) for k, s in enumerate(shapes))), outputs=sc.arg("y"), name=name)
  def fn(inputs):
    return body(*inputs)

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

  @sc.function(sc.arg("x", shape), sc.arg("seeds", (2, *shape)), name=f"folded_seeds_{width}")
  def derivative(x, seeds):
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

  @sc.function(sc.arg("x", 4), sc.arg("d", (3, 4)), name="seed_layout_inner")
  def inner(x, d):
    return (((d * x.cos()) * (2 + x)) / (1 + x * x)).block()

  @sc.function(sc.arg("x", (2, 4)), sc.arg("d", (2, 3, 4)), name="seed_layout_map")
  def mapped(x, d):
    return sc.vmap(inner, 2)(x, d * mask).block()

  rng = np.random.default_rng(69)
  x, d = rng.normal(size=(2, 4)), rng.normal(size=(2, 3, 4))
  np.testing.assert_allclose(mapped(x, d), (d * mask) * (np.cos(x) * (2 + x) / (1 + x * x))[:, None, :], atol=1e-14)
  seen: dict[str, ProgramNode] = {}
  lower_function(mapped, observe=seen.__setitem__)
  inner_proc = next(s for s in seen["lowered"].args if s.attrs.get("name", "").startswith("seed_layout_inner"))
  assert not any(s.attrs["shape"] == (3, 4) for s in _privates(inner_proc))


@needs_cc
def test_seed_contraction_applies_the_activation_before_storing():
  mask = np.array([[1, 1, 1, 1], [0, 0, 0, 0], [1, 1, 1, 1]], dtype=float)

  @sc.function(sc.arg("x", 4), sc.arg("d", (3, 4)), sc.arg("w", (4, 4)), name="seed_activation_inner")
  def inner(x, d, w):
    return (sc.jvp_many(w @ (w @ x).sin(), x, d) * x.cos()).block()

  @sc.function(sc.arg("x", (2, 4)), sc.arg("d", (2, 3, 4)), sc.arg("w", (4, 4)), name="seed_activation_map")
  def mapped(x: sc.Expr, d: sc.Expr, w: sc.Expr):
    return sc.vmap(inner, 2)(x, d * mask, sc.broadcast(w)).block()

  rng = np.random.default_rng(69)
  x, d, w = rng.normal(size=(2, 4)), rng.normal(size=(2, 3, 4)), rng.normal(size=(4, 4))
  hidden = ((d * mask) @ w.T) * np.cos(x @ w.T)[:, None, :]
  np.testing.assert_allclose(mapped(x, d, w), (hidden @ w.T) * np.cos(x)[:, None, :], atol=1e-14)
  seen: dict[str, ProgramNode] = {}
  lower_function(mapped, observe=seen.__setitem__)
  inner_proc = next(s for s in seen["lowered"].args if s.attrs.get("name", "").startswith("seed_activation_inner"))
  shapes = [s.attrs["shape"] for s in _privates(inner_proc)]
  assert (3, 4, 1) not in shapes
  assert (3, 4) not in shapes
  assert (2, 4) in shapes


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
  @sc.function(sc.arg("x", (4, 4)), outputs=sc.group(sc.arg("a"), sc.arg("b"), sc.arg("c")), name="agreement_" + agreement)
  def fn(x):
    shared = x.sin()
    other = shared if agreement == "same" else shared.T if agreement == "coordinates" else shared[:2]
    return shared.exp(), shared.cos(), other * 3.0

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
  @sc.function(sc.arg("x", 8), name="agreement_boundary")
  def boundary(x):
    return x.cos().block()

  @sc.function(sc.arg("x", 8), outputs=sc.group(sc.arg("a"), sc.arg("b")), name="agreement_dependency")
  def fn(x):
    shared = x.sin()
    a = shared.exp()
    return a, shared + boundary(a)

  proc = _lowered(fn)
  assert _work(proc, ProgramOp.SIN) == 8
  assert len(_privates(proc)) == 2
  x = np.linspace(-1, 1, 8)
  a, b = fn(x)
  np.testing.assert_allclose(np.asarray(a), np.exp(np.sin(x)), rtol=1e-13)
  np.testing.assert_allclose(np.asarray(b), np.sin(x) + np.cos(np.exp(np.sin(x))), rtol=1e-13)


@needs_cc
def test_agreement_through_shared_gather_computes_only_selected_entries() -> None:
  @sc.function(sc.arg("x", (3, 4)), outputs=sc.group(sc.arg("a"), sc.arg("b")), name="agreement_gather")
  def fn(x):
    selected = sc.gather(x.sin().T, [0, 5, 7, 11])
    return selected.exp(), selected.cos()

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
  @sc.function(sc.arg("x", 8), outputs=sc.group(*(sc.arg(name) for name in ("a", "b", "c", "d"))), name="agreement_groups")
  def fn(x):
    p, q = x.sin(), x.cos()
    a, d = p.exp(), q.exp()
    return a, d + p, a + q, d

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
  return sc.arg(name, sc.TensorType(pattern.shape, pattern=pattern), layout="csr")


@needs_cc
@pytest.mark.parametrize("transpose", [False, True], ids=["same_traversal", "transposed"])
def test_sparse_fusion_requires_the_same_stored_traversal(transpose: bool) -> None:
  pattern = _SPARSE_FUSION_PATTERN

  @sc.function(_sparse_leaf("x", pattern), outputs=_sparse_leaf("y", pattern), name=f"sparse_fusion_{transpose}")
  def fn(x):
    producer = x.sin().tanh()
    return (producer.T if transpose else producer * 2.0).block()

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
  assert len(_privates(proc)) == int(transpose)
  assert sum(stmt.op == ProgramOp.FOR for stmt in proc.args) == 1 + int(transpose)


@needs_cc
def test_sparse_fusion_keeps_each_regions_operand_slots() -> None:
  pattern = _SPARSE_FUSION_PATTERN
  subset = CanonicalPattern(pattern.shape, pattern.rows[::2], pattern.cols[::2])

  @sc.function(_sparse_leaf("x", pattern), _sparse_leaf("y", subset), outputs=_sparse_leaf("z", pattern), name="sparse_fusion_regions")
  def fn(x, y):
    return sc.maximum(x + y, y).block()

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

  @sc.function(
    _sparse_leaf("x", pattern),
    _sparse_leaf("y", pattern),
    outputs=_sparse_leaf("z", pattern),
    name="sparse_fusion_sampled_conditions",
  )
  def fn(x, y):
    masks = sc.pack(sc.values(x) > 0, pattern), sc.pack(sc.values(y) < 2, pattern)
    return sc.matmul(x.sin().tanh(), y, sampled=pattern, conditions=masks).block()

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

  @sc.function(sc.arg("x", pattern.nnz), outputs=_sparse_leaf("y", pattern), name="sparse_read_before_scatter")
  def fn(x):
    base = x * 1.5
    before = sc.pack(base, pattern).sin()
    updated = sc.scatter(base, np.arange(pattern.nnz), sc.const(np.full(pattern.nnz, 10.0)))
    return ((before * 2.0) * sc.pack(updated, pattern)).block()

  x = np.linspace(-1.0, 1.0, pattern.nnz)
  base = 1.5 * x
  result = fn(x)
  assert isinstance(result, sparse.csr_array)
  actual = result.toarray()[pattern.rows, pattern.cols]
  np.testing.assert_allclose(actual, 2 * np.sin(base) * (base + 10))


@pytest.mark.default_lowering("Range IR scalarizes and folds known zeros with #560")
@needs_cc
def test_sparse_fusion_preserves_scalarized_known_zeros_with_infinity() -> None:
  pattern = _SPARSE_FUSION_PATTERN
  mask = np.ones(pattern.nnz)
  mask[3] = 0
  scale = np.ones(pattern.nnz)
  scale[3] = np.inf

  @sc.function(_sparse_leaf("x", pattern), _sparse_leaf("w", pattern), outputs=_sparse_leaf("y", pattern), name="sparse_known_zero_stage")
  def stage(x, w):
    return ((x * sc.pack(mask, pattern)) * sc.pack(scale, pattern) + w).scalar()

  @sc.function(_sparse_leaf("x", pattern), _sparse_leaf("w", pattern), outputs=_sparse_leaf("y", pattern), name="sparse_known_zero_call")
  def fn(x, w):
    return stage(x, w)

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
@pytest.mark.parametrize("case", ["private_alias", "carry", "scatter_sum"])
def test_deferred_reads_keep_the_value_before_an_indexed_write(case: str) -> None:
  def update(carry, alias=False):
    old = sc.gather(carry, [0])
    base = carry.reshape((2, 2)) if alias else carry
    first = sc.scatter(base, [0], old + 1, combine="set")
    return sc.scatter(first.reshape((4,)), [1], old + 2, combine="set")

  @sc.function(sc.arg("carry", 4), name="shared_before_update")
  def stage(carry):
    return update(carry)

  @sc.function(sc.arg("x", 4), name=f"read_before_update_{case}")
  def fn(x):
    if case == "carry":
      return sc.scan(stage, x, length=1, in_place=(0,))[0].block()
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
    expected[[0, 1]] = before[0] + np.array([1, 2])
  np.testing.assert_array_equal(fn(x), expected)
  np.testing.assert_array_equal(x, np.arange(4.0))


@needs_cc
@pytest.mark.parametrize("variant", ["static", "runtime", "index_add", "nested", "fill_control"])
def test_shared_gather_from_earlier_carry_version(variant):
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

  @sc.function(sc.arg("carry", 4), sc.arg("j", sc.TensorType((), sc.dtypes.int64)), name="integration_step_" + variant)
  def step(carry, j):
    return body(carry, j)

  @sc.function(sc.arg("carry", 4), name="integration_nested_step_" + variant)
  def nested_step(carry):
    return sc.scan(step, carry, length=1, index=True, in_place=(0,))[0].block()

  @sc.function(sc.arg("x", 4), name="integration_run_" + variant)
  def run(x):
    if variant == "nested":
      return sc.scan(nested_step, x, length=2)[0].block()
    return sc.scan(step, x, length=1, index=True, in_place=() if variant == "fill_control" else (0,))[0].block()

  initial = np.arange(4.0)
  expected = initial.copy()
  for _ in range(2 if variant == "nested" else 1):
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
      expected[0] = old + 1
      expected[1] = old + 2
  actual = run(initial)
  np.testing.assert_array_equal(initial, np.arange(4.0))
  np.testing.assert_array_equal(actual, expected)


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

  @sc.function(sc.arg("z", 6), outputs=sc.arg("y"), name="delinearize")
  def fn(z):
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


def _bare_ctx() -> ctx.LowerCtx:
  lctx = object.__new__(ctx.LowerCtx)
  lctx.names = NameScope()
  lctx.statements = []
  return lctx


def _carried(name: str, stop: int) -> ProgramNode:
  rng = p.range_(name, 0, stop)
  return ProgramNode(rng.op, rng.args, {**rng.attrs, "carried": True}, dtype=rng.dtype)


def test_a_carried_range_is_never_merged_split_or_reordered() -> None:
  """Lowering never merges, delinearizes, splits into lanes or moves a reduction across a carried
  range, which runs its trips in order."""
  out = p.buffer("out", p.dtypes.float64, (8, 4))
  x = p.buffer("x", p.dtypes.float64, (32,))
  i, j = p.var("i"), p.var("j")
  lctx = _bare_ctx()
  # Contiguous across both loops, which would merge if neither were carried.
  (loop,) = lctx.nest_body(
    [_carried("i", 8), p.range_("j", 0, 4)],
    [p.store(p.view(out, [p.add(p.mul(i, p.const_int(4)), j)]), p.load(p.view(x, [p.add(p.mul(i, p.const_int(4)), j)])))],
  )
  assert loop.args[0].attrs.get("carried") and loop.args[1].op == ProgramOp.FOR
  ranges, _ = lctx.delinearize(
    [_carried("i", 8)],
    [p.store(p.view(out, [i]), p.load(p.view(x, [p.add(p.mul(p.div(i, p.const_int(2)), p.const_int(4)), p.mod(i, p.const_int(2)))])))],
  )
  assert [r.attrs["name"] for r in ranges] == ["i"]
  lctx = _bare_ctx()
  k = p.var("k")
  emit_reduction(
    lctx, [_carried("i", 8)], [p.range_("k", 0, 4, kind=RangeKind.REDUCE)], p.view(out, [i]), p.load(p.view(x, [p.add(p.mul(k, p.const_int(8)), i)]))
  )
  (stmt,) = lctx.statements
  assert stmt.args[0].attrs.get("carried") and trip_count(stmt.args[0]) == 8


def _carried_loop(proc: ProgramNode) -> ProgramNode:
  (loop,) = [s for s in proc.args if s.op == ProgramOp.FOR and s.args[0].attrs.get("carried")]
  return loop


def test_sparse_fusion_leaves_shared_work_hoistable_in_a_carried_body() -> None:
  pattern = _SPARSE_FUSION_PATTERN

  @sc.function(_sparse_leaf("c", pattern), _sparse_leaf("w", pattern), outputs=_sparse_leaf("cn", pattern), name="sparse_shared_step")
  def step(c, w):
    return (c * w.sin()).tanh().block()

  @sc.function(_sparse_leaf("c0", pattern), _sparse_leaf("w", pattern), outputs=_sparse_leaf("y", pattern), name="sparse_shared_loop")
  def fn(c0, w):
    return sc.scan(step, c0, (sc.broadcast(w),), length=4)[0].block()

  program = lower_function(fn)
  root = main_proc(program)
  calls = [stmt for stmt in root.args if stmt.op == ProgramOp.CALL]
  assert len(calls) == 1, "the sine of the broadcast input needs a call outside the carried loop"
  (shared,) = calls
  shared_proc = next(proc for proc in program.args if proc.attrs["name"] == shared.attrs["callee"])
  assert _work(shared_proc, ProgramOp.SIN) == pattern.nnz
  assert root.args.index(shared) < root.args.index(_carried_loop(root))


@needs_cc
def test_loop_operands_are_computed_once_outside_the_carried_range() -> None:
  """A loop reads its operands from buffers, so a value computed for it, whether shared by every step
  or sliced per step, runs once before the carried range and never inside it."""

  @sc.function(sc.arg("c", 3), sc.arg("w", 3), sc.arg("v", 3), outputs=sc.group(sc.arg("cn", 3), sc.arg("y", ())))
  def step(c, w, v):
    return c * w + v, c.sum()

  @sc.function(sc.arg("c0", 3), sc.arg("w", 3), sc.arg("v", (4, 3)), name="loop_operands")
  def fn(c0, w, v):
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
  """A loop body is its own procedure, where every rule applies within one step. Work on an argument
  every step shares stays a statement of its own, so ``hoist_invariant`` lifts it out of the loop,
  while the per-step chain fuses into one loop."""

  @sc.function(sc.arg("c", 3), sc.arg("w", 3), sc.arg("v", 3), outputs=sc.group(sc.arg("cn", 3), sc.arg("y", ())))
  def step(c, w, v):
    return (c * w.exp() + v).sin() * 0.5, c.sum()

  @sc.function(sc.arg("c0", 3), sc.arg("w", 3), sc.arg("v", (4, 3)), name="loop_body")
  def fn(c0, w, v):
    c, (ys,) = sc.scan(step, c0, (sc.broadcast(w), v), length=4)
    return c.block(), ys

  seen: dict[str, ProgramNode] = {}
  lower_function(fn, observe=seen.__setitem__)
  lowered = seen["lowered"]
  (body,) = [pr for pr in lowered.args[:-1] if any(n.op == ProgramOp.SIN for n in walk_program(pr))]
  # exp(w) is stored apart from the per-step product, and the product, sin and scale are one loop.
  assert len(_privates(body)) == 1
  (fused,) = [s for s in body.args if s.op == ProgramOp.FOR and any(n.op == ProgramOp.SIN for n in walk_program(s))]
  assert any(n.op == ProgramOp.MUL for n in walk_program(fused)) and not any(n.op == ProgramOp.EXP for n in walk_program(fused))
  final = lower_function(fn)
  root = final.args[-1]
  (shared,) = [stmt for stmt in root.args if stmt.op == ProgramOp.CALL]
  shared_proc = next(proc for proc in final.args if proc.attrs["name"] == shared.attrs["callee"])
  assert any(node.op == ProgramOp.EXP for node in walk_program(shared_proc))
  assert root.args.index(shared) < root.args.index(_carried_loop(root)), "the shared work runs once before the loop"
  rng = np.random.default_rng(32)
  c0, w, v = rng.uniform(-1, 1, 3), rng.uniform(-1, 1, 3), rng.uniform(-1, 1, (4, 3))
  c, ys = c0, []
  for k in range(4):
    ys.append(c.sum())
    c = np.sin(c * np.exp(w) + v[k]) * 0.5
  got = fn(c0, w, v)
  np.testing.assert_allclose(got[0], c, rtol=1e-14)
  np.testing.assert_allclose(got[1], ys, rtol=1e-14)


@pytest.mark.default_lowering("Range IR scalarizes and folds known zeros with #560")
@needs_cc
def test_automatic_scalarization_preserves_known_zeros_with_infinity() -> None:
  stage = _function("known_zero_stage", ((2,), (2,)), lambda x, w: (x * sc.const([0.0, 1.0])) * sc.const([np.inf, 1.0]) + w)

  @sc.function(sc.group(sc.arg("z", 4), sc.arg("v", 4)), outputs=sc.arg("y", 4), name="known_zero_map")
  def fn(inputs):
    z, v = inputs
    return _mapped_call(stage, 2, [(z, 0, 2), (v, 0, 2)])

  np.testing.assert_array_equal(fn((np.array([1.0, 2.0, 3.0, 4.0]), np.array([5.0, 6.0, 7.0, 8.0]))), [5.0, 8.0, 7.0, 12.0])
