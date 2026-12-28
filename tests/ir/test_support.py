"""Value support rules, cache behavior and randomized soundness against NumPy."""

from typing import Annotated
import math
import tracemalloc
from itertools import combinations

from tests.matmul_cases import SHAPES

from scaly.ir.expr import _scatter_zero

import numpy as np
import pytest

import scaly as sc
from scaly.function.concrete import ConcreteFunction
from scaly.function.sugar import _mapped_call
from scaly.ir.expr import is_map, OP_INFO, Expr, ExprOp, binary
from scaly.ir.support import mapped_support_groups
from scaly.ir.types import SparsityPattern, TensorType


def test_reduction_support_and_jacobian_project_the_kept_axes() -> None:
  from scaly.ir.expr import _reduce

  rng = np.random.default_rng(66)
  for shape in [(2, 3, 4), (1, 3, 1), (2, 0, 3)]:
    mask = rng.random(shape) < 0.3
    x = sc.sym("axis_support", shape)
    masked = x * sc.const(mask.astype(float))
    for count in range(len(shape) + 1):
      for axes in combinations(range(len(shape)), count):
        expected = mask.any(axis=axes)
        y = masked.sum(axes)
        assert y.support == _entries(expected)
        jac = sc.jacobian_sparsity(y, x)
        incidence = np.eye(x.size, dtype=bool).reshape((*shape, x.size)) * mask[..., None]
        np.testing.assert_array_equal(jac.to_mask(), incidence.any(axis=axes).reshape(y.size, x.size))
        for kind in ("max", "min"):
          result = _reduce(masked, kind, axes)
          if any(shape[axis] == 0 for axis in axes):
            assert result.support is None
          else:
            assert result.support == _entries(expected)


def _entries(mask) -> frozenset[int]:
  return frozenset(map(int, np.flatnonzero(mask)))


def _masked(name, mask) -> Expr:
  return sc.sym(name, np.shape(mask)) * sc.const(mask, dtype=sc.dtypes.float64)


def test_support_combines_many_parts_in_one_coordinate_batch(monkeypatch) -> None:
  part = _scatter_zero(sc.sym("many_support_entries", 2048), np.arange(2048) * 2, (4096,))
  support = part.support
  assert support is not None
  cls = type(support)
  original = cls.__or__
  work = 0

  def union(left, right):
    nonlocal work
    work += len(left) + len(right)
    return original(left, right)

  monkeypatch.setattr(cls, "__or__", union)
  result = sc.stack([part] * 64).support
  assert result is not None and len(result) == 64 * 2048
  assert work <= 3 * len(result)


def test_compact_support_set_operations_and_sorted_coordinates() -> None:
  from scaly.ir.support import support_indices

  support = _scatter_zero(sc.sym("set_operations", 2048), np.arange(2048) * 2, (4096,)).support
  assert support is not None
  reference, small = frozenset(range(0, 4096, 2)), frozenset({8, 1000, 1001})
  assert support - small == reference - small
  assert small - support == small - reference
  assert support ^ small == reference ^ small
  assert hash(support) == hash(reference)
  np.testing.assert_array_equal(support_indices(frozenset([1000, 8])), [8, 1000])


def test_growing_support_caches_use_compact_immutable_coordinates() -> None:
  from dataclasses import FrozenInstanceError
  from scaly.ir.support import support_indices

  x = sc.sym("support_partial_sums", 400)
  parts = [_scatter_zero(x, np.arange(400) + i * 4096, (100_000_000,)) for i in range(40)]
  sums = [parts[0]]
  for part in parts[1:]:
    sums.append(sums[-1] + part)
  assert sums[-1].support is not None and len(sums[-1].support) == 40 * 400
  for node in sums:
    support = node.support
    assert support is not None
    if len(support) <= 1024:
      assert isinstance(support, frozenset)
      continue
    coordinates = support_indices(support)
    assert coordinates.nbytes == len(support) * 8
    with pytest.raises(ValueError):
      coordinates.flags.writeable = True
    with pytest.raises((FrozenInstanceError, AttributeError)):
      support._entries = np.array([])
  assert (sums[-1] + sums[-1]).support is sums[-1].support


def test_support_is_lazy_cached_immutable_and_outside_identity(monkeypatch) -> None:
  x = sc.sym("support_cache", 3)
  expr = x * sc.const([0, 1, 0])
  key = expr.structural_key()
  assert expr._support_cache is None and x._support_cache is None
  support = expr.support
  assert support == frozenset({1}) and expr.support is support
  assert (x * sc.const([0, 1, 0])) is expr
  assert expr.structural_key() is key
  assert isinstance(support, frozenset)
  assert x.support is None
  assert sc.const([0, np.nan, 2, -0.0]).support == frozenset({1, 2})
  import scaly.ir.support as support_module

  def no_walk(*args):
    pytest.fail("a cached root must not start a support walk")

  monkeypatch.setattr(support_module, "_run_support", no_walk)
  assert expr.support is support


def test_support_walk_is_iterative_through_shared_graphs_and_callees() -> None:
  x = sc.sym("support_deep", 2)
  expr = x * sc.const([0, 1])
  for _ in range(1500):
    expr = expr + expr
  assert expr.support == frozenset({1})
  for i in range(1100):
    callee = ConcreteFunction._from_exprs(f"support_nested_{i}", [x], [expr], ["x"], ["y"])
    expr = callee(x)
  assert expr.support == frozenset({1})


@pytest.mark.parametrize("op", [ExprOp.COS, ExprOp.ACOS, ExprOp.COSH, ExprOp.EXP, ExprOp.LOG, ExprOp.POW, ExprOp.ATAN2])
def test_default_support_is_sound_unknown(op: ExprOp) -> None:
  x = sc.const([0, 0])
  args = (x, x) if op in {ExprOp.POW, ExprOp.ATAN2} else (x,)
  assert Expr(op, args, x.type).support is None


@pytest.mark.parametrize("op", [ExprOp.ADD, ExprOp.SUB, ExprOp.MUL, ExprOp.DIV, ExprOp.MAXIMUM, ExprOp.MINIMUM])
def test_elementwise_support_with_unequal_broadcast_ranks(op: ExprOp) -> None:
  a, b = np.array([[1, 0, 1]]), np.array([[[0], [1]], [[1], [0]]])
  x, y = _masked("support_broadcast_a", a), _masked("support_broadcast_b", b)
  expected = (a != 0) & (b != 0) if op == ExprOp.MUL else np.broadcast_to(a != 0, (2, 2, 3)) if op == ExprOp.DIV else (a != 0) | (b != 0)
  assert binary(op, x, y).support == _entries(expected)
  dense = sc.sym("support_broadcast_dense", (2, 2, 3))
  assert (x * dense).support == _entries(np.broadcast_to(a, dense.shape))
  assert (x + dense).support is None


def test_static_coordinate_images_and_reduction() -> None:
  mask = np.array([[[0, 1, 0], [1, 0, 1]], [[1, 0, 1], [0, 0, 0]]], dtype=bool)
  x = _masked("support_movement", mask)
  assert x.reshape((4, 3)).support == _entries(mask)
  assert x.transpose((2, 0, 1)).support == _entries(mask.transpose((2, 0, 1)))
  assert x[::-1, 1, ::-2].support == _entries(mask[::-1, 1, ::-2])
  indices = np.array([[11, 1, 1], [0, 3, 8]])
  assert x.gather(indices).support == _entries(mask.reshape(-1)[indices])
  values = _masked("support_scatter_values", [1, 0, 1, 0])
  assert _scatter_zero(values, [2, 4, 2, 0], (6,)).support == frozenset({2})
  assert _scatter_zero(sc.sym("support_scatter_unknown", 4), [2, 4, 2, 0], (6,)).support == frozenset({0, 2, 4})
  for axis in range(4):
    assert sc.stack([x, x * 0], axis=axis).support == _entries(np.stack([mask, np.zeros_like(mask)], axis=axis))
  for axis in range(3):
    assert sc.concat([x, x * 0], axis=axis).support == _entries(np.concatenate([mask, np.zeros_like(mask)], axis=axis))
  assert x.sum().support == frozenset({0})
  assert (x * 0).sum().support == frozenset()
  assert sc.print("x={}", x).support == x.support
  assert sc.sym("support_empty", (0, 3)).support == frozenset()


def test_leading_integer_slice_support_only_visits_the_selected_window(monkeypatch) -> None:
  from scaly.ir import support

  mask = (np.arange(24 * 11 * 7).reshape(24, 11, 7) % 5) != 0
  x = _masked("support_slice_window", mask)
  work = 0
  slice_entries = support.slice_entries

  def count_entries(entries, shape, index):
    nonlocal work
    work += len(entries)
    return slice_entries(entries, shape, index)

  monkeypatch.setattr(support, "slice_entries", count_entries)
  for i in range(-len(mask), 0):
    assert x[i, 0:11, -7:7].support == _entries(mask[i])
    assert x[i, -1, ::-2].support == _entries(mask[i, -1, ::-2])
  assert work <= mask.sum()


def test_matmul_support_is_boolean_product() -> None:
  rng = np.random.default_rng(40)
  for _ in range(20):
    a, b = [rng.random(shape) < 0.35 for shape in ((3, 4), (4, 2))]
    x, y = _masked("support_matmul_a", a), _masked("support_matmul_b", b)
    assert (x @ y).support == _entries(a @ b)
    dense = sc.sym("support_matmul_dense", b.shape)
    assert (x @ dense).support == _entries(a @ np.ones(b.shape, dtype=bool))
  assert (sc.const(np.ones((1, 256))) @ sc.const(np.ones((256, 1)))).support == frozenset({0})


def test_sparse_type_bounds_support_without_changing_stored_pattern() -> None:
  mask = np.eye(3, dtype=bool)
  pattern = SparsityPattern.from_mask(mask).canonicalize()[0]
  x = Expr(ExprOp.INPUT, type=TensorType((2, 3, 3), pattern=pattern), name="support_sparse")
  assert x.support == _entries(np.tile(mask, (2, 1, 1)))
  result = x * sc.const(np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]]), dtype=x.type.dtype)
  assert result.support == frozenset({4, 13}) and result.type.pattern is pattern
  zero = x * 0
  assert zero.support == frozenset() and sc.simplify(zero).type.pattern is pattern
  assert sc.simplify(result * sc.const(1)).type.pattern is pattern


def test_call_support_cache_is_shared_by_outputs_and_argument_support() -> None:
  from scaly.function.model import as_concrete
  from scaly.ir.support import specialize_support

  @sc.function("support_siblings")
  def callee(x: sc.Vector4d) -> sc.Tup[Annotated[sc.AnyTensor, "a"], Annotated[sc.AnyTensor, "b"]]:
    return sc.tup(x.sin(), x[::-1])

  concrete = as_concrete(callee)
  x = _masked("support_actual", [0, 1, 0, 1])
  a, b = callee(x)
  assert a.support == frozenset({1, 3}) and b.support == frozenset({0, 2})
  same = _masked("support_other_actual", [0, 1, 0, 1])
  assert callee(same)[0].support is a.support
  context = specialize_support(concrete, (x.support,), OP_INFO, is_map)
  assert context(concrete.outputs[0]) is a.support
  assert len(concrete._memo.supports) == 1
  assert concrete.inputs[0].support is None and concrete.outputs[0].support is None


def test_call_support_specializations_are_bounded_and_keep_cached_patterns() -> None:
  from scaly.ir.support import _SPECIALIZATION_LIMIT

  width = _SPECIALIZATION_LIMIT + 9
  x = sc.sym("support_bound_formal", width)
  callee = ConcreteFunction._from_exprs("support_bound", [x], [x.sin()], ["x"], ["y"])
  actuals = [_masked(f"support_bound_{i}", np.arange(width) == i) for i in range(width)]
  for i, actual in enumerate(actuals):
    support = callee(actual).support
    assert support == (frozenset({i}) if i < _SPECIALIZATION_LIMIT else None)
  assert len(callee._memo.supports) == _SPECIALIZATION_LIMIT
  assert callee(actuals[0]).support == frozenset({0})
  assert callee(_masked("support_bound_reused", np.arange(width) == 0)).support == frozenset({0})
  assert len(callee._memo.supports) == _SPECIALIZATION_LIMIT


def test_interrupted_call_support_does_not_publish_an_incomplete_cache(monkeypatch) -> None:
  import scaly.ir.support as support

  x = sc.sym("support_interrupt_formal", 3)
  callee = ConcreteFunction._from_exprs("support_interrupt", [x], [(x.sin() + 1).cos() * x], ["x"], ["y"])
  actual = _masked("support_interrupt_actual", [0, 1, 0])
  original = support._rule

  def interrupt(node, op, support_of):
    if node.op == ExprOp.COS:
      raise KeyboardInterrupt
    return original(node, op, support_of)

  with monkeypatch.context() as patch:
    patch.setattr(support, "_rule", interrupt)
    with pytest.raises(KeyboardInterrupt):
      callee(actual).support
  assert not callee._memo.supports
  assert callee(actual).support == frozenset({1})


def test_specializations_share_argument_independent_leaf_supports() -> None:
  x = sc.sym("support_constant_formal", (40, 40))
  constant = sc.const(np.arange(1600, dtype=np.float64).reshape(40, 40))
  callee = ConcreteFunction._from_exprs("support_shared_constant", [x], [x * constant], ["x"], ["y"])
  for i in range(4):
    actual = _masked(f"support_shared_constant_{i}", (np.arange(1600) == i).reshape(40, 40))
    assert callee(actual).support == (frozenset() if i == 0 else frozenset({i}))
  assert len(callee._memo.supports) == 4
  assert all(context[constant] is constant.support for context in callee._memo.supports.values())


@pytest.mark.parametrize(
  ("start", "stride", "length", "reverse", "sparse"),
  [
    (0, 0, 3, False, False),
    (1, 0, 3, False, False),
    (2, 2, 3, False, False),
    (2, 2, 3, True, False),
    (9, 0, 0, False, False),
    (2, 0, 3, False, True),
    (2, 2, 3, False, True),
  ],
)
def test_carried_support_unions_argument_windows(start, stride, length, reverse, sparse) -> None:
  pattern = SparsityPattern.from_mask(np.eye(3, dtype=bool)).canonicalize()[0]
  tile_type = TensorType((3, 3), pattern=pattern) if sparse else TensorType((3,))

  @sc.function
  def body(carry: sc.Vector3d, tile: Annotated[sc.AnyTensor, tile_type]):
    return carry + sc.values(tile), tile

  mask = np.array([1, 1, 0, 0, 1, 0, 0, 0, 1], dtype=bool)
  actual = _masked("carried_windows", mask)
  final, (tiles,) = sc.scan(body, sc.const(np.zeros(3)), (sc.window(actual, start, stride),), length=length, reverse=reverse)
  expected = np.zeros(3, dtype=bool)
  for step in range(length):
    offset = start + step * stride
    expected |= mask[offset : offset + 3]
  assert final.support == _entries(expected)
  stored = sc.values(tiles)
  assert stored.support == _entries(np.tile(expected, (length, 1)))


def test_carried_support_preserves_empty_and_unknown_broadcasts() -> None:
  @sc.function
  def body(carry: sc.Vector3d, tile: sc.Vector3d):
    return carry + tile

  for actual, expected in [(sc.const(np.zeros(3)), frozenset()), (sc.sym("carried_unknown", 3), None)]:
    final, _ = sc.scan(body, sc.const(np.zeros(3)), (sc.broadcast(actual),), length=3)
    assert final.support == expected


def test_carried_broadcast_support_uses_memory_for_one_window() -> None:
  size = 3072

  @sc.function
  def body(carry: Annotated[sc.VectorXd, size], tile: Annotated[sc.VectorXd, size, "tile"]):
    return carry + tile

  actual = sc.const(np.arange(size, dtype=float) % 2)
  expected = actual.support
  final, _ = sc.scan(body, sc.const(np.zeros(size)), (sc.broadcast(actual),), length=size)
  tracemalloc.start()
  try:
    support = final.support
    peak = tracemalloc.get_traced_memory()[1]
  finally:
    tracemalloc.stop()
  assert support == expected
  assert peak < 4 * 2**20


def test_mapped_argument_support_uses_windows_and_repeated_stage_patterns() -> None:
  x = sc.sym("support_window_formal", 3)
  callee = ConcreteFunction._from_exprs("support_window", [x], [x.sin()], ["x"], ["y"])
  length = 50
  mask = np.arange(2 + (length - 1) * 2 + 3) % 3 == 0
  actual = _masked("support_windows", mask)
  mapped = _mapped_call(callee, length, [(actual, 2, 2)])
  expected = np.stack([mask[2 + i * 2 : 2 + i * 2 + 3] for i in range(length)])
  assert mapped.support == _entries(expected)
  assert len(callee._memo.supports) == len({tuple(row) for row in expected})


def test_mapped_support_reuses_broadcast_window() -> None:
  x, y = sc.sym("mapped_broadcast", 3), sc.sym("mapped_slice", 1)
  callee = ConcreteFunction._from_exprs("support_mapped_broadcast", [x, y], [x * y], ["x", "y"], ["out"])
  actual, stages = sc.const([1.0, 0.0, 1.0, 1.0, 1.0]), sc.const([0.0, 1.0, 1.0, 0.0])
  mapped = _mapped_call(callee, 4, [(actual, 1, 0), (stages, 0, 1)])
  groups = mapped_support_groups(mapped, lambda n: n.support)
  broadcast_keys = [key[0] for key in groups]
  assert len(broadcast_keys) == 2
  assert broadcast_keys[0] == frozenset({1, 2})
  assert broadcast_keys[0] is broadcast_keys[1]
  assert mapped.support == _entries(np.array([0, 1, 1, 0])[:, None] * [0, 1, 1])


def test_sparse_mapped_arguments_and_outputs_use_logical_support_coordinates() -> None:
  pattern = SparsityPattern.from_mask(np.eye(3, dtype=bool)).canonicalize()[0]
  x = Expr(ExprOp.INPUT, type=TensorType((3, 3), pattern=pattern), name="support_sparse_formal")
  callee = ConcreteFunction._from_exprs("support_sparse_call", [x], [x.sin()], ["x"], ["y"])
  mask = np.array([[1, 0, 1], [0, 1, 0], [1, 0, 1], [0, 0, 0]])
  actual = sc.pack(_masked("support_sparse_stages", mask), pattern, shape=(4, 3, 3))
  mapped = _mapped_call(callee, 4, [(sc.values(actual).ravel(), 0, 3)])
  assert mapped.support == _entries(mask)
  assert callee(sc.pack(_masked("support_sparse_single", mask[0]), pattern)).support == frozenset({0, 8})


def test_randomized_support_soundness_against_numpy() -> None:
  rng = np.random.default_rng(400)
  for case in range(40):
    masks = [rng.random((3, 4)) < 0.35 for _ in range(2)]
    x, y = [_masked(f"sound_{case}_{i}", mask) for i, mask in enumerate(masks)]
    graphs = [x + y, x - y, x * y, x / (y * y + 1), x.sin(), x.maximum(y), x.minimum(y), x.T @ y, x @ y.T]
    a, b = sc.sym(f"sound_formal_a_{case}", (3, 4)), sc.sym(f"sound_formal_b_{case}", (3, 4))
    body = [a + b, a - b, a * b, a / (b * b + 1), a.sin(), a.maximum(b), a.minimum(b), a.T @ b, a @ b.T]
    callee = ConcreteFunction._from_exprs(f"sound_calls_{case}", [a, b], body, ["a", "b"], [f"out_{i}" for i in range(len(body))])
    calls = callee(x, y)
    maps = [_mapped_call(callee, 3, [(sc.concat([x.ravel(), x.ravel() * 0, x.ravel()]), 0, 12), (y.ravel(), 0, 0)], i) for i in range(len(body))]
    zero_x = [x * 0 + y, x * 0 - y, x * 0 * y, x * 0 / (y * y + 1), (x * 0).sin(), (x * 0).maximum(y), (x * 0).minimum(y), (x * 0).T @ y, x * 0 @ y.T]
    for inline, call, mapped, middle in zip(graphs, calls, maps, zero_x, strict=True):
      assert call.support == inline.support
      expected_support = sc.concat([inline.ravel(), middle.ravel(), inline.ravel()]).support
      assert mapped.support == expected_support
    for _ in range(5):
      a, b = [rng.normal(size=(3, 4)) * mask for mask in masks]
      expected = [a + b, a - b, a * b, a / (b * b + 1), np.sin(a), np.fmax(a, b), np.fmin(a, b), a.T @ b, a @ b.T]
      for expr, value in zip(graphs, expected, strict=True):
        support = expr.support
        if support is not None:
          assert _entries(value != 0) <= support
          assert all(value.reshape(-1)[i] == 0 for i in set(range(value.size)) - support)
      for expr, value in zip(calls, expected, strict=True):
        assert expr.support is None or _entries(value != 0) <= expr.support
      middle_values = [b, -b, np.zeros_like(a), np.zeros_like(a), np.zeros_like(a), np.fmax(0, b), np.fmin(0, b), np.zeros((4, 4)), np.zeros((3, 3))]
      for expr, value, middle in zip(maps, expected, middle_values, strict=True):
        actual = np.concatenate([value.reshape(-1), middle.reshape(-1), value.reshape(-1)])
        assert expr.support is None or _entries(actual != 0) <= expr.support


def test_disjoint_products_fold_and_structural_zero_removes_nan() -> None:
  x = _masked("disjoint_a", [1, 0, 1, 0])
  y = _masked("disjoint_b", [0, 1, 0, 1])
  for expr in (x * y, x @ y, (x * y).gather([0, 2]), (x * y).sum()):
    folded = sc.simplify(expr)
    assert folded.op == ExprOp.CONST
    np.testing.assert_array_equal(folded.value, np.zeros(expr.shape))

  @sc.function("support_nan_product")
  def fn(x: sc.Vector2d) -> Annotated[sc.AnyTensor, "y"]:
    return sc.simplify((x * sc.const([1, 0])) * sc.const([0, math.nan]))

  np.testing.assert_array_equal(fn(np.ones(2)), np.zeros(2))


def test_zero_folding_preserves_dtype_and_lowering_hint() -> None:
  x = sc.sym("support_float32", 2, dtype=sc.dtypes.float32)
  y = x * Expr.const([0, 1], dtype=x.type.dtype)
  expr = (y * Expr.const([1, 0], dtype=x.type.dtype)).scalar()
  result = sc.simplify(expr)
  assert result.type.dtype == x.type.dtype and result.lowering == "scalar"
  assert result.support == frozenset()


def test_predicates_select_and_casts_keep_zeros_only_where_numpy_does() -> None:
  """Support is a superset of NumPy's nonzeros: at an all-zero entry ``<`` and ``!=`` are false, ``<=``,
  ``==``, ``~`` and ``isfinite`` are true, and ``where`` is zero only where both branches are."""
  a, b = (Expr.const(np.array(v, dtype=float)) * sc.sym(f"support_pred_{n}", 4) for n, v in (("a", [0, 1, 0, 1]), ("b", [0, 0, 1, 1])))
  k = sc.cast(sc.cast(a, "int64"), "float64")
  cases = {
    "lt": (a < b, {1, 2, 3}),
    "ne": (sc.not_equal(a, b), {1, 2, 3}),
    "and": ((a > 0.0) & (b > 0.0), {1, 2, 3}),
    "le": (a <= b, None),
    "eq": (sc.equal(a, b), None),
    "not": (~(a > 0.0), None),
    "isfinite": (sc.isfinite(a), None),
    "select": (sc.where(sc.sym("support_pred_c", 4) > 0.0, a, b), {1, 2, 3}),
    "cast": (k, {1, 3}),
    "floordiv": (sc.cast(sc.cast(a, "int64") // sc.cast(b, "int64"), "float64"), {1, 3}),
  }
  for name, (expr, expected) in cases.items():
    assert expr.support == (None if expected is None else frozenset(expected)), name


def test_constant_select_does_not_enumerate_two_unknown_dense_supports() -> None:
  x, y = (sc.sym(f"support_dense_select_{name}", (20, 30)) for name in ("x", "y"))
  condition = np.arange(30)[None, :] % 2 == 0
  assert sc.where(sc.const(condition), x.sin(), y.cos()).support is None
  expected = frozenset(np.flatnonzero(np.broadcast_to(condition, x.shape)))
  assert sc.where(sc.const(condition), x.sin(), 0.0).support == expected


@pytest.mark.parametrize("shapes", [shapes for shapes in SHAPES if all(map(all, shapes))])
@pytest.mark.parametrize("known", [(True, False), (False, True), (True, True)])
def test_batched_matmul_support(shapes, known):
  rng = np.random.default_rng(670)
  values = [rng.random(shape) < 0.4 for shape in shapes]
  args = [
    sc.const(mask.astype(float)) if fixed else sc.sym(f"x{i}", shape)
    for i, (shape, mask, fixed) in enumerate(zip(shapes, values, known, strict=True))
  ]
  expected = np.matmul(*(mask if fixed else np.ones(shape, dtype=bool) for shape, mask, fixed in zip(shapes, values, known, strict=True)))
  result = args[0] @ args[1]
  assert result.support == _entries(expected)
