from __future__ import annotations

from typing import Annotated
import math
from collections.abc import Callable

from scaly.ir.expr import _scatter_zero

import numpy as np
import pytest

from scaly.function.model import as_concrete
from scaly.function.concrete import ConcreteFunction
import scaly as sc
from typing_extensions import TypeForm
from scaly.ir.types import Lowering


@pytest.mark.parametrize("dense_first", [False, True])
def test_uniform_sum_keeps_numpy_signed_zero(dense_first) -> None:
  values = np.broadcast_to(-0.0, (2048 + dense_first,))
  first = sc.const(values.copy() if dense_first else values)
  second = sc.const(values if dense_first else values.copy())
  assert first is second
  folded = sc.simplify(first.sum())
  assert folded.value is not None
  assert np.signbit(folded.value) == np.signbit(np.sum(values))


def test_small_constant_scatter_still_folds() -> None:
  values = sc.const([2.0, 1.0, 2.0, 0.0])
  folded = sc.simplify(_scatter_zero(values, [0, 1, 4, 4], (6,)))
  assert folded.op == sc.ExprOp.CONST
  np.testing.assert_array_equal(folded.value, [2.0, 1.0, 0.0, 0.0, 2.0, 0.0])


def test_scatter_sum_keeps_duplicate_order_and_effectful_zero_bases(capfd) -> None:
  total, value = sc.sym("total", 4), sc.sym("value", ())
  index = sc.sym("index", (), dtype=sc.dtypes.int64)

  def evaluate(*outputs, initial=1.0):
    fun = ConcreteFunction._from_exprs("scatter_sum", (total, value, index), outputs, ("total", "value", "index"), ("sum", "term")[: len(outputs)])
    return fun(np.full(4, initial), 1e20, 1)

  repeated = _scatter_zero(sc.stack([value, -value]), sc.stack([index, index]), total.shape)
  np.testing.assert_array_equal(evaluate(total + repeated), np.ones(4))
  shared = _scatter_zero(value, index, total.shape, mode="fill")
  summed, term = evaluate(total + shared, shared)
  np.testing.assert_array_equal(summed, [1.0, 1e20, 1.0, 1.0])
  np.testing.assert_array_equal(term, [0.0, 1e20, 0.0, 0.0])
  signed, _ = evaluate(total + shared, shared, initial=-0.0)
  assert not np.signbit(signed).any()

  for at in (sc.const(1, dtype=sc.dtypes.int64), index):
    printed = sc.print("base {}", sc.const(np.zeros(total.shape)))
    np.testing.assert_array_equal(evaluate(total + sc.scatter(printed, at, value)), summed)
    assert capfd.readouterr().out.startswith("base ")


def test_cse_merges_equivalent_subgraphs() -> None:
  x = sc.sym("x", 2)
  np.testing.assert_allclose(
    _eval("cse_eval", Annotated[sc.Vector2d, "x"], lambda x: sc.cse((x + 1.0) * (x + 1.0)), np.array([2.0, 3.0])), np.array([9.0, 16.0])
  )

  a, b = x[0], x[1]
  z = sc.cse(sc.stack([a * b, b * a]))
  assert z.args[0] is z.args[1]


def test_simplify_rewrites_algebraic_identities_and_folds_constants() -> None:
  x = sc.sym("x", 3)
  y = sc.simplify(((x + 0.0) * 1.0).reshape((3,)))
  assert y is x

  c = sc.simplify((sc.const([1.0, 2.0]) + sc.const([3.0, 4.0])).sum())
  assert c.op == sc.ExprOp.CONST
  assert c.value is not None
  np.testing.assert_allclose(c.value, 10.0)

  z = sc.simplify(x * 0.0)
  assert z.op == sc.ExprOp.CONST
  assert z.value is not None
  np.testing.assert_allclose(z.value, np.zeros(3))

  m = sc.simplify(sc.const(np.zeros((2, 3))) @ sc.sym("v", 3))
  assert m.op == sc.ExprOp.CONST
  assert m.value is not None
  np.testing.assert_allclose(m.value, np.zeros(2))

  q = sc.sym("q", 2)
  qv = np.array([2.0, 3.0])
  np.testing.assert_allclose(_eval("simp_sub", Annotated[sc.Vector2d, "q"], lambda q: sc.simplify(q - q), qv), np.zeros(2))
  np.testing.assert_allclose(_eval("simp_div", Annotated[sc.Vector2d, "q"], lambda q: sc.simplify(q / q), qv), np.ones(2))
  np.testing.assert_allclose(_eval("simp_cse", Annotated[sc.Vector2d, "q"], lambda q: sc.simplify(sc.cse(q + q)), qv), np.array([4.0, 6.0]))

  assert sc.simplify(q**1.0) is q
  power_zero = sc.simplify(q**0.0)
  assert power_zero.op == sc.ExprOp.CONST
  assert power_zero.value is not None
  np.testing.assert_allclose(power_zero.value, np.ones(2))


def test_simplify_constant_folds_erf() -> None:
  values = np.array([-2.0, 0.0, 0.5, 4.5])
  folded = sc.simplify(sc.const(values).erf())

  assert folded.op == sc.ExprOp.CONST
  assert folded.value is not None
  assert folded.value.dtype == np.float64
  np.testing.assert_allclose(folded.value, [math.erf(float(x)) for x in values], rtol=1e-15, atol=1e-15)


def test_simplify_folds_matrix_transpose_into_matmul() -> None:
  A, B, v, w = sc.sym("A", (3, 4)), sc.sym("B", (3, 5)), sc.sym("v", 3), sc.sym("w", 4)

  folded = sc.simplify(A.T @ v)
  assert folded.op == sc.ExprOp.MATMUL and folded.args[0] is v and folded.args[1] is A
  folded = sc.simplify(w @ A.T)
  assert folded.op == sc.ExprOp.MATMUL and folded.args[0] is A and folded.args[1] is w

  # Only a matrix-vector product loses its transpose; mat @ mat keeps it.
  kept = sc.simplify(A.T @ B)
  assert kept.args[0].op == sc.ExprOp.TRANSPOSE and kept.args[0].args[0] is A


def _eval(name: str, inputs: TypeForm[sc.Expr[np.ndarray]], body: Callable[[sc.Expr], sc.Expr], value: np.ndarray) -> np.ndarray:
  result = sc.Function.build(body, (inputs,), outputs=Annotated[sc.AnyTensor, "y"], name=name)(value)
  assert isinstance(result, np.ndarray)
  return result


def test_matmul_with_ones_vector_becomes_sums() -> None:
  v, A = sc.sym("v", 3), sc.sym("A", (2, 3))
  ones = sc.const(np.ones(3))
  rng = np.random.default_rng(3)
  vv = rng.normal(size=3)

  dot = sc.simplify(v @ ones)
  assert dot.op == sc.ExprOp.REDUCE and dot.args[0] is v
  assert sc.simplify(ones @ v) is dot
  np.testing.assert_allclose(_eval("ones_dot", Annotated[sc.Vector3d, "v"], lambda v: sc.simplify(v @ ones), vv), vv.sum(), rtol=1e-14)

  row_sum = sc.simplify(A @ ones)
  col_sum = sc.simplify(sc.const(np.ones(2)) @ A)
  assert row_sum.op == col_sum.op == sc.ExprOp.REDUCE
  assert row_sum.args[0] is col_sum.args[0] is A
  assert row_sum.attrs == {"kind": "add", "axes": (1,)}
  assert col_sum.attrs == {"kind": "add", "axes": (0,)}
  data = rng.normal(size=(2, 3))
  np.testing.assert_allclose(_eval("ones_rows", Annotated[sc.Expr[np.ndarray], (2, 3), "A"], lambda A: sc.simplify(A @ ones), data), data.sum(axis=1))
  np.testing.assert_allclose(
    _eval("ones_cols", Annotated[sc.Expr[np.ndarray], (2, 3), "A"], lambda A: sc.simplify(sc.const(np.ones(2)) @ A), data), data.sum(axis=0)
  )
  not_ones = sc.simplify(A @ sc.const([1.0, 2.0, 1.0]))
  assert not_ones.op == sc.ExprOp.MATMUL


def test_gather_with_identity_indices_is_a_reshape() -> None:
  x, M = sc.sym("x", 3), sc.sym("M", (2, 3))
  assert sc.simplify(sc.gather(x, np.arange(3))) is x
  reshaped = sc.simplify(sc.gather(M, np.arange(6).reshape(3, 2)))
  assert reshaped.op == sc.ExprOp.RESHAPE and reshaped.args[0] is M and reshaped.shape == (3, 2)
  Mv = np.arange(6, dtype=float).reshape(2, 3) / 7
  np.testing.assert_array_equal(
    _eval("identity_gather", Annotated[sc.Expr[np.ndarray], (2, 3), "M"], lambda M: sc.simplify(sc.gather(M, np.arange(6).reshape(3, 2))), Mv),
    Mv.reshape(3, 2),
  )
  permuted = sc.simplify(sc.gather(x, np.array([2, 0, 1])))
  assert permuted.op == sc.ExprOp.GATHER
  partial = sc.simplify(sc.gather(x, np.array([0, 1])))
  assert partial.op == sc.ExprOp.GATHER


def test_constant_mask_of_the_result_shape_folds_when_uniform() -> None:
  x = sc.sym("x", 3)
  assert sc.simplify(x * sc.const([1.0, 1.0, 1.0])) is x
  zeros = sc.simplify(x * sc.const([0.0, 0.0, 0.0]))
  assert zeros.op == sc.ExprOp.CONST and zeros.value is not None and not zeros.value.any()
  mixed = sc.simplify(x * sc.const([1.0, 0.0, 1.0]))
  assert mixed.op == sc.ExprOp.MUL
  # a mask of another shape never stands in for the result
  row = sc.sym("row", (1, 3))
  kept = sc.simplify(row * sc.const(np.ones((2, 3))))
  assert kept.op == sc.ExprOp.MUL and kept.shape == (2, 3)
  data = np.array([0.5, -1.5, 2.5])
  np.testing.assert_array_equal(
    _eval("mask_mixed", Annotated[sc.Vector3d, "x"], lambda x: sc.simplify(x * sc.const([1.0, 0.0, 1.0])), data), data * [1.0, 0.0, 1.0]
  )
  np.testing.assert_array_equal(
    _eval("mask_broadcast", Annotated[sc.Expr[np.ndarray], (1, 3), "row"], lambda row: sc.simplify(row * sc.const(np.ones((2, 3)))), data[None, :]),
    np.tile(data, (2, 1)),
  )


@pytest.mark.parametrize("hint", ["scalar", "block", "opaque"])
def test_simplify_keeps_hint_when_replacement_is_declared_input(hint: Lowering) -> None:
  @sc.function("hinted_identity")
  def fn(x: sc.Vector3d) -> Annotated[sc.AnyTensor, "y"]:
    return sc.simplify((x * 1.0).with_lowering(hint))

  (x,), (simplified,) = as_concrete(fn).inputs, as_concrete(fn).outputs
  assert simplified.lowering == hint
  assert simplified.op == sc.ExprOp.RESHAPE
  assert simplified.args[0] is x


def test_simplify_revisits_new_children_in_one_bounded_walk() -> None:
  x = sc.sym("x", 2)
  expr = (x + 0.0).reshape((2,)).reshape((2,)) * 1.0

  assert sc.simplify(expr) is x


def test_simplify_folds_a_reshape_of_a_reshape_into_one() -> None:
  x = sc.sym("x", 4)

  folded = sc.simplify(x.reshape((2, 2)).reshape((1, 4)))
  assert folded.op == sc.ExprOp.RESHAPE and folded.args[0] is x and folded.shape == (1, 4)


def test_reshape_through_a_dense_intermediate_keeps_a_sparse_operand_unfolded() -> None:
  s = sc.pack(sc.sym("x", (2**60, 0)), sc.SparsityPattern((0, 2), (), ()).canonicalize()[0])
  expr = s.reshape(0).reshape((1, 0))

  assert sc.simplify(expr) is expr


def test_simplify_preserves_conflicting_hint_precedence() -> None:
  x = sc.sym("x", 2)

  assert sc.simplify((x.sin().block() + 0.0).scalar()).lowering == "block"
  annihilated = sc.simplify(x.block() * 0.0)
  assert annihilated.op == sc.ExprOp.CONST
  assert annihilated.lowering == "block"


def test_simplify_preserves_work_shared_with_a_hinted_sibling() -> None:
  matrix = sc.sym("matrix", (3, 2))
  x = sc.sym("x", 3)
  plain = x @ matrix

  simplified = sc.simplify(sc.stack([plain, (matrix.T @ x).block()]))

  assert simplified.args[0] is plain
  assert simplified.args[1].lowering == "block"
  assert simplified.args[1].args == (plain,)


@pytest.mark.parametrize("shape", [(2, 3, 4), (0, 3, 4)])
@pytest.mark.parametrize("left", [False, True])
def test_vector_folds(shape, left):
  from scaly.ir.expr import ExprOp
  from scaly.passes.expr import simplify

  x = sc.sym("x", shape)
  axes = (*range(len(shape) - 2), len(shape) - 1, len(shape) - 2)
  vector = sc.sym("v", (shape[-1] if left else shape[-2],))
  folded = simplify(vector @ x.transpose(axes) if left else x.transpose(axes) @ vector)
  if folded.size:
    assert folded.op == ExprOp.MATMUL
    assert all(arg.op != ExprOp.TRANSPOSE for arg in folded.args)

  @sc.function
  def f(x: Annotated[sc.DenseTensor, sc.TensorType(shape)]) -> Annotated[sc.AnyTensor, "out"]:
    return sc.const(np.ones(shape[-2])) @ x if left else x @ sc.const(np.ones(shape[-1]))

  data = np.arange(np.prod(shape), dtype=float).reshape(shape)
  np.testing.assert_array_equal(f(data), data.sum(-2 if left else -1))
