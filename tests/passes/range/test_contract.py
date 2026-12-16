"""Batched sparse products through Range IR: each batch's loops visit only its stored entries."""

from __future__ import annotations

from typing import Annotated
import numpy as np
import pytest
from scipy import sparse

import scaly as sc
from scaly.ir.expr import matmul
from scaly.ir.program import ProgramOp
from scaly.ir.types import CanonicalPattern
from scaly.passes.range import lower_function
from tests.passes.range.counting import executed
from tests.passes.range.test_rangeify import needs_cc

DIAG = CanonicalPattern((4, 4), (0, 1, 2, 3), (0, 1, 2, 3))
UPPER = CanonicalPattern((4, 4), (0, 0, 1, 2, 2), (0, 3, 1, 2, 3))


def _sparse(batch: tuple[int, ...], pattern: CanonicalPattern = DIAG) -> sc.TensorType:
  return sc.TensorType((*batch, *pattern.shape), pattern=pattern)


def _dense(values: np.ndarray, pattern: CanonicalPattern) -> np.ndarray:
  out = np.zeros((*values.shape[:-1], *pattern.shape))
  out[..., pattern.rows, pattern.cols] = values
  return out


def _array(value: object) -> np.ndarray:
  if isinstance(value, list | tuple):
    return np.stack([_array(v) for v in value]) if value else np.zeros(0)
  return value.toarray() if isinstance(value, sparse.coo_array | sparse.csr_array | sparse.csc_array) else np.asarray(value)


# name: (operand types, body, the trip count of the stored product loops)
_CASES = {
  "left_vector": ((_sparse((5,)), (4,)), lambda a, v: a @ v, 5 * DIAG.nnz),
  "left_matrix": ((_sparse((5,)), (5, 4, 3)), lambda a, b: a @ b, 5 * DIAG.nnz * 3),
  "right_matrix": (((5, 3, 4), _sparse((5,))), lambda b, a: b @ a, 5 * DIAG.nnz * 3),
  "sparse_sparse": ((_sparse((5,)), _sparse((5,), UPPER)), lambda a, c: a @ c, 5 * UPPER.nnz),
  "broadcast_dense": ((_sparse((5,)), (4, 3)), lambda a, b: a @ b, 5 * DIAG.nnz * 3),
  "broadcast_batches": ((_sparse((2, 1)), (3, 4, 3)), lambda a, b: a @ b, 6 * DIAG.nnz * 3),
  "empty_batch": ((_sparse((0,)), (4,)), lambda a, v: a @ v, 0),
}


def _function(name: str) -> tuple[sc.Function, tuple[sc.TensorType | tuple[int, ...], ...]]:
  types, body, _ = _CASES[name]
  fn = sc.Function.build(
    lambda a, b: body(a, b).block(),
    (
      *(
        Annotated[sc.AnyTensor, t, f"x{k}", sc.CSR] if isinstance(t, sc.TensorType) else Annotated[sc.Expr[np.ndarray], t, f"x{k}"]
        for k, t in enumerate(types)
      ),
    ),
    name=f"batched_{name}",
  )
  return fn, types


def _operands(types: tuple[sc.TensorType | tuple[int, ...], ...]) -> tuple[list[np.ndarray], list[np.ndarray]]:
  rng = np.random.default_rng(403)
  given, dense = [], []
  for t in types:
    if isinstance(t, sc.TensorType):
      assert t.pattern is not None
      values = rng.normal(size=t.storage_shape)
      given.append(values)
      dense.append(_dense(values, t.pattern))
    else:
      given.append(rng.normal(size=t))
      dense.append(given[-1])
  return given, dense


@needs_cc
@pytest.mark.parametrize("name", _CASES)
def test_batched_sparse_products_match_numpy(name: str) -> None:
  fn, types = _function(name)
  given, dense = _operands(types)
  np.testing.assert_allclose(_array(fn(*given)).reshape(-1), (dense[0] @ dense[1]).reshape(-1) if dense[0].size else [], atol=1e-12)


@pytest.mark.parametrize("name", _CASES)
def test_batched_sparse_products_multiply_only_stored_entries(name: str) -> None:
  fn, _ = _function(name)
  assert executed(lower_function(fn))[ProgramOp.MUL] == _CASES[name][2]


@needs_cc
@pytest.mark.parametrize("mode", ["forward", "reverse"])
def test_batched_sparse_product_derivatives_match_numpy(mode: str) -> None:
  a_type = _sparse((5,))

  @sc.function
  def derivative(
    a: Annotated[sc.AnyTensor, a_type],
    b: Annotated[sc.DenseTensor, sc.TensorType((5, 4, 3))],
    da: Annotated[sc.AnyTensor, a_type],
    db: Annotated[sc.DenseTensor, sc.TensorType((5, 4, 3))],
    w: Annotated[sc.DenseTensor, sc.TensorType((5, 4, 3))],
  ):
    if mode == "forward":
      return sc.jvp(a @ b, a, da).block(), sc.jvp(a @ b, b, db).block()
    ga, gb = sc.vjp([a @ b], [a, b], [w])
    return sc.values(ga).block() if ga.type.pattern is not None else ga.block(), gb.block()

  given, dense = _operands((a_type, (5, 4, 3), a_type, (5, 4, 3), (5, 4, 3)))
  a, b, da, db, w = dense
  first, second = (_array(r) for r in derivative(*given))
  if mode == "forward":
    np.testing.assert_allclose(first, da @ b, atol=1e-12)
    np.testing.assert_allclose(second, a @ db, atol=1e-12)
  else:
    np.testing.assert_allclose(first.reshape(5, -1), (w @ np.swapaxes(b, -1, -2))[:, DIAG.rows, DIAG.cols], atol=1e-12)
    np.testing.assert_allclose(second, np.swapaxes(a, -1, -2) @ w, atol=1e-12)


@needs_cc
def test_a_masked_out_batch_adds_nothing_to_the_dense_operands_derivative() -> None:
  """The mask used to be lost, so the infinite entry in the dropped batch made the derivative nan."""

  @sc.function("masked_batch")
  def masked_batch(
    a: Annotated[sc.AnyTensor, _sparse((2,)), sc.CSR],
    b: Annotated[sc.DenseTensor, sc.TensorType((2, 4, 3))],
    keep: Annotated[sc.DenseTensor, sc.TensorType((2, 1, 1))],
  ):
    product = a @ b
    assert product.type.pattern is not None
    selected = sc.where(keep > 0, product, sc.pack(sc.const(np.zeros(product.type.storage_shape)), product.type.pattern))
    (db,) = sc.vjp([selected], [b], [sc.const(np.ones((2, 4, 3)))])
    return db.block()

  a = np.ones((2, 4))
  a[1, 2] = np.inf
  np.testing.assert_array_equal(masked_batch(a, np.ones((2, 4, 3)), np.array([1.0, 0.0]).reshape(2, 1, 1)), [np.ones((4, 3)), np.zeros((4, 3))])


@needs_cc
def test_a_sampled_batched_product_keeps_the_dense_operands_condition() -> None:
  """Both derivatives used to ignore a condition on the dense operand."""

  @sc.function("sampled_condition")
  def sampled_condition(a: Annotated[sc.AnyTensor, _sparse((1,)), sc.CSR], b: Annotated[sc.DenseTensor, sc.TensorType((1, 4, 4))]):
    product = matmul(a, b, sampled=DIAG, conditions=(None, sc.const(np.zeros((1, 4, 4), dtype=bool))))
    seed = sc.const(np.ones((1, 4, 4)))
    (cotangent,) = sc.vjp([product], [b], [seed])
    return sc.values(sc.jvp(product, b, seed)).block(), cotangent.block()

  tangent, cotangent = sampled_condition(np.ones((1, 4)), np.ones((1, 4, 4)))
  np.testing.assert_array_equal(tangent, np.zeros((1, 4)))
  np.testing.assert_array_equal(cotangent, np.zeros((1, 4, 4)))
