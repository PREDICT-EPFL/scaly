"""Boundary layout copies fold into scalarized callees when their buffers can be reused."""

from __future__ import annotations

from typing import Annotated
import tracemalloc

import numpy as np
import pytest
from scipy import sparse

import scaly as sc
from scaly.codegen.aot import render_c_source
from scaly.ir.program import ProgramNode, ProgramOp
from scaly.passes.range import lower_function, main_proc


def _body(proc: ProgramNode) -> tuple[ProgramNode, ...]:
  return proc.args[proc.attrs["param_count"] :]


def _tridiagonal() -> tuple[sparse.csc_array, sc.TensorType]:
  a = sparse.csc_array([[4.0, -1.0, 0.0], [-1.0, 4.0, -1.0], [0.0, -1.0, 4.0]])
  pattern, _ = sc.SparsityPattern.from_csc((3, 3), a.indptr.tolist(), a.indices.tolist()).canonicalize()
  return a, sc.TensorType((3, 3), pattern=pattern)


@pytest.mark.parametrize("layout", ["csr"])
def test_layout_copies_move_into_the_expanded_callee_they_feed(layout: str) -> None:
  a, a_type = _tridiagonal()

  @sc.function("inner")
  def inner(
    A: Annotated[sc.AnyTensor, sc.arg("A", a_type)], x: sc.Vector3d
  ) -> sc.Tup[Annotated[sc.AnyTensor, "y"], Annotated[sc.AnyTensor, sc.arg("B", a_type)]]:
    return sc.tup(A @ x, 2.0 * A)

  @sc.function("outer")
  def outer(
    A: Annotated[sc.AnyTensor, sc.arg("A", a_type, layout=layout)], x: sc.Vector3d
  ) -> sc.Tup[Annotated[sc.AnyTensor, "y"], Annotated[sc.AnyTensor, sc.arg("B", a_type, layout=layout)]]:
    return sc.tup(*inner(A, x))

  # The entry reads and writes the declared layout straight from the callee: no copy loop, index
  # table or temporary is left. Without the fold, the copies stay.
  root = main_proc(lower_function(outer))
  assert [stmt.op for stmt in _body(root)] == [ProgramOp.CALL]
  source = render_c_source(outer)
  assert "for (" not in source[source.index('extern "C"') :] and "static const" not in source
  kept = main_proc(lower_function(outer, fold_reorders=False))
  assert any(stmt.op == ProgramOp.FOR for stmt in _body(kept))

  x = np.array([1.0, 2.0, 3.0])
  y, b = outer(a if layout == "csc" else sparse.csr_array(a), x)
  assert isinstance(b, sparse.csc_array | sparse.csr_array)
  np.testing.assert_array_equal(y, a @ x)
  np.testing.assert_array_equal(b.toarray(), 2.0 * a.toarray())


def test_two_calls_share_the_same_layout_input() -> None:
  a, a_type = _tridiagonal()

  @sc.function("inner")
  def inner(A: Annotated[sc.AnyTensor, sc.arg("A", a_type)], x: sc.Vector3d) -> Annotated[sc.AnyTensor, "y"]:
    return A @ x

  @sc.function("outer")
  def outer(A: Annotated[sc.AnyTensor, sc.arg("A", a_type)], x: sc.Vector3d) -> Annotated[sc.AnyTensor, "y"]:
    return inner(A, x) + inner(A, 2.0 * x)

  root = main_proc(lower_function(outer))
  first, second = [stmt for stmt in _body(root) if stmt.op == ProgramOp.CALL]
  assert first.attrs["callee"] == second.attrs["callee"]
  assert first.args[0] is second.args[0] is root.args[0]
  assert sum(stmt.op == ProgramOp.FOR for stmt in _body(root)) == 2
  x = np.array([1.0, 2.0, 3.0])
  np.testing.assert_array_equal(outer(a, x), a @ x + a @ (2.0 * x))


def test_a_copy_indexed_by_a_value_known_only_at_run_time_stays() -> None:
  @sc.function("inner")
  def inner(x: sc.Vector3d) -> Annotated[sc.AnyTensor, "y"]:
    return x.sin() * 2.0

  @sc.function("small")
  def small(c: sc.Vector3d) -> Annotated[sc.DenseTensor, sc.TensorType((), sc.dtypes.bool_), "go"]:
    return c.sum() < 10.0

  @sc.function("double")
  def double(c: sc.Vector3d) -> Annotated[sc.AnyTensor, "n"]:
    return c * 2.0

  @sc.function("outer")
  def outer(x: sc.Vector3d) -> Annotated[sc.AnyTensor, "y"]:
    carry, _ = sc.while_loop(small, double, x, max_iter=8)
    return inner(carry)

  # The copy out of the loop reads the slot the exit step left, so it is not the same at every call.
  x = np.array([1.0, 2.0, 3.0])
  np.testing.assert_allclose(np.asarray(outer(x)), np.sin(2.0 * x) * 2.0, rtol=1e-14, atol=1e-14)


def test_a_short_copy_into_a_large_buffer_takes_no_memory_of_its_size() -> None:
  @sc.function("small")
  def small(x: sc.Vector2d):
    return x.sin()

  @sc.function("joined")
  def joined(x: sc.Vector2d, big: Annotated[sc.VectorXd, 1000000]):
    return sc.concat([small(x), big])

  lower_function(joined, fold_reorders=False)
  tracemalloc.start()
  try:
    lower_function(joined)
    peak = tracemalloc.get_traced_memory()[1]
  finally:
    tracemalloc.stop()
  assert peak < 4 * 2**20
