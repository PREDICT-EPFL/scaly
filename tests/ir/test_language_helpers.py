"""Tests for solver-driven language helpers: array indexing, zeros/eye/clip, empty norm_inf, IntEnum int32."""

from __future__ import annotations

from typing import Annotated, NamedTuple

import numpy as np
import pytest
from scipy import sparse

import scaly as sc
from scaly.codegen import render_c_module
from scaly.ir.program import ProgramOp, walk_program


def test_numpy_array_and_bool_indexing() -> None:
  @sc.function
  def pick(x: sc.Vector4d, M: Annotated[sc.MatrixXd, (3, 4)]):
    a = x[np.array([3, 0, -1])]
    b = x[np.array([True, False, True, False])]
    c = M[:, np.array([2, 0])]
    d = M[np.array([False, True, True]), 1:]
    return a, b, c, d

  x = np.array([10.0, 20.0, 30.0, 40.0])
  M = np.arange(12.0).reshape(3, 4)
  a, b, c, d = pick(x, M)
  np.testing.assert_array_equal(a, [40.0, 10.0, 40.0])
  np.testing.assert_array_equal(b, [10.0, 30.0])
  np.testing.assert_array_equal(c, M[:, [2, 0]])
  np.testing.assert_array_equal(d, M[[1, 2], 1:])

  sym = sc.sym("v", 3)
  with pytest.raises(IndexError):
    _ = sym[np.array([0, 3])]
  with pytest.raises(IndexError):
    _ = sym[np.array([True, False])]

  # Mixed integer, slice/None, and array indexing matches NumPy's axis-placement rule.
  @sc.function
  def mixed(T: Annotated[sc.DenseTensor, sc.TensorType((2, 3, 4), sc.dtypes.float64)]):
    idx = np.array([1, 0])
    return T[0, :, idx], T[idx, :, 0], T[:, 0, idx], T[0, None, idx]

  arr = np.arange(24.0).reshape(2, 3, 4)
  idx = np.array([1, 0])
  r0, r1, r2, r3 = mixed(arr)
  np.testing.assert_array_equal(r0, arr[0, :, idx])
  np.testing.assert_array_equal(r1, arr[idx, :, 0])
  np.testing.assert_array_equal(r2, arr[:, 0, idx])
  np.testing.assert_array_equal(r3, arr[0, None, idx])


def test_zeros_eye_clip_and_empty_norm_inf() -> None:
  @sc.function
  def f(x: sc.Vector3d):
    z = sc.zeros((2, 3))
    e = sc.eye(3)
    cl = sc.clip(x, -1.0, 2.0)
    empty_norm = sc.norm_inf(x[3:])
    return z, e @ x, cl, empty_norm

  x = np.array([-3.0, 0.5, 5.0])
  z, ex, cl, empty_norm = f(x)
  np.testing.assert_array_equal(z, np.zeros((2, 3)))
  np.testing.assert_array_equal(ex, x)
  np.testing.assert_array_equal(cl, [-1.0, 0.5, 2.0])
  assert float(empty_norm) == 0.0


def test_int_enum_stays_int32() -> None:
  @sc.function
  def status_fn(x: sc.Scalar64):
    st = sc.where(x > 0.0, sc.ScalySolveStatus.OK, sc.ScalySolveStatus.NUMERICS)
    assert st.type.dtype == sc.dtypes.int32
    is_ok = sc.equal(st, sc.ScalySolveStatus.OK)
    return st, is_ok

  st1, ok1 = status_fn(np.array(1.0))
  st2, ok2 = status_fn(np.array(-1.0))
  assert int(st1) == int(sc.ScalySolveStatus.OK) and bool(ok1)
  assert int(st2) == int(sc.ScalySolveStatus.NUMERICS) and not bool(ok2)


def test_tree_map_and_all_finite() -> None:
  class Pair(NamedTuple):
    x: sc.Expr
    y: sc.Expr

  @sc.function
  def step(x: sc.Vector3d, y: sc.Vector2d, dx: sc.Vector3d, dy: sc.Vector2d, alpha: sc.Scalar64):
    p = Pair(x, y)
    dp = Pair(dx, dy)
    nxt = sc.tree_map(lambda a, b: a + alpha * b, p, dp)
    assert isinstance(nxt, Pair)
    fin = sc.all_finite(nxt, sc.zeros(0))
    return nxt.x, nxt.y, fin

  x, y = np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0])
  dx, dy = np.array([0.5, -1.0, 2.0]), np.array([1.0, -0.5])
  nx, ny, fin = step(x, y, dx, dy, np.array(0.5))
  np.testing.assert_allclose(nx, x + 0.5 * dx)
  np.testing.assert_allclose(ny, y + 0.5 * dy)
  assert bool(fin)

  _, _, fin_nan = step(np.array([np.nan, 0.0, 0.0]), y, dx, dy, np.array(0.5))
  assert not bool(fin_nan)


def test_triu_and_tril_dense_and_sparse() -> None:
  @sc.function
  def dense_tris(M: Annotated[sc.MatrixXd, (3, 3)]):
    return sc.triu(M), sc.triu(M, 1), sc.tril(M), sc.tril(M, -1)

  M = np.arange(1.0, 10.0).reshape(3, 3)
  u0, u1, l0, l1 = dense_tris(M)
  np.testing.assert_array_equal(u0, np.triu(M))
  np.testing.assert_array_equal(u1, np.triu(M, 1))
  np.testing.assert_array_equal(l0, np.tril(M))
  np.testing.assert_array_equal(l1, np.tril(M, -1))

  sp = sparse.csc_array(M)

  @sc.function
  def sparse_tris(S: sc.SparseTensor):
    return sc.triu(S), sc.triu(S, 1), sc.tril(S), sc.tril(S, -1), sc.triu(S, 5)

  su0, su1, sl0, sl1, su_empty = sparse_tris(sp)
  np.testing.assert_array_equal(su0.toarray(), np.triu(M))
  np.testing.assert_array_equal(su1.toarray(), np.triu(M, 1))
  np.testing.assert_array_equal(sl0.toarray(), np.tril(M))
  np.testing.assert_array_equal(sl1.toarray(), np.tril(M, -1))
  np.testing.assert_array_equal(su_empty.toarray(), np.zeros((3, 3)))


def test_outline_function_and_custom_derivative_refuse() -> None:
  class State(NamedTuple):
    x: sc.Expr
    s: sc.Expr

  @sc.function
  def caller(a: sc.Vector4d, b: sc.Vector4d, scale: sc.Scalar64) -> sc.Tup[sc.Vector4d, sc.Scalar64]:
    @sc.function("shared_kernel", outline=True)
    def kernel(st: State) -> State:
      # Captures outer ``scale`` automatically and shares one C procedure across both calls.
      y = (st.x * scale + st.s).sin()
      return State(y, y.sum())

    s1 = kernel(State(a, sc.const(1.0)))
    s2 = kernel(State(b + s1.x, s1.s))
    return sc.tup(s2.x, s2.s)

  # Both calls target the exact same ConcreteFunction in Expr IR and one C procedure in Program IR.
  inst = caller.instantiate()
  callees = {n.attrs["callee"] for n in inst.nodes if n.op == sc.ExprOp.CALL}
  assert len(callees) == 1
  module = render_c_module(caller, vector_width=1)
  c_calls = [n.attrs["callee"] for n in walk_program(module.program.args[-1]) if n.op == ProgramOp.CALL]
  assert len(c_calls) == 2 and len(set(c_calls)) == 1

  av, bv, sv = np.array([0.1, 0.2, 0.3, 0.4]), np.array([-0.2, 0.5, 0.1, -0.3]), np.array(2.0)
  got_x, got_s = caller(av, bv, sv)
  y1 = np.sin(av * sv + 1.0)
  y2 = np.sin((bv + y1) * sv + y1.sum())
  np.testing.assert_allclose(got_x, y2, rtol=1e-12)
  np.testing.assert_allclose(got_s, y2.sum(), rtol=1e-12)

  # Works on methods too (capturing Python state via self).
  class Multiplier:
    def __init__(self, k: float) -> None:
      self.k = k

    @sc.function("mul_method", outline=True)
    def apply(self, v: sc.Expr) -> sc.Expr:
      return (v * self.k + 1.0).cos()

  m = Multiplier(3.0)

  @sc.function
  def use_method(x: sc.Vector4d) -> sc.Vector4d:
    return m.apply(x) + m.apply(x * 2.0)

  np.testing.assert_allclose(use_method(av), np.cos(3.0 * av + 1.0) + np.cos(6.0 * av + 1.0), rtol=1e-12)

  # custom_derivative(..., refuse=True)
  @sc.function
  def f(x: sc.Vector2d) -> sc.Vector2d:
    return x * x

  refused = sc.custom_derivative(f, refuse=True)
  np.testing.assert_allclose(refused(np.array([2.0, 3.0])), [4.0, 9.0])
  xs = sc.sym("x", 2)
  with pytest.raises(NotImplementedError, match="sc.custom_derivative"):
    sc.jvp(refused(xs), xs, sc.const(np.ones(2)))
  with pytest.raises(TypeError, match="cannot be combined"):
    sc.custom_derivative(f, refuse=True, jvp=f)
