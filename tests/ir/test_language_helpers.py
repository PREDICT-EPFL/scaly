"""Tests for solver-driven language helpers: array indexing, zeros/eye/clip, empty norm_inf, IntEnum int32, tree_map, all_finite, zeros_like, triu/tril, nondifferentiable."""

from __future__ import annotations

from typing import Annotated, NamedTuple

import numpy as np
import pytest
from scipy import sparse

import scaly as sc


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


def test_tree_map_zeros_like_and_all_finite() -> None:
  class MixedState(NamedTuple):
    x: sc.Expr
    y: sc.Expr
    iters: sc.Expr
    flag: sc.Expr

  @sc.function
  def step(x: sc.Vector3d, y: sc.Vector2d, dx: sc.Vector3d, dy: sc.Vector2d, alpha: sc.Scalar64):
    p = (x, y)
    dp = (dx, dy)
    nxt = sc.tree_map(lambda a, b: a + alpha * b, p, dp)
    st = MixedState(nxt[0], nxt[1], sc.const(np.int32(3), dtype=sc.dtypes.int32), sc.const(True, dtype=sc.dtypes.bool_))
    fin = sc.all_finite(st, sc.zeros(0))
    return nxt[0], nxt[1], fin

  x, y = np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0])
  dx, dy = np.array([0.5, -1.0, 2.0]), np.array([1.0, -0.5])
  nx, ny, fin = step(x, y, dx, dy, np.array(0.5))
  np.testing.assert_allclose(nx, x + 0.5 * dx)
  np.testing.assert_allclose(ny, y + 0.5 * dy)
  assert bool(fin)

  _, _, fin_nan = step(np.array([np.nan, 0.0, 0.0]), y, dx, dy, np.array(0.5))
  assert not bool(fin_nan)

  with pytest.raises(TypeError, match="None"):
    sc.all_finite((sc.sym("a", 2), None))

  # zeros_like preserves both dense shape/dtype and sparse pattern.
  sp = sparse.csc_array(np.array([[1.0, 0.0, 2.0], [0.0, 3.0, 0.0]]))

  @sc.function
  def zero_sparse(S: sc.SparseTensor, v: sc.Vector3d):
    zs = sc.zeros_like(S)
    zv = sc.zeros_like(v)
    assert zs.type.pattern == S.type.pattern
    return zs, zv

  zs_out, zv_out = zero_sparse(sp, x)
  np.testing.assert_array_equal(zs_out.toarray(), np.zeros((2, 3)))
  np.testing.assert_array_equal(zv_out, np.zeros(3))


def test_triu_and_tril_dense_sparse_batched_and_ad() -> None:
  # Dense rectangular, batched (rank 3), extreme offsets, and zero dimensions.
  @sc.function
  def dense_tris(
    M: Annotated[sc.MatrixXd, (3, 4)],
    B: Annotated[sc.DenseTensor, sc.TensorType((2, 3, 4), sc.dtypes.float64)],
  ):
    z0 = sc.triu(sc.zeros((0, 3)))
    return sc.triu(M), sc.triu(M, 1), sc.tril(M, -1), sc.triu(M, 10), sc.tril(M, 10), sc.triu(B, 1), z0

  M = np.arange(1.0, 13.0).reshape(3, 4)
  B = np.arange(1.0, 25.0).reshape(2, 3, 4)
  u0, u1, lm1, u_hi, l_hi, b_u1, z0 = dense_tris(M, B)
  np.testing.assert_array_equal(u0, np.triu(M))
  np.testing.assert_array_equal(u1, np.triu(M, 1))
  np.testing.assert_array_equal(lm1, np.tril(M, -1))
  np.testing.assert_array_equal(u_hi, np.zeros((3, 4)))
  np.testing.assert_array_equal(l_hi, M)
  np.testing.assert_array_equal(b_u1, np.triu(B, 1))
  assert z0.shape == (0, 3)

  # Genuinely sparse rectangular matrix: verify pattern nnz shrinks structurally.
  M_sp = np.array([[1.0, 0.0, 2.0, 0.0], [3.0, 4.0, 0.0, 5.0], [0.0, 6.0, 7.0, 0.0]])
  sp = sparse.csc_array(M_sp)

  @sc.function
  def sparse_tris(S: sc.SparseTensor):
    su0, su1, sl0, sl1, su_empty = sc.triu(S), sc.triu(S, 1), sc.tril(S), sc.tril(S, -1), sc.triu(S, 5)
    assert su0.type.pattern is not None and su0.type.pattern.nnz == int(np.count_nonzero(np.triu(M_sp)))
    assert su1.type.pattern is not None and su1.type.pattern.nnz == int(np.count_nonzero(np.triu(M_sp, 1)))
    assert sl1.type.pattern is not None and sl1.type.pattern.nnz == int(np.count_nonzero(np.tril(M_sp, -1)))
    assert su_empty.type.pattern is not None and su_empty.type.pattern.nnz == 0
    return su0, su1, sl0, sl1, su_empty

  su0, su1, sl0, sl1, su_empty = sparse_tris(sp)
  np.testing.assert_array_equal(su0.toarray(), np.triu(M_sp))
  np.testing.assert_array_equal(su1.toarray(), np.triu(M_sp, 1))
  np.testing.assert_array_equal(sl0.toarray(), np.tril(M_sp))
  np.testing.assert_array_equal(sl1.toarray(), np.tril(M_sp, -1))
  np.testing.assert_array_equal(su_empty.toarray(), np.zeros((3, 4)))

  # Forward and reverse derivatives through triu/tril.
  @sc.function
  def tri_loss(A: Annotated[sc.MatrixXd, (3, 4)], W: Annotated[sc.MatrixXd, (3, 4)]) -> sc.Scalar64:
    return (sc.triu(A, 1) * W).sum() + (sc.tril(A, -1) * W).sum()

  W = np.arange(10.0, 22.0).reshape(3, 4)
  grad_A = sc.gradient(tri_loss, wrt="A")(M, W)
  expected_grad = np.triu(W, 1) + np.tril(W, -1)
  np.testing.assert_allclose(grad_A, expected_grad)
  dA = np.ones((3, 4))
  dir_val = sc.forward(tri_loss, wrt="A")(M, W, dA)
  np.testing.assert_allclose(dir_val, (expected_grad * dA).sum())


def test_nondifferentiable_and_zero_carry_scan() -> None:
  @sc.function
  def f(x: sc.Vector2d) -> sc.Vector2d:
    return x * x

  nd = sc.nondifferentiable(f)
  np.testing.assert_allclose(nd(np.array([2.0, 3.0])), [4.0, 9.0])

  xs = sc.sym("x", 2)
  X = sc.sym("X", (3, 2))
  # Forward mode, reverse mode, and mapped forward mode all refuse active derivatives with a general message.
  with pytest.raises(NotImplementedError, match=r"non-differentiable function 'f' needs sc\.custom_derivative"):
    sc.jvp(nd(xs), xs, sc.const(np.ones(2)))
  with pytest.raises(NotImplementedError, match=r"non-differentiable function 'f' needs sc\.custom_derivative"):
    sc.vjp((nd(xs),), (xs,), (sc.const(np.ones(2)),))
  with pytest.raises(NotImplementedError, match=r"non-differentiable function 'f' needs sc\.custom_derivative"):
    sc.jvp(sc.vmap(nd, 3)(X), X, sc.const(np.ones((3, 2))))
  with pytest.raises(NotImplementedError, match=r"non-differentiable function 'f' needs sc\.custom_derivative"):
    sc.vjp((sc.vmap(nd, 3)(X),), (X,), (sc.const(np.ones((3, 2))),))

  # Inactive dependency passes through cleanly.
  @sc.function
  def uses_inactive(a: sc.Vector2d, b: sc.Vector2d) -> sc.Scalar64:
    return sc.dot(nd(a), b)

  np.testing.assert_allclose(sc.gradient(uses_inactive, wrt="b")(np.array([2.0, 3.0]), np.array([1.0, 1.0])), [4.0, 9.0])

  # Replacing with an explicit custom_derivative rule works.
  @sc.function
  def f_jvp(x: sc.Vector2d, dx: sc.Vector2d) -> sc.Vector2d:
    return 2.0 * x * dx

  restored = sc.custom_derivative(nd, jvp=f_jvp)
  np.testing.assert_allclose(sc.forward(restored)(np.array([2.0, 3.0]), np.array([1.0, 1.0])), [4.0, 6.0])

  # Zero-carry scan with default xs=().
  @sc.function
  def squares(scale: sc.Scalar64):
    _, (ys_out,) = sc.scan(lambda i: (scale * (i.cast(sc.dtypes.float64) + 1.0) ** 2,), (), length=4, index=True)
    return ys_out

  np.testing.assert_allclose(squares(np.array(2.0)), [2.0, 8.0, 18.0, 32.0])
