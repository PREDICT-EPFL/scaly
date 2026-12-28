"""Tests for solver-driven language helpers: array indexing, zeros/eye/clip, empty norm_inf, IntEnum int32."""

from __future__ import annotations

from typing import Annotated

import numpy as np
import pytest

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
