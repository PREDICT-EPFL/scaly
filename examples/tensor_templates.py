"""Use one least-squares function with dense and sparse matrices of different sizes and dtypes."""

from typing import Annotated

import numpy as np
from scipy import sparse

import scaly as sc


@sc.function
def loss(A: sc.AnyTensor, x: sc.DenseTensor, b: sc.DenseTensor) -> Annotated[sc.DenseTensor, ()]:
  return sc.sumsqr(A @ x - b)


grad = sc.gradient(loss, wrt="x")
for A in (np.eye(2, dtype=np.float32), sparse.csc_array([[1.0, 0.0], [0.0, 2.0], [3.0, 0.0]])):
  x = np.arange(A.shape[1], dtype=A.dtype)
  b = np.ones(A.shape[0], dtype=A.dtype)
  residual = A @ x - b
  np.testing.assert_allclose(loss(A, x, b), residual @ residual)
  dx = grad(A, x, b)
  assert isinstance(dx, np.ndarray)
  np.testing.assert_allclose(dx, 2 * A.T @ residual)

assert len(loss.instances) == 2
