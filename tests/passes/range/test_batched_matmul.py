"""NumPy matrix products across vector, broadcast and empty batch shapes."""

from typing import Annotated

import numpy as np
import pytest

import scaly as sc
from tests.matmul_cases import SHAPES


@pytest.mark.parametrize("shapes", SHAPES)
def test_numpy(shapes):
  a, b = shapes

  @sc.function
  def f(inputs: sc.Tup[Annotated[sc.Expr[np.ndarray], a], Annotated[sc.Expr[np.ndarray], b]]) -> sc.Expr[np.ndarray]:
    x, y = inputs
    return sc.matmul(x, y).with_lowering("scalar")

  rng = np.random.default_rng(67)
  x, y = rng.normal(size=a), rng.normal(size=b)
  np.testing.assert_allclose(f((x, y)), np.matmul(x, y), atol=1e-12, rtol=1e-12)


def test_reference_summation_order():
  @sc.function
  def f(
    a: Annotated[sc.DenseTensor, sc.TensorType((2, 2, 4))], b: Annotated[sc.DenseTensor, sc.TensorType((1, 4, 5))]
  ) -> Annotated[sc.AnyTensor, "out"]:
    return (a @ b).with_lowering("scalar")

  a = np.tile(np.array([1e16, 1, -1e16, 2.0]), (2, 2, 1))
  b = np.ones((1, 4, 5))
  b[..., 1, :] = 2
  expected = np.zeros((2, 2, 5))
  for k in range(4):
    expected += a[..., k, None] * b[..., k, :]
  np.testing.assert_array_equal(f(a, b), expected)
