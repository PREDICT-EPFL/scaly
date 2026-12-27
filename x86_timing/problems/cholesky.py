"""Dense Cholesky factorization of a symmetric positive definite matrix with ``scaly.linalg.cholesky``."""

from __future__ import annotations

from typing import Annotated

import numpy as np

import scaly as sc
from benchmarks.harness.case import Case, Sample


def build(n: int) -> sc.Function:
  @sc.function("benchmark_cholesky")
  def factor(A: Annotated[sc.MatrixXd, (n, n)]):
    return sc.linalg.cholesky(A)

  return factor


def sample(n: int, function) -> Sample:
  matrix = np.random.default_rng(0).standard_normal((n, n))
  A = matrix @ matrix.T + np.eye(n)
  expected = np.linalg.cholesky(A)

  def check(index: int, outputs: tuple[np.ndarray, ...]) -> None:
    L, status = outputs
    np.testing.assert_equal(status, np.zeros((), np.int32))
    np.testing.assert_allclose(L, expected, rtol=1e-12, atol=1e-12)

  return Sample(((A,),), check)


CASES = (Case("cholesky/factor/scaly", (4, 16, 32), build, sample),)
