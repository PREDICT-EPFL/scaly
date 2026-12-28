"""Dense matrix products ``A @ B`` and ``A @ B.T``, with a wide and with a narrow result."""

from __future__ import annotations

from functools import partial
from typing import Annotated

import numpy as np

import scaly as sc
from benchmarks.harness.case import Case, Sample


def build(columns: int, *, rows: int, terms: int, transposed: bool) -> sc.Function:
  """A product whose result has ``columns`` columns and ``rows * columns`` rows, from sums of ``terms * columns`` terms."""
  a_shape, b_shape = (rows * columns, terms * columns), (columns, terms * columns) if transposed else (terms * columns, columns)

  @sc.function("benchmark_product")
  def product(A: Annotated[sc.MatrixXd, a_shape], B: Annotated[sc.MatrixXd, b_shape]):
    return A @ (B.T if transposed else B)

  return product


def sample(columns: int, function, *, rows: int, terms: int, transposed: bool) -> Sample:
  rng = np.random.default_rng(0)
  A, B = rng.standard_normal((rows * columns, terms * columns)), rng.standard_normal((terms * columns, columns))
  expected = A @ B

  def check(index: int, outputs: tuple[np.ndarray, ...]) -> None:
    np.testing.assert_allclose(outputs[0], expected, rtol=1e-12, atol=1e-12)

  return Sample(((A, np.ascontiguousarray(B.T) if transposed else B),), check)


def _case(kernel: str, sizes: tuple[int, ...], **shape) -> Case:
  return Case(f"product/{kernel}/scaly", sizes, partial(build, **shape), partial(sample, **shape))


CASES = (
  _case("plain", (32, 64), rows=1, terms=2, transposed=False),
  _case("transposed", (32, 64), rows=1, terms=2, transposed=True),
  _case("narrow", (4,), rows=8, terms=32, transposed=False),
  _case("narrow_transposed", (4,), rows=8, terms=32, transposed=True),
)
