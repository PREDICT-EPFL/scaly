"""Small kernels taken from the open issues: the 4x4 tile and Cholesky panel (74), a sparse triple product (694), one-step loops (697)."""
from typing import Annotated
import numpy as np
from scipy import sparse
import scaly as sc
from benchmarks.harness.case import Case, Sample


@sc.function
def tile_step(c, a, b):
  return (c + a.reshape((4, 1)) * b.reshape((1, 4))).scalar()


def tile(k):
  @sc.function("micro_tile")
  def f(A: Annotated[sc.MatrixXd, (4, k)], B: Annotated[sc.MatrixXd, (k, 4)]):
    return sc.scan(tile_step, sc.const(np.zeros((4, 4))), (A.T, B), length=k)[0]
  return f


def panel(n):
  @sc.function("micro_panel")
  def f(P: Annotated[sc.MatrixXd, (n, 4)]):
    L = [[sc.const(0.0)] * 4 for _ in range(n)]
    for j in range(4):
      for i in range(j, n):
        v = P[i, j] - sum(L[i][k] * L[j][k] for k in range(j))
        L[i][j] = v.sqrt() if i == j else v / L[j][j]
    return sc.stack([sc.stack(row) for row in L]).scalar()
  return f


ROWS = [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6]
COLS = [0, 2, 7, 1, 3, 8, 2, 4, 7, 3, 8, 4, 9, 5, 10, 6, 11]


def triple(hint):
  def build(n):
    pattern, _ = sc.SparsityPattern((7, 12), tuple(ROWS), tuple(COLS)).canonicalize()

    @sc.function("micro_triple")
    def f(P: Annotated[sc.MatrixXd, (7, 7)], A: Annotated[sc.SparseTensor, sc.TensorType((7, 12), pattern=pattern)]) -> Annotated[sc.MatrixXd, (12, 12)]:
      out = (A.T @ (P @ A)).to_dense()
      return out.scalar() if hint else out
    return f
  return build


def outer(n):
  @sc.function("micro_outer")
  def f(a: Annotated[sc.VectorXd, n], B: Annotated[sc.MatrixXd, (2, n)]) -> Annotated[sc.MatrixXd, (2, n)]:
    return B[:, 0:1] @ a[None, :]
  return f


def gram(n):
  @sc.function("micro_gram")
  def f(A: Annotated[sc.MatrixXd, (n, n)]) -> Annotated[sc.MatrixXd, (n, n)]:
    return A.T @ A
  return f


def _sample(kind):
  def sample(n, function):
    rng = np.random.default_rng(3)
    if kind == "tile":
      args = rng.standard_normal((4, n)), rng.standard_normal((n, 4)); want = args[0] @ args[1]
    elif kind == "panel":
      m = rng.standard_normal((n, n)); m = m @ m.T + np.eye(n); args = (m[:, :4],); want = np.linalg.cholesky(m)[:, :4]
    elif kind == "triple":
      P, v = rng.standard_normal((7, 7)), rng.standard_normal(17); A = np.zeros((7, 12)); A[ROWS, COLS] = v
      layout = function.input_spec.flatten_numerical((P, sparse.csr_array(A)), function.name)
      return Sample((tuple(layout),), lambda i, o: np.testing.assert_allclose(o[0], A.T @ (P @ A), atol=1e-12))
    elif kind == "outer":
      args = rng.standard_normal(n), rng.standard_normal((2, n)); want = args[1][:, 0:1] @ args[0][None, :]
    else:
      args = (rng.standard_normal((n, n)),); want = args[0].T @ args[0]
    return Sample((args,), lambda i, o: np.testing.assert_allclose(o[0], want, atol=1e-10))
  return sample


CASES = (
  Case("micro_tile/product/scaly", (32,), tile, _sample("tile")),
  Case("micro_panel/factor/scaly", (8,), panel, _sample("panel")),
  Case("micro_triple/product/scaly", (12,), triple(False), _sample("triple")),
  Case("micro_triple/scalar/scaly", (12,), triple(True), _sample("triple")),
  Case("micro_outer/product/scaly", (5,), outer, _sample("outer")),
  Case("micro_gram/product/scaly", (24,), gram, _sample("gram")),
)
