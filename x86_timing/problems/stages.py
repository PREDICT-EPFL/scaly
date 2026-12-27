"""Mapped stage models with four obstacles, and dense products with a transposed operand."""
from typing import Annotated
import numpy as np
import scaly as sc
from benchmarks.harness.case import Case, Sample

M = 4


def stage_function(kind):
  @sc.function
  def stage(x: Annotated[sc.VectorXd, 4], u: Annotated[sc.VectorXd, 2], P: Annotated[sc.MatrixXd, (M, 2)], Q: Annotated[sc.MatrixXd, (M, 2)]):
    d = x[:2][None, :] - P
    if kind == "distances":
      h = (d * d).sum(axis=1).sqrt()
    else:
      R = Q[:, :, None] * Q[:, None, :]
      h = (d * (R @ d[:, :, None])[:, :, 0]).sum(axis=1)
    return sc.concat([h, x * x[2].cos() + u.sum()])
  return stage


def build(kind, sparse):
  def make(n):
    s = stage_function(kind)

    @sc.function
    def host(X: Annotated[sc.MatrixXd, (n, 4)], U: Annotated[sc.MatrixXd, (n, 2)], P: Annotated[sc.MatrixXd, (M, 2)], Q: Annotated[sc.MatrixXd, (M, 2)]):
      return sc.vmap(s, n)(X, U, sc.broadcast(P), sc.broadcast(Q)).ravel()
    return host.factory(f"{kind}_spjac", ["X", "U", "P", "Q"], [sc.factory.SpJac("host", "X")]) if sparse else host
  return make


def value(kind, X, U, P, Q):
  d = X[:, None, :2] - P[None]
  h = np.sqrt((d * d).sum(-1)) if kind == "distances" else (d * Q[None]).sum(-1) ** 2
  return np.concatenate([h, X * np.cos(X[:, 2:3]) + U.sum(1, keepdims=True)], axis=1).ravel()


def sample(kind, sparse):
  def make(n, function):
    rng = np.random.default_rng(5)
    X, U, P, Q = rng.standard_normal((n, 4)), rng.standard_normal((n, 2)), 3 + rng.standard_normal((M, 2)), rng.standard_normal((M, 2))

    def check(index, outputs):
      if not sparse:
        np.testing.assert_allclose(outputs[0], value(kind, X, U, P, Q), rtol=1e-11)
        return
      # Each row of the Jacobian sums to the derivative along a direction of ones, which needs no knowledge of the entry order
      # beyond the total, so compare the total of the entries and the total of their squares with central differences.
      full = np.stack([(value(kind, X + e, U, P, Q) - value(kind, X - e, U, P, Q)) / 2e-6 for e in (1e-6 * np.eye(4 * n)).reshape(4 * n, n, 4)], axis=1)
      got = np.asarray(outputs[0]).ravel()
      np.testing.assert_allclose([got.sum(), (got * got).sum()], [full.sum(), (full * full).sum()], rtol=1e-6)
    return Sample(((X, U, P, Q),), check)
  return make


SHAPES = {1: (32, 64, 32), 2: (64, 128, 64), 3: (32, 128, 4)}


def product(transposed):
  def make(i):
    m, k, n = SHAPES[i]

    @sc.function
    def product(A: Annotated[sc.MatrixXd, (m, k)], B: Annotated[sc.MatrixXd, (n, k) if transposed else (k, n)]):
      return A @ (B.T if transposed else B)
    return product
  return make


def product_sample(transposed):
  def make(i, function):
    m, k, n = SHAPES[i]
    rng = np.random.default_rng(6)
    A, B = rng.standard_normal((m, k)), rng.standard_normal((n, k) if transposed else (k, n))
    return Sample(((A, B),), lambda _, o: np.testing.assert_allclose(o[0], A @ (B.T if transposed else B), atol=1e-11))
  return make


CASES = (
  *(Case(f"stages_{kind}/{'jac' if sparse else 'value'}/scaly", (20,), build(kind, sparse), sample(kind, sparse))
    for kind in ("distances", "ellipsoids") for sparse in (False, True)),
  Case("product/plain/scaly", (1, 2, 3), product(False), product_sample(False)),
  Case("product/transposed/scaly", (1, 2, 3), product(True), product_sample(True)),
)
