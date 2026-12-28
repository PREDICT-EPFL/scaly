"""Dense products of many shapes, products inside norms, and mapped products. A size is an index into the list of its kind."""
from typing import Annotated
import numpy as np
import scaly as sc
from benchmarks.harness.case import Case, Sample

PLAIN = ((32,64,32),(64,128,64),(32,128,4),(32,128,32),(64,64,64),(128,128,128),(64,512,12),(64,512,64),(16,512,16),(1,512,64),(1,128,128),(4,128,128),(8,8,8),(16,16,16),(32,128,3),(32,64,7),(32,64,10),(96,256,24),(1,128,16),(1,24,12),(1,64,40),(2,24,24))
TRANSPOSED = ((32,64,32),(64,128,64),(32,128,4),(64,64,64),(128,128,128),(8,8,8),(16,16,16),(4,128,128),(32,128,3),(32,64,12),(30,64,30))
GRAM = ((8,16),(24,24),(64,64))
BOTH = ((16,16,16),(64,64,64))
MAPPED = ((64,12,512),(64,12,64),(64,16,64),(64,32,32),(32,8,8),(64,12,500),(64,12,496))
VECTOR = (12, 40, 128)
KINDS = {"plain": PLAIN, "transposed": TRANSPOSED, "gram": GRAM, "both": BOTH, "mapped": MAPPED, "norm": VECTOR, "symmetric": VECTOR, "residual": VECTOR}


def build(kind):
  def make(i):
    shape = KINDS[kind][i]
    if kind in ("plain", "transposed", "both"):
      m, k, n = shape
      @sc.function("dense")
      def f(A: Annotated[sc.MatrixXd, (k, m) if kind == "both" else (m, k)], B: Annotated[sc.MatrixXd, (k, n) if kind == "plain" else (n, k)]):
        return (A.T if kind == "both" else A) @ (B if kind == "plain" else B.T)
    elif kind == "gram":
      @sc.function("dense")
      def f(A: Annotated[sc.MatrixXd, shape]): return A @ A.T
    elif kind == "mapped":
      b, r, k = shape
      @sc.function
      def layer(w: Annotated[sc.MatrixXd, (r, k)], x: Annotated[sc.VectorXd, k]): return (w @ x).block()
      @sc.function("dense")
      def f(w: Annotated[sc.MatrixXd, (r, k)], X: Annotated[sc.MatrixXd, (b, k)]): return sc.vmap(layer, b)(sc.broadcast(w), X)
    else:
      @sc.function("dense")
      def f(P: Annotated[sc.MatrixXd, (shape, shape)], x: Annotated[sc.VectorXd, shape]):
        return {"norm": lambda: (P.T @ x - x).abs().max(), "symmetric": lambda: (P @ x + P.T @ x).abs().max(), "residual": lambda: (P @ x - x).abs().max()}[kind]()
    return f
  return make


def sample(kind):
  def make(i, function):
    shape, rng = KINDS[kind][i], np.random.default_rng(6)
    if kind in ("plain", "transposed", "both"):
      m, k, n = shape; args = rng.standard_normal((k, m) if kind == "both" else (m, k)), rng.standard_normal((k, n) if kind == "plain" else (n, k))
      want = (args[0].T if kind == "both" else args[0]) @ (args[1] if kind == "plain" else args[1].T)
    elif kind == "gram": args = (rng.standard_normal(shape),); want = args[0] @ args[0].T
    elif kind == "mapped": b, r, k = shape; args = rng.standard_normal((r, k)), rng.standard_normal((b, k)); want = args[1] @ args[0].T
    else:
      P, x = args = rng.standard_normal((shape, shape)), rng.standard_normal(shape)
      want = np.abs({"norm": P.T @ x - x, "symmetric": P @ x + P.T @ x, "residual": P @ x - x}[kind]).max()
    return Sample((args,), lambda _, o: np.testing.assert_allclose(np.asarray(o[0]).ravel(), np.ravel(want), atol=1e-10))
  return make


CASES = tuple(Case(f"dense_{kind}/product/scaly", tuple(range(len(shapes))), build(kind), sample(kind)) for kind, shapes in KINDS.items())
