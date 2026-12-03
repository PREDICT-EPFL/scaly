import sys, numpy as np, scaly as sc
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from common import use_range, use_default
from scaly.ir.types import CanonicalPattern

UP = CanonicalPattern((4, 4), (0, 0, 1, 2, 3), (0, 3, 1, 2, 3))
A = sc.TensorType((5, 4, 4), pattern=UP)
rng = np.random.default_rng(0)
av = rng.normal(size=(5, UP.nnz)); v = np.arange(4.0) + 1
dense = np.zeros((5, 4, 4)); dense[:, UP.rows, UP.cols] = av

@sc.function(sc.arg("a", A, layout="csr"), sc.arg("v", 4), outputs=sc.arg("y", 20), name="bsm")
def f(a, v):
  return (a @ v).ravel()

@sc.function(sc.arg("a", A, layout="csr"), sc.arg("v", 4), outputs=sc.arg("s", ()), name="bsm_sum")
def g(a, v):
  return ((a @ v) ** 2).sum()

use_range()
ref_jv = dense.reshape(20, 4)
ref_ja = np.zeros((20, 80))
for b in range(5):
  for k, (r, c) in enumerate(zip(UP.rows, UP.cols)):
    ref_ja[b * 4 + r, b * 16 + r * 4 + c] = v[c]
for label, call, ref in (
  ("jacobian y/v", lambda: sc.jacobian(f, "y", "v")(av, v), ref_jv),
  ("sparse_jacobian y/v", lambda: sc.sparse_jacobian(f, "y", "v")(av, v), ref_jv),
  ("jacobian y/a", lambda: sc.jacobian(f, "y", "a")(av, v), ref_ja),
  ("sparse_jacobian y/a", lambda: sc.sparse_jacobian(f, "y", "a")(av, v), ref_ja),
  ("gradient s/v", lambda: sc.gradient(g, "s", "v")(av, v), 2 * np.einsum("bij,bi->j", dense, dense @ v)),
  ("hessian s/v", lambda: sc.hessian(g, "s", "v")(av, v), 2 * np.einsum("bij,bik->jk", dense, dense)),
  ("sparse_hessian s/v", lambda: sc.sparse_hessian(g, "s", "v")(av, v), 2 * np.einsum("bij,bik->jk", dense, dense)),
):
  try:
    out = call()
    out = out.toarray() if hasattr(out, "toarray") else np.asarray(out)
    ok = out.size == np.asarray(ref).size and np.allclose(out.reshape(np.asarray(ref).shape), ref)
    print(label, "->", out.shape, "OK" if ok else f"WRONG\n{out}\nref\n{ref}")
  except Exception as exc:
    print(label, "RAISED", type(exc).__name__, str(exc)[:300])
