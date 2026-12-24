"""Small reproductions of what stood out in the generated solver.
Run: uv run --project ../../.. repro/r.py   (writes each case's C next to this file)"""
import re, tempfile
from pathlib import Path
from typing import Annotated
import numpy as np, scipy.sparse as sp, scaly as sc
from scaly.codegen import write_module
here = Path(__file__).parent
Am = np.zeros((7, 12))
for i, j in [(0,0),(0,2),(0,7),(1,1),(1,3),(1,8),(2,2),(2,7),(3,3),(3,8),(4,4),(4,9),(5,5),(5,10),(6,6),(6,11),(2,4)]: Am[i, j] = 1
q = sp.csc_array(Am); pat, _ = sc.SparsityPattern.from_csc(q.shape, q.indptr, q.indices).canonicalize()
S = sc.TensorType((7, 12), pattern=pat); SN = sc.TensorType((19, 7, 12), pattern=pat)
type P77 = Annotated[sc.MatrixXd, (7, 7)]
type K = Annotated[sc.MatrixXd, (12, 12)]
def show(name, fn):
  try:
    d = Path(tempfile.mkdtemp()); write_module(fn, d, vector_width=1); c = next(d.glob("*.c")).read_text(); (here / f"{name}.c").write_text(c)
  except Exception as e: print(f"{name:34s} {type(e).__name__}: {str(e)[:230]}"); return
  n = lambda r: len(re.findall(r, c))
  print(f"{name:34s} lines {c.count(chr(10)):4d}  for {n(r'for .long'):3d}  modulo {n(r'%'):3d}  tables {n(r'static const'):3d}  selects {n(r' [?] '):3d}  x==x {n(r'[(](\w+) == \1[)]'):2d}  multiplies {n(r' [*] '):4d}")

def full(v): return v.to_dense() if v.type.pattern is not None else v
# 1. A' (P A), 17 entries in A
@sc.function
def plain(P: P77, A: Annotated[sc.SparseTensor, S]) -> K: return full(A.T @ (P @ A))
@sc.function
def scalar(P: P77, A: Annotated[sc.SparseTensor, S]) -> K: return full(A.T @ (P @ A)).scalar()
@sc.function
def dense(P: P77, A: Annotated[sc.SparseTensor, S]) -> K: return full(A.T @ full(P @ A))
@sc.function
def dense_scalar(P: P77, A: Annotated[sc.SparseTensor, S]) -> K: return full(A.T @ full(P @ A)).scalar()
def scanned(kind):
  def body(P, A):
    n = full(A.T @ (full(P @ A) if "dense" in kind else P @ A))[:7, :7]
    return (n.scalar() if "scalar" in kind else n), P[0]
  def f(P: P77, As: Annotated[sc.SparseTensor, SN]) -> P77: return sc.scan(sc.function(body), P, (As,), length=19, reverse=True)[0]
  f.__name__ = f"scan_{kind}"; return sc.function(f)
show("1a A'(PA)", plain); show("1b A'(PA) .scalar()", scalar); show("1c A' dense(PA)", dense); show("1c A' dense(PA) .scalar()", dense_scalar)
for k in ("sparse", "sparse_scalar", "dense", "dense_scalar"): show(f"1d scan {k}", scanned(k))
def case(name, make):
  try: fn = make()
  except Exception as e: print(f"{name:34s} {type(e).__name__}: {str(e)[:260]}"); return
  show(name, fn)
type V4 = Annotated[sc.VectorXd, 4]
type XS = Annotated[sc.MatrixXd, (5, 7)]
# 2. a dense scan carry that the body returns sparse, with every entry stored
def carry():
  def f(P: P77, xs: XS) -> P77: return sc.scan(sc.function(lambda P, x: (sc.sparsify(P + x[:, None] * x[None, :]), x)), P, (xs,), length=5)[0]
  return sc.function(f)
case("2 carry dense in, sparse out", carry)
# 3. .scalar() on an input
def two():
  def f(x: V4) -> sc.Tup[V4, V4]: return x.scalar(), 2.0 * x
  return sc.function(f)
case("3a x.scalar() returned", two)
def carried():
  def f(P: P77, xs: XS) -> sc.Tup[P77, XS]:
    a, ys = sc.scan(sc.function(lambda P, x: ((P + x[:, None] * x[None, :]).scalar(), x.scalar())), P, (xs,), length=5)
    return a, ys[0]
  return sc.function(f)
case("3b in a scan body", carried)
# 4. three entries of a matrix, a product with inner dimension 1
def picks():
  def f(M: K) -> Annotated[sc.VectorXd, 3]: return 1.0 / sc.stack([M[i, i] for i in range(9, 12)])
  return sc.function(f)
case("4a stack of three entries", picks)
def one():
  def f(a: Annotated[sc.VectorXd, 5], B: Annotated[sc.MatrixXd, (2, 5)]) -> Annotated[sc.MatrixXd, (2, 5)]: return B[:, 0:1] @ a[None, :]
  return sc.function(f)
case("4b inner dimension 1", one)
# 5. a row of a joined and reshaped vector, inside a matrix-vector product
def row():
  def f(P: P77, g: Annotated[sc.VectorXd, 30]) -> Annotated[sc.VectorXd, 7]:
    G = sc.concat([g[4:30], sc.const(np.zeros(2))]).reshape((4, 7)); return P @ G[0] - G[0]
  return sc.function(f)
case("5 row of a padded reshape", row)
