import sys, traceback, numpy as np, scaly as sc
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from common import use_range, use_default
from scaly.ir.types import CanonicalPattern
from scipy import sparse

P = CanonicalPattern((3, 4), (0, 0, 1, 2, 2), (0, 3, 1, 1, 2))
SUB = CanonicalPattern((3, 4), (0, 2), (3, 1))
tP = sc.TensorType(P.shape, pattern=P)
tS = sc.TensorType(SUB.shape, pattern=SUB)

def dense(vals, pat):
  out = np.zeros(pat.shape); out[list(pat.rows), list(pat.cols)] = vals; return out

def arr(v):
  return v.toarray() if hasattr(v, "toarray") else np.asarray(v)

def case_sparse_subset(tag):
  @sc.function(sc.arg("c", tP), sc.arg("s", tS), outputs=sc.arg("cn", tP), name=f"sub_step_{tag}")
  def body(c, s):
    return c + s
  @sc.function(sc.arg("c0", tP), sc.arg("s", tS), name=f"sub_roll_{tag}")
  def roll(c0, s):
    return sc.to_dense(sc.scan(body, c0, (sc.broadcast(s),), length=3)[0])
  c0 = np.arange(1.0, 6.0); s = np.array([10.0, 100.0])
  return roll, (sparse.csr_array(dense(c0, P)), sparse.csr_array(dense(s, SUB))), dense(c0, P) + 3 * dense(s, SUB)

def case_dense_carry_sparse_term(tag):
  @sc.function(sc.arg("c", (3, 4)), sc.arg("s", tS), name=f"ds_step_{tag}")
  def body(c, s):
    return c + sc.to_dense(s)
  @sc.function(sc.arg("c0", (3, 4)), sc.arg("s", tS), name=f"ds_roll_{tag}")
  def roll(c0, s):
    return sc.scan(body, c0, (sc.broadcast(s),), length=3)[0]
  c0 = np.arange(12.0).reshape(3, 4); s = np.array([10.0, 100.0])
  return roll, (c0, sparse.csr_array(dense(s, SUB))), c0 + 3 * dense(s, SUB)

DIAG = CanonicalPattern((4, 4), (0, 1, 2, 3), (0, 1, 2, 3))
tD = sc.TensorType((4, 4), pattern=DIAG)

def case_matmul_term(tag):
  @sc.function(sc.arg("c", 4), sc.arg("a", tD), sc.arg("x", 4), name=f"mm_step_{tag}")
  def body(c, a, x):
    return c + a @ x
  @sc.function(sc.arg("c0", 4), sc.arg("a", tD), sc.arg("xs", (3, 4)), name=f"mm_roll_{tag}")
  def roll(c0, a, xs):
    return sc.scan(body, c0, (sc.broadcast(a), xs), length=3)[0]
  c0 = np.arange(4.0); a = np.array([1.0, 2.0, 3.0, 4.0]); xs = np.arange(12.0).reshape(3, 4) + 1
  return roll, (c0, sparse.csr_array(np.diag(a)), xs), c0 + (np.diag(a) @ xs.T).sum(axis=1)

def case_scatter_term(tag):
  it = sc.TensorType((2,), sc.dtypes.int64)
  @sc.function(sc.arg("c", 5), sc.arg("i", it), sc.arg("v", 2), name=f"sc_step_{tag}")
  def body(c, i, v):
    return c + sc.scatter(sc.const(np.zeros(5)), i, v)
  @sc.function(sc.arg("c0", 5), sc.arg("idx", sc.TensorType((3, 2), sc.dtypes.int64)), sc.arg("vs", (3, 2)), name=f"sc_roll_{tag}")
  def roll(c0, idx, vs):
    return sc.scan(body, c0, (idx, vs), length=3)[0]
  c0 = np.arange(5.0); idx = np.array([[0, 1], [1, 4], [3, 3]]); vs = np.arange(6.0).reshape(3, 2) + 1
  ref = c0.copy()
  for t in range(3):
    z = np.zeros(5); z[idx[t]] = vs[t]; ref = ref + z
  return roll, (c0, idx, vs), ref

def case_gather_term(tag):
  it = sc.TensorType((2,), sc.dtypes.int64)
  @sc.function(sc.arg("c", 2), sc.arg("i", it), sc.arg("p", 6), name=f"g_step_{tag}")
  def body(c, i, p):
    return c + sc.gather(p.sin(), i)
  @sc.function(sc.arg("c0", 2), sc.arg("idx", sc.TensorType((3, 2), sc.dtypes.int64)), sc.arg("p", 6), name=f"g_roll_{tag}")
  def roll(c0, idx, p):
    return sc.scan(body, c0, (idx, sc.broadcast(p)), length=3)[0]
  c0 = np.arange(2.0); idx = np.array([[0, 1], [1, 4], [3, 3]]); p = np.arange(6.0) * 0.3
  ref = c0.copy()
  for t in range(3):
    ref = ref + np.sin(p)[idx[t]]
  return roll, (c0, idx, p), ref

for case in (case_sparse_subset, case_dense_carry_sparse_term, case_matmul_term, case_scatter_term, case_gather_term):
  for mode, use in (("default", use_default), ("range", use_range)):
    use()
    try:
      fn, args, ref = case(mode[0])
      out = arr(fn(*args))
      print(case.__name__, mode, "OK" if np.allclose(out, ref) else f"WRONG\n got {out}\n ref {ref}")
    except Exception as exc:
      print(case.__name__, mode, "RAISED", type(exc).__name__, str(exc)[:300])
