"""Compare batched sparse pushforwards and pullbacks with NumPy."""

import numpy as np

import scaly as sc
import scaly.codegen.aot as aot
import scaly.codegen.jit as jit
from scaly.ir.types import CanonicalPattern
from scaly.passes.range import lower_function_range

aot.lower_function = lambda fn, **kwargs: lower_function_range(fn)
jit._index_key = lambda *args: None
rng = np.random.default_rng(559)


def array(t):
  value = rng.normal(size=t.storage_shape)
  dense = value
  if t.pattern is not None:
    dense = np.zeros(t.shape)
    dense[..., t.pattern.rows, t.pattern.cols] = value
  return value, dense


def unbroadcast(value, shape):
  while value.ndim > len(shape):
    value = value.sum(axis=0)
  for axis, n in enumerate(shape):
    if n == 1 and value.shape[axis] != 1:
      value = value.sum(axis=axis, keepdims=True)
  return value.reshape(shape)


def check(name, ta, tb):
  given_a, a = array(ta)
  given_b, b = array(tb)
  given_da, da = array(ta)
  given_db, db = array(tb)
  w = rng.normal(size=(a @ b).shape)
  leaves = [
    sc.arg(n, t, layout="csr") if t.pattern is not None else sc.arg(n, t)
    for n, t in zip(("a", "b", "da", "db", "w"), (ta, tb, ta, tb, sc.TensorType(w.shape)))
  ]

  @sc.function(*leaves, name="derivative_" + name)
  def fn(a, b, da, db, w):
    product = a @ b
    ga, gb = sc.vjp([product], [a, b], [w])
    return sc.to_dense(sc.jvp(product, a, da)), sc.to_dense(sc.jvp(product, b, db)), sc.values(ga), sc.values(gb)

  dfa, dfb, ga, gb = (np.asarray(v) for v in fn(given_a, given_b, given_da, given_db, w))
  np.testing.assert_allclose(dfa, da @ b, atol=1e-12)
  np.testing.assert_allclose(dfb, a @ db, atol=1e-12)
  aa = a.reshape((1, *a.shape)) if a.ndim == 1 else a
  bb = b.reshape((*b.shape, 1)) if b.ndim == 1 else b
  cc = w.reshape((*np.broadcast_shapes(aa.shape[:-2], bb.shape[:-2]), aa.shape[-2], bb.shape[-1]))
  expected_a = unbroadcast(cc @ bb.swapaxes(-1, -2), aa.shape).reshape(a.shape)
  expected_b = unbroadcast(aa.swapaxes(-1, -2) @ cc, bb.shape).reshape(b.shape)
  for actual, expected, t in ((ga, expected_a, ta), (gb, expected_b, tb)):
    if t.pattern is not None:
      expected = expected[..., t.pattern.rows, t.pattern.cols]
    np.testing.assert_allclose(actual, expected, atol=1e-12)
  print(name, "passed", flush=True)


pa = CanonicalPattern((3, 4), (0, 0, 2, 2), (0, 3, 1, 3))
pb = CanonicalPattern((4, 2), (0, 1, 3, 3), (1, 0, 0, 1))
sp = lambda batch, p: sc.TensorType((*batch, *p.shape), pattern=p)
de = lambda shape: sc.TensorType(shape)
for name, a, b in (
  ("left_matrix", sp((2,), pa), de((2, 4, 2))),
  ("left_vector", sp((2,), pa), de((4,))),
  ("right_matrix", de((2, 3, 4)), sp((2,), pb)),
  ("right_vector", de((4,)), sp((2,), pb)),
  ("both_sparse", sp((2,), pa), sp((2,), pb)),
  ("broadcast_left", sp((2, 1), pa), de((3, 4, 2))),
  ("broadcast_right", de((2, 1, 3, 4)), sp((3,), pb)),
  ("broadcast_sparse", sp((), pa), sp((2,), pb)),
  ("empty_batch", sp((0,), pa), de((4, 2))),
):
  check(name, a, b)

print("all derivative cases passed")
