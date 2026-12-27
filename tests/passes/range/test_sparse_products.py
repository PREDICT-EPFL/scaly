"""Sparse products use stored-entry tables and one dense accumulator column."""

from typing import Annotated
import numpy as np
import pytest
from scipy import sparse

import scaly as sc
from scaly.codegen import render_c_source
from scaly.ir.program import ProgramOp, walk_program
from scaly.ir.expr import matmul
from scaly.ir.types import CanonicalPattern, dtypes
from scaly.passes.range import lower_function


def _pattern(a):
  a = sparse.coo_array(a)
  return CanonicalPattern(a.shape, tuple(map(int, a.row)), tuple(map(int, a.col)))


def _layout(pattern, layout):
  return sc.SparsityPattern(pattern.shape, pattern.rows[::-1], pattern.cols[::-1]) if layout == "coordinates" else layout


def _operands(case):
  rng = np.random.default_rng(47)
  if case == "empty_product":
    return sparse.coo_array(([2.0], ([1], [0])), shape=(4, 3)), sparse.coo_array(([3.0], ([2], [1])), shape=(3, 5))
  if case == "empty_operand":
    return sparse.coo_array((4, 3)), sparse.eye_array(3, 5, format="csc")
  if case == "empty_dimension":
    return sparse.coo_array((4, 0)), sparse.coo_array((0, 5))
  if case == "singleton":
    return sparse.coo_array([[2.0]]), sparse.coo_array([[3.0]])
  a = rng.normal(size=(6, 7)) * (rng.random((6, 7)) < 0.35)
  b = rng.normal(size=(7, 8)) * (rng.random((7, 8)) < 0.3)
  a[2] = 0
  b[:, 4] = 0
  a[0, 3] = 1
  a = sparse.coo_array(a)
  a.data[0] = 0
  return a, sparse.coo_array(b)


@pytest.mark.parametrize("case", ["rectangular", "empty_product", "empty_operand", "empty_dimension", "singleton"])
@pytest.mark.parametrize("layout", ["csc", "csr", "coordinates"])
@pytest.mark.parametrize("lowering", ["block", "scalar"])
def test_sparse_product_matches_scipy_in_declared_layout(case, layout, lowering):
  a, b = _operands(case)
  pa, pb = _pattern(a), _pattern(b)
  pc = pa.matmul(pb)
  fn = sc.Function.build(
    lambda a, b: (a @ b).with_lowering(lowering),
    (
      Annotated[sc.AnyTensor, sc.TensorType(a.shape, pattern=pa), "a", sc.Layout(_layout(pa, layout))],
      Annotated[sc.AnyTensor, sc.TensorType(b.shape, pattern=pb), "b", sc.Layout(_layout(pb, layout))],
    ),
    outputs=Annotated[sc.AnyTensor, sc.TensorType(pc.shape, pattern=pc), "c", sc.Layout(_layout(pc, layout))],
    name=f"sparse_product_{case}_{layout}_{lowering}",
  )
  actual = fn(a, b)
  assert isinstance(actual, sparse.coo_array | sparse.csr_array | sparse.csc_array)
  assert actual.nnz == pc.nnz
  np.testing.assert_allclose(actual.toarray(), (a @ b).toarray(), atol=1e-12)
  observed = {}
  lower_function(fn, observe=observed.__setitem__)
  private = [n for n in walk_program(observed["lowered"]) if n.op == ProgramOp.BUFFER and n.attrs["address_space"] == "private"]
  assert [n.attrs["shape"] for n in private] == ([(a.shape[0],)] if pc.nnz and lowering == "block" else [])


@pytest.mark.parametrize("n,degree", [(64, 5), (128, 32)])
def test_weighted_gram_tables_and_workspace_follow_fill(n, degree):
  rows = np.repeat(np.arange(2 * n), degree)
  cols = ((np.arange(2 * n)[:, None] // 2 + np.arange(degree)) % n).reshape(-1)
  g = sparse.coo_array((np.ones(len(rows)), (rows, cols)), shape=(2 * n, n))
  pg = _pattern(g)
  pw = CanonicalPattern((2 * n, 2 * n), tuple(range(2 * n)), tuple(range(2 * n)))
  fn = sc.Function.build(
    lambda g, w: (g.T @ sc.pack(w, pw) @ g).block(),
    (
      Annotated[sc.AnyTensor, sc.TensorType(g.shape, pattern=pg), "g"],
      Annotated[sc.Expr[np.ndarray], 2 * n, "w"],
    ),
    name=f"weighted_gram_{n}_{degree}",
  )
  observed = {}
  lower_function(fn, observe=observed.__setitem__)
  fill = _pattern(g.T @ g).nnz
  for program in (observed["lowered"], observed["pass:pack_workspace"]):
    buffers = [b for b in walk_program(program) if b.op == ProgramOp.BUFFER]
    tables = sum(np.prod(b.attrs["shape"]) for b in buffers if "values" in b.attrs)
    assert tables <= 6 * (2 * pg.nnz + 2 * n + fill)
    private = [b for b in buffers if b.attrs["address_space"] == "private"]
    assert max((np.prod(b.attrs["shape"]) for b in private), default=0) <= max(pg.nnz, n)
    assert sum(np.prod(b.attrs["shape"]) for b in private) <= 2 * pg.nnz + 2 * n
  w = np.linspace(0.5, 1.5, 2 * n)
  np.testing.assert_allclose(fn(g, w).toarray(), (g.T @ sparse.diags_array(w) @ g).toarray(), atol=1e-12)


def test_sparse_product_ignores_empty_logical_columns_in_tables():
  a = CanonicalPattern((10000, 13000), (1, 55, 9999), (12000, 7, 12000))
  b = CanonicalPattern((13000, 17000), (7, 12000), (16000, 3))
  fn = sc.Function.build(
    lambda a, b: (a @ b).block(),
    (
      Annotated[sc.AnyTensor, sc.TensorType(a.shape, pattern=a), "a"],
      Annotated[sc.AnyTensor, sc.TensorType(b.shape, pattern=b), "b"],
    ),
    name="wide_sparse_product",
  )
  observed = {}
  lower_function(fn, observe=observed.__setitem__)
  for program in (observed["lowered"], observed["pass:pack_workspace"]):
    buffers = [n for n in walk_program(program) if n.op == ProgramOp.BUFFER]
    assert sum(np.prod(n.attrs["shape"]) for n in buffers if "values" in n.attrs) < 50
    assert max(np.prod(n.attrs["shape"]) for n in buffers if n.attrs["address_space"] == "private") == a.shape[0]
  av = sparse.coo_array(([2.0, -3.0, 4.0], (a.rows, a.cols)), shape=a.shape)
  bv = sparse.coo_array(([5.0, 6.0], (b.rows, b.cols)), shape=b.shape)
  actual = fn(av, bv).tocsr()
  np.testing.assert_array_equal(actual.data, [12.0, -15.0, 24.0])


def test_sparse_product_skips_absent_infinite_factors_but_keeps_stored_zeros():
  pattern = CanonicalPattern((2, 2), (0, 1), (0, 1))
  fn = sc.Function.build(
    lambda a, b: (a @ b).block(),
    (
      Annotated[sc.AnyTensor, sc.TensorType(pattern.shape, pattern=pattern), "a"],
      Annotated[sc.AnyTensor, sc.TensorType(pattern.shape, pattern=pattern), "b"],
    ),
    name="sparse_inf",
  )
  np.testing.assert_array_equal(fn(np.array([1.0, 0.0]), np.array([np.inf, np.inf])).toarray(), [[np.inf, 0.0], [0.0, np.nan]])


@pytest.mark.parametrize("also_return_product", [False, True])
def test_sampled_product_handles_absent_and_repeated_entries_and_shared_products(also_return_product):
  a = sparse.coo_array([[1.0, 0.0, 2.0], [0.0, 0.0, 0.0], [0.0, 3.0, 4.0]])
  b = sparse.coo_array([[0.0, 1.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 3.0]])
  pa, pb = _pattern(a), _pattern(b)
  indices = np.array([0, 1, 7, 11, 1, 8])

  @sc.function(f"shared_sparse_product_{also_return_product}")
  def fn(a: Annotated[sc.AnyTensor, sc.TensorType(a.shape, pattern=pa)], b: Annotated[sc.AnyTensor, sc.TensorType(b.shape, pattern=pb)]):
    product = a @ b
    sample = sc.gather(product, indices).block()
    return (sample, product) if also_return_product else sample

  reference = (a @ b).toarray()
  actual = fn(a, b)
  if also_return_product:
    actual, product = actual
    np.testing.assert_array_equal(product.toarray(), reference)
  np.testing.assert_array_equal(actual, reference.ravel()[indices])


def test_explicit_sample_skips_absent_factors_but_evaluates_stored_zeros():
  a = CanonicalPattern((2, 3), (0, 1), (0, 1))
  b = CanonicalPattern((3, 2), (0, 1, 2), (0, 0, 1))
  output = CanonicalPattern((2, 2), (0, 0, 1, 1), (0, 1, 0, 1))
  fn = sc.Function.build(
    lambda a, b: matmul(a, b, sampled=output).block(),
    (
      Annotated[sc.AnyTensor, sc.TensorType(a.shape, pattern=a), "a", sc.CSR],
      Annotated[sc.AnyTensor, sc.TensorType(b.shape, pattern=b), "b", sc.CSR],
    ),
    outputs=Annotated[sc.AnyTensor, sc.TensorType(output.shape, pattern=output), "c", sc.Layout(_layout(output, "coordinates"))],
    name="sampled_structural_zero_coordinates",
  )
  actual = fn(np.array([1.0, 0.0]), np.array([2.0, np.inf, np.inf]))
  np.testing.assert_array_equal(sparse.coo_array(actual).toarray(), [[2.0, 0.0], [np.nan, 0.0]])


@pytest.mark.parametrize("lowering", ["block", "scalar"])
def test_conditioned_sampled_product_reads_conditions_in_their_own_layout(lowering):
  rng = np.random.default_rng(11)
  x, y = (
    sparse.coo_array(rng.normal(size=(4, 5)) * (rng.random((4, 5)) < 0.6)),
    sparse.coo_array(rng.normal(size=(5, 3)) * (rng.random((5, 3)) < 0.6)),
  )
  px, py = _pattern(x), _pattern(y)
  output = px.matmul(py)
  kx, ky = rng.random(px.nnz) < 0.6, rng.random(py.nnz) < 0.6

  def shuffled(pattern):
    order = rng.permutation(pattern.nnz)
    return sc.SparsityPattern(pattern.shape, tuple(np.asarray(pattern.rows)[order]), tuple(np.asarray(pattern.cols)[order]))

  def leaf(name, pattern, dtype=dtypes.float64):
    return Annotated[sc.AnyTensor, sc.TensorType(pattern.shape, dtype=dtype, pattern=pattern), name, sc.Layout(shuffled(pattern))]

  fn = sc.Function.build(
    lambda x, y, kx, ky: matmul(x, y, sampled=output, conditions=(kx, ky)).with_lowering(lowering),
    (
      leaf("x", px),
      leaf("y", py),
      leaf("kx", px, dtypes.bool_),
      leaf("ky", py, dtypes.bool_),
    ),
    outputs=leaf("p", output),
    name=f"conditioned_sampled_product_{lowering}",
  )

  def stored(pattern, data):
    return sparse.coo_array((data, (pattern.rows, pattern.cols)), shape=pattern.shape)

  # Conditioned-off entries hold inf and nan, so a misread condition shows in the result.
  xv, yv = np.where(kx, x.data, np.inf), np.where(ky, y.data, np.nan)
  expected = stored(px, np.where(kx, x.data, 0)).toarray() @ stored(py, np.where(ky, y.data, 0)).toarray()
  result = fn(stored(px, xv), stored(py, yv), stored(px, kx), stored(py, ky))
  assert isinstance(result, sparse.coo_array)
  actual = result.toarray()
  np.testing.assert_allclose(actual[output.rows, output.cols], expected[output.rows, output.cols], atol=1e-12)


@pytest.mark.parametrize("scanned", [False, True])
def test_a_small_product_of_two_sparse_matrices_follows_a_scalar_hint(scanned, isolated_cache):
  a = np.zeros((7, 12))
  a[[0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6], [0, 2, 7, 1, 3, 8, 2, 4, 7, 3, 8, 4, 9, 5, 10, 6, 11]] = np.arange(1.0, 18.0)
  kind = sc.TensorType(a.shape, pattern=_pattern(sparse.coo_array(a)))

  @sc.function
  def condensed(p: Annotated[sc.MatrixXd, (7, 7)], a: Annotated[sc.SparseTensor, kind]) -> Annotated[sc.MatrixXd, (12, 12)]:
    return (a.T @ (p @ a)).to_dense().scalar()

  @sc.function
  def step(h: Annotated[sc.MatrixXd, (12, 12)], p: Annotated[sc.MatrixXd, (7, 7)], a: Annotated[sc.SparseTensor, kind]):
    return h + condensed(p, a)

  @sc.function
  def summed(p: Annotated[sc.DenseTensor, sc.TensorType((50, 7, 7))], a: Annotated[sc.SparseTensor, kind]) -> Annotated[sc.MatrixXd, (12, 12)]:
    return sc.scan(step, sc.const(np.zeros((12, 12))), (p, sc.broadcast(a)), length=50)[0]

  fn = summed if scanned else condensed
  source = render_c_source(fn, vector_width=1)
  if scanned:  # the unhinted scan stays, and its body holds the expanded product
    source = source[source.index("< 50") : source.index("summed_abi(")]
  assert "for (long long" not in source and "%" not in source and "static const" not in source and "k[" not in source
  p = np.random.default_rng(3).normal(size=(50, 7, 7) if scanned else (7, 7))
  np.testing.assert_allclose(fn(p, sparse.coo_array(a)), a.T @ (p.sum(0) if scanned else p) @ a, rtol=1e-12)


def test_a_large_product_without_a_hint_keeps_a_loop_over_a_dense_accumulator():
  n = 1024
  tridiagonal = sparse.coo_array(sparse.diags_array([1.0, 2.0, 1.0], offsets=[-1, 0, 1], shape=(n, n)))
  kind = Annotated[sc.SparseTensor, sc.TensorType((n, n), pattern=_pattern(tridiagonal))]

  @sc.function
  def square(a: kind):
    return a @ a

  @sc.function
  def twice(a: kind):
    return 2 * square(a)

  observed = {}
  lower_function(twice, observe=observed.__setitem__)
  nodes = list(walk_program(observed["lowered"]))
  assert any(n.op == ProgramOp.FOR for n in nodes)
  assert (n,) in [b.attrs["shape"] for b in nodes if b.op == ProgramOp.BUFFER and b.attrs["address_space"] == "private"]
  dense = tridiagonal.toarray()
  np.testing.assert_allclose(twice(tridiagonal).toarray(), 2 * dense @ dense)
