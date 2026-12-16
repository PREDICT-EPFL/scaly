"""Sparse iteration plans visit stored coordinates and preserve ordered reductions."""

from typing import Annotated
from scaly.ir.expr import _scatter_zero

import numpy as np
import pytest
from scipy import sparse

import scaly as sc
from scaly.ir.program import ProgramOp, walk_program
from scaly.ir.types import CanonicalPattern
from scaly.passes.range import lower_function, main_proc
from scaly.function.model import as_concrete


def _pattern(array):
  coo = sparse.coo_array(array)
  return CanonicalPattern(coo.shape, tuple(map(int, coo.row)), tuple(map(int, coo.col)))


def _lowered(fn):
  seen = {}
  lower_function(fn, observe=seen.__setitem__)
  return seen["lowered"]


@pytest.mark.parametrize("operation", ["transpose", "slice", "reshape", "concat", "stack", "gather", "scatter"])
@pytest.mark.parametrize("lowering", ["block", "scalar"])
def test_sparse_movement_maps_match_numpy(operation, lowering):
  source = sparse.coo_array(([2.0, 0.0, -3.0, 4.0], ([0, 1, 2, 2], [3, 0, 1, 3])), shape=(3, 4))
  pattern = _pattern(source)
  indices = np.array([[11, 0, 3], [8, 9, 4]])
  scatter_indices = np.array([0, 1, 2, 3, 4, 4, 5, 6, 7, 7, 8, 8])

  def body(x):
    if operation == "transpose":
      return x.T
    if operation == "slice":
      return x[::-1, ::2]
    if operation == "reshape":
      return x.reshape((2, 6))
    if operation == "concat":
      return sc.concat((x, -x), axis=1)
    if operation == "stack":
      return sc.stack((x, -x))
    if operation == "gather":
      return sc.gather(x, indices)
    return _scatter_zero(x, scatter_indices, (3, 3))

  fn = sc.Function.build(
    lambda x: body(x).with_lowering(lowering),
    (Annotated[sc.AnyTensor, sc.TensorType(pattern.shape, pattern=pattern), "x", sc.CSC],),
    name=f"sparse_{operation}_{lowering}",
  )
  dense = source.toarray()
  if operation == "scatter":
    reference = np.zeros(9)
    np.add.at(reference, scatter_indices, dense.reshape(-1))
    reference = reference.reshape(3, 3)
  else:
    reference = {
      "transpose": lambda: dense.T,
      "slice": lambda: dense[::-1, ::2],
      "reshape": lambda: dense.reshape(2, 6),
      "concat": lambda: np.concatenate((dense, -dense), axis=1),
      "stack": lambda: np.stack((dense, -dense)),
      "gather": lambda: dense.reshape(-1)[indices],
    }[operation]()
  result = fn(source)
  assert isinstance(result, sparse.sparray)
  np.testing.assert_array_equal(result.toarray(), reference)
  buffers = [n for n in walk_program(_lowered(fn)) if n.op == ProgramOp.BUFFER and n.attrs["address_space"] == "private"]
  assert all(np.prod(n.attrs["shape"]) <= 2 * source.nnz for n in buffers)


@pytest.mark.parametrize("left", [True, False])
@pytest.mark.parametrize("vector", [True, False])
def test_mixed_product_uses_loaded_bounds_and_linear_tables(left, vector):
  n = 41
  source = sparse.diags_array([list(np.arange(1.0, n)), list(np.arange(2.0, n + 2))], offsets=[-1, 0], shape=(n, n), format="csc")
  pattern = _pattern(source)
  dense_shape = (n,) if vector else ((n, 7) if left else (7, n))
  fn = sc.Function.build(
    lambda a, b: (a @ b if left else b @ a).block(),
    (
      Annotated[sc.AnyTensor, sc.TensorType(pattern.shape, pattern=pattern), "a", sc.CSC],
      Annotated[sc.Expr[np.ndarray], dense_shape, "b"],
    ),
    name=f"mixed_{left}_{vector}",
  )
  values = np.random.default_rng(46).normal(size=dense_shape)
  result = fn(source, values)
  reference = source @ values if left else values @ source
  assert isinstance(reference, np.ndarray)
  np.testing.assert_allclose(result.toarray() if sparse.issparse(result) else result, reference, atol=1e-12)
  program = _lowered(fn)
  loaded = [n for n in walk_program(program) if n.op == ProgramOp.RANGE and any(a.op == ProgramOp.LOAD for a in n.args[:2])]
  assert loaded
  tables = [n for n in walk_program(program) if n.op == ProgramOp.BUFFER and "values" in n.attrs]
  assert sum(np.prod(n.attrs["shape"]) for n in tables) <= 8 * (source.nnz + n)


def test_compact_output_writes_its_declared_layout_without_permutation_copy():
  pattern = CanonicalPattern((4, 5), (0, 1, 3, 3), (4, 0, 1, 4))
  leaf = Annotated[sc.AnyTensor, sc.TensorType(pattern.shape, pattern=pattern), "x", sc.CSC]
  fn = sc.Function.build(
    lambda x: x.sin().block(),
    (leaf,),
    outputs=Annotated[sc.AnyTensor, sc.TensorType(pattern.shape, pattern=pattern), "yx", sc.CSC],
    name="direct_sparse_layout",
  )
  program = _lowered(fn)
  assert not any(n.op == ProgramOp.BUFFER and n.attrs["address_space"] == "private" for n in walk_program(program))
  actual = sparse.coo_array(([0.2, -0.5, 1.2, 2.3], (pattern.rows, pattern.cols)), shape=pattern.shape)
  result = fn(actual)
  assert isinstance(result, sparse.sparray)
  np.testing.assert_allclose(sparse.coo_array(result).toarray(), np.sin(actual.toarray()))


@pytest.mark.parametrize("left", [True, False])
def test_structural_zero_products_skip_infinite_factors(left):
  pattern = CanonicalPattern((2, 2), (0, 1), (0, 1))
  fn = sc.Function.build(
    lambda a, x: (a @ x if left else x @ a).block(),
    (
      Annotated[sc.AnyTensor, sc.TensorType(pattern.shape, pattern=pattern), "a"],
      Annotated[sc.Vector2d, "x"],
    ),
    name=f"structural_inf_{left}",
  )
  a = sparse.eye_array(2, format="csc")
  np.testing.assert_array_equal(fn(a, np.array([np.inf, 3.0])), [np.inf, 3.0])


@pytest.mark.parametrize("form", ["dense", "affine", "table"])
def test_each_map_region_form_matches_numpy(form):
  indices = {
    "dense": np.arange(13),
    "affine": np.arange(12, -1, -1),
    "table": np.array([4, 7, 0, 1, 11, 6, 10, 8, 2, 12, 3, 9, 5]),
  }[form]
  pattern = CanonicalPattern((13, 17), tuple(range(13)), tuple(i * 5 % 17 for i in range(13)))
  logical = np.asarray(pattern.rows) * 17 + pattern.cols
  fn = sc.Function.build(
    lambda x: sc.gather(x, logical[indices]).block(),
    (Annotated[sc.AnyTensor, sc.TensorType(pattern.shape, pattern=pattern), "x", sc.CSR],),
    name=f"region_{form}",
  )
  values = np.random.default_rng(46).normal(size=13)
  np.testing.assert_array_equal(fn(values), values[indices])
  program = _lowered(fn)
  tables = [n for n in walk_program(program) if n.op == ProgramOp.BUFFER and "values" in n.attrs]
  assert bool(tables) == (form == "table")
  loops = [n for n in walk_program(program) if n.op == ProgramOp.FOR]
  assert loops


@pytest.mark.parametrize("operation", ["gather", "scatter", "stack", "concat"])
def test_sparse_zero_movement_keeps_its_stored_type(operation):
  pattern = CanonicalPattern((2, 2), (0, 1), (0, 1))

  def body(x):
    zero = x * 0
    return {
      "gather": lambda: sc.gather(zero, [[0, 1], [2, 3]]),
      "scatter": lambda: _scatter_zero(zero, [0, 1, 2, 3], (2, 2)),
      "stack": lambda: sc.stack((zero, zero)),
      "concat": lambda: sc.concat((zero, zero)),
    }[operation]().block()

  fn = sc.Function.build(body, (Annotated[sc.AnyTensor, sc.TensorType(pattern.shape, pattern=pattern), "x"],), name=f"sparse_zero_{operation}")
  result = fn(sparse.eye_array(2, format="csc"))
  assert isinstance(result, sparse.sparray)
  np.testing.assert_array_equal(sparse.coo_array(result).data, 0)


def test_sparse_slice_of_stack_keeps_its_stored_type():
  pattern = CanonicalPattern((2, 2), (0, 1), (0, 1))
  fn = sc.Function.build(
    lambda x: sc.stack((x, -x))[:, 0, :].block(),
    (Annotated[sc.AnyTensor, sc.TensorType(pattern.shape, pattern=pattern), "x"],),
    outputs=sc.AnyTensor,
    name="sparse_slice_stack",
  )
  # The types name the COO, CSR and CSC arrays that Scaly returns; other formats such as DIA still convert.
  result = fn(sparse.eye_array(2))  # ty: ignore[no-matching-overload]
  assert isinstance(result, sparse.sparray)
  np.testing.assert_array_equal(sparse.coo_array(result).toarray(), [[1, 0], [-1, 0]])


@pytest.mark.parametrize("operation", ["reshape", "transpose"])
def test_sparse_identity_preserves_empty_batch_pattern(operation):
  pattern = CanonicalPattern((2, 2), (0, 1), (0, 1))
  fn = sc.Function.build(
    lambda x: (x.reshape(x.shape) if operation == "reshape" else x.transpose((0, 1, 2))).block(),
    (Annotated[sc.AnyTensor, sc.TensorType((0, 2, 2), pattern=pattern), "x"],),
    name=f"sparse_empty_{operation}",
  )
  assert as_concrete(fn).outputs[0].type.pattern is pattern
  result = fn(np.empty((0, 2)))
  assert isinstance(result, sparse.sparray)
  assert result.shape == (0, 2, 2) and result.nnz == 0


@pytest.mark.parametrize("left", [True, False])
@pytest.mark.parametrize("vector", [True, False])
def test_sparse_scalar_hint_expands_mixed_products(left, vector):
  pattern = CanonicalPattern((6, 5), (0, 0, 1, 2, 3, 3, 5, 5), (0, 4, 2, 2, 1, 3, 0, 2))
  shape = ((5,) if left else (6,)) if vector else ((5, 3) if left else (3, 6))
  fn = sc.Function.build(
    lambda a, b: ((a.sin() @ b if left else b @ a.sin()) * 2).with_lowering("scalar"),
    (
      Annotated[sc.AnyTensor, sc.TensorType(pattern.shape, pattern=pattern), "a", sc.CSC],
      Annotated[sc.Expr[np.ndarray], shape, "b"],
    ),
    name=f"sparse_scalar_{left}_{vector}",
  )
  proc = lower_function(fn).args[0]
  assert proc.attrs.get("scalarized")
  assert not any(n.op == ProgramOp.FOR or n.op == ProgramOp.BUFFER and "values" in n.attrs for n in walk_program(proc))
  data = np.linspace(-0.5, 0.8, pattern.nnz)
  a = sparse.coo_array((data, (pattern.rows, pattern.cols)), shape=pattern.shape)
  b = np.random.default_rng(46).normal(size=shape)
  actual = fn(a, b)
  transformed = np.sin(a.toarray())
  np.testing.assert_allclose(
    sparse.coo_array(actual).toarray() if sparse.issparse(actual) else actual, 2 * (transformed @ b if left else b @ transformed), atol=1e-12
  )


@pytest.mark.parametrize("n", [4, 128])
def test_sparse_mapped_stage_expands_small_default_product(n):
  random = np.random.default_rng(46)
  pattern = (
    CanonicalPattern((4, 4), (0, 0, 1, 2, 3, 3), (0, 3, 1, 2, 0, 2))
    if n == 4
    else CanonicalPattern(
      (n, n), tuple(map(int, np.repeat(np.arange(n), 8))), tuple(map(int, np.concatenate([random.choice(n, 8, replace=False) for _ in range(n)])))
    )
  )
  leaf = Annotated[sc.AnyTensor, sc.TensorType(pattern.shape, pattern=pattern), "a", sc.CSC]
  stage = sc.Function.build(
    lambda a, x: (a @ x).sin() + x,
    (
      leaf,
      Annotated[sc.Expr[np.ndarray], n, "x"],
    ),
    name="sparse_scalar_stage",
  )
  fn = sc.Function.build(
    lambda a, xs: sc.vmap(stage, 10)(sc.broadcast(a), xs),
    (
      leaf,
      Annotated[sc.Expr[np.ndarray], (10, n), "xs"],
    ),
    name="sparse_scalar_map",
  )
  root = main_proc(_lowered(fn))
  (stage_loop,) = [n for n in root.args if n.op == ProgramOp.FOR and n.args[0].attrs.get("mapped")]
  tables = {n.attrs["name"] for n in root.args if n.op == ProgramOp.BUFFER and "values" in n.attrs}
  assert not any(
    n.op == ProgramOp.FOR or n.op == ProgramOp.LOAD and n.args[0].attrs["buffer"] in tables
    for stmt in stage_loop.args[1:]
    for n in walk_program(stmt)
  )
  a = sparse.coo_array((random.normal(size=pattern.nnz), (pattern.rows, pattern.cols)), shape=pattern.shape)
  xs = random.normal(size=(10, n))
  np.testing.assert_allclose(np.asarray(fn(a, xs)), np.sin((a @ xs.T).T) + xs, atol=1e-12)


@pytest.mark.parametrize("source_layout", ["csc", "csr"])
def test_sparse_map_orders_writes_to_avoid_duplicate_layout_tables(source_layout):
  rows, cols = np.nonzero(np.random.default_rng(3).random((7, 9)) < 0.3)
  pattern = CanonicalPattern((7, 9), tuple(map(int, rows)), tuple(map(int, cols)))
  type_ = sc.TensorType(pattern.shape, pattern=pattern)
  fn = sc.Function.build(
    lambda x: x.sin().block(),
    (Annotated[sc.AnyTensor, type_, "x", sc.Layout(source_layout)],),
    outputs=Annotated[sc.AnyTensor, type_, "y", sc.CSC],
    name=f"sparse_contiguous_{source_layout}",
  )
  tables = [n for n in walk_program(_lowered(fn)) if n.op == ProgramOp.BUFFER and "values" in n.attrs]
  assert len(tables) == (0 if source_layout == "csc" else 1)
  a = sparse.coo_array((np.linspace(-0.5, 0.8, pattern.nnz), (rows, cols)), shape=pattern.shape)
  np.testing.assert_allclose(sparse.coo_array(fn(a)).toarray(), np.sin(a.toarray()), atol=1e-12)


def test_sparse_scatter_folds_output_layout_into_destination_table():
  pattern = CanonicalPattern((4, 5), (0, 0, 1, 1, 2, 3), (0, 3, 0, 3, 4, 4))
  indices = np.arange(20)
  indices[[0, 3, 5, 8, 14, 19]] = [8, 0, 12, 3, 19, 8]
  fn = sc.Function.build(
    lambda x: _scatter_zero(x, indices, pattern.shape).block(),
    (Annotated[sc.AnyTensor, sc.TensorType(pattern.shape, pattern=pattern), "x", sc.CSR],),
    name="sparse_scatter_layout",
  )
  tables = [n for n in walk_program(_lowered(fn)) if n.op == ProgramOp.BUFFER and "values" in n.attrs]
  assert len(tables) == 1
  a = sparse.coo_array((np.arange(1.0, 7.0), (pattern.rows, pattern.cols)), shape=pattern.shape)
  reference = np.zeros(20)
  np.add.at(reference, indices[np.asarray(pattern.rows) * 5 + pattern.cols], a.data)
  np.testing.assert_array_equal(sparse.coo_array(fn(a)).toarray(), reference.reshape(pattern.shape))


@pytest.mark.parametrize("lowering", ["scalar", "block"])
def test_elementwise_structural_zeros_skip_infinity_and_runtime_stored_zeros_do_not(lowering):
  pattern = CanonicalPattern((2, 2), (0, 1), (0, 1))
  fn = sc.Function.build(
    lambda a, b: (a * b).with_lowering(lowering),
    (
      Annotated[sc.AnyTensor, sc.TensorType(pattern.shape, pattern=pattern), "a", sc.CSR],
      Annotated[sc.Expr[np.ndarray], pattern.shape, "b"],
    ),
    name=f"stored_zero_inf_{lowering}",
  )
  a = sparse.coo_array(([1.0, 0.0], (pattern.rows, pattern.cols)), shape=pattern.shape)
  actual = sparse.coo_array(fn(a, np.full((2, 2), np.inf))).toarray()
  np.testing.assert_array_equal(actual, [[np.inf, 0], [0, np.nan]])


@pytest.mark.parametrize("operation", ["identity", "values"])
@pytest.mark.parametrize("layout", ["csr", "csc", "coordinates"])
def test_sparse_boundary_copy_writes_directly_without_private_values(operation, layout):
  pattern = CanonicalPattern((4, 5), (0, 1, 3, 3), (4, 0, 1, 4))
  source_layout = sc.SparsityPattern(pattern.shape, (3, 0, 3, 1), (4, 4, 1, 0)) if layout == "coordinates" else layout
  leaf = Annotated[sc.AnyTensor, sc.TensorType(pattern.shape, pattern=pattern), "x", sc.Layout(source_layout)]
  output = (
    Annotated[sc.Expr[np.ndarray], pattern.nnz, "y"]
    if operation == "values"
    else Annotated[sc.AnyTensor, sc.TensorType(pattern.shape, pattern=pattern), "y", sc.CSC]
  )
  fn = sc.Function.build(lambda x: sc.values(x) if operation == "values" else x, (leaf,), outputs=output, name=f"direct_{operation}_{layout}")
  program = _lowered(fn)
  assert not any(n.op == ProgramOp.BUFFER and n.attrs["address_space"] == "private" for n in walk_program(program))
  data = np.array([0.2, -0.5, 1.2, 2.3])
  source = sparse.coo_array((data, (pattern.rows, pattern.cols)), shape=pattern.shape)
  actual = fn(source)
  if operation == "values":
    np.testing.assert_array_equal(actual, data)
  else:
    np.testing.assert_array_equal(sparse.coo_array(actual).toarray(), source.toarray())


def test_batched_shared_sparse_output_copies_between_declared_layouts():
  pattern = CanonicalPattern((4, 5), (0, 1, 3, 3), (4, 0, 1, 4))
  type_ = sc.TensorType((2, *pattern.shape), pattern=pattern)
  outputs = sc.Tup.of(Annotated[sc.AnyTensor, type_, "y", sc.CSC], Annotated[sc.AnyTensor, type_, "z", sc.CSR])

  def body(x):
    y = -x
    return y, y

  fn = sc.Function.build(body, (Annotated[sc.AnyTensor, type_, "x", sc.CSC],), outputs=outputs, name="direct_shared_batched")
  assert not any(n.op == ProgramOp.BUFFER and n.attrs["address_space"] == "private" for n in walk_program(_lowered(fn)))
  # SciPy's coordinate-tuple overload does not cover batched coordinates.
  source = sparse.coo_array[np.float64](  # ty: ignore[no-matching-overload]
    (np.arange(8.0), (np.repeat(np.arange(2), 4), np.tile(pattern.rows, 2), np.tile(pattern.cols, 2))), shape=type_.shape
  )
  for actual in fn(source):
    assert isinstance(actual, sparse.sparray)
    np.testing.assert_array_equal(sparse.coo_array(actual).toarray(), -source.toarray())
