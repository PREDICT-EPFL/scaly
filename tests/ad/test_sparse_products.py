"""Sparse-sparse tangents and sampled adjoints agree with SciPy and finite differences."""

import tracemalloc
from typing import Annotated
import numpy as np
import pytest
from scipy import sparse

import scaly as sc
from scaly.ad.reverse import sweep_vjp, vjp
from scaly.ad.forward import jvp_many
from scaly.ad.derivatives import finite_difference, forward_jacobian
from scaly.function.concrete import ConcreteFunction
from scaly.function.model import as_concrete
from scaly.ir.expr import Expr, ExprOp, matmul, substitute, topo
from scaly.ir.program import ProgramOp, walk_program
from scaly.ir.types import CanonicalPattern
from scaly.codegen import render_c_module
from scaly.passes.expr import simplify_cse_fixpoint
from scaly.passes.range import lower_function
from tests.passes.range.counting import executed


@pytest.mark.parametrize(("left", "coordinate_mask"), [(True, False), (False, False), (False, True)])
def test_masked_sparse_product_singular_partials(left, coordinate_mask):
  pattern = CanonicalPattern((2, 2), (0, 0, 1, 1), (0, 1, 0, 1))
  coefficients = np.array([[-2.0, 2.0], [3.0, -3.0]])
  weights = np.array([[1.0, 2.0], [3.0, 5.0]])

  @sc.function(f"masked_product_{left}_{coordinate_mask}")
  def loss(v: sc.Vector4d, c: Annotated[sc.DenseTensor, sc.TensorType((4,) if coordinate_mask else ())]):
    x = sc.pack(v, pattern).sqrt()
    b = sc.const(sparse.coo_array(coefficients))
    product = x @ b if left else b @ x
    condition = sc.pack(c > 0, pattern) if coordinate_mask else c > 0
    selected = sc.where(condition, product, sc.pack(sc.const(np.zeros(4)), pattern))
    return (sc.values(selected) * sc.const(weights.ravel())).sum().block()

  grad = sc.gradient(loss, wrt="v")
  inactive = np.full(4, -1.0) if coordinate_mask else np.asarray(-1.0)
  np.testing.assert_array_equal(grad(np.zeros(4), inactive), np.zeros(4))
  point = np.array([0.4, 0.7, 1.1, 1.6])
  conditions = [inactive, np.ones(4) if coordinate_mask else np.asarray(1.0)]
  if coordinate_mask:
    conditions.append(np.array([1.0, -1.0, -1.0, 1.0]))

  def reference(v, c):
    x = np.sqrt(v.reshape(2, 2))
    product = x @ coefficients if left else coefficients @ x
    condition = np.asarray(c).reshape(2, 2) if coordinate_mask else c
    return (np.where(condition > 0, product, 0) * weights).sum()

  hess = sc.hessian(loss, wrt="v")

  @sc.function(f"masked_product_reverse_twice_{left}_{coordinate_mask}")
  def twice(v: sc.Vector4d, c: Annotated[sc.DenseTensor, sc.TensorType((4,) if coordinate_mask else ())]):
    output = as_concrete(loss).outputs[0]
    inputs = as_concrete(loss).inputs
    inner = vjp((output,), (inputs[0],), (sc.const(1.0),))[0]
    result = vjp((inner.sum(),), (inputs[0],), (sc.const(1.0),))[0]
    return substitute(result, dict(zip(inputs, (v, c), strict=True)))

  for c in conditions:
    np.testing.assert_allclose(grad(point, c), finite_difference(lambda v: reference(v, c), point).ravel(), atol=1e-8)
    selected_weights = np.where((c.reshape(2, 2) if coordinate_mask else c) > 0, weights, 0)
    factors = selected_weights @ coefficients.T if left else coefficients.T @ selected_weights
    expected_hess = finite_difference(lambda v: factors.ravel() * 0.5 / np.sqrt(v), point)
    np.testing.assert_allclose(hess(point, c), expected_hess, atol=1e-8)
    np.testing.assert_allclose(twice(point, c), expected_hess.sum(axis=0), atol=1e-8)


@pytest.mark.parametrize(("left", "lowering"), [(True, "scalar"), (False, "block")])
def test_masked_sparse_product_guards_infinite_coefficients_per_term(left, lowering):
  pattern = CanonicalPattern((2, 2), (0, 0, 1, 1), (0, 1, 0, 1))
  coefficients = np.array([[-2.0, 2.0, np.inf], [3.0, -3.0, -np.inf]])
  if not left:
    coefficients = coefficients.T
  coefficient_pattern = CanonicalPattern(coefficients.shape, *map(tuple, np.nonzero(coefficients)))
  output = pattern.matmul(coefficient_pattern) if left else coefficient_pattern.matmul(pattern)

  @sc.function(f"masked_product_inf_{left}_{lowering}")
  def loss(v: sc.Vector4d, c: Annotated[sc.VectorXd, output.nnz]):
    x = sc.pack(v, pattern).sqrt()
    b = sc.const(sparse.coo_array(coefficients))
    product = x @ b if left else b @ x
    selected = sc.where(sc.pack(c > 0, output), product.sin(), sc.pack(sc.const(np.zeros(output.nnz)), output))
    weights = np.tile([1.0, 2.0, 1.0], (2, 1))
    return (sc.values(selected) * sc.const((weights if left else weights.T).ravel())).sum().with_lowering(lowering)

  mask = np.tile([1.0, 1.0, -1.0], (2, 1))
  if not left:
    mask = mask.T
  point = np.array([0.4, 0.7, 1.1, 1.6])

  def reference_grad(v):
    x = np.sqrt(v.reshape(2, 2))
    active_coefficients = coefficients[:, :2] if left else coefficients[:2, :]
    product = x @ active_coefficients if left else active_coefficients @ x
    weights = np.tile([1.0, 2.0], (2, 1))
    weights = weights if left else weights.T
    partial = weights * np.cos(product)
    factors = partial @ active_coefficients.T if left else active_coefficients.T @ partial
    return factors.ravel() * 0.5 / np.sqrt(v)

  grad = sc.gradient(loss, wrt="v")
  np.testing.assert_allclose(grad(point, mask.ravel()), reference_grad(point), atol=1e-12)
  np.testing.assert_array_equal(grad(np.zeros(4), -np.ones(output.nnz)), np.zeros(4))
  hess = sc.hessian(loss, wrt="v")
  expected_hess = finite_difference(reference_grad, point)
  np.testing.assert_allclose(hess(point, mask.ravel()), expected_hess, atol=1e-8)
  np.testing.assert_array_equal(hess(np.zeros(4), -np.ones(output.nnz)), np.zeros((4, 4)))

  concrete = as_concrete(loss)
  first = vjp(concrete.outputs, (concrete.inputs[0],), (sc.const(1.0),))[0]
  second = vjp((first.sum(),), (concrete.inputs[0],), (sc.const(1.0),))[0]

  @sc.function(f"masked_product_inf_twice_{left}_{lowering}")
  def twice(v: sc.Vector4d, c: Annotated[sc.VectorXd, output.nnz]):
    return substitute(second, dict(zip(concrete.inputs, (v, c), strict=True)))

  np.testing.assert_allclose(twice(point, mask.ravel()), expected_hess.sum(axis=0), atol=1e-8)


@pytest.mark.parametrize("left", [False, True])
def test_sparse_product_coordinate_mask_isolates_singular_inputs(left):
  pattern = CanonicalPattern((2, 2), (0, 1), (0, 1))

  @sc.function(f"masked_product_diagonal_{left}")
  def loss(v: sc.Vector2d, c: sc.Vector2d):
    x = sc.pack(v, pattern).sqrt()
    identity = sc.const(sparse.eye_array(2))
    product = x @ identity if left else identity @ x
    return sc.where(sc.pack(c > 0, pattern), product, sc.pack(sc.const(np.zeros(2)), pattern)).sum().block()

  np.testing.assert_array_equal(sc.gradient(loss, wrt="v")(np.array([1.0, 0.0]), np.array([1.0, -1.0])), [0.5, 0.0])


@pytest.mark.parametrize("case", ["rectangular", "empty_product", "empty_operand", "empty_dimension"])
def test_sparse_product_forward_and_reverse(case):
  rng = np.random.default_rng(47)
  a = sparse.coo_array(rng.random((5, 7)) < 0.3)
  b = sparse.coo_array(rng.random((7, 4)) < 0.4)
  if case == "empty_product":
    a = sparse.coo_array(([1.0], ([0], [0])), shape=(5, 7))
    b = sparse.coo_array(([1.0], ([6], [3])), shape=(7, 4))
  elif case == "empty_operand":
    a = sparse.coo_array((5, 7))
  elif case == "empty_dimension":
    a, b = sparse.coo_array((5, 0)), sparse.coo_array((0, 4))
  pa = CanonicalPattern(a.shape, tuple(map(int, a.row)), tuple(map(int, a.col)))
  pb = CanonicalPattern(b.shape, tuple(map(int, b.row)), tuple(map(int, b.col)))
  pc = pa.matmul(pb)

  def leaf(name, pattern, batch=()):
    return Annotated[sc.AnyTensor, sc.TensorType((*batch, *pattern.shape), pattern=pattern), name, sc.CSC]

  def derivatives_body(a, b, da, db, cot):
    c = a @ b
    tangent = jvp_many(c, a, da) + jvp_many(c, b, db)
    abar, bbar = vjp((c,), (a, b), (cot,))
    assert tangent.type.pattern is c.type.pattern
    assert abar.type.pattern is a.type.pattern and bbar.type.pattern is b.type.pattern
    return tangent, abar, bbar

  derivatives = sc.Function.build(
    derivatives_body,
    (
      leaf("a", pa),
      leaf("b", pb),
      leaf("da", pa, (2,)),
      leaf("db", pb, (2,)),
      leaf("cot", pc),
    ),
    outputs=sc.Tup.of(leaf("dc", pc, (2,)), leaf("abar", pa), leaf("bbar", pb)),
    name=f"sparse_product_ad_{case}_csc",
  )

  def matrix(pattern, data):
    return sparse.coo_array((data, (pattern.rows, pattern.cols)), shape=pattern.shape)

  av, bv, cv = (rng.normal(size=p.nnz) for p in (pa, pb, pc))
  a, b, cot = matrix(pa, av), matrix(pb, bv), matrix(pc, cv)
  dav, dbv = rng.normal(size=(2, pa.nnz)), rng.normal(size=(2, pb.nnz))

  def batch(pattern, data):
    return sparse.coo_array(
      (data.ravel(), (np.repeat(np.arange(2), pattern.nnz), np.tile(pattern.rows, 2), np.tile(pattern.cols, 2))), shape=(2, *pattern.shape)
    )

  dc, abar, bbar = derivatives(a, b, batch(pa, dav), batch(pb, dbv), cot)
  assert isinstance(dc, sparse.coo_array)
  assert isinstance(abar, sparse.csc_array) and isinstance(bbar, sparse.csc_array)
  eps = 1e-5
  for i in range(2):
    da, db = matrix(pa, dav[i]), matrix(pb, dbv[i])
    reference = da @ b + a @ db
    difference = ((a + eps * da) @ (b + eps * db) - (a - eps * da) @ (b - eps * db)) / (2 * eps)
    np.testing.assert_allclose(dc.toarray()[i], reference.toarray(), atol=1e-12)
    np.testing.assert_allclose(dc.toarray()[i], difference.toarray(), atol=1e-8)
    dual = (abar.toarray() * da.toarray()).sum() + (bbar.toarray() * db.toarray()).sum()
    np.testing.assert_allclose(dual, (cot.toarray() * difference.toarray()).sum(), atol=1e-8)
  expected_a, expected_b = (cot @ b.T).toarray(), (a.T @ cot).toarray()
  np.testing.assert_allclose(abar.toarray()[pa.rows, pa.cols], expected_a[pa.rows, pa.cols], atol=1e-12)
  np.testing.assert_allclose(bbar.toarray()[pb.rows, pb.cols], expected_b[pb.rows, pb.cols], atol=1e-12)
  assert abar.nnz == pa.nnz and bbar.nnz == pb.nnz


@pytest.mark.parametrize("masked", [False, True])
def test_sampled_sparse_adjoint_does_not_materialize_the_unsampled_product(monkeypatch, masked):
  n = 97
  pa = CanonicalPattern((n, n), tuple(range(n)), tuple(range(n)))
  pb = CanonicalPattern((n, 2), tuple(np.repeat(np.arange(n), 2)), (0, 1) * n)
  pc = pa.matmul(pb)
  matmul = CanonicalPattern.matmul

  def guarded(a, b):
    assert (a.shape[0], b.shape[1]) != (n, n), "the sampled adjoint must not build its full Boolean pattern"
    return matmul(a, b)

  monkeypatch.setattr(CanonicalPattern, "matmul", guarded)

  @sc.function("sampled_sparse_adjoint")
  def fn(
    a: Annotated[sc.AnyTensor, sc.TensorType(pa.shape, pattern=pa)],
    b: Annotated[sc.AnyTensor, sc.TensorType(pb.shape, pattern=pb)],
    cot: Annotated[sc.AnyTensor, sc.TensorType(pc.shape, pattern=pc)],
    condition: Annotated[sc.VectorXd, pc.nnz],
  ):
    if masked:
      cot = sc.where(sc.pack(condition > 0, pc), cot, sc.pack(sc.const(np.zeros(pc.nnz)), pc))
    adjoint = vjp((a @ b,), (a,), (cot,))[0]
    assert adjoint.type.pattern is pa
    return sc.values(adjoint).block()

  observed = {}
  lower_function(fn, observe=observed.__setitem__)
  for program in (observed["lowered"], observed["pass:pack_workspace"]):
    buffers = [b for b in walk_program(program) if b.op == ProgramOp.BUFFER and b.attrs["address_space"] == "private"]
    assert max((np.prod(b.attrs["shape"]) for b in buffers), default=0) <= 2 * n
  a = sparse.coo_array((np.ones(n), (pa.rows, pa.cols)), shape=pa.shape)
  b = sparse.coo_array((np.arange(1.0, 2 * n + 1), (pb.rows, pb.cols)), shape=pb.shape)
  cot = sparse.coo_array((np.arange(pc.nnz, dtype=float), (pc.rows, pc.cols)), shape=pc.shape)
  condition = np.where(np.arange(pc.nnz) % 3 == 0, -1.0, 1.0)
  expected_cot = cot.copy()
  if masked:
    expected_cot.data *= condition > 0
  np.testing.assert_allclose(fn(a, b, cot, condition), (expected_cot @ b.T).diagonal())


def test_sparse_product_hessian_keeps_sampled_patterns():
  n = 24
  pattern = CanonicalPattern((n, n), tuple(range(n)), tuple(range(n)))
  b = sparse.coo_array(np.linspace(0.1, 1.0, 2 * n).reshape(n, 2))

  @sc.function("sampled_sparse_hessian")
  def loss(w: Annotated[sc.VectorXd, n]):
    return sc.values(sc.pack(w, pattern) @ sc.const(b)).sin().sum()

  hess = sc.hessian(loss)
  observed = {}
  lower_function(hess, observe=observed.__setitem__)
  for program in (observed["lowered"], observed["pass:pack_workspace"]):
    sizes = [np.prod(b.attrs["shape"]) for b in walk_program(program) if b.op == ProgramOp.BUFFER and b.attrs["address_space"] == "private"]
    assert max(sizes, default=0) <= 2 * n * n
  w = np.linspace(0.2, 0.8, n)
  expected = np.diag(-(np.sin(w[:, None] * b.toarray()) * b.toarray() ** 2).sum(axis=1))
  np.testing.assert_allclose(hess(w), expected, atol=1e-12)


def test_sampled_product_both_operand_derivatives_and_hessian_match_differences():
  from scaly.ad.derivatives import finite_difference

  a = CanonicalPattern((3, 5), (0, 0, 1, 2, 2), (0, 2, 1, 0, 4))
  b = CanonicalPattern((5, 4), (0, 1, 2, 3, 4), (0, 2, 3, 1, 1))
  requested = CanonicalPattern((3, 4), (0, 1, 1, 2, 2), (3, 0, 2, 0, 1))

  @sc.function("sampled_sparse_derivatives")
  def loss(v: Annotated[sc.VectorXd, a.nnz + b.nnz]):
    product = matmul(sc.pack(v[: a.nnz], a), sc.pack(v[a.nnz :], b), sampled=requested)
    return sc.values(product).sin().sum()

  def reference(v):
    x = sparse.coo_array((v[: a.nnz], (a.rows, a.cols)), shape=a.shape)
    y = sparse.coo_array((v[a.nnz :], (b.rows, b.cols)), shape=b.shape)
    return np.sin((x @ y).toarray()[requested.rows, requested.cols]).sum()

  v = np.linspace(0.2, 0.9, a.nnz + b.nnz)
  grad = sc.gradient(loss)
  np.testing.assert_allclose(grad(v), finite_difference(reference, v).ravel(), atol=1e-8)
  expected = finite_difference(grad, v)
  np.testing.assert_allclose(sc.hessian(loss)(v), expected, atol=1e-8)
  reverse_grad = sc.Function.build(lambda v: grad(v).sum(), (Annotated[sc.Expr[np.ndarray], len(v), "v"],), name="sampled_sparse_reverse_twice")
  np.testing.assert_allclose(sc.gradient(reverse_grad)(v), expected.sum(axis=0), atol=1e-8)
  hess = sc.sparse_hessian(loss)
  pattern = hess.sparsity()
  assert pattern is not None
  actual = sparse.coo_array(hess(v)).toarray()
  np.testing.assert_allclose(actual, expected, atol=1e-8)


def test_sampled_product_derivative_sparsity_does_not_join_unsampled_rows(monkeypatch):
  from scaly.ad import sparsity

  n = 128
  pattern = CanonicalPattern((n, n), tuple(range(n)), tuple(range(n)))
  b = sparse.coo_array(np.linspace(0.1, 1.0, 2 * n).reshape(n, 2))

  @sc.function("sampled_sparse_analysis")
  def loss(w: Annotated[sc.VectorXd, n]):
    return sc.values(sc.pack(w, pattern) @ sc.const(b)).sin().sum()

  incidence = sparsity._incidence

  def guarded(shape, rows, cols):
    assert rows.size <= 16 * n, "sampled derivative analysis joined unsampled output rows"
    return incidence(shape, rows, cols)

  monkeypatch.setattr(sparsity, "_incidence", guarded)
  hess = sc.sparse_hessian(loss)
  hp = hess.sparsity()
  assert hp is not None and hp.nnz == n
  w = np.linspace(0.2, 0.8, n)
  expected = -(np.sin(w[:, None] * b.toarray()) * b.toarray() ** 2).sum(axis=1)
  np.testing.assert_allclose(sparse.coo_array(hess(w)).toarray(), np.diag(expected), atol=1e-12)


@pytest.mark.parametrize("producer", ["select", "call", "gather"])
def test_sampled_adjoint_carries_its_mask_whatever_produced_the_cotangent(producer):
  pattern = CanonicalPattern((2, 2), (0, 0, 1, 1), (0, 1, 0, 1))
  coefficients = np.array([[-2.0, 2.0, np.inf], [3.0, -3.0, -np.inf]])
  output = pattern.matmul(CanonicalPattern(coefficients.shape, *map(tuple, np.nonzero(coefficients))))
  zeros = sc.pack(sc.const(np.zeros(output.nnz)), output)
  order = np.arange(output.nnz)[::-1]

  @sc.function("masked_sine")
  def masked_sine(p: Annotated[sc.AnyTensor, sc.TensorType(output.shape, pattern=output)], c: Annotated[sc.VectorXd, output.nnz]):
    return sc.where(sc.pack(c > 0, output), p.sin(), zeros)

  @sc.function(f"masked_product_from_{producer}")
  def loss(v: sc.Vector4d, c: Annotated[sc.VectorXd, output.nnz]):
    product = sc.pack(v, pattern).sqrt() @ sc.const(sparse.coo_array(coefficients))
    if producer == "call":
      selected = masked_sine(product, c)
    else:
      if producer == "gather":
        product = sc.pack(sc.gather(sc.gather(sc.values(product), order), order), output)
      selected = sc.where(sc.pack(c > 0, output), product.sin(), zeros)
    return (sc.values(selected) * sc.const(np.array([1.0, 2.0, 1.0, 1.0, 2.0, 1.0]))).sum()

  grad = sc.gradient(loss, wrt="v")
  products = [n for n in topo(as_concrete(grad).outputs) if n.op == ExprOp.MATMUL and n.attrs.get("sampled") is not None]
  assert products and all(len(n.args) == 4 for n in products), "the sampled adjoint lost its mask condition"
  point = np.array([0.4, 0.7, 1.1, 1.6])
  x = np.sqrt(point.reshape(2, 2))
  partial = np.array([[1.0, 2.0], [1.0, 2.0]]) * np.cos(x @ coefficients[:, :2])
  expected = (partial @ coefficients[:, :2].T).ravel() * 0.5 / np.sqrt(point)
  np.testing.assert_allclose(grad(point, np.tile([1.0, 1.0, -1.0], 2)), expected, atol=1e-12)


def test_select_on_the_sampled_coefficient_is_an_ordinary_value():
  full = CanonicalPattern((2, 2), (0, 0, 1, 1), (0, 1, 0, 1))
  coefficient = CanonicalPattern((2, 2), (0, 0, 1), (0, 1, 0))

  @sc.function("selected_sampled_coefficient")
  def loss(v: sc.Vector4d, w: sc.Vector3d):
    y = sc.pack(sc.where(sc.const(np.array([True, False, True])), w, 0.0), coefficient)
    return sc.values(sc.pack(v, full) @ y).sqrt().sum()

  v, w = np.array([1.0, 2.0, 3.0, 4.0]), np.array([0.5, 7.0, 1.5])
  y = np.array([[0.5, 0.0], [1.5, 0.0]])
  with np.errstate(divide="ignore", invalid="ignore"):
    cot = 0.5 / np.sqrt(v.reshape(2, 2) @ y)
    # A stored zero coefficient still multiplies its infinite cotangent; an absent one does not.
    expected = np.array([[cot[i, 0] * y[k, 0] + (cot[i, 1] * y[k, 1] if k == 0 else 0) for k in range(2)] for i in range(2)]).ravel()
  assert np.isnan(expected).any() and np.isfinite(expected).any()
  np.testing.assert_array_equal(sc.gradient(loss, wrt="v")(v, w), expected)


def test_masked_sampled_product_second_order_guards_an_infinite_coefficient_derivative():
  pattern = CanonicalPattern((2, 2), (0, 0, 1, 1), (0, 1, 0, 1))
  output = CanonicalPattern((2, 3), (0, 0, 0, 1, 1, 1), (0, 1, 2, 0, 1, 2))
  coefficients = np.array([[-2.0, 2.0], [3.0, -3.0]])
  weights = np.array([1.0, 2.0, 1.0, 1.0, 2.0, 1.0])

  @sc.function("masked_infinite_coefficient_derivative")
  def loss(w: Annotated[sc.VectorXd, 6]):
    # The masked column's coefficients are sqrt(0): finite, with an infinite derivative.
    entries = [sc.const(-2.0), sc.const(2.0), w[4].sqrt(), sc.const(3.0), sc.const(-3.0), w[5].sqrt()]
    product = sc.pack(w[:4], pattern).sqrt() @ sc.pack(sc.stack(entries), output)
    selected = sc.where(sc.pack(sc.const(np.tile([True, True, False], 2)), output), product.sin(), sc.pack(sc.const(np.zeros(6)), output))
    return (sc.values(selected) * sc.const(weights)).sum()

  def reference_grad(v):
    partial = weights.reshape(2, 3)[:, :2] * np.cos(np.sqrt(v.reshape(2, 2)) @ coefficients)
    return (partial @ coefficients.T).ravel() * 0.5 / np.sqrt(v)

  point = np.array([0.4, 0.7, 1.1, 1.6, 0.0, 0.0])
  expected = np.zeros((6, 6))
  expected[:4, :4] = finite_difference(reference_grad, point[:4])
  np.testing.assert_allclose(sc.hessian(loss, wrt="w")(point), expected, atol=1e-8)
  concrete = as_concrete(loss)
  first = vjp(concrete.outputs, (concrete.inputs[0],), (sc.const(1.0),))[0]
  second = vjp((first.sum(),), (concrete.inputs[0],), (sc.const(1.0),))[0]

  @sc.function("masked_infinite_coefficient_twice")
  def twice(w: Annotated[sc.VectorXd, 6]):
    return substitute(second, {concrete.inputs[0]: w})

  np.testing.assert_allclose(twice(point), expected.sum(axis=0), atol=1e-8)


@pytest.mark.parametrize("left", [True, False])
def test_sampled_product_tangent_guards_each_inactive_multiply(left):
  full = CanonicalPattern((2, 2), (0, 0, 1, 1), (0, 1, 0, 1))
  coefficients = np.array([[-2.0, 2.0, np.inf], [3.0, -3.0, 5.0]])
  if not left:
    coefficients = coefficients.T
  output = (
    CanonicalPattern((2, 3), (0, 0, 0, 1, 1, 1), (0, 1, 2, 0, 1, 2)) if left else CanonicalPattern((3, 2), (0, 0, 1, 1, 2, 2), (0, 1, 0, 1, 0, 1))
  )
  active = np.array([False, True, True, True])

  @sc.function(f"masked_sampled_tangent_{left}")
  def tangent(v: sc.Vector4d):
    x, b = sc.pack(sc.where(sc.const(active), v.sqrt(), 1.0), full), sc.const(sparse.coo_array(coefficients))
    return sc.values(jvp_many(matmul(x, b, sampled=output) if left else matmul(b, x, sampled=output), v, sc.const(np.eye(4))))

  v = np.array([0.4, 0.7, 1.1, 1.6])
  expected = np.zeros((4, *output.shape))
  with np.errstate(invalid="ignore"):
    for seed, (i, k) in enumerate(np.ndindex(2, 2)):
      for row, col in np.ndindex(2, 2):
        if active[2 * row + col]:
          step = 0.5 / np.sqrt(v[seed]) if (row, col) == (i, k) else 0.0
          if left:
            expected[seed, row] += step * coefficients[col]
          else:
            expected[seed, :, col] += step * coefficients[:, row]
  np.testing.assert_array_equal(tangent(v), expected.reshape(4, -1))


def test_conditioned_sampled_product_derivatives_skip_conditioned_terms():
  full = CanonicalPattern((2, 2), (0, 0, 1, 1), (0, 1, 0, 1))
  # Row 0 of y is conditioned off, so every term reading x[:, 0] is; x[0, 1] is conditioned off alone.
  kx, ky = np.array([[True, False], [True, True]]), np.array([[False, False], [True, True]])
  weights = np.array([[1.0, 2.0], [3.0, 4.0]])

  def product(w):
    conditions = (sc.pack(sc.const(kx.ravel()), full), sc.pack(sc.const(ky.ravel()), full))
    return matmul(sc.pack(w[:4], full).sqrt(), sc.pack(w[4:], full), sampled=full, conditions=conditions)

  @sc.function("conditioned_sampled_product")
  def total(w: Annotated[sc.VectorXd, 8]):
    return (sc.values(product(w)) * sc.const(weights.ravel())).sum()

  @sc.function("conditioned_sampled_product_tangent")
  def tangent(w: Annotated[sc.VectorXd, 8]):
    return jvp_many((sc.values(product(w)) * sc.const(weights.ravel())).sum(), w, sc.const(np.eye(8)))

  w = np.array([1.0, 0.0, 0.0, 4.0, 5.0, 6.0, 7.0, 8.0])
  x, y = np.sqrt(w[:4]).reshape(2, 2), w[4:].reshape(2, 2)
  dx = np.where(kx, weights @ np.where(ky, y, 0).T, 0)
  with np.errstate(divide="ignore", invalid="ignore"):
    dx = np.where(dx != 0, dx * 0.5 / x, 0)
  expected = np.concatenate([dx.ravel(), np.where(ky, np.where(kx, x, 0).T @ weights, 0).ravel()])
  np.testing.assert_allclose(sc.gradient(total, wrt="w")(w), expected, atol=1e-12)
  np.testing.assert_allclose(np.ravel(tangent(w)), expected, atol=1e-12)

  @sc.function("conditioned_sampled_product_masked_tangent")
  def masked(v: sc.Vector4d):
    x = sc.pack(sc.where(sc.const(np.array([True, True, True, False])), v, 0.0), full)
    keep = sc.pack(sc.const(np.array([True, False, True, False])), full)
    p = matmul(x, sc.const(sparse.coo_array(weights)), sampled=full, conditions=(None, keep))
    return jvp_many(sc.values(p).sqrt().sum(), v, sc.const(np.eye(4)))

  np.testing.assert_allclose(np.ravel(masked(np.arange(1.0, 5.0))), [0.5 / np.sqrt(7), 1.5 / np.sqrt(7), 0.5 / np.sqrt(3), 0.0], atol=1e-12)


def test_a_batched_sparse_gradient_uses_memory_for_its_stored_entries() -> None:
  n = 1024
  diagonal = CanonicalPattern((n, n), tuple(range(n)), tuple(range(n)))
  v = sc.sym("v", (2, n))
  product = sc.pack(v, diagonal, shape=(2, n, n)) @ sc.sym("b", (n, 3))
  tracemalloc.start()
  try:
    grad = sc.gradient(product.sum(), v)
    peak = tracemalloc.get_traced_memory()[1]
  finally:
    tracemalloc.stop()
  assert grad.shape == (2, n)
  # Listing every coordinate of the matrix peaks at 50 MB.
  assert peak < 2_000_000


def test_a_masked_gradient_of_a_batched_sparse_product_has_a_gradient() -> None:
  """The first gradient is a sampled product of dense operands, which the second one differentiates under a condition."""
  x, b = sc.sym("x", (2, 2)), sc.sym("b", 3)
  a = sc.pack(x, CanonicalPattern((2, 3), (0, 1), (2, 0)), shape=(2, 2, 3))
  first = sc.gradient((a @ b).sum(), x)
  second = sc.gradient((sc.where(first > 0, first, 0) * x).sum(), b)
  fn = ConcreteFunction._from_exprs("second", [x, b], [second], ["x", "b"], ["grad"])
  weights = np.array([[1.0, 2.0], [3.0, 5.0]])
  np.testing.assert_allclose(fn(weights, np.array([-1.0, 4.0, 7.0])), [0.0, 0.0, 4.0])


def test_a_dense_product_and_its_derivatives_skip_terms_whose_conditions_are_false() -> None:
  rng = np.random.default_rng(0)
  a, b = sc.sym("a", (3, 4)), sc.sym("b", (2, 4, 2))
  keep_a, keep_b = sc.sym("keep_a", (3, 4), dtype="bool"), sc.sym("keep_b", (2, 4, 2), dtype="bool")
  w = rng.normal(size=(2, 3, 2))
  product = matmul(a, b, conditions=(keep_a, keep_b))
  loss = (product * sc.const(w)).sum()
  outputs = [product, sc.gradient(loss, a), sc.gradient(loss, b), forward_jacobian(product, a), forward_jacobian(product, b)]
  names = ["a", "b", "keep_a", "keep_b"]
  fn = ConcreteFunction._from_exprs("conditioned", [a, b, keep_a, keep_b], outputs, names, ["product", "ga", "gb", "ja", "jb"])

  x, y, mask_x, mask_y = rng.normal(size=(3, 4)), rng.normal(size=(2, 4, 2)), rng.random((3, 4)) < 0.6, rng.random((2, 4, 2)) < 0.6
  keep = (mask_x[None, :, :, None] & mask_y[:, None]).astype(float)
  jx = np.einsum("bikj,bkj,ip,kq->bijpq", keep, y, np.eye(3), np.eye(4))
  jy = np.einsum("bikj,ik,bp,kq,jr->bijpqr", keep, x, np.eye(2), np.eye(4), np.eye(2))
  expected = [np.einsum("bikj,ik,bkj->bij", keep, x, y), np.einsum("bij,bijpq->pq", w, jx), np.einsum("bij,bijpqr->pqr", w, jy)]
  for got, want in zip(fn(x, y, mask_x, mask_y), [*expected, jx.reshape(12, 12), jy.reshape(12, 16)], strict=True):
    np.testing.assert_allclose(got, want, rtol=1e-13, atol=1e-14)


def test_products_of_constants_with_conditions_fold_only_where_that_is_exact() -> None:
  ones, keep = sc.const(np.ones((2, 1, 2))), sc.const(np.array([[[True, False]], [[True, True]]]))
  other = np.array([[1.0, 2.0], [3.0, 5.0]])
  folded = simplify_cse_fixpoint(matmul(ones, sc.const(other), conditions=(keep, None)))
  assert folded.op == ExprOp.CONST
  np.testing.assert_array_equal(folded.value, [[[1.0, 2.0]], [[4.0, 7.0]]])

  a = sc.sym("a", (2, 2))
  mask = sc.const(np.array([[True, False], [True, False]]))
  chosen = sc.where(mask, a @ sc.const(np.array([[1.0, np.inf], [2.0, np.inf]])), 0.0).sum()
  (grad,) = sweep_vjp((chosen,), (a,), (sc.const(1.0),))
  fn = ConcreteFunction._from_exprs("infinite_column", [a], [grad], ["a"], ["grad"])
  np.testing.assert_array_equal(fn(np.ones((2, 2))), [[1.0, 2.0], [1.0, 2.0]])

  pattern = CanonicalPattern((1, 2), (0,), (1,))
  sampled = simplify_cse_fixpoint(matmul(ones, sc.const(np.ones((2, 2, 2))), sampled=pattern, conditions=(keep, None)))
  assert sampled.type.pattern is pattern


def test_the_sweeps_of_a_rectifier_network_keep_plain_products_and_a_fused_hessian() -> None:
  def counts(expr: Expr, inputs: list[Expr]):
    fn = ConcreteFunction._from_exprs("rectifier", inputs, [expr], [str(x.name) for x in inputs], ["out"])
    return executed(render_c_module(fn, vector_width=1).program)

  w, x = sc.sym("w", (6, 6)), sc.sym("x", (6, 4))
  constant = sc.const(np.arange(1.0, 37.0).reshape(6, 6))
  (grad,) = sweep_vjp((sc.sumsqr(sc.maximum(constant @ x, 0.0)),), (x,), (sc.const(1.0),))
  # A finite constant keeps the zeros of the cotangent, so its product tests no condition per term.
  assert counts(grad, [x])[ProgramOp.SELECT] < 2 * 6 * 6 * 4
  (grad,) = sweep_vjp((sc.sumsqr(sc.maximum(w @ sc.maximum(w @ x, 0.0), 0.0)),), (x,), (sc.const(1.0),))
  hess = forward_jacobian(grad, x)
  # Staging every conditioned product instead of fusing it stores 6068 values.
  assert counts(hess, [w, x])[ProgramOp.STORE] < 5000
