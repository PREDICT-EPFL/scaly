from __future__ import annotations

from typing import Annotated
from typing import cast

from tests.matmul_cases import SHAPES

from scaly.ir.expr import _scatter_zero

import numpy as np
from scipy import sparse
import pytest

from scaly.function.model import as_concrete
from scaly.function.concrete import ConcreteFunction
from scaly.function.sugar import _mapped_call
import scaly as sc
from scaly.ad import finite_difference
from scaly.ad.sparse import Triangle, _colored, _sparse_hessian, _sparse_jacobian, _star_recovery_indices
from scaly.ad.sparsity import _prunable_support
from scaly.ir.expr import ExprOp, topo
from scaly.ir.types import CanonicalPattern
from scaly.passes.expr import simplify_cse_fixpoint


@pytest.mark.parametrize("boundary", ["inline", "call", "map"])
@pytest.mark.parametrize("movement", ["direct", "concat"])
def test_mixed_tangent_selections_preserve_zeros(boundary, movement) -> None:
  x, p, seeds = sc.sym("mixed_x"), sc.sym("mixed_p"), sc.sym("mixed_seeds", 3)

  def product(z):
    moved = z if movement == "direct" else z.reshape((1, 2)).T[::-1].gather([1, 0])
    return moved[1] * moved[0]

  callee = sc.Function.build(product, (Annotated[sc.Vector2d, "z"],), outputs=Annotated[sc.AnyTensor, "y"], name="mixed_product")
  z = sc.concat([x.reshape((1,)), p.reshape((1,))]) if movement == "concat" else sc.stack([x, p])
  y = product(z) if boundary == "inline" else callee(z) if boundary == "call" else sc.vmap(callee, 2)(sc.broadcast(z)).ravel()
  tangent = sc.jvp_many(y, x, seeds)
  simplified = simplify_cse_fixpoint(tangent)
  for result in (tangent, simplified):
    assert sc.jacobian_sparsity(result, x).nnz == 0
    assert sc.jacobian_sparsity(result, p).nnz == result.size
    pending, seen = [(result,)], set()
    while pending:
      for node in topo(pending.pop()):
        if node.op in {ExprOp.MUL, ExprOp.MATMUL}:
          assert node.support != frozenset()
        if node.op in {ExprOp.CALL, ExprOp.LOOP} and node.attrs["callee"] not in seen:
          seen.add(node.attrs["callee"])
          pending.append(node.attrs["callee"].results)
  fn = ConcreteFunction._from_exprs("mixed_tangent_values", [x, p, seeds], [tangent, simplified], ["x", "p", "seeds"], ["raw", "simplified"])
  rng = np.random.default_rng(167)
  for _ in range(5):
    xv, pv, sv = rng.normal(), rng.normal(), rng.normal(size=3)
    expected = np.broadcast_to((pv * sv).reshape((3,) + (1,) * len(y.shape)), tangent.shape)
    for value in fn(xv, pv, sv):
      np.testing.assert_allclose(value, expected, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("mapped", [False, True])
def test_call_sparsity_uses_each_argument_support_context(mapped) -> None:
  @sc.function("mixed_context_product")
  def product(z: sc.Vector2d) -> Annotated[sc.AnyTensor, "y"]:
    return z[0] * z[1]

  @sc.function("mixed_context_nested")
  def nested(z: sc.Vector2d) -> Annotated[sc.AnyTensor, "y"]:
    return product(z)

  x = sc.sym("mixed_context_x", 2)
  parts = [sc.stack([x[0], 0]), sc.stack([x[0], x[1]]), sc.stack([0, x[1]])]
  y = sc.vmap(nested, 3)(sc.stack(parts)).ravel() if mapped else sc.stack([nested(part) for part in parts])
  for result in (y, simplify_cse_fixpoint(y)):
    np.testing.assert_array_equal(sc.jacobian_sparsity(result, x).to_mask(), [[False, False], [True, True], [False, False]])
  fn = ConcreteFunction._from_exprs("mixed_context_jac", [x], [sc.jacobian(y, x)], ["x"], ["jac"])
  rng = np.random.default_rng(168)
  for _ in range(5):
    xv = rng.normal(size=2)
    np.testing.assert_allclose(fn(xv), [[0, 0], [xv[1], xv[0]], [0, 0]], rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("stride", [0, 1, 2])
@pytest.mark.parametrize("sparse_formal", [False, True])
def test_mapped_coefficient_support_uses_stage_windows(stride, sparse_formal) -> None:
  from scaly.ir.expr import Expr
  from scaly.ir.types import TensorType

  pattern = sc.SparsityPattern.from_mask(np.eye(2, dtype=bool)).canonicalize()[0] if sparse_formal else None
  formal = Expr(ExprOp.INPUT, type=TensorType((2, 2) if sparse_formal else (2,), pattern=pattern), name="mixed_window_formal")
  entries = sc.values(formal).ravel()
  body = entries[:1] @ entries[1:]
  callee = ConcreteFunction._from_exprs("mixed_window_product", [formal], [body], ["z"], ["y"])
  x = sc.sym("mixed_window_x", 7)
  mask = np.array([1, 1, 0, 1, 1, 0, 1], dtype=float)
  y = _mapped_call(callee, 3, [(x * sc.const(mask), 1, stride)])
  expected = np.zeros((3, 7))
  for stage in range(3):
    first = 1 + stage * stride
    expected[stage, first : first + 2] = mask[first] * mask[first + 1]
  np.testing.assert_array_equal(sc.jacobian_sparsity(y, x).to_mask(), expected.astype(bool))
  fn = ConcreteFunction._from_exprs("mixed_window_jac", [x], [sc.jacobian(y, x)], ["x"], ["jac"])
  rng = np.random.default_rng(169)
  for _ in range(5):
    xv = rng.normal(size=7)
    reference = np.zeros((3, 7))
    for stage in range(3):
      first = 1 + stage * stride
      reference[stage, first : first + 2] = expected[stage, first : first + 2] * xv[first : first + 2][::-1]
    np.testing.assert_allclose(fn(xv), reference, rtol=1e-13, atol=1e-13)


def test_scalar_movement_support_and_derivative_coordinates() -> None:
  x = sc.sym("scalar_coordinate_map")
  for source in (x, sc.const(2.0), sc.const(0.0)):
    for expr in (source.T, source[()]):
      assert expr.support == source.support
      np.testing.assert_array_equal(sc.jacobian_sparsity(expr, x).to_mask(), [[source is x]])


@pytest.mark.parametrize("mapped", [False, True])
def test_call_sparsity_falls_back_conservatively_after_support_cache_bound(mapped) -> None:
  @sc.function("bounded_jac_support")
  def product(x: Annotated[sc.VectorXd, 6], coefficient: Annotated[sc.VectorXd, 6]) -> Annotated[sc.VectorXd, 6, "y"]:
    return x * coefficient

  x = sc.sym("bounded_jac_x", 6)
  masks = ((np.arange(40)[:, None] >> np.arange(6)) & 1).astype(float)
  y = sc.vmap(product, 40)(sc.broadcast(x), sc.const(masks)) if mapped else sc.stack([product(x, sc.const(row)) for row in masks])
  pattern = sc.jacobian_sparsity(y, x).to_mask().reshape((40, 6, 6))
  expected = np.stack([np.diag(row) for row in masks])
  np.testing.assert_array_equal(pattern[:32], expected[:32].astype(bool))
  np.testing.assert_array_equal(pattern[32:], np.broadcast_to(np.eye(6, dtype=bool), (8, 6, 6)))
  np.testing.assert_array_equal(sc.jacobian_sparsity(product(x, sc.const(masks[1])), x).to_mask(), expected[1].astype(bool))
  fn = ConcreteFunction._from_exprs("bounded_jac_values", [x], [sc.jacobian(y, x)], ["x"], ["jac"])
  np.testing.assert_allclose(fn(np.arange(6, dtype=float)), expected.reshape((240, 6)))


@pytest.mark.parametrize("selected", ["sibling", "residual"])
def test_map_support_pruning_checks_only_the_selected_result(selected) -> None:
  @sc.function
  def masked(x: sc.Vector2d):
    return sc.concat([x[:1], 0.0 * x[1:]])

  @sc.function(bare=True)
  def fwd(x):
    return masked(x), masked(x)

  @sc.function(bare=True)
  def bwd(residual, cotangent):
    return cotangent

  ruled = sc.custom_derivative(masked, fwd=fwd, bwd=bwd)

  @sc.function
  def pair(x: sc.Vector2d):
    return masked(x), ruled(x)

  x = sc.sym("selected_map_x", 4)
  mapped = _mapped_call(as_concrete(pair if selected == "sibling" else ruled), 2, [(x, 0, 2)], output=int(selected == "residual"))
  assert mapped.support == frozenset({0, 2})
  assert _prunable_support(mapped) == frozenset({0, 2})
  assert _prunable_support(_mapped_call(as_concrete(ruled), 2, [(x, 0, 2)])) is None


@pytest.mark.parametrize("boundary", ["inline", "call", "map"])
def test_mixed_tangents_preserve_custom_derivatives_outside_value_support(boundary) -> None:
  @sc.function("mixed_custom_masked")
  def masked(z: sc.Vector2d) -> Annotated[sc.Vector2d, "y"]:
    return z * sc.const([0.0, 1.0])

  @sc.function(bare=True)
  def identity(z, dz):
    return dz

  custom = sc.custom_derivative(masked, jvp=identity, sparsity=lambda of, wrt, shape: np.eye(*shape, dtype=bool))

  def body(z):
    c = custom(z)
    return c[0] * z[1] + c[1] * z[0]

  callee = sc.Function.build(body, (Annotated[sc.Vector2d, "z"],), outputs=Annotated[sc.AnyTensor, "y"], name="mixed_custom_product")
  x, p, seeds = sc.sym("mixed_custom_x"), sc.sym("mixed_custom_p"), sc.sym("mixed_custom_seeds", 2)
  z = sc.stack([x, p])
  np.testing.assert_array_equal(sc.jacobian_sparsity(custom(z), x).to_mask(), [[True], [False]])
  y = body(z) if boundary == "inline" else callee(z) if boundary == "call" else sc.vmap(callee, 2)(sc.broadcast(z)).ravel()
  tangent = sc.jvp_many(y, x, seeds)
  for result in (tangent, simplify_cse_fixpoint(tangent)):
    assert sc.jacobian_sparsity(result, x).nnz == 0
    assert sc.jacobian_sparsity(result, p).nnz == result.size
  second = sc.jvp_many(tangent, p, sc.const([1.0]))
  fn = ConcreteFunction._from_exprs("mixed_custom_values", [x, p, seeds], [tangent, second], ["x", "p", "seeds"], ["first", "second"])
  rng = np.random.default_rng(170)
  for _ in range(5):
    xv, pv, sv = rng.normal(), rng.normal(), rng.normal(size=2)
    first_value, second_value = fn(xv, pv, sv)
    expected = np.broadcast_to((2 * sv).reshape((2,) + (1,) * len(y.shape)), tangent.shape)
    np.testing.assert_allclose(first_value, pv * expected, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(second_value, expected[None], rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("operation", ["stack", "concat"])
def test_sparsity_combines_many_parts_in_one_coordinate_batch(operation, monkeypatch) -> None:
  import scaly.ad.sparsity as analysis

  x = sc.sym("many_incidence_parts")
  part = _scatter_zero(x * sc.const(np.ones(2048)), np.arange(2048) * 2, (4096,))
  original = analysis._incidence
  work = 0

  def incidence(shape, rows, cols):
    nonlocal work
    work += len(rows)
    return original(shape, rows, cols)

  monkeypatch.setattr(analysis, "_incidence", incidence)
  pattern = sc.jacobian_sparsity(getattr(sc, operation)([part] * 64), x)
  assert pattern.nnz == 64 * 2048
  assert work <= 8 * pattern.nnz
  np.testing.assert_array_equal(pattern.to_mask().reshape(-1), np.tile(np.arange(4096) % 2 == 0, 64))


def test_value_support_filters_elementwise_derivative_relations() -> None:
  x = sc.sym("support_jac_x", 4)
  mask = sc.const([0, 2, 0, 3])
  numerator = x * mask
  exprs = [numerator, numerator / (x + 5), numerator.sin(), sc.concat([numerator, numerator[::-1]])]
  expected = [np.diag([False, True, False, True])] * 3
  expected.append(np.concatenate([expected[0], expected[0][::-1]], axis=0))
  for expr, pattern in zip(exprs, expected, strict=True):
    np.testing.assert_array_equal(sc.jacobian_sparsity(expr, x).to_mask(), pattern)
    fn = ConcreteFunction._from_exprs("support_jac_values", [x], [sc.jacobian(expr, x)], ["x"], ["jac"])
    values = fn(np.array([0.2, 0.3, 0.4, 0.5]))
    np.testing.assert_array_equal(np.asarray(values)[~pattern], 0)
  y = (x * sc.const([1, 0, 1, 0])) * (x * sc.const([0, 1, 0, 1]))
  assert sc.jacobian_sparsity(y, x).nnz == 0


@pytest.mark.parametrize("shapes", [((3, 4), (4,)), ((4,), (4, 2)), ((3, 4), (4, 2))])
def test_matmul_derivative_relations_use_other_operand_support(shapes) -> None:
  rng = np.random.default_rng(4040)
  for _ in range(8):
    a, b = [rng.integers(-2, 3, size=shape).astype(float) for shape in shapes]
    a[rng.random(a.shape) < 0.6] = 0
    b[rng.random(b.shape) < 0.6] = 0
    x, y = sc.sym("support_mm_x", a.shape), sc.sym("support_mm_y", b.shape)
    for expr, variable, other, left in ((x @ sc.const(b), x, b, True), (sc.const(a) @ y, y, a, False)):
      basis = np.eye(variable.size).reshape((variable.size, *variable.shape))
      expected = np.stack([(seed @ other if left else other @ seed).reshape(-1) for seed in basis], axis=1) != 0
      np.testing.assert_array_equal(sc.jacobian_sparsity(expr, variable).to_mask(), expected)


def test_sparse_inputs_keep_only_stored_derivative_relations() -> None:
  from scaly.ir.expr import Expr, ExprOp
  from scaly.ir.types import TensorType

  pattern = sc.SparsityPattern.from_mask(np.eye(3, dtype=bool)).canonicalize()[0]
  x = Expr(ExprOp.INPUT, type=TensorType((2, 3, 3), pattern=pattern), name="support_jac_sparse")
  expected = np.diag(np.tile(np.eye(3, dtype=bool), (2, 1, 1)).reshape(-1))
  np.testing.assert_array_equal(sc.jacobian_sparsity(x, x).to_mask(), expected)
  np.testing.assert_array_equal(sc.jacobian_sparsity(x.sin(), x).to_mask(), expected)


def test_ordinary_derivative_relations_stay_within_each_nodes_support() -> None:
  from scaly.ad.sparsity import _jac_mask
  from scaly.ir.expr import topo

  x = sc.sym("support_relations", (2, 3))
  a = x * sc.const([[1, 0, 2], [0, 3, 0]])
  b = sc.concat([a.sin(), a[:, ::-1]], axis=0)
  product = b @ sc.const([[0, 1], [1, 0], [0, 0]])
  moved = product.T.reshape((8,)).gather([7, 0, 1, 1])
  scattered = _scatter_zero(moved, [2, 4, 2, 0], (6,))
  output = sc.concat([scattered, (a / (x * x + 1)).ravel(), sc.stack([a.sum(), (a * 0).sum()])])
  memo = {}
  _jac_mask(output, x, memo)
  for node in topo([output]):
    if node.support is not None:
      assert set(memo[(node.id, x.id)].tocoo().row) <= node.support


def _mapped_sphess_fixture(length: int, *, shared: bool = False) -> tuple[sc.Function, sc.Function]:
  if shared:

    @sc.function("mapped_sphess_shared_piece")
    def piece(inputs: sc.Tup[Annotated[sc.Vector2d, "x"], Annotated[sc.Vector1d, "s"]]) -> Annotated[sc.AnyTensor, "g"]:
      x, s = inputs
      hidden = sc.stack([x[0] * x[1] + s[0] * x[0], x[0] - 0.4 * x[1] + s[0] * x[1]])
      return sc.stack([(hidden.tanh() ** 2).sum()])
  else:

    @sc.function("mapped_sphess_piece")
    def piece(x: sc.Vector2d) -> Annotated[sc.AnyTensor, "g"]:
      hidden = sc.stack([x[0] * x[1], x[0] - 0.4 * x[1]])
      return sc.stack([(hidden.tanh() ** 2).sum()])

  output_spec = sc.Tup.of(Annotated[sc.Expr[np.ndarray], "f"], Annotated[sc.Expr[np.ndarray], "g"])

  def mapped_fn_body(z):
    specs = [(z, 0, 2), *(((z, 2 * length, 0),) if shared else ())]
    return (z * z).sum(), _mapped_call(piece, length, specs)

  mapped_fn = sc.Function.build(
    mapped_fn_body,
    (Annotated[sc.Expr[np.ndarray], 2 * length + int(shared), "z"],),
    outputs=output_spec,
    name=f"mapped_sphess_{length}_{int(shared)}",
  )

  def unrolled_fn_body(z):
    calls = []
    for it in range(length):
      args = [z[2 * it : 2 * (it + 1)], *((z[2 * length : 2 * length + 1],) if shared else ())]
      calls.append(piece(*as_concrete(piece).input_spec.unflatten(tuple(args))))
    return (z * z).sum(), sc.concat(calls)

  unrolled_fn = sc.Function.build(
    unrolled_fn_body,
    (Annotated[sc.Expr[np.ndarray], 2 * length + int(shared), "z"],),
    outputs=output_spec,
    name=f"unrolled_sphess_{length}_{int(shared)}",
  )

  return mapped_fn, unrolled_fn


def _scatter_sparse(values: np.ndarray, sparsity: sc.SparsityPattern | CanonicalPattern) -> np.ndarray:
  dense = np.zeros(sparsity.shape)
  dense[np.asarray(sparsity.rows), np.asarray(sparsity.cols)] = values
  return dense


def test_sparsity_type_roundtrip_and_bounds() -> None:
  mask = np.array([[True, False, True], [False, True, False]])
  sp = sc.SparsityPattern.from_mask(mask)

  assert sp.shape == (2, 3)
  assert sp.nnz == 3
  np.testing.assert_array_equal(sp.to_mask(), mask)

  try:
    _ = sc.SparsityPattern((2, 2), (0, 2), (0, 1))
  except ValueError as e:
    assert "out of bounds" in str(e)
  else:  # pragma: no cover
    raise AssertionError("invalid sparsity should fail")

  try:
    _ = sc.SparsityPattern((2, 2), (0, 0), (1, 1))
  except ValueError as e:
    assert "sparsity indices must be unique" in str(e)
  else:  # pragma: no cover
    raise AssertionError("duplicate sparsity coordinates should fail")


def test_sparsity_type_csr_csc_conversions() -> None:
  sp = sc.SparsityPattern((3, 4), (2, 0, 1, 1), (3, 2, 0, 3))

  row_ptr, col_ind, csr_perm = sp.to_csr()
  assert row_ptr == (0, 1, 3, 4)
  assert col_ind == (2, 0, 3, 3)
  # val_perm maps CSR slot -> COO position: sorted (row, col) order of the COO pattern above.
  assert csr_perm == (1, 2, 3, 0)
  assert tuple((sp.rows[i], sp.cols[i]) for i in csr_perm) == ((0, 2), (1, 0), (1, 3), (2, 3))
  np.testing.assert_array_equal(sc.SparsityPattern.from_csr(sp.shape, row_ptr, col_ind).to_mask(), sp.to_mask())

  col_ptr, row_ind, csc_perm = sp.to_csc()
  assert col_ptr == (0, 1, 1, 2, 4)
  assert row_ind == (1, 0, 1, 2)
  assert csc_perm == (2, 1, 3, 0)
  assert tuple((sp.cols[i], sp.rows[i]) for i in csc_perm) == ((0, 1), (2, 0), (3, 1), (3, 2))
  np.testing.assert_array_equal(sc.SparsityPattern.from_csc(sp.shape, col_ptr, row_ind).to_mask(), sp.to_mask())


def test_sparsity_type_compressed_format_errors() -> None:
  try:
    _ = sc.SparsityPattern.from_csr((2, 3), (0, 1), (0,))
  except ValueError as e:
    assert "row_ptr must have length 3" in str(e)
  else:  # pragma: no cover
    raise AssertionError("short CSR row pointer should fail")

  try:
    _ = sc.SparsityPattern.from_csc((2, 3), (0, 2, 1, 1), (0,))
  except ValueError as e:
    assert "col_ptr must be nondecreasing" in str(e)
  else:  # pragma: no cover
    raise AssertionError("invalid CSC column pointer should fail")

  try:
    _ = sc.SparsityPattern.from_csr((2, 3), (0, 1, 1), (3,))
  except ValueError as e:
    assert "CSR column indices out of bounds" in str(e)
  else:  # pragma: no cover
    raise AssertionError("out-of-bounds CSR column should fail")


def test_jacobian_sparsity_for_structural_ops() -> None:
  x = sc.sym("x", 4)
  y = sc.stack([x[0], x[2:4].sum(), sc.gather(x, [1, 3]).sum()])
  sp = sc.jacobian_sparsity(y, x)

  np.testing.assert_array_equal(
    sp.to_mask(),
    np.array(
      [
        [True, False, False, False],
        [False, False, True, True],
        [False, True, False, True],
      ]
    ),
  )


def test_jacobian_sparsity_tracks_concat_axis_layout() -> None:
  x = sc.sym("x", (2, 2))
  y = sc.concat([x[:, :1], x[:, 1:2]], axis=1)
  sp = sc.jacobian_sparsity(y, x)

  np.testing.assert_array_equal(sp.to_mask(), np.eye(4, dtype=bool))


def test_sparse_hessian_factory_returns_compact_values_with_sparsity_metadata() -> None:
  @sc.function("f")
  def f(x: sc.Vector3d) -> Annotated[sc.AnyTensor, "y"]:
    return x[0] * x[0] + x[1] * x[2]

  shf = sc.sparse_hessian(f, "y", "x")
  xv = np.array([2.0, 3.0, 4.0])

  assert as_concrete(shf).output_names == ("sphess_y_x_x",)
  assert as_concrete(shf).output_coloring_widths == (2,)
  shf_sparsity = shf.sparsity()
  assert shf_sparsity is not None
  assert shf_sparsity.rows == (0, 1, 2)
  assert shf_sparsity.cols == (0, 2, 1)
  np.testing.assert_allclose(sparse.coo_array(shf(xv)).toarray(), np.array([[2.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]))


@pytest.mark.parametrize("triangle", ("lower", "upper"))
def test_sparse_hessian_triangle_matches_masked_full(triangle: Triangle) -> None:
  x = sc.sym("triangle_x", 4)
  y = (x[0] * x[1]).sin() + (x[2] * x[3]).sin()
  full_expr = _sparse_hessian(y, x)
  triangle_expr = _sparse_hessian(y, x, triangle=triangle)
  selected_expr = full_expr.triangle(triangle)
  full_sp, triangle_sp = full_expr.sparsity, triangle_expr.sparsity
  keep = np.asarray(full_sp.rows) >= np.asarray(full_sp.cols) if triangle == "lower" else np.asarray(full_sp.rows) <= np.asarray(full_sp.cols)

  assert triangle_sp.rows == tuple(np.asarray(full_sp.rows)[keep])
  assert triangle_sp.cols == tuple(np.asarray(full_sp.cols)[keep])
  assert triangle_expr.coloring_width == selected_expr.coloring_width == full_expr.coloring_width
  assert selected_expr._compressed is full_expr._compressed
  np.testing.assert_array_equal(selected_expr._recovery, triangle_expr._recovery)

  @sc.function(f"triangle_expr_{triangle}")
  def value_fn(
    x: Annotated[sc.Vector4d, "triangle_x"],
  ) -> sc.Tup[
    Annotated[sc.DenseTensor, sc.TensorType(full_expr.values.shape), "full"],
    Annotated[sc.DenseTensor, sc.TensorType(triangle_expr.values.shape), "triangle"],
    Annotated[sc.DenseTensor, sc.TensorType(selected_expr.values.shape), "selected"],
  ]:
    y = (x[0] * x[1]).sin() + (x[2] * x[3]).sin()
    full = _sparse_hessian(y, x)
    return sc.tup(full.values, _sparse_hessian(y, x, triangle=triangle).values, full.triangle(triangle).values)

  full_values, triangle_values, selected_values = value_fn(np.array([0.2, 0.7, -0.3, 1.1]))
  np.testing.assert_allclose(triangle_values, full_values[keep], rtol=1e-10, atol=1e-10)
  np.testing.assert_allclose(selected_values, triangle_values, rtol=1e-10, atol=1e-10)

  @sc.function("triangle_fn")
  def fn(x: Annotated[sc.Vector4d, "triangle_x"]) -> Annotated[sc.AnyTensor, "y"]:
    return (x[0] * x[1]).sin() + (x[2] * x[3]).sin()

  full_fn = sc.sparse_hessian(fn, "y", "triangle_x", name=f"triangle_fn_full_{triangle}")
  triangle_fn = sc.sparse_hessian(fn, "y", "triangle_x", name=f"triangle_fn_{triangle}", triangle=triangle)
  assert as_concrete(full_fn).output_names == as_concrete(triangle_fn).output_names == ("sphess_y_triangle_x_triangle_x",)
  assert as_concrete(full_fn).output_coloring_widths == as_concrete(triangle_fn).output_coloring_widths
  full_fn_sp, triangle_fn_sp = as_concrete(full_fn).outputs[0].type.pattern, as_concrete(triangle_fn).outputs[0].type.pattern
  assert full_fn_sp is not None and triangle_fn_sp is not None
  assert triangle_fn_sp.rows == tuple(np.asarray(full_fn_sp.rows)[keep])
  assert triangle_fn_sp.cols == tuple(np.asarray(full_fn_sp.cols)[keep])
  full_dense = sparse.coo_array(full_fn(np.array([0.2, 0.7, -0.3, 1.1]))).toarray()
  np.testing.assert_allclose(
    sparse.coo_array(triangle_fn(np.array([0.2, 0.7, -0.3, 1.1]))).toarray(),
    np.tril(full_dense) if triangle == "lower" else np.triu(full_dense),
    rtol=1e-10,
    atol=1e-10,
  )


def test_sparse_lagrangian_hessian_uses_aux_output() -> None:
  @sc.function("nlp")
  def nlp(x: sc.Vector2d) -> sc.Tup[Annotated[sc.AnyTensor, "f"], Annotated[sc.AnyTensor, "g"]]:
    return sc.tup(x[0] * x[0], sc.stack([x[0] * x[1], x[1] * x[1]]))

  shf = sc.sparse_lagrangian_hessian(nlp, "x")

  assert as_concrete(shf).input_names == ("x", "lam:f", "lam:g")
  assert as_concrete(shf).output_names == ("sphess_gamma_x_x",)
  assert as_concrete(shf).output_coloring_widths == (2,)
  shf_sparsity = as_concrete(shf).outputs[0].type.pattern
  assert shf_sparsity is not None
  assert shf_sparsity.rows == (0, 0, 1, 1)
  assert shf_sparsity.cols == (0, 1, 0, 1)
  actual = sparse.coo_array(shf(*(np.array([2.0, 3.0]), (np.array(1.5), np.array([0.25, -0.5]))))).toarray()
  np.testing.assert_allclose(actual, np.array([[3.0, 0.25], [0.25, -1.0]]))


def test_sparse_lagrangian_hessian_through_vmap_matches_unrolled_dense_and_fd() -> None:
  mapped, unrolled = _mapped_sphess_fixture(3)
  mapped_sphess = mapped.factory("mapped_sphess_exact", ["z", "lam:f", "lam:g"], [sc.factory.SpHess("gamma", "z")], aux={"gamma": ["f", "g"]})
  unrolled_sphess = unrolled.factory("unrolled_sphess_exact", ["z", "lam:f", "lam:g"], [sc.factory.SpHess("gamma", "z")], aux={"gamma": ["f", "g"]})
  unrolled_hess = unrolled.factory("unrolled_hess_dense", ["z", "lam:f", "lam:g"], [sc.factory.Hess("gamma", "z")], aux={"gamma": ["f", "g"]})
  unrolled_grad = unrolled.factory("unrolled_grad_for_fd", ["z", "lam:f", "lam:g"], [sc.factory.Grad("gamma", "z")], aux={"gamma": ["f", "g"]})

  mapped_sp, unrolled_sp = as_concrete(mapped_sphess).outputs[0].type.pattern, as_concrete(unrolled_sphess).outputs[0].type.pattern
  assert mapped_sp is not None and unrolled_sp is not None
  assert mapped_sp is unrolled_sp
  assert set(zip(mapped_sp.rows, mapped_sp.cols)) == set(zip(mapped_sp.cols, mapped_sp.rows))

  zv = np.array([-0.7, 0.2, 0.4, -0.5, 0.8, 0.3])
  lam_f, lam_g = np.array(0.6), np.array([0.3, -0.8, 1.1])
  mapped_dense = mapped_sphess(*(zv, lam_f, lam_g)).toarray()
  unrolled_dense = unrolled_sphess(*(zv, lam_f, lam_g)).toarray()
  np.testing.assert_allclose(mapped_dense, unrolled_dense, rtol=1e-10, atol=1e-10)
  np.testing.assert_allclose(mapped_dense, unrolled_hess(*(zv, lam_f, lam_g)), rtol=1e-10, atol=1e-10)
  np.testing.assert_allclose(mapped_dense, finite_difference(lambda value: unrolled_grad(*(value, lam_f, lam_g)), zv), rtol=2e-5, atol=2e-6)


def test_mapped_sparse_hessian_multiplier_weighting_and_shared_fill() -> None:
  mapped, _ = _mapped_sphess_fixture(3)
  sphess = mapped.factory("mapped_sphess_weighting", ["z", "lam:f", "lam:g"], [sc.factory.SpHess("gamma", "z")], aux={"gamma": ["f", "g"]})
  sparsity = as_concrete(sphess).outputs[0].type.pattern
  assert sparsity is not None
  zv = np.array([-0.7, 0.2, 0.4, -0.5, 0.8, 0.3])
  lam_f, lam_g = np.array(0.6), np.array([0.3, -0.8, 1.1])
  base = sphess(*(zv, lam_f, lam_g)).toarray()
  changed_lam = lam_g.copy()
  changed_lam[1] += 0.7
  changed = sphess(*(zv, lam_f, changed_lam)).toarray()
  delta = changed - base
  np.testing.assert_allclose(delta[:2], 0.0, atol=1e-12)
  np.testing.assert_allclose(delta[4:], 0.0, atol=1e-12)
  assert np.any(np.abs(delta[2:4, 2:4]) > 1e-9)

  shared, shared_unrolled = _mapped_sphess_fixture(3, shared=True)
  shared_sphess = shared.factory("mapped_sphess_shared_fill", ["z", "lam:f", "lam:g"], [sc.factory.SpHess("gamma", "z")], aux={"gamma": ["f", "g"]})
  shared_unrolled_sphess = shared_unrolled.factory(
    "unrolled_sphess_shared_fill", ["z", "lam:f", "lam:g"], [sc.factory.SpHess("gamma", "z")], aux={"gamma": ["f", "g"]}
  )
  shared_sp, shared_unrolled_sp = as_concrete(shared_sphess).outputs[0].type.pattern, as_concrete(shared_unrolled_sphess).outputs[0].type.pattern
  assert shared_sp is not None and shared_unrolled_sp is not None
  assert shared_sp is shared_unrolled_sp
  shared_index = 6
  mask = _scatter_sparse(np.ones(shared_sp.nnz), shared_sp).astype(bool)
  assert np.all(mask[shared_index, :shared_index])
  assert np.all(mask[:shared_index, shared_index])
  # Values, not just pattern: a wrong-iteration sum or wrong per-instance multiplier in the
  # stride-0 adjoint reduction would keep the same mask, so pin the numbers with nonuniform lam:g.
  zv_shared = np.array([-0.7, 0.2, 0.4, -0.5, 0.8, 0.3, 0.9])
  lam_g_shared = np.array([0.7, -1.3, 0.45])
  shared_dense = shared_sphess(*(zv_shared, lam_f, lam_g_shared)).toarray()
  shared_unrolled_dense = shared_unrolled_sphess(*(zv_shared, lam_f, lam_g_shared)).toarray()
  np.testing.assert_allclose(shared_dense, shared_unrolled_dense, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("triangle", ("lower", "upper"))
def test_sparse_lagrangian_hessian_triangle_matches_masked_full_on_shared_vmap(triangle: Triangle) -> None:
  mapped, unrolled = _mapped_sphess_fixture(3, shared=True)
  full = mapped.factory(
    "shared_triangle_full",
    ["z", "lam:f", "lam:g"],
    [sc.factory.SpHess("gamma", "z")],
    aux={"gamma": ["f", "g"]},
  )
  triangle_fn = mapped.factory(
    f"shared_triangle_{triangle}",
    ["z", "lam:f", "lam:g"],
    [sc.factory.SpHess("gamma", "z", triangle=triangle)],
    aux={"gamma": ["f", "g"]},
  )
  unrolled_triangle = unrolled.factory(
    f"unrolled_triangle_{triangle}",
    ["z", "lam:f", "lam:g"],
    [sc.factory.SpHess("gamma", "z", triangle=triangle)],
    aux={"gamma": ["f", "g"]},
  )
  full_sp, triangle_sp = as_concrete(full).outputs[0].type.pattern, as_concrete(triangle_fn).outputs[0].type.pattern
  assert full_sp is not None and triangle_sp is not None
  rows, cols = np.asarray(full_sp.rows), np.asarray(full_sp.cols)
  keep = rows >= cols if triangle == "lower" else rows <= cols
  assert triangle_sp.rows == tuple(rows[keep])
  assert triangle_sp.cols == tuple(cols[keep])
  assert as_concrete(triangle_fn).output_coloring_widths == as_concrete(full).output_coloring_widths

  unrolled_sp = as_concrete(unrolled_triangle).outputs[0].type.pattern
  assert unrolled_sp is not None
  assert unrolled_sp.rows == triangle_sp.rows
  assert unrolled_sp.cols == triangle_sp.cols

  zv = np.array([-0.7, 0.2, 0.4, -0.5, 0.8, 0.3, 0.9])
  lam_f = np.array(0.6)
  lam_g = np.array([0.7, -1.3, 0.45])
  full_dense = full(*(zv, lam_f, lam_g)).toarray()
  triangle_values = triangle_fn(*(zv, lam_f, lam_g))
  unrolled_values = unrolled_triangle(*(zv, lam_f, lam_g))
  np.testing.assert_allclose(triangle_values.toarray(), np.tril(full_dense) if triangle == "lower" else np.triu(full_dense), rtol=1e-10, atol=1e-10)
  np.testing.assert_allclose(triangle_values.data, unrolled_values.data, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("triangle", ("diagonal", None, 1))
def test_sparse_hessian_rejects_invalid_triangle(triangle: object) -> None:
  x = sc.sym("invalid_triangle_x", 2)
  y = x[0] * x[1]
  invalid_triangle = cast(Triangle, triangle)
  with pytest.raises(ValueError, match="triangle must be one of"):
    sc.sparse_hessian(y, x, triangle=invalid_triangle)

  @sc.function("invalid_triangle")
  def fn(x: Annotated[sc.Vector2d, "invalid_triangle_x"]) -> Annotated[sc.AnyTensor, "y"]:
    return x[0] * x[1]

  with pytest.raises(ValueError, match="triangle must be one of"):
    sc.sparse_hessian(fn, "y", "invalid_triangle_x", triangle=invalid_triangle)


def test_spjac_factory_returns_compact_values_with_sparsity_metadata() -> None:
  @sc.function("f")
  def f(x: sc.Vector4d) -> Annotated[sc.AnyTensor, "y"]:
    return sc.stack([x[0], x[2:4].sum(), x[1]])

  spjf = sc.sparse_jacobian(f, "y", "x")
  xv = np.array([1.0, 2.0, 3.0, 4.0])

  assert as_concrete(spjf).output_names == ("spjac_y_x",)
  assert as_concrete(spjf).output_coloring_widths == (2,)
  spjf_sparsity = spjf.sparsity()
  assert spjf_sparsity is not None
  assert spjf_sparsity.rows == (0, 1, 1, 2)
  assert spjf_sparsity.cols == (0, 2, 3, 1)
  np.testing.assert_allclose(sparse.coo_array(spjf(xv)).toarray(), np.array([[1.0, 0, 0, 0], [0, 0, 1, 1], [0, 1, 0, 0]]))


def test_sparse_jacobian_preserves_constructed_local_coloring_width() -> None:
  @sc.function("two_formal_piece")
  def piece(inputs: sc.Tup[Annotated[sc.Vector1d, "a"], Annotated[sc.Vector1d, "b"]]) -> Annotated[sc.AnyTensor, "y"]:
    return sc.stack([inputs[0], inputs[1]])

  z = sc.sym("z", 5)
  mapped_expr = _mapped_call(piece, 4, [(z, 0, 1), (z, 1, 1)])

  @sc.function("two_formal_mapped")
  def mapped(z: sc.Vector5d) -> Annotated[sc.AnyTensor, "y"]:
    return _mapped_call(piece, 4, [(z, 0, 1), (z, 1, 1)])

  sj = _sparse_jacobian(mapped_expr, z)

  np.testing.assert_array_equal(sj.sparsity.to_mask(), sc.jacobian_sparsity(mapped_expr, z).to_mask())
  assert sj.coloring_width == 2
  assert max(sc.column_coloring(sj.sparsity), default=-1) + 1 == 1

  built = mapped.factory("two_formal_spjac", ["z"], [sc.factory.SpJac("y", "z")])
  assert as_concrete(built).output_coloring_widths == (2,)


def test_column_coloring_groups_nonoverlapping_columns() -> None:
  sp = sc.SparsityPattern.from_mask(
    np.array(
      [
        [True, False, True, False],
        [False, True, False, True],
        [False, False, True, False],
      ]
    )
  )
  colors = sc.column_coloring(sp)

  assert colors == (0, 0, 1, 1)
  assert sc.color_groups(colors) == ((0, 1), (2, 3))


def test_column_coloring_counts_distinct_columns_in_a_full_row() -> None:
  pattern = sc.SparsityPattern((4, 3), (3, 0, 3), (1, 2, 0))
  # A repeated coordinate leaves row 3 one column short of full.
  object.__setattr__(pattern, "rows", (*pattern.rows, 3))
  object.__setattr__(pattern, "cols", (*pattern.cols, 0))
  assert sc.column_coloring(pattern) == (0, 1, 0)
  object.__setattr__(pattern, "rows", (*pattern.rows, 3))
  object.__setattr__(pattern, "cols", (*pattern.cols, 2))
  assert sc.column_coloring(pattern) == (0, 1, 2)
  assert sc.column_coloring(sc.SparsityPattern.empty((0, 3))) == (0, 0, 0)
  assert sc.column_coloring(sc.SparsityPattern.empty((3, 0))) == ()


def test_jacobian_sparsity_for_matmul_and_call_chain_rule() -> None:
  x = sc.sym("x", 3)
  a = sc.const(np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]))
  y = a @ x
  np.testing.assert_array_equal(sc.jacobian_sparsity(y, x).to_mask(), np.ones((2, 3), dtype=bool))

  @sc.function("inner")
  def inner(u: sc.Vector2d) -> Annotated[sc.AnyTensor, "y"]:
    return sc.stack([u[0], u[0] + u[1]])

  z = sc.sym("z", 3)
  inner_z = inner(sc.gather(z, [2, 0]))

  np.testing.assert_array_equal(
    sc.jacobian_sparsity(inner_z, z).to_mask(),
    np.array(
      [
        [False, False, True],
        [True, False, True],
      ]
    ),
  )


def test_dependency_composition_keeps_exactly_256_shared_paths() -> None:
  @sc.function("shared_256_inner")
  def inner(u: Annotated[sc.VectorXd, 256]) -> Annotated[sc.AnyTensor, "y"]:
    return u.sum()

  x = sc.sym("x", 1)
  y = inner(x + np.zeros(256))

  np.testing.assert_array_equal(sc.jacobian_sparsity(y, x).to_mask(), np.ones((1, 1), dtype=bool))

  @sc.function("shared_256_jac")
  def f(x: sc.Vector1d) -> sc.Tup[Annotated[sc.Vector1d, "colored"], Annotated[sc.Vector1d, "reference"]]:
    y = inner(x + np.zeros(256))
    return sc.tup(sc.values(sc.sparse_jacobian_colored(y, x)), sc.values(sc.sparse_jacobian_reference(y, x)))

  colored_values, reference_values = f(np.array([2.0]))
  np.testing.assert_allclose(colored_values, np.array([256.0]))
  np.testing.assert_allclose(colored_values, reference_values)


def test_column_coloring_detects_exactly_256_shared_rows() -> None:
  sparsity = sc.SparsityPattern.from_mask(np.ones((256, 2), dtype=bool))

  assert sc.column_coloring(sparsity) == (0, 1)


def test_star_coloring_is_not_distance_two_coloring() -> None:
  sparsity = sc.SparsityPattern.from_mask(
    np.array(
      [
        [True, False, True],
        [False, True, True],
        [True, True, True],
      ]
    )
  )

  colors = sc.star_coloring(sparsity)

  assert colors[0] == colors[1]
  assert colors[0] != colors[2]


def test_star_coloring_rejects_bicolored_four_vertex_path() -> None:
  path = sc.SparsityPattern.from_mask(
    np.array(
      [
        [True, True, False, False],
        [True, True, True, False],
        [False, True, True, True],
        [False, False, True, True],
      ]
    )
  )

  colors = sc.star_coloring(path)

  assert colors == (0, 1, 0, 2)
  assert colors != (0, 1, 0, 1)
  # The only simple three-edge path is 0--1--2--3. A star coloring cannot use
  # just two alternating colors on that path.
  assert not (colors[0] == colors[2] and colors[1] == colors[3] and colors[0] != colors[1])


def test_star_coloring_rejects_non_square_and_symmetrizes_asymmetric_graphs() -> None:
  with pytest.raises(ValueError, match="square"):
    sc.star_coloring(sc.SparsityPattern.from_mask(np.ones((2, 3), dtype=bool)))

  from scaly.ad.sparsity import _symmetrize_sparsity

  asymmetric = sc.SparsityPattern.from_mask(
    np.array(
      [
        [True, True, False],
        [False, True, True],
        [False, False, True],
      ]
    )
  )
  symmetric = _symmetrize_sparsity(asymmetric)
  np.testing.assert_array_equal(
    symmetric.to_mask(),
    np.array(
      [
        [True, True, False],
        [True, True, True],
        [False, True, True],
      ]
    ),
  )
  colors = sc.star_coloring(asymmetric)
  assert colors[0] == colors[2] != colors[1]


def _check_star_coloring(size: int, entries: list[tuple[int, int]], *, numerical: bool = False) -> None:
  rows, cols = zip(*entries, strict=True) if entries else ((), ())
  # The public constructor rejects duplicate coordinates. The coloring and recovery also deduplicate edges.
  pattern = sc.SparsityPattern.empty((size, size))
  object.__setattr__(pattern, "rows", rows)
  object.__setattr__(pattern, "cols", cols)
  neighbors: list[set[int]] = [set() for _ in range(size)]
  for row, col in entries:
    if row != col:
      neighbors[row].add(col)
      neighbors[col].add(row)

  expected: list[int] = []
  for vertex, adjacent in enumerate(neighbors):
    preceding = [u for u in adjacent if u < vertex]
    forbidden = {expected[u] for u in preceding}
    for u in preceding:
      same_color = any(x != u and expected[x] == expected[u] for x in preceding)
      forbidden.update(
        expected[w]
        for w in neighbors[u]
        if w < vertex and (same_color or any(x != u and x < vertex and expected[x] == expected[u] for x in neighbors[w]))
      )
    expected.append(next(c for c in range(size) if c not in forbidden))

  colors = sc.star_coloring(pattern)
  assert colors == tuple(expected)
  ncolors = max(expected, default=-1) + 1
  recovery = []
  for row, col in entries:
    if row != col and sum(expected[u] == expected[col] for u in neighbors[row]) != 1:
      assert sum(expected[u] == expected[row] for u in neighbors[col]) == 1
      row, col = col, row
    recovery.append(row * ncolors + expected[col])
  actual = _star_recovery_indices(pattern, colors)
  np.testing.assert_array_equal(actual, recovery)
  if numerical and entries:
    row_indices, col_indices = np.asarray(rows), np.asarray(cols)
    matrix = np.zeros((size, size))
    for row, col in entries:
      matrix[row, col] = matrix[col, row] = (min(row, col) + 1) * (max(row, col) + 1)
    compressed = matrix @ np.eye(ncolors)[np.asarray(colors)]
    np.testing.assert_array_equal(compressed.ravel()[actual], matrix[row_indices, col_indices])


@pytest.mark.nightly
def test_star_coloring_and_recovery_on_all_small_graphs() -> None:
  from itertools import combinations

  for size in range(7):
    edges = list(combinations(range(size), 2))
    for bits in range(1 << len(edges)):
      _check_star_coloring(size, [edge for i, edge in enumerate(edges) if bits & (1 << i)])


def test_star_coloring_and_recovery_on_mixed_patterns() -> None:
  rng = np.random.default_rng(42)
  for size in (0, 1, 8):
    _check_star_coloring(size, [])
    _check_star_coloring(size, [(i, i) for i in range(size)])
  for _ in range(100):
    size = int(rng.integers(3, 25))
    entries = [(int(r), int(c)) for r, c in np.argwhere(rng.random((size, size)) < rng.uniform(0.05, 0.8))]
    for triangle in (entries, [(r, c) for r, c in entries if r >= c], [(r, c) for r, c in entries if r <= c]):
      _check_star_coloring(size, triangle[::-1] + triangle[:5], numerical=True)


@pytest.mark.parametrize("operation", ["star", "recover", "column"])
def test_coloring_work_scales_with_entries(operation: str) -> None:
  import sys

  def count_work(size: int) -> int:
    pattern = sc.SparsityPattern((size, size), (0,) * size, tuple(range(size)))
    color_globals = _star_recovery_indices.__globals__ if operation == "recover" else sc.star_coloring.__globals__
    lines = 0

    def trace_lines(frame, event, arg):
      nonlocal lines
      if event == "line":
        lines += 1
      return trace_lines

    def trace_calls(frame, event, arg):
      return trace_lines if frame.f_globals is color_globals else None

    previous_trace = sys.gettrace()
    sys.settrace(trace_calls)
    try:
      if operation == "recover":
        _star_recovery_indices(pattern, (0,) + (1,) * (size - 1))
      elif operation == "star":
        sc.star_coloring(pattern)
      else:
        sc.column_coloring(pattern)
    finally:
      sys.settrace(previous_trace)
    return lines

  assert count_work(256) < 6 * count_work(64)


def test_shared_fill_star_hessian_matches_one_sided_and_dense() -> None:
  star_widths: list[int] = []
  one_sided_widths: list[int] = []

  for length in (1, 2, 4):
    mapped, _ = _mapped_sphess_fixture(length, shared=True)
    z = as_concrete(mapped).inputs[0]
    lam_f = sc.sym(f"shared_fill_lam_f_{length}")
    lam_g = sc.sym(f"shared_fill_lam_g_{length}", length)
    lagrangian = as_concrete(mapped).outputs[0] * lam_f + (as_concrete(mapped).outputs[1] * lam_g).sum()
    gradient = sc.gradient(lagrangian, z).reshape((z.size,))
    one_sided = _colored(gradient, z)
    star = _sparse_hessian(lagrangian, z)

    assert one_sided.sparsity == star.sparsity
    assert star.coloring_width is not None
    assert one_sided.coloring_width is not None
    star_widths.append(star.coloring_width)
    one_sided_widths.append(one_sided.coloring_width)

    @sc.function(f"shared_fill_differential_{length}")
    def fn(
      inputs: sc.Tup[Annotated[sc.VectorXd, z.size, "z"], Annotated[sc.Scalar64, "lam_f"], Annotated[sc.VectorXd, length, "lam_g"]],
    ) -> sc.Tup[
      Annotated[sc.DenseTensor, sc.TensorType(star.values.shape), "star_values"],
      Annotated[sc.DenseTensor, sc.TensorType(one_sided.values.shape), "one_sided_values"],
      Annotated[sc.MatrixXd, (z.size, z.size), "star"],
      Annotated[sc.MatrixXd, (z.size, z.size), "one_sided"],
      Annotated[sc.MatrixXd, (z.size, z.size), "dense"],
    ]:
      z, lam_f, lam_g = inputs
      mapped_f, mapped_g = mapped(z)
      lagrangian = mapped_f * lam_f + (mapped_g * lam_g).sum()
      one_sided = sc.sparse_jacobian_colored(sc.gradient(lagrangian, z).reshape((z.size,)), z)
      star = sc.sparse_hessian(lagrangian, z)
      return sc.tup(sc.values(star), sc.values(one_sided), sc.to_dense(star), sc.to_dense(one_sided), sc.hessian(lagrangian, z))

    zv = np.random.default_rng(length).normal(size=z.size)
    lam_fv = np.array(0.6)
    lam_gv = np.random.default_rng(length + 10).normal(size=length)
    star_values, one_sided_values, star_dense, one_sided_dense, dense_value = fn((zv, lam_fv, lam_gv))
    np.testing.assert_allclose(star_values, one_sided_values, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(star_dense, one_sided_dense, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(star_dense, dense_value, rtol=1e-10, atol=1e-10)

  assert len(set(star_widths)) == 1
  assert star_widths[0] == 3
  assert one_sided_widths[-1] > one_sided_widths[0]


@pytest.mark.parametrize("mapped", [False, True])
def test_nested_callee_sparsity_is_analyzed_once_per_variable(monkeypatch, mapped: bool) -> None:
  from collections import Counter

  from scaly.ad import sparsity as analysis

  @sc.function("mask_leaf")
  def leaf(x: sc.Vector2d, y: sc.Vector2d) -> Annotated[sc.Vector2d, "out"]:
    return sc.stack([x[0] * y[1], x[1]])

  @sc.function("mask_nested")
  def nested(x: sc.Vector2d, y: sc.Vector2d) -> Annotated[sc.Vector2d, "out"]:
    return leaf(x, y) + leaf(y, x)

  z = sc.sym("mask_z", 8)
  output = _mapped_call(nested, 2, [(z, 0, 4), (z, 2, 4)]) if mapped else sc.concat([nested(*(z[:2], z[2:4])), nested(*(z[4:6], z[6:8]))])
  visits = Counter()
  original = analysis._jac_mask_uncached

  def counted(expr, wrt, memo):
    visits[expr.id, wrt.id, memo.support_of] += 1
    return original(expr, wrt, memo)

  monkeypatch.setattr(analysis, "_jac_mask_uncached", counted)
  mask = analysis.jacobian_sparsity(output, z).to_mask()
  block = np.array([[True, True, True, True], [False, True, False, True]])
  expected = np.zeros((4, 8), dtype=bool)
  expected[:2, :4] = block
  expected[2:, 4:] = block
  np.testing.assert_array_equal(mask, expected)
  assert max(visits.values()) == 1
  assert len({key[2] for key in visits}) == 3
  values = np.arange(1.0, 9.0)

  @sc.function("nested_mask_values")
  def fn(actual: Annotated[sc.VectorXd, 8, "z"]) -> Annotated[sc.Vector4d, "out"]:
    return (
      sc.vmap(nested, 2)(sc.window(actual, 0, 4), sc.window(actual, 2, 4)).ravel()
      if mapped
      else sc.concat([nested(actual[:2], actual[2:4]), nested(actual[4:6], actual[6:8])])
    )

  reference = np.array([[a * d + c * b, b + d] for a, b, c, d in values.reshape(2, 4)])
  np.testing.assert_array_equal(fn(values), reference.reshape(-1))


@pytest.mark.parametrize("walk", ["depends", "jac_mask", "structural_key"])
def test_deep_euler_graph(walk) -> None:
  from scaly.ad.sparsity import _depends_on, _jac_mask

  x = sc.sym("deep_euler_x", 2)
  y = x
  steps, dt = 800, 0.001
  rates = np.array([0.2, -0.1])
  for _ in range(steps):
    y = y + dt * rates * y
  if walk == "depends":
    memo = {}
    assert _depends_on(y, x, memo)
    assert not _depends_on(y, sc.sym("deep_euler_unrelated", 2), memo)
  elif walk == "jac_mask":
    expected_jac = np.diag((1 + dt * rates) ** steps)
    np.testing.assert_array_equal(_jac_mask(y, x, {}).toarray(), expected_jac != 0)
  else:
    key = y.structural_key()
    assert key is y.structural_key()
    for _ in range(steps):
      assert key[0] == "add"
      key = key[-1][0]
    assert key[0] == "input"
    assert key[1] == x.name


def test_deep_callee_masks_skip_inactive_solver_parameters() -> None:
  from scaly.ad.sparsity import jacobian_sparsity

  p, x = sc.sym("deep_callee_p", 2), sc.sym("deep_callee_x", 2)
  solver = sc.extern(
    sc.CLibrary("deep_callee_solver"), "deep_callee_solver", inputs=(Annotated[sc.Vector2d, "p"],), outputs=Annotated[sc.Vector2d, "y"]
  )(p)
  fn = ConcreteFunction._from_exprs("deep_callee_base", [p, x], [solver + x], ["p", "x"], ["y"])
  result = fn(sc.const(np.zeros(2)), x)
  for i in range(800):
    fn = ConcreteFunction._from_exprs(f"deep_callee_{i}", [x], [result], ["x"], ["y"])
    result = fn(x)
  np.testing.assert_array_equal(jacobian_sparsity(result, x).to_mask(), np.eye(2, dtype=bool))


@pytest.mark.parametrize("shapes", SHAPES)
@pytest.mark.parametrize("left", [False, True])
def test_sparsity_finite_difference(shapes, left):
  from scaly.ad.sparsity import jacobian_sparsity

  a, b = shapes
  rng = np.random.default_rng(69)
  x, y = rng.normal(size=a), rng.normal(size=b)
  x[x < 0] = 0
  y[y < 0] = 0
  variable = sc.sym("variable", a if left else b)
  expression = variable @ sc.const(y) if left else sc.const(x) @ variable
  pattern = jacobian_sparsity(expression, variable)
  actual = np.zeros(pattern.shape, dtype=bool)
  actual[pattern.rows, pattern.cols] = True
  expected = np.zeros(pattern.shape, dtype=bool)
  for column in range(variable.size):
    delta = np.zeros(variable.shape)
    delta.reshape(-1)[column] = 1e-5
    high = np.matmul(x + delta, y) if left else np.matmul(x, y + delta)
    low = np.matmul(x - delta, y) if left else np.matmul(x, y - delta)
    expected[:, column] = np.abs((high - low).reshape(-1)) > 1e-10
  np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("shapes,left", [(((32, 40, 40), (32, 40, 40)), True), (((40, 40), (2, 16, 40, 40)), False), (((32, 40, 40), (40,)), True)])
def test_batched_matmul_sparsity_memory_follows_active_entries(shapes, left) -> None:
  import tracemalloc

  a, b = shapes
  s = sc.sym("two_active_entries", 2)
  seeds = np.zeros((2, *(a if left else b)))
  seeds[(0,) * seeds.ndim] = seeds[(1, *(-1,) * (seeds.ndim - 1))] = 1
  other = sc.const(np.ones(b if left else a))
  operand = sc.sym("batched_operand", a if left else b) + s[0] * sc.const(seeds[0]) + s[1] * sc.const(seeds[1])
  product = operand @ other if left else other @ operand
  tracemalloc.start()
  try:
    pattern = sc.jacobian_sparsity(product, s)
    peak = tracemalloc.get_traced_memory()[1]
  finally:
    tracemalloc.stop()
  expected = np.stack([(seed @ np.ones(b) if left else np.ones(a) @ seed).reshape(-1) for seed in seeds], axis=1) != 0
  np.testing.assert_array_equal(pattern.to_mask(), expected)
  # Building the full list of product terms peaks above 5 MB in each case.
  assert peak < 2_000_000


@pytest.mark.parametrize("sampled", [False, True])
def test_matmul_sparsity_memory_ignores_unused_width(sampled) -> None:
  import tracemalloc

  from scaly.ir.expr import matmul

  width = 1_000_000
  s = sc.sym("narrow_active")
  if sampled:
    product = matmul(s.reshape((1, 1, 1)), sc.sym("wide_row", (1, 1, width)), sampled=CanonicalPattern((1, width), (0,), (0,)))
  else:
    product = _scatter_zero(s.reshape((1,)), [0], (1, 1, width)) @ _scatter_zero(sc.const([1.0]), [0], (1, width, 1))
  tracemalloc.start()
  try:
    pattern = sc.jacobian_sparsity(product, s)
    peak = tracemalloc.get_traced_memory()[1]
  finally:
    tracemalloc.stop()
  assert (pattern.rows, pattern.cols) == ((0,), (0,))
  # A dense row of the contraction or of the output takes 8 MB.
  assert peak < 2_000_000


@pytest.mark.parametrize("dense", [False, True])
@pytest.mark.parametrize("left", [False, True])
def test_batched_sampled_matmul_sparsity_matches_numpy(left, dense) -> None:
  from scaly.ir.expr import matmul

  rng = np.random.default_rng(403)
  a, b = ((2, 1, 3, 4), (3, 4, 5)) if left else ((3, 3, 4), (2, 1, 4, 5))
  coefficient = np.ones(b if left else a) if dense else rng.integers(0, 2, size=b if left else a).astype(float)
  sample = rng.random((3, 5)) < 0.5
  variable = sc.sym("sampled_variable", a if left else b)
  other = sc.sym("sampled_coefficient", b if left else a) if dense else sc.const(coefficient)
  pattern = sc.SparsityPattern.from_mask(sample).canonicalize()[0]
  product = matmul(variable, other, sampled=pattern) if left else matmul(other, variable, sampled=pattern)
  basis = np.eye(variable.size).reshape((variable.size, *variable.shape))
  expected = np.stack([((seed @ coefficient if left else coefficient @ seed) * sample).reshape(-1) for seed in basis], axis=1) != 0
  np.testing.assert_array_equal(sc.jacobian_sparsity(product, variable).to_mask(), expected)


@pytest.mark.parametrize("left", [False, True])
def test_conditioned_sampled_matmul_sparsity_skips_disabled_terms(left) -> None:
  from scaly.ir.expr import matmul

  rng = np.random.default_rng(403)
  full = sc.SparsityPattern.from_mask(np.ones((3, 3), dtype=bool)).canonicalize()[0]
  keep_x, keep_y, sample = (rng.random((3, 3)) < 0.5 for _ in range(3))
  variable = sc.sym("conditioned_variable", 9)
  operand, other = sc.pack(variable, full), sc.pack(sc.const(np.ones(9)), full)
  condition_x, condition_y = (sc.pack(sc.const(keep.ravel(), dtype="bool"), full) for keep in (keep_x, keep_y))
  pattern = sc.SparsityPattern.from_mask(sample).canonicalize()[0]
  product = matmul(*((operand, other) if left else (other, operand)), sampled=pattern, conditions=(condition_x, condition_y))
  basis = np.eye(9).reshape((9, 3, 3))
  expected = np.stack([(((seed * keep_x) @ keep_y if left else keep_x @ (seed * keep_y)) * sample).reshape(-1) for seed in basis], axis=1) != 0
  np.testing.assert_array_equal(sc.jacobian_sparsity(product, variable).to_mask(), expected)
