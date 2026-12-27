"""Stored-pattern identity, storage and fixed expression rules against NumPy references."""

import copy
import gc
import pickle
import subprocess
import sys
import weakref
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, fields
from threading import Barrier, Event
from typing import Annotated

import numpy as np
import pytest

import scaly as sc
from scaly.function.concrete import ConcreteFunction
from scaly.ir.expr import Expr, ExprOp, _attrs_key, binary, format_expr, matmul, pack, substitute, unary
from scaly.ir.expr_spec import verify_expr
from scaly.ir.spec import VerifyError
from scaly.ir.text import render_expr_assembly, type_asm
from scaly.ir.types import CanonicalPattern, SparsityPattern, TensorType, dtypes
from scaly.passes.expr import cse_many


def _pattern(mask: np.ndarray) -> CanonicalPattern:
  return SparsityPattern.from_mask(mask).canonicalize()[0]


def _input(name: str, mask: np.ndarray, batch: tuple[int, ...] = ()) -> Expr:
  return Expr(ExprOp.INPUT, type=TensorType((*batch, *mask.shape), pattern=_pattern(mask)), name=name)


def _forge(node: Expr, **changes) -> Expr:
  forged = object.__new__(Expr)
  for field in fields(Expr):
    object.__setattr__(forged, field.name, changes.get(field.name, getattr(node, field.name)))
  return forged


def test_sampled_matmul_has_an_explicit_fixed_pattern_and_verifies_it():
  a = _input("sample_a", np.eye(3, dtype=bool))
  b = _input("sample_b", np.ones((3, 2), dtype=bool))
  sample = CanonicalPattern((3, 2), (0, 1), (1, 0))
  product = matmul(a, b, sampled=sample)
  assert product.type.pattern is sample and product.type.storage_size == 2
  assert product is matmul(a, b, sampled=sample)
  verify_expr(product)
  forged = _forge(product, type=TensorType(product.shape, pattern=CanonicalPattern((3, 2), (2,), (1,))))
  with pytest.raises(VerifyError, match="stored-pattern"):
    verify_expr(forged)
  for x, y, requested in (
    (Expr(ExprOp.INPUT, type=TensorType(a.shape), name="dense_sample_a"), b, sample),
    (a, b, CanonicalPattern((2, 3), (0,), (0,))),
  ):
    with pytest.raises(ValueError, match="sampled MATMUL"):
      matmul(x, y, sampled=requested)
  diagonal = _pattern(np.eye(3, dtype=bool))
  conditioned = matmul(a, b, sampled=sample, conditions=(pack(Expr.const(np.ones(3, dtype=bool)), diagonal), None))
  verify_expr(conditioned)
  floating = pack(Expr.const(np.ones(3)), diagonal)
  with pytest.raises(VerifyError, match="MATMUL conditions"):
    verify_expr(_forge(conditioned, args=(a, b, floating, conditioned.args[3])))


def test_canonicalization_preserves_value_permutation_and_explicit_zeros() -> None:
  arbitrary = SparsityPattern((3, 3), (2, 0, 1), (0, 2, 1))
  values = np.array([0.0, 7.0, 4.0])
  pattern, perm = arbitrary.canonicalize()
  assert pattern.rows == (0, 1, 2) and pattern.cols == (2, 1, 0)
  assert perm == (1, 2, 0)
  assert arbitrary.rows == (2, 0, 1)
  expected = np.zeros((3, 3))
  expected[arbitrary.rows, arbitrary.cols] = values
  actual = np.zeros((3, 3))
  actual[pattern.rows, pattern.cols] = values[list(perm)]
  np.testing.assert_array_equal(actual, expected)
  assert pattern.nnz == 3
  assert CanonicalPattern((3, 3), (1, 2, 0), (1, 0, 2)) is pattern
  assert pattern.digest == arbitrary.canonicalize()[0].digest
  assert _attrs_key({"pattern": pattern}) == (("pattern", pattern),)
  assert CanonicalPattern.__eq__ is object.__eq__
  assert CanonicalPattern.__hash__ is object.__hash__
  with pytest.raises(FrozenInstanceError):
    pattern.rows = ()  # ty: ignore[invalid-assignment]
  reference = weakref.ref(CanonicalPattern((91, 17), (90,), (16,)))
  gc.collect()
  assert reference() is None


@pytest.mark.parametrize("shape", [(3,), (2, 3), (0, 2, 3), (4, 5, 2, 3)])
def test_tensor_storage_shape_and_size(shape: tuple[int, ...]) -> None:
  dense = TensorType(shape)
  assert dense.storage_shape == shape and dense.storage_size == dense.size
  pattern = CanonicalPattern((2, 3), (0, 1), (2, 0))
  if len(shape) < 2:
    with pytest.raises(ValueError, match="last two axes"):
      TensorType(shape, pattern=pattern)
  else:
    typed = TensorType(shape, pattern=pattern)
    assert typed.size == int(np.prod(shape))
    assert typed.storage_shape == (*shape[:-2], 2)
    assert typed.storage_size == int(np.prod((*shape[:-2], 2)))
    assert typed.pattern is pattern
  assert TensorType((7, 2, 3), pattern=CanonicalPattern((2, 3), (), ())).storage_size == 0
  with pytest.raises(ValueError, match="last two axes"):
    TensorType((2, 4), pattern=pattern)
  with pytest.raises(TypeError, match="canonical"):
    TensorType((2, 3), pattern=SparsityPattern((2, 3), (), ()))  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize("op,reference", [(ExprOp.ADD, np.logical_or), (ExprOp.MUL, np.logical_and)])
def test_binary_patterns_match_numpy(op: ExprOp, reference) -> None:
  rng = np.random.default_rng(39)
  for _ in range(30):
    a, b = rng.random((4, 5)) < 0.35, rng.random((4, 5)) < 0.35
    x, y = _input("pattern_a", a), _input("pattern_b", b)
    result = binary(op, x, y)
    assert result.type.pattern is _pattern(reference(a, b))
    assert result.type.storage_size == int(reference(a, b).sum())
    verify_expr(result)


def test_combining_a_pattern_with_itself_skips_canonicalization(monkeypatch) -> None:
  x = _input("same_pattern_arithmetic", np.eye(32, dtype=bool))
  checks = 0
  validate = SparsityPattern.__post_init__

  def count_validation(pattern):
    nonlocal checks
    checks += 1
    validate(pattern)

  monkeypatch.setattr(SparsityPattern, "__post_init__", count_validation)
  results = (x + x, x * x)
  assert all(result.type.pattern is x.type.pattern for result in results)
  verify_expr(results)
  assert checks == 0


def test_sparse_slices_project_the_stored_pattern_like_numpy() -> None:
  mask = np.array([[True, False, True], [False, True, False]])
  for matrix in (mask, mask[:, :1], mask[:0], mask[:, :0], np.zeros_like(mask)):
    for batch in ((4, 1), (0, 1)):
      x = _input("slice_pattern", matrix, batch)
      stored = np.broadcast_to(matrix, x.shape)
      indices = [
        np.s_[:, :, :],
        np.s_[-10:10:2, ..., -9:9],
        np.s_[::-1, :, 0 : matrix.shape[0] : 1, : matrix.shape[1]],
        np.s_[:0, ...],
        np.s_[..., ::-1],
        np.s_[..., :0, :],
      ]
      if batch[0]:
        indices.append(np.s_[-1, 0, ...])
      if matrix.shape[0]:
        indices.append(np.s_[:, :, -1, :])
      if matrix.shape[0] and matrix.shape[1]:
        indices.append(np.s_[..., -1, 0])
      if batch[0] and matrix.shape[1]:
        indices.append(np.s_[-1, 0, :, -1])
      for index in indices:
        expected = stored[index]
        result = x[index]
        assert result.shape == expected.shape
        pattern = _pattern(np.asarray(expected.any(axis=tuple(range(expected.ndim - 2))))) if expected.ndim >= 2 else None
        assert result.type.pattern is pattern
        verify_expr(result)


def test_slicing_sparse_batch_axes_does_not_enumerate_coordinates(monkeypatch) -> None:
  from scaly.ir import expr

  x = _input("slice_pattern_work", np.eye(16, dtype=bool), (32,))
  work = 0
  stored_indices = expr.stored_indices

  def count_entries(type_):
    nonlocal work
    entries = stored_indices(type_)
    work += len(entries)
    return entries

  monkeypatch.setattr(expr, "stored_indices", count_entries)
  stages = tuple(x[i, 0:16, -16:16] for i in range(-x.shape[0], 0))
  assert all(stage.type.pattern is x.type.pattern for stage in stages)
  verify_expr(stages)
  assert work == 0


def test_broadcasting_shares_batch_pattern_and_expands_matrix_axes() -> None:
  a = np.array([[True, False, True]])
  b = np.array([[False], [True]])
  x, y = _input("broadcast_a", a, (4, 1)), _input("broadcast_b", b, (3,))
  result = x * y
  assert result.shape == (4, 3, 2, 3)
  assert result.type.pattern is _pattern(a & b)
  assert result.type.storage_shape == (4, 3, 2)
  dense = Expr.sym("broadcast_dense", (2, 3))
  assert (result * dense).type.pattern is result.type.pattern
  assert (x + dense).type.pattern is _pattern(np.ones((2, 3), dtype=bool))
  assert (x * 0.0).type.pattern is x.type.pattern
  verify_expr(result)


def test_reductions_project_patterns_without_using_numerical_support() -> None:
  mask = np.array([[True, False, True], [False, False, False]])
  x = _input("reduce_pattern", mask, (4,))
  assert x.sum(0).type.pattern is x.type.pattern
  assert x.sum((1, 2)).type.pattern is None
  assert x.sum(1).type.pattern is _pattern(np.broadcast_to(mask.any(axis=0), (4, 3)))
  assert x.sum(2).type.pattern is _pattern(np.broadcast_to(mask.any(axis=1), (4, 2)))
  for result in (x.sum(0), x.sum(1), x.sum(2), x.sum((1, 2)), x.sum(1, keepdims=True), (x * 0).sum(0)):
    verify_expr(result)
  assert (x * 0).sum(0).type.pattern is x.type.pattern
  assert x.mean(0).type.pattern is x.type.pattern


def test_matmul_pattern_is_boolean_product_including_empty_and_dense_operands() -> None:
  rng = np.random.default_rng(404)
  for m, k, n in [(3, 4, 5), (0, 2, 4), (3, 0, 2), (3, 2, 0)]:
    for _ in range(10):
      a, b = rng.random((m, k)) < 0.4, rng.random((k, n)) < 0.4
      x, y = _input("product_a", a), _input("product_b", b)
      result = x @ y
      assert result.type.pattern is _pattern(a @ b)
      verify_expr(result)
      dense = Expr.sym("product_dense", b.shape)
      assert (x @ dense).type.pattern is _pattern(a @ np.ones(b.shape, dtype=bool))
  a = _input("product_large_count", np.ones((1, 256), dtype=bool))
  b = _input("product_large_count_b", np.ones((256, 1), dtype=bool))
  result = (a @ b).type.pattern
  assert result is not None and result.nnz == 1


@pytest.mark.parametrize(
  "op",
  [
    ExprOp.NEG,
    ExprOp.SIN,
    ExprOp.TAN,
    ExprOp.ASIN,
    ExprOp.ATAN,
    ExprOp.SINH,
    ExprOp.TANH,
    ExprOp.ERF,
    ExprOp.SQRT,
    ExprOp.ABS,
    ExprOp.FLOOR,
    ExprOp.CEIL,
    ExprOp.STOP_GRADIENT,
  ],
)
def test_zero_preserving_unary_retains_pattern(op: ExprOp) -> None:
  x = _input("unary_pattern", np.eye(3, dtype=bool))
  result = unary(op, x)
  assert result.type.pattern is x.type.pattern
  verify_expr(result)


@pytest.mark.parametrize(
  "op",
  [
    ExprOp.COS,
    ExprOp.ACOS,
    ExprOp.COSH,
    ExprOp.EXP,
    ExprOp.LOG,
    ExprOp.PRINT,
    ExprOp.DIV,
    ExprOp.POW,
    ExprOp.ATAN2,
  ],
)
def test_missing_pattern_rules_refuse_construction_and_forged_nodes(op: ExprOp) -> None:
  x = _input("unsupported_pattern", np.eye(3, dtype=bool))
  args = (x, x) if op in {ExprOp.DIV, ExprOp.POW, ExprOp.ATAN2} else (x,)
  with pytest.raises(ValueError, match="to_dense"):
    Expr(op, args, x.type)
  bad = _forge(x, op=op, args=args)
  with pytest.raises(VerifyError, match="stored-pattern"):
    verify_expr(bad)


@pytest.mark.parametrize("divisor_shape", [(), (2, 1, 4)])
def test_sparse_numerator_divided_by_a_dense_operand_keeps_its_pattern(divisor_shape) -> None:
  mask = np.array([[True, False, True, False], [False, False, True, True], [True, False, False, False]])
  pattern = _pattern(mask)

  @sc.function
  def f(
    a: Annotated[sc.Expr[np.ndarray], pattern.nnz], s: Annotated[sc.Expr[np.ndarray], divisor_shape]
  ) -> sc.Tup[Annotated[sc.AnyTensor, "quotient"], Annotated[sc.AnyTensor, "product"]]:
    x = pack(a, pattern)
    quotient, product = x / s, x * (1 / s)
    assert quotient.type.pattern is pattern and product.type.pattern is pattern
    with pytest.raises(ValueError, match="to_dense"):
      2.0 / x
    with pytest.raises(ValueError, match="to_dense"):
      x / x
    return sc.tup(sc.to_dense(quotient), sc.to_dense(product))

  rng = np.random.default_rng(384)
  a, s = rng.normal(size=pattern.nnz), rng.uniform(1.0, 2.0, size=divisor_shape)
  dense = np.zeros(mask.shape)
  dense[pattern.rows, pattern.cols] = a
  quotient, product = map(np.asarray, f(a, s))
  np.testing.assert_allclose(quotient, dense / s, rtol=1e-15)
  np.testing.assert_allclose(quotient, product, rtol=1e-15)


@pytest.mark.parametrize("operation", ["floordiv", "mod"])
def test_sparse_integer_numerator_keeps_its_pattern_through_floor_division(operation: str) -> None:
  pattern = CanonicalPattern((3, 4), (0, 0, 1, 2), (0, 3, 2, 1))

  @sc.function
  def f(
    a: Annotated[sc.AnyTensor, sc.TensorType((pattern.nnz,), dtype=dtypes.int64)],
    d: Annotated[sc.DenseTensor, sc.TensorType((1, 4), dtype=dtypes.int64)],
  ) -> Annotated[sc.MatrixXd, (3, 4), "y"]:
    x = pack(a, pattern)
    result = x // d if operation == "floordiv" else x % d
    assert result.type.pattern is pattern
    with pytest.raises(ValueError, match="sparse denominator"):
      d // x if operation == "floordiv" else d % x
    return sc.cast(sc.to_dense(result), "float64")

  a, d = np.array([7, -7, 5, -3]), np.array([[2, 0, -3, 4]])
  dense = np.zeros(pattern.shape, dtype=np.int64)
  dense[pattern.rows, pattern.cols] = a
  with np.errstate(divide="ignore"):
    expected = dense // d if operation == "floordiv" else dense % d
  np.testing.assert_array_equal(np.asarray(f(a, d)), expected)


@pytest.mark.parametrize(
  "source,target", [("int32", "float64"), ("bool", "int64"), ("float64", "float32"), ("float64", "int32"), ("float64", "bool")]
)
def test_casts_keep_the_stored_pattern(source: str, target: str) -> None:
  pattern = CanonicalPattern((3, 4), (0, 1, 2), (0, 1, 2))
  data = np.array([-2.75, 0.0, 3.5]).astype(source)

  @sc.function
  def f(x: Annotated[sc.AnyTensor, sc.TensorType(pattern.shape, dtype=dtypes.from_name(source), pattern=pattern)]) -> Annotated[sc.Vector3d, "y"]:
    converted = sc.cast(x, target)
    assert converted.type.pattern is pattern and converted.type.dtype == dtypes.from_name(target)
    verify_expr(converted)
    return sc.cast(sc.values(converted), "float64")

  np.testing.assert_array_equal(f(data), data.astype(target).astype(np.float64))


def test_patterns_participate_in_interning_structural_keys_substitution_and_verification() -> None:
  mask = np.eye(3, dtype=bool)
  x, same, different = _input("pattern_identity", mask), _input("pattern_identity", mask), _input("pattern_identity", ~mask)
  dense = Expr.sym("pattern_identity", (3, 3))
  assert x is same and x is not different and x is not dense
  assert x.structural_key() != different.structural_key() != dense.structural_key()
  assert cse_many([x, different, dense]) == (x, different, dense)
  z = _input("pattern_replacement", mask)
  assert substitute(x.sin(), {x: z}) is z.sin()
  for bad in (different, dense):
    with pytest.raises(ValueError, match="cannot substitute"):
      substitute(x.sin(), {x: bad})
  valid = x.sin()
  for bad_type in (dense.type, different.type):
    with pytest.raises(ValueError, match="pattern"):
      Expr(valid.op, valid.args, bad_type)
    with pytest.raises(VerifyError, match="stored-pattern"):
      verify_expr(_forge(valid, type=bad_type))
  with pytest.raises(ValueError, match="pattern"):
    Expr(ExprOp.CONST, type=x.type, value=np.eye(3))


@pytest.mark.parametrize("batch", [(), (2, 4)])
def test_sparse_listings_show_the_shared_stored_pattern(batch: tuple[int, ...]) -> None:
  mask = np.eye(3, dtype=bool)
  x = _input("listed_pattern", mask, batch)
  y = x.sin()
  pattern = _pattern(mask)
  summary = f"nnz={pattern.nnz} pattern={pattern.digest[:12]}"
  shape = "x".join(map(str, x.shape))
  tensor = f"tensor<{shape}xfloat64 diff {summary}>"
  assert type_asm(x.type) == tensor
  assert render_expr_assembly(y) == (
    f'%0 = expr.input {{lowering="auto", name="listed_pattern"}} : {tensor}\n%1 = expr.sin(%0) : {tensor}\nexpr.return %1'
  )
  assert format_expr(y) == (f"%0 = input listed_pattern : float64{x.shape} {summary}\n%1 = sin(%0) : float64{x.shape} {summary}\noutputs %1")
  fun = ConcreteFunction._from_exprs("listed_sparse", [x], [y], ["x"], ["y"])
  assert f"expr.func @listed_sparse(%x: {tensor}) -> (%y: {tensor})" in render_expr_assembly(fun)


def test_listed_pattern_counts_stored_zeros_instead_of_support() -> None:
  pattern = CanonicalPattern((3, 3), (0, 1, 2), (0, 1, 2))
  x = Expr.const([0.0, 5.0, 0.0], pattern=pattern)
  assert x.support == frozenset({4})
  for text in (format_expr(x), render_expr_assembly(x)):
    assert f"nnz=3 pattern={pattern.digest[:12]}" in text


def test_pack_assembly_keeps_large_pattern_attributes_compact() -> None:
  indices = tuple(range(1000))
  pattern = CanonicalPattern((1000, 1000), indices, indices)
  packed = pack(Expr.sym("packed_values", 1000), pattern)
  line = render_expr_assembly(packed).splitlines()[1]
  assert line == (
    f"%1 = expr.pack(%0) {{pattern=pattern<1000x1000 nnz=1000 digest={pattern.digest[:12]}>}}"
    f" : tensor<1000x1000xfloat64 diff nnz=1000 pattern={pattern.digest[:12]}>"
  )


def test_pack_attribute_mismatch_names_the_patterns() -> None:
  diagonal = CanonicalPattern((3, 3), (0, 1, 2), (0, 1, 2))
  antidiagonal = CanonicalPattern((3, 3), (0, 1, 2), (2, 1, 0))
  values = Expr.sym("mismatched_packed_values", 3)
  for attribute in (diagonal, None, "invalid"):
    attrs = {} if attribute is None else {"pattern": attribute}
    bad = Expr(ExprOp.PACK, (values,), TensorType((3, 3), pattern=antidiagonal), attrs=attrs)
    with pytest.raises(VerifyError) as error:
      verify_expr(bad)
    message = str(error.value)
    assert "PACK attribute must match the result pattern" in message
    assert f"nnz=3 pattern={antidiagonal.digest[:12]}" in message
    assert (f"nnz=3 pattern={diagonal.digest[:12]}" if attribute is diagonal else repr(attribute)) in message


def test_dense_listing_and_type_text_stay_exact() -> None:
  assert type_asm(TensorType(())) == "tensor<float64 diff>"
  assert type_asm(TensorType((2, 3), dtypes.float32, False)) == "tensor<2x3xfloat32>"
  x = Expr.sym("dense_listing", (2, 3))
  assert format_expr(x.sin()) == "%0 = input dense_listing : float64(2, 3)\n%1 = sin(%0) : float64(2, 3)\noutputs %1"
  assert render_expr_assembly(x.sin()) == (
    '%0 = expr.input {lowering="auto", name="dense_listing"} : tensor<2x3xfloat64 diff>\n%1 = expr.sin(%0) : tensor<2x3xfloat64 diff>\nexpr.return %1'
  )
  with pytest.raises(ValueError) as substitution:
    substitute(x, {x: Expr.sym("dense_other", (3, 2))})
  assert str(substitution.value) == "cannot substitute dense_listing float64(2, 3) with dense_other float64(3, 2)"


@pytest.mark.parametrize("dense", [False, True])
def test_pattern_mismatch_diagnostics_show_both_patterns(dense: bool) -> None:
  mask = np.eye(3, dtype=bool)
  x = _input("diagnostic_pattern", mask)
  other = Expr.sym("other_pattern", (3, 3)) if dense else _input("other_pattern", np.fliplr(mask))
  summaries = [f"nnz=3 pattern={_pattern(mask).digest[:12]}"]
  if not dense:
    summaries.append(f"nnz=3 pattern={_pattern(np.fliplr(mask)).digest[:12]}")
  fun = ConcreteFunction._from_exprs("pattern_diagnostic", [x], [x], ["x"], ["y"])
  with pytest.raises(ValueError) as substitution:
    substitute(x.sin(), {x: other})
  with pytest.raises(ValueError) as construction:
    Expr(ExprOp.SIN, (x,), other.type)
  for error in (substitution, construction):
    for summary in summaries:
      assert summary in str(error.value)
  invalid = [
    _forge(x.sin(), type=other.type),
    Expr(ExprOp.CALL, (other,), x.type, attrs={"callee": fun, "output": 0}),
    Expr(ExprOp.CALL, (x,), other.type, attrs={"callee": fun, "output": 0}),
  ]
  for node in invalid:
    with pytest.raises(VerifyError) as verification:
      verify_expr(node)
    for summary in summaries:
      assert summary in str(verification.value)


def test_digest_is_computed_once_and_numpy_coordinates_normalize(monkeypatch: pytest.MonkeyPatch) -> None:
  from scaly.ir import types

  pattern = CanonicalPattern((11, 13), (10, 0), (12, 3))
  digest = pattern.digest

  def unexpected_digest(*args, **kwargs):
    raise AssertionError("an intern hit recomputed the digest")

  monkeypatch.setattr(types, "sha256", unexpected_digest)
  same = CanonicalPattern((np.int64(11), np.int64(13)), (np.int32(0), np.int32(10)), (np.int32(3), np.int32(12)))  # ty: ignore[invalid-argument-type]
  assert same is pattern and same.digest == digest
  assert TensorType((11, 13), pattern=same) == TensorType((11, 13), pattern=pattern)
  assert hash(TensorType((11, 13), pattern=pattern)) == hash(TensorType((11, 13), pattern=same))


def test_copies_and_pickles_return_the_interned_pattern() -> None:
  pattern = CanonicalPattern((3, 4), (2, 0), (1, 3))
  tensor = TensorType((2, 3, 4), pattern=pattern)
  for copied in (copy.copy(pattern), copy.deepcopy(pattern), pickle.loads(pickle.dumps(pattern))):
    assert copied is pattern
  for copied in (copy.deepcopy(tensor), pickle.loads(pickle.dumps(tensor))):
    assert copied == tensor and copied.pattern is pattern
  child = """
import pickle, sys
from scaly.ir.types import CanonicalPattern, TensorType
tensor = pickle.loads(sys.stdin.buffer.read())
pattern = CanonicalPattern((3, 4), (0, 2), (3, 1))
assert tensor.pattern is pattern and tensor == TensorType((2, 3, 4), pattern=pattern)
sys.stdout.buffer.write(pickle.dumps(tensor))
"""
  result = subprocess.run([sys.executable, "-c", child], input=pickle.dumps(tensor), capture_output=True, check=True)
  assert pickle.loads(result.stdout).pattern is pattern


@pytest.mark.parametrize("rows,cols", [((0, 0), (1, 1)), ((-1,), (0,)), ((3,), (0,)), ((0,), (3,)), ((0,), ())])
def test_canonical_patterns_reject_invalid_coordinates(rows, cols) -> None:
  with pytest.raises(ValueError):
    CanonicalPattern((3, 3), rows, cols)


def test_pattern_copies_mutable_input_and_verifier_checks_shape() -> None:
  rows, cols = [0, 1], [1, 0]
  arbitrary = SparsityPattern((2, 2), rows, cols)  # ty: ignore[invalid-argument-type]
  pattern, _ = arbitrary.canonicalize()
  rows[0], cols[0] = 1, 1
  assert arbitrary.rows == (0, 1) and pattern.rows == (0, 1)
  x = _input("forged_pattern_shape", np.eye(2, dtype=bool))
  invalid = object.__new__(TensorType)
  for field in fields(TensorType):
    object.__setattr__(invalid, field.name, getattr(x.type, field.name))
  object.__setattr__(invalid, "pattern", CanonicalPattern((3, 3), (), ()))
  with pytest.raises(VerifyError, match="last two axes"):
    verify_expr(_forge(x, type=invalid))


def test_concurrent_canonicalization_has_one_identity_and_digest(monkeypatch: pytest.MonkeyPatch) -> None:
  from scaly.ir import types

  original = types.sha256
  calls = []

  def digest(data):
    calls.append(data)
    Event().wait(0.05)
    return original(data)

  monkeypatch.setattr(types, "sha256", digest)
  start = Barrier(8)

  def build(_):
    start.wait()
    return CanonicalPattern((101, 103), (0, 100), (102, 0))

  with ThreadPoolExecutor(max_workers=8) as pool:
    patterns = list(pool.map(build, range(8)))
  assert all(pattern is patterns[0] for pattern in patterns)
  assert len(calls) == 1
  x = Expr(ExprOp.INPUT, type=TensorType((101, 103), pattern=patterns[0]), name="thread_pattern_x")
  y = Expr(ExprOp.INPUT, type=TensorType((101, 103), pattern=patterns[-1]), name="thread_pattern_y")
  assert substitute(x.sin(), {x: y}) is y.sin()


def test_simplification_preserves_stored_patterns() -> None:
  from scaly.passes.expr import simplify

  x = _input("simplify_pattern", np.eye(3, dtype=bool))
  for expr in (x - x, x * 0.0, x * 1.0, x + 0.0, -(x + 0.0), (x + 0.0).sin(), x @ Expr.const(np.zeros((3, 3))), x + x, -(-x)):
    result = simplify(expr)
    assert result.type.pattern is expr.type.pattern
    assert result.type.storage_size == expr.type.storage_size
    verify_expr(result)
  for lowering in ("scalar", "block", "opaque"):
    expr = (x * 1.0).with_lowering(lowering)
    result = simplify(expr)
    assert result.type.pattern is expr.type.pattern and result.lowering == lowering
    verify_expr(result)
  mixed = x.scalar() * Expr.const(1.0).block()
  for expr in (mixed, -(-mixed)):
    assert simplify(expr).type.pattern is expr.type.pattern
