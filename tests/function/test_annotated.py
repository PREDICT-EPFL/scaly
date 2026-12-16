"""Functions declared by their annotations: signature checking, calls, storage and transforms."""

from __future__ import annotations

from typing import Annotated, Any

import numpy as np
import pytest
from scipy import sparse

import scaly as sc
from scaly.function.spec import NumericalArray

Dense = sc.Expr[np.ndarray]
Scalar = Annotated[Dense, ()]
Matrix = Annotated[Dense, (2, 2)]
Holed = Annotated[sc.Expr[NumericalArray], (2, 2)]


@sc.function
def product(p: sc.Tup[Scalar, Scalar]) -> Scalar:
  return p[0] * p[1]


@sc.function
def nest(p: sc.Tup[Scalar, sc.Tup[Scalar, Scalar]], z: Scalar) -> sc.Tup[Scalar, Scalar]:
  return sc.tup(product((p[0], z)), product(p[1]))


def test_annotations_determine_the_signature() -> None:
  assert nest.inputs is not None and nest.outputs is not None
  assert nest.inputs.names == ("p_0", "p_1_0", "p_1_1", "z")
  assert nest.outputs.names == ("out0", "out1")
  assert product.outputs is not None and product.outputs.names == ("product",)

  @sc.function("renamed")
  def named(x: Annotated[Dense, 3, "state"]) -> sc.Tup[Annotated[Dense, (), "cost"], Annotated[Dense, 3]]:
    return sc.tup((x * x).sum(), x)

  assert named.name == "renamed"
  assert named.inputs is not None and named.inputs.names == ("state",)
  assert named.outputs is not None and named.outputs.names == ("cost", "out1")

  type Vector = Annotated[Dense, 3]
  type Pair = sc.Tup[Vector, Vector]

  def swap_body(p: Pair) -> Pair:
    return sc.tup(p[1], p[0])

  swap = sc.function(swap_body)
  built = sc.Function.build(swap_body, inputs=(sc.Tup.of(Vector, Vector),), outputs=Pair)
  assert built.inputs is not None and built.inputs.names == ("p_0", "p_1")
  assert built.outputs is not None and built.outputs.names == ("out0", "out1")
  pair = np.arange(3.0), np.ones(3)
  np.testing.assert_array_equal(built(pair), swap(pair))
  assert swap.inputs is not None and swap.inputs.shapes == ((3,), (3,))
  assert swap.outputs is not None and swap.outputs.names == ("out0", "out1")

  @sc.function
  def singleton(x: sc.DenseTensor) -> sc.Tup[sc.DenseTensor]:
    return sc.tup(x)

  assert singleton.outputs is not None and singleton.outputs.names == ("singleton",)
  assert singleton(np.ones(2))[0].shape == (2,)

  type Index = Annotated[sc.DenseTensor, sc.TensorType((), sc.dtypes.int64, diff=False)]

  @sc.function
  def index(i: Index) -> Index:
    return i

  assert index.instantiate().input_spec.types == (sc.TensorType((), sc.dtypes.int64, diff=False),)


def test_annotated_calls_match_numpy_and_stay_symbolic() -> None:
  x = np.array(3.0)
  assert nest((x, (x, 2.0 * x)), x) == (9.0, 18.0)
  assert nest.instantiate().numerical_call((x, (x, x)), x) == (9.0, 9.0)
  symbolic = nest((sc.sym("a", ()), (sc.sym("b", ()), sc.sym("c", ()))), sc.sym("z", ()))
  assert all(isinstance(value, sc.Expr) for value in symbolic)
  with pytest.raises(TypeError):
    nest((x, (x, x)), sc.sym("z", ()))  # ty: ignore[no-matching-overload]


def test_derivatives_name_annotated_leaves() -> None:
  x = np.array(3.0)

  @sc.function
  def cubic(a: Scalar, b: Scalar) -> Scalar:
    return a * a * b

  assert sc.gradient(cubic, wrt="a")(x, x) == 18.0
  assert sc.forward(cubic, wrt="b")(x, x, np.array(2.0)) == 18.0
  assert sc.adjoint(cubic, wrt="a")(x, x, np.array(1.0)) == 18.0
  assert sc.forward(nest, of="out1", wrt="p_1_0")((x, (x, 2.0 * x)), x, np.array(1.0)) == 6.0
  np.testing.assert_allclose(sc.vmap(cubic, 4)(np.arange(4.0), sc.broadcast(x)), 3.0 * np.arange(4.0) ** 2)


def test_shapeless_leaves_take_any_dense_shape() -> None:
  @sc.function
  def double(x: Dense) -> Dense:
    return x * 2.0

  np.testing.assert_array_equal(double(np.ones(4)), 2.0 * np.ones(4))
  np.testing.assert_array_equal(double(np.ones((2, 3))), 2.0 * np.ones((2, 3)))


def test_dynamic_matrix_and_fixed_vector_share_a_template() -> None:
  @sc.function
  def project(a: sc.MatrixXf, x: sc.Vector3f) -> sc.VectorXf:
    return a @ x

  x = np.arange(3.0)
  for rows in (2, 4):
    a = np.arange(rows * 3.0).reshape(rows, 3)
    result = project(a, x)
    assert result.dtype == np.float32
    np.testing.assert_array_equal(result, a @ x)
    assert project.instantiate(((rows, 3), 3)).output_spec.shapes == ((rows,),)
  assert len(project.instances) == 2
  np.testing.assert_array_equal(sc.vmap(project, 2)(np.ones((2, 4, 3)), sc.broadcast(x)), np.full((2, 4), 3.0))
  with pytest.raises(TypeError, match="expects rank 2"):
    project(np.ones(3), x)
  with pytest.raises(TypeError, match="expects rank 2"):
    project.instantiate(((1, 2, 3), 3))
  with pytest.raises(ValueError, match="expected shape"):
    project(np.eye(4), np.ones(4))


def test_aliases_check_shape_and_rank_on_both_sides() -> None:
  @sc.function
  def rotate(a: sc.Matrix33f, x: sc.Vector3f) -> sc.Vector3f:
    return a @ x

  assert rotate.instantiate().input_spec.shapes == ((3, 3), (3,))
  with pytest.raises(ValueError, match="expected shape"):
    rotate(np.ones((2, 3)), np.ones(3))

  n = 7

  @sc.function
  def norm_squared(x: Annotated[sc.VectorXd, n]) -> sc.Scalar64:
    return (x * x).sum()

  assert norm_squared.instantiate().input_spec.shapes == ((7,),)
  assert norm_squared(np.ones(n)) == n
  with pytest.raises(TypeError, match="expects rank 1"):

    @sc.function
    def invalid(x: Annotated[sc.VectorXd, (2, 2)]) -> sc.VectorXd:
      return x

  @sc.function
  def invalid_result(x: sc.VectorXd) -> sc.MatrixXd:
    return x

  with pytest.raises(TypeError, match="expects rank 2"):
    invalid_result(np.ones(3))


def test_parameter_keeps_runtime_values_and_explicit_derivatives() -> None:
  @sc.function
  def weighted(x: sc.VectorXd, weights: Annotated[sc.DenseTensor, sc.TensorType((2,), diff=False)]) -> sc.Scalar64:
    return sc.dot(x, weights)

  x = np.array([1.0, 2.0])
  assert weighted(x, np.ones(2)) == 3.0
  assert weighted(x, x) == 5.0
  assert len(weighted.instances) == 1
  assert weighted.instantiate((2, 2)).input_spec.types == (sc.TensorType((2,)), sc.TensorType((2,), diff=False))
  np.testing.assert_array_equal(sc.gradient(weighted, wrt="weights")(x, np.ones(2)), x)


def test_any_tensor_binds_shape_dtype_and_pattern_once_per_combination() -> None:
  @sc.function
  def keep(x: sc.AnyTensor) -> sc.AnyTensor:
    return x

  for a in (np.ones(3), np.eye(2), np.eye(2, dtype=np.float32)):
    result = keep(a)
    assert isinstance(result, np.ndarray) and result.dtype == a.dtype
    np.testing.assert_array_equal(result, a)
  for pattern in (np.eye(2), np.fliplr(np.eye(2))):
    result = keep(sparse.csc_array(pattern))
    assert not isinstance(result, np.ndarray)
    np.testing.assert_array_equal(result.toarray(), pattern)
  assert len(keep.instances) == 5
  single = sc.TensorType((2, 2), sc.dtypes.float32)
  instance = keep.instantiate((single,))
  assert keep(sc.sym("a", (2, 2), dtype="float32")).type == single
  keep(np.zeros((2, 2), dtype=np.float32))
  assert keep.instantiate((single,)) is instance
  assert len(keep.instances) == 5


def test_numerical_array_leaves_keep_the_argument_storage() -> None:
  @sc.function
  def route(t: sc.Tup[Matrix, sc.Tup[Holed, Matrix]], gain: Matrix) -> sc.Tup[Holed, Matrix]:
    x, (y, z) = t
    return sc.tup(y, x + z * gain)

  m = np.eye(2)
  for given in (m, sparse.csc_array(m)):
    passed, combined = route((m, (given, m)), m)
    assert sparse.issparse(passed) == sparse.issparse(given)
    np.testing.assert_array_equal(combined, 2.0 * m)


def test_a_sparse_result_needs_a_numerical_array_output() -> None:
  diagonal, _ = sc.SparsityPattern((2, 2), (0, 1), (0, 1)).canonicalize()
  with pytest.raises(TypeError):

    @sc.function
    def packed(x: Scalar) -> Dense:
      return sc.pack(sc.const(np.ones(2)) * x, diagonal)


@pytest.mark.parametrize(
  "source",
  [
    "def f(x: tuple[Scalar, Scalar]) -> Scalar: return x[0]",
    "def f(x: Scalar, y: Scalar = None) -> Scalar: return x",
    "def f(*x: Scalar) -> Scalar: return x[0]",
    "def f(x: Scalar, *, y: Scalar) -> Scalar: return x",
    "def f(x: Scalar, y) -> Scalar: return x",
    "def f(x: sc.Expr) -> Scalar: return x",
    "def f(x: Annotated[Dense, 2.5]) -> Scalar: return x",
    "def f(x: Annotated[sc.Tup[Scalar, Scalar], '']) -> Scalar: return x[0]",
    "def f(x: sc.Tup[()]) -> Scalar: return sc.const(1.0)",
    "def f(a: Scalar, b: Scalar, c: Scalar, d: Scalar, e: Scalar, f: Scalar, g: Scalar, h: Scalar, i: Scalar) -> Scalar: return a",
  ],
)
def test_invalid_declarations_are_rejected(source: str) -> None:
  namespace: dict[str, Any] = {"sc": sc, "Annotated": Annotated, "Dense": Dense, "Scalar": Scalar}
  exec(source, namespace)
  with pytest.raises(TypeError):
    sc.function(namespace["f"])


def test_imported_body_uses_its_own_aliases() -> None:
  _State = sc.Vector2d

  @sc.function
  def local(x: _State) -> _State:
    return x

  assert local.instantiate().input_spec.shapes == ((2,),)
  namespace: dict[str, Any] = {"sc": sc}
  exec("from __future__ import annotations\ntype _State = sc.Vector3d\ndef body(x: _State) -> _State: return x", namespace)
  assert sc.function(namespace["body"]).instantiate().input_spec.shapes == ((3,),)
  exec("def wrap():\n  _State = sc.Vector2d\n  return sc.function(body)", namespace)
  assert namespace["wrap"]().instantiate().input_spec.shapes == ((3,),)

  def factory(alias, previous=None):
    State = alias

    def identity(x: State) -> State:
      return x

    return identity if previous is None else sc.function(previous)

  with pytest.raises(TypeError, match="cannot resolve annotation 'State'"):
    factory(sc.Vector3d, factory(sc.Vector2d))


def test_declaration_errors_suggest_public_spellings() -> None:
  for label, spelling in (("csr", "CSR"), ("csc", "CSC"), ("column-major", "ColumnMajor"), ("row-major", "RowMajor")):
    with pytest.raises(TypeError, match=f"use sc.{spelling}"):
      sc.Function.build(lambda x: x, (Annotated[sc.DenseTensor, label],))
  with pytest.raises(TypeError, match="use sc.CSR"):
    sc.Function.build(lambda x: x, (Annotated[sc.Tup[sc.Vector3d], "csr"],))
  with pytest.raises(TypeError, match="start with sc.DenseTensor"):
    sc.Function.build(lambda x: x, (Annotated[sc.Vector3d, sc.TensorType((3,), diff=False)],))
  with pytest.raises(TypeError, match="return value with sc.Tup"):
    sc.Function.build(lambda x: (x, x), (sc.Vector3d,), tuple[sc.Vector3d, sc.Vector3d])
  with pytest.raises(TypeError, match="bare=True"):
    sc.Function.build(lambda x: x, (sc.Expr,))


def test_unannotated_bodies_stay_bare() -> None:
  @sc.function
  def bare(x, y):
    return x * y

  assert bare.inputs is None and bare.outputs is None
  assert bare(np.array(2.0), np.array(3.0)) == 6.0

  @sc.function
  def many(a, b, c, d, e, f, g, h, i):
    return a + i

  assert many.inputs is None


def test_bare_functions_need_no_runtime_annotations() -> None:
  namespace: dict[str, Any] = {}
  exec("def step(x: 'OnlyForTyping'): return x * x", namespace)
  bare = sc.function(bare=True)(namespace["step"])
  assert bare.inputs is None and bare.name == "step"
  assert bare(np.array(3.0)) == 9.0
  with pytest.raises(TypeError, match="step: cannot resolve annotation 'OnlyForTyping'"):
    sc.function(namespace["step"])

  def square(x: Scalar) -> Scalar:
    return x * x

  with pytest.raises(TypeError, match="use @sc.function to read annotations"):
    sc.function()  # ty: ignore[no-matching-overload]
  named = sc.function("squared")(square)
  assert named.inputs is not None and named.name == "squared"
  assert named(np.array(3.0)) == 9.0


def test_sparse_only_binds_storage_on_inputs_and_results():
  @sc.function
  def keep(x: sc.SparseTensor) -> sc.SparseTensor:
    return x.sin()

  for data in (np.eye(3, dtype=np.float32), np.ones((2, 3))):
    value = sparse.csr_array(data)
    result = keep(value)
    np.testing.assert_allclose(result.toarray(), np.sin(data))
    assert result.dtype == data.dtype
  with pytest.raises(TypeError, match="requires a sparse tensor"):
    keep(np.eye(3))  # ty: ignore[no-matching-overload]
  with pytest.raises(TypeError, match="requires a sparse tensor"):
    keep.instantiate((sc.TensorType((3, 3)),))
  with pytest.raises(TypeError, match="requires a sparse tensor"):
    keep(sc.sym("x", (3, 3)))
  with pytest.raises(TypeError, match="requires a sparse tensor"):
    sc.Function.build(lambda x: x, (sc.Matrix22d,), sc.SparseTensor)
  with pytest.raises(TypeError, match="stored pattern"):
    sc.Function.build(lambda x: x, (Annotated[sc.SparseTensor, sc.TensorType((2, 2))],))

  matrix = sparse.csr_array(np.diag([2.0, 3.0]))
  hint = Annotated[sc.SparseTensor, sc.const(matrix).type, sc.CSR]
  fixed = sc.Function.build(lambda x: x, (hint,), hint)
  np.testing.assert_array_equal(fixed(matrix).toarray(), matrix.toarray())
  np.testing.assert_array_equal(fixed(matrix.data).toarray(), matrix.toarray())  # ty: ignore[no-matching-overload]


def test_named_tuple_preserves_nesting_in_transforms():
  type State = Annotated[sc.Tup[Annotated[sc.Vector2d, "position"], Annotated[sc.Vector2d, "velocity"]], "state"]

  @sc.function
  def advance(state: State, dt: sc.Scalar64) -> State:
    position, velocity = state
    return sc.tup(position + dt * velocity, velocity)

  x, v = np.ones(2), np.arange(2.0)
  dt = np.array(0.25)
  np.testing.assert_allclose(sc.jacobian(advance, of="state_position", wrt="state_velocity")((x, v), dt), dt * np.eye(2))
  mapped = sc.vmap(advance, 3)
  np.testing.assert_allclose(mapped((x, v), np.arange(3.0))[0], x + np.arange(3.0)[:, None] * v)
  assert mapped.instantiate().input_names == ("state_position", "state_velocity", "dt")
