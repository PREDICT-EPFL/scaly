"""Static checks for functions declared by their annotations: calls, nesting, storage and transforms."""

from collections.abc import Callable
from typing import TYPE_CHECKING, Annotated, assert_type

import numpy as np

import scaly as sc
from scaly.function.concrete import ConcreteFunction
from scaly.function.spec import NumericalArray, _Spec
from scaly.ir.types import CanonicalPattern

Dense = sc.Expr[np.ndarray]
Sparse = sc.Expr[NumericalArray]


if TYPE_CHECKING:

  @sc.function
  def project(a: sc.MatrixXf, x: sc.Vector3f) -> sc.VectorXf:
    return a @ x

  @sc.function
  def double(x: sc.DenseTensor) -> sc.DenseTensor:
    return x + x

  @sc.function
  def keep(value: sc.AnyTensor) -> sc.AnyTensor:
    return value

  @sc.function
  def scale(x: Annotated[Dense, 3], k: Annotated[Dense, ()]) -> Annotated[Dense, 3]:
    return x * k

  @sc.function
  def split(p: sc.Tup[Annotated[Dense, 2], sc.Tup[Annotated[Dense, ()], Annotated[Dense, ()]]]) -> sc.Tup[Dense, sc.Tup[Dense, Dense]]:
    a, (b, c) = p
    return sc.tup(a, sc.tup(b, c))

  @sc.function("scaled_twice")
  def twice(x: Annotated[Dense, 3], k: Annotated[Dense, ()]) -> Annotated[Dense, 3]:
    return scale(scale(x, k), k)

  @sc.function
  def neg(m: Annotated[Sparse, (2, 2)]) -> Sparse:
    return -m

  x, k, m = np.ones(3), np.ones(()), np.eye(2)
  ex, ek = sc.sym("x", 3), sc.sym("k", ())

  assert_type(project(np.eye(3), x), np.ndarray)
  assert_type(project(sc.sym("a", (3, 3), dtype="float32"), sc.sym("v", 3, dtype="float32")), sc.Expr)
  assert_type(double(m), np.ndarray)
  assert_type(double(ex), sc.Expr)
  double(keep(m))  # ty: ignore[no-matching-overload]
  assert_type(keep(m), NumericalArray)
  assert_type(keep(ex), sc.Expr)
  project(np.eye(3), ex)  # ty: ignore[no-matching-overload]
  project(keep(m), x)  # ty: ignore[no-matching-overload]

  assert_type(scale, sc.Function[sc.Tup[Dense, Dense], Dense])
  assert_type(twice, sc.Function[sc.Tup[Dense, Dense], Dense])
  assert_type(split, sc.Function[sc.Tup[sc.Tup[Dense, sc.Tup[Dense, Dense]]], sc.Tup[Dense, sc.Tup[Dense, Dense]]])
  assert_type(neg, sc.Function[sc.Tup[Sparse], Sparse])

  assert_type(scale(x, k), np.ndarray)
  assert_type(scale(ex, ek), sc.Expr)
  assert_type(scale.numerical_call(x, k), np.ndarray)
  assert_type(scale.symbolic_call(ex, ek), sc.Expr)
  assert_type(scale.sparsity(x, k), CanonicalPattern | None)
  assert_type(scale.sparsity(ex, ek), CanonicalPattern | None)
  assert_type(scale.instantiate(), ConcreteFunction[sc.Tup[Dense, Dense], Dense])
  assert_type(scale.inputs, _Spec | None)
  assert_type(scale.outputs, _Spec | None)
  assert_type(next(iter(scale.instances.values())), ConcreteFunction[sc.Tup[Dense, Dense], Dense])
  assert_type(split.outputs, _Spec | None)
  assert_type(split((np.ones(2), (k, k))), tuple[np.ndarray, tuple[np.ndarray, np.ndarray]])
  assert_type(split((sc.sym("a", 2), (ek, ek))), tuple[sc.Expr, tuple[sc.Expr, sc.Expr]])
  assert_type(neg(m), NumericalArray)
  assert_type(neg(sc.sym("m", (2, 2))), sc.Expr)

  numerical: Callable[[np.ndarray, np.ndarray], np.ndarray] = scale
  symbolic: Callable[[sc.Expr, sc.Expr], sc.Expr] = scale

  scale(ex, k)  # ty: ignore[no-matching-overload]
  scale(x)  # ty: ignore[no-matching-overload]
  scale(x, k, k)  # ty: ignore[no-matching-overload]
  scale.numerical_call(ex, ek)  # ty: ignore[invalid-argument-type]
  scale.symbolic_call(x, k)  # ty: ignore[invalid-argument-type]
  scale.sparsity(x, ek)  # ty: ignore[no-matching-overload]
  split((np.ones(2), k))  # ty: ignore[no-matching-overload]
  split((np.ones(2), (k, ek)))  # ty: ignore[no-matching-overload]
  unary: Callable[[np.ndarray], np.ndarray] = scale  # ty: ignore[invalid-assignment]

  def takes_scale(fn: sc.Function[sc.Tup[Dense, Dense], Dense]) -> None: ...

  takes_scale(twice)
  takes_scale(neg)  # ty: ignore[invalid-argument-type]

  type Binary = sc.Function[sc.Dual[tuple[sc.Expr, sc.Expr], tuple[np.ndarray, np.ndarray]], sc.Dual[sc.Expr, np.ndarray]]

  def apply(fn: Binary, a: np.ndarray, b: sc.Expr) -> None:
    assert_type(fn(a, a), np.ndarray)
    assert_type(fn(b, b), sc.Expr)
    fn(a, b)  # ty: ignore[no-matching-overload]

  @sc.function
  def explicit(a: sc.Vector3d, b: sc.Scalar64) -> Annotated[sc.Vector3d, "out"]:
    return a * b

  apply(scale, x, ex)
  apply(explicit, x, ex)
  apply(sc.jacobian(scale, wrt="x"), x, ex)
  apply(neg, x, ex)  # ty: ignore[invalid-argument-type]

  @sc.function(bare=True)
  def step(u: sc.Expr, v: sc.Expr) -> tuple[sc.Expr, sc.Expr]:
    return u + v, u

  @sc.function(bare=True)
  def pair_sum(p: tuple[sc.Expr, sc.Expr]) -> sc.Expr:
    return p[0] + p[1]

  @sc.function(bare=True)
  def bare_square(u: sc.Expr) -> sc.Expr:
    return u * u

  assert_type(step(ex, ex), tuple[sc.Expr, sc.Expr])
  assert_type(pair_sum((ex, ex)), sc.Expr)
  pair_sum((x, x))
  sc.jacobian(step, of="out0", wrt="in0")
  assert_type(sc.forward(bare_square)(k, k), np.ndarray)
  assert_type(sc.forward(bare_square)(ek, ek), sc.Expr)
  assert_type(sc.adjoint(bare_square)(k, k), np.ndarray)
  assert_type(sc.lagrangian_hessian(bare_square)(k, k), np.ndarray)
  assert_type(sc.scan(step, ex, (sc.sym("xs", (4, 3)),), length=4), tuple[sc.Expr, tuple[sc.Expr]])
  assert_type(sc.cond(ek > 0, (step, step), ex, ex), tuple[sc.Expr, sc.Expr])

  ext = sc.extern(sc.CLibrary("demo"), "demo_fn", inputs=(sc.Vector3d, sc.Scalar64), outputs=sc.Vector3d)
  assert_type(ext(x, k), np.ndarray)
  assert_type(ext(ex, ek), sc.Expr)
  ext(ex, k)  # ty: ignore[no-matching-overload]
  ext(x)  # ty: ignore[no-matching-overload]
  sc.extern(sc.CLibrary("demo"), "bad_fn", inputs=(str,), outputs=sc.Scalar64)  # ty: ignore[no-matching-overload]

  @sc.problem
  def no_params(v: sc.Vector2d) -> sc.ProblemSpec[sc.Expr]:
    return sc.ProblemSpec(minimize=v.sumsqr())

  solve = sc.solver(no_params, "ipopt")
  v2 = np.zeros(2)
  empty = np.zeros(0)
  assert_type(solve(()), tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray])
  assert_type(solve.function(v2, v2, empty, empty, ()), tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray])
  assert_type(solve.function.instantiate()(v2, v2, empty, empty, ()), tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray])
  sc.Solver(42)  # ty: ignore[invalid-argument-type]


if TYPE_CHECKING:

  @sc.function
  def inferred(x: sc.Vector3d, u: sc.Vector2d):
    return x.sum() + u.sum()

  inferred("hello", 3)  # ty: ignore[no-matching-overload]
  inferred(np.ones(3))  # ty: ignore[no-matching-overload]
  inferred(np.ones(3), np.ones(2), np.ones(2))  # ty: ignore[no-matching-overload]

  # A parameter that is not an Expr, or a Tup wider than eight, leaves a function nobody can call.
  @sc.function
  def ndarray_parameter(x: np.ndarray) -> Dense:
    return sc.const(x)

  @sc.function
  def plain_tuple(p: tuple[Dense, Dense]) -> Dense:
    return p[0]

  @sc.function
  def nine(a: Dense, b: Dense, c: Dense, d: Dense, e: Dense, f: Dense, g: Dense, h: Dense, i: Dense) -> Dense:
    return a

  ndarray_parameter(np.ones(3))  # ty: ignore[not-callable]
  plain_tuple((np.ones(3), np.ones(3)))  # ty: ignore[not-callable]
  nine(*(np.ones(1),) * 9)  # ty: ignore[not-callable]
  takes_scale(ndarray_parameter)  # ty: ignore[invalid-argument-type]


if TYPE_CHECKING:
  pair = sc.Tup[Dense, Dense]
  nested = sc.Tup[sc.Tup[Dense, pair]]

  assert_type(sc.jacobian(scale, wrt="x"), sc.Function[pair, Dense])
  assert_type(sc.jacobian(scale, wrt="x")(x, k), np.ndarray)
  assert_type(sc.sparse_jacobian(scale, wrt="x")(x, k), NumericalArray)
  assert_type(sc.forward(scale, wrt="x"), sc.Function[sc.Seeded[pair, Dense], Dense])
  assert_type(sc.forward(scale, wrt="x")(x, k, x), np.ndarray)
  assert_type(sc.forward(scale, wrt="x")(ex, ek, ex), sc.Expr)
  assert_type(sc.adjoint(scale, wrt="x"), sc.Function[sc.Seeded[pair, Dense], Dense])
  assert_type(
    sc.forward(split, of="out0"),
    sc.Function[sc.Seeded[nested, Dense], Dense],
  )
  assert_type(sc.lagrangian_hessian(scale), sc.Function[sc.Seeded[pair, Dense], Dense])
  assert_type(sc.lagrangian_hessian(split)((np.ones(2), (k, k)), (np.ones(2), (k, k))), np.ndarray)
  assert_type(sc.sparse_lagrangian_hessian(scale)(x, k, x), NumericalArray)
  assert_type(sc.gradient(neg.instantiate()), sc.Function[sc.Tup[Sparse], sc.AnyTensor])
  assert_type(sc.adjoint(neg)(m, m), NumericalArray)
  assert_type(sc.jacobian(scale, wrt="x").instantiate().numerical_call(x, k), np.ndarray)
  assert_type(sc.vmap(scale, 2), sc.Function[sc.Tup[Dense, Dense], Dense])
  assert_type(sc.vmap(scale, 2)(np.ones((2, 3)), sc.broadcast(k)), np.ndarray)
  assert_type(sc.vmap(split, 2)((np.ones((2, 2)), (np.ones(2), np.ones(2)))), tuple[np.ndarray, tuple[np.ndarray, np.ndarray]])
  assert_type(sc.vmap(neg, 3)(sc.broadcast(m)), NumericalArray)
  assert_type(sc.vmap(sc.forward(scale, wrt="x"), 2)(np.ones((2, 3)), sc.broadcast(k), np.ones((2, 3))), np.ndarray)
  assert_type(sc.forward(sc.vmap(scale, 2), wrt="x"), sc.Function[sc.Seeded[pair, Dense], Dense])
  assert_type(sc.custom_derivative(scale), sc.Function[sc.Tup[Dense, Dense], Dense])
  sc.forward(scale, wrt="x")(x, k)  # ty: ignore[no-matching-overload]
  sc.forward(scale, wrt="x")(x, ek, x)  # ty: ignore[no-matching-overload]
  sc.adjoint(neg)(m, sc.sym("seed", (2, 2)))  # ty: ignore[no-matching-overload]
  sc.vmap(scale, 2)(np.ones((2, 3)))  # ty: ignore[no-matching-overload]
