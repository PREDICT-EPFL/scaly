"""Static checks for functions declared by their annotations: calls, nesting, storage and transforms."""

from collections.abc import Callable
from typing import TYPE_CHECKING, Annotated, assert_type

import numpy as np

import scaly as sc
from scaly.function.annotated import Append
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

  @sc.function
  def unit() -> Annotated[Dense, ()]:
    return sc.const(1.0)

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
  assert_type(unit, sc.Function[sc.Tup[()], Dense])

  assert_type(scale(x, k), np.ndarray)
  assert_type(scale(ex, ek), sc.Expr)
  assert_type(scale.numerical_call(x, k), np.ndarray)
  assert_type(scale.symbolic_call(ex, ek), sc.Expr)
  assert_type(scale.sparsity(x, k), CanonicalPattern | None)
  assert_type(scale.sparsity(ex, ek), CanonicalPattern | None)
  assert_type(scale.instantiate(), ConcreteFunction[tuple[sc.Expr, sc.Expr], tuple[np.ndarray, np.ndarray], sc.Expr, np.ndarray])
  assert_type(scale.inputs, _Spec | None)
  assert_type(scale.outputs, _Spec | None)
  assert_type(next(iter(scale.instances.values())), ConcreteFunction[tuple[sc.Expr, sc.Expr], tuple[np.ndarray, np.ndarray], sc.Expr, np.ndarray])
  assert_type(split.outputs, _Spec | None)
  assert_type(split((np.ones(2), (k, k))), tuple[np.ndarray, tuple[np.ndarray, np.ndarray]])
  assert_type(split((sc.sym("a", 2), (ek, ek))), tuple[sc.Expr, tuple[sc.Expr, sc.Expr]])
  assert_type(neg(m), NumericalArray)
  assert_type(neg(sc.sym("m", (2, 2))), sc.Expr)
  assert_type(unit(), np.ndarray)
  assert_type(unit.symbolic_call(), sc.Expr)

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
  unit(x)  # ty: ignore[no-matching-overload]
  unary: Callable[[np.ndarray], np.ndarray] = scale  # ty: ignore[invalid-assignment]

  def needs_dense(value: np.ndarray) -> None: ...

  def takes_scale(fn: sc.Function[sc.Tup[Dense, Dense], Dense]) -> None: ...

  needs_dense(neg(m))  # ty: ignore[invalid-argument-type]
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

  @sc.function()
  def step(u: sc.Expr, v: sc.Expr) -> tuple[sc.Expr, sc.Expr]:
    return u + v, u

  @sc.function()
  def pair_sum(p: tuple[sc.Expr, sc.Expr]) -> sc.Expr:
    return p[0] + p[1]

  step(ex, ex)
  pair_sum((ex, ex))
  pair_sum((x, x))
  sc.jacobian(step, of="out0", wrt="in0")
  assert_type(sc.scan(step, ex, (sc.sym("xs", (4, 3)),), length=4), tuple[sc.Expr, tuple[sc.Expr]])
  assert_type(sc.cond(ek > 0, (step, step), ex, ex), tuple[sc.Expr, sc.Expr])


if TYPE_CHECKING:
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
  pair = sc.Dual[tuple[sc.Expr, sc.Expr], tuple[np.ndarray, np.ndarray]]
  nested = sc.Dual[tuple[tuple[sc.Expr, tuple[sc.Expr, sc.Expr]]], tuple[tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]]]

  assert_type(sc.jacobian(scale, wrt="x"), sc.Function[pair, Dense])
  assert_type(sc.jacobian(scale, wrt="x")(x, k), np.ndarray)
  assert_type(sc.sparse_jacobian(scale, wrt="x")(x, k), NumericalArray)
  assert_type(sc.forward(scale, wrt="x"), sc.Function[Append[tuple[sc.Expr, sc.Expr], tuple[np.ndarray, np.ndarray], Dense], Dense])
  assert_type(sc.forward(scale, wrt="x")(x, k, x), np.ndarray)
  assert_type(sc.forward(scale, wrt="x")(ex, ek, ex), sc.Expr)
  assert_type(sc.adjoint(scale, wrt="x"), sc.Function[Append[tuple[sc.Expr, sc.Expr], tuple[np.ndarray, np.ndarray], Dense], Dense])
  assert_type(
    sc.forward(split, of="out0"),
    sc.Function[Append[tuple[tuple[sc.Expr, tuple[sc.Expr, sc.Expr]]], tuple[tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]], Dense], Dense],
  )
  assert_type(
    sc.lagrangian_hessian(scale), sc.Function[Append[tuple[sc.Expr, sc.Expr], tuple[np.ndarray, np.ndarray], sc.Dual[sc.Expr, np.ndarray]], Dense]
  )
  assert_type(sc.lagrangian_hessian(split)((np.ones(2), (k, k)), (np.ones(2), (k, k))), np.ndarray)
  assert_type(sc.sparse_lagrangian_hessian(scale)(x, k, x), NumericalArray)
  assert_type(sc.gradient(neg.instantiate()), sc.Function[sc.Dual[tuple[sc.Expr], tuple[NumericalArray]], sc.Expr[NumericalArray]])
  assert_type(sc.adjoint(neg)(m, m), NumericalArray)
  assert_type(sc.jacobian(scale, wrt="x").instantiate().numerical_call(x, k), np.ndarray)
  assert_type(sc.vmap(scale, 2), sc.Function[sc.Tup[Dense, Dense], Dense])
  assert_type(sc.vmap(scale, 2)(np.ones((2, 3)), sc.broadcast(k)), np.ndarray)
  assert_type(sc.vmap(split, 2)((np.ones((2, 2)), (np.ones(2), np.ones(2)))), tuple[np.ndarray, tuple[np.ndarray, np.ndarray]])
  assert_type(sc.vmap(neg, 3)(sc.broadcast(m)), NumericalArray)
  assert_type(sc.vmap(sc.forward(scale, wrt="x"), 2)(np.ones((2, 3)), sc.broadcast(k), np.ones((2, 3))), np.ndarray)
  assert_type(sc.forward(sc.vmap(scale, 2), wrt="x"), sc.Function[Append[tuple[sc.Expr, sc.Expr], tuple[np.ndarray, np.ndarray], Dense], Dense])
  assert_type(sc.custom_derivative(scale), sc.Function[sc.Tup[Dense, Dense], Dense])
  sc.forward(scale, wrt="x")(x, k)  # ty: ignore[no-matching-overload]
  sc.forward(scale, wrt="x")(x, ek, x)  # ty: ignore[no-matching-overload]
  sc.adjoint(neg)(m, sc.sym("seed", (2, 2)))  # ty: ignore[no-matching-overload]
  sc.vmap(scale, 2)(np.ones((2, 3)))  # ty: ignore[no-matching-overload]
  needs_dense(sc.adjoint(neg)(m, m))  # ty: ignore[invalid-argument-type]


if TYPE_CHECKING:
  from tests.function.records import Pose, State

  @sc.function
  def advance(s: State, dt: sc.Scalar64) -> State:
    return State(Pose(s.pose.position + dt * s.velocity, s.pose.angle), s.velocity)

  @sc.function
  def observe(s: State) -> sc.Tup[Pose, sc.Vector3d]:
    return sc.tup(s.pose, s.velocity)

  def record_calls(a: np.ndarray, e: sc.Expr) -> None:
    s = State(Pose(e, e), e)
    n = State(pose=Pose(position=a, angle=a), velocity=a)
    assert_type(advance(s, e), State)
    assert_type(advance(n, a), State[np.ndarray])
    assert_type(advance(n, a).pose.position, np.ndarray)
    assert_type(observe(n), tuple[Pose[np.ndarray], np.ndarray])
    assert_type(observe(s), tuple[Pose, sc.Expr])
    assert_type(sc.vmap(advance, 3)(n, a), State[np.ndarray])
    assert_type(advance.instantiate()(s, e), State)
    assert_type(sc.gradient(advance, of="advance_pose_angle", wrt="s_velocity")(n, a), np.ndarray)
    assert_type(sc.forward(advance, of="advance_pose_position", wrt="s_velocity")(n, a, a), np.ndarray)
    assert_type(sc.adjoint(advance, of="advance_pose_position", wrt="s_velocity")(n, a, a), np.ndarray)
    advance(n, e)  # ty: ignore[no-matching-overload]
    advance(s, a)  # ty: ignore[no-matching-overload]
    Pose(e, a)  # ty: ignore[invalid-argument-type]
    State(Pose(a, a), e)  # ty: ignore[invalid-argument-type]
    advance(Pose(a, a), a)  # ty: ignore[no-matching-overload]
    advance((a, a, a), a)  # ty: ignore[no-matching-overload]
    n.pose.angle = a  # ty: ignore[invalid-assignment]
