"""Static typing checks for ``@sc.function(symbolic_only=True)`` and symbolic-only ``NamedTuple`` records."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple, assert_type

import numpy as np

import scaly as sc
from scaly.function.concrete import ConcreteFunction
from scaly.ir.types import CanonicalPattern

if TYPE_CHECKING:

  class Barrier(NamedTuple):
    mu: sc.Expr
    x: sc.Expr

    def doubled_mu(self) -> sc.Expr:
      return 2.0 * self.mu

  class Other(NamedTuple):
    mu: sc.Expr
    x: sc.Expr

  class BlockFactor(NamedTuple):
    diag: tuple[sc.Expr, ...]
    corner: sc.Expr

  class BadRecord(NamedTuple):
    x: sc.Expr
    n: int

  # Class-level Expr | None attributes stay unaffected (no descriptor hook on Expr).
  @dataclass
  class WithOptionalExpr:
    flag: sc.Expr | None = None

    def set_flag(self, value: sc.Expr) -> None:
      self.flag = value

  @sc.function(symbolic_only=True)
  def running(s: Barrier, alpha: sc.Expr) -> sc.Expr:
    return s.mu > alpha

  @sc.function("lower_step", symbolic_only=True)
  def lower(s: Barrier, alpha: sc.Expr) -> Barrier:
    return Barrier(alpha * s.mu, s.x)

  @sc.function(symbolic_only=True)
  def mixed(s: Barrier, alpha: sc.Expr, pair: tuple[sc.Expr, sc.Expr], v: sc.Vector2d) -> tuple[Barrier, sc.Expr]:
    a, b = pair
    return Barrier(alpha * s.mu, s.x + a + b + v), s.doubled_mu()

  @sc.function(symbolic_only=True)
  def pure_tensors(x: sc.Vector2d, y: sc.Scalar64) -> sc.Vector2d:
    return x + y

  @sc.function(symbolic_only=True)
  def block_step(f: BlockFactor) -> BlockFactor:
    return f

  @sc.function(symbolic_only=True)
  def scan_body(s: Barrier, u: sc.Expr) -> tuple[Barrier, sc.Expr]:
    return Barrier(s.mu + u, s.x + u), s.mu

  @sc.function(symbolic_only=True)
  def scan_indexed(s: Barrier, step: sc.Expr, u: sc.Expr) -> tuple[Barrier, sc.Expr]:
    return Barrier(s.mu + u + step, s.x), s.mu

  @sc.function(symbolic_only=True)
  def scan_indexed_multi(s: Barrier, step: sc.Expr, u: sc.Expr) -> tuple[Barrier, sc.Expr, sc.Expr, sc.Expr]:
    return Barrier(s.mu + u + step, s.x), s.mu, s.x, step

  @sc.function(symbolic_only=True)
  def two_carry_go(a: Barrier, b2: BlockFactor, p: sc.Expr) -> sc.Expr:
    return a.mu > p

  @sc.function(symbolic_only=True)
  def two_carry_step(a: Barrier, b2: BlockFactor, p: sc.Expr) -> tuple[Barrier, BlockFactor]:
    return a, b2

  @sc.function(symbolic_only=True)
  def zero_arg() -> Barrier:
    return Barrier(sc.const(1.0), sc.const(np.zeros(2)))

  @sc.function(symbolic_only=True)
  def wide13(
    a: sc.Expr,
    b: sc.Expr,
    c: sc.Expr,
    d: sc.Expr,
    e: sc.Expr,
    f: sc.Expr,
    g: sc.Expr,
    h: sc.Expr,
    i: sc.Expr,
    j: sc.Expr,
    k: sc.Expr,
    m0: sc.Expr,
    m1: sc.Expr,
  ) -> sc.Expr:
    return a

  # Positive checks
  e = sc.sym("e", ())
  s64: sc.Scalar64 = sc.sym("s", ())
  v2: sc.Vector2d = sc.sym("v", 2)
  sp: sc.SparseTensor = sc.sym("sp", (2, 2))
  arr = np.ones(2)
  b = Barrier(e, v2)
  b2 = Barrier(s64, v2)
  o = Other(e, v2)
  bf = BlockFactor((e, v2), s64)

  assert_type(lower, sc.Function[sc.Symbolic[Barrier, sc.Expr], Barrier])
  assert_type(pure_tensors, sc.Function[sc.Symbolic[sc.Vector2d, sc.Scalar64], sc.Vector2d])
  assert_type(lower(b, s64), Barrier)
  assert_type(lower(b, sp), Barrier)
  assert_type(lower.symbolic_call(b, e), Barrier)
  assert_type(lower.sparsity(b, e, of="x"), CanonicalPattern | None)
  assert_type(zero_arg(), Barrier)
  assert_type(wide13(e, e, e, e, e, e, e, e, e, e, e, e, e), sc.Expr)

  # Mixed records + non-records + plain tuples + variadic tuples.
  mb, mv = mixed(b, s64, (sp, e), v2)
  assert_type(mb, Barrier)
  assert_type(mv, sc.Expr)
  assert_type(block_step(bf), BlockFactor)
  assert_type(pure_tensors(v2, s64), sc.Expr[np.ndarray])

  # Control flow, vmap, where.
  assert_type(sc.vmap(lower, 4), sc.Function[sc.Symbolic[Barrier, sc.Expr], Barrier])
  assert_type(sc.vmap(lower, 4)(b, sc.broadcast(e)), Barrier)
  assert_type(sc.while_loop(running, lower, b, max_iter=10, params=(e,)), tuple[Barrier, sc.Expr])
  assert_type(sc.while_loop(two_carry_go, two_carry_step, (b, bf), max_iter=10, params=(e,)), tuple[tuple[Barrier, BlockFactor], sc.Expr])
  assert_type(sc.scan(scan_body, b, (e,), length=5), tuple[Barrier, tuple[sc.Expr]])
  assert_type(sc.scan(scan_indexed, b, (e,), length=5, index=True), tuple[Barrier, tuple[sc.Expr]])
  assert_type(sc.scan(scan_indexed_multi, b, (e,), length=5, index=True), tuple[Barrier, tuple[sc.Expr, sc.Expr, sc.Expr]])
  assert_type(sc.scan(two_carry_step, (b, bf), (e,), length=5), tuple[tuple[Barrier, BlockFactor], tuple[()]])
  assert_type(sc.cond(e > 0, (lower, lower), b, e), Barrier)
  assert_type(sc.cond(selector=e > 0, branches=(zero_arg, zero_arg)), Barrier)
  assert_type(sc.where(e > 0, b, b2), Barrier)
  assert_type(sc.where(e > 0, bf, bf), BlockFactor)
  # Plain tuples in sc.where still resolve to Expr (not tuple[float, float]).
  assert_type(sc.where(e > 0, (1.0, 2.0), (3.0, 4.0)), sc.Expr)

  # Symbolic-only concrete instances preserve Symbolic[...].
  assert_type(lower.instantiate(), ConcreteFunction[sc.Symbolic[Barrier, sc.Expr], Barrier])
  assert_type(lower.instantiate()(b, e), Barrier)
  assert_type(zero_arg.instantiate()(), Barrier)
  zero_arg.instantiate().numerical_call()  # ty: ignore[not-callable]
  # Negative checks
  pure_tensors(arr, arr)  # ty: ignore[invalid-argument-type]
  pure_tensors.numerical_call(arr, arr)  # ty: ignore[not-callable]
  lower(o, e)  # ty: ignore[invalid-argument-type]
  lower(b, arr)  # ty: ignore[invalid-argument-type]
  lower(b, 1.0)  # ty: ignore[invalid-argument-type]
  sc.while_loop(running, lower, o, max_iter=10, params=(e,))  # ty: ignore[no-matching-overload]
  sc.while_loop(running, lower, b, max_iter=10, params=(arr,))  # ty: ignore[no-matching-overload]
  sc.cond(e > 0, (lower, lower), o, e)  # ty: ignore[no-matching-overload]
  sc.cond(False, (lower, lower))  # ty: ignore[no-matching-overload]

  # Invalid symbolic_only definitions are not callable.
  @sc.function(symbolic_only=True)
  def bad_arr(x: np.ndarray) -> sc.Expr:
    return sc.const(x)

  @sc.function(symbolic_only=True)
  def bad_int(s: Barrier, n: int) -> Barrier:
    return s

  @sc.function(symbolic_only=True)
  def bad_rec(r: BadRecord) -> sc.Expr:
    return r.x

  @sc.function(symbolic_only=True)
  def bad_ret(s: Barrier) -> int:
    return 1

  @sc.function
  def normal_with_record(s: Barrier) -> Barrier:
    return s

  bad_arr(arr)  # ty: ignore[not-callable]
  bad_int(b, 3)  # ty: ignore[not-callable]
  bad_rec(BadRecord(e, 1))  # ty: ignore[not-callable]
  bad_ret(b)  # ty: ignore[not-callable]
  normal_with_record(b)  # ty: ignore[not-callable]
