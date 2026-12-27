"""Static typing checks for inline Python callables and closure capture in control flow."""

from typing import TYPE_CHECKING, NamedTuple, assert_type

import numpy as np

import scaly as sc

if TYPE_CHECKING:

  class Barrier(NamedTuple):
    mu: sc.Expr
    go: sc.Expr

  class Other(NamedTuple):
    mu: sc.Expr
    go: sc.Expr

  e = sc.sym("e", ())
  v = sc.sym("v", 2)
  arr = np.ones(2)
  b = Barrier(e, e > 0)
  o = Other(e, e > 0)

  def step(s: Barrier) -> Barrier:
    return s._replace(mu=0.5 * s.mu)

  def step_param(s: Barrier, alpha: sc.Expr) -> Barrier:
    return s._replace(mu=alpha * s.mu)

  def step_idx(s: Barrier, i: sc.Expr) -> Barrier:
    return s._replace(mu=s.mu + i)

  # while_loop with inline closures (no params, with params, 5 params, 2 carries, index=True)
  def step_five(s: Barrier, p1: sc.Expr, p2: sc.Expr, p3: sc.Expr, p4: sc.Expr, p5: sc.Expr) -> Barrier:
    return s._replace(mu=s.mu + p1 + p2 + p3 + p4 + p5)

  def go_five(s: Barrier, p1: sc.Expr, p2: sc.Expr, p3: sc.Expr, p4: sc.Expr, p5: sc.Expr) -> sc.Expr:
    return s.go

  def two_step(a: Barrier, b2: sc.Expr) -> tuple[Barrier, sc.Expr]:
    return a, b2 + 1.0

  def two_go(a: Barrier, b2: sc.Expr) -> sc.Expr:
    return a.go

  assert_type(sc.while_loop(lambda s: s.go, step, b, max_iter=10), tuple[Barrier, sc.Expr])
  assert_type(sc.while_loop(lambda s, a: s.go, step_param, b, max_iter=10, params=(e,)), tuple[Barrier, sc.Expr])
  assert_type(sc.while_loop(go_five, step_five, b, max_iter=10, params=(e, e, e, e, e)), tuple[Barrier, sc.Expr])
  assert_type(sc.while_loop(two_go, two_step, (b, e), max_iter=10), tuple[tuple[Barrier, sc.Expr], sc.Expr])
  assert_type(sc.while_loop(lambda s, i: s.go, step_idx, b, max_iter=10, index=True), tuple[Barrier, sc.Expr])

  # cond with inline closures (0 operands, keyword args, 1 operand, mixed decorated + closure)
  @sc.function(symbolic_only=True)
  def dec_step(s: Barrier) -> Barrier:
    return s

  assert_type(sc.cond(e > 0, (lambda: b, lambda: step(b))), Barrier)
  assert_type(sc.cond(selector=e > 0, branches=(lambda: e, lambda: -e)), sc.Expr)
  assert_type(sc.cond(e > 0, (lambda s: step(s), lambda s: s), b), Barrier)
  assert_type(sc.cond(e > 0, (dec_step, lambda s: step(s)), b), Barrier)

  # scan with inline closures (carry-only, 1/2/3 outputs, 2 carries, index=True)
  def scan_one(s: Barrier, u: sc.Expr) -> tuple[Barrier, sc.Expr]:
    return s._replace(mu=s.mu + u), s.mu

  def scan_two(s: Barrier, u: sc.Expr) -> tuple[Barrier, sc.Expr, sc.Expr]:
    return s._replace(mu=s.mu + u), s.mu, s.go

  def scan_idx(s: Barrier, i: sc.Expr, u: sc.Expr) -> tuple[Barrier, sc.Expr]:
    return s._replace(mu=s.mu + u + i), s.mu

  def scan_idx_three(s: Barrier, i: sc.Expr, u: sc.Expr) -> tuple[Barrier, sc.Expr, sc.Expr, sc.Expr]:
    return s._replace(mu=s.mu + u + i), s.mu, s.go, i

  assert_type(sc.scan(step, b, length=5), tuple[Barrier, tuple[()]])
  assert_type(sc.scan(scan_one, b, (v,), length=5), tuple[Barrier, tuple[sc.Expr]])
  assert_type(sc.scan(scan_two, b, (v,), length=5), tuple[Barrier, tuple[sc.Expr, sc.Expr]])
  assert_type(sc.scan(scan_idx, b, (v,), length=5, index=True), tuple[Barrier, tuple[sc.Expr]])
  assert_type(sc.scan(scan_idx_three, b, (v,), length=5, index=True), tuple[Barrier, tuple[sc.Expr, sc.Expr, sc.Expr]])
  assert_type(sc.scan(two_step, (b, e), length=5), tuple[tuple[Barrier, sc.Expr], tuple[()]])
  sc.scan(lambda a, b2: (a + 1, b2 + 1), (e, e), length=2)

  # Negative checks
  sc.while_loop(lambda s: s.go, step, o, max_iter=10)  # ty: ignore[no-matching-overload]
  sc.while_loop(lambda s, a: s.go, step_param, b, max_iter=10, params=(arr,))  # ty: ignore[no-matching-overload]
  sc.cond(e > 0, (lambda s: step(s), lambda s: s), o)  # ty: ignore[invalid-argument-type]
  sc.cond(e > 0, (lambda s: step(s), lambda s: s), arr)  # ty: ignore[no-matching-overload]
