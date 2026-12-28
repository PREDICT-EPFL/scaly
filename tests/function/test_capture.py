"""Tests for issue #699 (nested input isolation) and automatic closure capture in control flow."""

from __future__ import annotations

from typing import Annotated, NamedTuple

import numpy as np
import pytest
from scipy import sparse

import scaly as sc
from scaly.codegen import render_c_module
from scaly.ir.program import ProgramOp, walk_program


class Pair(NamedTuple):
  mu: sc.Expr
  x: sc.Expr


# ---- Issue #699: nested Functions never silently alias an enclosing Function's input ----


def test_issue_699_nested_decorated_functions_reject_captured_inputs() -> None:
  x = np.array([1.0, 2.0])

  # Bare nested function with matching auto-generated name 'in0'
  @sc.function(bare=True)
  def bare_outer(a, b):
    return sc.function(bare=True)(lambda v: v + a)(b)

  with pytest.raises(ValueError, match="undeclared symbolic inputs.*in0"):
    bare_outer(x, 10 * x)

  # Annotated nested function with matching parameter name 'x' (traced eagerly at decoration time)
  with pytest.raises(ValueError, match="inner.*undeclared symbolic inputs.*x"):

    @sc.function
    def annotated_outer(x: sc.Vector2d, y: sc.Vector2d) -> sc.Vector2d:
      outer_x = x

      @sc.function
      def inner(x: sc.Vector2d) -> sc.Vector2d:
        return x + outer_x

      return inner(y)

  # Symbolic-only nested function with matching parameter name
  with pytest.raises(ValueError, match="inner_sym.*captures undeclared symbolic inputs.*x"):

    @sc.function
    def sym_only_outer(x: sc.Vector2d, y: sc.Vector2d) -> sc.Vector2d:
      outer_x = x

      @sc.function(symbolic_only=True)
      def inner_sym(x: sc.Expr) -> sc.Expr:
        return x + outer_x

      return inner_sym(y)

  # Sibling nested traces at the same depth must not alias one another's inputs.
  with pytest.raises(ValueError, match="second.*captures undeclared symbolic inputs.*x"):

    @sc.function
    def sibling_outer(a: sc.Scalar64) -> sc.Scalar64:
      saved: list[sc.Expr] = []

      @sc.function
      def first(x: sc.Scalar64) -> sc.Scalar64:
        saved.append(x)
        return x

      @sc.function
      def second(x: sc.Scalar64) -> sc.Scalar64:
        return saved[0] + 1.0

      return first(a) + second(2.0 * a)

  # @sc.function inside @sc.problem and @sc.problem inside @sc.function isolate inputs too.
  with pytest.raises(ValueError, match="inner.*captures undeclared symbolic inputs.*x"):

    @sc.problem
    def prob_with_nested_fn(x: sc.Vector2d) -> sc.ProblemSpec[sc.Vector2d]:
      ox = x

      @sc.function
      def inner(x: sc.Vector2d) -> sc.Vector2d:
        return x + ox

      return sc.ProblemSpec(minimize=sc.sumsqr(inner(x)))

  with pytest.raises(ValueError, match="inner_prob.*captures undeclared symbolic inputs.*x"):

    @sc.function
    def fn_with_nested_prob(x: sc.Vector2d, p: sc.Vector2d) -> sc.Vector2d:
      outer_x = x

      @sc.problem
      def inner_prob(x: sc.Vector2d, p: sc.Vector2d) -> sc.ProblemSpec[sc.Vector2d]:
        return sc.ProblemSpec(minimize=sc.sumsqr(x - outer_x - p))

      return x + p


def test_issue_699_same_name_non_capturing_and_shared_procedure() -> None:
  # Nested function with the same parameter name that does NOT capture works normally,
  # and its finalized inputs carry no _trace tag and match an identical top-level function.
  captured_inner: list[sc.Function] = []

  @sc.function
  def top_inner(x: sc.Vector2d) -> sc.Vector2d:
    return 2.0 * x

  @sc.function
  def outer(x: sc.Vector2d, y: sc.Vector2d) -> sc.Vector2d:
    @sc.function
    def inner(x: sc.Vector2d) -> sc.Vector2d:
      return 2.0 * x

    captured_inner.append(inner)
    return x + inner(y)

  np.testing.assert_allclose(outer(np.array([1.0, 2.0]), np.array([10.0, 20.0])), [21.0, 42.0])
  nested_inst = captured_inner[0].instantiate()
  top_inst = top_inner.instantiate()
  assert all("_trace" not in inp.attrs for inp in nested_inst.inputs)
  assert nested_inst.inputs == top_inst.inputs
  assert nested_inst.outputs == top_inst.outputs

  # Pin 2 of #699: identical anonymous branch procedures still merge in C.

  @sc.function
  def identical_branches(
    flag: Annotated[sc.DenseTensor, sc.TensorType((), sc.dtypes.bool_)],
    x: Annotated[sc.VectorXd, 16],
    y: Annotated[sc.VectorXd, 16],
  ) -> Annotated[sc.VectorXd, 16]:
    a = sc.cond(flag, (lambda: (x * x + 1.0).sin().block(), lambda: (x - 2.0).cos().block()))
    b = sc.cond(flag, (lambda: (y * y + 1.0).sin().block(), lambda: (y - 2.0).cos().block()))
    return (a * b).block()

  module = render_c_module(identical_branches, vector_width=1)
  callees = [n.attrs["callee"] for n in walk_program(module.program.args[-1]) if n.op == ProgramOp.CALL]
  assert len(callees) == 4 and len(set(callees)) == 2


# ---- Automatic closure capture in while_loop, cond, and scan ----


def test_while_loop_closure_barrier_matches_numpy() -> None:
  nx, ne, ns, nbounds, tol = 12, 5, 8, 11, 1e-8
  rng = np.random.default_rng(1)
  low, upp = np.r_[np.zeros(3), np.ones(5)], np.r_[np.ones(6), np.zeros(2)]
  floor = min(tol, 1e-4) / 11

  class Barrier(NamedTuple):
    mu: sc.Expr
    go: sc.Expr
    changed: sc.Expr

  type Slack = Annotated[sc.VectorXd, ns]
  type VecE = Annotated[sc.VectorXd, ne]
  type VecX = Annotated[sc.VectorXd, nx]
  type Bool = Annotated[sc.DenseTensor, sc.TensorType((), sc.dtypes.bool_)]

  @sc.function
  def lower_mu(
    mu: sc.Scalar64,
    duals: sc.Tup[Slack, Slack, VecE, Slack, sc.Scalar64],
    rest: sc.Tup[Slack, Slack, VecX, Slack],
  ) -> sc.Tup[sc.Scalar64, Bool]:
    zl, zu, y, yi, cinf = duals
    sl, su, dfx, dfs = rest

    def optimality(m: sc.Expr) -> sc.Expr:
      zl1 = zl.sum() + zu.sum()
      lam, zm = (zl1 + y.abs().sum() + yi.abs().sum()) / (nbounds + ne + ns), zl1 / nbounds
      du = sc.maximum(sc.norm_inf(dfx), sc.norm_inf(dfs)) / sc.maximum(1.0, lam / 100)
      co = sc.maximum(sc.norm_inf(zl * sl - m * sc.const(low)), sc.norm_inf(zu * su - m * sc.const(upp))) / sc.maximum(1.0, zm / 100)
      return sc.maximum(cinf, sc.maximum(du, co))

    def lower(s: Barrier) -> Barrier:
      nw = sc.maximum(sc.minimum(0.2 * s.mu, s.mu**1.5), floor)
      moved = sc.not_equal(nw, s.mu)
      return Barrier(nw, go=moved & (optimality(nw) < 10 * nw), changed=s.changed | moved)

    start = Barrier(mu, go=optimality(mu) < 10 * mu, changed=sc.const(False))
    final, _ = sc.while_loop(lambda s: s.go, lower, start, max_iter=30)
    return sc.tup(final.mu, final.changed)

  for _ in range(40):
    scale = 10.0 ** rng.uniform(-9, -1)
    mu0 = np.array(10.0 ** rng.uniform(-8, 0))
    zl, zu, yi, sl, su, dfs = (np.abs(rng.normal(size=ns)) * s for s in (1, 1, 1, scale, scale, scale))
    y, dfx, cinf = rng.normal(size=ne), rng.normal(size=nx) * scale, np.array(abs(rng.normal()) * scale)

    got_mu, got_changed = lower_mu(mu0, (zl, zu, y, yi, cinf), (sl, su, dfx, dfs))

    def opt_np(m: float) -> float:
      zl1 = float(zl.sum() + zu.sum())
      lam, zm = (zl1 + float(np.abs(y).sum() + np.abs(yi).sum())) / (nbounds + ne + ns), zl1 / nbounds
      du = max(float(np.abs(dfx).max()), float(np.abs(dfs).max())) / max(1.0, lam / 100)
      co = max(float(np.abs(zl * sl - m * low).max()), float(np.abs(zu * su - m * upp).max())) / max(1.0, zm / 100)
      return max(float(cinf), du, co)

    m = float(mu0)
    go, changed = opt_np(m) < 10 * m, False
    for _ in range(30):
      if not go:
        break
      nw = max(min(0.2 * m, m**1.5), floor)
      ch = nw != m
      m, go, changed = nw, ch and opt_np(nw) < 10 * nw, changed or ch

    assert bool(got_changed) == changed
    np.testing.assert_allclose(got_mu, m, rtol=1e-12, atol=1e-15)


def test_while_loop_mixed_captures_sparse_and_local_expr() -> None:
  pattern, _ = sc.SparsityPattern((2, 2), rows=(0, 1), cols=(0, 1)).canonicalize()
  A_sp = sparse.csc_array(([0.5, 0.25], ([0, 1], [0, 1])), shape=(2, 2))

  @sc.function(symbolic_only=True)
  def dec_step(s: Pair, bias: sc.Expr) -> Pair:
    return Pair(s.mu * 0.5, s.x + bias)

  @sc.function(symbolic_only=True)
  def dec_go(s: Pair) -> sc.Expr:
    return s.mu > 0.2

  @sc.function
  def entry(
    x0: sc.Vector2d,
    tol: sc.Scalar64,
    bias: sc.Vector2d,
    mat: Annotated[sc.SparseTensor, sc.TensorType((2, 2), pattern=pattern)],
  ) -> sc.Tup[sc.Scalar64, sc.Vector2d, sc.Vector2d, sc.Vector2d]:
    # 1. cond captures tol, body is a decorated function taking explicit param bias.
    final1, _ = sc.while_loop(lambda s, _b: s.mu > tol, dec_step, Pair(sc.const(1.0), x0), max_iter=10, params=(bias,))
    # 2. cond captures tol, body captures sparse mat and uses index=True.
    final2, _ = sc.while_loop(
      lambda s, i: (s.mu > tol) & (i < 3),
      lambda s, i: Pair(s.mu * 0.5, mat @ s.x + sc.cast(i, "float64")),
      Pair(sc.const(1.0), x0),
      max_iter=10,
      index=True,
    )
    # 3. 1 / tol built inside the loop body stays in the loop body graph; capture lifts only tol.
    final3, _ = sc.while_loop(
      lambda v: sc.const(False),
      lambda v: v + 1.0 / tol,
      x0,
      max_iter=5,
    )
    # 4. Decorated cond paired with capturing body (capturing a sliced outer view).
    sliced_bias = bias[0:2]
    final4, _ = sc.while_loop(dec_go, lambda s: Pair(s.mu * 0.5, s.x + sliced_bias), Pair(sc.const(1.0), x0), max_iter=10)
    return sc.tup(final1.mu, final2.x, final3, final4.x)

  # Graph check: 1 / tol stays inside loop 3's callee rather than becoming a captured loop input.
  inst = entry.instantiate()
  assert not any(node.op == sc.ExprOp.DIV for node in inst.nodes)
  loop3 = inst.outputs[2]
  assert loop3.op == sc.ExprOp.LOOP
  assert any(node.op == sc.ExprOp.DIV for node in loop3.attrs["callee"].nodes)

  mu1, x2, _, x4 = entry(np.array([4.0, 8.0]), np.array(0.2), np.array([1.0, 2.0]), A_sp)
  np.testing.assert_allclose(mu1, 0.125)
  # 3 steps: i=0 -> [2, 2], i=1 -> [1+1, 0.5+1] = [2, 1.5], i=2 -> [1+2, 0.375+2] = [3, 2.375]
  np.testing.assert_allclose(x2, [3.0, 2.375])
  # 3 steps (1.0 -> 0.5 -> 0.25 -> 0.125): x0 + 3 * bias = [7.0, 14.0]
  np.testing.assert_allclose(x4, [7.0, 14.0])

  # With tol=0.0, loop 3 runs 0 iterations and returns x0.
  _, _, x3_zero, _ = entry(np.array([4.0, 8.0]), np.array(0.0), np.array([1.0, 2.0]), A_sp)
  np.testing.assert_allclose(x3_zero, [4.0, 8.0])


def test_cond_closure_capture_and_non_hoisting() -> None:
  @sc.function(symbolic_only=True)
  def dec_branch(v: sc.Expr) -> sc.Expr:
    return v * 2.0

  @sc.function
  def entry(
    flag: Annotated[sc.DenseTensor, sc.TensorType((), sc.dtypes.bool_)], x: sc.Scalar64, y: sc.Scalar64
  ) -> sc.Tup[sc.Scalar64, sc.Scalar64, sc.Scalar64]:
    # 1. Zero-operand cond capturing different outer values; sqrt(x) MUST stay inside the True branch!
    r1 = sc.cond(flag, (lambda: (-x).sqrt() + y, lambda: x.sqrt() - y))
    # 2. Both branches compute x.sin() (not pre-computed outside): neither hoists sin out of cond.
    r2 = sc.cond(flag, (lambda: x.sin() + 1.0, lambda: x.sin() + 2.0))
    # 3. Mix decorated function branch with capturing closure branch.
    r3 = sc.cond(flag, (dec_branch, lambda v: v + y), x)
    return sc.tup(r1, r2, r3)

  # flag=False with x=-4.0: False branch computes sqrt(4)+y = 2+y, True branch sqrt(-4) never runs!
  r1, r2, r3 = entry(np.array(False), np.array(-4.0), np.array(3.0))
  np.testing.assert_allclose(r1, 5.0)
  np.testing.assert_allclose(r2, np.sin(-4.0) + 1.0)
  np.testing.assert_allclose(r3, -8.0)

  # flag=True with x=9.0: True branch computes sqrt(9)-y = 3-y, False branch sqrt(-9) never runs!
  r1, r2, r3 = entry(np.array(True), np.array(9.0), np.array(3.0))
  np.testing.assert_allclose(r1, 0.0)
  np.testing.assert_allclose(r2, np.sin(9.0) + 2.0)
  np.testing.assert_allclose(r3, 12.0)

  # Verify sin was NOT hoisted into the outer function graph (both branches compute it internally).
  inst = entry.instantiate()
  assert not any(node.op == sc.ExprOp.SIN for node in inst.nodes)

  # Pre-populate _NODE_CACHE from an unrelated function using the same input name and expression;
  # two sequential conds using x.sqrt() inside guarded branches must still NEVER hoist x.sqrt().
  @sc.function
  def prior_sqrt(x: sc.Scalar64) -> sc.Scalar64:
    return x.sqrt()

  prior_sqrt.instantiate()

  @sc.function
  def two_conds(
    f1: Annotated[sc.DenseTensor, sc.TensorType((), sc.dtypes.bool_)],
    f2: Annotated[sc.DenseTensor, sc.TensorType((), sc.dtypes.bool_)],
    x: sc.Scalar64,
  ) -> sc.Scalar64:
    a = sc.cond(f1, (lambda: sc.const(0.0), lambda: x.sqrt()))
    b = sc.cond(f2, (lambda: sc.const(0.0), lambda: x.sqrt()))
    return a + b

  assert not any(node.op == sc.ExprOp.SQRT for node in two_conds.instantiate().nodes)
  out_neg = two_conds(np.array(False), np.array(False), np.array(-4.0))
  np.testing.assert_allclose(out_neg, 0.0)
  np.testing.assert_allclose(two_conds(np.array(False), np.array(True), np.array(9.0)), 3.0)


def test_scan_closure_and_nested_captures() -> None:
  @sc.function
  def entry(A: sc.Matrix22d, b: sc.Vector2d, x0: sc.Vector2d, us: sc.Matrix22d) -> sc.Tup[sc.Vector2d, sc.Vector2d, sc.Scalar64]:
    # Scan closure capturing A and b, carrying a NamedTuple, with leading-axis xs and stacked output.
    final, (norms,) = sc.scan(
      lambda s, u: (Pair(s.mu + u.sum(), A @ s.x + u + b), sc.sumsqr(s.x)),
      Pair(sc.const(0.0), x0),
      (us,),
      length=2,
    )

    # Nested capture: while_loop inside cond inside while_loop, capturing both outer loop locals and entry's b!
    def outer_step(s: Pair) -> Pair:
      scaled_b = b * s.mu
      inner = sc.cond(
        s.mu > 0.5,
        (
          lambda: s,
          lambda: sc.while_loop(
            lambda q: q.mu > 0.25,
            lambda q: Pair(q.mu * 0.5, q.x + scaled_b + b),
            s,
            max_iter=4,
          )[0],
        ),
      )
      return Pair(inner.mu * 0.5, inner.x)

    nested_final, _ = sc.while_loop(lambda s: s.mu > 0.2, outer_step, Pair(sc.const(1.0), x0), max_iter=3)
    return sc.tup(final.x, nested_final.x, norms.sum())

  A = np.array([[1.0, 0.5], [0.0, 0.5]])
  b = np.array([1.0, -1.0])
  x0 = np.array([2.0, 4.0])
  us = np.array([[0.1, 0.2], [0.3, 0.4]])

  got_x, got_nested, got_norm_sum = entry(A, b, x0, us)

  # NumPy reference
  x = x0.copy()
  norm_sum = 0.0
  for u in us:
    norm_sum += float(np.sum(x * x))
    x = A @ x + u + b
  # Nested reference: start mu=1.0, x=x0; outer iter 1: scaled_b = 1*b, cond True, inner runs mu=1->0.5->0.25 (2 steps, adds 2*(scaled_b+b)=4*b), then mu=0.125 < 0.2 -> stops!
  ref_nested = x0 + 4.0 * b

  np.testing.assert_allclose(got_x, x)
  np.testing.assert_allclose(got_nested, ref_nested)
  np.testing.assert_allclose(got_norm_sum, norm_sum)


def test_ad_through_captured_values_and_stop_gradient() -> None:
  @sc.function
  def f(x: sc.Vector2d, w: sc.Vector2d) -> sc.Scalar64:
    # while_loop + cond + scan all capturing w (and one branch capturing stop_gradient(w)).
    loop_out, _ = sc.while_loop(
      lambda v, i: i < 3,
      lambda v, _i: v + w * v,
      x,
      max_iter=3,
      index=True,
    )
    branch_out = sc.cond(x[0] > 0.0, (lambda: loop_out, lambda: loop_out + sc.stop_gradient(w) * 10.0))
    scan_out, _ = sc.scan(lambda acc: acc + w, branch_out, length=2)
    return sc.sumsqr(scan_out)

  grad_x = sc.gradient(f, "f", "x")
  grad_w = sc.gradient(f, "f", "w")
  fwd_w = sc.forward(f, "f", "w")
  hess_w = sc.hessian(f, "f", "w")

  xv = np.array([1.5, -0.5])
  wv = np.array([0.3, 0.7])
  dw = np.array([0.4, -0.2])

  # Analytical: loop multiplies x by (1+w)^3, branch adds 10*stop_gradient(w), scan adds 2*w.
  # Value: sum((x*(1+w)^3 + 10*w_const + 2*w)^2)
  y = xv * (1.0 + wv) ** 3 + 10.0 * wv + 2.0 * wv
  dy_dx = (1.0 + wv) ** 3
  dy_dw = 3.0 * xv * (1.0 + wv) ** 2 + 2.0  # stop_gradient drops the +10!
  d2y_dw2 = 6.0 * xv * (1.0 + wv)

  np.testing.assert_allclose(grad_x(xv, wv), 2.0 * y * dy_dx, rtol=1e-12)
  np.testing.assert_allclose(grad_w(xv, wv), 2.0 * y * dy_dw, rtol=1e-12)
  np.testing.assert_allclose(fwd_w(xv, wv, dw), np.dot(2.0 * y * dy_dw, dw), rtol=1e-12)
  np.testing.assert_allclose(hess_w(xv, wv), np.diag(2.0 * (dy_dw**2 + y * d2y_dw2)), rtol=1e-12)


def test_cached_constant_not_captured_and_top_level_and_prints() -> None:
  # Pre-warm a constant expression in _NODE_CACHE before building a closure.
  _prewarmed = sc.const(1.0) + sc.const(2.0)

  @sc.function
  def use_const(x: sc.Scalar64) -> sc.Scalar64:
    out, _ = sc.while_loop(lambda v, i: i < 2, lambda v, _i: v + (sc.const(1.0) + sc.const(2.0)), x, max_iter=2, index=True)
    return out

  np.testing.assert_allclose(use_const(np.array(4.0)), 10.0)
  # Ensure the constant was NOT captured as an extra loop input (args = carry only, no outers!).
  loop_node = next(n for n in use_const.instantiate().nodes if n.op == sc.ExprOp.LOOP)
  assert len(loop_node.args) == 1

  # Top-level closure capture outside @sc.function using sc.sym directly.
  a, b = sc.sym("a", ()), sc.sym("b", ())
  expr = sc.cond(a > 0, (lambda: a - b, lambda: a + b))
  assert set(expr.inputs()) == {"a", "b"}

  # Forgotten print inside a capturing closure raises ValueError.
  with pytest.raises(ValueError, match="does not reach its outputs"):

    @sc.function
    def bad_print(x: sc.Scalar64) -> sc.Scalar64:
      def branch() -> sc.Expr:
        sc.print("branch={}", x)
        return sc.print("branch={}", x + 1.0)

      return sc.cond(x > 0, (branch, lambda: x))


def test_capture_provenance_sibling_prints_deep_body_and_name_collision(capfd: pytest.CaptureFixture[str]) -> None:
  # Precomputed zero-input effectful helper is captured once before the loop, matching explicit broadcast.
  @sc.function
  def source() -> sc.Scalar64:
    return sc.print("source={}", sc.const(5.0))

  @sc.function
  def captured_zero_arg(x: sc.Scalar64) -> sc.Scalar64:
    p = source.symbolic_call()
    return sc.scan(lambda a: a + p, x, length=3)[0]

  capfd.readouterr()
  np.testing.assert_allclose(captured_zero_arg(np.asarray(2.0)), 17.0)
  assert capfd.readouterr().out.count("source=5") == 1

  # Sibling branch building a print that interns to another branch's capture keeps its own print.
  @sc.function
  def branching_print(x: sc.Scalar64) -> sc.Scalar64:
    p = sc.print("branch={}", x)
    return sc.cond(x > 0, (lambda: p, lambda: sc.print("branch={}", x)))

  capfd.readouterr()
  np.testing.assert_allclose(branching_print(np.asarray(3.0)), 3.0)
  assert capfd.readouterr().out.count("branch=3") == 2

  # Deep inline body (1200+ ops) does not overflow recursion during capture discovery.
  @sc.function
  def deep_scan(x: sc.Scalar64) -> sc.Scalar64:
    def body(s: sc.Expr) -> sc.Expr:
      for _ in range(600):
        s = s * 0.5 + x
      return s

    return sc.scan(body, sc.const(0.0), length=2)[0]

  assert deep_scan(np.asarray(1.0)).shape == ()

  # Fallback parameter name 'in2' does not collide with an explicit parameter named 'in2'.
  class Single(NamedTuple):
    y: sc.Expr

  def named_clash(in2: sc.Expr, x: Single, x_y: sc.Expr) -> sc.Expr:
    return in2 + x.y + x_y

  s = sc.sym("s", ())
  out = sc.cond(False, (named_clash, named_clash), s, Single(s), s)
  assert out.shape == ()
