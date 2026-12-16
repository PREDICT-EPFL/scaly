"""Conditional calls select one branch, including in nested loops and derivatives."""

from typing import Annotated
import numpy as np
import pytest

import scaly as sc
from scaly.function.concrete import ConcreteFunction
from scaly.ir.expr import callees_of, invocation_key

I64 = sc.TensorType((), sc.dtypes.int64)
BOOL = sc.TensorType((), sc.dtypes.bool_)


@sc.function
def square(x: sc.Vector3d) -> sc.Tup[Annotated[sc.Vector3d, "y"], Annotated[sc.Scalar64, "cost"]]:
  return sc.tup(x * x, sc.sumsqr(x))


@sc.function
def sine(x: sc.Vector3d) -> sc.Tup[Annotated[sc.Vector3d, "y"], Annotated[sc.Scalar64, "cost"]]:
  return sc.tup(x.sin(), x.sum())


@sc.function
def affine(x: sc.Vector3d) -> sc.Tup[Annotated[sc.Vector3d, "y"], Annotated[sc.Scalar64, "cost"]]:
  return sc.tup(2 * x + 1, 3 * x.sum())


def choose(dtype=I64, branches=(square, sine, affine)):
  @sc.function
  def selected(which: sc.Scalar64, x: sc.Vector3d):
    return sc.cond(which.cast(dtype.dtype), branches, x)

  return selected


@pytest.mark.parametrize("which", [-9, 0, 1, 2, 20])
def test_integer_selection_clamps_and_groups_results(which):
  f = choose()
  x = np.array([0.4, -0.7, 1.2])
  expected = (square, sine, affine)[max(0, min(which, 2))](x)
  got = f(np.array(which, dtype=np.int64), x)
  for actual, ref in zip(got, expected, strict=True):
    np.testing.assert_allclose(actual, ref, rtol=1e-14)
  nodes = [n for n in f.instantiate().nodes if n.op == sc.ExprOp.COND]
  assert len(nodes) == 2 and invocation_key(nodes[0]) == invocation_key(nodes[1])
  assert len(callees_of(nodes[0])) == 3


@pytest.mark.parametrize("which", [False, True])
def test_boolean_false_selects_first_branch(which):
  x = np.array([0.4, -0.7, 1.2])
  got = choose(BOOL, (square, sine))(which, x)
  expected = (x * x, x @ x) if not which else (np.sin(x), x.sum())
  for actual, ref in zip(got, expected, strict=True):
    np.testing.assert_allclose(actual, ref, rtol=1e-14)


def test_cond_infers_undeclared_operand_dtypes() -> None:
  @sc.function()
  def advance(it, done):
    return it + 1, ~done

  @sc.function()
  def hold(it, done):
    return it, done

  @sc.function
  def choose_counters(select: Annotated[sc.AnyTensor, sc.arg("select", BOOL)]):
    results = []
    for value, dtype in ((np.int32(3), sc.dtypes.int32), (3, sc.dtypes.int64)):
      it, done = sc.cond(select, (hold, advance), value, False)
      assert (it.type.dtype, done.type.dtype) == (dtype, sc.dtypes.bool_)
      results.extend((it, done))
    return tuple(results)

  for select in (False, True):
    assert choose_counters(np.asarray(select)) == (3 + select, select, 3 + select, select)


def test_cond_checks_declared_operand_dtypes() -> None:
  @sc.function
  def advance_float(it: Annotated[sc.AnyTensor, sc.arg("it")]):
    return it + 1

  with pytest.raises(ValueError, match="expected dtype float64 for 'it', got int32"):
    sc.cond(False, (advance_float, advance_float), sc.const(np.int32(3)))


@pytest.mark.parametrize("which", [0, 1, 2])
def test_both_ad_modes_match_finite_differences(which):
  selector, x = sc.sym("selector"), sc.sym("x", 3)
  y, cost = sc.cond(selector.cast(sc.dtypes.int64), (square, sine, affine), x)
  seed = sc.const(np.array([0.3, -0.5, 0.7]))
  weight = sc.const(np.array([-0.2, 0.4, 0.8]))
  fwd = sc.jvp(y, x, seed)
  rev = sc.vjp((y, cost), (x,), (weight, sc.const(0.6)))[0]
  f = ConcreteFunction._from_exprs("cond_ad", (selector, x), (y, cost, fwd, rev), ("selector", "x"), ("y", "cost", "fwd", "rev"))
  xv, h = np.array([0.4, -0.7, 1.2]), 1e-6
  branch = (lambda z: (z * z, z @ z), lambda z: (np.sin(z), z.sum()), lambda z: (2 * z + 1, 3 * z.sum()))[which]
  assert seed.value is not None and weight.value is not None
  yp, _ = branch(xv + h * seed.value)
  ym, _ = branch(xv - h * seed.value)

  def objective(z):
    a, b = branch(z)
    return weight.value @ a + 0.6 * b

  grad = [(objective(xv + h * d) - objective(xv - h * d)) / (2 * h) for d in np.eye(3)]
  got = f(np.int64(which), xv)
  np.testing.assert_allclose(got[2], (yp - ym) / (2 * h), atol=1e-9)
  np.testing.assert_allclose(got[3], grad, atol=1e-9)


def test_cond_inside_scan_and_map():
  @sc.function
  def add(c: sc.Scalar64, x: sc.Scalar64):
    return c + x

  @sc.function
  def subtract(c: sc.Scalar64, x: sc.Scalar64):
    return c - x

  @sc.function
  def step(c: sc.Scalar64, x: sc.Scalar64):
    cnext = sc.cond(x < 0, (add, subtract), c, x)
    return cnext, cnext

  @sc.function
  def scan(xs: sc.Vector5d):
    c, (ys,) = sc.scan(step, sc.const(0.0), (xs,), length=5)
    return c, ys

  xs = np.array([0.3, -0.7, 0.4, -0.2, 0.9])
  c, ys = scan(xs)
  np.testing.assert_allclose(ys, np.cumsum(np.abs(xs)))
  np.testing.assert_allclose(c, np.abs(xs).sum())
  got = sc.vmap(step, 5)(np.zeros(5), xs)
  np.testing.assert_allclose(got[0], np.abs(xs))


def test_support_and_sparsity_union_specialize_all_branches():
  @sc.function
  def left(x: sc.Vector3d):
    return x * sc.const([1.0, 0.0, 0.0])

  @sc.function
  def right(x: sc.Vector3d):
    return sc.stack([sc.const(0.0), x[0] + x[1], sc.const(0.0)])

  selector, x = sc.sym("s", dtype=sc.dtypes.int64), sc.sym("x", 3)
  y = sc.cond(selector, (left, right), x)
  assert y.support == frozenset({0, 1})
  np.testing.assert_array_equal(sc.jacobian_sparsity(y, x).to_mask(), [[1, 0, 0], [1, 1, 0], [0, 0, 0]])
  z = sc.cond(selector, (left, right), x * sc.const([0.0, 1.0, 0.0]))
  assert z.support == frozenset({1})
  np.testing.assert_array_equal(sc.jacobian_sparsity(z, x).to_mask(), [[0, 0, 0], [0, 1, 0], [0, 0, 0]])
  assert sc.jacobian_sparsity(y, selector).nnz == 0


@pytest.mark.parametrize("which", [0.0, 1.0])
def test_derivatives_of_a_mapped_conditional_with_multiple_operands(which):
  @sc.function
  def product(x: sc.Scalar64, a: sc.Scalar64):
    return x * a

  @sc.function
  def wave(x: sc.Scalar64, a: sc.Scalar64):
    return x.sin()

  @sc.function
  def branch(s: sc.Scalar64, x: sc.Scalar64, a: sc.Scalar64):
    return sc.cond(s.cast(sc.dtypes.bool_), (product, wave), x, a)

  s, x, a = sc.sym("s"), sc.sym("x", 5), sc.sym("a", 5)
  y = sc.vmap(branch, 5)(sc.broadcast(s), x, a)
  seeds = sc.const(np.eye(5))
  forward = sc.jvp_many(y, x, seeds)
  gx, ga = sc.vjp((y,), (x, a), (sc.const(np.ones(5)),))
  fun = ConcreteFunction._from_exprs("mapped_cond_ad", [s, x, a], [y, forward, gx, ga], ["s", "x", "a"], ["y", "fwd", "gx", "ga"])
  xv, av = np.linspace(-0.5, 0.5, 5), np.linspace(1.0, 2.0, 5)
  result = fun(which, xv, av)
  slope = np.cos(xv) if which else av
  np.testing.assert_allclose(result[0], np.sin(xv) if which else xv * av)
  np.testing.assert_allclose(result[1], np.diag(slope))
  np.testing.assert_allclose(result[2], slope)
  np.testing.assert_allclose(result[3], np.zeros(5) if which else xv)


def test_zero_operand_and_single_branch_calls():
  @sc.function()
  def first():
    return sc.const(2.0)

  @sc.function()
  def second():
    return sc.const(3.0)

  @sc.function
  def f(s: sc.Scalar64):
    return sc.cond(s.cast(sc.dtypes.int32), (first, second)), sc.cond(s.cast(sc.dtypes.int64), (first,))

  np.testing.assert_array_equal(f(np.array(-10.0)), [2.0, 2.0])
  np.testing.assert_array_equal(f(np.array(10.0)), [3.0, 2.0])
  assert "cond" in sc.__all__ and sc.cond.__doc__


@pytest.mark.parametrize(
  "selector,branches,match",
  [(0.0, (square, sine), "selector"), (True, (square, sine, affine), "two branches"), (0, (), "tuple"), (0, [square, sine], "tuple")],
)
def test_builder_rejects_invalid_selectors_and_branches(selector, branches, match):
  with pytest.raises((ValueError, TypeError), match=match):
    sc.cond(selector, branches, sc.sym("x", 3))


def test_verifier_rejects_mismatched_branch_results():
  from scaly.ir.spec import VerifyError

  @sc.function
  def bad(x: sc.Vector3d):
    return x.sum(), x

  selector, x = sc.sym("selector", dtype=sc.dtypes.int64), sc.sym("x", 3)
  with pytest.raises(ValueError, match="matching output shapes"):
    sc.cond(selector, (square, bad), x)
  y = sc.Expr(sc.ExprOp.COND, (selector, x), x.type, attrs={"branches": (square.instantiate(), bad.instantiate()), "output": 0})
  with pytest.raises(VerifyError, match="outputs must match"):
    sc.verify_expr(y)


def test_sparse_branch_layouts_and_both_derivatives():
  from scaly.ir.types import CanonicalPattern

  pattern = CanonicalPattern((3, 3), (0, 1, 2, 2), (0, 1, 0, 2))
  type_ = sc.TensorType((3, 3), pattern=pattern)

  @sc.function
  def squared(x: Annotated[sc.AnyTensor, sc.arg("x", type_, layout="csr")]) -> Annotated[sc.AnyTensor, sc.arg("y", type_, layout="csc")]:
    return x * x

  @sc.function
  def doubled(x: Annotated[sc.AnyTensor, sc.arg("x", type_, layout="csc")]) -> Annotated[sc.AnyTensor, sc.arg("y", type_, layout="csr")]:
    return 2 * x

  s, x = sc.sym("s"), sc.sym("x", (3, 3))
  sx = sc.from_dense(x, pattern)
  y = sc.cond(s.cast(sc.dtypes.bool_), (squared, doubled), sx)
  seed = sc.const(np.ones((3, 3)))
  forward = sc.to_dense(sc.jvp(y, x, seed))
  reverse = sc.vjp((sc.to_dense(y),), (x,), (seed,))[0]
  fun = ConcreteFunction._from_exprs("sparse_cond", [s, x], [sc.to_dense(y), forward, reverse], ["s", "x"], ["y", "fwd", "rev"])
  xv = np.zeros((3, 3))
  xv[pattern.rows, pattern.cols] = [1.0, 2.0, 3.0, 4.0]
  for flag in (0.0, 1.0):
    got = fun(flag, xv)
    np.testing.assert_allclose(got[0], 2 * xv if flag else xv * xv)
    derivative = np.zeros((3, 3))
    derivative[pattern.rows, pattern.cols] = 2 if flag else 2 * xv[pattern.rows, pattern.cols]
    np.testing.assert_allclose(got[1], derivative)
    np.testing.assert_allclose(got[2], derivative)


def test_custom_branch_rules_preserve_derivatives_outside_primal_support():
  @sc.function
  def masked(x: sc.Vector2d):
    return x * sc.const([0.0, 1.0])

  @sc.function
  def tangent(x: sc.Vector2d, dx: sc.Vector2d):
    return dx

  @sc.function
  def forward(x: sc.Vector2d):
    return masked(x), x

  @sc.function
  def backward(residual: sc.Vector2d, cot: sc.Vector2d):
    return cot

  ruled = sc.custom_derivative(masked, jvp=tangent, fwd=forward, bwd=backward, sparsity=lambda of, wrt, shape: np.eye(*shape, dtype=bool))
  selector, x = sc.sym("s"), sc.sym("x", 2)
  y = sc.cond(selector.cast(sc.dtypes.bool_), (masked, ruled), x)
  dy = sc.jvp(y, x, sc.const(np.ones(2)))
  dx = sc.vjp((y,), (x,), (sc.const(np.ones(2)),))[0]
  f = ConcreteFunction._from_exprs("custom_cond_ad", [selector, x], [y, dy, dx], ["s", "x"], ["y", "dy", "dx"])
  np.testing.assert_array_equal(sc.jacobian_sparsity(y, x).to_mask(), np.eye(2, dtype=bool))
  for flag in (0.0, 1.0):
    got = f(flag, np.array([2.0, 3.0]))
    np.testing.assert_array_equal(got[0], [0.0, 3.0])
    for result in got[1:]:
      np.testing.assert_array_equal(result, [1.0, 1.0] if flag else [0.0, 1.0])


def test_selected_multioutput_branch_runs_once(capfd):
  @sc.function
  def first(x: sc.Scalar64):
    value = sc.print("first {}", x)
    return value + 1, value * value

  @sc.function
  def second(x: sc.Scalar64):
    value = sc.print("second {}", x)
    return value - 1, value.sin()

  @sc.function
  def f(x: sc.Scalar64):
    return sc.cond(x < 0, (first, second), x)

  np.testing.assert_allclose(f(np.array(2.0)), [3.0, 4.0])
  assert capfd.readouterr().out == "first 2\n"
  np.testing.assert_allclose(f(np.array(-2.0)), [-3.0, np.sin(-2.0)])
  assert capfd.readouterr().out == "second -2\n"


def test_only_selected_derivative_branch_recomputes_its_primal(capfd):
  @sc.function
  def first(x: sc.Scalar64):
    return sc.print("square {}", x) ** 2

  @sc.function
  def second(x: sc.Scalar64):
    return sc.print("log {}", x).log()

  @sc.function
  def derivatives(x: sc.Scalar64):
    y = sc.cond(x < 0, (second, first), x)
    return sc.jvp(y, x, sc.const(1.0)), sc.vjp((y,), (x,), (sc.const(1.0),))[0]

  np.testing.assert_allclose(derivatives(np.array(-2.0)), [-4.0, -4.0])
  assert capfd.readouterr().out == "square -2\nsquare -2\n"
  np.testing.assert_allclose(derivatives(np.array(2.0)), [0.5, 0.5])
  assert capfd.readouterr().out == "log 2\nlog 2\n"


def test_forward_does_not_differentiate_an_unused_loop_result():
  @sc.function
  def step(x: sc.Scalar64):
    return x + 1

  @sc.function
  def branch(x: sc.Scalar64):
    final, _ = sc.scan(step, x, (), length=2)
    return x * x, final

  x = sc.sym("unused_loop_x")
  y, _ = sc.cond(x < 0, (branch, branch), x)
  dy = sc.jvp(y, x, sc.const(1.0))
  f = ConcreteFunction._from_exprs("cond_unused_loop", [x], [dy], ["x"], ["dy"])
  np.testing.assert_allclose(f(np.array(2.0)), [4.0])


def test_csc_input_is_canonical_before_either_branch():
  from scipy import sparse
  from scaly.ir.types import CanonicalPattern

  pattern = CanonicalPattern((3, 3), (0, 1, 2, 2), (0, 1, 0, 2))
  type_ = sc.TensorType((3, 3), pattern=pattern)

  @sc.function
  def squared(x: Annotated[sc.AnyTensor, sc.arg("x", type_, layout="csr")]) -> Annotated[sc.AnyTensor, sc.arg("y", type_, layout="csc")]:
    return x * x

  @sc.function
  def doubled(x: Annotated[sc.AnyTensor, sc.arg("x", type_, layout="csc")]) -> Annotated[sc.AnyTensor, sc.arg("y", type_, layout="csr")]:
    return 2 * x

  @sc.function
  def f(s: sc.Scalar64, x: Annotated[sc.AnyTensor, sc.arg("x", type_, layout="csc")]):
    y = sc.cond(s.cast(sc.dtypes.bool_), (squared, doubled), x)
    return sc.to_dense(y), sc.to_dense(x) + sc.to_dense(y)

  x = sparse.csc_array([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [3.0, 0.0, 4.0]])
  for selector in (1.0, 0.0, 1.0):
    expected = 2 * x.toarray() if selector else x.toarray() ** 2
    got = f(np.array(selector), x)
    np.testing.assert_array_equal(got[0], expected)
    np.testing.assert_array_equal(got[1], x.toarray() + expected)


@pytest.mark.parametrize("nested", [False, True])
def test_sparsity_of_two_conditional_calls_keeps_temporary_nodes_alive(nested):
  @sc.function
  def f(i: Annotated[sc.AnyTensor, sc.arg("i", I64)], p: sc.Vector3d, x: sc.Vector3d):
    yp, _ = sc.cond(i, (square, sine), p)
    yx, _ = sc.cond(i, (square, sine), x)
    return sc.concat([yp, yx])

  i, p, x = sc.sym("two_cond_i", dtype=sc.dtypes.int64), sc.sym("two_cond_p", 3), sc.sym("two_cond_x", 3)
  y = f(i, p, x) if nested else f.instantiate().outputs[0]
  wrt = x if nested else f.instantiate().inputs[2]
  expected = np.vstack([np.zeros((3, 3), dtype=bool), np.eye(3, dtype=bool)])
  for _ in range(20):
    np.testing.assert_array_equal(sc.jacobian_sparsity(y, wrt).to_mask(), expected)


def test_both_dialects_render_conditional_calls():
  from scaly.passes.range import lower_function

  f = choose().instantiate()
  expressions = sc.format_expr(f.outputs)
  assembly = sc.render_expr_assembly(f)
  program = lower_function(f)
  program_assembly = sc.render_program_assembly(program)
  assert "cond [square, sine, affine]" in expressions
  assert 'branches=["square", "sine", "affine"]' in assembly
  assert "prog.if " in program_assembly and "} else {" in program_assembly


def test_a_conditional_returned_in_csc_order_is_reordered():
  from scipy import sparse

  pattern = sc.SparsityPattern((2, 2), (0, 1), (1, 0)).canonicalize()[0]
  type_ = sc.TensorType(pattern.shape, pattern=pattern)
  identity = sc.Function.from_trees(lambda x: x, (sc.arg("x", type_),), name="identity")

  @sc.function
  def f(x: Annotated[sc.AnyTensor, sc.arg("x", type_)]) -> Annotated[sc.AnyTensor, sc.arg("y", type_, layout="csc")]:
    return sc.cond(sc.const(False, dtype=sc.dtypes.bool_), (identity, identity), x)

  x = sparse.csr_array([[0.0, 2.0], [3.0, 0.0]])
  y = f(x)
  assert isinstance(y, sparse.csc_array)
  np.testing.assert_array_equal(y.toarray(), x.toarray())


def test_equal_conditionals_with_different_hints_bind_both_results():
  square = sc.Function.from_trees(lambda x: x * x, (sc.arg("x", 4),), name="square")

  @sc.function
  def f(x: sc.Vector4d):
    flag = x[0] > 0
    return sc.cond(flag, (square, square), x), sc.cond(flag, (square, square), x).block()

  x = np.linspace(-1.0, 2.0, 4)
  for got in f(x):
    np.testing.assert_allclose(got, x * x)
