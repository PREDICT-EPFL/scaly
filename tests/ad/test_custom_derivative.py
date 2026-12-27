"""``sc.custom_derivative``: rules set at construction, honoured wherever a body is differentiated.

Several tests give ``square`` a deliberately wrong rule, the derivative of ``1.5 x^2`` instead of
``x^2``, so a result shows which derivative ran. Values are checked against NumPy, against the body
differentiated as usual, or against finite differences.
"""

from __future__ import annotations

from typing import Annotated
import numpy as np
import pytest

import scaly as sc
from scaly.ad import calls, finite_difference
from scaly.codegen import render_c_source
from scaly.function.model import as_concrete
from scaly.ir.expr import is_map, ExprOp, topo
from scaly.passes.range import lower_function
from scaly.solvers.graph import solver_descriptor


def test_reverse_compaction_checks_each_callee_once(monkeypatch) -> None:
  import scaly.ad.sparsity as analysis

  @sc.function
  def masked(x: sc.Vector2d):
    return x * sc.const([1.0, 0.0])

  count = 0
  original = analysis._declared

  def declared(callee, output):
    nonlocal count
    count += 1
    return original(callee, output)

  monkeypatch.setattr(analysis, "_declared", declared)
  cot = sc.sym("memoized_custom_reachability", 2)
  for _ in range(300):
    cot = masked(cot)
    assert analysis._prunable_support(cot) == frozenset({0})
  assert count <= 301


@pytest.mark.parametrize("mapping", ["slice", "broadcast"])
@pytest.mark.parametrize("wrapper", ["direct", "nested", "mapped"])
def test_reverse_coordinate_maps_preserve_custom_cotangent_derivatives(mapping, wrapper) -> None:
  from scaly.ad.forward import jvp
  from scaly.ad.reverse import vjp
  from scaly.function.concrete import ConcreteFunction

  @sc.function
  def masked(x: sc.Vector2d):
    return x * sc.const([0.0, 1.0])

  @sc.function(bare=True)
  def identity(x, dx):
    return dx

  custom = sc.custom_derivative(masked, jvp=identity, sparsity=lambda of, wrt, shape: np.eye(*shape, dtype=bool))

  @sc.function
  def nested(x: sc.Vector2d):
    return custom(x)

  x = sc.sym("custom_coordinate_x", (2, 2))
  cot = sc.vmap(custom, 2)(x) if wrapper == "mapped" else sc.stack([(nested if wrapper == "nested" else custom)(x[i]) for i in range(2)])
  if mapping == "slice":
    z = sc.sym("custom_coordinate_z", (3, 2))
    expr = z[:2]
    expected_pattern = np.vstack((np.eye(4, dtype=bool), np.zeros((2, 4), dtype=bool)))
    expected = np.vstack((np.ones((2, 2)), np.zeros((1, 2))))
  else:
    z = sc.sym("custom_coordinate_z", (1, 2))
    expr = z + sc.const(np.zeros((2, 2)))
    expected_pattern = np.tile(np.eye(2, dtype=bool), (1, 2))
    expected = np.full((1, 2), 2.0)
  pulled = vjp((expr,), (z,), (cot,))[0]
  np.testing.assert_array_equal(sc.jacobian_sparsity(pulled, x).to_mask(), expected_pattern)
  delta = jvp(pulled, x, sc.const(np.ones((2, 2))))
  fn = ConcreteFunction._from_exprs("custom_coordinate_delta", [x], [delta], ["x"], ["delta"])
  np.testing.assert_array_equal(fn(np.arange(4.0).reshape(2, 2)), expected)


def test_hessian_preserves_custom_derivative_inside_slice_cotangent() -> None:
  @sc.function
  def masked(x: sc.Vector2d):
    return x * sc.const([0.0, 1.0])

  @sc.function(bare=True)
  def identity(x, dx):
    return dx

  custom = sc.custom_derivative(masked, jvp=identity, sparsity=lambda of, wrt, shape: np.eye(*shape, dtype=bool))

  @sc.function
  def square(x: sc.Vector2d):
    return x * x

  @sc.function(bare=True)
  def forward(x):
    return x * x, x

  @sc.function(bare=True)
  def backward(res, cot):
    return custom(res) * cot

  ruled = sc.custom_derivative(square, fwd=forward, bwd=backward)

  @sc.function
  def sliced(x: sc.Vector3d):
    return ruled(x[:2]).sum()

  np.testing.assert_array_equal(sc.hessian(sliced)(np.array([3.0, 4.0, 5.0])), np.diag([1.0, 1.0, 0.0]))


def _reached(fn) -> list:
  """Every ConcreteFunction ``fn`` reaches through calls and maps, ``fn`` first."""
  found, todo = [], [as_concrete(fn)]
  while todo:
    current = todo.pop()
    if current not in found:
      found.append(current)
      todo += [node.attrs["callee"] for node in topo(current.results) if node.op in (ExprOp.CALL, ExprOp.LOOP)]
  return found


@sc.function
def square(x: sc.Vector3d):
  return x * x


@sc.function(bare=True)
def square_jvp(x, dx):
  return 3.0 * x * dx


@sc.function(bare=True)
def square_fwd(x):
  return x * x, x


@sc.function(bare=True)
def square_bwd(x, ybar):
  return 3.0 * x * ybar


ruled = sc.custom_derivative(square, jvp=square_jvp, fwd=square_fwd, bwd=square_bwd)
POINT = np.array([0.3, -1.1, 0.7])


def test_a_call_honours_both_rules() -> None:
  @sc.function
  def outer(q: sc.Vector3d):
    return ruled(q.sin()).sum()

  @sc.function
  def mapped(q: sc.Vector3d):
    return ruled(q.sin())

  expected = 3.0 * np.sin(POINT) * np.cos(POINT)
  np.testing.assert_allclose(sc.gradient(outer)(POINT), expected, rtol=1e-14)
  np.testing.assert_allclose(sc.jacobian(mapped)(POINT), np.diag(expected), rtol=1e-14)
  np.testing.assert_allclose(ruled(POINT), POINT**2, rtol=1e-15)


def test_derivatives_of_the_function_itself_honour_the_rules() -> None:
  weights = np.array([1.0, -2.0, 0.5])
  np.testing.assert_allclose(sc.jacobian(ruled)(POINT), np.diag(3.0 * POINT), rtol=1e-15)
  np.testing.assert_allclose(sc.forward(ruled)(POINT, weights), 3.0 * POINT * weights, rtol=1e-15)
  np.testing.assert_allclose(sc.adjoint(ruled)(POINT, weights), 3.0 * POINT * weights, rtol=1e-15)


def test_a_map_and_a_library_function_honour_the_rules() -> None:
  batched = sc.vmap(ruled, 2)

  @sc.function
  def library(q: Annotated[sc.MatrixXd, (2, 3)]):
    return batched(q * 2.0)

  @sc.function
  def user(q: Annotated[sc.MatrixXd, (2, 3)]):
    return (library(q) * library(q)).sum()

  qv = np.stack([POINT, POINT[::-1]])
  # y = (2q)^2 under the rule y' = 3 x x', so d sum(y^2) / dq = 2 y * 3 (2q) * 2.
  expected = 2 * (2 * qv) ** 2 * 3 * (2 * qv) * 2
  np.testing.assert_allclose(sc.gradient(user)(qv), expected, rtol=1e-14)
  jac = sc.jacobian(library)(qv)
  np.testing.assert_allclose(jac, np.diag((3 * (2 * qv) * 2).reshape(-1)), rtol=1e-14)


def test_without_a_rule_a_direction_differentiates_the_body() -> None:
  forward_only = sc.custom_derivative(square, jvp=square_jvp)
  reverse_only = sc.custom_derivative(square, fwd=square_fwd, bwd=square_bwd)

  def both(fn):
    @sc.function
    def both_fn(q: sc.Vector3d):
      y = fn(q)
      return sc.jacobian(y, q), sc.gradient(y.sum(), q)

    return both_fn

  for fn, slope_jvp, slope_vjp in ((forward_only, 3.0, 2.0), (reverse_only, 2.0, 3.0)):
    jac, grad = both(fn)(POINT)
    np.testing.assert_allclose(jac, np.diag(slope_jvp * POINT), rtol=1e-15)
    np.testing.assert_allclose(grad, slope_vjp * POINT, rtol=1e-15)


def test_several_seeds_map_one_single_seed_rule() -> None:
  """Forward mode over four seeds calls the single-seed rule through one map of length four."""

  @sc.function
  def outer(q: sc.Vector3d):
    return ruled(q.sin()) * 2.0

  jac = sc.jacobian(outer)
  rules = as_concrete(ruled).rules
  assert rules is not None
  rule = rules.jvp
  maps = [node for fn in _reached(jac) for node in topo(fn.results) if is_map(node) and node.attrs["callee"] is rule]
  assert [node.attrs["length"] for node in maps] == [3]
  np.testing.assert_allclose(jac(POINT), np.diag(6.0 * np.sin(POINT) * np.cos(POINT)), rtol=1e-14)


def test_tangents_a_rule_never_reads_are_not_built() -> None:
  """An implicit rule for ``x^3 + x = p`` ignores its initial guess, so the guess, here the output
  of another Function, is never differentiated."""

  @sc.function
  def newton(p: sc.Vector3d, x0: sc.Vector3d):
    x = x0
    for _ in range(30):
      x = x - (x**3 + x - p) / (3.0 * x * x + 1.0)
    return x

  @sc.function(bare=True)
  def implicit_jvp(p, x0, dp, dx0):
    x = newton(p, x0)
    return dp / (3.0 * x * x + 1.0)

  @sc.function
  def guess(q: sc.Vector3d):
    return q.tanh()

  solve = sc.custom_derivative(newton, jvp=implicit_jvp)

  @sc.function
  def outer(q: sc.Vector3d):
    return solve(q * 2.0, guess(q))

  jac = sc.jacobian(outer)
  assert not any(fn.role == "forward" and fn.name.startswith("guess") for fn in _reached(jac))
  x = outer(POINT)
  np.testing.assert_allclose(x**3 + x, 2 * POINT, rtol=1e-14)
  np.testing.assert_allclose(jac(POINT), np.diag(2.0 / (3 * x * x + 1)), rtol=1e-12)


# --- smooth rules that are the true derivative --------------------------------------------------


@sc.function
def wave(x: sc.Vector3d, p: sc.Vector2d):
  u = (p[0] * x).sin()
  return u * p[1], (x * x).sum()


@sc.function(bare=True)
def wave_jvp(x, p, dx, dp):
  c = (p[0] * x).cos()
  return c * (dp[0] * x + p[0] * dx) * p[1] + (p[0] * x).sin() * dp[1], 2.0 * (x * dx).sum()


@sc.function(bare=True)
def wave_fwd(x, p):
  c, u = (p[0] * x).cos(), (p[0] * x).sin()
  return (u * p[1], (x * x).sum()), (x, p, c, u)


@sc.function(bare=True)
def wave_bwd(res, cot):
  x, p, c, u = res
  ybar, sbar = cot
  g = ybar * p[1] * c
  return g * p[0] + 2.0 * sbar * x, sc.stack([(g * x).sum(), (ybar * u).sum()])


smooth = sc.custom_derivative(wave, jvp=wave_jvp, fwd=wave_fwd, bwd=wave_bwd)


def _wave_point(seed: int) -> tuple[np.ndarray, np.ndarray]:
  rng = np.random.default_rng(seed)
  return rng.normal(size=3), rng.normal(size=2)


@pytest.mark.parametrize("seed", [0])
def test_rules_are_linear_dual_and_match_the_body(seed: int) -> None:
  """Random seeds: the JVP rule is linear in its tangents, ``<J v, w> = <v, J^T w>`` between the
  JVP rule and the reverse pair, and both agree with differentiating the body."""

  def probe(fn):
    @sc.function
    def probe_fn(x: sc.Vector3d, p: sc.Vector2d, v: Annotated[sc.MatrixXd, (3, 5)], w: sc.Vector3d, t: sc.AnyTensor):
      y, s = fn(x, p)
      jv = sc.jvp_many(y, x, v.T)
      xbar, pbar = sc.vjp((y, s), (x, p), (w, t))
      return jv, xbar, pbar

    return probe_fn

  x, p = _wave_point(seed)
  rng = np.random.default_rng(100 + seed)
  v, w, t = rng.normal(size=(3, 5)), rng.normal(size=3), rng.normal()
  jv, xbar, pbar = probe(smooth)(x, p, v, w, np.array(t))
  ref = probe(wave)(x, p, v, w, np.array(t))
  for got, want in zip((jv, xbar, pbar), ref, strict=True):
    np.testing.assert_allclose(got, want, rtol=1e-13, atol=1e-14)
  a, b = rng.normal(size=2)
  # Linearity: the seed columns combine as the tangents do.
  combined = probe(smooth)(x, p, np.column_stack([v[:, :3], a * v[:, 0] + b * v[:, 1], v[:, 4]]), w, np.array(t))[0]
  np.testing.assert_allclose(combined[3], a * jv[0] + b * jv[1], rtol=1e-12, atol=1e-14)
  # Duality against the y cotangent alone.
  _, xbar_y, _ = probe(smooth)(x, p, v, w, np.array(0.0))
  np.testing.assert_allclose(jv @ w, v.T @ xbar_y, rtol=1e-12)


def test_forward_over_reverse_differentiates_the_rule_and_its_residuals() -> None:
  """The Hessian of a loss through the reverse pair: forward mode differentiates ``bwd`` and the
  residuals it reads, which keep their dependence on the inputs."""

  def hessian(fn):
    @sc.function
    def loss(x: sc.Vector3d, p: sc.Vector2d):
      y, s = fn(x, p)
      return (y * y * y).sum() + s * s

    return sc.hessian(loss, wrt="x")

  x, p = _wave_point(7)
  got, want = hessian(smooth)(x, p), hessian(wave)(x, p)
  assert np.abs(want).max() > 0.1
  np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-13)


def test_forward_over_forward_differentiates_the_rule_graph() -> None:
  def second(fn):
    @sc.function
    def curvature(x: sc.Vector3d, p: sc.Vector2d):
      y, _ = fn(x, p)
      return sc.jacobian(sc.jacobian(y, x).reshape((9,)), x)

    return curvature

  x, p = _wave_point(8)
  got, want = second(smooth)(x, p), second(wave)(x, p)
  assert np.abs(want).max() > 0.1
  np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-13)
  first = sc.jacobian(smooth, "out0", "x")
  np.testing.assert_allclose(first(x, p), finite_difference(lambda z: smooth(z, p)[0], x), rtol=1e-7, atol=1e-8)


# --- a forward rule that reads the residuals of fwd ---------------------------------------------


@sc.function(bare=True)
def wave_tangent(res, directions):
  x, p, c, u = res
  dx, dp = directions
  return c * (dp[0] * x + p[0] * dx) * p[1] + u * dp[1], 2.0 * (x * dx).sum()


reading = sc.custom_derivative(wave, fwd=wave_fwd, tangent=wave_tangent, bwd=wave_bwd)


@sc.function(bare=True)
def square_tangent(x, dx):
  return 3.0 * x * dx


def test_a_tangent_rule_replaces_the_forward_derivative() -> None:
  """The wrong rule shows that forward mode ran it, with the residual ``x`` of ``square_fwd``."""
  forward_only = sc.custom_derivative(square, fwd=square_fwd, tangent=square_tangent)

  @sc.function
  def outer(q: sc.Vector3d):
    return forward_only(q.sin())

  np.testing.assert_allclose(sc.jacobian(outer)(POINT), np.diag(3.0 * np.sin(POINT) * np.cos(POINT)), rtol=1e-14)
  np.testing.assert_allclose(sc.forward(forward_only)(POINT, POINT[::-1]), 3.0 * POINT * POINT[::-1], rtol=1e-15)
  # Without ``bwd``, a gradient differentiates the body.
  np.testing.assert_allclose(
    sc.gradient(sc.Function.build(lambda q: forward_only(q).sum(), (Annotated[sc.Vector3d, "q"],)))(POINT), 2.0 * POINT, rtol=1e-15
  )


def test_only_designated_residuals_share_the_output_tangent() -> None:
  from scaly.ad.helpers import HelperKey, helper_name
  from scaly.function.api import _custom_derivative

  @sc.function(bare=True)
  def keep_square(x):
    y = x * x
    return y, y

  @sc.function(bare=True)
  def backward(y, weight):
    return y * weight

  ruled_square = sc.custom_derivative(square, fwd=keep_square, bwd=backward, tangent=square_tangent)
  shared_square = _custom_derivative(square, fwd=keep_square, bwd=backward, tangent=square_tangent, residual_tangent_outputs=(0,))

  x = sc.sym("x", 3)
  names = []
  for fn, pattern in [(ruled_square, np.eye(3, dtype=bool)), (shared_square, np.ones((3, 3), dtype=bool))]:
    callee = as_concrete(fn)
    _, saved = callee._call((x,))
    np.testing.assert_array_equal(sc.jacobian_sparsity(saved, x).to_mask(), pattern)
    key = HelperKey.of(callee, "forward", (0, 1), (0,), nseed=1, n_carry=1)
    names.append(helper_name(callee, key))
  assert names[0] != names[1]

  @sc.function
  def curvature(x: sc.Vector3d):
    return sc.hessian(ruled_square(x).sum(), x), sc.hessian(shared_square(x).sum(), x)

  own, shared = curvature(POINT)
  np.testing.assert_allclose(own, np.diag(2.0 * POINT), rtol=1e-15)
  np.testing.assert_allclose(shared, np.diag(3.0 * POINT**2), rtol=1e-15)


def test_a_tangent_rule_matches_the_body_at_first_and_second_order() -> None:
  x, p = _wave_point(9)
  rng = np.random.default_rng(109)
  v = rng.normal(size=(5, 3))

  def first(fn):
    @sc.function
    def first_fn(x: sc.Vector3d, p: sc.Vector2d, v: Annotated[sc.MatrixXd, (5, 3)]):
      y, s = fn(x, p)
      return sc.jvp_many(y, x, v), sc.jacobian(sc.concat([y, s.reshape((1,))]), p)

    return first_fn

  for got, want in zip(first(reading)(x, p, v), first(wave)(x, p, v), strict=True):
    np.testing.assert_allclose(got, want, rtol=1e-13, atol=1e-14)

  def second(fn):
    @sc.function
    def curvature(x: sc.Vector3d, p: sc.Vector2d):
      y, s = fn(x, p)
      return sc.jacobian(sc.jacobian(y, x).reshape((9,)), x), sc.jacobian(sc.gradient((y * y * y).sum() + s * s, p), p)

    return curvature

  got, want = second(reading)(x, p), second(wave)(x, p)
  assert all(np.abs(w).max() > 0.1 for w in want)
  for g, w in zip(got, want, strict=True):
    np.testing.assert_allclose(g, w, rtol=1e-12, atol=1e-13)
  np.testing.assert_allclose(sc.jacobian(reading, "out0", "x")(x, p), finite_difference(lambda z: reading(z, p)[0], x), rtol=1e-7, atol=1e-8)


def test_several_seeds_read_the_residuals_of_one_invocation() -> None:
  """A Jacobian over three seeds calls ``wave`` once for its outputs and residuals, maps the
  tangent rule once over the seeds, and no derivative helper calls ``wave`` again."""

  @sc.function
  def outer(x: sc.Vector3d, p: sc.Vector2d):
    y, s = reading(x, p)
    return y * s

  jac = sc.jacobian(outer, wrt="x")
  callee, rules = as_concrete(reading), as_concrete(reading).rules
  assert rules is not None and rules.tangent is not None
  invocations = {(g.name, node.args) for g in _reached(jac) for node in topo(g.results) if node.op == ExprOp.CALL and node.attrs["callee"] is callee}
  assert len(invocations) == 1
  maps = [node for g in _reached(jac) for node in topo(g.results) if is_map(node) and node.attrs["callee"].name == rules.tangent.name]
  # One map over the three seeds for each output the product reads.
  assert [node.attrs["length"] for node in maps] == [3, 3]
  x, p = _wave_point(10)
  np.testing.assert_allclose(jac(x, p), sc.jacobian(wave, "out0", "x")(x, p) * wave(x, p)[1] + np.outer(wave(x, p)[0], 2 * x), rtol=1e-13)


def _ruled_square_with_input(name: str):
  @sc.function
  def scalar_square(x: Annotated[sc.Scalar64, name]):
    return x * x

  @sc.function(bare=True)
  def keep(x):
    return x * x, x

  return sc.custom_derivative(scalar_square, fwd=keep, tangent=square_tangent)


@pytest.mark.parametrize("name", ["res:0", "res:res:0"])
def test_a_residual_input_never_takes_a_seed_name(name: str) -> None:
  """An input named like a residual result: the residual of one forward helper and the seed of
  another sharing its map must not take the same name."""

  @sc.function
  def product(a: Annotated[sc.Scalar64, name], b: sc.Scalar64):
    return a * b

  @sc.function(bare=True)
  def keep(a, b):
    return a * b, (a, b)

  @sc.function(bare=True)
  def product_tangent(res, directions):
    (a, b), (da, db) = res, directions
    return a * db + b * da

  ruled_product = sc.custom_derivative(product, fwd=keep, tangent=product_tangent)

  @sc.function
  def outer(x: sc.Scalar64, v: sc.Vector3d):
    return sc.jvp(sc.vmap(ruled_product, 3)(x * v, sc.broadcast(x)), x, sc.const(1.0))

  np.testing.assert_allclose(outer(np.array(2.0), np.array([1.0, 2.0, 3.0])), [4.0, 8.0, 12.0], rtol=1e-15)


def test_a_carried_scan_reads_the_residuals_of_its_own_step() -> None:
  """The forward body of a scan computes the step and its residuals once, from the body itself,
  rather than calling the ruled function again for the residuals."""
  step = _ruled_square_with_input("x")

  @sc.function
  def twice(x: sc.Scalar64):
    y, _ = sc.scan(step, x, length=2)
    return sc.jvp(y, x, sc.const(1.0))

  callee = as_concrete(step)
  assert not [node for g in _reached(twice) for node in topo(g.results) if node.op == ExprOp.CALL and node.attrs["callee"] is callee]
  np.testing.assert_allclose(twice(np.array(0.7)), 3.0 * 0.7**2 * 3.0 * 0.7, rtol=1e-15)


def test_one_mapped_direction_skips_local_coloring(monkeypatch) -> None:
  def unexpected_coloring(*args):
    pytest.fail("a single direction cannot benefit from local coloring")

  monkeypatch.setattr(calls, "_callee_mask", unexpected_coloring)

  @sc.function
  def square_entry(x: sc.Scalar64):
    return x * x

  @sc.function
  def direction(x: sc.Vector3d, v: sc.Vector3d):
    return sc.jvp(sc.vmap(square_entry, 3)(x), x, v)

  np.testing.assert_allclose(direction(POINT, POINT), 2.0 * POINT**2, rtol=1e-14)


def test_a_mapped_residual_belongs_to_the_mapped_invocation() -> None:
  """The residual read for the forward rule keeps every attribute of the map, ``max_trajectory``
  included, so lowering sees the outputs and residuals of one map."""

  @sc.function
  def square_entry(x: sc.Scalar64):
    return x * x

  @sc.function(bare=True)
  def keep_square(x):
    y = x * x
    return y, y

  step = sc.custom_derivative(square_entry, fwd=keep_square, tangent=square_tangent)

  @sc.function
  def stages(x: sc.Vector2d):
    _, (y,) = sc.scan(step, (), (x,), length=2, max_trajectory=0)
    return y, sc.jacobian(y, x)

  callee = as_concrete(step)
  loops = [node for node in topo(as_concrete(stages).results) if node.op == ExprOp.LOOP and node.attrs["callee"] is callee]
  assert sorted(node.attrs["output"] for node in loops) == [0, 1]
  assert len({(node.args, tuple(sorted((k, repr(v)) for k, v in node.attrs.items() if k != "output"))) for node in loops}) == 1
  y, jac = stages(np.array([2.0, 3.0]))
  np.testing.assert_allclose(jac, np.diag(3.0 * y), rtol=1e-15)


# --- a mapped callee with a reverse rule (ported from devrush's tests/core/ad/test_vmap.py) ------

LANES = 5


@sc.function
def layer(x: sc.Vector4d, w: Annotated[sc.VectorXd, 12]):
  z = w.reshape((3, 4)) @ x
  return z.tanh(), sc.concat([z, 2.0 * z])


@sc.function(bare=True)
def layer_fwd(x, w):
  y, z2 = layer(x, w)
  return (y, z2), (x, w, y)


@sc.function(bare=True)
def layer_bwd(res, cot):
  x, w, y = res
  ybar, zbar = cot
  g = ybar * (1.0 - y * y) + zbar[:3] + 2.0 * zbar[3:]
  return w.reshape((3, 4)).T @ g, (g.reshape((3, 1)) * x.reshape((1, 4))).reshape((12,))


layer_ruled = sc.custom_derivative(layer, fwd=layer_fwd, bwd=layer_bwd)


def _layer_loss(callee):
  batched = sc.vmap(callee, LANES)

  @sc.function
  def loss(xs: Annotated[sc.MatrixXd, (LANES, 4)], ws: Annotated[sc.MatrixXd, (LANES, 12)]):
    y, _ = batched(xs, ws)
    return (y * y * y).sum()

  return loss


def test_a_mapped_reverse_rule_reads_its_residuals_in_first_and_second_derivatives() -> None:
  """The gradient of a loss not linear in a mapped callee needs the map's output and the rule's
  residual; forward mode over that gradient differentiates the rule and the residual."""
  rng = np.random.default_rng(31)
  xs, ws = rng.normal(size=(LANES, 4)), rng.normal(size=(LANES, 12))
  ruled_loss, plain_loss = _layer_loss(layer_ruled), _layer_loss(layer)
  rules = as_concrete(layer_ruled).rules
  assert rules is not None and rules.bwd in _reached(sc.gradient(ruled_loss, wrt="xs"))
  for wrt in ("xs", "ws"):
    np.testing.assert_allclose(sc.gradient(ruled_loss, wrt=wrt)(xs, ws), sc.gradient(plain_loss, wrt=wrt)(xs, ws), rtol=1e-12, atol=1e-14)
  want = sc.hessian(plain_loss, wrt="xs")(xs, ws)
  assert np.abs(want).max() > 0.1
  np.testing.assert_allclose(sc.hessian(ruled_loss, wrt="xs")(xs, ws), want, rtol=1e-11, atol=1e-13)


# --- declared sparsity --------------------------------------------------------------------------


@sc.function
def coupled(x: sc.Vector3d):
  return x * x + x.sum()


def test_declared_sparsity_replaces_the_body_pattern() -> None:
  diagonal = sc.custom_derivative(coupled, jvp=square_jvp, sparsity=lambda of, wrt, shape: np.eye(*shape, dtype=bool))
  undeclared = sc.custom_derivative(coupled, jvp=square_jvp)
  q = sc.sym("q", 3)
  assert sc.jacobian_sparsity(coupled(q), q) == sc.SparsityPattern.dense((3, 3))
  assert sc.jacobian_sparsity(diagonal(q), q) == sc.SparsityPattern.from_mask(np.eye(3, dtype=bool))
  assert sc.jacobian_sparsity(sc.custom_derivative(square, jvp=square_jvp)(q), q) == sc.SparsityPattern.dense((3, 3))
  assert sc.jacobian_sparsity(undeclared(q), q) == sc.SparsityPattern.dense((3, 3))
  qs = sc.sym("qs", (4, 3))
  assert sc.jacobian_sparsity(sc.vmap(diagonal, 4)(qs), qs) == sc.SparsityPattern.from_mask(np.eye(12, dtype=bool))

  @sc.function
  def compact(qs: Annotated[sc.MatrixXd, (4, 3)]):
    jac = sc.sparse_jacobian(sc.vmap(diagonal, 4)(qs.sin()), qs)
    return sc.values(jac), sc.to_dense(jac)

  values, dense = compact(np.arange(12.0).reshape(4, 3) / 10)
  assert values.shape == (12,)
  s = np.sin(np.arange(12.0) / 10)
  np.testing.assert_allclose(dense, np.diag(3 * s * np.cos(np.arange(12.0) / 10)), rtol=1e-14)


def test_declared_sparsity_takes_masks_and_patterns_and_checks_their_shape() -> None:
  pattern = sc.SparsityPattern.from_mask(np.eye(3, dtype=bool))
  q = sc.sym("q", 3)
  assert sc.jacobian_sparsity(sc.custom_derivative(coupled, sparsity=lambda of, wrt, shape: pattern)(q), q) == pattern
  with pytest.raises(ValueError, match="pattern of shape"):
    sc.custom_derivative(coupled, sparsity=lambda of, wrt, shape: np.eye(2, dtype=bool))


@pytest.mark.parametrize("declared", [False, True])
@pytest.mark.parametrize("mapped", [False, True])
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("scalar", [False, True])
def test_custom_derivative_rows_outside_primal_support_survive_composition(declared: bool, mapped: bool, nested: bool, scalar: bool) -> None:
  @sc.function
  def masked(x: sc.Vector3d) -> Annotated[sc.AnyTensor, "y"]:
    return x * sc.const([0, 1, 0])

  @sc.function
  def identity_jvp(x: sc.Vector3d, dx: sc.Vector3d) -> Annotated[sc.Vector3d, "dy"]:
    return dx

  ruled = sc.custom_derivative(masked, jvp=identity_jvp, sparsity=(lambda of, wrt, shape: np.eye(*shape, dtype=bool)) if declared else None)

  @sc.function
  def wrapper(x: sc.Vector3d) -> Annotated[sc.AnyTensor, "y"]:
    return ruled(x)

  callee = wrapper if nested else ruled
  shape = (2, 3) if mapped else (3,)
  weights = np.array([2.0, 3.0, 4.0])

  @sc.function
  def derivatives(
    q: Annotated[sc.DenseTensor, sc.TensorType(shape)],
  ) -> sc.Tup[
    Annotated[sc.MatrixXd, (5 * int(np.prod(shape)), int(np.prod(shape))), "dense"],
    Annotated[sc.MatrixXd, (5 * int(np.prod(shape)), int(np.prod(shape))), "sparse"],
  ]:
    y = sc.vmap(callee, 2)(q) if mapped else callee(q)
    outputs = sc.concat([y.ravel(), y.sin().ravel(), (y * q).ravel(), (y / (q + 2)).ravel(), (y @ sc.const(np.diag(weights))).ravel()])
    dense, sparse = sc.jacobian(outputs, q), sc.to_dense(sc.sparse_jacobian(outputs, q))
    return sc.tup(dense.scalar(), sparse.scalar()) if scalar else sc.tup(dense, sparse)

  q = np.arange(np.prod(shape)).reshape(shape) / 5 + 0.1
  primal = q * np.array([0, 1, 0])
  coefficients = [np.ones(shape), np.cos(primal), q + primal, 1 / (q + 2) - primal / (q + 2) ** 2, np.broadcast_to(weights, shape)]
  expected = np.concatenate([np.diag(values.reshape(-1)) for values in coefficients])
  dense, sparse = derivatives(q)
  np.testing.assert_allclose(dense, expected)
  np.testing.assert_allclose(sparse, expected)


# --- a solve whose derivative reuses its factorization ------------------------------------------

N = 4
LOWER = [(i, j) for i in range(N) for j in range(i + 1)]


def _cholesky(a):
  lower: dict[tuple[int, int], sc.Expr] = {}
  for j in range(N):
    d = a[j, j]
    for k in range(j):
      d = d - lower[j, k] * lower[j, k]
    lower[j, j] = d.sqrt()
    for i in range(j + 1, N):
      e = a[i, j]
      for k in range(j):
        e = e - lower[i, k] * lower[j, k]
      lower[i, j] = e / lower[j, j]
  return lower


def _cho_solve(lower, b):
  y: list[sc.Expr] = []
  for i in range(N):
    e = b[i]
    for k in range(i):
      e = e - lower[i, k] * y[k]
    y.append(e / lower[i, i])
  x: dict[int, sc.Expr] = {}
  for i in reversed(range(N)):
    e = y[i]
    for k in range(i + 1, N):
      e = e - lower[k, i] * x[k]
    x[i] = e / lower[i, i]
  return sc.stack([x[i] for i in range(N)])


@sc.function
def chol_solve(A: Annotated[sc.MatrixXd, (N, N)], b: Annotated[sc.VectorXd, N]):
  return _cho_solve(_cholesky(0.5 * (A + A.T)), b)


@sc.function(bare=True)
def chol_fwd(A, b):
  lower = _cholesky(0.5 * (A + A.T))
  x = _cho_solve(lower, b)
  return x, (sc.stack([lower[ij] for ij in LOWER]), x)


@sc.function(bare=True)
def chol_bwd(res, xbar):
  packed, x = res
  lower = {ij: packed[k] for k, ij in enumerate(LOWER)}
  bbar = _cho_solve(lower, xbar)
  outer = bbar.reshape((N, 1)) * x.reshape((1, N))
  return -0.5 * (outer + outer.T), bbar


reusing = sc.custom_derivative(chol_solve, fwd=chol_fwd, bwd=chol_bwd)


def _value_and_gradient(solve):
  @sc.function
  def value_and_gradient(A: Annotated[sc.MatrixXd, (N, N)], b: Annotated[sc.VectorXd, N]):
    x = solve(A, b)
    value = (x * x * x).sum()
    abar, bbar = sc.vjp((value,), (A, b), (sc.const(1.0),))
    return value, abar, bbar

  return value_and_gradient


def _value_only(solve):
  @sc.function
  def value_only(A: Annotated[sc.MatrixXd, (N, N)], b: Annotated[sc.VectorXd, N]):
    return (solve(A, b) ** 2).sum()

  return value_only


def _spd(seed: int) -> tuple[np.ndarray, np.ndarray]:
  rng = np.random.default_rng(seed)
  m = rng.normal(size=(N, N))
  return m @ m.T + N * np.eye(N), rng.normal(size=N)


def test_a_solve_derivative_reuses_its_factorization() -> None:
  """The reverse rule reads the Cholesky factor as a residual. The value, the factor and the
  solution are results of one invocation, so the generated C takes the ``N`` square roots of one
  factorization; differentiating the steps would differentiate them instead."""
  fn = _value_and_gradient(reusing)
  a, b = _spd(3)
  value, abar, bbar = fn(a, b)
  ref = _value_and_gradient(chol_solve)(a, b)
  np.testing.assert_allclose(value, ref[0], rtol=1e-13)
  np.testing.assert_allclose(abar, ref[1], rtol=1e-11, atol=1e-13)
  np.testing.assert_allclose(bbar, ref[2], rtol=1e-11, atol=1e-13)
  x = np.linalg.solve(a, b)
  np.testing.assert_allclose(bbar, np.linalg.solve(a, 3 * x * x), rtol=1e-11)

  callee = as_concrete(reusing)
  invocations = {node.args for node in topo(as_concrete(fn).results) if node.op == ExprOp.CALL and node.attrs["callee"] is callee}
  assert len(invocations) == 1
  sqrts = [node for g in _reached(fn) for node in topo(g.results) if node.op == ExprOp.SQRT]
  assert len(sqrts) == N
  assert render_c_source(fn).count("sqrt(") == N

  # A program that reads no residual lowers the solve with its outputs only.
  primal = lower_function(_value_only(reusing))
  (proc,) = [proc for proc in primal.args[: primal.attrs["proc_count"]] if proc.attrs["name"] == callee.name]
  assert proc.attrs["param_count"] == len(callee.inputs) + len(callee.outputs)


# --- templates and errors -----------------------------------------------------------------------


def test_template_functions_and_rules_bind_per_shape() -> None:
  @sc.function(bare=True)
  def softplus(x):
    return (1.0 + x.exp()).log()

  @sc.function(bare=True)
  def softplus_jvp(x, dx):
    return dx / (1.0 + (-x).exp())

  @sc.function(bare=True)
  def softplus_fwd(x):
    return (1.0 + x.exp()).log(), 1.0 / (1.0 + (-x).exp())

  @sc.function(bare=True)
  def softplus_bwd(slope, ybar):
    return slope * ybar

  smooth_plus = sc.custom_derivative(softplus, jvp=softplus_jvp, fwd=softplus_fwd, bwd=softplus_bwd)
  assert isinstance(smooth_plus, sc.Function)
  for n in (2, 3):

    @sc.function
    def total(x: Annotated[sc.VectorXd, n]):
      return smooth_plus(x).sum()

    @sc.function
    def image(x: Annotated[sc.VectorXd, n]):
      return smooth_plus(x)

    x = np.linspace(-1.0, 2.0, n)
    np.testing.assert_allclose(sc.gradient(total)(x), 1.0 / (1.0 + np.exp(-x)), rtol=1e-14)
    np.testing.assert_allclose(sc.jacobian(image)(x), np.diag(1.0 / (1.0 + np.exp(-x))), rtol=1e-14)


def test_rules_are_fields_and_name_their_helpers() -> None:
  concrete = as_concrete(ruled)
  assert concrete.rules is not None and concrete.rules.jvp is not None and concrete.rules.bwd is not None
  assert len(concrete.results) == 2 and concrete.output_names == ("square",)
  with pytest.raises(AttributeError):
    concrete.rules = None  # ty: ignore[invalid-assignment]

  @sc.function
  def both(q: sc.Vector3d):
    return square(q) + ruled(q)

  helpers = [fn.name for fn in _reached(sc.jacobian(both)) if fn.role == "forward"]
  assert len(helpers) == len(set(helpers)) == 2


@pytest.mark.parametrize(
  ("kwargs", "match"),
  [
    ({}, "at least one"),
    ({"fwd": square_fwd}, "together"),
    ({"bwd": square_bwd}, "together"),
    ({"tangent": square_tangent}, "tangent= needs fwd="),
    ({"tangent": square_tangent, "bwd": square_bwd}, "tangent= needs fwd="),
    ({"jvp": square_jvp, "tangent": square_tangent, "fwd": square_fwd, "bwd": square_bwd}, "not both"),
  ],
)
def test_incomplete_rules_raise(kwargs, match) -> None:
  with pytest.raises(TypeError, match=match):
    sc.custom_derivative(square, **kwargs)


def test_rules_of_the_wrong_type_raise() -> None:
  @sc.function(bare=True)
  def wrong_jvp(x, dx):
    return (x * dx).sum()

  @sc.function(bare=True)
  def unpaired_fwd(x):
    return x * x

  with pytest.raises(TypeError, match="jvp"):
    sc.custom_derivative(square, jvp=wrong_jvp)
  with pytest.raises(TypeError, match="fwd"):
    sc.custom_derivative(square, fwd=unpaired_fwd, bwd=square_bwd)


def test_residual_names_avoid_output_names() -> None:
  @sc.function
  def named(x: sc.Scalar64) -> Annotated[sc.AnyTensor, "res:0"]:
    return x * x

  @sc.function(bare=True)
  def named_fwd(x):
    return x * x, x

  @sc.function(bare=True)
  def named_bwd(x, ybar):
    return 2.0 * x * ybar

  ruled_named = sc.custom_derivative(named, fwd=named_fwd, bwd=named_bwd)

  @sc.function
  def outer(q: sc.Scalar64):
    return ruled_named(q)

  assert len(set(as_concrete(ruled_named).result_names)) == 2
  np.testing.assert_allclose(outer(np.array(2.0)), 4.0)


@pytest.mark.solver("sqp")
def test_a_solver_oracle_with_rules_keeps_the_signature_its_solver_calls() -> None:
  """The bridge oracle entry writes only declared outputs; host calls may also read residuals."""
  from dataclasses import replace

  from scaly.function.concrete import ConcreteFunction
  from scaly.codegen import render_c_module
  from scaly.solvers.model import descriptor_function

  @sc.problem
  def quadratic(x: sc.Vector2d):
    return sc.ProblemSpec(minimize=(x * x).sum())

  @sc.function(bare=True)
  def base_fwd(x, params):
    return (x * x).sum(), x

  @sc.function(bare=True)
  def base_bwd(x, cot):
    return 2.0 * x * cot, ()

  descriptor = solver_descriptor(as_concrete(sc.solver(quadratic, "sqp").function))
  assert isinstance(descriptor.base, ConcreteFunction)
  base = as_concrete(sc.custom_derivative(descriptor.base, fwd=base_fwd, bwd=base_bwd))
  solver = as_concrete(descriptor_function(replace(descriptor, base=base)))

  direct = base._call(solver.inputs[:1])[0]
  for outputs in ([solver._call(solver.inputs)[0]], [solver._call(solver.inputs)[0], direct], [direct, solver._call(solver.inputs)[0]]):
    outer = ConcreteFunction._from_exprs("outer", solver.inputs, outputs, solver.input_names, [f"y{i}" for i in range(len(outputs))])
    module = render_c_module(outer)
    source = "\n".join(text for library in module._libraries for _, text in library.sources)
    signature = next(line for line in source.splitlines() if f"void {base.name}_entry_raw(" in line)
    assert signature.count("double*") == len(base.inputs) + len(base.outputs)

  residual = base._call(solver.inputs[:1])[1]
  outer = ConcreteFunction._from_exprs("outer", solver.inputs, [solver._call(solver.inputs)[0], residual], solver.input_names, ["y", "r"])
  values = [np.array([1.0, 2.0]), np.zeros(2), np.zeros(0), np.zeros(0)]
  result, residual = outer(*values)
  np.testing.assert_allclose(result, np.zeros(2), atol=1e-5)
  np.testing.assert_array_equal(residual, values[0])
