"""``scan`` and ``while_loop`` build one ``LOOP`` node that computes what a NumPy loop and the unrolled chain of calls compute."""

from __future__ import annotations

from typing import Annotated
import numpy as np
import pytest

import scaly as sc
from scaly.function.concrete import ConcreteFunction
from scaly.function.model import as_concrete
from scaly.function.sugar import _loop_node
from scaly.ir.expr import callees_of
from scaly.ir.layout import SparseLayout
from scaly.ir.spec import VerifyError
from tests.passes.range.counting import loop_carry_storage

DT = 0.1
from_exprs = ConcreteFunction._from_exprs
I64 = sc.TensorType((), sc.dtypes.int64)
BOOL = sc.TensorType((), sc.dtypes.bool_)


@sc.function
def rk4(z: sc.Vector4d, u: sc.Scalar64) -> sc.Tup[Annotated[sc.Vector4d, "znext"], Annotated[sc.Scalar64, "cost"]]:
  def f(s):
    return sc.stack([s[2], s[3], u - 0.1 * s[2], -9.81 * s[1].sin() - u * s[1].cos()])

  k1 = f(z)
  k2 = f(z + 0.5 * DT * k1)
  k3 = f(z + 0.5 * DT * k2)
  k4 = f(z + DT * k3)
  return sc.tup(z + (DT / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4), sc.sumsqr(z) + 0.01 * u * u)


def rk4_numpy(z: np.ndarray, us: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  def f(s, u):
    return np.array([s[2], s[3], u - 0.1 * s[2], -9.81 * np.sin(s[1]) - u * np.cos(s[1])])

  costs = []
  for u in us:
    costs.append(z @ z + 0.01 * u * u)
    k1 = f(z, u)
    k2 = f(z + 0.5 * DT * k1, u)
    k3 = f(z + 0.5 * DT * k2, u)
    k4 = f(z + DT * k3, u)
    z = z + (DT / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
  return z, np.array(costs)


def rollout(length: int, *, unrolled: bool = False) -> sc.Function:
  @sc.function(f"roll_{unrolled:d}_{length}")
  def roll(z0: sc.Vector4d, us: Annotated[sc.VectorXd, length]) -> sc.Tup[Annotated[sc.Vector4d, "zN"], Annotated[sc.VectorXd, length, "costs"]]:
    if not unrolled:
      zn, (costs,) = sc.scan(rk4, z0, (us,), length=length)
      return sc.tup(zn, costs)
    z, costs = z0, []
    for k in range(length):
      z, c = rk4(z, us[k])
      costs.append(c)
    return sc.tup(z, sc.stack(costs))

  return roll


Z0 = np.array([0.1, 0.4, -0.2, 0.05])


@pytest.mark.parametrize("length", [1, 2, 7])
def test_scan_matches_unrolled_calls_and_numpy(length: int) -> None:
  us = np.sin(np.arange(length) * 0.3)
  zn, costs = rk4_numpy(Z0, us)
  for unrolled in (False, True):
    got = rollout(length, unrolled=unrolled)(Z0, us)
    np.testing.assert_allclose(got[0], zn, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(got[1], costs, rtol=1e-12, atol=1e-12)


def test_long_scan_matches_numpy() -> None:
  us = np.sin(np.arange(1000) * 0.01) * 0.2
  zn, costs = rk4_numpy(Z0, us)
  got = rollout(1000)(Z0, us)
  np.testing.assert_allclose(got[0], zn, rtol=1e-10, atol=1e-10)
  np.testing.assert_allclose(got[1], costs, rtol=1e-10, atol=1e-10)


def test_scan_of_length_zero_returns_the_init_bit_for_bit() -> None:
  z0 = np.array([0.1, -0.0, np.inf, np.nan])
  got = rollout(0)(z0, np.zeros(0))
  assert got[0].tobytes() == z0.tobytes() and got[1].shape == (0,)


@pytest.mark.parametrize("hint", ["scalar", "block", "opaque"])
def test_lowering_hints_on_function_inputs(hint: str) -> None:
  @sc.function
  def passthrough(x: sc.Vector4d) -> sc.Tup[sc.Vector4d, sc.Vector4d]:
    return sc.tup(getattr(x, hint)(), 2.0 * x)

  @sc.function
  def step(carry: sc.Vector4d, x: sc.Vector4d) -> sc.Tup[sc.Vector4d, sc.Vector4d]:
    return sc.tup(carry + x, getattr(x, hint)())

  @sc.function
  def run(xs: Annotated[sc.MatrixXd, (2, 4)]):
    def inline(carry: sc.Expr, x: sc.Expr) -> tuple[sc.Expr, sc.Expr]:
      return carry + x, getattr(x, hint)()

    direct, (slices,) = sc.scan(step, sc.const(np.zeros(4)), (xs,), length=2)
    final, (history,) = sc.scan(inline, sc.const(np.zeros(4)), (xs,), length=2)
    return direct, slices, final, history

  xs = np.arange(8.0).reshape(2, 4)
  same, doubled = passthrough(xs[0])
  np.testing.assert_array_equal(same, xs[0])
  np.testing.assert_array_equal(doubled, 2 * xs[0])
  direct, slices, final, history = run(xs)
  np.testing.assert_array_equal(direct, xs.sum(axis=0))
  np.testing.assert_array_equal(slices, xs)
  np.testing.assert_array_equal(final, xs.sum(axis=0))
  np.testing.assert_array_equal(history, xs)


@pytest.mark.parametrize("loop", ["scan", "while_loop"])
@pytest.mark.parametrize("starts_sparse", [False, True])
def test_loop_reports_a_carry_changing_sparse_storage(loop: str, starts_sparse: bool) -> None:
  @sc.function(bare=True)
  def change_storage(carry, x):
    next_carry = carry.to_dense() if starts_sparse else sc.sparsify(carry + x[:, None] * x[None, :])
    return next_carry, x

  @sc.function(bare=True)
  def change_storage_while(carry, x):
    return change_storage(carry, x)[0]

  initial = sc.sym("P", (3, 3))
  if starts_sparse:
    initial = sc.sparsify(initial)
  entering, leaving = ("sparse", "dense") if starts_sparse else ("dense", "sparse")
  fix = r"sc\.sparsify" if starts_sparse else r"\.to_dense\(\)"
  match = rf"{loop}.*change_storage.*carry.*{entering}.*{leaving}.*{fix}"
  with pytest.raises(TypeError, match=match):
    if loop == "scan":
      result = sc.scan(change_storage, initial, (sc.sym("xs", (5, 3)),), length=5)[0]
    else:
      result = sc.while_loop(lambda carry, x: x[0] > 0, change_storage_while, initial, params=(sc.sym("x", 3),), max_iter=5)[0]
    ConcreteFunction._from_exprs("run", tuple(result.inputs().values()), (result,), tuple(result.inputs()), ("result",))


def test_matrix_carry_kalman_filter_matches_numpy() -> None:
  """A matrix carry beside a vector carry: the covariance recursion of a Kalman filter."""
  n = 3
  a = np.array([[1.0, DT, 0.0], [0.0, 1.0, DT], [0.0, 0.0, 0.98]])
  c = np.array([1.0, 0.0, 0.0])
  q, r = 0.01 * np.eye(n), 0.1

  @sc.function
  def kf_step(
    x: Annotated[sc.VectorXd, n], p: Annotated[sc.MatrixXd, (n, n), "P"], y: sc.Scalar64
  ) -> sc.Tup[Annotated[sc.VectorXd, n, "xn"], Annotated[sc.MatrixXd, (n, n), "Pn"], Annotated[sc.Scalar64, "xhat"]]:
    xp, pp = sc.const(a) @ x, sc.const(a) @ p @ sc.const(a.T) + sc.const(q)
    gain = (pp @ sc.const(c)) / (sc.dot(sc.const(c), pp @ sc.const(c)) + r)
    xn = xp + gain * (y - sc.dot(sc.const(c), xp))
    return sc.tup(xn, pp - gain.reshape((n, 1)) @ (sc.const(c).reshape((1, n)) @ pp), xn[0])

  @sc.function
  def kf(x0: Annotated[sc.VectorXd, n], p0: Annotated[sc.MatrixXd, (n, n), "P0"], ys: Annotated[sc.VectorXd, 40]):
    (x, p), (xhat,) = sc.scan(kf_step, (x0, p0), (ys,), length=40)
    return x, p, xhat

  meas = np.sin(np.arange(40) * 0.2) + 0.05 * np.random.default_rng(0).normal(size=40)
  xv, pv, ref = np.zeros(n), np.eye(n), []
  for yk in meas:
    xv, pv = a @ xv, a @ pv @ a.T + q
    k = pv @ c / (c @ pv @ c + r)
    xv = xv + k * (yk - c @ xv)
    pv = pv - np.outer(k, c @ pv)
    ref.append(xv[0])
  got = kf(np.zeros(n), np.eye(n), meas)
  np.testing.assert_allclose(got[0], xv, rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(got[1], pv, rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(got[2], ref, rtol=1e-12, atol=1e-12)


@sc.function
def mix(c: sc.Vector2d, w: sc.Vector2d, v: sc.Scalar64) -> sc.Tup[Annotated[sc.Vector2d, "cn"], Annotated[sc.Scalar64, "y"]]:
  return sc.tup(c * w + v, c[0] - v)


def mix_numpy(c: np.ndarray, w: np.ndarray, vs: list[float]) -> tuple[np.ndarray, list[float]]:
  ys = []
  for v in vs:
    ys.append(c[0] - v)
    c = c * w + v
  return c, ys


@pytest.mark.parametrize("reverse", [False, True])
def test_parameters_windows_and_reverse(reverse: bool) -> None:
  """``w`` is a parameter read whole by every step; ``v`` is every third entry from 2, as a window."""

  @sc.function
  def f(c0: sc.Vector2d, w: sc.Vector2d, v: Annotated[sc.VectorXd, 9]):
    c, (ys,) = sc.scan(mix, c0, (sc.broadcast(w), sc.window(v, 2, 3)), length=3, reverse=reverse)
    return c, ys

  c0, w, v = np.array([1.0, -1.0]), np.array([0.5, 2.0]), np.arange(9.0)
  order = [2, 1, 0] if reverse else [0, 1, 2]
  c, ys = mix_numpy(c0, w, [v[2 + 3 * k] for k in order])
  got = f(c0, w, v)
  np.testing.assert_allclose(got[0], c, rtol=1e-15)
  np.testing.assert_allclose(got[1], [ys[order.index(k)] for k in range(3)], rtol=1e-15)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("trip", [-2, 3, 9])
def test_run_time_trip_count(trip: int, reverse: bool) -> None:
  """``trip`` runs the first ``min(trip, length)`` steps; the stacked outputs past them are zero."""

  @sc.function
  def f(c0: sc.Vector2d, w: sc.Vector2d, v: sc.Vector5d, n: sc.Scalar64) -> sc.Tup[Annotated[sc.Vector2d, "c"], Annotated[sc.Vector5d, "ys"]]:
    c, (ys,) = sc.scan(mix, c0, (sc.broadcast(w), v), length=5, trip=n.cast(sc.dtypes.int64), reverse=reverse)
    return sc.tup(c, ys)

  c0, w, v = np.array([1.0, -1.0]), np.array([0.5, 2.0]), np.arange(5.0) + 1.0
  steps = max(0, min(trip, 5))
  order = list(range(steps))[::-1] if reverse else list(range(steps))
  c, ys = mix_numpy(c0, w, [v[k] for k in order])
  expected = np.zeros(5)
  expected[order] = ys
  got = f(c0, w, v, np.array(float(trip)))
  np.testing.assert_allclose(got[0], c, rtol=1e-15)
  np.testing.assert_array_equal(got[1], expected)


@sc.function
def counted(
  c: sc.Vector2d, k: Annotated[sc.Expr[np.ndarray], I64], x: sc.Scalar64
) -> sc.Tup[Annotated[sc.Vector2d, "cn"], Annotated[sc.Scalar64, "y"]]:
  kf = k.cast(sc.dtypes.float64)
  return sc.tup(c + kf * x, kf)


@pytest.mark.parametrize("reverse", [False, True])
def test_step_number(reverse: bool) -> None:
  @sc.function
  def f(c0: sc.Vector2d, xs: sc.Vector4d):
    c, (ks,) = sc.scan(counted, c0, (xs,), length=4, index=True, reverse=reverse)
    return c, ks

  xs = np.array([1.0, 10.0, 100.0, 1000.0])
  got = f(np.zeros(2), xs)
  np.testing.assert_array_equal(got[1], [0.0, 1.0, 2.0, 3.0])
  np.testing.assert_array_equal(got[0], [3210.0, 3210.0])


@sc.function
def inc(c: sc.Vector1d) -> Annotated[sc.Vector1d, "cn"]:
  return c + 1.0


@sc.function
def square(c: sc.Vector1d) -> Annotated[sc.Vector1d, "cn"]:
  return c * c


def go(test, name: str) -> sc.Function:
  return sc.Function.build(lambda c: test(c[0]), (Annotated[sc.Vector1d, "c"],), outputs=Annotated[sc.Expr[np.ndarray], BOOL, "go"], name=name)


def test_while_loop_newton_matches_a_python_loop() -> None:
  """Newton's method for ``x**3 = target`` elementwise, with the target a parameter."""

  @sc.function
  def newton(x: sc.Vector5d, target: sc.Vector5d) -> Annotated[sc.Vector5d, "xn"]:
    return x - (x**3 - target) / (3.0 * x * x)

  @sc.function
  def unsolved(x: sc.Vector5d, target: sc.Vector5d) -> Annotated[sc.Expr[np.ndarray], BOOL, "go"]:
    return sc.sumsqr(x**3 - target) > 1e-24

  @sc.function
  def solve(x0: sc.Vector5d, target: sc.Vector5d):
    x, count = sc.while_loop(unsolved, newton, x0, max_iter=60, params=(target,))
    return x, count.cast(sc.dtypes.float64)

  targets = np.array([8.0, 27.0, 0.5, 2.0, 100.0])
  x, steps = np.full(5, 1.5), 0
  while steps < 60 and np.sum((x**3 - targets) ** 2) > 1e-24:
    x = x - (x**3 - targets) / (3 * x * x)
    steps += 1
  got, n = solve(np.full(5, 1.5), targets)
  np.testing.assert_allclose(got, x, rtol=1e-15)
  assert n == steps and 3 < steps < 60


def test_mixed_dtype_carries() -> None:
  """A float64, an int64 and a bool carry, with the step number, counted and flipped every step."""

  @sc.function
  def step(
    c: sc.Tup[Annotated[sc.Vector2d, "x"], Annotated[sc.Expr[np.ndarray], I64, "n"], Annotated[sc.Expr[np.ndarray], BOOL, "b"]],
    k: Annotated[sc.Expr[np.ndarray], I64],
  ) -> sc.Tup[sc.Tup[Annotated[sc.Vector2d, "xn"], Annotated[sc.Expr[np.ndarray], I64, "nn"], Annotated[sc.Expr[np.ndarray], BOOL, "bn"]]]:
    x, n, b = c
    return sc.tup(sc.tup(sc.where(b, x * 2.0, x + 1.0), n + k, ~b))

  @sc.function
  def small(
    c: sc.Tup[Annotated[sc.Vector2d, "x"], Annotated[sc.Expr[np.ndarray], I64, "n"], Annotated[sc.Expr[np.ndarray], BOOL, "b"]],
    k: Annotated[sc.Expr[np.ndarray], I64],
  ) -> Annotated[sc.Expr[np.ndarray], BOOL, "go"]:
    return c[1] < 6

  @sc.function
  def f(x0: sc.Vector2d):
    init = ((x0, sc.const(np.int64(0)), sc.const(np.bool_(True))),)
    ((x, n, b),), count = sc.while_loop(small, step, init, max_iter=20, index=True)
    ((xs, ns, bs),), _ = sc.scan(step, init, length=3, index=True)
    return (
      x,
      n.cast(sc.dtypes.float64),
      b.cast(sc.dtypes.float64),
      count.cast(sc.dtypes.float64),
      xs,
      ns.cast(sc.dtypes.float64),
      bs.cast(sc.dtypes.float64),
    )

  def reference(cond, steps):
    x, n, b, k = np.array([1.0, -1.0]), 0, True, 0
    while k < steps and cond(n):
      x, n, b, k = (x * 2.0 if b else x + 1.0), n + k, not b, k + 1
    return x, n, b, k

  x, n, b, k = reference(lambda n: n < 6, 20)
  got = f(np.array([1.0, -1.0]))
  np.testing.assert_array_equal(got[0], x)
  assert (got[1], got[2], got[3]) == (n, float(b), k)
  x, n, b, _ = reference(lambda n: True, 3)
  np.testing.assert_array_equal(got[4], x)
  assert (got[5], got[6]) == (n, float(b))


def test_while_loop_infers_undeclared_carry_dtypes() -> None:
  @sc.function(bare=True)
  def go(it, done, x):
    return (it < 5) & ~done

  @sc.function(bare=True)
  def step(it, done, x):
    return it + 1, x[0] > 10.0, 2.0 * x

  @sc.function
  def run(x: sc.Vector2d):
    init = np.int32(0), False, x
    (it, done, y), count = sc.while_loop(go, step, init, max_iter=10)
    assert (it.type.dtype, done.type.dtype) == (sc.dtypes.int32, sc.dtypes.bool_)
    return it, done, y, count

  for x in (np.array([2.0, -1.0]), np.array([0.25, -1.0])):
    n, stopped, ref = 0, False, x
    while n < 5 and not stopped:
      n, stopped, ref = n + 1, ref[0] > 10.0, 2.0 * ref
    it, done, y, count = run(x)
    assert (it, done, count) == (n, stopped, n)
    np.testing.assert_array_equal(y, ref)


@pytest.mark.parametrize("kind", ["while_loop", "scan"])
def test_bare_loop_bodies_carry_sparse_matrices(kind: str) -> None:
  """An undeclared sparse carry of a bare body runs in canonical order, with values and a reverse derivative matching NumPy."""
  from scipy import sparse

  a0 = np.array([[1.0, 0.0, 2.0], [0.0, 3.0, 0.0], [4.0, 0.0, 5.0]])
  weights = np.arange(9.0).reshape(3, 3)

  @sc.function(bare=True)
  def go(it, a, p):
    return it < 3

  @sc.function(bare=True)
  def step(it, a, p):
    return it + 1, a * p + 0.1 * a * a

  @sc.function(bare=True)
  def run(a, p):
    if kind == "while_loop":
      (_, final), _ = sc.while_loop(go, step, (np.int32(0), a), max_iter=5, params=(p,))
    else:
      (_, final), _ = sc.scan(step, (np.int32(0), a), (sc.broadcast(p),), length=3)
    value = (sc.to_dense(final) * weights).sum()
    return sc.to_dense(final), sc.gradient(value, p)

  def numpy_run(p: float) -> np.ndarray:
    a = a0
    for _ in range(3):
      a = a * p + 0.1 * a * a
    return a

  p, eps = 0.7, 1e-6
  final, grad = run(sparse.csr_array(a0), p)
  np.testing.assert_allclose(final, numpy_run(p), rtol=1e-14)
  want = ((numpy_run(p + eps) - numpy_run(p - eps)) * weights).sum() / (2 * eps)
  np.testing.assert_allclose(grad, want, rtol=1e-7)
  direct_args = (np.int32(0), sparse.csr_array(a0), p)
  direct = step(*direct_args)[1]
  assert isinstance(direct, sparse.csc_array)
  instance = step._resolve(direct_args, "step")
  layouts = (*instance.input_spec.layouts, *instance.output_spec.layouts)
  assert [layout.format for layout in layouts if isinstance(layout, SparseLayout)] == ["csc", "csc"]
  np.testing.assert_allclose(direct.toarray(), a0 * p + 0.1 * a0 * a0, rtol=1e-15)


def test_python_bool_takes_a_declared_float_leaf_dtype() -> None:
  """A Python ``True`` passed to a declared float64 loop or branch input is ``1.0``, as in a direct call."""

  @sc.function
  def step(c: sc.Scalar64, p: sc.Scalar64):
    return c + p

  @sc.function
  def go(c: sc.Scalar64, p: sc.Scalar64):
    return c < 2.0

  @sc.function(bare=True)
  def run():
    carry, _ = sc.scan(step, True, (sc.broadcast(1.0),), length=2)
    final, count = sc.while_loop(go, step, 0.0, params=(True,), max_iter=3)
    return carry, final, count, sc.cond(False, (step, step), 0.5, True)

  assert run() == (3.0, 2.0, 2, 1.5)


def test_scan_infers_undeclared_carry_slice_and_index_dtypes() -> None:
  @sc.function(bare=True)
  def step(total, k, x):
    return total + k + x, k

  @sc.function
  def run(xs: Annotated[sc.DenseTensor, sc.TensorType((3,), sc.dtypes.int64)]):
    total, (indices,) = sc.scan(step, 0, (xs,), length=3, index=True)
    return total, indices

  xs = np.array([1, 2, 3], dtype=np.int64)
  total, indices = run(xs)
  expected_indices = np.arange(3, dtype=np.int64)
  np.testing.assert_array_equal(indices, expected_indices)
  assert np.asarray(total).dtype == indices.dtype == np.int64
  assert total == np.sum(xs + expected_indices)


def test_while_loop_checks_declared_dtypes() -> None:
  @sc.function
  def below(it: sc.Scalar64):
    return it < 3

  @sc.function
  def advance(it: sc.Expr[np.ndarray]):
    return it + 1

  @sc.function(bare=True)
  def bare_advance(it):
    return it + 1

  init = sc.const(np.int32(0))
  with pytest.raises(ValueError, match="expected dtype float64, got int32"):
    sc.while_loop(below, advance, init, max_iter=5)
  with pytest.raises(TypeError, match="contradicts declaration"):
    sc.while_loop(below, bare_advance, init, max_iter=5)


def test_nested_loops_and_two_while_loops_in_one_function() -> None:
  """A while loop in a scan body takes a different count each step; two while loops sit side by side."""

  @sc.function
  def below(c: sc.Vector1d, limit: sc.Scalar64) -> Annotated[sc.Expr[np.ndarray], BOOL, "go"]:
    return c[0] < limit

  @sc.function
  def double(c: sc.Vector1d, limit: sc.Scalar64) -> Annotated[sc.Vector1d, "cn"]:
    return c * 2.0

  @sc.function
  def outer_step(total: sc.Scalar64, limit: sc.Scalar64) -> sc.Tup[Annotated[sc.Scalar64, "total2"], Annotated[sc.Scalar64, "count"]]:
    c, count = sc.while_loop(below, double, sc.const(np.ones(1)), max_iter=30, params=(limit,))
    return sc.tup(total + c[0], count.cast(sc.dtypes.float64))

  @sc.function
  def inc_with_limit(c: sc.Vector1d, limit: sc.Scalar64) -> Annotated[sc.Vector1d, "cn"]:
    return c + 1.0

  @sc.function
  def f(limits: sc.Vector4d, p: sc.Scalar64):
    total, (counts,) = sc.scan(outer_step, sc.const(0.0), (limits,), length=4)
    a, na = sc.while_loop(below, double, sc.const(np.ones(1)), max_iter=30, params=(p,))
    b, nb = sc.while_loop(below, inc_with_limit, sc.const(np.ones(1)), max_iter=30, params=(p,))
    return total, counts, a, na.cast(sc.dtypes.float64), b, nb.cast(sc.dtypes.float64)

  limits = np.array([1.0, 5.0, 100.0, 0.5])
  counts = [int(np.ceil(np.log2(lim))) if lim > 1 else 0 for lim in limits]
  total, got_counts, a, na, b, nb = f(limits, np.array(10.0))
  assert total == sum(2.0**c for c in counts)
  np.testing.assert_array_equal(got_counts, counts)
  assert (a[0], na, b[0], nb) == (16.0, 4.0, 10.0, 9.0)


@pytest.mark.parametrize("loop", ["scan", "while"])
def test_loop_inside_a_map_body(loop: str) -> None:
  """Each trip of a map runs its own loop: scans of 0 to 3 steps, and while loops that stop at different counts."""

  @sc.function
  def body(x: sc.Scalar64, n: Annotated[sc.Expr[np.ndarray], I64]) -> sc.Tup[Annotated[sc.Scalar64, "y"], Annotated[sc.Scalar64, "count"]]:
    if loop == "scan":
      c, _ = sc.scan(inc, x.reshape((1,)), length=3, trip=n)
      return sc.tup(c[0], n.cast(sc.dtypes.float64))
    c, count = sc.while_loop(go(lambda c: c < 10.0, "below_ten"), square, x.reshape((1,)), max_iter=8)
    return sc.tup(c[0], count.cast(sc.dtypes.float64))

  @sc.function
  def mapped(xs: sc.Vector4d, ns: sc.Vector4d):
    return sc.vmap(body, 4)(xs, ns.cast(sc.dtypes.int64))

  xs, ns = np.array([1.5, 2.0, 3.5, 20.0]), np.array([0.0, 1.0, 3.0, 2.0])
  ys, counts = mapped(xs, ns)
  if loop == "scan":
    np.testing.assert_array_equal(ys, xs + ns)
  else:
    expected = []
    for x in xs:
      k = 0
      while k < 8 and x < 10.0:
        x, k = x * x, k + 1
      expected.append((x, k))
    np.testing.assert_array_equal(ys, [e[0] for e in expected])
    np.testing.assert_array_equal(counts, [e[1] for e in expected])


def raw_loop(body, cond, args, *, n_carry, length, starts=(), strides=(), index=False, reverse=False):
  attrs = {"n_carry": n_carry, "length": length, "starts": starts, "strides": strides, "index": index, "reverse": reverse}
  body, cond = as_concrete(body), None if cond is None else as_concrete(cond)
  return [_loop_node(body, cond, tuple(args), attrs, i) for i in range(2 * n_carry + len(body.outputs) - n_carry + 1)]


@sc.function
def mix_go(c: sc.Vector2d, x: sc.Scalar64) -> Annotated[sc.Expr[np.ndarray], BOOL, "go"]:
  return c[0] < 6.0


@pytest.mark.parametrize(
  ("cond", "trip", "reverse"),
  [(False, None, False), (False, None, True), (True, None, False), (False, 2, False), (False, 2, True), (False, -2, True)],
)
def test_trajectories_and_zero_fill(cond: bool, trip: int | None, reverse: bool) -> None:
  """``trajectory[k]`` is the carry entering step ``k``; with a condition or a trip operand, slots past the trip count are zero."""
  c0, xs = sc.sym("c0", 2), sc.sym("xs", 4)
  args = [c0, xs] + ([] if trip is None else [sc.const(np.int64(trip))])
  final, ys, count, traj = raw_loop(
    sc.Function.build(
      lambda c, x: (c * 1.5 + x, c[0] * x),
      (
        Annotated[sc.Vector2d, "c"],
        Annotated[sc.Scalar64, "x"],
      ),
      outputs=sc.Tup.of(Annotated[sc.Vector2d, "cn"], Annotated[sc.Scalar64, "y"]),
      name="mix_one",
    ),
    mix_go if cond else None,
    args,
    n_carry=1,
    length=4,
    starts=(0,),
    strides=(1,),
    reverse=reverse,
  )
  f = from_exprs("traj", [c0, xs], [final, ys, count.cast(sc.dtypes.float64), traj.reshape((4, 2))], ["c0", "xs"], ["c", "ys", "n", "traj"])
  c, x = np.array([1.0, -1.0]), np.array([0.5, 1.0, 2.0, -1.0])
  bound = 4 if trip is None else max(trip, 0)
  want_traj, want_ys, n = np.zeros((4, 2)), np.zeros(4), 0
  for k in range(bound)[::-1] if reverse else range(bound):
    if cond and not c[0] < 6.0:
      break
    want_traj[k], want_ys[k] = c, c[0] * x[k]
    c, n = c * 1.5 + x[k], n + 1
  got = f(np.array([1.0, -1.0]), x)
  np.testing.assert_array_equal(got[0], c)
  np.testing.assert_array_equal(got[1], want_ys)
  assert got[2] == n
  np.testing.assert_array_equal(got[3], want_traj)
  assert (n < 4) == (cond or trip is not None)


def test_callees_and_the_verifier() -> None:
  c0, xs = sc.sym("c0", 2), sc.sym("xs", 4)
  final = raw_loop(mix_one := as_concrete(rk4), None, [sc.sym("z", 4), xs], n_carry=1, length=4, starts=(0,), strides=(1,))[0]
  assert callees_of(final) == (mix_one,)
  loop = raw_loop(
    mix,
    mix_go3 := as_concrete(
      sc.Function.build(
        lambda c, w, v: c[0] < v,
        (
          Annotated[sc.Vector2d, "c"],
          Annotated[sc.Vector2d, "w"],
          Annotated[sc.Scalar64, "v"],
        ),
        outputs=Annotated[sc.Expr[np.ndarray], BOOL, "go"],
        name="mix_go3",
      )
    ),
    [c0, c0, xs],
    n_carry=1,
    length=4,
    starts=(0, 0),
    strides=(0, 1),
  )
  assert callees_of(loop[0]) == (as_concrete(mix), mix_go3)
  assert [node.shape for node in loop] == [(2,), (4,), (), (8,)] and loop[2].type.dtype == sc.dtypes.int64

  def refused(match: str, **kwargs) -> None:
    defaults = {"body": mix, "cond": None, "args": [c0, c0, xs], "n_carry": 1, "length": 4, "starts": (0, 0), "strides": (0, 1)}
    nodes = raw_loop(**{**defaults, **kwargs})
    with pytest.raises(VerifyError, match=match):
      from_exprs("bad", [c0, xs], [nodes[0]], ["c0", "xs"], ["c"])

  refused("must keep its type", args=[sc.sym("c3", 3), c0, xs])
  refused("reads past", length=5)
  refused("reads past", starts=(1, 0))
  refused("cannot run in reverse", cond=mix_go3, reverse=True)
  refused("trip operand must be an int64 scalar", args=[c0, c0, xs, sc.const(2.0)])
  refused("step number", index=True, args=[c0, xs], starts=(0,), strides=(1,))
  run = from_exprs("mix_in_place", [c0, xs], [sc.scan(mix, c0, (sc.broadcast(c0), xs), length=4)[0].block()], ["c0", "xs"], ["c"])
  start, slices = np.array([0.5, -1.25]), np.array([0.3, -0.7, 1.1, 0.2])
  np.testing.assert_allclose(run(start, slices), mix_numpy(start, start, slices.tolist())[0], rtol=1e-15)
  assert loop_carry_storage(run) == [[2]]
  with pytest.raises(ValueError, match=r"expected slice shape \(2,\), got \(3,\)"):
    sc.Function.build(
      lambda c, xs: sc.scan(mix, c, (sc.broadcast(sc.const(np.ones(2))), xs), length=4)[0],
      (
        Annotated[sc.Vector3d, "c0"],
        Annotated[sc.Vector4d, "xs"],
      ),
    )


def test_an_inactive_loop_is_a_constant() -> None:
  p, x = sc.sym("p", 2), sc.sym("x", 2)
  (c, _) = sc.scan(mix, p, (sc.broadcast(sc.const(np.array([0.5, 2.0]))), sc.const(np.arange(3.0))), length=3)
  y = x * c
  f = from_exprs("inactive", [x, p], [sc.jvp(y, x, sc.const(np.ones(2))), sc.vjp((y,), (x,), (sc.const(np.ones(2)),))[0]], ["x", "p"], ["fwd", "rev"])
  expected, _ = mix_numpy(np.array([1.0, 3.0]), np.array([0.5, 2.0]), [0.0, 1.0, 2.0])
  for got in f(np.zeros(2), np.array([1.0, 3.0])):
    np.testing.assert_allclose(got, expected, rtol=1e-15)


def dense(pattern: sc.SparsityPattern) -> list[list[int]]:
  out = np.zeros(pattern.shape, dtype=int)
  out[list(pattern.rows), list(pattern.cols)] = 1
  return out.tolist()


def test_sparsity_and_support_fixed_points() -> None:
  """A carry entry the body never touches keeps its own dependency and zero support; stacked outputs see their own slice."""

  @sc.function
  def shift(c: sc.Vector3d, x: sc.Scalar64) -> sc.Tup[Annotated[sc.Vector3d, "cn"], Annotated[sc.Scalar64, "y"]]:
    return sc.tup(sc.stack([c[1], c[0] * x, c[2]]), c[1] + x)

  c0, xs = sc.sym("c0", 3), sc.sym("xs", 4)
  final, (ys,) = sc.scan(shift, c0, (xs,), length=4)
  assert dense(sc.jacobian_sparsity(final, c0)) == [[1, 1, 0], [1, 1, 0], [0, 0, 1]]
  assert dense(sc.jacobian_sparsity(final, xs)) == [[1] * 4, [1] * 4, [0] * 4]
  assert dense(sc.jacobian_sparsity(ys, xs)) == [[1, 1, 1, 1]] * 4
  assert [row[2] for row in dense(sc.jacobian_sparsity(ys, c0))] == [0] * 4
  init = sc.stack([c0[0], sc.const(0.0), sc.const(0.0)])
  final, (ys,) = sc.scan(shift, init, (xs,), length=4)
  assert final.support == frozenset({0, 1}) and ys.support is None
  (once,), _ = sc.scan(shift, (init,), (xs[:1],), length=1)
  assert once.support == frozenset({0, 1})
  (zero,), _ = sc.scan(shift, (init,), (sc.sym("none", 0),), length=0)
  assert zero.support == frozenset({0})


def test_generated_c_is_constant_in_the_number_of_steps() -> None:
  from scaly.codegen import render_c_source

  def source(length: int) -> str:
    return (
      render_c_source(rollout(length))
      .replace(f"_{length}", "_N")
      .replace(f" < {length};", " < N;")
      .replace(f"data[{length}]", "data[N]")
      .replace(f", {8 * length}}}", ", N_BYTES}")
    )

  assert source(20) == source(200) == source(2000)
  assert source(200).count("for (long long i_loop") == 1


def test_a_scan_with_a_scalar_hint_unrolls() -> None:
  """A scalar hint requests expansion even when the whole scan exceeds the automatic budget."""
  from scaly.codegen import render_c_source

  @sc.function
  def scalar_roll(z0: sc.Vector4d, us: sc.Vector5d):
    zn, (costs,) = sc.scan(rk4, z0, (us,), length=5)
    return zn.with_lowering("scalar"), costs

  us = np.sin(np.arange(5) * 0.7)
  assert render_c_source(scalar_roll).count("rk4_raw(") == 0
  for got, want in zip(scalar_roll(Z0, us), rk4_numpy(Z0, us), strict=True):
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)


def test_a_mapped_invariant_while_loop_keeps_its_exit_variable_with_its_reader() -> None:
  """``hoist_invariant`` does not hoist a carried loop away from a store of its trip count that stays in the mapped body."""

  @sc.function
  def invariant_while(x: sc.Scalar64, w: sc.Vector3d) -> sc.Tup[Annotated[sc.Scalar64, "y"], Annotated[sc.Expr[np.ndarray], I64, "count"]]:
    c, count = sc.while_loop(go3, scale3, w, max_iter=6, params=(w,))
    return sc.tup(x + c.sum(), count)

  @sc.function
  def mapped(xs: sc.Vector5d, w: sc.Vector3d):
    y, count = sc.vmap(invariant_while, 5)(xs, sc.broadcast(w))
    return y, count.cast(sc.dtypes.float64)

  w, c, k = np.array([0.7, -1.3, 0.2]), np.array([0.7, -1.3, 0.2]), 0
  while k < 6 and c @ c < 40.0:
    c, k = c * 1.5 + w, k + 1
  y, count = mapped(np.linspace(-1, 1, 5), w)
  np.testing.assert_allclose(y, np.linspace(-1, 1, 5) + c.sum(), rtol=1e-15)
  np.testing.assert_array_equal(count, np.full(5, k))


@sc.function
def go3(c: sc.Vector3d, w: sc.Vector3d) -> Annotated[sc.Expr[np.ndarray], BOOL, "go"]:
  return sc.sumsqr(c) < 40.0


@sc.function
def scale3(c: sc.Vector3d, w: sc.Vector3d) -> Annotated[sc.Vector3d, "cn"]:
  return c * 1.5 + w


# Ported from devrush's tests/core/integration/test_loop_edge_cases.py, primal parts only.

MAX_ITERS = (0, 1, 3, 4, 5, 6, 7)


def test_while_step_counts_at_every_boundary() -> None:
  """Each bound against a condition that holds for 0 to 7 steps, forever, or reads a NaN limit, on both sides of the slot parity."""

  @sc.function
  def body(c: sc.Vector3d, k: Annotated[sc.Expr[np.ndarray], I64], lim: sc.Scalar64) -> Annotated[sc.Vector3d, "cn"]:
    return sc.stack([c[0] * 0.5 + c[2], c[1] + 1.0, c[2] + k.cast(sc.dtypes.float64)])

  @sc.function
  def cond(c: sc.Vector3d, k: Annotated[sc.Expr[np.ndarray], I64], lim: sc.Scalar64) -> Annotated[sc.Expr[np.ndarray], BOOL, "go"]:
    return c[1] < lim

  @sc.function
  def f(c0: sc.Vector3d, lim: sc.Scalar64):
    loops = [sc.while_loop(cond, body, c0, max_iter=m, index=True, params=(lim,)) for m in MAX_ITERS]
    return tuple(e for c, n in loops for e in (c, n.cast(sc.dtypes.float64)))

  c0, seen = np.array([1.0, 0.0, 0.25]), set()
  for lim in (np.nan, -1.0, 0.0, 1.0, 3.0, 4.0, 5.0, 6.0, 7.0, 100.0):
    got = f(c0, np.array(lim))
    for m, fin, n in zip(MAX_ITERS, got[::2], got[1::2], strict=True):
      c, steps = c0.copy(), 0
      while steps < m and c[1] < lim:
        c, steps = np.array([c[0] * 0.5 + c[2], c[1] + 1.0, c[2] + steps]), steps + 1
      np.testing.assert_array_equal(fin, c, err_msg=f"lim={lim} max_iter={m}")
      assert n == steps
      seen.add((steps == 0, steps == m, steps < m))
  assert seen == {(True, True, False), (True, False, True), (False, True, False), (False, False, True)}


def test_a_condition_that_reads_nan() -> None:
  """A comparison with NaN is false: ``y >= 0`` stops where ``y`` turns NaN, ``not y < 0`` runs to ``max_iter``, ``isfinite`` stops at once."""

  @sc.function
  def body(c: sc.Vector2d) -> Annotated[sc.Vector2d, "cn"]:
    return sc.stack([c[0] - 1.0, (c[0] - 1.0).sqrt()])

  conds = {
    "ge": (lambda c: c[1] >= 0.0, lambda x, y: y >= 0.0),
    "not_lt": (lambda c: ~(c[1] < 0.0), lambda x, y: not y < 0.0),
    "eq_self": (lambda c: sc.equal(c[1], c[1]), lambda x, y: y == y),
    "finite": (lambda c: sc.isfinite(c[0]), lambda x, y: bool(np.isfinite(x))),
  }
  tests = [
    sc.Function.build(go, (Annotated[sc.Vector2d, "c"],), outputs=Annotated[sc.Expr[np.ndarray], BOOL, "go"], name=f"nan_{name}")
    for name, (go, _) in conds.items()
  ]

  @sc.function
  def f(c0: sc.Vector2d):
    return tuple(e for test in tests for c, n in [sc.while_loop(test, body, c0, max_iter=8)] for e in (c, n.cast(sc.dtypes.float64)))

  counts = {}
  for start in (np.array([3.0, 0.0]), np.array([np.nan, 0.0]), np.array([np.inf, 1.0]), np.array([0.5, np.nan])):
    got = f(start)
    for k, (name, (_, go)) in enumerate(conds.items()):
      x, y, n = start[0], start[1], 0
      with np.errstate(invalid="ignore"):
        while n < 8 and go(x, y):
          x, y, n = x - 1.0, np.sqrt(x - 1.0), n + 1
      np.testing.assert_array_equal(got[2 * k], [x, y], err_msg=f"{name} from {start}")
      assert got[2 * k + 1] == n
      counts[name, start[0]] = n
  assert counts["ge", 3.0] == 4 and counts["not_lt", 3.0] == 8 and counts["finite", np.inf] == 0


def test_a_body_that_ignores_or_keeps_its_carry() -> None:
  """A kept carry stays bit for bit over odd and even step counts, an ignored one leaves only the last slice, and an empty carry still steps."""

  @sc.function
  def keep(c: sc.Vector3d, u: sc.Scalar64) -> sc.Tup[Annotated[sc.Vector3d, "cn"], Annotated[sc.Vector3d, "y"]]:
    return sc.tup(c, c * u)

  @sc.function
  def ignore(c: sc.Vector3d, u: sc.Vector3d) -> Annotated[sc.Vector3d, "cn"]:
    return u.sin() * 2.0

  @sc.function
  def empty(c: Annotated[sc.VectorXd, 0], u: sc.Scalar64) -> sc.Tup[Annotated[sc.VectorXd, 0, "cn"], Annotated[sc.Scalar64, "y"]]:
    return sc.tup(c, (u * 2.0).sin())

  @sc.function
  def empty_go(c: Annotated[sc.VectorXd, 0]) -> Annotated[sc.Expr[np.ndarray], BOOL, "go"]:
    return c.sum() < 1.0

  @sc.function
  def empty_body(c: Annotated[sc.VectorXd, 0]) -> Annotated[sc.VectorXd, 0, "cn"]:
    return c * 2.0

  @sc.function
  def f(c0: sc.Vector3d, us: sc.Vector3d, ws: Annotated[sc.VectorXd, 12]):
    kept = [sc.scan(keep, c0, (us[:n],), length=n) for n in (1, 2, 3)]
    ignored, _ = sc.scan(ignore, c0, (ws.reshape((4, 3)),), length=4, reverse=True)
    nothing = sc.const(np.zeros(0))
    e_fin, (e_ys,) = sc.scan(empty, nothing, (us,), length=3)
    w_fin, w_n = sc.while_loop(empty_go, empty_body, nothing, max_iter=5)
    return (*(e for c, (ys,) in kept for e in (c, ys)), ignored, e_fin, e_ys, w_fin, w_n.cast(sc.dtypes.float64))

  odd, uv, wv = np.array([np.nan, -0.0, np.inf]), np.array([2.0, -1.0, 0.5]), np.linspace(-1.0, 1.0, 12)
  got = f(odd, uv, wv)
  for n in range(3):
    assert got[2 * n].tobytes() == odd.tobytes()
    np.testing.assert_array_equal(got[2 * n + 1], np.stack([odd * u for u in uv[: n + 1]]))
  np.testing.assert_allclose(got[6], np.sin(wv[:3]) * 2.0, rtol=8e-16, atol=0.0)
  assert got[7].shape == got[9].shape == (0,) and got[10] == 5.0
  np.testing.assert_allclose(got[8], np.sin(uv * 2.0), rtol=8e-16, atol=0.0)


@pytest.mark.parametrize("layout", ["csr", "csc"])
def test_sparse_carries_and_outputs(layout: str) -> None:
  """A carry with a stored pattern keeps it through every step; a sparse per-step output is stacked in its declared layout."""
  from scipy import sparse

  from scaly.ir.types import CanonicalPattern

  pattern = CanonicalPattern((3, 3), (0, 1, 2, 2), (0, 1, 0, 2))
  t = sc.TensorType((3, 3), pattern=pattern)

  @sc.function(f"sparse_step_{layout}")
  def step(
    a: Annotated[sc.AnyTensor, t, "A", sc.CSR], x: sc.Scalar64
  ) -> sc.Tup[Annotated[sc.AnyTensor, t, "An", sc.CSR], Annotated[sc.AnyTensor, t, "y", sc.Layout(layout)]]:
    return sc.tup(a * 0.5 + a * x, a * x)

  @sc.function(f"sparse_roll_{layout}")
  def roll(a0: Annotated[sc.AnyTensor, t, "A0", sc.CSR], xs: sc.Vector3d):
    a, (ys,) = sc.scan(step, a0, (xs,), length=3)
    return sc.to_dense(a), sc.to_dense(ys)

  a0 = np.zeros((3, 3))
  a0[pattern.rows, pattern.cols] = [1.0, 2.0, 3.0, 4.0]
  xs, ref, ys = np.array([0.5, -1.0, 2.0]), a0.copy(), []
  for x in xs:
    ys.append(ref * x)
    ref = ref * 0.5 + ref * x
  got = roll(sparse.csr_array(a0), xs)
  np.testing.assert_allclose(got[0], ref, rtol=1e-15)
  np.testing.assert_allclose(got[1], np.stack(ys), rtol=1e-15)

  @sc.function(f"csc_step_{layout}")
  def csc_step(a: Annotated[sc.AnyTensor, t, "A", sc.CSC]) -> Annotated[sc.AnyTensor, t, "An", sc.CSC]:
    return a * 0.5

  @sc.function(f"csc_roll_{layout}")
  def csc_roll(a0: Annotated[sc.AnyTensor, t, "A0", sc.CSR]):
    return sc.to_dense(sc.scan(csc_step, a0, length=2)[0])

  np.testing.assert_array_equal(csc_roll(sparse.csr_array(a0)), a0 * 0.25)


def test_sparse_layouts_at_every_boundary() -> None:
  """A final carry into a CSC output, a condition whose parameter layout differs from the body's, and a SciPy slice in a declared layout."""
  from scipy import sparse

  from scaly.ir.types import CanonicalPattern

  t = sc.TensorType((2, 2), pattern=CanonicalPattern((2, 2), (0, 0, 1), (0, 1, 0)))
  a = sparse.csr_array([[1.0, 2.0], [5.0, 0.0]])

  @sc.function
  def double(a: Annotated[sc.AnyTensor, t, sc.CSR]) -> Annotated[sc.AnyTensor, t, "an", sc.CSR]:
    return a * 2.0

  @sc.function
  def into_csc(a: Annotated[sc.AnyTensor, t, sc.CSR]) -> Annotated[sc.AnyTensor, t, "out", sc.CSC]:
    return sc.scan(double, a, length=2)[0]

  np.testing.assert_array_equal(sparse.csr_array(into_csc(a)).toarray(), [[4.0, 8.0], [20.0, 0.0]])

  @sc.function
  def advance(c: sc.Scalar64, a: Annotated[sc.AnyTensor, t, sc.CSR]):
    return c + 1.0

  @sc.function
  def below(c: sc.Scalar64, a: Annotated[sc.AnyTensor, t, sc.CSC]) -> Annotated[sc.Expr[np.ndarray], BOOL, "go"]:
    return c < sc.to_dense(a)[0, 1]

  @sc.function
  def mixed(a: Annotated[sc.AnyTensor, t, sc.CSR]):
    c, n = sc.while_loop(below, advance, sc.const(0.0), max_iter=20, params=(a,))
    return c, n.cast(sc.dtypes.float64)

  assert mixed(a) == (2.0, 2.0)

  @sc.function
  def add_entry(c: sc.Scalar64, a: Annotated[sc.AnyTensor, t, sc.CSC]):
    return c + sc.to_dense(a)[0, 1]

  @sc.function
  def scipy_slice(x: sc.Scalar64):
    return sc.scan(add_entry, x, (sc.broadcast(a),), length=2)[0]

  assert scipy_slice(np.array(0.0)) == 4.0


def test_inactive_slices_and_grouped_params() -> None:
  """An inactive slice before an active one keeps the active one's dependencies; a grouped parameter is read whole."""

  @sc.function
  def add_last(c: sc.Scalar64, unused: sc.Scalar64, b: sc.Scalar64):
    return c + b, b

  x = sc.sym("x", 3)
  c, (ys,) = sc.scan(add_last, sc.const(0.0), (sc.const(np.zeros(3)), x), length=3)
  assert sc.jacobian_sparsity(c, x).nnz == 3 and sc.jacobian_sparsity(ys, x).nnz == 3

  @sc.function
  def grouped_step(c: sc.Scalar64, pair: sc.Tup[Annotated[sc.Scalar64, "a"], Annotated[sc.Scalar64, "b"]]):
    return c + pair[0]

  @sc.function
  def grouped_cond(
    c: sc.Scalar64, pair: sc.Tup[Annotated[sc.Scalar64, "a"], Annotated[sc.Scalar64, "b"]]
  ) -> Annotated[sc.Expr[np.ndarray], BOOL, "go"]:
    return c < pair[1]

  @sc.function
  def grouped(lim: sc.Scalar64):
    c, n = sc.while_loop(grouped_cond, grouped_step, sc.const(0.0), max_iter=10, params=((sc.const(1.0), lim),))
    return c, n.cast(sc.dtypes.float64)

  assert grouped(np.array(3.0)) == (3.0, 3.0)


def test_a_loop_on_the_variables_is_a_decision_for_the_quadratic_proof() -> None:
  """A while loop whose condition alone reads ``x`` makes its result piecewise in ``x``, which derivatives miss."""
  from scaly.solvers.qp import _decides_on

  @sc.function
  def under(c: sc.Scalar64, x: sc.Scalar64) -> Annotated[sc.Expr[np.ndarray], BOOL, "go"]:
    return c < x

  @sc.function
  def step(c: sc.Scalar64, x: sc.Scalar64):
    return c + 1.0

  x = sc.sym("x", ())
  c, _ = sc.while_loop(under, step, sc.const(0.0), max_iter=5, params=(x,))
  assert _decides_on((c,), (x,))
  assert not _decides_on((c,), (sc.sym("y", ()),))


@pytest.mark.slow
def test_rk4_forward_gradient_at_200_steps():
  from tests.function.test_loop_forward import evaluate
  from scaly.ad.derivatives import finite_difference

  z, us = sc.sym("z0", 4), sc.sym("us", 200)
  zn, costs = rollout(200)(z, us)
  cost = sc.sumsqr(zn) + costs.sum()
  gradient = sc.jacobian(cost, z)
  controls = 0.02 * np.sin(np.arange(200) * 0.1)
  got = evaluate([z, us], [gradient], [Z0, controls])

  def reference(value):
    final, stages = rk4_numpy(value, controls)
    return final @ final + stages.sum()

  np.testing.assert_allclose(got, finite_difference(reference, Z0), rtol=3e-5, atol=2e-4)
  zn_ref, costs_ref = rollout(200, unrolled=True)(z, us)
  want = evaluate([z, us], [sc.jacobian(sc.sumsqr(zn_ref) + costs_ref.sum(), z)], [Z0, controls])
  np.testing.assert_allclose(got, want, rtol=1e-10, atol=1e-8)
  _assert_rk4_gradient_program_is_independent_of_the_horizon((20, 2000))


def _assert_rk4_gradient_program_is_independent_of_the_horizon(lengths: tuple[int, ...]) -> None:
  from scaly.codegen import render_c_module
  from scaly.ir.program import walk_program

  sizes, counts = [], []
  for length in lengths:
    initial, control = sc.sym("z0", 4), sc.sym("us", length)
    final, stages = rollout(length)(initial, control)
    fn = ConcreteFunction._from_exprs(
      "roll_gradient", [initial, control], [sc.jacobian(sc.sumsqr(final) + stages.sum(), initial)], ["z0", "us"], ["grad"]
    )
    module = render_c_module(fn)
    sizes.append(len(module.source.encode()))
    counts.append(len(list(walk_program(module.program))))
  assert max(sizes) - min(sizes) < 500  # At 2000 steps the stored states move from the stack to the workspace.
  assert len(set(counts)) == 1, counts


def test_rk4_gradient_program_is_the_same_at_20_and_200_steps():
  """The forward graph counts as small at 20 steps only, and the constant seed is written out at both."""
  _assert_rk4_gradient_program_is_independent_of_the_horizon((20, 200))


def test_while_loop_edge_counts() -> None:
  """Exit at step 0, reach ``max_iter``, stop on a condition that reads a non-finite value."""
  never, always, finite = go(lambda c: c > 1e9, "never"), go(lambda c: c > -1e9, "always"), go(sc.isfinite, "finite")

  @sc.function
  def f(c0: sc.Vector1d):
    outs = []
    for cond, body, max_iter in ((never, inc, 5), (always, inc, 5), (finite, square, 40), (always, inc, 0), (always, inc, 1)):
      c, count = sc.while_loop(cond, body, c0, max_iter=max_iter)
      outs += [c, count.cast(sc.dtypes.float64)]
    return tuple(outs)

  a, na, b, nb, d, nd, z, nz, o, no = f(np.array([3.0]))
  assert (a[0], na, b[0], nb) == (3.0, 0.0, 8.0, 5.0)
  assert d[0] == np.inf and nd == 10
  assert (z[0], nz, o[0], no) == (3.0, 0.0, 4.0, 1.0)
