"""Stores around a loop move into its body: the values stay those of the unfused program, and the rows need no buffer of their own."""

from __future__ import annotations

from typing import Annotated

import numpy as np
import pytest

import scaly as sc
from scaly.codegen.aot import lower_function
from scaly.ir.program import ProgramOp
from scaly.ir.range import Dense, RangeOp, alu, const, index, param, range_, store, toposort
from scaly.passes.range.fuse import row_tables
from scaly.passes.range.symbolic import evaluate, simplify


@sc.function
def _step(c: sc.Vector3d, u: sc.Vector3d) -> sc.Tup[Annotated[sc.Vector3d, "next"], Annotated[sc.Vector3d, "row"]]:
  return sc.tup(0.5 * c + u, c * u)


def _rows(c0, u):
  carry, rows, finals = c0, [], []
  for uk in u:
    rows.append(carry * uk)
    carry = 0.5 * carry + uk
    finals.append(carry)
  return np.stack(rows), np.stack(finals)


def _results(fun) -> list[int]:
  """How many results each loop of ``fun`` computes after fusion."""
  seen = {}
  lower_function(fun, observe_range=seen.__setitem__)
  loops = {n.attrs["invocation"]: n for n in toposort(seen["fuse"]) if n.op in (RangeOp.CARRIED_LOOP, RangeOp.CALL) and n.attrs["kind"] == "loop"}
  return [n.attrs["count_output"] for n in loops.values()]


def _inputs(length: int):
  rng = np.random.default_rng(7)
  return rng.uniform(-1, 1, 3), rng.uniform(-1, 1, (length, 3)), rng.uniform(-1, 1, (length, 3))


def _scan(c0, u, length, reverse=False):
  return sc.scan(_step, c0, (u,), length=length, reverse=reverse)


@pytest.mark.parametrize("reverse", [False, True])
def test_what_reads_the_rows_of_a_scan_joins_its_body(reverse: bool) -> None:
  length = 40

  @sc.function
  def run(c0: sc.Vector3d, u: Annotated[sc.MatrixXd, (40, 3)], g: Annotated[sc.MatrixXd, (40, 3)]):
    _, (rows,) = _scan(c0, u, length, reverse)
    clipped = sc.minimum(sc.maximum(rows + g, -0.4), 0.4)
    return sc.tup(clipped, g + rows - clipped)

  c0, u, g = _inputs(length)
  rows = _rows(c0, u[::-1])[0][::-1] if reverse else _rows(c0, u)[0]
  clipped = np.clip(rows + g, -0.4, 0.4)
  got = run(c0, u, g)
  np.testing.assert_allclose(got[0], clipped, rtol=1e-12)
  np.testing.assert_allclose(got[1], g + rows - clipped, rtol=1e-12)
  assert _results(run) == [3]  # the carry and the two readers, not the rows between them


def test_what_reads_the_start_and_the_rows_of_a_scan_joins_its_body() -> None:
  @sc.function
  def run(c0: sc.Vector3d, u: Annotated[sc.MatrixXd, (40, 3)], g: Annotated[sc.MatrixXd, (41, 3)]):
    _, (rows,) = _scan(c0, u, 40)
    total = sc.concat([c0.reshape((1, 3)), rows]) + g
    clipped = sc.minimum(sc.maximum(total, -0.4), 0.4)
    return sc.tup(clipped, total - clipped)

  c0, u, _ = _inputs(40)
  g = np.linspace(-1.0, 1.0, 123).reshape(41, 3)
  total = np.concatenate([c0[None], _rows(c0, u)[0]]) + g
  got = run(c0, u, g)
  np.testing.assert_allclose(got[0], np.clip(total, -0.4, 0.4), rtol=1e-12)
  np.testing.assert_allclose(got[1], total - np.clip(total, -0.4, 0.4), rtol=1e-12, atol=1e-15)
  assert _results(run) == [3]  # the carry and the two readers, not the sum between them


def test_a_row_that_reads_its_neighbour_stays_outside() -> None:
  @sc.function
  def run(c0: sc.Vector3d, u: Annotated[sc.MatrixXd, (40, 3)]):
    _, (rows,) = _scan(c0, u, 40)
    return rows[1:] * rows[:-1]

  c0, u, _ = _inputs(40)
  rows = _rows(c0, u)[0]
  np.testing.assert_allclose(run(c0, u), rows[1:] * rows[:-1], rtol=1e-12)


def test_a_map_takes_in_what_it_reads_but_not_what_needs_its_step() -> None:
  @sc.function
  def energy(a: sc.Vector3d) -> sc.Vector3d:
    return a * a.sum()

  weights = np.arange(120.0).reshape(40, 3)

  @sc.function
  def run(x: Annotated[sc.MatrixXd, (40, 3)]):
    out = sc.vmap(energy, 40)(x.sin() * 2)
    return sc.tup(out + 1, out * weights)

  x = _inputs(40)[1]
  a = 2 * np.sin(x)
  out = a * a.sum(axis=1, keepdims=True)
  got = run(x)
  np.testing.assert_allclose(got[0], out + 1, rtol=1e-12)
  np.testing.assert_allclose(got[1], out * weights, rtol=1e-12)


def test_a_loop_updates_the_rows_of_its_argument_in_place() -> None:
  """The dual update of an operator-splitting solver: each outer iteration rewrites the rows it reads."""

  @sc.function
  def iterate(g: Annotated[sc.MatrixXd, (12, 3)], c0: sc.Vector3d, u: Annotated[sc.MatrixXd, (12, 3)]):
    _, (rows,) = _scan(c0, u - g, 12)
    return g + rows - sc.minimum(sc.maximum(rows + g, -0.2), 0.2)

  @sc.function
  def solve(g: Annotated[sc.MatrixXd, (12, 3)], c0: sc.Vector3d, u: Annotated[sc.MatrixXd, (12, 3)]):
    return sc.scan(iterate, g, (sc.broadcast(c0), sc.broadcast(u)), length=9)[0]

  c0, u, g = _inputs(12)
  want = g
  for _ in range(9):
    rows = _rows(c0, u - want)[0]
    want = want + rows - np.clip(rows + want, -0.2, 0.2)
  np.testing.assert_allclose(solve(g, c0, u), want, rtol=1e-12)


def test_a_loop_that_runs_once_leaves_the_work_of_each_step_outside() -> None:
  @sc.function
  def square(a: sc.Scalar64) -> sc.Scalar64:
    return a * a

  @sc.function
  def row(v: Annotated[sc.VectorXd, 6], w: Annotated[sc.VectorXd, 6]):
    cube = sc.vmap(square, 6)(v) * v
    return w * cube + sc.where(cube > 3.0, cube, 0.0)

  @sc.function
  def run(v: Annotated[sc.VectorXd, 6], w: Annotated[sc.MatrixXd, (6, 6)]):
    return sc.vmap(row, 6)(sc.broadcast(v), w)

  v, w = np.arange(1.0, 7.0), np.random.default_rng(3).uniform(-1, 1, (6, 6))
  np.testing.assert_allclose(run(v, w), w * v**3 + np.where(v**3 > 3.0, v**3, 0.0), rtol=1e-12)


def test_a_print_beside_a_loop_keeps_its_place(capfd, isolated_cache) -> None:
  @sc.function
  def noisy(c: sc.Vector3d, u: sc.Vector3d) -> sc.Tup[Annotated[sc.Vector3d, "next"], Annotated[sc.Vector3d, "row"]]:
    return sc.tup(sc.print("step {}", c + u), c * u)

  @sc.function
  def run(c0: sc.Vector3d, u: Annotated[sc.MatrixXd, (3, 3)]):
    _, (rows,) = sc.scan(noisy, c0, (u,), length=3)
    return rows + 1

  c0, u = np.zeros(3), np.ones((3, 3))
  np.testing.assert_allclose(run(c0, u), np.arange(3)[:, None] * np.ones(3) + 1)
  assert capfd.readouterr().out.count("step") == 3


def test_a_chain_of_stores_moves_once_when_its_later_stores_become_movable() -> None:
  """The cosine moves after the first stores of the chain, and only then can the last store of the chain move."""

  @sc.function
  def identity(x: sc.Vector3d, dx: sc.Vector3d) -> Annotated[sc.Vector3d, "dy"]:
    return dx

  @sc.function
  def masked(x: sc.Vector3d) -> Annotated[sc.Vector3d, "y"]:
    return x * sc.const([0.0, 1.0, 0.0])

  ruled = sc.custom_derivative(masked, jvp=identity)

  @sc.function
  def jacobian(q: Annotated[sc.MatrixXd, (2, 3)]) -> Annotated[sc.AnyTensor, "j"]:
    y = sc.vmap(ruled, 2)(q)
    return sc.jacobian(sc.concat([y.sin().ravel(), (y / (q + 2.0)).ravel()]), q)

  q = np.linspace(0.1, 1.1, 6)
  y = q * np.tile([0.0, 1.0, 0.0], 2)
  expected = np.concatenate([np.diag(np.cos(y)), np.diag(1 / (q + 2.0) - y / (q + 2.0) ** 2)])
  np.testing.assert_allclose(np.asarray(jacobian(q.reshape(2, 3))).reshape(12, 6), expected, rtol=1e-13, atol=1e-15)


def test_the_rows_of_one_entry_keep_their_index() -> None:
  """A row of one entry gives the row axis and the entry axis the same stride."""

  @sc.function
  def picked(u: sc.Scalar64, w: sc.Scalar64) -> sc.Tup[Annotated[sc.AnyTensor, "a"], Annotated[sc.AnyTensor, "b"]]:
    return sc.tup(sc.where(u > 0.0, u, 0.0), w * w)

  @sc.function
  def derivative(x: sc.Vector2d) -> Annotated[sc.AnyTensor, "j"]:
    a, b = sc.vmap(picked, 2)(x.sqrt(), x + 1.0)
    return sc.jacobian(a.sum() + b.sum(), x)

  np.testing.assert_array_equal(np.asarray(derivative(np.array([0.0, 4.0]))).ravel(), [2.0, 10.25])


def test_a_condition_between_two_rows_of_a_loop_keeps_its_stride() -> None:
  """Two reads of one array under a condition merge into one position, whose stride must stay visible."""

  @sc.function
  def row(x: sc.Vector4d) -> sc.Vector4d:
    return x * sc.const([1.0, 0.0, 1.0, 0.0])

  @sc.function
  def fun(x: Annotated[sc.MatrixXd, (2, 4)], j: Annotated[sc.DenseTensor, sc.TensorType((), sc.dtypes.int64)]) -> Annotated[sc.MatrixXd, (2, 4)]:
    rows = sc.vmap(row, 2)(x)
    return sc.scatter(rows, sc.const(3, dtype="int64"), sc.gather(rows, j, axis=1), axis=1, combine="set")

  x = np.arange(1.0, 9.0).reshape(2, 4)
  expect = x * [1.0, 0.0, 1.0, 0.0]
  expect[:, 3] = expect[:, 2]
  np.testing.assert_array_equal(fun(x, np.asarray(2)), expect)


def test_a_loop_runs_its_external_calls_when_nothing_reads_their_result() -> None:
  Int = Annotated[sc.DenseTensor, sc.TensorType((), sc.dtypes.int64)]
  count = "static int n;\nvoid count_step(const double* x, double* y, double* w) { (void)w; ++n; y[0] = x[0]; }\n"
  total = "void read_count(const double* x, double* y, double* w) { (void)x; (void)w; y[0] = n; }\n"
  library = sc.CLibrary("loop_counter", sources={"loop_counter.c": count + total})
  count_step, read_count = (sc.extern(library, name, inputs=(sc.Scalar64,), outputs=sc.Scalar64) for name in ("count_step", "read_count"))

  @sc.function
  def stage(x: sc.Scalar64):
    return sc.tup((x + 1.0).block(), count_step(x))

  @sc.function
  def fun(x: sc.Vector3d, n: Int):
    _, (rows, _) = sc.scan(stage, (), (x,), length=3, trip=n)
    return sc.tup(rows, read_count(rows.sum()))

  rows, calls = fun(np.array([1.0, 2.0, 3.0]), np.asarray(3))
  np.testing.assert_array_equal(rows, [2.0, 3.0, 4.0])
  assert calls == 3


def test_simplifying_a_read_leaves_the_store_it_reads_alone() -> None:
  """A store that shares a loop with its reader would otherwise be rewritten with it, and computed a second time."""
  k = range_(0, Dense(7))
  source = store(param("s", 7, sc.dtypes.float64, "private"), alu(ProgramOp.ADD, k, const(0)), const(1.0, sc.dtypes.float64), (k,))
  read = simplify(index(source, alu(ProgramOp.ADD, k, const(0))))
  assert read.args == (source, k)


@pytest.mark.parametrize(("start", "quotient", "rest"), [(-2, [0, 0], [-2, -1]), (-(2**63), [-(2**61), 1 - 2**61], [0, -3])])
def test_row_tables_divide_a_negative_position_as_c_does(start, quotient, rest) -> None:
  k = range_(0, Dense(2))
  for op, expected in ((ProgramOp.DIV, quotient), (ProgramOp.MOD, rest)):
    np.testing.assert_array_equal(evaluate(row_tables(alu(op, k + start, const(4)), k), {k: np.arange(2)}), expected)
