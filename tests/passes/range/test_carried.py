"""Carried loops through Range IR: invariants leave the loop, carries keep any sparse layout, and sums become reductions."""

from __future__ import annotations

import sys
from collections.abc import Iterator, Sequence
from dataclasses import replace
from typing import Annotated

import numpy as np
import pytest
from scipy import sparse

import scaly as sc
from scaly.codegen import jit, render_c_source
from scaly.codegen.toolchain import BuildRecipe
from scaly.ir.layout import Layout
from scaly.ir.program import ProgramNode, ProgramOp, walk_program
from scaly.ir import range as range_ir
from scaly.ir.range import RangeNode, RangeOp, toposort
from scaly.ir.types import CanonicalPattern
from scaly.passes.program._common import trip_count
from scaly.passes.range import lower_function, main_proc
from tests.passes.range.counting import executed
from tests.passes.range.test_rangeify import needs_cc


@sc.function("wbody")
def wbody(c: Annotated[sc.VectorXd, 8], p: Annotated[sc.VectorXd, 8]):
  return c * 0.5 + (p * p).exp()


@sc.function("wcond")
def wcond(c: Annotated[sc.VectorXd, 8], p: Annotated[sc.VectorXd, 8]):
  return c.sum() > 1.0


@sc.function("roll_while")
def roll_while(c0: Annotated[sc.VectorXd, 8], p: Annotated[sc.VectorXd, 8]):
  return sc.while_loop(wcond, wbody, c0, max_iter=200, params=(p,))[0]


def test_a_while_loop_computes_its_invariant_once() -> None:
  assert executed(lower_function(roll_while))[ProgramOp.EXP] == 8


@needs_cc
@pytest.mark.parametrize(("start", "steps"), [(1.0, 200), (0.0, 0)], ids=["runs", "stops_at_once"])
def test_a_while_loop_with_an_invariant_matches_numpy(start: float, steps: int) -> None:
  rng = np.random.default_rng(559)
  c0, p = start + rng.normal(size=8) * 1e-3, rng.normal(size=8) * 0.1
  c, taken = c0.copy(), 0
  while taken < 200 and c.sum() > 1.0:
    c, taken = c * 0.5 + np.exp(p * p), taken + 1
  assert taken == steps
  np.testing.assert_allclose(roll_while(c0, p), c, rtol=1e-14)


def _trip_gather(x: sc.Vector2d, at: sc.Scalar64) -> sc.Scalar64:
  i = at.cast(sc.dtypes.int64)
  return sc.scan(lambda s: s * s + sc.gather(x, i), sc.const(0.0), length=5, trip=2 - i)[0]


def _nested_gather(x: sc.Vector2d, at: sc.Scalar64) -> sc.Scalar64:
  i = at.cast(sc.dtypes.int64)

  def body(s):
    return s * s + sc.while_loop(lambda t: t < 3.0, lambda t: t * 2.0 + sc.gather(x, i), sc.const(1.0), max_iter=4)[0]

  return sc.while_loop(lambda s: (i >= 0) & (i < 2) & (s < 9.0), body, sc.const(0.0), max_iter=5)[0]


def _guarded_division(x: sc.Vector2d, at: sc.Scalar64) -> sc.Scalar64:
  return sc.while_loop(lambda s: (at < 2.0) & (s < 9.0), lambda s: s * s + 1.0 / (2.0 - at), x[0], max_iter=5)[0]


def _doubled(t: float, term: float) -> float:
  while t < 3.0:
    t = t * 2.0 + term
  return t


_MAY_NOT_START = {
  _trip_gather: lambda s, x, at: s * s + x[int(at)],
  _nested_gather: lambda s, x, at: s * s + _doubled(1.0, x[int(at)]) if s < 9.0 else s,
  _guarded_division: lambda s, x, at: s * s + 1.0 / (2.0 - at) if s < 9.0 else s,
}


def _always_runs(body: Sequence[ProgramNode]) -> Iterator[ProgramNode]:
  """What ``body`` computes when every test that reads a buffer fails and every loop with a run-time bound is empty.

  A test that reads no buffer depends on the step alone, and the first step takes it.
  """
  for stmt in body:
    if stmt.op == ProgramOp.FOR:
      yield from _always_runs(stmt.args[1:]) if trip_count(stmt.args[0]) else ()
    elif stmt.op in (ProgramOp.IF, ProgramOp.BREAK_IF):
      yield from walk_program(stmt.args[0])
      if stmt.op == ProgramOp.BREAK_IF:
        return
      if not any(n.op == ProgramOp.LOAD for n in walk_program(stmt.args[0])):
        yield from _always_runs(stmt.args[1].args)
    else:
      yield from walk_program(stmt)


@needs_cc
@pytest.mark.parametrize("fn", _MAY_NOT_START, ids=lambda fn: fn.__name__.strip("_"))
def test_a_loop_without_a_step_does_not_run_its_invariants(fn) -> None:
  loop, step = sc.function(fn), _MAY_NOT_START[fn]
  program = lower_function(loop)
  proc = main_proc(program)
  source = proc.args[0].attrs["name"]
  runs = list(_always_runs(proc.args[proc.attrs["param_count"] :]))
  if fn is _guarded_division:
    assert not any(n.op == ProgramOp.DIV for n in runs)
    assert executed(program)[ProgramOp.DIV] == 1
  else:
    assert not any(n.op == ProgramOp.VIEW and n.attrs["buffer"] == source for n in runs)
    reads = [n for n in walk_program(proc) if n.op == ProgramOp.VIEW and n.attrs["buffer"] == source]
    assert len(reads) == 1
    # The inner loop of the nested case is known to take a step, so only the outer one has a guard.
    assert sum(n.op == ProgramOp.IF for n in walk_program(proc)) == 1
  x = np.array([0.5, 1.25])
  start = x[0] if fn is _guarded_division else 0.0
  np.testing.assert_array_equal(loop(x, np.asarray(2.0 if fn is _guarded_division else 1e15)), start)
  for at in (0.0, 1.0):
    expected = start
    for _ in range(2 - int(at) if fn is _trip_gather else 5):
      expected = step(expected, x, at)
    np.testing.assert_allclose(loop(x, np.asarray(at)), expected, rtol=1e-14)


_PATTERN = CanonicalPattern((3, 4), (0, 0, 1, 2, 2), (0, 3, 1, 1, 2))


def _layout(name: str) -> Layout:
  return sc.SparsityPattern(_PATTERN.shape, _PATTERN.rows[::-1], _PATTERN.cols[::-1]) if name == "custom" else name


@needs_cc
@pytest.mark.parametrize("loop", ["scan", "while_loop"])
@pytest.mark.parametrize("layout", ["csc", "csr", "custom"])
def test_a_loop_carries_a_matrix_in_any_declared_layout(loop: str, layout: str) -> None:
  t = sc.TensorType(_PATTERN.shape, pattern=_PATTERN)

  @sc.function(f"step_{loop}_{layout}")
  def step(a: Annotated[sc.AnyTensor, t, sc.Layout(_layout(layout))], x: sc.Scalar64) -> Annotated[sc.AnyTensor, t, "an", sc.Layout(_layout(layout))]:
    return a * 0.5 + a * x

  @sc.function(f"more_{layout}")
  def more(a: Annotated[sc.AnyTensor, t, sc.Layout(_layout(layout))], x: sc.Scalar64):
    return sc.values(a).sum() > 0.1

  @sc.function(f"roll_{loop}_{layout}")
  def roll(a0: Annotated[sc.AnyTensor, t, sc.CSR], x: sc.Scalar64):
    if loop == "scan":
      return sc.to_dense(sc.scan(step, a0, (sc.broadcast(x),), length=3)[0])
    return sc.to_dense(sc.while_loop(more, step, a0, max_iter=3, params=(x,))[0])

  a0 = np.zeros(_PATTERN.shape)
  a0[_PATTERN.rows, _PATTERN.cols] = [1.0, 2.0, 3.0, 4.0, 5.0]
  ref = a0.copy()
  for _ in range(3):
    if loop == "while_loop" and not ref.sum() > 0.1:
      break
    ref = ref * 0.5 + ref * 0.25
  np.testing.assert_allclose(roll(sparse.csr_array(a0), np.array(0.25)), ref, rtol=1e-15)


# name: (the step on the carry and one product, its NumPy twin)
_CARRIES = {
  "sub": (lambda c, t: c - t, lambda c, t: c - t),
  "add": (lambda c, t: c + t, lambda c, t: c + t),
  "max": (sc.maximum, max),
  "min": (sc.minimum, min),
}


def _running(kind: str) -> sc.Function:
  """A carried loop that folds one product per step into a scalar carry."""
  step = _CARRIES[kind][0]

  @sc.function(f"{kind}_step")
  def body(c: sc.Scalar64, a: sc.Scalar64, b: sc.Scalar64):
    return step(c, a * b)

  @sc.function(f"running_{kind}")
  def running(c0: sc.Scalar64, a: Annotated[sc.VectorXd, 9], b: Annotated[sc.VectorXd, 9]):
    return sc.scan(body, c0, (a, b), length=9)[0]

  return running


def _stages(fn: sc.Function) -> Sequence[RangeNode]:
  seen: dict[str, Sequence[RangeNode]] = {}
  lower_function(fn, observe_range=seen.__setitem__)
  return seen["rangeify"]


@pytest.mark.parametrize("kind", _CARRIES)
def test_a_carried_running_sum_becomes_a_reduction(kind: str) -> None:
  ops = {n.op for n in toposort(_stages(_running(kind)))}
  assert RangeOp.REDUCE in ops
  assert not any(op.value == "carried_loop" for op in ops)


@needs_cc
@pytest.mark.parametrize("kind", _CARRIES)
def test_a_carried_running_sum_keeps_its_order(kind: str, isolated_cache, monkeypatch) -> None:
  # One lane keeps the promoted sum in order; wider lanes may split it into partial sums (#560 example 4).
  monkeypatch.setattr(jit, "native_recipe", lambda _: BuildRecipe(cpu="native", vector_width=1))
  # Exact products, so a fused multiply-add rounds like the loop; the sums round differently in any other order.
  a, b = np.array([1e16, 1.0, -1e16, 1.0, 3.0, -2.0, 0.5, 1e16, -1e16]), np.ones(9)
  c = 0.75
  for x, y in zip(a, b):
    c = _CARRIES[kind][1](c, x * y)
  assert _running(kind)(np.array(0.75), a, b) == c


@needs_cc
@pytest.mark.parametrize("sparse_carry", [False, True], ids=["dense", "sparse"])
def test_a_carried_tensor_sum_reads_the_terms_pattern(sparse_carry: bool) -> None:
  subset = CanonicalPattern(_PATTERN.shape, (0, 2), (3, 1))
  carry_type = sc.TensorType(_PATTERN.shape, pattern=_PATTERN if sparse_carry else None)
  term_type = sc.TensorType(subset.shape, pattern=subset)

  @sc.function
  def body(c: Annotated[sc.AnyTensor, carry_type], s: Annotated[sc.AnyTensor, term_type]) -> Annotated[sc.AnyTensor, carry_type, "cn"]:
    return c + s if sparse_carry else c + sc.to_dense(s)

  @sc.function
  def running(c0: Annotated[sc.AnyTensor, carry_type], s: Annotated[sc.AnyTensor, term_type]):
    result = sc.scan(body, c0, (sc.broadcast(s),), length=3)[0]
    return sc.to_dense(result) if sparse_carry else result

  c0 = np.arange(12.0).reshape(_PATTERN.shape)
  if sparse_carry:
    c0 = np.zeros(_PATTERN.shape)
    c0[_PATTERN.rows, _PATTERN.cols] = np.arange(1.0, 6.0)
  term = np.zeros(subset.shape)
  term[subset.rows, subset.cols] = [10.0, 100.0]
  ops = {n.op for n in toposort(_stages(running))}
  assert RangeOp.REDUCE in ops
  assert RangeOp.CARRIED_LOOP not in ops
  np.testing.assert_allclose(running(sparse.csr_array(c0) if sparse_carry else c0, sparse.csr_array(term)), c0 + 3 * term)


@needs_cc
def test_a_carried_sum_of_sparse_products_matches_numpy() -> None:
  diagonal = CanonicalPattern((4, 4), (0, 1, 2, 3), (0, 1, 2, 3))
  matrix_type = sc.TensorType(diagonal.shape, pattern=diagonal)

  @sc.function
  def body(c: sc.Vector4d, a: Annotated[sc.AnyTensor, matrix_type], x: sc.Vector4d):
    return c + a @ x

  @sc.function
  def running(c0: sc.Vector4d, a: Annotated[sc.AnyTensor, matrix_type], xs: Annotated[sc.MatrixXd, (3, 4)]):
    return sc.scan(body, c0, (sc.broadcast(a), xs), length=3)[0]

  c0 = np.arange(4.0)
  a = np.diag([1.0, 2.0, 3.0, 4.0])
  xs = np.arange(1.0, 13.0).reshape(3, 4)
  assert RangeOp.CARRIED_LOOP in {n.op for n in toposort(_stages(running))}
  np.testing.assert_allclose(running(c0, sparse.csr_array(a), xs), c0 + (a @ xs.T).sum(axis=1))


@needs_cc
@pytest.mark.parametrize("kind", ["gather", "scatter"])
def test_a_carried_sum_of_runtime_indexing_matches_numpy(kind: str) -> None:
  size = 2 if kind == "gather" else 5
  values_size = 6 if kind == "gather" else 2
  index_type = sc.TensorType((2,), sc.dtypes.int64)

  @sc.function
  def body(
    c: Annotated[sc.VectorXd, size],
    i: Annotated[sc.Expr[np.ndarray], index_type],
    v: Annotated[sc.Expr[np.ndarray], values_size],
  ):
    return c + (sc.gather(v.sin(), i) if kind == "gather" else sc.scatter(sc.const(np.zeros(size)), i, v))

  @sc.function
  def running(
    c0: Annotated[sc.VectorXd, size],
    idx: Annotated[sc.DenseTensor, sc.TensorType((3, 2), sc.dtypes.int64)],
    vs: Annotated[sc.MatrixXd, (3, values_size)],
  ):
    return sc.scan(body, c0, (idx, vs), length=3)[0]

  c0 = np.arange(float(size))
  indices = np.array([[0, 1], [1, 4], [3, 3]])
  values = np.arange(3.0 * values_size).reshape(3, values_size) + 1
  ref = c0.copy()
  for i, v in zip(indices, values, strict=True):
    term = np.sin(v)[i] if kind == "gather" else np.zeros(size)
    if kind == "scatter":
      np.add.at(term, i, v)
    ref += term
  ops = {n.op for n in toposort(_stages(running))}
  assert (RangeOp.CARRIED_LOOP in ops) == (kind == "scatter")
  np.testing.assert_allclose(running(c0, indices, values), ref, rtol=1e-14)


# A while loop whose whole state passes through an sc.cond, as an iteration that may return early does.
_N = 64
_I64 = sc.TensorType((), sc.dtypes.int64)


@sc.function("state_advance")
def _advance(x: Annotated[sc.Expr[np.ndarray], _N], y: Annotated[sc.Expr[np.ndarray], _N], p: Annotated[sc.Expr[np.ndarray], _N]):
  return x * 0.5 + p, y + x[::-1]  # the new y reads the old x, in the opposite order


@sc.function("state_hold")
def _hold(x: Annotated[sc.Expr[np.ndarray], _N], y: Annotated[sc.Expr[np.ndarray], _N], p: Annotated[sc.Expr[np.ndarray], _N]):
  return x, y


@sc.function("state_running")
def _state_running(
  x: Annotated[sc.Expr[np.ndarray], _N],
  y: Annotated[sc.Expr[np.ndarray], _N],
  k: Annotated[sc.DenseTensor, _I64],
  p: Annotated[sc.Expr[np.ndarray], _N],
):
  return k < 9


def _stepper(shared: bool) -> sc.Function:
  @sc.function("stepper_shared" if shared else "stepper")
  def step(
    x: Annotated[sc.Expr[np.ndarray], _N],
    y: Annotated[sc.Expr[np.ndarray], _N],
    k: Annotated[sc.DenseTensor, _I64],
    p: Annotated[sc.Expr[np.ndarray], _N],
  ):
    # the second operand is the first carry again when shared: both outputs pass through the same storage
    a, b = sc.cond(k >= 3, (_advance, _hold), x, x if shared else y, p)
    return a, b, k + 1

  return step


def _state_loop(shared: bool) -> sc.Function:
  @sc.function("state_loop_shared" if shared else "state_loop")
  def run(x0: Annotated[sc.Expr[np.ndarray], _N], y0: Annotated[sc.Expr[np.ndarray], _N], p: Annotated[sc.Expr[np.ndarray], _N]):
    (x, y, _), _ = sc.while_loop(_state_running, _stepper(shared), (x0, y0, sc.const(np.int64(0))), max_iter=20, params=(p,))
    return x, y

  return run


@needs_cc
@pytest.mark.parametrize("shared", [False, True], ids=["distinct", "shared_operand"])
def test_a_loop_state_through_a_cond_matches_numpy(shared: bool) -> None:
  rng = np.random.default_rng(576)
  x0, y0, p = rng.normal(size=_N), rng.normal(size=_N), rng.normal(size=_N)
  x, y = x0.copy(), y0.copy()
  for k in range(9):
    a, b = x, (x if shared else y)
    x, y = (a * 0.5 + p, b + a[::-1]) if k < 3 else (a, b)
  got = _state_loop(shared)(x0, y0, p)
  np.testing.assert_allclose(got[0], x, rtol=1e-14)
  np.testing.assert_allclose(got[1], y, rtol=1e-14)


def test_a_loop_state_through_a_cond_is_updated_in_place() -> None:
  # one buffer per carry, as a hand-written loop: no ping-pong halves indexed by the step's parity
  source = render_c_source(_state_loop(False))
  assert "% 2)" not in source


@sc.function("scale_step")
def _scale_step(x: Annotated[sc.Expr[np.ndarray], _N], k: Annotated[sc.DenseTensor, _I64], p: Annotated[sc.Expr[np.ndarray], _N]):
  return x * 0.5 + p, k + 1


@sc.function("scale_running")
def _scale_running(x: Annotated[sc.Expr[np.ndarray], _N], k: Annotated[sc.DenseTensor, _I64], p: Annotated[sc.Expr[np.ndarray], _N]):
  return k < 4


@sc.function("scaled_reversal")
def _scaled_reversal(a: Annotated[sc.Expr[np.ndarray], _N], p: Annotated[sc.Expr[np.ndarray], _N]):
  (x, _), _ = sc.while_loop(_scale_running, _scale_step, (a[::-1] * 2.0, sc.const(np.int64(0))), max_iter=8, params=(p,))
  return x


@needs_cc
def test_a_computed_loop_start_is_written_into_the_loop_output() -> None:
  """The reversed start is computed straight into the output the loop then updates, so no buffer of the carry's size exists."""
  seen: dict[str, ProgramNode] = {}
  lower_function(_scaled_reversal, observe=seen.__setitem__)
  procedures = seen["lowered"].args
  assert not any(
    b.op == ProgramOp.BUFFER and b.attrs["address_space"] == "private" and "values" not in b.attrs and b.attrs["shape"] == (_N,)
    for proc in procedures
    for b in proc.args
  )
  rng = np.random.default_rng(576)
  a, p = rng.normal(size=_N), rng.normal(size=_N)
  x = a[::-1] * 2.0
  for _ in range(4):
    x = x * 0.5 + p
  np.testing.assert_allclose(_scaled_reversal(a, p), x, rtol=1e-14)


@sc.function("state_swap")
def _swap(x: Annotated[sc.Expr[np.ndarray], _N], y: Annotated[sc.Expr[np.ndarray], _N], p: Annotated[sc.Expr[np.ndarray], _N]):
  return y, x


def _swap_step(x, y, k, p):
  a, b = sc.cond(k >= 2, (_advance, _swap), x, y, p)
  return a, b, k + 1


@sc.function("swap_loop")
def _swap_loop(x0: Annotated[sc.Expr[np.ndarray], _N], y0: Annotated[sc.Expr[np.ndarray], _N], p: Annotated[sc.Expr[np.ndarray], _N]):
  step = sc.Function.build(
    _swap_step,
    (
      Annotated[sc.Expr[np.ndarray], _N, "x"],
      Annotated[sc.Expr[np.ndarray], _N, "y"],
      Annotated[sc.Expr[np.ndarray], _I64, "k"],
      Annotated[sc.Expr[np.ndarray], _N, "p"],
    ),
    name="swap_stepper",
  )
  (x, y, _), _ = sc.while_loop(_state_running, step, (x0, y0, sc.const(np.int64(0))), max_iter=20, params=(p,))
  return x, y


@needs_cc
def test_a_branch_that_swaps_two_carries_matches_numpy() -> None:
  """A swap cannot overwrite either carry in place, so both ping-pong and the branch must still write them."""
  rng = np.random.default_rng(576)
  x0, y0, p = rng.normal(size=_N), rng.normal(size=_N), rng.normal(size=_N)
  x, y = x0.copy(), y0.copy()
  for k in range(9):
    x, y = (x * 0.5 + p, y + x[::-1]) if k < 2 else (y, x)
  got = _swap_loop(x0, y0, p)
  np.testing.assert_allclose(got[0], x, rtol=1e-14)
  np.testing.assert_allclose(got[1], y, rtol=1e-14)


# A carry whose last value nobody reads: the loop may overwrite its start only when it is the start's last reader.
_V = Annotated[sc.Expr[np.ndarray], _N]
_K = Annotated[sc.DenseTensor, _I64]


@sc.function("decay_step")
def _decay_step(x: _V, w: _V, k: _K, p: _V):
  return x + w, w * 0.5 + p, k + 1


@sc.function("decay_running")
def _decay_running(x: _V, w: _V, k: _K, p: _V):
  return k < 4


@sc.function("decay_step_reading_q")
def _decay_step_reading_q(x: _V, w: _V, k: _K, p: _V, q: _V):
  return x + w + q, w * 0.5 + p, k + 1


@sc.function("decay_running_reading_q")
def _decay_running_reading_q(x: _V, w: _V, k: _K, p: _V, q: _V):
  return k < 4


def _decay_reference(start: np.ndarray, x0: np.ndarray, p: np.ndarray, q: np.ndarray | float = 0.0) -> np.ndarray:
  x, w = x0.copy(), start.copy()
  for _ in range(4):
    x, w = x + w + q, w * 0.5 + p
  return x


@sc.function("decay_start_dies")
def _decay_start_dies(a: _V, p: _V):
  (x, _, _), _ = sc.while_loop(_decay_running, _decay_step, (a, a[::-1] * 2.0, sc.const(np.int64(0))), max_iter=8, params=(p,))
  return x


@sc.function("decay_start_read_after")
def _decay_start_read_after(a: _V, p: _V):
  start = a[::-1] * 2.0
  (x, _, _), _ = sc.while_loop(_decay_running, _decay_step, (a, start, sc.const(np.int64(0))), max_iter=8, params=(p,))
  return x + start


@sc.function("decay_start_read_as_param")
def _decay_start_read_as_param(a: _V, p: _V):
  start = a[::-1] * 2.0
  init = (a, start, sc.const(np.int64(0)))
  (x, _, _), _ = sc.while_loop(_decay_running_reading_q, _decay_step_reading_q, init, max_iter=8, params=(p, start))
  return x


def test_a_loop_updates_a_dying_start_in_place() -> None:
  """The start of a carry whose last value nobody reads is the carry's storage: no second buffer of its size."""
  seen: dict[str, ProgramNode] = {}
  lower_function(_decay_start_dies, observe=seen.__setitem__)
  buffers = [
    b
    for proc in seen["lowered"].args
    for b in proc.args
    if b.op == ProgramOp.BUFFER and b.attrs["address_space"] == "private" and "values" not in b.attrs and b.attrs["shape"] == (_N,)
  ]
  assert len(buffers) == 1


@needs_cc
@pytest.mark.parametrize("case", ["start_read_after", "start_read_as_param"])
def test_a_loop_over_a_start_it_may_overwrite_matches_numpy(case: str) -> None:
  rng = np.random.default_rng(665)
  a, p = rng.normal(size=_N), rng.normal(size=_N)
  start = a[::-1] * 2.0
  if case == "start_read_after":
    expected, got = _decay_reference(start, a, p) + start, _decay_start_read_after(a, p)
  else:
    expected, got = _decay_reference(start, a, p, start), _decay_start_read_as_param(a, p)
  np.testing.assert_allclose(got, expected, rtol=1e-14)


@sc.function("view_source")
def _view_source(a: _V):
  return a.exp()


@sc.function("view_use_running")
def _view_use_running(s: Annotated[sc.Expr[np.ndarray], _N // 2], k: _K, x: _V):
  return k < 2


@sc.function("view_use_step")
def _view_use_step(s: Annotated[sc.Expr[np.ndarray], _N // 2], k: _K, x: _V):
  return s * 0.5 + x[: _N // 2], k + 1


@sc.function("view_use")
def _view_use(v: Annotated[sc.Expr[np.ndarray], _N // 2], x: _V):
  # a loop keeps the call a call, so its argument may be a view of the caller's storage
  (s, _), _ = sc.while_loop(_view_use_running, _view_use_step, (v, sc.const(np.int64(0))), max_iter=4, params=(x,))
  return s


@sc.function("decay_start_viewed_by_a_call")
def _decay_start_viewed_by_a_call(a: _V, p: _V):
  start = _view_source(a)
  (x, _, _), _ = sc.while_loop(_decay_running, _decay_step, (a, start, sc.const(np.int64(0))), max_iter=8, params=(p,))
  return _view_use(start[: _N // 2], x)


@needs_cc
def test_a_loop_keeps_a_start_a_later_call_reads_through_a_view() -> None:
  rng = np.random.default_rng(665)
  a, p = rng.normal(size=_N), rng.normal(size=_N)
  start = np.exp(a)
  x = _decay_reference(start, a, p)
  s = start[: _N // 2]
  for _ in range(2):
    s = s * 0.5 + x[: _N // 2]
  np.testing.assert_allclose(_decay_start_viewed_by_a_call(a, p), s, rtol=1e-14)


@sc.function("prologue_outer_step")
def _prologue_outer_step(y: _V, j: _K, p: _V):
  (x, _, _), _ = sc.while_loop(_decay_running, _decay_step, (y, p[::-1] * 2.0, sc.const(np.int64(0))), max_iter=8, params=(p,))
  return x, j + 1


@sc.function("prologue_outer_running")
def _prologue_outer_running(y: _V, j: _K, p: _V):
  return j < 3


@sc.function("decay_start_in_a_prologue")
def _decay_start_in_a_prologue(a: _V, p: _V):
  (y, _), _ = sc.while_loop(_prologue_outer_running, _prologue_outer_step, (a, sc.const(np.int64(0))), max_iter=5, params=(p,))
  return y


@needs_cc
def test_a_loop_keeps_a_start_its_enclosing_prologue_writes_once(isolated_cache, monkeypatch) -> None:
  """An inner loop's start that the outer loop's prologue writes once is read by every outer step, so no inner loop may overwrite it."""
  stages = sys.modules["scaly.passes.range"]
  bufferize = stages.bufferize

  def with_prologue_reader(stores, *args, **kwargs):
    # the outer prologue also reads the inner start, which leaves that start private and written once
    rebuilt: dict[RangeNode, RangeNode] = {}
    for node in toposort(stores):
      attrs = dict(node.attrs)
      if node.op == RangeOp.CARRIED_LOOP:
        body = attrs["body"]
        inner = next((n for n in toposort(body.stores) if n.op == RangeOp.CARRIED_LOOP), None)
        if inner is not None:
          start = inner.args[1]
          extra = range_ir.param("extra", 1, start.dtype, "output")
          reader = range_ir.store(extra, range_ir.const(0), range_ir.index(start, 0) * range_ir.const(3.0, start.dtype), ())
          attrs["body"] = replace(body, hoisted=(*body.hoisted, reader))
      rebuilt[node] = RangeNode(node.op, tuple(rebuilt[a] for a in node.args), attrs, dtype=node.dtype)
    return bufferize([rebuilt[s] for s in stores], *args, **kwargs)

  monkeypatch.setattr(stages, "bufferize", with_prologue_reader)
  rng = np.random.default_rng(665)
  a, p = rng.normal(size=_N), rng.normal(size=_N)
  y = a.copy()
  for _ in range(3):
    y = _decay_reference(p[::-1] * 2.0, y, p)
  np.testing.assert_allclose(_decay_start_in_a_prologue(a, p), y, rtol=1e-14)
