"""Range IR bufferization of #561's examples: results written into their destinations and carries updated in place."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pytest

import scaly as sc
from scaly.ir.program import ProgramNode, ProgramOp, walk_program
from scaly.ir.types import CanonicalPattern
from scaly.passes.lowering import LoweringError, main_proc
from scaly.passes.range import lower_function_range
from tests.passes.range.counting import executed
from tests.passes.range.test_rangeify import needs_cc

_I64 = sc.TensorType((), sc.dtypes.int64)
_DIAGONAL = CanonicalPattern((32, 32), tuple(range(32)), tuple(range(32)))


def _privates(prog: ProgramNode) -> list[ProgramNode]:
  return [n for n in walk_program(main_proc(prog)) if n.op == ProgramOp.BUFFER and n.attrs["address_space"] == "private"]


@sc.function(sc.arg("x", 32), outputs=sc.arg("y", 32), name="stage")
def stage(x):
  return (x * x + 1.0).sin().block()


@sc.function(sc.arg("x", 32), outputs=sc.arg("y", 32), name="other")
def other(x):
  return (x + 2.0).cos().block()


@sc.function(sc.arg("x", 32), outputs=sc.arg("y", 32), name="third")
def third(x):
  return (x * 3.0).exp().block()


@sc.function(sc.arg("x", 32), outputs=sc.arg("d", sc.TensorType((32, 32), pattern=_DIAGONAL)), name="diagonal")
def diagonal(x):
  return sc.pack(stage(x), _DIAGONAL)


def _np_stage(x):
  return np.sin(x * x + 1.0)


def _np_other(x):
  return np.cos(x + 2.0)


@sc.function(sc.arg("z", (8, 32)), name="viewed_vmap")
def viewed_vmap(z):
  return sc.vmap(stage, 8)(z)


@sc.function(sc.arg("x", 32), name="viewed_reshape")
def viewed_reshape(x):
  return stage(x).reshape((4, 8))


@sc.function(sc.arg("x", 32), name="viewed_slice")
def viewed_slice(x):
  return sc.concat([stage(x), other(x), third(x)])[32:96]


@sc.function(sc.arg("x", 32), name="viewed_concat")
def viewed_concat(x):
  return sc.concat([stage(x), other(x)])


@sc.function(sc.arg("x", 32), name="viewed_stack")
def viewed_stack(x):
  return sc.stack([stage(x), other(x)])


@sc.function(sc.arg("x", 32), name="viewed_pack")
def viewed_pack(x):
  return sc.pack(stage(x), _DIAGONAL)


@sc.function(sc.arg("x", 32), name="viewed_values")
def viewed_values(x):
  return sc.concat([sc.values(diagonal(x)), other(x)])


@sc.function(sc.arg("s", sc.TensorType((), sc.dtypes.bool_)), sc.arg("x", 32), name="viewed_cond")
def viewed_cond(s, x):
  return sc.concat([sc.cond(s, (other, stage), x), other(x)])


_VIEWS = {
  "vmap": (viewed_vmap, lambda z: _np_stage(z)),
  "reshape": (viewed_reshape, lambda x: _np_stage(x).reshape(4, 8)),
  "slice": (viewed_slice, lambda x: np.concatenate([_np_other(x), np.exp(x * 3.0)])),
  "concat": (viewed_concat, lambda x: np.concatenate([_np_stage(x), _np_other(x)])),
  "stack": (viewed_stack, lambda x: np.stack([_np_stage(x), _np_other(x)])),
  "pack": (viewed_pack, lambda x: np.diag(_np_stage(x))),
  "values": (viewed_values, lambda x: np.concatenate([_np_stage(x), _np_other(x)])),
  "cond": (viewed_cond, lambda x: np.concatenate([_np_stage(x), _np_other(x)])),
}


@needs_cc
@pytest.mark.parametrize("vector_width", [1, 4])
@pytest.mark.parametrize("name", _VIEWS)
def test_a_stored_result_is_written_into_its_output_view(name: str, vector_width: Literal[1, 4], range_ir) -> None:
  fn, reference = _VIEWS[name]
  prog = lower_function_range(fn, vector_width=vector_width)
  assert _privates(prog) == []
  # Vector helpers run a group of lanes per store, so only the scalar build counts stores.
  if name != "cond" and vector_width == 1:
    root = main_proc(prog)
    outputs = [n for n in root.args if n.op == ProgramOp.BUFFER][root.attrs["input_count"] :]
    assert executed(prog)[ProgramOp.STORE] == sum(int(np.prod(n.attrs["shape"])) for n in outputs)
  rng = np.random.default_rng(561)
  x = rng.normal(size=(8, 32) if name == "vmap" else 32)
  args = (np.array(True), x) if name == "cond" else (x,)
  result = fn(*args)
  np.testing.assert_allclose(result.toarray() if hasattr(result, "toarray") else result, reference(x), rtol=1e-14)


_SIZE = 100_000


def _bump(update: str) -> sc.Function:
  @sc.function(sc.arg("carry", _SIZE), sc.arg("k", _I64), name=f"bump_{update}")
  def bump(carry, k):
    at = sc.const(np.array([0, 7])) if update == "static" else sc.stack([k, k + 7])
    return sc.index_set(carry, at, sc.const(np.full(2, 3.0))) if update == "set" else sc.index_add(carry, at, sc.const(np.ones(2)))

  return bump


def _scanned(update: str, calls: int = 1) -> sc.Function:
  bump = _bump(update)

  @sc.function(sc.arg("initial", _SIZE), sc.arg("ks", sc.TensorType((50,), sc.dtypes.int64)), name=f"scanned_{update}_{calls}")
  def scanned(initial, ks):
    carry = initial
    for _ in range(calls):
      carry = sc.scan(bump, carry, (ks,), length=50, in_place=(0,))[0]
    return carry

  return scanned


def _np_scanned(update: str, initial: np.ndarray, ks: np.ndarray, calls: int = 1) -> np.ndarray:
  carry = initial.copy()
  for _ in range(calls):
    for k in ks:
      for at in (0, 7) if update == "static" else (k, k + 7):
        if 0 <= at < _SIZE:
          carry[at] = 3.0 if update == "set" else carry[at] + 1.0
  return carry


@needs_cc
@pytest.mark.parametrize("update", ["add", "set", "static"])
def test_a_fill_mode_update_runs_in_place_and_matches_numpy(update: str, range_ir) -> None:
  fn = _scanned(update)
  # One copy of the initial value into the result, then two writes per step.
  assert executed(lower_function_range(fn))[ProgramOp.STORE] <= _SIZE + 50 * 4
  rng = np.random.default_rng(376)
  initial = rng.normal(size=_SIZE)
  ks = np.concatenate([rng.integers(0, _SIZE - 7, size=44), [-7, -3, _SIZE - 7, _SIZE - 1, _SIZE, -100]]).astype(np.int64)
  np.testing.assert_array_equal(fn(initial, ks), _np_scanned(update, initial, ks))


_I3 = sc.TensorType((3,), sc.dtypes.int64)


@sc.function(sc.arg("carry", 5), sc.arg("at", sc.TensorType((5,), sc.dtypes.int64)), name="read_values")
def read_values(carry, at):
  return sc.index_set(carry, at, carry + 1.0)


@sc.function(sc.arg("carry", _I3), name="read_indices")
def read_indices(carry):
  return sc.index_set(carry, carry + 1, sc.const(np.array([1, 2, 2])))


@sc.function(sc.arg("carry", 4), sc.arg("i", _I64), sc.arg("at", _I3), name="read_earlier")
def read_earlier(carry, i, at):
  first = sc.index_set(carry, i, 7.0)
  return sc.index_set(first, at, sc.gather(carry, [1, 2, 3]))


@sc.function(sc.arg("x", 5), sc.arg("at", sc.TensorType((5,), sc.dtypes.int64)), name="scan_read_values")
def scan_read_values(x, at):
  return sc.scan(read_values, x, (sc.broadcast(at),), length=2)[0]


@sc.function(sc.arg("x", _I3), name="scan_read_indices")
def scan_read_indices(x):
  return sc.scan(read_indices, x, length=1)[0]


@sc.function(sc.arg("x", 4), sc.arg("at", _I3), name="scan_read_earlier")
def scan_read_earlier(x, at):
  return sc.scan(read_earlier, x, (sc.broadcast(at),), length=1, index=True)[0]


@needs_cc
@pytest.mark.parametrize(
  ("fn", "args", "expected"),
  [
    (scan_read_values, (np.arange(1.0, 6.0), np.array([1, 2, 3, 4, 0])), [6.0, 7.0, 3.0, 4.0, 5.0]),
    (scan_read_indices, (np.array([0, 0, 1]),), [0, 2, 2]),
    (scan_read_earlier, (np.arange(4.0), np.array([2, 3, 1])), [7.0, 3.0, 1.0, 2.0]),
  ],
  ids=["values", "indices", "earlier"],
)
def test_a_scatter_reading_its_carry_sees_the_values_before_it(fn: sc.Function, args: tuple, expected: list, range_ir) -> None:
  np.testing.assert_array_equal(fn(*args), expected)


def test_two_in_place_scans_of_one_body_share_its_procedure(range_ir) -> None:
  prog = lower_function_range(_scanned("add", calls=2))
  assert sum(proc.attrs["name"].startswith("bump") for proc in prog.args) <= 1


@sc.function(sc.arg("carry", 16), sc.arg("k", _I64), name="doubles")
def doubles(carry, k):
  return carry * 2.0


@sc.function(sc.arg("initial", 16), sc.arg("ks", sc.TensorType((5,), sc.dtypes.int64)), name="doubling_scan")
def doubling_scan(initial, ks):
  return sc.scan(doubles, initial, (ks,), length=5, in_place=(0,))[0]


def test_an_unprovable_in_place_carry_says_why() -> None:
  with pytest.raises(LoweringError, match=r"cannot prove in_place carry 'carry' of '\w+' because \w+"):
    lower_function_range(doubling_scan)


def _bulk_stores(procedure: ProgramNode, value_op: ProgramOp, minimum: int) -> list[ProgramNode]:
  return [
    loop
    for loop in walk_program(procedure)
    if loop.op == ProgramOp.FOR
    and len(loop.args) == 2
    and loop.args[0].args[1].op == ProgramOp.CONST_INT
    and loop.args[0].args[1].attrs["value"] >= minimum
    and loop.args[1].op == ProgramOp.STORE
    and loop.args[1].args[1].op == value_op
  ]


_LDL_N = 64
_LDL_LOWER = np.eye(_LDL_N) * 6.0 + np.eye(_LDL_N, k=-1)
_LDL_LOWER[-1, 0] = 1.0
_LDL_PATTERN = CanonicalPattern((_LDL_N, _LDL_N), *(tuple(map(int, axis)) for axis in np.nonzero(_LDL_LOWER)))
_LDL_TYPE = sc.TensorType(_LDL_PATTERN.shape, pattern=_LDL_PATTERN)


@needs_cc
@pytest.mark.parametrize("vector_width", [1, 4])
def test_sparse_ldl_has_no_bulk_carry_copies(vector_width: Literal[1, 4], range_ir) -> None:
  from scipy import sparse

  @sc.function(sc.arg("A", _LDL_TYPE), name="factor")
  def factor(A):
    return sc.linalg.ldl(A, ordering="amd")

  program = lower_function_range(factor, vector_width=vector_width)
  proc = next(proc for proc in program.args if proc.attrs["name"].startswith("sparse_ldl_amd"))
  assert not _bulk_stores(proc, ProgramOp.LOAD, _LDL_N)
  fills = [loop for loop in _bulk_stores(proc, ProgramOp.CONST_FLOAT, _LDL_N) if loop.args[1].args[1].attrs["value"] == 0.0]
  assert all(loop.args[0].args[1].attrs["value"] == _LDL_N and loop.args[1].args[0].attrs["buffer"] != "d" for loop in fills)
  perm = sc.linalg.permutation(_LDL_PATTERN, ordering="amd")
  expected = (_LDL_LOWER + np.tril(_LDL_LOWER, -1).T)[np.ix_(perm, perm)]
  L, d, status = factor(sparse.csr_array(_LDL_LOWER))
  assert status == 0
  np.testing.assert_allclose((L.toarray() * d) @ L.toarray().T, expected, atol=1e-14)


@needs_cc
def test_fully_overwritten_carry_needs_no_initial_fill(range_ir) -> None:
  @sc.function(sc.arg("previous", 64), sc.arg("x", 64), name="overwrite")
  def overwrite(previous, x):
    return ((x + 2.0) * (x - 1.0)).block()

  @sc.function(sc.arg("x", (3, 64)), name="overwrite_scan")
  def overwrite_scan(x):
    return sc.scan(overwrite, sc.const(np.zeros(64)), (x,), length=3)[0]

  prog = lower_function_range(overwrite_scan)
  assert not _bulk_stores(main_proc(prog), ProgramOp.CONST_FLOAT, 64)
  assert not _bulk_stores(main_proc(prog), ProgramOp.LOAD, 64)
  x = np.arange(192, dtype=float).reshape(3, 64)
  np.testing.assert_array_equal(overwrite_scan(x), (x[-1] + 2.0) * (x[-1] - 1.0))


@needs_cc
def test_fill_remains_when_a_later_slot_is_read_before_its_write(range_ir) -> None:
  @sc.function(sc.arg("value", 64), sc.arg("i", _I64), name="read_next")
  def read_next(value, i):
    return sc.index_set(value, i, sc.gather(value, (i + 1) % 64) + 1.0)

  @sc.function(sc.arg("offset", ()), name="read_first")
  def read_first(offset):
    result, _ = sc.scan(read_next, sc.const(np.zeros(64)), (), length=64, index=True)
    return result + offset

  prog = lower_function_range(read_first)
  assert _bulk_stores(main_proc(prog), ProgramOp.CONST_FLOAT, 64)
  np.testing.assert_array_equal(read_first(np.array(2.0)), np.r_[np.full(63, 3.0), 4.0])


@needs_cc
@pytest.mark.parametrize("layout", ["csr", "csc"])
def test_same_sparse_order_across_opaque_calls_needs_no_reorder(layout, range_ir) -> None:
  from scipy import sparse

  @sc.function(sc.arg("x", _LDL_TYPE, layout=layout), outputs=sc.arg("y", _LDL_TYPE, layout=layout), name="sparse_scale")
  def scale(x):
    return (x * 2.0).opaque()

  @sc.function(sc.arg("x", _LDL_TYPE, layout=layout), outputs=sc.arg("z", _LDL_TYPE, layout=layout), name="sparse_double_call")
  def double_call(x):
    return scale(scale(x).opaque()).opaque()

  proc = main_proc(lower_function_range(double_call))
  assert not _bulk_stores(proc, ProgramOp.LOAD, _LDL_N)
  x = sparse.csr_array((np.arange(_LDL_PATTERN.nnz, dtype=float), (_LDL_PATTERN.rows, _LDL_PATTERN.cols)), shape=_LDL_PATTERN.shape)
  np.testing.assert_array_equal(double_call(x).toarray(), 4.0 * x.toarray())


@needs_cc
def test_cond_keeps_a_dead_passthrough_buffer_without_copying(range_ir) -> None:
  @sc.function(sc.arg("value", 64), name="keep")
  def keep(value):
    return value

  @sc.function(sc.arg("value", 64), name="change")
  def change(value):
    return (value + 1.0).block()

  @sc.function(sc.arg("flag", sc.TensorType((), sc.dtypes.bool_)), sc.arg("x", 64), name="refine")
  def refine(flag, x):
    return sc.cond(flag, (keep, change), (x * x + 2.0).block())

  prog = lower_function_range(refine)
  branch = next(node for node in walk_program(main_proc(prog)) if node.op == ProgramOp.IF)
  assert branch.args[1].op == ProgramOp.BLOCK
  assert branch.args[1].args == ()
  x = np.arange(64, dtype=float)
  np.testing.assert_array_equal(refine(np.array(False), x), x * x + 2.0)
  np.testing.assert_array_equal(refine(np.array(True), x), x * x + 3.0)


@needs_cc
def test_scatter_reuses_its_last_use_private_base(range_ir) -> None:
  @sc.function(sc.arg("x", 64), sc.arg("at", sc.TensorType((4,), sc.dtypes.int64)), sc.arg("delta", 4), name="update_private")
  def update_private(x, at, delta):
    return sc.index_add((x * x + 1.0).block(), at, delta)

  assert not _bulk_stores(main_proc(lower_function_range(update_private)), ProgramOp.LOAD, 64)
  x = np.arange(64, dtype=float)
  delta, at = np.array([1.0, 2.0, 4.0, 8.0]), np.array([2, 2, -1, 64])
  expect = x * x + 1.0
  np.add.at(expect, at[:2], delta[:2])
  np.testing.assert_array_equal(update_private(x, at, delta), expect)


@needs_cc
def test_triangular_sweep_does_not_copy_its_carry_to_read_it(range_ir) -> None:
  from scipy import sparse
  from scipy.sparse.linalg import spsolve_triangular

  size = 512
  matrix = sparse.csr_array(np.eye(size) - 0.2 * np.eye(size, k=-1) + 0.3 * np.eye(size, k=-2))
  rows, cols = matrix.nonzero()
  pattern = CanonicalPattern(matrix.shape, tuple(map(int, rows)), tuple(map(int, cols)))

  @sc.function(sc.arg("A", sc.TensorType(matrix.shape, pattern=pattern), layout="csr"), sc.arg("b", size), name="triangular")
  def triangular(A, b):
    return sc.linalg.solve_triangular(A, b, lower=True, trans=True, unit_diagonal=True)

  program = lower_function_range(triangular, vector_width=4)
  for proc in program.args:
    for loop in walk_program(proc):
      if loop.op == ProgramOp.FOR and loop.args[0].attrs.get("carried"):
        assert not _bulk_stores(loop, ProgramOp.LOAD, size)
  rhs = np.linspace(0.0, 1.0, size)
  np.testing.assert_allclose(triangular(matrix, rhs), spsolve_triangular(matrix.T, rhs, lower=False, unit_diagonal=True), atol=1e-14)


@needs_cc
@pytest.mark.parametrize("known_first_step", [False, True])
def test_replacement_carry_keeps_its_initial_value_only_if_it_can_take_zero_steps(known_first_step, range_ir) -> None:
  flag = sc.TensorType((), sc.dtypes.bool_)

  @sc.function(sc.arg("carry", 64), sc.arg("again", flag), sc.arg("x", 64), name="retry_cond")
  def need_retry(carry, again, x):
    return again

  @sc.function(sc.arg("carry", 64), sc.arg("again", flag), sc.arg("x", 64), name="retry_body")
  def retry_body(carry, again, x):
    return (x * x + 1.0).block(), sc.const(False, dtype=sc.dtypes.bool_)

  @sc.function(sc.arg("x", 64), sc.arg("again", flag), name="retry")
  def retry(x, again):
    init = sc.const(np.zeros(64)), sc.const(True, dtype=sc.dtypes.bool_) if known_first_step else again
    (result, _), _ = sc.while_loop(need_retry, retry_body, init, max_iter=3, params=(x,))
    return result

  prog = lower_function_range(retry)
  assert bool(_bulk_stores(main_proc(prog), ProgramOp.CONST_FLOAT, 64)) is (not known_first_step)
  x = np.arange(64, dtype=float)
  np.testing.assert_array_equal(retry(x, np.array(True)), x * x + 1.0)
  np.testing.assert_array_equal(retry(x, np.array(False)), x * x + 1.0 if known_first_step else np.zeros(64))


@needs_cc
def test_overwritten_sparse_carry_needs_no_initial_fill(range_ir) -> None:
  from scipy import sparse

  @sc.function(sc.arg("previous", _LDL_TYPE), sc.arg("x", _LDL_TYPE), name="overwrite_sparse_step")
  def step(previous, x):
    return (x * x).block()

  @sc.function(sc.arg("x", _LDL_TYPE, layout="csr"), outputs=sc.arg("out", _LDL_TYPE, layout="csr"), name="overwrite_sparse")
  def overwrite_sparse(x):
    initial = sc.pack(sc.const(np.zeros(_LDL_PATTERN.nnz)), _LDL_PATTERN)
    return sc.scan(step, initial, (sc.broadcast(x),), length=3)[0]

  assert not _bulk_stores(main_proc(lower_function_range(overwrite_sparse)), ProgramOp.CONST_FLOAT, _LDL_PATTERN.nnz)
  result = overwrite_sparse(sparse.csr_array(_LDL_LOWER))
  assert isinstance(result, sparse.csr_array)
  np.testing.assert_array_equal(result.toarray(), _LDL_LOWER**2)


@needs_cc
def test_left_looking_ldl_initializes_its_strict_factor_by_column(range_ir) -> None:
  from scipy import sparse

  n = 80
  lower = np.eye(n) * 4.0
  lower[1:, 0] = np.linspace(0.01, 0.1, n - 1)
  rows, cols = np.nonzero(lower)
  pattern = CanonicalPattern(lower.shape, tuple(map(int, rows)), tuple(map(int, cols)))

  @sc.function(sc.arg("A", sc.TensorType(lower.shape, pattern=pattern)), name="factor_with_fill_in")
  def factor(A):
    return sc.linalg.ldl(A, ordering="natural")

  program = lower_function_range(factor)
  proc = next(proc for proc in program.args if proc.attrs["name"].startswith("sparse_ldl_natural"))
  assert all(loop.args[1].args[1].attrs["value"] != 0.0 for loop in _bulk_stores(proc, ProgramOp.CONST_FLOAT, n * (n - 1) // 2))
  L, d, status = factor(sparse.csr_array(lower))
  assert status == 0
  assert L.nnz == n * (n + 1) // 2
  expected = lower + np.tril(lower, -1).T
  np.testing.assert_allclose(L.toarray() * np.sqrt(d), np.linalg.cholesky(expected), atol=1e-14)


@needs_cc
def test_ragged_read_must_use_an_already_written_carry_slot(range_ir) -> None:
  n = 65
  indices = sc.const(np.r_[np.arange(1, n), 0])
  trips = sc.const(np.resize(np.array([1, 2, 3], dtype=np.int64), n))

  @sc.function(sc.arg("total", ()), sc.arg("value", n), sc.arg("at", _I64), name="read_in_ragged_loop")
  def read(total, value, at):
    return total + sc.gather(value, at)

  @sc.function(sc.arg("value", n), sc.arg("j", _I64), sc.arg("delta", ()), name="write_after_ragged_read")
  def step(value, j, delta):
    at = sc.gather(indices, j)
    total, _ = sc.scan(read, sc.const(0.0), (sc.broadcast(value), sc.broadcast(at)), length=3, trip=sc.gather(trips, j))
    return sc.index_set(value, j, total + delta)

  @sc.function(sc.arg("offset", ()), name="ragged_read_scan")
  def solve(offset):
    result, _ = sc.scan(step, sc.const(np.zeros(n)), (sc.broadcast(offset),), length=n, index=True)
    return (result + offset).block()

  program = lower_function_range(solve)
  assert _bulk_stores(main_proc(program), ProgramOp.CONST_FLOAT, n)
  np.testing.assert_array_equal(solve(np.array(1.0)), np.r_[np.full(n - 1, 2.0), 4.0])
