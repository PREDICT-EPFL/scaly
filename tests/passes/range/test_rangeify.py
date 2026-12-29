"""Range IR lowering of #558's examples: affine nests, scatter-gather pullback and sparse layouts."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Annotated

import numpy as np
import pytest
from scipy import sparse

import scaly as sc
from scaly.codegen.toolchain import find_c_compiler
from scaly.ir.expr import Expr
from scaly.ir.program import ProgramNode, ProgramOp, walk_program
from scaly.ir.range import RangeNode, RangeOp, toposort
from scaly.ir.types import CanonicalPattern, TensorType, dtypes
from scaly.passes.range import lower_function, main_proc
from tests.passes.range.counting import executed, loop_carry_storage

needs_cc = pytest.mark.skipif(find_c_compiler() is None, reason="no C compiler available for JIT numeric check")


def _proc(fn: sc.Function) -> ProgramNode:
  return main_proc(lower_function(fn))


def _divisions(proc: ProgramNode) -> int:
  ops = (ProgramOp.DIV, ProgramOp.MOD, ProgramOp.FLOORDIV, ProgramOp.FLOORMOD)
  return sum(n.op in ops and n.dtype.is_integer for n in walk_program(proc))


def _buffers(proc: ProgramNode, space: str) -> list[ProgramNode]:
  return [n for n in walk_program(proc) if n.op == ProgramOp.BUFFER and n.attrs["address_space"] == space]


def _loops(proc: ProgramNode) -> list[ProgramNode]:
  return [n for n in walk_program(proc) if n.op == ProgramOp.FOR]


def _depth(stmt: ProgramNode) -> int:
  inner = [s for s in stmt.args[1:] if s.op == ProgramOp.FOR]
  return 1 + max(map(_depth, inner), default=0)


_NESTS: dict[str, tuple[tuple[tuple[int, ...], ...], Callable[..., Expr], Callable[..., np.ndarray]]] = {
  "slice_copy": (((7, 27),), lambda a: a[:, 9:18].block(), lambda a: a[:, 9:18]),
  "bcast_mul": (((7, 9), (7, 1)), lambda a, b: (a * b).block(), lambda a, b: a * b),
  "slice_sin": (((7, 27),), lambda a: a[:, 9:18].sin().block(), lambda a: np.sin(a[:, 9:18])),
}


@needs_cc
@pytest.mark.parametrize("name", _NESTS)
def test_slices_and_broadcasts_lower_to_affine_nests(name: str) -> None:
  shapes, body, reference = _NESTS[name]
  fn: sc.Function = sc.Function.build(body, tuple(Annotated[sc.Expr[np.ndarray], s, f"x{k}"] for k, s in enumerate(shapes)), name=name)
  proc = _proc(fn)
  assert _divisions(proc) == 0
  assert [_depth(loop) for loop in proc.args if loop.op == ProgramOp.FOR] == [2]
  rng = np.random.default_rng(558)
  integers = [rng.integers(-8, 9, s).astype(np.float64) for s in shapes]
  if name == "slice_sin":
    np.testing.assert_allclose(fn(*integers), reference(*integers), rtol=1e-14, atol=1e-14)
  else:
    np.testing.assert_array_equal(fn(*integers), reference(*integers))
  floats = [rng.normal(size=s) for s in shapes]
  np.testing.assert_allclose(fn(*floats), reference(*floats), rtol=1e-14, atol=1e-14)


@needs_cc
@pytest.mark.parametrize("mode", ["promise_in_bounds", "fill"])
@pytest.mark.parametrize("expensive", [False, True], ids=["inlined", "staged"])
def test_a_runtime_flat_gather_does_not_decode_and_reencode_its_position(mode: str, expensive: bool) -> None:
  @sc.function
  def gathered(x: sc.Matrix33d, indices: Annotated[sc.DenseTensor, sc.TensorType((4,), dtypes.int64)]):
    return sc.gather(x.sin() if expensive else x * x, indices, mode=mode, fill_value=-7.0)

  assert _divisions(_proc(gathered)) == 0
  x = np.arange(9, dtype=np.float64).reshape(3, 3) * 0.1
  values = np.sin(x) if expensive else x * x
  indices = np.array([8, 0, 5, 3], dtype=np.int64)
  np.testing.assert_allclose(gathered(x, indices), values.ravel()[indices], rtol=1e-15, atol=0)
  if mode == "fill":
    indices = np.array([np.iinfo(np.int64).min, -1, 9, np.iinfo(np.int64).max], dtype=np.int64)
    np.testing.assert_array_equal(gathered(x, indices), np.full(4, -7.0))


@needs_cc
@pytest.mark.parametrize("axis", [None, 0, 1])
@pytest.mark.parametrize("source", ["input", "inlined", "staged"])
def test_a_promised_runtime_gather_adds_no_comparisons(axis: int | None, source: str) -> None:
  @sc.function
  def gathered(x: sc.Matrix33d, indices: Annotated[sc.DenseTensor, sc.TensorType((4,), dtypes.int64)]):
    value = x.sin() if source == "staged" else x * x if source == "inlined" else x
    return sc.gather(value, indices, axis=axis)

  comparisons = (ProgramOp.LT, ProgramOp.LE, ProgramOp.EQ, ProgramOp.NE, ProgramOp.MINIMUM, ProgramOp.MAXIMUM)
  assert not [node for node in walk_program(_proc(gathered)) if node.op in comparisons]
  x = np.arange(9, dtype=np.float64).reshape(3, 3) * 0.1
  value = np.sin(x) if source == "staged" else x * x if source == "inlined" else x
  indices = np.array([8, 0, 5, 3] if axis is None else [2, 0, 1, 0], dtype=np.int64)
  np.testing.assert_allclose(gathered(x, indices), np.take(value, indices, axis=axis), rtol=1e-15, atol=0)


@needs_cc
def test_a_gather_promise_does_not_bound_other_uses_of_the_index() -> None:
  @sc.function
  def gathered(x: Annotated[sc.VectorXd, 9], indices: Annotated[sc.DenseTensor, sc.TensorType((4,), dtypes.int64)]):
    return sc.gather(x, indices), sc.gather(x[:3], indices, mode="fill", fill_value=-7.0)

  x = np.arange(9, dtype=np.float64)
  indices = np.array([8, 0, 2, 3], dtype=np.int64)
  promised, filled = gathered(x, indices)
  np.testing.assert_array_equal(promised, x[indices])
  np.testing.assert_array_equal(filled, [-7.0, 0.0, 2.0, -7.0])


_PLACE = np.array([0, 4, 7, 4, 15, 19])
_READ = np.array([0, 4, 15])


@needs_cc
def test_a_scaled_gather_of_a_scatter_allocates_no_target() -> None:
  @sc.function("gather_scatter_fused")
  def fused(v: Annotated[sc.VectorXd, 6]):
    s = sc.scatter(sc.const(np.zeros(20)), _PLACE, v, combine="add")
    return (2.0 * sc.gather(s, _READ)).block()

  proc = _proc(fused)
  assert not _buffers(proc, "private")
  v = np.random.default_rng(558).normal(size=6)
  np.testing.assert_allclose(fused(v), 2.0 * np.bincount(_PLACE, v, 20)[_READ], rtol=1e-14, atol=1e-14)


# A chain of M = 9 stages whose 6 x 6 Hessian blocks overlap their neighbours' on 3 x 3 corners.
_M, _NX = 9, 3
_N = _NX * (_M + 1)
_BLOCK = np.arange(2 * _NX)
_PLACES = [((k * _NX + _BLOCK)[:, None] * _N + k * _NX + _BLOCK).ravel() for k in range(_M)]
_DENSE = np.zeros((_N, _N), dtype=bool)
for _place in _PLACES:
  _DENSE.flat[_place] = True
_CSC = np.flatnonzero(_DENSE.T)  # the transpose's row-major positions: the matrix's column-major order
_TO_S = _CSC % _N * _N + _CSC // _N  # the same entries' positions in the row-major matrix


def _assembled(h: Expr, ks: range) -> Expr:
  zero = sc.const(np.zeros(_N * _N))
  terms = [sc.scatter(zero, _PLACES[k], h[k].ravel(), combine="add") for k in ks]
  total = terms[0]
  for term in terms[1:]:
    total = total + term
  return total


def _stacked(h: Expr) -> Expr:
  pair = sc.gather(sc.stack([_assembled(h, range(0, _M, 2)), _assembled(h, range(1, _M, 2))]), np.r_[_TO_S, _TO_S + _N * _N])
  return pair[: len(_TO_S)] + pair[len(_TO_S) :]


_CHAINS: dict[str, Callable[[Expr], Expr]] = {
  "reshape_transpose": lambda h: sc.gather(_assembled(h, range(_M)).reshape((_N, _N)).T, _CSC),
  "concat_slice": lambda h: sc.gather(sc.concat([-_assembled(h, range(_M)), _assembled(h, range(_M))])[_N * _N :], _TO_S),
  "concat": lambda h: (
    sc.gather(sc.concat([_assembled(h, range(0, _M, 2)), _assembled(h, range(1, _M, 2))]), _TO_S)
    + sc.gather(sc.concat([_assembled(h, range(0, _M, 2)), _assembled(h, range(1, _M, 2))]), _TO_S + _N * _N)
  ),
  "stack": _stacked,
}


@needs_cc
@pytest.mark.parametrize("name", _CHAINS)
def test_overlapping_stage_hessians_assemble_without_a_dense_buffer(name: str) -> None:
  @sc.function(f"chain_{name}")
  def fn(h: Annotated[sc.DenseTensor, sc.TensorType((_M, 2 * _NX, 2 * _NX))]):
    return 2.0 * _CHAINS[name](h)

  assert all(np.prod(b.attrs["shape"]) < _N * _N for b in _buffers(_proc(fn), "private"))
  h = np.random.default_rng(558).normal(size=(_M, 2 * _NX, 2 * _NX))
  dense = np.zeros(_N * _N)
  for k in range(_M):
    np.add.at(dense, _PLACES[k], h[k].ravel())
  np.testing.assert_allclose(fn(h), 2.0 * dense[_TO_S], rtol=1e-14, atol=1e-14)


_PATTERN = CanonicalPattern((3, 3), (0, 0, 1, 2, 2), (0, 2, 1, 0, 2))
_SPARSE = TensorType((3, 3), dtypes.float64, pattern=_PATTERN)


def _scipy(values: np.ndarray, layout: str) -> sparse.csr_array | sparse.csc_array:
  matrix = sparse.csr_array((values, (np.array(_PATTERN.rows), np.array(_PATTERN.cols))), shape=_PATTERN.shape)
  return matrix.tocsc() if layout == "csc" else matrix


@needs_cc
@pytest.mark.parametrize("source", ["csr", "csc"])
def test_a_csc_consumer_walks_an_elementwise_chain_in_one_loop(source: str) -> None:
  fn = sc.Function.build(
    lambda x: (2.0 * x.sin().tanh()).block(),
    (Annotated[sc.AnyTensor, _SPARSE, "x", sc.Layout(source)],),
    outputs=Annotated[sc.AnyTensor, _SPARSE, "y", sc.CSC],
    name=f"{source}_to_csc",
  )
  proc = _proc(fn)
  assert len(_loops(proc)) == 1
  assert not _buffers(proc, "private")
  tables = len(_buffers(proc, "constant"))
  assert tables <= len(_buffers(main_proc(lower_function(fn)), "constant"))
  assert tables == (source != "csc")
  values = np.random.default_rng(558).normal(size=_PATTERN.nnz)
  result = fn(_scipy(values, source))
  assert isinstance(result, sparse.csc_array)
  np.testing.assert_allclose(result.toarray(), 2.0 * np.tanh(np.sin(_scipy(values, "csr").toarray())), rtol=1e-14, atol=1e-14)


@needs_cc
def test_consumers_in_two_stored_orders_share_one_staged_buffer() -> None:
  outputs = sc.Tup.of(Annotated[sc.AnyTensor, _SPARSE, "y", sc.CSR], Annotated[sc.AnyTensor, _SPARSE, "z", sc.CSC])

  def two_orders_body(x):
    shared = x.sin().tanh()
    return 2.0 * shared, shared.sin()

  two_orders = sc.Function.build(two_orders_body, (Annotated[sc.AnyTensor, _SPARSE, "x", sc.CSR],), outputs=outputs, name="two_orders")

  privates = _buffers(_proc(two_orders), "private")
  assert [b.attrs["shape"] for b in privates] == [(_PATTERN.nnz,)]
  values = np.random.default_rng(558).normal(size=_PATTERN.nnz)
  y, z = two_orders(_scipy(values, "csr"))
  assert isinstance(y, sparse.csr_array) and isinstance(z, sparse.csc_array)
  shared = np.tanh(np.sin(_scipy(values, "csr").toarray()))
  np.testing.assert_allclose(y.toarray(), 2.0 * shared, rtol=1e-14, atol=1e-14)
  np.testing.assert_allclose(z.toarray(), np.sin(shared), rtol=1e-14, atol=1e-14)


@needs_cc
def test_a_scatter_adds_into_its_base_in_index_order() -> None:
  """The sources used to be summed before the base, which lost the 1 below to rounding against 1e16."""
  fn = sc.Function.build(
    lambda b, u: sc.scatter(b, np.array([1, 1]), u, combine="add"),
    (
      Annotated[sc.Vector3d, "b"],
      Annotated[sc.Vector2d, "u"],
    ),
    name="based",
  )
  np.testing.assert_array_equal(fn(np.array([0.0, 1e16, 0.0]), np.array([-1e16, 1.0])), [0.0, 1.0, 0.0])


@needs_cc
def test_a_table_of_signed_zeros_keeps_each_sign() -> None:
  """Bounds compare -0.0 equal to 0.0, which used to fold the table to one zero."""
  fn = sc.Function.build(lambda x: x / sc.const(np.array([0.0, -0.0, 0.0])), (Annotated[sc.Vector3d, "x"],), name="signed_zeros")
  np.testing.assert_array_equal(fn(np.ones(3)), [np.inf, -np.inf, np.inf])


@needs_cc
def test_a_written_zero_adds_its_sign() -> None:
  """Only an absent sparse entry may drop out of a sum; this zero used to vanish and leave -0.0."""
  mask = sc.const(np.array([True, False]))
  fn = sc.Function.build(
    lambda x, y: 1.0 / (sc.where(mask, x, 0.0) + y),
    (
      Annotated[sc.Vector2d, "x"],
      Annotated[sc.Vector2d, "y"],
    ),
    name="written_zero",
  )
  np.testing.assert_array_equal(fn(np.ones(2), np.full(2, -0.0)), [1.0, np.inf])


@needs_cc
def test_an_empty_pattern_under_a_transpose_reads_as_zero() -> None:
  """A slot over no stored entries used to be read from an empty row table."""
  empty = TensorType((3, 5), dtypes.float64, pattern=CanonicalPattern((3, 5), (), ()))
  fn = sc.Function.build(lambda a: a + a.T.T, (Annotated[sc.AnyTensor, empty, "a", sc.CSR],), name="empty_twice")
  assert sparse.coo_array(fn(sparse.csr_array((3, 5)))).nnz == 0


@needs_cc
def test_a_value_read_in_two_slices_stages_only_what_they_read() -> None:
  @sc.function("two_slices")
  def two_slices(x: Annotated[sc.VectorXd, 30]) -> sc.Tup[Annotated[sc.Vector5d, "y"], Annotated[sc.Vector5d, "z"]]:
    s = x.sin()
    return sc.tup(s[:5], s[12:17])

  proc = _proc(two_slices)
  assert [b.attrs["shape"] for b in _buffers(proc, "private")] == [(10,)]
  assert _divisions(proc) == 0 and not _buffers(proc, "constant")
  x = np.random.default_rng(558).normal(size=30)
  y, z = two_slices(x)
  np.testing.assert_allclose(y, np.sin(x[:5]), rtol=1e-14, atol=1e-14)
  np.testing.assert_allclose(z, np.sin(x[12:17]), rtol=1e-14, atol=1e-14)


@needs_cc
@pytest.mark.parametrize("start", [0, 7])
def test_a_matrix_read_in_overlapping_slices_stages_the_demand_box(start: int) -> None:
  @sc.function(f"overlapping_rows_{start}")
  def overlapping_rows(x: Annotated[sc.MatrixXd, (100, 100)]):
    y = x.sin()
    return (y[start : start + 2, :] + y[start + 1 : start + 3, :]).block()

  program = lower_function(overlapping_rows)
  assert executed(program)[ProgramOp.SIN] == 300
  assert [b.attrs["shape"] for b in _buffers(main_proc(program), "private")] == [(300,)]
  x = np.random.default_rng(559).normal(size=(100, 100))
  expected = np.sin(x[start : start + 2]) + np.sin(x[start + 1 : start + 3])
  np.testing.assert_allclose(overlapping_rows(x), expected, rtol=1e-14, atol=1e-14)


@needs_cc
@pytest.mark.parametrize("expensive", [False, True], ids=["inlined", "staged"])
def test_disjoint_matrix_slices_keep_an_affine_box_on_both_axes(expensive: bool) -> None:
  @sc.function(f"disjoint_boxes_{expensive}")
  def disjoint_boxes(x: Annotated[sc.MatrixXd, (20, 30)]):
    y = x.sin() if expensive else x * x
    return (y[7:9, 11:14] + y[10:12, 13:16]).block()

  program = lower_function(disjoint_boxes)
  assert executed(program)[ProgramOp.SIN] == (25 if expensive else 0)
  proc = main_proc(program)
  assert bool(_buffers(proc, "private")) is expensive
  assert _divisions(proc) == 0 and not _buffers(proc, "constant")
  x = np.random.default_rng(559).normal(size=(20, 30))
  y = np.sin(x) if expensive else x * x
  np.testing.assert_allclose(disjoint_boxes(x), y[7:9, 11:14] + y[10:12, 13:16], rtol=1e-14, atol=1e-14)


_STAGED_PRODUCERS = {
  "softplus_sqrt": (lambda z: 0.5 * (z + np.sqrt(z * z + 1e-4)), {ProgramOp.SQRT: 256}),
  "reciprocal": (lambda z: 1.0 / z, {ProgramOp.DIV: 256}),
  "polynomial": (lambda z: z * z + z, {ProgramOp.MUL: 128 * 256 + 256, ProgramOp.ADD: 128 * 256 + 256}),
}


@needs_cc
@pytest.mark.parametrize("name", _STAGED_PRODUCERS)
def test_a_producer_read_under_an_added_loop_axis_runs_on_its_own_domain(name: str) -> None:
  producer, counts = _STAGED_PRODUCERS[name]

  @sc.function(f"layer_{name}")
  def layer(W: Annotated[sc.MatrixXd, (128, 256)], z: Annotated[sc.VectorXd, 256]):
    return W @ producer(z)

  ran = executed(lower_function(layer))
  assert {op: ran[op] for op in counts} == counts
  rng = np.random.default_rng(570)
  w, z = rng.normal(size=(128, 256)), rng.uniform(0.5, 1.5, size=256)
  np.testing.assert_allclose(layer(w, z), w @ producer(z), rtol=1e-12)


@needs_cc
def test_a_select_of_inputs_read_under_an_added_loop_axis_runs_on_its_own_domain() -> None:
  @sc.function("layer_select")
  def layer(W: Annotated[sc.MatrixXd, (128, 256)], m: Annotated[sc.DenseTensor, TensorType((256,), dtypes.bool_)], z: Annotated[sc.VectorXd, 256]):
    return W @ sc.where(m, z, 0.0)

  assert executed(lower_function(layer))[ProgramOp.SELECT] == 256
  rng = np.random.default_rng(570)
  w, m, z = rng.normal(size=(128, 256)), rng.random(256) < 0.5, rng.normal(size=256)
  np.testing.assert_allclose(layer(w, m, z), w @ np.where(m, z, 0.0), rtol=1e-12, atol=1e-14)


@needs_cc
def test_a_concat_of_small_pieces_read_in_a_reduction_is_staged() -> None:
  @sc.function("layer_concat")
  def layer(W: Annotated[sc.MatrixXd, (256, 6)], x: sc.Vector2d, y: sc.Vector3d, t: sc.Scalar64):
    return W @ sc.concat([x, y, t.reshape((1,))])

  assert executed(lower_function(layer))[ProgramOp.SELECT] == 0
  rng = np.random.default_rng(570)
  w, x, y, t = rng.normal(size=(256, 6)), rng.normal(size=2), rng.normal(size=3), np.array(0.7)
  np.testing.assert_allclose(layer(w, x, y, t), w @ np.concatenate([x, y, [t]]), rtol=1e-12, atol=1e-14)


@needs_cc
def test_a_mapped_body_reads_invariant_views_in_place_and_hoists_invariant_work() -> None:
  @sc.function("view_body")
  def body(x: sc.Vector4d, w: Annotated[sc.VectorXd, 12], p: sc.Scalar64):
    return x * w[3:7] + (p * p).exp()

  @sc.function("view_map")
  def mapped(x: Annotated[sc.MatrixXd, (8, 4)], w: Annotated[sc.VectorXd, 12], p: sc.Scalar64):
    return sc.vmap(body, 8)(x, sc.broadcast(w), sc.broadcast(p))

  seen: dict[str, Sequence[RangeNode]] = {}
  program = lower_function(mapped, observe_range=seen.__setitem__)
  (call,) = [n for n in toposort(seen["rangeify"]) if n.op == RangeOp.CALL]
  hoisted = call.attrs["body"].hoisted
  assert [s.args[2].op for s in hoisted] == [ProgramOp.EXP]
  assert executed(program)[ProgramOp.EXP] == 1
  rng = np.random.default_rng(570)
  x, w, p = rng.normal(size=(8, 4)), rng.normal(size=12), np.array(0.4)
  np.testing.assert_allclose(mapped(x, w, p), x * w[3:7] + np.exp(p * p), rtol=1e-14)


_STAGES, _HIDDEN = 4, 16


def _stage_jacobian() -> sc.Function:
  """The sparse Jacobian of a mapped two-layer stage. It has a state-seeded loop and a control-seeded loop, and x[1] never reaches the layers."""

  @sc.function("layer_stage")
  def stage(
    x: sc.Vector3d, u: sc.Vector1d, w: Annotated[sc.MatrixXd, (_HIDDEN, 4)], v: Annotated[sc.MatrixXd, (_HIDDEN, _HIDDEN)]
  ) -> Annotated[sc.Vector3d, "eq"]:
    hidden = (v @ (w @ sc.stack([x[0].sin(), x[0].cos(), x[2], u[0]])).exp()).exp()
    return x + 0.1 * sc.stack([x[1], x[2], hidden.sum()])

  n = _STAGES

  @sc.function("layer_dynamics")
  def dynamics(
    z: Annotated[sc.VectorXd, 4 * n], w: Annotated[sc.MatrixXd, (_HIDDEN, 4)], v: Annotated[sc.MatrixXd, (_HIDDEN, _HIDDEN)]
  ) -> Annotated[sc.VectorXd, 3 * n, "eq"]:
    return sc.vmap(stage, n)(sc.window(z, 0, 3), sc.window(z, 3 * n, 1), sc.broadcast(w), sc.broadcast(v)).ravel()

  return dynamics.factory("layer_dynamics_jac", ["z", "w", "v"], [sc.factory.SpJac("eq", "z")])


@needs_cc
def test_mapped_seed_loops_share_the_stage_forward_pass() -> None:
  n, h = _STAGES, _HIDDEN
  jac = _stage_jacobian()
  counts = executed(lower_function(jac))
  assert (counts[ProgramOp.SIN], counts[ProgramOp.COS], counts[ProgramOp.EXP]) == (n, n, 2 * n * h)
  rng = np.random.default_rng(594)
  z, w, v = rng.normal(size=4 * n), rng.normal(size=(h, 4)), rng.normal(size=(h, h)) / h
  expected = np.zeros((3 * n, 4 * n))
  for k in range(n):
    x, u = z[3 * k : 3 * k + 3], z[3 * n + k]
    inner = np.exp(w @ [np.sin(x[0]), np.cos(x[0]), x[2], u])
    outer = np.exp(v @ inner)

    def tangent(seed):
      return outer @ (v @ (inner * (w @ seed)))

    rows = slice(3 * k, 3 * k + 3)
    expected[rows, 3 * k : 3 * k + 3] = [
      [1, 0.1, 0],
      [0, 1, 0.1],
      [0.1 * tangent([np.cos(x[0]), -np.sin(x[0]), 0, 0]), 0, 1 + 0.1 * tangent([0, 0, 1, 0])],
    ]
    expected[3 * k + 2, 3 * n + k] = 0.1 * tangent([0, 0, 0, 1])
  np.testing.assert_allclose(jac(z, w, v).toarray(), expected, rtol=1e-12, atol=1e-14)


@needs_cc
def test_a_control_affine_stage_shares_its_forward_pass_across_its_jacobian_blocks() -> None:
  """The control's block does not read the control, so the two blocks read different arguments."""
  n, h = _STAGES, _HIDDEN

  @sc.function("affine_stage")
  def stage(x: sc.Vector3d, u: sc.Vector1d, w: Annotated[sc.MatrixXd, (h, 3)]) -> Annotated[sc.Vector3d, "eq"]:
    g = (w @ sc.stack([x[0].sin(), x[0].cos(), x[2]])).exp().sum()
    return x + 0.1 * sc.stack([x[1], x[2], g * u[0]])

  @sc.function("affine_dynamics")
  def dynamics(z: Annotated[sc.VectorXd, 4 * n], w: Annotated[sc.MatrixXd, (h, 3)]) -> Annotated[sc.VectorXd, 3 * n, "eq"]:
    return sc.vmap(stage, n)(sc.window(z, 0, 3), sc.window(z, 3 * n, 1), sc.broadcast(w)).ravel()

  jac = dynamics.factory("affine_jac", ["z", "w"], [sc.factory.SpJac("eq", "z")])
  counts = executed(lower_function(jac))
  assert (counts[ProgramOp.SIN], counts[ProgramOp.EXP]) == (n, n * h)
  rng = np.random.default_rng(614)
  z, w = rng.normal(size=4 * n), rng.normal(size=(h, 3))
  expected = np.zeros((3 * n, 4 * n))
  for k in range(n):
    x, u = z[3 * k : 3 * k + 3], z[3 * n + k]
    hidden = np.exp(w @ [np.sin(x[0]), np.cos(x[0]), x[2]])
    rows = slice(3 * k, 3 * k + 3)
    expected[rows, 3 * k : 3 * k + 3] = [
      [1, 0.1, 0],
      [0, 1, 0.1],
      [0.1 * u * hidden @ (w @ [np.cos(x[0]), -np.sin(x[0]), 0]), 0, 1 + 0.1 * u * hidden @ w[:, 2]],
    ]
    expected[3 * k + 2, 3 * n + k] = 0.1 * hidden.sum()
  np.testing.assert_allclose(jac(z, w).toarray(), expected, rtol=1e-12, atol=1e-14)


def test_a_tangent_absent_for_one_seed_is_read_unmasked_in_a_reduction() -> None:
  counts = executed(lower_function(_stage_jacobian()))
  assert counts[ProgramOp.SELECT] < _STAGES * _HIDDEN * _HIDDEN


def test_a_mapped_body_with_a_call_leaves_its_sibling_vectorized() -> None:
  @sc.function("pose")
  def pose(x: sc.Vector2d):
    return (sc.stack([x[0].cos(), x[0].sin()]) * x[1]).block()

  @sc.function("plain_stage")
  def plain(x: sc.Vector2d):
    return (x[0].sin() * x).block()

  @sc.function("calling_stage")
  def calling(x: sc.Vector2d):
    return (x[0].sin() + pose(x)).block()

  @sc.function("two_maps")
  def two(z: Annotated[sc.MatrixXd, (8, 2)]):
    return sc.vmap(plain, 8)(z) + sc.vmap(calling, 8)(z)

  program = lower_function(two, vector_width=4)
  assert [n.op for n in walk_program(program) if n.op == ProgramOp.CALL] == [ProgramOp.CALL]
  assert sum(n.op == ProgramOp.FOR and bool(n.attrs.get("vector_mapped")) for n in walk_program(program)) == 1


def test_a_mapped_body_with_a_maximum_leaves_its_sibling_vectorized() -> None:
  @sc.function("angle")
  def angle(x: sc.Vector4d):
    return (x[0].sin() * x[1]).block()

  @sc.function("largest")
  def largest(x: sc.Vector4d):
    return x.max().block()

  @sc.function("angle_and_largest")
  def both(z: Annotated[sc.MatrixXd, (8, 4)]):
    return sc.tup(sc.vmap(angle, 8)(z), sc.vmap(largest, 8)(z))

  program = lower_function(both, vector_width=4)
  assert sum(n.op == ProgramOp.FOR and bool(n.attrs.get("vector_mapped")) for n in walk_program(program)) == 1


def test_a_map_read_at_its_last_stage_only_runs_that_stage_beside_a_sibling() -> None:
  @sc.function("stage_sin")
  def running(x: sc.Vector2d):
    return x.sin()

  @sc.function("stage_exp")
  def terminal(x: sc.Vector2d):
    return x.exp()

  @sc.function("running_and_terminal")
  def both(z: Annotated[sc.MatrixXd, (8, 2)]):
    return sc.tup(sc.vmap(running, 8)(z), sc.vmap(terminal, 8)(z)[-1])

  counts = executed(lower_function(both))
  assert (counts[ProgramOp.SIN], counts[ProgramOp.EXP]) == (16, 2)


@sc.function("sin_up")
def _sin_up(x: sc.Expr[np.ndarray]):
  return x.sin() + 1


@sc.function("sin_down")
def _sin_down(x: sc.Expr[np.ndarray]):
  return x.sin() - 1


@needs_cc
def test_merged_loops_over_a_print_run_it_once(capfd, isolated_cache) -> None:
  @sc.function("printed_twice_over")
  def host(x: sc.Vector2d) -> sc.Tup[Annotated[sc.Vector2d, "y"], Annotated[sc.Vector2d, "z"]]:
    y = sc.print("ONCE {}", sc.vmap(_sin_up, 2)(x) + sc.vmap(_sin_down, 2)(x))
    return sc.tup(y, sc.vmap(_sin_up, 2)(y) + sc.vmap(_sin_down, 2)(y))

  x = np.array([0.3, -0.7])
  y, z = host(x)
  np.testing.assert_allclose(y, 2 * np.sin(x), rtol=1e-14)
  np.testing.assert_allclose(z, 2 * np.sin(y), rtol=1e-14)
  assert capfd.readouterr().out.count("ONCE") == 1


def test_merged_loops_in_an_in_place_scan_keep_the_scatter_in_place() -> None:
  size = 2**24 + 1

  @sc.function("bumped")
  def step(c: Annotated[sc.VectorXd, size], x: sc.Vector2d) -> Annotated[sc.VectorXd, size, "c"]:
    return sc.index_add(c, [0, 1], sc.vmap(_sin_up, 2)(x) + sc.vmap(_sin_down, 2)(x), mode="promise_in_bounds")

  @sc.function("bumps")
  def host(c: Annotated[sc.VectorXd, size], x: sc.Matrix22d) -> Annotated[sc.VectorXd, size, "c"]:
    return sc.scan(step, c, (x,), length=2)[0]

  assert loop_carry_storage(host) == [[size]]


def test_a_merged_pair_reading_another_merged_pair_computes_it_once() -> None:
  @sc.function("sin_scaled")
  def scaled(x: sc.Vector2d):
    return (x[0].sin() * x).block()

  @sc.function("sin_shifted")
  def moved(x: sc.Vector2d):
    return (x[0].sin() + x).block()

  @sc.function("exp_scaled")
  def grown(y: sc.Vector2d):
    return (y[0].exp() * y).block()

  @sc.function("exp_shifted")
  def shifted(y: sc.Vector2d):
    return (y[0].exp() + y).block()

  @sc.function("chained_pairs")
  def chain(z: Annotated[sc.MatrixXd, (8, 2)]):
    a = sc.vmap(scaled, 8)(z)
    return sc.vmap(grown, 8)(a) + sc.vmap(shifted, 8)(a) + sc.vmap(moved, 8)(z)

  counts = executed(lower_function(chain))
  assert (counts[ProgramOp.SIN], counts[ProgramOp.EXP]) == (8, 8)


@needs_cc
def test_a_sum_split_by_term_count_leaves_a_maximum_over_the_same_rows_alone() -> None:
  counts = np.array([1, 2] * 4)
  ids = np.repeat(np.arange(8), counts)

  @sc.function("sum_or_max")
  def fn(a: Annotated[sc.VectorXd, len(ids)], b: Annotated[sc.VectorXd, len(ids)]):
    added = sc.index_add(sc.const(np.zeros(8)), ids, a)
    return sc.where(sc.const(counts == 1), added, sc.segment_max(b, ids, 8, fill_value=0.0)).block()

  a = np.arange(1.0, len(ids) + 1)
  maximum = np.full(8, -np.inf)
  np.maximum.at(maximum, ids, 10 * a)
  np.testing.assert_array_equal(fn(a, 10 * a), np.where(counts == 1, np.bincount(ids, a), maximum))


@needs_cc
def test_a_sum_split_by_term_count_tells_apart_nested_sums_over_the_same_rows() -> None:
  """The reverse derivative of two equal gathers is a sum of sums whose row pointers are equal, and only the outer one is split."""
  picks = np.array([1, 2, 2])

  @sc.function("equal_gathers")
  def fn(z: Annotated[sc.VectorXd, 3], w: Annotated[sc.VectorXd, 3]):
    return sc.vjp([sc.gather(sc.gather(z, picks, axis=0), picks, axis=0)], [z], [w])[0]

  np.testing.assert_array_equal(fn(np.zeros(3), np.array([1.0, 2.0, 3.0])), [0.0, 0.0, 6.0])


def test_a_loop_with_thousands_of_constant_runs_is_split_at_once() -> None:
  keep = np.random.default_rng(0).random((1500, 30)) < 0.5
  keep[:, :18], keep[:, [0, 18]] = False, True  # one run of 17 zeros in each row

  @sc.function("many_runs")
  def fn(x: Annotated[sc.VectorXd, keep.size]):
    return sc.where(sc.const(keep.ravel()), x * x, 0.0).block()

  loops = [n for n in walk_program(main_proc(lower_function(fn))) if n.op == ProgramOp.FOR]
  assert len(loops) >= len(keep)


def triangle(P: sc.Expr, *, strict: bool) -> sc.Expr:
  """``P``'s upper triangle, or its strict part, as ``examples/piqp_scaly/dense/utils.py`` writes it: a scan over the rows comparing column numbers with the row's."""
  n = P.shape[0]
  cols = sc.const(np.arange(n, dtype=np.int64), dtype=dtypes.int64)

  @sc.function("strict_upper_row" if strict else "upper_row")
  def row(i: Annotated[sc.DenseTensor, TensorType((), dtypes.int64)], row: sc.DenseTensor, cols: sc.DenseTensor):
    return (sc.where((cols <= i) if strict else (cols < i), 0.0, row),)

  _, (upper,) = sc.scan(row, (), (P, sc.broadcast(cols)), length=n, index=True)
  return upper


def _selects_in_nests(proc: ProgramNode) -> list[ProgramNode]:
  """The floating-point selects inside two or more nested loops."""
  found = []

  def visit(stmt: ProgramNode, depth: int) -> None:
    if stmt.op == ProgramOp.FOR:
      depth += 1
    elif depth >= 2:
      found.extend(n for n in walk_program(stmt) if n.op == ProgramOp.SELECT and n.dtype.is_floating)
      return
    for child in stmt.args:
      visit(child, depth)

  for stmt in proc.args:
    visit(stmt, 0)
  return found


@needs_cc
@pytest.mark.parametrize("strict", [False, True], ids=["upper", "strict_upper"])
def test_an_upper_triangle_copy_loops_over_triangular_bounds(strict: bool) -> None:
  n = 40

  @sc.function("strict_upper" if strict else "upper")
  def fn(P: Annotated[sc.MatrixXd, (n, n)]):
    return triangle(P, strict=strict)

  P = np.random.default_rng(597).normal(size=(n, n))
  np.testing.assert_array_equal(fn(P), np.triu(P, int(strict)))
  proc = main_proc(sc.codegen.render_c_module(fn, vector_width=4).program)
  assert not _selects_in_nests(proc)
  # a triangular loop starts or stops at an enclosing loop's index
  assert any(n.op == ProgramOp.VAR for loop in _loops(proc) for bound in loop.args[0].args[:2] for n in walk_program(bound))


@needs_cc
def test_a_diagonal_added_to_a_dense_matrix_leaves_no_select_in_the_nest() -> None:
  n = 40

  # As in the solver, the factorization takes the sum through a buffer that reads a stored product.
  @sc.function("kkt")
  def fn(U: Annotated[sc.MatrixXd, (n, n)], reg: Annotated[sc.Expr[np.ndarray], n], A: Annotated[sc.MatrixXd, (n, n)], delta: sc.Scalar64):
    AtA = A.T @ A
    return sc.linalg.cholesky(U.T + sc.diag(reg) + AtA / delta)[0], AtA

  rng = np.random.default_rng(598)
  U, A, delta = np.triu(rng.normal(size=(n, n))) * 0.01, rng.normal(size=(n, n)), np.array(0.7)
  reg = 1.0 + rng.uniform(size=n)
  lower = np.tril(U.T + np.diag(reg) + A.T @ A / delta)
  np.testing.assert_allclose(fn(U, reg, A, delta)[0], np.linalg.cholesky(lower + np.tril(lower, -1).T), rtol=1e-10, atol=1e-12)
  proc = main_proc(sc.codegen.render_c_module(fn, vector_width=4).program)
  assert not _selects_in_nests(proc)


def test_a_band_inside_a_triangle_keeps_its_runtime_bounds() -> None:
  # Below the triangle's split, the band's bound holds on a loop whose trip count is known only at run time.
  n = 5
  cols = sc.const(np.arange(n, dtype=np.int64))

  @sc.function("band_row")
  def row(i: Annotated[sc.DenseTensor, TensorType((), dtypes.int64)], row: Annotated[sc.Expr[np.ndarray], n]):
    return sc.where(cols < i, 0.0, sc.where(cols - i < 2, row, 0.0))

  # The ones after the band catch a write past its last row.
  @sc.function("band")
  def fn(x: Annotated[sc.MatrixXd, (n, n)]):
    return sc.concat((sc.scan(row, (), (x,), length=n, index=True)[1][0], sc.const(np.ones((1, n)))))

  x = np.arange(1.0, n * n + 1).reshape(n, n)
  np.testing.assert_array_equal(fn(x), np.vstack((np.triu(x) - np.triu(x, 2), np.ones((1, n)))))


def test_a_split_keeps_the_loops_a_runtime_trip_count_reads() -> None:
  from scaly.ir import range as r
  from scaly.ir.range_spec import verify_range
  from scaly.passes.range.split_stores import split_stores
  from scaly.passes.range.symbolic import buffer_of

  n = 7

  i, j, k = (r.range_(uid, r.Dense(n)) for uid in range(3))
  x, at = r.param("x", n**3, dtypes.float64, "input"), (i * n + j) * n + k
  inner = r.alu(ProgramOp.SELECT, k < j, r.index(x, at), r.alu(ProgramOp.NEG, r.index(x, at)))
  ten = r.const(10.0, dtypes.float64)
  value = r.alu(ProgramOp.SELECT, j < i, inner + ten, inner - ten)
  root = r.store(r.param("out", n**3, dtypes.float64, "output"), at, value, (i, j, k))
  verify_range(split_stores(r.RangeGraph((x,), (buffer_of(root),), (root,))))


@pytest.mark.parametrize("case", ["gather", "scatter", "sparse"])
def test_an_indexed_scan_with_a_body_that_is_not_elementwise_matches_numpy(case: str) -> None:
  n, m, index = 4, 5, TensorType((), dtypes.int64)
  k, x = np.array([1, 0, 3, 4]), np.arange(1.0, n * m + 1).reshape(n, m)
  steps = np.arange(n, dtype=np.float64)
  if case == "gather":

    @sc.function("gathered")
    def body(i: Annotated[sc.DenseTensor, index], k: Annotated[sc.DenseTensor, index], row: Annotated[sc.Expr[np.ndarray], m]):
      return row.gather(k, mode="fill") + i.cast(dtypes.float64)

    expected = x[np.arange(n), k] + steps
  elif case == "scatter":

    @sc.function("scattered")
    def body(i: Annotated[sc.DenseTensor, index], k: Annotated[sc.DenseTensor, index], row: Annotated[sc.Expr[np.ndarray], m]):
      return sc.scatter(sc.const(np.zeros(m)), k, row.sum() + i.cast(dtypes.float64))

    expected = np.zeros((n, m))
    expected[np.arange(n), k] = x.sum(axis=1) + steps
  else:
    pattern = CanonicalPattern((m, m), tuple(range(m)), tuple(range(m)))

    @sc.function("diagonal")
    def body(i: Annotated[sc.DenseTensor, index], k: Annotated[sc.DenseTensor, index], row: Annotated[sc.Expr[np.ndarray], m]):
      return sc.pack(row + i.cast(dtypes.float64), pattern)

    expected = np.stack([np.diag(row + i) for i, row in enumerate(x)])

  @sc.function(f"{case}_scan")
  def fn(k: Annotated[sc.DenseTensor, TensorType((n,), dtypes.int64)], x: Annotated[sc.MatrixXd, (n, m)]):
    stacked = sc.scan(body, (), (k, x), length=n, index=True)[1][0]
    return sc.to_dense(stacked) if case == "sparse" else stacked

  np.testing.assert_array_equal(fn(k, x), expected)
