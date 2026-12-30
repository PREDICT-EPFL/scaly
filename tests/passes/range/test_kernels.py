"""Dense kernels written by hand keep their structure: blocks stay in C locals and registers, and slices are read in place."""

from __future__ import annotations

from typing import Annotated, Any

import numpy as np
import pytest

import scaly as sc
from scaly.ad.reverse import sweep_vjp
from scaly.codegen import render_c_module
from scaly.function.concrete import ConcreteFunction
from scaly.ir.program import ProgramNode, ProgramOp, RangeKind, walk_program
from tests.codegen.test_float32 import _run_raw
from tests.codegen.test_vectors import _evaluate
from tests.passes.range.test_vectorize import _compile_module


@sc.function
def step(c, a, b):
  return (c + a.reshape((4, 1)) * b.reshape((1, 4))).scalar()


def _tile(terms: int):
  @sc.function
  def tile(A: Annotated[sc.MatrixXd, (4, terms)], B: Annotated[sc.MatrixXd, (terms, 4)]) -> Annotated[sc.MatrixXd, (4, 4)]:
    return sc.scan(step, sc.const(np.zeros((4, 4))), (A.T, B), length=terms)[0]

  return tile


@sc.function
def panel(P: Annotated[sc.MatrixXd, (8, 4)]):
  L = [[sc.const(0.0)] * 4 for _ in range(8)]
  for j in range(4):
    for i in range(j, 8):
      v = P[i, j] - sum(L[i][k] * L[j][k] for k in range(j))
      L[i][j] = v.sqrt() if i == j else v / L[j][j]
  return sc.stack([sc.stack(row) for row in L]).scalar()


def _loops(program: ProgramNode) -> list[tuple[Any, ...]]:
  """The kind, trip count and step of every loop, except the one that stands for the lanes of a register."""
  loops = [n.args[0] for n in walk_program(program) if n.op == ProgramOp.FOR]
  return [(r.attrs["kind"], *(a.attrs.get("value") for a in r.args[1:])) for r in loops if r.attrs["kind"] != RangeKind.VECTOR]


def _scratch(program: ProgramNode) -> list[ProgramNode]:
  return [n for n in walk_program(program) if n.op == ProgramOp.BUFFER and n.attrs["address_space"] == "private"]


@pytest.mark.parametrize("terms", [5, 32, 513])
def test_a_tile_is_one_loop_with_its_sums_in_locals(tmp_path, terms) -> None:
  """513 terms no longer fit in the L1 cache, which does not matter to a tile that reads each of them once."""
  module = render_c_module(_tile(terms), vector_width=1)
  assert _loops(module.program) == [(RangeKind.REDUCE, terms, 1)]
  assert not _scratch(module.program) and not module.workspace_size
  updates = {n.attrs["target"] for n in walk_program(module.program) if n.op == ProgramOp.ASSIGN and n.attrs.get("ordered_reduction")}
  assert len(updates) == 16
  assert sum(n.op == ProgramOp.STORE for n in walk_program(module.program)) == 16
  rng = np.random.default_rng(74)
  a, b = rng.normal(size=(4, terms)), rng.normal(size=(terms, 4))
  _run_raw(module.program, tmp_path, [a, b], [actual := np.empty((4, 4))])
  np.testing.assert_allclose(actual, a @ b, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("lanes", [2, 4, "auto"])
def test_a_tile_keeps_a_register_per_row(tmp_path, lanes) -> None:
  """C compilers disagree on how to merge scalar sums, and GCC 13 transposes the operand, so the C states the registers."""
  module = render_c_module(_tile(32), vector_width=lanes)
  (helper,) = [n for n in walk_program(module.program) if "vector_helper" in n.attrs]
  assert len({n.attrs["target"] for n in walk_program(helper) if n.attrs.get("ordered_reduction")}) == (8 if lanes == 2 else 4)
  assert [loop for loop in _loops(module.program) if loop[0] == RangeKind.REDUCE] == [(RangeKind.REDUCE, 32, 1)]
  assert not _scratch(module.program)
  if lanes != "auto":
    kernel = module.source[module.source.index("void SCALY_KERNEL_tile(") :]
    assert "for (" not in kernel[: kernel.index("\n}")], "the registers hold all four columns, so nothing loops over them"
  rng = np.random.default_rng(74)
  a, b = rng.integers(-9, 10, size=(4, 32)).astype(float), rng.integers(-9, 10, size=(32, 4)).astype(float)
  _run_raw(module.program, tmp_path, [a, b], [actual := np.empty((4, 4))])
  np.testing.assert_array_equal(actual, a @ b)


def _repeated(terms: int, step_hint: str = "scalar", tile_hint: str = "auto"):
  """Six products of tiles that share one operand, which the caller packs first."""

  @sc.function
  def hinted(c, a, b):
    return (c + a.reshape((4, 1)) * b.reshape((1, 4))).with_lowering(step_hint)

  @sc.function
  def tile(a: Annotated[sc.MatrixXd, (terms, 4)], b: Annotated[sc.MatrixXd, (terms, 4)]) -> Annotated[sc.MatrixXd, (4, 4)]:
    return sc.scan(hinted, sc.const(np.zeros((4, 4))), (a, b), length=terms)[0].with_lowering(tile_hint)

  @sc.function
  def repeated(
    A: Annotated[sc.MatrixXd, (4, terms)], B: Annotated[sc.DenseTensor, sc.TensorType((6, terms, 4))]
  ) -> Annotated[sc.DenseTensor, sc.TensorType((6, 4, 4))]:
    return sc.vmap(tile, 6)(sc.broadcast(A.T), B)

  return repeated


@pytest.mark.parametrize("lanes", [1, 4])
def test_a_repeated_tile_keeps_its_loop_and_reads_an_operand_packed_once(tmp_path, lanes) -> None:
  program = render_c_module(_repeated(32), vector_width=lanes).program
  (packed,) = _scratch(program)
  assert packed.attrs["shape"] == (4 * 32,)
  *packing, repeat = [n for n in program.args[-1].args if n.op == ProgramOp.FOR]
  written = [{n.args[0].attrs["buffer"] for n in walk_program(loop) if n.op == ProgramOp.STORE} for loop in (*packing, repeat)]
  assert written == [{packed.attrs["name"]}, {"repeated_2"}]
  assert len(_passes(repeat, 32)) == 1
  rng = np.random.default_rng(74)
  a, b = rng.normal(size=(4, 32)), rng.normal(size=(6, 32, 4))
  _run_raw(program, tmp_path, [a, b], [actual := np.empty((6, 4, 4))])
  np.testing.assert_allclose(actual, a @ b, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(("step_hint", "rolled"), [("auto", False), ("block", True)])
def test_a_short_repeated_tile_follows_the_hint_of_its_step(step_hint, rolled) -> None:
  assert bool(_passes(render_c_module(_repeated(3, step_hint), vector_width=1).program, 3)) == rolled


def test_the_sums_of_one_scan_share_its_limit(tmp_path) -> None:
  """Written out, the powers cost 140 and 210 operations, and 280 together."""

  @sc.function
  def step(square, cube, x):
    return square + x * x, cube + x * x * x

  @sc.function
  def powers(x: Annotated[sc.VectorXd, 70]):
    return sc.stack(sc.scan(step, (sc.const(0.0), sc.const(0.0)), (x,), length=70)[0])

  @sc.function
  def mapped(x: Annotated[sc.MatrixXd, (3, 70)]):
    return sc.vmap(powers, 3)(x)

  program = render_c_module(mapped, vector_width=1).program
  assert sum(len(_sums(loop)) for loop in _passes(program, 70)) == 2
  x = np.random.default_rng(74).normal(size=(3, 70))
  _run_raw(program, tmp_path, [x], [actual := np.empty((3, 2))])
  np.testing.assert_allclose(actual, np.stack([(x**2).sum(1), (x**3).sum(1)], axis=1), rtol=1e-12, atol=1e-12)


def test_a_scalar_hint_writes_out_a_long_repeated_tile() -> None:
  assert not _passes(render_c_module(_repeated(32, tile_hint="scalar"), vector_width=1).program, 32)


def test_a_tile_called_twice_stays_one_procedure() -> None:
  tile = _tile(32)

  @sc.function
  def difference(A: Annotated[sc.MatrixXd, (8, 32)], B: Annotated[sc.MatrixXd, (32, 4)]):
    return tile(A[:4], B) - tile(A[4:], B)

  @sc.function
  def host(A: Annotated[sc.MatrixXd, (8, 32)], B: Annotated[sc.MatrixXd, (32, 4)]):
    return difference(A, B)

  procedures = {proc.attrs["name"]: proc for proc in render_c_module(host, vector_width=4).program.args}
  calls = {name: [n.attrs["callee"] for n in walk_program(proc) if n.op == ProgramOp.CALL] for name, proc in procedures.items()}
  assert calls == {"tile": [], "difference": ["tile", "tile"], "host": ["difference"]}
  assert len(_passes(procedures["tile"], 32)) == 1


def test_a_cholesky_panel_is_straight_line_code(isolated_cache) -> None:
  program = render_c_module(panel, vector_width=1).program
  assert not _loops(program) and not _scratch(program)
  assert sum(n.op == ProgramOp.SQRT for n in set(walk_program(program))) == 4
  reads = {n.args[0].args[0].attrs["value"] for n in walk_program(program) if n.op == ProgramOp.LOAD}
  assert reads == {4 * i + j for j in range(4) for i in range(j, 8)}
  m = np.random.default_rng(74).normal(size=(8, 8))
  m = m @ m.T + np.eye(8)
  np.testing.assert_allclose(panel(m[:, :4]), np.linalg.cholesky(m)[:, :4], rtol=1e-12, atol=1e-13)


def test_a_panel_reads_a_slice_of_a_larger_matrix_in_place(isolated_cache) -> None:
  @sc.function
  def host(M: Annotated[sc.MatrixXd, (12, 9)]):
    return panel(M[3:11, 2:6])

  program = render_c_module(host, vector_width=1).program
  assert not _loops(program) and not _scratch(program)
  reads = {n.args[0].args[0].attrs["value"] for n in walk_program(program) if n.op == ProgramOp.LOAD}
  assert reads == {9 * (3 + i) + 2 + j for j in range(4) for i in range(j, 8)}
  m = np.random.default_rng(75).normal(size=(8, 8))
  m = m @ m.T + np.eye(8)
  whole = np.full((12, 9), np.nan)
  whole[3:11, 2:6] = m[:, :4]
  np.testing.assert_allclose(host(whole), np.linalg.cholesky(m)[:, :4], rtol=1e-12, atol=1e-13)


@pytest.mark.parametrize("lanes", [2, 4, 8, "auto"])
def test_rows_of_dot_products_keep_a_register_per_row(tmp_path, lanes) -> None:
  """The column update of a Cholesky factorization: four rows times one shared row, with a loaded number of terms."""

  @sc.function
  def solve(Ab: Annotated[sc.MatrixXd, (21, 29)]):
    return sc.linalg.solve_triangular(sc.linalg.cholesky(Ab[:, :21])[0], Ab[:, 21:], lower=True)

  module = render_c_module(solve, vector_width=lanes)
  sums = [
    {n.attrs["target"] for n in walk_program(h) if n.op == ProgramOp.ASSIGN and not n.attrs.get("declare")}
    for h in walk_program(module.program)
    if "vector_helper" in h.attrs
  ]
  assert (8 if lanes == 8 else 4) in map(len, sums)
  assert {n.attrs["vector_width"] for n in walk_program(module.program) if "vector_width" in n.attrs} == {lanes}
  assert not any(n.attrs.get("lane_layout") == "gather" for n in walk_program(module.program)), "every row is loaded as whole registers"
  rng = np.random.default_rng(0)
  matrix, b = rng.normal(size=(21, 21)), rng.normal(size=(21, 8))
  matrix = matrix @ matrix.T + np.eye(21)
  expected = np.linalg.solve(np.linalg.cholesky(matrix), b)
  for width in (1, 2, 4, 8) if lanes == "auto" else (lanes,):
    (folder := tmp_path / str(width)).mkdir()
    function, _ = _compile_module(module, folder, "gnu", defines=(f"-DSCALY_VECTOR_WIDTH={width}",) if lanes == "auto" else ())
    actual = _evaluate(function, np.hstack([matrix, b]), 21 * 8)[: 21 * 8].reshape(21, 8)
    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-12)


def test_a_short_row_runs_in_lanes_before_a_longer_loop() -> None:
  """Its four columns are neighbours in memory. The entries of a column of ``A`` are not."""

  @sc.function
  def product(A: Annotated[sc.MatrixXd, (8, 32)], B: Annotated[sc.MatrixXd, (32, 4)]):
    return (A @ B).block()

  (helper,) = [n for n in walk_program(render_c_module(product, vector_width=4).program) if "vector_helper" in n.attrs]
  loads = {(n.args[0].attrs["buffer"], n.args[0].attrs["lane_stride"]) for n in walk_program(helper) if n.op == ProgramOp.LOAD}
  assert loads == {("A", 0), ("B", 1)}
  assert len({n.attrs["target"] for n in walk_program(helper) if n.attrs.get("ordered_reduction")}) == 8


@pytest.mark.parametrize(("lanes", "registers"), [(2, 2), (4, 1), (8, 1), ("auto", 2)])
def test_a_lone_group_of_four_fills_one_register_when_the_target_has_four_lanes(lanes, registers) -> None:
  """Two registers of two lanes cost Clang a quarter more time on x86, and one register of four runs twice on a target with two lanes."""

  @sc.function
  def solve(L: Annotated[sc.MatrixXd, (32, 32)], b: Annotated[sc.MatrixXd, (32, 4)]):
    return sc.linalg.solve_triangular(L, b, lower=True)

  program = render_c_module(solve, vector_width=lanes).program
  assert {n.attrs["vector_registers"] for n in walk_program(program) if n.attrs.get("vector_registers")} == {registers}


def test_a_tile_mapped_over_lanes_takes_one_row_at_a_time() -> None:
  """Every sum of a mapped body fills a register of its own, so four outputs already fill four."""

  @sc.function
  def tile(a: Annotated[sc.MatrixXd, (3, 9)], b: Annotated[sc.MatrixXd, (9, 4)]) -> Annotated[sc.MatrixXd, (3, 4)]:
    return (a @ b).block()

  @sc.function
  def mapped(
    a: Annotated[sc.DenseTensor, sc.TensorType((16, 3, 9))], b: Annotated[sc.MatrixXd, (9, 4)]
  ) -> Annotated[sc.DenseTensor, sc.TensorType((16, 3, 4))]:
    return sc.vmap(tile, 16)(a, sc.broadcast(b))

  program = render_c_module(mapped, vector_width=4).program
  assert any(n.attrs.get("vector_mapped") for n in walk_program(program))
  loops = [n for n in walk_program(program) if n.op == ProgramOp.FOR and n.args[0].attrs["kind"] == RangeKind.REDUCE]
  assert {len({n.attrs["target"] for n in loop.args if n.attrs.get("ordered_reduction")}) for loop in loops} == {4}


def _sums(loop: ProgramNode) -> set[str]:
  return {n.attrs["target"] for n in loop.args[1:] if n.attrs.get("ordered_reduction")}


def _passes(program: ProgramNode, terms: int) -> list[ProgramNode]:
  loops = [n for n in walk_program(program) if n.op == ProgramOp.FOR and n.args[0].attrs["kind"] == RangeKind.REDUCE]
  return [n for n in loops if n.args[0].args[1].attrs.get("value") == terms]


def _first(index: ProgramNode, lanes: int) -> int:
  """The value of an index in the first step of every loop."""
  if index.op == ProgramOp.VAR:
    return lanes if index.attrs["name"].startswith("SCALY_WIDTH") else 0
  if index.op == ProgramOp.CONST_INT:
    return index.attrs["value"]
  a, b = (_first(arg, lanes) for arg in index.args)
  return {ProgramOp.ADD: a + b, ProgramOp.MUL: a * b}[index.op]


@pytest.mark.parametrize("lanes", [2, 4])
def test_one_pass_computes_several_columns_of_a_transposed_product(tmp_path, lanes) -> None:
  @sc.function
  def transposed(A: Annotated[sc.MatrixXd, (32, 64)], B: Annotated[sc.MatrixXd, (32, 64)]):
    return A @ B.T

  program = render_c_module(transposed, vector_width=lanes).program
  helpers = [n for n in walk_program(program) if "vector_helper" in n.attrs]
  assert helpers
  for helper in helpers:
    results = [n for n in walk_program(helper) if n.op == ProgramOp.STORE and n.args[0].attrs["buffer"].startswith("transposed")]
    columns = {_first(n.args[0].args[0], lanes) % 32 for n in results}
    (loop,) = _passes(helper, 64)
    assert 1 < len(columns) <= len(_sums(loop))

  A, B = np.random.default_rng(741).normal(size=(2, 32, 64))
  actual = np.empty((32, 32))
  _run_raw(program, tmp_path, [A, B], [actual])
  np.testing.assert_allclose(actual, A @ B.T, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("lanes", [1, 4])
@pytest.mark.parametrize("columns", [3, 7])
def test_a_few_columns_share_a_pass(tmp_path, lanes, columns) -> None:
  @sc.function
  def narrow(A: Annotated[sc.MatrixXd, (8, 33)], B: Annotated[sc.MatrixXd, (33, columns)]):
    return A @ B

  program = render_c_module(narrow, vector_width=lanes).program
  assert min(len(_sums(loop)) for loop in _passes(program, 33)) > 1
  assert any("vector_helper" in n.attrs for n in walk_program(program)) == (lanes > 1)
  A, B = np.random.default_rng(741).normal(size=(8, 33)), np.random.default_rng(742).normal(size=(33, columns))
  actual = np.empty((8, columns))
  _run_raw(program, tmp_path, [A, B], [actual])
  np.testing.assert_allclose(actual, A @ B, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(("terms", "stored"), [(25, True), (3, False)])
def test_a_product_inside_a_norm_is_stored_unless_it_outgrows_its_operands(tmp_path, terms, stored) -> None:
  @sc.function
  def norm(A: Annotated[sc.MatrixXd, (24, terms)], B: Annotated[sc.MatrixXd, (terms, 24)]):
    return (A @ B).abs().max()

  program = render_c_module(norm, vector_width=4).program
  assert ((24 * 24,) in [n.attrs["shape"] for n in _scratch(program)]) == stored
  assert {len(_sums(loop)) for loop in _passes(program, terms)} == ({8} if stored else {1})
  A, B = np.random.default_rng(741).normal(size=(24, terms)), np.random.default_rng(742).normal(size=(terms, 24))
  actual = np.empty(1)
  _run_raw(program, tmp_path, [A, B], [actual])
  np.testing.assert_allclose(actual, np.abs(A @ B).max(), rtol=1e-12)


def test_a_test_that_stops_early_does_not_compute_its_products_first(tmp_path) -> None:
  @sc.function
  def below(A: Annotated[sc.MatrixXd, (24, 25)], B: Annotated[sc.MatrixXd, (25, 24)], limit: sc.Scalar64):
    return sc.where((A @ B).abs().max() <= limit, 1.0, 0.0)

  program = render_c_module(below, vector_width=4).program
  assert (24 * 24,) not in [n.attrs["shape"] for n in _scratch(program)]
  A, B = np.random.default_rng(741).normal(size=(24, 25)), np.random.default_rng(742).normal(size=(25, 24))
  largest = np.abs(A @ B).max()
  for limit, expected in ((largest * 1.01, 1.0), (largest * 0.99, 0.0)):
    (folder := tmp_path / str(expected)).mkdir()  # Windows cannot replace a loaded library.
    _run_raw(program, folder, [A, B, np.array([limit])], [actual := np.empty(1)])
    assert actual == expected


def test_a_mask_beside_a_copied_operand_is_read_in_place(tmp_path) -> None:
  @sc.function(symbolic_only=True)
  def signed(X, W, mask):
    terms = X[:, :, None] * W[None]
    return sc.where(mask[None, :, None], terms, -terms).sum(1)

  @sc.function
  def mapped(
    X: Annotated[sc.DenseTensor, sc.TensorType((9, 3, 17))],
    W: Annotated[sc.MatrixXd, (17, 33)],
    mask: Annotated[sc.DenseTensor, sc.TensorType((9, 17), sc.dtypes.bool_)],
  ):
    return sc.vmap(signed, 9)(X, sc.broadcast(W), mask)

  program = render_c_module(mapped, vector_width=4).program
  assert {n.dtype.name for n in _scratch(program)} == {"float64"}
  rng = np.random.default_rng(741)
  X, W, mask = rng.normal(size=(9, 3, 17)), rng.normal(size=(17, 33)), rng.random((9, 17)) < 0.5
  actual = np.empty((9, 3, 33))
  _run_raw(program, tmp_path, [X, W, mask], [actual])
  np.testing.assert_allclose(actual, np.where(mask[:, None], X, -X) @ W, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("lanes", [1, 4, "auto"])
def test_a_product_that_skips_masked_terms_runs_in_the_kernel_of_a_plain_one(tmp_path, lanes) -> None:
  """The row activity is a Boolean array, which must not keep the product out of lanes."""
  a, x = sc.sym("a", (16, 16)), sc.sym("x", (3, 16, 32))
  b, w, z = x[0], x[1], x[2]

  def compile_gradient(name, product):
    (grad,) = sweep_vjp(((product * w).sum(),), (a,), (sc.const(1.0),))
    return render_c_module(ConcreteFunction._from_exprs(name, [x], [grad], ["x"], ["grad"]), vector_width=lanes)

  def kernels(module):
    """The lanes, registers and terms of the loops around each sum of 32 terms over groups of outputs."""
    loops = _loops(module.program)
    return [loops[i - 1 : i + 1] for i, loop in enumerate(loops) if loop == (RangeKind.REDUCE, 32, 1) and loops[i - 1][2] == 8]

  plain, guarded = compile_gradient("plain", a @ b), compile_gradient("guarded", sc.where(z > 0.0, a @ b, 0.0))
  assert kernels(guarded) == kernels(plain) and len(kernels(plain)) == 1
  if lanes != 1:
    in_lanes = [n for n in walk_program(guarded.program) if n.attrs.get("vector_helper")]
    assert any(_loops(n) and (RangeKind.REDUCE, 32, 1) in _loops(n) for n in in_lanes)

  rng = np.random.default_rng(0)
  point = rng.normal(size=(3, 16, 32))
  bv, wv, zv = point
  zv[:, 3], zv[5] = -1.0, -1.0
  bv[2, 3] = np.inf
  function, _ = _compile_module(guarded, tmp_path, "gnu")
  finite = np.where(np.isinf(bv), 0.0, bv)
  got = _evaluate(function, point, 256)[:256].reshape(16, 16)
  np.testing.assert_allclose(got, np.where(zv > 0.0, wv, 0.0) @ finite.T, rtol=1e-13)
