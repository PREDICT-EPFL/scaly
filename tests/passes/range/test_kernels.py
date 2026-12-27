"""Dense kernels written by hand keep their structure: blocks stay in C locals and registers, and slices are read in place."""

from __future__ import annotations

from typing import Annotated

import numpy as np
import pytest

import scaly as sc
from scaly.codegen import render_c_module
from scaly.ir.program import ProgramNode, ProgramOp, RangeKind, walk_program
from tests.codegen.test_float32 import _run_raw


@sc.function
def step(c, a, b):
  return (c + a.reshape((4, 1)) * b.reshape((1, 4))).scalar()


def _tile(terms: int, rows: int = 4):
  @sc.function
  def tile(A: Annotated[sc.MatrixXd, (rows, terms)], B: Annotated[sc.MatrixXd, (terms, 4)]) -> Annotated[sc.MatrixXd, (rows, 4)]:
    if rows != 4:
      return A @ B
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


def _loops(program: ProgramNode) -> list[tuple[RangeKind, int, int]]:
  """The kind, trip count and step of every loop, except the one that stands for the lanes of a register."""
  loops = [n.args[0] for n in walk_program(program) if n.op == ProgramOp.FOR]
  return [(r.attrs["kind"], *(a.attrs.get("value") for a in r.args[1:])) for r in loops if r.attrs["kind"] != RangeKind.VECTOR]


def _scratch(program: ProgramNode) -> list[ProgramNode]:
  return [n for n in walk_program(program) if n.op == ProgramOp.BUFFER and n.attrs["address_space"] == "private"]


@pytest.mark.parametrize("terms", [5, 32, 70])
def test_a_tile_is_one_loop_with_its_sums_in_locals(tmp_path, terms) -> None:
  module = render_c_module(_tile(terms), vector_width=1)
  assert _loops(module.program) == [(RangeKind.REDUCE, terms, 1)]
  assert not _scratch(module.program) and not module.workspace_size
  updates = {n.attrs["target"] for n in walk_program(module.program) if n.op == ProgramOp.ASSIGN and n.attrs.get("ordered_reduction")}
  assert len(updates) == 16
  assert sum(n.op == ProgramOp.STORE for n in walk_program(module.program)) == 16
  a, b = np.random.default_rng(74).normal(size=(2, 4, terms))
  _run_raw(module.program, tmp_path, [a, b.T], [actual := np.empty((4, 4))])
  np.testing.assert_allclose(actual, a @ b.T, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("lanes", [2, 4, 8, "auto"])
@pytest.mark.parametrize("rows", [2, 4, 7])
def test_a_tile_keeps_a_register_per_row(tmp_path, lanes, rows) -> None:
  """C compilers disagree on how to merge scalar sums, and GCC 13 transposes the operand, so the C states the registers."""
  module = render_c_module(_tile(32, rows), vector_width=lanes)
  helpers = [n for n in walk_program(module.program) if "vector_helper" in n.attrs]
  sums = [len({n.attrs["target"] for n in walk_program(h) if n.op == ProgramOp.ASSIGN and n.attrs.get("ordered_reduction")}) for h in helpers]
  assert sorted(sums) == {2: [2], 4: [4], 7: [3, 4]}[rows]
  assert [loop for loop in _loops(module.program) if loop[0] == RangeKind.REDUCE] == [(RangeKind.REDUCE, 32, 1)] * len(helpers)
  assert not _scratch(module.program)
  rng = np.random.default_rng(74)
  a, b = rng.integers(-9, 10, size=(rows, 32)).astype(float), rng.integers(-9, 10, size=(32, 4)).astype(float)
  _run_raw(module.program, tmp_path, [a, b], [actual := np.empty((rows, 4))])
  np.testing.assert_array_equal(actual, a @ b)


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
  def factor(A: Annotated[sc.MatrixXd, (21, 21)]):
    return sc.linalg.cholesky(A)

  module = render_c_module(factor, vector_width=lanes)
  sums = [
    {n.attrs["target"] for n in walk_program(h) if n.op == ProgramOp.ASSIGN and not n.attrs.get("declare")}
    for h in walk_program(module.program)
    if "vector_helper" in h.attrs
  ]
  assert 4 in map(len, sums)
  matrix = np.random.default_rng(0).normal(size=(21, 21))
  matrix = matrix @ matrix.T + np.eye(21)
  _run_raw(module.program, tmp_path, [matrix], [actual := np.empty((21, 21)), status := np.ones(1, dtype=np.int32)])
  assert not status[0]
  np.testing.assert_allclose(actual, np.linalg.cholesky(matrix), rtol=1e-12, atol=1e-12)
