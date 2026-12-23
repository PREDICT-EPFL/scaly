"""Small runtime-bounded reductions share the invariant load across independent outputs."""

from __future__ import annotations

from dataclasses import replace
from importlib import import_module
from typing import Annotated

import numpy as np
import pytest

import scaly as sc
from scaly.ir import program as p
from scaly.ir import range as r
from scaly.ir.program import ProgramOp as Op
from scaly.passes.program.vector import LaneBuilder
from scaly.passes.range import ScheduleTarget, lower_function
from scaly.utils.env import _compiler_experiment_key
from scaly.utils.names import NameScope
from tests.codegen.test_float32 import _run_raw
from tests.passes.range.test_rangeify import needs_cc


@needs_cc
def test_runtime_four_output_tile(tmp_path, monkeypatch):
  # Keep the five-row scan rolled so each row uses the same runtime reduction as a larger solve.
  monkeypatch.setattr(
    import_module("scaly.passes.range"), "ScheduleTarget", lambda **kw: replace(ScheduleTarget(**kw), unroll_budget=0, scalarize_budget=0)
  )

  @sc.function
  def tile_solve(t: Annotated[sc.MatrixXd, (5, 5)], rhs: Annotated[sc.MatrixXd, (5, 5)]) -> Annotated[sc.MatrixXd, (5, 5)]:
    return sc.linalg.solve_triangular(t, rhs, lower=True)

  t = np.eye(5)
  t[-1, :-1] = (1, 1, 1, 1)
  t[-2, :3] = (-1, 2, -3)
  rhs = np.arange(25.0).reshape(5, 5)
  rhs[:3, :4] = [[2.0**54] * 4, [1.0] * 4, [-(2.0**54)] * 4]
  rhs[-1, :4] = 3
  expected = np.empty_like(rhs)
  for row in range(5):
    total = rhs[row].copy()
    partials = np.zeros((2, 5))
    for k in range(0, row // 2 * 2, 2):
      partials[0] += -(t[row, k] * expected[k])
      partials[1] += -(t[row, k + 1] * expected[k + 1])
    total += partials[0]
    total += partials[1]
    if row % 2:
      total += -(t[row, row - 1] * expected[row - 1])
    expected[row] = total / t[row, row]

  for enabled, width in ((False, 4), (True, 4), (True, 3), (True, 1)):
    monkeypatch.setenv("SCALY_EXP_TILE_OUTPUTS", str(int(enabled)))
    monkeypatch.setenv("SCALY_EXP_OUTPUT_TILE_WIDTH", str(width))
    folder = tmp_path / f"{enabled}-{width}"
    folder.mkdir()
    actual = np.empty_like(rhs)
    prog = lower_function(tile_solve, vector_width=2)
    source = _run_raw(prog, folder, [t, rhs], [actual])
    assert ("tile_output" in source) == (enabled and width > 1)
    assert actual.tobytes() == expected.tobytes()


@pytest.mark.parametrize("hazard", ["none", "bound", "prefix", "overlap", "bound-overlap", "single"])
def test_decline_unsafe_runtime_tile(hazard):
  matcher = import_module("scaly.passes.range.schedule")._runtime_output_tile
  f64 = sc.dtypes.float64
  dest = r.param("dest", 25, f64, "private")
  coefficient, rhs = r.param("coeff", 5, f64, "input"), r.param("rhs", 25, f64, "input")
  trip = r.param("trip", 1, sc.dtypes.int64, "input")
  j = r.range_(0, r.Dense(1 if hazard == "single" else 5))
  k = r.range_(1, r.Carried(5, trip=True), j if hazard == "bound" else r.index(trip, 0), axis_type=r.AxisType.VECTOR)
  k = r.RangeNode(k.op, k.args, {**k.attrs, "vector_width": 2}, dtype=k.dtype)
  b = r.index(dest if hazard == "overlap" else rhs, k * 5 + j)
  start = r.index(dest, j - 1) if hazard == "prefix" else r.const(0, f64)
  value = r.reduce("add", r.alu(Op.NEG, r.index(coefficient, k) * b), (k,), start)
  store = r.store(dest, j, value, (j,))
  assert matcher(store, ScheduleTarget(vector_width=2), 4) == (hazard in ("none", "bound-overlap"))
  if hazard in ("none", "bound-overlap"):
    names = NameScope()
    buf = p.buffer("dest", f64, (25,), address_space="private")
    bindings = {
      "dest": buf,
      "rhs": buf if hazard == "bound-overlap" else p.buffer("rhs", f64, (25,)),
      "coeff": p.buffer("coeff", f64, (5,)),
      "trip": p.buffer("trip", sc.dtypes.int64, (1,)),
    }
    lower = import_module("scaly.passes.range.bufferize")._Bufferize(names, bindings, lanes=LaneBuilder(names))
    lower.views = {}
    assert lower.tile_disjoint(store) == (hazard == "none")


@needs_cc
@pytest.mark.parametrize("case", ["positive", "negative-pivot", "nan-payloads"])
def test_tile_cholesky_column(tmp_path, monkeypatch, case):
  @sc.function
  def factor(a: Annotated[sc.MatrixXd, (9, 9)]):
    return sc.linalg.cholesky(a)

  samples = np.random.default_rng(26).normal(size=(9, 9))
  matrix = samples @ samples.T + np.eye(9)
  if case == "negative-pivot":
    matrix[3, 3] = -1.0
  elif case == "nan-payloads":
    matrix = np.eye(9)
    bits = matrix.view(np.uint64)
    bits[4, 1] = 0xFFF8000000000012
    bits[8, 3] = 0x7FF8000000000034
  reference = None
  for width in (0, 2, 3, 4):
    monkeypatch.setenv("SCALY_EXP_TILE_CHOLESKY_COLUMN", str(int(width > 0)))
    monkeypatch.setenv("SCALY_EXP_CHOLESKY_COLUMN_TILE_WIDTH", str(width or 4))
    folder = tmp_path / str(width)
    folder.mkdir()
    lower = np.empty_like(matrix)
    status = np.empty((), dtype=np.int32)
    source = _run_raw(lower_function(factor, vector_width=2), folder, [matrix], [lower, status], fp_contract="on")
    assert ("tile_output" in source) == (width > 0)
    assert int(status) == {"positive": 0, "negative-pivot": 4, "nan-payloads": 5}[case]
    assert not lower[np.triu_indices(9, 1)].view(np.uint64).any()
    if reference is None:
      if case == "positive":
        np.testing.assert_allclose(lower, np.linalg.cholesky(matrix), rtol=1e-14, atol=1e-14)
      reference = lower.tobytes(), status.tobytes()
    else:
      assert (lower.tobytes(), status.tobytes()) == reference


@pytest.mark.parametrize("overlap", [False, True])
def test_decline_overlapping_reduction_scan(overlap):
  tile = import_module("scaly.passes.range.bufferize")._tile_scan_reduction
  f64 = sc.dtypes.float64
  i, k, t = p.var("i"), p.var("k"), p.var("t")
  acc, a, b = [p.var(name, f64) for name in ("total", "even", "odd")]
  out, rows, coeff = [p.buffer(name, f64, (24,), address_space="private") for name in ("out", "rows", "coeff")]
  dest = p.view(out, [i])
  zero = p.const_float(0.0, f64)

  def term(at):
    return p.mul(p.load(p.view(out if overlap else rows, [p.add(i, at)])), p.load(p.view(coeff, [at])))

  body = [
    *(p.assign(v.attrs["name"], zero, declare=True) for v in (acc, a, b)),
    p.for_(
      p.range_("k", 0, 2, step=2, kind=p.RangeKind.REDUCE),
      [p.assign("even", p.add(a, term(k))), p.assign("odd", p.add(b, term(p.add(k, p.const_int(1)))))],
    ),
    p.assign("total", p.add(acc, a)),
    p.assign("total", p.add(acc, b)),
    p.for_(p.range_("t", 2, 3, kind=p.RangeKind.REDUCE), [p.assign("total", p.add(acc, term(t)))]),
    p.store(dest, acc),
  ]
  assert (tile(p.range_("i", 0, 7, carried=True), body, dest, set(), 3, NameScope()) is None) == overlap


def test_cholesky_column_tile_cache_key(monkeypatch):
  monkeypatch.delenv("SCALY_EXP_TILE_CHOLESKY_COLUMN", raising=False)
  monkeypatch.setenv("SCALY_EXP_CHOLESKY_COLUMN_TILE_WIDTH", "3")
  frozen = _compiler_experiment_key()
  monkeypatch.setenv("SCALY_EXP_TILE_CHOLESKY_COLUMN", "1")
  assert _compiler_experiment_key() == (*frozen, ("tile-cholesky-column", (3,)))
  monkeypatch.delenv("SCALY_EXP_CHOLESKY_COLUMN_TILE_WIDTH")
  assert _compiler_experiment_key() == (*frozen, ("tile-cholesky-column", (4,)))


def test_tiled_replay_preserves_dead_fill_proof(monkeypatch):
  @sc.function
  def factor_sum(a: Annotated[sc.MatrixXd, (9, 9)]):
    lower, status = sc.linalg.cholesky(a)
    return lower.sum(), status

  monkeypatch.setenv("SCALY_EXP_TILE_CHOLESKY_COLUMN", "1")
  monkeypatch.setenv("SCALY_EXP_CHOLESKY_COLUMN_TILE_WIDTH", "4")
  monkeypatch.setenv("SCALY_EXP_DROP_DEAD_FILLS", "1")
  prog = lower_function(factor_sum, vector_width=2)
  assert any(n.op == Op.RANGE and n.attrs["name"].startswith("tile_output") for n in p.walk_program(prog))
  assert dict(prog.attrs["dead_fill_counts"]).get("elements", 0) == 81
