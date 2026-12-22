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
