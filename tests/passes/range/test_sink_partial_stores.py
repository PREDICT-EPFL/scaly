"""Partial stores can sink only when their intermediate values are private to the reduction."""

from __future__ import annotations

import numpy as np
import pytest

from scaly.ir import program as p
from scaly.ir.program import ProgramOp, walk_program
from scaly.passes.program import optimize_program
from scaly.passes.program.vector import LaneBuilder
from scaly.utils.names import NameScope
from tests.codegen.test_float32 import _run_raw
from tests.passes.range.test_rangeify import needs_cc
from tests.passes.range.test_restrict_internal import _buffer, _view


def _program(rows, *, width=1, alias=False, read_partial=False, broadcast=False):
  source, result, observed = _buffer("source", 16), _buffer("result", width), _buffer("observed", max(1, rows))
  partial = result if alias else _buffer("partial", width, private=True)
  r, col = p.var("r"), p.var("col")
  target = _view(partial, col if width > 1 else 0)
  term = p.load(_view(source, p.add(p.mul(r, p.const_int(width)), col) if width > 1 else r))
  prelude = []
  if broadcast:
    prelude.append(p.assign("weight", p.load(_view(source, p.add(p.const_int(8), r))), declare=True))
    term = p.mul(term, p.var("weight", dtype=source.dtype))
  update = p.store(target, p.add(p.load(target), term))
  if width > 1:
    names = NameScope(("r", "col"))
    update, _ = LaneBuilder(names).build(p.range_("col", 0, width), [update], width, source.dtype, width, names, lambda _: 1)
  reduction = [*prelude, update]
  if read_partial:
    reduction.append(p.store(_view(observed, r), p.load(_view(partial))))
  init = [p.store(_view(partial, i), p.const_float(2.0)) for i in range(width)]
  finish = [] if alias else [p.store(_view(result, i), p.load(_view(partial, i))) for i in range(width)]
  proc = p.proc(
    "reduce_rows", (source, result, observed), ([partial] if not alias else []) + init + [p.for_(p.range_("r", 0, rows), reduction)] + finish
  )
  return p.program((proc,))


@needs_cc
@pytest.mark.parametrize(
  "rows,width,alias,read_partial,fires",
  [(4, 1, False, False, True), (4, 2, False, False, True), (0, 1, False, False, False), (4, 1, True, False, False), (4, 1, False, True, False)],
)
def test_sinks_only_unobserved_disjoint_reductions(monkeypatch, tmp_path, rows, width, alias, read_partial, fires):
  prog = _program(rows, width=width, alias=alias, read_partial=read_partial)
  results = []
  for mode in ("0", "1"):
    monkeypatch.setenv("SCALY_EXP_SINK_PARTIAL_STORES", mode)
    optimized = optimize_program(prog)
    loop = next(n for n in walk_program(optimized) if n.op == ProgramOp.FOR and n.args[0].attrs["name"] == "r")
    assert any(n.op == ProgramOp.STORE for n in walk_program(loop)) == (mode == "0" or not fires)
    source = np.array([1e16, -0.0, -1e16, 1, 0.125, np.inf, -1, np.nan, *range(8)], dtype=float)
    original = source.copy()
    result = source[1 : 1 + width] if alias else np.zeros(width)
    observed = np.zeros(max(1, rows))
    path = tmp_path / mode
    path.mkdir()
    _run_raw(optimized, path, [source], [result, observed])
    results.append((result.tobytes(), observed.tobytes()))
  assert results[0] == results[1]
  if not alias:
    expect = np.full(width, 2.0)
    for row in original[: rows * width].reshape(rows, width):
      expect += row
    assert results[1][0] == expect.tobytes()


@pytest.mark.parametrize("width,limit,expected", [(1, 1, 1), (2, 0, 1), (2, 95, 0), (2, 96, 1)])
def test_sinking_limits_the_operand_footprint_of_interchanged_loops(monkeypatch, width, limit, expected):
  monkeypatch.setenv("SCALY_EXP_SINK_PARTIAL_STORES", "1")
  monkeypatch.setenv("SCALY_EXP_SINK_PARTIAL_MAX_OPERAND_BYTES", str(limit))
  # Eight matrix elements and four separately loaded broadcast weights.
  prog = _program(4, width=width, broadcast=True)
  assert optimize_program(prog).attrs["sunk_partial_stores"] == expected
