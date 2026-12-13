"""Constant index tables are stored at the width their entries need and read back as int64."""

from __future__ import annotations

import numpy as np

import scaly as sc
from scaly.ir.program import ProgramNode, ProgramOp, walk_program
from scaly.ir.types import dtypes
from scaly.passes.range import lower_function
from tests.passes.range.test_rangeify import needs_cc


def _tables(prog: ProgramNode) -> dict[str, ProgramNode]:
  return {n.attrs["name"]: n for n in walk_program(prog) if n.op == ProgramOp.BUFFER and n.attrs.get("index_table")}


@needs_cc
def test_gather_beyond_16_bit_positions_matches_numpy() -> None:
  rng = np.random.default_rng(0)
  positions = np.append(rng.choice(70_000, 40, replace=False), 69_999)
  fn = sc.function(sc.arg("x", 70_000), name="far_gather")(lambda x: (sc.gather(x, positions) * 2.0).block())
  stages: dict[str, ProgramNode] = {}
  prog = lower_function(fn, observe=lambda name, prog: stages.__setitem__(name, prog))
  tables, wide = _tables(prog), _tables(stages["pass:prepare_scalar"])
  assert {name: t.attrs["values"] for name, t in tables.items()} == {name: t.attrs["values"] for name, t in wide.items()}
  assert any(t.dtype == dtypes.int32 and max(t.attrs["values"]) > 65_535 for t in tables.values())
  loads = {n for n in walk_program(prog) if n.op == ProgramOp.LOAD and n.args[0].attrs["buffer"] in tables}
  widened = {n.args[0] for n in walk_program(prog) if n.op == ProgramOp.CAST and n.dtype == dtypes.int64}
  assert loads and loads <= widened
  x = rng.standard_normal(70_000)
  np.testing.assert_array_equal(np.asarray(fn(x)), 2.0 * x[positions])
