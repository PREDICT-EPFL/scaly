"""Constant index tables are stored at the width their entries need and read back as int64."""

from __future__ import annotations

import numpy as np

import scaly as sc
from benchmarks.harness.sweep import _descriptor_kernel
from benchmarks.problems.unbumpercars.common import ClosedLoopConfig, FilterConfig
from benchmarks.problems.unbumpercars.filters import build_scaly_nlp
from scaly.ir.program import ProgramNode, ProgramOp, walk_program
from scaly.ir.types import dtypes
from scaly.passes.range import lower_function
from tests.passes.range.test_rangeify import needs_cc


def _tables(prog: ProgramNode) -> dict[str, ProgramNode]:
  return {n.attrs["name"]: n for n in walk_program(prog) if n.op == ProgramOp.BUFFER and n.attrs.get("index_table")}


def test_unbumpercars_c32_assembly_reads_narrow_tables() -> None:
  kernel, _, _ = _descriptor_kernel(build_scaly_nlp(ClosedLoopConfig(ncars=32), FilterConfig(model="dt")), "hess")
  stages: dict[str, ProgramNode] = {}
  prog = lower_function(kernel, vector_width="auto", observe=lambda name, prog: stages.__setitem__(name, prog))
  tables, wide = _tables(prog), _tables(stages["pass:prepare_scalar"])
  assert {name: t.attrs["values"] for name, t in tables.items()} == {name: t.attrs["values"] for name, t in wide.items()}
  helpers = sorted((n for n in walk_program(prog) if n.op == ProgramOp.FOR and "vector_helper" in n.attrs), key=lambda n: n.attrs["vector_count"])
  read = {v.attrs["buffer"] for helper in helpers[-2:] for v in walk_program(helper) if v.op == ProgramOp.VIEW and v.attrs["buffer"] in tables}
  assert len(read) == 24
  assert sum(len(tables[name].attrs["values"]) * tables[name].dtype.itemsize for name in read) <= 204_600
  loads = {n for n in walk_program(prog) if n.op == ProgramOp.LOAD and n.args[0].attrs["buffer"] in tables}
  widened = {n.args[0] for n in walk_program(prog) if n.op == ProgramOp.CAST and n.dtype == dtypes.int64}
  assert all(load.dtype != dtypes.int64 for load in loads)
  assert loads <= widened


@needs_cc
def test_gather_beyond_16_bit_positions_matches_numpy() -> None:
  rng = np.random.default_rng(0)
  positions = np.append(rng.choice(70_000, 40, replace=False), 69_999)
  fn = sc.function(sc.arg("x", 70_000), name="far_gather")(lambda x: (sc.gather(x, positions) * 2.0).block())
  assert any(t.dtype == dtypes.int32 and max(t.attrs["values"]) > 65_535 for t in _tables(lower_function(fn)).values())
  x = rng.standard_normal(70_000)
  np.testing.assert_array_equal(np.asarray(fn(x)), 2.0 * x[positions])
