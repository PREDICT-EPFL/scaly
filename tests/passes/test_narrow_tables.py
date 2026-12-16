"""Constant index tables are stored at the width their entries need and read back as int64."""

from __future__ import annotations

from typing import Annotated

import numpy as np

import scaly as sc
from scaly.function.concrete import ConcreteFunction
from scaly.ir.expr import Expr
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
  fn = sc.Function.build(lambda x: (sc.gather(x, positions) * 2.0).block(), (Annotated[sc.Expr[np.ndarray], 70_000, "x"],), name="far_gather")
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


@needs_cc
def test_table_passed_to_a_call_keeps_its_dtype() -> None:
  table = np.array([3, 1, 2, 0, 5, 7, 6, 4, 9, 8, 11, 10, 12, 15, 14, 13, 16, 19, 18, 17])
  x, z, w = Expr.sym("x", (20,)), Expr.sym("z", (20,), dtype="int64"), Expr.sym("w", (20,))
  child = ConcreteFunction._from_exprs("typed_child", [z, w], [(sc.gather(w, z) * z.cast("float64")).sin()], ["z", "w"], ["y"])
  fn = ConcreteFunction._from_exprs("typed_parent", [x], [child(Expr.const(table), x) + sc.gather(x, Expr.const(table))], ["x"], ["y"])
  prog = lower_function(fn)
  called = {a.attrs["buffer"] if a.op == ProgramOp.VIEW else a.attrs["name"] for n in walk_program(prog) if n.op == ProgramOp.CALL for a in n.args}
  assert any(t.dtype == dtypes.int64 for name, t in _tables(prog).items() if name in called)
  x_value = np.linspace(-1.0, 1.0, 20)
  np.testing.assert_allclose(np.asarray(fn(x_value)), np.sin(x_value[table] * table) + x_value[table], rtol=1e-15)
