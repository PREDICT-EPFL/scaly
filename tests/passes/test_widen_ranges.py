"""Lane splitting preserves independent range provenance and bounds live scalar values."""

import pytest

from scaly.ir import program as p
from scaly.ir.program import ProgramNode, ProgramOp, RangeKind
from scaly.ir.program_spec import verify_program
from scaly.ir.types import dtypes
from scaly.ir.program import walk_program
from scaly.passes.program.widen_ranges import _peak_live, widen_ranges


def _program(count=9):
  x, y = (p.buffer(name, dtypes.float64, (count,)) for name in ("x", "y"))
  i = p.var("stage")
  rng = p.range_("stage", 0, count)
  rng = ProgramNode(rng.op, rng.args, {**rng.attrs, "mapped": True}, dtype=rng.dtype)
  return p.program([p.proc("mapped", [x, y], [p.for_(rng, [p.store(p.view(y, [i]), p.load(p.view(x, [i])))])])])


@pytest.mark.parametrize("lanes", ["auto", 1, 8])
def test_explicit_lane_range_and_clamped_stage(lanes):
  result = widen_ranges(_program(17), lanes=lanes)
  verify_program(result)
  ranges = [n for n in walk_program(result) if n.op == ProgramOp.RANGE]
  assert sum(n.attrs["kind"] == RangeKind.VECTOR for n in ranges) == 1
  assert any(n.op == ProgramOp.MINIMUM for n in walk_program(result))
  assert any(n.attrs.get("vector_count") == 17 for n in walk_program(result))


@pytest.mark.parametrize(("count", "cap"), [(2, 2), (3, 4), (5, 8)])
def test_lane_cap_does_not_exceed_rounded_trip_count(count, cap):
  result = widen_ranges(_program(count))
  verify_program(result)
  vector = next(n for n in walk_program(result) if n.op == ProgramOp.RANGE and n.attrs["kind"] == RangeKind.VECTOR)
  assert vector.attrs["lane_caps"] == (cap,) * 4
  assert vector.attrs["lane_cap"] == cap


@pytest.mark.parametrize(
  ("table", "layout", "stride"),
  [(list(range(5, 14)), "contiguous", 1), (list(range(0, 27, 3)), "strided", 3), ([0, 3, 6, 9, 12, 15, 18, 21, 25], "gather", None)],
)
def test_lane_layout_of_a_table_indexed_read_follows_its_values(table, layout, stride):
  x, y = p.buffer("x", dtypes.float64, (30,)), p.buffer("y", dtypes.float64, (9,))
  indices = p.const_buffer("indices", dtypes.int64, (9,), table)
  i = p.var("stage")
  rng = p.range_("stage", 0, 9)
  rng = ProgramNode(rng.op, rng.args, {**rng.attrs, "mapped": True}, dtype=rng.dtype)
  read = p.load(p.view(x, [p.load(p.view(indices, [i]))]))
  prog = p.program([p.proc("table_read", [x, y], [indices, p.for_(rng, [p.store(p.view(y, [i]), read)])])])
  view = next(n for n in walk_program(widen_ranges(prog, lanes=2)) if n.op == ProgramOp.VIEW and n.attrs["buffer"] == "x")
  assert view.attrs["lane_layout"] == layout
  assert view.attrs.get("lane_stride") == stride


def test_empty_and_unit_ranges_stay_scalar():
  for count in (0, 1):
    prog = _program(count)
    assert widen_ranges(prog) is prog


def test_invalid_lane_option_rejected():
  with pytest.raises(ValueError, match="lanes"):
    widen_ranges(_program(), lanes=3)  # ty: ignore[invalid-argument-type]


def test_overlapping_contiguous_stores_are_not_independent():
  x = p.buffer("x", dtypes.float64, (10,))
  i = p.var("i")
  loop = p.for_(p.range_("i", 0, 9), [p.store(p.view(x, [i]), p.const_float(1)), p.store(p.view(x, [p.add(i, p.const_int(1))]), p.const_float(2))])
  prog = p.program([p.proc("overlap", [x], [loop])])
  assert widen_ranges(prog) is prog


def test_lanes_store_contiguously_across_short_rows():
  x = p.buffer("x", dtypes.float64, (189,))
  y = p.buffer("y", dtypes.float64, (63,))
  i, j = p.var("i"), p.var("j")
  source = p.add(p.mul(i, p.const_int(27)), p.add(j, p.const_int(9)))
  target = p.view(y, [p.add(p.mul(i, p.const_int(9)), j)])
  target = ProgramNode(target.op, target.args, {**target.attrs, "pack_rows": True}, dtype=target.dtype)
  store = p.store(target, p.load(p.view(x, [source])))
  loop = p.for_(p.range_("i", 0, 7, kind=RangeKind.GLOBAL), [p.for_(p.range_("j", 0, 9, kind=RangeKind.GLOBAL), [store])])
  result = widen_ranges(p.program([p.proc("slice_rows", [x, y], [loop])]), lanes=8)
  verify_program(result)
  (chunk,) = [n for n in walk_program(result) if n.attrs.get("vector_helper")]
  assert chunk.attrs["vector_count"] == 63
  (view,) = [n.args[0] for n in walk_program(chunk) if n.op == ProgramOp.STORE]
  assert view.attrs["lane_stride"] == 1


def test_mapped_broadcast_uses_one_loop_over_its_rows():
  x = p.buffer("x", dtypes.float64, (256,))
  y = p.buffer("y", dtypes.float64, (8 * 512,))
  stage, row, col = p.var("stage"), p.var("row"), p.var("col")
  index = p.add(p.mul(row, p.const_int(256)), col)
  target = p.view(y, [p.add(p.mul(stage, p.const_int(512)), index)])
  target = ProgramNode(target.op, target.args, {**target.attrs, "pack_rows": True}, dtype=target.dtype)
  store = p.store(target, p.load(p.view(x, [col])))
  broadcast = p.for_(p.range_("row", 0, 2, kind=RangeKind.GLOBAL), [p.for_(p.range_("col", 0, 256, kind=RangeKind.GLOBAL), [store])])
  stages = p.range_("stage", 0, 8, kind=RangeKind.GLOBAL)
  stages = ProgramNode(stages.op, stages.args, {**stages.attrs, "mapped": True}, dtype=stages.dtype)
  prog = p.program([p.proc("broadcast", [x, y], [p.for_(stages, [broadcast])])])

  result = widen_ranges(prog)
  verify_program(result)
  (vector,) = [n for n in walk_program(result) if n.op == ProgramOp.FOR and n.args[0].attrs["kind"] == RangeKind.VECTOR]
  _, body = vector.args
  assert body.args[0].args == (p.const_int(0), p.const_int(512), p.const_int(1))
  assert body.args[1].op == ProgramOp.STORE


@pytest.mark.parametrize("count", [2, 9])
def test_register_cap_uses_peak_live_values(count):
  proc = _program(count).args[0]
  x, y, loop = proc.args
  declarations = [p.assign(f"v{i}", p.load(p.view(x, [p.const_int(0)])), declare=True) for i in range(300)]
  value = p.var("v0", dtypes.float64)
  for i in range(1, 300):
    value = p.add(value, p.var(f"v{i}", dtypes.float64))
  body = [*declarations, p.store(p.view(y, [p.var("stage")]), value)]
  prog = p.program([p.proc("pressure", [x, y], [p.for_(loop.args[0], body)])])
  result = widen_ranges(prog)
  vector = next(n for n in walk_program(result) if n.op == ProgramOp.RANGE and n.attrs["kind"] == RangeKind.VECTOR)
  assert vector.attrs["peak_live"] == 300
  assert vector.attrs["lane_caps"] == (1, 1, 1, 2)


def test_integer_value_loops_stay_scalar():
  x, y = (p.buffer(name, dtypes.int64, (9,)) for name in ("x", "y"))
  i = p.var("i")
  loop = p.for_(p.range_("i", 0, 9), [p.store(p.view(y, [i]), p.add(p.load(p.view(x, [i])), p.const_int(1)))])
  prog = p.program([p.proc("integer_values", [x, y], [loop])])
  assert widen_ranges(prog) is prog


def test_reduction_does_not_stage_an_aliased_accumulator():
  y = p.buffer("y", dtypes.float64, (1,))
  alias = ProgramNode(ProgramOp.BUFFER, (), {**y.attrs, "name": "alias", "alias_of": "y", "alias_offset": 0}, dtype=y.dtype)
  target = p.view(y, [p.const_int(0)])
  rhs = p.add(p.load(target), p.load(p.view(alias, [p.const_int(0)])))
  loop = p.for_(p.range_("i", 0, 9, kind=RangeKind.REDUCE), [p.store(target, rhs)])
  prog = p.program([p.proc("aliased_sum", [y], [alias, loop])])
  assert widen_ranges(prog) is prog


@pytest.mark.parametrize("case", ["ordered", "declare", "self_dependency", "not_reduction"])
def test_scalar_accumulator_is_staged_only_for_an_ordered_update(case):
  x, y = p.buffer("x", dtypes.float64, (19,)), p.buffer("y", dtypes.float64, (1,))
  acc = p.var("acc", dtypes.float64)
  term = p.load(p.view(x, [p.var("i")]))
  if case == "self_dependency":
    term = p.mul(acc, term)
  update = p.assign("acc", p.add(acc, term), declare=case == "declare")
  rng = p.range_("i", 0, 19, kind=RangeKind.GLOBAL if case == "not_reduction" else RangeKind.REDUCE)
  body = [p.assign("acc", p.const_float(0), declare=True), p.for_(rng, [update]), p.store(p.view(y, [p.const_int(0)]), acc)]
  result = widen_ranges(p.program([p.proc("ordered", [x, y], body)]), lanes=4)
  verify_program(result)
  updates = [n for n in walk_program(result) if n.attrs.get("ordered_reduction")]
  assert bool(updates) == (case == "ordered")
  assert bool([n for n in walk_program(result) if "vector_helper" in n.attrs]) == (case == "ordered")


def test_store_schedule_reduces_live_values_without_reordering_memory():
  from scaly.passes.program.widen_ranges import _interleave_stores

  x, y = p.buffer("x", dtypes.float64, (1,)), p.buffer("y", dtypes.float64, (20,))
  base = p.var("base", dtypes.float64)
  body = [p.assign("base", p.load(p.view(x, [p.const_int(0)])), declare=True)]
  body += [p.assign(f"v{i}", p.add(base, p.const_float(i)), declare=True) for i in range(20)]
  body += [p.store(p.view(y, [p.const_int(i)]), p.var(f"v{i}", dtypes.float64)) for i in range(20)]
  scheduled = _interleave_stores(body, {})
  assert _peak_live(body) == 21
  assert _peak_live(scheduled) == 2
  assert [n for n in scheduled if n.op == ProgramOp.STORE] == body[-20:]
  assert scheduled[0] is body[0]


def test_store_schedule_refuses_alias_reads_and_mutable_scalars():
  from scaly.passes.program.widen_ranges import _interleave_stores

  x = p.buffer("x", dtypes.float64, (1,))
  y = p.buffer("alias", dtypes.float64, (1,))
  assignment = p.assign("v", p.load(p.view(x, [p.const_int(0)])), declare=True)
  store = p.store(p.view(y, [p.const_int(0)]), p.var("v", dtypes.float64))
  body = [assignment, store]
  assert _interleave_stores(body, {"alias": "x"}) is body
  mutable = [p.assign("v", p.const_float(1)), store]
  assert _interleave_stores(mutable, {}) is mutable


def test_scheduled_index_is_not_an_independent_contiguous_output():
  y = p.buffer("y", dtypes.float64, (2,))
  i = p.var("i")
  offset = p.assign("offset", p.mul(p.div(i, p.const_int(2)), p.const_int(-2)), declare=True)
  store = p.store(p.view(y, [p.add(p.var("offset"), i)]), p.const_float(1))
  prog = p.program([p.proc("noninjective", [y], [p.for_(p.range_("i", 0, 8), [offset, store])])])
  assert widen_ranges(prog) is prog


def test_local_alias_of_external_buffer_stays_scalar():
  x, y = p.buffer("x", dtypes.float64, (9,)), p.buffer("y", dtypes.float64, (9,))
  alias = ProgramNode(ProgramOp.BUFFER, (), {**x.attrs, "name": "local_alias", "alias_of": "x", "alias_offset": 0}, dtype=x.dtype)
  i = p.var("stage")
  rng = p.range_("stage", 0, 9)
  rng = ProgramNode(rng.op, rng.args, {**rng.attrs, "mapped": True}, dtype=rng.dtype)
  prog = p.program([p.proc("external_alias", [x, y], [p.for_(rng, [alias, p.store(p.view(y, [i]), p.load(p.view(alias, [i])))])])])
  assert widen_ranges(prog, lanes=4) is prog


def test_callee_inlined_into_its_map_is_not_emitted():
  a, b = (p.buffer(name, dtypes.float64, (1,)) for name in ("a", "b"))
  zero = p.const_int(0)
  square = p.proc("square", [a, b], [p.store(p.view(b, [zero]), p.mul(p.load(p.view(a, [zero])), p.load(p.view(a, [zero]))))])
  x, y = (p.buffer(name, dtypes.float64, (9,)) for name in ("x", "y"))
  i = p.var("stage")
  rng = p.range_("stage", 0, 9)
  rng = ProgramNode(rng.op, rng.args, {**rng.attrs, "mapped": True}, dtype=rng.dtype)
  mapped = p.proc("mapped", [x, y], [p.for_(rng, [p.call("square", [p.view(x, [i]), p.view(y, [i])])])])
  result = widen_ranges(p.program([square, mapped]), lanes=2)
  verify_program(result)
  assert not any(n.op == ProgramOp.CALL for n in walk_program(result))
  assert [proc.attrs["name"] for proc in result.args] == ["mapped"]
