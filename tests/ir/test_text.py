"""``render_range_assembly``: the Range IR listing of a lowered function."""

from __future__ import annotations

from typing import Annotated
import os
import subprocess
import sys
import time
import tracemalloc
from collections.abc import Sequence

import numpy as np
import pytest

import scaly as sc
from scaly.ir.program import ProgramOp
from scaly.ir.range import AxisType, Compressed, Dense, RangeGraph, RangeNode, RangeOp, alu, const, index, param, range_, store, table
from scaly.ir.text import render_range_assembly
from scaly.ir.types import CanonicalPattern, TensorType, dtypes
from scaly.passes.range import lower_function

_PLACE = np.array([4, 0, *[4] * 8, 19, 15])
_READ = np.array([0, 4, 15])
_PATTERN = CanonicalPattern((3, 3), (0, 0, 1, 2, 2), (0, 2, 1, 0, 2))
_SPARSE = TensorType((3, 3), dtypes.float64, pattern=_PATTERN)


def _fused(v):
  s = sc.scatter(sc.const(np.zeros(20)), _PLACE, v, combine="add")
  return (2.0 * sc.gather(s, _READ)).block()


def _two_slices(x):
  s = x.sin()
  return s[:5], s[12:17]


_FUNCTIONS = {
  "slice_copy": lambda: sc.Function.build(lambda a: a[:, 9:18].block(), (Annotated[sc.Expr[np.ndarray], (7, 27), "a"],), name="slice_copy"),
  "bcast_mul": lambda: sc.Function.build(
    lambda a, b: (a * b).block(),
    (
      Annotated[sc.Expr[np.ndarray], (7, 9), "a"],
      Annotated[sc.Expr[np.ndarray], (7, 1), "b"],
    ),
    name="bcast_mul",
  ),
  "gather_scatter_fused": lambda: sc.Function.build(_fused, (Annotated[sc.Expr[np.ndarray], 12, "v"],), name="gather_scatter_fused"),
  "csr_to_csc": lambda: sc.Function.build(
    lambda x: (2.0 * x.sin().tanh()).block(),
    (Annotated[sc.AnyTensor, _SPARSE, "x", sc.CSR],),
    outputs=Annotated[sc.AnyTensor, _SPARSE, "y", sc.CSC],
    name="csr_to_csc",
  ),
  "two_slices": lambda: sc.Function.build(
    _two_slices,
    (Annotated[sc.Expr[np.ndarray], 30, "x"],),
    outputs=sc.Tup.of(Annotated[sc.Vector5d, "y"], Annotated[sc.Vector5d, "z"]),
    name="two_slices",
  ),
}


def _listing(name: str) -> str:
  seen: list[Sequence[RangeNode]] = []
  lower_function(_FUNCTIONS[name](), observe_range=lambda phase, stages: seen.append(stages))
  return render_range_assembly(seen[1], name=name)


def test_a_slice_copy_is_one_store_over_two_ranges() -> None:
  assert _listing("slice_copy") == (
    "range.func @slice_copy(%a: param<189xfloat64, input>, %slice_copy_2: param<63xfloat64, output>) {\n"
    "  %r0 = range.range dense<7> {axis=loop} : int64\n"
    "  %r1 = range.range dense<9> {axis=loop} : int64\n"
    "  %0 = range.store %slice_copy_2[range.add(range.mul(%r0, 9), %r1)] = "
    "range.index %a[range.add(range.add(range.mul(%r0, 27), %r1), 9)] over (%r0, %r1) : float64\n"
    "}"
  )


@pytest.mark.parametrize(
  ("name", "fragments"),
  [
    ("bcast_mul", ("%a: param<63xfloat64, input>, %b: param<7xfloat64, input>", "range.mul(range.index %a[", "over (%r0, %r1) : float64")),
    (
      "gather_scatter_fused",
      ("range.const dense<[", "range.range compressed<[ 0,  1, 10, 11]>(%r0) {axis=reduce}", "range.reduce add(0.0, ", "range.mul(2.0, %"),
    ),
    ("csr_to_csc", ("range.range slot<csc, pattern<3x3 nnz=5 digest=", "range.tanh(range.sin(range.index %x[")),
    ("two_slices", ("%t = range.param : param<10xfloat64, private>", "= range.store %t[", "= range.store %0[", "range.index %1[")),
  ],
)
def test_each_op_and_domain_prints(name: str, fragments: tuple[str, ...]) -> None:
  listing = _listing(name)
  assert listing.startswith(f"range.func @{name}(") and listing.endswith("\n}")
  for fragment in fragments:
    assert fragment in listing, f"{fragment!r} not in\n{listing}"


def test_a_value_is_never_named_like_a_buffer() -> None:
  r = range_(1, Dense(4))
  listing = render_range_assembly((store(param("y", 4, dtypes.float64, "output"), r, index(param("r0", 4, dtypes.float64, "input"), r), (r,)),))
  assert listing.splitlines()[1] == "  %r1 = range.range dense<4> {axis=loop} : int64"


def test_a_compressed_range_prints_its_inline_outer_position() -> None:
  row = range_(1, Dense(2))
  slot = range_(2, Compressed((0, 1, 3, 4)), row + 1)
  y = param("y", 4, dtypes.int64, "output")
  listing = render_range_assembly((store(y, slot, row, (row, slot)),))
  assert "range.range compressed<[0, 1, 3, 4]>(range.add(%r0, 1)) {axis=loop}" in listing


def _scheduled_store() -> tuple[RangeNode, RangeNode]:
  f64 = dtypes.float64
  r = RangeNode(RangeOp.RANGE, (), {"id": 1, "domain": Dense(16), "axis_type": AxisType.VECTOR, "vector_width": 4}, dtype=dtypes.int64)
  k = range_(2, Dense(8), axis_type=AxisType.REDUCE)
  a = param("a", 128, f64, "input")
  read = RangeNode(RangeOp.INDEX, (a, r * 8 + k), {"stage_read": 2}, dtype=f64)
  total = RangeNode(RangeOp.REDUCE, (const(0.0, f64), read, k), {"kind": "add", "ordered": False, "promoted": True, "batched": True}, dtype=f64)
  return a, RangeNode(RangeOp.STORE, (param("y", 16, f64, "output"), r, total, r), {"outer_reduction": True, "output_batch": 4}, dtype=f64)


def test_every_scheduling_attribute_prints() -> None:
  assert render_range_assembly((_scheduled_store()[1],)).splitlines()[1:-1] == [
    "  %r0 = range.range dense<16> {axis=vector, vector_width=4} : int64",
    "  %r1 = range.range dense<8> {axis=reduce} : int64",
    "  %0 = range.reduce add(0.0, range.index %a[range.add(range.mul(%r0, 8), %r1)] {stage_read=%r1}) over (%r1) {batched, ordered=false, promoted} : float64",
    "  %1 = range.store %y[%r0] = %0 over (%r0) {outer_reduction, output_batch=4} : float64",
  ]


def test_a_graph_signature_is_its_declared_buffers_in_order() -> None:
  a, stored = _scheduled_store()
  unused = param("b", 3, dtypes.float64, "input")
  listing = render_range_assembly(RangeGraph(inputs=(unused, a), outputs=(stored.args[0],), stores=(stored,)), name="g")
  assert listing.splitlines()[0] == "range.func @g(%b: param<3xfloat64, input>, %a: param<128xfloat64, input>, %y: param<16xfloat64, output>) {"


def test_a_mapped_call_prints_its_vector_width_and_a_reversed_scan_its_direction() -> None:
  body = sc.Function.build(lambda x: x.sin() * x, (Annotated[sc.Vector3d, "x"],), name="stage_body")
  mapped = sc.Function.build(lambda z: sc.vmap(body, 64)(z).block(), (Annotated[sc.Expr[np.ndarray], (64, 3), "z"],), name="mapped")
  step = sc.Function.build(
    lambda c, x: (c * x).sin(),
    (
      Annotated[sc.Vector3d, "c"],
      Annotated[sc.Scalar64, "x"],
    ),
    name="step_body",
  )
  scan = sc.Function.build(
    lambda c0, xs: sc.scan(step, c0, (xs,), length=64, reverse=True)[0],
    (
      Annotated[sc.Vector3d, "c0"],
      Annotated[sc.Expr[np.ndarray], 64, "xs"],
    ),
    name="reversed",
  )
  listings = []
  for fn in (mapped, scan):
    seen: dict[str, Sequence[RangeNode]] = {}
    lower_function(fn, vector_width=4, observe_range=seen.__setitem__)
    listings.append(render_range_assembly(seen["schedule"]))
  assert "over mapped<64> {axis=vector, vector_width=4} : float64" in listings[0]
  assert "{axis=carried} {reverse} : float64" in listings[1]


def test_a_carried_loop_body_prints_indented_under_it() -> None:
  step = sc.Function.build(
    lambda c, x: (c * x).sin(),
    (
      Annotated[sc.Vector3d, "c"],
      Annotated[sc.Scalar64, "x"],
    ),
    name="step_body",
  )
  fn = sc.Function.build(
    lambda c0, xs: sc.scan(step, c0, (xs,), length=64)[0],
    (
      Annotated[sc.Vector3d, "c0"],
      Annotated[sc.Expr[np.ndarray], 64, "xs"],
    ),
    name="carried",
  )
  seen: dict[str, Sequence[RangeNode]] = {}
  lower_function(fn, observe_range=seen.__setitem__)
  lines = render_range_assembly(seen["schedule"]).splitlines()
  loop = next(i for i, line in enumerate(lines) if "= range.carried_loop @loop(" in line)
  assert lines[loop].startswith("  %")
  assert lines[loop + 1] == "    range.func(%t_2: param<3xfloat64, input>, %t_3: param<1xfloat64, input>, %t_4: param<3xfloat64, output>) {"
  assert lines[loop + 2] == "      %0 = range.index %t_3[0] : float64"
  assert lines[loop + 6] == "    }"


def _chain(depth: int) -> tuple[RangeNode]:
  r = range_(1, Dense(4))
  value = index(param("x", 4, dtypes.float64, "input"), r)
  for _ in range(depth):
    value = alu(ProgramOp.SIN, value)
  return (store(param("y", 4, dtypes.float64, "output"), r, value, (r,)),)


def test_a_chain_deeper_than_the_recursion_limit_prints_in_memory_linear_in_its_length() -> None:
  stages = _chain(sys.getrecursionlimit())
  tracing = tracemalloc.is_tracing()
  tracemalloc.start()
  tracemalloc.reset_peak()
  try:
    before = tracemalloc.get_traced_memory()[0]
    listing = render_range_assembly(stages)
    peak = tracemalloc.get_traced_memory()[1] - before
  finally:
    if not tracing:
      tracemalloc.stop()
  assert listing.count("range.sin(") == sys.getrecursionlimit()
  assert peak < 100 * len(listing)


@pytest.mark.slow
def test_a_chain_prints_in_time_linear_in_its_depth() -> None:
  def seconds(depth: int, renders: int) -> float:
    stages = _chain(depth)
    times = []
    for _ in range(3):
      started = time.process_time()
      for _ in range(renders):
        render_range_assembly(stages)
      times.append(time.process_time() - started)
    return min(times)

  # Both sides print 320,000 nodes. CPU time leaves out the wait for a busy core. The ratio is 1 to 2 for linear
  # printing, garbage collection included, and over 10 when each node copies the whole text of its operand.
  assert seconds(320_000, renders=1) < 4 * seconds(5_000, renders=64)


def test_casts_constants_and_long_tables_print_whole() -> None:
  r = range_(1, Dense(4))
  f32 = dtypes.float32
  cast = alu(ProgramOp.CAST, index(param("x", 4, dtypes.float64, "input"), r), dtype=f32)
  value = alu(ProgramOp.SELECT, const(True, dtypes.bool_), cast, const(1.5, f32))
  listing = render_range_assembly((store(param("y", 4, f32, "output"), r, value, (r,)),))
  assert (
    listing.splitlines()[2]
    == "  %0 = range.store %y[%r0] = range.select(true, range.cast<float32>(range.index %x[%r0]), 1.5:float32) over (%r0) : float32"
  )
  tables = [np.arange(12), np.r_[0:5, 6, 5, 7:12]]
  reads = [render_range_assembly((store(param("y", 12, dtypes.int64, "output"), r, index(table(t), r), (r,)),)) for t in tables]
  assert reads[0] != reads[1]


def test_the_listing_is_the_same_in_every_process() -> None:
  script = "from tests.ir.test_text import _FUNCTIONS, _listing; print('\\n\\n'.join(_listing(name) for name in _FUNCTIONS))"
  root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
  runs = [
    subprocess.run(
      [sys.executable, "-c", script], cwd=root, env={**os.environ, "PYTHONHASHSEED": seed}, check=True, capture_output=True, text=True
    ).stdout
    for seed in ("0", "1")
  ]
  assert runs[0] == runs[1] == "\n\n".join(_listing(name) for name in _FUNCTIONS) + "\n"
