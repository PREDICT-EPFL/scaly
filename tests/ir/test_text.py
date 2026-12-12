"""``render_range_assembly``: the Range IR listing of a lowered function."""

from __future__ import annotations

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
from scaly.ir.range import Compressed, Dense, RangeNode, alu, const, index, param, range_, store, table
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
  "slice_copy": lambda: sc.function(sc.arg("a", (7, 27)), name="slice_copy")(lambda a: a[:, 9:18].block()),
  "bcast_mul": lambda: sc.function(sc.arg("a", (7, 9)), sc.arg("b", (7, 1)), name="bcast_mul")(lambda a, b: (a * b).block()),
  "gather_scatter_fused": lambda: sc.function(sc.arg("v", 12), name="gather_scatter_fused")(_fused),
  "csr_to_csc": lambda: sc.function(sc.arg("x", _SPARSE, layout="csr"), outputs=sc.arg("y", _SPARSE, layout="csc"), name="csr_to_csc")(
    lambda x: (2.0 * x.sin().tanh()).block()
  ),
  "two_slices": lambda: sc.function(sc.arg("x", 30), outputs=sc.group(sc.arg("y", 5), sc.arg("z", 5)), name="two_slices")(_two_slices),
}


def _listing(name: str) -> str:
  seen: list[Sequence[RangeNode]] = []
  lower_function(_FUNCTIONS[name](), observe_range=lambda phase, stages: seen.append(stages))
  return render_range_assembly(seen[0], name=name)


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
  def seconds(depth: int) -> float:
    stages = _chain(depth)
    times = []
    for _ in range(3):
      started = time.perf_counter()
      render_range_assembly(stages)
      times.append(time.perf_counter() - started)
    return min(times)

  assert seconds(160_000) < 20 * seconds(20_000)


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
