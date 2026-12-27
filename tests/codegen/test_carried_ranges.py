"""Carried recurrences and early-exit trip counts agree with a NumPy loop after every pass."""

from typing import Annotated
import ctypes
import re
import subprocess

import numpy as np
import pytest

import scaly as sc
from scaly.codegen.c import _includes, _render_raw_callee
from scaly.ir import program as p
from scaly.ir.program import ProgramOp, walk_program
from scaly.ir.program_spec import verify_program
from scaly.ir.types import dtypes
from scaly.function.sugar import _loop
from scaly.passes.range import lower_function
from tests.compilers import c_compiler


@pytest.mark.parametrize("outer_exit", [False, True])
def test_nested_exit_variable_shadows_the_outer_loop_index(tmp_path, outer_exit):
  flags = p.buffer("flags", dtypes.bool_, (4,))
  count = p.buffer("count", dtypes.int64, (3,))
  inner = p.for_(p.range_("i", 0, 4, carried=True), [p.break_if(p.load(p.view(flags, [p.var("i")])))], exit_var=True)
  outer = p.for_(
    p.range_("i", 0, 3, carried=outer_exit),
    [p.assign("outer_i", p.var("i"), declare=True), p.block(inner), p.store(p.view(count, [p.var("outer_i")]), p.var("i"))],
    exit_var=outer_exit,
  )
  proc = p.proc("shadow", [flags, count], [outer])
  prog = p.program([proc])
  verify_program(prog)
  source = "\n".join([*_includes(dialect="c", prog=prog), *_render_raw_callee(proc, dialect="c")])
  path, library = tmp_path / "shadow.c", tmp_path / "shadow.so"
  path.write_text(source + "\nvoid run(uint8_t *flags, int64_t *count) { shadow_raw(flags, count); }\n")
  subprocess.run([*c_compiler(), "-shared", "-fPIC", "-std=c99", str(path), "-o", str(library)], check=True, capture_output=True)
  run = ctypes.CDLL(str(library)).run
  run.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_int64)]
  values = np.array([0, 0, 1, 0], dtype=np.uint8)
  result = np.full(3, -1, dtype=np.int64)
  run(values.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), result.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)))
  expected = np.empty_like(result)
  for outer_i in range(3):
    i = 0
    while i < len(values) and not values[i]:
      i += 1
    expected[outer_i] = i
  np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("dialect,lanes,reciprocal", [("c", 1, False), ("gnu", 2, True)])
@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("length,stop_at", [(0, 0), (1, 1), (6, 3), (6, 6)])
def test_carried_recurrence_and_trip_count_match_numpy(tmp_path, dialect, lanes, reciprocal, dynamic, length, stop_at):
  flags_type = sc.TensorType((max(1, length),), dtypes.bool_)
  index_type = sc.TensorType((), dtypes.int64)

  @sc.function
  def step(c: sc.Scalar64, i: Annotated[sc.Expr[np.ndarray], index_type], flags: Annotated[sc.Expr[np.ndarray], flags_type]):
    return c / 2 + 1

  @sc.function
  def more(c: sc.Scalar64, i: Annotated[sc.Expr[np.ndarray], index_type], flags: Annotated[sc.Expr[np.ndarray], flags_type]):
    return ~sc.gather(flags, i)

  @sc.function
  def recurrence(
    flags: Annotated[sc.Expr[np.ndarray], flags_type], trip: Annotated[sc.Expr[np.ndarray], index_type]
  ) -> sc.Tup[Annotated[sc.AnyTensor, "out"], Annotated[sc.AnyTensor, "count"]]:
    out, _, count = _loop(step, more, sc.const(0.0), (sc.broadcast(flags),), length, trip if dynamic else None, True, False, "scan")
    return sc.tup(out, count)

  loops = dynamic or length > 0  # a loop known to take no step is not written

  def observe(_name, stage):
    verify_program(stage)
    kept = [n for n in walk_program(stage) if n.op == ProgramOp.FOR and n.args[0].attrs.get("carried")]
    if not loops:
      assert not kept
      return
    assert len(kept) == 1 and kept[0].attrs["exit_var"] is True
    assert any(n.op == ProgramOp.BREAK_IF for n in walk_program(kept[0]))

  prog = lower_function(recurrence, observe=observe, vector_width=lanes, reciprocal=reciprocal)
  source = "\n".join([*_includes(dialect=dialect, prog=prog), *_render_raw_callee(prog.args[0], dialect=dialect)])
  if loops:
    assert re.search(r"long long (\w+) = 0;\n  for \(\1 = 0;", source)
    assert re.search(r"if \(.*\) break;", source)
  path, library = tmp_path / "recurrence.c", tmp_path / "recurrence.so"
  path.write_text(source + "\nvoid run(uint8_t *flags, int64_t *trip, double *out, int64_t *count) { recurrence_raw(flags, trip, out, count); }\n")
  subprocess.run(
    [*c_compiler(), "-shared", "-fPIC", "-std=c99", "-O2", "-Werror=incompatible-pointer-types", str(path), "-lm", "-o", str(library)],
    check=True,
    capture_output=True,
  )
  run = ctypes.CDLL(str(library)).run
  run.argtypes = [
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.POINTER(ctypes.c_int64),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_int64),
  ]
  values = (np.arange(max(1, length)) >= stop_at).astype(np.uint8)
  result, trips = ctypes.c_double(-1), ctypes.c_int64(-1)
  run(values.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), ctypes.byref(ctypes.c_int64(length)), ctypes.byref(result), ctypes.byref(trips))
  expected, n = np.float64(0), 0
  for i in range(length):
    if values[i]:
      break
    expected = expected * 0.5 + 1
    n += 1
  assert result.value == expected and trips.value == n
