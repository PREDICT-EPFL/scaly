"""Generated lane helpers compile in GNU and scalar C and preserve numerical results."""

import ctypes
import platform
import re
import subprocess

import numpy as np
import pytest

import scaly as sc
from scaly.codegen.aot import render_c_module
from scaly.codegen.c import _includes, _render_raw_callee
from scaly.ir import program as p
from scaly.ir.program import ProgramNode, ProgramOp, RangeKind, walk_program
from scaly.ir.types import dtypes
from scaly.utils.names import NameScope
from scaly.passes.program.fold_tiles import fold_tiles
from scaly.passes.program.pack_workspace import pack_workspace
from scaly.passes.program.coalesce_stores import coalesce_stores
from scaly.passes.program.widen_ranges import widen_ranges
from tests.compilers import c_compiler, named_compiler

_NATIVE = "-mcpu=native" if platform.machine().lower() in ("arm64", "aarch64") else "-march=native"
_GLIBC_X86 = platform.libc_ver()[0] == "glibc" and platform.machine().lower() in ("x86_64", "amd64")


def _compile(prog, tmp_path, *, dialect="gnu", compiler=None, vector_libm="none", defines=()):
  source = "\n".join(
    [*_includes(dialect=dialect, prog=prog, vector_libm=vector_libm), *_render_raw_callee(prog.args[0], dialect=dialect, vector_libm=vector_libm)]
  )
  layout = dict(prog.args[0].attrs.get("workspace_layout", ()))
  workspace = layout.get(dtypes.float64, 0)
  tail = f"static double w[{workspace}]; kernel_raw(x, y, w);" if workspace else "kernel_raw(x, y);"
  source += f"\nvoid run(double *x, double *y) {{ {tail} }}\n"
  return _compile_source(source, tmp_path, dialect=dialect, compiler=compiler, defines=defines)


def _compile_source(source, tmp_path, *, dialect="gnu", compiler=None, defines=()):
  path = tmp_path / "kernel.c"
  path.write_text(source)
  library = tmp_path / "kernel.so"
  subprocess.run(
    [
      *(compiler or c_compiler()),
      "-shared",
      "-fPIC",
      "-O3",
      _NATIVE,
      "-fno-math-errno",
      "-std=c99",
      *(["-pedantic-errors"] if dialect == "c" else []),
      *defines,
      str(path),
      "-lm",
      "-o",
      str(library),
    ],
    check=True,
    capture_output=True,
  )
  handle = ctypes.CDLL(str(library))
  function = handle.run
  function.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
  return function, source


def _program(count=11):
  x = p.buffer("x", dtypes.float64, (count * 2,))
  y = p.buffer("y", dtypes.float64, (count * 3,))
  i = p.var("stage")
  value = p.load(p.view(x, [p.mul(i, p.const_int(2))]))
  rng = p.range_("stage", 0, count)
  rng = ProgramNode(rng.op, rng.args, {**rng.attrs, "mapped": True}, dtype=rng.dtype)
  sin = ProgramNode(ProgramOp.SIN, (value,), dtype=dtypes.float64)
  rhs = p.add(p.mul(sin, value), p.const_float(0.125))
  return p.program([p.proc("kernel", [x, y], [p.for_(rng, [p.store(p.view(y, [p.mul(i, p.const_int(3))]), rhs)])])])


def _evaluate(function, x, count):
  y = np.full(count * 3 + 4, 8765.0, dtype=np.float64)
  function(x.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), y.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
  return y


@pytest.mark.slow
@pytest.mark.parametrize("compiler", ["gcc", "clang", "zig"])
@pytest.mark.parametrize("dialect", ["gnu", "c"])
@pytest.mark.parametrize("lanes", [1, 2, 4, 8])
@pytest.mark.parametrize("count", [2, 3, 5, 11, 17])
def test_widths_match_scalar_bytes(tmp_path, compiler, dialect, lanes, count):
  command = named_compiler(compiler)
  baseline = tmp_path / "baseline"
  baseline.mkdir()
  scalar, _ = _compile(_program(count), baseline, compiler=command)
  vector, source = _compile(widen_ranges(_program(count), lanes=lanes), tmp_path, dialect=dialect, compiler=command)
  x = np.linspace(-2, 3, count * 2)
  assert _evaluate(vector, x, count).tobytes() == _evaluate(scalar, x, count).tobytes()
  assert source.count("void lanes_1(") == (count >= 2 * lanes)
  if dialect == "c":
    assert "__attribute__" not in source


@pytest.mark.parametrize("dialect", ["gnu", "c"])
@pytest.mark.parametrize("lanes", [2, 4, 8])
def test_fixed_lanes_keep_short_loops_scalar_and_share_one_vector_type(tmp_path, dialect, lanes):
  counts = (3, 2 * lanes - 1, 2 * lanes, 2 * lanes + 5)
  x, y = p.buffer("x", dtypes.float64, (sum(counts),)), p.buffer("y", dtypes.float64, (sum(counts),))
  loops = []
  for part, count in enumerate(counts):
    i, start = p.var(f"i{part}"), p.const_int(sum(counts[:part]))
    value = p.load(p.view(x, [p.add(start, i)]))
    rng = p.range_(f"i{part}", 0, count)
    rng = ProgramNode(rng.op, rng.args, {**rng.attrs, "mapped": True}, dtype=rng.dtype)
    rhs = p.add(p.mul(ProgramNode(ProgramOp.SIN, (value,), dtype=dtypes.float64), value), p.const_float(0.125))
    loops.append(p.for_(rng, [p.store(p.view(y, [p.add(start, i)]), rhs)]))
  prog = p.program([p.proc("kernel", [x, y], loops)])
  baseline = tmp_path / "baseline"
  baseline.mkdir()
  scalar, _ = _compile(prog, baseline)
  vector, source = _compile(widen_ranges(prog, lanes=lanes), tmp_path, dialect=dialect)
  assert len(re.findall(r"void lanes_\d+\(", source)) == sum(count >= 2 * lanes for count in counts)
  assert source.count("#define SCALY_WIDTH_") == 1
  assert len(re.findall(r"^typedef double \w+ __attribute__\(\(vector_size\(8 \*", source, re.M)) == (dialect == "gnu")
  values = np.linspace(-2, 3, sum(counts))
  assert _evaluate(vector, values, sum(counts)).tobytes() == _evaluate(scalar, values, sum(counts)).tobytes()


@pytest.mark.parametrize("lanes", [1, 2, 4, 8])
def test_auto_width_override_and_tail(tmp_path, lanes):
  function, _ = _compile(widen_ranges(_program(), lanes="auto"), tmp_path, defines=[f"-DSCALY_LANES={lanes}"])
  x = np.linspace(-2, 3, 22)
  result = _evaluate(function, x, 11)
  np.testing.assert_allclose(result[:33:3], np.sin(x[::2]) * x[::2] + 0.125, atol=1e-15)
  assert np.all(result[33:] == 8765)


@pytest.mark.parametrize("values", [[2.0, 3.0] * 4, [0.0, -0.0] * 4])
def test_compiled_tiles_preserve_dynamic_values_and_zero_sign(tmp_path, values):
  x = p.buffer("x", dtypes.float64, (8,))
  y = p.buffer("y", dtypes.float64, (8,))
  table = p.const_buffer("tile", dtypes.float64, (8,), values)
  i = p.var("i")
  prog = p.program([p.proc("kernel", [x, y], [table, p.for_(p.range_("i", 0, 8), [p.store(p.view(y, [i]), p.load(p.view(table, [i])))])])])
  function, _ = _compile(fold_tiles(prog), tmp_path)
  output = _evaluate(function, np.zeros(8), 8)[:8]
  assert output.tobytes() == np.asarray(values, dtype=np.float64).tobytes()


def _nested_program(count=7, size=3):
  x = p.buffer("x", dtypes.float64, (count * size,))
  y = p.buffer("y", dtypes.float64, (count,))
  a, b = p.buffer("a", dtypes.float64, (size,)), p.buffer("b", dtypes.float64, (1,))
  scratch = p.buffer("scratch", dtypes.float64, (size,), address_space="private")
  j = p.var("j")
  acc = p.var("acc", dtypes.float64)
  stores = p.for_(p.range_("j", 0, size), [p.store(p.view(scratch, [j]), p.mul(p.load(p.view(a, [j])), p.const_float(2)))])
  reduction = p.for_(p.range_("j", 0, size), [p.assign("acc", p.add(acc, p.load(p.view(scratch, [j]))))])
  callee = p.proc(
    "inner", [a, b], [scratch, stores, p.assign("acc", p.const_float(0), declare=True), reduction, p.store(p.view(b, [p.const_int(0)]), acc)]
  )
  rng = p.range_("stage", 0, count)
  rng = ProgramNode(rng.op, rng.args, {**rng.attrs, "mapped": True}, dtype=rng.dtype)
  stage = p.var("stage")
  call = ProgramNode(
    ProgramOp.CALL,
    (p.view(x, [p.mul(stage, p.const_int(size))]), p.view(y, [stage])),
    {"callee": "inner", "n_in": 1, "n_out": 1},
    dtype=dtypes.float64,
  )
  return p.program([callee, p.proc("kernel", [x, y], [p.for_(rng, [call])])])


@pytest.mark.parametrize("dialect", ["gnu", "c"])
@pytest.mark.parametrize("lanes", [2, 4, 8])
def test_mapped_nested_reduction_keeps_each_lane_order(tmp_path, dialect, lanes):
  widened = widen_ranges(_nested_program(count=17), lanes=lanes)
  function, source = _compile(p.program([widened.args[-1]]), tmp_path, dialect=dialect)
  x = np.linspace(-1, 2, 51)
  actual = _evaluate(function, x, 17)[:17]
  expected = np.asarray([sum(row * 2) for row in x.reshape(17, 3)])
  assert actual.tobytes() == expected.tobytes()
  assert f"scratch[{3 * lanes}]" in source


@pytest.mark.parametrize("dialect", ["gnu", "c"])
@pytest.mark.parametrize("lanes", [2, 4])
@pytest.mark.parametrize("inout", [False, True], ids=["output", "inout_alias"])
def test_mapped_call_reads_writes_through_aliased_argument(tmp_path, dialect, lanes, inout):
  count = 9
  x, y = (p.buffer(name, dtypes.float64, (2 * count,)) for name in ("x", "y"))
  scratch = p.buffer("scratch", dtypes.float64, (2 * count,), address_space="private")
  read = p.buffer("read", dtypes.float64, (2,))
  result = p.buffer("result", dtypes.float64, (2,))
  updated = p.buffer("updated", dtypes.float64, (2,), intent="inout" if inout else None)
  zero = p.const_int(0)
  value = p.load(p.view(read, [zero]))
  write = p.store(p.view(updated, [zero]), p.const_float(7))
  loop = p.for_(p.range_("j", 0, 2), [p.store(p.view(result, [p.var("j")]), value)])
  callee = p.proc("inner", [read, updated, result], [write, loop])
  callee = ProgramNode(callee.op, callee.args, {**callee.attrs, "input_count": 2 if inout else 1}, dtype=callee.dtype)
  offset = p.mul(p.var("stage"), p.const_int(2))
  mapped_body = [scratch]
  backing = scratch
  if inout:
    backing = ProgramNode(ProgramOp.BUFFER, (), {**scratch.attrs, "name": "alias", "alias_of": "scratch", "alias_offset": 0}, dtype=scratch.dtype)
    mapped_body.append(backing)
  for k in (offset, p.add(offset, p.const_int(1))):
    mapped_body.append(p.store(p.view(scratch, [k]), p.load(p.view(x, [k]))))
  call = ProgramNode(
    ProgramOp.CALL,
    (p.view(scratch, [offset]), p.view(backing, [offset]), p.view(y, [offset])),
    {"callee": "inner", "n_in": 2 if inout else 1, "n_out": 1 if inout else 2, "inout": (1,) if inout else ()},
    dtype=dtypes.float64,
  )
  rng = p.range_("stage", 0, count)
  rng = ProgramNode(rng.op, rng.args, {**rng.attrs, "mapped": True}, dtype=rng.dtype)
  prog = p.program([callee, p.proc("kernel", [x, y], [p.for_(rng, [*mapped_body, call])])])
  function, _ = _compile(widen_ranges(prog, lanes=lanes), tmp_path, dialect=dialect)
  values = np.arange(2 * count, dtype=np.float64)
  np.testing.assert_array_equal(_evaluate(function, values, 2 * count)[: 2 * count], np.full(2 * count, 7.0))


@pytest.mark.parametrize("dialect", ["gnu", "c"])
@pytest.mark.parametrize("lanes", [2, 4])
def test_mapped_call_stages_input_with_int32_view_index(tmp_path, dialect, lanes):
  count = 9
  x, y = (p.buffer(name, dtypes.float64, (2 * count,)) for name in ("x", "y"))
  a, b = (p.buffer(name, dtypes.float64, (2,)) for name in ("a", "b"))
  zero = ProgramNode(ProgramOp.CONST_INT, attrs={"value": 0}, dtype=dtypes.int32)
  two = ProgramNode(ProgramOp.CONST_INT, attrs={"value": 2}, dtype=dtypes.int32)
  value = p.load(p.view(a, [zero]))
  loop = p.for_(p.range_("j", 0, 2), [p.store(p.view(b, [p.var("j", dtypes.int32)]), value)])
  callee = p.proc("inner", [a, b], [loop])
  callee = ProgramNode(callee.op, callee.args, {**callee.attrs, "input_count": 1}, dtype=callee.dtype)
  offset = p.mul(p.var("stage", dtypes.int32), two)
  call = ProgramNode(ProgramOp.CALL, (p.view(x, [offset]), p.view(y, [offset])), {"callee": "inner", "n_in": 1, "n_out": 1}, dtype=dtypes.float64)
  rng = p.range_("stage", 0, count)
  rng = ProgramNode(rng.op, rng.args, {**rng.attrs, "mapped": True}, dtype=rng.dtype)
  prog = p.program([callee, p.proc("kernel", [x, y], [p.for_(rng, [call])])])
  function, _ = _compile(widen_ranges(prog, lanes=lanes), tmp_path, dialect=dialect)
  values = np.arange(2 * count, dtype=np.float64)
  np.testing.assert_array_equal(_evaluate(function, values, 2 * count)[: 2 * count], np.repeat(values[::2], 2))


@pytest.mark.parametrize("compiler", ["gcc", "clang", "zig"])
@pytest.mark.parametrize("lanes", [1, 2, 4, 8])
def test_glibc_vector_symbols_are_opt_in(tmp_path, lanes, compiler):
  if not _GLIBC_X86:
    pytest.skip("requires x86-64 glibc")
  command = named_compiler(compiler)
  macros = subprocess.run([*command, _NATIVE, "-dM", "-E", "-x", "c", "-"], input="", capture_output=True, text=True, check=True).stdout
  if lanes > 1 and {2: "__SSE2__", 4: "__AVX__", 8: "__AVX512F__"}[lanes] not in macros:
    pytest.skip("host does not support the selected libmvec width")
  off = tmp_path / "off"
  off.mkdir()
  _, _ = _compile(widen_ranges(_program(17), lanes=lanes), off, compiler=command)
  function, _ = _compile(widen_ranges(_program(17), lanes=lanes), tmp_path, vector_libm="glibc", compiler=command)
  off_symbols = subprocess.run(["nm", "-D", str(off / "kernel.so")], check=True, capture_output=True, text=True).stdout
  on_symbols = subprocess.run(["nm", "-D", str(tmp_path / "kernel.so")], check=True, capture_output=True, text=True).stdout
  assert "_ZGV" not in off_symbols
  assert ("_ZGV" in on_symbols) == (lanes > 1)
  x = np.linspace(-2, 3, 34)
  np.testing.assert_allclose(_evaluate(function, x, 17)[:51:3], np.sin(x[::2]) * x[::2] + 0.125, atol=1e-14)


@pytest.mark.parametrize("compiler", ["gcc", "clang", "zig"])
@pytest.mark.parametrize("lanes", [2, 4, 8])
@pytest.mark.parametrize("dialect", ["gnu", "c"])
def test_reduction_stages_loads_but_keeps_original_sum_order(tmp_path, compiler, lanes, dialect):
  command = named_compiler(compiler)
  x, y = p.buffer("x", dtypes.float64, (19,)), p.buffer("y", dtypes.float64, (1,))
  i = p.var("i")
  target = p.view(y, [p.const_int(0)])
  value = p.load(p.view(x, [i]))
  acc = p.var("acc", dtypes.float64)
  update = p.assign("acc", p.add(acc, p.mul(value, value)))
  loop = p.for_(p.range_("i", 0, 19, kind=p.RangeKind.REDUCE), [update])
  prog = p.program([p.proc("kernel", [x, y], [p.assign("acc", p.const_float(0), declare=True), loop, p.store(target, acc)])])
  baseline = tmp_path / "baseline"
  baseline.mkdir()
  scalar, _ = _compile(prog, baseline, compiler=command)
  vector, source = _compile(widen_ranges(prog, lanes=lanes), tmp_path, compiler=command, dialect=dialect)
  assert "lanes_1(" in source
  values = np.random.default_rng(17).normal(size=19)
  assert _evaluate(vector, values, 1).tobytes() == _evaluate(scalar, values, 1).tobytes()


@pytest.mark.parametrize("lanes", [1, 2, 4, 8])
def test_by_value_vector_types_are_not_under_aligned_aliases(lanes):
  # aarch64 GCC 13.1 and 14 to 16.1 crash on a by-value parameter whose type has both attributes.
  prog = widen_ranges(_program(17), lanes=lanes)
  source = "\n".join([*_includes(prog=prog), *_render_raw_callee(prog.args[0], dialect="gnu", vector_libm="glibc")])
  aliases = set(re.findall(r"typedef \w+ (\w+) __attribute__\(\(.*aligned.*may_alias", source))
  parameters = set(re.findall(r"[(,]\s*(?:const\s+)?(\w+)(?:\s+\w+)?\s*(?=[,)])", source))
  assert aliases - {"double2"}
  assert set(re.findall(r"typedef double (\w+) __attribute__\(\(vector_size\(8 \*", source)) & parameters
  assert not aliases & parameters


def test_helper_names_do_not_capture_user_names(tmp_path):
  x = p.buffer("n", dtypes.float64, (9,))
  y = p.buffer("l", dtypes.float64, (9,))
  i = p.var("i")
  rng = p.range_("i", 0, 9)
  rng = ProgramNode(rng.op, rng.args, {**rng.attrs, "mapped": True}, dtype=rng.dtype)
  scalar = p.var("l_2", dtypes.float64)
  body = [
    p.assign("l_2", p.const_float(2), declare=True),
    p.for_(rng, [p.store(p.view(y, [i]), p.mul(p.load(p.view(x, [i])), scalar))]),
  ]
  prog = p.program([p.proc("kernel", [x, y], body)])
  function, _ = _compile(widen_ranges(prog, lanes=4), tmp_path)
  values = np.arange(9, dtype=float)
  np.testing.assert_array_equal(_evaluate(function, values, 9)[:9], values * 2)


@pytest.mark.parametrize("dialect", ["gnu", "c"])
def test_minimum_maximum_and_negative_zero_broadcast(tmp_path, dialect):
  x, y = p.buffer("x", dtypes.float64, (9,)), p.buffer("y", dtypes.float64, (9,))
  i = p.var("i")
  rng = p.range_("i", 0, 9)
  rng = ProgramNode(rng.op, rng.args, {**rng.attrs, "mapped": True}, dtype=rng.dtype)
  zero = p.var("negative_zero", dtypes.float64)
  value = p.load(p.view(x, [i]))
  minimum = ProgramNode(ProgramOp.MINIMUM, (value, zero), dtype=dtypes.float64)
  maximum = ProgramNode(ProgramOp.MAXIMUM, (minimum, value), dtype=dtypes.float64)
  body = [p.assign("negative_zero", p.load(p.view(x, [p.const_int(0)])), declare=True), p.for_(rng, [p.store(p.view(y, [i]), maximum)])]
  prog = p.program([p.proc("kernel", [x, y], body)])
  baseline = tmp_path / "baseline"
  baseline.mkdir()
  scalar, _ = _compile(prog, baseline)
  vector, _ = _compile(widen_ranges(prog, lanes=4), tmp_path, dialect=dialect)
  values = np.asarray([-0.0, 0.0, 1.0, -1.0, np.inf, -np.inf, np.nan, 2.0, -2.0])
  assert _evaluate(vector, values, 9).tobytes() == _evaluate(scalar, values, 9).tobytes()


def test_glibc_wrong_instruction_set_fails_at_compile_time(tmp_path):
  if not _GLIBC_X86:
    pytest.skip("requires x86-64 glibc")
  # Haswell works with GCC, Clang and Zig; on AVX10 hosts GCC ignores -mno-avx512f after -march=native.
  with pytest.raises(subprocess.CalledProcessError) as error:
    _compile(widen_ranges(_program(17), lanes=8), tmp_path, vector_libm="glibc", defines=["-march=haswell"])
  assert b"requires __AVX512F__ and -lmvec" in error.value.stderr


@pytest.mark.parametrize("dialect", ["gnu", "c"])
def test_contiguous_output_axis_retains_inner_reduction(tmp_path, dialect):
  x, y = p.buffer("x", dtypes.float64, (27,)), p.buffer("y", dtypes.float64, (9,))
  i, j = p.var("i"), p.var("j")
  target = p.view(y, [i])
  value = p.load(p.view(x, [p.add(p.mul(j, p.const_int(9)), i)]))
  inner = p.for_(p.range_("j", 0, 3, kind=p.RangeKind.REDUCE), [p.store(target, p.add(p.load(target), value))])
  outer = p.for_(p.range_("i", 0, 9), [p.store(target, p.const_float(0)), inner])
  prog = p.program([p.proc("kernel", [x, y], [outer])])
  widened = widen_ranges(prog, lanes=4)
  function, source = _compile(widened, tmp_path, dialect=dialect)
  values = np.arange(27, dtype=float)
  np.testing.assert_array_equal(_evaluate(function, values, 9)[:9], values.reshape(3, 9).sum(axis=0))
  if dialect == "gnu":
    assert re.search(r"\*\(const \w+_vec_mem\*\)", source)


@pytest.mark.parametrize("dialect", ["gnu", "c"])
@pytest.mark.parametrize("lanes", [2, 4, 8])
def test_lane_scratch_is_packed_for_selected_capacity(tmp_path, dialect, lanes):
  prog = pack_workspace(widen_ranges(_nested_program(count=17, size=1100), lanes=lanes), frame_budget=0)
  main = prog.args[-1]
  assert main.attrs["workspace_layout"] == ((dtypes.float64, 1100 * lanes),)
  function, source = _compile(p.program([main]), tmp_path, dialect=dialect)
  values = np.arange(17 * 1100, dtype=np.float64)
  np.testing.assert_array_equal(_evaluate(function, values, 17)[:17], values.reshape(17, 1100).sum(axis=1) * 2)
  assert "double* s0 = SCALY_W_f64;" in source
  if dialect == "gnu":
    assert re.search(r"double \w+\[SCALY_WIDTH_\w+\];", source)


@pytest.mark.parametrize("dialect", ["gnu", "c"])
def test_paired_local_stores_keep_variable_major_layout(tmp_path, dialect):
  original = _nested_program(count=9)
  callee, main = original.args
  a, b, scratch, _stores, *rest = callee.args
  pair = p.store_pair(p.view(scratch, [p.const_int(0)]), *(p.mul(p.load(p.view(a, [p.const_int(i)])), p.const_float(2)) for i in (0, 1)))
  last = p.store(p.view(scratch, [p.const_int(2)]), p.mul(p.load(p.view(a, [p.const_int(2)])), p.const_float(2)))
  prog = p.program([p.proc("inner", [a, b], [scratch, pair, last, *rest]), main])
  widened = coalesce_stores(pack_workspace(widen_ranges(prog, lanes=4)))
  function, _ = _compile(p.program([widened.args[-1]]), tmp_path, dialect=dialect)
  values = np.arange(27, dtype=np.float64)
  np.testing.assert_array_equal(_evaluate(function, values, 9)[:9], values.reshape(9, 3).sum(axis=1) * 2)


@pytest.mark.parametrize("dialect", ["gnu", "c"])
@pytest.mark.parametrize("lanes", [2, 8])
def test_public_render_pipeline_keeps_ordered_reduction(tmp_path, dialect, lanes):
  import scaly as sc
  from scaly.codegen.aot import render_c_module

  @sc.function(sc.arg("x", 9), outputs=sc.arg("y", ()), name="kernel")
  def fun(x: sc.Expr) -> sc.Expr:
    return ((x + 1) ** 2).sum()

  module = render_c_module(fun, lanes=lanes, dialect=dialect, vector_libm="none")
  scalar_dir = tmp_path / "scalar"
  scalar_dir.mkdir()
  scalar_module = render_c_module(fun, lanes=1, vector_libm="none")
  scalar, _ = _compile(scalar_module.program, scalar_dir)
  vector, _ = _compile(module.program, tmp_path, dialect=dialect)
  values = np.asarray([1.0, -0.5, -0.25, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
  assert _evaluate(vector, values, 1).tobytes() == _evaluate(scalar, values, 1).tobytes()


@pytest.mark.parametrize("dialect", ["gnu", "c"])
def test_store_schedule_preserves_compiled_values(tmp_path, dialect):
  x, y = p.buffer("x", dtypes.float64, (17,)), p.buffer("y", dtypes.float64, (340,))
  i = p.var("i")
  base = p.var("base", dtypes.float64)
  body = [p.assign("base", p.load(p.view(x, [i])), declare=True)]
  body += [p.assign(f"value{j}", p.add(p.mul(base, p.const_float(j)), p.const_float(0.25)), declare=True) for j in range(20)]
  body += [p.store(p.view(y, [p.add(p.mul(i, p.const_int(20)), p.const_int(j))]), p.var(f"value{j}", dtypes.float64)) for j in range(20)]
  rng = p.range_("i", 0, 17)
  rng = ProgramNode(rng.op, rng.args, {**rng.attrs, "mapped": True}, dtype=rng.dtype)
  prog = p.program([p.proc("kernel", [x, y], [p.for_(rng, body)])])
  baseline = tmp_path / "baseline"
  baseline.mkdir()
  scalar, _ = _compile(prog, baseline)
  vector, source = _compile(widen_ranges(prog, lanes=8), tmp_path, dialect=dialect)
  assert "void lanes_1(" in source
  values = np.random.default_rng(194).normal(size=17)
  assert _evaluate(vector, values, 114).tobytes() == _evaluate(scalar, values, 114).tobytes()


@pytest.mark.parametrize("lanes", [2, 4, 8])
def test_scheduled_nonaffine_index_uses_gather(tmp_path, lanes):
  x, y = p.buffer("x", dtypes.float64, (41,)), p.buffer("y", dtypes.float64, (17,))
  i = p.var("i")
  offset = p.assign("offset", p.mul(p.div(i, p.const_int(2)), p.const_int(3)), declare=True)
  index = p.add(p.var("offset"), i)
  store = p.store(p.view(y, [i]), p.load(p.view(x, [index])))
  prog = p.program([p.proc("kernel", [x, y], [p.for_(p.range_("i", 0, 17), [offset, store])])])
  function, source = _compile(widen_ranges(prog, lanes=lanes), tmp_path)
  assert "void lanes_1(" in source
  values = np.arange(41, dtype=np.float64)
  expected = values[(np.arange(17) // 2) * 3 + np.arange(17)]
  np.testing.assert_array_equal(_evaluate(function, values, 17)[:17], expected)


def _compile_module(module, tmp_path, dialect, *, defines=()):
  source = (
    module.body
    + f"\nvoid run(double *x, double *y) {{ const void *arg[] = {{x}}; void *res[] = {{y}}; static {module.fun.name}_workspace_t w; "
    + f"{module.fun.name}_abi(arg, res, &w); }}\n"
  )
  return _compile_source(source, tmp_path, dialect=dialect, defines=defines)


def _mapped_matvec(weights, batch, variant):
  rows, terms = weights.shape

  @sc.function(sc.arg("x", terms), outputs=sc.arg("y", rows))
  def layer(x: sc.Expr) -> sc.Expr:
    y = sc.const(weights) @ x
    if variant == "bias":
      y = y + sc.const(np.arange(rows, dtype=np.float64))
    if variant == "tanh":
      y = y.tanh()
    return y.block()

  shape = (terms,) if variant == "broadcast" else (batch, terms)

  @sc.function(sc.arg("X", shape), outputs=sc.arg("Y", (batch, rows)))
  def mapped(X: sc.Expr) -> sc.Expr:
    return sc.vmap(layer, batch)(sc.broadcast(X) if variant == "broadcast" else X)

  return mapped


@pytest.mark.parametrize("lanes", [4, "auto"])
@pytest.mark.parametrize("variant", ["plain", "bias", "tanh", "broadcast"])
def test_mapped_matvec_widens_the_batch_under_the_ordered_reduction(lanes, variant):
  weights = np.random.default_rng(0).normal(size=(12, 512))
  module = render_c_module(_mapped_matvec(weights, 64, variant), lanes=lanes)
  proc = module.program.args[-1]
  nodes = list(walk_program(proc))
  assert not any(n.op == ProgramOp.CALL for n in nodes)
  (chunks,) = (n for n in nodes if n.op == ProgramOp.FOR and n.attrs.get("vector_mapped"))
  assert chunks.attrs["vector_count"] == 64
  (batch,) = chunks.args[1:]
  assert batch.args[0].attrs["kind"] == RangeKind.VECTOR
  (reduction,) = (n for n in walk_program(batch) if n.op == ProgramOp.FOR and n.args[0].attrs["kind"] == RangeKind.REDUCE)
  terms = (p.const_int(0), p.const_int(512), p.const_int(1))
  assert reduction.args[0].args == terms
  for update in reduction.args[1:]:
    assert update.op == ProgramOp.ASSIGN and not update.attrs.get("declare")
    assert update.args[0].op == ProgramOp.ADD and update.args[0].args[0] is p.var(update.attrs["target"], update.dtype)

  constants = {n.attrs["name"] for n in nodes if n.op == ProgramOp.BUFFER and "values" in n.attrs}
  views = [n.args[0] for n in walk_program(reduction) if n.op == ProgramOp.LOAD]
  weight_reads = [view for view in views if view.attrs["buffer"] in constants]
  input_reads = [view for view in views if view.attrs["buffer"] not in constants]
  assert all(view.attrs.get("lane_layout") != "gather" for view in views)
  assert weight_reads and all(view.attrs["lane_stride"] == 0 for view in weight_reads)

  def source_reads(stmt):
    return [n.args[0] for n in walk_program(stmt) if n.op == ProgramOp.LOAD and n.args[0].attrs["buffer"] == "X"]

  if variant == "broadcast":
    assert input_reads == source_reads(proc)
    assert input_reads and all(view.attrs.get("lane_stride") == 0 for view in input_reads)
  else:
    assert input_reads and all(view.attrs.get("lane_stride") == 1 for view in input_reads)
    (copy,) = (stmt for stmt in batch.args[1:] if source_reads(stmt))
    assert copy.op == ProgramOp.FOR and copy.args[0].args == terms
    assert reduction not in walk_program(copy)
    (read,) = source_reads(copy)
    assert source_reads(proc) == [read]
    assert read.attrs.get("lane_stride") == 512
    (write,) = (n.args[0] for n in walk_program(copy) if n.op == ProgramOp.STORE)
    assert all(view.attrs["buffer"] == write.attrs["buffer"] for view in input_reads)


@pytest.mark.parametrize(
  ("dialect", "batch", "lanes", "variant"),
  [
    ("gnu", 64, 4, "plain"),
    ("gnu", 65, "auto", "plain"),
    ("c", 65, 4, "plain"),
    ("c", 65, 1, "plain"),
    ("gnu", 65, "auto", "bias"),
    ("gnu", 65, "auto", "tanh"),
    ("gnu", 65, "auto", "broadcast"),
  ],
)
def test_mapped_matvec_matches_numpy_and_keeps_each_rows_sum_order(tmp_path, dialect, batch, lanes, variant):
  rng = np.random.default_rng(0)
  weights = rng.normal(size=(12, 512))
  values = rng.normal(size=512 if variant == "broadcast" else (batch, 512))
  module = render_c_module(_mapped_matvec(weights, batch, variant), lanes=lanes, dialect=dialect)
  defines = ("-DSCALY_LANES=8",) if lanes == "auto" else ()
  function, _ = _compile_module(module, tmp_path, dialect, defines=("-ffp-contract=off", *defines))
  actual = _evaluate(function, values, batch * 12)[: batch * 12].reshape(batch, 12)
  values = np.broadcast_to(values, (batch, 512))
  expected = values @ weights.T
  ordered = np.zeros_like(actual)
  for k in range(512):
    ordered += values[:, k, None] * weights[:, k]
  if variant == "bias":
    expected += np.arange(12)
    ordered += np.arange(12)
  if variant == "tanh":
    np.testing.assert_allclose(actual, np.tanh(expected), rtol=1e-13, atol=1e-12)
    np.testing.assert_allclose(actual, np.tanh(ordered), rtol=1e-15, atol=1e-15)
  else:
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-12)
    np.testing.assert_array_equal(actual, ordered)


@pytest.mark.parametrize("dialect", ["gnu", "c"])
def test_call_jacobian_keeps_noinline_frame_in_c99(tmp_path, dialect):
  import scaly as sc
  from scaly.codegen.aot import render_c_module

  @sc.function(sc.arg("x", 2), outputs=sc.arg("y", 2))
  def inner(x: sc.Expr) -> sc.Expr:
    return x.sin() + x * x

  @sc.function(sc.arg("z", 2), outputs=sc.arg("y", 2))
  def outer(z: sc.Expr) -> sc.Expr:
    return inner(z * z)

  jac = outer.factory("kernel", ["z"], [sc.factory.Jac("y", "z")])
  module = render_c_module(jac, lanes=1, dialect=dialect)
  function, source = _compile_module(module, tmp_path, dialect)
  values = np.asarray([0.3, -0.8])
  actual = _evaluate(function, values, 2)[:4].reshape(2, 2)
  expected = np.diag((np.cos(values * values) + 2 * values * values) * 2 * values)
  np.testing.assert_allclose(actual, expected, rtol=1e-15, atol=1e-15)
  if dialect == "c":
    assert "(*volatile inner_fwd" in source
    assert "__attribute__" not in source.replace("#define SCALY_ALIGNAS(n) __attribute__((aligned(n)))", "")
  else:
    assert "__attribute__((noinline))" in source


def test_c99_noinline_implementation_name_is_reserved():
  x, y = p.buffer("x", dtypes.float64, (1,)), p.buffer("y", dtypes.float64, (1,))
  proc = p.proc("f_fwd", [x, y], [p.store(p.view(y, [p.const_int(0)]), p.load(p.view(x, [p.const_int(0)])))])
  proc = ProgramNode(proc.op, proc.args, {**proc.attrs, "noinline": True}, dtype=proc.dtype)
  source = "\n".join(_render_raw_callee(proc, dialect="c", reserved_names=NameScope({"f_fwd_raw_impl"})))
  assert "void f_fwd_raw_impl_2(" in source
  assert "(*volatile f_fwd_raw)" in source


@pytest.mark.parametrize("dialect", ["gnu", "c"])
def test_public_mapped_block_matrix_promotes_lane_scratch(tmp_path, dialect):
  import scaly as sc
  from scaly.codegen.aot import render_c_module
  from scaly.ir.program import walk_program

  size, stages = 140, 8

  @sc.function(sc.arg("stage_x", size), outputs=sc.arg("stage_y", size), name="matrix_stage")
  def stage(x: sc.Expr) -> sc.Expr:
    hidden = (sc.const(np.eye(size)) @ x).block()
    return hidden * hidden

  @sc.function(sc.arg("x", size * stages), outputs=sc.arg("y", size * stages), name="kernel")
  def fn(z: sc.Expr) -> sc.Expr:
    return sc.vmap(stage, stages)(z).ravel()

  module = render_c_module(fn, lanes=4, dialect=dialect, frame_budget=16384)
  main = module.program.args[-1]
  assert any(n.attrs.get("vector_mapped") for n in walk_program(main))
  assert module.workspace_size == size * stages * dtypes.float64.itemsize
  assert any(n.op == ProgramOp.BUFFER and n.attrs["shape"] == (size * 4,) and "workspace_offset" not in n.attrs for n in walk_program(main))
  function, _ = _compile_module(module, tmp_path, dialect)
  values = np.linspace(-2, 3, size * stages)
  np.testing.assert_allclose(_evaluate(function, values, size * stages)[: size * stages], values * values, rtol=1e-15, atol=1e-15)


@pytest.mark.parametrize("dialect", ["gnu", "c"])
@pytest.mark.parametrize(("lanes", "capacity"), [(2, 2), (4, 4), ("auto", 8)])
@pytest.mark.parametrize("stages", [16, 17])
def test_mapped_pipeline_reuses_temporaries_inside_each_chunk(tmp_path, dialect, lanes, capacity, stages):
  import scaly as sc
  from scaly.codegen.aot import render_c_module

  size = 32
  rng = np.random.default_rng(0)
  weights = [rng.normal(size=(size, size)) / 6 for _ in range(6)]

  @sc.function(sc.arg("x", size), outputs=sc.arg("y", size))
  def pipeline(x):
    h = x
    for w in weights:
      h = (sc.const(w) @ h).tanh()
    return h.block()

  @sc.function(sc.arg("X", (stages, size)), outputs=sc.arg("Y", (stages, size)))
  def mapped_pipeline(X):
    return sc.vmap(pipeline, stages)(X)

  module = render_c_module(mapped_pipeline, lanes=lanes, dialect=dialect)
  assert module.workspace_size == 0
  function, source = _compile_module(module, tmp_path, dialect, defines=("-DSCALY_LANES=8",) if lanes == "auto" else ())
  ptr = ctypes.POINTER(ctypes.c_double)
  for aliased in (False, True):
    values = rng.normal(size=(stages + 1, size))
    expected = values[:-1].copy()
    for w in weights:
      expected = np.tanh(expected @ w.T)
    actual = values if aliased else np.full_like(values, 8765.0)
    sentinel = actual[-1].copy()
    function(values.ctypes.data_as(ptr), actual.ctypes.data_as(ptr))
    np.testing.assert_allclose(actual[:-1], expected, rtol=1e-13, atol=1e-14)
    np.testing.assert_array_equal(actual[-1], sentinel)

  sizes = [int(n) for n in re.findall(r"^  double s\d+\[(\d+)\];$", source, re.MULTILINE)]
  assert sorted(sizes) == [size * capacity, size * capacity, stages * size]


@pytest.mark.parametrize("dialect", ["gnu", "c"])
@pytest.mark.parametrize("frame_budget", [0, 65536])
def test_lane_buffers_stay_live_across_trips_of_an_inner_map(tmp_path, dialect, frame_budget):
  def mapped(name, count):
    rng = p.range_(name, 0, count)
    return ProgramNode(rng.op, rng.args, {**rng.attrs, "mapped": True}, dtype=rng.dtype)

  x, y = p.buffer("x", dtypes.float64, (68,)), p.buffer("y", dtypes.float64, (136,))
  a, b = (p.buffer(name, dtypes.float64, (4,), address_space="private") for name in ("a", "b"))
  i, j = p.var("i"), p.var("j")
  flat = p.add(p.mul(i, p.const_int(4)), j)
  data = p.load(p.view(x, [flat]))
  previous = p.sub(j, p.div(p.add(j, p.const_int(3)), p.const_int(4)))
  inner = p.for_(
    mapped("j", 4),
    [
      p.store(p.view(a, [j]), data),
      p.store(p.view(y, [flat]), p.load(p.view(a, [previous]))),
      p.store(p.view(b, [j]), p.add(data, p.const_float(100))),
      p.store(p.view(y, [p.add(flat, p.const_int(68))]), p.load(p.view(b, [j]))),
    ],
  )
  prog = pack_workspace(
    widen_ranges(p.program([p.proc("kernel", [x, y], [p.for_(mapped("i", 17), [a, b, inner])])]), lanes=4), frame_budget=frame_budget
  )
  run, _ = _compile(prog, tmp_path, dialect=dialect)
  data = np.arange(68.0).reshape(17, 4)
  result = np.empty((2, 17, 4))
  pointer = ctypes.POINTER(ctypes.c_double)
  run(data.ctypes.data_as(pointer), result.ctypes.data_as(pointer))
  np.testing.assert_array_equal(result, np.stack((data[:, [0, 0, 1, 2]], data + 100)))


@pytest.mark.parametrize("dialect", ["gnu", "c"])
@pytest.mark.parametrize("frame_budget", [0, 65536])
def test_mapped_temporaries_share_unused_tail_of_larger_slot(tmp_path, dialect, frame_budget):
  stages = 17
  x, y = (p.buffer(name, dtypes.float64, (stages * size,)) for name, size in (("x", 8), ("y", 4)))
  prefix, small, wide = (
    p.buffer(name, dtypes.float64, (size,), address_space="private") for name, size in (("prefix", 1), ("small", 3), ("wide", 8))
  )
  i, j = p.var("i"), p.var("j")
  at_x = lambda index: p.view(x, [p.add(p.mul(i, p.const_int(8)), index)])
  at_y = lambda index: p.view(y, [p.add(p.mul(i, p.const_int(4)), index)])
  at_prefix = p.view(prefix, [p.const_int(0)])
  at_small, at_wide = p.view(small, [j]), p.view(wide, [j])
  fill_small = p.store(at_small, p.load(at_x(p.add(j, p.const_int(1)))))
  add_prefix = p.store(at_y(j), p.add(p.load(at_prefix), p.load(at_small)))
  fill_wide = p.store(at_wide, p.load(at_x(j)))
  rng = p.range_("i", 0, stages)
  rng = ProgramNode(rng.op, rng.args, {**rng.attrs, "mapped": True}, dtype=rng.dtype)
  body = [
    prefix,
    small,
    wide,
    p.store(at_prefix, p.load(at_x(p.const_int(0)))),
    p.for_(p.range_("j", 0, 3), [fill_small]),
    p.for_(p.range_("j", 0, 3), [add_prefix]),
    p.for_(p.range_("j", 0, 8), [fill_wide]),
    p.store(at_y(p.const_int(3)), p.load(p.view(wide, [p.const_int(7)]))),
  ]
  proc = p.proc("kernel", [x, y], [p.for_(rng, body)])
  packed = pack_workspace(widen_ranges(p.program([proc]), lanes=4), frame_budget=frame_budget)
  function, source = _compile(packed, tmp_path, dialect=dialect)
  values = np.arange(stages * 8, dtype=np.float64).reshape(stages, 8)
  expected = np.column_stack((values[:, :1] + values[:, 1:4], values[:, 7]))
  actual = _evaluate(function, values, stages * 4)
  np.testing.assert_array_equal(actual[: stages * 4].reshape(stages, 4), expected)
  np.testing.assert_array_equal(actual[stages * 4 :], 8765.0)
  if frame_budget:
    assert re.findall(r"^  double s\d+\[(\d+)\];$", source, re.MULTILINE) == ["32"]
  else:
    assert packed.args[0].attrs["workspace_layout"] == ((dtypes.float64, 32),)


def _run_mapped_privates(tmp_path, dialect, privates, statements, expected):
  stages, nx, ny = 17, 8, 6
  x, y = p.buffer("x", dtypes.float64, (stages * nx,)), p.buffer("y", dtypes.float64, (stages * ny,))
  buffers = {name: p.buffer(name, dtypes.float64, (size,), address_space="private") for name, size in privates}
  i, j = p.var("i"), p.var("j")
  at_x = lambda index: p.view(x, [p.add(p.mul(i, p.const_int(nx)), index)])
  at_y = lambda index: p.view(y, [p.add(p.mul(i, p.const_int(ny)), index)])
  at = lambda name, index: p.view(buffers[name], [index])
  rng = p.range_("i", 0, stages)
  rng = ProgramNode(rng.op, rng.args, {**rng.attrs, "mapped": True}, dtype=rng.dtype)
  proc = p.proc("kernel", [x, y], [p.for_(rng, [*buffers.values(), *statements(at_x, at_y, at, j)])])
  function, source = _compile(pack_workspace(widen_ranges(p.program([proc]), lanes=4)), tmp_path, dialect=dialect)
  values = np.arange(stages * nx, dtype=np.float64).reshape(stages, nx) + 1.0
  out = np.full(stages * ny, 8765.0)
  pointer = ctypes.POINTER(ctypes.c_double)
  function(values.ctypes.data_as(pointer), out.ctypes.data_as(pointer))
  np.testing.assert_array_equal(out.reshape(stages, ny), expected(values))
  return source


def _loop(n, stmt):
  return p.for_(p.range_("j", 0, n), [stmt])


@pytest.mark.parametrize("dialect", ["gnu", "c"])
def test_tail_guest_first_written_by_the_last_read_of_its_host(tmp_path, dialect):
  def statements(at_x, at_y, at, j):
    return [
      _loop(8, p.store(at("src", j), p.load(at_x(j)))),
      _loop(3, p.store(at("dst", j), p.load(at("src", p.sub(p.const_int(2), j))))),
      _loop(3, p.store(at_y(j), p.load(at("dst", j)))),
    ]

  def expected(v):
    out = np.full((17, 6), 8765.0)
    out[:, :3] = v[:, 2::-1]
    return out

  _run_mapped_privates(tmp_path, dialect, [("src", 8), ("dst", 3)], statements, expected)


@pytest.mark.parametrize("dialect", ["gnu", "c"])
def test_tail_host_first_written_by_the_last_read_of_its_guest(tmp_path, dialect):
  def statements(at_x, at_y, at, j):
    return [
      _loop(3, p.store(at("g", j), p.load(at_x(j)))),
      _loop(3, p.store(at("h", j), p.load(at("g", p.sub(p.const_int(2), j))))),
      _loop(8, p.store(at("h", p.add(j, p.const_int(3))), p.load(at_x(j)))),
      _loop(3, p.store(at_y(j), p.load(at("h", j)))),
      p.store(at_y(p.const_int(3)), p.load(at("h", p.const_int(10)))),
    ]

  def expected(v):
    out = np.full((17, 6), 8765.0)
    out[:, :3] = v[:, 2::-1]
    out[:, 3] = v[:, 7]
    return out

  _run_mapped_privates(tmp_path, dialect, [("g", 3), ("h", 11)], statements, expected)


@pytest.mark.parametrize("dialect", ["gnu", "c"])
def test_two_tail_guests_stack_in_one_host(tmp_path, dialect):
  def statements(at_x, at_y, at, j):
    return [
      p.store(at("prefix", p.const_int(0)), p.load(at_x(p.const_int(0)))),
      _loop(3, p.store(at("g1", j), p.load(at_x(p.add(j, p.const_int(1)))))),
      _loop(2, p.store(at("g2", j), p.load(at_x(p.add(j, p.const_int(4)))))),
      _loop(3, p.store(at_y(j), p.add(p.load(at("prefix", p.const_int(0))), p.load(at("g1", j))))),
      _loop(2, p.store(at_y(p.add(j, p.const_int(3))), p.load(at("g2", j)))),
      _loop(8, p.store(at("wide", j), p.load(at_x(j)))),
      p.store(at_y(p.const_int(5)), p.load(at("wide", p.const_int(7)))),
    ]

  def expected(v):
    out = np.empty((17, 6))
    out[:, :3] = v[:, :1] + v[:, 1:4]
    out[:, 3:5] = v[:, 4:6]
    out[:, 5] = v[:, 7]
    return out

  source = _run_mapped_privates(tmp_path, dialect, [("prefix", 1), ("g1", 3), ("g2", 2), ("wide", 8)], statements, expected)
  assert re.findall(r"^  double s\d+\[(\d+)\];$", source, re.MULTILINE) == ["32"]


@pytest.mark.parametrize("dialect", ["gnu", "c"])
def test_mutable_integer_indices_stay_scalar(tmp_path, dialect):
  x, y = p.buffer("x", dtypes.float64, (20,)), p.buffer("y", dtypes.float64, (9,))
  i, j = p.var("i"), p.var("j")
  offset = p.assign("offset", i, declare=True)
  update = p.assign("offset", p.add(p.mul(p.div(i, p.const_int(2)), p.const_int(3)), j))
  inner = p.for_(p.range_("j", 0, 3), [update])
  store = p.store(p.view(y, [i]), p.load(p.view(x, [p.var("offset")])))
  rng = p.range_("i", 0, 9)
  rng = ProgramNode(rng.op, rng.args, {**rng.attrs, "mapped": True}, dtype=rng.dtype)
  prog = p.program([p.proc("kernel", [x, y], [p.for_(rng, [offset, inner, store])])])
  widened = widen_ranges(prog, lanes=4)
  assert widened is prog
  function, _ = _compile(widened, tmp_path, dialect=dialect)
  values = np.arange(20, dtype=np.float64)
  np.testing.assert_array_equal(_evaluate(function, values, 9)[:9], values[(np.arange(9) // 2) * 3 + 2])


@pytest.mark.parametrize("dialect", ["gnu", "c"])
@pytest.mark.parametrize("lanes", [2, 4, 8])
def test_contiguous_access_with_sanitized_range_name(tmp_path, dialect, lanes):
  x, y = p.buffer("x", dtypes.float64, (17,)), p.buffer("y", dtypes.float64, (17,))
  i = p.var("stage.part")
  prog = p.program([p.proc("kernel", [x, y], [p.for_(p.range_("stage.part", 0, 17), [p.store(p.view(y, [i]), p.load(p.view(x, [i])))])])])
  function, source = _compile(widen_ranges(prog, lanes=lanes), tmp_path, dialect=dialect)
  values = np.linspace(-2, 3, 17)
  result = _evaluate(function, values, 17)
  np.testing.assert_array_equal(result[:17], values)
  np.testing.assert_array_equal(result[17:], 8765.0)
  if dialect == "gnu":
    assert re.search(r"\*\(const \w+_vec_mem\*\)", source)


@pytest.mark.parametrize("dialect", ["gnu", "c"])
@pytest.mark.parametrize("lanes", [2, 4, 8, "auto"])
def test_private_aliases_pack_active_lanes_with_tail(tmp_path, dialect, lanes):
  from scaly.ir.program import walk_program

  x, y = p.buffer("x", dtypes.float64, (51,)), p.buffer("y", dtypes.float64, (17,))
  scratch = p.buffer("scratch", dtypes.float64, (1100,), address_space="private")
  alias = ProgramNode(
    ProgramOp.BUFFER, (), {**scratch.attrs, "name": "alias", "shape": (10,), "alias_of": "scratch", "alias_offset": 3}, dtype=scratch.dtype
  )
  tail = ProgramNode(
    ProgramOp.BUFFER, (), {**alias.attrs, "name": "tail", "shape": (3,), "alias_of": "alias", "alias_offset": 2}, dtype=scratch.dtype
  )
  i, j = p.var("i"), p.var("j")
  rng = p.range_("i", 0, 17)
  rng = ProgramNode(rng.op, rng.args, {**rng.attrs, "mapped": True}, dtype=rng.dtype)
  fill = p.for_(p.range_("j", 0, 3), [p.store(p.view(tail, [j]), p.load(p.view(x, [p.add(p.mul(i, p.const_int(3)), j)])))])
  value = p.add(p.load(p.view(scratch, [p.const_int(5)])), p.add(p.load(p.view(alias, [p.const_int(3)])), p.load(p.view(tail, [p.const_int(2)]))))
  prog = p.program([p.proc("kernel", [x, y], [p.for_(rng, [scratch, alias, tail, fill, p.store(p.view(y, [i]), value)])])])
  widened = widen_ranges(prog, lanes=lanes)
  if lanes == "auto":
    from scaly.ir.match import Pattern, rewrite
    from scaly.passes.program._common import rebuild_program

    def cap(node):
      return ProgramNode(node.op, node.args, {**node.attrs, "lane_cap": 4, "lane_caps": (4, 4, 4, 4)}, dtype=node.dtype)

    widened = rewrite(widened, [Pattern(ProgramOp.RANGE, lambda n: "lane_caps" in n.attrs, cap)], rebuild=rebuild_program, fixpoint=False)
  nodes = list(walk_program(widened))
  width = next(n.attrs["lane_width"] for n in nodes if n.op == ProgramOp.RANGE and "lane_width" in n.attrs)
  assert not any(n.op == ProgramOp.BUFFER and "alias_of" in n.attrs for n in nodes)
  views = [n for n in nodes if n.op == ProgramOp.VIEW and n.attrs.get("lane_local")]
  assert views and all(any(v.op == ProgramOp.VAR and v.attrs["name"] == width for v in walk_program(n.args[0])) for n in views)
  packed = pack_workspace(widened, frame_budget=0)
  assert packed.args[0].attrs["workspace_layout"] == ((dtypes.float64, 1100 * (8 if lanes == "auto" else lanes)),)
  function, _ = _compile(packed, tmp_path, dialect=dialect, defines=("-DSCALY_LANES=8",) if lanes == "auto" else ())
  values = np.linspace(-2, 3, 51)
  expected = np.asarray([row[0] + (row[1] + row[2]) for row in values.reshape(17, 3)])
  actual = _evaluate(function, values, 17)
  assert actual[:17].tobytes() == expected.tobytes()
  np.testing.assert_array_equal(actual[17:], 8765.0)


@pytest.mark.parametrize("dialect", ["gnu", "c"])
def test_private_slots_reused_by_helpers_with_different_widths(tmp_path, dialect):
  from scaly.ir.program import walk_program

  counts = (2, 4)
  x, y = p.buffer("x", dtypes.float64, (4,)), p.buffer("y", dtypes.float64, (6,))
  loops = []
  for part, count in enumerate(counts):
    scratch = p.buffer(f"scratch{part}", dtypes.float64, (1100,), address_space="private")
    i = p.var(f"i{part}")
    rng = p.range_(f"i{part}", 0, count)
    rng = ProgramNode(rng.op, rng.args, {**rng.attrs, "mapped": True}, dtype=rng.dtype)
    value = p.mul(p.load(p.view(x, [i])), p.const_float(part + 2))
    loops.append(
      p.for_(
        rng,
        [
          scratch,
          p.store(p.view(scratch, [p.const_int(1)]), value),
          p.store(p.view(y, [p.add(i, p.const_int(sum(counts[:part])))]), p.load(p.view(scratch, [p.const_int(1)]))),
        ],
      )
    )
  widened = widen_ranges(p.program([p.proc("kernel", [x, y], loops)]), lanes="auto")
  caps = {n.attrs["lane_width"]: n.attrs["lane_caps"] for n in walk_program(widened) if n.op == ProgramOp.RANGE and "lane_caps" in n.attrs}
  assert sorted(caps.values()) == [(2,) * 4, (4,) * 4]
  packed = pack_workspace(widened, frame_budget=0)
  assert packed.args[0].attrs["workspace_layout"] == ((dtypes.float64, 1100 * 4),)
  function, _ = _compile(packed, tmp_path, dialect=dialect, defines=("-DSCALY_LANES=8",))
  values = np.linspace(-2, 3, 4)
  actual = _evaluate(function, values, 6)
  assert actual[:6].tobytes() == np.concatenate([values[:2] * 2, values * 3]).tobytes()
  np.testing.assert_array_equal(actual[6:], 8765.0)


def test_glibc_vector_declarations_have_c_linkage():
  lines = _includes(prog=widen_ranges(_program(17), lanes=4), vector_libm="glibc")
  depth, declared = 0, 0
  for previous, line in zip(["", *lines], lines):
    depth += (line == 'extern "C" {') - (line == "}" and previous == "#ifdef __cplusplus")
    if "extern" in line and "_ZGV" in line:
      declared += 1
      assert depth == 1, line
  assert declared


@pytest.mark.parametrize("value", [p.const_int(2), p.const_int(2**53 + 1), p.var("count", dtypes.int64)])
def test_integer_broadcasts_convert_to_double(tmp_path, value):
  x, y = (p.buffer(name, dtypes.float64, (17,)) for name in ("x", "y"))
  i = p.var("i")
  body = [
    p.for_(p.range_("i", 0, 17), [p.assign("v", value, dtype=dtypes.float64, declare=True), p.store(p.view(y, [i]), p.var("v", dtypes.float64))])
  ]
  if value.op == ProgramOp.VAR:
    body.insert(0, p.assign("count", p.const_int(3), declare=True))
  function, _ = _compile(widen_ranges(p.program([p.proc("kernel", [x, y], body)]), lanes=4), tmp_path)
  expected = 3.0 if value.op == ProgramOp.VAR else float(value.attrs["value"])
  np.testing.assert_array_equal(_evaluate(function, np.zeros(34), 17)[:17], np.full(17, expected))


@pytest.mark.parametrize("names", [("lanes_4_4_4_4_vec_sin", "x"), ("kernel", "lanes_4_4_4_4_vec_sin")])
def test_vector_math_wrappers_do_not_capture_user_names(tmp_path, names):
  import scaly as sc
  from scaly.codegen.aot import render_c_module

  @sc.function(sc.arg(names[1], 17), outputs=sc.arg("y", 17), name=names[0])
  def fun(x):
    return x.sin()

  path = tmp_path / "kernel.c"
  path.write_text(render_c_module(fun, lanes=4).body)
  subprocess.run([*c_compiler(), "-O1", "-std=c99", "-c", str(path), "-o", str(tmp_path / "kernel.o")], check=True, capture_output=True)


@pytest.mark.parametrize("dialect", ["gnu", "c"])
@pytest.mark.parametrize("lanes", [1, 2, 4, 8])
def test_lane_local_loads_are_one_vector_load(tmp_path, dialect, lanes):
  count = 2 * lanes + 3
  x, y = p.buffer("x", dtypes.float64, (3 * count,)), p.buffer("y", dtypes.float64, (count,))
  scratch = p.buffer("scratch", dtypes.float64, (3,), address_space="private")
  i, j = p.var("i"), p.var("j")
  rng = p.range_("i", 0, count)
  rng = ProgramNode(rng.op, rng.args, {**rng.attrs, "mapped": True}, dtype=rng.dtype)
  fill = p.for_(p.range_("j", 0, 3), [p.store(p.view(scratch, [j]), p.load(p.view(x, [p.add(p.mul(i, p.const_int(3)), j)])))])
  loads = [p.load(p.view(scratch, [p.const_int(k)])) for k in range(3)]
  value = p.add(p.mul(ProgramNode(ProgramOp.SIN, (loads[0],), dtype=dtypes.float64), loads[1]), loads[2])
  prog = p.program([p.proc("kernel", [x, y], [p.for_(rng, [scratch, fill, p.store(p.view(y, [i]), value)])])])
  function, source = _compile(pack_workspace(widen_ranges(prog, lanes=lanes)), tmp_path, dialect=dialect)
  values = np.linspace(-2, 3, 3 * count)
  rows = values.reshape(count, 3)
  expected = np.sin(rows[:, 0]) * rows[:, 1] + rows[:, 2]
  actual = _evaluate(function, values, count)
  np.testing.assert_allclose(actual[:count], expected, rtol=1e-15, atol=1e-15)
  np.testing.assert_array_equal(actual[count:], 8765.0)
  if dialect == "gnu" and lanes > 1:
    helper = source[source.index("void lanes_1(") :]
    helper = helper[: helper.index("\n}")]
    assert len(re.findall(r"= \*\(const \w+_mem\*\)\(&", helper)) == 3
    assert "if (n == " not in helper


@pytest.mark.parametrize("dialect", ["gnu", "c"])
@pytest.mark.parametrize("lanes", [2, 4, 8])
def test_only_tail_lanes_clamp_their_index(tmp_path, dialect, lanes):
  count = 2 * lanes + 3
  x, y = p.buffer("i", dtypes.float64, (count + 5,)), p.buffer("k", dtypes.float64, (count + 5,))
  j = p.var("j")
  rng = p.range_("j", 5, count + 5)
  rng = ProgramNode(rng.op, rng.args, {**rng.attrs, "mapped": True}, dtype=rng.dtype)
  value = p.load(p.view(x, [j]))
  rhs = p.add(p.mul(ProgramNode(ProgramOp.SIN, (value,), dtype=dtypes.float64), value), p.const_float(0.125))
  prog = p.program([p.proc("kernel", [x, y], [p.for_(rng, [p.store(p.view(y, [j]), rhs)])])])
  baseline = tmp_path / "baseline"
  baseline.mkdir()
  scalar, _ = _compile(prog, baseline)
  vector, source = _compile(widen_ranges(prog, lanes=lanes), tmp_path, dialect=dialect)
  values = np.linspace(-2, 3, count + 5)
  assert _evaluate(vector, values, count).tobytes() == _evaluate(scalar, values, count).tobytes()
  if dialect == "gnu":
    helper = source[source.index("void lanes_1(") :]
    assert helper[: helper.index("\n}")].count("?") == 1


@pytest.mark.parametrize("dialect", ["gnu", "c"])
@pytest.mark.parametrize("lanes", [2, 4, 8])
def test_lane_uniform_integer_index_is_one_scalar(tmp_path, dialect, lanes):
  count = 2 * lanes + 3
  x, y = p.buffer("x", dtypes.float64, (3 * count,)), p.buffer("y", dtypes.float64, (count,))
  i, offset = p.var("i"), p.var("offset")
  rng = p.range_("i", 0, count)
  rng = ProgramNode(rng.op, rng.args, {**rng.attrs, "mapped": True}, dtype=rng.dtype)
  value = p.load(p.view(x, [p.add(p.mul(i, p.const_int(3)), offset)]))
  body = [p.assign("offset", p.const_int(2), dtypes.int64, declare=True), p.store(p.view(y, [i]), p.mul(value, value))]
  prog = p.program([p.proc("kernel", [x, y], [p.for_(rng, body)])])
  function, source = _compile(widen_ranges(prog, lanes=lanes), tmp_path, dialect=dialect)
  values = np.linspace(-2, 3, 3 * count)
  actual = _evaluate(function, values, count)
  np.testing.assert_array_equal(actual[:count], values[2::3] ** 2)
  np.testing.assert_array_equal(actual[count:], 8765.0)
  if dialect == "gnu":
    assert "int64_t offset = 2;" in source
    assert "offset[" not in source


@pytest.mark.parametrize("lanes", [2, 4, 8])
def test_lane_uniform_bit_select_word_reads_a_scalar_index(tmp_path, lanes):
  count = 2 * lanes + 3
  words = [0b10110, 0b01101]
  x, y = p.buffer("x", dtypes.float64, (count,)), p.buffer("y", dtypes.float64, (count,))
  table = p.const_buffer("words", dtypes.uint8, (2,), words)
  i, word_index = p.var("i"), p.var("word_index")
  rng = p.range_("i", 0, count)
  rng = ProgramNode(rng.op, rng.args, {**rng.attrs, "mapped": True}, dtype=rng.dtype)
  value = p.bit_select(p.load(p.view(table, [word_index])), p.mod(i, p.const_int(5)), p.load(p.view(x, [i])))
  body = [p.assign("word_index", p.const_int(1), dtypes.int64, declare=True), p.store(p.view(y, [i]), value)]
  prog = p.program([p.proc("kernel", [x, y], [table, p.for_(rng, body)])])
  function, source = _compile(widen_ranges(prog, lanes=lanes), tmp_path)
  values = np.linspace(-2, 3, count)
  actual = _evaluate(function, values, count)
  np.testing.assert_array_equal(actual[:count], np.where((words[1] >> (np.arange(count) % 5)) & 1, values, 0.0))
  assert "words[word_index]" in source


@pytest.mark.parametrize("dialect", ["gnu", "c"])
@pytest.mark.parametrize("lanes", [2, 4, 8])
def test_lane_varying_local_slots_are_read_per_lane(tmp_path, dialect, lanes):
  count = 2 * lanes + 3
  x, y = p.buffer("x", dtypes.float64, (count,)), p.buffer("y", dtypes.float64, (count,))
  table = p.buffer("table", dtypes.float64, (count,), address_space="private")
  doubled = p.buffer("doubled", dtypes.float64, (count,), address_space="private")
  i, j = p.var("i"), p.var("j")
  rng = p.range_("i", 0, count)
  rng = ProgramNode(rng.op, rng.args, {**rng.attrs, "mapped": True}, dtype=rng.dtype)
  fill = p.for_(p.range_("j", 0, count), [p.store(p.view(table, [j]), p.load(p.view(x, [j])))])
  double = p.store(p.view(doubled, [i]), p.mul(p.load(p.view(x, [i])), p.const_float(2)))
  value = p.add(p.load(p.view(table, [i])), p.load(p.view(doubled, [i])))
  prog = p.program([p.proc("kernel", [x, y], [p.for_(rng, [table, doubled, fill, double, p.store(p.view(y, [i]), value)])])])
  function, _ = _compile(coalesce_stores(pack_workspace(widen_ranges(prog, lanes=lanes))), tmp_path, dialect=dialect)
  values = np.arange(1, count + 1, dtype=np.float64)
  actual = _evaluate(function, values, count)
  np.testing.assert_array_equal(actual[:count], 3 * values)
  np.testing.assert_array_equal(actual[count:], 8765.0)
