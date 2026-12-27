"""Generated lane helpers compile in GNU and scalar C and preserve numerical results."""

from typing import Annotated
from collections import Counter
import ctypes
import platform
import re
import subprocess

import numpy as np
import pytest

from scaly.codegen.c import _includes, _render_raw_callee
from scaly.ir import program as p
from scaly.ir.program import ProgramNode, ProgramOp
from scaly.ir.types import dtypes
from scaly.utils.names import NameScope
from scaly.passes.program import optimize_program, prepare_scalar
from scaly.passes.program.pack_workspace import pack_workspace
from scaly.passes.program.vector import LaneBuilder
from tests.compilers import c_compiler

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


@pytest.mark.parametrize("dialect", ["gnu", "c"])
@pytest.mark.parametrize("lanes", [2, 8])
def test_public_render_pipeline_keeps_ordered_reduction(tmp_path, dialect, lanes):
  import scaly as sc
  from scaly.codegen.aot import render_c_module

  @sc.function("kernel")
  def fun(x: Annotated[sc.VectorXd, 9]) -> Annotated[sc.Scalar64, "y"]:
    return ((x + 1) ** 2).sum()

  module = render_c_module(fun, vector_width=lanes, dialect=dialect, vector_libm="none")
  scalar_dir = tmp_path / "scalar"
  scalar_dir.mkdir()
  scalar_module = render_c_module(fun, vector_width=1, vector_libm="none")
  scalar, _ = _compile(scalar_module.program, scalar_dir)
  vector, _ = _compile(module.program, tmp_path, dialect=dialect)
  values = np.asarray([1.0, -0.5, -0.25, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
  assert _evaluate(vector, values, 1).tobytes() == _evaluate(scalar, values, 1).tobytes()


def test_lane_defines_and_helper_captures_take_one_emitter_walk_each(monkeypatch):
  """Lane defines read one walk of the program, and a helper's captures one walk of the helper."""
  import scaly as sc
  from scaly.codegen import c
  from scaly.codegen.aot import render_c_module

  @sc.function("stage")
  def stage(x: Annotated[sc.Vector3d, "stage_x"]) -> Annotated[sc.AnyTensor, "stage_y"]:
    return x.sin() * x[0] + x.sum()

  @sc.function("kernel")
  def fun(x: Annotated[sc.VectorXd, 3 * 16]) -> Annotated[sc.AnyTensor, "y"]:
    return sc.vmap(stage, 16)(sc.window(x, 0, 3)).ravel()

  walk, roots = c.walk_program, Counter()

  def counted(root):
    roots[root] += 1
    return walk(root)

  monkeypatch.setattr(c, "walk_program", counted)
  prog = render_c_module(fun, vector_width=2, vector_libm="none").program
  helpers = [n for n in walk(prog) if n.op == ProgramOp.FOR and "vector_helper" in n.attrs]
  assert helpers and roots[prog] == 1
  assert all(roots[helper] == 1 and roots[helper.args[1]] == 1 for helper in helpers)


def test_lane_helper_nested_in_a_scalar_helper_body_reads_its_rewritten_captures(tmp_path):
  dtype = dtypes.float64
  x, y = (p.buffer(name, dtype, (6,)) for name in ("x", "y"))
  names = NameScope(["x", "y", "stage", "column"])
  lanes = LaneBuilder(names)

  def copy(at):
    return p.store(p.view(y, [at]), p.load(p.view(x, [at])))

  # The inner index reads the outer lane, so the outer helper's body rewrites the inner helper.
  inner, _ = lanes.build(
    p.range_("column", 0, 2), [copy(p.add(p.mul(p.var("stage_lane"), p.const_int(2)), p.var("column")))], 2, dtype, 2, names, lambda _: None
  )
  outer, _ = lanes.build(p.range_("stage", 0, 2), [inner, copy(p.add(p.var("stage"), p.const_int(4)))], 2, dtype, 2, names, lambda _: None)
  assert outer.args[1].args[0].attrs["name"] == "stage_lane"
  function, _ = _compile(p.program([p.proc("kernel", [x, y], [outer])]), tmp_path, dialect="c")
  values = np.arange(1.0, 7.0)
  np.testing.assert_array_equal(_evaluate(function, values, 2)[:6], values)


@pytest.mark.parametrize("vector_width", [2, 4, 8, "auto"])
def test_vector_gather_after_integer_reduction(tmp_path, monkeypatch, vector_width):
  import scaly as sc
  from scaly.codegen import jit
  from scaly.codegen.toolchain import BuildRecipe

  indices = sc.TensorType((9, 2), sc.dtypes.int64)
  floats = sc.TensorType((9,), sc.dtypes.float32)

  @sc.function
  def single(x: Annotated[sc.VectorXd, 9], i: Annotated[sc.Expr[np.ndarray], indices]):
    return sc.gather(x, i.sum(axis=1)).block()

  @sc.function
  def mixed(x: Annotated[sc.Expr[np.ndarray], floats], y: Annotated[sc.VectorXd, 9], i: Annotated[sc.Expr[np.ndarray], indices]):
    at = i.sum(axis=1)
    return sc.gather(x, at).block(), sc.gather(y, at).block()

  monkeypatch.setenv("SCALY_CACHE_DIR", str(tmp_path))
  monkeypatch.setenv("SCALY_CC_OPT", "-Werror=incompatible-pointer-types")
  monkeypatch.setattr(jit, "native_recipe", lambda _compiler: BuildRecipe(cpu="native", vector_width=vector_width))
  c_compiler()
  i = np.column_stack((np.arange(9, dtype=np.int64), [7, 4, 1, -2, 0, -3, 2, -7, -2]))
  at = i.sum(axis=1)
  x = np.linspace(-1, 1, 9, dtype=np.float32)
  y = np.linspace(1, 3, 9, dtype=np.float64)
  np.testing.assert_array_equal(single(y, i), y[at])
  got_x, got_y = mixed(x, y, i)
  np.testing.assert_array_equal(got_x, x[at], strict=True)
  np.testing.assert_array_equal(got_y, y[at], strict=True)


def _compile_module(module, tmp_path, dialect, *, defines=()):
  source = (
    module.body
    + f"\nvoid run(double *x, double *y) {{ const void *arg[] = {{x}}; void *res[] = {{y}}; static {module.fun.name}_workspace_t w; "
    + f"{module.fun.name}_abi(arg, res, &w); }}\n"
  )
  return _compile_source(source, tmp_path, dialect=dialect, defines=defines)


@pytest.mark.parametrize("dialect", ["gnu", "c"])
def test_call_jacobian_keeps_noinline_frame_in_c99(tmp_path, dialect):
  import scaly as sc
  from scaly.codegen.aot import render_c_module

  @sc.function
  def inner(x: sc.Vector2d) -> Annotated[sc.Vector2d, "y"]:
    return x.sin() + x * x

  @sc.function
  def outer(z: sc.Vector2d) -> Annotated[sc.Vector2d, "y"]:
    return inner(z * z) + inner(z)

  jac = outer.factory("kernel", ["z"], [sc.factory.Jac("y", "z")])
  module = render_c_module(jac, vector_width=1, dialect=dialect)
  function, source = _compile_module(module, tmp_path, dialect)
  values = np.asarray([0.3, -0.8])
  actual = _evaluate(function, values, 2)[:4].reshape(2, 2)
  expected = np.diag((np.cos(values * values) + 2 * values * values) * 2 * values + np.cos(values) + 2 * values)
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

  @sc.function("matrix_stage")
  def stage(x: Annotated[sc.VectorXd, size, "stage_x"]) -> Annotated[sc.VectorXd, size, "stage_y"]:
    hidden = (sc.const(np.eye(size)) @ x).block()
    return hidden * hidden

  @sc.function("kernel")
  def fn(z: Annotated[sc.VectorXd, size * stages, "x"]) -> Annotated[sc.VectorXd, size * stages, "y"]:
    return sc.vmap(stage, stages)(z).ravel()

  module = render_c_module(fn, vector_width=4, dialect=dialect, frame_budget=16384)
  main = module.program.args[-1]
  assert any(n.attrs.get("vector_mapped") for n in walk_program(main))
  assert module.workspace_size == 0
  assert any(n.op == ProgramOp.BUFFER and n.attrs["shape"] == (size * 4,) and "workspace_offset" not in n.attrs for n in walk_program(main))
  function, _ = _compile_module(module, tmp_path, dialect)
  values = np.linspace(-2, 3, size * stages)
  np.testing.assert_allclose(_evaluate(function, values, size * stages)[: size * stages], values * values, rtol=1e-15, atol=1e-15)


@pytest.mark.parametrize("dialect", ["gnu", "c"])
@pytest.mark.parametrize(("lanes", "capacity"), [(4, 4), ("auto", 8)])
@pytest.mark.parametrize("stages", [16, 17])
def test_mapped_pipeline_reuses_temporaries_inside_each_chunk(tmp_path, dialect, lanes, capacity, stages):
  import scaly as sc
  from scaly.codegen.aot import render_c_module

  size = 32
  rng = np.random.default_rng(0)
  weights = [rng.normal(size=(size, size)) / 6 for _ in range(6)]

  @sc.function
  def pipeline(x: Annotated[sc.VectorXd, size]) -> Annotated[sc.VectorXd, size, "y"]:
    h = x
    for w in weights:
      h = (sc.const(w) @ h).tanh()
    return h.block()

  @sc.function
  def mapped_pipeline(X: Annotated[sc.MatrixXd, (stages, size)]) -> Annotated[sc.MatrixXd, (stages, size), "Y"]:
    return sc.vmap(pipeline, stages)(X)

  module = render_c_module(mapped_pipeline, vector_width=lanes, dialect=dialect)
  assert module.workspace_size == 0
  function, source = _compile_module(module, tmp_path, dialect, defines=("-DSCALY_VECTOR_WIDTH=8",) if lanes == "auto" else ())
  ptr = ctypes.POINTER(ctypes.c_double)
  values = rng.normal(size=(stages, size))
  expected = values
  for w in weights:
    expected = np.tanh(expected @ w.T)
  actual = np.full((stages + 1, size), 8765.0)
  function(values.ctypes.data_as(ptr), actual.ctypes.data_as(ptr))
  np.testing.assert_allclose(actual[:-1], expected, rtol=1e-13, atol=1e-14)
  np.testing.assert_array_equal(actual[-1], 8765.0)

  sizes = [int(n) for n in re.findall(r"^  double s\d+\[(\d+)\];$", source, re.MULTILINE)]
  assert sorted(sizes) == [size * capacity, size * capacity]


def _mapped_range(name, count):
  rng = p.range_(name, 0, count)
  return ProgramNode(rng.op, rng.args, {**rng.attrs, "mapped": True}, dtype=rng.dtype)


def _lane_program(params, stages, scratch, body):
  names = NameScope(["i", "j", *(buf.attrs["name"] for buf in (*params, *scratch))])
  loop, promoted = LaneBuilder(names).build(
    _mapped_range("i", stages),
    [*scratch, *body],
    stages,
    dtypes.float64,
    4,
    names,
    lambda _view: None,
    local_owners={buf.attrs["name"]: (buf.attrs["name"], 0) for buf in scratch},
    single_group=True,
  )
  promoted = [ProgramNode(buf.op, buf.args, {**buf.attrs, "chunk_scope": loop.attrs["vector_helper"]}, dtype=buf.dtype) for buf in promoted]
  return p.program([p.proc("kernel", params, [*promoted, loop])])


def test_outlined_vector_helper_runs_full_and_partial_chunks(tmp_path, monkeypatch):
  stages = 17
  x, y = (p.buffer(name, dtypes.float64, (stages,)) for name in ("x", "y"))
  i = p.var("i")
  value = p.load(p.view(x, [i]))
  body = [p.store(p.view(y, [i]), p.add(p.mul(value, value), p.const_float(2.0)))]
  program = _lane_program([x, y], stages, [], body)
  monkeypatch.setattr(prepare_scalar, "_VECTOR_INLINE_NODE_LIMIT", 10)
  run, source = _compile(optimize_program(program), tmp_path)
  assert "#ifdef __clang__\nstatic __attribute__((noinline)) void lanes_1(" in source
  assert "#else\nstatic inline __attribute__((always_inline)) void lanes_1(" in source
  assert len(re.findall(r"^ +lanes_1\(", source, re.MULTILINE)) == 2

  inputs = np.linspace(-2.0, 2.0, stages)
  result = np.full(stages + 1, -999.0)
  pointer = ctypes.POINTER(ctypes.c_double)
  run(inputs.ctypes.data_as(pointer), result.ctypes.data_as(pointer))
  np.testing.assert_array_equal(result[:-1], inputs**2 + 2.0)
  assert result[-1] == -999.0


@pytest.mark.parametrize("dialect", ["gnu", "c"])
@pytest.mark.parametrize("frame_budget", [0, 65536])
def test_lane_buffers_stay_live_across_trips_of_an_inner_map(tmp_path, dialect, frame_budget):
  x, y = p.buffer("x", dtypes.float64, (68,)), p.buffer("y", dtypes.float64, (136,))
  a, b = (p.buffer(name, dtypes.float64, (4,), address_space="private") for name in ("a", "b"))
  i, j = p.var("i"), p.var("j")
  flat = p.add(p.mul(i, p.const_int(4)), j)
  data = p.load(p.view(x, [flat]))
  previous = p.sub(j, p.div(p.add(j, p.const_int(3)), p.const_int(4)))
  inner = p.for_(
    _mapped_range("j", 4),
    [
      p.store(p.view(a, [j]), data),
      p.store(p.view(y, [flat]), p.load(p.view(a, [previous]))),
      p.store(p.view(b, [j]), p.add(data, p.const_float(100))),
      p.store(p.view(y, [p.add(flat, p.const_int(68))]), p.load(p.view(b, [j]))),
    ],
  )
  prog = pack_workspace(_lane_program([x, y], 17, [a, b], [inner]), frame_budget=frame_budget)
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
  body = [
    p.store(at_prefix, p.load(at_x(p.const_int(0)))),
    p.for_(p.range_("j", 0, 3), [fill_small]),
    p.for_(p.range_("j", 0, 3), [add_prefix]),
    p.for_(p.range_("j", 0, 8), [fill_wide]),
    p.store(at_y(p.const_int(3)), p.load(p.view(wide, [p.const_int(7)]))),
  ]
  packed = pack_workspace(_lane_program([x, y], stages, [prefix, small, wide], body), frame_budget=frame_budget)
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
  prog = _lane_program([x, y], stages, list(buffers.values()), statements(at_x, at_y, at, j))
  function, source = _compile(pack_workspace(prog), tmp_path, dialect=dialect)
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
@pytest.mark.parametrize("lanes", [2, 4])
def test_mapped_scatter_zeros_interleaved_lanes(monkeypatch, tmp_path, dialect, lanes):
  from dataclasses import replace

  import scaly as sc
  import scaly.passes.range as range_passes
  from scaly.codegen.aot import render_c_module
  from scaly.ir.match import Pattern, rewrite
  from scaly.ir.program import walk_program
  from scaly.ir.range import AxisType, Mapped, RangeNode, RangeOp

  schedule = range_passes.schedule

  def vectorize_map(node):
    axis = node.attrs["range"]
    axis = RangeNode(axis.op, axis.args, {**axis.attrs, "axis_type": AxisType.VECTOR, "vector_width": lanes}, dtype=axis.dtype)
    return RangeNode(node.op, node.args, {**node.attrs, "range": axis}, dtype=node.dtype)

  def schedule_scatter(graph, target, **kwargs):
    mapped = Pattern(RangeOp.CALL, lambda n: "range" in n.attrs and isinstance(n.attrs["range"].attrs["domain"], Mapped), vectorize_map)
    stores = tuple(rewrite(s, [mapped], rebuild=lambda n, args: RangeNode(n.op, args, n.attrs, dtype=n.dtype), fixpoint=False) for s in graph.stores)
    return schedule(replace(graph, stores=stores), target, **kwargs)

  # Force the vector map before scheduling so the scheduler keeps the inner ranges scalar.
  monkeypatch.setattr(range_passes, "schedule", schedule_scatter)
  stages, size = 11, 7

  @sc.function
  def scatter(x: Annotated[sc.MatrixXd, (2, 3)]) -> Annotated[sc.VectorXd, size, "y"]:
    # Scaling keeps the scatter result in lane scratch rather than in the output it would be written into.
    return (sc.segment_sum(x[1], x[0].cast(dtypes.int64), size) * 2.0).block()

  @sc.function
  def mapped_scatter(x: Annotated[sc.DenseTensor, sc.TensorType((stages, 2, 3))]) -> Annotated[sc.MatrixXd, (stages, size), "y"]:
    return sc.vmap(scatter, stages)(x)

  module = render_c_module(mapped_scatter, vector_width=lanes, dialect=dialect)
  function, source = _compile_module(module, tmp_path, dialect)
  indices = np.broadcast_to([4, 6, 6], (stages, 3))
  values = np.stack((indices, np.arange(1.0, 1 + stages * 3).reshape(stages, 3)), axis=1)
  expected = np.zeros((stages, size))
  np.add.at(expected, (np.arange(stages)[:, None], indices), values[:, 1])
  actual = _evaluate(function, values, stages * size)
  np.testing.assert_array_equal(actual[: stages * size].reshape(stages, size), 2.0 * expected)
  np.testing.assert_array_equal(actual[stages * size :], 8765.0)
  nodes = list(walk_program(module.program))
  assert any(
    n.op == ProgramOp.STORE and n.args[0].attrs.get("lane_local") and n.args[1].op == ProgramOp.CONST_FLOAT and n.args[1].attrs["value"] == 0
    for n in nodes
  )
  assert not any(n.attrs.get("zero_fill") for n in nodes)
  assert "memset(" not in source


@pytest.mark.parametrize("names", [("lanes_4_4_4_4_vec_sin", "x"), ("kernel", "lanes_4_4_4_4_vec_sin")])
def test_vector_math_wrappers_do_not_capture_user_names(tmp_path, names):
  import scaly as sc
  from scaly.codegen.aot import render_c_module

  @sc.function(names[0])
  def fun(x: Annotated[sc.VectorXd, 17, names[1]]) -> Annotated[sc.VectorXd, 17, "y"]:
    return x.sin()

  path = tmp_path / "kernel.c"
  path.write_text(render_c_module(fun, vector_width=4).body)
  subprocess.run([*c_compiler(), "-O1", "-std=c99", "-c", str(path), "-o", str(tmp_path / "kernel.o")], check=True, capture_output=True)
