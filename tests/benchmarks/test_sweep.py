from __future__ import annotations

from typing import Annotated
from types import SimpleNamespace
from pathlib import Path
import subprocess
import sys
from typing import cast

from scaly.function.sugar import _mapped_call
from scaly.solvers.problem import _value_order
import scaly as sc
import numpy as np
import pytest
from scaly.codegen import render_c_module
from scaly.codegen.toolchain import find_c_compiler
from scaly.ir import program as p
from scaly.ir.program import ProgramNode, ProgramOp, walk_program
from scaly.passes.range import lower_function

from benchmarks.harness import constant_tables, gbench, object_bytes, object_constant_symbols, vector_symbols
from benchmarks.harness.correctness import check_dense_reference, read_outputs, write_inputs
from benchmarks.harness.sweep import (
  FIELDS,
  _casadi_descriptor_kernel,
  _casadi_output_metadata,
  _descriptor_kernel,
  _dispatch_metrics,
  run_cell,
)


def test_codegen_deadline_without_posix_alarms(monkeypatch: pytest.MonkeyPatch) -> None:
  import multiprocessing
  import time
  from benchmarks.harness import sweep

  monkeypatch.setattr(sweep, "sys", SimpleNamespace(platform="win32"))
  monkeypatch.setattr(sweep.subprocess, "run", lambda *args, **kwargs: None)
  monkeypatch.delattr(sweep.signal, "SIGALRM", raising=False)
  before = multiprocessing.active_children()
  with pytest.raises(sweep.CodegenTimeout, match="codegen exceeded"):
    sweep.generate_with_deadline(time.sleep, (60,), {}, 0.05)
  assert multiprocessing.active_children() == before
  assert sweep.generate_with_deadline(int, ("12",), {}, 20) == 12
  assert sweep.generate_with_deadline(int, ("12",), {}, 20, finish=str) == "12"
  with pytest.raises(ValueError, match="invalid literal"):
    sweep.generate_with_deadline(int, ("invalid",), {}, 20)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX interval timers are unavailable on Windows")
def test_codegen_deadline_expires_and_restores_handler() -> None:
  import signal
  import time
  from benchmarks.harness.sweep import CodegenTimeout, codegen_deadline

  if sys.platform == "win32":
    pytest.skip("POSIX interval timers are unavailable on Windows")
  previous = signal.getsignal(signal.SIGALRM)
  with pytest.raises(CodegenTimeout, match="codegen exceeded"):
    with codegen_deadline(0.01):
      time.sleep(1)
  assert signal.getsignal(signal.SIGALRM) == previous
  assert signal.getitimer(signal.ITIMER_REAL) == (0, 0)


@pytest.mark.parametrize("platform", ["win32", "linux"])
def test_compile_timeout_cleans_up_and_drains_output(platform: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  from types import SimpleNamespace

  events = []

  class Process:
    pid = 123

    def communicate(self, timeout=None):
      events.append(("communicate", timeout))
      if timeout is not None:
        raise subprocess.TimeoutExpired("compiler", timeout)
      return "compiler stdout\n", "compiler stderr\n"

    def kill(self):
      events.append("kill")

  monkeypatch.setattr(gbench, "sys", SimpleNamespace(platform=platform))
  monkeypatch.setattr(gbench, "gbench_flags", lambda: ([], []))
  monkeypatch.setattr(gbench, "math_flags", lambda *compiler: ((), ()))
  monkeypatch.setattr(gbench.subprocess, "Popen", lambda *a, **kw: Process())
  monkeypatch.setattr(gbench.subprocess, "run", lambda command, **kw: events.append(("taskkill", command[2], command[3:])))
  monkeypatch.setattr(gbench.os, "getpgid", lambda pid: pid + 1, raising=False)
  monkeypatch.setattr(gbench.os, "killpg", lambda pid, sig: events.append(("killpg", pid)), raising=False)
  monkeypatch.setattr(gbench.signal, "SIGKILL", 9, raising=False)
  info = {"source": "kernel.c"}
  status, elapsed, note = gbench.compile_kernel(info, tmp_path, 1)
  assert status == "timeout" and elapsed is None and "kernel_compile_ms" in note
  if platform == "win32":
    assert events[1:3] == [("taskkill", "123", ["/T", "/F"]), "kill"]
  else:
    assert events[1] == ("killpg", 124)
  assert events[-1] == ("communicate", None)
  assert (tmp_path / "compile.log").read_text().endswith("compiler stdout\ncompiler stderr\n")


def test_object_bytes_counts_compiled_constant_tables(tmp_path: Path) -> None:
  compiler = find_c_compiler()
  if compiler is None:
    pytest.skip("no C compiler")
  sizes = []
  for n in (1000, 2000):
    source = tmp_path / f"table_{n}.c"
    source.write_text(f"const double table[{n}] = {{1.0}};\nint first(void) {{ return (int)table[0]; }}\n")
    subprocess.run([*compiler.command, "-c", str(source), "-o", str(source.with_suffix(".o"))], check=True)
    sizes.append(object_bytes(source.with_suffix(".o")))

  (total_1000, constants_1000), (total_2000, constants_2000) = sizes
  assert constants_1000 >= 8 * 1000 and total_1000 > constants_1000
  assert total_2000 - total_1000 == constants_2000 - constants_1000 == 8 * 1000


def test_constant_tables_measure_both_generators_layouts() -> None:
  casadi = b"static const casadi_int casadi_s1[3] =\n  {0, 1,\n  2};\n"
  scaly = b"void f(double* p) {\n  static const double k0[2] = {1, 0};\n  p[0] = k0[0];\n}\n"
  ignored = b'/* static const int a[1] = {1}; */\nstatic const double x = 1.0;\nstatic const char* s = "static const int b[1] = {1};";\n'
  nested = b"static const int a[2][2] = {{1, 2}, /* }; */ {3, 4}};\n"

  assert constant_tables(casadi + scaly + ignored + nested) == [len(casadi) - 1, len("static const double k0[2] = {1, 0};"), len(nested) - 1]
  with pytest.raises(ValueError, match="unterminated initializer"):
    constant_tables(b"static const int a[2] = {1, 2")


def test_object_check_catches_a_table_the_source_scan_misses(tmp_path: Path) -> None:
  compiler = find_c_compiler()
  if compiler is None:
    pytest.skip("no C compiler")
  source = tmp_path / "missed.c"
  source.write_text("const static double t[3] = {1.0, 2.0, 3.0};\ndouble at(int i) { return t[i]; }\n")
  subprocess.run([*compiler.command, "-O2", "-c", str(source), "-o", str(tmp_path / "missed.o")], check=True)

  assert constant_tables(source.read_bytes()) == []
  assert object_constant_symbols(tmp_path / "missed.o") == 1


def test_object_inspection_reads_undefined_vector_symbols(tmp_path: Path) -> None:
  compiler = find_c_compiler()
  if compiler is None:
    pytest.skip("no C compiler")
  source = tmp_path / "vector.c"
  source.write_text("extern double _ZGVfixture(double);\ndouble call(double x) { return _ZGVfixture(x); }\n")
  obj = source.with_suffix(".o")
  subprocess.run([*compiler.command, "-c", str(source), "-o", str(obj)], check=True)
  assert vector_symbols(obj) == (["__ZGVfixture"] if sys.platform == "darwin" else ["_ZGVfixture"])


@pytest.mark.parametrize("lost_race", [False, True])
def test_gbench_builds_once_per_machine_in_the_scaly_cache(lost_race: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
  monkeypatch.setattr(gbench, "compiler", lambda: ("c++",))
  monkeypatch.setattr(gbench, "compiler_abi", lambda command: "f" * 64)
  prefix = tmp_path / "scaly" / "gbench" / gbench.GBENCH_TAG / ("f" * 12)
  builds = []

  def build(target: Path, header: Path, lib: Path) -> None:
    builds.append(target)
    # a checkout that loses the race finds the prefix another one installed meanwhile
    for root in (target, prefix) if lost_race else (target,):
      for path in (root / header.relative_to(target), root / lib.relative_to(target)):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("")

  monkeypatch.setattr(gbench, "_build_gbench", build)
  assert gbench.gbench_flags()[1][0] == str(prefix / "lib" / "libbenchmark.a")
  gbench.gbench_flags()
  assert len(builds) == 1 and builds[0].parent == prefix.parent and not builds[0].exists()
  assert (prefix / "include" / "benchmark" / "benchmark.h").exists()


def test_gbench_keeps_a_rename_error_when_the_prefix_is_incomplete(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
  monkeypatch.setattr(gbench, "compiler", lambda: ("c++",))
  monkeypatch.setattr(gbench, "compiler_abi", lambda command: "f" * 64)
  prefix = tmp_path / "scaly" / "gbench" / gbench.GBENCH_TAG / ("f" * 12)

  def build(target: Path, header: Path, lib: Path) -> None:
    for path in (header, lib, prefix / "build.log"):
      path.parent.mkdir(parents=True, exist_ok=True)
      path.write_text("")

  monkeypatch.setattr(gbench, "_build_gbench", build)
  with pytest.raises(OSError):
    gbench.gbench_flags()


def test_gbench_compiler_abi_ignores_where_the_compiler_lives(monkeypatch: pytest.MonkeyPatch) -> None:
  macros = {"stdout": "#define __VERSION__ 1"}
  probes = []
  monkeypatch.setattr(gbench.subprocess, "run", lambda *a, **kw: probes.append(kw["input"]) or SimpleNamespace(**macros))
  gbench.compiler_abi.cache_clear()
  checkout = gbench.compiler_abi(("/checkout/.venv/bin/zig", "c++"))
  assert gbench.compiler_abi(("/other/.venv/bin/zig", "c++")) == checkout
  macros["stdout"] = "#define __VERSION__ 2"
  assert gbench.compiler_abi(("/third/.venv/bin/zig", "c++")) != checkout
  assert all("#include" in probe for probe in probes)  # the standard library's macros, not only the compiler's
  gbench.compiler_abi.cache_clear()


def test_benchmark_compiler_commands_preserve_packaged_zig_and_spaces(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  from scaly.codegen.toolchain import Compiler

  zig = str(tmp_path / "compiler tools" / "zig.exe")
  monkeypatch.setattr(gbench, "find_c_compiler", lambda: Compiler((zig, "cc"), "zig-bin"))
  monkeypatch.delenv("CXX", raising=False)
  assert gbench.c_compiler() == (zig, "cc")
  assert gbench.compiler() == (zig, "c++")
  monkeypatch.setenv("CXX", "unrelated-clang++")
  assert gbench.compiler() == (zig, "c++")
  monkeypatch.setattr(gbench, "find_c_compiler", lambda: Compiler((zig, "cc"), "SCALY_CC"))
  assert gbench.compiler() == (zig, "c++")
  monkeypatch.setattr(gbench, "find_c_compiler", lambda: Compiler(("cc",), "PATH"))
  assert gbench.compiler() == ("unrelated-clang++",)


def test_dispatch_metrics_include_stack_scratch_and_exclude_index_arithmetic() -> None:
  matrix = sc.Expr.const(np.arange(8.0).reshape(4, 2))

  @sc.function("metric_workspace_inner")
  def inner(x: sc.Vector2d) -> Annotated[sc.AnyTensor, "y"]:
    hidden = matrix @ x
    return (hidden * hidden).sum().reshape((1,)).block()

  @sc.function("metric_workspace_outer")
  def outer(y: sc.Vector2d) -> Annotated[sc.AnyTensor, "z"]:
    return inner(y) + 1

  @sc.function("metric_workspace_vmap")
  def mapped(z: Annotated[sc.VectorXd, 8]) -> Annotated[sc.AnyTensor, "y"]:
    return _mapped_call(outer, 4, [(z, 0, 2)])

  # The inner callee keeps its values in scalars, so the call-output slot is the only scratch. The 25
  # operations are floating point only: integer multiply/add nodes used in generated subscripts do not count.
  assert _dispatch_metrics(mapped.instantiate(), render_c_module(mapped).program) == (4, 1, 25)


@pytest.mark.parametrize("stages", [1, 5])
def test_dispatch_metrics_follow_hoisted_callees_and_exclude_the_prologue(stages: int) -> None:
  @sc.function("metric_hoist_stage")
  def stage(inputs: sc.Tup[Annotated[sc.Vector3d, "x"], Annotated[sc.VectorXd, 9, "w"]]) -> Annotated[sc.AnyTensor, "y"]:
    x, w = inputs
    return (w.reshape((3, 3)).exp() @ x).sin().block()

  @sc.function("metric_hoist_map")
  def mapped(inputs: sc.Tup[Annotated[sc.VectorXd, 3 * stages, "z"], Annotated[sc.VectorXd, 9, "weights"]]) -> Annotated[sc.AnyTensor, "y"]:
    z, weights = inputs
    return _mapped_call(stage, stages, [(z, 0, 3), (weights, 0, 0)])

  program = render_c_module(mapped, vector_width=1).program
  (dispatch,) = [node for node in walk_program(program) if node.op == ProgramOp.FOR and node.args[0].attrs.get("mapped")]
  assert any(node.op == ProgramOp.EXP for node in walk_program(program))
  assert not any(node.op == ProgramOp.EXP for node in walk_program(dispatch))
  # The nine exponentials computed before the loop stay live through every trip.
  assert _dispatch_metrics(mapped.instantiate(), program) == (stages, 9, 21)


def _retained_dispatch(mapped: sc.Function, stage: ProgramNode, width: int, *indices: ProgramNode) -> ProgramNode:
  z = p.buffer("z", sc.dtypes.float64, (4 * width,))
  y = p.buffer("y", sc.dtypes.float64, (4 * width,))
  offset = p.mul(p.var("i"), p.const_int(width))
  call = p.call(stage.attrs["name"], [p.view(z, [offset]), p.view(y, [offset])])
  call = ProgramNode(call.op, call.args, {**call.attrs, "n_in": 1, "n_out": 1}, dtype=call.dtype)
  dispatch = p.for_(p.range_("i", 0, 4), [*indices, call])
  return p.program([stage, p.proc(mapped.name, [z, y], [dispatch])])


def test_dispatch_metrics_allow_scheduled_indices_before_a_mapped_call() -> None:
  @sc.function("metric_scheduled_stage")
  def stage(x: sc.Vector2d) -> Annotated[sc.AnyTensor, "y"]:
    return (2.0 * x + x.sin()).block()

  @sc.function("metric_scheduled_map")
  def mapped(z: Annotated[sc.VectorXd, 8]) -> Annotated[sc.AnyTensor, "y"]:
    return _mapped_call(stage, 4, [(z, 0, 2)])

  proc = lower_function(stage).args[-1]
  scheduled = p.assign("v0", p.const_int(0), declare=True)
  changed = _retained_dispatch(mapped, proc, 2, scheduled)
  assert _dispatch_metrics(mapped.instantiate(), changed) == (4, 0, 6)


def test_dispatch_metrics_include_spilled_nested_call_output() -> None:
  @sc.function("metric_spill_inner")
  def inner(x: Annotated[sc.VectorXd, 1024]) -> Annotated[sc.AnyTensor, "y"]:
    return (x * x).block()

  @sc.function("metric_spill_outer")
  def outer(y: Annotated[sc.VectorXd, 1024]) -> Annotated[sc.AnyTensor, "z"]:
    return inner(y) + 1

  @sc.function("metric_spill_vmap")
  def mapped(z: Annotated[sc.VectorXd, 2048]) -> Annotated[sc.AnyTensor, "y"]:
    return _mapped_call(outer, 2, [(z, 0, 1024)])

  module = render_c_module(mapped, frame_budget=0)
  assert module.workspace_size > 0
  assert _dispatch_metrics(mapped.instantiate(), module.program) == (2, 1024, 2048)


def test_dispatch_metrics_count_shared_scalar_arithmetic_once() -> None:
  @sc.function("metric_shared_stage")
  def stage(x: sc.Vector1d) -> Annotated[sc.AnyTensor, "y"]:
    shared = x[0].sin()
    return sc.stack([shared * shared, shared + 1])

  @sc.function("metric_shared_vmap")
  def mapped(z: sc.Vector4d) -> Annotated[sc.AnyTensor, "y"]:
    return _mapped_call(stage, 4, [(z, 0, 1)])

  assert _dispatch_metrics(mapped.instantiate(), render_c_module(mapped).program) == (4, 0, 3)


def test_store_pairs_preserve_dispatch_arithmetic() -> None:
  @sc.function("metric_pair_stage")
  def stage(x: sc.Vector3d) -> Annotated[sc.AnyTensor, "y"]:
    return (x * x).scalar()

  @sc.function("metric_pair_map")
  def mapped(z: Annotated[sc.VectorXd, 12]) -> Annotated[sc.AnyTensor, "y"]:
    return _mapped_call(stage, 4, [(z, 0, 3)])

  stages = {}
  lower_function(stage, observe=stages.__setitem__, vector_width=1)
  before, paired, prepared = (stages[name] for name in ("pass:pack_workspace", "pass:coalesce_stores", "pass:prepare_scalar"))
  assert not any(node.op == ProgramOp.STORE_PAIR for node in walk_program(before))
  assert any(node.op == ProgramOp.STORE_PAIR for node in walk_program(paired))
  assert [_dispatch_metrics(mapped.instantiate(), _retained_dispatch(mapped, program.args[-1], 3)) for program in (before, paired, prepared)] == [
    (4, 0, 3)
  ] * 3


def test_dispatch_metrics_handle_unit_and_mixed_trip_counts() -> None:
  @sc.function("metric_scalar_stage")
  def stage(x: sc.Vector1d) -> Annotated[sc.AnyTensor, "y"]:
    return x * x

  @sc.function("metric_unit_vmap")
  def unit(z: sc.Vector5d) -> Annotated[sc.AnyTensor, "y"]:
    return _mapped_call(stage, 1, [(z, 0, 1)])

  @sc.function("metric_mixed_vmap")
  def mixed(z: sc.Vector5d) -> Annotated[sc.AnyTensor, "y"]:
    return sc.concat([_mapped_call(stage, 2, [(z, 0, 1)]), _mapped_call(stage, 3, [(z, 2, 1)])])

  assert _dispatch_metrics(unit.instantiate(), render_c_module(unit).program) == (1, 0, 1)
  assert _dispatch_metrics(mixed.instantiate(), render_c_module(mixed).program) == (3, 0, 1)

  @sc.function("metric_heavy_stage")
  def heavy(x: sc.Vector1d) -> Annotated[sc.AnyTensor, "y"]:
    return ((x * x + x) * x).sin()

  @sc.function("metric_weighted_vmap")
  def weighted(z: sc.Vector5d) -> Annotated[sc.AnyTensor, "y"]:
    return sc.concat([_mapped_call(heavy, 2, [(z, 0, 1)]), _mapped_call(stage, 3, [(z, 2, 1)])])

  assert _dispatch_metrics(weighted.instantiate(), render_c_module(weighted).program) == (2, 0, 4)


def test_unit_dispatch_excludes_an_unmapped_top_level_call() -> None:
  @sc.function("metric_unit_stage")
  def stage(x: sc.Vector1d) -> Annotated[sc.AnyTensor, "y"]:
    return (x * x).block()

  @sc.function("metric_unmapped_stage")
  def other(x: sc.Vector1d) -> Annotated[sc.AnyTensor, "y"]:
    return ((x + 1) * (x + 2)).block()

  @sc.function("metric_unit_with_call")
  def root(z: sc.Vector1d) -> Annotated[sc.AnyTensor, "y"]:
    return _mapped_call(stage, 1, [(z, 0, 1)]) + other(z)

  assert _dispatch_metrics(root.instantiate(), render_c_module(root).program) == (1, 1, 1)


def test_sweep_cells_live_next_to_the_selected_csv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  from types import SimpleNamespace
  from benchmarks.harness import sweep

  cells = []

  def run_cell(problem, size, backend, out_dir, **kwargs):
    cells.append((problem, size, backend, out_dir, kwargs))
    return [sweep.row(problem=problem, size=size, backend=backend, compile_status="ok", runtime_status="ok")], None

  class Pool:
    def __init__(self, **kwargs):
      pass

    def __enter__(self):
      return self

    def __exit__(self, *args):
      pass

    def submit(self, function, *args):
      return SimpleNamespace(result=lambda: function(*args))

  monkeypatch.chdir(tmp_path)
  monkeypatch.setattr(sweep, "ProcessPoolExecutor", Pool)
  monkeypatch.setattr(sweep, "run_cell", run_cell)
  monkeypatch.setattr(sweep, "collect", lambda *args: {})
  monkeypatch.setattr(sweep, "write", lambda *args: None)
  args = SimpleNamespace(
    repetitions=3,
    headline=False,
    order_seed=0,
    casadi_transform=True,
    out=Path("custom") / "measurements.csv",
    problems=["chain"],
    sizes=[3],
    backends=["scaly"],
    codegen_timeout=1.0,
    compile_timeout=1.0,
    max_source_mb=1.0,
    benchmark_min_time="0.01s",
  )

  assert sweep.run_sweep(args, [])
  assert len(cells) == 3
  assert [cell[3] for cell in cells] == [args.out.parent / f"repeat_{i}" / "chain" / "scaly_M3" for i in range(1, 4)]
  assert args.out.with_suffix(".summary.csv").is_file()


def test_a_generated_cell_fills_every_code_generation_column(tmp_path: Path) -> None:
  """A cell stopped before compiling still writes every column code generation measures. The CSV
  writer refuses a value whose column is missing from ``FIELDS``."""
  import csv

  (result,), _ = run_cell(
    "race_cars",
    5,
    "scaly",
    tmp_path / "cell",
    codegen_timeout=300,
    compile_timeout=60,
    max_source_mb=0.0,
    benchmark_min_time="0.1s",
  )
  assert result["compile_status"] == "skipped_size"
  out = tmp_path / "cells.csv"
  with out.open("w", newline="") as fp:
    writer = csv.DictWriter(fp, fieldnames=FIELDS)
    writer.writeheader()
    writer.writerow(result)
  with out.open(newline="") as fp:
    written = next(csv.DictReader(fp))
  measured = (
    "layout",
    "codegen_ms",
    "build_ms",
    "render_ms",
    "source_bytes",
    "source_constant_bytes",
    "source_lines",
    "input_bytes",
    "output_bytes",
    "workspace_bytes",
    "state_bytes",
    "frame_bytes",
    "vector_width",
    "argument_pointers",
    "result_pointers",
    "dispatch_trip_count",
    "dispatch_workspace",
    "dispatch_arithmetic",
    "coloring_width",
    "nnz",
  )
  assert [column for column in measured if written[column] == ""] == []


def test_descriptor_kernel_exposes_carried_hessian_coloring_width() -> None:
  @sc.function("sweep_width_fixture")
  def primal(x: sc.Vector3d) -> Annotated[sc.AnyTensor, "y"]:
    return x[0] * x[0] + x[1] * x[2]

  hessian = sc.sparse_hessian(primal, "y", "x").instantiate()
  hess_sparsity = _value_order(hessian)
  descriptor = SimpleNamespace(name="sweep_width_fixture", hess=hessian, hess_sparsity=hess_sparsity)
  solver = cast(sc.Solver, SimpleNamespace(function=SimpleNamespace(instantiate=lambda: SimpleNamespace(descriptor=descriptor))))  # ty: ignore[disjoint-cast]

  _, sparsity, coloring_width = _descriptor_kernel(solver, "hess")

  assert sparsity == hess_sparsity
  assert coloring_width == hessian.output_coloring_widths[0]
  assert coloring_width == 2


@pytest.mark.parametrize(("kind", "oracle"), [("jac", "nlp_jac_g"), ("hess", "nlp_hess_l")])
def test_casadi_descriptor_kernel_shares_repeated_subexpressions_under_cse(kind: str, oracle: str) -> None:
  import casadi as ca

  def build(cse: bool):
    x, p = ca.MX.sym("x", 2), ca.MX.sym("p")

    def shared():
      return ca.sin(x[0] * x[1] + p)

    cost = shared() * shared() + x[0]
    constraints = ca.vertcat(shared() + x[1], shared() * x[0])
    return _casadi_descriptor_kernel(ca, f"sweep_cse_{kind}_{cse}", x, p, cost, constraints, kind, expand=False, cse=cse)

  plain, shared = build(False), build(True)
  assert plain.name() == shared.name() == oracle
  assert shared.n_instructions() < plain.n_instructions()
  args = [np.array([0.3, -0.7]), 0.2, *([1.0, np.array([0.5, -1.5])] if kind == "hess" else [])]
  for expected, actual in zip(plain.call(args), shared.call(args), strict=True):
    np.testing.assert_allclose(np.array(actual), np.array(expected), rtol=1e-14, atol=1e-14)


def test_casadi_output_metadata_tracks_jacobian_output_and_full_layout() -> None:
  import casadi as ca

  x, p = ca.MX.sym("x", 2), ca.MX.sym("p")
  constraints = ca.vertcat(x[0] + p, x[0] + x[1] * x[1])
  fn = _casadi_descriptor_kernel(
    ca,
    "sweep_metadata_jac",
    x,
    p,
    ca.dot(x, x),
    constraints,
    "jac",
    expand=False,
  )

  metadata = _casadi_output_metadata(fn, "jac")

  assert fn.name_in() == ["x", "p"]
  assert fn.name_out() == ["g", "jac_g_x"]
  assert metadata["output_index"] == 1
  assert metadata["requested_output_indices"] == (1,)
  assert metadata["output_names"] == ("g", "jac_g_x")
  assert metadata["layout"] == "full"
  assert metadata["n_rows"] == 2
  assert metadata["n_cols"] == 2
  assert metadata["nnz"] == 3
  assert metadata["rows"] == (0, 1, 1)
  assert metadata["cols"] == (0, 0, 1)


def test_casadi_hessian_metadata_and_values_use_upper_triangle() -> None:
  import casadi as ca

  x, p = ca.MX.sym("x", 2), ca.MX.sym("p")
  lam_f, lam_g = ca.MX.sym("lam_f"), ca.MX.sym("lam_g", 2)
  cost = x[0] * x[0] + x[0] * x[1] + p * x[1]
  constraints = ca.vertcat(x[0] * x[1], x[1] * x[1])
  fn = _casadi_descriptor_kernel(ca, "sweep_metadata_hess", x, p, cost, constraints, "hess", expand=False)
  metadata = _casadi_output_metadata(fn, "hess")
  dense = ca.Function(
    "sweep_metadata_hess_dense",
    [x, p, lam_f, lam_g],
    [ca.hessian(lam_f * cost + ca.dot(lam_g, constraints), x)[0]],
  )
  values = fn(np.array([0.3, -0.4]), np.array([0.2]), np.array(1.1), np.array([0.7, -0.5]))
  compact = np.asarray(values.nonzeros(), dtype=np.float64)
  expected = np.asarray(dense(0.3, 0.2, 1.1, [0.7, -0.5]), dtype=np.float64)
  rows = cast(tuple[int, ...], metadata["rows"])
  cols = cast(tuple[int, ...], metadata["cols"])
  layout = cast(str, metadata["layout"])

  assert fn.name_in() == ["x", "p", "lam_f", "lam_g"]
  assert fn.name_out() == ["triu_hess_gamma_x_x"]
  assert metadata["output_index"] == 0
  assert metadata["requested_output_indices"] == (0,)
  assert metadata["output_names"] == ("triu_hess_gamma_x_x",)
  assert metadata["layout"] == "upper"
  assert all(row <= col for row, col in zip(rows, cols, strict=True))
  check_dense_reference(
    compact,
    rows,
    cols,
    expected,
    (2, 2),
    label="casadi_hess",
    layout=layout,
  )


def test_dense_reference_checks_coordinates_and_declared_layout() -> None:
  expected = np.array([[1.0, 2.0], [3.0, 4.0]])
  check_dense_reference(
    [1.0, 2.0, 3.0, 4.0],
    (0, 0, 1, 1),
    (0, 1, 0, 1),
    expected,
    expected.shape,
    label="full",
    layout="full",
  )
  check_dense_reference([1.0, 3.0, 4.0], (0, 1, 1), (0, 0, 1), expected, expected.shape, label="lower", layout="lower")
  check_dense_reference([1.0, 2.0, 4.0], (0, 0, 1), (0, 1, 1), expected, expected.shape, label="upper", layout="upper")
  sparse_expected = np.array([[1.0, 0.0], [0.0, 3.0]])
  check_dense_reference([1.0, 3.0], (0, 1), (0, 1), sparse_expected, sparse_expected.shape, label="sparse-lower", layout="lower")
  check_dense_reference([1.0, 3.0], (0, 1), (0, 1), sparse_expected, sparse_expected.shape, label="sparse-upper", layout="upper")

  with pytest.raises(RuntimeError, match=r"full: dense\[1,0\]"):
    check_dense_reference([1.0, 2.0, 9.0, 4.0], (0, 0, 1, 1), (0, 1, 0, 1), expected, expected.shape, label="full")
  with pytest.raises(RuntimeError, match="upper layout contains a lower-triangle coordinate"):
    check_dense_reference([3.0], (1,), (0,), expected, expected.shape, label="upper", layout="upper")
  with pytest.raises(ValueError, match="unsupported dense-reference layout"):
    check_dense_reference([1.0], (0,), (0,), expected, expected.shape, label="bad", layout="diagonal")
  with pytest.raises(RuntimeError, match=r"omitted: dense\[1,0\]"):
    check_dense_reference([1.0, 3.0], (0, 1), (0, 1), np.array([[1.0, 2.0], [2.0, 3.0]]), (2, 2), label="omitted", layout="lower")


def test_dense_reference_streams_sparse_triangle_without_dense_allocation(monkeypatch: pytest.MonkeyPatch) -> None:
  def forbid(*args, **kwargs):
    raise AssertionError("dense result or triangle mask allocation")

  monkeypatch.setattr(np, "zeros", forbid)
  monkeypatch.setattr(np, "ones", forbid)
  monkeypatch.setattr(np, "tri", forbid)
  expected = np.array([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]])
  n_cols = expected.shape[1]
  original_isnan = np.isnan

  def guarded_isnan(value, *args, **kwargs):
    value_array = np.asarray(value)
    if value_array.size > n_cols:
      raise AssertionError("np.isnan received more than one expected row")
    return original_isnan(value, *args, **kwargs)

  monkeypatch.setattr(np, "isnan", guarded_isnan)
  check_dense_reference([1.0, 2.0, 3.0], (0, 1, 2), (0, 1, 2), expected, expected.shape, label="streamed", layout="lower")


def test_compiled_driver_checks_casadi_result_index_and_kernel_input_order(tmp_path: Path) -> None:
  header = """
#pragma once
#ifdef __cplusplus
extern "C" {
#endif
int nlp_jac_g(const double** arg, double** res, int* iw, double* w, int mem);
#ifdef __cplusplus
}
#endif
"""
  source = """
#include "casadi_jac_fixture.h"
int nlp_jac_g(const double** arg, double** res, int*, double*, int) {
  if (!arg[0] || !arg[1] || arg[0][0] != 2.0 || arg[1][0] != 3.0) return 11;
  if (res[0] != 0 || !res[1]) return 12;
  res[1][0] = arg[0][0];
  res[1][1] = arg[1][0];
  return 0;
}
"""

  info = {
    "symbol": "nlp_jac_g",
    "backend": "casadi_mx",
    "source": Path("casadi_jac_fixture.c"),
    "header": "casadi_jac_fixture.h",
    "inputs": (("first", sc.TensorType((1,))), ("second", sc.TensorType((1,)))),
    "outputs": {1: sc.TensorType((2,))},
    "real_work_count": 5,
    "integer_work_count": 2,
    "arg_size": 4,
    "res_size": 3,
    "benchmark": "BM_CompiledCasadiJacFixture",
  }
  (tmp_path / info["header"]).write_text(header)
  (tmp_path / info["source"]).write_text(source)
  paths, _ = write_inputs(tmp_path, info["inputs"], ((np.array([2.0]), np.array([3.0])),))
  gbench.write_cpp(info, tmp_path, paths)
  compile_status, _, note = gbench.compile_kernel(info, tmp_path, timeout=60)
  assert compile_status == "ok", note
  gbench.write_outputs(tmp_path)
  (actual,) = read_outputs(tmp_path / "output_0.bin", info)
  np.testing.assert_array_equal(actual, [2.0, 3.0])


def test_dispatch_workspace_counts_promoted_lane_scratch():
  @sc.function("metric_lane_stage")
  def stage(x: Annotated[sc.VectorXd, 12]) -> Annotated[sc.Matrix33d, "y"]:
    matrix = x.reshape((3, 4))
    return (matrix @ matrix.T).sin().block()

  @sc.function("metric_lane_map")
  def mapped(z: Annotated[sc.VectorXd, 60]) -> Annotated[sc.VectorXd, 45, "y"]:
    return sc.vmap(stage, 5)(z).ravel()

  assert _dispatch_metrics(mapped.instantiate(), render_c_module(mapped, vector_width=1).program) == (5, 0, 81)
  assert _dispatch_metrics(mapped.instantiate(), render_c_module(mapped, vector_width=2).program) == (5, 18, 81)
