"""Measure one case at one size: build and render its Function, check its outputs, then time it."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from functools import partial
import hashlib
import multiprocessing
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import numpy as np

import scaly as sc
from scaly.codegen.abi import c_ident
from scaly.codegen.aot import render_c_module
from scaly.codegen.external import export_libraries
from scaly.codegen.toolchain import VectorWidth, native_recipe
from scaly.function.concrete import ConcreteFunction
from scaly.function.model import as_concrete
from scaly.ir.layout import DenseLayout, Layout
from scaly.solvers.paths import solver_loadable
from benchmarks.harness import constant_tables, gbench, object_bytes, object_constant_symbols, vector_libm
from benchmarks.harness.case import Case
from benchmarks.harness.dispatch import dispatch_metrics

FIELDS = [
  "process_id",
  "repetition",
  "order",
  "case",
  "size",
  "layout",
  "codegen_ms",
  "source_bytes",
  "source_constant_bytes",
  "executable_bytes",
  "executable_constant_bytes",
  "source_lines",
  "input_index",
  "inputs_sha256",
  "input_bytes",
  "output_bytes",
  "workspace_bytes",
  "state_bytes",
  "stack_bytes",
  "frame_bytes",
  "vector_width",
  "argument_pointers",
  "result_pointers",
  "dispatch_trip_count",
  "dispatch_workspace",
  "dispatch_arithmetic",
  "coloring_width",
  "nnz",
  "compile_ms",
  "kernel_compile_ms",
  "wrapper_compile_ms",
  "link_ms",
  "compile_status",
  "runtime_ns",
  "runtime_status",
  "note",
  "build_ms",
  "render_ms",
]


def row(**values) -> dict[str, object]:
  out: dict[str, object] = {field: "" for field in FIELDS}
  out.update({"size": 0, "compile_status": "", "runtime_status": "", **values})
  return out


@dataclass(frozen=True)
class Rendered:
  """A Function rendered into a cell directory, as the wrapper, the compile step and the output reader use it.

  ``sources`` lists each C file relative to the cell with its own compile flags: the function's
  source first, then those of the C libraries it calls. ``link`` holds those libraries' link flags.
  Each input and output leaf has its stored type and its layout.
  """

  symbol: str
  header: str
  sources: tuple[tuple[str, tuple[str, ...]], ...]
  link: tuple[str, ...]
  inputs: tuple[tuple[str, sc.TensorType, Layout], ...]
  outputs: tuple[tuple[sc.TensorType, Layout], ...]
  workspace_bytes: int
  frame_bytes: int
  vector_width: VectorWidth
  dispatch: tuple[int | str, int | str, int | str]


def render(fun: ConcreteFunction, out_dir: Path) -> Rendered:
  """Write the function's header, source and C libraries into ``out_dir``."""
  module = render_c_module(fun, header_name=f"{fun.name}.h", source_name=f"{fun.name}.c", vector_libm=vector_libm())
  (out_dir / module.header_name).write_text(module.header)
  (out_dir / module.source_name).write_text(module.source)
  sources: list[tuple[str, tuple[str, ...]]] = [(module.source_name, ())]
  link: list[str] = []
  for library in export_libraries(module._libraries, out_dir):
    flags = (
      *(f"-I{path}" for path in library["include_dirs"]),
      *(f"-D{key}" + ("" if value is None else f"={value}") for key, value in library["defines"].items()),
      *library["compile_flags"],
    )
    sources += [(path, flags) for path in library["sources"]]
    link += [*(f"-L{path}" for path in library["library_dirs"]), *(f"-l{name}" for name in library["link"])]
  width = module.recipe.vector_width
  return Rendered(
    symbol=c_ident(fun.name),
    header=module.header_name,
    sources=tuple(sources),
    link=tuple(link),
    inputs=tuple(
      (c_ident(name), sc.TensorType(type_.storage_shape, type_.dtype), layout)
      for name, type_, layout in zip(fun.input_names, fun.input_spec.types, fun.input_spec.layouts, strict=True)
    ),
    outputs=tuple(
      (sc.TensorType(type_.storage_shape, type_.dtype), layout) for type_, layout in zip(fun.output_spec.types, fun.output_spec.layouts, strict=True)
    ),
    workspace_bytes=module.workspace_size,
    frame_bytes=module.frame_bytes,
    # "auto" resolves from the target macros of the flags the kernel is compiled with, which the probe shares
    vector_width=native_recipe(gbench.c_compiler()).vector_width if width == "auto" else width,
    dispatch=dispatch_metrics(module.fun, module.program),
  )


def write_inputs(
  out_dir: Path, inputs: tuple[tuple[str, sc.TensorType, Layout], ...], samples: tuple[tuple[np.ndarray, ...], ...]
) -> tuple[list[tuple[Path, ...]], list[str]]:
  """Write one file per input leaf, a dense matrix column by column, and hash their bytes in ABI order for each sample."""
  if not samples:
    raise ValueError("a case needs at least one input set")
  paths, hashes = [], []
  for index, sample in enumerate(samples):
    files = []
    digest = hashlib.sha256()
    for leaf, ((name, type_, layout), value) in enumerate(zip(inputs, sample, strict=True)):
      array = np.asarray(value, dtype=type_.dtype.numpy())
      if isinstance(layout, DenseLayout):
        array = array.swapaxes(-1, -2)
      if array.size != type_.storage_size:
        raise ValueError(f"input {name!r} has {array.size} values, expected {type_.storage_size}")
      data = array.tobytes()
      path = out_dir / f"sample_{index}_{leaf}_{name}.bin"
      path.write_bytes(data)
      files.append(path)
      digest.update(data)
    paths.append(tuple(files))
    hashes.append(digest.hexdigest())
  return paths, hashes


def read_outputs(path: Path, rendered: Rendered) -> tuple[np.ndarray, ...]:
  """Read the result leaves, with compact sparse values in their declared order."""
  values = []
  with path.open("rb") as file:
    for type_, layout in rendered.outputs:
      array = np.fromfile(file, dtype=type_.dtype.numpy(), count=type_.storage_size)
      values.append(layout.dense_array(array, type_.shape) if isinstance(layout, DenseLayout) else array.reshape(type_.storage_shape))
    if file.read(1):
      raise RuntimeError(f"{path.name} contains extra output bytes")
  return tuple(values)


class CodegenTimeout(RuntimeError):
  pass


@contextlib.contextmanager
def codegen_deadline(seconds: float):
  def handler(signum, frame):  # noqa: ARG001
    raise CodegenTimeout(f"codegen exceeded {seconds:.0f}s")

  if seconds <= 0 or sys.platform == "win32":
    yield
    return
  previous = signal.signal(signal.SIGALRM, handler)
  signal.setitimer(signal.ITIMER_REAL, seconds)
  try:
    yield
  finally:
    signal.setitimer(signal.ITIMER_REAL, 0)
    signal.signal(signal.SIGALRM, previous)


def _send_codegen(connection, function, args, kwargs, finish):
  try:
    result = function(*args, **kwargs)
    if finish is not None:
      # Tell the parent codegen finished before sampling, checking and timing in this process.
      connection.send((True, None))
      result = finish(result)
    connection.send((True, result))
  except Exception as error:
    connection.send((False, error))
  finally:
    connection.close()


def generate_with_deadline(function, args, kwargs, seconds: float, *, finish=None):
  if sys.platform != "win32" or seconds <= 0:
    with codegen_deadline(seconds):
      result = function(*args, **kwargs)
    return result if finish is None else finish(result)
  context = multiprocessing.get_context("spawn")
  receiver, sender = context.Pipe(duplex=False)
  process = context.Process(target=_send_codegen, args=(sender, function, args, kwargs, finish))
  process.start()
  sender.close()
  try:
    if not receiver.poll(seconds):
      raise CodegenTimeout(f"codegen exceeded {seconds:.0f}s")
    ok, result = receiver.recv()
    if ok and finish is not None:
      ok, result = receiver.recv()
    if not ok:
      raise result
    return result
  finally:
    receiver.close()
    process.join(timeout=1)
    if process.is_alive():
      subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True)
      process.terminate()
    process.join()


@dataclass(frozen=True)
class _Generated:
  fun: ConcreteFunction
  rendered: Rendered
  build_ms: float
  render_ms: float


def _generate(case: Case, size: int, out_dir: Path) -> _Generated | str:
  try:
    started = time.perf_counter()
    fun = as_concrete(case.build(size))
    built = time.perf_counter()
    rendered = render(fun, out_dir)
    return _Generated(fun, rendered, (built - started) * 1000, (time.perf_counter() - built) * 1000)
  except CodegenTimeout:
    raise
  except Exception as e:
    return f"{type(e).__name__}: {e}"


def _measure(
  case: Case, size: int, out_dir: Path, compile_timeout: float, max_source_mb: float, benchmark_min_time: str, generated: _Generated | str
) -> list[dict[str, object]]:
  base: dict[str, object] = dict(case=case.name, size=size)
  samples: list[dict[str, object]] = [{}]

  def records(**metrics):
    return [row(**(base | sample | metrics)) for sample in samples]

  if isinstance(generated, str):
    return records(compile_status="codegen_error", runtime_status="skipped", note=generated)
  rendered = generated.rendered
  sources = [(out_dir / path).read_bytes() for path, _ in rendered.sources]
  tables = [length for source in sources for length in constant_tables(source)]
  base.update(
    codegen_ms=f"{generated.build_ms + generated.render_ms:.1f}",
    build_ms=f"{generated.build_ms:.1f}",
    render_ms=f"{generated.render_ms:.1f}",
    source_bytes=sum(len(source) for source in sources),
    source_constant_bytes=sum(tables),
    source_lines=sum(source.count(b"\n") + 1 for source in sources),
    input_bytes=sum(type_.storage_size * type_.dtype.itemsize for _, type_, _ in rendered.inputs),
    output_bytes=sum(type_.storage_size * type_.dtype.itemsize for type_, _ in rendered.outputs),
    workspace_bytes=rendered.workspace_bytes,
    state_bytes=0,
    frame_bytes=rendered.frame_bytes,
    vector_width=rendered.vector_width,
    argument_pointers=len(rendered.inputs),
    result_pointers=len(rendered.outputs),
    dispatch_trip_count=rendered.dispatch[0],
    dispatch_workspace=rendered.dispatch[1],
    dispatch_arithmetic=rendered.dispatch[2],
  )
  try:
    sampled = case.sample(size, generated.fun)
    if unknown := set(sampled.columns) - set(FIELDS):
      raise ValueError(f"the sample names unknown columns {sorted(unknown)}")
  except Exception as e:
    return records(compile_status="not_run", runtime_status="correctness_fail", note=str(e))
  base.update(sampled.columns, state_bytes=sampled.state_bytes)
  samples = [dict(input_index=index) for index in range(len(sampled.inputs))] or [{}]
  try:
    input_paths, hashes = write_inputs(out_dir, rendered.inputs, sampled.inputs)
    for sample, digest in zip(samples, hashes, strict=True):
      sample["inputs_sha256"] = digest
  except Exception as e:
    return records(compile_status="not_run", runtime_status="runtime_error", note=str(e))
  source_mb = sum(len(source) for source in sources) / (1024 * 1024)
  if source_mb > max_source_mb:
    return records(compile_status="skipped_size", runtime_status="skipped", note=f"source {source_mb:.1f} MB > {max_source_mb:.1f} MB")
  gbench.write_cpp(rendered, out_dir, input_paths)

  compile_status, compile_ms, note, timings = gbench.compile_kernel(rendered, out_dir, compile_timeout)
  if compile_status != "ok":
    return records(
      compile_ms=f"{compile_ms:.1f}" if compile_ms is not None else f">{compile_timeout * 1000:.0f}",
      compile_status=compile_status,
      runtime_status="skipped",
      note=note,
    )
  assert compile_ms is not None
  objects = [out_dir / name for name in gbench.objects(rendered)]
  sizes = [object_bytes(path) for path in objects]
  if sum(object_constant_symbols(path) for path in objects) > len(tables):
    raise RuntimeError(f"{out_dir.name}: the objects hold more constant tables than constant_tables found in the sources")
  base.update(
    executable_bytes=sum(total for total, _ in sizes),
    executable_constant_bytes=sum(constants for _, constants in sizes),
    compile_status="ok",
    compile_ms=f"{compile_ms:.1f}",
    **{key: f"{value:.1f}" for key, value in timings.items()},
  )

  try:
    gbench.write_outputs(out_dir)
    if sys.platform in {"linux", "darwin"}:
      stack_bytes = (out_dir / "stack.txt").read_text().splitlines()
      for sample, measured in zip(samples, stack_bytes, strict=True):
        sample["stack_bytes"] = int(measured)
  except Exception as e:
    return records(runtime_status="runtime_error", note=str(e))

  errors = {}
  for index in range(len(samples)):
    try:
      outputs = read_outputs(out_dir / f"output_{index}.bin", rendered)
    except Exception as e:
      return records(runtime_status="runtime_error", note=f"input {index}: {e}")
    try:
      sampled.check(index, outputs)
    except Exception as e:
      errors[index] = str(e)
  if errors:
    return [
      row(
        **base,
        **sample,
        runtime_status="correctness_fail",
        note=f"input {index}: {errors[index]}" if index in errors else f"timing skipped after input {next(iter(errors))} failed its check",
      )
      for index, sample in enumerate(samples)
    ]

  status, runtimes, note = gbench.run_kernel(rendered, out_dir, benchmark_min_time)
  for index, sample in enumerate(samples):
    runtime = runtimes.get(index)
    sample.update(
      runtime_ns=f"{runtime:.1f}" if runtime is not None else "",
      runtime_status="parse_fail" if status == "ok" and runtime is None else status,
      note="benchmark JSON contained no matching iteration" if status == "ok" and runtime is None else note,
    )
  return records()


@contextlib.contextmanager
def _cell_cache(out_dir: Path):
  cache = out_dir / "scaly-cache"
  cache.mkdir()
  previous = os.environ.get("SCALY_CACHE_DIR")
  os.environ["SCALY_CACHE_DIR"] = str(cache)
  try:
    yield
  finally:
    if previous is None:
      os.environ.pop("SCALY_CACHE_DIR")
    else:
      os.environ["SCALY_CACHE_DIR"] = previous


def run_cell(
  case: Case,
  size: int,
  out_dir: Path,
  *,
  codegen_timeout: float,
  compile_timeout: float,
  max_source_mb: float,
  benchmark_min_time: str,
) -> list[dict[str, object]]:
  """Measure ``case`` at ``size`` in ``out_dir``, which starts empty, with its own empty JIT cache.

  Returns one row per input set.
  """
  if missing := [name for name in case.solvers if not solver_loadable(name)]:
    note = f"solver plugin not loadable: {', '.join(missing)}"
    return [row(case=case.name, size=size, compile_status="skipped_solver", runtime_status="skipped", note=note)]
  out_dir = out_dir.resolve()
  if out_dir.exists():
    shutil.rmtree(out_dir)
  out_dir.mkdir(parents=True)
  finish = partial(_measure, case, size, out_dir, compile_timeout, max_source_mb, benchmark_min_time)
  try:
    with _cell_cache(out_dir):
      return generate_with_deadline(_generate, (case, size, out_dir), {}, codegen_timeout, finish=finish)
  except CodegenTimeout as e:
    return [row(case=case.name, size=size, compile_status="codegen_timeout", runtime_status="skipped", note=str(e))]
