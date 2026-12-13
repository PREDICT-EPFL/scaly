"""Build, check and time one generated Scaly Function through its pointer ABI."""

from __future__ import annotations

from collections.abc import Callable
import csv
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np

from benchmarks.harness import ROOT, compiler_version, object_bytes
from benchmarks.harness.provenance import collect, write
from scaly import Function, TensorType
from scaly.codegen.abi import c_ident
from scaly.codegen.external import compile_library
from scaly.codegen.jit import _host_recipe, _render_native, compile_flags
from scaly.codegen.toolchain import cache_root, find_c_compiler, no_gather_flags, no_slp_flags, vector_libm_flags
from scaly.function.concrete import ConcreteFunction
from scaly.function.model import as_concrete
from scaly.ir.layout import DenseLayout

DEFAULT_BUDGET = 0.1
DRIVER = Path(__file__).with_name("function_driver.c")


@dataclass(frozen=True)
class Case:
  """A function, positional arguments for each call, and a check of its raw output leaves.

  Set `flat_inputs` when the inputs are already listed in ABI leaf order, as in a sweep cell.
  """

  name: str
  function: Function | ConcreteFunction
  inputs: tuple[tuple[Any, ...], ...]
  check: Callable[[int, tuple[np.ndarray, ...]], None]
  input_description: str = ""
  state_bytes: int = 0
  flat_inputs: bool = False


def _record(name: str, cache: Path | None = None) -> dict[str, Any]:
  cache = (cache if cache is not None else cache_root()).resolve()
  return dict(
    name=name,
    status="ok",
    note="",
    generate_ms=None,
    compile_ms=None,
    link_ms=None,
    source_bytes=None,
    object_bytes=None,
    input_bytes=None,
    output_bytes=None,
    workspace_bytes=None,
    frame_bytes=None,
    stack_bytes=None,
    state_bytes=0,
    input_description="",
    input_hashes=[],
    runs=[],
    compiler=None,
    compile_flags=[],
    recipe=None,
    cache_dir=str(cache),
    cache_entries=sum(1 for _ in cache.iterdir()) if cache.exists() else 0,
  )


def _save(out_dir: Path, record: dict[str, Any]) -> dict[str, Any]:
  (out_dir / "record.json").write_text(json.dumps(record, indent=2) + "\n")
  return record


def _run(command: list[str], out_dir: Path) -> None:
  subprocess.run(command, cwd=out_dir, check=True, capture_output=True, text=True)


def _note(exc: Exception) -> str:
  if isinstance(exc, subprocess.CalledProcessError):
    return f"{exc}\n{(exc.stderr or exc.stdout or '').strip()}".rstrip()
  return f"{type(exc).__name__}: {exc}"


def _write_inputs(fun: ConcreteFunction, case: Case, out_dir: Path) -> list[str]:
  hashes = []
  for index, args in enumerate(case.inputs):
    values = fun.input_tree.unflatten(args) if case.flat_inputs else args
    arrays = fun.input_tree.flatten_numerical(values, case.name)
    with (out_dir / f"input_{index}.bin").open("wb") as file:
      digest = hashlib.sha256()
      for array, layout in zip(arrays, fun.input_tree.layouts, strict=True):
        data = (array.ravel(order="K") if isinstance(layout, DenseLayout) else array).tobytes()
        file.write(data)
        digest.update(data)
    hashes.append(digest.hexdigest())
  return hashes


def _read_outputs(path: Path, types: tuple[TensorType, ...]) -> tuple[np.ndarray, ...]:
  values = []
  with path.open("rb") as file:
    for type_ in types:
      values.append(np.fromfile(file, dtype=type_.dtype.numpy(), count=type_.storage_size).reshape(type_.storage_shape))
  return tuple(values)


def _measure(case: Case, out_dir: Path, budget: float, record: dict[str, Any]) -> dict[str, Any]:
  record.update(name=case.name, state_bytes=case.state_bytes, input_description=case.input_description)
  failure = "generate_fail"
  try:
    if sys.platform not in ("linux", "darwin"):
      raise RuntimeError("the native function benchmark supports Linux and macOS")
    fun = as_concrete(case.function)
    if not case.inputs:
      raise ValueError("a benchmark case needs at least one input set")
    record["input_hashes"] = _write_inputs(fun, case, out_dir)
    input_sizes = [t.storage_size * t.dtype.numpy().itemsize for t in fun.input_tree.types]
    output_sizes = [t.storage_size * t.dtype.numpy().itemsize for t in fun.output_tree.types]
    record.update(input_bytes=sum(input_sizes), output_bytes=sum(output_sizes))

    compiler = find_c_compiler()
    if compiler is None:
      raise RuntimeError("no C compiler found")
    cc = compiler.command
    recipe = _host_recipe(cc)
    flags = (*compile_flags(recipe), *no_gather_flags(cc), *no_slp_flags(cc), *vector_libm_flags(cc, recipe.vector_libm), "-fPIC")
    record.update(compiler=compiler_version(*cc), compile_flags=list(flags))

    started = time.perf_counter()
    module = _render_native(fun, cc)
    source = module.body.encode()
    (out_dir / module.source_name).write_bytes(source)
    record.update(
      generate_ms=(time.perf_counter() - started) * 1000,
      source_bytes=len(source),
      workspace_bytes=module.workspace_size,
      frame_bytes=module.frame_bytes,
      recipe=asdict(module.recipe),
    )

    failure = "compile_fail"
    started = time.perf_counter()
    _run([*cc, *flags, "-c", module.source_name, "-o", "kernel.o"], out_dir)
    external = [obj for build in module._library_builds for obj in compile_library(build, cc)]
    link_flags = module.link_flags
    record.update(compile_ms=(time.perf_counter() - started) * 1000, object_bytes=object_bytes(out_dir / "kernel.o")[0])
    _run([*cc, "-std=c11", "-O2", "-pthread", f"-DENTRY={c_ident(fun.name)}_abi", "-c", str(DRIVER), "-o", "driver.o"], out_dir)

    failure = "link_fail"
    started = time.perf_counter()
    # Resolve imports before the stack probe, as the JIT loader does.
    eager_binding = ("-Wl,-z,now",) if sys.platform == "linux" else ()
    _run([*cc, "-pthread", *eager_binding, "driver.o", "kernel.o", *external, *link_flags, "-lm", "-o", "driver"], out_dir)
    record["link_ms"] = (time.perf_counter() - started) * 1000

    failure = "correctness_fail"
    metadata = [len(case.inputs), len(input_sizes), len(output_sizes), module.workspace_size, *input_sizes, *output_sizes]
    (out_dir / "metadata.txt").write_text(" ".join(map(str, metadata)) + "\n")
    _run(["./driver", "check"], out_dir)
    record["stack_bytes"] = int((out_dir / "stack.txt").read_text())
    errors = []
    for index in range(len(case.inputs)):
      try:
        case.check(index, _read_outputs(out_dir / f"output_{index}.bin", fun.output_tree.types))
      except AssertionError as exc:
        errors.append(f"input {index}: {exc}")
    if errors:
      raise AssertionError("\n".join(errors))

    failure = "timing_fail"
    _run(["./driver", "time", str(budget)], out_dir)
    lines = (out_dir / "runs.txt").read_text().splitlines()
    runs = []
    for index, (digest, line) in enumerate(zip(record["input_hashes"], lines, strict=True)):
      median, minimum, calls = line.split()
      runs.append(dict(index=index, inputs_sha256=digest, median_ns=float(median), min_ns=float(minimum), calls=int(calls)))
    record["runs"] = runs
  except Exception as exc:
    record.update(status=failure, note=_note(exc))
  return _save(out_dir, record)


def _validate_budget(budget: float) -> None:
  if not math.isfinite(budget) or budget <= 0:
    raise ValueError("budget must be finite and positive")


def measure(case: Case, out_dir: Path, budget: float = DEFAULT_BUDGET) -> dict[str, Any]:
  """Build in this process, record the checked native calls and retain their artifacts."""
  _validate_budget(budget)
  out_dir = out_dir.resolve()
  out_dir.mkdir(parents=True, exist_ok=True)
  return _measure(case, out_dir, budget, _record(case.name))


def _measure_spec() -> None:
  from benchmarks.cases import parse_spec

  spec, directory, budget = sys.argv[1:]
  out_dir = Path(directory)
  record = _record(spec)
  try:
    case = parse_spec(spec)()
  except Exception as exc:
    _save(out_dir, {**record, "status": "case_fail", "note": _note(exc)})
    return
  _measure(case, out_dir, float(budget), record)


def run_fresh(spec: str, out_dir: Path, budget: float = DEFAULT_BUDGET, *, cache: Path | None = None) -> dict[str, Any]:
  """Run one case in a fresh process, with a new cache unless a directory is supplied."""
  _validate_budget(budget)
  out_dir = out_dir.resolve()
  out_dir.mkdir(parents=True, exist_ok=True)
  cache = Path(tempfile.mkdtemp(prefix="cache-", dir=out_dir)) if cache is None else cache.resolve()
  cache.mkdir(parents=True, exist_ok=True)
  command = [sys.executable, "-c", "from benchmarks.harness.function import _measure_spec; _measure_spec()", spec, str(out_dir), str(budget)]
  record = _record(spec, cache)
  try:
    subprocess.run(command, cwd=ROOT, env={**os.environ, "SCALY_CACHE_DIR": str(cache)}, check=True, capture_output=True, text=True)
  except (OSError, subprocess.CalledProcessError) as exc:
    return _save(out_dir, {**record, "status": "case_fail", "note": _note(exc)})
  return json.loads((out_dir / "record.json").read_text())


def write_summary(out_dir: Path, records: list[dict[str, Any]], cli_args: list[str]) -> None:
  """Write one CSV row per input set and capture the benchmark host's provenance."""
  path = out_dir / "functions.csv"
  fields = [key for key in records[0] if key not in ("runs", "input_hashes")]
  with path.open("w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=[*fields, "index", "inputs_sha256", "median_ns", "min_ns", "calls"])
    writer.writeheader()
    for record in records:
      base = {key: record[key] for key in fields}
      base["compile_flags"] = json.dumps(base["compile_flags"])
      base["recipe"] = json.dumps(base["recipe"])
      runs = record["runs"] or [dict(index=i, inputs_sha256=digest) for i, digest in enumerate(record["input_hashes"])]
      for run in runs or [{}]:
        writer.writerow({**base, **run})
  compiler = find_c_compiler()
  write(path, collect(ROOT, compiler.command if compiler else "cc", cli_args))
