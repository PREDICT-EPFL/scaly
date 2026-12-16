"""Compare the mapped and explicit matrix products on la015 before and after staging."""

from __future__ import annotations

from typing import Annotated
import argparse
from importlib.metadata import version
import io
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import tarfile
from unittest.mock import patch

import numpy as np

import scaly as sc
from scaly.codegen import render_c_module
from scaly.codegen.toolchain import LaneCount, no_gather_flags

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from benchmarks.harness import compiler_version, gbench  # noqa: E402
from benchmarks.harness.correctness import write_samples  # noqa: E402
from benchmarks.harness.provenance import collect, require_headline_settings, write  # noqa: E402

REFS = {"base": "ted/implement-issue-71", "head": "HEAD"}
KERNELS = ("mapped", "explicit_product")


def kernels(weights: np.ndarray) -> dict[str, sc.Function]:
  @sc.function
  def layer(x: Annotated[sc.VectorXd, 512]) -> Annotated[sc.VectorXd, 12, 'y']:
    return (sc.const(weights) @ x).block()

  @sc.function
  def mapped(X: Annotated[sc.MatrixXd, (64, 512)]) -> Annotated[sc.MatrixXd, (64, 12), 'Y']:
    return sc.vmap(layer, 64)(X)

  @sc.function
  def explicit_product(X: Annotated[sc.MatrixXd, (64, 512)]) -> Annotated[sc.MatrixXd, (64, 12), 'Y']:
    return X @ sc.const(weights).T

  return {fun.name: fun for fun in (mapped, explicit_product)}


def prepare(directory: Path, name: str, lanes: LaneCount) -> dict:
  directory.mkdir()
  rng = np.random.default_rng(0)
  weights = rng.normal(size=(12, 512))
  values = rng.normal(size=(64, 512))
  expected = values @ weights.T
  module = render_c_module(kernels(weights)[name], cpu="native", lanes=lanes, vector_libm="glibc")
  source = directory / f"{name}.c"
  if len(module.source.encode()) > 50 * 1024**2:
    raise RuntimeError(f"{name} exceeds the 50 MiB source limit")
  source.write_text(module.source)
  header = f"{name}.h"
  (directory / header).write_text(module.header)
  rows, cols = np.indices(expected.shape)
  info = {
    "name": name,
    "backend": "scaly",
    "source": source,
    "header": header,
    "inputs": [("X", values.size)],
    "n_rows": expected.shape[0],
    "n_cols": expected.shape[1],
    "nnz": expected.size,
    "rows": rows.ravel(),
    "cols": cols.ravel(),
    "w_size": module.workspace_size,
    "benchmark": "BM_Matvec",
  }
  paths, expected_path = write_samples(directory, {"X": values}, expected)
  gbench.write_cpp(info, directory, paths, expected_path)
  return info


def gather_flags(cc: tuple[str, ...]) -> tuple[str, ...]:
  flags = no_gather_flags(cc)
  if not flags:
    raise RuntimeError(f"{cc[0]} does not supply the gather flags required for this comparison")
  return flags


def run_cell(directory: Path, name: str, lanes: LaneCount) -> None:
  cc = gbench.c_compiler()
  info = prepare(directory, name, lanes)
  with patch.object(gbench, "c_compiler", return_value=(*cc, *gather_flags(cc))):
    status, _, note = gbench.compile_kernel(info, directory, timeout=180)
  if status != "ok":
    raise RuntimeError(f"{directory} build failed ({status}) {note}")
  before = require_headline_settings(expected_boost=False)
  try:
    status, elapsed, note = gbench.run_kernel(info, directory, "0.1s")
  finally:
    after = require_headline_settings(expected_boost=False)
  result = {"status": status, "cpu_time_ns": elapsed, "note": note, "cpu_before": before, "cpu_after": after}
  (directory / "result.json").write_text(json.dumps(result, indent=2) + "\n")
  if status != "ok" or elapsed is None:
    raise RuntimeError(f"{directory} run failed ({status}) {note}")


def compare(out: Path, lanes: LaneCount) -> None:
  if platform.node() != "la015":
    raise RuntimeError("Run this comparison on la015")
  require_headline_settings(expected_boost=False)
  settings = {
    "SCALY_VECTOR_LIBM": "glibc",
    "SCALY_CC": "gcc",
    "CXX": "clang++",
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "PYTHONHASHSEED": "0",
  }
  revisions = {
    label: subprocess.check_output(["git", "rev-parse", "--verify", f"{ref}^{{commit}}"], cwd=ROOT, text=True).strip() for label, ref in REFS.items()
  }
  out.mkdir(parents=True)
  for label, revision in revisions.items():
    archive = subprocess.check_output(["git", "archive", "--format=tar", revision, "src/scaly"], cwd=ROOT)
    with tarfile.open(fileobj=io.BytesIO(archive)) as sources:
      sources.extractall(out / label, filter="data")

  order = [(label, kernel) for label in REFS for kernel in KERNELS]
  random.Random(0).shuffle(order)
  with patch.dict(os.environ, settings):
    cc = gbench.c_compiler()
    provenance = collect(ROOT, gbench.compiler(), sys.argv)
    flags = gather_flags(cc)
    provenance.update(
      refs=REFS,
      revisions=revisions,
      environment=settings,
      kernel_compiler=cc,
      kernel_compiler_version=compiler_version(*cc),
      kernel_flags=(*flags, "-O3", *gbench.NATIVE_CFLAGS, *gbench.math_flags(*cc)[0]),
      numpy_version=version("numpy"),
      lanes=lanes,
      order=order,
    )
    write(out / "matvec", provenance)

  times: dict[str, dict[str, float]] = {label: {} for label in REFS}
  for label, kernel in order:
    cell = out / label / kernel
    env = {**os.environ, **settings, "PYTHONPATH": str(out / label / "src"), "SCALY_CACHE_DIR": str(cell / "cache")}
    command = [sys.executable, __file__, str(cell), "--lanes", str(lanes), "--kernel", kernel]
    subprocess.run(command, cwd=ROOT, env=env, check=True)
    times[label][kernel] = json.loads((cell / "result.json").read_text())["cpu_time_ns"]

  ratios = {label: runs["mapped"] / runs["explicit_product"] for label, runs in times.items()}
  result = {
    "cpu_time_ns": times,
    "mapped_over_explicit": ratios,
    "head_over_base": {kernel: times["head"][kernel] / times["base"][kernel] for kernel in KERNELS},
    "head_within_2x": ratios["head"] <= 2,
  }
  summary = json.dumps(result, indent=2)
  (out / "matvec.json").write_text(summary + "\n")
  print(summary)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("out_dir", type=Path, help="new directory for source, logs and results")
  parser.add_argument("--lanes", type=lambda value: value if value == "auto" else int(value), default="auto", choices=(1, 2, 4, 8, "auto"))
  parser.add_argument("--base-ref", default=REFS["base"])
  parser.add_argument("--head-ref", default=REFS["head"])
  parser.add_argument("--kernel", choices=KERNELS, help=argparse.SUPPRESS)
  args = parser.parse_args()
  REFS.update(base=args.base_ref, head=args.head_ref)
  out = args.out_dir.resolve()
  if args.kernel:
    run_cell(out, args.kernel, args.lanes)
  else:
    compare(out, args.lanes)


if __name__ == "__main__":
  main()
