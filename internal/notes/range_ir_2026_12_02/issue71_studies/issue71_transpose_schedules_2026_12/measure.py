"""Compare the two 8-by-16 Gram product schedules on la015."""

from __future__ import annotations

from typing import Annotated
import argparse
import csv
from itertools import product
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np

import scaly as sc
from scaly.codegen import render_c_module
from scaly.codegen.toolchain import LaneCount, VectorLibm, no_gather_flags
from scaly.ir.expr import Expr, ExprOp
from scaly.passes.lowering import fusion

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from benchmarks.harness import gbench  # noqa: E402
from benchmarks.harness.correctness import write_samples  # noqa: E402
from benchmarks.harness.provenance import collect, require_headline_settings, write  # noqa: E402


@sc.function("gram")
def gram(a: Annotated[sc.MatrixXd, (8, 16)]) -> Annotated[sc.AnyTensor, 'y']:
  return (a @ a.T).block()


def prepare(directory: Path, schedule: str, lanes: LaneCount, libm: VectorLibm, a: np.ndarray, expected: np.ndarray) -> dict:
  directory.mkdir()
  reads = fusion._reads
  forced = fusion._MANY if schedule == "copied" else fusion._STRIDED

  def force_schedule(node: Expr, lanes: LaneCount) -> list[tuple[Expr, int]]:
    return [(arg, forced if node.op == ExprOp.MATMUL and arg.op == ExprOp.TRANSPOSE else kind) for arg, kind in reads(node, lanes)]

  with patch.object(fusion, "_reads", force_schedule):
    module = render_c_module(gram, cpu="native", lanes=lanes, vector_libm=libm)
  source = directory / "gram.c"
  source.write_text(module.source)
  (directory / "gram.h").write_text(module.header)
  rows, cols = np.indices(expected.shape)
  info = {
    "name": "gram",
    "backend": "scaly",
    "source": source,
    "header": "gram.h",
    "inputs": [("a", a.size)],
    "n_rows": expected.shape[0],
    "n_cols": expected.shape[1],
    "nnz": expected.size,
    "rows": rows.ravel(),
    "cols": cols.ravel(),
    "w_size": module.workspace_size,
    "benchmark": "BM_Gram",
  }
  input_paths, expected_path = write_samples(directory, {"a": a}, expected)
  driver = gbench.write_cpp(info, directory, input_paths, expected_path)
  driver.write_text(
    driver.read_text().replace(
      "  benchmark::Initialize(&argc, argv);",
      """  if (argc == 2 && std::strcmp(argv[1], "--check-only") == 0) {
    std::FILE* dump = std::fopen("actual.bin", "wb");
    if (!dump) return 3;
    const auto written = std::fwrite(g_out_0.data(), sizeof(double), g_out_0.size(), dump);
    return std::fclose(dump) == 0 && written == g_out_0.size() ? 0 : 3;
  }
  benchmark::Initialize(&argc, argv);""",
    )
  )
  return info


def check(directory: Path, expected: np.ndarray) -> bytes:
  result = subprocess.run([str(directory / "benchmark"), "--check-only"], cwd=directory, capture_output=True, timeout=30)
  (directory / "check.log").write_bytes(result.stdout + result.stderr)
  result.check_returncode()
  actual = (directory / "actual.bin").read_bytes()
  np.testing.assert_allclose(np.frombuffer(actual, dtype=np.float64).reshape(expected.shape), expected, rtol=1e-14, atol=1e-14)
  return actual


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("out_dir", type=Path)
  parser.add_argument("--repetitions", type=int, default=1, help="fresh benchmark processes per cell")
  parser.add_argument("--auto", action="store_true", help="time automatic lanes at native width and with widths 4 and 2")
  parser.add_argument("--native-contraction", action="store_true", help="use the compiler's default floating-point contraction policy")
  args = parser.parse_args()
  if args.repetitions < 1:
    parser.error("--repetitions must be positive")

  require_headline_settings(expected_boost=False)
  out = args.out_dir.resolve()
  out.mkdir(parents=True)
  a = np.random.default_rng(71).normal(size=(8, 16))
  expected = a @ a.T
  schedules = ["in_place", "copied"]
  random.Random(0).shuffle(schedules)
  settings: list[tuple[LaneCount, int | None, VectorLibm]] = (
    [("auto", width, "none") for width in (None, 4, 2)]
    if args.auto
    else [(lanes, None, libm) for lanes, libm in product((1, 2, 4, 8), ("none", "glibc"))]
  )
  cells = []
  cxx = (shutil.which("clang++") or "clang++",)
  for c in ("gcc", "clang"):
    cc = (shutil.which(c) or c,)
    base_flags = (*gbench.NATIVE_CFLAGS, *no_gather_flags(cc), *(("-ffp-contract=off",) if not args.native_contraction else ()))
    scalar_reference = None
    for lanes, width, libm in settings:
      flags = (*base_flags, *((f"-DSCALY_LANES={width}",) if width is not None else ()))
      cell = out / c / f"lanes-{lanes}{f'-{width}' if width is not None else ''}" / libm
      cell.mkdir(parents=True)
      with (
        patch.dict(os.environ, SCALY_CC=cc[0], SCALY_VECTOR_LIBM=libm, SCALY_CACHE_DIR=str(cell / "jit")),
        patch.object(gbench, "c_compiler", return_value=cc),
        patch.object(gbench, "compiler", return_value=cxx),
        patch.object(gbench, "NATIVE_CFLAGS", flags),
      ):
        provenance = collect(ROOT, cxx, sys.argv)
        provenance.update(kernel_compiler=cc, kernel_flags=("-O3", *flags, *gbench.math_flags(*cc)[0]), lanes=lanes, override_width=width)
        write(cell / "gram", provenance)
        kernels, checked = {}, {}
        for schedule in schedules:
          directory = cell / schedule
          info = kernels[schedule] = prepare(directory, schedule, lanes, libm, a, expected)
          status, _, note = gbench.compile_kernel(info, directory, timeout=180)
          if status != "ok":
            raise RuntimeError(f"{directory}: {status}: {note}")
          checked[schedule] = check(directory, expected)

      equal = checked["in_place"] == checked["copied"]
      if not args.native_contraction and not equal:
        raise RuntimeError(f"{cell}: the two schedules produced different bits")
      if not args.native_contraction and libm == "none":
        if scalar_reference is None:
          scalar_reference = checked["in_place"]
        elif checked["in_place"] != scalar_reference:
          raise RuntimeError(f"{cell}: changing lane width changed the result bits")
      cells.append((c, lanes, width, libm, cell, kernels, equal))

  lock = Path.home() / ".scaly-measuring"
  while True:
    load = os.getloadavg()
    if not lock.exists() and load[0] < 2:
      try:
        with lock.open("x") as owner:
          owner.write(f"{out.name} pid:{os.getpid()} out:{out}\n")
      except FileExistsError:
        pass
      else:
        break
    print(f"Waiting for the measurement lock and a quiet machine (load {load[0]:.2f})", flush=True)
    time.sleep(5)
  try:
    print(f"Starting timing with load {load[0]:.2f}", flush=True)
    measure(out, cells, schedules, args.repetitions)
  finally:
    lock.unlink()


def measure(out: Path, cells: list, schedules: list[str], repetitions: int) -> None:
  fields = ["compiler", "lanes", "override_width", "libm", "repetition", "first", "in_place_ns", "copied_ns", "bitwise_equal"]
  with (out / "gram.csv").open("w", newline="") as stream:
    results = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    results.writeheader()
    for cell_index, (c, lanes, width, libm, cell, kernels, equal) in enumerate(cells):
      for index in range(repetitions):
        repetition = index + 1
        order = schedules if (cell_index + index) % 2 == 0 else schedules[::-1]

        times = {}
        for schedule in order:
          require_headline_settings(expected_boost=False)
          directory = cell / schedule
          status, elapsed, note = gbench.run_kernel(kernels[schedule], directory, "0.1s")
          for name in ("benchmark.json", "run.log"):
            (directory / name).rename(directory / f"{repetition}-{name}")
          require_headline_settings(expected_boost=False)
          if status != "ok":
            raise RuntimeError(f"{cell / schedule}: {status}: {note}")
          times[f"{schedule}_ns"] = elapsed
        row = dict(compiler=c, lanes=lanes, override_width=width, libm=libm, repetition=repetition, first=order[0], bitwise_equal=equal, **times)
        results.writerow(row)
        stream.flush()
        print(row, flush=True)


if __name__ == "__main__":
  main()
