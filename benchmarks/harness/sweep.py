"""Run selected cases over their sizes, one fresh process per cell, into a CSV and its dispersion summary."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import csv
import multiprocessing
import os
from pathlib import Path
import random
import statistics

from benchmarks.harness import ROOT, gbench
from benchmarks.harness.case import Case
from benchmarks.harness.cell import FIELDS, row, run_cell
from benchmarks.harness.provenance import collect, require_headline_settings, write


def _fresh_cell(case: Case, size: int, out_dir: Path, options: dict) -> list[dict[str, object]]:
  results = run_cell(case, size, out_dir, **options)
  for result in results:
    result["process_id"] = os.getpid()
  return results


def kernels(cells: list[tuple[Case, tuple[int, ...]]]) -> list[list[tuple[Case, tuple[int, ...]]]]:
  """Group cases that differ only in their implementation, in the order each kernel and implementation first appears."""
  groups: dict[str, list[tuple[Case, tuple[int, ...]]]] = {}
  for case, sizes in cells:
    groups.setdefault(case.name.rsplit("/", 1)[0], []).append((case, sizes))
  return list(groups.values())


def summarize_runs(rows: list[dict], out: Path) -> None:
  """Report dispersion across fresh processes while retaining every raw row."""
  groups = {}
  for result in rows:
    groups.setdefault((result["case"], result["size"], result["input_index"]), []).append(result)
  metrics = (
    "runtime_ns",
    "build_ms",
    "render_ms",
    "kernel_compile_ms",
    "wrapper_compile_ms",
    "link_ms",
    "source_bytes",
    "source_constant_bytes",
    "executable_bytes",
    "executable_constant_bytes",
  )
  fields = [
    "case",
    "size",
    "input_index",
    "attempts",
    "successful",
    *[f"{metric}_{stat}" for metric in metrics for stat in ("mean", "median", "stdev", "cv", "min", "max")],
  ]
  with out.open("w", newline="") as fp:
    writer = csv.DictWriter(fp, fieldnames=fields)
    writer.writeheader()
    for (case, size, input_index), attempts in groups.items():
      successful = [result for result in attempts if result["runtime_status"] == "ok"]
      summary = dict(case=case, size=size, input_index=input_index, attempts=len(attempts), successful=len(successful))
      for metric in metrics:
        values = [float(result[metric]) for result in successful if result.get(metric, "") != ""]
        if not values:
          continue
        mean = statistics.mean(values)
        stdev = statistics.stdev(values) if len(values) > 1 else None
        for stat, value in dict(
          mean=mean,
          median=statistics.median(values),
          stdev=stdev,
          cv=stdev / mean if stdev is not None and mean else None,
          min=min(values),
          max=max(values),
        ).items():
          summary[f"{metric}_{stat}"] = "" if value is None else value
      writer.writerow(summary)


def run_sweep(cells: list[tuple[Case, tuple[int, ...]]], args, cli_args: list[str]) -> bool:
  """Run every cell in a fresh process, repetition after repetition.

  The implementations of one kernel run in an order shuffled from ``args.order_seed`` and rotated by
  one place each repetition. After a cell fails to generate or compile, its case skips larger sizes.
  """
  args.out = args.out.resolve()
  repetitions = args.repetitions
  if args.headline:
    require_headline_settings(args.boost == "on")
  args.out.parent.mkdir(parents=True, exist_ok=True)
  write(args.out, collect(ROOT, gbench.compiler(), cli_args))
  options = dict(
    codegen_timeout=args.codegen_timeout,
    compile_timeout=args.compile_timeout,
    max_source_mb=args.max_source_mb,
    benchmark_min_time=args.benchmark_min_time,
  )
  ok, rows = True, []
  rng = random.Random(args.order_seed)
  orders = []
  for group in kernels(cells):
    rng.shuffle(group)
    orders.append(group)
  gave_up: dict[str, tuple[int, str]] = {}
  with args.out.open("w", newline="") as fp:
    writer = csv.DictWriter(fp, fieldnames=FIELDS)
    writer.writeheader()
    for repetition in range(repetitions):
      for initial in orders:
        offset = repetition % len(initial)
        group = initial[offset:] + initial[:offset]
        for size in sorted({size for _, sizes in group for size in sizes}):
          for order, (case, sizes) in enumerate(group):
            if size not in sizes:
              continue
            if args.headline:
              require_headline_settings(args.boost == "on")
            print(f"[repeat {repetition + 1}/{repetitions}] {case.name} size={size} ... ", end="", flush=True)
            if case.name in gave_up and size >= gave_up[case.name][0]:
              failed_size, status = gave_up[case.name]
              note = f"{status} at size={failed_size}; this size and larger won't fit"
              results = [row(case=case.name, size=size, compile_status="skipped_after_failure", runtime_status="skipped", note=note)]
            else:
              out_dir = args.out.parent / f"repeat_{repetition + 1}" / case.name / str(size)
              with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as pool:
                results = pool.submit(_fresh_cell, case, size, out_dir, options).result()
            if args.headline:
              require_headline_settings(args.boost == "on")
            for result in results:
              result.update(repetition=repetition + 1, order=order + 1)
              writer.writerow(result)
              fp.flush()
              rows.append(result)
              status = result["runtime_status"] or result["compile_status"]
              print(f"{status}" + (f": {result['note']}" if result["note"] else ""))
              if result["compile_status"] in {"timeout", "skipped_size", "compile_error", "codegen_timeout", "codegen_error"}:
                gave_up[case.name] = (size, str(result["compile_status"]))
              if result["runtime_status"] in {"runtime_error", "runtime_timeout", "correctness_fail", "parse_fail"} or result["compile_status"] in {
                "compile_error",
                "codegen_error",
              }:
                ok = False
  summarize_runs(rows, args.out.with_suffix(".summary.csv"))
  print(f"Results written to {args.out}")
  return ok
