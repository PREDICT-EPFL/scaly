"""Measure the cost of computing gathered entries through index tables."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, replace
import json
import math
import operator
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
from unittest.mock import patch

import numpy as np

import scaly as sc
from scaly.codegen import CModule, render_c_module
from scaly.codegen import aot
from scaly.ir import program as p
from scaly.ir.expr import _scatter_zero, matmul
from scaly.ir.program import ProgramNode, ProgramOp, walk_program
from scaly.ir.types import CanonicalPattern
from scaly.passes.lowering import contraction, ctx, lower_function, main_proc
from scaly.passes.lowering.demand import affine
from scaly.passes.program._common import trip_count

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from benchmarks.harness import compiler_version  # noqa: E402
from benchmarks.harness.provenance import require_headline_settings  # noqa: E402

COMPILER = "clang"
CFLAGS = ("-O3", "-march=native", "-fno-math-errno", "-fveclib=libmvec")
LIBS = ("-lmvec", "-lm")
SEED = 427
ORDER_SEED = 0
FRACTIONS = (0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 2 / 3, 0.75, 0.90)
REPETITIONS = 7
BATCH_NS = 20_000_000

Shape = tuple[int, ...]
Shapes = tuple[Shape, ...]
LoweringPatch = tuple[object, str, Callable]


PLAN_FUSION = ctx.plan_fusion


def store_gather_producer(*args, roots, **kwargs):
  deferred, *planned = PLAN_FUSION(*args, roots=roots, **kwargs)
  (gather,) = roots
  return deferred.difference((gather.args[0].id,)), *planned


def through_dense_buffer(*args, **kwargs):
  *planned, _ = PLAN_FUSION(*args, **kwargs)
  return *planned, {}


STORE_PRODUCER = ((ctx, "plan_fusion", store_gather_producer),)


def emit_dot(lowering: ctx.LowerCtx, outputs, reductions, target, value, **_):
  name = lowering.names.allocate(f"acc_{target.attrs['buffer']}")
  acc = p.var(name, value.dtype)
  lowering.emit(
    outputs,
    [
      p.assign(name, p.const_float(0, dtype=value.dtype), declare=True),
      *lowering.nest_body(reductions, [p.assign(name, p.add(acc, value))]),
      p.store(target, acc),
    ],
  )


@dataclass(frozen=True, eq=False)
class Variant:
  name: str
  narrowed: bool
  patches: tuple[LoweringPatch, ...]
  table_driven: bool
  scalar_dot: bool | None = None


WHOLE = Variant("whole", False, ((ctx.LowerCtx, "_narrows", lambda *_: False),), False)
NARROWED = Variant("narrowed", True, ((ctx.LowerCtx, "_narrows", lambda *_: True),), True)
DOT = Variant("dot", True, (*NARROWED.patches, (contraction, "emit_reduction", emit_dot)), True, True)
SAMPLED = Variant("sampled", True, (), True, True)
# A gather of a sum of scatters: through the dense buffer, or each value stored straight into the gather's output.
DENSE_SUM = Variant("whole", False, ((ctx, "plan_fusion", through_dense_buffer),), True)
COMPOSED = Variant("narrowed", True, (), True)


@dataclass(frozen=True, eq=False)
class Case:
  name: str
  sizes: tuple[Shapes, ...]
  check_size: Shapes
  expression: Callable[..., sc.Expr]
  reference: Callable[..., np.ndarray]
  operation: ProgramOp
  ops_per_entry: Callable[[Shapes], int] = lambda _: 1
  patches: tuple[LoweringPatch, ...] = ()
  variants: tuple[Variant, ...] = (WHOLE, NARROWED)
  expected: Callable[[Variant, Shapes, np.ndarray], int] | None = None


def multiply_add(a, b):
  return a * b + a


def row_sum(a):
  return a.sum(axis=1)


def placements(values: int) -> tuple[np.ndarray, np.ndarray, int]:
  """Where two scatters of ``values`` each place them in a sum of four thirds as many entries, so that
  some entries receive two values, some one and some none."""
  size = 4 * values // 3
  rng = np.random.default_rng([SEED, values])
  return np.sort(rng.permutation(size)[:values]), np.sort(rng.permutation(size)[:values]), size


def scatter_sum(a, b):
  first, second, size = placements(a.shape[0])
  if isinstance(a, np.ndarray):
    out = np.zeros(size)
    np.add.at(out, first, a)
    np.add.at(out, second, b)
    return out
  return _scatter_zero(a, first, (size,)) + _scatter_zero(b, second, (size,))


def scatter_sum_adds(variant: Variant, shapes: Shapes, picks: np.ndarray) -> int:
  """The second scatter adds each value it stores: all of them into the dense buffer, else those read."""
  _, second, _ = placements(shapes[0][0])
  return len(second) if variant is DENSE_SUM else int(np.isin(second, picks).sum())


CASES = (
  Case("arithmetic", (((984,), (984,)), ((8192,), (8192,))), ((16,), (16,)), multiply_add, multiply_add, ProgramOp.MUL, patches=STORE_PRODUCER),
  Case("sin", (((984,),), ((8192,),)), ((16,),), lambda a: a.sin(), np.sin, ProgramOp.SIN, patches=STORE_PRODUCER),
  Case("row_sum", (((246, 3),), ((1024, 32),)), ((16, 5),), row_sum, row_sum, ProgramOp.ADD, lambda shapes: shapes[0][1]),
  Case(
    "matvec",
    (((246, 3), (3,)), ((1024, 32), (32,))),
    ((16, 5), (5,)),
    operator.matmul,
    operator.matmul,
    ProgramOp.MUL,
    lambda shapes: shapes[0][1],
  ),
  Case(
    "matmat",
    (((4, 3), (3, 246)), ((32, 32), (32, 64))),
    ((4, 3), (3, 7)),
    operator.matmul,
    operator.matmul,
    ProgramOp.MUL,
    lambda shapes: shapes[0][1],
    variants=(replace(WHOLE, scalar_dot=False), replace(NARROWED, scalar_dot=False), DOT, SAMPLED),
  ),
  Case(
    "composed_scatter_sum",
    (((738,), (738,)), ((6144,), (6144,))),
    ((12,), (12,)),
    scatter_sum,
    scatter_sum,
    ProgramOp.ADD,
    variants=(DENSE_SUM, COMPOSED),
    expected=scatter_sum_adds,
  ),
)


def pattern_at(shape: tuple[int, int], entries: np.ndarray) -> CanonicalPattern:
  rows, cols = np.unravel_index(entries, shape)
  return CanonicalPattern(shape, tuple(rows), tuple(cols))


def make_function(case: Case, variant: Variant, shapes: Shapes, output_shape: Shape, picks: np.ndarray) -> sc.Function:
  types = [sc.TensorType(shape) for shape in shapes]
  if variant is SAMPLED:
    types = [sc.TensorType(shape, pattern=pattern_at(shape, np.arange(math.prod(shape)))) for shape in shapes]
    pattern = pattern_at(output_shape, picks)

  layout = "csr" if variant is SAMPLED else None

  @sc.function(
    sc.group(*(sc.arg(f"x{i}", type_, layout=layout) for i, type_ in enumerate(types))), outputs=sc.arg("y", len(picks)), name=variant.name
  )
  def kernel(inputs):
    if variant is SAMPLED:
      return sc.values(matmul(*inputs, sampled=pattern)).block()
    return sc.gather(case.expression(*inputs), picks).block()

  return kernel


@dataclass(frozen=True)
class Work:
  operations: int | None
  table_driven: bool
  scalar_dot: bool


def lowered_work(proc: ProgramNode, op: ProgramOp) -> Work:
  """Count floating-point operations over loop trips and inspect how their statements read and write."""
  tables = {node.attrs["name"] for node in proc.args if node.op == ProgramOp.BUFFER and node.attrs.get("index_table")}

  def reads_table(nodes):
    return any(n.op == ProgramOp.LOAD and n.args[0].attrs["buffer"] in tables for n in nodes)

  operations, table_driven, scalar_dot = 0, False, False
  pending = [(stmt, 1, False) for stmt in proc.args]
  while pending:
    node, trips, indexed = pending.pop()
    if node.op == ProgramOp.FOR:
      loop = node.args[0]
      count = trip_count(loop)
      inner_trips = None if count is None or trips is None else count * trips
      indexed |= reads_table(walk_program(loop))
      pending.extend((stmt, inner_trips, indexed) for stmt in node.args[1:])
      continue
    nodes = tuple(walk_program(node))
    count = sum(n.op == op and n.dtype.is_floating for n in nodes)
    if count:
      operations = None if operations is None or trips is None else operations + count * trips
      scalar_dot |= node.op == ProgramOp.ASSIGN
      table_driven |= indexed or reads_table(nodes)
  return Work(operations, table_driven, scalar_dot)


def render_variant(case: Case, variant: Variant, shapes: Shapes, output_shape: Shape, picks: np.ndarray) -> tuple[CModule, Work]:
  stages = {}

  def observe_lowering(fun, *, observe, **kwargs):
    assert observe is None
    return lower_function(fun, observe=stages.__setitem__, **kwargs)

  fn = make_function(case, variant, shapes, output_shape, picks)
  with ExitStack() as stack:
    for owner, attribute, replacement in (*case.patches, *variant.patches, (aot, "lower_function", observe_lowering)):
      stack.enter_context(patch.object(owner, attribute, replacement))
    module = render_c_module(fn, vector_libm="glibc")

  work = lowered_work(main_proc(stages["lowered"]), case.operation)
  entries = len(picks) if variant.narrowed else math.prod(output_shape)
  expected = None if variant is SAMPLED else entries * case.ops_per_entry(shapes) if case.expected is None else case.expected(variant, shapes, picks)
  label = (case.name, variant.name, shapes, len(picks))
  assert work.operations == expected, (label, work.operations, expected)
  assert work.table_driven == variant.table_driven, (label, work.table_driven)
  if variant.scalar_dot is not None:
    assert work.scalar_dot == variant.scalar_dot, (label, work.scalar_dot)
  return module, work


C_DRIVER = r"""
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static long long now_ns(void) {
  struct timespec now;
  if (clock_gettime(CLOCK_MONOTONIC, &now) != 0) {
    perror("clock_gettime");
    exit(EXIT_FAILURE);
  }
  return 1000000000LL * now.tv_sec + now.tv_nsec;
}

static void read_values(double *data, size_t count) {
  if (fread(data, sizeof(*data), count, stdin) != count) {
    fprintf(stderr, "could not read %zu doubles\n", count);
    exit(EXIT_FAILURE);
  }
}

static void check_output(const char *name, const double *out, const double *expected, size_t count) {
  for (size_t i = 0; i < count; ++i) {
    if (!isfinite(out[i]) || fabs(out[i] - expected[i]) > 1e-13 + 1e-12 * fabs(expected[i])) {
      fprintf(stderr, "%s[%zu] = %.17g, expected %.17g\n", name, i, out[i], expected[i]);
      exit(EXIT_FAILURE);
    }
  }
}
"""


def driver(names: Sequence[str], inputs: tuple[np.ndarray, ...], outputs: int, check: bool) -> str:
  includes, functions, setup, checks = [], [], [], []
  for name in ("whole", *(name for name in names if name != "whole")):
    includes.append(f'#include "{name}.h"')
    declarations = [
      *(f"static {name}_x{i}_t {name}_in{i};" for i in range(len(inputs))),
      f"static {name}_y_t {name}_out;",
      f"static {name}_workspace_t {name}_work;",
    ]
    arguments = ", ".join([*(f"&{name}_in{i}" for i in range(len(inputs))), f"&{name}_out", f"&{name}_work"])
    functions.extend(
      [
        *declarations,
        f"static long long time_{name}(size_t calls) {{",
        "  const long long start = now_ns();",
        f"  for (size_t i = 0; i < calls; ++i) {name}({arguments});",
        "  return now_ns() - start;",
        "}",
      ]
    )
    for i, array in enumerate(inputs):
      data = f"{name}_in{i}.data"
      setup.append(f"  read_values({data}, {array.size});" if name == "whole" else f"  memcpy({data}, whole_in{i}.data, sizeof({data}));")
    checks.extend(
      [
        f"  time_{name}(1);",
        f'  check_output("{name} vs NumPy", {name}_out.data, expected, {outputs});',
      ]
    )
    if name != "whole":
      checks.append(f'  check_output("{name} vs whole", {name}_out.data, whole_out.data, {outputs});')
  entries = ", ".join(f'{{"{name}", time_{name}, 64}}' for name in names)
  return "\n".join(
    [
      C_DRIVER,
      *includes,
      *functions,
      "int main(void) {",
      f"  double expected[{outputs}];",
      *setup,
      f"  read_values(expected, {outputs});",
      *checks,
      "  struct { const char *name; long long (*time)(size_t); size_t calls; }",
      f"    kernels[] = {{{entries}}};",
      f"  const size_t count = {len(names)};",
      f"  const long long batch_ns = {0 if check else BATCH_NS};",
      "  for (size_t i = 0; i < count; ++i)",
      "    while (batch_ns && kernels[i].time(kernels[i].calls) < batch_ns) kernels[i].calls *= 2;",
      f"  for (size_t rep = 0; rep < {1 if check else REPETITIONS}; ++rep) {{",
      "    for (size_t j = 0; j < count; ++j) {",
      "      size_t i = (j + rep) % count;",
      "      long long elapsed = kernels[i].time(kernels[i].calls);",
      r'      printf("%s %zu %lld\n", kernels[i].name, kernels[i].calls, elapsed);',
      "    }",
      "  }",
      "  return 0;",
      "}",
      "",
    ]
  )


def measure_cell(case: Case, shapes: Shapes, fraction: float, check: bool, order: random.Random) -> dict:
  inputs = tuple(np.random.default_rng([SEED, i]).uniform(-1, 1, shape) for i, shape in enumerate(shapes))
  reference = case.reference(*inputs)
  count = round(fraction * reference.size)
  rng = np.random.default_rng(SEED)
  picks = np.sort(rng.permutation(reference.size)[:count])
  assert 0 < count < reference.size and not affine(picks), (case.name, shapes, fraction, picks)
  expected = reference.reshape(-1)[picks]
  names = [variant.name for variant in case.variants]
  order.shuffle(names)

  evidence = {}
  with TemporaryDirectory(prefix="scaly-narrowing-") as scratch:
    folder = Path(scratch)
    sources = []
    for variant in case.variants:
      module, work = render_variant(case, variant, shapes, reference.shape, picks)
      (folder / module.header_name).write_text(module.header)
      (folder / module.source_name).write_text(module.source)
      sources.append(module.source_name)
      evidence[variant.name] = asdict(work)
    (folder / "driver.c").write_text(driver(names, inputs, count, check))
    subprocess.run([COMPILER, *CFLAGS, *sources, "driver.c", *LIBS, "-o", "time_cell"], cwd=folder, check=True, timeout=180)
    payload = b"".join(array.tobytes() for array in (*inputs, expected))
    stdout = subprocess.run(["./time_cell"], cwd=folder, input=payload, stdout=subprocess.PIPE, check=True, timeout=60).stdout.decode()

  samples = {name: [] for name in names}
  for line in stdout.splitlines():
    name, calls, elapsed_ns = line.split()
    samples[name].append({"calls": int(calls), "elapsed_ns": int(elapsed_ns)})

  variants = {}
  for name, raw in samples.items():
    assert len(raw) == (1 if check else REPETITIONS), (name, raw)
    ns_per_call = [sample["elapsed_ns"] / sample["calls"] for sample in raw]
    variants[name] = {
      **evidence[name],
      "samples": raw,
      "min_ns": min(ns_per_call),
      "median_ns": float(np.median(ns_per_call)),
    }
  work = ", ".join(f"{name}={row['operations'] if row['operations'] is not None else 'dynamic'}" for name, row in evidence.items())
  print(f"{case.name} {shapes} {count}/{reference.size}: {work}; outputs agree", flush=True)
  return {
    "case": case.name,
    "shapes": shapes,
    "target_fraction": fraction,
    "demanded": count,
    "total": reference.size,
    "demanded_fraction": count / reference.size,
    "first_order": names,
    "variants": variants,
  }


def measure(check: bool) -> list[dict]:
  order = random.Random(ORDER_SEED)
  return [
    measure_cell(case, shapes, fraction, check, order)
    for case in CASES
    for shapes in ((case.check_size,) if check else case.sizes)
    for fraction in ((0.5,) if check else FRACTIONS)
  ]


@contextmanager
def measuring_lock():
  lock = Path.home() / ".scaly-measuring"
  try:
    stream = lock.open("x")
  except FileExistsError:
    raise SystemExit(f"Another study holds {lock}") from None
  try:
    with stream:
      stream.write(f"narrowing thresholds pid:{os.getpid()}\n")
    yield
  finally:
    lock.unlink()


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--check", action="store_true", help="validate one tiny cell per case without timing controls or results")
  args = parser.parse_args()
  if args.check:
    cells = measure(check=True)
    print(f"Checked {len(cells)} cells and {sum(len(cell['variants']) for cell in cells)} variants")
    return

  if platform.node() != "la015":
    raise SystemExit("The full study requires la015")
  with measuring_lock():
    load = os.getloadavg()
    if load[0] > 1.0:
      raise SystemExit(f"The one-minute load average is {load[0]:.2f}, above 1.0")
    before = require_headline_settings(False)
    provenance = {
      "machine": platform.node(),
      "compiler": compiler_version(COMPILER),
      "cflags": CFLAGS,
      "libs": LIBS,
      "command": sys.argv,
      "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
      "git_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT)),
      "python": platform.python_version(),
      "numpy": np.__version__,
      "libc": platform.libc_ver(),
      "batch_ns": BATCH_NS,
      "repetitions": REPETITIONS,
      "seed": SEED,
      "order_seed": ORDER_SEED,
      "load_before": load,
      "cpu_before": before,
    }
    cells = measure(check=False)
    provenance["cpu_after"] = require_headline_settings(False)
    output = Path(__file__).with_name("results.json")
    with NamedTemporaryFile("w", dir=output.parent, delete_on_close=False) as stream:
      json.dump({"provenance": provenance, "cells": cells}, stream, indent=2)
      stream.write("\n")
      stream.close()
      Path(stream.name).replace(output)
    print(f"Wrote {output}")


if __name__ == "__main__":
  main()
