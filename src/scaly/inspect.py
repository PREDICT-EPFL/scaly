"""Report pass times or work counts, intermediate stages, and per-procedure counts for one compilation.

The counts read the final Program IR and the generated C text, not the C renderer's internals, so they change only when
the program or the C does.
"""

from __future__ import annotations

import argparse
import difflib
import importlib
import re
from collections import Counter
from collections.abc import Callable, Container, Mapping, Sequence
from dataclasses import dataclass
from math import prod
from time import perf_counter
from typing import Any

from scaly.codegen.abi import c_ident
from scaly.codegen.aot import _lower, _render_source
from scaly.codegen.toolchain import BuildRecipe, VectorWidth
from scaly.function.concrete import ConcreteFunction
from scaly.function.model import Function, as_concrete
from scaly.ir.match import toposort
from scaly.ir.program import SCALAR_OPS, ProgramNode, ProgramOp, walk_program
from scaly.ir.range import RangeNode
from scaly.ir.types import DType
from scaly.ir.text import render_expr_assembly, render_program_assembly, render_range_assembly
from scaly.passes.program import PassTimer
from scaly.passes.program.pack_workspace import WORKSPACE_ALIGNMENT, extern_workspace
from scaly.passes.range.functions import PassWork as PassWork

type Stage = ConcreteFunction | Sequence[RangeNode] | ProgramNode | str

_ARITHMETIC = SCALAR_OPS - {ProgramOp.CONST_INT, ProgramOp.CONST_FLOAT, ProgramOp.VAR, ProgramOp.LOAD, ProgramOp.CAST}
_DEFINITION = re.compile(r"static\b.*\bvoid (\w+)\(.*\{\n")


@dataclass(frozen=True)
class Procedure:
  """One procedure ``name`` of the lowered program, counted in its final Program IR and its C.

  ``c_bytes`` is the size of its C definition and of the vector helpers written for it. ``ops`` counts the
  floating-point operations its statements spell out, once each. ``copies`` counts its stores of a bare load and
  ``zero_fills`` its stores of zero, and ``vector_loops`` its loops run in vector lanes. ``copied``, ``zeroed`` and
  ``vector_entries`` count the entries these cover, where a loop with runtime bounds counts once. ``workspace`` is the
  caller workspace in bytes that the procedure and its callees need, ``own_workspace`` the aligned part it spills
  itself, and ``frame`` its estimated stack frame with inlined callees. ``calls`` gives each callee, a procedure or an
  external function, and its number of call sites.
  """

  name: str
  c_bytes: int
  ops: int
  copies: int
  copied: int
  zero_fills: int
  zeroed: int
  vector_loops: int
  vector_entries: int
  workspace: int
  own_workspace: int
  frame: int
  calls: tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class Report:
  """What ``inspect_function`` found for ``function`` at ``vector_width``.

  ``seconds`` holds each pass's time summed over every function lowered, then the C rendering and the whole
  compilation. ``stages`` holds the IR after each stage, in order: the normalized function, the stores of the function
  itself after each range pass, the program after bufferization and after each program pass, and the C.
  ``procedures`` follow the program's order, the function's own procedure last. ``externs`` gives the workspace bytes
  of each external function the program calls, including solvers. ``work`` holds the deterministic pass counts
  when enabled, and ``seconds`` is then empty.
  """

  function: str
  vector_width: VectorWidth
  seconds: Mapping[str, float]
  stages: Mapping[str, Stage]
  procedures: tuple[Procedure, ...]
  externs: Mapping[str, int]
  work: tuple[PassWork, ...] = ()

  @property
  def source(self) -> str:
    """The generated C."""
    return str(self.stages["c"])

  def listing(self, stage: str) -> str:
    """The IR after ``stage`` as its dialect's assembly listing, or the C."""
    if stage not in self.stages:
      raise ValueError(f"no stage {stage!r}; the stages are {', '.join(self.stages)}")
    ir = self.stages[stage]
    if isinstance(ir, str):
      return ir
    if isinstance(ir, ConcreteFunction):
      return render_expr_assembly(ir)
    if isinstance(ir, ProgramNode):
      return render_program_assembly(ir)
    return render_range_assembly(ir, name=self.function)

  def diff(self, before: str, after: str) -> str:
    """A unified diff from the listing of stage ``before`` to that of stage ``after``."""
    lines = difflib.unified_diff(self.listing(before).splitlines(), self.listing(after).splitlines(), before, after, lineterm="")
    return "\n".join(lines)

  def summary(self) -> str:
    """Pass times or work counts, per-procedure counts and the workspace call tree as text tables."""
    tables = [f"{self.function}: vector_width={self.vector_width}"]
    if self.seconds:
      passes = sum(seconds for name, seconds in self.seconds.items() if name != "total")
      times = [(name, f"{seconds * 1e3:.2f}") for name, seconds in self.seconds.items() if name != "total"]
      times += [("other", f"{(self.seconds['total'] - passes) * 1e3:.2f}"), ("total", f"{self.seconds['total'] * 1e3:.2f}")]
      tables.append(_table(("pass", "ms"), times))
    if self.work:
      rows = [
        (w.pass_name, w.function, w.phase, w.round, w.input_nodes, w.result_nodes, w.visits, w.revisits, w.matcher_attempts, w.rewrites)
        for w in self.work
      ]
      tables.append(
        _table(
          ("pass", "function", "phase", "round", "distinct nodes", "nodes summed per result", "visits", "revisits", "matcher attempts", "rewrites"),
          rows,
        )
      )
    shared = len(self.source.encode()) - sum(pr.c_bytes for pr in self.procedures)
    counts = [
      (pr.name, pr.c_bytes, pr.ops, f"{pr.copies}/{pr.copied}", f"{pr.zero_fills}/{pr.zeroed}", f"{pr.vector_loops}/{pr.vector_entries}")
      for pr in self.procedures
    ]
    by_name = {pr.name: pr for pr in self.procedures}
    tree: list[tuple[str, ...]] = []

    def visit(name: str, depth: int, sites: int) -> None:
      label = "  " * depth + name + (f" x{sites}" if sites > 1 else "")
      if name in self.externs:
        tree.append((label + " (external)", str(self.externs[name]), str(self.externs[name]), "-"))
        return
      pr = by_name[name]
      tree.append((label, str(pr.workspace), str(pr.own_workspace), str(pr.frame)))
      for callee, count in pr.calls:
        visit(callee, depth + 1, count)

    visit(self.procedures[-1].name, 0, 1)
    return "\n\n".join(
      [
        *tables,
        _table(("procedure", "C bytes", "ops", "copies/entries", "zero fills/entries", "vector loops/entries"), [*counts, ("shared C", shared)]),
        _table(("workspace call tree", "total bytes", "own bytes", "frame bytes"), tree),
      ]
    )


class _Untimed(PassTimer):
  def run[T](self, name: str, fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
    return fn(*args, **kwargs)


def inspect_function(
  fun: Function | ConcreteFunction,
  *,
  vector_width: VectorWidth = "auto",
  reciprocal: bool = False,
  frame_budget: int = 65536,
  work_counts: bool = False,
) -> Report:
  """Compile ``fun`` to C as ``render_c_source`` would and report on each pass and each procedure.

  Set ``work_counts=True`` to collect deterministic normalization counts in place of pass timings.
  """
  fun = as_concrete(fun)
  stages: dict[str, Stage] = {}
  timer = _Untimed() if work_counts else PassTimer()
  work: list[PassWork] = []

  def observe_expr(name: str, normalized: ConcreteFunction) -> None:
    stages.setdefault(name, normalized)

  def observe_range(name: str, stores: Sequence[RangeNode]) -> None:
    stages[name] = tuple(stores)

  def observe(name: str, prog: ProgramNode) -> None:
    stages[name.removeprefix("pass:")] = prog

  recipe = BuildRecipe(vector_width=vector_width, reciprocal=reciprocal, frame_budget=frame_budget)
  start = 0.0 if work_counts else perf_counter()
  ctx = _lower(
    (fun,), observe, observe_expr, recipe=recipe, observe_range=observe_range, timer=timer, observe_work=work.append if work_counts else None
  )
  stages["c"] = source = timer.run("render_c", _render_source, ctx, casadi=False)
  seconds = {} if work_counts else {**timer.seconds, "total": perf_counter() - start}
  procs = ctx.prog.args[: int(ctx.prog.attrs["proc_count"])]
  c_bytes = _c_bytes(source, procs, f"SCALY_KERNEL_{c_ident(fun.name)}")
  externs = {fn.name: sum(dtype.itemsize * n for dtype, n in extern_workspace(fn)) for fn in ctx.prog.attrs.get("externs", ())}
  callees = {*externs, *(pr.attrs["name"] for pr in procs)}
  procedures = tuple(_procedure(pr, c_bytes[pr.attrs["name"]], callees) for pr in procs)
  return Report(fun.name, vector_width, seconds, stages, procedures, externs, tuple(work))


def _c_bytes(source: str, procs: Sequence[ProgramNode], kernel: str) -> Counter[str]:
  """The bytes of each procedure's C definition and of the vector helpers emitted for it."""
  owner: dict[str, str] = {kernel: procs[-1].attrs["name"]}
  for proc in procs:
    name = proc.attrs["name"]
    owner[f"{c_ident(name)}_raw"] = name
    owner.update((n.attrs["vector_helper"], name) for n in walk_program(proc) if n.op == ProgramOp.FOR and "vector_helper" in n.attrs)
  sizes: Counter[str] = Counter()
  current = None
  for line in source.splitlines(keepends=True):
    if current is None and (match := _DEFINITION.fullmatch(line)):
      current = owner.get(match[1])
    if current is not None:
      sizes[current] += len(line.encode())
      if line == "}\n":
        current = None
  return sizes


def _procedure(proc: ProgramNode, c_bytes: int, callees: Container[str]) -> Procedure:
  ops: dict[ProgramNode, int] = {}

  def count_ops(root: ProgramNode) -> int:
    for n in toposort((root,), done=ops):
      floating = n.dtype.is_floating or any(a.dtype.is_floating for a in n.args)
      ops[n] = (n.op in _ARITHMETIC and floating) + sum(ops[a] for a in n.args)
    return ops[root]

  counts: Counter[str] = Counter()
  own: dict[DType, int] = {}
  calls: Counter[str] = Counter()

  def visit(statements: Sequence[ProgramNode], trips: int) -> None:
    for stmt in statements:
      if stmt.op == ProgramOp.FOR and "vector_helper" in stmt.attrs:
        counts["vector_loops"] += 1
        counts["vector_entries"] += trips * stmt.attrs["vector_count"] * stmt.attrs.get("vector_registers", 1)
        visit(stmt.args[1].args[1:], trips * stmt.attrs["vector_count"])
      elif stmt.op == ProgramOp.FOR:
        visit(stmt.args[1:], trips * _trips(stmt.args[0]))
      elif stmt.op == ProgramOp.BLOCK:
        visit(stmt.args, trips)
      elif stmt.op == ProgramOp.IF:
        counts["ops"] += count_ops(stmt.args[0])
        visit(stmt.args[1:], trips)
      else:
        counts["ops"] += count_ops(stmt)
        if stmt.op == ProgramOp.STORE:
          copied = sum(v.op == ProgramOp.LOAD for v in stmt.args[1:])
          zeroed = sum(v.op in (ProgramOp.CONST_INT, ProgramOp.CONST_FLOAT) and v.attrs["value"] == 0 for v in stmt.args[1:])
          counts["copies"] += copied > 0
          counts["copied"] += trips * copied
          counts["zero_fills"] += zeroed > 0
          counts["zeroed"] += trips * zeroed
        elif stmt.op == ProgramOp.BUFFER and "workspace_offset" in stmt.attrs:
          step = WORKSPACE_ALIGNMENT // stmt.dtype.itemsize
          end = -(-(stmt.attrs["workspace_offset"] + prod(stmt.attrs["shape"])) // step) * step
          own[stmt.dtype] = max(own.get(stmt.dtype, 0), end)
        elif stmt.op == ProgramOp.CALL and stmt.attrs["callee"] in callees:
          calls[stmt.attrs["callee"]] += 1

  visit(proc.args[int(proc.attrs["param_count"]) :], 1)
  return Procedure(
    name=proc.attrs["name"],
    c_bytes=c_bytes,
    ops=counts["ops"],
    copies=counts["copies"],
    copied=counts["copied"],
    zero_fills=counts["zero_fills"],
    zeroed=counts["zeroed"],
    vector_loops=counts["vector_loops"],
    vector_entries=counts["vector_entries"],
    workspace=int(proc.attrs.get("sz_w", 0)),
    own_workspace=sum(dtype.itemsize * size for dtype, size in own.items()),
    frame=int(proc.attrs.get("frame_bytes", 0)),
    calls=tuple(calls.items()),
  )


def _trips(rng: ProgramNode) -> int:
  """A loop's static trip count, or 1 when a bound is known only at run time."""
  if any(a.op != ProgramOp.CONST_INT for a in rng.args):
    return 1
  start, stop, step = (a.attrs["value"] for a in rng.args)
  return max(0, -(-(stop - start) // step))


def _table(header: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
  cells = [[str(c) for c in header], *([str(c) for c in row] for row in rows)]
  widths = [max(len(row[i]) for row in cells if i < len(row)) for i in range(len(header))]
  return "\n".join(
    "  ".join(c.ljust(w) if i == 0 else c.rjust(w) for i, (c, w) in enumerate(zip(row, widths, strict=False))).rstrip() for row in cells
  )


def main(argv: list[str] | None = None) -> None:
  parser = argparse.ArgumentParser(prog="scaly_inspect", description="Report how scaly compiles a function to C.")
  parser.add_argument("target", help="module:attribute naming a Function or concrete instance, or a zero-argument factory returning one")
  parser.add_argument("--vector-width", choices=("auto", "1", "2", "4", "8"), default="auto")
  parser.add_argument("--reciprocal", action="store_true", help="allow reciprocal multiplication, including changed rounding and overflow")
  parser.add_argument("--frame-budget", type=int, default=65536, help="estimated frame budget in bytes; zero spills all buffers")
  parser.add_argument("--work-counts", action="store_true", help="show deterministic normalization counts in the summary in place of pass times")
  shown = parser.add_mutually_exclusive_group()
  shown.add_argument("--listing", metavar="STAGE", help="print the IR after STAGE instead of the summary")
  shown.add_argument("--diff", nargs=2, metavar=("BEFORE", "AFTER"), help="print how the IR changes from BEFORE to AFTER instead of the summary")
  args = parser.parse_args(argv)
  module_name, _, attr = args.target.partition(":")
  if not attr:
    parser.error(f"target {args.target!r} is not module:attribute")
  fun = getattr(importlib.import_module(module_name), attr)
  if not isinstance(fun, Function | ConcreteFunction):
    fun = fun()
  width = "auto" if args.vector_width == "auto" else int(args.vector_width)
  report = inspect_function(
    fun,
    vector_width=width,  # ty: ignore[invalid-argument-type]
    reciprocal=args.reciprocal,
    frame_budget=args.frame_budget,
    work_counts=args.work_counts,
  )
  try:
    print(report.listing(args.listing) if args.listing else report.diff(*args.diff) if args.diff else report.summary())
  except ValueError as error:
    parser.error(str(error))


if __name__ == "__main__":
  main()
