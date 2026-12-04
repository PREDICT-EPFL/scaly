"""Count loop-multiplied arithmetic and invariant parameter copies in the exact C = 8 Hessian."""

import json
import math
from functools import cache
from pathlib import Path
import subprocess
import sys
from types import ModuleType
from unittest.mock import patch

import scaly.passes.range as pipeline
from benchmarks.harness.sweep import _descriptor_kernel
from benchmarks.problems.unbumpercars.common import ClosedLoopConfig, FilterConfig
from benchmarks.problems.unbumpercars.filters import build_scaly_nlp
from scaly.ir.program import ProgramOp, walk_program
from scaly.ir.range import RangeOp, domain_of, length, toposort


def count(graph):
  arithmetic = []
  copies = []
  concats = []
  first_layers = []

  def visit(g, multiplier=1, invariant_multiplier=1):
    nodes = toposort((*g.hoisted, *g.stores))
    for node in nodes:
      if node.op == RangeOp.STORE:
        dest, _, value, *loops = node.args
        while dest.op == RangeOp.STORE:
          dest = dest.args[0]
        sizes = [length(domain_of(r)) for r in loops]
        times = invariant_multiplier if node in g.hoisted else multiplier
        scalar = toposort((value,), lambda n: () if n.op == RangeOp.STORE else n.args)
        if dest.attrs.get("kind") == "private" and dest.attrs["size"] == 6:
          concats.append({"size": 6, "loops": sizes, "multiplier": times, "has_select": any(n.op == ProgramOp.SELECT for n in scalar)})
        if value.op == RangeOp.INDEX and value.args[0].op == RangeOp.PARAM and value.args[0].attrs["size"] == 35079:
          if dest.attrs.get("kind") == "private" or node in g.hoisted:
            copies.append({"size": dest.attrs["size"], "loops": sizes, "multiplier": times, "hoisted": node in g.hoisted})
        if sizes == [256] and any(a.op == RangeOp.REDUCE and [length(domain_of(r)) for r in a.args[2:]] == [6] for a in scalar):
          inputs = [a.args[0] for a in scalar if a.op == RangeOp.INDEX and a.args[0].op == RangeOp.STORE]
          bases = []
          for base in inputs:
            while base.op == RangeOp.STORE:
              base = base.args[0]
            bases.append(base)
          first_layers.append(any(a.attrs.get("kind") == "private" and a.attrs["size"] == 6 for a in bases))

        def expression(n, enclosing, reducing=False):
          if n.op in (RangeOp.STORE, RangeOp.PARAM):
            return
          if n.op == RangeOp.REDUCE:
            expression(n.args[0], enclosing, reducing)
            expression(n.args[1], [*enclosing, *(length(domain_of(r)) for r in n.args[2:])], True)
            return
          if n.op in (ProgramOp.SQRT, ProgramOp.DIV) and n.dtype.is_floating and reducing and len([s for s in enclosing if s != 1]) >= 2:
            arithmetic.append({"op": n.op.value, "loops": enclosing, "executed": times * math.prod(enclosing), "store_size": dest.attrs["size"]})
          for arg in n.args[1:] if n.op == RangeOp.INDEX else n.args:
            expression(arg, enclosing, reducing)

        expression(value, sizes)
      if node.op in (RangeOp.CALL, RangeOp.CARRIED_LOOP) and (body := node.attrs.get("body")) is not None:
        visit(body, multiplier * length(domain_of(node.attrs["range"])), multiplier)

  visit(graph)
  return {
    "sqrt_inside_reductions_with_multiple_axes": sum(row["executed"] for row in arithmetic if row["op"] == "sqrt"),
    "fp_div_inside_reductions_with_multiple_axes": sum(row["executed"] for row in arithmetic if row["op"] == "div"),
    "arithmetic": arithmetic,
    "six_element_concat_stores": concats,
    "pw_slice_copies": copies,
    "first_layer_inputs_staged": first_layers,
  }


def program_arithmetic(program):
  procs = {p.attrs["name"]: p for p in program.args if p.op == ProgramOp.PROC}
  tables = {n.attrs["name"]: n.attrs["values"] for n in walk_program(program) if n.op == ProgramOp.BUFFER and "values" in n.attrs}
  rows = []
  definitions = {n.attrs["target"]: n.args[0] for n in walk_program(program) if n.op == ProgramOp.ASSIGN and not n.dtype.is_floating}
  integer = {
    ProgramOp.ADD: lambda a, b: a + b,
    ProgramOp.SUB: lambda a, b: a - b,
    ProgramOp.MUL: lambda a, b: a * b,
    ProgramOp.DIV: lambda a, b: a // b,
    ProgramOp.MOD: lambda a, b: a % b,
    ProgramOp.MINIMUM: min,
    ProgramOp.MAXIMUM: max,
  }

  def value(n, env):
    if n.op == ProgramOp.CONST_INT:
      return int(n.attrs["value"])
    if n.op == ProgramOp.VAR:
      if n.attrs["name"].startswith("SCALY_WIDTH_"):
        return 4
      return env[n.attrs["name"]]
    if n.op == ProgramOp.LOAD:
      return int(tables[n.args[0].attrs["buffer"]][value(n.args[0].args[0], env)])
    if n.op == ProgramOp.CAST:
      return value(n.args[0], env)
    return integer[n.op](*(value(a, env) for a in n.args))

  @cache
  def depends(n, name):
    if n.op == ProgramOp.VAR:
      return n.attrs["name"] == name or n.attrs["name"] in definitions and depends(definitions[n.attrs["name"]], name)
    return any(depends(a, name) for a in n.args)

  def expression(n, loops, times, proc):
    if n.op in (ProgramOp.SQRT, ProgramOp.DIV) and n.dtype.is_floating:
      axes = {r["name"].removesuffix("_start").removesuffix("_lane") for r in loops if not r["name"].startswith("it") and r["count"] > 1}
      matmul_2d = len(axes) == 2 and any(r["kind"] == "reduce" for r in loops)
      rows.append({"op": n.op.value, "loops": loops, "executed": times, "proc": proc, "inside_2d_matmul": matmul_2d})
    for arg in n.args:
      if arg.op != ProgramOp.VIEW:
        expression(arg, loops, times, proc)

  def statements(body, env, loops, times, proc):
    for stmt in body:
      if stmt.op == ProgramOp.FOR:
        r = stmt.args[0]
        start, stop, step = (value(a, env) for a in r.args)
        count = len(range(start, stop, step))
        if not count:
          continue
        dependent = any(depends(child.args[0], r.attrs["name"]) for child in walk_program(stmt) if child.op == ProgramOp.FOR and child is not stmt)
        axes = [*loops, {"name": r.attrs["name"], "kind": str(r.attrs.get("kind")), "count": count}]
        for i in range(start, stop, step) if dependent else (start,):
          statements(stmt.args[1:], {**env, r.attrs["name"]: i}, axes, times if dependent else times * count, proc)
      elif stmt.op == ProgramOp.BLOCK:
        statements(stmt.args, env, loops, times, proc)
      elif stmt.op == ProgramOp.CALL and stmt.attrs["callee"] in procs:
        callee = procs[stmt.attrs["callee"]]
        statements(callee.args, {}, loops, times, callee.attrs["name"])
      elif stmt.op in (ProgramOp.STORE, ProgramOp.STORE_PAIR, ProgramOp.ASSIGN):
        if stmt.op == ProgramOp.ASSIGN and not stmt.dtype.is_floating:
          env[stmt.attrs["target"]] = value(stmt.args[0], env)
        for arg in stmt.args:
          if arg.op != ProgramOp.VIEW:
            expression(arg, loops, times, proc)

  main = program.args[int(program.attrs["proc_count"]) - 1]
  statements(main.args, {}, [], 1, main.attrs["name"])
  grouped = {}
  for row in rows:
    key = row["op"], json.dumps(row["loops"]), row["proc"]
    if key not in grouped:
      grouped[key] = {**row, "executed": 0}
    grouped[key]["executed"] += row["executed"]
  return list(grouped.values())


def main():
  calls = []
  original = pipeline.inline_stores
  if len(sys.argv) > 2:
    module = ModuleType("scaly.passes.range.fusion_baseline")
    module.__package__ = "scaly.passes.range"
    sys.modules[module.__name__] = module
    exec(subprocess.check_output(["git", "show", f"{sys.argv[2]}:src/scaly/passes/range/rangeify.py"], text=True), module.__dict__)
    pipeline.rangeify = module.rangeify

  def counted(graph):
    result = original(graph)
    calls.append({"before_inline_stores": count(graph), "after_inline_stores": count(result)})
    return result

  solver = build_scaly_nlp(ClosedLoopConfig(ncars=8), FilterConfig(model="dt"))
  hess, _, _ = _descriptor_kernel(solver, "hess")
  with patch.object(pipeline, "inline_stores", counted):
    program = pipeline.lower_function_range(hess, vector_width=4)
  arithmetic = program_arithmetic(program)
  after = [call["after_inline_stores"] for call in calls]
  first_layers = [staged for graph in after for staged in graph["first_layer_inputs_staged"]]
  copies = [copy for graph in after for copy in graph["pw_slice_copies"]]
  result = {
    "kernel": hess.name,
    "lanes": 4,
    "calls": calls,
    "program_arithmetic": arithmetic,
    "inside_2d_matmul": {op: sum(r["executed"] for r in arithmetic if r["inside_2d_matmul"] and r["op"] == op) for op in ("sqrt", "div")},
    "first_layer_concat_staged": bool(first_layers) and all(first_layers),
    "pw_private_slice_copies": len(copies),
    "pw_copied_doubles": sum(copy["size"] * copy["multiplier"] for copy in copies),
    "counting": "Program sqrt/div counts run the scalar lane loops, including calls. Two-axis matmuls have two logical axes after excluding mapped it loops and merging lane/chunk loops. Raw Range counts also include higher-dimensional derivative reductions. pw copies read an input of size 35079 directly into a private or hoisted store. First-layer stores have 256 rows and reduction length 6; their inputs must index a six-element private store.",
  }
  Path(sys.argv[1]).write_text(json.dumps(result, indent=2) + "\n")
  print(json.dumps(result, indent=2))


if __name__ == "__main__":
  main()
