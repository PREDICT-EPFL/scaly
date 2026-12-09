"""Count scalar operations per car in the dispatch family reported by the Hessian sweep."""

from collections import Counter
from functools import cache
import json

from benchmarks.harness import vector_libm
from benchmarks.harness.sweep import _ARITHMETIC_OPS, _descriptor_kernel, _dispatch_metrics, _static_trip_count
from benchmarks.problems.unbumpercars.common import ClosedLoopConfig, FilterConfig
from benchmarks.problems.unbumpercars.filters import build_scaly_nlp
from scaly.codegen import render_c_module
from scaly.ir.expr import is_map, topo
from scaly.ir.program import ProgramOp


def main():
  cars = 8
  solver = build_scaly_nlp(ClosedLoopConfig(ncars=cars), FilterConfig(model="dt"))
  kernel, _, _ = _descriptor_kernel(solver, "hess")
  module = render_c_module(kernel, vector_libm=vector_libm())
  program = module.program
  procs = {proc.attrs["name"]: proc for proc in program.args[: program.attrs["proc_count"]]}
  mapped = {node.attrs["callee"].name for node in topo(module.fun.outputs) if is_map(node)}

  def block(body):
    result = Counter()
    for child in body:
      result.update(operations(child))
    return result

  @cache
  def operations(node):
    if node.op == ProgramOp.FOR:
      if "vector_helper" in node.attrs:
        count, body = node.attrs["vector_count"], node.args[1].args[1:]
      else:
        count, body = _static_trip_count(node.args[0]), node.args[1:]
      assert count is not None
      return Counter({op: n * count for op, n in block(body).items()})
    if node.op == ProgramOp.CALL:
      proc = procs[node.attrs["callee"]]
      return block(proc.args[proc.attrs["param_count"] :])
    result = block(node.args)
    if node.op in _ARITHMETIC_OPS and node.dtype.is_floating:
      result[node.op.value] += 1
    return result

  root = procs[module.fun.name]
  dispatches = {}
  combined = Counter()
  for stmt in root.args[root.attrs["param_count"] :]:
    if stmt.op != ProgramOp.FOR:
      continue
    rng, *body = stmt.args
    if stmt.attrs.get("vector_mapped"):
      count, body = stmt.attrs["vector_count"], body[0].args[1:]
    else:
      count = _static_trip_count(rng)
    if count != cars:
      continue
    if body[-1].op == ProgramOp.CALL and all(n.op == ProgramOp.ASSIGN for n in body[:-1]):
      callee = body[-1].attrs["callee"]
      if procs[callee].attrs.get("hoisted_from", callee) not in mapped:
        continue
    elif not (stmt.attrs.get("vector_mapped") or rng.attrs.get("mapped")):
      continue
    counts = block(body)
    dispatches[rng.attrs["name"]] = dict(sorted(counts.items()))
    combined.update(counts)
  count, _, expected = _dispatch_metrics(module.fun, program)
  assert count == cars and combined.total() == expected, (count, combined.total(), expected)
  print(json.dumps({"trip_count": cars, "total": expected, "ops": dict(sorted(combined.items())), "dispatches": dispatches}, indent=2))


if __name__ == "__main__":
  main()
