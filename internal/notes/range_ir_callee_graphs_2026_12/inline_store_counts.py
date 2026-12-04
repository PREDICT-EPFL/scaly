"""Count store elimination and 68-by-68 coordinate selects in the Unbumpercars C = 8 Hessian.

Run from the repository root with ``PYTHONPATH=. uv run internal/notes/range_ir_callee_graphs_2026_12/inline_store_counts.py OUTPUT``.
This lowers the sweep's exact Hessian with four lanes, without compiling or timing it.
"""

import json
from pathlib import Path
import subprocess
import sys
from types import ModuleType
from unittest.mock import patch

import scaly.passes.range as pipeline
from benchmarks.harness.sweep import _descriptor_kernel
from benchmarks.problems.unbumpercars.common import ClosedLoopConfig, FilterConfig
from benchmarks.problems.unbumpercars.filters import build_scaly_nlp
from scaly.ir.program import ProgramOp
from scaly.ir.range import RangeOp, toposort


def nodes_in_graphs(roots):
  seen = set()
  pending = [(*roots.hoisted, *roots.stores) if hasattr(roots, "stores") else roots]
  while pending:
    for node in toposort(pending.pop()):
      if node in seen:
        continue
      seen.add(node)
      yield node
      for key in ("body", "cond", "scalar_body"):
        graph = node.attrs.get(key)
        if graph is not None:
          pending.append((*graph.hoisted, *graph.stores))
      for graph in node.attrs.get("branches", ()):
        pending.append((*graph.hoisted, *graph.stores))


def private_chains(nodes):
  predecessors = {node.args[0] for node in nodes if node.op == RangeOp.STORE}
  chains = {}
  for node in nodes:
    if node.op != RangeOp.STORE or node in predecessors:
      continue
    pieces = 0
    while node.op == RangeOp.STORE:
      pieces += 1
      node = node.args[0]
    if node.attrs["kind"] == "private":
      chains[node] = pieces
  return chains


def coordinate_selects(nodes):
  decoded = {}
  selects = []
  for node in nodes:
    args = node.args[1:] if node.op == RangeOp.INDEX else () if node.op == RangeOp.STORE else node.args
    flags = 0
    if node.op in (ProgramOp.DIV, ProgramOp.FLOORDIV) and node.args[1].attrs.get("value") == 68:
      flags |= 1
    if node.op in (ProgramOp.MOD, ProgramOp.FLOORMOD) and node.args[1].attrs.get("value") == 68:
      flags |= 2
    for arg in args:
      flags |= decoded.get(arg, 0)
    decoded[node] = flags
    if node.op == ProgramOp.SELECT and node.args[0].op == ProgramOp.EQ and decoded[node.args[0]] == 3:
      selects.append(node)
  return len(selects)


def main():
  calls = []
  original = pipeline.inline_stores
  baseline = len(sys.argv) > 2
  if baseline:
    module = ModuleType("scaly.passes.range.inline_store_baseline")
    module.__package__ = "scaly.passes.range"
    exec(subprocess.check_output(["git", "show", f"{sys.argv[2]}:src/scaly/passes/range/inline_stores.py"], text=True), module.__dict__)
    original = module.inline_stores

  def counted(stores):
    before_nodes = list(nodes_in_graphs(stores))
    before = private_chains(before_nodes)
    result = original(stores)
    after_nodes = list(nodes_in_graphs(result))
    after = private_chains(after_nodes)
    multiple = {dest: pieces for dest, pieces in before.items() if pieces > 1}
    removed = {dest: pieces for dest, pieces in multiple.items() if dest not in after}
    calls.append(
      {
        "multi_piece_private_stores_before": len(multiple),
        "multi_piece_private_stores_inlined": len(removed),
        "inlined_stores": [{"name": dest.attrs["name"], "pieces": pieces, "size": dest.attrs["size"]} for dest, pieces in removed.items()],
        "coordinate_selects_before": coordinate_selects(before_nodes),
        "coordinate_selects_after": coordinate_selects(after_nodes),
      }
    )
    print(f"inline_stores call {len(calls)}: {calls[-1]['multi_piece_private_stores_inlined']} multi-piece stores inlined", flush=True)
    return result

  solver = build_scaly_nlp(ClosedLoopConfig(ncars=8), FilterConfig(model="dt"))
  hess, _, _ = _descriptor_kernel(solver, "hess")
  with patch.object(pipeline, "inline_stores", counted):
    pipeline.lower_function_range(hess, vector_width=4)
  output = {
    "head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    "inline_stores_source": "git revision argument" if baseline else "working tree",
    "inline_stores_diff": "" if baseline else subprocess.check_output(["git", "diff", "--", "src/scaly/passes/range/inline_stores.py"], text=True),
    "kernel": hess.name,
    "vector_width": 4,
    "counting": "Unique terminal private store chains and unique SELECT nodes per inline_stores invocation, including nested graphs. A chain is inlined when its destination has no remaining store. SELECT conditions must be EQ and contain both division and modulo by 68, as coordinate recovery emits.",
    "totals": {key: sum(call[key] for call in calls) for key in calls[0] if key != "inlined_stores"},
    "calls": calls,
  }
  Path(sys.argv[1]).write_text(json.dumps(output, indent=2) + "\n")
  print(json.dumps(output["totals"], indent=2))


if __name__ == "__main__":
  main()
