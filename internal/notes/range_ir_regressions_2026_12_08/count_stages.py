"""Count arithmetic references per store in the mapped Chain Hessian body after each Range IR pass."""

import argparse
from collections import Counter

from benchmarks.harness.sweep import _descriptor_kernel, _dispatch_metrics
from benchmarks.problems import chain
from scaly.ir.program import ProgramOp
from scaly.ir.range import RangeOp, toposort
from scaly.passes.lowering import lower_function
from scaly.passes.range import lower_function_range
from scaly.passes.range.symbolic import scalar_args


def count_stores(stores):
  occurrences = Counter(
    node for store in stores for node in toposort((store.args[2],), scalar_args) if isinstance(node.op, ProgramOp) and node.dtype.is_floating
  )
  distinct = Counter(node.op.value for node in occurrences)
  repeats = Counter()
  for node, count in occurrences.items():
    repeats[node.op.value] += count - 1
  return distinct, +repeats


def probe(masses):
  def observe(phase, roots):
    seen = set()
    for node in toposort(roots):
      if node.op != RangeOp.CALL or node.attrs.get("kind") != "loop" or "body" not in node.attrs:
        continue
      body = node.attrs["body"]
      if body in seen:
        continue
      seen.add(body)
      stores = [store for store in toposort(body.roots) if store.op == RangeOp.STORE]
      distinct, repeats = count_stores(stores)
      print(f"{masses}\t{phase}\t{node.attrs.get('callee')}\t{len(stores)}\t{sum(distinct.values())}\t{sum(repeats.values())}\t{dict(repeats)}")

  kernel, _, _ = _descriptor_kernel(chain.chain_nlp(masses, chain.HORIZON), "hess")
  for mode, program in (
    ("default", lower_function(kernel, lanes="auto")),
    ("range", lower_function_range(kernel, vector_width="auto", observe_range=observe)),
  ):
    print(f"{masses}\t{mode}\tdispatch\t{_dispatch_metrics(kernel, program)}")


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("masses", nargs="+", type=int)
  args = parser.parse_args()
  print("masses\tpass\tcallee\tstores\tdistinct\trepeated\trepeated_by_op")
  for size in args.masses:
    probe(size)
