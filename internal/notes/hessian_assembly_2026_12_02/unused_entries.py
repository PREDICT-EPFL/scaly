"""Count unused entries at lowering, once per reachable procedure variant and expression.

Set PYTHONPATH=src:. and PYTHONHASHSEED=0, then run this script with uv run and an output JSON path.
Count sparse compact map slots (including fused maps), seed-plan output pairs with arithmetic
(excluding initialization-only slots), and distinct materialized or scatter-fused entries in
in-place carry bodies. For in-place scatters with dynamic indices, count every write lane as
used. Cross-call counts cover each mapped invocation and every stage it runs.

Start with whole procedure outputs and follow plan_demand's operand reads with narrowing allowed.
Track canonical slots through pack, values, sparse maps, and sparse concatenations. Track static
scatter lanes by destination without the index-table cost guard. Follow seed-map region reads
and supported reduction entries. Untracked reads, including call arguments and dynamic indices,
demand the whole operand. A callee's own count always starts with its whole outputs.
"""

import json
import sys
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from unittest.mock import patch

import numpy as np

from benchmarks.harness import sweep
from benchmarks.problems import chain, npmpc
from scaly.ir.expr import Expr, ExprOp, callees_of, invocation_key, topo
from scaly.ir.program import ProgramOp, walk_program
from scaly.ir.support import reduce_entries, support_indices
from scaly.ir.types import stored_indices, stored_slots
from scaly.passes.lowering import lower_function
from scaly.passes.lowering import calls, contraction, ctx, demand, gather, plans, reduce
from scaly.passes.lowering.fusion import scatter_targets

CELLS = (
  ("chain", 5),
  ("chain", 9),
  ("race_cars", 5),
  ("race_cars_jac", 5),
  ("npmpc_jac", 100),
  ("npmpc", 100),
  ("npmpc_decoder", 128),
  ("npmpc_decoder_jac", 128),
  ("chain_jac", 5),
  ("unbumpercars", 8),
)
PATHS = ("sparse_compact_maps", "seed_support", "in_place_carry")
FIELDS = ("procedures", "nodes", "computed", "unused")
EMPTY = np.empty(0, dtype=np.int64)


def build_kernel(workload, size):
  """Build the same descriptor as the sweep without rendering C."""
  if workload in ("chain", "chain_jac"):
    problem = chain.chain_nlp(size, 40)
  elif workload in ("race_cars", "race_cars_jac"):
    from benchmarks.problems.race_cars.closed_loop import EpisodeConfig, _race_car_nlp

    problem = _race_car_nlp(EpisodeConfig(horizon=size))
  elif workload in sweep.NPMPC_WORKLOADS:
    horizon, decoder, _, _ = sweep._npmpc_cell(workload, size)
    problem = npmpc.npmpc_nlp(horizon, decoder)
  else:
    from benchmarks.problems.unbumpercars.common import ClosedLoopConfig, FilterConfig
    from benchmarks.problems.unbumpercars.filters import build_scaly_nlp

    assert workload == "unbumpercars"
    problem = build_scaly_nlp(ClosedLoopConfig(ncars=size), FilterConfig(model="dt"))
  return sweep._descriptor_kernel(problem, sweep._kernel_kind(workload))[0]


def has_carry(kernel):
  seen, pending = set(), [kernel]
  while pending:
    fun = pending.pop()
    if fun in seen or not hasattr(fun, "nodes"):
      continue
    seen.add(fun)
    for node in fun.nodes:
      if node.op == ExprOp.LOOP and node.attrs["n_carry"]:
        return True
      pending.extend(callees_of(node))
  return False


@dataclass
class Body:
  is_seed_support: bool = False
  compact: set[Expr] = field(default_factory=set)
  seed_pairs: dict[Expr, np.ndarray] = field(default_factory=dict)
  supported_reductions: dict[Expr, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
  carry: set[Expr] = field(default_factory=set)
  maps: dict[tuple, list[tuple[str, np.ndarray]]] = field(default_factory=dict)
  totals: dict = field(default_factory=dict)
  map_totals: list[dict] = field(default_factory=list)


def operand_reads(lowering, body, node, slots):
  """One backward step in canonical storage coordinates, with None meaning whole."""
  args = node.args
  if node.op in (ExprOp.PACK, ExprOp.VALUES):
    return (slots,)
  if any(arg.size > demand.TRACKED for arg in args):
    return (None,) * len(args)
  if node.op == ExprOp.SCATTER and args[1].value is not None and node.attrs["mode"] != "fill":
    base, _, _ = args
    if slots is None:
      return (None, EMPTY, None)
    logical = slots if node.type.pattern is None else stored_indices(node.type)[slots]
    base_slots = stored_slots(base.type, logical)
    return base_slots[base_slots >= 0], EMPTY, np.flatnonzero(np.isin(scatter_targets(node), logical))
  if node in body.supported_reductions:
    source, outputs = body.supported_reductions[node]
    return (source if slots is None else source[np.isin(outputs, slots)],)
  if node in body.seed_pairs and (seed_map := lowering.seed_maps.get(node.id)) is not None:
    reads = [[] for _ in args]
    for region, _ in seed_map[1]:
      keep = slice(None) if slots is None else np.isin(region.writes, slots)
      for blocks, source in zip(reads, region.reads, strict=True):
        blocks.append(source[keep])
    return tuple(np.concatenate(blocks) if blocks else EMPTY for blocks in reads)
  if plans.has_compact_map(node):
    reads = lowering.compact_reads(node)
    return tuple(read if slots is None else read[slots] for read in reads) + (EMPTY,) * (len(args) - len(reads))
  sparse = node.type.pattern is not None or any(arg.type.pattern is not None for arg in args)
  if sparse and node.op in (ExprOp.CONCAT, ExprOp.STACK):
    logical = stored_indices(node.type)
    owner, place = demand.parts(node, logical if slots is None else logical[slots])
    return tuple(stored_slots(arg.type, place[owner == i]) for i, arg in enumerate(args))
  return demand.operand_entries(node, slots, placeholder=node.id in lowering.deferred)


def demand_masks(lowering, body):
  """Walk backwards across the procedure, keeping an empty mask for unread entries."""
  nodes = topo(lowering._computed)
  wanted = {node: None for node in lowering._computed}
  wanted.update((node, None) for node in nodes if node.op == ExprOp.PRINT)
  for node in reversed(nodes):
    if node not in wanted:
      continue
    mask = wanted[node]
    slots = None if mask is None else np.flatnonzero(mask)
    if slots is not None and not len(slots):
      continue
    reads = operand_reads(lowering, body, node, slots)
    for arg, read in zip(node.args, reads, strict=True):
      if arg in wanted and wanted[arg] is None:
        continue
      if read is None:
        wanted[arg] = None
      else:
        if arg not in wanted:
          wanted[arg] = np.zeros(arg.type.storage_size, dtype=bool)
        wanted[arg][read[read >= 0]] = True
  return wanted


def count_path(nodes, wanted):
  """Count all slots for a whole node, or only the destinations an arithmetic plan visits."""
  counts = Counter()
  for node, slots in nodes:
    computed = node.type.storage_size if slots is None else len(slots)
    if not computed:
      continue
    mask = wanted.get(node, EMPTY)
    if mask is None:
      used = computed
    elif not len(mask):
      used = 0
    else:
      used = np.count_nonzero(mask if slots is None else mask[slots])
    counts.update(nodes=1, computed=computed, unused=computed - int(used))
  counts["procedures"] = int(bool(counts["nodes"]))
  return counts


def count_carry(lowering, body, wanted):
  scatters = {node for chain in lowering.inout_carries.values() for node in chain if node.op == ExprOp.SCATTER}
  entries, dynamic = [], Counter()
  for node in body.carry:
    if node not in scatters:
      entries.append((node, None))
    elif node.args[1].value is not None and node.attrs["mode"] != "fill":
      entries.append((node, np.unique(stored_slots(node.type, scatter_targets(node)))))
    elif lanes := node.args[2].type.storage_size:
      dynamic.update(nodes=1, computed=lanes)
  counts = count_path(entries, wanted)
  counts.update(dynamic)
  counts["procedures"] = int(bool(counts["nodes"]))
  return counts


def mapped_outputs(lowering, body, wanted):
  """Count each call's writes and demanded reads per stage, including unbound results."""
  for invocation, groups in body.maps.items():
    siblings = lowering.used_results[invocation]
    node = siblings[0]
    callee = node.attrs["callee"]
    results = callee.results if callee in lowering.residuals else callee.outputs
    stages = node.attrs["length"]
    computed = sum(output.type.storage_size for output in results)
    used = np.zeros(stages, dtype=np.int64)
    for sibling in siblings:
      size = results[sibling.attrs["output"]].type.storage_size
      mask = wanted.get(sibling, EMPTY)
      if mask is None:
        used += size
      elif len(mask):
        used += np.count_nonzero(mask.reshape(stages, size), axis=1)
    indices = np.concatenate([indices for _, indices in groups])
    assert np.array_equal(np.sort(indices), np.arange(stages))
    yield {
      "callee": callee.name,
      "lowered_callees": list(dict.fromkeys(symbol for symbol, _ in groups)),
      "result_storage_shapes": [output.type.storage_shape for output in results],
      "stages": stages,
      "computed_per_stage": computed,
      "used_per_stage": used.tolist(),
      "computed": stages * computed,
      "unused": stages * computed - int(used.sum()),
    }


def matmul_destinations(lowering, node):
  """Each output with at least one pair in the emitted join over the contracted index."""
  a, b = node.args
  inner = a.shape[-1]
  height = a.shape[0] if len(a.shape) == 2 else 1
  width = b.shape[-1] if len(b.shape) == 2 else 1
  left, right = (np.arange(arg.size) if (support := lowering.support_of(arg)) is None else support_indices(support) for arg in node.args)
  destinations = np.zeros((height, width), dtype=bool)
  for k in range(inner):
    rows = left[left % inner == k] // inner
    cols = right[right // width == k] % width
    destinations[np.ix_(rows, cols)] = True
  return np.flatnonzero(destinations)


def measure(kernel):
  bodies, active, reachable = {}, [], set()
  lower_proc, emit_body = ctx._lower_to_proc, ctx.LowerCtx.emit_body
  map_step, alloc_tmp = ctx.LowerCtx._map_step, ctx.LowerCtx.alloc_tmp
  supported_matmul, supported_reduce = contraction._lower_supported_matmul, reduce._lower_supported_reduce
  lower_map_group, fused_value = calls._lower_map_group, gather.fused_value

  def record_proc(*args, **kwargs):
    body = Body()
    active.append(body)
    proc = lower_proc(*args, **kwargs)
    active.pop()
    bodies[proc.attrs["name"]] = body
    return proc

  def record_body(lowering):
    body = active[-1]
    body.is_seed_support = lowering.seed_pairs
    emit_body(lowering)
    wanted = demand_masks(lowering, body)
    body.totals = {
      "sparse_compact_maps": count_path(((node, None) for node in body.compact), wanted),
      "seed_support": count_path(body.seed_pairs.items(), wanted),
      "in_place_carry": count_carry(lowering, body, wanted),
    }
    body.map_totals = list(mapped_outputs(lowering, body, wanted))
    body.compact.clear()
    body.seed_pairs.clear()
    body.supported_reductions.clear()
    body.carry.clear()
    body.maps.clear()

  def record_map_step(lowering, node, operands, region, number, k):
    body = active[-1]
    if node.type.pattern is not None:
      body.compact.add(node)
    elif node not in body.seed_pairs and (seed_map := lowering.seed_maps.get(node.id)) is not None:
      body.seed_pairs[node] = np.concatenate([part.writes for part, _ in seed_map[1]])
    return map_step(lowering, node, operands, region, number, k)

  def record_buffer(lowering, node):
    if lowering.inout_carries and node.op != ExprOp.CONST and not callees_of(node):
      active[-1].carry.add(node)
    return alloc_tmp(lowering, node)

  def record_fused_value(lowering, node, scatter, address, coords):
    if node.size:
      active[-1].carry.update(lowering.fused_scatter[scatter.id])
    return fused_value(lowering, node, scatter, address, coords)

  def record_matmul(lowering, node):
    supported = supported_matmul(lowering, node)
    if supported:
      active[-1].seed_pairs[node] = matmul_destinations(lowering, node)
    return supported

  def record_reduce(lowering, node, entries):
    if lowering.seed_pairs:
      body = active[-1]
      projected = reduce_entries(entries, node.args[0].shape, node.attrs["axes"])
      body.seed_pairs[node] = np.unique(projected)
      body.supported_reductions[node] = entries, projected
    return supported_reduce(lowering, node, entries)

  def record_map_group(lowering, node, stages, symbol):
    active[-1].maps.setdefault(invocation_key(node), []).append((symbol, stages))
    return lower_map_group(lowering, node, stages, symbol)

  def find_reachable(stage, program):
    if stage != "lowered":
      return
    procedures = {proc.attrs["name"]: proc for proc in program.args[: program.attrs["proc_count"]]}
    pending = [ctx.main_proc(program).attrs["name"]]
    while pending:
      symbol = pending.pop()
      if symbol in reachable or symbol not in procedures:
        continue
      reachable.add(symbol)
      pending.extend(statement.attrs["callee"] for statement in walk_program(procedures[symbol]) if statement.op == ProgramOp.CALL)

  with ExitStack() as patches:
    for owner, name, replacement in (
      (ctx, "_lower_to_proc", record_proc),
      (calls, "_lower_to_proc", record_proc),
      (ctx.LowerCtx, "emit_body", record_body),
      (ctx.LowerCtx, "_map_step", record_map_step),
      (ctx.LowerCtx, "alloc_tmp", record_buffer),
      (gather, "fused_value", record_fused_value),
      (contraction, "_lower_supported_matmul", record_matmul),
      (reduce, "_lower_supported_reduce", record_reduce),
      (calls, "_lower_map_group", record_map_group),
    ):
      patches.enter_context(patch.object(owner, name, replacement))
    lower_function(kernel, observe=find_reachable)

  totals = {path: Counter() for path in PATHS}
  mapped_calls = []
  for symbol, body in bodies.items():
    if symbol not in reachable:
      continue
    for path in PATHS:
      totals[path].update(body.totals[path])
    for call in body.map_totals:
      mapped_calls.append({"caller": symbol, **call, "seed_support": any(bodies[name].is_seed_support for name in call["lowered_callees"])})
  paths = {path: {field: counts[field] for field in FIELDS} for path, counts in totals.items()}
  paths["seed_support"]["enabled_procedures"] = sum(bodies[symbol].is_seed_support for symbol in reachable)
  return {**paths, "mapped_calls": mapped_calls}


def main(output):
  results, other_workloads = {}, {}
  for workload, size in CELLS:
    label = f"{workload}_{size}"
    print(label, flush=True)
    results[label] = measure(build_kernel(workload, size))
  if not any(result["in_place_carry"]["procedures"] for result in results.values()):
    for workload, sizes in sweep.DEFAULT_SIZES.items():
      if workload in {workload for workload, _ in CELLS}:
        continue
      size = sizes[0]
      label = f"{workload}_{size}"
      kernel = build_kernel(workload, size)
      other_workloads[label] = has_carry(kernel)
      if other_workloads[label]:
        print(label, flush=True)
        results[label] = measure(kernel)
  output.write_text(json.dumps({"kernels": results, "other_workloads_with_carried_loops": other_workloads}, indent=2) + "\n")


if __name__ == "__main__":
  main(Path(sys.argv[1]))
