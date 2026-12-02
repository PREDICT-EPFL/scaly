"""Split independent scalar ranges into bounded chunks and explicit vector lanes."""

from __future__ import annotations

from typing import Literal

from collections import Counter

import numpy as np

from ...ir import program as p
from ...ir.match import Pattern, rewrite
from ...ir.program import walk_program, ProgramNode, ProgramOp, RangeKind
from ...ir.types import DType
from ...utils.names import C_MATH, NameScope
from ..arith import fold_program
from .fold_arith import _fold_index, _index_bounds
from ._common import (
  combine_reduction,
  _map_procs,
  _proc_parts,
  _rebuild_proc,
  _resolve_alias,
  _index_values,
  name_scope,
  buffer_refs,
  prune_procedures,
  rebuild_program,
  substitute_var,
  trip_count,
)


def _minimum(left: ProgramNode, right: ProgramNode) -> ProgramNode:
  return ProgramNode(ProgramOp.MINIMUM, (left, right), dtype=left.dtype)


def _peak_live(body: list[ProgramNode]) -> int:
  def flatten(statements: list[ProgramNode]) -> list[ProgramNode]:
    return [node for stmt in statements for node in (flatten(list(stmt.args[1:])) if stmt.op == ProgramOp.FOR else [stmt])]

  body = flatten(body)
  definitions = {n.attrs["target"]: i for i, n in enumerate(body) if n.op == ProgramOp.ASSIGN and n.dtype.is_floating}
  last = dict(definitions)
  for i, stmt in enumerate(body):
    for node in walk_program(stmt):
      if node.op == ProgramOp.VAR and node.attrs["name"] in definitions:
        last[node.attrs["name"]] = i
  events: dict[int, int] = {}
  for name, first in definitions.items():
    events[first] = events.get(first, 0) + 1
    events[last[name] + 1] = events.get(last[name] + 1, 0) - 1
  live = peak = 0
  for i in sorted(events):
    live += events[i]
    peak = max(peak, live)
  return max(1, peak)


def widen_ranges(prog: ProgramNode, *, lanes: Literal["auto"] | Literal[1, 2, 4, 8] = "auto") -> ProgramNode:
  """Widen independent ranges and split sums with loaded bounds into partial sums."""
  if lanes not in ("auto", 1, 2, 4, 8):
    raise ValueError("lanes must be 'auto', 1, 2, 4 or 8")

  procedures = {n.attrs["name"]: n for n in prog.args if n.op == ProgramOp.PROC}
  global_spellings = name_scope(prog)
  widths: dict[tuple[tuple[int, ...], DType], tuple[str, str]] = {}
  helpers = 0

  def widen_proc(proc: ProgramNode) -> ProgramNode:
    params, body = _proc_parts(proc)
    spellings = global_spellings.child(name_scope(proc).occupied)
    promoted: list[ProgramNode] = []
    declarations = {n.attrs["name"]: n for n in walk_program(proc) if n.op == ProgramOp.BUFFER}
    proc_aliases = {name: n.attrs["alias_of"] for name, n in declarations.items() if "alias_of" in n.attrs}
    reduction_width = 4 if lanes == "auto" else lanes

    def transform_body(body: list[ProgramNode]) -> list[ProgramNode]:
      out = []
      for stmt in body:
        split = _split_loaded_reduction(stmt, reduction_width, spellings) if reduction_width > 1 else None
        if split is not None:
          out.extend(split)
          continue
        widened = transform(stmt)
        out.extend(widened.args if stmt.op == ProgramOp.FOR and widened.op == ProgramOp.BLOCK else [widened])
      return out

    def transform(stmt: ProgramNode) -> ProgramNode:
      nonlocal helpers
      if stmt.op != ProgramOp.FOR or stmt.attrs.get("zero_fill"):
        return stmt
      rng, *inner = stmt.args

      def recurse() -> ProgramNode:
        body = transform_body(list(stmt.args[1:]))
        return ProgramNode(stmt.op, (rng, *body), {**stmt.attrs, "body_len": len(body)}, dtype=stmt.dtype)

      count = trip_count(rng)
      if rng.attrs.get("carried") or count is None or count < 2 or rng.args[2].attrs.get("value") != 1 or (lanes != "auto" and count < 2 * lanes):
        return recurse()
      if rng.attrs.get("mapped"):
        inner = _stage_reused_inputs(inner, rng.attrs["name"], procedures, spellings, proc_aliases)
        inner = _inline_calls(inner, procedures, spellings)
      nodes = list(walk_program(p.block(*inner)))
      floating = {n.dtype for n in nodes if n.op in p.SCALAR_OPS | {ProgramOp.BUFFER, ProgramOp.VIEW} and n.dtype.is_floating}
      if len(floating) != 1:
        return recurse()
      dtype = next(iter(floating))
      if any(
        n.op in (ProgramOp.CALL, ProgramOp.PRINT)
        or (n.op == ProgramOp.RANGE and n.attrs.get("carried"))
        or (n.op == ProgramOp.FOR and any(a.op != ProgramOp.CONST_INT for a in n.args[0].args))
        or n.dtype.is_bool
        or n.op == ProgramOp.CAST
        or (n.op in (ProgramOp.STORE, ProgramOp.STORE_PAIR) and n.dtype != dtype)
        for n in nodes
      ):
        return recurse()
      assigned = [n for n in nodes if n.op == ProgramOp.ASSIGN]
      declared = {n.attrs["target"] for n in assigned if n.attrs.get("declare")}
      reduction = _ordered_reduction(inner, rng, {})
      if reduction is None and any(n.attrs["target"] not in declared for n in assigned):
        return recurse()
      local_buffers = {n.attrs["name"]: n for n in nodes if n.op == ProgramOp.BUFFER and "values" not in n.attrs}
      local_names = set(local_buffers)
      local_owners: dict[str, tuple[str, int]] = {}
      for name in local_names:
        owner, offset, seen = name, 0, set()
        while owner in local_buffers and "alias_of" in local_buffers[owner].attrs and owner not in seen:
          seen.add(owner)
          attrs = local_buffers[owner].attrs
          offset += attrs["alias_offset"]
          owner = attrs["alias_of"]
        if owner not in local_buffers or owner in seen:
          return recurse()
        local_owners[name] = owner, offset
      aliases = proc_aliases | {n.attrs["name"]: n.attrs["alias_of"] for n in nodes if n.op == ProgramOp.BUFFER and "alias_of" in n.attrs}
      reads = {_resolve_alias(n.args[0].attrs["buffer"], aliases) for n in nodes if n.op == ProgramOp.LOAD}
      writes = {_resolve_alias(n.args[0].attrs["buffer"], aliases) for n in nodes if n.op in (ProgramOp.STORE, ProgramOp.STORE_PAIR)}
      index_writes = Counter(n.attrs["target"] for n in assigned if n.dtype.is_integer)
      if any(count != 1 for count in index_writes.values()) or any(n.dtype.is_integer and not n.attrs.get("declare") for n in assigned):
        return recurse()
      index_definitions = {n.attrs["target"]: n.args[0] for n in assigned if n.dtype.is_integer}
      varying_indices = set(index_writes)
      reduction = _ordered_reduction(inner, rng, aliases)
      independent = _independent_outputs(nodes, rng, index_definitions, varying_indices) and not any(
        n.op == ProgramOp.VIEW and n.attrs["buffer"] in aliases for n in nodes
      )
      if (reads & writes) - local_names and reduction is None and not independent:
        return recurse()
      if reduction is not None:
        inner = [reduction]
      if not rng.attrs.get("mapped") and reduction is None and not independent:
        return recurse()
      if lanes == "auto" and count < 4 and not rng.attrs.get("mapped") and reduction is None:
        return recurse()
      if (
        independent
        and reduction is None
        and rng.attrs["kind"] == RangeKind.GLOBAL
        and rng.args[0] == p.const_int(0)
        and not rng.attrs.get("mapped")
        and not stmt.attrs.get("exit_var")
      ):
        rows = _split_index_rows(inner, rng, count, index_definitions, spellings)
        if rows is not None:
          return p.block(*transform_body(rows))
      inner = _interleave_stores(_split_pairs(inner), aliases)
      peak = _peak_live(inner)
      trip_cap = 1 << (count - 1).bit_length()
      fits = [w for w in (1, 2, 4, 8) if w <= trip_cap and (lanes == "auto" or w <= lanes)]
      caps = tuple(max(w for w in fits if peak * w <= 4 * slots or w == 1) for slots in (16, 32, 64, 256))
      cap = caps[-1]
      helpers += 1
      helper = global_spellings.allocate(f"lanes_{helpers}")
      if (caps, dtype) not in widths:
        key = "_".join(map(str, caps)) + ("_f32" if dtype.bits == 32 else "")
        widths[caps, dtype] = (
          global_spellings.allocate(f"SCALY_WIDTH_{key}", generated=True),
          global_spellings.allocate(f"lanes_{key}_vec", suffixes=("_mem", "_st", *(f"_{name}" for name in sorted(C_MATH)))),
        )
      width_macro, vector = widths[caps, dtype]
      width = p.var(width_macro)
      outer_name = spellings.allocate(f"{rng.attrs['name']}_start")
      lane_name = spellings.allocate(f"{rng.attrs['name']}_lane")
      outer, lane = p.var(outer_name), p.var(lane_name)
      index = _minimum(p.add(outer, lane), p.const_int(count - 1))
      if rng.args[0].attrs.get("value") != 0:
        index = p.add(rng.args[0], index)
      valid = _minimum(width, p.sub(p.const_int(count), outer))
      lane_range = p.range_(lane_name, 0, valid, kind=RangeKind.VECTOR)
      lane_range = ProgramNode(
        lane_range.op,
        lane_range.args,
        {
          **lane_range.attrs,
          "lanes": lanes,
          "lane_cap": cap,
          "lane_caps": caps,
          "lane_width": width_macro,
          "lane_vector": vector,
          "lane_dtype": dtype,
          "peak_live": peak,
        },
        dtype=lane_range.dtype,
      )

      def access(view: ProgramNode) -> ProgramNode:
        expanded = _expand_index(view.args[0], index_definitions) if len(view.args) == 1 else None
        values = _index_values(expanded, rng, declarations) if expanded is not None else None
        stride = _axis_stride(expanded, rng.attrs["name"], varying_indices) if expanded is not None else None
        if values is not None and len(values) > 1 and (np.diff(values) == values[1] - values[0]).all():
          stride = int(values[1] - values[0])
        attrs = {**view.attrs, "lane_layout": "contiguous" if stride == 1 else "strided" if stride is not None else "gather", "lane_storage": cap}
        if stride is not None:
          attrs["lane_stride"] = stride
        return ProgramNode(view.op, view.args, attrs, dtype=view.dtype)

      def local_buffer(node: ProgramNode) -> ProgramNode:
        size = 1
        for dim in node.attrs["shape"]:
          size *= dim
        attrs = {**node.attrs, "shape": (size * cap,), "lane_storage": cap}
        return ProgramNode(node.op, node.args, attrs, dtype=node.dtype)

      def local_view(node: ProgramNode) -> ProgramNode:
        owner, offset = local_owners[node.attrs["buffer"]]
        scalar_index = node.args[0]
        if scalar_index.dtype != width.dtype:
          scalar_index = ProgramNode(ProgramOp.CAST, (scalar_index,), dtype=width.dtype)
        if offset:
          scalar_index = p.add(scalar_index, p.const_int(offset))
        inner_index = p.add(p.mul(scalar_index, width), lane)
        attrs = {key: value for key, value in node.attrs.items() if key != "lane_stride"} | {"buffer": owner, "lane_local": True}
        # Each lane owns one element of a slot, so the lanes are contiguous only when they share the slot.
        expanded = _expand_index(scalar_index, index_definitions)
        if not any(n.op == ProgramOp.VAR and n.attrs["name"] == rng.attrs["name"] for n in walk_program(expanded)):
          attrs["lane_stride"] = 1
        return ProgramNode(node.op, (inner_index,), attrs, dtype=node.dtype)

      accesses = Pattern(ProgramOp.VIEW, lambda _n: True, access)
      inner = [rewrite(n, [accesses], rebuild=rebuild_program, fixpoint=False) for n in inner]
      storage = [
        Pattern(ProgramOp.BUFFER, lambda n: n.attrs["name"] in local_names, local_buffer),
        Pattern(ProgramOp.VIEW, lambda n: n.attrs["buffer"] in local_names, local_view),
      ]
      inner = [rewrite(n, storage, rebuild=rebuild_program, fixpoint=False) for n in inner]

      def promote(statements: list[ProgramNode]) -> list[ProgramNode]:
        kept: list[ProgramNode] = []
        for node in statements:
          if node.op == ProgramOp.BUFFER and node.attrs["name"] in local_names:
            if "alias_of" not in node.attrs:
              promoted.append(node)
          elif node.op == ProgramOp.FOR:
            children = promote(list(node.args[1:]))
            kept.append(ProgramNode(node.op, (node.args[0], *children), {**node.attrs, "body_len": len(children)}, dtype=node.dtype))
          else:
            kept.append(node)
        return kept

      inner = promote(inner)
      vector = p.for_(lane_range, [substitute_var(n, rng.attrs["name"], index) for n in inner])
      outer_range = p.range_(outer_name, 0, count, step=width, kind=RangeKind.SERIAL)
      result = p.for_(outer_range, [vector])
      return ProgramNode(
        result.op,
        result.args,
        {**result.attrs, "vector_helper": helper, "vector_count": count, "vector_mapped": bool(rng.attrs.get("mapped"))},
        dtype=result.dtype,
      )

    transformed = transform_body(body)
    return _rebuild_proc(proc, params, [*promoted, *transformed])

  return prune_procedures(_map_procs(prog, widen_proc))


def _split_loaded_reduction(stmt: ProgramNode, width: int, names: NameScope) -> list[ProgramNode] | None:
  if stmt.op != ProgramOp.FOR or len(stmt.args) < 2:
    return None
  rng, *prelude, update = stmt.args
  if rng.attrs.get("carried") or rng.attrs["kind"] != RangeKind.REDUCE or stmt.attrs.get("zero_fill"):
    return None
  if update.op != ProgramOp.ASSIGN or update.attrs.get("declare") or not update.dtype.is_floating:
    return None
  start, stop, step = rng.args
  if step != p.const_int(1) or start.dtype != step.dtype or stop.dtype != step.dtype:
    return None
  bounds = list(walk_program(p.block(start, stop)))
  target = update.attrs["target"]
  loop = rng.attrs["name"]
  if not any(n.op == ProgramOp.LOAD for n in bounds) or any(n.op == ProgramOp.VAR and n.attrs["name"] in (target, loop) for n in bounds):
    return None
  if any(n.op != ProgramOp.ASSIGN or not n.attrs.get("declare") or n.attrs["target"] in (target, loop) for n in prelude):
    return None

  value = update.args[0]
  kind = update.attrs.get("reduction")
  if kind is None:
    if value.op != ProgramOp.ADD:
      return None
    kind = "add"
  acc = p.var(target, update.dtype)
  if len(value.args) < 2 or value.args[-2] is not acc:
    return None
  term = value.args[-1]
  if any(n is acc for n in walk_program(p.block(*prelude, term))):
    return None

  identity = {"add": 0.0, "max": -float("inf"), "min": float("inf")}[kind]
  block = names.allocate(f"{loop}_block")
  full_stop = p.sub(stop, p.mod(p.sub(stop, start), p.const_int(width)))
  block_range = p.range_(block, start, full_stop, step=width, kind=RangeKind.REDUCE)
  tail_range = p.range_(loop, full_stop, stop, kind=RangeKind.REDUCE)
  partials = [acc, *(p.var(names.allocate(target), acc.dtype) for _ in range(width - 1))]
  initial = [p.assign(part.attrs["name"], p.const_float(identity, acc.dtype), declare=True) for part in partials[1:]]
  updates = []
  for lane, part in enumerate(partials):
    replacements = {loop: p.add(p.var(block), p.const_int(lane))}
    replace = Pattern(ProgramOp.VAR, lambda n: n.attrs["name"] in replacements, lambda n: replacements[n.attrs["name"]])
    for local in prelude:
      base = local.attrs["target"]
      name = names.allocate(base)
      updates.append(p.assign(name, rewrite(local.args[0], [replace], rebuild=rebuild_program, fixpoint=False), local.dtype, declare=True))
      replacements[base] = p.var(name, local.dtype)
    lane_term = rewrite(term, [replace], rebuild=rebuild_program, fixpoint=False)
    if kind != "add" and lane_term.op not in (ProgramOp.VAR, ProgramOp.CONST_FLOAT):
      local = names.allocate(f"{target}_term")
      updates.append(p.assign(local, lane_term, declare=True))
      lane_term = p.var(local, acc.dtype)
    updates.append(p.assign(part.attrs["name"], combine_reduction(part, lane_term, kind)))
  finish = [p.assign(target, combine_reduction(acc, part, kind)) for part in partials[1:]]
  return [*initial, p.for_(block_range, updates), p.for_(tail_range, [*prelude, update]), *finish]


def _inline_calls(body: list[ProgramNode], procedures: dict[str, ProgramNode], spellings: NameScope) -> list[ProgramNode]:
  out: list[ProgramNode] = []
  for stmt in body:
    if stmt.op != ProgramOp.CALL or stmt.attrs["callee"] not in procedures:
      out.append(stmt)
      continue
    callee = procedures[stmt.attrs["callee"]]
    params, statements = _proc_parts(callee)
    if any(n.op == ProgramOp.CALL for n in walk_program(p.block(*statements))):
      out.append(stmt)
      continue
    arguments = dict(zip((n.attrs["name"] for n in params), stmt.args, strict=True))
    renames: dict[str, str] = {}
    aliases = [n for n in statements if n.op == ProgramOp.BUFFER and "alias_of" in n.attrs]
    for alias in aliases:
      source = arguments.get(alias.attrs["alias_of"])
      if source is None:
        continue
      buffer = source.attrs["buffer"] if source.op == ProgramOp.VIEW else source.attrs["name"]
      offset = source.args[0] if source.op == ProgramOp.VIEW else p.const_int(0)
      arguments[alias.attrs["name"]] = ProgramNode(
        ProgramOp.VIEW, (p.add(offset, p.const_int(alias.attrs["alias_offset"])),), {"buffer": buffer}, dtype=alias.dtype
      )
    statements = [n for n in statements if not (n.op == ProgramOp.BUFFER and n.attrs["name"] in arguments)]
    for node in walk_program(p.block(*statements)):
      key = "target" if node.op == ProgramOp.ASSIGN else "name" if node.op in (ProgramOp.BUFFER, ProgramOp.RANGE) else None
      if key is not None and node.attrs[key] not in renames:
        renames[node.attrs[key]] = spellings.allocate(f"lane_{node.attrs[key]}")

    def replace(node: ProgramNode) -> ProgramNode:
      attrs = dict(node.attrs)
      args = node.args
      if node.op == ProgramOp.VIEW:
        name = attrs["buffer"]
        if name in arguments:
          arg = arguments[name]
          attrs["buffer"] = arg.attrs["buffer"] if arg.op == ProgramOp.VIEW else arg.attrs["name"]
          if arg.op == ProgramOp.VIEW:
            args = (p.add(arg.args[0], args[0]),)
        elif name in renames:
          attrs["buffer"] = renames[name]
      for key in ("name", "target", "alias_of"):
        if key in attrs and attrs[key] in renames:
          attrs[key] = renames[attrs[key]]
      return ProgramNode(node.op, args, attrs, dtype=node.dtype)

    pattern = Pattern(None, lambda _n: True, replace)
    out.extend(rewrite(n, [pattern], rebuild=rebuild_program, fixpoint=False) for n in statements)
  return out


def _reads_repeatedly(body: list[ProgramNode], names: set[str]) -> bool:
  def visit(stmt: ProgramNode, loops: frozenset[str]) -> bool:
    if stmt.op == ProgramOp.FOR:
      return any(visit(child, loops | {stmt.args[0].attrs["name"]}) for child in stmt.args[1:])
    return bool(loops) and any(
      n.op == ProgramOp.LOAD
      and n.args[0].attrs["buffer"] in names
      and loops - {v.attrs["name"] for v in walk_program(n.args[0]) if v.op == ProgramOp.VAR}
      for n in walk_program(stmt)
    )

  return any(visit(stmt, frozenset()) for stmt in body)


def _stage_reused_inputs(
  body: list[ProgramNode], axis: str, procedures: dict[str, ProgramNode], names: NameScope, proc_aliases: dict[str, str]
) -> list[ProgramNode]:
  writes = buffer_refs(p.block(*body), proc_aliases).writes
  out: list[ProgramNode] = []
  for stmt in body:
    callee = procedures.get(stmt.attrs["callee"]) if stmt.op == ProgramOp.CALL else None
    if callee is None:
      out.append(stmt)
      continue
    params, statements = _proc_parts(callee)
    aliases = {n.attrs["name"]: n.attrs["alias_of"] for n in statements if n.op == ProgramOp.BUFFER and "alias_of" in n.attrs}
    args = list(stmt.args)
    for i, param in enumerate(params[: callee.attrs.get("input_count", 0)]):
      arg = args[i]
      if (
        param.attrs.get("intent") == "inout"
        or arg.op != ProgramOp.VIEW
        or not arg.dtype.is_floating
        or len(arg.args) != 1
        or _resolve_alias(arg.attrs["buffer"], proc_aliases) in writes
        or _axis_stride(arg.args[0], axis, set()) in (None, 0, 1)
      ):
        continue
      name = param.attrs["name"]
      if not _reads_repeatedly(statements, {name} | {alias for alias in aliases if _resolve_alias(alias, aliases) == name}):
        continue
      size = int(np.prod(param.attrs["shape"]))
      staged = p.buffer(names.allocate(f"{name}_lanes"), arg.dtype, (size,), address_space="private")
      k = names.allocate("stage_k")
      index = p.var(k, arg.args[0].dtype)
      read = rebuild_program(arg, (p.add(arg.args[0], index),))
      out.extend((staged, p.for_(p.range_(k, 0, size), [p.store(p.view(staged, [index]), p.load(read))])))
      args[i] = staged
    out.append(rebuild_program(stmt, tuple(args)))
  return out


def _ordered_reduction(body: list[ProgramNode], rng: ProgramNode, aliases: dict[str, str]) -> ProgramNode | None:
  if rng.attrs["kind"] != RangeKind.REDUCE or len(body) != 1:
    return None
  stmt = body[0]
  if stmt.op == ProgramOp.ASSIGN:
    value = stmt.args[0]
    if stmt.attrs.get("declare") or value.op != ProgramOp.ADD:
      return None
    acc = p.var(stmt.attrs["target"], stmt.dtype)
    if value.args[0] is not acc or any(n is acc for n in walk_program(value.args[1])):
      return None
    return ProgramNode(stmt.op, stmt.args, {**stmt.attrs, "ordered_reduction": True}, dtype=stmt.dtype)
  if stmt.op != ProgramOp.STORE:
    return None
  target, value = stmt.args
  if value.op != ProgramOp.ADD or any(n.op == ProgramOp.VAR and n.attrs["name"] == rng.attrs["name"] for n in walk_program(target)):
    return None
  if not any(arg.op == ProgramOp.LOAD and arg.args[0] is target for arg in value.args):
    return None
  owner = _resolve_alias(target.attrs["buffer"], aliases)
  if any(
    n.op == ProgramOp.LOAD and n.args[0] is not target and _resolve_alias(n.args[0].attrs["buffer"], aliases) == owner for n in walk_program(value)
  ):
    return None
  return ProgramNode(stmt.op, stmt.args, {**stmt.attrs, "ordered_reduction": True}, dtype=stmt.dtype)


def _axis_stride(index: ProgramNode, axis: str, varying: set[str]) -> int | None:
  if index.op == ProgramOp.CONST_INT:
    return 0
  if index.op == ProgramOp.VAR:
    return 1 if index.attrs["name"] == axis else None if index.attrs["name"] in varying else 0
  if index.op in (ProgramOp.ADD, ProgramOp.SUB):
    left, right = (_axis_stride(arg, axis, varying) for arg in index.args)
    return None if left is None or right is None else left + (right if index.op == ProgramOp.ADD else -right)
  if index.op == ProgramOp.MUL:
    left, right = index.args
    if left.op == ProgramOp.CONST_INT:
      stride = _axis_stride(right, axis, varying)
      return None if stride is None else left.attrs["value"] * stride
    if right.op == ProgramOp.CONST_INT:
      stride = _axis_stride(left, axis, varying)
      return None if stride is None else right.attrs["value"] * stride
  return None


def _independent_outputs(nodes: list[ProgramNode], rng: ProgramNode, definitions: dict[str, ProgramNode], varying: set[str]) -> bool:
  if any(n.op == ProgramOp.STORE_PAIR for n in nodes):
    return False
  stores = [n.args[0] for n in nodes if n.op == ProgramOp.STORE]
  if not stores or any(len(view.args) != 1 for view in stores):
    return False
  axis = rng.attrs["name"]
  written: dict[str, dict[ProgramNode, ProgramNode]] = {}
  for view in stores:
    written.setdefault(view.attrs["buffer"], {})[view] = _expand_index(view.args[0], definitions)
  for views in written.values():
    strides = {_axis_stride(index, axis, varying) for index in views.values()}
    if strides == {1} and len(views) == 1:
      continue
    # A batch of scalar accumulators writes one contiguous row per iteration.
    if not rng.attrs.get("batch_axis") or strides != {len(views)}:
      return False
    bounds = [_index_bounds(substitute_var(index, axis, p.const_int(0)), {}) for index in views.values()]
    if any(bound is None for bound in bounds):
      return False
    offsets = sorted(bound[0] for bound in bounds if bound is not None)
    if offsets != list(range(offsets[0], offsets[0] + len(views))):
      return False
  return all(n.args[0] in stores for n in nodes if n.op == ProgramOp.LOAD and n.args[0].attrs["buffer"] in written)


def _split_index_rows(
  body: list[ProgramNode], rng: ProgramNode, count: int, definitions: dict[str, ProgramNode], names: NameScope
) -> list[ProgramNode] | None:
  """Recover affine rows of an independent flat copy before staging its lanes."""
  if any(stmt.op not in (ProgramOp.STORE, ProgramOp.ASSIGN) for stmt in body):
    return None
  axis = rng.attrs["name"]
  divisions = {
    n: _expand_index(n, definitions) for n in walk_program(p.block(*body)) if n.dtype.is_integer and n.op in (ProgramOp.DIV, ProgramOp.MOD)
  }
  periods = []
  for left, right in (n.args for n in divisions.values()):
    if right.op != ProgramOp.CONST_INT or not 1 < right.attrs["value"] < count or _axis_stride(left, axis, set()) != 1:
      continue
    offset = _index_bounds(substitute_var(left, axis, p.const_int(0)), {})
    if offset is not None:
      periods.append((int(right.attrs["value"]), offset[0]))
  if not periods:
    return None

  width, offset = min(periods)
  head = -offset % width
  rows, tail = divmod(count - head, width)
  if not rows:
    return None
  expand = Pattern(None, lambda n: n in divisions, lambda n: divisions[n])
  body = [rewrite(stmt, [expand], rebuild=rebuild_program, fixpoint=False) for stmt in body]
  result = []
  for start, columns, repeats in ((0, head, 1), (head, width, rows), (count - tail, tail, 1)):
    if not columns:
      continue
    col = names.allocate(axis)
    index = p.add(p.const_int(start), p.var(col))
    bounds = {col: (0, columns - 1)}
    row = names.allocate(f"{axis}_row") if repeats > 1 else None
    if row is not None:
      bounds[row] = (0, repeats - 1)
      index = p.add(p.mul(p.var(row), p.const_int(width)), index)
    fold = Pattern(
      None, lambda n: n.dtype.is_integer, lambda n: (_fold_index(n, bounds) if n.op in (ProgramOp.DIV, ProgramOp.MOD) else None) or fold_program(n)
    )
    stmts = [rewrite(substitute_var(stmt, axis, index), [fold], rebuild=rebuild_program, revisit=True) for stmt in body]
    if any(n.dtype.is_integer and n.op in (ProgramOp.DIV, ProgramOp.MOD) for n in walk_program(p.block(*stmts))):
      return None
    loop = p.for_(p.range_(col, 0, columns, kind=rng.attrs["kind"]), stmts)
    result.append(p.for_(p.range_(row, 0, repeats, kind=rng.attrs["kind"]), [loop]) if row is not None else loop)
  return result


def _split_pairs(body: list[ProgramNode]) -> list[ProgramNode]:
  out: list[ProgramNode] = []
  for stmt in body:
    if stmt.op == ProgramOp.FOR:
      children = _split_pairs(list(stmt.args[1:]))
      out.append(ProgramNode(stmt.op, (stmt.args[0], *children), {**stmt.attrs, "body_len": len(children)}, dtype=stmt.dtype))
    elif stmt.op == ProgramOp.STORE_PAIR:
      view = stmt.args[0]
      second = ProgramNode(view.op, (p.add(view.args[0], p.const_int(1)),), view.attrs, dtype=view.dtype)
      out.extend((p.store(view, stmt.args[1]), p.store(second, stmt.args[2])))
    else:
      out.append(stmt)
  return out


def _interleave_stores(body: list[ProgramNode], aliases: dict[str, str]) -> list[ProgramNode]:
  if any(n.op not in (ProgramOp.ASSIGN, ProgramOp.STORE) for n in body):
    return body
  definitions = {n.attrs["target"]: i for i, n in enumerate(body) if n.op == ProgramOp.ASSIGN}
  assignments = [n for n in body if n.op == ProgramOp.ASSIGN]
  if len(definitions) != len(assignments) or any(not n.attrs.get("declare") for n in assignments):
    return body
  refs = buffer_refs(p.block(*body), aliases)
  if refs.reads & refs.writes:
    return body
  first_store = next((i for i, n in enumerate(body) if n.op == ProgramOp.STORE), len(body))
  if any(n.op == ProgramOp.ASSIGN for n in body[first_store:]):
    return body
  dependencies = {
    i: sorted({definitions[n.attrs["name"]] for n in walk_program(stmt) if n.op == ProgramOp.VAR and n.attrs["name"] in definitions})
    for i, stmt in enumerate(body)
  }
  emitted: set[int] = set()
  out: list[ProgramNode] = []

  def emit(index: int) -> None:
    stack = [(index, False)]
    while stack:
      current, ready = stack.pop()
      if current in emitted:
        continue
      if ready:
        out.append(body[current])
        emitted.add(current)
      else:
        stack.append((current, True))
        stack.extend((dependency, False) for dependency in reversed(dependencies[current]) if dependency not in emitted)

  for i, stmt in enumerate(body[:first_store]):
    if any(n.op == ProgramOp.LOAD for n in walk_program(stmt)):
      emit(i)
  for i in range(first_store, len(body)):
    emit(i)
  for i in range(first_store):
    emit(i)
  return out


def _expand_index(index: ProgramNode, definitions: dict[str, ProgramNode]) -> ProgramNode:
  pattern = Pattern(ProgramOp.VAR, lambda n: n.attrs["name"] in definitions, lambda n: definitions[n.attrs["name"]])
  return rewrite(index, [pattern], rebuild=rebuild_program, fixpoint=False, revisit=True)
