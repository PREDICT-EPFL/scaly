"""Lifetime-based private-buffer workspace packing for the Program IR."""

from __future__ import annotations

from dataclasses import dataclass, field
from collections import Counter
from collections.abc import KeysView
from typing import TypeAlias

from ...ir import program as p
from ...ir.match import Pattern, rewrite
from ...ir.program import ProgramNode, ProgramOp, walk_program
from ...ir.types import DType, DeviceSpec, dtypes
from ._common import buffer_refs, _proc_parts, _rebuild_proc, _size_of, rebuild_program

SCALAR_SPILL_ALLOWANCE = 4096
WORKSPACE_ALIGNMENT = 64  # bytes between the start of the workspace and every spilled slot
WorkspaceLayout: TypeAlias = tuple[tuple[DType, int], ...]


@dataclass(slots=True)
class _PackPlan:
  rename: dict[str, str] = field(default_factory=dict)  # private buffer name -> slot name
  buffer_offset: dict[str, int] = field(default_factory=dict)
  slot_dtype: dict[str, DType] = field(default_factory=dict)  # slot name -> dtype
  slot_size: dict[str, int] = field(default_factory=dict)  # slot name -> element count
  spill_offset: dict[str, int] = field(default_factory=dict)
  own_spill: dict[DType, int] = field(default_factory=dict)
  callees: list[str] = field(default_factory=list)  # one entry per call site


def _plan_pack(proc: ProgramNode) -> _PackPlan:
  """Lifetime-pack a PROC's private buffers into shared slots.

  Greedy left-edge packing over statement order (the lowerer emits values in topological /
  creation order, so first-write order is a valid schedule). Slots are dtype-homogeneous.
  """
  _params, body = _proc_parts(proc)
  packable = {s.attrs["name"]: s for s in body if s.op == ProgramOp.BUFFER and s.attrs.get("address_space") == "private"}
  plan = _PackPlan()
  pending = list(body)
  while pending:
    stmt = pending.pop()
    if stmt.op == ProgramOp.CALL:
      plan.callees.append(stmt.attrs["callee"])
    elif stmt.op in (ProgramOp.FOR, ProgramOp.BLOCK):
      pending.extend(stmt.args[1:] if stmt.op == ProgramOp.FOR else stmt.args)
    elif stmt.op == ProgramOp.IF:
      pending.extend(stmt.args[1:])
  if not packable:
    return plan

  # Lifetime of each packable buffer over statement positions: [first write, last read-or-write].
  # ``deps[b]`` is the transitive set of packable buffers that produced the current contents of
  # ``b``. A CALL output never takes the slot of a buffer in its inputs' producer closure: that
  # reuse is semantically valid but triggers an Apple-clang inlining miscompile on macOS 15 arm64
  # (internal/notes/macos_clang_call_miscompile.md). The producers' own lifetimes are unchanged,
  # so other buffers reuse their slots once they are dead.
  first_write: dict[str, int] = {}
  first_read: dict[str, int] = {}
  last_use: dict[str, int] = {}
  deps: dict[str, set[str]] = {}
  forbidden: dict[str, set[str]] = {}  # call output -> the producers whose slots it must not take
  chunk_scopes = {name: decl.attrs["chunk_scope"] for name, decl in packable.items() if "chunk_scope" in decl.attrs}
  chunk_helpers = set(chunk_scopes.values())
  statements: list[ProgramNode] = []
  scopes: list[tuple[int, int, str | None]] = []

  def append(stmt: ProgramNode) -> None:
    helper = stmt.attrs.get("vector_helper")
    mapped = (
      stmt.op == ProgramOp.FOR
      and not stmt.args[0].attrs.get("carried")
      and (stmt.args[0].attrs.get("mapped") or stmt.attrs.get("vector_mapped") or helper in chunk_helpers)
    )
    if mapped:
      start = len(statements)
      statements.append(stmt.args[0])
      children = stmt.args[1].args[1:] if helper is not None else stmt.args[1:]
      for child in children:
        append(child)
      scopes.append((start, len(statements), helper))
    else:
      statements.append(stmt)

  for stmt in body:
    append(stmt)
  references: list[set[str]] = []
  for i, stmt in enumerate(statements):
    references.append(set())
    if stmt.op == ProgramOp.BUFFER:
      continue
    refs = buffer_refs(stmt)
    writes = {b for b in refs.writes if b in packable}
    reads = {b for b in refs.reads if b in packable}
    references[i] = writes | reads
    for b in reads:
      first_read.setdefault(b, i)
    _follow_producers(stmt, packable.keys(), deps, forbidden)
    for b in writes:
      first_write.setdefault(b, i)
    for b in writes | reads:
      last_use[b] = i

  # A temporary can share space within the iteration that defines it. An enclosing chunk's
  # buffers stay live across every trip of a nested map unless they are also per-call.
  for start, stop, helper in scopes:
    for b in set().union(*references[start:stop]):
      if b not in first_write:
        continue
      iteration_local = packable[b].attrs.get("per_call") or (helper is not None and chunk_scopes.get(b) == helper)
      if not iteration_local or first_write[b] < start or first_read.get(b, stop) <= first_write[b] or last_use[b] >= stop:
        first_write[b] = min(first_write.get(b, start), start)
        last_use[b] = max(last_use[b], stop - 1)

  # Pack per dtype, in first-write order (ties: declaration order via the dict insertion order).
  order = sorted((name for name in packable if name in first_write), key=lambda b: first_write[b])
  free_at: dict[str, int] = {}  # slot -> first statement index at which it is reusable
  members: dict[str, set[str]] = {}  # slot -> the buffers placed in it
  used_names = {n.attrs["name"] for n in walk_program(proc) if n.op == ProgramOp.BUFFER}
  counter = 0
  for buf in order:
    dt = packable[buf].dtype
    size = _size_of(packable[buf].attrs["shape"])
    chosen: str | None = None
    for slot, fa in free_at.items():
      # A scalar pins no array slot, and no array takes a scalar's, so that C can keep scalars in registers.
      if (
        plan.slot_dtype[slot] == dt
        and fa <= first_write[buf]
        and (size == 1) == (plan.slot_size[slot] == 1)
        and members[slot].isdisjoint(forbidden.get(buf, ()))
        and not any(buf in forbidden.get(member, ()) for member in members[slot])
      ):
        chosen = slot
        break
    if chosen is None:
      while (chosen := f"s{counter}") in used_names:
        counter += 1
      used_names.add(chosen)
      counter += 1
      plan.slot_dtype[chosen] = dt
      plan.slot_size[chosen] = 0
    plan.rename[buf] = chosen
    members.setdefault(chosen, set()).add(buf)
    plan.slot_size[chosen] = max(plan.slot_size[chosen], size)
    free_at[chosen] = last_use[buf] + 1

  if chunk_scopes:
    _reuse_slot_tails(plan, packable, set(chunk_scopes), first_write, last_use, forbidden)
  return plan


def _follow_producers(stmt: ProgramNode, packable: KeysView[str], deps: dict[str, set[str]], forbidden: dict[str, set[str]]) -> None:
  """Run ``stmt`` over ``deps``, the packable buffers that produced each buffer's contents, and forbid
  every CALL in it, however nested, the slots of its inputs' producers."""
  if stmt.op == ProgramOp.FOR:
    # The loop head joins the entry and every later iteration, so run the body until it adds nothing.
    while True:
      before = {b: set(ps) for b, ps in deps.items()}
      for child in stmt.args[1:]:
        _follow_producers(child, packable, deps, forbidden)
      for b, ps in before.items():
        deps.setdefault(b, set()).update(ps)
      if deps == before:
        return
  if stmt.op == ProgramOp.IF:
    entry = {b: set(ps) for b, ps in deps.items()}
    for child in stmt.args[1:]:
      branch = {b: set(ps) for b, ps in entry.items()}
      _follow_producers(child, packable, branch, forbidden)
      for b, ps in branch.items():
        deps.setdefault(b, set()).update(ps)
    return
  if stmt.op == ProgramOp.BLOCK:
    for child in stmt.args:
      _follow_producers(child, packable, deps, forbidden)
    return
  refs = buffer_refs(stmt)
  if stmt.op == ProgramOp.CALL:
    producers = set().union(*(deps.get(b, ()) for b in refs.call_inputs & packable))
    for b in refs.call_outputs & packable:
      forbidden.setdefault(b, set()).update(producers - {b})
  reads = set(refs.reads & packable)
  produced_from = reads.union(*(deps.get(r, ()) for r in reads))
  for b in refs.writes & packable:
    deps[b] = produced_from


def _reuse_slot_tails(
  plan: _PackPlan,
  packable: dict[str, ProgramNode],
  candidates: set[str],
  first_write: dict[str, int],
  last_use: dict[str, int],
  forbidden: dict[str, set[str]],
) -> None:
  # A slot reserves its largest member's capacity. Place a smaller slot beyond every
  # member of the host live at the same time, including reads and writes in the same statement.
  members: dict[str, list[str]] = {slot: [] for slot in plan.slot_size}
  sizes = {buf: _size_of(packable[buf].attrs["shape"]) for buf in plan.rename}
  for buf, slot in plan.rename.items():
    members[slot].append(buf)

  slots = sorted(plan.slot_size, key=plan.slot_size.__getitem__, reverse=True)
  for i, slot in enumerate(slots):
    buffers = members[slot]
    if not candidates.issuperset(buffers):
      continue
    size = plan.slot_size[slot]
    for host in slots[:i]:
      if host not in members or plan.slot_dtype[slot] != plan.slot_dtype[host] or size >= plan.slot_size[host]:
        continue
      if any(a in forbidden.get(b, ()) or b in forbidden.get(a, ()) for a in buffers for b in members[host]):
        continue
      offset = max(
        (
          plan.buffer_offset.get(other, 0) + sizes[other]
          for other in members[host]
          if any(first_write[other] <= last_use[buf] and first_write[buf] <= last_use[other] for buf in buffers)
        ),
        default=0,
      )
      if offset + size <= plan.slot_size[host]:
        for buf in buffers:
          plan.rename[buf] = host
          plan.buffer_offset[buf] = offset
        members[host].extend(members.pop(slot))
        del plan.slot_size[slot], plan.slot_dtype[slot]
        break


def _slot_bytes(plan: _PackPlan, slot: str) -> int:
  return plan.slot_size[slot] * plan.slot_dtype[slot].itemsize


def _aligned(units: int, unit: DType) -> int:
  step = WORKSPACE_ALIGNMENT // unit.itemsize
  return -(-units // step) * step


def _layout(counts: dict[DType, int]) -> WorkspaceLayout:
  return tuple(sorted(counts.items(), key=lambda item: (-item[0].itemsize, item[0].name)))


def extern_workspace(fn) -> WorkspaceLayout:
  """Element counts for a separately compiled function's workspace arguments."""
  layout = getattr(fn, "workspace_layout", None)
  if layout is not None:
    return layout
  return ((dtypes.float64, fn.workspace),) if fn.workspace else ()


def pack_workspace(prog: ProgramNode, *, frame_budget: int = 65536) -> ProgramNode:
  """Pack private storage and spill the largest slots until each estimated frame fits.

  Each dtype has its own array. Slots start on WORKSPACE_ALIGNMENT byte boundaries within it.
  Zero puts all private buffers in the workspace and reports only remaining buffer bytes.
  """
  procs = prog.args
  plans = {pr.attrs["name"]: _plan_pack(pr) for pr in procs}
  procedures = {pr.attrs["name"]: pr for pr in procs}
  inline_slots: dict[str, Counter[tuple[str, str]]] = {}

  def slots(name: str) -> Counter[tuple[str, str]]:
    if name not in inline_slots:
      counts = Counter({(name, slot): 1 for slot in plans[name].slot_size})
      for callee in plans[name].callees:
        if callee in plans and not procedures[callee].attrs.get("noinline"):
          counts.update(slots(callee))
      inline_slots[name] = counts
    return inline_slots[name]

  def estimate(name: str) -> int:
    return (SCALAR_SPILL_ALLOWANCE if frame_budget else 0) + sum(
      count * _slot_bytes(plans[owner], slot) for (owner, slot), count in slots(name).items() if slot not in plans[owner].spill_offset
    )

  for name in plans:
    frame = estimate(name)
    for owner, slot in sorted(slots(name), key=lambda key: _slot_bytes(plans[key[0]], key[1]), reverse=True):
      if frame_budget and frame <= frame_budget:
        break
      plan = plans[owner]
      if slot not in plan.spill_offset:
        dtype = plan.slot_dtype[slot]
        offset = plan.own_spill.get(dtype, 0)
        plan.spill_offset[slot] = offset
        plan.own_spill[dtype] = _aligned(offset + plan.slot_size[slot], dtype)
        frame -= slots(name)[owner, slot] * _slot_bytes(plan, slot)

  # Each dtype needs its own spills plus the largest callee's demand for that dtype.
  layouts = {fn.name: extern_workspace(fn) for fn in prog.attrs.get("externs", ())}
  typed_externs = {fn.name for fn in prog.attrs.get("externs", ()) if hasattr(fn, "workspace_layout")}

  def total(name: str) -> WorkspaceLayout:
    if name not in layouts:
      plan = plans[name]
      counts = dict(plan.own_spill)
      for callee in set(plan.callees):
        if callee in plans or callee in layouts:
          for dtype, size in total(callee):
            counts[dtype] = max(counts.get(dtype, 0), plan.own_spill.get(dtype, 0) + _aligned(size, dtype))
      layouts[name] = _layout(counts)
    return layouts[name]

  for name in plans:
    total(name)

  procs = [_apply_pack(pr, plans[pr.attrs["name"]], layouts, typed_externs, estimate(pr.attrs["name"])) for pr in procs]
  return ProgramNode(ProgramOp.PROGRAM, tuple(procs), prog.attrs, dtype=prog.dtype)


def _apply_pack(proc: ProgramNode, plan: _PackPlan, layouts: dict[str, WorkspaceLayout], typed_externs: set[str], frame_bytes: int) -> ProgramNode:
  params, body = _proc_parts(proc)
  name = proc.attrs["name"]
  layout = layouts[name]
  proc_attrs = {"workspace_layout": layout, "sz_w": sum(dtype.itemsize * n for dtype, n in layout), "frame_bytes": frame_bytes}
  if not plan.rename and not plan.callees:
    return _rebuild_proc(proc, params, body, **proc_attrs)

  # Slot BUFFER nodes (one decl per slot, sized to the slot max, tagged with a spill offset).
  slot_bufs: dict[str, ProgramNode] = {}
  for slot, size in plan.slot_size.items():
    attrs: dict[str, object] = {
      "name": slot,
      "shape": (size,),
      "address_space": "private",
      "device": DeviceSpec.parse(None),
    }
    if slot in plan.spill_offset:
      attrs["workspace_offset"] = plan.spill_offset[slot]
    slot_bufs[slot] = ProgramNode(ProgramOp.BUFFER, (), attrs, dtype=plan.slot_dtype[slot])

  def fn(n: ProgramNode) -> ProgramNode:
    if n.op == ProgramOp.BUFFER and n.attrs.get("name") in plan.rename:
      return slot_bufs[plan.rename[n.attrs["name"]]]
    if n.op == ProgramOp.VIEW and n.attrs.get("buffer") in plan.rename:
      buf = n.attrs["buffer"]
      offset = plan.buffer_offset.get(buf, 0)
      args = (p.add(n.args[0], p.const_int(offset)),) if offset else n.args
      return ProgramNode(ProgramOp.VIEW, args, {**n.attrs, "buffer": plan.rename[buf]}, dtype=n.dtype)
    if n.op == ProgramOp.CALL:
      callee = n.attrs["callee"]
      offsets = tuple((dtype, plan.own_spill.get(dtype, 0)) for dtype, _ in layouts.get(callee, ()))
      attrs = {**n.attrs, "workspace_offsets": offsets}
      if callee in typed_externs:
        attrs["typed_extern_workspace"] = True
      return ProgramNode(ProgramOp.CALL, n.args, attrs, dtype=n.dtype)
    return n

  new_body: list[ProgramNode] = []
  seen_slot: set[str] = set()
  for stmt in body:
    rewritten = rewrite(stmt, [Pattern(None, lambda n: True, fn)], rebuild=rebuild_program, fixpoint=False)
    if rewritten.op == ProgramOp.BUFFER:
      slot_name = rewritten.attrs["name"]
      if slot_name in seen_slot:
        continue  # one decl per slot (members collapse to the same node)
      seen_slot.add(slot_name)
    new_body.append(rewritten)

  return _rebuild_proc(proc, params, new_body, **proc_attrs)
