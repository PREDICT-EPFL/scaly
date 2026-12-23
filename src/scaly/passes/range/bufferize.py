"""Bufferization: Range IR stores become the statements of one program procedure.

Each ``STORE`` becomes a loop nest over its ranges that stores its value, in dependency order. A
private buffer is declared before its first write and a constant table before its first read. A
``REDUCE`` becomes an accumulator and its loops, placed in the outermost loop that binds every range
it depends on, so a reduction that does not vary along an inner loop runs once outside it.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from collections import ChainMap, Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace
from itertools import groupby

import numpy as np

from ...ir import program as p
from ...ir.expr import print_pieces
from ...ir.match import Pattern, rewrite
from ...ir.program import ProgramNode, ProgramOp, RangeKind
from ...ir.range import (
  AxisType,
  Carried,
  Compressed,
  Dense,
  Mapped,
  RangeGraph,
  RangeNode,
  RangeOp,
  SparseSlot,
  alu,
  const,
  domain_of,
  index,
  length,
  store as range_store,
  table,
  toposort,
)
from ...ir.types import dtypes
from ...utils.env import (
  _cholesky_column_tile_width,
  _extrema_short_axis_bound,
  _identity_copy_min_size,
  _probe_parameters,
  _scan_fusion_live_values,
  _extrema_no_unroll_mode,
  _fuse_clip_dual_enabled,
  _fuse_into_scans_enabled,
  _shift_scan_consumers_mode,
  _guard_identity_copies_enabled,
  _unswitch_selects_enabled,
  _guard_producers_enabled,
  _guard_ratio_min_enabled,
  _local_carries_enabled,
  _local_carry_lanes,
  _probe_thresholds_enabled,
  _share_across_fills_enabled,
  _vector_extrema_enabled,
)
from ...utils.names import NameScope
from ..arith import constant, fold_program
from ..program._common import buffer_refs, rebuild_program
from ..program.unswitch_selects import unswitch_select
from ..program.vector import LaneBuilder
from ..program.scheduling import ScalarNameAllocator, schedule_values
from .in_place import range_index_batches
from .scalarize import enters_loop
from .schedule import lane_eligible
from .symbolic import bounds, box_of, combine, is_const, is_table, linear, ranges, scalar_args, simplify, static, stride, substitute, tabulate, values

_KINDS = {AxisType.LOOP: RangeKind.GLOBAL, AxisType.REDUCE: RangeKind.REDUCE}
_INDEX_ZERO = p.const_int(0)
_COMPOUND = frozenset({RangeOp.SPARSE_CONTRACT, RangeOp.SCATTER_ADD})
_CLIP_DUAL_WIDTH = 2
_COMPARISONS = frozenset({ProgramOp.LT, ProgramOp.LE, ProgramOp.EQ, ProgramOp.NE})
_PREDICATES = _COMPARISONS | {ProgramOp.AND, ProgramOp.OR, ProgramOp.NOT, ProgramOp.ISFINITE}
_EXTREMA = frozenset({ProgramOp.MINIMUM, ProgramOp.MAXIMUM})
_EXTREMA_TERMS = _COMPARISONS | {
  ProgramOp.ABS,
  ProgramOp.ADD,
  ProgramOp.AND,
  ProgramOp.CAST,
  ProgramOp.ISFINITE,
  ProgramOp.MUL,
  ProgramOp.NEG,
  ProgramOp.NOT,
  ProgramOp.OR,
  ProgramOp.SELECT,
  ProgramOp.SUB,
  RangeOp.CONST,
  RangeOp.INDEX,
  RangeOp.RANGE,
}
type _StorageSpan = tuple[str, int, int, bool]


@dataclass
class _Fusion:
  """Alias checks for F and H, with stack storage verified after workspace packing."""

  assume_disjoint: bool
  changed: bool = False

  def overlaps(self, left: _StorageSpan, right: _StorageSpan) -> bool:
    if left[0] == right[0]:
      return _overlap(left, right)
    return not (self.assume_disjoint or left[3] or right[3])

  def conflicts(self, left: Sequence[_StorageSpan | None], right: Sequence[_StorageSpan | None]) -> bool:
    return any(a is None or b is None or self.overlaps(a, b) for a in left for b in right)


@dataclass(frozen=True, slots=True)
class _Scope:
  """The statements of one loop body, the ranges bound around it, and the values already lowered there."""

  bound: frozenset[RangeNode]
  statements: list[ProgramNode]
  lowered: ChainMap[RangeNode, ProgramNode]
  staged: dict[RangeNode, ProgramNode] = field(default_factory=dict)


def bufferize(
  stores: Sequence[RangeNode],
  names: NameScope,
  buffers: dict[str, ProgramNode],
  *,
  lanes: LaneBuilder,
  fold_reorders: Callable[[str], bool] | None = None,
  scheduled: set[ProgramNode] | None = None,
  procedure: Callable[[str, str, list[ProgramNode], list[ProgramNode], int], None] | None = None,
  fusion: _Fusion | None = None,
) -> list[ProgramNode]:
  """The statements that run ``stores`` and every store they read, given the parameter ``buffers`` by name.

  ``procedure(symbol, name, params, body, input_count)`` adds a procedure called ``name`` for a branch of a ``cond`` to the
  program, given the branch function's symbol. ``name`` comes from ``names``, so no parameter of the caller shadows it.
  """
  return _Bufferize(names, buffers, lanes=lanes, scheduled=scheduled, procedure=procedure, fusion=fusion).run(
    _Sharing(_forward_product_outputs(stores)), fold_reorders=fold_reorders
  )


def _forward_product_outputs(stores: Sequence[RangeNode]) -> Sequence[RangeNode]:
  """Send a contraction's export directly to the destination of its sole layout copy."""
  if not any(s.op == RangeOp.STORE and s.args[2].op == RangeOp.INDEX and s.args[2].args[0].op == RangeOp.SPARSE_CONTRACT for s in stores):
    return stores
  uses = Counter(a for n in toposort(stores) for a in n.args)
  uses.update(stores)
  result = []
  for root in stores:
    writes: list[tuple[RangeNode, RangeNode, Sequence[RangeNode]]] = []
    dest, product = root, None
    while dest.op == RangeOp.STORE and uses[dest] == 1:
      previous, at, value, *loops = dest.args
      if value.op != RangeOp.INDEX or uses[value] != 1 or value.args[0].op != RangeOp.SPARSE_CONTRACT:
        break
      source, old = value.args
      if product is not None and source is not product:
        break
      product = source
      writes.append((old, at, loops))
      dest = previous
    if product is None or uses[product] != len(writes) or dest.op != RangeOp.PARAM or _kind(dest) != "output" or uses[dest] != 1:
      result.append(root)
      continue
    slot = product.attrs["result"]
    export = product.args[slot]
    if uses[export] != 1 or export.args[0].op != RangeOp.PARAM or uses[export.args[0]] != 1 or _size(dest) != _size(export):
      result.append(root)
      continue
    permutation = _copy_permutation(writes, _size(dest))
    if permutation is None:
      result.append(root)
      continue
    at = simplify(index(table(permutation), export.args[1]))
    export = RangeNode(export.op, (dest, at, *export.args[2:]), export.attrs, dtype=export.dtype)
    result.append(RangeNode(product.op, (*product.args[:slot], export, *product.args[slot + 1 :]), product.attrs, dtype=product.dtype))
  return result


def _copy_permutation(writes: Sequence[tuple[RangeNode, RangeNode, Sequence[RangeNode]]], size: int) -> np.ndarray | None:
  copies = []
  total = 0
  for old, new, loops in writes:
    if not all(isinstance(domain_of(r), (Dense, SparseSlot)) for r in loops) or not all(static(n) and ranges(n) <= set(loops) for n in (old, new)):
      return None
    shape = tuple(int(bounds(r)[1]) + 1 for r in loops)
    total += math.prod(shape)
    if total > size:
      return None
    copies.append(tabulate((old, new), tuple(loops), shape))
  if total != size:
    return None
  old, new = (np.concatenate([pair[k].ravel() for pair in copies]) for k in (0, 1))
  points = np.arange(size)
  if not np.array_equal(np.sort(old), points) or not np.array_equal(np.sort(new), points):
    return None
  permutation = np.empty(size, dtype=np.int64)
  permutation[old] = new
  return permutation


def _operands(node: RangeNode) -> tuple[RangeNode, ...]:
  """The nodes whose values lowering ``node`` reads; a reduction lowers its body inside its own loops."""
  return (node.args[1],) if node.op == RangeOp.INDEX else () if node.op in (RangeOp.RANGE, RangeOp.REDUCE) else node.args


def _threshold_reduction(node: RangeNode, uses: Counter[RangeNode], probes: int, min_length: int) -> RangeNode | None:
  if node.op != ProgramOp.LT:
    return None
  lhs, tolerance = node.args
  if lhs.dtype != dtypes.float64 or not is_const(tolerance) or not math.isfinite(tolerance.attrs["value"]):
    return None
  reduction = lhs
  if lhs.op == ProgramOp.MUL:
    a, b = lhs.args
    scale, reduction = (a, b) if is_const(a) else (b, a)
    if uses[lhs] != 1 or not is_const(scale) or not 0 < scale.attrs["value"] < math.inf:
      return None
  if reduction.op != RangeOp.REDUCE or reduction.attrs["kind"] != "max" or uses[reduction] != 1 or ranges(reduction):
    return None
  start, body, *axes = reduction.args
  if not is_const(start) or start.attrs["value"] != -math.inf or body.op != ProgramOp.ABS:
    return None
  if not axes or any(r.attrs["axis_type"] != AxisType.REDUCE or not isinstance(domain_of(r), Dense) for r in axes):
    return None
  sizes = [r.attrs["domain"].length for r in axes]
  if sizes[-1] < probes or math.prod(sizes) < min_length:
    return None
  (term,) = body.args
  for n in toposort((term,), scalar_args):
    if n.op == RangeOp.INDEX and ("stage_read" in n.attrs or not static(n.args[1])):
      return None
    if not n.dtype.is_floating or n.op == RangeOp.INDEX or n is term and n.op == ProgramOp.SUB:
      continue
    if n.op != ProgramOp.SELECT or not static(n.args[0]):
      return None
  return reduction


def _probe_predicate(value: RangeNode, uses: Counter[RangeNode], lowered: ChainMap[RangeNode, ProgramNode]) -> RangeNode | None:
  probes, min_length = _probe_parameters()
  if not probes or value.op != ProgramOp.AND:
    return None
  pending, reductions = [value], []
  while pending:
    node = pending.pop()
    if uses[node] != 1:
      return None
    if node.op == ProgramOp.AND:
      pending.extend(node.args)
    elif (reduction := _threshold_reduction(node, uses, probes, min_length)) is None or reduction in lowered:
      return None
    else:
      reductions.append(reduction)
  # Producer buffers retain their identity. Substitute only coordinates in the scalar bodies.
  sources = {n.args[0]: n.args[0] for reduction in reductions for n in toposort((reduction.args[1],), scalar_args) if n.op == RangeOp.INDEX}
  prefixes = []
  for point in range(probes):
    memo = dict(sources)
    replacements = {}
    for reduction in reductions:
      _, body, *axes = reduction.args
      coordinates = {r: const(point if r is axes[-1] else 0) for r in axes}
      replacements[reduction] = substitute(body, {**sources, **coordinates}, memo=memo)
    prefixes.append(substitute(value, replacements, memo=memo))
  return prefixes[0] if probes == 1 else alu(ProgramOp.AND, *prefixes)


def _local_carry_body(
  body: list[ProgramNode],
  rings: dict[int, tuple[ProgramNode, ProgramNode, ProgramNode, ProgramNode, int]],
  names: NameScope,
) -> tuple[list[ProgramNode], dict[tuple[int, int], ProgramNode]] | None:
  # With only scalar statements, every store happens on every trip and no view can escape.
  if any(s.op != ProgramOp.STORE and not (s.op == ProgramOp.ASSIGN and s.attrs.get("declare")) for s in body):
    return None
  addresses = {s.attrs["target"]: s.args[0] for s in body if s.op == ProgramOp.ASSIGN and s.dtype == dtypes.int64}
  address_vars: set[str] = set()

  def expand(var: ProgramNode) -> ProgramNode:
    name = var.attrs["name"]
    address_vars.add(name)
    return addresses[name]

  expand_index = [Pattern(ProgramOp.VAR, lambda n: n.attrs["name"] in addresses, expand)]
  expanded: dict[ProgramNode, ProgramNode] = {}

  def location(view: ProgramNode) -> tuple[str, ProgramNode]:
    at = rewrite(view.args[0], expand_index, rebuild=rebuild_program, fixpoint=False, revisit=True, memo=expanded)
    return view.attrs["buffer"], at

  reads, writes = {}, {}
  for j, (old, new, entering, leaving, size) in rings.items():
    for lane in range(size):
      reads[old.attrs["name"], _view(_view(old, entering), p.const_int(lane)).args[0]] = (j, lane)
      writes[new.attrs["name"], _view(_view(new, leaving), p.const_int(lane)).args[0]] = (j, lane)
  ring_names = {name for name, _ in (*reads, *writes)}
  loads, stores, written = {}, {}, set()
  for n in p.walk_program(p.block(*body)):
    if n.op not in (ProgramOp.LOAD, ProgramOp.STORE) or n.args[0].attrs["buffer"] not in ring_names:
      continue
    address = location(n.args[0])
    if n.op == ProgramOp.LOAD and address in reads:
      loads[n] = reads[address]
    elif n.op == ProgramOp.STORE and address in writes and (lane := writes[address]) not in written:
      stores[n] = lane
      written.add(lane)
    else:
      return None
  # Check statement multiplicity as well as distinct nodes, which the walk visits once.
  if len(written) != len(writes) or sum(s in stores for s in body) != len(writes):
    return None

  locals_ = {lane: p.var(names.allocate("carry"), dtypes.float64) for lane in reads.values()}
  replace_loads = [Pattern(ProgramOp.LOAD, loads.__contains__, lambda n: locals_[loads[n]])]
  memo: dict[ProgramNode, ProgramNode] = {}
  rewritten, commit = [], []
  for stmt in body:
    if stmt in stores:
      value = rewrite(stmt.args[1], replace_loads, rebuild=rebuild_program, fixpoint=False, memo=memo)
      next_name = names.allocate("next_carry")
      rewritten.append(p.assign(next_name, value, declare=True))
      commit.append(p.assign(locals_[stores[stmt]].attrs["name"], p.var(next_name, value.dtype)))
    else:
      rewritten.append(rewrite(stmt, replace_loads, rebuild=rebuild_program, fixpoint=False, memo=memo))
  # Parity addresses may have been named by store scheduling.
  live: set[str] = set()
  kept = []
  for stmt in reversed(rewritten):
    if stmt.op == ProgramOp.ASSIGN and (target := stmt.attrs["target"]) in address_vars and target not in live:
      continue
    live.update(n.attrs["name"] for n in p.walk_program(stmt) if n.op == ProgramOp.VAR)
    kept.append(stmt)
  return [*reversed(kept), *commit], locals_


_TRAPS = frozenset({ProgramOp.DIV, ProgramOp.MOD, ProgramOp.FLOORDIV, ProgramOp.FLOORMOD})


@dataclass(frozen=True, slots=True)
class _Guard:
  """Statements that run only where ``condition`` holds; otherwise ``defaults`` get a constant their readers ignore."""

  members: tuple[RangeNode, ...]
  condition: RangeNode
  defaults: tuple[RangeNode, ...]


@dataclass(frozen=True, slots=True)
class _ScanConsumer:
  clip: RangeNode
  dual: RangeNode
  read: RangeNode
  slot: int
  lanes: int
  initial: tuple[RangeNode, RangeNode, int] | None = None


@dataclass(frozen=True, slots=True)
class _ScanProducer:
  store: RangeNode
  segment: int
  lanes: int


def _cheap(node: RangeNode) -> bool:
  """Whether ``node`` is arithmetic that cannot trap on scalar entries of inputs at constant positions."""
  for n in toposort((node,), scalar_args):
    if n.op == RangeOp.INDEX:
      if n.args[0].op != RangeOp.PARAM or _kind(n.args[0]) != "input" or not is_const(n.args[1]):
        return False
    elif n.op != RangeOp.CONST and (not isinstance(n.op, ProgramOp) or n.dtype.is_integer and n.op in _TRAPS):
      return False
  return True


def _necessary(stmt: RangeNode) -> RangeNode | None:
  """The cheap conjuncts of a scalar Boolean store's value, which hold wherever that value is true."""
  if stmt.op != RangeOp.STORE or stmt.attrs or len(stmt.args) != 3 or not stmt.dtype.is_bool or not is_const(stmt.args[1]):
    return None
  found, pending = None, [stmt.args[2]]
  while pending:
    n = pending.pop()
    if n.op == ProgramOp.AND:
      pending.extend(reversed(n.args))
    elif _cheap(n):
      found = n if found is None else alu(ProgramOp.AND, found, n)
  return found


def _key(stmt: RangeNode) -> RangeNode | str:
  """Every output of one invocation is one statement."""
  return stmt.attrs["invocation"] if stmt.op in (RangeOp.CALL, RangeOp.CARRIED_LOOP) else stmt


def _within(roots: Iterable[RangeNode]) -> list[RangeNode]:
  return toposort(roots, lambda n: () if n.op in _STATEMENTS or n.op == RangeOp.PARAM else n.args)


def _guarded_reads(stmt: RangeNode, members: set[RangeNode | str]) -> list[tuple[RangeNode, dict[RangeNode, None]]] | None:
  """Each read of ``members`` in the value ``stmt`` stores, with the select predicates true wherever that read matters.

  None when ``stmt`` reads a member anywhere else: in a position, a bound, or as another kind of statement.
  """
  if stmt.op != RangeOp.STORE:
    return None
  _, position, value, *loops = stmt.args
  order = _within((value,))
  positions = [n.args[1] for n in order if n.op == RangeOp.INDEX]
  if any(n.op == RangeOp.INDEX and _key(n.args[0]) in members for n in _within((position, *loops, *positions))):
    return None
  held: dict[RangeNode, dict[RangeNode, None]] = {value: {}}
  found = []
  for n in reversed(order):
    # Positions read no member, so a node only they reach is skipped.
    if (facts := held.get(n)) is None:
      continue
    if n.op == RangeOp.INDEX:
      if _key(n.args[0]) in members:
        found.append((n.args[0], facts))
      continue
    arms = [(a, facts) for a in n.args]
    if n.op == ProgramOp.SELECT:
      arms[1] = (n.args[1], {**facts, n.args[0]: None})
    for a, known in arms:
      held[a] = {q: None for q in held[a] if q in known} if a in held else known
  return found


def _owned(stmt: RangeNode, sharing: _Sharing, skipped: Callable[[RangeNode], bool], called: set[str]) -> tuple[RangeNode, ...] | None:
  """The private buffers ``stmt`` alone writes, once each, when it is a pure statement a guard can hold."""
  if skipped(stmt) or stmt in sharing.regions:
    return None
  if stmt.op == RangeOp.STORE and stmt.args[0].op == RangeOp.PARAM:
    buffers = (stmt.args[0],)
  elif stmt.op == RangeOp.CALL and stmt.attrs["kind"] == "call" and stmt.attrs.get("pure"):
    if stmt.attrs["invocation"] in sharing.fused or stmt.attrs["invocation"] in called:
      return None
    buffers = tuple(buf for _, buf in stmt.attrs["outputs"])
  else:
    return None
  if all(_kind(b) == "private" and sharing.location(b)[0] is b and b not in sharing.groups and len(sharing.writes[b]) == 1 for b in buffers):
    return buffers
  return None


def _guards(statements: Sequence[RangeNode], sharing: _Sharing, skipped: Callable[[RangeNode], bool], called: set[str]) -> dict[RangeNode, _Guard]:
  """Groups of private producers whose results matter only under a condition available before them, by first member.

  A group ends at a scalar Boolean store with a cheap necessary condition and takes the statements just
  before it that it, or another such store in the group, reads.
  """
  guards: dict[RangeNode, _Guard] = {}
  end = len(statements)
  while (last := next((i for i in reversed(range(end)) if _necessary(statements[i]) is not None), None)) is not None:
    first = last
    needed = {_key(n) for n in _within(statements[last].args) if n.op in _STATEMENTS}
    while first > 0 and (_key(statements[first - 1]) in needed or _necessary(statements[first - 1]) is not None):
      first -= 1
      needed |= {_key(n) for n in _within(statements[first].args) if n.op in _STATEMENTS}
    # The group starts after its last member that cannot be guarded, which then runs before it.
    first = next((i + 1 for i in reversed(range(first, last + 1)) if _owned(statements[i], sharing, skipped, called) is None), first)
    outside = (*statements[:first], *statements[last + 1 :])
    guard = _guard(statements[first : last + 1], outside, sharing, skipped, called) if first <= last else None
    if guard is not None:
      guards[guard.members[0]] = guard
    end = first if guard is not None else last
  return guards


def _guard(
  group: Sequence[RangeNode], outside: Sequence[RangeNode], sharing: _Sharing, skipped: Callable[[RangeNode], bool], called: set[str]
) -> _Guard | None:
  """The guard of ``group``, when every read from outside it is a select arm whose result the skipped path cannot change.

  That holds for a read under a cheap predicate that every outside read sits under, which joins the
  condition, or under a stored flag whose cheap necessary condition joins it, so the flag stays exact.
  """
  members = {_key(s) for s in group}
  if any(_key(s) in members for s in outside):
    return None
  owned: dict[RangeNode, None] = {}
  for stmt in group:
    if (buffers := _owned(stmt, sharing, skipped, called)) is None:
      return None
    owned.update(dict.fromkeys(buffers))
  readers: dict[RangeNode, None] = {}
  for b in owned:
    for version, access in sharing.reads[b]:
      if access.statement is version or access.statement in sharing.fused_into:
        return None
      if _key(access.statement) not in members:
        readers[access.statement] = None
  escapes = []
  for stmt in readers:
    found = _guarded_reads(stmt, members)
    if found is None:
      return None
    escapes += found
  if not escapes:
    return None
  flags = {s: None for s, _ in escapes if _necessary(s) is not None}
  if any(s not in flags and (s.op != RangeOp.STORE or _size(s.args[0]) != 1 or s.dtype.is_integer) for s, _ in escapes):
    return None
  condition = None
  for q in escapes[0][1]:
    if _cheap(q) and all(q in facts for _, facts in escapes):
      condition = q if condition is None else alu(ProgramOp.AND, condition, q)
  if flags and all(s in flags or any(q.op == RangeOp.INDEX and q.args[0] in flags for q in facts) for s, facts in escapes):
    either = None
    for flag in flags:
      necessary = _necessary(flag)
      assert necessary is not None
      either = necessary if either is None else alu(ProgramOp.OR, either, necessary)
    assert either is not None
    condition = either if condition is None else alu(ProgramOp.AND, condition, either)
  if condition is None:
    return None
  return _Guard(tuple(group), condition, tuple({s: None for s, _ in escapes}))


class _Bufferize:
  def __init__(
    self,
    names: NameScope,
    buffers: dict[str, ProgramNode],
    *,
    lanes: LaneBuilder,
    lane_mode: bool = False,
    scheduled: set[ProgramNode] | None = None,
    in_lanes: bool = False,
    procedure: Callable[[str, str, list[ProgramNode], list[ProgramNode], int], None] | None = None,
    fusion: _Fusion | None = None,
  ) -> None:
    self.names, self.buffers = names, dict(buffers)
    self.lanes = lanes
    self.procedure = procedure
    self.fusion = fusion
    self.active: RangeNode | None = None
    self.lane_mode = lane_mode
    self.scalars = ScalarNameAllocator(names)
    self.scheduled = set() if scheduled is None else scheduled
    self.widened: dict[ProgramNode, bool] = {}
    self.in_lanes = in_lanes  # everything lowered here runs inside a loop with SIMD lanes
    self.top = _Scope(frozenset(), [], ChainMap())
    self.tables: dict[RangeNode, ProgramNode] = {}
    self.vars: dict[RangeNode, str] = {}
    self.done: set[RangeNode] = set()
    self.called: set[str] = set()
    self.sharing: _Sharing
    self.scan_consumers: dict[str, list[_ScanConsumer]] = {}
    self.consumed_in_scan: set[RangeNode] = set()
    self.scan_producers: dict[str, list[_ScanProducer]] = {}
    self.vector_extrema = _vector_extrema_enabled()
    self.unswitch_selects = _unswitch_selects_enabled()
    self.unswitch_private: set[str] = set()
    self.unswitch_aliases: dict[str, str] = {}
    self.guard_ratio_min = _guard_ratio_min_enabled()
    self.shift_scan = _shift_scan_consumers_mode()
    self.compared_extrema: set[RangeNode] = set()
    self.quiet_values: set[ProgramNode] = set()

  def run(self, sharing: _Sharing, *, hoist: bool = False, fold_reorders: Callable[[str], bool] | None = None) -> list[ProgramNode]:
    self.sharing = sharing
    self.views = sharing.call_views(self.buffers, fold_reorders)
    statements = [node for node in (sharing.hoisted if hoist else sharing.body) if node.op in _STATEMENTS and node not in sharing.regions]
    if self.vector_extrema:
      compared: set[RangeNode] = set()
      escaping: set[RangeNode] = set()
      for node in toposort((*sharing.hoisted, *sharing.body)):
        uses = compared if node.op in _COMPARISONS else escaping
        uses.update(a for a in node.args if a.op == RangeOp.REDUCE)
      self.compared_extrema = compared - escaping

    def axes(node: RangeNode) -> tuple[RangeNode, ...]:
      if (
        node not in copies
        and node not in paired
        and node.op == RangeOp.STORE
        and not node.attrs
        and node.args[0].op == RangeOp.PARAM
        and _kind(node.args[0]) == "output"
      ):
        return node.args[3:]
      return ()

    def skipped(node: RangeNode) -> bool:
      return (
        node in absorbed
        or node in delayed
        or node in self.done
        or node in sharing.initial_fills
        or sharing.elides(node)
        or node in sharing.fused_into
        or node in self.views
      )

    paired: dict[RangeNode, list[tuple[RangeNode, RangeNode]]] = {}
    absorbed: set[RangeNode] = set()
    delayed: set[RangeNode] = set()
    if _share_across_fills_enabled() and not hoist and not self.lane_mode and self.active is None:
      statements = self.share_across_fills([node for node in statements if not skipped(node)])
    if self.fusion is not None and not hoist and not self.lane_mode and self.active is None:
      if _fuse_clip_dual_enabled():
        statements = [node for node in statements if not skipped(node)]
        paired, absorbed = self.clip_dual_pairs(tuple(statements), self.fusion)
      if _fuse_into_scans_enabled():
        if paired:
          self.scan_consumers = self.plan_scan_consumers(statements, paired, absorbed, self.fusion)
        self.scan_producers = self.plan_scan_producers([node for node in statements if not skipped(node)], paired, self.fusion)
        delayed = {piece.store for pieces in self.scan_producers.values() for piece in pieces}
      self.fusion.changed |= bool(paired or delayed)

    copies = {}
    if _guard_identity_copies_enabled() and not hoist and not self.lane_mode and self.active is None:
      copies = {node: (i, *copy) for i, node in enumerate(statements) if not skipped(node) and (copy := self.identity_copy(node)) is not None}

    guarded = _guard_producers_enabled() and not hoist and not self.lane_mode

    def unavailable(node: RangeNode) -> bool:
      return skipped(node) or node in paired or node in copies

    guards = _guards(statements, sharing, unavailable, self.called) if guarded else {}
    for loops, group in groupby(statements, axes):
      pending: Iterable[RangeNode] = group
      if loops:
        writes = [node for node in group if not skipped(node)]
        if len(writes) > 1 and self.share_outputs(writes, loops):
          self.done.update(writes)
          continue
        pending = writes
      for node in pending:
        if node in guards:
          self.guard(guards[node])
        if skipped(node):
          continue
        if node in paired:
          for clip, update in paired[node]:
            if clip in self.consumed_in_scan:
              continue
            loops = clip.args[3:]

            def write(scopes: list[_Scope]) -> None:
              self.store(clip, scopes, skip=len(loops))
              self.store(update, scopes, skip=len(loops))

            self.nest(loops, [self.top], write)
          self.done.add(node)
          continue
        if node in copies:
          i, predicate, invert, copy = copies[node]
          source = predicate.args[0]
          if (
            source in self.done
            or source.op == RangeOp.CALL
            and source.attrs["invocation"] in self.called
            or source.op == RangeOp.PARAM
            and source.attrs["name"] in self.buffers
          ):
            batch = [(node, copy)]
            for j in range(i + 1, len(statements)):
              next_node = statements[j]
              if skipped(next_node):
                continue
              if next_node not in copies or copies[next_node][1:3] != (predicate, invert):
                break
              batch.append((next_node, copies[next_node][-1]))
            condition = self.lower(predicate, [self.top])
            if condition.op != ProgramOp.VAR:
              name = self.names.allocate("v")
              self.top.statements.append(p.assign(name, condition, declare=True))
              condition = self.top.lowered[predicate] = p.var(name, dtypes.bool_)
            if invert:
              condition = ProgramNode(ProgramOp.NOT, (condition,), dtype=dtypes.bool_)
            branch = _Scope(self.top.bound, [], self.top.lowered.new_child())
            for original, copy in batch:
              self.store(copy, [branch])
              self.done.add(original)
            self.top.statements.append(p.if_(condition, branch.statements))
            continue
        if node.op in _COMPOUND:
          self.compound(node)
        elif node.op == RangeOp.STORE:
          self.store(node)
        else:
          self.control(node)
        self.done.add(node)
    return self.share(self.top.statements, lanes=self.in_lanes)

  def bound_view(self, source: RangeNode) -> tuple[ProgramNode, bool] | None:
    """Resolve the same view as buffer() without declaring storage while looking ahead."""
    view, root = self.views.get(source), _root(source)
    if root.op != RangeOp.PARAM:
      return None
    if (buf := self.buffers.get(root.attrs["name"])) is not None:
      backing = self.buffers.get(_base(buf)) if buf.op == ProgramOp.VIEW else buf
      return _view(buf, _INDEX_ZERO), backing is not None and backing.attrs.get("address_space") == "private"
    base, offset = view or self.sharing.location(root)
    if base is root:
      buf = p.buffer(root.attrs["name"], root.dtype, (_size(root),), address_space="private")
      return _view(buf, _INDEX_ZERO), True
    backing = self.bound_view(base)
    return None if backing is None else (_view(backing[0], p.const_int(offset)), backing[1])

  def storage_span(self, source: RangeNode, position: RangeNode | None = None, *, private: bool = False) -> _StorageSpan | None:
    bound = self.bound_view(source)
    if bound is None or private and not bound[1]:
      return None
    view, stack = bound
    at = fold_program(view.args[0], strict=True)
    if at.op != ProgramOp.CONST_INT:
      return None
    size = _size(source)
    if position is None:
      low, high = 0, size - 1
    else:
      if not static(position):
        return None
      low, high = bounds(position)
      if not 0 <= low <= high < size:
        return None
    start = at.attrs["value"]
    return _base(view), start + int(low), start + int(high) + 1, stack

  def share_across_fills(self, statements: list[RangeNode]) -> list[RangeNode]:
    """Move private constant fills across scalar stores before vector lowering obscures their bounds."""
    cursor = 0
    while cursor < len(statements):
      start = cursor
      while cursor < len(statements) and _scalar_store(statements[cursor]):
        cursor += 1
      if cursor == start:
        cursor += 1
        continue
      first_fill = cursor
      while cursor < len(statements) and _constant_fill(statements[cursor]):
        cursor += 1
      if first_fill == cursor or cursor == len(statements) or not _scalar_store(statements[cursor]):
        continue
      crossed = statements[start:first_fill]
      fills = statements[first_fill:cursor]
      work = {n for s in crossed for n in _tree(s) if n.dtype.is_floating and n.op in (ProgramOp.SQRT, ProgramOp.DIV)}
      if work.isdisjoint(_tree(statements[cursor])) or not self.independent_fills(fills, crossed):
        continue
      statements[start:cursor] = [*fills, *crossed]
    return statements

  def independent_fills(self, fills: list[RangeNode], crossed: list[RangeNode]) -> bool:
    targets = []
    for dest, at, _, *axes in (node.args for node in fills):
      if ranges(at) - set(axes) or (span := self.storage_span(dest, at, private=True)) is None:
        return False
      targets.append(span)
    for stmt in crossed:
      accesses = [(stmt.args[0], stmt.args[1])]
      for node in _tree(stmt):
        if node.op == RangeOp.REDUCE or node.op == RangeOp.INDEX and node.attrs:
          return False
        if node.op == RangeOp.INDEX and not is_table(node.args[0]):
          accesses.append((node.args[0], node.args[1]))
      for source, at in accesses:
        span = self.storage_span(source, at)
        if span is None or any(_overlap(span, target) for target in targets):
          return False
    return True

  def clip_dual_pairs(
    self, statements: tuple[RangeNode, ...], fusion: _Fusion
  ) -> tuple[dict[RangeNode, list[tuple[RangeNode, RangeNode]]], set[RangeNode]]:
    """Move a dual update to its clip, proving the move against the resolved storage of both stores."""
    order = {stmt: i for i, stmt in enumerate(statements)}
    paired: dict[RangeNode, list[tuple[RangeNode, RangeNode]]] = {}
    absorbed: set[RangeNode] = set()
    reads: set[_StorageSpan] = set()
    writes: set[_StorageSpan] = set()
    for end, dual in enumerate(statements):
      if dual.op != RangeOp.STORE or dual.attrs or dual.dtype != dtypes.float64 or dual.args[2].op != ProgramOp.SUB:
        continue
      total, loaded = dual.args[2].args
      if not _same_index(loaded, dual.args[1]):
        continue
      clip = loaded.args[0]
      start = order.get(clip, end)
      if start >= end or clip in paired or clip in absorbed:
        continue
      match = self.clip_dual_stores(clip, dual, total, statements[start - 1] if start else None, fusion)
      if match is None:
        continue
      pieces, temp, inputs, clip_span, dual_span = match
      destinations = {clip_span, dual_span}
      if any(fusion.overlaps(a, b) for a in destinations for b in reads | writes) or any(fusion.overlaps(a, b) for a in inputs for b in writes):
        continue
      for other in statements[start + 1 : end]:
        if other.op != RangeOp.STORE or other.attrs:
          break
        out = self.storage_span(other.args[0])
        if out is None or any(fusion.overlaps(out, b) for b in inputs | destinations):
          break
        loaded_spans = (self.storage_span(n.args[0]) for n in _tree(other) if n.op == RangeOp.INDEX and not is_table(n.args[0]))
        if any(span is None or fusion.overlaps(span, dual_span) for span in loaded_spans):
          break
      else:
        paired[clip] = pieces
        absorbed.add(dual)
        if temp is not None:
          absorbed.add(temp)
        reads.update(inputs)
        writes.update(destinations)
    return paired, absorbed

  def clip_dual_stores(
    self, clip: RangeNode, dual: RangeNode, dual_total: RangeNode, previous: RangeNode | None, fusion: _Fusion
  ) -> tuple[list[tuple[RangeNode, RangeNode]], RangeNode | None, set[_StorageSpan], _StorageSpan, _StorageSpan] | None:
    shape = _clip_dual_shape(clip, vector=True)
    if shape is None or shape != _clip_dual_shape(dual, vector=True):
      return None
    rows, _ = shape
    dest, at, clipped, row, col = clip.args
    upper = _clip_bound(clipped, ProgramOp.MINIMUM)
    if upper is None:
      return None
    lower = _clip_bound(upper[0], ProgramOp.MAXIMUM)
    if lower is None:
      return None
    total = lower[0]
    temp = None
    if _same_index(total, at) and _same_index(dual_total, dual.args[1]) and total.args[0] is dual_total.args[0]:
      temp = total.args[0]
      root = _root(temp)
      if (
        temp is not previous
        or shape != _clip_dual_shape(temp, vector=False)
        or _kind(root) != "private"
        or root.attrs["name"] in self.buffers
        or self.sharing.location(root) != (root, 0)
        or self.sharing.groups.get(root, {root}) != {root}
        or len(self.sharing.writes[root]) != 1
        or any(version is not temp or access.statement not in (clip, dual) for version, access in self.sharing.reads[root])
      ):
        return None
      total = temp.args[2]
      total_axes = temp.args[3:]
    else:
      total_axes = (row, col)
      rebound = _clip_dual_sum(dual_total, dict(zip(dual.args[3:], (row, col), strict=True)))
      if rebound is None or _clip_dual_sum(total, {}) is not rebound:
        return None
    total = _clip_dual_sum(total, dict(zip(total_axes, (row, col), strict=True)))
    if total is None:
      return None
    clip_span, dual_span = self.storage_span(dest), self.storage_span(dual.args[0])
    if clip_span is None or dual_span is None or fusion.overlaps(clip_span, dual_span):
      return None
    inputs: set[_StorageSpan] = set()
    for bound in (lower[1], upper[1]):
      if bound.op != RangeOp.INDEX:
        continue
      source, position = bound.args
      terms, _ = linear(position)
      span = self.storage_span(source)
      low, high = bounds(position)
      if span is None or terms.keys() - {row, col} or not 0 <= low <= high < _size(source) or fusion.conflicts([span], [clip_span, dual_span]):
        return None
      inputs.add(span)
    old_dual = 0
    cut = None
    for arg in total.args:
      if arg.op == ProgramOp.SELECT:
        predicate, first, rest = arg.args
        if cut is not None or predicate.op != ProgramOp.LT or predicate.args[0] is not row or not is_const(predicate.args[1]):
          return None
        cut = predicate.args[1].attrs["value"]
        if not 0 < cut < rows:
          return None
        loads = (first, rest)
      else:
        loads = (arg,)
      for load in loads:
        source, position = load.args
        span = self.storage_span(source)
        if (
          span is None
          or fusion.overlaps(span, clip_span)
          or self.sharing.birth_time(source) >= self.sharing.birth_time(clip if temp is None else temp)
        ):
          return None
        if fusion.overlaps(span, dual_span):
          if len(loads) != 1 or span != dual_span or position is not simplify(at):
            return None
          old_dual += 1
        inputs.add(span)
    if old_dual != 1:
      return None

    pieces = []
    for begin, end in ((0, rows),) if cut is None else ((0, cut), (cut, rows)):
      axis = row if cut is None else RangeNode(row.op, row.args, {**row.attrs, "domain": Dense(end - begin)}, dtype=row.dtype)
      mapped = {row: axis + begin if begin else axis}
      summed = _clip_dual_sum(total, mapped, prefix=begin == 0 if cut is not None else None)
      assert summed is not None
      for load in summed.args:
        source, position = load.args
        low, high = bounds(position)
        terms, _ = linear(position)
        if low < 0 or high >= _size(source) or terms.get(col) != 1 or terms.keys() - {axis, col}:
          return None
      floor = _clamp_operand(ProgramOp.MAXIMUM, summed, lower, mapped)
      value = _clamp_operand(ProgramOp.MINIMUM, floor, upper, mapped)
      updated = alu(ProgramOp.SUB, summed, value)
      if not lane_eligible(updated):
        return None
      position = substitute(at, mapped)
      pieces.append((range_store(dest, position, value, (axis, col)), range_store(dual.args[0], position, updated, (axis, col))))
    return pieces, temp, inputs, clip_span, dual_span

  def plan_scan_consumers(
    self, statements: list[RangeNode], paired: dict[RangeNode, list[tuple[RangeNode, RangeNode]]], absorbed: set[RangeNode], fusion: _Fusion
  ) -> dict[str, list[_ScanConsumer]]:
    """Move a pointwise pair to the invocation that writes its stage slice."""
    limit = _scan_fusion_live_values()
    first: dict[str, int] = {}
    plans: dict[str, list[_ScanConsumer]] = defaultdict(list)
    for i, stmt in enumerate(statements):
      if stmt.op == RangeOp.CARRIED_LOOP:
        first.setdefault(stmt.attrs["invocation"], i)
      for clip, dual in paired.get(stmt, ()):
        loads = [n for n in _tree(clip) if n.op == RangeOp.INDEX]
        emitted = [n for n in loads if n.args[0].op == RangeOp.CARRIED_LOOP]
        if len(emitted) != 1:
          continue
        read = emitted[0]
        scan, position = read.args
        attrs = scan.attrs
        invocation, slot = attrs["invocation"], attrs["output"]
        start = first.get(invocation, i)
        domain = domain_of(attrs["range"])
        row, lane = clip.args[3:]
        if (
          start >= i
          or not isinstance(domain, Carried)
          or domain.trip
          or domain.cond
          or attrs["cond"] is not None
          or not attrs["n_carry"] <= slot < attrs["count_output"]
          or domain.length != length(domain_of(row))
          or (lanes := attrs["sizes"][slot]) != length(domain_of(lane))
          or _size(scan) != lanes * domain.length
          or any(n.op in _STATEMENTS - {RangeOp.STORE} for n in toposort(attrs["body"].roots))
        ):
          continue
        terms, offset = linear(position)
        if (
          offset != 0
          or terms.get(lane) != 1
          or terms.keys() - {row, lane}
          or terms.get(row, 0) != lanes
          and not (domain.length == 1 and row not in terms)
        ):
          continue
        reads = [self.storage_span(*n.args) for n in loads]
        writes = [self.storage_span(*n.args[:2]) for n in (clip, dual)]
        inputs = [self.storage_span(n) for n in scan.args]
        outputs = [self.storage_span(n) for _, n in attrs["outputs"]]
        other_reads = [span for load, span in zip(loads, reads, strict=True) if load is not read]
        if fusion.conflicts(writes, [*inputs, *outputs]) or fusion.conflicts(other_reads, outputs) or any(span is None for span in reads):
          continue
        windows = []
        for crossed in statements[start + 1 : i]:
          if crossed in absorbed or crossed.op == RangeOp.CARRIED_LOOP and crossed.attrs["invocation"] == invocation:
            continue
          if crossed.op != RangeOp.STORE or crossed.attrs:
            break
          stores = [s for piece in paired[crossed] for s in piece] if crossed in paired else [crossed]
          crossed_reads = [self.storage_span(*n.args) for s in stores for n in _tree(s) if n.op == RangeOp.INDEX and not is_table(n.args[0])]
          crossed_writes = [self.storage_span(*s.args[:2]) for s in stores]
          if fusion.conflicts(writes, crossed_reads) or fusion.conflicts([*reads, *writes], crossed_writes):
            break
          windows.append((crossed_reads, crossed_writes))
        else:
          initial = None
          group = paired[stmt]
          if self.shift_scan and not attrs["reverse"] and len(group) == 2 and group[1] == (clip, dual):
            seed_clip, seed_dual = group[0]
            carry = _incoming_consumer(clip, dual, read, seed_clip, seed_dual, lanes)
            if carry is not None:
              seed_writes = [self.storage_span(*n.args[:2]) for n in (seed_clip, seed_dual)]
              seed_reads = [self.storage_span(*n.args) for n in _tree(seed_clip) if n.op == RangeOp.INDEX]
              if (
                not fusion.conflicts(seed_writes, [*inputs, *outputs, *reads, *writes])
                and not fusion.conflicts(seed_reads, [*outputs, *writes])
                and all(
                  not fusion.conflicts(seed_writes, crossed_reads) and not fusion.conflicts([*seed_reads, *seed_writes], crossed_writes)
                  for crossed_reads, crossed_writes in windows
                )
              ):
                initial = seed_clip, seed_dual, carry
          piece = _ScanConsumer(clip, dual, read, slot, lanes, initial)
          peers = (*plans[invocation], piece)
          if _scan_live_values(attrs["carry_sizes"], (p.lanes for p in peers), (p.clip.args[2] for p in peers)) <= limit:
            plans[invocation].append(piece)
    return plans

  def emit_scan_consumers(
    self,
    invocation: str,
    outs: list[ProgramNode],
    body: list[ProgramNode],
    step: ProgramNode,
    count: ProgramNode,
    promoted: dict[tuple[int, int], ProgramNode],
  ) -> list[ProgramNode]:
    """Forward each emitted store's value at its original statement, before the next carry is committed."""
    pieces = self.scan_consumers.get(invocation, ())
    if not pieces or any(s.op not in (ProgramOp.STORE, ProgramOp.ASSIGN) for s in body):
      return []
    prefix: list[ProgramNode] = []
    suffix: list[ProgramNode] = []
    drain: list[ProgramNode] = []
    expand = _scan_indices(body)
    for piece in pieces:
      out = outs[piece.slot]
      offsets = [_view(out, p.const_int(lane)).args[0] for lane in range(piece.lanes)]
      writes: dict[ProgramNode, int] = {}
      for i, stmt in enumerate(body):
        if stmt.op != ProgramOp.STORE or _base(stmt.args[0]) != _base(out):
          continue
        at = expand(stmt.args[0].args[0])
        if at not in offsets or at in writes:
          break
        writes[at] = i
      else:
        if len(writes) == len(offsets):
          ordered = [writes[at] for at in offsets]
          incoming = self.incoming_consumer(piece, pieces, body, ordered, promoted) if piece.initial is not None else None
          if incoming is not None:
            assert piece.initial is not None
            self.scan_consumer_statements(piece, incoming, step, suffix, early=prefix, absolute=True)
            self.scan_consumer_statements(piece, incoming, count, drain, absolute=True)
            self.consumed_in_scan.update((piece.clip, piece.initial[0]))
          else:
            self.emit_scan_consumer(piece, body, ordered, step)
    if drain:
      body[:] = [*prefix, *body, *suffix]
    return drain

  def incoming_consumer(
    self,
    piece: _ScanConsumer,
    pieces: Sequence[_ScanConsumer],
    body: list[ProgramNode],
    writes: list[int],
    promoted: dict[tuple[int, int], ProgramNode],
  ) -> list[ProgramNode] | None:
    assert piece.initial is not None and self.fusion is not None
    fusion = self.fusion
    seed_clip, seed_dual, carry = piece.initial
    if any((carry, lane) not in promoted for lane in range(piece.lanes)):
      return None
    incoming = [promoted[carry, lane] for lane in range(piece.lanes)]
    declared = {s.attrs["target"]: s.args[0] for s in body if s.op == ProgramOp.ASSIGN and s.attrs.get("declare")}
    commits = {s.attrs["target"]: s.args[0] for s in body if s.op == ProgramOp.ASSIGN and not s.attrs.get("declare")}

    def value(node: ProgramNode) -> ProgramNode:
      while node.op == ProgramOp.VAR and node.attrs["name"] in declared:
        node = declared[node.attrs["name"]]
      return node

    if any(
      var.attrs["name"] not in commits or value(commits[var.attrs["name"]]) is not value(body[i].args[1])
      for var, i in zip(incoming, writes, strict=True)
    ):
      return None
    reads = [self.storage_span(*n.args) for stmt in (seed_clip, piece.clip) for n in _tree(stmt) if n.op == RangeOp.INDEX]
    writes_ = [self.storage_span(*n.args[:2]) for n in (seed_clip, seed_dual, piece.clip, piece.dual)]
    for other in pieces:
      if other is piece:
        continue
      other_stores = (other.clip, other.dual, *(other.initial[:2] if other.initial else ()))
      other_reads = [self.storage_span(*n.args) for stmt in other_stores for n in _tree(stmt) if n.op == RangeOp.INDEX]
      other_writes = [self.storage_span(*n.args[:2]) for n in other_stores]
      if fusion.conflicts(writes_, other_reads) or fusion.conflicts([*reads, *writes_], other_writes):
        return None
    return incoming

  def emit_scan_consumer(self, piece: _ScanConsumer, body: list[ProgramNode], writes: list[int], step: ProgramNode) -> None:
    names = [self.names.allocate("emitted") for _ in writes]
    for i, name in sorted(zip(writes, names, strict=True), reverse=True):
      view, value = body[i].args
      body[i : i + 1] = [p.assign(name, value, declare=True), p.store(view, p.var(name, view.dtype))]

    self.scan_consumer_statements(piece, [p.var(name, piece.read.dtype) for name in names], step, body)
    self.consumed_in_scan.add(piece.clip)

  def scan_consumer_statements(
    self,
    piece: _ScanConsumer,
    values: Sequence[ProgramNode],
    step: ProgramNode,
    body: list[ProgramNode],
    *,
    early: list[ProgramNode] | None = None,
    absolute: bool = False,
  ) -> None:
    row, lane = piece.clip.args[3:]
    stores: tuple[list[ProgramNode], list[ProgramNode]] = ([], [])
    absolute_reads = [n for n in _tree(piece.clip) if n.op == RangeOp.INDEX and n is not piece.read] if absolute else []
    for j, value in enumerate(values):
      first = body if early is None else early
      scope = _Scope(frozenset({row, lane}), first, ChainMap({row: step, lane: p.const_int(j), piece.read: value}))
      total = piece.dual.args[2].args[0]
      if absolute:
        position = _strided_index(step, j, piece.lanes)
        for load in absolute_reads:
          scope.lowered[load] = p.load(self.view(self.buffer(load.args[0]), position, load.args[1]))
      sum_name = self.names.allocate("sum")
      summed = self.lower(total, [scope])
      first.append(p.assign(sum_name, summed, declare=True))
      scope.lowered[total] = p.var(sum_name, total.dtype)
      if self.vector_extrema and _quiet_float(summed, self.quiet_values):
        self.quiet_values.add(scope.lowered[total])
      clipped = piece.clip.args[2]
      if early is not None:
        lower = next(n for n in clipped.args if n.op == ProgramOp.MAXIMUM)
        floor = self.lower(lower, [scope])
        name = self.names.allocate("clip_floor")
        early.append(p.assign(name, floor, declare=True))
        scope.lowered[lower] = p.var(name, floor.dtype)
        if self.vector_extrema and _quiet_float(floor, self.quiet_values):
          self.quiet_values.add(scope.lowered[lower])
        scope = _Scope(scope.bound, body, scope.lowered)
      clip_name = self.names.allocate("clipped_value")
      body.append(p.assign(clip_name, self.lower(clipped, [scope]), declare=True))
      scope.lowered[clipped] = p.var(clip_name, clipped.dtype)
      for stmt, group in zip((piece.clip, piece.dual), stores, strict=True):
        dest, at, value, *_ = stmt.args
        address = position if absolute else self.lower(at, [scope])
        group.append(p.store(self.view(self.buffer(dest), address, at), self.lower(value, [scope])))
    body.extend(stores[0])
    body.extend(stores[1])

  def plan_scan_producers(
    self, statements: list[RangeNode], paired: dict[RangeNode, list[tuple[RangeNode, RangeNode]]], fusion: _Fusion
  ) -> dict[str, list[_ScanProducer]]:
    """Reserve private flat producers with one reader, a fixed-trip reverse scan."""
    limit = _scan_fusion_live_values()
    order = {node: i for i, node in enumerate(statements)}
    plans: dict[str, list[_ScanProducer]] = {}
    for stop, scan in enumerate(statements):
      if scan.op != RangeOp.CARRIED_LOOP:
        continue
      attrs = scan.attrs
      invocation = attrs["invocation"]
      if invocation in plans:
        continue
      plans[invocation] = []
      domain = domain_of(attrs["range"])
      graph = attrs["body"]
      if (
        not attrs["reverse"]
        or not isinstance(domain, Carried)
        or domain.length < 1
        or domain.trip
        or domain.cond
        or attrs["cond"] is not None
        or attrs["index"]
        or graph.hoisted
        or any(n.op in _STATEMENTS - {RangeOp.STORE} for n in toposort(graph.roots))
      ):
        continue
      nc = attrs["n_carry"]
      clobbers = [self.storage_span(n) for n in (*scan.args[:nc], *(buf for _, buf in attrs["outputs"]))]
      for segment, (producer, start, stride_) in enumerate(zip(scan.args[nc:], attrs["starts"], attrs["strides"], strict=True)):
        if producer.op != RangeOp.STORE or producer.attrs or len(producer.args) != 4 or producer.dtype != dtypes.float64:
          continue
        dest, at, _, axis = producer.args
        root = _root(dest)
        lanes = _size(graph.inputs[nc + segment])
        first = order.get(producer, stop)
        if (
          first >= stop
          or dest is not root
          or _kind(root) != "private"
          or root.attrs["name"] in self.buffers
          or self.sharing.location(root) != (root, 0)
          or root in self.sharing.groups
          or len(self.sharing.writes[root]) != 1
          or at is not axis
          or not isinstance(axis_domain := domain_of(axis), Dense)
          or axis.attrs["axis_type"] not in (AxisType.LOOP, AxisType.VECTOR)
          or axis_domain.length != _size(dest)
          or not 1 <= lanes <= _local_carry_lanes()
          or stride_ != lanes
          or not 0 <= start <= _size(dest) - domain.length * lanes
          or any(version is not producer or _key(a.statement) != invocation or a.slot != nc + segment for version, a in self.sharing.reads[root])
        ):
          continue
        operands = _within((producer.args[2],))
        if any(
          n.op == RangeOp.INDEX
          and (n.attrs or n.args[1] is not axis)
          or isinstance(n.op, ProgramOp)
          and (not n.dtype.is_floating or n.op not in (ProgramOp.ADD, ProgramOp.SUB, ProgramOp.MUL, ProgramOp.NEG))
          or n.op == RangeOp.REDUCE
          for n in operands
        ):
          continue
        reads = [self.storage_span(*n.args) for n in operands if n.op == RangeOp.INDEX]
        if any(span is None for span in reads) or fusion.conflicts(reads, clobbers):
          continue
        for crossed in statements[first + 1 : stop]:
          if crossed.op != RangeOp.STORE or crossed.attrs:
            break
          stores = [s for piece in paired[crossed] for s in piece] if crossed in paired else [crossed]
          if fusion.conflicts(reads, [self.storage_span(*s.args[:2]) for s in stores]):
            break
        else:
          piece = _ScanProducer(producer, segment, lanes)
          peers = (*plans[invocation], piece)
          consumers = self.scan_consumers.get(invocation, ())
          if (
            _scan_live_values(
              attrs["carry_sizes"],
              (p.lanes for p in (*peers, *consumers)),
              [*(p.store.args[2] for p in peers), *(p.clip.args[2] for p in consumers)],
            )
            <= limit
          ):
            plans[invocation].append(piece)
    return {invocation: pieces for invocation, pieces in plans.items() if pieces}

  def emit_scan_producers(self, node: RangeNode, inputs: list[ProgramNode], body: list[ProgramNode], step: ProgramNode) -> list[ProgramNode]:
    """Use one scalar for each read lane and materialize the producer before the scan on a failed match."""
    attrs = node.attrs
    for piece in self.scan_producers.get(attrs["invocation"], ()):
      src = inputs[attrs["n_carry"] + piece.segment]
      if any(s.op not in (ProgramOp.STORE, ProgramOp.ASSIGN) or s.op == ProgramOp.STORE and _base(s.args[0]) == _base(src) for s in body):
        self.store(piece.store)
        continue
      expand = _scan_indices(body)
      offsets = {_view(src, p.const_int(lane)).args[0]: lane for lane in range(piece.lanes)}
      references = [n for n in p.walk_program(p.block(*body)) if n.op == ProgramOp.LOAD and _base(n.args[0]) == _base(src)]
      expanded = {load: expand(load.args[0].args[0]) for load in references}
      if any(at not in offsets for at in expanded.values()):
        self.store(piece.store)
        continue
      prefix: list[ProgramNode] = []
      axis = piece.store.args[3]
      start = attrs["starts"][piece.segment]
      names = {}
      for lane in sorted({offsets[at] for at in expanded.values()}):
        scope = _Scope(frozenset({axis}), prefix, ChainMap({axis: _strided_index(step, start + lane, piece.lanes)}))
        name = self.names.allocate("stage")
        prefix.append(p.assign(name, self.lower(piece.store.args[2], [scope]), declare=True))
        names[lane] = p.var(name, piece.store.dtype)
      replace_load = [Pattern(ProgramOp.LOAD, expanded.__contains__, lambda n: names[offsets[expanded[n]]])]
      memo: dict[ProgramNode, ProgramNode] = {}
      body = prefix + [rewrite(s, replace_load, rebuild=rebuild_program, fixpoint=False, memo=memo) for s in body]
      backing = self.buffers.pop(piece.store.args[0].attrs["name"])
      self.top.statements.remove(backing)
    return body

  def identity_copy(self, node: RangeNode) -> tuple[RangeNode, bool, RangeNode] | None:
    if node.op != RangeOp.STORE or node.attrs:
      return None
    dest, position, value, *loops = node.args
    if value.op != ProgramOp.SELECT or not loops:
      return None
    predicate, left, right = value.args
    if (
      not predicate.dtype.is_bool
      or predicate.op != RangeOp.INDEX
      or predicate.attrs
      or predicate.args[1] is not const(0)
      or _size(predicate.args[0]) != 1
      or any(n.op != RangeOp.INDEX or n.attrs or n.args[1] is not position for n in (left, right))
    ):
      return None
    size = _size(dest)
    if (
      size < _identity_copy_min_size()
      or any(n.dtype != dest.dtype or _size(n.args[0]) != size for n in (left, right))
      or any(not isinstance(domain_of(r), Dense) or r.attrs["axis_type"] != AxisType.LOOP for r in loops)
      or _offset(position, position, loops, size) != 0
    ):
      return None

    target, left_view, right_view, flag = (self.bound_view(n) for n in (dest, left.args[0], right.args[0], predicate.args[0]))
    if target is None or left_view is None or right_view is None or flag is None:
      return None
    # A caller's pointers could alias. Require the predicate to live in a compiler-owned buffer.
    if not flag[1] or _base(flag[0]) == _base(target[0]):
      return None
    if left_view[0] is target[0]:
      return predicate, True, range_store(dest, position, right, loops)
    if right_view[0] is target[0]:
      return predicate, False, range_store(dest, position, left, loops)
    return None

  def guard(self, guard: _Guard) -> None:
    """Run the members of ``guard`` in a branch taken where its condition holds, and otherwise store its defaults."""
    condition = self.lower(guard.condition, [self.top])
    outer, self.top = self.top, _Scope(self.top.bound, [], self.top.lowered.new_child())
    for node in guard.members:
      if node.op == RangeOp.STORE:
        self.store(node)
      else:
        self.control(node)
      self.done.add(node)
    taken, self.top = self.top.statements, outer
    # Buffers stay declared outside the branch, since the readers after it see them.
    outer.statements.extend(s for s in taken if s.op == ProgramOp.BUFFER)
    defaults = [
      p.store(self.view(self.buffer(s.args[0]), self.lower(s.args[1], [outer]), s.args[1]), constant(False if s.dtype.is_bool else 0.0, s.dtype))
      for s in guard.defaults
    ]
    outer.statements.append(p.if_(condition, self.share([s for s in taken if s.op != ProgramOp.BUFFER], lanes=self.in_lanes), defaults))

  def contains_lanes(self, stmt: ProgramNode) -> bool:
    """Whether ``stmt`` runs a widened range anywhere inside it."""
    for node in toposort((stmt,), done=self.widened):
      self.widened[node] = node.op == ProgramOp.RANGE and "vector_width" in node.attrs or any(self.widened[a] for a in node.args)
    return self.widened[stmt]

  def share_outputs(self, stores: Sequence[RangeNode], loops: Sequence[RangeNode]) -> bool:
    """Lower agreeing output stores in one nest when they share a calculation and write independent buffers."""

    if any(r.attrs["axis_type"] == AxisType.VECTOR for r in loops) and len({n.dtype for n in stores}) != 1:
      return False

    def backing(node: RangeNode) -> str:
      return _view(self.buffer(node), p.const_int(0)).attrs["buffer"]

    targets = {backing(n.args[0]) for n in stores}
    if len(targets) != len(stores):
      return False
    seen: set[RangeNode] = set()
    shared = False
    for stmt in stores:
      for n in _tree(stmt):
        if n.op == RangeOp.INDEX and not is_table(n.args[0]) and backing(n.args[0]) in targets:
          return False
        if isinstance(n.op, ProgramOp) and n.dtype.is_floating or n.op == RangeOp.REDUCE:
          shared |= n in seen
          seen.add(n)
    if not shared:
      return False

    def write(scopes: list[_Scope]) -> None:
      for stmt in stores:
        self.store(stmt, scopes, skip=len(loops))

    self.nest(loops, [self.top], write)
    return True

  def share(self, statements: Sequence[ProgramNode], *, scoped: bool = False, lanes: bool = False) -> list[ProgramNode]:
    """Name the values shared by each run of consecutive stores, each declared before the first statement that reads it.

    ``scoped`` says that no statement outside ``statements`` touches the buffers they declare, and ``lanes`` that they run in SIMD lanes or in a loop around them.
    """
    result: list[ProgramNode] = []
    stores: list[ProgramNode] = []
    local = {s.attrs["name"] for s in statements if s.op == ProgramOp.BUFFER} if scoped else set()
    touched: dict[ProgramNode, frozenset[str]] = {}
    loads: dict[ProgramNode, frozenset[str]] = {}
    if local:
      _collect_program_buffers(statements, touched)
    touches = Counter(b for s in statements for b in touched.get(s, ()))
    unread: set[str] = set()

    def flush() -> None:
      if not stores:
        return
      # A load of the view the buffer's latest store wrote takes that store's value. Any other load records how many
      # earlier stores of the run wrote its buffer, so reads on either side of a write stay apart.
      writes: Counter[str] = Counter()
      stored: dict[str, tuple[ProgramNode, ProgramNode]] = {}
      versioned = False

      def version(node: ProgramNode) -> ProgramNode:
        nonlocal versioned
        versioned = True
        return _version(node, writes[node.args[0].attrs["buffer"]])

      tag = [
        Pattern(
          ProgramOp.LOAD, lambda n: stored.get(n.args[0].attrs["buffer"], (None,))[0] == n.args[0], lambda n: stored[n.args[0].attrs["buffer"]][1]
        ),
        Pattern(ProgramOp.LOAD, lambda n: writes[n.args[0].attrs["buffer"]] > 0, version),
      ]

      def tagged(root: ProgramNode) -> ProgramNode:
        if writes and not writes.keys().isdisjoint(loads[root]):
          return rewrite(root, tag, rebuild=rebuild_program, fixpoint=False)
        return root

      if len(stores) > 1:
        _collect_program_buffers((a for s in stores for a in (s.args[0].args[0], s.args[1])), loads, loads_only=True)
      roots = []
      for s in stores:
        index, value = tagged(s.args[0].args[0]), tagged(s.args[1])
        roots += [index, value]
        writes[buffer := s.args[0].attrs["buffer"]] += 1
        stored[buffer] = (ProgramNode(s.args[0].op, (index,), s.args[0].attrs, dtype=s.args[0].dtype), value)
      # A buffer declared here that only this run touches, and that no load reads once forwarded, needs no stores.
      if local:
        _collect_program_buffers(roots, loads, loads_only=True)
        loaded = set().union(*(loads[root] for root in roots))
        ran = Counter(b for s in stores for b in touched[s])
        unread.update(b for b in writes if b in local and b not in loaded and touches[b] == ran[b])
      kept = [at for at, s in enumerate(stores) if s.args[0].attrs["buffer"] not in unread]
      stores[:] = [stores[at] for at in kept]
      declarations, values_ = schedule_values([r for at in kept for r in roots[2 * at : 2 * at + 2]], self.scalars, lanes=lanes or self.lane_mode)
      untag, memo = [Pattern(ProgramOp.LOAD, lambda n: "version" in n.attrs, lambda n: _version(n, None))], {}

      def untagged(node: ProgramNode) -> ProgramNode:
        return rewrite(node, untag, rebuild=rebuild_program, fixpoint=False, memo=memo) if versioned else node

      declared = {d.attrs["target"]: untagged(d) for d in declarations}
      if len(stores) > 1 and declared:
        _collect_program_buffers(declared.values(), loads, loads_only=True)
      order = {name: at for at, name in enumerate(declared)}
      paired, last = False, None
      for at, s in enumerate(stores):
        view = ProgramNode(s.args[0].op, (untagged(values_[2 * at]),), s.args[0].attrs, dtype=s.args[0].dtype)
        stmt = p.store(view, untagged(values_[2 * at + 1]))
        needed, pending = [], [stmt]
        while pending:
          for n in p.walk_program(pending.pop()):
            if n.op == ProgramOp.VAR and (declaration := declared.pop(n.attrs["name"], None)) is not None:
              needed.append(declaration)
              pending.append(declaration)
        needed.sort(key=lambda d: order[d.attrs["target"]])
        # Two stores to neighbouring elements stay next to each other, so that coalesce_stores can pair them.
        paired = not paired and last is not None and _neighbours(last, view) and not any(view.attrs["buffer"] in loads[d] for d in needed)
        if paired:
          result[-1:-1] = needed
        else:
          result.extend(needed)
        result.append(stmt)
        self.scheduled.update(needed)
        self.scheduled.add(stmt)
        last = view
      stores.clear()

    for stmt in statements:
      if stmt.op == ProgramOp.STORE:
        stores.append(stmt)
      elif stmt.op == ProgramOp.BUFFER:
        result.append(stmt)
      else:
        flush()
        if stmt.op == ProgramOp.FOR:
          stmt = ProgramNode(
            stmt.op,
            (stmt.args[0], *self.share(stmt.args[1:], scoped=scoped, lanes=lanes or self.contains_lanes(stmt))),
            stmt.attrs,
            dtype=stmt.dtype,
          )
        result.append(stmt)
    flush()
    return [s for s in result if s.op != ProgramOp.BUFFER or not scoped or s.attrs["name"] not in unread and touches[s.attrs["name"]]]

  def buffer(self, node: RangeNode) -> ProgramNode:
    """The buffer a ``PARAM``, or a chain of stores writing one, refers to, declared at first use if private."""
    view = self.views.get(node)
    node = _root(node)
    name = node.attrs["name"]
    if name not in self.buffers:
      root, offset = view or self.sharing.location(node)
      if root is node:
        self.buffers[name] = p.buffer(name, node.dtype, (node.attrs["size"],), address_space="private")
        self.top.statements.append(self.buffers[name])
      else:
        backing = self.table(root) if is_table(root) else self.buffer(root)
        self.buffers[name] = _view(backing, p.const_int(offset)) if offset else backing
    return self.buffers[name]

  def table(self, node: RangeNode) -> ProgramNode:
    if node not in self.tables:
      data = values(node)
      buf = p.const_buffer(self.names.allocate("k", generated=True), node.dtype, (len(data),), data.tolist())
      if node.dtype.is_integer:
        buf = ProgramNode(buf.op, buf.args, {**buf.attrs, "index_table": True}, dtype=buf.dtype)
      self.tables[node] = buf
      self.top.statements.append(buf)
    return self.tables[node]

  def store(self, node: RangeNode, scopes: list[_Scope] | None = None, *, skip: int = 0, combine: str = "set", guard: bool = False) -> None:
    """Write ``node``'s value over its loops; ``guard`` drops the writes at a negative position."""
    dest, position, value, *loops = node.args
    if (
      combine == "set"
      and value.op == RangeOp.INDEX
      and value.args[1] is position
      and not is_table(value.args[0])
      and _view(self.buffer(value.args[0]), p.const_int(0)) == _view(self.buffer(dest), p.const_int(0))
    ):
      return
    scopes = [self.top] if scopes is None else scopes
    if node.attrs.get("outer_reduction"):
      start, body, *reductions = value.args
      j = next((i for i, r in enumerate(loops) if r.attrs["axis_type"] == AxisType.VECTOR), len(loops) - 1)

      def accumulate(outer: list[_Scope]) -> None:
        rows = loops[j:]
        self.store(range_store(dest, position, start, rows), outer)
        self.nest(reductions, outer, lambda inner: self.store(range_store(dest, position, body, rows), inner, combine=value.attrs["kind"]))

      self.nest(loops[:j], scopes, accumulate)
      return
    if "runtime_tile" in node.attrs:
      if combine == "set" and not guard and not skip and self.active is None and not self.lane_mode and self.tile_disjoint(node):
        self.batched(node, scopes)
        return
    elif "output_batch" in node.attrs:
      self.nest(loops[:-1], scopes, lambda inner: self.batched(node, inner))
      return
    target = self.buffer(dest)
    if (
      not node.attrs
      and not loops
      and scopes[-1] is self.top
      and not guard
      and combine == "set"
      and skip == 0
      and self.active is None
      and not self.lane_mode
      and value.dtype.is_bool
      and is_const(position)
      and position.attrs["value"] == 0
      and self.sharing.threshold_uses is not None
      and (probe := _probe_predicate(value, self.sharing.threshold_uses, self.top.lowered)) is not None
    ):
      at = self.view(target, _INDEX_ZERO, position)
      condition = self.lower(probe, scopes)
      branch = _Scope(self.top.bound, [], self.top.lowered.new_child())
      # Keep invariant reductions inside the branch as well as range-dependent values.
      stored = self.lower(value, [branch])
      branch.statements.append(p.store(at, stored))
      self.top.statements.append(p.if_(condition, branch.statements, [p.store(at, constant(False, dtypes.bool_))]))
      return

    def store(scopes: list[_Scope]) -> None:
      at, stored = self.lower(position, scopes), self.lower(value, scopes)
      if combine != "set":
        stored = combine_reduction(p.load(self.view(target, at, position)), stored, combine)
      statement = p.store(self.view(target, at, position), stored)
      if guard:
        statement = p.if_(ProgramNode(ProgramOp.LE, (p.const_int(0), at), dtype=dtypes.bool_), [statement])
      scopes[-1].statements.append(statement)

    self.nest(loops[skip:], scopes, store)

  def batched(self, node: RangeNode, scopes: list[_Scope]) -> None:
    dest, position, value, *loops = node.args
    reduction = value
    if value.op != RangeOp.REDUCE:
      reduction = next(n for n in toposort((value,), _operands) if n.attrs.get("batched"))
    start, body, k = reduction.args
    r, width = loops[-1], node.attrs["output_batch"]
    size = length(domain_of(r))
    assert size is not None
    stop = size // width * width
    target = self.buffer(dest)
    if node.attrs.get("runtime_tile"):
      self.runtime_tile(node, scopes, target, stop, width)
      if stop < size:
        name = self.names.allocate("i")
        scope = _Scope(scopes[-1].bound | {r}, [], scopes[-1].lowered.new_child({r: p.var(name)}))
        acc = self.lower(reduction, [*scopes, scope])
        at = self.lower(position, [*scopes, scope])
        scope.statements.append(p.store(self.view(target, at, position), acc))
        scopes[-1].statements.append(p.for_(p.range_(name, stop, size, kind=RangeKind.GLOBAL), scope.statements))
      return
    for first, last, count in ((0, stop, width), (stop, size, 1)):
      if first == last:
        continue
      name = self.names.allocate("i")
      statements: list[ProgramNode] = []
      loop_index = p.var(name)
      outputs = [_Scope(scopes[-1].bound | {r}, statements, scopes[-1].lowered.new_child({r: _strided_index(loop_index, j)})) for j in range(count)]
      accumulators = [self.names.allocate("acc") for _ in outputs]
      for acc, scope in zip(accumulators, outputs, strict=True):
        statements.append(p.assign(acc, self.lower(start, [*scopes, scope]), reduction.dtype, declare=True))
      enclosing = _Scope(scopes[-1].bound, statements, scopes[-1].lowered.new_child())

      def update(inner: list[_Scope]) -> None:
        shared = {a: self.lower(a, inner) for a in body.args if r not in ranges(a)}
        for acc, scope in zip(accumulators, outputs, strict=True):
          term_scope = _Scope(inner[-1].bound | {r}, inner[-1].statements, scope.lowered.new_child({**shared, k: p.var(self.vars[k])}))
          term = self.lower(body, [*scopes, scope, term_scope])
          assignment = p.assign(acc, combine_reduction(p.var(acc, reduction.dtype), term, reduction.attrs["kind"]), reduction.dtype)
          if self.active is not None or self.lane_mode:
            assignment = ProgramNode(assignment.op, assignment.args, {**assignment.attrs, "ordered_reduction": True}, dtype=assignment.dtype)
          inner[-1].statements.append(assignment)

      self.nest((k,), [*scopes, enclosing], update)
      for acc, scope in zip(accumulators, outputs, strict=True):
        scope.lowered[reduction] = p.var(acc, reduction.dtype)
        statements.append(p.store(self.view(target, self.lower(position, [*scopes, scope]), position), self.lower(value, [*scopes, scope])))
      scopes[-1].statements.append(p.for_(p.range_(name, first, last, step=count), statements))

  def tile_disjoint(self, node: RangeNode) -> bool:
    dest, position, reduction, _ = node.args
    start, body, k = reduction.args
    target = self.storage_span(dest, private=True)
    if target is None:
      return False
    for read in toposort((position, start, body, *k.args), _operands):
      if read.op != RangeOp.INDEX or is_table(read.args[0]):
        continue
      span = self.storage_span(read.args[0])
      if span is None or _overlap(target, span):
        return False
    return True

  def runtime_tile(self, node: RangeNode, scopes: list[_Scope], target: ProgramNode, last: int, width: int) -> None:
    _, position, reduction, j = node.args
    start, term, k = reduction.args
    shared = next(operand for operand in term.args[0].args if j not in ranges(operand))
    count = self.lower(k.args[0], scopes)
    end = _partial_end(p.const_int(0), count, 2)
    column = self.names.allocate("tile_output")
    statements: list[ProgramNode] = []
    bound, values = scopes[-1].bound, scopes[-1].lowered
    outputs = [_Scope(bound | {j}, statements, values.new_child({j: _strided_index(p.var(column), i)})) for i in range(width)]
    dtype = reduction.dtype
    totals = [self.names.allocate("acc") for _ in outputs]
    partials = [[self.names.allocate("acc") for _ in outputs] for _ in range(2)]
    for total, output in zip(totals, outputs, strict=True):
      statements.append(p.assign(total, self.lower(start, [*scopes, output]), dtype, declare=True))
    statements.extend(p.assign(partial, constant(0, dtype), dtype, declare=True) for lane in partials for partial in lane)

    def updates(at: ProgramNode, accs: list[str], into: list[ProgramNode]) -> None:
      scope = _Scope(bound | {k}, into, values.new_child({k: at}))
      coeff = self.lower(shared, [*scopes, scope])
      name = self.names.allocate("tile_coefficient")
      into.append(p.assign(name, coeff, dtype, declare=True))
      for acc, output in zip(accs, outputs, strict=True):
        lane = _Scope(bound | {j, k}, into, output.lowered.new_child({k: at, shared: p.var(name, dtype)}))
        value = self.lower(term, [*scopes, output, lane])
        into.append(p.assign(acc, combine_reduction(p.var(acc, dtype), value, "add"), dtype))

    block, tail = self.names.allocate("r"), self.names.allocate("r")
    body: list[ProgramNode] = []
    for lane, accs in enumerate(partials):
      updates(_strided_index(p.var(block), lane), accs, body)
    statements.append(p.for_(p.range_(block, 0, end, step=2, kind=RangeKind.REDUCE), body))
    for accs in partials:
      for total, partial in zip(totals, accs, strict=True):
        statements.append(p.assign(total, combine_reduction(p.var(total, dtype), p.var(partial, dtype), "add"), dtype))
    tail_body: list[ProgramNode] = []
    updates(p.var(tail), totals, tail_body)
    statements.append(p.for_(p.range_(tail, end, count, kind=RangeKind.REDUCE), tail_body))
    for total, output in zip(totals, outputs, strict=True):
      at = self.lower(position, [*scopes, output])
      statements.append(p.store(self.view(target, at, position), p.var(total, dtype)))
    scopes[-1].statements.append(p.for_(p.range_(column, 0, last, step=width), statements))

  def compound(self, node: RangeNode) -> None:
    if node.op == RangeOp.SCATTER_ADD:
      value = node.args[0].args[2]
      if not self.sharing.elides(node.args[0]):
        self.store(node.args[0])
      if not self.lane_mode and value is const(0, value.dtype) and value.dtype.is_floating:
        loop = self.top.statements[-1]
        self.top.statements[-1] = ProgramNode(loop.op, loop.args, {**loop.attrs, "zero_fill": True}, dtype=loop.dtype)
      self.store(node.args[1], combine=node.attrs["combine"], guard=node.attrs["mode"] == "fill")
      return
    outer = node.attrs["outer"]

    def regions(scopes: list[_Scope]) -> None:
      for region in node.args:
        self.store(region, scopes, skip=outer)

    self.nest(node.args[0].args[3 : 3 + outer], [self.top], regions)

  def nest(self, loops: Sequence[RangeNode], scopes: list[_Scope], body) -> None:
    """Run ``body`` inside a loop per range of ``loops``, outermost first."""
    if not loops:
      body(scopes)
      return
    r, outer = loops[0], scopes[-1]
    domain = domain_of(r)
    if isinstance(domain, Compressed):
      ptr = self.table(table(np.asarray(domain.ptr, dtype=np.int64)))
      start = self.lower(r.args[0], scopes)
      bounds = p.load(p.view(ptr, [start])), p.load(p.view(ptr, [p.add(start, p.const_int(1))]))
    else:
      n = length(domain)
      assert n is not None
      bounds = 0, n
      if isinstance(domain, Carried) and r.args:
        bounds = 0, self.lower(r.args[0], scopes)
    self.vars[r] = self.names.allocate("r" if r.attrs["axis_type"] == AxisType.REDUCE else "i")
    vector = r.attrs["axis_type"] == AxisType.VECTOR
    rng = p.range_(self.vars[r], *bounds, kind=RangeKind.GLOBAL if vector else _KINDS[r.attrs["axis_type"]])
    inner = _Scope(outer.bound | {r}, [], outer.lowered.new_child())
    previous = self.active
    if vector:
      self.active = r
    self.nest(loops[1:], [*scopes, inner], body)
    self.active = previous
    if vector:
      self.vector(r, rng, inner.statements, outer.statements)
    elif previous is None and not self.lane_mode and (split := self.unswitch(rng, inner.statements)):
      condition, yes, no = split
      outer.statements.append(p.if_(condition, [p.for_(rng, yes)] if yes else [], [p.for_(rng, no)] if no else []))
    else:
      outer.statements.append(p.for_(rng, inner.statements))

  def private_buffers(self) -> set[str]:
    return self.unswitch_private | {
      buf.attrs["name"]
      for buf in (*self.buffers.values(), *self.top.statements)
      if buf.op == ProgramOp.BUFFER and buf.attrs["address_space"] in ("private", "constant")
    }

  def unswitch(self, rng: ProgramNode, body: list[ProgramNode]) -> tuple[ProgramNode, list[ProgramNode], list[ProgramNode]] | None:
    if not self.unswitch_selects:
      return None
    split, reason = unswitch_select(rng, body, self.private_buffers(), self.unswitch_aliases)
    if reason:
      self.lanes.unswitch_counts[reason] += 1
    return split

  def view(self, buf: ProgramNode, at: ProgramNode, position: RangeNode | None = None) -> ProgramNode:
    view = _view(buf, at)
    if self.active is not None and position is not None:
      step = stride(position, self.active)
    elif (
      self.lane_mode
      and position is not None
      and any(
        n.op == RangeOp.INDEX and not is_table(n.args[0]) and self.buffer(n.args[0]).attrs.get("lane_stride", 0) != 0
        for n in toposort((position,), _operands)
      )
    ):
      step = None
    else:
      step = view.attrs.get("lane_stride", 0)
    attrs = {**view.attrs, "lane_layout": "contiguous" if step == 1 else "strided" if step is not None else "gather"}
    if step is not None:
      attrs["lane_stride"] = step
    else:
      attrs.pop("lane_stride", None)
    return ProgramNode(view.op, view.args, attrs, dtype=view.dtype) if self.active is not None or self.lane_mode else view

  def vector(
    self,
    r: RangeNode,
    rng: ProgramNode,
    body: list[ProgramNode],
    statements: list[ProgramNode],
    *,
    local: Sequence[ProgramNode] = (),
    unswitch: bool = True,
  ) -> None:
    if unswitch and not local and not self.lane_mode and (split := self.unswitch(rng, body)):
      condition, yes, no = split
      branches: list[list[ProgramNode]] = [[], []]
      for arm, out in zip((yes, no), branches, strict=True):
        if arm:
          self.vector(r, rng, arm, out, unswitch=False)
      statements.append(p.if_(condition, *branches))
      return
    count = length(domain_of(r))
    assert count is not None
    dtype = next(n.dtype for n in p.walk_program(p.block(*body)) if n.op in (ProgramOp.STORE, ProgramOp.ASSIGN) and n.dtype.is_floating)
    owners = {buf.attrs["name"] for buf in (*local, *p.walk_program(p.block(*body))) if buf.op == ProgramOp.BUFFER and "values" not in buf.attrs}
    shared = self.share([*local, *body], scoped=True, lanes=True)
    # A shared index names its value, so the lane layout must look through the name to see whether lanes differ.
    indices = {n.attrs["target"]: n.args[0] for n in p.walk_program(p.block(*shared)) if n.op == ProgramOp.ASSIGN and n.dtype.is_integer}
    named = [Pattern(ProgramOp.VAR, lambda n: n.attrs["name"] in indices, lambda n: indices[n.attrs["name"]])]
    result, promoted = self.lanes.build(
      rng,
      shared,
      count,
      dtype,
      r.attrs["vector_width"],
      self.names,
      lambda view: view.attrs.get("lane_stride"),
      local_owners=owners,
      expand_index=lambda index: rewrite(index, named, rebuild=rebuild_program, fixpoint=False, revisit=True),
      single_group=True,
    )
    self.top.statements.extend(
      ProgramNode(buf.op, buf.args, {**buf.attrs, "chunk_scope": result.attrs["vector_helper"]}, dtype=buf.dtype) for buf in promoted
    )
    statements.append(result)

  def lower(self, node: RangeNode, scopes: list[_Scope]) -> ProgramNode:
    """``node`` as a program value inside the innermost of ``scopes``, after the values it reads."""
    for n in toposort((node,), _operands, scopes[-1].lowered):
      depth = next(k for k, scope in enumerate(scopes) if ranges(n) <= scope.bound)
      for k in range(depth + 1, len(scopes)):
        if any(
          isinstance(domain_of(r), Compressed) or isinstance(domain_of(r), Carried) and r.args or length(domain_of(r)) == 0
          for r in scopes[k].bound - scopes[k - 1].bound
        ):
          depth = k
      lowered = scopes[depth].lowered
      if n.op == RangeOp.REDUCE:
        lowered[n] = self.reduce(n, scopes[: depth + 1])
      elif n.op == RangeOp.RANGE:
        lowered[n] = p.var(self.vars[n])
      elif n.op == RangeOp.CONST:
        lowered[n] = constant(n.attrs["value"], n.dtype)
      elif n.op == RangeOp.INDEX:
        if "stage_read" in n.attrs:
          lowered[n] = self.staged_read(n, scopes[: depth + 1])
        else:
          source, position = n.args
          lowered[n] = p.load(self.view(self.table(source) if is_table(source) else self.buffer(source), lowered[position], position))
      else:
        scalar = ProgramNode(ProgramOp(n.op), tuple(lowered[a] for a in n.args), dtype=n.dtype)
        lowered[n] = fold_program(scalar, strict=True) if scalar.dtype.is_floating else scalar
        if self.vector_extrema and _ieee_clamp(lowered[n], self.quiet_values):
          lowered[n] = ProgramNode(scalar.op, scalar.args, {"ieee_extrema": True}, dtype=scalar.dtype)
      if depth < len(scopes) - 1 and n.op not in (RangeOp.RANGE, RangeOp.CONST, RangeOp.REDUCE):
        name = self.names.allocate("v")
        value = lowered[n]
        scopes[depth].statements.append(p.assign(name, value, n.dtype, declare=True))
        lowered[n] = p.var(name, n.dtype)
        if self.vector_extrema and _quiet_float(value, self.quiet_values):
          self.quiet_values.add(lowered[n])
    return scopes[-1].lowered[node]

  def staged_read(self, node: RangeNode, scopes: list[_Scope]) -> ProgramNode:
    k = next(r for r in ranges(node) if r.attrs["id"] == node.attrs["stage_read"])
    depth = next(i for i, scope in enumerate(scopes) if ranges(node) - {k} <= scope.bound)
    scope = scopes[depth]
    if node not in scope.staged:
      size = length(domain_of(k))
      assert size is not None
      buf = p.buffer(self.names.allocate("t"), node.dtype, (size,), address_space="private")
      scope.statements.append(buf)
      scope.staged[node] = buf
      raw = RangeNode(node.op, node.args, {key: value for key, value in node.attrs.items() if key != "stage_read"}, dtype=node.dtype)
      copy_axis = RangeNode(k.op, k.args, {**k.attrs, "axis_type": AxisType.LOOP}, dtype=k.dtype)
      raw = substitute(raw, {k: copy_axis})

      def copy(inner: list[_Scope]) -> None:
        value = self.lower(raw, inner)
        inner[-1].statements.append(p.store(self.view(buf, self.lower(copy_axis, inner), copy_axis), value))

      self.nest((copy_axis,), scopes[: depth + 1], copy)
    return p.load(self.view(scope.staged[node], self.lower(k, scopes), k))

  def fresh(self, graph: RangeGraph, *, used: set[int] | None = None) -> RangeGraph:
    if used is not None and len(used) < len(graph.outputs):
      effectful: dict[RangeNode, bool] = {}
      for n in toposort(graph.roots):
        effectful[n] = n.op in (RangeOp.CALL, RangeOp.CARRIED_LOOP) and not n.attrs.get("pure") or any(effectful[a] for a in n.args)
      stores = tuple(root if j in used or effectful[root] else graph.outputs[j] for j, root in enumerate(graph.stores))
      live = set(toposort(stores))
      graph = replace(graph, stores=stores, hoisted=tuple(root for root in graph.hoisted if root in live))
    formal = set((*graph.inputs, *graph.outputs))
    rewritten = {}
    invocations = {}
    for node in toposort(
      graph.roots,
      lambda n: (*n.args, *(buf for _, buf in n.attrs.get("outputs", ())), *((n.attrs["range"],) if "range" in n.attrs else ())),
    ):
      attrs = dict(node.attrs)
      if node.op == RangeOp.PARAM and node not in formal:
        attrs["name"] = self.names.allocate(attrs["name"])
      if node.op in (RangeOp.CALL, RangeOp.CARRIED_LOOP):
        invocation = attrs["invocation"]
        if invocation not in invocations:
          invocations[invocation] = self.names.allocate(invocation)
        attrs["invocation"] = invocations[invocation]
        attrs["outputs"] = tuple((slot, rewritten[buf]) for slot, buf in attrs["outputs"])
        if "range" in attrs:
          attrs["range"] = rewritten[attrs["range"]]
      rewritten[node] = RangeNode(node.op, tuple(rewritten[a] for a in node.args), attrs, dtype=node.dtype)
    return graph.with_roots([rewritten[s] for s in graph.roots])

  def inline(
    self,
    graph: RangeGraph,
    inputs: Sequence[ProgramNode],
    outputs: Sequence[ProgramNode],
    *,
    sharing: _Sharing | None = None,
    hoist: bool = False,
    in_lanes: bool = False,
    storage_aliases: dict[str, str] | None = None,
  ) -> list[ProgramNode]:
    bindings = {buf.attrs["name"]: actual for buf, actual in zip((*graph.inputs, *graph.outputs), (*inputs, *outputs), strict=True)}
    child = _Bufferize(
      self.names,
      {**self.buffers, **bindings},
      lanes=self.lanes,
      lane_mode=self.lane_mode,
      scheduled=self.scheduled,
      in_lanes=self.in_lanes or in_lanes,
      procedure=self.procedure,
      fusion=self.fusion,
    )
    if self.unswitch_selects:
      child.unswitch_private = self.private_buffers()
      child.unswitch_aliases = self.unswitch_aliases | (storage_aliases or {})
    child.tables = self.tables
    child.done = set(self.done)
    child.called = set(self.called)
    statements = child.run(sharing if sharing is not None else _Sharing(graph.stores), hoist=hoist)
    self.buffers.update({name: buf for name, buf in child.buffers.items() if name not in bindings})
    self.top.statements.extend(s for s in statements if s.op == ProgramOp.BUFFER)
    if hoist:
      self.done.update(child.done)
      self.called.update(child.called)
    return [s for s in statements if s.op != ProgramOp.BUFFER]

  def control(self, node: RangeNode) -> None:
    invocation = node.attrs["invocation"]
    if invocation in self.called:
      return
    self.called.add(invocation)
    scratch, group = self.sharing.fused.get(invocation, ((), ()))
    slots = {c.attrs["output"] for c in scratch}
    outputs = {i: self.buffer(buf) for i, buf in node.attrs["outputs"] if i not in slots}
    # The fused stores' destinations outlive the call's loop, so they are declared outside it.
    for fused in group:
      self.buffer(fused.store.args[0])
    kind = node.attrs["kind"]
    if kind == "loop":
      self.loop(node, outputs)
      return
    inputs = [self.buffer(arg) for arg in node.args]
    if kind == "print":
      pieces = print_pieces(node.attrs["format"])
      text, vals = [pieces[0]], []
      for buf, shape, after in zip(inputs, node.attrs["shapes"], pieces[1:], strict=True):
        size = int(np.prod(shape))
        vals += [p.load(_view(buf, p.const_int(i))) for i in range(size)]
        if not shape:
          text.append(after)
        elif not size:
          text[-1] += "[]" + after
        else:
          text[-1] += "["
          text += [", "] * (size - 1) + ["]" + after]
      text[-1] += "\n"
      self.top.statements.append(p.print_(text, vals))
      self.copy(outputs[0], 0, inputs[0], 0, node.attrs["size"])
    elif kind == "cond":
      selector = p.load(_view(inputs[0], p.const_int(0)))
      bodies = []
      aliases = self.sharing.cond_aliases.get(invocation, {})
      # An output that shares its input's storage in the caller is written in place by a branch that reads none of that
      # input after writing it, when no other operand and no other output shares that storage.
      owners = Counter(_base(buf) for buf in (*inputs[1:], *outputs.values()))
      unique = {i for i, k in aliases.items() if i in outputs and owners[_base(inputs[k + 1])] == 2}
      for name, graph in zip(node.attrs["branch_symbols"], node.attrs["branches"], strict=True):
        graph = self.fresh(graph)
        sharing = None
        candidates = {i: aliases[i] for i in unique if _passthrough(graph, i) != aliases[i]}
        if candidates:
          sharing, candidates = _in_place_outputs(graph, candidates)
        scratch = {i for i in aliases if _passthrough(graph, i) != aliases[i] and i not in candidates}
        outs = [
          outputs[i] if i in outputs and i not in scratch else self.scratch(buf.dtype, buf.attrs["size"]) for i, buf in enumerate(graph.outputs)
        ]
        body = self.branch(name, graph, inputs[1:], outs, {i: aliases[i] for i in aliases if i not in scratch}, sharing, set(candidates.values()))
        for i in sorted(scratch):
          body += self.copy_statements(outputs[i], 0, outs[i], 0, graph.outputs[i].attrs["size"])
        bodies.append(body)
      body = bodies[-1]
      for i in reversed(range(len(bodies) - 1)):
        flag = (
          ProgramNode(ProgramOp.NOT, (selector,), dtype=dtypes.bool_)
          if selector.dtype.is_bool
          else ProgramNode(ProgramOp.LE, (selector, constant(i, selector.dtype)), dtype=dtypes.bool_)
        )
        body = [p.if_(flag, bodies[i], body)]
      self.top.statements.extend(body)
    else:
      self.top.statements.append(
        ProgramNode(
          ProgramOp.CALL,
          (*inputs, *outputs.values()),
          {
            "callee": node.attrs["callee"],
            "n_in": len(inputs),
            "n_out": len(outputs),
            "returns": (),
            **({"external": True} if kind == "extern" else {}),
          },
          dtype=dtypes.float64,
        )
      )

  def branch(
    self,
    symbol: str,
    graph: RangeGraph,
    inputs: list[ProgramNode],
    outputs: list[ProgramNode],
    aliases: dict[int, int],
    sharing: _Sharing | None = None,
    inout: set[int] | frozenset[int] = frozenset(),
  ) -> list[ProgramNode]:
    """Call a procedure that runs one branch, if it has work, so that the C compiler optimizes each branch as its own function.

    An output in ``aliases`` returns the input it maps to: that input already holds its value, or
    the branch overwrites it in place when its position is in ``inout``, as ``sharing`` proved safe.
    """
    assert self.procedure is not None
    # A cached branch graph's parameters are named in the scope of the function that built it.
    formals = [*graph.inputs, *(n for i, n in enumerate(graph.outputs) if i not in aliases)]
    params = [
      p.buffer(self.names.allocate(n.attrs["name"]), n.dtype, (n.attrs["size"],), intent="inout" if k in inout else None)
      for k, n in enumerate(formals)
    ]
    bindings = {n.attrs["name"]: param for n, param in zip(formals, params, strict=True)}
    bindings.update((graph.outputs[i].attrs["name"], params[j]) for i, j in aliases.items())
    body = _Bufferize(
      self.names, bindings, lanes=self.lanes, scheduled=self.scheduled, in_lanes=self.in_lanes, procedure=self.procedure, fusion=self.fusion
    ).run(sharing or _Sharing(graph.stores))
    if all(s.op == ProgramOp.BUFFER for s in body):
      return []
    args = [*inputs, *(out for i, out in enumerate(outputs) if i not in aliases)]
    callee = self.names.procedure(symbol)
    self.procedure(symbol, callee, params, body, len(inputs))
    return [
      ProgramNode(
        ProgramOp.CALL,
        tuple(args),
        {
          "callee": callee,
          "n_in": len(inputs),
          "n_out": len(args) - len(inputs),
          "returns": (),
          **({"inout": tuple(sorted(inout))} if inout else {}),
        },
        dtype=dtypes.float64,
      )
    ]

  def scratch(self, dtype, size: int) -> ProgramNode:
    buf = p.buffer(self.names.allocate("t"), dtype, (max(size, 1),), address_space="private")
    self.top.statements.append(buf)
    return buf

  def copy(self, dest: ProgramNode, dest_at: ProgramNode | int, source: ProgramNode, source_at: ProgramNode | int, size: int) -> None:
    self.top.statements.extend(self.copy_statements(dest, dest_at, source, source_at, size))

  def copy_statements(
    self, dest: ProgramNode, dest_at: ProgramNode | int, source: ProgramNode, source_at: ProgramNode | int, size: int
  ) -> list[ProgramNode]:
    if not size or _view(dest, _integer(dest_at)) == _view(source, _integer(source_at)):
      return []
    name = self.names.allocate("i")
    i = p.var(name)
    target = _view(dest, _strided_index(i, dest_at))
    value = p.load(_view(source, _strided_index(i, source_at)))
    return [p.for_(p.range_(name, 0, size), [p.store(target, value)])]

  def loop(self, node: RangeNode, outputs: dict[int, ProgramNode]) -> None:
    attrs = node.attrs
    if attrs["range"].attrs["axis_type"] == AxisType.VECTOR:
      self.mapped(node, [self.buffer(arg) for arg in node.args], outputs)
      return
    mapped = isinstance(domain_of(attrs["range"]), Mapped)
    graph, cond = self.fresh(attrs["body"], used={j for j, _ in attrs["outputs"]} if mapped else None), attrs["cond"]
    # Another call of the same body may need what this one skips.
    skipped = self.unread(node, graph) - self.done
    self.done |= skipped
    if cond is not None:
      cond = self.fresh(cond)
    nc, length_, indexed = attrs["n_carry"], attrs["length"], attrs["index"]
    starts, strides = attrs["starts"], attrs["strides"]
    sizes, carry_sizes = attrs["sizes"], attrs["carry_sizes"]
    count_slot, trajectories = attrs["count_output"], attrs["trajectories"]
    tail = [self.buffer(arg) for arg in node.args[nc:]]
    early = cond is not None or len(tail) > len(starts)
    count = p.const_int(length_)
    if len(tail) > len(starts):
      trip = p.load(_view(tail[-1], p.const_int(0)))
      count = ProgramNode(ProgramOp.MINIMUM, (ProgramNode(ProgramOp.MAXIMUM, (trip, p.const_int(0)), dtype=dtypes.int64), count), dtype=dtypes.int64)
    name = self.names.allocate("i_loop" if isinstance(domain_of(attrs["range"]), Carried) else "it")
    it = p.var(name)
    k = p.sub(p.sub(count, p.const_int(1)), it) if attrs["reverse"] else it
    proven = set(attrs.get("in_place", ()))
    # Like a hand-written loop, every carry overwrites its own storage when the body reads no old value after writing the new one.
    candidates = proven | {j for j in range(nc) if j not in trajectories}
    # The body's sharing may overwrite a writable carry, for instance through a branch, so a carry that
    # turns out to ping-pong is withdrawn and the sharing redone without it.
    while True:
      sharing = _Sharing(
        graph.stores,
        hoisted=graph.hoisted,
        writable={graph.inputs[j] for j in candidates},
        step=(graph.inputs[nc], length_) if proven and indexed and length_ else None,
      )
      kept = {j for j in sorted(candidates) if sharing.bind(graph.inputs[j], graph.outputs[j], fixed=True)}
      if kept == candidates:
        break
      candidates = kept
    used = set((*sharing.hoisted, *sharing.body))
    replaced = {j for j in range(nc) if j not in trajectories and graph.inputs[j] not in used}
    in_place = candidates | replaced
    enters = bool(replaced) and enters_loop(node)
    cond_reads = set() if cond is None else set(toposort(cond.stores))
    local_carries = ()
    if (
      _local_carries_enabled()
      and not (early or mapped or self.lane_mode or trajectories)
      and self.active is None
      and length_ > 0
      and sum(carry_sizes) <= _local_carry_lanes()
    ):
      local_carries = tuple(j for j in range(nc) if j not in in_place and carry_sizes[j] > 0 and graph.inputs[j].dtype == dtypes.float64)

    def slot(j: int, arg: RangeNode) -> ProgramNode:
      if j not in in_place:
        return self.scratch(arg.dtype, (length_ + 1 if j in trajectories else 2) * carry_sizes[j])
      return outputs[j] if j in outputs else self.scratch(arg.dtype, carry_sizes[j])

    slots = [slot(j, arg) for j, arg in enumerate(node.args[:nc])]

    def at(j: int, t: ProgramNode) -> ProgramNode:
      if j in in_place:
        return p.const_int(0)
      offset = p.sub(count, t) if attrs["reverse"] else t
      if j not in trajectories and t.op == ProgramOp.CONST_INT:
        return p.const_int((t.attrs["value"] % 2) * carry_sizes[j])
      return _strided_index(offset if j in trajectories else p.mod(t, p.const_int(2)), stride=carry_sizes[j])

    initializers: dict[int, tuple[int, ProgramNode]] = {}
    for j, buf in enumerate(slots):
      if enters and j in replaced and (cond is None or cond.inputs[j] not in cond_reads):
        continue
      start = at(j, p.const_int(0))
      if node.args[j] in self.sharing.initial_fills:
        fill = node.args[j].args[2]
        value = constant(fill.attrs["value"], fill.dtype)
        if j in local_carries:
          initializers[j] = (len(self.top.statements), value)
        axis = self.names.allocate("i")
        position = _strided_index(p.var(axis), start)
        self.top.statements.append(p.for_(p.range_(axis, 0, carry_sizes[j]), [p.store(_view(buf, position), value)]))
      else:
        source = self.buffer(node.args[j])
        if j in local_carries:
          initializers[j] = (len(self.top.statements), source)
        self.copy(buf, start, source, 0, carry_sizes[j])
    step = self.scratch(dtypes.int64, 1) if indexed else None
    fixed = [*[_view(slots[j], at(j, p.const_int(0))) for j in range(nc)], *([] if step is None else [step])]
    fixed += [_view(buf, p.const_int(start)) for buf, start in zip(tail[: len(starts)], starts, strict=True)]
    # The body writes the other half of a ping-pong slot under its own name, so sharing does not take its stores for overwrites of what it reads.
    halves = {
      j: ProgramNode(ProgramOp.BUFFER, (), {**slots[j].attrs, "name": self.names.allocate(slots[j].attrs["name"])}, dtype=slots[j].dtype)
      for j in range(nc)
      if j not in in_place
    }
    renames = {half.attrs["name"]: slots[j].attrs["name"] for j, half in halves.items()}
    local_start = len(self.top.statements)
    outs = [
      _view(halves.get(j, slots[j]), at(j, p.add(it, p.const_int(1))))
      if j < nc
      else _view(outputs[j], _strided_index(k, stride=sizes[j]))
      if nc <= j and j in outputs
      else self.scratch(buf.dtype, size)
      for j, (buf, size) in enumerate(zip(graph.outputs, sizes, strict=True))
    ]
    if graph.hoisted:
      self.top.statements.extend(self.inline(graph, fixed, outs, sharing=sharing, hoist=True))
    ins = [_view(slots[j], at(j, it)) for j in range(nc)]
    body = []
    if step is not None:
      body.append(p.store(_view(step, p.const_int(0)), k))
      ins.append(step)
    ins += [_view(buf, _strided_index(k, start, stride)) for buf, start, stride in zip(tail[: len(starts)], starts, strides, strict=True)]
    in_lanes = _has_lanes(graph) or cond is not None and _has_lanes(cond)
    if cond is not None:
      flags = [self.scratch(buf.dtype, buf.attrs["size"]) for buf in cond.outputs]
      body += self.inline(cond, ins, flags, in_lanes=in_lanes)
      body.append(p.break_if(ProgramNode(ProgramOp.NOT, (p.load(_view(flags[0], p.const_int(0))),), dtype=dtypes.bool_)))
    body += self.inline(graph, ins, outs, sharing=sharing, in_lanes=in_lanes, storage_aliases=renames)
    body += self.epilogue(node, k, outs)
    local = self.top.statements[local_start:]
    outer_uses = {name for stmt in local if stmt.op != ProgramOp.BUFFER for name in _touched(stmt)}
    scratch = [buf for buf in local if buf.op == ProgramOp.BUFFER and buf.attrs["address_space"] == "private" and buf.attrs["name"] not in outer_uses]
    if scratch:
      body = self.share([*scratch, *body], scoped=True, lanes=self.in_lanes or in_lanes)
      discarded = set(scratch).difference(body)
      self.top.statements[local_start:] = [s for s in local if s not in discarded]
      body = [s for s in body if s.op != ProgramOp.BUFFER]
    self.done -= skipped
    promoted: dict[tuple[int, int], ProgramNode] = {}
    if local_carries and not in_lanes:
      rings = {j: (slots[j], halves[j], at(j, it), at(j, p.add(it, p.const_int(1))), carry_sizes[j]) for j in local_carries}
      ring_names = {buf.attrs["name"] for old, new, *_ in rings.values() for buf in (old, new)}
      if ring_names.isdisjoint(outer_uses) and (promotion := _local_carry_body(body, rings, self.names)) is not None:
        body, promoted = promotion
        for j in reversed(local_carries):
          position, source = initializers[j]
          self.top.statements[position : position + 1] = [
            p.assign(
              promoted[j, lane].attrs["name"],
              source if source.op == ProgramOp.CONST_FLOAT else p.load(_view(source, p.const_int(lane))),
              declare=True,
            )
            for lane in range(carry_sizes[j])
          ]
          del renames[halves[j].attrs["name"]]
        dead_slots = {slots[j] for j in local_carries}
        self.top.statements[:] = [s for s in self.top.statements if s not in dead_slots]
    if renames:
      real = Pattern(
        ProgramOp.VIEW,
        lambda n: n.attrs["buffer"] in renames,
        lambda n: ProgramNode(n.op, n.args, {**n.attrs, "buffer": renames[n.attrs["buffer"]]}, dtype=n.dtype),
      )
      memo: dict[ProgramNode, ProgramNode] = {}
      body = [rewrite(s, [real], rebuild=rebuild_program, fixpoint=False, memo=memo) for s in body]
    reverse_fused = False
    if self.scan_producers:
      previous = body
      body = self.emit_scan_producers(node, ins, body, k)
      reverse_fused = body is not previous
    drain = self.emit_scan_consumers(attrs["invocation"], outs, body, k, count, promoted) if self.scan_consumers else []
    rng = p.range_(name, 0, count, carried=isinstance(domain_of(attrs["range"]), Carried))
    if mapped:
      rng = ProgramNode(rng.op, rng.args, {**rng.attrs, "mapped": True}, dtype=rng.dtype)
    loop = p.for_(rng, body, exit_var=cond is not None)
    if drain or self.shift_scan == "unroll2" and reverse_fused:
      hints = {"unroll_count": 2} if self.shift_scan == "unroll2" else {}
      if drain:
        hints["shifted_consumer"] = True
      loop = ProgramNode(loop.op, loop.args, {**loop.attrs, **hints}, dtype=loop.dtype)
    if (
      (width := _cholesky_column_tile_width()) > 1
      and length_ >= width
      and not (nc or mapped or cond is not None or attrs["reverse"] or self.lane_mode or self.active is not None)
      and step is not None
      and set(outputs) == {0}
      and sizes == (1,)
      and not drain
      and not reverse_fused
      and (output := outputs[0]).op == ProgramOp.BUFFER
      and output.attrs["address_space"] == "private"
      and (tiled := _tile_scan_reduction(rng, body, _view(output, k), {_base(step), *(_base(buf) for buf in scratch)}, width, self.names)) is not None
    ):
      self.top.statements.extend(tiled)
    else:
      self.top.statements.append(loop)
    self.top.statements.extend(drain)
    taken = it if cond is not None else count
    for j in range(nc):
      if j in outputs:
        if (j, 0) in promoted:
          self.top.statements.extend(p.store(_view(outputs[j], p.const_int(lane)), promoted[j, lane]) for lane in range(carry_sizes[j]))
        else:
          self.copy(outputs[j], 0, slots[j], at(j, taken), carry_sizes[j])
    if count_slot in outputs:
      self.top.statements.append(p.store(_view(outputs[count_slot], p.const_int(0)), taken))
    for j in trajectories:
      self.copy(outputs[count_slot + 1 + j], 0, slots[j], carry_sizes[j] if attrs["reverse"] else 0, length_ * carry_sizes[j])
    if early:
      for j, buf in outputs.items():
        if j < nc or j == count_slot:
          continue
        size = carry_sizes[j - count_slot - 1] if j > count_slot else sizes[j]
        zname = self.names.allocate("i")
        zi = p.var(zname)
        self.top.statements.append(
          p.for_(p.range_(zname, _strided_index(taken, stride=size), length_ * size), [p.store(_view(buf, zi), constant(0, buf.dtype))])
        )

  def mapped(self, node: RangeNode, inputs: list[ProgramNode], outputs: dict[int, ProgramNode]) -> None:
    attrs, start = node.attrs, len(self.top.statements)
    name = self.names.allocate("it")
    it = p.var(name)
    graph = self.fresh(attrs["body"], used={j for j, _ in attrs["outputs"]})
    skipped = self.unread(node, graph) - self.done
    self.done |= skipped

    def argument(buf: ProgramNode, offset: ProgramNode, step: int) -> ProgramNode:
      view = _view(buf, offset)
      return ProgramNode(view.op, view.args, {**view.attrs, "lane_stride": step}, dtype=view.dtype)

    ins = [argument(buf, _strided_index(it, offset, step), step) for buf, offset, step in zip(inputs, attrs["starts"], attrs["strides"], strict=True)]
    outs = [
      argument(outputs[j], _strided_index(it, stride=size), size) if j in outputs else self.scratch(buf.dtype, size)
      for j, (buf, size) in enumerate(zip(graph.outputs, attrs["sizes"], strict=True))
    ]
    sharing = _Sharing(graph.stores, hoisted=graph.hoisted)
    if graph.hoisted:
      # The values that do not vary along the map run once before it, outside the lanes that own the scratch outputs.
      scratch = self.top.statements[start:]
      del self.top.statements[start:]
      fixed = [_view(buf, p.const_int(offset)) for buf, offset in zip(inputs, attrs["starts"], strict=True)]
      self.top.statements.extend(self.inline(graph, fixed, outs, sharing=sharing, hoist=True))
      start = len(self.top.statements)
      self.top.statements.extend(scratch)
    previous = self.lane_mode
    self.lane_mode = True
    body = self.inline(graph, ins, outs, sharing=sharing)
    body += self.epilogue(node, it, outs)
    self.done -= skipped
    self.lane_mode = previous
    local = self.top.statements[start:]
    del self.top.statements[start:]
    # A table declared in the helper is local to it, so a later store declares its own.
    for key in [key for key, buf in self.tables.items() if any(buf is s for s in local)]:
      del self.tables[key]
    rng = p.range_(name, 0, attrs["length"])
    rng = ProgramNode(rng.op, rng.args, {**rng.attrs, "mapped": True}, dtype=rng.dtype)
    self.vector(attrs["range"], rng, body, self.top.statements, local=local)

  def unread(self, node: RangeNode, graph: RangeGraph) -> set[RangeNode]:
    """The stores of a mapped call's body that write only entries of its fused results that no fused store reads."""
    scratch, group = self.sharing.fused.get(node.attrs["invocation"], ((), ()))

    def entries(at: RangeNode) -> set[int]:
      return set(tabulate([at], *box_of([at]))[0].flat)

    read: dict[RangeNode, set[int]] = {}
    for c in scratch:
      positions = [n.args[1] for f in group for n in _tree(f.store) if n.op == RangeOp.INDEX and n.args[0] is c]
      if all(static(at) for at in positions):
        read[graph.outputs[c.attrs["output"]]] = set().union(*map(entries, positions))
    body = toposort(graph.roots)
    # A body that reads its own result back needs all of it.
    for n in body:
      if n.op == RangeOp.INDEX:
        read.pop(_root(n.args[0]), None)
    return {
      stmt
      for stmt in body
      if stmt.op == RangeOp.STORE
      and (wanted := read.get(_root(stmt.args[0]))) is not None
      and static(stmt.args[1])
      and wanted.isdisjoint(entries(stmt.args[1]))
    }

  def epilogue(self, node: RangeNode, stage: ProgramNode, outs: Sequence[ProgramNode]) -> list[ProgramNode]:
    """The fused stores of a mapped call at one stage, reading its results from their scratch ``outs``."""
    scratch, group = self.sharing.fused.get(node.attrs["invocation"], ((), ()))
    for c in scratch:
      self.buffers[_root(c).attrs["name"]] = outs[c.attrs["output"]]
    statements: list[ProgramNode] = []
    previous = self.active
    for fused in group:
      self.active = fused.stage if self.lane_mode else None
      self.store(fused.store, [_Scope(frozenset({fused.stage}), statements, ChainMap({fused.stage: stage}))])
      self.done.add(fused.original)
    self.active = previous
    return statements

  def partial_reduce(self, node: RangeNode, scopes: list[_Scope]) -> ProgramNode:
    start, body, r = node.args
    domain = domain_of(r)
    width = r.attrs["vector_width"]
    kind = node.attrs["kind"]
    if isinstance(domain, Compressed):
      ptr = self.table(table(np.asarray(domain.ptr, dtype=np.int64)))
      at = self.lower(r.args[0], scopes)
      first, stop = p.load(p.view(ptr, [at])), p.load(p.view(ptr, [p.add(at, p.const_int(1))]))
    else:
      first = p.const_int(0)
      n = length(domain)
      assert n is not None
      stop = self.lower(r.args[0], scopes) if r.args else p.const_int(n)
      if len(r.args) == 2:
        first = self.lower(r.args[1], scopes)
        stop = _strided_index(stop, first)
    end = _partial_end(first, stop, width)
    block = self.names.allocate("r")
    name = self.names.allocate("acc")
    acc = p.var(name, node.dtype)
    statements = scopes[-1].statements
    statements.append(p.assign(name, self.lower(start, scopes), node.dtype, declare=True))
    partials = [self.names.allocate("acc") for _ in range(width)]
    identity = constant({"add": 0, "max": -float("inf"), "min": float("inf")}[kind], node.dtype)
    statements.extend(p.assign(n, identity, node.dtype, declare=True) for n in partials)
    best_index = self.names.allocate("best") if kind != "add" else None
    lane_indices = [self.names.allocate("best") for _ in partials] if best_index is not None else []
    if best_index is not None:
      statements.extend(p.assign(n, p.const_int(-1), declare=True) for n in [best_index, *lane_indices])
    updates = []
    for lane, partial in enumerate(partials):
      at = _strided_index(p.var(block), lane)
      inner = _Scope(
        scopes[-1].bound | {r},
        [],
        scopes[-1].lowered.new_child({r: p.sub(at, first) if len(r.args) == 2 else at}),
      )
      term = self.lower(body, [*scopes, inner])
      updates.extend(inner.statements)
      value = p.var(partial, node.dtype)
      if best_index is not None:
        term_name = self.names.allocate("term")
        updates.append(p.assign(term_name, term, declare=True))
        term = p.var(term_name, node.dtype)
        index = lane_indices[lane]
        keep = extreme_keeps_left(value, term, kind)
        updates.append(p.assign(index, ProgramNode(ProgramOp.SELECT, (keep, p.var(index), at), dtype=dtypes.int64)))
      updates.append(p.assign(partial, combine_reduction(value, term, kind), node.dtype))
    statements.append(p.for_(p.range_(block, first, end, step=width, kind=RangeKind.REDUCE), updates))
    for lane, partial in enumerate(partials):
      value = p.var(partial, node.dtype)
      if best_index is None:
        statements.append(p.assign(name, combine_reduction(acc, value, kind), node.dtype))
        continue
      # Compare in input order so equal extrema keep the later value and NaNs keep the earlier one.
      index = p.var(lane_indices[lane])
      earlier = ProgramNode(ProgramOp.LT, (index, p.var(best_index)), dtype=dtypes.bool_)
      keep_partial = extreme_keeps_left(value, acc, kind)
      replace_acc = ProgramNode(ProgramOp.NOT, (extreme_keeps_left(acc, value, kind),), dtype=dtypes.bool_)
      take = ProgramNode(ProgramOp.SELECT, (earlier, keep_partial, replace_acc), dtype=dtypes.bool_)
      statements.append(p.if_(take, [p.assign(name, value), p.assign(best_index, index)]))
    tail = self.names.allocate("r")
    inner = _Scope(scopes[-1].bound | {r}, [], scopes[-1].lowered.new_child({r: p.sub(p.var(tail), first) if len(r.args) == 2 else p.var(tail)}))
    term = self.lower(body, [*scopes, inner])
    statements.append(
      p.for_(p.range_(tail, end, stop, kind=RangeKind.REDUCE), [*inner.statements, p.assign(name, combine_reduction(acc, term, kind), node.dtype)])
    )
    return acc

  def reduce(self, node: RangeNode, scopes: list[_Scope]) -> ProgramNode:
    start, body, *loops = node.args
    if self.guard_ratio_min and self.active is None and not self.lane_mode and (operands := _ratio_minimum(node)) is not None:
      return self.ratio_minimum(node, scopes, operands)
    if self.vector_extrema and self.active is None and not self.lane_mode and (kind := _vector_extremum(node)) is not None:
      return self.vector_extremum(node, scopes, kind)
    if any(r.attrs["axis_type"] == AxisType.VECTOR for r in loops):
      return self.partial_reduce(node, scopes)
    kind = node.attrs["kind"]
    name = self.names.allocate("acc")
    acc = p.var(name, node.dtype)
    scopes[-1].statements.append(p.assign(name, self.lower(start, scopes), node.dtype, declare=True))

    def update(inner: list[_Scope]) -> None:
      lanes = self.active is not None or self.lane_mode
      declarations, (value,) = schedule_values([combine_reduction(acc, self.lower(body, inner), kind)], self.scalars, lanes=lanes)
      assignment = p.assign(name, value)
      if lanes:
        assignment = ProgramNode(assignment.op, assignment.args, {**assignment.attrs, "ordered_reduction": True}, dtype=assignment.dtype)
      inner[-1].statements.extend([*declarations, assignment])
      self.scheduled.update((*declarations, assignment))

    self.nest(loops, scopes, update)
    return acc

  def ratio_minimum(self, node: RangeNode, scopes: list[_Scope], operands: tuple[RangeNode, RangeNode]) -> ProgramNode:
    start, body, axis = node.args
    sign, ratio, _ = body.args
    numerator, direction = operands
    name = self.names.allocate("acc")
    acc = p.var(name, node.dtype)
    scopes[-1].statements.append(p.assign(name, self.lower(start, scopes), declare=True))
    zero = p.const_float(0.0, node.dtype)

    def update(inner: list[_Scope]) -> None:
      scope = inner[-1]
      for term, label in ((direction, "direction"), (numerator, "numerator")):
        value = self.lower(term, inner)
        local = self.names.allocate(label)
        scope.statements.append(p.assign(local, value, declare=True))
        scope.lowered[term] = p.var(local, term.dtype)
      s, d = (scope.lowered[a] for a in operands)
      # Strictly above the rounded product implies strictly above the real product.
      # Rounding the quotient can then only tie or exceed a positive incumbent.
      positive = ProgramNode(ProgramOp.LT, (zero, acc), dtype=dtypes.bool_)
      above = ProgramNode(ProgramOp.LT, (p.mul(d, p.neg(acc)), s), dtype=dtypes.bool_)
      keep = ProgramNode(ProgramOp.AND, (positive, above), dtype=dtypes.bool_)
      needed = ProgramNode(ProgramOp.NOT, (keep,), dtype=dtypes.bool_)
      active = ProgramNode(ProgramOp.AND, (self.lower(sign, inner), needed), dtype=dtypes.bool_)
      declarations, (value,) = schedule_values([combine_reduction(acc, self.lower(ratio, inner), "min")], self.scalars, lanes=False)
      assignment = p.assign(name, value)
      self.scheduled.update((*declarations, assignment))
      scope.statements.append(p.if_(active, [*declarations, assignment]))

    self.nest((axis,), scopes, update)
    return acc

  def vector_extremum(self, node: RangeNode, scopes: list[_Scope], kind: str) -> ProgramNode:
    start, body, *axes = node.args
    boolean = kind != "abs_max"
    term = body.args[0] if boolean else body
    name = self.names.allocate("acc")
    dtype = dtypes.bool_ if boolean else node.dtype
    acc = p.var(name, dtype)
    scope = scopes[-1]
    seed = constant(int(kind == "bool_min"), dtype) if boolean else self.lower(start, scopes)
    scope.statements.append(p.assign(name, seed, declare=True))
    term_scopes, loops = list(scopes), []
    for axis in axes:
      loop_name = self.names.allocate("r")
      count = length(domain_of(axis))
      assert count is not None
      outer = term_scopes[-1]
      term_scopes.append(_Scope(outer.bound | {axis}, [], outer.lowered.new_child({axis: p.var(loop_name)})))
      loops.append(p.range_(loop_name, 0, count, kind=RangeKind.REDUCE))
    term_value = self.lower(term, term_scopes)
    declarations, (value, _) = schedule_values([term_value, term_value], self.scalars, lanes=False)
    term_scopes[-1].statements.extend(declarations)
    if boolean:
      op = ProgramOp.AND if kind == "bool_min" else ProgramOp.OR
      fast = ProgramNode(op, (acc, value), {"bitwise": True}, dtype=dtype)
    else:
      fast = ProgramNode(ProgramOp.MAXIMUM, (acc, value), {"ieee_extrema": True}, dtype=dtype)
    unroll = _extrema_no_unroll_mode()
    short_bound = _extrema_short_axis_bound() if unroll in ("short-inner", "long-only") else 0

    def loop(update: ProgramNode, *, vectorize: bool) -> ProgramNode:
      assignment = p.assign(name, update)
      self.scheduled.add(assignment)
      body = (assignment,)
      for rng, inner in reversed(tuple(zip(loops, term_scopes[len(scopes) :], strict=True))):
        body = (*inner.statements, *body)
        self.scheduled.update(inner.statements)
        leave_uncapped = rng.args[1].attrs["value"] <= short_bound and (
          unroll == "long-only" or unroll == "short-inner" and len(loops) > 1 and rng is loops[-1]
        )
        hints = {"extrema_no_unroll": True} if unroll and not leave_uncapped else {}
        attrs = {"body_len": len(body), **hints, **({"extrema_vector": True} if vectorize else {})}
        body = (ProgramNode(ProgramOp.FOR, (rng, *body), attrs, dtype=dtypes.float64),)
        vectorize = False
      return body[0]

    scope.statements.append(loop(fast, vectorize=True))
    if boolean:
      return ProgramNode(ProgramOp.CAST, (acc,), dtype=node.dtype)
    if node not in self.compared_extrema:
      replay = p.if_(
        ProgramNode(ProgramOp.NE, (acc, acc), dtype=dtypes.bool_), [p.assign(name, seed), loop(combine_reduction(acc, value, "max"), vectorize=False)]
      )
      scope.statements.append(ProgramNode(replay.op, replay.args, {"unlikely": True}, dtype=replay.dtype))
    return acc


def _ratio_minimum(node: RangeNode) -> tuple[RangeNode, RangeNode] | None:
  start, body, *axes = node.args
  if node.attrs["kind"] != "min" or node.dtype != dtypes.float64 or len(axes) != 1 or body.op != ProgramOp.SELECT:
    return None
  (axis,) = axes
  domain = domain_of(axis)
  if axis.attrs["axis_type"] != AxisType.REDUCE or axis.args or not isinstance(domain, Dense) or domain.length < 1:
    return None
  if not (is_const(start) and start.attrs["value"] > 0.0 or start.op == RangeOp.INDEX and not start.attrs):
    return None
  sign, ratio, inactive = body.args
  if sign.op != ProgramOp.LT or not is_const(inactive) or inactive.attrs["value"] != math.inf:
    return None
  direction, zero = sign.args
  if not is_const(zero) or zero.attrs["value"] != 0.0:
    return None
  if ratio.op == ProgramOp.NEG and ratio.args[0].op == ProgramOp.DIV:
    numerator, divisor = ratio.args[0].args
  elif ratio.op == ProgramOp.DIV and ratio.args[0].op == ProgramOp.NEG:
    numerator, divisor = ratio.args[0].args[0], ratio.args[1]
  else:
    return None
  if divisor is not direction:
    return None
  if any(
    a.op != RangeOp.INDEX or a.dtype != node.dtype or a.attrs or a.args[1] is not axis or _size(a.args[0]) < domain.length
    for a in (numerator, direction)
  ):
    return None
  return numerator, direction


def _vector_extremum(node: RangeNode) -> str | None:
  start, body, *axes = node.args
  kind = node.attrs["kind"]
  if kind not in ("min", "max") or not node.dtype.is_floating or not axes or not is_const(start):
    return None
  if any(axis.args or not isinstance(domain := domain_of(axis), Dense) or domain.length < 1 for axis in axes):
    return None
  if start.attrs["value"] != (math.inf if kind == "min" else -math.inf):
    return None
  if kind == "max" and body.op == ProgramOp.ABS:
    result = "abs_max"
  elif body.op == ProgramOp.CAST and body.args[0].op in _PREDICATES:
    result = "bool_" + kind
  else:
    return None
  for term in toposort((body,), scalar_args):
    if term.op not in _EXTREMA_TERMS or term.op == RangeOp.INDEX and "stage_read" in term.attrs:
      return None
    # Vectorization must not introduce a multiply-add that the ordered loop did not contract.
    if term.dtype.is_floating and term.op in (ProgramOp.ADD, ProgramOp.SUB) and any(a.op == ProgramOp.MUL for a in term.args):
      return None
  return result


def _quiet_float(value: ProgramNode, quiet: set[ProgramNode]) -> bool:
  if value in quiet or value.op == ProgramOp.CONST_FLOAT:
    return True
  if not value.dtype.is_floating:
    return False
  if value.op in _EXTREMA:
    return all(_quiet_float(arg, quiet) for arg in value.args)
  if value.op not in (ProgramOp.ADD, ProgramOp.SUB, ProgramOp.MUL, ProgramOp.DIV, ProgramOp.SQRT):
    return False
  # A compiler can erase an arithmetic identity, exposing an unquieted operand.
  neutral = 0.0 if value.op in (ProgramOp.ADD, ProgramOp.SUB) else 1.0
  return not any(arg.op == ProgramOp.CONST_FLOAT and abs(arg.attrs["value"]) == neutral for arg in value.args)


def _ieee_clamp(node: ProgramNode, quiet: set[ProgramNode]) -> bool:
  return (
    node.op in _EXTREMA
    and node.dtype.is_floating
    and any(
      bound.op == ProgramOp.CONST_FLOAT and math.isfinite(bound.attrs["value"]) and bound.attrs["value"] != 0.0 and _quiet_float(value, quiet)
      for bound, value in (node.args, node.args[::-1])
    )
  )


def _has_lanes(graph: RangeGraph) -> bool:
  """Whether lowering ``graph`` runs SIMD lanes anywhere, nested control bodies included."""
  for node in toposort(graph.roots):
    rng = node.attrs.get("range", node)  # a control node runs over its own range
    if rng.op == RangeOp.RANGE and rng.attrs["axis_type"] == AxisType.VECTOR:
      return True
    if any(map(_has_lanes, (*(node.attrs[k] for k in ("body", "cond") if node.attrs.get(k) is not None), *node.attrs.get("branches", ())))):
      return True
  return False


def _root(node: RangeNode) -> RangeNode:
  """The ``PARAM`` holding the storage a node writes or reads."""
  while node.op == RangeOp.STORE or node.op in _COMPOUND:
    node = node.args[node.attrs["result"]] if node.op == RangeOp.SPARSE_CONTRACT else node.args[0]
  if node.op in (RangeOp.CALL, RangeOp.CARRIED_LOOP):
    node = dict(node.attrs["outputs"])[node.attrs["output"]]
  return node


@dataclass(frozen=True, slots=True)
class _Access:
  time: int
  statement: RangeNode
  position: RangeNode | None = None
  slot: int = -1


class _Sharing:
  """Validate proposed bindings against the reads and writes of this scope in emission order."""

  def __init__(
    self,
    stores: Sequence[RangeNode],
    *,
    hoisted: Sequence[RangeNode] = (),
    writable: set[RangeNode] | None = None,
    step: tuple[RangeNode, int] | None = None,
  ) -> None:
    self.writable = writable or set()
    self.step = step
    self.positions: dict[RangeNode, np.ndarray | None] = {}
    self.bindings: dict[RangeNode, tuple[RangeNode, int]] = {}
    self.groups: dict[RangeNode, set[RangeNode]] = {}
    self.cond_aliases: dict[str, dict[int, int]] = {}
    self.initial_fills: set[RangeNode] = set()
    self.birth: dict[RangeNode, int] = {}
    self.invocations: dict[str, int] = {}
    self.reads: dict[RangeNode, list[tuple[RangeNode, _Access]]] = defaultdict(list)
    self.writes: dict[RangeNode, list[_Access]] = defaultdict(list)
    self.copies: dict[RangeNode, tuple[RangeNode, RangeNode, int]] = {}
    self.call_inputs: dict[RangeNode, RangeNode] = {}

    self.hoisted = toposort(hoisted)
    body = toposort(stores, done=set(self.hoisted))
    reads = _Reads((*self.hoisted, *body))
    self.body, self.fused = _fuse(body, set(stores), reads)
    # Each fused store and the call results it reads from per-stage scratch.
    self.fused_into = {f.original: slots for slots, group in self.fused.values() for f in group}
    order = (*self.hoisted, *self.body)
    self.threshold_uses = Counter(a for n in order for a in n.args) if _probe_thresholds_enabled() else None
    self.regions = {a for n in order if n.op in _COMPOUND for a in n.args}
    controls: set[RangeNode] = set()
    time = 0
    for node in order:
      if node in self.regions:
        continue
      if node.op == RangeOp.STORE or node.op in _COMPOUND:
        # A fused store runs inside its call's loop, at the call's time.
        scratch = self.fused_into.get(node, frozenset())
        if node not in self.fused_into:
          time += 1
        for stmt in node.args if node.op in _COMPOUND else (node,):
          # A contraction interleaves its regions inside the outer loop.
          if node.op == RangeOp.SCATTER_ADD and stmt is node.args[1]:
            time += 1
          dest, at, value, *loops = stmt.args
          if any(length(domain_of(r)) == 0 for r in loops):
            continue
          self.birth[stmt] = time
          root = _root(dest)
          self.writes[root].append(_Access(time, stmt, at))
          for read in reads(stmt.args[1:]):
            source, position = read.args
            if source not in scratch:
              self.reads[_root(source)].append((source, _Access(time, stmt, position)))
          if value.op == RangeOp.INDEX and (node.op != RangeOp.SCATTER_ADD or stmt is node.args[0]):
            source, position = value.args
            offset = 0 if at is position else _offset(at, position, loops, _size(source))
            if offset is not None:
              self.copies[stmt] = _root(source), root, offset
        self.birth[node] = time
      elif node.op in (RangeOp.CALL, RangeOp.CARRIED_LOOP) and node.attrs["invocation"] not in self.invocations:
        time += 1
        self.invocations[node.attrs["invocation"]] = time
        controls.add(node)
        viewable = node.op == RangeOp.CALL and node.attrs["kind"] in {"call", "extern", "loop"}
        for j, arg in enumerate(node.args):
          root = _root(arg)
          self.reads[root].append((arg, _Access(time, node, slot=j)))
          if viewable and arg.op == RangeOp.STORE:
            self.call_inputs[arg] = root
        for j, buf in node.attrs["outputs"]:
          self.writes[buf].append(_Access(time, node, slot=j))
    for node in (*hoisted, *stores):
      self.reads[_root(node)].append((node, _Access(time + 1, node)))

    for node in order:
      if node not in self.copies or node in self.regions:
        continue
      source, dest, offset = self.copies[node]
      if dest.attrs["kind"] != "output" or _kind(source) != "private":
        continue
      at, position, loops = node.args[1], node.args[2].args[1], node.args[3:]
      if (_size(source) == _size(dest) and at is position or _offset(at, position, loops, _size(source)) == offset) and all(
        other.statement is node or other.position is not None and _disjoint(other.position, offset, _size(source)) for other in self.writes[dest]
      ):
        self.bind(source, dest, offset)

    roots = set((*hoisted, *stores))
    for node in order:
      if node.op == RangeOp.STORE and node not in roots and node not in self.regions and node in self.copies:
        source, dest, offset = self.copies[node]
        _, at, _, *loops = node.args
        if (
          _kind(dest) == "private"
          and _kind(source) != "output"
          and offset == 0
          and _size(dest) == _size(source)
          and self.writes[dest][-1].statement is node
          and self.full_copy(source, dest, at, loops)
        ):
          self.bind(dest, source)
      elif node.op == RangeOp.SCATTER_ADD and node.args[0] in self.copies:
        source, dest, offset = self.copies[node.args[0]]
        if offset == 0 and _size(dest) == _size(source):
          if node.attrs.get("in_place") and self.bind(dest, source):
            continue
          if _kind(source) == "private":
            self.bind(source, dest)
      elif node in controls:
        if node.op == RangeOp.CARRIED_LOOP:
          self.loop(node, roots)
        elif node.attrs["kind"] == "cond":
          aliases = self.cond_aliases.setdefault(node.attrs["invocation"], {})
          for j, output in node.attrs["outputs"]:
            for graph in node.attrs["branches"]:
              keep = _passthrough(graph, j)
              if keep is None:
                continue
              source = _root(node.args[keep + 1])
              if _kind(source) == "private" or source in self.writable:
                aliases[j] = keep
                if self.bind(source, output, fixed=source in self.writable):
                  break
                del aliases[j]

  def call_views(self, buffers: dict[str, ProgramNode], fold_reorders: Callable[[str], bool] | None) -> dict[RangeNode, tuple[RangeNode, int]]:
    """Replace an argument copy if its backing buffer survives through its last call."""

    def backing(buf: RangeNode) -> RangeNode | str:
      root, _ = self.location(buf)
      actual = buffers.get(root.attrs.get("name"))
      return root if actual is None else _view(actual, _INDEX_ZERO).attrs["buffer"]

    def write_times() -> dict[RangeNode | str, list[int]]:
      times: dict[RangeNode | str, list[int]] = defaultdict(list)
      for root, writes in self.writes.items():
        times[backing(root)].extend(w.time for w in writes if not self.elides(w.statement))
      for writes in times.values():
        writes.sort()
      return times

    times = None
    hoisted = set(self.hoisted) if self.call_inputs else set()
    views = {}
    for copy, dest in self.call_inputs.items():
      if _kind(dest) != "private" or self.location(dest)[0] is not dest or dest in self.groups:
        continue
      writes = self.writes[dest]
      if not writes or writes[-1].statement is not copy or (window := _copy_window(writes, dest)) is None:
        continue
      if any(w.statement in hoisted or w.statement in self.fused_into or w.statement in self.regions for w in writes):
        continue
      source, offset = window
      reads = self.reads[dest]
      if any(
        version is not copy
        or read.slot < 0
        or read.statement.op != RangeOp.CALL
        or fold_reorders is not None
        and len(copy.args) > 3
        and read.statement.attrs["kind"] == "call"
        and fold_reorders(read.statement.attrs["callee"])
        for version, read in reads
      ):
        continue
      source = _root(source)
      # A private copy lets C distinguish the input reads of a vectorized map from writes to caller-owned storage.
      if _kind(source) == "input" and any(
        read.statement.attrs["kind"] == "loop" and read.statement.attrs["range"].attrs["axis_type"] == AxisType.VECTOR for _, read in reads
      ):
        continue
      if times is None:
        times = write_times()
      mutations = times.get(backing(source), [])
      next_write = bisect_right(mutations, writes[0].time)
      if next_write == len(mutations) or mutations[next_write] > max(read.time for _, read in reads):
        root, start = self.location(source)
        views.update((w.statement, (root, start + offset)) for w in writes)
    return views

  def full_copy(self, source: RangeNode, dest: RangeNode, at: RangeNode, loops: Sequence[RangeNode]) -> bool:
    writes = self.writes[dest]
    if len(writes) == 1:
      return _offset(at, at, loops, _size(dest)) == 0
    return len(writes) == _size(dest) and all(
      self.copies.get(w.statement) == (source, dest, 0) and not w.statement.args[3:] and w.position is const(i) for i, w in enumerate(writes)
    )

  def loop(self, node: RangeNode, roots: set[RangeNode]) -> None:
    attrs = node.attrs
    for arg in dict.fromkeys(node.args[: attrs["n_carry"]]):
      dest = _root(arg)
      if _kind(dest) != "private" or self.location(dest)[0] is not dest:
        continue
      if arg.op != RangeOp.STORE or arg in roots:
        continue
      _, at, value, *loops = arg.args
      if (
        value.op != RangeOp.CONST
        or "value" not in value.attrs
        or any(version is not arg or read.statement is not node or not 0 <= read.slot < attrs["n_carry"] for version, read in self.reads[dest])
      ):
        continue
      writes = self.writes[dest]
      if not writes or writes[-1].statement is not arg:
        continue
      size = _size(dest)
      if len(writes) == 1:
        if _offset(at, at, loops, size) == 0:
          self.initial_fills.add(arg)
      elif len(writes) == size and all(
        w.statement.op == RangeOp.STORE
        and w.statement not in self.regions
        and w.statement.args == (dest if i == 0 else writes[i - 1].statement, const(i), value)
        for i, w in enumerate(writes)
      ):
        self.initial_fills.update(w.statement for w in writes)

    # Any carry may update in place (see `loop`), so a private initial value is computed straight into the output.
    carries = set(attrs.get("in_place", ())) | {j for j in range(attrs["n_carry"]) if j not in attrs["trajectories"]}
    for j, output in attrs["outputs"]:
      if j not in carries:
        continue
      arg = node.args[j]
      initial = _root(arg)
      if arg in self.initial_fills:
        continue
      if j in attrs.get("takes_initial", ()):
        if self.bind(output, initial):
          continue
        if _kind(initial) == "private":
          self.bind(initial, output)
      elif _kind(initial) == "private":
        self.bind(initial, output)

  def birth_time(self, version: RangeNode) -> int:
    if version.op in (RangeOp.CALL, RangeOp.CARRIED_LOOP):
      return self.invocations[version.attrs["invocation"]]
    return self.birth.get(version, 0)

  def location(self, root: RangeNode) -> tuple[RangeNode, int]:
    return self.bindings.get(root, (root, 0))

  def elides(self, node: RangeNode) -> bool:
    if node not in self.copies:
      return False
    source, dest, offset = self.copies[node]
    left, start = self.location(source)
    right, end = self.location(dest)
    return left is right and start == end + offset

  def bind(self, source: RangeNode, dest: RangeNode, offset: int = 0, *, fixed: bool = False) -> bool:
    """Move the source group into the destination. A carry can share two formal parameters."""
    left, start = self.location(source)
    right, end = self.location(dest)
    if left is right:
      return start == end + offset
    if not fixed and _kind(left) != "private":
      return False
    group = self.groups.get(left, {left})
    peers = self.groups.get(right, {right})
    previous = {root: self.location(root) for root in group}
    shift = end + offset - start
    if any(old + shift < 0 or old + shift + _size(root) > _size(right) for root, (_, old) in previous.items()):
      return False
    for root, (_, old) in previous.items():
      self.bindings[root] = right, old + shift
    # The combined group can elide its identity writes. Only the accesses that remain can invalidate a version.
    readonly = _kind(right) in {"input", "constant"} and right not in self.writable
    if (readonly and any(not self.elides(w.statement) for root in group for w in self.writes[root])) or any(
      not self.compatible(a, b) or not self.compatible(b, a) for a in group for b in peers
    ):
      self.bindings.update(previous)
      return False
    self.groups[right] = group | peers
    self.groups.pop(left, None)
    return True

  def compatible(self, reader: RangeNode, writer: RangeNode) -> bool:
    _, start = self.location(reader)
    _, end = self.location(writer)
    if max(start, end) >= min(start + _size(reader), end + _size(writer)):
      return True
    for write in self.writes[writer]:
      stmt = write.statement
      if self.elides(stmt):
        continue
      if (write.slot >= 0 or stmt in self.regions) and any(w.time == write.time and not self.elides(w.statement) for w in self.writes[reader]):
        return False
      low, high = bounds(write.position) if write.position is not None else (0, _size(writer) - 1)
      for version, read in self.reads[reader]:
        if not self.birth_time(version) < write.time <= read.time:
          continue
        first, last = bounds(read.position) if read.position is not None else (0, _size(reader) - 1)
        if high + end < first + start or last + start < low + end:
          continue
        if (
          self.step is not None
          and read.position is not None
          and write.position is not None
          and self.disjoint_steps(read.position, write.position, start, end, _size(self.location(reader)[0]))
        ):
          continue
        if read.time != write.time:
          return False
        if stmt.op == RangeOp.STORE:
          if read.statement is stmt and _elementwise(stmt, start == end and read.position is write.position):
            continue
        elif stmt.op == RangeOp.CARRIED_LOOP and read.slot == write.slot and write.slot < stmt.attrs["n_carry"]:
          continue
        elif write.slot in self.cond_aliases.get(stmt.attrs["invocation"], {}):
          continue
        return False
    return True

  def disjoint_steps(self, read: RangeNode, write: RangeNode, start: int, end: int, size: int) -> bool:
    assert self.step is not None
    for at in (read, write):
      if at not in self.positions:
        self.positions[at] = range_index_batches(at, *self.step)
    reads, writes = self.positions[read], self.positions[write]
    steps = self.step[1]
    if reads is None or writes is None or steps > np.iinfo(np.int64).max // size:
      return False
    if np.any(reads < -start) or np.any(reads >= size - start) or np.any(writes < -end) or np.any(writes >= size - end):
      return False
    offsets = np.arange(steps, dtype=np.int64)[:, None] * size
    return not np.isin(reads + (offsets + start), writes + (offsets + end)).any()


@dataclass(frozen=True, slots=True)
class _Fused:
  """A store run inside a mapped call's loop: ``store`` is ``original`` at stage ``stage`` of the loop,
  without that range, reading the stage's own results at their offsets in the stage's scratch."""

  original: RangeNode
  store: RangeNode
  stage: RangeNode


_STATEMENTS = frozenset({RangeOp.STORE, RangeOp.CALL, RangeOp.CARRIED_LOOP, *_COMPOUND})


def _tree(stmt: RangeNode) -> list[RangeNode]:
  """The scalar nodes a store's position and value are made of, through its reductions."""
  return toposort(stmt.args[1:3], lambda n: () if n.op in _STATEMENTS else n.args)


def _accesses(stmt: RangeNode) -> tuple[set[RangeNode], set[RangeNode]]:
  """The buffers a statement reads and the buffers it writes."""
  if stmt.op in (RangeOp.CALL, RangeOp.CARRIED_LOOP):
    return {_root(a) for a in stmt.args}, {buf for _, buf in stmt.attrs["outputs"]}
  reads: set[RangeNode] = set()
  writes: set[RangeNode] = set()
  for store_ in stmt.args if stmt.op in _COMPOUND else (stmt,):
    writes.add(_root(store_.args[0]))
    reads |= {_root(n.args[0]) for n in _tree(store_) if n.op == RangeOp.INDEX and not is_table(n.args[0])}
  return reads, writes


def _overlap(a: _StorageSpan, b: _StorageSpan) -> bool:
  return a[0] == b[0] and a[1] < b[2] and b[1] < a[2]


def _scan_live_values(carry_sizes: Sequence[int], lanes: Iterable[int], values: Iterable[RangeNode]) -> int:
  constants = sum(n.op == RangeOp.CONST and n.dtype.is_floating for n in toposort(values, scalar_args))
  return sum(carry_sizes) + sum(lanes) + constants


def _scan_indices(body: list[ProgramNode]) -> Callable[[ProgramNode], ProgramNode]:
  assigned = Counter(s.attrs["target"] for s in body if s.op == ProgramOp.ASSIGN)
  addresses = {
    s.attrs["target"]: s.args[0]
    for s in body
    if s.op == ProgramOp.ASSIGN and s.dtype == dtypes.int64 and s.attrs.get("declare") and assigned[s.attrs["target"]] == 1
  }
  pattern = [Pattern(ProgramOp.VAR, lambda n: n.attrs["name"] in addresses, lambda n: addresses[n.attrs["name"]])]
  memo: dict[ProgramNode, ProgramNode] = {}
  return lambda at: rewrite(at, pattern, rebuild=rebuild_program, fixpoint=False, revisit=True, memo=memo)


def _scalar_store(node: RangeNode) -> bool:
  return node.op == RangeOp.STORE and not node.attrs and len(node.args) == 3


def _constant_fill(node: RangeNode) -> bool:
  return (
    node.op == RangeOp.STORE
    and not node.attrs
    and len(node.args) > 3
    and is_const(node.args[2])
    and all(
      isinstance(domain := domain_of(axis), Dense) and domain.length > 0 and axis.attrs["axis_type"] in (AxisType.LOOP, AxisType.VECTOR)
      for axis in node.args[3:]
    )
  )


def _same_index(node: RangeNode, position: RangeNode) -> bool:
  return node.op == RangeOp.INDEX and not node.attrs and node.args[1] is position


def _clip_dual_shape(node: RangeNode, *, vector: bool) -> tuple[int, int] | None:
  if node.op != RangeOp.STORE or node.attrs or node.dtype != dtypes.float64 or len(node.args) != 5:
    return None
  dest, at, _, row, col = node.args
  outer, inner = domain_of(row), domain_of(col)
  if not isinstance(outer, Dense) or not isinstance(inner, Dense):
    return None
  if (
    row.attrs["axis_type"] != AxisType.LOOP
    or (col.attrs["axis_type"], col.attrs.get("vector_width"))
    not in (((AxisType.VECTOR, _CLIP_DUAL_WIDTH),) if vector else ((AxisType.LOOP, None), (AxisType.VECTOR, _CLIP_DUAL_WIDTH)))
    or outer.length < 1
    or inner.length < _CLIP_DUAL_WIDTH
    or stride(at, row) != inner.length
    or stride(at, col) != 1
    or _offset(at, at, (row, col), _size(dest)) != 0
  ):
    return None
  return outer.length, inner.length


def _clip_bound(node: RangeNode, op: ProgramOp) -> tuple[RangeNode, RangeNode, bool] | None:
  if node.op != op or node.dtype != dtypes.float64:
    return None
  a, b = node.args
  for i, (bound, value) in enumerate(((a, b), (b, a))):
    if bound.dtype == dtypes.float64 and (
      is_const(bound) or bound.op == RangeOp.INDEX and not bound.attrs and bound.args[0].op == RangeOp.PARAM and _kind(bound.args[0]) == "input"
    ):
      return value, bound, i == 0
  return None


def _clamp_operand(op: ProgramOp, value: RangeNode, part: tuple[RangeNode, RangeNode, bool], axes: dict[RangeNode, RangeNode]) -> RangeNode:
  _, bound, first = part
  bound = substitute(bound, axes)
  return alu(op, bound, value) if first else alu(op, value, bound)


def _clip_dual_sum(total: RangeNode, axes: dict[RangeNode, RangeNode], *, prefix: bool | None = None) -> RangeNode | None:
  """Rebind only integer coordinates and leave the floating-point operand order intact."""
  if total.op != ProgramOp.ADD or total.dtype != dtypes.float64:
    return None

  def read(node: RangeNode) -> RangeNode | None:
    if node.op != RangeOp.INDEX or node.attrs or node.dtype != dtypes.float64 or _root(node.args[0]).op != RangeOp.PARAM:
      return None
    source, at = node.args
    return index(source, substitute(at, axes))

  args = []
  for arg in total.args:
    if arg.op == ProgramOp.SELECT:
      predicate, first, rest = arg.args
      if predicate.op != ProgramOp.LT:
        return None
      if prefix is None:
        left, right = read(first), read(rest)
        if left is None or right is None:
          return None
        args.append(alu(ProgramOp.SELECT, substitute(predicate, axes), left, right))
        continue
      arg = first if prefix else rest
    load = read(arg)
    if load is None:
      return None
    args.append(load)
  return alu(ProgramOp.ADD, *args)


def _incoming_consumer(clip: RangeNode, dual: RangeNode, read: RangeNode, seed_clip: RangeNode, seed_dual: RangeNode, lanes: int) -> int | None:
  """Prove that the two pieces are one pointwise consumer over seed and successors."""
  scan = read.args[0]
  row, lane = clip.args[3:]
  seed_row, seed_lane = seed_clip.args[3:]
  if length(domain_of(seed_row)) != 1 or length(domain_of(seed_lane)) != lanes:
    return None

  def contiguous(at: RangeNode, r: RangeNode, col: RangeNode, offset: int) -> bool:
    terms, base = linear(at)
    return base == offset and terms.get(col) == 1 and (terms.get(r) == lanes and len(terms) == 2 or length(domain_of(r)) == 1 and len(terms) == 1)

  p0, p1 = seed_dual.args[2].args[0], dual.args[2].args[0]
  bound_loads = [n for n in _tree(clip) if n.op == RangeOp.INDEX and n not in p1.args]
  if any(not contiguous(n.args[1], row, lane, lanes) for n in bound_loads):
    return None
  for j, source in enumerate(scan.args[: scan.attrs["n_carry"]]):
    initial = index(source, seed_lane)
    if scan.attrs["carry_sizes"][j] != lanes or initial not in p0.args:
      continue
    other0 = next(n for n in p0.args if n is not initial)
    other1 = next(n for n in p1.args if n is not read)
    if (
      other0.args[0] is not other1.args[0]
      or not contiguous(other0.args[1], seed_row, seed_lane, 0)
      or not contiguous(other1.args[1], row, lane, lanes)
    ):
      continue
    replace = {read: initial, other1: other0, **{n: index(n.args[0], seed_lane) for n in bound_loads}}
    if all(
      first.args[0] is last.args[0]
      and contiguous(first.args[1], seed_row, seed_lane, 0)
      and contiguous(last.args[1], row, lane, lanes)
      and first.args[2] is substitute(last.args[2], replace)
      for first, last in ((seed_clip, clip), (seed_dual, dual))
    ):
      return j
  return None


def _conflict(moved: RangeNode, other: RangeNode, ignore: frozenset[RangeNode] = frozenset()) -> bool:
  reads, writes = _accesses(moved)
  others_read, others_write = _accesses(other)
  return bool((writes & (others_read | others_write) | reads & others_write) - ignore)


def _stage(stmt: RangeNode, results: dict[RangeNode, int], length_: int) -> RangeNode | None:
  """The loop of ``stmt`` that reads each of ``results`` within one stage of its size, if there is one."""
  if set(stmt.attrs) & {"outer_reduction", "output_batch"}:
    return None
  dest, at, value, *loops = stmt.args
  reads = [n for n in _tree(stmt) if n.op == RangeOp.INDEX and n.args[0] in results]
  if any("stage_read" in n.attrs for n in reads):
    return None
  # A copy at an affine offset is left to write the call's results in place.
  if (
    value.op == RangeOp.INDEX
    and value.args[0] in results
    and (at is value.args[1] or _offset(at, value.args[1], loops, _size(value.args[0])) is not None)
  ):
    return None
  for k in loops:
    if length(domain_of(k)) != length_:
      continue
    for n in reads:
      terms, constant = linear(n.args[1])
      if terms.pop(k, None) != results[n.args[0]] or any(k in ranges(t) for t in terms):
        break
      low, high = bounds(combine(terms, constant))
      if low < 0 or high >= results[n.args[0]]:
        break
    else:
      return k
  return None


def _fuse(
  order: list[RangeNode], roots: set[RangeNode], reads: _Reads
) -> tuple[list[RangeNode], dict[str, tuple[frozenset[RangeNode], list[_Fused]]]]:
  """Run the stores that read a mapped call's results one stage at a time inside the call's loop.

  A result read only by such stores then needs one stage of scratch, not a buffer over every stage,
  as a stage Hessian packed into a sparse output does. The fused stores and the statements they
  need are moved next to the call when no statement they pass reads or writes what they touch.
  """
  regions = {a for n in order if n.op in _COMPOUND for a in n.args}
  statements: list[RangeNode] = []
  results: dict[str, list[RangeNode]] = defaultdict(list)
  for n in order:
    if n in regions:
      continue
    if n.op in (RangeOp.CALL, RangeOp.CARRIED_LOOP):
      if not results[n.attrs["invocation"]]:
        statements.append(n)
      results[n.attrs["invocation"]].append(n)
    elif n.op in _STATEMENTS:
      statements.append(n)
  if not any(node.op == RangeOp.CALL and node.attrs["kind"] == "loop" for node in statements):
    return order, {}
  readers: dict[RangeNode, set[RangeNode]] = defaultdict(set)
  barred = set(roots)
  for stmt in statements:
    if stmt.op == RangeOp.STORE:
      barred.add(stmt.args[0])
      for n in reads(stmt.args[1:3]):
        readers[n.args[0]].add(stmt)
    else:
      barred.update(stmt.args)
      for region in stmt.args if stmt.op in _COMPOUND else ():
        barred.add(region.args[0])
        barred.update(n.args[0] for n in reads(region.args[1:3]))
  fused: dict[str, tuple[frozenset[RangeNode], list[_Fused]]] = {}
  moved: set[RangeNode] = set()
  for call in list(statements):
    if call.op != RangeOp.CALL or call.attrs["kind"] != "loop" or not isinstance(domain_of(call.attrs["range"]), Mapped):
      continue
    siblings = results[call.attrs["invocation"]]
    # A store run inside lanes must be one the lanes can compute.
    lanes = call.attrs["range"].attrs["axis_type"] == AxisType.VECTOR
    sizes = {c: call.attrs["sizes"][c.attrs["output"]] for c in siblings if c not in barred and readers[c]}
    while True:
      group = {stmt for c in sizes for stmt in readers[c]}
      stages = {stmt: _stage(stmt, sizes, call.attrs["length"]) if not lanes or _lane_fusible(stmt) else None for stmt in group}
      kept = {
        c: size
        for c, size in sizes.items()
        if all(stages[stmt] is not None for stmt in readers[c])
        and not any(n.op == RangeOp.INDEX and n.args[0] in siblings and n.args[0] not in sizes for stmt in readers[c] for n in _tree(stmt))
      }
      if kept == sizes:
        break
      sizes = kept
    if not sizes or group & moved:
      continue
    scratch = frozenset(sizes)
    position = {stmt: i for i, stmt in enumerate(statements)}
    group_order = sorted(group, key=position.__getitem__)
    needed = toposort(group_order, lambda n: () if n in siblings else n.args)
    before = [n for n in statements[position[call] + 1 :] if n in set(needed) and n not in group]
    if any(n.op in (RangeOp.CALL, RangeOp.CARRIED_LOOP) and n.attrs["invocation"] == call.attrs["invocation"] for n in toposort(before)):
      continue
    # Moving a call ahead of the mapped call would reorder their effects, such as prints.
    if any(n.op in (RangeOp.CALL, RangeOp.CARRIED_LOOP) for n in before):
      continue
    hoist = set(before)
    if any(_conflict(n, other) for n in before for other in statements[position[call] : position[n]] if other not in hoist):
      continue
    if any(_conflict(stmt, call, frozenset(map(_root, scratch))) for stmt in group_order) or any(
      _conflict(stmt, other) for stmt in group_order for other in statements[position[call] + 1 : position[stmt]] if other not in hoist | group
    ):
      continue
    staged = [_Fused(stmt, _at_stage(stmt, k, sizes), k) for stmt in group_order if (k := stages[stmt]) is not None]
    if not _stage_windows(staged):
      continue
    fused[call.attrs["invocation"]] = scratch, staged
    moved |= hoist | group
    at = order.index(call)
    order = [n for n in order[:at] if n not in hoist | group] + before + [call] + group_order + [n for n in order[at + 1 :] if n not in hoist | group]
    kept = set(statements)
    statements = [n for n in order if n in kept]
  return order, fused


def _lane_fusible(stmt: RangeNode) -> bool:
  """Whether lanes can run ``stmt`` together, as for a vector-mapped body: no lane-varying loop bounds."""
  nodes = toposort(stmt.args[1:], lambda n: () if n.op in _STATEMENTS else n.args)
  return lane_eligible(stmt.args[2], mapped_body=True) and not any(
    n.op == RangeOp.RANGE and isinstance(domain_of(n), (Compressed, Carried)) for n in nodes
  )


def _stage_windows(group: Sequence[_Fused]) -> bool:
  """Whether the fused stores read nothing they write and each stage writes its own part of each buffer.

  Then running them one stage at a time, interleaved, writes the same entries as running each over
  every stage in turn.
  """
  written: dict[RangeNode, list[tuple[int, int, int]]] = defaultdict(list)
  for f in group:
    terms, constant = linear(f.original.args[1])
    step = terms.pop(f.stage, 0)
    if step <= 0 or any(f.stage in ranges(t) for t in terms):
      return False
    low, high = bounds(combine(terms, constant))
    written[_root(f.original.args[0])].append((step, int(low), int(high)))
  if any(_accesses(f.original)[0] & written.keys() for f in group):
    return False
  return all(
    len({step for step, _, _ in parts}) == 1 and max(high for _, _, high in parts) - min(low for _, low, _ in parts) < parts[0][0]
    for parts in written.values()
  )


def _at_stage(stmt: RangeNode, k: RangeNode, sizes: dict[RangeNode, int]) -> RangeNode:
  """``stmt`` inside the stage loop: without ``k``, reading the stage's results at their offset in the stage,
  and with its other ranges scalar, since the stage loop already runs stages in lanes."""
  scalar = {
    r: _scalar_range(r, AxisType.REDUCE) for n in _tree(stmt) if n.op == RangeOp.REDUCE for r in n.args[2:] if r.attrs["axis_type"] == AxisType.VECTOR
  }
  loops = [
    scalar.setdefault(r, _scalar_range(r, AxisType.LOOP)) if r.attrs["axis_type"] == AxisType.VECTOR else r for r in stmt.args[3:] if r is not k
  ]
  dest, position, value = stmt.args[:3]
  position, value = substitute(position, scalar), substitute(value, scalar)
  local = {
    n: RangeNode(RangeOp.INDEX, (n.args[0], n.args[1] - sizes[n.args[0]] * k), n.attrs, dtype=n.dtype)
    for n in toposort((value,), lambda n: () if n.op in _STATEMENTS else n.args)
    if n.op == RangeOp.INDEX and n.args[0] in sizes
  }
  return range_store(dest, position, substitute(value, local), loops)


def _scalar_range(r: RangeNode, axis_type: AxisType) -> RangeNode:
  attrs = {key: value for key, value in r.attrs.items() if key != "vector_width"}
  return RangeNode(r.op, r.args, {**attrs, "axis_type": axis_type}, dtype=r.dtype)


def _elementwise(stmt: RangeNode, same_position: bool) -> bool:
  if stmt.attrs.get("outer_reduction"):
    return False
  loops = tuple(r for r in stmt.args[3:] if length(domain_of(r)) != 1)
  if not loops:
    return True
  if not same_position:
    return False
  terms, _ = linear(stmt.args[1])
  varying = set(loops)
  if any(ranges(term) & varying for term in terms.keys() - varying):
    return False
  span = 0
  for r in sorted(loops, key=lambda r: abs(terms.get(r, 0))):
    step = abs(terms.get(r, 0))
    size = length(domain_of(r))
    if step <= span or size is None:
      return False
    span += step * (size - 1)
  return True


class _Reads:
  """The buffer reads below scalar values.

  A value with one reading operand stands for that operand, so a statement's reads take one walk of
  the reads and the values that combine several, however many statements share them.
  """

  def __init__(self, order: Sequence[RangeNode]) -> None:
    self.stand_in: dict[RangeNode, RangeNode] = {}
    self.below: dict[RangeNode, tuple[RangeNode, ...]] = {}
    for node in order:
      if node.op in _STATEMENTS or not node.args:
        continue
      below = tuple(dict.fromkeys(self.stand_in[a] for a in scalar_args(node) if a in self.stand_in))
      if _is_read(node) or len(below) > 1:
        self.stand_in[node], self.below[node] = node, below
      elif below:
        self.stand_in[node] = below[0]

  def __call__(self, values: Iterable[RangeNode]) -> list[RangeNode]:
    """The distinct reads below ``values``."""
    found, seen = [], set()
    pending = [self.stand_in[v] for v in values if v in self.stand_in]
    while pending:
      node = pending.pop()
      if node not in seen:
        seen.add(node)
        if _is_read(node):
          found.append(node)
        pending.extend(self.below[node])
    return found


def _is_read(node: RangeNode) -> bool:
  return node.op == RangeOp.INDEX and not is_table(node.args[0])


def _kind(root: RangeNode) -> str:
  return "constant" if is_table(root) else root.attrs["kind"]


def _size(node: RangeNode) -> int:
  return len(values(node)) if is_table(node) else _root(node).attrs["size"]


def _in_place_outputs(graph: RangeGraph, pairs: dict[int, int]) -> tuple[_Sharing, dict[int, int]]:
  """The outputs of ``graph`` that can overwrite the input each maps to in ``pairs``, and the sharing that binds them."""
  while True:
    sharing = _Sharing(graph.stores, writable={graph.inputs[k] for k in pairs.values()})
    kept = {i: k for i, k in pairs.items() if sharing.bind(graph.inputs[k], graph.outputs[i], fixed=True)}
    if kept == pairs:
      return sharing, kept
    pairs = kept


def _base(buf: ProgramNode) -> str:
  return buf.attrs["buffer"] if buf.op == ProgramOp.VIEW else buf.attrs["name"]


def _passthrough(graph: RangeGraph, slot: int) -> int | None:
  """The input returned unchanged in this result, even when its copy loop was unrolled."""
  node = graph.stores[slot]
  source = None
  while node.op == RangeOp.STORE:
    dest, position, value, *loops = node.args
    if value.op != RangeOp.INDEX or value.args[1] is not position or value.args[0] not in graph.inputs:
      return None
    if any(length(domain_of(r)) == 0 for r in loops):
      return None
    if source is not None and value.args[0] is not source:
      return None
    source = value.args[0]
    node = dest
  return graph.inputs.index(source) if source is not None and source.attrs["size"] == graph.outputs[slot].attrs["size"] else None


def _copy_window(writes: Sequence[_Access], dest: RangeNode) -> tuple[RangeNode, int] | None:
  first = writes[0].statement
  if first.op != RangeOp.STORE or first.args[0] is not dest or first.args[2].op != RangeOp.INDEX:
    return None
  _, at, value, *loops = first.args
  source, position = value.args
  size = _size(dest)
  if is_table(source):
    return None
  if len(writes) == 1:
    offset = _offset(position, at, loops, size)
  elif len(writes) == size and position.op == RangeOp.CONST:
    offset = position.attrs["value"]
    previous = dest
    for i, write in enumerate(writes):
      stmt = write.statement
      if stmt.op != RangeOp.STORE or len(stmt.args) != 3 or stmt.args[:2] != (previous, const(i)):
        return None
      value = stmt.args[2]
      if value.op != RangeOp.INDEX or value.args != (source, const(offset + i)):
        return None
      previous = stmt
  else:
    return None
  return (source, offset) if offset is not None and 0 <= offset <= _size(source) - size else None


def _offset(position: RangeNode, at: RangeNode, loops: Sequence[RangeNode], size: int) -> int | None:
  """The constant ``c`` with ``position == at + c``, when ``at`` runs over ``0..size-1`` once in row-major order of ``loops``."""
  if not all(isinstance(domain_of(r), (Dense, SparseSlot)) for r in loops):
    return None
  terms, start = linear(at)
  written, offset = linear(position)
  if start != 0 or terms != written or set(terms) != set(loops):
    return None
  expected = 1
  for r in sorted(loops, key=terms.__getitem__):
    if terms[r] != expected:
      return None
    expected *= length(domain_of(r)) or 0
  return offset if expected == size else None


def _disjoint(position: RangeNode, start: int, size: int) -> bool:
  low, high = bounds(position)
  return high < start or low >= start + size


def _integer(value: ProgramNode | int) -> ProgramNode:
  return p.const_int(value) if isinstance(value, int) else value


def _partial_end(first: ProgramNode, stop: ProgramNode, width: int) -> ProgramNode:
  step = p.const_int(width)
  count = fold_program(p.sub(stop, first))
  blocks = fold_program(p.div(count, step))
  return fold_program(_strided_index(fold_program(p.mul(blocks, step)), first))


def _tile_scan_reduction(
  outer: ProgramNode, body: list[ProgramNode], dest: ProgramNode, scratch: set[str], width: int, names: NameScope
) -> list[ProgramNode] | None:
  """Interchange independent outputs with the already lowered reduction phases."""
  if not body or body[-1].op != ProgramOp.STORE or body[-1].args[0] is not dest:
    return None
  # In particular, a term, trip count or final expression must not read an earlier output.
  if dest.attrs["buffer"] in buffer_refs(p.block(outer, *body)).loads:
    return None
  index_name = outer.attrs["name"]
  index_var = p.var(index_name)
  scratch_values: dict[ProgramNode, ProgramNode] = {}
  inline = Pattern(ProgramOp.LOAD, lambda n: n.args[0] in scratch_values, lambda n: scratch_values[n.args[0]])
  first = 0
  for stmt in body[:-1]:
    if stmt.op != ProgramOp.STORE:
      break
    view, value = stmt.args
    if view.attrs["buffer"] not in scratch or view.args != (_INDEX_ZERO,) or not value.dtype.is_integer:
      return None
    scratch_values[view] = rewrite(value, [inline], rebuild=rebuild_program, fixpoint=False)
    first += 1
  phases = [rewrite(stmt, [inline], rebuild=rebuild_program, fixpoint=False) for stmt in body[first:]]
  if scratch & buffer_refs(p.block(outer, *phases)).loads or len(phases) != 8:
    return None
  seed, even, odd, pairs, add_even, add_odd, tail, write = phases
  totals = (seed, even, odd)
  if any(s.op != ProgramOp.ASSIGN or not s.attrs.get("declare") or s.args[0].op != ProgramOp.CONST_FLOAT for s in totals):
    return None
  acc, a, b = [p.var(s.attrs["target"], s.dtype) for s in totals]
  result = write.args[1]
  if result is not acc and (result.op != ProgramOp.SUB or result.args[0].op != ProgramOp.LOAD or result.args[1] is not acc):
    return None
  if (add_even, add_odd) != (p.assign(acc.attrs["name"], p.add(acc, a)), p.assign(acc.attrs["name"], p.add(acc, b))):
    return None
  for loop, accumulators in ((pairs, (a, b)), (tail, (acc,))):
    if loop.op != ProgramOp.FOR or len(loop.args) != 1 + len(accumulators):
      return None
    rng, *updates = loop.args
    if rng.attrs["kind"] != RangeKind.REDUCE or index_var in p.walk_program(rng):
      return None
    for update, total in zip(updates, accumulators, strict=True):
      if update.op != ProgramOp.ASSIGN or update.attrs != {"target": total.attrs["name"]}:
        return None
      value = update.args[0]
      if value.op != ProgramOp.ADD or value.args[0] is not total or (term := value.args[1]).op != ProgramOp.MUL:
        return None
      if any(operand.op != ProgramOp.LOAD for operand in term.args) or sum(index_var in p.walk_program(op) for op in term.args) != 1:
        return None

  start, stop, _ = outer.args
  end = _partial_end(start, stop, width)
  tile = names.allocate("tile_output")
  replay = p.var(names.allocate("tile_replay"), dtypes.bool_)
  lanes = [{v.attrs["name"]: names.allocate("acc") for v in (acc, a, b)} for _ in range(width)]
  tiled = []
  for stmt in phases:
    if stmt.op == ProgramOp.FOR:
      rng, *updates = stmt.args
    else:
      updates = [stmt]
    block = []
    for lane, names_by_lane in enumerate(lanes):
      values = Pattern(
        ProgramOp.VAR,
        lambda n: n is index_var or n.attrs["name"] in names_by_lane,
        lambda n: _strided_index(p.var(tile), lane) if n is index_var else p.var(names_by_lane[n.attrs["name"]], n.dtype),
      )
      for update in updates:
        copy = rewrite(update, [values], rebuild=rebuild_program, fixpoint=False)
        if copy.op == ProgramOp.ASSIGN:
          copy = p.assign(names_by_lane[copy.attrs["target"]], copy.args[0], copy.dtype, declare=copy.attrs.get("declare", False))
        elif copy.op == ProgramOp.STORE:
          # A compiler can choose a different NaN payload when it swaps multiply operands.
          # Replay the original loop when a tiled result is NaN.
          at, value = copy.args
          local = p.var(names.allocate("tile_value"), value.dtype)
          block.append(p.assign(local.attrs["name"], value, declare=True))
          nan = ProgramNode(ProgramOp.NE, (local, local), dtype=dtypes.bool_)
          either = ProgramNode(ProgramOp.OR, (replay, nan), {"bitwise": True}, dtype=dtypes.bool_)
          block.append(p.assign(replay.attrs["name"], either))
          copy = p.store(at, local)
        block.append(copy)
    tiled.extend([p.for_(rng, block)] if stmt.op == ProgramOp.FOR else block)
  return [
    p.assign(replay.attrs["name"], constant(False, dtypes.bool_), declare=True),
    p.for_(p.range_(tile, start, end, step=width), tiled),
    # Keep both trip ranges visible to the dead-fill analysis.
    p.if_(replay, [p.for_(outer, body)], [p.for_(p.range_(index_name, end, stop, carried=True), body)]),
  ]


def _strided_index(index: ProgramNode, start: ProgramNode | int = 0, stride: int = 1) -> ProgramNode:
  if stride == 0 or index is _INDEX_ZERO:
    return _integer(start)
  if stride != 1:
    index = p.mul(index, p.const_int(stride))
  return index if start == 0 or start is _INDEX_ZERO else p.add(_integer(start), index)


def _neighbours(first: ProgramNode, second: ProgramNode) -> bool:
  """Whether views ``first`` and ``second`` are consecutive constant elements of one buffer."""
  a, b = first.args[0], second.args[0]
  return first.attrs["buffer"] == second.attrs["buffer"] and a.op == b.op == ProgramOp.CONST_INT and b.attrs["value"] == a.attrs["value"] + 1


def _collect_program_buffers(roots: Iterable[ProgramNode], found: dict[ProgramNode, frozenset[str]], *, loads_only: bool = False) -> None:
  """Remember the buffers used by each shared subexpression."""
  for node in toposort(roots, done=found):
    names = frozenset().union(*(found[arg] for arg in node.args))
    if loads_only:
      if node.op == ProgramOp.LOAD:
        names |= {node.args[0].attrs["buffer"]}
    elif node.op == ProgramOp.VIEW:
      names |= {node.attrs["buffer"]}
    elif node.op == ProgramOp.CALL:
      names = names.union(arg.attrs["name"] for arg in node.args if arg.op == ProgramOp.BUFFER)
    found[node] = names


def _touched(statement: ProgramNode) -> set[str]:
  """The buffers ``statement`` reads or writes."""
  names = set()
  for n in p.walk_program(statement):
    if n.op == ProgramOp.VIEW:
      names.add(n.attrs["buffer"])
    elif n.op == ProgramOp.CALL:
      names.update(arg.attrs["name"] for arg in n.args if arg.op == ProgramOp.BUFFER)
  return names


def _version(load: ProgramNode, version: int | None) -> ProgramNode:
  return ProgramNode(ProgramOp.LOAD, load.args, {} if version is None else {"version": version}, dtype=load.dtype)


def _view(buf: ProgramNode, at: ProgramNode) -> ProgramNode:
  if buf.op == ProgramOp.VIEW:
    if at == p.const_int(0):
      return buf
    return ProgramNode(ProgramOp.VIEW, (at if buf.args[0] == p.const_int(0) else p.add(buf.args[0], at),), buf.attrs, dtype=buf.dtype)
  return p.view(buf, [at])


def combine_reduction(a: ProgramNode, b: ProgramNode, kind: str) -> ProgramNode:
  """Combine two reduction operands, propagating NaNs for extrema."""
  if kind == "add":
    return p.add(a, b)
  if kind == "sub":
    return p.sub(a, b)
  return ProgramNode(ProgramOp.SELECT, (extreme_keeps_left(a, b, kind), a, b), dtype=a.dtype)


def extreme_keeps_left(a: ProgramNode, b: ProgramNode, kind: str) -> ProgramNode:
  """Whether an extremum keeps the earlier operand, including the first NaN."""
  chosen = ProgramNode(ProgramOp.LT, (b, a) if kind == "max" else (a, b), dtype=dtypes.bool_)
  nan = ProgramNode(ProgramOp.NE, (a, a), dtype=dtypes.bool_)
  return ProgramNode(ProgramOp.OR, (nan, chosen), dtype=dtypes.bool_)
