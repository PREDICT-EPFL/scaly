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
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from itertools import groupby, pairwise

import numpy as np

from ...ir import program as p
from ...ir.expr import print_pieces
from ...ir.match import Pattern, rewrite
from ...ir.program import ProgramNode, ProgramOp, RangeKind
from ...ir.range import (
  CONTROL,
  STATEMENTS,
  AxisType,
  Carried,
  Compressed,
  Dense,
  Mapped,
  RangeGraph,
  RangeNode,
  RangeOp,
  SparseSlot,
  const,
  domain_of,
  index,
  is_update,
  length,
  range_,
  table,
  toposort,
  nested_args,
  REDUCTIONS,
)
from ...ir.types import dtypes
from ...utils.names import NameScope
from ..arith import constant, fold_program
from ..program._common import rebuild_program
from ..program.scheduling import ScalarNameAllocator, remove_trivial_loops, schedule_values
from .demand import always, choice, test_of
from .scalarize import enters_loop
from .schedule import GROUP_REGISTERS, GROUP_WIDTH, reduction_groups
from .symbolic import (
  WORK_LIMIT,
  ScalarReads,
  apart,
  bounds,
  buffer_of,
  is_const,
  is_table,
  linear,
  ranges,
  simplify,
  specialize,
  statement_order,
  static,
  substitute,
  tabulate,
  values,
)

_KINDS = {AxisType.LOOP: RangeKind.GLOBAL, AxisType.REDUCE: RangeKind.REDUCE}
_INDEX_ZERO = p.const_int(0)


@dataclass(frozen=True, slots=True)
class _Scope:
  """The statements of one loop body, the ranges bound around it, and the values already lowered there."""

  bound: frozenset[RangeNode]
  statements: list[ProgramNode]
  lowered: ChainMap[RangeNode, ProgramNode]
  staged: dict[RangeNode, ProgramNode] = field(default_factory=dict)
  guarded: bool = False


def bufferize(
  stores: Sequence[RangeNode],
  names: NameScope,
  buffers: dict[str, ProgramNode],
  *,
  scheduled: set[ProgramNode] | None = None,
  procedure: Callable[[str, str, list[ProgramNode], list[ProgramNode], int], None] | None = None,
) -> list[ProgramNode]:
  """The statements that run ``stores`` and every store they read, given the parameter ``buffers`` by name.

  ``procedure(symbol, name, params, body, input_count)`` adds a procedure called ``name`` for a branch of a ``cond`` to the
  program, given the branch function's symbol. ``name`` comes from ``names``, so no parameter of the caller shadows it.
  """
  return _Bufferize(names, buffers, scheduled=scheduled, procedure=procedure).run(_Sharing(_forward_product_outputs(stores)))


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


class _Bufferize:
  def __init__(
    self,
    names: NameScope,
    buffers: dict[str, ProgramNode],
    *,
    branches: bool = True,
    scheduled: set[ProgramNode] | None = None,
    procedure: Callable[[str, str, list[ProgramNode], list[ProgramNode], int], None] | None = None,
  ) -> None:
    self.names, self.buffers = names, dict(buffers)
    self.branches = branches  # False inside a map whose rows run in lanes, which cannot branch apart
    self.procedure = procedure
    self.scalars = ScalarNameAllocator(names)
    self.scheduled = set() if scheduled is None else scheduled
    self.top = _Scope(frozenset(), [], ChainMap())
    self.tables: dict[RangeNode, ProgramNode] = {}
    self.vars: dict[RangeNode, str] = {}
    self.done: set[RangeNode] = set()
    self.called: set[str] = set()
    self.sharing: _Sharing

  def run(self, sharing: _Sharing, *, hoist: bool = False, lanes: bool = False) -> list[ProgramNode]:
    self.sharing = sharing
    self.views = sharing.call_views(self.buffers)
    statements = (node for node in (sharing.hoisted if hoist else sharing.body) if node.op in STATEMENTS and node not in sharing.regions)

    def axes(node: RangeNode) -> tuple[RangeNode, ...]:
      if node.op == RangeOp.STORE and not node.attrs and node.args[0].op == RangeOp.PARAM and _kind(node.args[0]) == "output":
        return node.args[3:]
      return ()

    def skipped(node: RangeNode) -> bool:
      return (
        node in self.done
        or node in sharing.initial_fills
        or sharing.elides(node)
        or node in self.views
        or node.op in CONTROL
        and node.attrs["invocation"] in self.called
      )

    for loops, group in groupby(statements, axes):
      pending: Iterable[RangeNode] = group
      if loops:
        writes = [node for node in group if not skipped(node)]
        if len(writes) > 1 and not (self.branches and any(map(choice, writes))) and self.share_outputs(writes, loops):
          self.done.update(writes)
          continue
        pending = writes
      for node in pending:
        if skipped(node):
          continue
        outer, test = self.top, test_of(node)
        if test is not None:
          test = self.lower(test, [outer])
          self.top = _Scope(outer.bound, [], outer.lowered.new_child(), guarded=True)
        if node.op == RangeOp.STORE:
          self.store_choice(node if test is None else always(node), [self.top])
        elif node.op == RangeOp.SPARSE_CONTRACT:
          self.compound(node)
        else:
          self.control(node)
        if test is not None:
          work, self.top = self.top.statements, outer
          outer.statements.extend(s for s in work if s.op == ProgramOp.BUFFER)
          if body := [s for s in work if s.op != ProgramOp.BUFFER]:
            outer.statements.append(p.if_(test, body))
        self.done.add(node)
    return self.share(remove_trivial_loops(self.top.statements), lanes=lanes)

  def arm(self, outer: _Scope) -> _Scope:
    return _Scope(outer.bound, [], outer.lowered.new_child(), guarded=True)

  def store_choice(self, node: RangeNode, scopes: list[_Scope]) -> None:
    if not self.branches or (cases := choice(node)) is None:
      self.store(node, scopes)
      return
    cond, *values = cases
    loops = node.args[3:]
    depth = max((i + 1 for i, r in enumerate(loops) if r in ranges(cond)), default=0)

    def branch(scopes: list[_Scope]) -> None:
      outer = scopes[-1]
      arms = [self.arm(outer), self.arm(outer)]
      for value, arm in zip(values, arms, strict=True):
        stmt = RangeNode(node.op, (*node.args[:2], value, *loops), node.attrs, dtype=node.dtype)
        self.store(stmt, [*scopes, arm], skip=depth)
      yes, no = (arm.statements for arm in arms)
      if yes or no:
        test = self.lower(cond, scopes)
        outer.statements.append(p.if_(test, yes, no) if yes else p.if_(ProgramNode(ProgramOp.NOT, (test,), dtype=dtypes.bool_), no))

    self.nest(loops[:depth], scopes, branch)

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

  def share(
    self, statements: Sequence[ProgramNode], *, scoped: bool = False, lanes: bool = False, renames: Mapping[str, str] | None = None
  ) -> list[ProgramNode]:
    """Name the values shared by each run of consecutive stores, each declared before the first statement that reads it.

    ``scoped`` says that no statement outside ``statements`` touches the buffers they declare, and ``lanes`` that they run in SIMD lanes or in a loop around them.
    ``renames`` gives the buffer behind each name that stands for a part of another one.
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

    def marked(body: Sequence[ProgramNode]) -> bool:
      return any(
        "vector_pending" in s.attrs or marked(s.args[1:] if s.op in (ProgramOp.FOR, ProgramOp.IF) else s.args if s.op == ProgramOp.BLOCK else ())
        for s in body
      )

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
      # What such a store reads before a later store overwrites it still gets its name where the store was.
      early, later = set(), set()
      for at in reversed(range(len(stores))):
        buffer = stores[at].args[0].attrs["buffer"]
        if buffer in unread and not later.isdisjoint(loads[roots[2 * at + 1]]):
          early.add(at)
        later.add((renames or {}).get(buffer, buffer))
      kept = [at for at, s in enumerate(stores) if s.args[0].attrs["buffer"] not in unread or at in early]
      stores[:] = [stores[at] for at in kept]
      declarations, values_ = schedule_values([r for at in kept for r in roots[2 * at : 2 * at + 2]], self.scalars, lanes=lanes)
      untag, memo = [Pattern(ProgramOp.LOAD, lambda n: "version" in n.attrs, lambda n: _version(n, None))], {}

      def untagged(node: ProgramNode) -> ProgramNode:
        return rewrite(node, untag, rebuild=rebuild_program, fixpoint=False, memo=memo) if versioned else node

      declared = {d.attrs["target"]: untagged(d) for d in declarations}
      if len(stores) > 1 and declared:
        _collect_program_buffers(declared.values(), loads, loads_only=True)
      order = {name: at for at, name in enumerate(declared)}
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
        result.extend(needed)
        self.scheduled.update(needed)
        if stmt.args[0].attrs["buffer"] not in unread:
          result.append(stmt)
          self.scheduled.add(stmt)
      stores.clear()

    for stmt in statements:
      if stmt.op == ProgramOp.STORE:
        stores.append(stmt)
      elif stmt.op == ProgramOp.BUFFER:
        result.append(stmt)
      else:
        flush()
        if stmt.op == ProgramOp.FOR and "vector_pending" not in stmt.attrs:
          stmt = ProgramNode(
            stmt.op,
            (stmt.args[0], *self.share(stmt.args[1:], scoped=scoped, lanes=lanes or marked(stmt.args[1:]), renames=renames)),
            stmt.attrs,
            dtype=stmt.dtype,
          )
        result.append(stmt)
    flush()
    return [s for s in result if s.op != ProgramOp.BUFFER or not scoped or s.attrs["name"] not in unread and touches[s.attrs["name"]]]

  def buffer(self, node: RangeNode) -> ProgramNode:
    """The buffer a ``PARAM``, or a chain of stores writing one, refers to, declared at first use if private."""
    view = self.views.get(node)
    node = buffer_of(node)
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

  def store(self, node: RangeNode, scopes: list[_Scope] | None = None, *, skip: int = 0) -> None:
    """Write ``node``'s value over its loops."""
    dest, position, value, *loops = node.args
    if (
      not is_update(node)
      and value.op == RangeOp.INDEX
      and value.args[1] is position
      and not is_table(value.args[0])
      and _view(self.buffer(value.args[0]), p.const_int(0)) == _view(self.buffer(dest), p.const_int(0))
    ):
      return
    scopes = [self.top] if scopes is None else scopes
    if (batched := node.attrs.get("reduction_schedule")) is not None:
      rows = batched == "rows" and skip < len(loops) - 1
      self.nest(loops[skip : -2 if rows else -1], scopes, lambda inner: self.batched(node, inner, loops[-2] if rows else None))
      return
    target = self.buffer(dest)

    def store(scopes: list[_Scope]) -> None:
      at, stored = self.lower(position, scopes), self.lower(value, scopes)
      if (combine := node.attrs.get("combine")) is not None:
        stored = combine_reduction(p.load(_view(target, at)), stored, combine)
      statement = p.store(_view(target, at), stored)
      if node.attrs.get("guard"):
        statement = p.if_(ProgramNode(ProgramOp.LE, (p.const_int(0), at), dtype=dtypes.bool_), [statement])
      scopes[-1].statements.append(statement)

    self.nest(loops[skip:], scopes, store)

  def steps(self, first: ProgramNode, last: ProgramNode, step: int, scopes: list[_Scope], body: Callable[[ProgramNode, list[_Scope]], None]) -> None:
    """Run ``body`` at every ``step``-th index."""
    name = self.names.allocate("i")
    inner = _Scope(scopes[-1].bound, [], scopes[-1].lowered.new_child())
    body(p.var(name), [*scopes, inner])
    scopes[-1].statements.append(p.for_(p.range_(name, first, last, step=step), inner.statements))

  def batched(self, node: RangeNode, scopes: list[_Scope], axis: RangeNode | None = None) -> None:
    """Compute neighbouring outputs of the last loop side by side, and those of several iterations of ``axis`` while registers are left."""
    r = node.args[-1]
    domain = domain_of(r)
    size = length(domain)  # a loop that runs in lanes has no other bound, so the wide groups end where it says
    assert size is not None
    vector = r.attrs["axis_type"] == AxisType.VECTOR
    register, steps = 2, [GROUP_REGISTERS]  # C compilers pair up scalar sums
    if vector:
      register = 8 if r.attrs["vector_width"] == 8 else GROUP_WIDTH
      # Rows fill a group that has registers left. Without them, all the registers left over run together.
      steps = [*(n * register for n in ((GROUP_REGISTERS, 1) if axis is None else (GROUP_REGISTERS, 4, 2, 1))), GROUP_WIDTH]
    if isinstance(domain, Carried) and r.args:
      stop, width = self.lower(r.args[0], scopes), p.const_int(GROUP_WIDTH)  # the outputs left over run one by one
      split = p.mul(p.div(stop, width), width)
      groups = [(p.const_int(0), split, GROUP_WIDTH), (split, stop, 1)]
    else:
      ends = [*(size // step * step for step in steps), size]
      groups = [(p.const_int(0), p.const_int(ends[0]), steps[0])] if ends[0] else []
      groups += [(p.const_int(first), p.const_int(last), last - first) for first, last in pairwise(ends) if first < last]
    for first, last, count in groups:
      columns = partial(self.columns, node, first, last, count, min(register, count) if vector and count >= GROUP_WIDTH else 0)
      if axis is None:
        columns([{}], scopes)
        continue
      rows = length(domain_of(axis))
      assert rows is not None
      together = GROUP_REGISTERS * min(register, count) // count
      whole = rows // together * together
      for start, end, n in ((0, whole, together), (whole, rows, rows - whole)):
        if start < end:
          self.steps(
            p.const_int(start),
            p.const_int(end),
            n,
            scopes,
            lambda at, inner, n=n, columns=columns, axis=axis: columns([{axis: _strided_index(at, j)} for j in range(n)], inner),
          )

  def columns(
    self,
    node: RangeNode,
    first: ProgramNode,
    last: ProgramNode,
    count: int,
    register: int,
    rows: list[dict[RangeNode, ProgramNode]],
    scopes: list[_Scope],
  ) -> None:
    """Compute ``count`` neighbouring outputs at a time from ``first`` to ``last``, for all of ``rows`` together, in registers of ``register`` lanes if any."""
    if not register:
      self.steps(first, last, count, scopes, lambda at, inner: self.group(node, rows, [_strided_index(at, j) for j in range(count)], inner))
      return
    # Registers of four lanes run twice where the target has two. Without a known target, that matters for a lone one.
    target = node.args[-1].attrs["vector_width"]
    width = 2 if target == 2 or target == "auto" and len(rows) * count <= GROUP_WIDTH else register
    names = [self.names.allocate("i") for _ in range(count // width)]
    inner = _Scope(scopes[-1].bound, [], scopes[-1].lowered.new_child())
    self.group(node, rows, [p.var(name) for name in names], [*scopes, inner])
    rng = p.range_(names[0], first, last, kind=RangeKind.GLOBAL)
    self.vector(node.args[-1], rng, inner.statements, scopes[-1].statements, registers=names, register_lanes=width)

  def group(self, node: RangeNode, rows: list[dict[RangeNode, ProgramNode]], columns: list[ProgramNode], scopes: list[_Scope]) -> None:
    """Run the sums of the outputs at ``rows`` and ``columns`` in the same loops."""
    dest, position, value, *loops = node.args
    target = self.buffer(dest)
    r = loops[-1]
    if isinstance(domain_of(r), Carried) and r.args:
      scopes = scopes[-1:]  # With a loaded bound, keep reads inside the group even if they do not depend on its index.
    outputs = [{**row, r: at} for row in rows for at in columns]
    for reduction in reduction_groups(value, r):
      for output, acc in zip(outputs, self.reduce_outputs(reduction, scopes, outputs), strict=True):
        output[reduction] = acc
    positions = self.values_for(position, scopes, outputs)
    values_ = self.values_for(value, scopes, outputs)
    scopes[-1].statements.extend(p.store(_view(target, at), v) for at, v in zip(positions, values_, strict=True))

  def values_for(self, value: RangeNode, scopes: list[_Scope], outputs: Sequence[dict[RangeNode, ProgramNode]]) -> list[ProgramNode]:
    shared = scopes[-1]
    return [
      self.lower(
        value,
        [*scopes, _Scope(shared.bound | {r for r in output if r.op == RangeOp.RANGE}, shared.statements, shared.lowered.new_child(dict(output)))],
      )
      if output
      else self.lower(value, scopes)
      for output in outputs
    ]

  def compound(self, node: RangeNode) -> None:
    outer = node.attrs["outer"]

    def regions(scopes: list[_Scope]) -> None:
      for region in node.args:
        self.store(region, scopes, skip=outer)

    self.nest(node.args[0].args[3 : 3 + outer], [self.top], regions)

  def nest(self, loops: Sequence[RangeNode], scopes: list[_Scope], body, *, stop: ProgramNode | None = None) -> None:
    """Run ``body`` inside a loop per range of ``loops``, outermost first, leaving them all once ``stop`` holds."""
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
    rng = p.range_(self.vars[r], *bounds, kind=RangeKind.GLOBAL if vector else _KINDS[r.attrs["axis_type"]], carried=stop is not None)
    inner = _Scope(outer.bound | {r}, [], outer.lowered.new_child())
    self.nest(loops[1:], [*scopes, inner], body, stop=stop)
    if stop is not None:
      inner.statements.append(p.break_if(stop))
    if vector:
      self.vector(r, rng, inner.statements, outer.statements)
    else:
      outer.statements.append(p.for_(rng, inner.statements))

  def vector(
    self,
    r: RangeNode,
    rng: ProgramNode,
    body: list[ProgramNode],
    statements: list[ProgramNode],
    *,
    local: Sequence[ProgramNode] = (),
    registers: Sequence[str] = (),
    register_lanes: int = GROUP_WIDTH,
  ) -> None:
    loop = p.for_(rng, self.share([*local, *body], scoped=True, lanes=True))
    statements.append(
      ProgramNode(
        loop.op,
        loop.args,
        {**loop.attrs, "vector_pending": r.attrs["vector_width"], "registers": tuple(registers), "register_lanes": register_lanes},
        dtype=loop.dtype,
      )
    )

  def lower(self, node: RangeNode, scopes: list[_Scope]) -> ProgramNode:
    """``node`` as a program value inside the innermost of ``scopes``, after the values it reads."""
    for n in toposort((node,), _operands, scopes[-1].lowered):
      depth = next(k for k, scope in enumerate(scopes) if ranges(n) <= scope.bound)
      for k in range(depth + 1, len(scopes)):
        if scopes[k].guarded or any(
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
          lowered[n] = p.load(_view(self.table(source) if is_table(source) else self.buffer(source), lowered[position]))
      else:
        scalar = ProgramNode(ProgramOp(n.op), tuple(lowered[a] for a in n.args), dtype=n.dtype)
        lowered[n] = fold_program(scalar, strict=True) if scalar.dtype.is_floating else scalar
      if depth < len(scopes) - 1 and n.op not in (RangeOp.RANGE, RangeOp.CONST, RangeOp.REDUCE):
        name = self.names.allocate("v")
        scopes[depth].statements.append(p.assign(name, lowered[n], n.dtype, declare=True))
        lowered[n] = p.var(name, n.dtype)
    return scopes[-1].lowered[node]

  def every(self, node: RangeNode, scopes: list[_Scope]) -> ProgramNode:
    """Whether a test holds at every point, leaving each loop at the first point where it does not."""
    start, body, *loops = node.args
    name = self.names.allocate("ok")
    held = p.var(name, dtypes.bool_)
    outer = scopes[-1]
    outer.statements.append(p.assign(name, self.lower(start, scopes), declare=True))
    arm = self.arm(outer)

    def test(inner: list[_Scope]) -> None:
      inner[-1].statements.append(p.assign(name, self.lower(body, inner)))

    self.nest(loops, [*scopes, arm], test, stop=ProgramNode(ProgramOp.NOT, (held,), dtype=dtypes.bool_))
    outer.statements.append(p.if_(held, arm.statements))
    return held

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
        inner[-1].statements.append(p.store(_view(buf, self.lower(copy_axis, inner)), value))

      self.nest((copy_axis,), scopes[: depth + 1], copy)
    return p.load(_view(scope.staged[node], self.lower(k, scopes)))

  def fresh(self, graph: RangeGraph) -> RangeGraph:
    formal = set((*graph.inputs, *graph.outputs))
    rewritten = {}
    invocations = {}
    for node in toposort(
      graph.roots,
      lambda n: (*n.args, *(buf for _, buf in n.attrs.get("outputs", ())), *((n.attrs["range"],) if "range" in n.attrs else ())),
    ):
      attrs = node.attrs
      if node.op == RangeOp.PARAM and node not in formal:
        attrs = {**attrs, "name": self.names.allocate(attrs["name"])}
      if node.op in CONTROL:
        attrs = dict(attrs)
        invocation = attrs["invocation"]
        if invocation not in invocations:
          invocations[invocation] = self.names.allocate(invocation)
        attrs["invocation"] = invocations[invocation]
        attrs["outputs"] = tuple((slot, rewritten[buf]) for slot, buf in attrs["outputs"])
        if "range" in attrs:
          attrs["range"] = rewritten[attrs["range"]]
      args = tuple(rewritten[a] for a in node.args)
      rewritten[node] = node if args == node.args and attrs is node.attrs else RangeNode(node.op, args, attrs, dtype=node.dtype)
    return graph.with_roots([rewritten[s] for s in graph.roots])

  def inline(
    self,
    graph: RangeGraph,
    inputs: Sequence[ProgramNode],
    outputs: Sequence[ProgramNode],
    *,
    sharing: _Sharing | None = None,
    hoist: bool = False,
    lanes: bool = False,
    branches: bool = True,
  ) -> list[ProgramNode]:
    bindings = {buf.attrs["name"]: actual for buf, actual in zip((*graph.inputs, *graph.outputs), (*inputs, *outputs), strict=True)}
    child = _Bufferize(
      self.names,
      {**self.buffers, **bindings},
      branches=self.branches and branches,
      scheduled=self.scheduled,
      procedure=self.procedure,
    )
    child.tables = self.tables
    child.done = set(self.done)
    child.called = set(self.called)
    statements = child.run(sharing if sharing is not None else _Sharing(graph.stores), hoist=hoist, lanes=lanes)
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
    outputs = {i: self.buffer(buf) for i, buf in node.attrs["outputs"]}
    kind = node.attrs["kind"]
    if kind == "loop":
      self.loop(node, outputs)
      return
    inputs = [self.buffer(arg) for arg in always(node).args]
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
      aliases = {
        j: k - 1
        for k, j in self.sharing.returned[invocation]
        if self.sharing.location(buffer_of(node.args[k])) == self.sharing.location(dict(node.attrs["outputs"])[j])
      }
      # An output that shares its input's storage in the caller is written in place by a branch that reads none of that
      # input after writing it, when no other operand and no other output shares that storage.
      owners = Counter(_base(buf) for buf in (*inputs[1:], *outputs.values()))
      unique = {i for i, k in aliases.items() if i in outputs and owners[_base(inputs[k + 1])] == 2}
      for name, graph in zip(node.attrs["branch_symbols"], node.attrs["branches"], strict=True):
        graph = self.fresh(graph)
        sharing = None
        candidates = {i: aliases[i] for i in unique if _passthrough(graph, i) != aliases[i]}
        if candidates:
          sharing = _Sharing(graph.stores, updates=[(graph.inputs[k], graph.outputs[i], 0) for i, k in candidates.items()])
          candidates = {i: k for i, k in candidates.items() if graph.inputs[k] in sharing.updated}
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
    body = _Bufferize(self.names, bindings, scheduled=self.scheduled, procedure=self.procedure).run(sharing or _Sharing(graph.stores))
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
    return self.each(size, lambda i: p.store(_view(dest, _strided_index(i, dest_at)), p.load(_view(source, _strided_index(i, source_at)))))

  def each(self, size: int, statement: Callable[[ProgramNode], ProgramNode]) -> list[ProgramNode]:
    """One statement at each position below ``size``."""
    if size == 1:
      return [statement(p.const_int(0))]
    name = self.names.allocate("i")
    return [p.for_(p.range_(name, 0, size), [statement(p.var(name))])]

  def loop(self, node: RangeNode, outputs: dict[int, ProgramNode]) -> None:
    attrs = node.attrs
    if attrs["range"].attrs["axis_type"] == AxisType.VECTOR:
      self.mapped(node, [self.buffer(arg) for arg in always(node).args], outputs)
      return
    mapped = isinstance(domain_of(attrs["range"]), Mapped)
    graph, cond = self.fresh(attrs["body"]), attrs["cond"]
    if cond is not None:
      cond = self.fresh(cond)
    nc, length_, indexed = attrs["n_carry"], attrs["length"], attrs["index"]
    starts, strides = attrs["starts"], attrs["strides"]
    sizes, carry_sizes = attrs["sizes"], attrs["carry_sizes"]
    count_slot, trajectories = attrs["count_output"], attrs["trajectories"]
    tail = [self.buffer(arg) for arg in always(node).args[nc:]]
    early = cond is not None or len(tail) > len(starts)
    count = p.const_int(length_)
    if len(tail) > len(starts):
      trip = p.load(_view(tail[-1], p.const_int(0)))
      count = ProgramNode(ProgramOp.MINIMUM, (ProgramNode(ProgramOp.MAXIMUM, (trip, p.const_int(0)), dtype=dtypes.int64), count), dtype=dtypes.int64)
    name = self.names.allocate("i_loop" if isinstance(domain_of(attrs["range"]), Carried) else "it")
    it = p.var(name)
    k = p.sub(p.sub(count, p.const_int(1)), it) if attrs["reverse"] else it
    rows = [(graph.inputs[i + indexed], graph.outputs[j], offset) for i, j, offset in self.sharing.rows(node)]
    # Like a hand-written loop, every carry overwrites its own storage when the body reads no old value after writing the new one.
    carries = [(graph.inputs[j], graph.outputs[j], 0) for j in range(nc) if j not in trajectories]
    sharing = _Sharing(
      graph.stores,
      hoisted=graph.hoisted,
      updates=(*rows, *carries),
      step=(graph.inputs[nc], length_) if indexed and length_ else None,
    )
    # Independent results can read an old carry before the body overwrites it.
    late = {dest for source, dest, _ in carries if source not in sharing.updated}
    if late and not any(n.op in CONTROL for n in sharing.body):
      ordered = sorted(graph.stores, key=lambda root: buffer_of(root) in late)
      if tuple(ordered) != graph.stores:
        reordered = _Sharing(ordered, hoisted=graph.hoisted, updates=(*rows, *carries), step=sharing.step)
        if sharing.updated < reordered.updated:
          sharing = reordered
    assert all(formal in sharing.updated for formal, _, _ in rows), "a row update the enclosing scope proved is refused in the body"
    candidates = {j for j in range(nc) if graph.inputs[j] in sharing.updated}
    used = set((*sharing.hoisted, *sharing.body))
    replaced = {j for j in range(nc) if j not in trajectories and graph.inputs[j] not in used}
    in_place = candidates | replaced
    # A carry read and written only at known entries is copied back after each step, so that the C compiler keeps it in registers.
    entries = {
      j: carry_sizes[j]
      for j in range(nc)
      if j not in in_place and j not in trajectories and all(_known_entries(g, j) for g in (graph, cond) if g is not None)
    }
    enters = bool(replaced or graph.hoisted) and enters_loop(node)
    cond_reads = set() if cond is None else set(toposort(cond.stores))

    def slot(j: int, arg: RangeNode) -> ProgramNode:
      if j not in in_place and j not in entries:
        return self.scratch(arg.dtype, (length_ + 1 if j in trajectories else 2) * carry_sizes[j])
      if j in outputs:
        return outputs[j]
      if j in entries:
        return self.scratch(arg.dtype, carry_sizes[j])
      # Nothing reads this carry's last value, so when the loop is the last reader of its start, it updates the start's own storage.
      if self.sharing.last_read(node, j):
        start = self.buffer(arg)
        if start.op == ProgramOp.BUFFER and start.attrs["address_space"] == "private":
          return start
      return self.scratch(arg.dtype, carry_sizes[j])

    slots = [slot(j, arg) for j, arg in enumerate(node.args[:nc])]

    def at(j: int, t: ProgramNode) -> ProgramNode:
      if j in in_place or j in entries:
        return p.const_int(0)
      offset = p.sub(count, t) if attrs["reverse"] else t
      if j not in trajectories and t.op == ProgramOp.CONST_INT:
        return p.const_int((t.attrs["value"] % 2) * carry_sizes[j])
      return _strided_index(offset if j in trajectories else p.mod(t, p.const_int(2)), stride=carry_sizes[j])

    for j, buf in enumerate(slots):
      if enters and j in replaced and (cond is None or cond.inputs[j] not in cond_reads):
        continue
      start = at(j, p.const_int(0))
      if node.args[j] in self.sharing.initial_fills:
        fill = node.args[j].args[2]
        value = constant(fill.attrs["value"], fill.dtype)
        self.top.statements.extend(self.each(carry_sizes[j], lambda i, buf=buf, start=start: p.store(_view(buf, _strided_index(i, start)), value)))
      elif j in entries:
        first = self.buffer(node.args[j])
        self.top.statements.extend([p.store(_view(buf, p.const_int(e)), p.load(_view(first, p.const_int(e)))) for e in range(entries[j])])
      else:
        self.copy(buf, start, self.buffer(node.args[j]), 0, carry_sizes[j])
    step = self.scratch(dtypes.int64, 1) if indexed else None
    fixed = [*[_view(slots[j], at(j, p.const_int(0))) for j in range(nc)], *([] if step is None else [step])]
    fixed += [_view(buf, p.const_int(start)) for buf, start in zip(tail[: len(starts)], starts, strict=True)]
    local_start = len(self.top.statements)
    outs = [
      self.scratch(buf.dtype, size)
      if j in entries
      else _view(slots[j], at(j, p.add(it, p.const_int(1))))
      if j < nc
      else _view(outputs[j], _strided_index(k, stride=sizes[j]))
      if nc <= j and j in outputs
      else self.scratch(buf.dtype, size)
      for j, (buf, size) in enumerate(zip(graph.outputs, sizes, strict=True))
    ]
    # The body writes the other half of a slot, or a row it updates in place, under its own name. Sharing has shown that
    # no entry is read after it is written, so a value read before stays shared after the write.
    renames = {}
    for j in {j for j in range(nc) if j not in in_place and j not in entries} | {j for _, j, _ in self.sharing.rows(node)}:
      own, real = self.names.allocate(_base(outs[j])), _base(outs[j])
      renames[own] = real
      outs[j] = ProgramNode(outs[j].op, outs[j].args, {**outs[j].attrs, "buffer": own}, dtype=outs[j].dtype)
    # The prologue runs once the loop is known to take a step, which a condition decides only inside its first one.
    first = []
    if prologue := self.inline(graph, fixed, outs, sharing=sharing, hoist=True) if graph.hoisted else []:
      if enters:
        self.top.statements.extend(prologue)
      elif cond is None:
        self.top.statements.append(p.if_(ProgramNode(ProgramOp.LT, (p.const_int(0), count), dtype=dtypes.bool_), prologue))
      else:
        first.append(p.if_(ProgramNode(ProgramOp.EQ, (it, p.const_int(0)), dtype=dtypes.bool_), prologue))
    ins = [_view(slots[j], at(j, it)) for j in range(nc)]
    body = []
    if step is not None:
      body.append(p.store(_view(step, p.const_int(0)), k))
      ins.append(step)
    ins += [_view(buf, _strided_index(k, start, stride)) for buf, start, stride in zip(tail[: len(starts)], starts, strides, strict=True)]
    lanes = _has_vectors(graph) or cond is not None and _has_vectors(cond)
    if cond is not None:
      flags = [self.scratch(buf.dtype, buf.attrs["size"]) for buf in cond.outputs]
      body += self.inline(cond, ins, flags, lanes=lanes)
      body.append(p.break_if(ProgramNode(ProgramOp.NOT, (p.load(_view(flags[0], p.const_int(0))),), dtype=dtypes.bool_)))
    body += [*first, *self.inline(graph, ins, outs, sharing=sharing, lanes=lanes)]
    body += [p.store(_view(slots[j], p.const_int(e)), p.load(_view(outs[j], p.const_int(e)))) for j, size in entries.items() for e in range(size)]
    local = self.top.statements[local_start:]
    outer_uses = {name for stmt in (*local, *first) if stmt.op != ProgramOp.BUFFER for name in _touched(stmt)}
    scratch = [buf for buf in local if buf.op == ProgramOp.BUFFER and buf.attrs["address_space"] == "private" and buf.attrs["name"] not in outer_uses]
    if scratch:
      body = self.share([*scratch, *body], scoped=True, lanes=lanes, renames=renames)
      discarded = set(scratch).difference(body)
      self.top.statements[local_start:] = [s for s in local if s not in discarded]
      body = [s for s in body if s.op != ProgramOp.BUFFER]
    if renames:
      restore = Pattern(
        ProgramOp.VIEW,
        lambda n: n.attrs["buffer"] in renames,
        lambda n: ProgramNode(n.op, n.args, {**n.attrs, "buffer": renames[n.attrs["buffer"]]}, dtype=n.dtype),
      )
      memo: dict[ProgramNode, ProgramNode] = {}
      body = [rewrite(s, [restore], rebuild=rebuild_program, fixpoint=False, memo=memo) for s in body]
    rng = p.range_(name, 0, count, carried=isinstance(domain_of(attrs["range"]), Carried))
    if mapped:
      rng = ProgramNode(rng.op, rng.args, {**rng.attrs, "mapped": True}, dtype=rng.dtype)
    loop = p.for_(rng, body, exit_var=cond is not None)
    self.top.statements.append(loop)
    taken = it if cond is not None else count
    for j in range(nc):
      if j in outputs:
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
    graph = self.fresh(attrs["body"])

    ins = [_view(buf, _strided_index(it, offset, step)) for buf, offset, step in zip(inputs, attrs["starts"], attrs["strides"], strict=True)]
    outs = [
      _view(outputs[j], _strided_index(it, stride=size)) if j in outputs else self.scratch(buf.dtype, size)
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
    body = self.inline(graph, ins, outs, sharing=sharing, lanes=True, branches=False)
    local = self.top.statements[start:]
    del self.top.statements[start:]
    # A table declared in the helper is local to it, so a later store declares its own.
    for key in [key for key, buf in self.tables.items() if any(buf is s for s in local)]:
      del self.tables[key]
    rng = p.range_(name, 0, attrs["length"])
    rng = ProgramNode(rng.op, rng.args, {**rng.attrs, "mapped": True}, dtype=rng.dtype)
    self.vector(attrs["range"], rng, body, self.top.statements, local=local)

  def partial_reduce(self, node: RangeNode, scopes: list[_Scope], outputs: Sequence[dict[RangeNode, ProgramNode]]) -> list[ProgramNode]:
    start, body, r = node.args
    domain = domain_of(r)
    width = GROUP_WIDTH if r.attrs["vector_width"] == "auto" else r.attrs["vector_width"]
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
    step = p.const_int(width)
    count = fold_program(p.sub(stop, first))
    blocks = fold_program(p.div(count, step))
    end = fold_program(_strided_index(fold_program(p.mul(blocks, step)), first))
    block = self.names.allocate("r")
    statements = scopes[-1].statements
    accs = self.accumulators(start, scopes, outputs)
    identity = constant({"add": 0, "max": -float("inf"), "min": float("inf")}[kind], node.dtype)

    def terms(at: ProgramNode, into: list[ProgramNode]) -> list[ProgramNode]:
      inner = _Scope(scopes[-1].bound | {r}, into, scopes[-1].lowered.new_child({r: p.sub(at, first) if len(r.args) == 2 else at}))
      values_ = self.values_for(body, [*scopes, inner], outputs)
      if len(outputs) == 1:
        return values_
      declarations, shared = schedule_values(values_, self.scalars)
      into.extend(declarations)
      self.scheduled.update(declarations)
      return list(shared)

    def sums(positions: Sequence[ProgramNode], into: list[ProgramNode]) -> list[list[ProgramNode]]:
      """Sum the terms at each of ``positions`` over all blocks, for every output."""
      partials = [[p.var(self.names.allocate("acc"), node.dtype) for _ in accs] for _ in positions]
      into.extend(p.assign(acc.attrs["name"], identity, node.dtype, declare=True) for names in partials for acc in names)
      updates: list[ProgramNode] = []
      for at, names in zip(positions, partials, strict=True):
        terms_ = terms(at, updates)
        updates.extend(p.assign(acc.attrs["name"], combine_reduction(acc, term, kind)) for acc, term in zip(names, terms_, strict=True))
      into.append(p.for_(p.range_(block, first, end, step=width, kind=RangeKind.REDUCE), updates))
      return partials

    if len(accs) > 1:
      # One register per output. C compilers can vectorize separate scalars across the outputs instead, which transposes the operand.
      buf = self.scratch(node.dtype, len(accs) * width)
      registers = [self.names.allocate("i") for _ in range(max(1, width // GROUP_WIDTH))]
      inner: list[ProgramNode] = []
      for name, accs_ in zip(registers, sums([p.add(p.var(block), p.var(name)) for name in registers], inner), strict=True):
        inner.extend(p.store(_view(buf, p.add(p.const_int(j * width), p.var(name))), acc) for j, acc in enumerate(accs_))
      self.vector(r, p.range_(registers[0], 0, width, kind=RangeKind.GLOBAL), inner, statements, registers=registers)
      partials = [[p.load(_view(buf, p.const_int(j * width + i))) for j in range(len(accs))] for i in range(width)]
    else:
      partials = sums([_strided_index(p.var(block), i) for i in range(width)], statements)
    for lane_sums in partials:
      statements.extend(p.assign(acc.attrs["name"], combine_reduction(acc, part, kind)) for acc, part in zip(accs, lane_sums, strict=True))
    tail = self.names.allocate("r")
    remainder: list[ProgramNode] = []
    values_ = terms(p.var(tail), remainder)
    remainder.extend(p.assign(acc.attrs["name"], combine_reduction(acc, term, kind)) for acc, term in zip(accs, values_, strict=True))
    statements.append(p.for_(p.range_(tail, end, stop, kind=RangeKind.REDUCE), remainder))
    return accs

  def accumulators(self, start: RangeNode, scopes: list[_Scope], outputs: Sequence[dict[RangeNode, ProgramNode]]) -> list[ProgramNode]:
    names = [self.names.allocate("acc") for _ in outputs]
    values_ = self.values_for(start, scopes, outputs)
    scopes[-1].statements.extend(p.assign(name, value, declare=True) for name, value in zip(names, values_, strict=True))
    return [p.var(name, start.dtype) for name in names]

  def reduce(self, node: RangeNode, scopes: list[_Scope]) -> ProgramNode:
    if node.attrs["kind"] == "all" and self.branches:
      return self.every(node, scopes)
    return self.reduce_outputs(node, scopes, ({},))[0]

  def reduce_outputs(self, node: RangeNode, scopes: list[_Scope], outputs: Sequence[dict[RangeNode, ProgramNode]]) -> list[ProgramNode]:
    start, body, *loops = node.args
    kind = node.attrs["kind"]
    if all(isinstance(d := domain_of(r), Dense) and d.length == 1 for r in loops):
      terms = self.values_for(specialize(body, dict.fromkeys(loops, const(0))), scopes, outputs)
      return [combine_reduction(a, b, kind) for a, b in zip(self.values_for(start, scopes, outputs), terms, strict=True)]
    if any(r.attrs["axis_type"] == AxisType.VECTOR for r in loops):
      return self.partial_reduce(node, scopes, outputs)
    accs = self.accumulators(start, scopes, outputs)

    def update(inner: list[_Scope]) -> None:
      terms = self.values_for(body, inner, outputs)
      roots = [combine_reduction(acc, term, kind) for acc, term in zip(accs, terms, strict=True)]
      declarations, values_ = schedule_values(roots, self.scalars, lanes=any(r.attrs["axis_type"] == AxisType.VECTOR for r in inner[-1].bound))
      assignments = [_ordered_update(acc.attrs["name"], value) for acc, value in zip(accs, values_, strict=True)]
      inner[-1].statements.extend([*declarations, *assignments])
      self.scheduled.update((*declarations, *assignments))

    self.nest(loops, scopes, update)
    return accs


def _has_vectors(graph: RangeGraph) -> bool:
  return any(n.op == RangeOp.RANGE and n.attrs["axis_type"] == AxisType.VECTOR for n in toposort(graph.roots, nested_args))


def _ordered_update(name: str, value: ProgramNode) -> ProgramNode:
  assignment = p.assign(name, value)
  return ProgramNode(assignment.op, assignment.args, {**assignment.attrs, "ordered_reduction": True}, dtype=assignment.dtype)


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
    updates: Sequence[tuple[RangeNode, RangeNode, int]] = (),
    step: tuple[RangeNode, int] | None = None,
  ) -> None:
    self.step = step
    self.bindings: dict[RangeNode, tuple[RangeNode, int]] = {}
    self.groups: dict[RangeNode, set[RangeNode]] = {}
    # the operands and results of each conditional that some branch returns unchanged, by position
    self.returned: dict[str, list[tuple[int, int]]] = {}
    self.initial_fills: set[RangeNode] = set()
    self.birth: dict[RangeNode, int] = {}
    self.invocations: dict[str, int] = {}
    self.reads: dict[RangeNode, list[tuple[RangeNode, _Access]]] = defaultdict(list)
    self.writes: dict[RangeNode, list[_Access]] = defaultdict(list)
    self.copies: dict[RangeNode, tuple[RangeNode, RangeNode, int]] = {}
    self.call_inputs: dict[RangeNode, RangeNode] = {}
    # the calls that read a storage through a view `call_views` put in place of an argument copy
    self.view_reads: dict[RangeNode, list[_Access]] = {}
    self.row_updates: dict[tuple[str, int, int, int], bool] = {}

    self.hoisted = statement_order(hoisted)
    body = statement_order(stores, set(self.hoisted))
    reads = ScalarReads((*self.hoisted, *body))
    self.body = body
    order = (*self.hoisted, *self.body)
    self.regions = {a for n in order if n.op == RangeOp.SPARSE_CONTRACT for a in n.args}
    controls: set[RangeNode] = set()
    time = 0
    for node in order:
      if node in self.regions:
        continue
      if node.op == RangeOp.STORE or node.op == RangeOp.SPARSE_CONTRACT:
        time += 1
        for stmt in node.args if node.op == RangeOp.SPARSE_CONTRACT else (node,):
          # A contraction interleaves its regions inside the outer loop.
          dest, at, value, *loops = stmt.args
          if any(length(domain_of(r)) == 0 for r in loops):
            continue
          self.birth[stmt] = time
          root = buffer_of(dest)
          self.writes[root].append(_Access(time, stmt, at))
          for read in reads(stmt.args[1:]):
            source, position = read.args
            self.reads[buffer_of(source)].append((source, _Access(time, stmt, position)))
          if value.op == RangeOp.INDEX and not is_update(stmt):
            source, position = value.args
            offset = _shift(at, position)
            if offset is not None:
              self.copies[stmt] = buffer_of(source), root, offset
        self.birth[node] = time
      elif node.op in CONTROL and node.attrs["invocation"] not in self.invocations:
        time += 1
        self.invocations[node.attrs["invocation"]] = time
        controls.add(node)
        if node.op == RangeOp.CALL and node.attrs["kind"] == "cond":
          passed = ((_passthrough(graph, j), j) for j, _ in node.attrs["outputs"] for graph in node.attrs["branches"])
          self.returned[node.attrs["invocation"]] = list(dict.fromkeys((k + 1, j) for k, j in passed if k is not None))
        viewable = node.op == RangeOp.CALL and node.attrs["kind"] in {"call", "extern", "loop"}
        if (test := test_of(node)) is not None:
          for read in reads((test,)):
            self.reads[buffer_of(read.args[0])].append((read.args[0], _Access(time, node, read.args[1])))
        for j, arg in enumerate(always(node).args):
          root = buffer_of(arg)
          self.reads[root].append((arg, _Access(time, node, slot=j)))
          if viewable and arg.op == RangeOp.STORE:
            self.call_inputs[arg] = root
        for j, buf in node.attrs["outputs"]:
          self.writes[buf].append(_Access(time, node, slot=j))
    for node in (*hoisted, *stores):
      self.reads[buffer_of(node)].append((node, _Access(time + 1, node)))
    # What one of several stores into a buffer wrote stays there until the last of them.
    self.kept = {root: [(w.statement, replace(writes[-1], position=w.position)) for w in writes[:-1]] for root, writes in self.writes.items()}

    def embed(node: RangeNode, kind: str) -> bool:
      """Compute the private source of the copy ``node`` where the copy puts it, if nothing else writes there."""
      source, dest, offset = self.copies[node]
      return (
        _kind(dest) == kind
        and _kind(source) == "private"
        and all(
          other.statement is node or other.position is not None and _disjoint(other.position, offset, _size(source)) for other in self.writes[dest]
        )
        and self.bind(source, dest, offset)
      )

    for node in order:
      if node in self.copies and node not in self.regions:
        embed(node, "output")
    # What a caller wants updated in place comes next. A value computed straight into an output comes before it, because
    # updating in place would otherwise cost a copy, and private copies come after it, because they can go elsewhere.
    self.updated = {source for source, dest, offset in updates if self.bind(source, dest, offset, fixed=True)}

    roots = set((*hoisted, *stores))
    for node in order:
      if node in self.copies and node not in roots and node not in self.regions:
        source, dest, offset = self.copies[node]
        whole = offset == 0 and _size(dest) == _size(source)
        if not (whole and _kind(dest) == "private" and _kind(source) != "output" and self.bind(dest, source)):
          embed(node, "private")
      elif node in controls:
        if node.op == RangeOp.CARRIED_LOOP:
          self.loop(node, roots)
        elif node.attrs["kind"] == "cond":
          for k, j in self.returned[node.attrs["invocation"]]:
            source, output = buffer_of(node.args[k]), dict(node.attrs["outputs"])[j]
            _ = self.bind(source, output) or self.bind(output, source)

  def call_views(self, buffers: dict[str, ProgramNode]) -> dict[RangeNode, tuple[RangeNode, int]]:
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
    view_reads: dict[RangeNode, list[_Access]] = defaultdict(list)
    for copy, dest in self.call_inputs.items():
      if _kind(dest) != "private" or self.location(dest)[0] is not dest or dest in self.groups:
        continue
      writes = self.writes[dest]
      if not writes or writes[-1].statement is not copy or (window := self.copied_window(writes, dest)) is None:
        continue
      if any(w.statement in hoisted or w.statement in self.regions for w in writes):
        continue
      source, offset = window
      reads = self.reads[dest]
      if any(version is not copy or read.slot < 0 or read.statement.op != RangeOp.CALL for version, read in reads):
        continue
      source = buffer_of(source)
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
        view_reads[root].extend(read for _, read in reads)
    self.view_reads = view_reads
    return views

  def copied_window(self, writes: Sequence[_Access], dest: RangeNode) -> tuple[RangeNode, int] | None:
    """The buffer that every write of ``dest`` copies from, and where in it ``dest`` starts."""
    first, *others = {self.copies.get(w.statement) for w in writes}
    if first is None or others or is_table(first[0]):
      return None
    source, _, offset = first
    return (source, -offset) if 0 <= -offset <= _size(source) - _size(dest) else None

  def loop(self, node: RangeNode, roots: set[RangeNode]) -> None:
    attrs = node.attrs
    for arg in dict.fromkeys(node.args[: attrs["n_carry"]]):
      dest = buffer_of(arg)
      if _kind(dest) != "private" or self.location(dest)[0] is not dest:
        continue
      if arg.op != RangeOp.STORE or arg in roots:
        continue
      value = arg.args[2]
      if (
        value.op == RangeOp.CONST
        and "value" in value.attrs
        and all(version is arg and read.statement is node and 0 <= read.slot < attrs["n_carry"] for version, read in self.reads[dest])
        and all(w.statement.op == RangeOp.STORE and not is_update(w.statement) and w.statement.args[2] is value for w in self.writes[dest])
      ):
        self.initial_fills.update(w.statement for w in self.writes[dest])

    # Any carry may update in place (see `loop`), so a private initial value is computed straight into the output.
    carries = {j for j in range(attrs["n_carry"]) if j not in attrs["trajectories"]}
    for j, output in attrs["outputs"]:
      if j not in carries:
        continue
      arg = node.args[j]
      initial = buffer_of(arg)
      if arg in self.initial_fills:
        continue
      if _kind(initial) == "private":
        self.bind(initial, output)
      else:
        self.bind(output, initial)

  def last_read(self, node: RangeNode, j: int) -> bool:
    """Whether carry ``j`` of the loop ``node`` reads the storage of its private start last, so the loop may overwrite it.

    The calls given a view of the storage read it too. A start the prologue writes once is read
    again by every later run of the body, unless the loop runs in the prologue too.
    """
    root = buffer_of(node.args[j])
    if _kind(root) != "private":
      return False
    storage, _ = self.location(root)
    members = self.groups.get(storage, {storage})
    if node not in self.hoisted and any(w.statement in self.hoisted for member in members for w in self.writes[member]):
      return False
    time = self.invocations[node.attrs["invocation"]]
    reads = [read for member in members for _, read in self.reads[member]] + self.view_reads.get(storage, [])
    return all(read.time < time or read.time == time and read.statement is node and read.slot == j for read in reads)

  def birth_time(self, version: RangeNode) -> int:
    if version.op in CONTROL:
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
    readonly = _kind(right) in {"input", "constant"}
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
      for version, read in (*self.reads[reader], *self.kept.get(reader, ())):
        if not self.birth_time(version) < write.time <= read.time:
          continue
        first, last = bounds(read.position) if read.position is not None else (0, _size(reader) - 1)
        if high + end < first + start or last + start < low + end:
          continue
        if read.position is not None and write.position is not None and self.never_meet(read.position + start, write.position + end):
          continue
        if read.time != write.time:
          return False
        if stmt.op == RangeOp.STORE:
          if read.statement is stmt and _elementwise(stmt, start == end and read.position is write.position):
            continue
        elif stmt.op == RangeOp.CARRIED_LOOP and read.slot == write.slot and write.slot < stmt.attrs["n_carry"]:
          continue
        elif self.steps_apart(stmt, read, write, start - end):
          continue
        elif (read.slot, write.slot) in self.returned.get(stmt.attrs["invocation"], ()):
          continue
        return False
    return True

  def steps_apart(self, loop: RangeNode, read: _Access, write: _Access, shift: int) -> bool:
    """Whether step ``k`` of ``loop`` alone reads and writes row ``k`` of one buffer, and reads each entry before it writes it.

    ``shift`` is how far the argument's buffer starts after the result's.
    """
    if (offset := _row_offset(loop, read.slot, write.slot, shift)) is None:
      return False
    key = loop.attrs["invocation"], read.slot, write.slot, offset
    if key not in self.row_updates:
      body = loop.attrs["body"]
      formal = body.inputs[read.slot + loop.attrs["index"]]
      self.row_updates[key] = formal in _Sharing(body.stores, hoisted=body.hoisted, updates=((formal, body.outputs[write.slot], offset),)).updated
    return self.row_updates[key]

  def rows(self, loop: RangeNode) -> list[tuple[int, int, int]]:
    """The slices ``i`` of ``loop`` and the results ``j`` that update them in place, with the slice's place in the result's row."""
    found = []
    for i, arg in enumerate(loop.args[loop.attrs["n_carry"] :], loop.attrs["n_carry"]):
      storage, start = self.location(buffer_of(arg))
      for j, buf in loop.attrs["outputs"]:
        other, end = self.location(buf)
        if other is storage and (offset := _row_offset(loop, i, j, start - end)) is not None:
          found.append((i, j, offset))
    return found

  def never_meet(self, read: RangeNode, write: RangeNode) -> bool:
    """Whether ``read`` and ``write``, each over its own loops, touch different entries at every step of the enclosing loop."""
    if apart(read, write):
      return True
    k = range_(-1, Dense(1 if self.step is None else self.step[1]))
    if self.step is not None:
      read, write = (substitute(at, {index(self.step[0], 0): k}) for at in (read, write))
    if not static(read) or not static(write):
      return False
    entries = []
    for at in (read, write):
      loops = tuple(ranges(at) - {k})
      shape = tuple(int(bounds(r)[1]) + 1 for r in (k, *loops))
      if math.prod(shape) > WORK_LIMIT:
        return False
      entries.append(tabulate((at,), (k, *loops), shape)[0].reshape(shape[0], -1))
    span = max(max(e.max(initial=0) for e in entries) + 1, 1)
    reads, writes = (e + np.arange(len(e))[:, None] * span for e in entries)
    return all(e.min(initial=0) >= 0 for e in entries) and not np.isin(reads, writes).any()


def _tree(stmt: RangeNode) -> list[RangeNode]:
  """The scalar nodes a store's position and value are made of, through its reductions."""
  return toposort(stmt.args[1:3], lambda n: () if n.op in STATEMENTS else n.args)


def _elementwise(stmt: RangeNode, same_position: bool) -> bool:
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


def _known_entries(graph: RangeGraph, j: int) -> bool:
  """Whether ``graph`` reads carry ``j`` and writes its next value only at entries fixed at compile time."""
  formal, out = graph.inputs[j], graph.outputs[j] if len(graph.outputs) == len(graph.inputs) or j < len(graph.outputs) else None
  for n in toposort(graph.roots):
    if formal in n.args and not (n.op == RangeOp.INDEX and is_const(n.args[1])):
      return False
    if n.op == RangeOp.STORE and buffer_of(n) is out and not (is_const(n.args[1]) and len(n.args) == 3):
      return False
  return True


def _row_offset(loop: RangeNode, i: int, j: int, shift: int) -> int | None:
  """Where slice ``i`` starts in row ``k`` of result ``j`` at every step ``k``, when it lies inside that row."""
  attrs = loop.attrs
  if attrs["kind"] != "loop":
    return None
  at = i - attrs["n_carry"]
  if not 0 <= at < len(attrs["starts"]) or not attrs["n_carry"] <= j < attrs["count_output"]:
    return None
  offset, row = shift + attrs["starts"][at], attrs["sizes"][j]
  size = attrs["body"].inputs[i + attrs["index"]].attrs["size"]
  return offset if attrs["strides"][at] == row and 0 <= offset <= row - size else None


def _kind(root: RangeNode) -> str:
  return "constant" if is_table(root) else root.attrs["kind"]


def _size(node: RangeNode) -> int:
  return len(values(node)) if is_table(node) else buffer_of(node).attrs["size"]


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


def _shift(a: RangeNode, b: RangeNode) -> int | None:
  """The constant ``c`` with ``a == b + c``."""
  (left, i), (right, j) = linear(a), linear(b)
  return i - j if left == right else None


def _disjoint(position: RangeNode, start: int, size: int) -> bool:
  low, high = bounds(position)
  return high < start or low >= start + size


def _integer(value: ProgramNode | int) -> ProgramNode:
  return p.const_int(value) if isinstance(value, int) else value


def _strided_index(index: ProgramNode, start: ProgramNode | int = 0, stride: int = 1) -> ProgramNode:
  if stride == 0 or index is _INDEX_ZERO:
    return _integer(start)
  if stride != 1:
    index = p.mul(index, p.const_int(stride))
  return index if start == 0 or start is _INDEX_ZERO else p.add(_integer(start), index)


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
  """Combine two reduction operands. An extremum propagates NaN."""
  return ProgramNode(REDUCTIONS[kind], (a, b), dtype=a.dtype)
