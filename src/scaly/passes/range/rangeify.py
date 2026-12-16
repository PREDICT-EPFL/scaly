"""Range propagation: a normalized function's expressions become Range IR stores.

Each output asks for its expression at fresh output ranges. Walking the graph from the outputs, a
node whose consumers all ask for it at the same coordinates is computed inside them. Nontrivial
work read under additional loop axes, at different coordinates, or at coordinates known only at
run time is staged on its demanded domain and its consumers index the store. An op's rule turns
the coordinates it is asked at into its operands' coordinates: movement and gathers transform
them, reductions and products add ``REDUCE`` ranges, and a static scatter read at static
coordinates is pulled back to its sources, so no buffer of the scatter's size exists.

Coordinates are one integer node per axis of a dense value. A sparse value is asked at its batch
axes and a canonical stored slot. Its rule sees the matching dense coordinates, and a sparse
operand's dense coordinates are looked up among its stored entries, with a mask for absent ones,
so the stored order an output declares travels back to the inputs.
"""

from __future__ import annotations

import itertools
import math
from functools import cache
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from ...ad.rules import ELEMENTWISE
from ...function.concrete import ConcreteFunction
from ...function.digest import expr_digest
from ...function.extern import _Extern
from ...function.spec import flat_spec
from ...ir.expr import OP_INFO, Expr, ExprOp, callees_of, invocation_key, is_map, topo
from ...ir.layout import DenseLayout, SparseLayout, sparse_layout
from ...ir.program import ProgramOp
from ...ir.range import (
  AxisType,
  Carried,
  Compressed,
  Dense,
  Mapped,
  RangeDomain,
  RangeGraph,
  RangeNode,
  RangeOp,
  SparseSlot,
  alu,
  const,
  domain_of,
  identity,
  index,
  length,
  param,
  range_,
  reduce,
  store,
  table,
  toposort,
)
from ...ir.support import Support, index_entries, mapped_support_groups, reduce_entries, specialize_support, support_indices
from ...ir.types import dtypes, stored_indices
from .functions import LoweringError, _normalize_function
from .in_place import carry_chains
from .index_map import affine, fan_in, periodic, runs
from .contract import sparse_product, runtime_scatter
from .symbolic import (
  affine_box,
  bounds,
  box_of,
  box_position,
  combine,
  flat,
  from_box,
  is_const,
  distinct,
  is_table,
  linear,
  ranges,
  reads_table,
  replace_ranges,
  simplify,
  static,
  store_base,
  tabulate,
  unflat,
  values,
)

type Graphs = dict[tuple[tuple, str | tuple[Expr, ...], tuple[Support, ...] | None, frozenset[int] | None, frozenset[Expr]], RangeGraph]
type Coords = tuple[RangeNode, ...]
type Reader = Callable[[Coords], RangeNode]
type Reads = list[tuple[Expr, Coords | None]]
type Build = Callable[[list], RangeNode]
WHOLE = None
"""Coordinates known only at run time: the operand is staged whole and read through a ``Reader``."""
_TABULATE_LIMIT = 1 << 24
_MAX_COUNTS = 8
"""A sum splits by its term count only when at most this many counts occur, none above it."""
_MIN_RUN = 4
"""A loop splits into affine pieces only when they average at least this many points."""
_MAX_INDEXED_ARITHMETIC = 2
"""A table-driven output assembly can afford a sign change and a diagonal addition."""
_EXPENSIVE = frozenset(row.program for row in ELEMENTWISE.values() if row.expensive) | {RangeOp.REDUCE, ProgramOp.DIV}
_VIEWS = frozenset({ExprOp.RESHAPE, ExprOp.TRANSPOSE, ExprOp.SLICE, ExprOp.CONCAT, ExprOp.STACK, ExprOp.PACK, ExprOp.VALUES})
_SELECTING = frozenset({ExprOp.CONCAT, ExprOp.STACK})
"""Views that choose a source at each coordinate, so each read costs a select."""
_ATOMS = frozenset({ProgramOp.DIV, ProgramOp.MOD, ProgramOp.LT, ProgramOp.LE, ProgramOp.EQ, ProgramOp.NE})
_CONTROL = frozenset({ExprOp.CALL, ExprOp.EXTERN, ExprOp.COND, ExprOp.PRINT, ExprOp.LOOP})
_ASSOCIATIVE = {ProgramOp.ADD: "add", ProgramOp.SUB: "sub", ProgramOp.MAXIMUM: "max", ProgramOp.MINIMUM: "min"}


class _CannotTabulate(LoweringError):
  pass


@dataclass(frozen=True, slots=True)
class _Plan:
  reads: Reads
  build: Build


@dataclass(frozen=True, slots=True)
class _Pullback:
  """A static scatter read at static targets: the source position read, how sources combine, and
  whether any lands, over the box of the targets' free ranges."""

  position: RangeNode
  contribution: Callable[[RangeNode, RangeNode | None], RangeNode]
  """The sources' value read at ``position``, combined into a start value, or alone without one."""
  hit: RangeNode
  free: tuple[RangeNode, ...]
  targets: np.ndarray


def _interval(cond: RangeNode, loops: Sequence[RangeNode]) -> tuple[RangeNode, RangeNode, bool | None] | None:
  """The loop ``r`` that ``cond`` bounds, a bound ``cut`` affine in the loops outside it, and where ``cond`` holds.

  ``cond`` is a conjunction of ``<``, ``<=`` and ``==`` between affine sums of loops. It holds for
  ``r < cut`` when the last value is True, for ``r >= cut`` when False, and only at ``r == cut`` when None.
  """
  atoms, pending = [], [cond]
  while pending:
    c = pending.pop()
    if c.op == ProgramOp.AND:
      pending.extend(c.args)
    elif c.op in (ProgramOp.LT, ProgramOp.LE, ProgramOp.EQ) and c.args[0].dtype.is_integer:
      atoms.append(c)
    else:
      return None
  r, lower, upper = None, set(), set()
  for atom in atoms:
    terms, offset = linear(atom.args[1] - atom.args[0])
    if not terms or not set(terms) <= set(loops):
      return None
    inner = max(terms, key=list(loops).index)
    if r not in (None, inner) or abs(terms[inner]) != 1:
      return None
    # The atom holds when sign * r + rest is positive (<), non-negative (<=) or zero (==).
    r, sign = inner, terms.pop(inner)
    rest = tuple(sorted(terms.items(), key=lambda t: list(loops).index(t[0]))), offset
    negated = tuple((t, -k) for t, k in rest[0]), -offset
    if atom.op == ProgramOp.EQ:
      point = rest if sign == -1 else negated
      lower.add(point)
      upper.add((point[0], point[1] + 1))
    elif sign == 1:
      lower.add((negated[0], negated[1] + (atom.op == ProgramOp.LT)))
    else:
      upper.add((rest[0], rest[1] + (atom.op == ProgramOp.LE)))
  if r is None or not isinstance(domain := domain_of(r), Dense) or len(lower) > 1 or len(upper) > 1:
    return None
  below, top = (None, domain.length - 1) if lower and upper else (not lower, domain.length)
  terms, offset = next(iter(lower or upper))
  if below is None and upper != {(terms, offset + 1)}:
    return None
  cut = combine(dict(terms), offset)
  if not 0 <= bounds(cut)[0] <= bounds(cut)[1] <= top:
    return None
  return r, cut, below


def _puller(child: _Rangeify, readers: dict[Expr, Reader]) -> Callable[[Expr, Coords], RangeNode]:
  """Evaluate a loop body's values at coordinates, its inputs read through ``readers``."""
  memo: dict[tuple[Expr, Coords], RangeNode] = {}

  def pull(expr: Expr, coords: Coords) -> RangeNode:
    key = expr, coords
    if key not in memo:
      if expr.op == ExprOp.INPUT:
        value = readers[expr](coords)
      elif expr.op == ExprOp.CONST:
        value = child.read(expr, coords)
      else:
        plan = child.plan(expr, coords)
        value = plan.build([(lambda coords, arg=arg: pull(arg, coords)) if c is None else pull(arg, c) for arg, c in plan.reads])
      memo[key] = value
    return memo[key]

  return pull


def rangeify(
  fun: ConcreteFunction,
  inputs: Sequence[str],
  outputs: Sequence[str],
  private: Callable[[], str],
  *,
  symbols: dict[ConcreteFunction, str],
  residuals: frozenset[ConcreteFunction],
  scalarize: bool,
  argument_support: tuple[Support, ...] | None,
  specialize: Callable[[ConcreteFunction, tuple[Support, ...]], str],
  graphs: Graphs,
  normalize: Callable[[ConcreteFunction], ConcreteFunction],
) -> RangeGraph:
  """The store writing each output of ``fun``; every other store precedes them through their reads."""
  return _Rangeify(
    fun,
    inputs,
    private,
    symbols,
    residuals,
    scalarize=scalarize,
    argument_support=argument_support,
    specialize=specialize,
    graphs=graphs,
    normalize=normalize,
  ).run(outputs)


class _Rangeify:
  def __init__(
    self,
    fun: ConcreteFunction,
    inputs: Sequence[str],
    private: Callable[[], str],
    symbols: dict[ConcreteFunction, str],
    residuals: frozenset[ConcreteFunction],
    *,
    normalize: Callable[[ConcreteFunction], ConcreteFunction] | None = None,
    scalarize: bool = True,
    argument_support: tuple[Support, ...] | None = None,
    specialize: Callable[[ConcreteFunction, tuple[Support, ...]], str] | None = None,
    graphs: Graphs | None = None,
    varying: frozenset[int] | None = None,
    links: frozenset[Expr] = frozenset(),
  ) -> None:
    self.private = private
    self.normalize = normalize or cache(lambda fn: _normalize_function(fn, residuals=fn in residuals))
    self.varying = varying
    # The scatters and inner loops of in-place carry chains, which may update their operand's buffer.
    self.links = links
    self.fun = self.share(fun)
    self.graphs = {} if graphs is None else graphs
    self.scalarize = (
      scalarize
      and fun._effective_lowering not in {"block", "opaque"}
      and (fun._effective_lowering == "scalar" or sum(n.type.storage_size for n in fun.nodes if n.op in ELEMENTWISE) <= 4096)
    )
    self.symbols, self.residuals = symbols, residuals
    self.specialize = specialize
    self.support_of = (lambda node: node.support) if argument_support is None else specialize_support(self.fun, argument_support, OP_INFO, is_map)
    self.specialized = argument_support is not None and any(
      support is not None and len(support) < formal.type.storage_size for formal, support in zip(fun.inputs, argument_support, strict=True)
    )
    self.memo: dict[RangeNode, RangeNode] = {}
    self.ranges = 0
    self.params = {
      expr: (param(name, max(expr.type.storage_size, 1), expr.type.dtype, "input"), layout)
      for name, expr, layout in zip(inputs, fun.inputs, fun.input_spec.layouts, strict=True)
    }
    self.plans: dict[Expr, dict[Coords, _Plan]] = {}
    self.staged: dict[Expr, RangeNode | None] = {}
    self.held: dict[Expr, tuple[RangeNode, np.ndarray]] = {}
    self.boxes: dict[Expr, tuple[tuple[int, ...], tuple[int, ...]]] = {}
    self.values: dict[tuple[Expr, Coords], RangeNode] = {}
    self.bound: dict[Expr, RangeNode] = {}
    self.invocations: dict[tuple, dict[int, RangeNode]] = {}
    self.call_layouts: dict[Expr, object] = {}
    self.materialized: dict[tuple[Expr, object], RangeNode] = {}
    self.lookups: dict[tuple, tuple[RangeNode, RangeNode | None]] = {}
    self.used: dict[tuple, list[Expr]] = {}
    self.effects: dict[ConcreteFunction | _Extern, bool] = {}
    for node in self.fun.nodes:
      if node.op in _CONTROL:
        self.used.setdefault(invocation_key(node), []).append(node)

  def run(self, names: Sequence[str], exprs: Sequence[Expr] | None = None, layouts: Sequence[object] | None = None) -> RangeGraph:
    hoisted = self.hoist() if exprs is None and self.varying is not None else ()
    exprs = self.fun.outputs if exprs is None else exprs
    layouts = self.fun.output_spec.layouts if layouts is None else layouts
    requests: dict[Expr, list[Coords | None]] = {}
    enclosing: dict[tuple[Expr, Coords | None], frozenset[RangeNode]] = {}
    gathered: set[Expr] = set()
    joined: set[Expr] = set()
    outputs = set(exprs)

    def ask(node: Expr, coords: Coords | None, axes: frozenset[RangeNode]) -> None:
      requests.setdefault(node, []).append(coords)
      enclosing[node, coords] = enclosing.get((node, coords), frozenset()) | axes

    writes = []
    previous = None
    for name, expr, layout in zip(names, exprs, layouts, strict=True):
      domain = expr.shape, expr.type.pattern, layout
      # Adjacent outputs with the same traversal can share a producer at identical coordinates.
      if domain != previous:
        ranges_, coords, position = self.output_domain(expr, layout)
        previous = domain
      ask(expr, coords, frozenset(ranges_))
      writes.append((param(name, max(expr.type.storage_size, 1), expr.type.dtype, "output"), position, expr, coords, ranges_))
    order = topo(exprs)
    for node in reversed(order):
      asked = list(dict.fromkeys(requests.get(node, ())))
      if not asked or node in self.bound or node.op in (ExprOp.INPUT, ExprOp.CONST):
        continue
      if node.op in _CONTROL and not self.nest_body(node):
        self.staged[node] = None
        for arg in node.args:
          ask(arg, WHOLE, frozenset())
        continue
      # A view costs nothing to recompute, so each request plans it afresh rather than staging it.
      # Work read again under loop axes its coordinates do not use is staged unless it is index
      # arithmetic or one cheap operation on leaves. A segment's run of sources is read once, but a
      # selecting view read through one stays staged: inline, each entry would pick its source by table.
      used = (lambda c: frozenset().union(*map(ranges, c))) if node.op in _SELECTING else _used
      multiplied = any(any(length(domain_of(r)) not in (0, 1) for r in enclosing[node, c] - used(c)) for c in asked if c is not None)
      repeated = multiplied and not _reindexes(node) and not self.trivial(node)
      shared_output = len(requests[node]) > 1 and (not node.shape or node in outputs)
      # A scan computed as a nest keeps the buffer a control result has.
      stage = WHOLE in asked or (len(asked) > 1 or shared_output) and not _is_view(node) or repeated or node.op in _CONTROL
      # The measured cutoffs for an indirect producer loop are 10% for matrix products and 5%
      # for stored elementwise vectors. A join can also stage a part to keep its loop contiguous.
      ratio = 0
      gathered_read = node in gathered
      if gathered_read:
        if node.op == ExprOp.MATMUL and len(node.args) == 2 and all(len(a.shape) == 2 and a.type.pattern is None for a in node.args):
          ratio = 10
        elif len(node.shape) == 1 and node.op in ELEMENTWISE and (stage or node in joined) and not _terms(node):
          ratio = 20
      if (stage or ratio) and (demand := self.demand(node, asked, stage, ratio, gathered_read)) is not None:
        asked, self.staged[node] = [demand], None
      self.plans[node] = {coords: self.plan(node, coords) for coords in asked if coords is not None}
      for coords, plan in self.plans[node].items():
        axes = frozenset().union(*map(ranges, coords)) if node in self.staged else enclosing[node, coords]
        if node.op in _SELECTING:
          joined.update(arg for arg, _ in plan.reads)
        if _is_view(node) and (node.op == ExprOp.GATHER or node in gathered):
          gathered.update(arg for arg, _ in plan.reads)
        for arg, c in plan.reads:
          ask(arg, c, axes | (frozenset().union(*map(ranges, c)) if c is not None else frozenset()))
    for node in order:
      if node.op in _CONTROL and node in self.staged and not self.nest_body(node):
        self.control(node)
        continue
      for coords, plan in self.plans.get(node, {}).items():
        value = plan.build([self.reader(arg) if c is WHOLE else self.read(arg, c) for arg, c in plan.reads])
        if node in self.staged:
          q, held = self.held.get(node, (None, None))
          size = len(held) if held is not None else math.prod(self.boxes[node][1]) if node in self.boxes else node.type.storage_size
          dest = param(self.private(), max(size, 1), node.type.dtype, "private")
          loops = tuple(sorted(frozenset().union(*map(ranges, coords)), key=lambda r: r.attrs["id"])) if q is None else (q,)
          at = self.staged_position(node, coords) if q is None else q
          self.staged[node] = self.split(store(dest, at, value, loops))
        else:
          self.values[node, coords] = value
    roots = [self.split(store(dest, position, self.read(expr, coords), ranges_)) for dest, position, expr, coords, ranges_ in writes]
    return RangeGraph(
      tuple(buf for buf, _ in self.params.values()),
      tuple(dest for dest, *_ in writes),
      tuple(roots),
      hoisted,
      lowering=self.fun._effective_lowering,
      sparse=any(e.type.pattern is not None for e in (*exprs, *self.fun.inputs)),
    )

  def trivial(self, node: Expr) -> bool:
    row = ELEMENTWISE.get(node.op)
    if row is None or row.expensive or row.program in (ProgramOp.DIV, ProgramOp.SELECT):
      return False

    def leaf(a: Expr) -> bool:
      return a in self.bound or a.op in (ExprOp.INPUT, ExprOp.CONST) or _reindexes(a) and all(leaf(b) for b in a.args)

    return all(leaf(a) for a in node.args)

  def layout_position(self, node: Expr, coords: Coords, layout: object) -> RangeNode:
    if node.type.pattern is None:
      return _dense_position(coords, node.shape, layout)
    assert isinstance(layout, SparseLayout)
    return flat(coords[:-1], node.shape[:-2]) * node.type.pattern.nnz + index(table(np.asarray(layout.inverse_permutation)), coords[-1])

  def materialize(self, node: Expr, layout: object = None) -> RangeNode:
    canonical = _canonical_layout(node)
    layout = canonical if layout is None else layout
    if node.op == ExprOp.INPUT:
      buf, order = self.params[node]
      if _same_order(order, layout):
        return buf
    elif node.op in _CONTROL and (result := self.staged.get(node)) is not None:
      if _same_order(self.call_layouts.get(node, canonical), layout):
        return result
    key = node, layout
    if key not in self.materialized:
      loops, coords, position = self.output_domain(node, layout)
      dest = param(self.private(), max(node.type.storage_size, 1), node.type.dtype, "private")
      self.materialized[key] = self.split(store(dest, position, self.read(node, coords), loops))
    return self.materialized[key]

  def nested(
    self,
    fun: ConcreteFunction,
    varying: set[int] | None = None,
    argument_support: tuple[Support, ...] | None = None,
    links: frozenset[Expr] = frozenset(),
  ) -> RangeGraph:
    normalized = self.normalize(fun)
    # Callees built separately can have identical bodies, so the graph is keyed by the body rather
    # than the function, and a loop or call in the body by what its callee holds: tracing a function
    # again makes new callees with the same bodies. Of an input the body does not read, only its
    # buffer and hint reach the graph.
    used = set(normalized.nodes)
    inputs = tuple(e if e in used else (e.type.shape, e.type.dtype, e.type.pattern, e.lowering) for e in normalized.inputs)
    body = expr_digest(normalized.outputs) or normalized.outputs
    key = inputs, body, argument_support, None if varying is None else frozenset(varying), links
    if key not in self.graphs:
      child = _Rangeify(
        normalized,
        [self.private() for _ in normalized.inputs],
        self.private,
        self.symbols,
        self.residuals,
        normalize=self.normalize,
        argument_support=argument_support,
        specialize=self.specialize,
        graphs=self.graphs,
        varying=key[3],
        links=links,
      )
      child.params = {expr: (buf, _canonical_layout(expr)) for expr, (buf, _) in child.params.items()}
      self.graphs[key] = child.run([self.private() for _ in normalized.outputs], layouts=[_canonical_layout(e) for e in normalized.outputs])
    return self.graphs[key]

  def hoist(self) -> tuple[RangeNode, ...]:
    assert self.varying is not None
    varying_inputs = {self.fun.inputs[i] for i in self.varying}
    dependent: dict[Expr, bool] = {}
    effect: dict[Expr, bool] = {}
    for expr in self.fun.nodes:
      dependent[expr] = expr in varying_inputs or any(dependent[a] for a in expr.args)
      effect[expr] = self.effectful(expr) or any(effect[a] for a in expr.args)
    invariants: list[Expr] = []
    seen: set[Expr] = set()

    def invariant(expr: Expr) -> None:
      if expr in seen or dependent[expr] or effect[expr] or expr.op in (ExprOp.INPUT, ExprOp.CONST):
        return
      seen.add(expr)
      if _reindexes(expr):
        for arg in expr.args:
          invariant(arg)
      else:
        invariants.append(expr)

    for expr in self.fun.nodes:
      if dependent[expr]:
        for arg in expr.args:
          invariant(arg)
    for expr in self.fun.outputs:
      invariant(expr)
    if not invariants:
      return ()
    prologue = self.run([self.private() for _ in invariants], invariants, [_canonical_layout(e) for e in invariants])
    self.bound = dict(zip(invariants, prologue.stores, strict=True))
    self.plans.clear()
    self.staged.clear()
    self.held.clear()
    self.boxes.clear()
    self.values.clear()
    self.materialized.clear()
    return prologue.stores

  def share(self, fun: ConcreteFunction) -> ConcreteFunction:
    """``fun`` with mapped loops over the same arguments merged into one loop when their bodies share work.

    Forward-mode seed groups map one stage's derivative body per group over the same windows.
    Interning makes the bodies' common primal nodes identical, so the merged body computes them once.
    A body with calls or loops runs its stages one at a time, so it is left alone: merging it would
    take vector lanes from a sibling that had them. Other bodies the scheduler keeps scalar, such as
    one with a max reduction or a wide stage store, are still merged and can cost a sibling its lanes.
    """
    groups: dict[tuple, dict[ConcreteFunction, list[Expr]]] = {}
    for e in fun.nodes:
      if not is_map(e):
        continue
      callee = e.attrs["callee"]
      if not any(n.op in _CONTROL for n in self.normalize(callee).nodes):
        op, _, args, attrs = invocation_key(e)
        key = op, args, attrs, e.lowering, callee._effective_lowering, tuple(map(id, callee.inputs))
        groups.setdefault(key, {}).setdefault(callee, []).append(e)
    loops: dict[Expr, tuple[ConcreteFunction, int]] = {}
    for users in groups.values():
      bodies = {c: self.normalize(c) for c in users}
      parts: list[tuple[list[ConcreteFunction], set[Expr]]] = []
      for c in users:
        members, work = [c], {n for n in bodies[c].nodes if n.op not in (ExprOp.INPUT, ExprOp.CONST) and not _reindexes(n)}
        for part in [p for p in parts if p[1] & work]:
          parts.remove(part)
          members, work = part[0] + members, part[1] | work
        parts.append((members, work))
      for members, _ in parts:
        if len(members) < 2:
          continue
        outputs = tuple(o for c in members for o in bodies[c].outputs)
        merged = bodies[members[0]]._replace(
          outputs=outputs,
          output_spec=flat_spec(
            tuple(f"{k}:{name}" for k, c in enumerate(members) for name in bodies[c].output_names),
            tuple(o.type for o in outputs),
            layouts=tuple(layout for c in members for layout in bodies[c].output_spec.layouts),
          ),
          output_coloring_widths=(None,) * len(outputs),
        )
        offset = 0
        for c in members:
          loops.update((e, (merged, offset)) for e in users[c])
          offset += len(bodies[c].outputs)
    if not loops:
      return fun
    # Rebuilt in order, so a loop's arguments and the links see every other replacement.
    rebuilt: dict[Expr, Expr] = {}
    for e in topo(fun.outputs):
      args = tuple(rebuilt[a] for a in e.args)
      if e in loops:
        merged, offset = loops[e]
        rebuilt[e] = Expr(e.op, args, e.type, attrs={**e.attrs, "callee": merged, "output": offset + e.attrs["output"]}, lowering=e.lowering)
      else:
        rebuilt[e] = e if args == e.args else Expr(e.op, args, e.type, e.name, e.value, dict(e.attrs), e.lowering)
    self.links = frozenset(rebuilt.get(link, link) for link in self.links)
    return fun._replace(outputs=tuple(rebuilt[o] for o in fun.outputs))

  def effectful(self, node: Expr) -> bool:
    if node.op in (ExprOp.PRINT, ExprOp.EXTERN):
      return True
    for callee in callees_of(node):
      if callee not in self.effects:
        self.effects[callee] = any(self.effectful(e) for e in callee.nodes)
      if self.effects[callee]:
        return True
    return False

  def control(self, node: Expr) -> None:
    key = invocation_key(node)
    if key not in self.invocations:
      siblings = self.used[key]
      used = {int(s.attrs.get("output", 0)): s for s in siblings}
      attrs: dict = {"invocation": self.private(), "kind": node.op.value}
      hints = {s.lowering for s in siblings}
      attrs["lowering"] = next((h for h in ("opaque", "block", "scalar") if h in hints), "auto")
      op = RangeOp.CALL
      promoted: dict[int, RangeNode] = {}
      layouts: Sequence[object] = ()
      if node.op == ExprOp.PRINT:
        args = tuple(self.materialize(a) for a in node.args)
        attrs.update(format=node.attrs["format"], shapes=tuple(a.shape for a in node.args))
        results = (node.args[0],)
      elif node.op == ExprOp.COND:
        args = tuple(self.materialize(a) for a in node.args)
        branches = node.attrs["branches"]
        arguments = tuple(self.support_of(a) for a in node.args[1:])
        attrs["branches"] = tuple(self.nested(branch, argument_support=arguments) for branch in branches)
        attrs["branch_symbols"] = tuple(self.symbols[branch] for branch in branches)
        results = branches[0].outputs
        layouts = tuple(_canonical_layout(r) for r in results)
      elif node.op == ExprOp.LOOP:
        promoted = self.promote(node, used)
        if len(promoted) == len(used):
          self.invocations[key] = promoted
          for sibling in siblings:
            self.staged[sibling] = promoted[int(sibling.attrs["output"])]
          return
        args = tuple(self.materialize(a) for a in node.args)
        callee = node.attrs["callee"]
        n_carry, indexed = node.attrs["n_carry"], node.attrs["index"]
        count_output = len(callee.results)
        trajectories = {j for j in range(n_carry) if count_output + 1 + j in used}
        normalized = self.normalize(callee)

        def chains(loop: Expr, excluded: set[int]) -> dict[int, tuple[Expr, ...] | str]:
          fn = self.normalize(loop.attrs["callee"])

          def inner(body_loop: Expr, excluded_carries: set[int]) -> frozenset[int]:
            return frozenset(k for k, c in chains(body_loop, excluded_carries).items() if not isinstance(c, str))

          return carry_chains(fn, loop, excluded, inner)

        proved = chains(node, trajectories) if n_carry else {}
        for j in node.attrs["in_place"]:
          if isinstance(proved[j], str):
            raise LoweringError(f"cannot prove in_place carry {callee.input_names[j]!r} of {callee.name!r} because {proved[j]}")
        proven = {j: chain for j, chain in proved.items() if not isinstance(chain, str)}
        in_place = tuple(sorted(proven))
        links = frozenset(link for chain in proven.values() for link in chain)
        varying = set(range(n_carry + indexed)) | {n_carry + indexed + k for k, stride in enumerate(node.attrs["strides"]) if stride}
        mapped = all(is_map(s) for s in siblings)
        arguments = None
        if mapped:
          groups = mapped_support_groups(node, self.support_of)
          arguments = (
            tuple(None if any(s is None for s in supports) else frozenset().union(*supports) for supports in zip(*groups, strict=True))
            if groups
            else None
          )
        attrs.update({k: node.attrs[k] for k in ("n_carry", "length", "starts", "strides", "index", "reverse")})
        attrs.update(
          body=self.nested(callee, varying, arguments, links), cond=None if node.attrs["cond"] is None else self.nested(node.attrs["cond"])
        )
        if in_place:
          attrs["in_place"] = in_place
          taken = tuple(sorted(int(s.attrs["output"]) for s in siblings if s in self.links))
          if taken:
            attrs["takes_initial"] = taken
        attrs["range"] = self.range(
          Mapped(node.attrs["length"])
          if mapped
          else Carried(node.attrs["length"], len(args) > n_carry + len(node.attrs["starts"]), node.attrs["cond"] is not None),
          axis_type=AxisType.LOOP if mapped else AxisType.CARRIED,
        )
        attrs["count_output"] = count_output
        attrs["trajectories"] = tuple(sorted(trajectories))
        attrs["sizes"] = tuple(r.type.storage_size for r in normalized.outputs)
        attrs["carry_sizes"] = tuple(a.type.storage_size for a in callee.inputs[:n_carry])
        op = RangeOp.CALL if mapped else RangeOp.CARRIED_LOOP
      else:
        callee = node.attrs["callee"]
        args = tuple(self.materialize(a, layout) for a, layout in zip(node.args, callee.input_spec.layouts, strict=True))
        results = callee.results if callee in self.residuals else callee.outputs
        layouts = (*callee.output_spec.layouts, *(_canonical_layout(r) for r in results[len(callee.outputs) :]))
        attrs["callee"] = self.symbols[callee]
        if node.op == ExprOp.CALL:
          if self.specialize is not None:
            attrs["callee"] = self.specialize(callee, tuple(self.support_of(a) for a in node.args))
          if not self.effectful(node):
            attrs["pure"] = True
      slots = used.items() if node.op == ExprOp.LOOP else enumerate(results)
      buffers = {i: param(self.private(), max(r.type.storage_size, 1), r.type.dtype, "private") for i, r in slots}
      attrs["outputs"] = tuple(buffers.items())
      self.invocations[key] = {
        i: RangeNode(op, args, {**attrs, "output": i, "size": buf.attrs["size"]}, dtype=buf.dtype) for i, buf in buffers.items()
      }
      self.invocations[key].update(promoted)
      if layouts:
        self.call_layouts.update((sibling, layouts[int(sibling.attrs.get("output", 0))]) for sibling in siblings)
    for sibling in self.used[key]:
      self.staged[sibling] = self.invocations[key][int(sibling.attrs.get("output", 0))]

  def promote(self, node: Expr, used: dict[int, Expr]) -> dict[int, RangeNode]:
    nc = node.attrs["n_carry"]
    if not nc or node.attrs["cond"] is not None or node.attrs["in_place"]:
      return {}
    fun = self.normalize(node.attrs["callee"])
    if any(e.op in _CONTROL for e in fun.nodes):
      return {}
    carries = set(fun.inputs[:nc])
    dependent: dict[Expr, bool] = {}
    for e in fun.nodes:
      dependent[e] = e in carries or any(dependent[a] for a in e.args)
    out = {}
    for j, sibling in used.items():
      if j >= nc or len(node.attrs["callee"].results) + 1 + j in used:
        continue
      update, carry = fun.outputs[j], fun.inputs[j]
      if update.op not in ELEMENTWISE or (operation := ELEMENTWISE[update.op].program) not in _ASSOCIATIVE:
        continue
      if update.args[0] is carry:
        term = update.args[1]
      elif operation == ProgramOp.ADD and update.args[1] is carry:
        term = update.args[0]
      else:
        continue
      if dependent[term] or sum(a is carry for e in fun.nodes for a in e.args) != 1 or any(e is carry for e in fun.outputs):
        continue
      args = tuple(self.materialize(a) for a in node.args)
      starts, strides, length_ = node.attrs["starts"], node.attrs["strides"], node.attrs["length"]
      r = self.range(Dense(length_), axis_type=AxisType.REDUCE)
      stop = None
      if len(args) > nc + len(starts):
        trip = index(args[-1], 0)
        stop = alu(ProgramOp.MINIMUM, alu(ProgramOp.MAXIMUM, trip, const(0)), const(length_))
        r = self.range(Carried(length_, trip=True), stop, axis_type=AxisType.REDUCE)
      k = (const(length_) if stop is None else stop) - 1 - r if node.attrs["reverse"] else r
      child = self.child(fun)
      readers: dict[Expr, Reader] = {}
      for c, arg in zip(fun.inputs[:nc], args[:nc], strict=True):
        readers[c] = lambda coords, c=c, arg=arg: index(arg, child.position(c, coords))
      if node.attrs["index"]:
        readers[fun.inputs[nc]] = lambda coords: k
      for formal, arg, start, stride in zip(fun.inputs[nc + node.attrs["index"] :], args[nc : nc + len(starts)], starts, strides, strict=True):
        readers[formal] = lambda coords, formal=formal, arg=arg, start=start, stride=stride: index(
          arg, const(start) + k * stride + child.position(formal, coords)
        )
      pull = _puller(child, readers)
      loops, coords, position = self.output_domain(sibling, _canonical_layout(sibling))
      child.ranges = self.ranges
      reads, build = child.sparse_operands([(term, _broadcast(child.densify(sibling, coords), sibling.shape, term.shape))], _first)
      value = build([pull(arg, c) for arg, c in reads if c is not WHOLE])
      self.ranges = child.ranges
      # A term's own stores cannot capture the reduction range.
      if any(e.op == RangeOp.STORE and e not in args for e in toposort((value,), lambda e: () if e in args else e.args)):
        continue
      kind = _ASSOCIATIVE[operation]
      start = index(args[j], self.position(sibling, coords))
      total = RangeNode(RangeOp.REDUCE, (start, value, r), {"kind": kind, "ordered": True, "promoted": True}, dtype=sibling.type.dtype)
      out[j] = self.split(store(param(self.private(), max(sibling.type.storage_size, 1), sibling.type.dtype, "private"), position, total, loops))
    return out

  def child(self, fun: ConcreteFunction) -> _Rangeify:
    """A rangeify of a loop body ``fun`` whose values are pulled into this graph."""
    return _Rangeify(
      fun,
      [self.private() for _ in fun.inputs],
      self.private,
      self.symbols,
      self.residuals,
      normalize=self.normalize,
      specialize=self.specialize,
      graphs=self.graphs,
    )

  def nest_body(self, node: Expr) -> ConcreteFunction | None:
    """The body of the dense stacked output of a scan without carries, trip or condition, whose one elementwise result is computed as a nest over the steps.

    An elementwise body reads each argument at the entry it computes, so its reads are known before their values.
    """
    attrs = node.attrs
    if (
      node.op != ExprOp.LOOP
      or attrs["n_carry"]
      or attrs["cond"] is not None
      or not attrs["index"]
      or attrs["in_place"]
      or len(node.args) != len(attrs["starts"])
      or len(attrs["callee"].results) != 1
      or attrs["callee"]._effective_lowering != "auto"
      or any(s.attrs["output"] != 0 or s.lowering != "auto" for s in self.used[invocation_key(node)])
      or any(e.type.pattern is not None for e in (node, *node.args))
      or self.effectful(node)
    ):
      return None
    fun = self.normalize(attrs["callee"])
    return None if any(e.op not in ELEMENTWISE and e.op not in (ExprOp.INPUT, ExprOp.CONST) for e in fun.nodes) else fun

  def nest_scan(self, node: Expr, coords: Coords) -> tuple[Reads, Build]:
    """A scan's stacked output at ``coords``: its body at that entry's step, reading each argument at the step's slice.

    The body is evaluated here with a stand-in for each argument read, so the reads are known before
    the values they stand for are built.
    """
    fun = self.nest_body(node)
    assert fun is not None
    attrs = node.attrs
    result = fun.outputs[attrs["output"]]
    at = flat(coords, node.shape)
    step = self.simplify(at // result.size)
    reads: Reads = []
    stand_ins: list[RangeNode] = []
    child = self.child(fun)

    def reader(formal: Expr, arg: Expr, start: int, stride: int) -> Reader:
      def read(c: Coords) -> RangeNode:
        arg_coords = tuple(map(self.simplify, unflat(self.simplify(const(start) + step * stride + child.position(formal, c)), arg.shape)))
        reads.append((arg, arg_coords))
        stand_ins.append(index(param("stand_in", 1, arg.type.dtype, "input"), len(stand_ins)))
        return stand_ins[-1]

      return read

    readers: dict[Expr, Reader] = {fun.inputs[0]: lambda _: step}
    for formal, arg, start, stride in zip(fun.inputs[1:], node.args, attrs["starts"], attrs["strides"], strict=True):
      readers[formal] = reader(formal, arg, start, stride)
    child.ranges = self.ranges
    value = _puller(child, readers)(result, tuple(map(self.simplify, unflat(self.simplify(at % result.size), result.shape))))
    self.ranges = child.ranges
    return reads, lambda values: self.simplify(replace_ranges(value, dict(zip(stand_ins, values, strict=True))))

  def simplify(self, node: RangeNode) -> RangeNode:
    return simplify(node, self.memo)

  def range(self, domain: RangeDomain, *args: RangeNode, axis_type: AxisType = AxisType.LOOP) -> RangeNode:
    self.ranges += 1
    return range_(self.ranges, domain, *args, axis_type=axis_type)

  def substitute(self, node: RangeNode, mapping: dict[RangeNode, RangeNode]) -> RangeNode:
    return replace_ranges(node, mapping, simplify_changed=self.simplify)

  def split(self, node: RangeNode) -> RangeNode:
    """Compress a store's static index maps into tiled nests, branch regions and affine pieces.

    A static selection groups its points by branch, so inactive reads disappear before their maps
    are compressed. Reordering these independent stores preserves each scalar expression's order.
    Pieces write the same buffer one after another and the last store is returned.
    """
    if any(length(domain_of(r)) == 0 for r in node.args[3:]):
      return node
    node = self.simplify(node)
    dest, position, value, *loops = node.args
    if unit := {r: const(0) for r in loops if length(domain_of(r)) == 1}:
      moved = self.substitute(node, unit)
      node = store(dest, moved.args[1], moved.args[2], [r for r in loops if r not in unit])
      dest, position, value, *loops = node.args
    # Store removal needs an affine write box to inline predicates at their reads.
    if node.dtype == dtypes.bool_:
      return node
    if dest.op == RangeOp.PARAM and dest.attrs["kind"] == "private" and value.op == RangeOp.INDEX:
      return node
    scalar_nodes = toposort((position, value), lambda n: () if n.op == RangeOp.STORE else n.args)
    pointers = []
    by_count: tuple[Compressed, RangeNode, np.ndarray] | None = None
    for reduction in scalar_nodes:
      if reduction.op != RangeOp.REDUCE:
        continue
      for q in reduction.args[2:]:
        domain = domain_of(q)
        if not isinstance(domain, Compressed) or not static(q.args[0]) or not ranges(q.args[0]) <= set(loops):
          continue
        if math.prod(bounds(r)[1] - bounds(r)[0] + 1 for r in ranges(q.args[0])) > _TABULATE_LIMIT:
          continue
        free, rows = self.tabulate(q.args[0], "a compressed range")
        ptr = np.asarray(domain.ptr, dtype=np.int64)
        counts = ptr[rows + 1] - ptr[rows]
        start, body = reduction.args[:2]
        # Entries with at most one source each, such as the stages of a scatter that repeats only at its
        # ends, read it directly instead of through row pointers as long as the piece. An entry without a
        # source reads another's under the mask, which is in bounds when the body depends on its entry only
        # through the source.
        if len(reduction.args) == 3 and counts.max() <= 1 and (counts.all() or ranges(body).isdisjoint(free)):
          value = _combine(reduction.attrs["kind"], start, self.substitute(body, {q: _source(ptr[rows], counts > 0, free)}))
          return self.split(self.substitute(node, {reduction: alu(ProgramOp.SELECT, from_box(counts > 0, free), value, start)}))
        if reduction.attrs["kind"] == "add" and (counts == counts.flat[0]).all():
          piece = self.range(Dense(int(counts.flat[0])), axis_type=q.attrs["axis_type"])
          at = piece + from_box(ptr[rows], free)
        elif len(held := np.unique(rows)) + 1 < len(ptr):
          widths = ptr[held + 1] - ptr[held]
          compact = np.concatenate(([0], np.cumsum(widths)))
          piece = self.range(Compressed(tuple(map(int, compact))), from_box(np.searchsorted(held, rows), free), axis_type=q.attrs["axis_type"])
          entries = np.repeat(ptr[held] - compact[:-1], widths) + np.arange(compact[-1])
          at = from_box(entries, (piece,))
        else:
          pointers.extend(index(table(ptr), q.args[0] + offset) for offset in (0, 1))
          if reduction.attrs["kind"] == "add" and len(reduction.args) == 3 and by_count is None and (axis := _count_axis(free, counts)):
            by_count = (domain, *axis)
          continue
        moved = RangeNode(
          RangeOp.REDUCE,
          (*(self.substitute(a, {q: at}) for a in reduction.args[:2]), *(piece if r is q else r for r in reduction.args[2:])),
          reduction.attrs,
          dtype=reduction.dtype,
        )
        return self.split(self.substitute(node, {reduction: moved}))
    scalar_nodes = toposort((position, value), lambda n: () if n.op == RangeOp.STORE else n.args[:1] if n.op == RangeOp.REDUCE else n.args)
    scalar_nodes += toposort(pointers)
    keep_box = store_base(dest).attrs["kind"] == "private" and any(a.op in (RangeOp.STORE, RangeOp.CALL, RangeOp.CARRIED_LOOP) for a in scalar_nodes)
    # The splits below assume static extents, so a loop with a runtime trip count and the loops its count reads stay whole.
    pinned = {q for r in loops if isinstance(domain_of(r), Carried) and r.args for q in (r, *ranges(r.args[0]))}

    def write_piece(
      out: RangeNode, axis: RangeNode, at: RangeNode, replacement: Sequence[RangeNode], predicates: dict[RangeNode, RangeNode]
    ) -> RangeNode:
      moved = self.substitute(node, {**predicates, axis: at})
      kept = [q for loop in loops for q in (replacement if loop is axis else (loop,))]
      return self.split(store(out, moved.args[1], moved.args[2], kept))

    # A sum whose term count varies along one loop alone, such as a Hessian's diagonal entries taking one
    # more term in every stage, splits that loop by count, and each piece adds its few terms written out.
    if by_count is not None and not keep_box and by_count[1] not in pinned:
      compressed, r, line = by_count
      ptr = np.asarray(compressed.ptr, dtype=np.int64)
      out = dest
      for count in np.unique(line):
        entries = np.flatnonzero(line == count)
        piece = self.range(Dense(len(entries))) if len(entries) > 1 else None
        moved = self.substitute(node, {r: const(int(entries[0])) if piece is None else from_box(entries, (piece,))})
        sums = toposort((moved.args[2],), lambda n: () if n.op == RangeOp.STORE else n.args)
        # A piece that selects no term, as where nothing lands, has lost the sum.
        reduction = next(
          (n for n in sums if n.op == RangeOp.REDUCE and n.attrs["kind"] == "add" and len(n.args) == 3 and domain_of(n.args[2]) == compressed), None
        )
        if reduction is not None:
          start, body, inner = reduction.args
          free, rows = self.tabulate(inner.args[0], "a compressed range")
          # The sum starts at its first term rather than adding it to a zero start.
          first, total = from_box(ptr[rows], free), None if is_const(start) and start.attrs["value"] == 0 else start
          for term in range(int(count)):
            value = self.substitute(body, {inner: first + term})
            total = value if total is None else alu(ProgramOp.ADD, total, value)
          moved = self.substitute(moved, {reduction: start if total is None else total})
        kept = [x for loop in loops for x in (((piece,) if piece is not None else ()) if loop is r else (loop,))]
        out = self.split(store(out, moved.args[1], moved.args[2], kept))
      return out

    for r in loops:
      n = length(domain_of(r))
      atoms = [
        a
        for a in scalar_nodes
        if not a.dtype.is_floating and (a.op in _ATOMS or a.op == RangeOp.INDEX and is_table(a.args[0])) and ranges(a) == {r} and static(a)
      ]
      if not atoms or n is None or n > _TABULATE_LIMIT or r in pinned:
        continue
      conditions = list(
        dict.fromkeys(a.args[0] for a in reversed(scalar_nodes) if a.op == ProgramOp.SELECT and ranges(a.args[0]) == {r} and static(a.args[0]))
      )
      if conditions and not keep_box and all(c.op == ProgramOp.LT and c.args[0] is r and is_const(c.args[1]) for c in conditions):
        thresholds = {c: int(c.args[1].attrs["value"]) for c in conditions}
        cuts = sorted({0, n, *(cut for cut in thresholds.values() if 0 < cut < n)})
        out = dest
        for stop, start in itertools.pairwise(reversed(cuts)):
          predicates = {c: const(start < cut, dtypes.bool_) for c, cut in thresholds.items()}
          if stop - start == 1:
            out = write_piece(out, r, const(start), (), predicates)
          else:
            piece = self.range(Dense(stop - start))
            out = write_piece(out, r, piece + start, (piece,), predicates)
        return out
      predicates = dict(zip(conditions, tabulate(conditions, (r,), (n,)), strict=True))
      if predicates:
        active = {a: np.ones(n, dtype=bool) for a in (position, value, *pointers)}
        reached: dict[RangeNode, np.ndarray] = {}

        def reach(cond: RangeNode, mask: np.ndarray) -> None:
          reached[cond] = reached.get(cond, np.zeros(n, dtype=bool)) | mask

        for a in reversed(scalar_nodes):
          if (mask := active.pop(a, None)) is None or not mask.any():
            continue
          if a in predicates:
            reach(a, mask)
            continue
          if a.op == ProgramOp.SELECT and a.args[0] in predicates:
            cond, yes, no = a.args
            reach(cond, mask)
            children = ((yes, mask & predicates[cond]), (no, mask & ~predicates[cond]))
          else:
            # Substitution also rewrites a reduction's body, so every condition in it is reached with the reduction.
            if a.op == RangeOp.REDUCE:
              for b in toposort(a.args[1:], lambda b: () if b.op == RangeOp.STORE else b.args):
                if b in predicates:
                  reach(b, mask)
            children = ((arg, mask) for arg in (() if a.op == RangeOp.STORE else a.args[:1] if a.op == RangeOp.REDUCE else a.args))
          for arg, selected in children:
            active[arg] = active.get(arg, np.zeros(n, dtype=bool)) | selected
        pieces = [(np.arange(n), {})]
        full_output = (
          position is r
          and isinstance(domain_of(r), Dense)
          and dest.op == RangeOp.PARAM
          and dest.attrs["kind"] == "output"
          and dest.attrs["size"] == n
        )
        max_pieces = 1 if keep_box else n
        if full_output:
          arithmetic = [
            a.op for a in scalar_nodes if a.op == RangeOp.REDUCE or a.dtype.is_floating and isinstance(a.op, ProgramOp) and a.op != ProgramOp.SELECT
          ]
          if len(arithmetic) <= _MAX_INDEXED_ARITHMETIC and _EXPENSIVE.isdisjoint(arithmetic):
            max_pieces = max(1, n // _MIN_RUN)
        for cond, membership in predicates.items():
          if cond not in reached:
            continue
          partitioned = []
          for entries, mapping in pieces:
            relevant = reached[cond][entries]
            if not relevant.any():
              partitioned.append((entries, mapping))
              continue
            choices = membership[entries][relevant]
            if choices.all() or not choices.any():
              partitioned.append((entries, {**mapping, cond: const(bool(choices.all()), dtypes.bool_)}))
              continue
            selected = relevant & membership[entries]
            for choice in (False, True):
              partitioned.append((entries[selected == choice], {**mapping, cond: const(choice, dtypes.bool_)}))
          pieces = partitioned
          if len(pieces) > max_pieces:
            break
        if len(pieces) == 1:
          if pieces[0][1]:
            return self.split(self.substitute(node, pieces[0][1]))
        elif len(pieces) <= max_pieces:
          out = dest
          for entries, mapping in pieces:
            if len(entries) > 1:
              piece = self.range(Dense(len(entries)))
              out = write_piece(out, r, from_box(entries, (piece,)), (piece,), mapping)
            else:
              out = write_piece(out, r, const(int(entries[0])), (), mapping)
          return out
      if not any(a.op == RangeOp.INDEX and is_table(a.args[0]) and len(values(a.args[0])) >= n for a in atoms):
        continue
      data = [a.astype(np.int64) for a in tabulate(atoms, (r,), (n,))]
      if (tile := periodic(np.stack(data))) is not None and tile[2] > 1 and tile[1] - tile[0] >= n * 0.75:
        start, stop, width = tile
        out = dest
        for lo, hi in ((0, start), (start, stop), (stop, n)):
          if hi == lo:
            continue
          if (lo, hi) == (start, stop):
            outer, inner = self.range(Dense((stop - start) // width)), self.range(Dense(width))
            at, replacement = outer * width + inner + start, [outer, inner]
          else:
            piece = self.range(Dense(hi - lo))
            at, replacement = piece + lo, [piece]
          out = write_piece(out, r, at, replacement, {})
        return out
      cuts = {n}
      for a, entries in zip(atoms, data, strict=True):
        cuts |= {0, *(np.flatnonzero(np.diff(entries)) + 1).tolist()} if a.dtype == dtypes.bool_ else {start for start, _ in runs(entries)}
      cuts = sorted(cuts)
      if not 2 < len(cuts) <= 9 or (len(cuts) - 1) * _MIN_RUN > n:
        start, stop = max(itertools.pairwise(cuts), key=lambda pair: pair[1] - pair[0])
        peeled = sorted({0, start, stop, n})
        if len(peeled) <= 2 or stop - start < (len(peeled) - 1) * _MIN_RUN:
          continue
        cuts = peeled
      out = dest
      for start, stop in itertools.pairwise(cuts):
        if stop - start > 1:
          piece = self.range(Dense(stop - start))
          out = write_piece(out, r, piece + start, (piece,), {})
        else:
          out = write_piece(out, r, const(start), (), {})
      return out
    # A selection on an affine relation between loops, such as a triangle or a diagonal, splits the
    # inner loop at its bounds. A diagonal overwrites the whole nest computed without it, so both
    # pieces keep affine boxes; a triangle's runtime-trip pieces have none.
    for cond in dict.fromkeys(a.args[0] for a in scalar_nodes if a.op == ProgramOp.SELECT and len(ranges(a.args[0])) > 1):
      if (interval := _interval(cond, loops)) is None or interval[0] in pinned or keep_box and interval[2] is not None:
        continue
      r, cut, below = interval
      size = length(domain_of(r))
      assert size is not None
      if below is None:
        out = write_piece(dest, r, r, (r,), {cond: const(False, dtypes.bool_)})
        return write_piece(out, r, cut, (), {cond: const(True, dtypes.bool_)})
      out = dest
      for start, trip, inside in ((const(0), cut, below), (cut, const(size) - cut, not below)):
        piece = self.range(Carried(size, trip=True), self.simplify(trip))
        out = write_piece(out, r, start + piece, (piece,), {cond: const(inside, dtypes.bool_)})
      return out
    return node

  # --- coordinates ---------------------------------------------------------------------------

  def fresh(self, node: Expr) -> Coords:
    """Ranges over a staged value's whole domain, which are also its coordinates: canonical slots when sparse."""
    shape = node.type.shape
    if node.type.pattern is None:
      return tuple(self.range(Dense(n)) for n in shape)
    return (*(self.range(Dense(n)) for n in shape[:-2]), self.range(SparseSlot(sparse_layout(node.type.pattern, "csr"))))

  def demand(self, node: Expr, asked: list[Coords | None], stage: bool, ratio: int, gathered: bool) -> Coords | None:
    """The coordinates a staged value is computed at, or ``None`` if it stays inline.

    Keep the producer's axes when the requests fill a box or a table would cost more than it saves.
    A whole flattened dense tensor keeps its producer's axes.
    """
    if WHOLE in asked and node.op == ExprOp.RESHAPE and len(node.shape) == 1 and node.size and node.type.pattern is None:
      source = node.args[0]
      if len(source.shape) > 1 and source.type.pattern is None:
        return (self.simplify(flat(self.fresh(source), source.shape)),)
    if (body := self.nest_body(node)) is not None:
      shape = (node.attrs["length"], *body.outputs[node.attrs["output"]].shape)
      return (self.simplify(flat(tuple(self.range(Dense(n)) for n in shape), shape)),)
    box: tuple[tuple[int, ...], tuple[int, ...]] | None = None
    if node.op in ELEMENTWISE and len(node.type.storage_shape) > 1:
      if WHOLE not in asked:
        spans = [(min(bounds(c)[0] for c in axis), max(bounds(c)[1] for c in axis)) for axis in zip(*asked, strict=True)]
        if all(math.isfinite(lo) and math.isfinite(hi) for lo, hi in spans):
          lows = tuple(max(int(lo), 0) for lo, _ in spans)
          sizes = tuple(max(min(int(hi), n - 1) - low + 1, 0) for (_, hi), low, n in zip(spans, lows, node.type.storage_shape, strict=True))
          box = lows, sizes
    size = math.prod(box[1]) if box is not None else node.type.storage_size
    compact = gathered and box is not None and sum(math.prod(box_of(c)[1]) for c in asked if c is not None) < size
    # Keep the axes when they let a known support mask pack by lane.
    if compact and (support := self.support_of(node)) is not None:
      compact = len(support) == node.type.storage_size
    if WHOLE not in asked and (box is None or compact):
      positions = [self.simplify(self.position(node, c)) for c in asked if c is not None]
      indirect = ratio and any(map(reads_table, positions))
      if not stage and not indirect:
        return None
      held = None
      if not any(_fills_box(at, size) for at in positions):
        try:
          held = np.unique(np.concatenate([self.tabulate(at, "a staged value")[1].reshape(-1) for at in positions]))
        except _CannotTabulate:
          pass
      if indirect and held is not None and ratio * len(held) > size and affine(held) is None:
        return self.fresh(node)
      if not stage:
        return None
      if held is not None and len(held) < size:
        q = self.range(Dense(len(held)))
        self.held[node] = (q, held)
        return tuple(map(self.simplify, unflat(index(table(held), q), node.type.storage_shape)))
    if box is not None:
      lows, sizes = box
      if sizes != node.type.storage_shape:
        self.boxes[node] = box
      return tuple(self.range(Dense(n)) + low for n, low in zip(sizes, lows, strict=True))
    return self.fresh(node)

  def output_domain(self, expr: Expr, layout: object) -> tuple[Coords, Coords, RangeNode]:
    """An output's ranges, the coordinates its expression is asked at, and the position each point writes."""
    shape, pattern = expr.type.shape, expr.type.pattern
    if pattern is None:
      ranges_ = tuple(self.range(Dense(n)) for n in shape)
      return ranges_, ranges_, _dense_position(ranges_, shape, layout)
    assert isinstance(layout, SparseLayout)
    batch = tuple(self.range(Dense(n)) for n in shape[:-2])
    slot = self.range(SparseSlot(layout))
    canonical = self.simplify(index(table(np.asarray(layout.permutation)), slot))
    return (*batch, slot), (*batch, canonical), flat(batch, shape[:-2]) * pattern.nnz + slot

  def position(self, node: Expr, coords: Coords) -> RangeNode:
    """Where a value's entry at ``coords`` sits in its canonical row-major storage."""
    shape = node.type.shape
    if node.type.pattern is None:
      return flat(coords, shape)
    return flat(coords[:-1], shape[:-2]) * node.type.pattern.nnz + coords[-1]

  def staged_position(self, node: Expr, coords: Coords) -> RangeNode:
    """Where a staged value's entry at ``coords`` sits in its buffer, which covers only the box it was demanded at."""
    if node not in self.boxes:
      return self.position(node, coords)
    lows, sizes = self.boxes[node]
    return self.simplify(flat(tuple(c - low for c, low in zip(coords, lows, strict=True)), sizes))

  def densify(self, node: Expr, coords: Coords) -> Coords:
    """The dense coordinates of a sparse value's entry at ``coords``."""
    if (pattern := node.type.pattern) is None:
      return coords
    if not pattern.nnz:
      return (*coords[:-1], const(0), const(0))
    rows, cols = (index(table(np.asarray(axis, dtype=np.int64)), coords[-1]) for axis in (pattern.rows, pattern.cols))
    return (*coords[:-1], rows, cols)

  def lookup(self, node: Expr, coords: Coords) -> tuple[Coords, RangeNode | None]:
    """A sparse value's coordinates at dense ``coords``, and the mask of stored entries unless all are."""
    pattern = node.type.pattern
    assert pattern is not None
    position = self.simplify(coords[-2] * pattern.shape[1] + coords[-1])
    key = pattern, position
    if key not in self.lookups:
      free, keys = self.tabulate(position, "a sparse operand")
      stored = np.asarray(pattern.rows, dtype=np.int64) * pattern.shape[1] + np.asarray(pattern.cols, dtype=np.int64)
      slots = np.minimum(np.searchsorted(stored, keys), max(pattern.nnz - 1, 0))
      found = stored[slots] == keys if pattern.nnz else np.zeros(keys.shape, dtype=bool)
      mask = from_box(found, free)
      self.lookups[key] = from_box(np.where(found, slots, 0), free), None if mask is const(True, dtypes.bool_) else mask
    slot, mask = self.lookups[key]
    return (*coords[:-2], slot), mask

  def tabulate(self, position: RangeNode, what: str) -> tuple[tuple[RangeNode, ...], np.ndarray]:
    """Evaluate a static address over its free ranges."""
    position = self.simplify(position)
    if not static(position):
      raise _CannotTabulate(f"{what} read at coordinates known only at run time")
    free, shape = box_of((position,))
    if (size := math.prod(shape)) > _TABULATE_LIMIT:
      raise _CannotTabulate(f"a static index map over {size} points is too large to tabulate")
    (data,) = tabulate((position,), free, shape)
    return free, data

  def pullback(self, target: RangeNode, place: np.ndarray, kind: str, *, ordered: bool = False) -> _Pullback:
    """Read the static scatter of sources landing at ``place`` at flat ``target``.

    A target with at most one source reads it through a table, the last one for ``set``. Targets
    with several reduce over a compressed range of them, in source order.
    """
    free, flat = self.tabulate(target, "a static scatter")
    ptr, src = fan_in(flat.reshape(-1), place)
    counts = np.diff(ptr)
    present = (counts > 0).reshape(flat.shape)
    hit = from_box(present, free)
    if counts.max(initial=0) <= 1 or kind == "set":
      chosen = (src[np.maximum(ptr[1:] - 1, 0)] if len(src) else np.zeros(len(counts), dtype=np.int64)).reshape(flat.shape)
      return _Pullback(_source(chosen, present, free), lambda v, start: _combine(kind, start, v), hit, free, flat)
    p = self.range(Compressed(tuple(map(int, ptr))), box_position(free), axis_type=AxisType.REDUCE)

    def contribution(value: RangeNode, start: RangeNode | None) -> RangeNode:
      total = reduce(kind, value, (p,), start)
      return RangeNode(total.op, total.args, {**total.attrs, "ordered": ordered}, dtype=total.dtype)

    return _Pullback(index(table(src), p), contribution, hit, free, flat)

  # --- reading operands ------------------------------------------------------------------------

  def read(self, node: Expr, coords: Coords) -> RangeNode:
    if node in self.bound:
      return index(self.bound[node], self.position(node, coords))
    if node.op == ExprOp.INPUT:
      buffer, layout = self.params[node]
      value = index(buffer, self.layout_position(node, coords, layout))
      valid = self.support_mask(node, coords)
      return value if valid is None else alu(ProgramOp.SELECT, valid, value, const(0, node.type.dtype))
    if node.op == ExprOp.CONST:
      data = np.asarray(node.value)
      # A broadcast constant, such as a large zero base, repeats one entry without storing the others.
      if data.size and not any(data.strides):
        return const(data.flat[0].item(), node.type.dtype)
      bits = data.reshape(-1).view(f"u{data.itemsize}")
      if bits.size and (bits == bits[0]).all():
        return const(data.flat[0].item(), node.type.dtype)
      return index(table(np.ascontiguousarray(data).reshape(-1)), flat(coords, node.shape))
    if (staged := self.staged.get(node)) is not None:
      position = self.layout_position(node, coords, self.call_layouts[node]) if node in self.call_layouts else self.staged_position(node, coords)
      if node in self.held:
        free, entries = self.tabulate(position, "a staged value")
        position = from_box(np.searchsorted(self.held[node][1], entries), free)
      return index(staged, position)
    return self.values[node, coords]

  def reader(self, node: Expr) -> Reader:
    return lambda coords: self.read(node, coords)

  def support_mask(self, node: Expr, coords: Coords) -> RangeNode | None:
    support = self.support_of(node)
    if support is None or len(support) >= node.type.storage_size:
      return None
    mask = np.fromiter((at in support for at in stored_indices(node.type)), dtype=bool, count=node.type.storage_size)
    return index(table(mask), self.position(node, coords))

  # --- rules -----------------------------------------------------------------------------------

  def plan(self, node: Expr, coords: Coords) -> _Plan:
    op = node.op
    if op in (ExprOp.PACK, ExprOp.VALUES):
      reads, build = [(node.args[0], coords)], _first
    elif op == ExprOp.LOOP:
      reads, build = self.nest_scan(node, coords)
    elif op == ExprOp.REDUCE and node.args[0].type.pattern is not None:
      reads, build = _stored_reduce(self, node, self.densify(node, coords))
    else:
      rule = _RULES.get(op, _elementwise if op in ELEMENTWISE else None)
      if rule is None:
        raise LoweringError(f"Range IR has no rule for {op.value}")
      dense = self.densify(node, coords)
      try:
        planned = _scatter_sum(self, node, dense) if _terms(node) else rule(self, node, dense)
      except _CannotTabulate:
        # Targets too many to tabulate: each scatter pushes its sources into its target instead.
        planned = runtime_scatter(self, node, dense) if op == ExprOp.SCATTER else rule(self, node, dense)
      reads, build = self.sparse_operands(*planned)
    if self.scalarize and not _is_view(node) and (valid := self.support_mask(node, coords)) is not None:
      previous = build
      build = lambda values: alu(ProgramOp.SELECT, valid, previous(values), const(0, node.type.dtype))
    return _Plan([(arg, c if c is WHOLE else tuple(map(self.simplify, c))) for arg, c in reads], build)

  def sparse_operands(self, reads: Reads, build: Build) -> tuple[Reads, Build]:
    """Read each sparse operand at the stored slot of its dense coordinates, as zero where nothing is stored.

    An operand with nothing stored at any of the coordinates is not read at all."""
    looked = [(arg, (c, None) if c is WHOLE or arg.type.pattern is None else self.lookup(arg, c)) for arg, c in reads]
    never = const(False, dtypes.bool_)

    def masked(v: list) -> RangeNode:
      it = iter(v)
      out = []
      for arg, (_, mask) in looked:
        x = const(0, arg.type.dtype) if mask is never else next(it)
        out.append(x if mask is None or mask is never else RangeNode(ProgramOp.SELECT, (mask, x, const(0, x.dtype)), {"absent": True}, dtype=x.dtype))
      return build(out)

    return [(arg, c) for arg, (c, mask) in looked if mask is not never], masked


def _source(chosen: np.ndarray, present: np.ndarray, free: tuple[RangeNode, ...]) -> RangeNode:
  """The source each target reads: ``chosen`` where ``present``, and elsewhere any valid one, since a mask discards its value."""
  chosen = np.where(present, chosen, 0)
  if present.any() and not present.all():
    for axis in range(chosen.ndim):
      along = chosen.max(axis=axis, keepdims=True)
      if ((along == chosen) | ~present).all():
        return from_box(along.squeeze(axis), free[:axis] + free[axis + 1 :])
  return from_box(chosen, free)


def _count_axis(free: tuple[RangeNode, ...], counts: np.ndarray) -> tuple[RangeNode, np.ndarray] | None:
  """The one range ``counts`` varies along, with its counts along it, if they are few and small."""
  varying = [axis for axis in range(counts.ndim) if not (counts == counts.take([0], axis=axis)).all()]
  if len(varying) != 1:
    return None
  line = np.moveaxis(counts, varying[0], 0).reshape(counts.shape[varying[0]], -1)[:, 0]
  return (free[varying[0]], line) if len(np.unique(line)) <= _MAX_COUNTS and line.max() <= _MAX_COUNTS else None


def _is_view(node: Expr) -> bool:
  return node.op in _VIEWS or node.op == ExprOp.GATHER and node.args[1].value is not None


def _fills_box(at: RangeNode, size: int) -> bool:
  axes = tuple(ranges(at))
  return math.prod(length(domain_of(r)) or 0 for r in axes) == size and affine_box(at, axes) is not None


def _used(coords: Coords) -> frozenset[RangeNode]:
  """The ranges a read at ``coords`` tells apart: its own, and, when it reads one entry per point of
  them, the outer ranges of a compressed range in them, since a segment's run of sources is its own."""
  used = set().union(*map(ranges, coords))
  # A gather by a table that repeats an entry reads it in several segments, unless another coordinate
  # tells those reads apart: the coordinates that take a different value at each point must cover every range.
  if set().union(*(ranges(c) for c in coords if _one_entry_each(c))) != used:
    return frozenset(used)
  pending = list(used)
  while pending:
    r = pending.pop()
    if isinstance(domain_of(r), Compressed):
      outer = ranges(r.args[0])
      if affine_box(r.args[0], tuple(outer)) is not None:
        pending.extend(outer - used)
        used |= outer
  return frozenset(used)


def _one_entry_each(at: RangeNode) -> bool:
  """Whether ``at`` takes a different value at every point of its ranges: one range, an affine box of them, or a table of distinct entries read so."""
  if at.op == RangeOp.INDEX and is_table(at.args[0]):
    return _one_entry_each(at.args[1]) and distinct(at.args[0])
  return at.op == RangeOp.RANGE or affine_box(at, tuple(ranges(at))) is not None


def _reindexes(node: Expr) -> bool:
  """A view read by index arithmetic alone."""
  return _is_view(node) and node.op not in _SELECTING


def _canonical_layout(node: Expr) -> SparseLayout | None:
  return None if node.type.pattern is None else sparse_layout(node.type.pattern, "csr")


def _same_order(left: object, right: object) -> bool:
  return left == right or isinstance(left, SparseLayout) and isinstance(right, SparseLayout) and left.order == right.order


def _first(values: list) -> RangeNode:
  return values[0]


def _elementwise(self: _Rangeify, node: Expr, coords: Coords) -> tuple[Reads, Build]:
  program = ELEMENTWISE[node.op].program
  return [(arg, _broadcast(coords, node.shape, arg.shape)) for arg in node.args], lambda v: alu(program, *v, dtype=node.type.dtype)


def _stored_reduce(self: _Rangeify, node: Expr, coords: Coords, entries: np.ndarray | None = None) -> tuple[Reads, Build]:
  """A reduction of a sparse value is a static scatter of its stored entries onto the result. Absent
  entries count as zeros, which matters to an extremum over a group with fewer entries than its domain."""
  src = node.args[0]
  kind, axes = node.attrs["kind"], node.attrs["axes"]
  place = reduce_entries(stored_indices(src.type) if entries is None else entries, src.shape, axes)
  domain = math.prod(src.shape[axis] for axis in axes)
  pull = self.pullback(flat(coords, node.shape), place, kind)
  counts = np.bincount(place, minlength=node.size)
  incomplete = from_box(counts[pull.targets] < domain, pull.free)
  zero = const(0, node.type.dtype)

  def build(v: list) -> RangeNode:
    total = pull.contribution(v[0], None)
    if kind != "add":
      if domain == 0:
        return identity(kind, node.type.dtype)
      total = alu(ProgramOp.SELECT, incomplete, _extremum(kind, total, zero), total)
    return alu(ProgramOp.SELECT, pull.hit, total, zero)

  position = pull.position if entries is None else index(table(entries), pull.position)
  return [(src, unflat(position, src.type.storage_shape))], build


def _terms(node: Expr) -> list[tuple[np.ndarray, Expr]] | None:
  """The places and sources of the static add-scatters onto zeros that ``node`` sums, if it is such a sum.

  Only a scatter that lands at most one source on each entry joins a running sum: adding it then
  adds the same terms in the same order as one scatter of all the sources does.
  """
  if node.op == ExprOp.RESHAPE:
    return None
  terms, operands = [], []
  while node.op == ExprOp.ADD and node.type.pattern is None and node.args[0].shape == node.args[1].shape == node.shape:
    if (term := _scatter_onto_zeros(node.args[1])) is None or len(np.unique(term[0])) < len(term[0]):
      return None
    terms.append(term)
    operands.append(node.args[1])
    node = node.args[0]
  if (first := _scatter_onto_zeros(node)) is None:
    return None
  terms = [first, *reversed(terms)]
  # Reshaped scatters join one sum only where a source repeats, as a stage block placed once per stage does.
  # Scatters of distinct sources add one after another, each read in its own order.
  if any(n.op == ExprOp.RESHAPE for n in (node, *operands)) and len({source for _, source in terms}) == len(terms):
    return None
  return terms


def _scatter_onto_zeros(node: Expr) -> tuple[np.ndarray, Expr] | None:
  # A dense reshape keeps every entry at its flat position, so its scatter's places are its own.
  while node.op == ExprOp.RESHAPE and node.type.pattern is None and node.args[0].type.pattern is None:
    node = node.args[0]
  if node.op != ExprOp.SCATTER or node.attrs["combine"] != "add" or node.args[1].value is None or node.args[0].support != frozenset():
    return None
  return index_entries(node.shape, node.args[1].value, node.attrs["axis"]).reshape(-1), node.args[2]


def _scatter_sum(self: _Rangeify, node: Expr, coords: Coords) -> tuple[Reads, Build]:
  """A sum of static add-scatters onto zeros is one scatter of all their sources, so a target that
  several land on reduces over them once, whichever scatter each comes from."""
  terms = _terms(node)
  assert terms is not None
  places = np.concatenate([place for place, _ in terms])
  pull = self.pullback(flat(coords, node.shape), places, "add", ordered=True)
  zero = const(0, node.type.dtype)
  # Where places repeat, every source adds into the zero it lands on, as NumPy's does.
  start = None if len(np.unique(places)) == len(places) else zero
  sources = list(dict.fromkeys(source for _, source in terms))
  reads: Reads
  if len(sources) == len(terms):
    parts, choose = _choose(pull.position, [len(place) for place, _ in terms])
    reads = [(terms[k][1], unflat(local, terms[k][1].shape)) for k, local in parts]
  else:
    # Terms scattering one source, such as a stage block placed once per stage, read it once.
    group = index(table(np.concatenate([np.full(len(place), sources.index(source)) for place, source in terms])), pull.position)
    local = index(table(np.concatenate([np.arange(len(place)) for place, _ in terms])), pull.position)
    reads = [(source, unflat(local, source.shape)) for source in sources]

    def choose(v: list) -> RangeNode:
      out = v[-1]
      for g in reversed(range(len(v) - 1)):
        out = alu(ProgramOp.SELECT, alu(ProgramOp.EQ, group, const(g)), v[g], out)
      return out

  def build(v: list) -> RangeNode:
    return alu(ProgramOp.SELECT, pull.hit, pull.contribution(choose(v), start), zero)

  return reads, build


def _scatter(self: _Rangeify, node: Expr, coords: Coords) -> tuple[Reads, Build]:
  base, indices, values = node.args
  if indices.value is None or node in self.links:
    return runtime_scatter(self, node, coords)
  how = node.attrs["combine"]
  pull = self.pullback(flat(coords, node.shape), index_entries(base.shape, indices.value, node.attrs["axis"]).reshape(-1), how, ordered=True)
  zero_base = base.support == frozenset()

  def build(v: list) -> RangeNode:
    old = const(0, node.type.dtype) if zero_base else v[1]
    return alu(ProgramOp.SELECT, pull.hit, pull.contribution(v[0], old), old)

  return [(values, unflat(pull.position, values.shape)), *([] if zero_base else [(base, coords)])], build


def _gather(self: _Rangeify, node: Expr, coords: Coords) -> tuple[Reads, Build]:
  src, indices = node.args
  axis = node.attrs["axis"]
  lo, hi = (0, len(indices.shape)) if axis is None else (axis, axis + len(indices.shape))
  extent = src.size if axis is None else src.shape[axis]
  fill = const(node.attrs["fill_value"], node.type.dtype)

  def at(position: RangeNode) -> Coords:
    return unflat(position, src.shape) if axis is None else (*coords[:lo], position, *coords[hi:])

  if indices.value is not None:
    data = np.asarray(indices.value, dtype=np.int64).reshape(-1)
    valid = (data >= 0) & (data < extent)
    k = flat(coords[lo:hi], indices.shape)
    mask = index(table(valid), k)
    return [(src, at(index(table(np.where(valid, data, 0)), k)))], lambda v: alu(ProgramOp.SELECT, mask, v[0], fill)

  def build(v: list) -> RangeNode:
    raw, read = v
    if node.attrs["mode"] != "fill":
      # A same-dtype cast keeps this use's bounds through index rewrites without changing its value.
      low, high = bounds(raw)
      promised = raw if 0 <= low and high < extent else RangeNode(ProgramOp.CAST, (raw,), {"bounds": (0, max(extent - 1, 0))}, dtype=raw.dtype)
      return read(at(promised))
    clamped = alu(ProgramOp.MAXIMUM, alu(ProgramOp.MINIMUM, raw, const(max(extent - 1, 0))), const(0))
    return alu(ProgramOp.SELECT, alu(ProgramOp.AND, raw >= 0, raw < extent), read(at(clamped)), fill)

  return [(indices, coords[lo:hi]), (src, WHOLE)], build


def _reduce(self: _Rangeify, node: Expr, coords: Coords) -> tuple[Reads, Build]:
  src = node.args[0]
  if self.specialized and (support := self.support_of(src)) is not None and len(support) < src.size:
    if not support:
      domain = math.prod(src.shape[axis] for axis in node.attrs["axes"])
      return [], lambda v: const(0, node.type.dtype) if domain else identity(node.attrs["kind"], node.type.dtype)
    return _stored_reduce(self, node, coords, support_indices(support))
  kept = iter(coords)
  reduced = {axis: self.range(Dense(src.shape[axis]), axis_type=AxisType.REDUCE) for axis in node.attrs["axes"]}
  src_coords = tuple(reduced[axis] if axis in reduced else next(kept) for axis in range(len(src.shape)))
  return [(src, src_coords)], lambda v: reduce(node.attrs["kind"], v[0], reduced.values())


def _matmul(self: _Rangeify, node: Expr, coords: Coords) -> tuple[Reads, Build]:
  x, y = node.args[:2]
  if len(node.args) > 2 or "sampled" in node.attrs or x.type.pattern is not None or y.type.pattern is not None:
    return sparse_product(self, node, coords)
  batch = node.shape[: len(node.shape) - (len(x.shape) > 1) - (len(y.shape) > 1)]
  outer, rest = coords[: len(batch)], iter(coords[len(batch) :])
  i = (next(rest),) if len(x.shape) > 1 else ()
  j = (next(rest),) if len(y.shape) > 1 else ()
  k = self.range(Dense(x.shape[-1]), axis_type=AxisType.REDUCE)
  reads = [(x, (*_broadcast(outer, batch, x.shape[:-2]), *i, k)), (y, (*_broadcast(outer, batch, y.shape[:-2]), k, *j))]
  return reads, lambda v: reduce("add", alu(ProgramOp.MUL, v[0], v[1]), (k,))


def _reshape(self: _Rangeify, node: Expr, coords: Coords) -> tuple[Reads, Build]:
  src = node.args[0]
  return [(src, coords if src.shape == node.shape else unflat(flat(coords, node.shape), src.shape))], _first


def _transpose(self: _Rangeify, node: Expr, coords: Coords) -> tuple[Reads, Build]:
  inverse = np.argsort(node.attrs["axes"])
  return [(node.args[0], tuple(coords[k] for k in inverse))], _first


def _slice(self: _Rangeify, node: Expr, coords: Coords) -> tuple[Reads, Build]:
  src = node.args[0]
  out = iter(coords)
  src_coords = []
  for dim, item in zip(src.shape, node.attrs["index"], strict=True):
    if isinstance(item, slice):
      start, _, step = item.indices(dim)
      src_coords.append(next(out) * step + start)
    else:
      src_coords.append(const(item % dim))
  return [(src, tuple(src_coords))], _first


def _join(self: _Rangeify, node: Expr, coords: Coords) -> tuple[Reads, Build]:
  """``STACK`` and ``CONCAT``: each part the coordinate can reach, read at its local coordinate."""
  axis = node.attrs["axis"]
  parts, choose = _choose(coords[axis], [1 if node.op == ExprOp.STACK else arg.shape[axis] for arg in node.args])
  stacked = node.op == ExprOp.STACK
  return [(node.args[k], (*coords[:axis], *(() if stacked else (local,)), *coords[axis + 1 :])) for k, local in parts], choose


def _choose(at: RangeNode, sizes: Sequence[int]) -> tuple[list[tuple[int, RangeNode]], Build]:
  """The consecutive parts of ``sizes`` that ``at`` can reach, each with ``at`` clamped into it, and
  the build that picks the value of the part ``at`` falls in."""
  lo, hi = bounds(at)
  starts = np.concatenate(([0], np.cumsum(sizes))).tolist()
  reached = [(k, start, size) for k, (start, size) in enumerate(zip(starts[:-1], sizes, strict=True)) if max(lo, start) < min(hi + 1, start + size)]
  reached = reached or [(0, 0, sizes[0])]
  parts = [(k, alu(ProgramOp.MAXIMUM, alu(ProgramOp.MINIMUM, at - start, const(max(size - 1, 0))), const(0))) for k, start, size in reached]

  def choose(v: list) -> RangeNode:
    out = v[-1]
    for value, (_, stop, _) in zip(reversed(v[:-1]), reversed(reached[1:]), strict=True):
      out = alu(ProgramOp.SELECT, at < stop, value, out)
    return out

  return parts, choose


_RULES: dict[ExprOp, Callable[[_Rangeify, Expr, Coords], tuple[Reads, Build]]] = {
  ExprOp.SCATTER: _scatter,
  ExprOp.GATHER: _gather,
  ExprOp.REDUCE: _reduce,
  ExprOp.MATMUL: _matmul,
  ExprOp.RESHAPE: _reshape,
  ExprOp.TRANSPOSE: _transpose,
  ExprOp.SLICE: _slice,
  ExprOp.STACK: _join,
  ExprOp.CONCAT: _join,
}


# --- helpers ------------------------------------------------------------------------------------


def _dense_position(coords: Sequence[RangeNode], shape: tuple[int, ...], layout: object) -> RangeNode:
  if not isinstance(layout, DenseLayout) or len(shape) < 2:
    return flat(coords, shape)
  return flat((*coords[:-2], coords[-1], coords[-2]), (*shape[:-2], shape[-1], shape[-2]))


def _broadcast(coords: Coords, shape: Sequence[int], operand: Sequence[int]) -> Coords:
  """An operand's coordinates under NumPy broadcasting: leading axes dropped, unit axes at zero."""
  tail = coords[len(coords) - len(operand) :] if operand else ()
  return tuple(const(0) if n == 1 and m != 1 else c for c, n, m in zip(tail, operand, shape[len(shape) - len(operand) :], strict=True))


def _combine(kind: str, start: RangeNode | None, value: RangeNode) -> RangeNode:
  """One source combined into ``start`` by a scatter or reduction of kind ``kind``; ``set`` overwrites it."""
  if start is None or kind == "set":
    return value
  if kind in ("add", "sub"):
    return alu(ProgramOp.ADD if kind == "add" else ProgramOp.SUB, start, value)
  return _extremum(kind, start, value)


def _extremum(kind: str, a: RangeNode, b: RangeNode) -> RangeNode:
  """The larger (or smaller) of ``a`` and ``b``, propagating either one's NaN, as ``combine_reduction`` does."""
  chosen = alu(ProgramOp.LT, *((b, a) if kind == "max" else (a, b)))
  return alu(ProgramOp.SELECT, alu(ProgramOp.OR, alu(ProgramOp.NE, a, a), chosen), a, b)
