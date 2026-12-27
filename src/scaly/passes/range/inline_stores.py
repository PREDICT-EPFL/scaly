"""Remove private stores when indexed substitution costs less than storing and reloading them."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from functools import cache

from ...ad.rules import ELEMENTWISE
from ...ir.program import ProgramOp
from ...ir.range import CONTROL, RangeGraph, RangeNode, RangeOp, alu, domain_of, is_update, length, map_subgraphs, toposort
from .symbolic import affine_box, box_coords, buffer_of, is_const, ranges, replace_ranges, scalar_args, simplify, statement_order, substitute

_EXPENSIVE = frozenset(row.program for row in ELEMENTWISE.values() if row.expensive)
_MEMORY_COST = 4
_CONDITION_COST = 128  # A stored condition splits the loops that test it. The limit only keeps chains of shared conditions from growing.


def _pieces(node: RangeNode) -> tuple[RangeNode, list[RangeNode]]:
  pieces = []
  while node.op == RangeOp.STORE:
    pieces.append(node)
    node = node.args[0]
  return node, pieces[::-1]


def read_store(store: RangeNode, position: RangeNode, memo: dict[RangeNode, RangeNode]) -> RangeNode:
  """What ``store`` and the pieces before it write at ``position``."""
  _, pieces = _pieces(store)
  value = None
  for piece in pieces:
    _, written, body, *loops = piece.args
    box = affine_box(written, loops)
    assert box is not None
    coords = box_coords(box, position, memo)
    constant_read = is_const(position)
    if constant_read:
      coords = {axis: simplify(coord, memo) for axis, coord in coords.items()}
    moved = simplify(replace_ranges(body, coords, prune_selects=constant_read), memo)
    if value is None:
      value = moved
    else:
      hit = alu(ProgramOp.EQ, substitute(written, coords, memo=memo), position)
      value = simplify(alu(ProgramOp.SELECT, hit, moved, value), memo)
  assert value is not None
  return value


def _cost(value: RangeNode, position: RangeNode) -> float:
  cost = 0
  for node in toposort((value,), scalar_args, done=set(toposort((position,), scalar_args))):
    if node.op == RangeOp.REDUCE or node.op in _EXPENSIVE or node.op in CONTROL:
      return math.inf
    if isinstance(node.op, RangeOp):
      if node.op not in (RangeOp.CONST, RangeOp.RANGE, RangeOp.INDEX):
        return math.inf
      cost += node.op == RangeOp.INDEX
    else:
      cost += 4 if node.op in (ProgramOp.DIV, ProgramOp.FLOORDIV, ProgramOp.MOD, ProgramOp.FLOORMOD) else 1
  return cost


def _overwritten(order: Sequence[RangeNode]) -> dict[RangeNode, int]:
  """Where in ``order`` each buffer is first updated, counting an update of a copy of it and a loop that carries it."""
  held: dict[RangeNode, set[RangeNode]] = {}
  first: dict[RangeNode, int] = {}
  for i, node in enumerate(order):
    lost: set[RangeNode] = set()
    if node.op == RangeOp.STORE:
      dest, _, value = node.args[:3]
      lost = held.get(dest, set())
      copied = held.get(value.args[0], {buffer_of(value.args[0])}) if value.op == RangeOp.INDEX else set()
      held[node] = {buffer_of(node)} | lost | copied
      lost = lost - {buffer_of(node)}
    elif node.op == RangeOp.CARRIED_LOOP:
      lost = set().union(*(held.get(arg, {buffer_of(arg)}) for arg in node.args[: node.attrs["n_carry"]]))
    for buffer in lost:
      first.setdefault(buffer, i)
  return first


def _trips(loops: Sequence[RangeNode]) -> float:
  return math.prod(math.inf if (size := length(domain_of(rng))) is None else size for rng in loops)


def _repeated(loops: tuple[RangeNode, ...], position: RangeNode) -> tuple[RangeNode, ...]:
  """The loops that compute a value read at ``position`` again: lowering computes it once outside those further in."""
  return loops[: max((i + 1 for i, r in enumerate(loops) if r in ranges(position)), default=0)]


def inline_stores(stores: RangeGraph) -> RangeGraph:
  """Inline inexpensive private stores at their reads, including inside nested control graphs."""

  @cache
  def graph(g: RangeGraph) -> RangeGraph:
    return g.with_roots(run(g.roots))

  def run(roots: Sequence[RangeNode]) -> list[RangeNode]:
    order = statement_order(roots)
    uses: dict[RangeNode, list[tuple[RangeNode, RangeNode, tuple[RangeNode, ...]]]] = defaultdict(list)
    for consumer in (node for node in order if node.op == RangeOp.STORE):
      seen = set()
      stack = [(node, consumer.args[3:]) for node in consumer.args[1:]]
      while stack:
        node, loops = stack.pop()
        if (node, loops) in seen:
          continue
        seen.add((node, loops))
        if node.op == RangeOp.INDEX and node.args[0].op == RangeOp.STORE:
          uses[node.args[0]].append((consumer, node, loops))
        if node.op == RangeOp.REDUCE:
          stack.append((node.args[0], loops))
          stack.extend((arg, (*loops, *node.args[2:])) for arg in node.args[1:])
        else:
          stack.extend((arg, loops) for arg in scalar_args(node))

    place, overwritten = {node: i for i, node in enumerate(order)}, _overwritten(order)

    def late(consumer: RangeNode, value: RangeNode) -> bool:
      """Whether ``consumer`` would read an entry other than the one it writes from a buffer that is updated by then."""
      reads = (n for n in toposort((value,), scalar_args) if n.op == RangeOp.INDEX and n.args[1] is not consumer.args[1])
      return any(overwritten.get(buffer_of(read.args[0]), math.inf) <= place[consumer] for read in reads)

    memo: dict[RangeNode, RangeNode] = {}
    rewritten: dict[RangeNode, RangeNode] = {}
    eligible: set[RangeNode] = set()
    for node in order:
      args = tuple(rewritten[a] for a in node.args)
      attrs = node.attrs
      if node.op in CONTROL:
        attrs = dict(attrs)
        map_subgraphs(attrs, lambda g, _: graph(g))
      result = node if args == node.args and attrs is node.attrs else RangeNode(node.op, args, attrs, dtype=node.dtype)
      if node.op == RangeOp.STORE and (reads := uses.get(node)) and node not in roots:
        dest, pieces = _pieces(result)
        can = dest.attrs["kind"] == "private" and all(
          not is_update(piece) and affine_box(piece.args[1], piece.args[3:]) is not None for piece in pieces
        )
        # A copy of several pieces to the same positions would merge them back into a select at every entry; buffer sharing removes it instead.
        if len(pieces) > 1 and len(reads) == 1 and reads[0][0].args[2] is reads[0][1] and reads[0][0].args[1] is reads[0][1].args[1]:
          can = False
        if can:
          once = len(reads) == 1 and affine_box(reads[0][1].args[1], reads[0][2]) is not None
          if not once:
            body = pieces[0].args[2]
            stored = sum(_trips(piece.args[3:]) for piece in pieces)
            # Proofs need to see an index or a condition, and every reader of a single one computes the same entry.
            unpriced = body.op in (RangeOp.CONST, RangeOp.INDEX) or stored == 1 and not body.dtype.is_floating
            free = 0 if len(pieces) > 1 else math.inf if unpriced else _CONDITION_COST if body.dtype.is_bool else 0
            # Every reader computes the value again, in each loop that varies the position.
            nests = {(read, again, consumer) for consumer, read, loops in reads for again in [_repeated(loops, read.args[1])]}
            extra = max(sum(_trips(again) for _, again, _ in nests) - stored, 0)
            can = all(
              (cost := _cost(read_store(result, read.args[1], memo), read.args[1])) < math.inf
              and (cost <= free or cost * extra < _MEMORY_COST * stored)
              for _, read, _ in reads
            )
        if can and (not overwritten or not any(late(consumer, read_store(result, read.args[1], memo)) for consumer, read, _ in reads)):
          eligible.add(node)
      elif node.op == RangeOp.INDEX and node.args[0] in eligible:
        result = read_store(args[0], args[1], memo)
      elif node.op == RangeOp.RANGE and args != node.args:
        result = simplify(result, memo)  # as `_read` does to the values that vary with it
      rewritten[node] = result
    return [rewritten[root] for root in roots]

  return graph(stores)
