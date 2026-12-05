"""Remove private stores when indexed substitution costs less than storing and reloading them."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import replace

from ...ad.rules import ELEMENTWISE
from ...ir.program import ProgramOp
from ...ir.range import RangeGraph, RangeNode, RangeOp, alu, const, domain_of, length, toposort
from .symbolic import linear, simplify, substitute

_EXPENSIVE = frozenset(row.program for row in ELEMENTWISE.values() if row.expensive)
_MEMORY_COST = 4
_REGIONS = frozenset({RangeOp.SPARSE_CONTRACT, RangeOp.SCATTER_ADD})


def _scalar_args(node: RangeNode) -> tuple[RangeNode, ...]:
  return node.args[1:] if node.op == RangeOp.INDEX else () if node.op in (RangeOp.STORE, RangeOp.PARAM) else node.args


def affine_box(position: RangeNode, loops: Sequence[RangeNode]) -> tuple[dict[RangeNode, int], int] | None:
  """An invertible affine box, possibly reversed or gapped between its axes."""
  terms, offset = linear(position)
  if set(terms) != set(loops):
    return None
  span = 0
  for rng, stride in sorted(terms.items(), key=lambda pair: abs(pair[1])):
    size = length(domain_of(rng))
    if size is None or abs(stride) <= span:
      return None
    span += abs(stride) * max(size - 1, 0)
    if stride < 0:
      offset += stride * (size - 1)
  return terms, offset


def _pieces(node: RangeNode) -> tuple[RangeNode, list[RangeNode]]:
  pieces = []
  while node.op == RangeOp.STORE:
    pieces.append(node)
    node = node.args[0]
  return node, pieces[::-1]


def _read(store: RangeNode, position: RangeNode, memo: dict[RangeNode, RangeNode]) -> RangeNode:
  _, pieces = _pieces(store)
  value = None
  for piece in pieces:
    _, written, body, *loops = piece.args
    box = affine_box(written, loops)
    assert box is not None
    terms, offset = box
    at = simplify(alu(ProgramOp.MAXIMUM, position - offset, const(0)), memo)
    coords = {}
    # A larger stride need not be a multiple of the smaller axes' extents.
    for rng, stride in sorted(terms.items(), key=lambda pair: -abs(pair[1])):
      size = length(domain_of(rng))
      assert size is not None
      coord = at // abs(stride) % size if size else const(0)
      coords[rng] = size - 1 - coord if stride < 0 else coord
      at = at % abs(stride)
    moved = substitute(body, coords, memo=memo)
    if value is None:
      value = moved
    else:
      hit = alu(ProgramOp.EQ, substitute(written, coords, memo=memo), position)
      value = simplify(alu(ProgramOp.SELECT, hit, moved, value), memo)
  assert value is not None
  return value


def _cost(value: RangeNode, position: RangeNode) -> float:
  cost = 0
  for node in toposort((value,), _scalar_args, done=toposort((position,), _scalar_args)):
    if node.op == RangeOp.REDUCE or node.op in _EXPENSIVE or node.op in (RangeOp.CALL, RangeOp.CARRIED_LOOP):
      return math.inf
    if isinstance(node.op, RangeOp):
      if node.op not in (RangeOp.CONST, RangeOp.RANGE, RangeOp.INDEX):
        return math.inf
      cost += node.op == RangeOp.INDEX
    else:
      cost += 4 if node.op in (ProgramOp.DIV, ProgramOp.FLOORDIV, ProgramOp.MOD, ProgramOp.FLOORMOD) else 1
  return cost


def _trips(loops: Sequence[RangeNode]) -> float:
  return math.prod(math.inf if (size := length(domain_of(rng))) is None else size for rng in loops)


def inline_stores(stores: RangeGraph) -> RangeGraph:
  """Inline inexpensive private stores at their reads, including inside nested control graphs."""
  graphs: dict[RangeGraph, RangeGraph] = {}

  def graph(g: RangeGraph) -> RangeGraph:
    if g not in graphs:
      rewritten = run((*g.hoisted, *g.stores))
      graphs[g] = replace(g, hoisted=tuple(rewritten[: len(g.hoisted)]), stores=tuple(rewritten[len(g.hoisted) :]))
    return graphs[g]

  def run(roots: Sequence[RangeNode]) -> list[RangeNode]:
    order = toposort(roots)
    frozen = set(toposort(arg for node in order if node.op in _REGIONS for arg in node.args))
    uses: dict[RangeNode, list[tuple[RangeNode, RangeNode, tuple[RangeNode, ...]]]] = defaultdict(list)
    whole = {arg for node in order if node.op in (RangeOp.CALL, RangeOp.CARRIED_LOOP) for arg in node.args}
    for consumer in (node for node in order if node.op == RangeOp.STORE):
      seen = set()
      stack = [(node, consumer.args[3:]) for node in consumer.args[1:3]]
      while stack:
        node, loops = stack.pop()
        if (node, loops) in seen:
          continue
        seen.add((node, loops))
        if node.op == RangeOp.INDEX and node.args[0].op == RangeOp.STORE:
          uses[node.args[0]].append((consumer, node, loops))
        if node.op == RangeOp.REDUCE:
          stack.append((node.args[0], loops))
          stack.append((node.args[1], (*loops, *node.args[2:])))
        else:
          stack.extend((arg, loops) for arg in _scalar_args(node))

    memo: dict[RangeNode, RangeNode] = {}
    rewritten: dict[RangeNode, RangeNode] = {}
    eligible: set[RangeNode] = set()
    for node in order:
      if node in frozen:
        rewritten[node] = node
        continue
      args = tuple(rewritten[a] for a in node.args)
      attrs = node.attrs
      if node.op in (RangeOp.CALL, RangeOp.CARRIED_LOOP):
        attrs = dict(attrs)
        for key in ("body", "cond"):
          if attrs.get(key) is not None:
            attrs[key] = graph(attrs[key])
        if "branches" in attrs:
          attrs["branches"] = tuple(graph(g) for g in attrs["branches"])
      result = RangeNode(node.op, args, attrs, dtype=node.dtype)
      if node.op == RangeOp.STORE and (reads := uses.get(node)) and node not in whole and node not in roots:
        dest, pieces = _pieces(result)
        can = dest.attrs["kind"] == "private" and all(affine_box(piece.args[1], piece.args[3:]) is not None for piece in pieces)
        if can:
          once = len(reads) == 1 and affine_box(reads[0][1].args[1], reads[0][2]) is not None
          if not once:
            body = pieces[0].args[2]
            always = len(pieces) == 1 and (body.op in (RangeOp.CONST, RangeOp.INDEX) or body.dtype.is_bool)
            stored = sum(_trips(piece.args[3:]) for piece in pieces)
            extra = max(sum(_trips(loops) for _, _, loops in reads) - stored, 0)
            can = all(
              (cost := _cost(_read(result, read.args[1], memo), read.args[1])) < math.inf and (always or cost * extra < _MEMORY_COST * stored)
              for _, read, _ in reads
            )
        if can:
          eligible.add(node)
      elif node.op == RangeOp.INDEX and node.args[0] in eligible:
        result = _read(args[0], args[1], memo)
      rewritten[node] = result
    return [rewritten[root] for root in roots]

  return graph(stores)
