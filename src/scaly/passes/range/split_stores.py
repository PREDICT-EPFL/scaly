"""Split stores where their index maps, conditions and term counts change.

A store's static maps, such as a gather's table or a mask, rarely follow one rule over its whole box.
Each piece written here reads through affine positions where it can, through a smaller table where it
cannot, and under no condition that is the same at all of its points. It runs once before stores are
inlined, so that simple ones are recognized, and once after, on the maps that inlining composes.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from functools import cache

import numpy as np

from ...ir.program import ProgramOp
from ...ir.range import (
  CONTROL,
  AxisType,
  Carried,
  Compressed,
  Dense,
  RangeDomain,
  RangeGraph,
  RangeNode,
  RangeOp,
  alu,
  const,
  domain_of,
  fresh_ids,
  index,
  is_update,
  length,
  map_subgraphs,
  range_,
  store,
  table,
  toposort,
)
from ...ir.types import dtypes
from .index_map import periodic, runs
from .schedule import ScheduleTarget, expensive
from .symbolic import (
  TABULATE_LIMIT,
  bounds,
  box_of,
  combine,
  combine_value,
  from_box,
  intervals,
  is_const,
  is_table,
  linear,
  ranges,
  scalar_args,
  simplify,
  source_map,
  specialize,
  static,
  buffer_of,
  tabulate,
  values,
)

_MAX_COUNTS = 8
"""A sum splits by its term count only when at most this many counts occur, none above it."""
_ATOMS = frozenset({ProgramOp.DIV, ProgramOp.MOD, ProgramOp.LT, ProgramOp.LE, ProgramOp.EQ, ProgramOp.NE})


def _interval(cond: RangeNode, loops: Sequence[RangeNode]) -> tuple[RangeNode, tuple, float, float] | None:
  """The loop ``r`` that ``cond`` bounds, and ``base``, ``low`` and ``high`` such that it holds for ``low <= r - base < high``.

  ``cond`` is a conjunction of ``<``, ``<=`` and ``==`` between sums of loops and values that do not vary with ``r``.
  """
  pending, r, base, low, high = [cond], None, None, -math.inf, math.inf
  while pending:
    c = pending.pop()
    if c.op == ProgramOp.AND:
      pending.extend(c.args)
      continue
    if c.op not in (ProgramOp.LT, ProgramOp.LE, ProgramOp.EQ) or not c.args[0].dtype.is_integer:
      return None
    terms, offset = linear(c.args[1] - c.args[0])
    inner = max((t for t in terms if t in loops), key=list(loops).index, default=None)
    if (
      inner is None
      or r not in (None, inner)
      or abs(sign := terms.pop(inner)) != 1
      or any(not ranges(t) <= set(loops[: list(loops).index(inner)]) for t in terms)
    ):
      return None
    # The atom holds when sign * r + the rest is positive (<), non-negative (<=) or zero (==).
    rest = tuple(sorted(((t, -sign * k) for t, k in terms.items()), key=hash))
    if base not in (None, rest):
      return None
    r, base, point = inner, rest, -sign * offset
    if c.op == ProgramOp.EQ:
      low, high = max(low, point), min(high, point + 1)
    elif sign == 1:
      low = max(low, point + (c.op == ProgramOp.LT))
    else:
      high = min(high, point + (c.op == ProgramOp.LE))
  if r is None or base is None or not isinstance(domain_of(r), Dense) or low >= high:
    return None
  return r, base, low, high


def _count_axis(free: tuple[RangeNode, ...], counts: np.ndarray) -> tuple[RangeNode, np.ndarray] | None:
  """The one range ``counts`` varies along, with its counts along it, if they are few and small."""
  varying = [axis for axis in range(counts.ndim) if not (counts == counts.take([0], axis=axis)).all()]
  if len(varying) != 1:
    return None
  line = np.moveaxis(counts, varying[0], 0).reshape(counts.shape[varying[0]], -1)[:, 0]
  return (free[varying[0]], line) if len(np.unique(line)) <= _MAX_COUNTS and line.max() <= _MAX_COUNTS else None


def _rows(position: RangeNode) -> tuple[tuple[RangeNode, ...], np.ndarray]:
  """A static position at every point of its free ranges."""
  free, shape = box_of((position,))
  (rows,) = tabulate((position,), free, shape)
  return free, rows


def split_stores(g: RangeGraph, *, inlined: bool = False, mapped: bool = False) -> RangeGraph:
  """Split every store of ``g`` outside sparse regions, and of the graphs nested in it, or only those ``mapped`` calls feed."""
  ids = fresh_ids(g.roots)
  memo: dict[RangeNode, RangeNode] = {}

  def axis_over(domain: RangeDomain, *args: RangeNode, axis_type: AxisType = AxisType.LOOP) -> RangeNode:
    return range_(next(ids), domain, *args, axis_type=axis_type)

  def replaced(node: RangeNode, mapping: dict[RangeNode, RangeNode]) -> RangeNode:
    return specialize(node, mapping, memo=memo)

  def split(node: RangeNode) -> RangeNode:
    """Compress a store's static index maps into tiled nests, branch regions and affine pieces.

    A static selection groups its points by branch, so inactive reads disappear before their maps
    are compressed. Reordering these independent stores preserves each scalar expression's order.
    Pieces write the same buffer one after another and the last store is returned.
    """
    if any(length(domain_of(r)) == 0 for r in node.args[3:]):
      return node
    node = simplify(node, memo)
    dest, position, value, *loops = node.args
    if unit := {r: const(0) for r in loops if length(domain_of(r)) == 1}:
      moved = replaced(node, unit)
      node = store(dest, moved.args[1], moved.args[2], [r for r in loops if r not in unit])
      dest, position, value, *loops = node.args
    # Store removal needs an affine write box to inline predicates at their reads.
    if node.dtype == dtypes.bool_:
      return node
    if dest.op == RangeOp.PARAM and dest.attrs["kind"] == "private" and value.op == RangeOp.INDEX:
      return node
    scalar_nodes = toposort((position, value), lambda n: () if n.op == RangeOp.STORE else n.args)
    pointers = []
    by_count: tuple[np.ndarray, RangeNode, RangeNode, np.ndarray] | None = None
    for reduction in scalar_nodes:
      if reduction.op != RangeOp.REDUCE:
        continue
      for q in reduction.args[2:]:
        domain = domain_of(q)
        if not isinstance(domain, Compressed) or not static(q.args[0]) or not ranges(q.args[0]) <= set(loops):
          continue
        if math.prod(bounds(r)[1] - bounds(r)[0] + 1 for r in ranges(q.args[0])) > TABULATE_LIMIT:
          continue
        free, rows = _rows(q.args[0])
        ptr = np.asarray(domain.ptr, dtype=np.int64)
        counts = ptr[rows + 1] - ptr[rows]
        start, body = reduction.args[:2]
        # Entries with at most one source each, such as the stages of a scatter that repeats only at its
        # ends, read it directly instead of through row pointers as long as the piece. An entry without a
        # source reads another's under the mask, which is in bounds when the body depends on its entry only
        # through the source.
        if len(reduction.args) == 3 and counts.max() <= 1 and (counts.all() or ranges(body).isdisjoint(free)):
          value = combine_value(reduction.attrs["kind"], start, replaced(body, {q: source_map(ptr[rows], counts > 0, free)}))
          return split(replaced(node, {reduction: alu(ProgramOp.SELECT, from_box(counts > 0, free), value, start)}))
        if reduction.attrs["kind"] == "add" and (counts == counts.flat[0]).all():
          piece = axis_over(Dense(int(counts.flat[0])), axis_type=q.attrs["axis_type"])
          at = piece + from_box(ptr[rows], free)
        elif len(held := np.unique(rows)) + 1 < len(ptr):
          widths = ptr[held + 1] - ptr[held]
          compact = np.concatenate(([0], np.cumsum(widths)))
          piece = axis_over(Compressed(tuple(map(int, compact))), from_box(np.searchsorted(held, rows), free), axis_type=q.attrs["axis_type"])
          entries = np.repeat(ptr[held] - compact[:-1], widths) + np.arange(compact[-1])
          at = from_box(entries, (piece,))
        else:
          pointers.extend(index(table(ptr), q.args[0] + offset) for offset in (0, 1))
          if reduction.attrs["kind"] == "add" and len(reduction.args) == 3 and by_count is None and (axis := _count_axis(free, counts)):
            by_count = (ptr, q, *axis)
          continue
        moved = RangeNode(
          RangeOp.REDUCE,
          (*(replaced(a, {q: at}) for a in reduction.args[:2]), *(piece if r is q else r for r in reduction.args[2:])),
          reduction.attrs,
          dtype=reduction.dtype,
        )
        return split(replaced(node, {reduction: moved}))
    scalar_nodes = toposort((position, value), lambda n: () if n.op == RangeOp.STORE else n.args[:1] if n.op == RangeOp.REDUCE else n.args)
    scalar_nodes += toposort(pointers)
    keep_box = (
      not inlined
      and buffer_of(dest).attrs["kind"] == "private"
      and any(a.op in (RangeOp.STORE, RangeOp.CALL, RangeOp.CARRIED_LOOP) for a in scalar_nodes)
    )
    # The splits below assume static extents, so a loop with a runtime trip count and the loops its count reads stay whole.
    pinned = {q for r in loops if isinstance(domain_of(r), Carried) and r.args for q in (r, *ranges(r.args[0]))}

    def write_piece(
      out: RangeNode, axis: RangeNode, at: RangeNode, replacement: Sequence[RangeNode], predicates: dict[RangeNode, RangeNode]
    ) -> RangeNode:
      moved = replaced(node, {**predicates, axis: at})
      kept = [q for loop in loops for q in (replacement if loop is axis else (loop,))]
      return split(store(out, moved.args[1], moved.args[2], kept))

    # A sum whose term count varies along one loop alone, such as a Hessian's diagonal entries taking one
    # more term in every stage, splits that loop by count, and each piece adds its few terms written out.
    if by_count is not None and not keep_box and by_count[2] not in pinned:
      ptr, summed, r, line = by_count
      out = dest
      for count in np.unique(line):
        entries = np.flatnonzero(line == count)
        piece = axis_over(Dense(len(entries))) if len(entries) > 1 else None
        moved = replaced(node, {r: const(int(entries[0])) if piece is None else from_box(entries, (piece,))})
        sums = toposort((moved.args[2],), lambda n: () if n.op == RangeOp.STORE else n.args)
        # A piece that selects no term, as where nothing lands, has lost the sum.
        # Another sum may have the same row pointers, such as the inner one of two equal gathers, so the range's id decides.
        reduction = next((n for n in sums if n.op == RangeOp.REDUCE and len(n.args) == 3 and n.args[2].attrs["id"] == summed.attrs["id"]), None)
        if reduction is not None:
          start, body, inner = reduction.args
          free, rows = _rows(inner.args[0])
          # The sum starts at its first term rather than adding it to a zero start.
          first, total = from_box(ptr[rows], free), None if is_const(start) and start.attrs["value"] == 0 else start
          for term in range(int(count)):
            value = replaced(body, {inner: first + term})
            total = value if total is None else alu(ProgramOp.ADD, total, value)
          moved = replaced(moved, {reduction: start if total is None else total})
        kept = [x for loop in loops for x in (((piece,) if piece is not None else ()) if loop is r else (loop,))]
        out = split(store(out, moved.args[1], moved.args[2], kept))
      return out

    for r in loops:
      n = length(domain_of(r))
      atoms = [
        a
        for a in scalar_nodes
        if not a.dtype.is_floating and (a.op in _ATOMS or a.op == RangeOp.INDEX and is_table(a.args[0])) and ranges(a) == {r} and static(a)
      ]
      if not atoms or n is None or n > TABULATE_LIMIT or r in pinned:
        continue
      conditions = list(
        dict.fromkeys(a.args[0] for a in reversed(scalar_nodes) if a.op == ProgramOp.SELECT and ranges(a.args[0]) == {r} and static(a.args[0]))
      )
      if conditions and not keep_box and all(c.op == ProgramOp.LT and c.args[0] is r and is_const(c.args[1]) for c in conditions):
        out = dest
        for start, stop, facts in reversed(intervals(r, conditions, n, n)):
          if stop - start == 1:
            out = write_piece(out, r, const(start), (), facts)
          else:
            piece = axis_over(Dense(stop - start))
            out = write_piece(out, r, piece + start, (piece,), facts)
        return out
      if conditions:
        arithmetic = [
          a for a in scalar_nodes if a.op == RangeOp.REDUCE or a.dtype.is_floating and isinstance(a.op, ProgramOp) and a.op != ProgramOp.SELECT
        ]
        cheap = len(arithmetic) <= ScheduleTarget.indexed_assembly_ops and not any(map(expensive, arithmetic))

        def pays(pieces: list[tuple[np.ndarray, dict[RangeNode, RangeNode], RangeNode]]) -> bool:
          # Cheap work must outweigh the loops it is divided over. A single entry needs none.
          loops_cost = sum(1 if len(entries) == 1 else ScheduleTarget.piece_min_run for entries, _, _ in pieces)
          return len(pieces) == 1 or not keep_box and (not cheap or loops_cost <= n)

        pieces = [(np.arange(n), {}, node)]
        for cond, mask in zip(conditions, tabulate(conditions, (r,), (n,)), strict=True):
          divided = []
          for entries, facts, body in pieces:
            if cond not in toposort(body.args[1:3], scalar_args):
              divided.append((entries, facts, body))
              continue
            for truth in (False, True):
              kept = entries[mask[entries] == truth]
              if kept.size:
                known = {cond: const(truth, dtypes.bool_)}
                divided.append((kept, {**facts, **known}, replaced(body, known)))
          pieces = divided
          if not pays(pieces):
            break
        if len(pieces) == 1 and (facts := pieces[0][1]):
          return split(replaced(node, facts))
        if len(pieces) > 1 and pays(pieces):
          out = dest
          for entries, facts, _ in pieces:
            if len(entries) == 1:
              out = write_piece(out, r, const(int(entries[0])), (), facts)
            else:
              piece = axis_over(Dense(len(entries)))
              out = write_piece(out, r, from_box(entries, (piece,)), (piece,), facts)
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
            outer, inner = axis_over(Dense((stop - start) // width)), axis_over(Dense(width))
            at, replacement = outer * width + inner + start, [outer, inner]
          else:
            piece = axis_over(Dense(hi - lo))
            at, replacement = piece + lo, [piece]
          out = write_piece(out, r, at, replacement, {})
        return out
      cuts = {n}
      for a, entries in zip(atoms, data, strict=True):
        cuts |= {0, *(np.flatnonzero(np.diff(entries)) + 1).tolist()} if a.dtype == dtypes.bool_ else {start for start, _ in runs(entries)}
      cuts = sorted(cuts)
      if not 2 < len(cuts) <= 9 or (len(cuts) - 1) * ScheduleTarget.piece_min_run > n:
        # Cut out every run that pays for two more loops at once, since splitting the rest again nests one call per run.
        long = [pair for pair in itertools.pairwise(cuts) if pair[1] - pair[0] >= 3 * ScheduleTarget.piece_min_run]
        cuts = sorted({0, n}.union(*long))
        if len(cuts) <= 2:
          continue
      out = dest
      for start, stop in itertools.pairwise(cuts):
        if stop - start > 1:
          piece = axis_over(Dense(stop - start))
          out = write_piece(out, r, piece + start, (piece,), {})
        else:
          out = write_piece(out, r, const(start), (), {})
      return out
    # Selections on where a loop is against outer loops or runtime values, such as a triangle and its diagonal, cut the
    # loop where they change. A diagonal alone overwrites the whole nest computed without it, so both pieces keep
    # affine boxes; pieces with a runtime trip have none.
    held = {
      cond: found
      for cond in dict.fromkeys(a.args[0] for a in scalar_nodes if a.op == ProgramOp.SELECT)
      if not static(cond) or len(ranges(cond)) > 1
      if (found := _interval(cond, loops)) is not None and found[0] not in pinned
    }
    for cond, (r, base, low, high) in held.items():
      size = length(domain_of(r))
      family = {c: (lo, hi) for c, (q, b, lo, hi) in held.items() if (q, b) == (r, base)}
      cuts = sorted({at for span in family.values() for at in span if math.isfinite(at)})
      places = [combine(dict(base), int(at)) for at in cuts]
      if size is None or not inlined and not all(map(static, places)) or not all(0 <= bounds(at)[0] <= bounds(at)[1] <= size for at in places):
        continue
      if high == low + 1 and (keep_box or len(family) == 1):
        out = write_piece(dest, r, r, (r,), {cond: const(False, dtypes.bool_)})
        return write_piece(out, r, combine(dict(base), int(low)), (), {cond: const(True, dtypes.bool_)})
      if keep_box or len(cuts) > 3:
        continue
      out = dest
      for start, stop, at, end in zip([-math.inf, *cuts], [*cuts, math.inf], [const(0), *places], [*places, const(size)], strict=True):
        facts = {c: const(lo <= start and stop <= hi, dtypes.bool_) for c, (lo, hi) in family.items()}
        if stop - start == 1:
          out = write_piece(out, r, at, (), facts)
        else:
          trip = simplify(end - at, memo)
          piece = axis_over(
            Dense(int(stop - start)) if math.isfinite(stop - start) else Carried(size, trip=True), *([] if math.isfinite(stop - start) else [trip])
          )
          out = write_piece(out, r, at + piece, (piece,), facts)
      return out
    return node

  @cache
  def graph(g: RangeGraph) -> RangeGraph:
    order = toposort(g.roots)
    skipped = {a for n in order if n.op == RangeOp.SPARSE_CONTRACT for a in n.args}
    if mapped:
      fed = {n for n in order if n.op == RangeOp.CALL}
      for n in order:
        if not fed.isdisjoint(n.args):
          fed.add(n)
      skipped.update(n for n in order if n not in fed)
    rewritten: dict[RangeNode, RangeNode] = {}
    for n in order:
      attrs = n.attrs
      if n.op in CONTROL:
        attrs = dict(attrs)
        map_subgraphs(attrs, lambda body, _: graph(body))
      args = tuple(rewritten[a] for a in n.args)
      result = n if args == n.args and attrs is n.attrs else RangeNode(n.op, args, attrs, dtype=n.dtype)
      rewritten[n] = split(result) if n.op == RangeOp.STORE and not is_update(n) and n not in skipped else result
    return g.with_roots([rewritten[n] for n in g.roots])

  return graph(g)
