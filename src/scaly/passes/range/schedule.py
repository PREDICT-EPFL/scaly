"""Schedule rolled Range IR axes for vector and scalar execution on one target."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from collections import Counter
from dataclasses import dataclass
from functools import cache
import math
from typing import ClassVar, Literal

from ...ad.rules import ELEMENTWISE
from ...ir.range import (
  CONTROL,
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
  is_update,
  length,
  map_subgraphs,
  param,
  fresh_ids,
  range_,
  store,
  toposort,
)
from ...ir.program import ProgramOp
from ...ir.types import dtypes
from ...utils.names import NameScope
from .symbolic import (
  bounds,
  combine,
  flat,
  is_const,
  is_table,
  linear,
  ranges,
  replace_ranges,
  scalar_args,
  simplify,
  specialize,
  static,
  buffer_of,
  stride,
  substitute,
)

_COSTLY = frozenset({ProgramOp.DIV}) | frozenset(row.program for row in ELEMENTWISE.values() if row.expensive)


def expensive(n: RangeNode) -> bool:
  return n.op == RangeOp.REDUCE or n.dtype.is_floating and n.op in _COSTLY


@dataclass(frozen=True, slots=True)
class ScheduleTarget:
  """What the scheduler targets.

  ``vector_width`` is the SIMD width in lanes, ``"auto"`` to let the C compiler's target choose it.
  ``scalarize_budget`` caps the scalar operations a scalarized nest
  and stores a graph may write out, ``unroll_budget`` the arithmetic and result stores of a static carried loop,
  and ``copy_budget`` the entries of a strided operand a scalar sum copies to make its reads contiguous.
  """

  vector_width: Literal["auto", 1, 2, 4, 8] = 1
  scalarize_budget: int = 4096
  unroll_budget: int = 256
  copy_budget: int = 4096
  l1_bytes: int = 32 * 1024  # Interchange only when the reduction's working set exceeds L1.
  piece_min_run: ClassVar[int] = 4  # Amortize the overhead of an extra loop.
  indexed_assembly_ops: ClassVar[int] = 2  # A cheap assembly can afford its index table.
  copied_body_nodes: ClassVar[int] = 16384  # Keep a map whole when cutting it would copy more of its body.

  @property
  def width(self) -> int:
    """Width for static scheduling decisions. Auto vector loops use the C target's lane count."""
    return 4 if self.vector_width == "auto" else self.vector_width

  @property
  def mapped_width(self) -> int:
    """Minimum mapped trip count eligible for vectorization."""
    return 2 if self.vector_width == "auto" else self.vector_width


def _product(value: RangeNode) -> tuple[RangeNode, RangeNode] | None:
  if (
    value.op == RangeOp.REDUCE
    and value.dtype.is_floating
    and value.attrs["kind"] == "add"
    and len(value.args) == 3
    and isinstance(domain_of(value.args[2]), Dense)
    and value.args[1].op == ProgramOp.MUL
  ):
    a, b = value.args[1].args
    if a.op == b.op == RangeOp.INDEX:
      return a, b
  return None


def _store_product(value: RangeNode) -> tuple[RangeNode, tuple[RangeNode, RangeNode]] | None:
  for n in toposort((value,), lambda a: () if a.op == RangeOp.REDUCE else scalar_args(a)):
    if (operands := _product(n)) is not None:
      return n, operands
  return None


GROUP_WIDTH = 4  # neighbouring outputs computed together, and the most lanes one register of a group holds
LANE_GROUPS = (4 * GROUP_WIDTH, 2 * GROUP_WIDTH, GROUP_WIDTH)
GROUP_SIZE = LANE_GROUPS[0]  # A register waits for its last addition, so narrow groups take several rows to keep other registers busy meanwhile.


def _reads(value: RangeNode) -> list[RangeNode]:
  return [n for n in toposort((value,), scalar_args) if n.op == RangeOp.INDEX and not is_table(n.args[0])]


def _independent(store: RangeNode, r: RangeNode) -> bool:
  """Whether no two steps of ``r`` write the same entry, or read an entry that another writes."""
  position, loops = store.args[1], store.args[3:]
  if any(buffer_of(n.args[0]) is buffer_of(store.args[0]) and n.args[1] is not position for n in _reads(store.args[2])):
    return False
  step = stride(position, r)
  if step is None or step <= 0:
    return False
  at = loops.index(r)
  residual = substitute(position, {a: const(0) for a in loops[: at + 1]})
  low, high = bounds(residual)
  span = length(domain_of(r))
  return high - low < step or (
    step == 1 and span is not None and all((s := stride(position, a)) is not None and s % span == 0 for a in loops[at + 1 :])
  )


def _scalar_outer_args(node: RangeNode) -> tuple[RangeNode, ...]:
  return () if node.op == RangeOp.REDUCE else scalar_args(node)


def reduction_groups(value: RangeNode, axis: RangeNode) -> tuple[RangeNode, ...]:
  """Sums over terms shared by all points of the axis, with both shared and varying loads."""
  groups = []
  for node in toposort((value,), _scalar_outer_args):
    if node.op != RangeOp.REDUCE or not node.dtype.is_floating or node.attrs["kind"] not in ("add", "sub") or len(node.args) != 3:
      continue
    _, term, k = node.args
    if axis not in ranges(term) or any(axis in ranges(limit) for limit in k.args):
      continue
    nodes = toposort((term,), scalar_args)
    if any(n.op in (RangeOp.REDUCE, ProgramOp.PRINT) for n in nodes):
      continue
    reads = tuple(n for n in nodes if n.op == RangeOp.INDEX and n.dtype.is_floating and k in ranges(n))
    if any(axis not in ranges(read) for read in reads) and any(axis in ranges(read) for read in reads):
      groups.append(node)
  return tuple(groups)


def reads_neighbours(value: RangeNode, axis: RangeNode) -> bool:
  """Whether neighbouring points of the axis share each read or read neighbouring entries, so that one register holds them."""
  positions = (n.args[1] for n in toposort((value,), scalar_args) if n.op == RangeOp.INDEX)
  # A cast that promises bounds does not change which entry is read.
  return all(stride(at.args[0] if "bounds" in at.attrs else at, axis) in (0, 1) for at in positions)


def _every_entry(test: RangeNode, uses: Counter[RangeNode], rewritten: dict[RangeNode, RangeNode]) -> RangeNode | None:
  """``max(x) < b`` as the same test of every entry, which the first failing entry decides.

  The maximum may first go through negations and arithmetic with finite constants. Rounded or not, these keep the
  order of the entries and turn no number into NaN, and a NaN entry fails the test in both forms. That is why
  ``max(x) >= b`` is not rewritten: one entry could pass while a NaN makes the maximum fail.
  """
  if ranges(test):
    return None
  for side, value in enumerate(test.args):
    path, kind = [], ("max", "min")[side]
    while uses[value] == 1 and value.dtype.is_floating and value.op != RangeOp.REDUCE:
      inner = next((i for i, a in enumerate(value.args) if not is_const(a)), None)
      constants = [a.dtype.numpy().type(a.attrs["value"]) for a in value.args if is_const(a)]
      if inner is None or len(value.args) != len(constants) + 1 or not all(map(math.isfinite, constants)):
        break
      if value.op in (ProgramOp.MUL, ProgramOp.DIV) and constants[0] and (value.op == ProgramOp.MUL or not inner):
        falls = constants[0] < 0
      elif value.op in (ProgramOp.ADD, ProgramOp.SUB, ProgramOp.NEG):
        falls = value.op == ProgramOp.NEG or value.op == ProgramOp.SUB and inner == 1
      else:
        break
      kind = {"max": "min", "min": "max"}[kind] if falls else kind
      path.append((value, inner))
      value = value.args[inner]
    if value.op != RangeOp.REDUCE or uses[value] != 1 or value.attrs["kind"] != kind:
      continue
    terms = []
    for term in (rewritten[a] for a in value.args[:2]):
      for step, inner in reversed(path):
        term = RangeNode(step.op, tuple(term if i == inner else a for i, a in enumerate(step.args)), step.attrs, dtype=step.dtype)
      terms.append(alu(ProgramOp(test.op), *((term, rewritten[test.args[1]]) if side == 0 else (rewritten[test.args[0]], term))))
    return RangeNode(RangeOp.REDUCE, (*terms, *(rewritten[r] for r in value.args[2:])), {"kind": "all"}, dtype=dtypes.bool_)
  return None


def _nested(attrs, visit, active: bool, strides: tuple[int, ...] = ()) -> None:
  outer_vector = "range" in attrs and attrs["range"].attrs["axis_type"] == AxisType.VECTOR
  map_subgraphs(attrs, lambda g, key: visit(g, active or (outer_vector and key != "branches"), strides if key == "body" else ()))


def schedule(stores: RangeGraph, target: ScheduleTarget, *, names: NameScope, templates: Callable[[str], RangeGraph] | None = None) -> RangeGraph:
  """``stores`` with each range given the axis type ``target`` favours."""

  ids = fresh_ids(stores.roots)

  def fresh(size: int, axis_type: AxisType = AxisType.LOOP) -> RangeNode:
    return range_(next(ids), Dense(size), axis_type=axis_type)

  def materialize(value: RangeNode, axes: Sequence[RangeNode], coords: Sequence[RangeNode], name: str) -> RangeNode:
    sizes = [length(domain_of(r)) or 0 for r in axes]
    buf = param(names.allocate(name), math.prod(sizes), value.dtype, "private")
    at = simplify(flat(axes, sizes))
    return index(store(buf, at, value, axes), at if coords is axes else simplify(flat(coords, sizes)))

  @cache
  def graph(g: RangeGraph, active: bool, strides: tuple[int, ...] = (), *, prepare: bool) -> RangeGraph:
    return g.with_roots(run(g.roots, active, prepare, dict(zip(g.inputs, strides))))

  def split(n: RangeNode, *, short_only: bool = False) -> RangeNode:
    store = n.op == RangeOp.STORE
    head = 3 if store else 2
    value, loops = n.args[head - 1], n.args[head:]
    if not loops:
      return n
    if short_only and (target.width == 1 or value.op == RangeOp.INDEX):
      return n
    operands = n.args[head - 2 : head]
    bound = set(loops)
    divisors: dict[RangeNode, int] = {}
    for a in toposort(operands, lambda a: () if a.op == RangeOp.STORE else a.args):
      if a.op in (ProgramOp.DIV, ProgramOp.MOD) and a.args[0] in bound and is_const(a.args[1]):
        r, divisor = a.args[0], int(a.args[1].attrs["value"])
        if isinstance(domain := domain_of(r), Dense) and 1 < divisor < domain.length:
          divisors[r] = math.lcm(divisors.get(r, 1), divisor)
    for r in loops:
      size, width = length(domain_of(r)), divisors.get(r)
      if size is None or width is None or width >= size or size % width:
        continue
      if short_only and (width >= target.width or size // width < target.width):
        continue
      vector = r.attrs["axis_type"] == AxisType.VECTOR
      if vector and width < target.width and value.op == RangeOp.INDEX:
        continue
      axis_type = AxisType.LOOP if store else AxisType.REDUCE
      outer, inner = fresh(size // width, axis_type), fresh(width, axis_type)
      if vector and (width >= target.width or target.vector_width == "auto"):
        inner = RangeNode(inner.op, inner.args, {**r.attrs, "id": inner.attrs["id"], "domain": domain_of(inner)}, dtype=inner.dtype)
      mapping = {r: outer * width + inner}
      axes = []
      for q in loops:
        if q is r:
          axes.extend((outer, inner))
        else:
          moved_axis = specialize(q, mapping) if q.args else q
          if moved_axis is not q:
            mapping[q] = moved_axis
          axes.append(moved_axis)
      moved = RangeNode(
        n.op,
        (*n.args[: head - 2], *(specialize(a, mapping) for a in operands), *axes),
        n.attrs,
        dtype=n.dtype,
      )
      return split(moved, short_only=short_only)
    return n

  below: dict[RangeNode, int] = {}  # bit 1: costly work below, bit 2: a reduction below

  def place_invariants(n: RangeNode) -> RangeNode:
    for a in toposort(n.args[1:3], scalar_args, done=below):
      flags = (a.op == RangeOp.REDUCE) << 1 | expensive(a)
      for b in scalar_args(a):
        flags |= below[b]
      below[a] = flags
    # Work moves out of a loop of the store or, in a store without loops, out of a reduction.
    if not (below[n.args[1]] | below[n.args[2]]) & (1 if len(n.args) > 3 else 2):
      return n
    # Splitting a flat coordinate can expose invariance that range propagation could not see.
    dest, position, value, *loops = split(n).args
    costly = set()
    for a in toposort((position, value), scalar_args):
      if expensive(a) or a.dtype.is_floating and any(b in costly for b in scalar_args(a)):
        costly.add(a)

    pending = [(a, tuple(loops)) for a in (position, value)]
    seen = set()
    placements: dict[RangeNode, tuple[RangeNode, ...]] = {}
    while pending:
      a, enclosing = pending.pop()
      if (a, enclosing) in seen:
        continue
      seen.add((a, enclosing))
      if a in costly:
        free = ranges(a)
        needed = tuple(r for r in enclosing if r in free)
        if (
          needed
          and len(needed) == len(free)
          and any(r not in free and length(domain_of(r)) != 1 for r in enclosing[: enclosing.index(needed[-1])])
          and all(isinstance(d := domain_of(r), Dense) and d.length > 0 for r in enclosing)
        ):
          placements.setdefault(a, needed)
          enclosing = needed
      if a.op == RangeOp.REDUCE:
        start, body, *axes = a.args
        pending.extend(((start, enclosing), (body, (*enclosing, *axes))))
      else:
        pending.extend((arg, enclosing) for arg in scalar_args(a))
    if not placements:
      return n

    placed: dict[RangeNode, RangeNode] = {}
    for a in toposort(placements, scalar_args):
      if a not in placements:
        continue
      axes = placements[a]
      copied = [fresh(r.attrs["domain"].length) for r in axes]
      moved = substitute(substitute(a, placed), dict(zip(axes, copied, strict=True)))
      placed[a] = materialize(moved, copied, axes, "t_invariant")
    return RangeNode(n.op, (dest, substitute(position, placed), substitute(value, placed), *loops), n.attrs, dtype=n.dtype)

  def place_products(n: RangeNode, walked: set[RangeNode]) -> RangeNode:
    dest, position, value, *loops = n.args
    if target.width == 1 or any(not isinstance(d := domain_of(r), Dense) or d.length == 0 for r in loops):
      return n
    # A product inside another reduction, as in a norm of a matrix-vector product, may also be stored over that reduction's axes.
    # Scalar stores often share one value, so they walk it once between them.
    nodes = toposort((value,), lambda a: () if _product(a) is not None else scalar_args(a), done=() if loops else walked)
    walked.update(() if loops else nodes)
    products = [(a, operands) for a in nodes if (operands := _product(a)) is not None]
    enclosing = [r for a in nodes if a.op == RangeOp.REDUCE and _product(a) is None for r in a.args[2:] if isinstance(domain_of(r), Dense)]
    wide = [r for r in (*loops, *enclosing) if (length(domain_of(r)) or 0) >= target.width]
    if not wide or len(products) < 2:
      return n

    placed = {}
    for reduction, operands in products:
      free, k = ranges(reduction), reduction.args[2]
      if k.attrs["axis_type"] != AxisType.REDUCE or not free.issubset((*loops, *enclosing)):
        continue
      row = _outer_axis(n, reduction, operands, [r for r in wide if r in loops]) or next(
        (r for r in wide if r in enclosing and r in free and _strided_product(operands, k, r)), None
      )
      if row is None or not lane_eligible(reduction):
        continue
      axes = [r for r in (*loops, *enclosing) if r in free and r is not row] + [row]
      copied = [fresh(r.attrs["domain"].length) for r in axes]
      moved = substitute(reduction, dict(zip(axes, copied, strict=True)))
      placed[reduction] = materialize(moved, copied, axes, "t_product")
    return RangeNode(n.op, (dest, position, substitute(value, placed), *loops), n.attrs, dtype=n.dtype) if placed else n

  def run(roots: Sequence[RangeNode], active: bool, prepare: bool, input_strides: dict[RangeNode, int]) -> list[RangeNode]:
    order = toposort(roots)
    uses = Counter(a for n in order for a in n.args)
    regions = {a for n in order if is_update(n) or n.op == RangeOp.SPARSE_CONTRACT for a in ((n,) if is_update(n) else n.args)}
    names.occupied.update(n.attrs["name"] for n in order if n.op == RangeOp.PARAM)
    rewritten = {}
    divided = set()
    walked: set[RangeNode] = set()
    for n in order:
      args, attrs = tuple(rewritten[a] for a in n.args), n.attrs
      if n.op in CONTROL:
        attrs = dict(attrs)
        strides = tuple(attrs["strides"]) if "range" in attrs and attrs["range"].attrs["axis_type"] == AxisType.VECTOR else ()
        _nested(attrs, lambda g, vector, steps: graph(g, vector, steps, prepare=prepare), active, strides)
      result = n if args == n.args and attrs is n.attrs else RangeNode(n.op, args, attrs, dtype=n.dtype)
      if prepare:
        if n.op in (ProgramOp.DIV, ProgramOp.MOD) and args[0].op == RangeOp.RANGE and is_const(args[1]):
          divided.add(args[0])
        if n.op == RangeOp.REDUCE and any(axis in divided for axis in args[2:]):
          result = split(result)
        if n.op == RangeOp.STORE and n not in regions:
          result = place_products(split(place_invariants(result), short_only=True), walked)
        if n.op in (ProgramOp.LT, ProgramOp.LE):
          result = _every_entry(n, uses, rewritten) or result
        rewritten[n] = result
        continue
      if n.op == RangeOp.STORE:
        result = split(result)
        if n not in regions:
          result = contraction(result, active)
        result = stage_reads(result, input_strides)
      rewritten[n] = result
    return [rewritten[n] for n in roots]

  def copy(read: RangeNode, loops: Sequence[RangeNode], contiguous: RangeNode) -> RangeNode:
    axes = [r for r in loops if r in ranges(read.args[1]) and r is not contiguous] + [contiguous]
    mapping = {
      r: RangeNode(r.op, r.args, {**r.attrs, "axis_type": AxisType.LOOP}, dtype=r.dtype) for r in axes if r.attrs["axis_type"] == AxisType.REDUCE
    }
    return materialize(substitute(read, mapping), [mapping.get(r, r) for r in axes], axes, "t_transpose")

  def overflows(reduction: RangeNode, loops: Sequence[RangeNode]) -> bool:
    """Whether a sum steps over the rows of operands that do not fit in the L1 cache, so that taking it row by row reads them in order."""
    if math.prod(length(domain_of(r)) or GROUP_SIZE + 1 for r in loops) <= GROUP_SIZE:
      return False  # A lone group takes one pass over its terms with four lanes, and at most four with one.
    reads = _reads(reduction)
    entries: Counter[RangeNode] = Counter()
    for read in reads:
      entries[buffer_of(read.args[0])] += math.prod(length(domain_of(r)) or 1 for r in ranges(read))
    footprint = sum(min(count, source.attrs.get("size", count)) * source.dtype.itemsize for source, count in entries.items())
    return footprint > target.l1_bytes and any(abs(stride(a.args[1], reduction.args[2]) or 0) > 1 for a in reads)

  def accumulate(reduction: RangeNode, loops: Sequence[RangeNode]) -> RangeNode:
    """A read of ``reduction`` from a buffer that takes one term after another for a whole row of ``loops``."""
    start, body, *terms = reduction.args
    kind = reduction.attrs["kind"]
    initial, at = materialize(start, loops, loops, "t_product").args
    if is_const(start):
      entry = fresh(buffer_of(initial).attrs["size"])
      initial = store(buffer_of(initial), entry, start, (entry,))
    rows = {r: RangeNode(r.op, r.args, {**r.attrs, "axis_type": AxisType.LOOP}, dtype=r.dtype) for r in terms}
    update = substitute(alu(ProgramOp.NEG, body) if kind == "sub" else body, rows)
    return index(store(initial, at, update, (*loops[:-1], *rows.values(), loops[-1]), combine="add" if kind == "sub" else kind), at)

  def contraction(n: RangeNode, active: bool) -> RangeNode:
    dest, position, value, *loops = n.args
    if not loops:
      return n
    row = loops[-1]
    vectors = [r for r in loops if r.attrs["axis_type"] == AxisType.VECTOR]
    grouped = (
      reduction_groups(value, row)
      if isinstance(domain_of(row), (Dense, Carried))
      and (length(domain_of(row)) or 0) >= GROUP_WIDTH
      and not any(r is not row for r in vectors)
      and stride(position, row)
      else ()
    )
    if large := [r for r in grouped if overflows(r, loops)]:
      value = substitute(value, {r: accumulate(r, loops) for r in large})
      n = RangeNode(n.op, (dest, position, value, *loops), n.attrs, dtype=n.dtype)
      grouped = reduction_groups(value, row)
    if grouped:
      contiguous = stride(position, row) == 1 and reads_neighbours(value, row)
      if vectors and not contiguous:
        scalar = range_(row.attrs["id"], domain_of(row), *row.args)
        position, value = (substitute(a, {row: scalar}) for a in (position, value))
        loops[-1] = scalar
      # In a body that already runs in lanes, every output fills a register of its own.
      rows = (
        contiguous
        and not active
        and len(loops) > 1
        and isinstance(domain_of(loops[-2]), Dense)
        and _independent(n, loops[-2])
        and not any(loops[-2] in ranges(limit) for r in (row, *(n.args[2] for n in grouped)) for limit in r.args)
      )
      return RangeNode(n.op, (dest, position, value, *loops), {**n.attrs, "reduction_schedule": "rows" if rows else "registers"}, dtype=n.dtype)
    if active or vectors or any(not isinstance(domain_of(r), Dense) for r in loops) or (product := _store_product(value)) is None:
      return n
    reduction, operands = product
    k = reduction.args[2]
    replacements = {}
    for read in operands:
      at = read.args[1]
      reuse = math.prod(length(domain_of(r)) or 0 for r in loops if stride(at, r) == 0)
      small = math.prod(length(domain_of(r)) or 0 for r in ranges(at)) <= target.copy_budget
      if reuse >= 4 and abs(stride(at, k) or 0) > 1 and ranges(at) <= set((*loops, k)) and small:
        replacements[read] = copy(read, (*loops, k), k)
    return RangeNode(n.op, (dest, position, substitute(value, replacements), *loops), n.attrs, dtype=n.dtype) if replacements else n

  products: dict[RangeNode, tuple[RangeNode, ...]] = {}

  def products_below(value: RangeNode) -> tuple[RangeNode, ...]:
    """The reductions of a product below ``value``, in dependency order."""
    for node in toposort((value,), scalar_args, done=products):
      found = tuple(dict.fromkeys(p for a in scalar_args(node) for p in products[a]))
      products[node] = (*found, node) if _product(node) is not None else found
    return products[value]

  def stage_reads(n: RangeNode, input_strides: dict[RangeNode, int]) -> RangeNode:
    dest, position, body, *loops = n.args
    vectors = {r for r in loops if r.attrs["axis_type"] == AxisType.VECTOR}
    if target.vector_width == 1 or not (vectors or input_strides):
      return n
    staged = {}
    for value in products_below(body):
      operands = _product(value)
      if operands is None:
        continue
      k = value.args[2]
      if length(domain_of(k)) == 1 or k.attrs["axis_type"] == AxisType.VECTOR:
        continue
      for read, other in (operands, operands[::-1]):
        at, other_at = read.args[1], other.args[1]
        if stride(at, k) != 1:
          continue
        batch_strides = [stride(at, r) or 0 for r in vectors & ranges(at) if stride(other_at, r) == 0]
        if input_strides.get(other.args[0], 0) == 0:
          batch_strides.append(input_strides.get(read.args[0], 0))
        reuse = math.prod(length(domain_of(r)) or 0 for r in loops if r not in vectors and stride(at, r) == 0 and stride(other_at, r) != 0)
        if any(
          step > 1
          and (
            reuse >= 32
            or target.width >= 8
            and (byte_step := step * read.dtype.numpy().itemsize) >= 128
            and (step & (step - 1) == 0 or byte_step % 4096 == 0)
          )
          for step in batch_strides
        ):
          staged[read] = RangeNode(read.op, read.args, {**read.attrs, "stage_read": k.attrs["id"]}, dtype=read.dtype)
    return RangeNode(n.op, (dest, position, replace_ranges(body, staged), *loops), n.attrs, dtype=n.dtype) if staged else n

  prepared = graph(stores, False, prepare=True)
  return graph(_vectorize(prepared, target, templates), False, prepare=False)


def _strided_product(operands: tuple[RangeNode, RangeNode], k: RangeNode, j: RangeNode) -> bool:
  a, b = operands
  # A self-product reuses a transposed tile across rows.
  return any(abs(stride(read.args[1], k) or 0) > 1 for read in operands) or (
    a.args[0] is b.args[0] and any(stride(x.args[1], j) == 0 and abs(stride(y.args[1], j) or 0) > 1 for x, y in (operands, operands[::-1]))
  )


def _outer_axis(store: RangeNode, reduction: RangeNode, operands: tuple[RangeNode, RangeNode], candidates: Sequence[RangeNode]) -> RangeNode | None:
  for r in candidates:
    if r in ranges(reduction) and stride(store.args[1], r) == 1 and _strided_product(operands, reduction.args[2], r):
      if not any(a.op == RangeOp.INDEX and buffer_of(a.args[0]) is buffer_of(store.args[0]) for a in toposort((reduction,), scalar_args)):
        return r
  return None


def _blendable(condition: RangeNode) -> bool:
  predicates = toposort((condition,), lambda n: tuple(a for a in n.args if a.dtype.is_bool) if isinstance(n.op, ProgramOp) else ())
  return all(
    n.op in (ProgramOp.AND, ProgramOp.OR, ProgramOp.NOT)
    or n.op == RangeOp.INDEX
    and n.args[0].op == RangeOp.PARAM
    and n.args[0].attrs["kind"] == "input"
    or n.op in (ProgramOp.LT, ProgramOp.LE, ProgramOp.EQ, ProgramOp.NE)
    and n.args[0].dtype.is_floating
    for n in predicates
  )


def _constant_predicate(node: RangeNode, mapped_body: bool) -> bool:
  return static(node) and (mapped_body or not ranges(node))


def lane_eligible(value: RangeNode, *, mapped_body: bool = False) -> bool:
  """Whether lanes can compute ``value`` together, using only ops the vector emitter supports."""
  pending, seen = [(value, False)], set()
  while pending:
    n, predicate = pending.pop()
    if (n, predicate) in seen:
      continue
    seen.add((n, predicate))
    if (
      n.dtype.is_floating
      and n.dtype != value.dtype
      or n.op == ProgramOp.CAST
      and n.dtype.is_floating
      or not n.dtype.is_floating
      and not predicate
      and any(a.dtype.is_floating for a in n.args)
      and not _constant_predicate(n, mapped_body)
      or n.op == RangeOp.REDUCE
      and n.attrs["kind"] in {"max", "min"}
    ):
      return False
    if n.op == ProgramOp.SELECT and n.dtype.is_floating:
      condition = n.args[0]
      predicate = _blendable(condition)
      if not predicate and not _constant_predicate(condition, mapped_body):
        return False
      pending.append((condition, predicate and isinstance(condition.op, ProgramOp)))
      pending.extend((a, False) for a in n.args[1:])
    else:
      pending.extend((a, predicate and a.dtype.is_bool and isinstance(a.op, ProgramOp)) for a in scalar_args(n))
  return value.dtype.is_floating


def _vectorize(stores: RangeGraph, target: ScheduleTarget, templates: Callable[[str], RangeGraph] | None) -> RangeGraph:
  if target.vector_width == 1:
    return stores
  width = target.width
  mapped_width = target.mapped_width

  @cache
  def graph(g: RangeGraph, active: bool = False) -> RangeGraph:
    return g.with_roots(run(g.roots, active))

  eligible = cache(lane_eligible)

  @cache
  def local(value: RangeNode) -> list[RangeNode]:
    return toposort((value,), scalar_args)

  def choose(n: RangeNode, candidates: list[RangeNode]) -> RangeNode | None:
    _, position, value, *loops = n.args
    contiguous = next((r for r in candidates if stride(position, r) == 1), None)
    if contiguous is not None and (product := _store_product(value)) is not None:
      _, (left, right) = product
      if left.args[0] is right.args[0]:
        return contiguous
    for inner in local(value):
      reads = _product(inner)
      if reads is None:
        continue
      k = inner.args[2]
      for r in candidates:
        if r is loops[-1]:
          continue
        if any(
          stride(shared.args[1], r) == 0
          and (stride(data.args[1], r) or 0) > 0
          and stride(data.args[1], k) == 1
          and (stride(shared.args[1], k) == 1 or (length(domain_of(r)) or 0) > (length(domain_of(loops[-1])) or 0))
          for data, shared in (reads, reads[::-1])
        ):
          return r
    if contiguous is not None:
      return contiguous
    reads = [a.args[1] for a in local(value) if a.op == RangeOp.INDEX]
    return next((r for r in reversed(candidates) if any(stride(at, r) == 1 for at in reads)), candidates[-1] if candidates else None)

  def mapped(attrs) -> bool:
    g = attrs["body"]
    nodes = toposort(g.roots)
    stores = [n for n in nodes if n.op == RangeOp.STORE]
    if (
      any(n.op in CONTROL or is_update(n) for n in nodes)
      or any(r.op == RangeOp.RANGE and isinstance(domain_of(r), (Compressed, Carried)) for r in nodes)
      or any(not eligible(s.args[2], mapped_body=True) for s in stores)
      or len({n.dtype for n in nodes if n.dtype.is_floating}) != 1
      or any(not buf.dtype.is_floating for buf in g.outputs)
    ):
      return False
    shared = {buf for buf, step in zip(g.inputs, attrs["strides"], strict=True) if step == 0}
    if any(_product(n) is not None or n.op == RangeOp.INDEX and n.args[0] in shared for n in nodes):
      return True
    hoisted = set(toposort(g.hoisted))
    return not any(
      s not in hoisted
      and not any(a.op == RangeOp.REDUCE for a in local(s.args[2]))
      and any(stride(s.args[1], r) == 1 and (length(domain_of(r)) or 0) >= 2 * width for r in s.args[3:])
      for s in stores
    )

  def run(roots: Sequence[RangeNode], active: bool) -> list[RangeNode]:
    order = toposort(roots)
    stores = [n for n in order if n.op == RangeOp.STORE]
    reductions = [n for n in order if n.op == RangeOp.REDUCE]
    selected: set[RangeNode] = set()
    frozen = {r for n in order if is_update(n) or n.op == RangeOp.SPARSE_CONTRACT for r in toposort(n.args) if r.op == RangeOp.RANGE}
    conflicts: dict[RangeNode, set[RangeNode]] = {}
    for n in stores:
      loops = set(n.args[3:])
      if not loops:
        continue
      for r in loops:
        conflicts.setdefault(r, set()).update(loops - {r})
      if not eligible(n.args[2]):
        frozen.update(loops)
      for r in (*loops, *(r for a in local(n.args[2]) if a.op == RangeOp.REDUCE for r in a.args[2:])):
        if isinstance(domain_of(r), (Compressed, Carried)) and r.args:
          frozen.update(loops & ranges(r.args[0]))
    if not active:
      for n in stores:
        if len(n.args) == 3 or not eligible(n.args[2]):
          continue
        if n.args[2].op == RangeOp.INDEX:
          source = n.args[2].args[0]
          # The C preparation folds scalar callee layout copies into the callee's accesses.
          if n.args[0].attrs.get("kind") == "private" or (
            source.op == RangeOp.CALL and source.attrs.get("pure") and templates is not None and templates(source.attrs["callee"]).scalar_kernel
          ):
            continue
        _, position, value, *loops = n.args
        # Outputs next to each other fill registers without moving any operand, whatever the other loops offer.
        row = next((r for r in loops[-1:] if stride(position, r) == 1 and reduction_groups(value, r) and reads_neighbours(value, r)), None)
        candidates = [
          r
          for r in loops
          if r not in frozen
          and r.attrs["axis_type"] == AxisType.LOOP
          and not conflicts[r] & selected
          and isinstance(domain_of(r), (Dense, Mapped, SparseSlot))
          and (length(domain_of(r)) or 0) >= (mapped_width if isinstance(domain_of(r), Mapped) else min(width, GROUP_WIDTH) if r is row else width)
          and _independent(n, r)
        ]
        if candidates and (chosen := row if row in candidates else choose(n, candidates)) is not None:
          selected.add(chosen)

      def splits(n: RangeNode, r: RangeNode) -> bool:
        """Whether the sum may keep one partial sum per lane of its loop ``r``."""
        if not eligible(n.args[1]) or ranges(n) & selected or n.attrs.get("ordered") and not n.attrs.get("promoted"):
          return False
        return len(n.args) == 3 and (isinstance(domain_of(r), (Compressed, Carried)) or not ranges(n) and (length(domain_of(r)) or 0) >= 2 * width)

      # Sums that share a loop run in lanes together or not at all.
      loops = dict.fromkeys(r for n in reductions for r in n.args[2:] if r.attrs["axis_type"] == AxisType.REDUCE)
      selected |= {r for r in loops if all(splits(n, r) for n in reductions if r in n.args[2:])}
    offsets: dict[RangeNode, RangeNode] = {}
    for n in (r for r in reductions if r.attrs.get("promoted")):
      for r in n.args[2:]:
        if r not in selected or not isinstance(domain_of(r), Carried) or not r.args:
          continue
        for read in local(n.args[1]):
          if read.op != RangeOp.INDEX:
            continue
          position = read.args[1]
          while position.op == ProgramOp.CAST and position.dtype == position.args[0].dtype:
            position = position.args[0]
          terms, offset = linear(position)
          if terms.get(r) == 1 and not any(r in ranges(t) for t in terms if t is not r):
            origin = simplify(combine({t: c for t, c in terms.items() if t is not r}, offset))
            if origin.op == RangeOp.INDEX:
              offsets[r] = origin
              break
    rewritten: dict[RangeNode, RangeNode] = {}
    for node in toposort(roots, lambda n: (*n.args, offsets[n]) if n in offsets else n.args):
      attrs = node.attrs
      args = tuple(rewritten[a] for a in node.args)
      if node.op == RangeOp.RANGE and node in selected:
        if node in offsets:
          args = (*args, rewritten[offsets[node]])
        attrs = {**attrs, "axis_type": AxisType.VECTOR, "vector_width": target.vector_width}
      elif node.op == RangeOp.REDUCE and node.attrs.get("promoted") and any(r in selected for r in node.args[2:]):
        attrs = {**attrs, "ordered": False}
        if attrs["kind"] == "sub":
          attrs["kind"] = "add"
          args = (args[0], RangeNode(ProgramOp.NEG, (args[1],), dtype=node.dtype), *args[2:])
      elif node.op in CONTROL:
        attrs = dict(attrs)
        if (
          not active
          and node.op == RangeOp.CALL
          and attrs["kind"] == "loop"
          and isinstance(domain_of(r := attrs["range"]), Mapped)
          and attrs["length"] >= mapped_width
          and mapped(attrs)
        ):
          attrs["range"] = RangeNode(r.op, r.args, {**r.attrs, "axis_type": AxisType.VECTOR, "vector_width": target.vector_width}, dtype=r.dtype)
        _nested(attrs, lambda g, vector, _: graph(g, vector), active)
      rewritten[node] = node if args == node.args and attrs is node.attrs else RangeNode(node.op, args, attrs, dtype=node.dtype)
    return [rewritten[root] for root in roots]

  return graph(stores)
