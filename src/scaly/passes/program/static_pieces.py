"""Specialize scalar loops in order over bounded pieces of a static index domain."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from itertools import groupby, islice

from ...ir import program as p
from ...ir.match import toposort
from ...ir.program import ProgramNode, ProgramOp as Op, walk_program
from ...ir.types import dtypes
from ...utils.names import NameScope
from ..arith import constant, evaluate
from ...utils.env import _static_pieces_limits
from ._common import _proc_parts, _rebuild_proc, name_scope, rebuild_program, trip_count

_BOUNDED = frozenset({Op.DIV, Op.MOD, Op.FLOORDIV, Op.FLOORMOD, Op.MINIMUM, Op.MAXIMUM})
_EXACT_INT = _BOUNDED | {Op.ADD, Op.SUB, Op.MUL, Op.NEG, Op.CAST, Op.LT, Op.LE, Op.EQ, Op.NE, Op.AND, Op.OR, Op.NOT, Op.SELECT}
_FLOAT_EFFECTS = (p.UNARY_FN_OPS | p.BINARY_FN_OPS) - {Op.ABS, Op.MINIMUM, Op.MAXIMUM}


@dataclass(frozen=True)
class _Axis:
  name: str
  start: int
  stop: int
  kind: p.RangeKind

  @property
  def count(self) -> int:
    return self.stop - self.start


def _axis(loop: ProgramNode) -> _Axis | None:
  rng = loop.args[0]
  start, stop, step = rng.args
  if (
    loop.attrs.get("exit_var")
    or loop.attrs.get("extrema_vector")
    or loop.attrs.get("vector_helper")
    or rng.attrs.get("carried")
    or rng.attrs["kind"] == p.RangeKind.VECTOR
    or step is not p.const_int(1)
    or start.op != Op.CONST_INT
    or stop.op != Op.CONST_INT
  ):
    return None
  lo, hi = int(start.attrs["value"]), int(stop.attrs["value"])
  if not -(1 << 60) <= lo < hi < 1 << 60:
    return None
  return _Axis(rng.attrs["name"], lo, hi, rng.attrs["kind"])


def _statements(body: Sequence[ProgramNode]) -> Iterator[ProgramNode]:
  for stmt in body:
    yield stmt
    if stmt.op == Op.FOR:
      yield from _statements(stmt.args[1:])
    elif stmt.op == Op.BLOCK:
      yield from _statements(stmt.args)


def _variables(nodes: Sequence[ProgramNode]) -> set[str]:
  return {n.attrs["name"] for n in walk_program(p.block(*nodes)) if n.op == Op.VAR}


def _local_assignments(body: Sequence[ProgramNode], stmts: Sequence[ProgramNode]) -> dict[str, ProgramNode]:
  """Direct declarations with a unique binding throughout this loop."""
  bindings = Counter(
    s.attrs["target"] if s.op == Op.ASSIGN else s.args[0].attrs["name"]
    for s in stmts
    if s.op == Op.FOR or s.op == Op.ASSIGN and s.attrs.get("declare")
  )
  locals_ = {}
  earlier: set[str] = set()
  for stmt in body:
    seen = _variables((stmt,))
    if stmt.op == Op.ASSIGN and stmt.attrs.get("declare"):
      name = stmt.attrs["target"]
      if bindings[name] == 1 and name not in earlier | seen:
        locals_[name] = stmt
    earlier.update(seen)
    earlier.update(n.attrs["target"] for n in _statements((stmt,)) if n.op == Op.ASSIGN)
  return locals_


class _Values:
  """Evaluate integer index expressions over a complete, bounded static domain."""

  def __init__(
    self, axis: _Axis, definitions: dict[str, ProgramNode], tables: dict[str, tuple[int, ...]], outer: tuple[str, int] | None = None
  ) -> None:
    self.domain = tuple(range(axis.start, axis.stop))
    self.axis = axis.name
    self.definitions = definitions
    self.tables = tables
    self.outer = outer
    self.memo: dict[ProgramNode, tuple[int, ...] | None] = {}

  def get(self, node: ProgramNode) -> tuple[int, ...] | None:
    if node not in self.memo:
      self.memo[node] = None
      try:
        self.memo[node] = self.evaluate(node)
      except RecursionError:
        pass
    return self.memo[node]

  def evaluate(self, node: ProgramNode) -> tuple[int, ...] | None:
    op = node.op
    if node.dtype not in (dtypes.int64, dtypes.bool_):
      return None
    if op == Op.VAR:
      name = node.attrs["name"]
      if name == self.axis:
        return self.domain
      if self.outer is not None and name == self.outer[0]:
        return (self.outer[1],) * len(self.domain)
      if (decl := self.definitions.get(name)) is not None and decl.dtype == node.dtype:
        return self.get(decl.args[0])
      return None
    if op == Op.CONST_INT:
      return (int(node.attrs["value"]),) * len(self.domain)
    if op == Op.LOAD:
      view = node.args[0]
      table = self.tables.get(view.attrs["buffer"])
      offsets = self.get(view.args[0])
      if table is not None and offsets is not None and all(0 <= i < len(table) for i in offsets):
        return tuple(int(table[i]) for i in offsets)
      return None
    if op not in _EXACT_INT or node.attrs.get("bitwise"):
      return None
    args = [self.get(arg) for arg in node.args]
    if any(a is None for a in args):
      return None
    operands = [a for a in args if a is not None]
    fixed = [min(a) == max(a) for a in operands]
    if op == Op.MUL and not any(fixed) or op in _BOUNDED and not (any(fixed) if op in (Op.MINIMUM, Op.MAXIMUM) else fixed[1] and operands[1][0] > 0):
      return None
    if op == Op.ADD or op == Op.SUB or op == Op.MUL or op == Op.NEG:
      # Program can print plain C index arithmetic. Bound intermediates before relying on its values.
      if any(abs(v) >= 1 << 30 for a in operands for v in a):
        return None
    results = [evaluate(op, list(values), node.dtype) for values in zip(*operands, strict=True)]
    if not all(v is not None and (not node.dtype.is_bool or v in (0, 1)) for v in results):
      return None
    return tuple(int(v) for v in results if v is not None)


@dataclass(frozen=True)
class _Group:
  start: int
  count: int
  width: int
  runs: tuple[tuple[int, int], ...]


def _runs(keys: Sequence[tuple[int, ...]]) -> tuple[tuple[int, int], ...]:
  start = 0
  runs = []
  for _, items in groupby(keys):
    end = start + sum(1 for _ in items)
    runs.append((start, end))
    start = end
  return tuple(runs)


def _plan(keys: Sequence[tuple[int, ...]], widths: set[int]) -> tuple[_Group, ...]:
  best = (_Group(0, 1, 0, _runs(keys)),)
  score = (len(best[0].runs), 0)
  for width in sorted(widths):
    for residue in range(width):
      start = residue
      tiles = (tuple(keys[i : i + width]) for i in range(residue, len(keys) - width + 1, width))
      for block, repeats in groupby(tiles):
        count = sum(1 for _ in repeats)
        stop = start + count * width
        if count > 1:
          before, within, after = _runs(keys[:start]), _runs(block), _runs(keys[stop:])
          rank = (len(before) + len(within) + len(after), -count * width)
          if rank < score:
            score = rank
            groups = (_Group(0, 1, 0, before), _Group(start, count, width, within), _Group(stop, 1, 0, after))
            best = tuple(group for group in groups if group.runs)
        start = stop
  return best


def _live(body: Sequence[ProgramNode]) -> list[ProgramNode]:
  stmts = list(_statements(body))
  locals_ = _local_assignments(body, stmts)
  deps: dict[str, set[str]] = {}
  roots: set[str] = set()
  for stmt in stmts:
    if stmt.op == Op.FOR:
      roots.update(_variables((stmt.args[0],)))
      assignments = {n.attrs["target"] for n in _statements(stmt.args[1:]) if n.op == Op.ASSIGN}
      if trip_count(stmt.args[0]) is None or stmt.args[0].attrs["name"] in assignments:
        roots.update(assignments)
    elif stmt.op == Op.ASSIGN and stmt.attrs["target"] in locals_:
      deps.setdefault(stmt.attrs["target"], set()).update(_variables(stmt.args))
    elif stmt.op != Op.BLOCK:
      roots.update(_variables(stmt.args))
  live: set[str] = set()
  pending = list(roots)
  while pending:
    name = pending.pop()
    if name not in live:
      live.add(name)
      pending.extend(deps.get(name, ()))

  def keep(stmts: Sequence[ProgramNode]) -> Iterator[ProgramNode]:
    for stmt in stmts:
      if stmt.op == Op.ASSIGN and stmt.attrs["target"] in locals_ and stmt.attrs["target"] not in live:
        continue
      if stmt.op == Op.FOR:
        inner = tuple(keep(stmt.args[1:]))
        if inner or trip_count(stmt.args[0]) is None:
          yield ProgramNode(stmt.op, (stmt.args[0], *inner), {**stmt.attrs, "body_len": len(inner)}, dtype=stmt.dtype)
      elif stmt.op == Op.BLOCK:
        yield from keep(stmt.args)
      else:
        yield stmt

  return list(keep(body))


def _specialize(body: Sequence[ProgramNode], moved: dict[ProgramNode, ProgramNode]) -> list[ProgramNode]:
  for node in toposort(body, done=moved):
    args = tuple(moved[a] for a in node.args)
    if node.op == Op.SELECT and args[0].op == Op.CONST_INT:
      moved[node] = args[1 if args[0].attrs["value"] else 2]
    else:
      moved[node] = node if args == node.args else rebuild_program(node, args)
  return _live([moved[stmt] for stmt in body])


def _linear(base: int, *terms: tuple[int, ProgramNode]) -> ProgramNode:
  out = p.const_int(base)
  for scale, var in terms:
    if scale:
      term = var if scale == 1 else p.mul(p.const_int(scale), var)
      out = term if out is p.const_int(0) else p.add(out, term)
  return out


def _emit_pieces(
  loop: ProgramNode, axis: _Axis, groups: tuple[_Group, ...], values: _Values, conditions: dict[ProgramNode, tuple[int, ...]], names: NameScope
) -> list[ProgramNode]:
  pieces = []
  index = p.var(axis.name)
  for group in groups:
    base, count, width = group.start, group.count, group.width
    tiled = count > 1
    block = p.var(names.allocate("piece_block")) if tiled else index
    offset = p.var(names.allocate("piece_offset")) if tiled else index
    runs = []
    for lo, hi in group.runs:
      at = base + lo
      moved = {test: constant(data[at], test.dtype) for test, data in conditions.items()}
      if tiled:
        moved[index] = _linear(axis.start + base, (width, block), (1, offset))
      for node, data in values.memo.items():
        if data is None or node.op not in _BOUNDED | {Op.LOAD} or not node.dtype.is_integer or node.dtype != index.dtype:
          continue
        first = data[at]
        row = data[at + width] - first if tiled else 0
        col = data[at + 1] - first if hi - lo > 1 else 0
        origin = lo if tiled else axis.start + at
        if abs(first) + abs(row) * count + abs(col) * (abs(origin) + hi - lo) >= 1 << 60:
          continue
        if all(data[at + b * width + k] == first + row * b + col * k for b in range(count) for k in range(hi - lo)):
          moved[node] = _linear(first - col * origin, (row, block), (col, offset))
      body = _specialize(loop.args[1:], moved)
      start = lo if tiled else axis.start + at
      stop = hi if tiled else axis.start + base + hi
      runs.append(p.for_(p.range_(offset.attrs["name"], start, stop, kind=axis.kind), body))
    if tiled:
      pieces.append(p.for_(p.range_(block.attrs["name"], 0, count, kind=p.RangeKind.SERIAL), runs))
    else:
      pieces.extend(runs)
  return pieces


def _relative_cut(
  test: ProgramNode, axis: _Axis, parent: _Axis, definitions: dict[str, ProgramNode], tables: dict[str, tuple[int, ...]], max_box: int
) -> tuple[ProgramNode, bool] | None:
  if axis.count * parent.count > max_box or parent.count < 2:
    return None
  rows = []
  for j in range(parent.start, parent.stop):
    trace = _Values(axis, definitions, tables, (parent.name, j)).get(test)
    if trace is None or any(v not in (0, 1) for v in trace):
      return None
    rows.append(trace)
  runs = [_runs(tuple((v,) for v in row)) for row in rows]
  directions = {bool(row[0]) for row, pieces in zip(rows, runs, strict=True) if len(pieces) == 2}
  if len(directions) != 1 or any(len(pieces) > 2 for pieces in runs):
    return None
  before = directions.pop()
  cuts = [axis.start + next((i for i, bit in enumerate(row) if bool(bit) != before), axis.count) for row in rows]
  step = cuts[1] - cuts[0]
  base = cuts[0] - step * parent.start
  if abs(base) + abs(step) * max(abs(parent.start), abs(parent.stop - 1)) >= 1 << 62:
    return None
  if all(cut == cuts[0] + step * j for j, cut in enumerate(cuts)):
    return _linear(base, (step, p.var(parent.name))), before
  return None


class _SplitProc:
  def __init__(self, proc: ProgramNode) -> None:
    self.names = name_scope(proc)
    self.tables = {
      n.attrs["name"]: n.attrs["values"]
      for n in walk_program(proc)
      if n.op == Op.BUFFER and n.attrs.get("address_space") == "constant" and "values" in n.attrs and (n.dtype.is_bool or n.dtype.is_integer)
    }
    self.report: list[tuple[str, str, str, int, tuple[tuple[int, int, int], ...]]] = []
    self.name: str = proc.attrs["name"]
    self.growth = 0
    self.max_trips, self.max_box, self.max_pieces, self.max_body, self.max_growth, self.max_proc_growth, self.max_period = _static_pieces_limits()

  def visit(self, seq: Sequence[ProgramNode], parent: _Axis | None = None) -> list[ProgramNode]:
    out = []
    for stmt in seq:
      if stmt.op == Op.FOR and not stmt.attrs.get("vector_helper"):
        axis = _axis(stmt)
        if axis is not None and any(
          (n.op == Op.ASSIGN and n.attrs["target"] == axis.name) or (n is not stmt and n.op == Op.FOR and n.args[0].attrs["name"] == axis.name)
          for n in walk_program(stmt)
        ):
          axis = None
        if axis is not None and (pieces := self.split(stmt, axis, parent)) is not None:
          out.extend(pieces)
          continue
        body = tuple(self.visit(stmt.args[1:], axis))
        if body != stmt.args[1:]:
          stmt = ProgramNode(stmt.op, (stmt.args[0], *body), {**stmt.attrs, "body_len": len(body)}, dtype=stmt.dtype)
      elif stmt.op == Op.IF:
        test, yes, no = stmt.args
        stmt = ProgramNode(
          stmt.op, (test, p.block(*self.visit(yes.args, parent)), p.block(*self.visit(no.args, parent))), stmt.attrs, dtype=stmt.dtype
        )
      elif stmt.op == Op.BLOCK:
        stmt = p.block(*self.visit(stmt.args, parent))
      out.append(stmt)
    return out

  def split(self, loop: ProgramNode, axis: _Axis, parent: _Axis | None) -> list[ProgramNode] | None:
    nodes = list(islice(walk_program(loop), self.max_body + 1))
    selects = tuple(dict.fromkeys(n.args[0] for n in nodes if n.op == Op.SELECT))
    if not selects:
      return None

    def say(reason: str, pieces: int = 0, tiles: tuple[tuple[int, int, int], ...] = ()) -> None:
      self.report.append((self.name, axis.name, reason, pieces, tiles))

    if len(nodes) > self.max_body or axis.count > self.max_trips or self.growth >= self.max_proc_growth:
      say("cost limit")
      return None
    body = loop.args[1:]
    stmts = tuple(_statements(body))
    if (
      any(
        s.op not in (Op.ASSIGN, Op.STORE, Op.STORE_PAIR, Op.FOR, Op.BLOCK)
        or s.op == Op.FOR
        and (s.attrs.get("exit_var") or s.attrs.get("vector_helper"))
        for s in stmts
      )
      or any(n.dtype.is_floating and n.op in _FLOAT_EFFECTS for n in nodes)
      or parent is not None
      and any(s.op == Op.ASSIGN and s.attrs["target"] == parent.name for s in stmts)
    ):
      say("proof failed")
      return None
    assigned = Counter(s.attrs["target"] for s in stmts if s.op == Op.ASSIGN)
    definitions = {name: decl for name, decl in _local_assignments(body, stmts).items() if assigned[name] == 1}
    values = _Values(axis, definitions, self.tables)
    conditions = {test: trace for test in selects if (trace := values.get(test)) is not None and all(bit in (0, 1) for bit in trace)}
    pieces: list[ProgramNode]
    tiles: tuple[tuple[int, int, int], ...] = ()
    if conditions and len(set(keys := tuple(zip(*conditions.values(), strict=True)))) > 1:
      widths = {
        int(node.args[1].attrs["value"])
        for node in nodes
        if node.op in _BOUNDED - {Op.MINIMUM, Op.MAXIMUM}
        and node.dtype.is_integer
        and node.args[1].op == Op.CONST_INT
        and 2 <= node.args[1].attrs["value"] <= self.max_period
        and values.get(node) is not None
      }
      for node in nodes:
        if node.op in _BOUNDED or node.op == Op.LOAD and node.dtype.is_integer:
          values.get(node)
      groups = _plan(keys, widths)
      count = sum(len(group.runs) for group in groups)
      if count > self.max_pieces:
        say("cost limit")
        return None
      pieces = _emit_pieces(loop, axis, groups, values, conditions, self.names)
      tiles = tuple((axis.start + g.start, g.count, g.width) for g in groups if g.count > 1)
    elif (
      parent is not None
      and len(selects) == 1
      and (cut := _relative_cut(selects[0], axis, parent, definitions, self.tables, self.max_box)) is not None
    ):
      if self.max_pieces < 2:
        say("cost limit")
        return None
      boundary, before = cut
      pieces = [
        p.for_(
          p.range_(axis.name, lo, hi, kind=axis.kind),
          _specialize(body, {selects[0]: constant(taken, selects[0].dtype)}),
        )
        for lo, hi, taken in ((axis.start, boundary, before), (boundary, axis.stop, not before))
      ]
      count = 2
    else:
      say("no piecewise work" if len(conditions) == len(selects) else "proof failed")
      return None
    growth = len(list(walk_program(p.block(*pieces)))) - len(nodes)
    if growth > self.max_growth or self.growth + max(growth, 0) > self.max_proc_growth:
      say("cost limit")
      return None
    self.growth += max(growth, 0)
    say("split", count, tiles)
    return pieces


def split_static_pieces(prog: ProgramNode) -> ProgramNode:
  """Split verified axis intervals, leaving scalar values and all stores in their original order."""
  procs, report = [], []
  for proc in prog.args:
    split = _SplitProc(proc)
    params, body = _proc_parts(proc)
    procs.append(_rebuild_proc(proc, params, split.visit(body)))
    report.extend(split.report)
  return ProgramNode(prog.op, tuple(procs), {**prog.attrs, "static_pieces": tuple(report)}, dtype=prog.dtype)
