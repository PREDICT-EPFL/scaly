"""Restrict pure square producers using the coordinates their Program readers reach."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
import math
import operator

from ...ir import program as p
from ...ir.match import Pattern, rewrite
from ...ir.program import ProgramNode, ProgramOp as Op, walk_program
from ...utils.env import _demand_max_coords, _demand_max_expressions, _demand_max_rounds, _demand_max_visits
from ._common import _call_arg_buffer, _proc_parts, _size_of, buffer_refs, name_scope, rebuild_program, trip_count

_BINARY = {
  Op.ADD: operator.add,
  Op.SUB: operator.sub,
  Op.MUL: operator.mul,
  Op.FLOORDIV: operator.floordiv,
  Op.FLOORMOD: operator.mod,
  Op.MINIMUM: min,
  Op.MAXIMUM: max,
  Op.LT: operator.lt,
  Op.LE: operator.le,
  Op.EQ: operator.eq,
  Op.NE: operator.ne,
}


@dataclass(frozen=True)
class _Square:
  row: ProgramNode
  column: ProgramNode
  store: ProgramNode
  scalar_column: ProgramNode
  old: ProgramNode | None = None


def _extent(loop: ProgramNode) -> int | None:
  if loop.op != Op.FOR or loop.attrs.get("exit_var") or loop.args[0].attrs.get("carried"):
    return None
  start, stop, step = loop.args[0].args
  if start is p.const_int(0) and step is p.const_int(1) and stop.op == Op.CONST_INT:
    return stop.attrs["value"]
  return None


_PURE_FLOAT = frozenset(
  {
    Op.CONST_FLOAT,
    Op.VAR,
    Op.LOAD,
    Op.VIEW,
    Op.CAST,
    Op.NEG,
    Op.ADD,
    Op.SUB,
    Op.MUL,
    Op.SELECT,
    Op.BIT_SELECT,
    Op.LT,
    Op.LE,
    Op.EQ,
    Op.NE,
  }
)


def _simple_column(column: ProgramNode) -> ProgramNode | None:
  """Find a single store whose other statements only compute its value or its index."""
  if len(column.args) < 2 or (store := column.args[-1]).op != Op.STORE:
    return None
  locals_ = {n.attrs["target"] for n in column.args[1:-1] if n.op == Op.ASSIGN and n.attrs.get("declare")}

  def pure(stmt: ProgramNode) -> bool:
    if stmt.op == Op.ASSIGN:
      return stmt.attrs.get("declare", False) or stmt.attrs["target"] in locals_
    if stmt.op == Op.FOR:
      return (
        not stmt.attrs.get("exit_var")
        and not stmt.attrs.get("vector_helper")
        and stmt.args[0].attrs["kind"] != p.RangeKind.VECTOR
        and all(pure(n) for n in stmt.args[1:])
      )
    return False

  if not all(pure(n) for n in column.args[1:-1]):
    return None
  for n in walk_program(column):
    if n.dtype.is_floating and n.op in p.SCALAR_OPS and n.op not in _PURE_FLOAT:
      return None
  return store


def _vector_column(loop: ProgramNode, size: int, scalar_name: str, *, sample: bool = False) -> ProgramNode | None:
  """Use the logical column for every access, including the last valid column read by inactive lanes."""
  if not loop.attrs.get("vector_helper") or loop.attrs.get("vector_mapped") or len(loop.args) != 2:
    return None
  outer, lane_loop = loop.args
  if outer.args[0] is not p.const_int(0) or lane_loop.op != Op.FOR or lane_loop.attrs.get("exit_var"):
    return None
  lane, *body = lane_loop.args
  if lane.attrs["kind"] != p.RangeKind.VECTOR or lane.args[0] is not p.const_int(0) or lane.args[2] is not p.const_int(1):
    return None
  start, j = p.var(outer.attrs["name"]), p.var(lane.attrs["name"])
  width = outer.args[2]
  stop = outer.args[1]
  bounded = loop.attrs.get("demanded_vector")
  if bounded:
    if not sample or stop.op != Op.ADD or stop.args[1] is not p.const_int(1):
      return None
  elif stop is not p.const_int(size):
    return None
  expected = ProgramNode(Op.MINIMUM, (width, p.sub(stop, start)), dtype=start.dtype)
  if lane.args[1] is not expected:
    return None
  column = p.var(scalar_name)
  last = stop.args[0] if bounded else p.const_int(size - 1)
  clamped = ProgramNode(Op.MINIMUM, (p.add(start, j), last), dtype=start.dtype)
  scalar = rewrite(
    p.block(*body),
    [Pattern(Op.MINIMUM, lambda n: n is clamped, lambda _: column)],
    rebuild=rebuild_program,
    fixpoint=False,
  )
  if scalar.args == tuple(body) and not sample:
    return None
  for node in walk_program(scalar):
    if node.op == Op.VAR and (node in (start, j, width) or node.attrs["name"] in (start.attrs["name"], j.attrs["name"])):
      return None
    if not sample and node.dtype.is_floating and node.op not in (Op.BLOCK, Op.ASSIGN, Op.STORE, Op.LOAD, Op.VIEW, Op.CONST_FLOAT, Op.VAR, Op.SUB):
      return None
    if sample and node.op == Op.VIEW and node.attrs.get("lane_local"):
      return None
  if sample and any(n.op != Op.ASSIGN or not n.attrs.get("declare") for n in scalar.args[:-1]):
    return None
  if sample and (not scalar.args or scalar.args[-1].op != Op.STORE or not scalar.args[-1].dtype.is_floating):
    return None
  return p.for_(p.range_(scalar_name, 0, stop), scalar.args)


def _squares(proc: ProgramNode, private: dict[str, ProgramNode], vector_locals: set[str], *, split_rows: bool = False) -> dict[ProgramNode, _Square]:
  names = name_scope(proc)
  result: dict[ProgramNode, _Square] = {}
  parents: Counter[ProgramNode] = Counter()
  for row in walk_program(proc):
    for arg in row.args:
      if arg.op == Op.FOR:
        parents[arg] += 1
    if row.op != Op.FOR:
      continue
    size = _extent(row)
    if split_rows and not row.attrs.get("exit_var") and not row.args[0].attrs.get("carried"):
      first, stop, step = row.args[0].args
      if first.op == stop.op == Op.CONST_INT and 0 <= first.attrs["value"] < stop.attrs["value"] and step is p.const_int(1):
        size = stop.attrs["value"]
    if size is None or size < 2:
      continue
    for column in row.args[1:]:
      if column.op != Op.FOR:
        continue
      extent = size
      if split_rows:
        extent = _extent(column) or column.attrs.get("vector_count", 0)
        if extent < size:
          continue
      scalar = column if _extent(column) == extent else _vector_column(column, extent, names.allocate("demand_col"))
      if scalar is None or (store := _simple_column(scalar)) is None:
        continue
      if scalar is not column and vector_locals.intersection(buffer_refs(scalar).reads):
        continue
      if store.args[0].attrs["buffer"] in private:
        result[column] = _Square(row, column, store, scalar)
  # Replacing an interned loop must be valid in every occurrence and under the same row variable.
  return {column: shape for column, shape in result.items() if parents[column] == 1 and parents[shape.row] == 1}


def _vector_squares(proc: ProgramNode, private: dict[str, ProgramNode], columns: dict[ProgramNode, ProgramNode]) -> dict[ProgramNode, _Square]:
  result: dict[ProgramNode, _Square] = {}
  parents: Counter[ProgramNode] = Counter(arg for n in walk_program(proc) for arg in n.args if arg.op == Op.FOR)
  for row in walk_program(proc):
    if (size := _extent(row)) is None or size < 2 or parents[row] != 1:
      continue
    for reduction in row.args[1:]:
      if reduction.op != Op.FOR or len(reduction.args) < 2 or parents[reduction] != 1:
        continue
      rng, *prelude, column = reduction.args
      if (
        rng.attrs["kind"] != p.RangeKind.REDUCE
        or not trip_count(rng)
        or any(n.op != Op.ASSIGN or not n.attrs.get("declare") for n in prelude)
        or parents[column] != 1
        or column.attrs.get("vector_count") != size
        or column.attrs.get("demanded_vector")
        or (scalar := columns.get(column)) is None
      ):
        continue
      store = scalar.args[-1]
      target, value = store.args
      name = target.attrs["buffer"]
      if (
        name not in private
        or target.attrs.get("lane_stride") != 1
        or value.op != Op.ADD
        or value.args[0] is not p.load(target)
        or value.args[1].op != Op.MUL
      ):
        continue
      old = value.args[0]
      if any(
        n.op == Op.LOAD and n.args[0].attrs["buffer"] == name and not (stmt is store and n is old)
        for stmt in (*prelude, *scalar.args[1:-1], value.args[1], store)
        for n in walk_program(stmt)
      ):
        continue
      result[column] = _Square(row, column, store, scalar, old)
  targets = Counter(shape.store.args[0].attrs["buffer"] for shape in result.values())
  return {column: shape for column, shape in result.items() if targets[shape.store.args[0].attrs["buffer"]] == 1}


def _restrict_vector(column: ProgramNode, row: ProgramNode) -> ProgramNode:
  outer, body = column.args
  lane = body.args[0]
  first, size, width = outer.args
  start = p.var(outer.attrs["name"])
  stop = p.add(row, p.const_int(1))
  valid = ProgramNode(Op.MINIMUM, (width, p.sub(stop, start)), dtype=start.dtype)
  ordinal = p.add(start, p.var(lane.attrs["name"]))
  old = ProgramNode(Op.MINIMUM, (ordinal, p.const_int(size.attrs["value"] - 1)), dtype=start.dtype)
  clamp = ProgramNode(Op.MINIMUM, (ordinal, row), dtype=start.dtype)
  statements = rewrite(p.block(*body.args[1:]), [Pattern(Op.MINIMUM, lambda n: n is old, lambda _: clamp)], rebuild=rebuild_program, fixpoint=False)
  bounded = rebuild_program(body, (rebuild_program(lane, (lane.args[0], valid, lane.args[2])), *statements.args))
  attrs = {key: value for key, value in column.attrs.items() if key != "vector_single"}
  return ProgramNode(column.op, (rebuild_program(outer, (first, stop, width)), bounded), {**attrs, "demanded_vector": True}, dtype=column.dtype)


def _coerce(n: ProgramNode, value: int | None) -> int | None:
  if value is None:
    return None
  if n.dtype.is_bool:
    return value if value in (0, 1) else None
  if not n.dtype.is_integer:
    return None
  bits = n.dtype.bits
  lo, hi = (0, 1 << bits) if n.dtype.is_unsigned else (-(1 << (bits - 1)), 1 << (bits - 1))
  return value if lo <= value < hi else None


def _integer(n: ProgramNode, args: tuple[int, ...]) -> int | None:
  op = n.op
  if op in _BINARY:
    if op in (Op.FLOORDIV, Op.FLOORMOD) and args[1] == 0:
      return None
    return _coerce(n, _BINARY[op](*args))
  if op in (Op.DIV, Op.MOD):
    a, b = args
    if b == 0:
      return None
    magnitude = abs(a) // abs(b)
    quotient = -magnitude if (a < 0) != (b < 0) else magnitude
    if _coerce(n, quotient) is None:
      return None
    return _coerce(n, quotient if op == Op.DIV else a - quotient * b)
  if op in (Op.CAST, Op.NEG, Op.ABS, Op.NOT):
    a = args[0]
    return _coerce(n, {Op.CAST: a, Op.NEG: -a, Op.ABS: abs(a), Op.NOT: int(not a)}[op])
  if op in (Op.AND, Op.OR):
    a, b = args
    if n.attrs.get("bitwise"):
      return _coerce(n, a & b if op == Op.AND else a | b)
    return int(bool(a and b) if op == Op.AND else bool(a or b))
  return None


class _BudgetExceeded(Exception):
  pass


class _Demand:
  """May-read sets over physical offsets, with no kills at writes or loop back edges."""

  def __init__(self, proc: ProgramNode, study: _Study, *, producers: bool) -> None:
    self.study = study
    self.max_coords = _demand_max_coords()
    self.max_expressions = _demand_max_expressions()
    self.params, self.body = _proc_parts(proc)
    self.input_count = proc.attrs.get("input_count", 0)
    self.buffers = {n.attrs["name"]: n for n in walk_program(proc) if n.op == Op.BUFFER}
    self.sizes = {name: _size_of(buf.attrs["shape"]) for name, buf in self.buffers.items()}
    self.private = {
      name: buf
      for name, buf in self.buffers.items()
      if buf.attrs["address_space"] == "private"
      and not any(k in buf.attrs for k in ("workspace_offset", "lane_local", "chunk_scope"))
      and buf not in self.params
      and 0 < self.sizes[name] <= self.max_coords
    }
    names = self.private.keys() | {n.attrs["name"] for n in self.params[: self.input_count]}
    self.reads: dict[str, set[int]] = {name: set() for name in names}
    self.full: dict[str, str] = {}
    self.written = buffer_refs(proc).writes
    vector_locals = {name for name, buf in self.buffers.items() if buf.attrs.get("lane_local") or "chunk_scope" in buf.attrs}
    eligible = {name: buf for name, buf in self.private.items() if buf.dtype.is_floating}
    self.squares = _squares(proc, eligible, vector_locals, split_rows=study.vector) if producers and study.scalar else {}
    self.columns = {}
    if study.vector:
      names = name_scope(proc)
      for group in walk_program(proc):
        if group.op != Op.FOR or "vector_helper" not in group.attrs:
          continue
        col = _vector_column(group, group.attrs["vector_count"], names.allocate("demand_lane"), sample=True)
        if col is not None:
          refs = buffer_refs(col)
          if not vector_locals.intersection(refs.reads | refs.writes):
            self.columns[group] = col
      if producers:
        vectors = _vector_squares(proc, eligible, self.columns)
        vector_targets = {shape.store.args[0].attrs["buffer"] for shape in vectors.values()}
        vector_targets.update(col.args[-1].args[0].attrs["buffer"] for group, col in self.columns.items() if group.attrs.get("demanded_vector"))
        self.squares = {
          **{loop: shape for loop, shape in self.squares.items() if shape.store.args[0].attrs["buffer"] not in vector_targets},
          **vectors,
        }
    self.skipped: dict[ProgramNode, set[int]] = {n: set() for n in self.squares}
    self.kept: dict[ProgramNode, set[int]] = {n: set() for n, shape in self.squares.items() if shape.old is not None}
    self.ignore_read: ProgramNode | None = None
    self.unproved: set[ProgramNode] = set()
    self.vars: dict[str, int | None] = {}
    self.cells: dict[tuple[str, int], int] = {}
    self.integer_scratch = {name for name, buf in self.private.items() if buf.dtype.is_integer or buf.dtype.is_bool}
    self.visits = 0
    self.max_visits = _demand_max_visits(study.vector)
    self.expressions = 0
    self.fills: dict[ProgramNode, str] = {}
    self.live_fills: dict[ProgramNode, set[int]] = {}
    self.observed_fills: set[ProgramNode] = set()

  def run(self) -> None:
    try:
      self.block(self.body)
    except (_BudgetExceeded, RecursionError):
      self.full.update(dict.fromkeys(self.reads, "analysis budget"))
      self.unproved.update(self.squares)
      self.observed_fills.update(self.fills)

  def mark_full(self, names: Sequence[str] | set[str] | frozenset[str], reason: str) -> None:
    for name in names:
      if name in self.reads:
        self.full.setdefault(name, reason)
    if self.live_fills:
      self.observed_fills.update(fill for fill, cells in self.live_fills.items() if cells and self.fills[fill] in names)

  def read(self, name: str, index: int | None) -> None:
    if self.live_fills:
      self.observed_fills.update(
        fill
        for fill, cells in self.live_fills.items()
        if cells and self.fills[fill] == name and (index is None or index in cells or not 0 <= index < self.sizes[name])
      )
    if name not in self.reads or name in self.full:
      return
    if index is None or not 0 <= index < self.sizes[name] or self.sizes[name] > self.max_coords:
      self.full[name] = "unknown read offset"
    else:
      self.reads[name].add(index)

  def expr(self, node: ProgramNode) -> int | None:
    self.expressions += 1
    if self.expressions > self.max_expressions:
      raise _BudgetExceeded
    op = node.op
    if op == Op.VAR:
      return _coerce(node, self.vars.get(node.attrs["name"]))
    if op == Op.CONST_INT:
      return _coerce(node, node.attrs["value"])
    if op == Op.LOAD:
      view = node.args[0]
      index = self.expr(view.args[0])
      name = view.attrs["buffer"]
      if node is not self.ignore_read:
        self.read(name, index)
      if index is not None and (buf := self.buffers.get(name)) is not None and (node.dtype.is_integer or node.dtype.is_bool):
        if buf.attrs["address_space"] == "constant" and 0 <= index < self.sizes[name] and "values" in buf.attrs:
          return _coerce(node, int(buf.attrs["values"][index]))
        return self.cells.get((name, index))
      return None
    if op == Op.SELECT:
      test, first, second = (self.expr(arg) for arg in node.args)
      # Scalar preparation can name loads from either arm before emitting the select.
      return _coerce(node, (first if test else second) if test is not None else (first if first == second else None))
    args = tuple(self.expr(arg) for arg in node.args)
    if (node.dtype.is_integer or node.dtype.is_bool) and not any(v is None for v in args):
      return _integer(node, tuple(v for v in args if v is not None))
    return None

  def forget(self, names: frozenset[str] | set[str]) -> None:
    if self.cells:
      self.cells = {key: value for key, value in self.cells.items() if key[0] not in names}

  def opaque(self, stmt: ProgramNode, reason: str) -> None:
    refs = buffer_refs(stmt)
    self.mark_full(refs.reads | refs.call_outputs, reason)
    self.forget(refs.writes | refs.call_inputs)
    for node in walk_program(stmt):
      if node in self.squares:
        self.unproved.add(node)
      if node.op == Op.ASSIGN and not node.attrs.get("declare"):
        self.vars[node.attrs["target"]] = None
      if node.op == Op.FOR and node.attrs.get("exit_var"):
        self.vars[node.args[0].attrs["name"]] = None

  def call(self, stmt: ProgramNode) -> None:
    actuals = tuple(_call_arg_buffer(arg) for arg in stmt.args)
    shared = Counter(actuals)
    n_in = stmt.attrs.get("n_in")
    relevant = any(name in self.reads or name in self.integer_scratch for name in actuals if name is not None)
    if not relevant:
      for arg in stmt.args:
        if arg.op == Op.VIEW:
          self.expr(arg.args[0])
      return
    callee = None if stmt.attrs.get("external") else self.study.summary(stmt.attrs["callee"])
    if (
      callee is None
      or not isinstance(n_in, int)
      or n_in != callee.input_count
      or len(actuals) != len(callee.params)
      or len(actuals) != n_in + stmt.attrs.get("n_out", 0)
    ):
      self.opaque(stmt, "opaque call")
      self.mark_full({name for name in actuals if name is not None}, "opaque call")
      return
    for k, (arg, name, formal) in enumerate(zip(stmt.args, actuals, callee.params, strict=True)):
      if name is None:
        self.expr(arg)
        continue
      offset = self.expr(arg.args[0]) if arg.op == Op.VIEW else 0
      formal_name = formal.attrs["name"]
      if (
        k >= n_in
        or shared[name] > 1
        or k in stmt.attrs.get("inout", ())
        or formal_name in callee.written
        or formal_name not in callee.reads
        or formal_name in callee.full
        or offset is None
        or offset < 0
        or offset + callee.sizes[formal_name] > self.sizes.get(name, 0)
      ):
        self.mark_full([name], "unproved call binding")
        self.forget({name})
      elif name in self.reads:
        for index in callee.reads[formal_name]:
          self.read(name, offset + index)

  def block(self, body: Sequence[ProgramNode]) -> None:
    declared = {n.attrs["target"]: self.vars.get(n.attrs["target"]) for n in body if n.op == Op.ASSIGN and n.attrs.get("declare")}
    for stmt in body:
      self.statement(stmt)
    self.vars.update(declared)

  def statement(self, stmt: ProgramNode) -> None:
    self.visits += 1
    if self.visits > self.max_visits:
      raise _BudgetExceeded
    op = stmt.op
    if stmt in self.fills:
      name = self.fills[stmt]
      for fill, cells in self.live_fills.items():
        if self.fills[fill] == name:
          cells.clear()
      self.live_fills[stmt] = set(range(self.sizes[name]))
    elif op == Op.FOR:
      self.loop(stmt)
    elif op == Op.ASSIGN:
      self.vars[stmt.attrs["target"]] = _coerce(stmt, self.expr(stmt.args[0]))
    elif op == Op.STORE or op == Op.STORE_PAIR:
      view, *values = stmt.args
      index = self.expr(view.args[0])
      evaluated = tuple(self.expr(v) for v in values)
      name = view.attrs["buffer"]
      if index is not None:
        for fill, cells in self.live_fills.items():
          if self.fills[fill] == name:
            cells.difference_update(range(index, index + len(values)))
      if name in self.integer_scratch:
        if index is None:
          self.forget({name})
        else:
          for i, value in enumerate(evaluated, index):
            if (value := _coerce(self.buffers[name], value)) is None:
              self.cells.pop((name, i), None)
            else:
              self.cells[name, i] = value
    elif op == Op.CALL:
      self.call(stmt)
    elif op == Op.IF:
      test, then, other = stmt.args
      choice = self.expr(test)
      if choice is not None:
        self.block(then.args if choice else other.args)
      else:
        vars_, cells = self.vars.copy(), self.cells.copy()
        live = {fill: cells.copy() for fill, cells in self.live_fills.items()} if self.live_fills else None
        self.block(then.args)
        yes_live = self.live_fills
        if live is not None:
          self.live_fills = live
        yes_vars, yes_cells = self.vars, self.cells
        self.vars, self.cells = vars_, cells
        self.block(other.args)
        if live is not None:
          for fill, cells in yes_live.items():
            self.live_fills.setdefault(fill, set()).update(cells)
        self.vars = {key: val for key, val in self.vars.items() if yes_vars.get(key) == val}
        self.cells = {key: val for key, val in self.cells.items() if yes_cells.get(key) == val}
    elif op == Op.BLOCK:
      self.block(stmt.args)
    elif op == Op.PRINT:
      for arg in stmt.args:
        self.expr(arg)
    elif op != Op.BUFFER:
      self.opaque(stmt, "unproved statement")

  def loop(self, stmt: ProgramNode) -> None:
    shape = self.squares.get(stmt)
    if stmt.attrs.get("vector_helper"):
      if (scalar := self.columns.get(stmt)) is not None:
        self.loop_scalar(scalar if shape is None else shape.scalar_column, shape)
        return
      # A retained helper may issue wider or speculative reads. Sample only the proposed scalar writer.
      previously_unproved = stmt in self.unproved
      self.opaque(stmt, "vector reader")
      if shape is None or previously_unproved:
        return
      self.unproved.discard(stmt)
      self.loop_scalar(shape.scalar_column, shape)
    elif stmt.attrs.get("exit_var") or stmt.args[0].attrs["kind"] == p.RangeKind.VECTOR:
      self.opaque(stmt, "unproved loop")
    else:
      self.loop_scalar(stmt, shape)

  def loop_scalar(self, stmt: ProgramNode, shape: _Square | None) -> None:
    rng, *body = stmt.args
    name = rng.attrs["name"]
    saved = self.vars.get(name)
    start, stop, step = rng.args
    i = self.expr(start)
    while i is not None:
      self.visits += 1
      if self.visits > self.max_visits:
        raise _BudgetExceeded
      self.vars[name] = i
      end = self.expr(stop)
      if end is None:
        break
      if i >= end:
        self.vars[name] = saved
        return
      if shape is None:
        self.block(body)
      else:
        self.column(body, shape, i)
      i = self.vars.get(name)
      stride = self.expr(step)
      if i is None or stride is None or stride <= 0 or i + stride >= 1 << 63:
        break
      i += stride
    self.opaque(stmt, "unknown loop range")
    if shape is not None:
      self.unproved.add(shape.column)
    self.vars[name] = saved

  def column(self, body: Sequence[ProgramNode], shape: _Square, i: int) -> None:
    saved = {n.attrs["target"]: self.vars.get(n.attrs["target"]) for n in body if n.op == Op.ASSIGN and n.attrs.get("declare")}
    row = self.vars.get(shape.row.args[0].attrs["name"])
    for stmt in body[:-1]:
      self.statement(stmt)
    view = shape.store.args[0]
    index = self.expr(view.args[0])
    name = view.attrs["buffer"]
    if row is None or index is None or not 0 <= index < self.sizes[name]:
      self.unproved.add(shape.column)
    elif i > row:
      self.skipped[shape.column].add(index)
    elif shape.old is not None:
      self.kept[shape.column].add(index)
    self.ignore_read = shape.old
    self.statement(shape.store)
    self.ignore_read = None
    self.vars.update(saved)

  def restrict(self, proc: ProgramNode, vector_counts: Counter[str]) -> ProgramNode:
    replacements = {}
    for loop, shape in self.squares.items():
      name = shape.store.args[0].attrs["buffer"]
      skipped = self.skipped[loop]
      if loop in self.unproved or name in self.full or not self.reads[name] or not skipped or not skipped.isdisjoint(self.reads[name]):
        continue
      row = p.var(shape.row.args[0].attrs["name"])
      if shape.old is not None:
        if skipped.isdisjoint(self.kept[loop]):
          replacements[loop] = _restrict_vector(loop, row)
          vector_counts[proc.attrs["name"]] += len(skipped)
        continue
      rng, *body = shape.scalar_column.args
      stop = p.add(row, p.const_int(1))
      replacements[loop] = rebuild_program(shape.scalar_column, (rebuild_program(rng, (rng.args[0], stop, rng.args[2])), *body))
    if not replacements:
      return proc
    return rewrite(proc, [Pattern(Op.FOR, replacements.__contains__, replacements.__getitem__)], rebuild=rebuild_program, fixpoint=False)


class _Study:
  def __init__(self, prog: ProgramNode, *, scalar: bool = True, vector: bool = False) -> None:
    self.scalar, self.vector = scalar, vector
    self.procs = {proc.attrs["name"]: proc for proc in prog.args}
    self.summaries: dict[str, _Demand | None] = {}

  def summary(self, name: str) -> _Demand | None:
    if name not in self.summaries and name in self.procs:
      self.summaries[name] = None
      analysis = _Demand(self.procs[name], self, producers=False)
      analysis.run()
      self.summaries[name] = analysis
    return self.summaries.get(name)


def restrict_demanded_coords(prog: ProgramNode, *, scalar: bool = True, vector: bool = False) -> ProgramNode:
  """Iterate through pure producers, exposing upstream coordinates after each restriction."""
  vector_counts: Counter[str] = Counter()
  for _ in range(_demand_max_rounds()):
    study = _Study(prog, scalar=scalar, vector=vector)
    procedures = []
    for proc in prog.args:
      analysis = _Demand(proc, study, producers=True)
      if analysis.squares:
        analysis.run()
      procedures.append(analysis.restrict(proc, vector_counts))
    if tuple(procedures) == prog.args:
      break
    prog = rebuild_program(prog, tuple(procedures))
  if vector_counts:
    return ProgramNode(prog.op, prog.args, {**prog.attrs, "vector_demand_counts": tuple(sorted(vector_counts.items()))}, dtype=prog.dtype)
  return prog


def coordinate_report(prog: ProgramNode) -> tuple[tuple[str, str, int, int | None, str], ...]:
  """Report private capacity, provably unread count and any proof limit before workspace packing."""
  study = _Study(prog)
  rows = []
  for name in study.procs:
    analysis = study.summary(name)
    if analysis is None:
      continue
    for buf in sorted(analysis.private):
      size = analysis.sizes[buf]
      reason = analysis.full.get(buf)
      rows.append((name, buf, size, size - len(analysis.reads[buf]) if reason is None else None, reason or ""))
  return tuple(rows)


def drop_dead_fills(prog: ProgramNode, private_formals: dict[str, set[str]]) -> ProgramNode:
  """Drop full-buffer float zero fills whose bytes cannot reach a read or a caller."""
  study = _Study(prog)
  result = []
  counts: Counter[str] = Counter()
  for proc in prog.args:
    formal = private_formals.get(proc.attrs["name"])
    if formal is None:
      result.append(proc)
      continue
    analysis = _Demand(proc, study, producers=False)
    for loop in analysis.body:
      extent = _extent(loop)
      if not extent or len(loop.args) != 2 or (store := loop.args[1]).op != Op.STORE:
        continue
      view, value = store.args
      name = view.attrs["buffer"]
      if (
        extent != analysis.sizes.get(name)
        or extent > analysis.max_coords
        or view.args[0] is not p.var(loop.args[0].attrs["name"])
        or value.op != Op.CONST_FLOAT
        or value.attrs["value"] != 0.0
        or math.copysign(1.0, value.attrs["value"]) < 0
      ):
        continue
      if name not in formal and name not in analysis.private:
        counts["public or unresolved alias"] += 1
        continue
      analysis.fills[loop] = name
      analysis.reads.setdefault(name, set())
    if not analysis.fills:
      result.append(proc)
      continue
    analysis.run()
    removed = set()
    for fill, name in analysis.fills.items():
      if fill in analysis.observed_fills:
        counts["may be read"] += 1
      elif name in formal and analysis.live_fills.get(fill):
        counts["may escape"] += 1
      else:
        removed.add(fill)
        counts["dropped"] += 1
        counts["elements"] += analysis.sizes[name]
    result.append(rebuild_program(proc, (*analysis.params, *(stmt for stmt in analysis.body if stmt not in removed))) if removed else proc)
  return ProgramNode(prog.op, tuple(result), {**prog.attrs, "dead_fill_counts": tuple(sorted(counts.items()))}, dtype=prog.dtype)
