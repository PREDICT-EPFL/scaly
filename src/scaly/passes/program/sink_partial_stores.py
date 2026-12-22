"""Keep a scalar or one lane chunk of partial sums live across a reduction."""

from __future__ import annotations

from collections.abc import Callable

from ...ir import program as p
from ...ir.match import Pattern, rewrite
from ...ir.program import ProgramNode, ProgramOp as Op, RangeKind, walk_program
from ...ir.types import dtypes
from ...utils.names import NameScope
from ...utils.env import _sink_partial_max_lanes
from ._common import rebuild_program, trip_count


def _names(node: ProgramNode) -> set[str]:
  return {n.attrs["name"] for n in walk_program(node) if n.op == Op.VAR}


def _same_tree(a: ProgramNode, b: ProgramNode) -> bool:
  return a is b or (
    a.op == b.op
    and a.attrs == b.attrs
    and a.dtype == b.dtype
    and len(a.args) == len(b.args)
    and all(_same_tree(x, y) for x, y in zip(a.args, b.args, strict=True))
  )


def _lane_address(index: ProgramNode, group: ProgramNode, lane: ProgramNode, *, bounded: bool = False) -> bool:
  # For valid lanes the clamp is the output's logical column. Accept a single
  # column plus a lane-independent offset, so every group writes distinct cells.
  names = {group.attrs["name"], lane.attrs["name"]}
  if index.op == Op.ADD:
    left, right = index.args
    if not _names(left) & names:
      return _lane_address(right, group, lane, bounded=bounded)
    if not _names(right) & names:
      return _lane_address(left, group, lane, bounded=bounded)
  if index.op != Op.MINIMUM:
    return False
  col, last = index.args
  stop = group.args[1]
  static = stop.op == Op.CONST_INT and last.op == Op.CONST_INT and last.attrs["value"] == stop.attrs["value"] - 1
  prefix = bounded and stop is p.add(last, p.const_int(1)) and not _names(last) & names
  return (static or prefix) and col.op == Op.ADD and all(n.op == Op.VAR for n in col.args) and _names(col) == names


def _with_body(loop: ProgramNode, statements: tuple[ProgramNode, ...]) -> ProgramNode:
  return ProgramNode(loop.op, (loop.args[0], *statements), {**loop.attrs, "body_len": len(statements)}, dtype=loop.dtype)


def _sink(loop: ProgramNode, disjoint: Callable[[str, str], bool], names: NameScope, max_lanes: int) -> tuple[ProgramNode, ...] | None:
  rng, *body = loop.args
  if (
    rng.attrs.get("kind") not in (RangeKind.SERIAL, RangeKind.REDUCE)
    or "vector_helper" in loop.attrs
    or loop.attrs.get("exit_var")
    or not trip_count(rng)
    or not body
  ):
    return None

  *prelude, last = body
  if any(n.op != Op.ASSIGN or not n.attrs.get("declare") for n in prelude):
    return None
  group = last if last.op == Op.FOR and "vector_helper" in last.attrs else None
  lane = None
  address_defs: tuple[ProgramNode, ...] = ()
  store = last
  if group is not None:
    if len(group.args) != 2 or group.args[1].op != Op.FOR:
      return None
    lane = group.args[1]
    count, cap = int(group.attrs["vector_count"]), int(lane.args[0].attrs["lane_cap"])
    if cap > max_lanes or count % cap or len(lane.args) < 2:
      return None
    store = lane.args[-1]
    address_defs = lane.args[1:-1]
    if any(n.op != Op.ASSIGN or not n.attrs.get("declare") or not n.dtype.is_integer for n in address_defs):
      return None
    lane_names = {group.args[0].attrs["name"], lane.args[0].attrs["name"]}
    if any(_names(n) & lane_names for n in prelude):
      return None

  if store.op != Op.STORE or store.attrs or store.dtype != dtypes.float64:
    return None
  target, value = store.args
  if target.attrs.get("lane_local") or value.op not in (Op.ADD, Op.SUB):
    return None
  buffer = target.attrs["buffer"]
  old = next((arg for arg in value.args if arg.op == Op.LOAD and _same_tree(arg.args[0], target)), None)
  if old is None:
    return None

  reduction_names = {rng.attrs["name"], *(n.attrs["target"] for n in prelude)}
  if any(n.attrs["target"] in reduction_names for n in address_defs):
    return None
  index = target.args[0]
  for decl in reversed(address_defs):
    pattern = Pattern(Op.VAR, lambda n: n.attrs["name"] == decl.attrs["target"], lambda _: decl.args[0])
    index = rewrite(index, [pattern], rebuild=rebuild_program, fixpoint=False)
  address_nodes = tuple(walk_program(p.block(index, *address_defs)))
  if any(n.op == Op.LOAD for n in address_nodes) or any(n.op == Op.VAR and n.attrs["name"] in reduction_names for n in address_nodes):
    return None
  if group is not None and lane is not None:
    if not target.attrs.get("lane_stride") == 1 or not _lane_address(
      index, group.args[0], lane.args[0], bounded=bool(group.attrs.get("demanded_vector"))
    ):
      return None

  for expr in (*prelude, value):
    for node in walk_program(expr):
      if node.op == Op.LOAD and not (expr is value and node is old) and not disjoint(buffer, node.args[0].attrs["buffer"]):
        return None

  acc = names.allocate("partial_sum")
  assignment = p.assign(acc, old, declare=True)
  rhs = rewrite(value, [Pattern(Op.LOAD, lambda n: n is old, lambda _: p.var(acc, dtype=value.dtype))], rebuild=rebuild_program, fixpoint=False)
  reduction = _with_body(loop, (*prelude, p.assign(acc, rhs)))
  result = (assignment, reduction, p.store(target, p.var(acc, dtype=value.dtype)))
  if group is not None and lane is not None:
    return (_with_body(group, (_with_body(lane, (*address_defs, *result)),)),)
  return result


def sink_partial_stores(body: list[ProgramNode], disjoint: Callable[[str, str], bool], names: NameScope) -> tuple[list[ProgramNode], int]:
  """Sink reductions with one invariant destination and no competing read or effect."""
  count = 0

  max_lanes = _sink_partial_max_lanes()

  def transform(stmt: ProgramNode) -> tuple[ProgramNode, ...]:
    nonlocal count
    if stmt.op == Op.FOR:
      if result := _sink(stmt, disjoint, names, max_lanes):
        count += 1
        return result
      if "vector_helper" not in stmt.attrs:
        return (_with_body(stmt, tuple(n for child in stmt.args[1:] for n in transform(child))),)
    elif stmt.op == Op.IF:
      return (rebuild_program(stmt, (stmt.args[0], *(transform(branch)[0] for branch in stmt.args[1:]))),)
    elif stmt.op == Op.BLOCK:
      return (rebuild_program(stmt, tuple(n for child in stmt.args for n in transform(child))),)
    return (stmt,)

  return [n for stmt in body for n in transform(stmt)], count
