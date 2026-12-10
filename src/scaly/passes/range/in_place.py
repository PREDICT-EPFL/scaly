"""Prove buffer reuse from the expression schedule and the entries each operation reads."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ...ad.rules import ELEMENTWISE
from ...ir.expr import Expr, ExprOp, _index_values, callees_of, invocation_key, topo
from ...ir.program import ProgramOp
from ...ir.range import Dense, RangeNode, RangeOp, SparseSlot, domain_of, length as extent, toposort
from ...ir.types import DType
from ...function.concrete import ConcreteFunction
from .symbolic import is_const, is_table, values as table_values


_EXACT_INDEX_OPS = {
  ProgramOp.NEG,
  ProgramOp.ADD,
  ProgramOp.SUB,
  ProgramOp.MUL,
  ProgramOp.FLOORDIV,
  ProgramOp.FLOORMOD,
  ProgramOp.MINIMUM,
  ProgramOp.MAXIMUM,
  ProgramOp.LT,
  ProgramOp.LE,
  ProgramOp.EQ,
  ProgramOp.NE,
  ProgramOp.AND,
  ProgramOp.OR,
  ProgramOp.NOT,
  ProgramOp.SELECT,
  ProgramOp.CAST,
}
_INDEX_RULES = {row.program: row.numpy for row in ELEMENTWISE.values() if row.program in _EXACT_INDEX_OPS}


def _integer_values(op: ProgramOp, args: list[np.ndarray], dtype: DType) -> np.ndarray | None:
  try:
    result = np.asarray(_INDEX_RULES[op](*(arg.astype(object) for arg in args)))
  except ArithmeticError:
    return None
  # Python integers expose overflow before a C integer conversion or arithmetic operation.
  low, high = (0, 1) if dtype.is_bool else (np.iinfo(dtype.numpy()).min, np.iinfo(dtype.numpy()).max)
  if np.any(result < low) or np.any(result > high):
    return None
  return result.astype(dtype.numpy())


def _exact_index(node: Expr, values: dict[int, np.ndarray], length: int) -> np.ndarray | None:
  op = ELEMENTWISE[node.op].program
  if op not in _INDEX_RULES or any(arg.type.dtype.is_floating for arg in (*node.args, node)):
    return None
  rank = len(node.shape)
  args = [values[arg.id].reshape((length, *(1,) * (rank - len(arg.shape)), *arg.shape)) for arg in node.args]
  return _integer_values(op, args, node.type.dtype)


def range_index_batches(position: RangeNode, step: RangeNode, steps: int) -> np.ndarray | None:
  """Evaluate a buffer address at every step and over its own local ranges, where known."""

  def inputs(node: RangeNode) -> tuple[RangeNode, ...]:
    if node.op == RangeOp.INDEX:
      src, at = node.args
      if is_table(src):
        return (at,)
      if is_const(at) and at.attrs["value"] == 0 and src.op == RangeOp.STORE and len(src.args) == 3 and src.args[1] is at:
        return (src.args[2],)
      return ()
    return node.args if node.op in _INDEX_RULES else ()

  order = toposort((position,), inputs)
  axes = [n for n in order if n.op == RangeOp.RANGE]
  if any(not isinstance(domain_of(r), (Dense, SparseSlot)) for r in axes):
    return None
  shape = (steps, *(extent(domain_of(r)) or 0 for r in axes))
  if np.prod(shape, dtype=object) > 65536:
    return None
  step_grid, *grid = np.ogrid[tuple(slice(n) for n in shape)]
  known = dict(zip(axes, grid, strict=True))
  for node in order:
    if node.dtype.is_floating:
      return None
    if node.op == RangeOp.RANGE:
      continue
    if is_const(node):
      known[node] = np.asarray(node.attrs["value"], dtype=node.dtype.numpy())
    elif node.op == RangeOp.INDEX:
      src, at = node.args
      args = inputs(node)
      if src is step and is_const(at) and at.attrs["value"] == 0:
        known[node] = step_grid
      elif args and is_table(src):
        data, ix = table_values(src), known[at]
        if np.any(ix < 0) or np.any(ix >= len(data)):
          return None
        known[node] = data[ix]
      elif args:
        known[node] = known[args[0]]
      else:
        return None
    elif node.op in _INDEX_RULES and (evaluated := _integer_values(ProgramOp(node.op), [known[a] for a in node.args], node.dtype)) is not None:
      known[node] = evaluated
    else:
      return None
  return np.broadcast_to(known[position], shape).reshape(steps, -1)


def index_batches(nodes: tuple[Expr, ...], length: int, step: Expr | None) -> dict[int, np.ndarray]:
  """Evaluate all known indices for all steps together, without evaluating carry data."""
  values: dict[int, np.ndarray] = {}
  for node in nodes:
    if node is step:
      values[node.id] = np.arange(length, dtype=np.int64).reshape((length,) + (1,) * len(node.shape))
    elif node.value is not None:
      values[node.id] = np.broadcast_to(np.asarray(node.value), (length, *node.shape))
    elif node.op in ELEMENTWISE and all(arg.id in values for arg in node.args):
      result = _exact_index(node, values, length)
      if result is not None:
        values[node.id] = result
    elif node.op == ExprOp.RESHAPE and node.args[0].id in values:
      values[node.id] = values[node.args[0].id].reshape((length, *node.shape))
  return values


def _indices(node: Expr, batches: dict[int, np.ndarray], length: int) -> np.ndarray | None:
  base, index = node.args[:2]
  if index.value is not None:
    return np.broadcast_to(_index_values(node).reshape(1, -1), (length, node.args[2].size if node.op == ExprOp.SCATTER else node.size))
  if index.id not in batches:
    return None
  entries = batches[index.id].reshape(length, index.size)
  axis = node.attrs.get("axis")
  if axis is None:
    return entries
  before = int(np.prod(base.shape[:axis]))
  after = int(np.prod(base.shape[axis + 1 :]))
  addresses = (np.arange(before)[None, :, None, None] * base.shape[axis] + entries[:, None, :, None]) * after + np.arange(after)[None, None, None, :]
  return addresses.reshape(length, before * index.size * after)


def _reads(node: Expr, operand: Expr, batches: dict[int, np.ndarray], length: int) -> np.ndarray | None:
  # These rules describe value reads. In particular FLOOR and CEIL read every operand entry.
  if node.op == ExprOp.GATHER and node.args[0] is operand and operand.op in (ExprOp.INPUT, ExprOp.SCATTER):
    return _indices(node, batches, length)
  return None


_ALIASES = {ExprOp.RESHAPE, ExprOp.STOP_GRADIENT, ExprOp.SLICE, ExprOp.PACK, ExprOp.VALUES, ExprOp.PRINT}


def _aliases(nodes: tuple[Expr, ...], versions: set[Expr]) -> set[Expr]:
  aliases = set(versions)
  for node in nodes:
    if node.op in _ALIASES and node.args[0] in aliases:
      aliases.add(node)
  return aliases


def _safe_link(
  nodes: tuple[Expr, ...], link: Expr, versions: set[Expr], outputs: tuple[Expr, ...], batches: dict[int, np.ndarray], length: int
) -> bool:
  versions = _aliases(nodes, versions)
  if any(arg in versions for arg in link.args[1:]):
    return False
  position = nodes.index(link)
  later = [node for node in nodes[position + 1 :] if any(arg in versions for arg in node.args)]
  if any(out in versions for out in outputs):
    return False
  if not later:
    return True
  writes = _indices(link, batches, length)
  if writes is None:
    return False
  size = link.args[0].size
  if size and length > np.iinfo(np.int64).max // size:
    return False
  offsets = np.arange(length, dtype=np.int64)[:, None] * size
  written = (writes + offsets).reshape(-1)
  for node in later:
    for operand in node.args:
      if operand not in versions:
        continue
      reads = _reads(node, operand, batches, length)
      if reads is None or np.isin((reads + offsets).reshape(-1), written).any():
        return False
  return True


# Readers that lowering always stores, so a reader computed before a loop never runs after it.
_STORED_READERS = {ExprOp.LOOP, ExprOp.CALL, ExprOp.COND, ExprOp.EXTERN, ExprOp.SCATTER}


def _stored_reader(node: Expr) -> bool:
  return node.op in _STORED_READERS or node.op == ExprOp.GATHER and (node.args[1].value is None or node.attrs["mode"] == "fill")


def _safe_loop_link(nodes: tuple[Expr, ...], link: Expr, versions: set[Expr], outputs: tuple[Expr, ...]) -> bool:
  """A carry of an inner loop can run in the buffer of its initial value when nothing else reads that value
  after the loop: every other reader is stored and is computed before the loop, which depends on it."""
  versions = _aliases(nodes, versions)
  carry = link.attrs["output"]
  if any(arg in versions for position, arg in enumerate(link.args) if position != carry) or any(out in versions for out in outputs):
    return False
  # A loop result built twice, under different lowering hints, is one value with two nodes: either could
  # take the buffer, and a read of the other escapes the reader checks. Such a chain is not proved.
  if any(_duplicated(nodes, version) for version in (*versions, link) if version.op == ExprOp.LOOP):
    return False
  key = invocation_key(link)
  before = {node.id for node in topo(link.args)}
  for node in nodes:
    if node in versions or callees_of(node) and invocation_key(node) == key or not any(arg in versions for arg in node.args):
      continue
    if node.id not in before or not _stored_reader(node):
      return False
  return True


def _duplicated(nodes: tuple[Expr, ...], result: Expr) -> bool:
  """Whether another node is the same result of the same loop invocation."""
  key, output = invocation_key(result), result.attrs["output"]
  return any(node is not result and node.op == ExprOp.LOOP and node.attrs["output"] == output and invocation_key(node) == key for node in nodes)


def _loop_trajectories(nodes: tuple[Expr, ...], link: Expr) -> set[int]:
  """The carries of ``link``'s loop whose trajectories some node reads."""
  key, count = invocation_key(link), len(link.attrs["callee"].results)
  outputs = {int(node.attrs["output"]) for node in nodes if node.op == ExprOp.LOOP and invocation_key(node) == key}
  return {c for c in range(link.attrs["n_carry"]) if count + 1 + c in outputs}


def carry_chains(
  fun: ConcreteFunction,
  n_carry: int,
  length: int,
  index: bool,
  excluded: set[int],
  inner: Callable[[Expr, set[int]], frozenset[int]] | None = None,
  *,
  fill: bool = False,
  sparse: bool = False,
) -> dict[int, tuple[Expr, ...] | str]:
  """The chain of in-place updates each loop carry can reuse its storage through, or why it cannot.

  ``fill`` lets a ``fill``-mode scatter be a link, for a lowering that drops its out-of-range updates in place.
  ``sparse`` admits sparse carries for a lowering that uses the same stored order throughout a chain.
  """
  nodes = tuple(fun.nodes)
  batches: dict[int, np.ndarray] | None = None
  proved: dict[int, tuple[Expr, ...] | str] = {}
  for k in range(n_carry):
    if k in excluded:
      proved[k] = "its trajectory is used"
      continue
    if not sparse and fun.inputs[k].type.pattern is not None:
      proved[k] = "it is sparse"
      continue
    chain: list[Expr] = []
    current = fun.outputs[k]
    while True:
      if current.op == ExprOp.SCATTER and (fill or current.attrs["mode"] != "fill") and current.type.pattern is None:
        chain.append(current)
        current = current.args[0]
      elif (
        inner is not None
        and current.op == ExprOp.LOOP
        and (carry := int(current.attrs["output"])) < current.attrs["n_carry"]
        and carry in inner(current, _loop_trajectories(nodes, current))
      ):
        chain.append(current)
        current = current.args[carry]
      else:
        break
    if current is not fun.inputs[k]:
      proved[k] = "its update is not a chain of scatters and in-place loops on it"
      continue
    chain.reverse()
    versions = {current}
    proved[k] = tuple(chain)
    for link in chain:
      if link.op == ExprOp.LOOP:
        if not _safe_loop_link(nodes, link, versions, tuple(fun.outputs)):
          proved[k] = "a value it had before an inner loop is read after it"
          break
        versions.add(link)
        continue
      later = nodes[nodes.index(link) + 1 :]
      if any(any(arg in versions for arg in node.args) for node in later):
        if batches is None:
          batches = index_batches(nodes, length, fun.inputs[n_carry] if index else None)
      if not _safe_link(nodes, link, versions, tuple(fun.outputs), batches or {}, length):
        proved[k] = "a value it had before a scatter may be read after it"
        break
      versions.add(link)
  return proved
