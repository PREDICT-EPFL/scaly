"""Schedule bounded scalar expression trees into Program assignments."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

from ...ir import program as p
from ...ir.program import ProgramNode, ProgramOp, walk_program
from ..arith import CONSTANTS, fold_program
from ...utils.names import NameScope
from ._common import rebuild_program, substitute_var, trip_count

MAX_SCALAR_DEPTH = 32


def _fold_index(node: ProgramNode, args: tuple[ProgramNode, ...]) -> ProgramNode:
  """``node`` with new ``args``, folding what a known loop variable decides: index arithmetic and selections, not sums of floats."""
  node = rebuild_program(node, args)
  return node if node.dtype.is_floating and node.op != ProgramOp.SELECT else fold_program(node)


def _leaves_loop(body: Sequence[ProgramNode]) -> bool:
  """Whether ``body`` can leave the loop around it."""
  return any(s.op == ProgramOp.BREAK_IF or s.op in {ProgramOp.IF, ProgramOp.BLOCK} and _leaves_loop(s.args) for s in body)


def remove_trivial_loops(body: Sequence[ProgramNode]) -> list[ProgramNode]:
  """Drop loops without a step or without work, and put the body of a loop of one step in its place, with the indices this makes constant."""
  kept = []
  constants: dict[str, ProgramNode] = {}
  for stmt in body:
    for name, value in constants.items():
      stmt = substitute_var(stmt, name, value, _fold_index)
    if stmt.op == ProgramOp.ASSIGN and stmt.attrs.get("declare") and stmt.args[0].op == ProgramOp.CONST_INT:
      target = stmt.attrs["target"]
      if sum(n.op == ProgramOp.ASSIGN and n.attrs["target"] == target for n in walk_program(p.block(*body))) == 1:
        constants[target] = stmt.args[0]
        continue
    if stmt.op == ProgramOp.FOR:
      rng, *children = stmt.args
      exit_var = stmt.attrs.get("exit_var")
      trips = None if exit_var else trip_count(rng)
      if trips == 0:
        continue
      if trips == 1 and "vector_pending" not in stmt.attrs:
        once = children[:-1] if children and children[-1].op == ProgramOp.BREAK_IF else children  # there is no next step to skip
        if not _leaves_loop(once):
          kept.extend(remove_trivial_loops([substitute_var(child, rng.attrs["name"], rng.args[0], _fold_index) for child in once]))
          continue
      children = remove_trivial_loops(children)
      if not children and stmt.args[1:] and not exit_var:
        continue
      stmt = ProgramNode(stmt.op, (rng, *children), {**stmt.attrs, "body_len": len(children)}, dtype=stmt.dtype)
    elif stmt.op == ProgramOp.IF:
      stmt = ProgramNode(stmt.op, (stmt.args[0], *remove_trivial_loops(stmt.args[1:])), stmt.attrs, dtype=stmt.dtype)
    elif stmt.op == ProgramOp.BLOCK:
      stmt = p.block(*remove_trivial_loops(stmt.args))
    kept.append(stmt)
  return kept


class ScalarNameAllocator:
  """Allocate scalar locals through the procedure's name authority."""

  def __init__(self, occupied: set[str] | NameScope) -> None:
    self.scope = occupied if isinstance(occupied, NameScope) else NameScope(occupied)
    self.serial = 0

  def fresh(self) -> str:
    while self.scope.contains(name := f"v{self.serial}"):
      self.serial += 1
    self.serial += 1
    return self.scope.allocate(name)


def schedule_values(
  roots: Sequence[ProgramNode],
  names: ScalarNameAllocator,
  *,
  lanes: bool = True,
) -> tuple[list[ProgramNode], tuple[ProgramNode, ...]]:
  """Name shared and deep work. In ``lanes`` code a product of two locals or constants used twice stays at both uses."""
  order: list[ProgramNode] = []
  seen: set[ProgramNode] = set()
  pending = [(root, False) for root in reversed(roots)]
  while pending:
    node, ready = pending.pop()
    if node in seen:
      continue
    if not ready:
      pending.append((node, True))
      pending.extend((arg, False) for arg in reversed(node.args))
      continue
    seen.add(node)
    order.append(node)

  uses = Counter(arg for node in order for arg in node.args)
  uses.update(roots)
  values: dict[ProgramNode, ProgramNode] = {}
  depth: dict[ProgramNode, int] = {}
  declarations: list[ProgramNode] = []
  for node in order:
    args = tuple(values[arg] for arg in node.args)
    value = ProgramNode(node.op, args, node.attrs, dtype=node.dtype)
    d = 1 + max((depth[arg] for arg in node.args), default=0)
    can_name = node.op in p.SCALAR_OPS - {*CONSTANTS, ProgramOp.VAR}
    local_product = (
      lanes and node.op == ProgramOp.MUL and node.dtype.is_floating and uses[node] == 2 and all(arg.op in {*CONSTANTS, ProgramOp.VAR} for arg in args)
    )
    # A clamp of a lane's index stays where it is used: the renderer drops it for the first lane, and a name would be an array.
    clamp = node.op == ProgramOp.MINIMUM and node.dtype.is_integer and d <= 3
    if can_name and ((uses[node] > 1 and not local_product and not clamp) or d >= MAX_SCALAR_DEPTH):
      name = names.fresh()
      declarations.append(p.assign(name, value, declare=True))
      value, d = p.var(name, node.dtype), 0
    values[node], depth[node] = value, d
  return declarations, tuple(values[root] for root in roots)
