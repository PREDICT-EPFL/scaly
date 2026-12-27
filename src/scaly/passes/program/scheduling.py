"""Schedule bounded scalar expression trees into Program assignments."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

from ...ir import program as p
from ...ir.program import ProgramNode, ProgramOp
from ..arith import CONSTANTS
from ...utils.names import NameScope
from ._common import trip_count

MAX_SCALAR_DEPTH = 32


def remove_empty_loops(body: Sequence[ProgramNode]) -> list[ProgramNode]:
  """Drop statically empty loops and any enclosing loops left with no work."""
  kept = []
  for stmt in body:
    if stmt.op == ProgramOp.FOR:
      rng, *children = stmt.args
      exit_var = stmt.attrs.get("exit_var")
      if not exit_var and trip_count(rng) == 0:
        continue
      children = remove_empty_loops(children)
      if not children and stmt.args[1:] and not exit_var:
        continue
      stmt = ProgramNode(stmt.op, (rng, *children), {**stmt.attrs, "body_len": len(children)}, dtype=stmt.dtype)
    elif stmt.op == ProgramOp.IF:
      stmt = ProgramNode(stmt.op, (stmt.args[0], *remove_empty_loops(stmt.args[1:])), stmt.attrs, dtype=stmt.dtype)
    elif stmt.op == ProgramOp.BLOCK:
      stmt = p.block(*remove_empty_loops(stmt.args))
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
