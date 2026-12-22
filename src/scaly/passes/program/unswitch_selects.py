"""Specialize straight-line stores on a loop-invariant select."""

from collections.abc import Collection, Mapping

from ...ir import program as p
from ...ir.match import Pattern, rewrite
from ...ir.program import ProgramNode, ProgramOp as Op, walk_program
from ...utils.env import _unswitch_max_nodes
from ._common import rebuild_program, trip_count

_INTEGER_DIVISION = {Op.DIV, Op.FLOORDIV, Op.FLOORMOD, Op.MOD}


def unswitch_select(
  rng: ProgramNode, body: list[ProgramNode], private: Collection[str], aliases: Mapping[str, str] | None = None
) -> tuple[tuple[ProgramNode, list[ProgramNode], list[ProgramNode]] | None, str]:
  """Return a guard and two specialized bodies, or the reason the loop was retained."""
  if not body or body[-1].op != Op.STORE or not any(n.op == Op.SELECT for n in walk_program(body[-1])):
    return None, ""
  store = body[-1]
  if (
    not store.dtype.is_floating
    or store.args[1].op != Op.SELECT
    or store.attrs
    or any(s.op != Op.ASSIGN or not s.attrs.get("declare") for s in body[:-1])
  ):
    return None, "body"
  if not trip_count(rng) or rng.attrs.get("carried"):
    return None, "trip count"
  if sum(1 for _ in walk_program(p.block(*body))) > _unswitch_max_nodes():
    return None, "size"

  definitions: dict[str, ProgramNode] = {}
  expand = Pattern(Op.VAR, lambda n: n.attrs["name"] in definitions, lambda n: definitions[n.attrs["name"]])
  for stmt in body[:-1]:
    definitions[stmt.attrs["target"]] = rewrite(stmt.args[0], [expand], rebuild=rebuild_program, fixpoint=False)
  target, value = rewrite(store, [expand], rebuild=rebuild_program, fixpoint=False).args
  if any(
    n.op in _INTEGER_DIVISION and n.dtype.is_integer and (n.args[1].op != Op.CONST_INT or n.args[1].attrs["value"] <= 0)
    for n in walk_program(p.block(target, value, *definitions.values()))
  ):
    return None, "integer division"
  test, yes, no = value.args
  # The same fallback in two nested decisions can share one guard.
  if yes.op == Op.SELECT and yes.args[2] is no:
    inner, yes, _ = yes.args
    test = ProgramNode(Op.AND, (test, inner), dtype=test.dtype)
  elif no.op == Op.SELECT and no.args[1] is yes:
    inner, _, no = no.args
    test = ProgramNode(Op.OR, (test, inner), dtype=test.dtype)
  index = rng.attrs["name"]
  if any(n.op == Op.VAR and n.attrs["name"] == index for n in walk_program(test)):
    return None, "loop-dependent predicate"
  dest = target.attrs["buffer"]
  bases = aliases or {}
  physical_dest = bases.get(dest, dest)
  reads = {bases.get(n.attrs["buffer"], n.attrs["buffer"]) for n in walk_program(test) if n.op == Op.VIEW}
  if physical_dest in reads or physical_dest not in private and not reads.issubset(private):
    return None, "predicate may alias the destination"
  arms = []
  for arm in (yes, no):
    same = arm.op == Op.LOAD and arm.args[0].attrs["buffer"] == dest
    if same and arm.args[0].args != target.args:
      return None, "shifted self-copy"
    arms.append([] if same else [p.store(target, arm)])
  if all(arms) and any(n.op == Op.SELECT for arm in (yes, no) for n in walk_program(arm)):
    return None, "multiple conditions"
  return (test, arms[0], arms[1]), "identity branch" if not all(arms) else "two branches"
