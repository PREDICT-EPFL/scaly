"""Delay repeatedly overwritten scan stores until a bounded while-loop can observe them."""

from ...ir import program as p
from ...ir.match import Pattern, rewrite
from ...ir.program import ProgramNode, ProgramOp as Op, RangeKind, walk_program
from ...ir.types import dtypes
from ...utils.names import NameScope
from ..arith import constant
from ._common import buffer_refs, rebuild_program

type _Interval = tuple[int, int]
type _Regions = dict[str, _Interval | None]


def _bounds(node: ProgramNode, known: _Regions) -> _Interval | None:
  if node.op == Op.CONST_INT:
    n = int(node.attrs["value"])
    return n, n
  if node.op == Op.VAR:
    return known.get(node.attrs["name"])
  if node.dtype != dtypes.int64 or node.op not in (Op.ADD, Op.SUB, Op.MUL, Op.MINIMUM, Op.MAXIMUM):
    return None
  a, b = (_bounds(arg, known) for arg in node.args)
  if a is None or b is None:
    return None
  if node.op == Op.ADD:
    low, high = a[0] + b[0], a[1] + b[1]
  elif node.op == Op.SUB:
    low, high = a[0] - b[1], a[1] - b[0]
  elif node.op == Op.MUL:
    products = [x * y for x in a for y in b]
    low, high = min(products), max(products)
  else:
    bound = min if node.op == Op.MINIMUM else max
    low, high = bound(a[0], b[0]), bound(a[1], b[1])
  return (low, high) if -(1 << 63) <= low <= high < (1 << 63) else None


def _accesses(stmts: tuple[ProgramNode, ...], initial: _Regions) -> tuple[_Regions, _Regions]:
  reads: _Regions = {}
  writes: _Regions = {}

  def record(result: _Regions, view: ProgramNode, known: _Regions, width: int = 1) -> None:
    name = view.attrs["buffer"]
    at = _bounds(view.args[0], known)
    region = None if at is None else (at[0], at[1] + width - 1)
    if name in result:
      old = result[name]
      region = None if old is None or region is None else (min(old[0], region[0]), max(old[1], region[1]))
    result[name] = region

  def visit(items: tuple[ProgramNode, ...], known: _Regions) -> None:
    for s in items:
      if s.op == Op.BLOCK:
        visit(s.args, known)
        continue
      if s.op == Op.FOR:
        for item in walk_program(s):
          if item.op == Op.ASSIGN and not item.attrs.get("declare"):
            known.pop(item.attrs["target"], None)
        rng = s.args[0]
        for n in walk_program(rng):
          if n.op == Op.LOAD:
            record(reads, n.args[0], known)
        start, stop, step = (_bounds(arg, known) for arg in rng.args)
        span = None if start is None or stop is None or step is None or step[0] < 1 else (start[0], stop[1] - 1)
        if span is None or span[0] <= span[1]:
          visit(s.args[1:], {**known, rng.attrs["name"]: span})
        continue
      for n in walk_program(s):
        if n.op == Op.LOAD:
          record(reads, n.args[0], known)
        elif n.op in (Op.STORE, Op.STORE_PAIR):
          record(writes, n.args[0], known, 2 if n.op == Op.STORE_PAIR else 1)
      if s.op == Op.ASSIGN:
        known[s.attrs["target"]] = _bounds(s.args[0], known) if s.dtype == s.args[0].dtype == dtypes.int64 else None

  visit(stmts, initial.copy())
  return reads, writes


def _overlap(first: _Regions, second: _Regions) -> bool:
  for name in first.keys() & second.keys():
    a, b = first[name], second[name]
    if a is None or b is None or not (a[1] < b[0] or b[1] < a[0]):
      return True
  return False


def _scalar_refs(stmts: tuple[ProgramNode, ...], op: Op, attr: str) -> set[str]:
  return {n.attrs[attr] for s in stmts for n in walk_program(s) if n.op == op}


def _peel(scan: ProgramNode, names: NameScope) -> tuple[ProgramNode, ...]:
  rng, *body = scan.args
  renames = {s.attrs["target"]: names.allocate(s.attrs["target"]) for s in body if s.op == Op.ASSIGN and s.attrs.get("declare")}
  index = rng.attrs["name"]
  patterns = [
    Pattern(Op.VAR, lambda n: n.attrs["name"] == index, lambda _: p.const_int(0)),
    Pattern(Op.VAR, lambda n: n.attrs["name"] in renames, lambda n: p.var(renames[n.attrs["name"]], n.dtype)),
    Pattern(
      Op.ASSIGN,
      lambda n: n.attrs["target"] in renames,
      lambda n: p.assign(renames[n.attrs["target"]], n.args[0], n.dtype, declare=bool(n.attrs.get("declare"))),
    ),
  ]
  return tuple(rewrite(s, patterns, rebuild=rebuild_program, fixpoint=False) for s in body)


def elide_overwritten_stores(
  body: list[ProgramNode], stop: ProgramNode, shortened: set[str], iteration: ProgramNode, count: ProgramNode, names: NameScope
) -> list[ProgramNode]:
  """Peel the prefix a stop probe reads and guard the suffix's write-only output stores."""
  if not shortened or count.op != Op.CONST_INT or int(count.attrs["value"]) < 2:
    return body
  stop_store = p.store(stop, constant(False, dtypes.bool_))
  probes = [(i, stmt) for i, stmt in enumerate(body) if stmt.op == Op.IF and stmt.args[2].args == (stop_store,)]
  if len(probes) != 1:
    return body
  cut, probe = probes[0]
  cond, yes, _ = probe.args
  prefix = tuple(body[:cut])
  tail = tuple(body[cut + 1 :])
  if any(n.op in (Op.CALL, Op.PRINT, Op.BREAK_IF) for s in body if s.op != Op.BREAK_IF for n in walk_program(s)):
    return body
  breaks = [i for i, s in enumerate(body) if s.op == Op.BREAK_IF]
  if len(breaks) != 1 or stop.attrs["buffer"] in buffer_refs(p.block(*tail)).writes:
    return body
  candidates = []
  for i, stmt in enumerate(prefix):
    if stmt.op != Op.FOR or stmt.attrs.get("exit_var"):
      continue
    rng, *scan = stmt.args
    if not rng.attrs.get("carried") or rng.attrs["kind"] != RangeKind.SERIAL or any(s.op not in (Op.STORE, Op.ASSIGN) for s in scan):
      continue
    start, end, step = rng.args
    if start != p.const_int(0) or step != p.const_int(1) or end.op != Op.CONST_INT or int(end.attrs["value"]) < 2:
      continue
    stores = [s for s in scan if s.op == Op.STORE and s.args[0].attrs["buffer"] in shortened and s.args[1].op == Op.VAR]
    if stores:
      candidates.append((i, stmt, stores))
  if len(candidates) != 1:
    return body
  first, scan_loop, stores = candidates[0]
  if breaks[0] >= first:
    return body
  rng, *scan = scan_loop.args
  between = prefix[first + 1 :]
  if any(n.op in (Op.IF, Op.BUFFER, Op.BREAK_IF) for s in between for n in walk_program(s)):
    return body
  before = p.block(*prefix[:first])
  observed = {s.args[0].attrs["buffer"] for s in stores}
  # All skipped coordinates are overwritten at the same indices on every trip.
  # The only readers outside the prefix are in the probe's true branch.
  if observed & (buffer_refs(before).reads | buffer_refs(p.block(*tail)).reads | buffer_refs(scan_loop).reads):
    return body
  if any(s.op == Op.STORE and s.args[0].attrs["buffer"] in observed and s not in stores for s in scan):
    return body
  if _scalar_refs(tuple(stores), Op.VAR, "name") & {s.attrs["target"] for s in scan if s.op == Op.ASSIGN and not s.attrs.get("declare")}:
    return body
  if not observed & buffer_refs(yes).reads:
    return body
  if _scalar_refs((*between, cond), Op.VAR, "name") & _scalar_refs(tuple(scan), Op.ASSIGN, "target"):
    return body
  if _scalar_refs(between, Op.ASSIGN, "target") & _scalar_refs(tuple(scan), Op.VAR, "name"):
    return body
  later: _Regions = {rng.attrs["name"]: (1, int(rng.args[1].attrs["value"]) - 1)}
  suffix_reads, suffix_writes = _accesses(tuple(scan), later)
  if any(suffix_writes[name] is None for name in observed):
    return body
  widths: _Regions = {
    n.attrs["lane_width"]: (1, int(n.attrs["lane_cap"])) for s in between for n in walk_program(s) if n.op == Op.RANGE and "lane_width" in n.attrs
  }
  moved_reads, moved_writes = _accesses((*between, cond), widths)
  if _overlap(suffix_writes, moved_reads) or _overlap(suffix_writes, moved_writes) or _overlap(suffix_reads, moved_writes):
    return body

  # A break before the next overwrite would expose a stale result at the iteration cap.
  probe_name = names.allocate("stop_prefix")
  materialize = names.allocate("write_trajectory")
  at_cap = ProgramNode(Op.EQ, (iteration, p.const_int(int(count.attrs["value"]) - 1)), dtype=dtypes.bool_)
  keep = ProgramNode(Op.OR, (p.var(probe_name, dtypes.bool_), at_cap), dtype=dtypes.bool_)
  remaining = ProgramNode(Op.RANGE, (p.const_int(1), *rng.args[1:]), rng.attrs, dtype=rng.dtype)
  guarded = p.if_(p.var(materialize, dtypes.bool_), stores)
  return [
    *prefix[:first],
    *_peel(scan_loop, names),
    *between,
    p.assign(probe_name, cond, declare=True),
    p.assign(materialize, keep, declare=True),
    p.for_(remaining, [*(s for s in scan if s not in stores), guarded]),
    p.if_(p.var(probe_name, dtypes.bool_), yes.args, probe.args[2].args),
    *tail,
  ]
