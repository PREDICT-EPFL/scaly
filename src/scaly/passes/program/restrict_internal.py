"""Prove private C pointer parameters disjoint after procedure merging and workspace packing."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from enum import IntEnum
from itertools import combinations

from ...ir.program import ProgramNode, ProgramOp, walk_program
from ...ir.types import DType
from ._common import _call_arg_buffer, _proc_parts, _rebuild_proc, _size_of, buffer_refs, name_scope, trip_count
from .sink_partial_stores import sink_partial_stores
from .vector import lane_captures


class _Alias(IntEnum):
  DISJOINT = 0
  PUBLIC = 1
  UNRESOLVED = 2
  OVERLAP = 3


@dataclass(frozen=True)
class _Region:
  # Integer bases are formal indices, including the synthetic workspace formals. Other
  # bases are allocated in the procedure. Offsets bound the bytes in the original storage.
  base: int | str
  start: int
  end: int

  def slice(self, first: int, last: int, size: int) -> _Region | None:
    if first < 0 or self.start + last + size > self.end:
      return None
    return _Region(self.base, self.start + first, self.start + last + size)


type _Facts = dict[tuple[int, int], _Alias]
type _Bounds = dict[str, tuple[int, int]]
type _Storage = dict[str, _Region | None]
type _Workspace = dict[DType, _Region]


def _alias(a: _Region | None, b: _Region | None, facts: _Facts) -> _Alias:
  if a is None or b is None:
    return _Alias.UNRESOLVED
  if a.base == b.base:
    return _Alias.DISJOINT if a.end <= b.start or b.end <= a.start else _Alias.OVERLAP
  if isinstance(a.base, int) and isinstance(b.base, int):
    return facts.get((min(a.base, b.base), max(a.base, b.base)), _Alias.UNRESOLVED)
  return _Alias.DISJOINT


def _qualify(regions: list[_Region | None], writes: list[bool], facts: _Facts, *, opaque: bool = False) -> list[_Alias]:
  reasons = [_Alias.UNRESOLVED if r is None or opaque else _Alias.DISJOINT for r in regions]
  if not opaque:
    for i, j in combinations(range(len(regions)), 2):
      if writes[i] or writes[j]:
        result = _alias(regions[i], regions[j], facts)
        reasons[i] = max(reasons[i], result)
        reasons[j] = max(reasons[j], result)
  return reasons


def _bytes(buf: ProgramNode) -> int:
  return _size_of(buf.attrs["shape"]) * buf.dtype.itemsize


def _storage(params: list[ProgramNode], layout: tuple[tuple[DType, int], ...], declarations: list[ProgramNode]) -> tuple[_Storage, _Workspace]:
  buffers: _Storage = {buf.attrs["name"]: _Region(i, 0, _bytes(buf)) for i, buf in enumerate(params)}
  workspace = {dtype: _Region(i, 0, size * dtype.itemsize) for i, (dtype, size) in enumerate(layout, start=len(params))}
  for buf in declarations:
    name = buf.attrs["name"]
    region = None
    if "workspace_offset" in buf.attrs:
      bank = workspace.get(buf.dtype)
      offset = int(buf.attrs["workspace_offset"]) * buf.dtype.itemsize
      if bank is not None:
        region = bank.slice(offset, offset, _bytes(buf))
    elif buf.attrs["address_space"] in {"private", "constant"}:
      region = _Region(name, 0, _bytes(buf))
    buffers[name] = region if name not in buffers else None
  return buffers, workspace


def _index_bounds(expr: ProgramNode, bounds: _Bounds) -> tuple[int, int] | None:
  if expr.op == ProgramOp.CONST_INT:
    value = int(expr.attrs["value"])
    return value, value
  if expr.op == ProgramOp.VAR:
    return bounds.get(expr.attrs["name"])
  if expr.op not in (ProgramOp.ADD, ProgramOp.SUB, ProgramOp.MUL) or not expr.dtype.is_integer:
    return None
  a, b = (_index_bounds(arg, bounds) for arg in expr.args)
  if a is None or b is None:
    return None
  if expr.op == ProgramOp.ADD:
    low, high = a[0] + b[0], a[1] + b[1]
  elif expr.op == ProgramOp.SUB:
    low, high = a[0] - b[1], a[1] - b[0]
  else:
    products = [x * y for x in a for y in b]
    low, high = min(products), max(products)
  limit = 1 << (expr.dtype.bits - 1)
  return (low, high) if -limit <= low <= high < limit else None


def _statements(node: ProgramNode) -> tuple[ProgramNode, ...]:
  if node.op in (ProgramOp.FOR, ProgramOp.IF):
    return node.args[1:]
  return node.args if node.op == ProgramOp.BLOCK else ()


def _calls(body: list[ProgramNode], unbounded: set[str], bounds: _Bounds) -> Iterator[tuple[ProgramNode, _Bounds]]:
  for stmt in body:
    if stmt.op == ProgramOp.CALL:
      yield stmt, bounds
    children = _statements(stmt)
    if children:
      inner = bounds
      if stmt.op == ProgramOp.FOR:
        rng = stmt.args[0]
        name = rng.attrs["name"]
        inner = {k: v for k, v in bounds.items() if k != name}
        if name not in unbounded and (count := trip_count(rng)):
          first, _, step = (int(arg.attrs["value"]) for arg in rng.args)
          inner[name] = first, first + (count - 1) * step
      yield from _calls(list(children), unbounded, inner)


def _actuals(
  call: ProgramNode, sizes: list[int], layout: tuple[tuple[DType, int], ...], buffers: _Storage, workspace: _Workspace, bounds: _Bounds
) -> list[_Region | None]:
  args = call.args[: int(call.attrs["n_in"]) + int(call.attrs["n_out"])]
  if len(args) != len(sizes) or tuple(dtype for dtype, _ in call.attrs.get("workspace_offsets", ())) != tuple(dtype for dtype, _ in layout):
    return [None] * (len(sizes) + len(layout))
  regions = []
  for arg, size in zip(args, sizes, strict=True):
    name = _call_arg_buffer(arg)
    region = None if name is None else buffers.get(name)
    span = (0, 0) if arg.op == ProgramOp.BUFFER else _index_bounds(arg.args[0], bounds) if arg.op == ProgramOp.VIEW else None
    regions.append(region.slice(span[0] * arg.dtype.itemsize, span[1] * arg.dtype.itemsize, size) if region and span else None)
  for (dtype, offset), (_, count) in zip(call.attrs.get("workspace_offsets", ()), layout, strict=True):
    region = workspace.get(dtype)
    start = offset * dtype.itemsize
    regions.append(region.slice(start, start, count * dtype.itemsize) if region else None)
  return regions


@dataclass
class _Procedure:
  proc: ProgramNode
  params: list[ProgramNode]
  body: list[ProgramNode]
  nodes: list[ProgramNode]
  sizes: list[int]
  layout: tuple[tuple[DType, int], ...]
  writes: set[str]
  opaque: bool


def _bindings(prog: ProgramNode, public: bool, *, trace_private: bool = False) -> Iterator[tuple[_Procedure, _Storage, _Workspace, _Facts, set[int]]]:
  procs: dict[str, _Procedure] = {}
  for proc in prog.args:
    params, body = _proc_parts(proc)
    nodes = list(walk_program(proc))
    writes = set(buffer_refs(proc).writes)
    opaque = any(node.op == ProgramOp.PRINT for node in nodes)
    # The Program lists each callee before its callers, also required by the C renderer.
    for node in nodes:
      if node.op != ProgramOp.CALL:
        continue
      callee = procs.get(node.attrs["callee"])
      if node.attrs.get("external") or callee is None:
        opaque = True
        continue
      opaque |= callee.opaque
      for arg, param in zip(node.args, callee.params, strict=False):
        if param.attrs["name"] in callee.writes and (name := _call_arg_buffer(arg)) is not None:
          writes.add(name)
    procs[proc.attrs["name"]] = _Procedure(
      proc, params, body, nodes, [_bytes(buf) for buf in params], proc.attrs.get("workspace_layout", ()), writes, opaque
    )

  if not procs:
    return
  root = next(reversed(procs.values()))
  leaves = len(root.params)
  queue: dict[str, _Facts] = {name: {} for name in procs}
  queue[root.proc.attrs["name"]] = {
    (i, j): _Alias.DISJOINT if public or j >= leaves else _Alias.PUBLIC for i, j in combinations(range(leaves + len(root.layout)), 2)
  }
  private_formals: dict[str, set[int]] = {}
  for name, info in reversed(procs.items()):
    facts = queue[name]
    stmts = list(info.body)
    declarations = []
    while stmts:
      stmt = stmts.pop()
      if stmt.op == ProgramOp.BUFFER:
        declarations.append(stmt)
      stmts.extend(_statements(stmt))
    buffers, workspace = _storage(info.params, info.layout, declarations)
    private = private_formals.get(name, set())
    yield info, buffers, workspace, facts, private

    unbounded = {node.attrs["target"] for node in info.nodes if node.op == ProgramOp.ASSIGN}
    unbounded.update(node.args[0].attrs["name"] for node in info.nodes if node.op == ProgramOp.FOR and node.attrs.get("exit_var"))
    for call, bounds in _calls(info.body, unbounded, {}):
      target = call.attrs["callee"]
      if target not in procs or call.attrs.get("external"):
        continue
      callee = procs[target]
      actuals = _actuals(call, callee.sizes, callee.layout, buffers, workspace, bounds)
      incoming = queue[target]
      for i, j in combinations(range(len(actuals)), 2):
        result = _alias(actuals[i], actuals[j], facts)
        incoming[i, j] = max(incoming.get((i, j), _Alias.DISJOINT), result)
      if trace_private:
        local = {i for i, region in enumerate(actuals) if region is not None and (isinstance(region.base, str) or region.base in private)}
        private_formals.setdefault(target, local).intersection_update(local)


def private_parameters(prog: ProgramNode) -> dict[str, set[str]]:
  """Find private disjoint formals of procedures without opaque effects, before packing."""
  result = {}
  for info, buffers, _, facts, private in _bindings(prog, False, trace_private=True):
    if info.opaque:
      continue
    names = [buf.attrs["name"] for buf in info.params]
    supported = {i for i in private if i < len(names)}
    if supported:
      raw = _qualify([buffers[name] for name in names], [name in info.writes for name in names], facts)
      supported = {i for i in supported if raw[i] == _Alias.DISJOINT}
    result[info.proc.attrs["name"]] = {names[i] for i in supported}
  return result


def restrict_internal(prog: ProgramNode, *, public: bool = False, qualify: bool = True, sink: bool = False) -> ProgramNode:
  """Qualify disjoint raw formals and lane captures.

  The caller must supply workspace separate from every input and output. In public mode
  the caller must also supply mutually disjoint input and output leaves.
  """
  if not prog.args:
    return prog
  rewritten = []
  sunk = 0
  scope = name_scope(prog) if sink else None
  counts: Counter[tuple[str, str]] = Counter()
  for info, buffers, workspace, facts, _ in _bindings(prog, public):
    regions = [buffers[buf.attrs["name"]] for buf in info.params] + list(workspace.values())
    writes = [buf.attrs["name"] in info.writes for buf in info.params] + [True] * len(workspace)
    body = info.body
    if scope is not None:

      def disjoint(left: str, right: str) -> bool:
        return left != right and _alias(buffers.get(left), buffers.get(right), facts) == _Alias.DISJOINT

      body, count = sink_partial_stores(body, disjoint, scope)
      sunk += count
    raw = _qualify(regions, writes, facts, opaque=info.opaque) if qualify else []
    counts.update(("raw", status.name.lower()) for status in raw)
    capture_annotations = []
    for node in walk_program(_rebuild_proc(info.proc, info.params, body)) if qualify else ():
      if node.op != ProgramOp.FOR or "vector_helper" not in node.attrs:
        continue
      captures, _, accum = lane_captures(list(walk_program(node)))
      names = [view.attrs["buffer"] for view in captures]
      refs = buffer_refs(node)
      lanes = _qualify(
        [_Region(f"&{capture}", 0, 0) if capture in accum else buffers.get(capture) for capture in names],
        [capture in refs.writes or capture in accum for capture in names],
        facts,
        opaque=any(inner.op == ProgramOp.CALL for inner in walk_program(node)),
      )
      counts.update(("lanes", status.name.lower()) for status in lanes)
      annotated = tuple(capture for capture, status in zip(names, lanes, strict=True) if status == _Alias.DISJOINT)
      if annotated:
        capture_annotations.append((node.attrs["vector_helper"], annotated))

    rewritten.append(
      _rebuild_proc(
        info.proc,
        info.params,
        body,
        restrict_params=tuple(i for i, status in enumerate(raw) if status == _Alias.DISJOINT),
        restrict_captures=tuple(capture_annotations),
      )
    )
  return ProgramNode(
    prog.op,
    tuple(reversed(rewritten)),
    {**prog.attrs, "restrict_counts": tuple(sorted(counts.items())), "sunk_partial_stores": sunk},
    dtype=prog.dtype,
  )
