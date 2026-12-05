"""Scalarization: every ``UNROLL`` range is written out as one set of scalar expressions per point.

Each point's expressions are simplified as they are built, so known zeros and constant arithmetic
fold and identical subexpressions are shared. An ``UNROLL`` range inside a ``VECTOR`` one expands
into expressions that stay vector-valued.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
import math

from ...ir.match import rewrite
from ...ir.program import ProgramOp
from ...ir.range import AxisType, Carried, Compressed, Dense, RangeGraph, RangeNode, RangeOp, alu, const, domain_of, index, length, store, toposort
from ..arith import Arith, evaluate, fold
from .symbolic import is_const, is_table, ranges, rebuild, simplify, static, substitute, values

_ARITH: Arith[RangeNode] = Arith(
  kind=lambda n: n.op.value if n.op.value in {"add", "sub", "mul", "div", "neg", "pow"} else None,
  const=lambda n: n.attrs["value"] if is_const(n) else None,
  fits=lambda a, n: a.dtype == n.dtype,
  scalar=lambda v, n: const(v, n.dtype),
  full=lambda v, n: const(v, n.dtype),
  build=lambda op, args, n: RangeNode(ProgramOp(op), args, dtype=n.dtype),
)


class _Dynamic(Exception):
  pass


@dataclass
class _Budget:
  remaining: int | None
  work: int | None = 65536
  stores: int = 0
  seen: set[RangeNode] = field(default_factory=set)

  def charge(self, amount: int) -> None:
    if self.work is not None:
      self.work -= amount
      if self.work < 0:
        raise _Dynamic

  def spend(self, value: RangeNode) -> None:
    for n in toposort((value,), lambda n: () if n.op == RangeOp.INDEX else n.args, self.seen):
      self.seen.add(n)
      if self.remaining is not None and (isinstance(n.op, ProgramOp) or n.op == RangeOp.REDUCE):
        self.remaining -= 1
    if self.remaining is not None and self.remaining < 0:
      raise _Dynamic


class _Buffer(dict[int, RangeNode]):
  def __init__(self, source: RangeNode | _Buffer | None = None) -> None:
    super().__init__()
    self.source = source

  def __missing__(self, at: int) -> RangeNode:
    source = self.source
    while isinstance(source, _Buffer):
      if at in source:
        return source[at]
      source = source.source
    if source is None:
      raise _Dynamic
    return index(source, at)


def _fold(node: RangeNode, *, strict: bool = False, memo: dict[RangeNode, RangeNode] | None = None) -> RangeNode:
  if not isinstance(node.op, ProgramOp):
    if node.op == RangeOp.INDEX and is_table(node.args[0]) and is_const(node.args[1]):
      data, at = values(node.args[0]), int(node.args[1].attrs["value"])
      if 0 <= at < len(data):
        return const(data[at].item(), node.dtype)
    return node
  if (strict or node.attrs.get("strict")) and node.dtype.is_floating and node.op != ProgramOp.SELECT:
    return RangeNode(node.op, node.args, {**node.attrs, "strict": True}, dtype=node.dtype)
  if node.args and all(is_const(a) for a in node.args):
    value = evaluate(node.op, [a.attrs["value"] for a in node.args], node.dtype)
    return node if value is None else const(value, node.dtype)
  if node.op == ProgramOp.SELECT:
    if is_const(node.args[0]):
      return node.args[1 if node.args[0].attrs["value"] else 2]
    if node.args[1] is node.args[2]:
      return node.args[1]
  result = fold(_ARITH, node)
  if node.dtype.is_floating or not static(result):
    return result
  memo = {} if memo is None else memo
  memo.update((r, r) for r in ranges(result))
  return simplify(result, memo)


class _Evaluator:
  """Evaluate static addresses while keeping runtime values as shared scalar expressions."""

  def __init__(
    self,
    budget: _Budget,
    *,
    force: bool = False,
    strict: bool = False,
    inline: bool = False,
    scheduled: bool = False,
    bindings: dict[RangeNode, _Buffer] | None = None,
    templates: Callable[[str], RangeGraph] | None = None,
  ) -> None:
    self.budget, self.force, self.strict = budget, force, strict
    self.templates = templates
    self.inline = inline or force
    self.scheduled = scheduled
    self.arrays = dict(bindings or {})
    self.controls: dict[str, dict[int, _Buffer]] = {}
    self.simplified: dict[RangeNode, RangeNode] = {}
    self.scalars: dict[RangeNode, RangeNode] = {}
    self.prepared: _Evaluator | None = None

  def integer(self, node: RangeNode, env: dict[RangeNode, RangeNode]) -> int:
    value = self.value(node, env)
    if not is_const(value):
      raise _Dynamic
    return int(value.attrs["value"])

  def points(self, loops: Sequence[RangeNode], env: dict[RangeNode, RangeNode]):
    if not loops:
      yield env
      return
    r, *rest = loops
    if not self.force and r.attrs["axis_type"] != AxisType.UNROLL:
      raise _Dynamic
    domain = domain_of(r)
    if isinstance(domain, Compressed):
      at = self.integer(r.args[0], env)
      start, stop = domain.ptr[at : at + 2]
    else:
      start, stop = 0, length(domain)
      assert stop is not None
      if isinstance(domain, Carried) and r.args:
        stop = min(stop, max(0, self.integer(r.args[0], env)))
    self.budget.charge(stop - start)
    for at in range(start, stop):
      yield from self.points(rest, {**env, r: const(at, r.dtype)})

  def value(self, node: RangeNode, env: dict[RangeNode, RangeNode]) -> RangeNode:
    memo = dict(env) if env else self.scalars
    pending = [node]
    while pending:
      n = pending[-1]
      if n in memo:
        pending.pop()
        continue
      if n.op == RangeOp.RANGE:
        raise _Dynamic
      args = n.args[1:] if n.op == RangeOp.INDEX else () if n.op == RangeOp.REDUCE else n.args
      if n.op == ProgramOp.SELECT and n.args[0] in memo and is_const(memo[n.args[0]]):
        args = (n.args[1 if memo[n.args[0]].attrs["value"] else 2],)
      missing = [a for a in args if a not in memo]
      if missing:
        pending.extend(reversed(missing[:1] if n.op == ProgramOp.SELECT else missing))
        continue
      pending.pop()
      if n.op == RangeOp.INDEX:
        source, at = n.args[0], memo[n.args[1]]
        if is_table(source):
          result = _fold(index(source, at), memo=self.simplified)
        elif is_const(at):
          result = self.array(source)[int(at.attrs["value"])]
        elif source.op == RangeOp.PARAM and source.attrs["kind"] == "input" and source not in self.arrays:
          result = index(source, at)
        else:
          raise _Dynamic
      elif n.op == RangeOp.REDUCE:
        result = self.value(n.args[0], env)
        op = {"add": ProgramOp.ADD, "sub": ProgramOp.SUB, "max": ProgramOp.MAXIMUM, "min": ProgramOp.MINIMUM}[n.attrs["kind"]]
        for point in self.points(n.args[2:], env):
          result = _fold(alu(op, result, self.value(n.args[1], point)), strict=self.strict, memo=self.simplified)
      elif n.op == ProgramOp.SELECT and len(args) == 1:
        result = memo[args[0]]
      elif n.op == RangeOp.CONST:
        result = n
      else:
        result = _fold(RangeNode(n.op, tuple(memo[a] for a in args), n.attrs, dtype=n.dtype), strict=self.strict, memo=self.simplified)
      memo[n] = result
    return memo[node]

  def array(self, node: RangeNode) -> _Buffer:
    if node in self.arrays:
      return self.arrays[node]
    if node.op == RangeOp.PARAM:
      result = _Buffer(node if node.attrs["kind"] == "input" else None)
    elif node.op == RangeOp.STORE:
      chain, base = [], node
      while base.op == RangeOp.STORE and base not in self.arrays:
        chain.append(base)
        base = base.args[0]
      result = self.array(base)
      for piece in reversed(chain):
        result = _Buffer(result)
        for env in self.points(piece.args[3:], {}):
          self.budget.charge(1)
          self.budget.stores += 1
          at = self.integer(piece.args[1], env)
          value = self.value(piece.args[2], env)
          self.budget.spend(value)
          result[at] = value
        self.arrays[piece] = result
    elif node.op in (RangeOp.CALL, RangeOp.CARRIED_LOOP):
      invocation = node.attrs["invocation"]
      if invocation not in self.controls:
        self.controls[invocation] = self.control(node)
      result = self.controls[invocation][node.attrs["output"]]
    elif node.op == RangeOp.SCATTER_ADD:
      result = _Buffer(self.array(node.args[0]))
      updates = []
      update = node.args[1]
      while update is not node.args[0]:
        if update.op != RangeOp.STORE:
          raise _Dynamic
        updates.append(update)
        update = update.args[0]
      for update in reversed(updates):
        for env in self.points(update.args[3:], {}):
          self.budget.charge(1)
          self.budget.stores += 1
          at = self.integer(update.args[1], env)
          if at < 0:
            continue
          value = self.value(update.args[2], env)
          combine = node.attrs["combine"]
          if combine != "set":
            op = {"add": ProgramOp.ADD, "max": ProgramOp.MAXIMUM, "min": ProgramOp.MINIMUM}[combine]
            value = _fold(alu(op, result[at], value), strict=self.strict)
          self.budget.spend(value)
          result[at] = value
    elif node.op == RangeOp.SPARSE_CONTRACT and len(node.args) == 1:
      result = self.array(node.args[0])
    else:
      raise _Dynamic
    self.arrays[node] = result
    return result

  def graph(self, graph: RangeGraph, inputs: Sequence[_Buffer]) -> list[_Buffer]:
    if graph.lowering in {"block", "opaque"} or self.strict and any(n.dtype.is_floating and n.dtype.bits != 64 for n in toposort(graph.stores)):
      raise _Dynamic
    child = _Evaluator(
      self.budget,
      templates=self.templates,
      force=self.force,
      strict=self.strict,
      inline=self.inline,
      bindings=dict(zip(graph.inputs, inputs, strict=True)),
    )
    return [child.array(s) for s in graph.stores]

  def control(self, node: RangeNode) -> dict[int, _Buffer]:
    stores = self.budget.stores
    result = self._control(node)
    self.budget.stores = stores
    return result

  def _control(self, node: RangeNode) -> dict[int, _Buffer]:
    attrs = node.attrs
    if attrs.get("lowering") in {"block", "opaque"}:
      raise _Dynamic
    kind = attrs["kind"]
    if kind == "loop":
      if not self.force and attrs["range"].attrs["axis_type"] != AxisType.UNROLL:
        raise _Dynamic
      if not self.force and node.op == RangeOp.CARRIED_LOOP:
        if self.prepared is None:
          self.prepared = _Evaluator(_Budget(None), templates=self.templates, force=True, strict=True)
        outputs = _static_loop(node, None, prepared=self.prepared, probe=self.budget)
        if outputs is None:
          raise _Dynamic
        for slot, buf in attrs["outputs"]:
          size = attrs["carry_sizes"][slot] if slot < attrs["n_carry"] else buf.attrs["size"]
          for at in range(size):
            self.budget.spend(outputs[slot][at])
        return outputs
      return self.loop(node)
    if (
      self.inline
      and (not self.scheduled or attrs.get("scalarize"))
      and kind in {"call", "cond"}
      and (attrs.get("pure") and self.templates is not None or "branches" in attrs)
    ):
      inputs = [self.array(a) for a in node.args]
      if kind == "cond":
        selector = inputs.pop(0)[0]
        if not is_const(selector):
          raise _Dynamic
        graph = attrs["branches"][min(max(int(selector.attrs["value"]), 0), len(attrs["branches"]) - 1)]
      else:
        assert self.templates is not None
        graph = self.templates(attrs["callee"])
      return dict(enumerate(self.graph(graph, inputs)))
    raise _Dynamic

  def loop(self, node: RangeNode) -> dict[int, _Buffer]:
    attrs = node.attrs
    inputs = [self.array(a) for a in node.args]
    nc, count = attrs["n_carry"], attrs["length"]
    starts, strides = attrs["starts"], attrs["strides"]
    if len(inputs) > nc + len(starts):
      trip = inputs[-1][0]
      if not is_const(trip):
        raise _Dynamic
      count = min(count, max(0, int(trip.attrs["value"])))
    self.budget.charge(count)
    carry = inputs[:nc]
    results = {i: _Buffer() for i, _ in attrs["outputs"]}
    count_slot = attrs["count_output"]
    taken = 0
    for it in range(count):
      k = count - 1 - it if attrs["reverse"] else it
      args = list(carry)
      if attrs["index"]:
        step = _Buffer()
        step[0] = const(k)
        args.append(step)
      for source, start, stride, formal in zip(
        inputs[nc : nc + len(starts)], starts, strides, attrs["body"].inputs[nc + attrs["index"] :], strict=True
      ):
        sliced = _Buffer()
        self.budget.charge(formal.attrs["size"])
        for at in range(formal.attrs["size"]):
          sliced[at] = source[start + k * stride + at]
        args.append(sliced)
      if attrs["cond"] is not None:
        condition = self.graph(attrs["cond"], args)[0][0]
        if not is_const(condition):
          raise _Dynamic
        if not condition.attrs["value"]:
          break
      for j in attrs["trajectories"]:
        size = attrs["carry_sizes"][j]
        for at in range(size):
          results[count_slot + 1 + j][k * size + at] = carry[j][at]
      outputs = self.graph(attrs["body"], args)
      carry = outputs[:nc]
      for j in range(nc, len(outputs)):
        if j in results:
          for at in range(attrs["sizes"][j]):
            results[j][k * attrs["sizes"][j] + at] = outputs[j][at]
      taken += 1
    for j in range(nc):
      if j in results:
        results[j] = carry[j]
    if count_slot in results:
      results[count_slot][0] = const(taken, dict(attrs["outputs"])[count_slot].dtype)
    for j, buf in attrs["outputs"]:
      if j >= nc and j != count_slot:
        for at in range(buf.attrs["size"]):
          results[j].setdefault(at, const(0, buf.dtype))
    return results


def _static_loop(
  node: RangeNode, budget: int | None, *, prepared: _Evaluator | None = None, probe: _Budget | None = None
) -> dict[int, _Buffer] | None:
  """Try bounded, ordered partial evaluation of one static carried invocation."""
  domain = domain_of(node.attrs["range"])
  if not isinstance(domain, Carried) or domain.trip or domain.cond:
    return None
  if budget is not None and sum(buf.attrs["size"] for _, buf in node.attrs["outputs"]) > budget:
    return None
  if any(n.dtype.is_floating and n.dtype.bits != 64 for n in toposort(node.attrs["body"].stores)):
    return None
  order = toposort(node.attrs["body"].stores)
  if budget is not None and not any(
    n.op in {RangeOp.CALL, RangeOp.CARRIED_LOOP, RangeOp.REDUCE} or n.op == RangeOp.RANGE and isinstance(domain_of(n), Compressed) for n in order
  ):
    cost = 0
    for n in order:
      if n.op == RangeOp.STORE:
        count = math.prod(length(domain_of(r)) or 0 for r in n.args[3:])
        scalar = toposort((n.args[2],), lambda n: () if n.op in {RangeOp.INDEX, RangeOp.STORE} else n.args)
        cost += count * (1 + sum(isinstance(n.op, ProgramOp) for n in scalar))
    if domain.length * max(1, cost) > budget:
      return None
  prepared = prepared or _Evaluator(_Budget(None), force=True, strict=True)
  prepared.budget.work = probe.work if probe is not None else 65536
  try:
    for arg in node.args:
      prepared.array(arg)
    limit = _Budget(budget, work=prepared.budget.work, seen=set(prepared.budget.seen))
    evaluator = _Evaluator(limit, templates=prepared.templates, force=True, strict=True, bindings=prepared.arrays)
    results = evaluator.loop(node)
    if probe is not None:
      probe.work = limit.work
    if limit.remaining is not None:
      limit.remaining -= sum(buf.attrs["size"] for _, buf in node.attrs["outputs"])
      if limit.remaining < 0:
        return None
    return results
  except _Dynamic:
    return None


def enters_loop(node: RangeNode) -> bool:
  """Prove that a carried loop takes its first step without reading any runtime values."""
  attrs = node.attrs
  count = attrs["length"]
  nc, starts, strides = attrs["n_carry"], attrs["starts"], attrs["strides"]
  evaluator = _Evaluator(_Budget(None, work=1024), force=True, strict=True)
  try:
    if len(node.args) > nc + len(starts):
      trip = evaluator.array(node.args[-1])[0]
      if not is_const(trip):
        return False
      count = min(count, int(trip.attrs["value"]))
    if count <= 0:
      return False
    cond = attrs["cond"]
    if cond is None:
      return True
    used = set(toposort(cond.stores))
    args = [evaluator.array(arg) if buf in used else _Buffer() for arg, buf in zip(node.args[:nc], cond.inputs[:nc], strict=True)]
    step = count - 1 if attrs["reverse"] else 0
    if attrs["index"]:
      counter = _Buffer()
      counter[0] = const(step)
      args.append(counter)
    for arg, start, stride, formal in zip(node.args[nc : nc + len(starts)], starts, strides, cond.inputs[len(args) :], strict=True):
      sliced = _Buffer()
      if formal in used:
        source = evaluator.array(arg)
        offset = start + step * stride
        evaluator.budget.charge(formal.attrs["size"])
        sliced.update((at, source[offset + at]) for at in range(formal.attrs["size"]))
      args.append(sliced)
    flag = evaluator.graph(cond, args)[0][0]
    return is_const(flag) and bool(flag.attrs["value"])
  except _Dynamic:
    return False


def expand_unroll(stores: RangeGraph, *, templates: Callable[[str], RangeGraph] | None = None) -> RangeGraph:
  """Materialize the scalar expansions accepted by ``schedule``."""
  graphs: dict[RangeGraph, RangeGraph] = {}

  def graph(g: RangeGraph) -> RangeGraph:
    if g not in graphs:
      rewritten = run(g)
      graphs[g] = replace(g, hoisted=tuple(rewritten[: len(g.hoisted)]), stores=tuple(rewritten[len(g.hoisted) :]))
    return graphs[g]

  def bind(body: RangeNode, env: dict[RangeNode, RangeNode]) -> RangeNode:
    closed = {n: n for n in toposort(body.args, lambda n: () if n.op == RangeOp.STORE else n.args) if n.op == RangeOp.STORE}
    return rewrite(body, (), rebuild=rebuild, fixpoint=False, memo={**closed, **env})

  def expand(node: RangeNode, evaluator: _Evaluator, reader: _Evaluator, protected: set[RangeNode]) -> RangeNode:
    args, offset = node.args, 3 if node.op == RangeOp.STORE else 2
    loops = args[offset:]
    expanded = args[0]

    def points(rest: Sequence[RangeNode], env: dict[RangeNode, RangeNode], kept: tuple[RangeNode, ...]):
      if not rest:
        yield env, kept
      elif rest[0].attrs["axis_type"] == AxisType.UNROLL:
        r = rest[0]
        moved = substitute(r, env)
        for point in evaluator.points((moved,), {}):
          yield from points(rest[1:], {**env, r: point[moved]}, kept)
      else:
        yield from points(rest[1:], env, (*kept, substitute(rest[0], env)))

    for env, kept in points(loops, {}, ()):
      body = fold_value(bind(args[2 if offset == 3 else 1], env), protected, reader)
      if offset == 3:
        expanded = RangeNode(node.op, (expanded, substitute(args[1], env), body, *kept), node.attrs, dtype=node.dtype)
      else:
        term = RangeNode(node.op, (expanded, body, *kept), node.attrs, dtype=node.dtype) if kept else body
        op = {"add": ProgramOp.ADD, "sub": ProgramOp.SUB, "max": ProgramOp.MAXIMUM, "min": ProgramOp.MINIMUM}[node.attrs["kind"]]
        expanded = term if kept else _fold(alu(op, expanded, term))
    if offset == 3 and expanded is args[0]:
      empty = RangeNode(loops[0].op, attrs={**loops[0].attrs, "domain": Dense(0), "axis_type": AxisType.LOOP}, dtype=loops[0].dtype)
      expanded = RangeNode(node.op, (expanded, const(0), const(0, node.dtype), empty), node.attrs, dtype=node.dtype)
    return expanded

  def run(g: RangeGraph) -> list[RangeNode]:
    roots = (*g.hoisted, *g.stores)
    rewritten: dict[RangeNode, RangeNode] = {}
    work = _Budget(None, work=None)
    evaluator = _Evaluator(work, templates=templates, inline=True, scheduled=True)
    prepared = _Evaluator(_Budget(None), templates=templates, force=True, strict=True)
    invoked: dict[str, dict[int, RangeNode]] = {}
    protected = set(g.hoisted)
    reader = _Evaluator(work, templates=templates, inline=True, scheduled=True, bindings={s: _Buffer(s) for s in protected})
    scalarized: set[RangeNode] = set()
    scalarize = g.lowering not in {"block", "opaque"} and (g.lowering == "scalar" or g.auto_scalarize)
    for node in toposort(roots):
      args = tuple(rewritten[a] for a in node.args)
      attrs = dict(node.attrs)
      if node.op in (RangeOp.CALL, RangeOp.CARRIED_LOOP):
        for key in ("body", "cond"):
          if attrs.get(key) is not None:
            attrs[key] = graph(attrs[key])
        if "branches" in attrs:
          attrs["branches"] = tuple(graph(g) for g in attrs["branches"])
      result = RangeNode(node.op, args, attrs, dtype=node.dtype)
      if node.op in (RangeOp.CALL, RangeOp.CARRIED_LOOP) and (
        attrs["kind"] == "loop" and attrs["range"].attrs["axis_type"] == AxisType.UNROLL or attrs["kind"] == "call" and attrs.get("scalarize")
      ):
        name = attrs["invocation"]
        if name not in invoked:
          invoked[name] = {}
          outputs = (
            _static_loop(result, None, prepared=prepared)
            if node.op == RangeOp.CARRIED_LOOP
            else _Evaluator(work, templates=templates, force=True, bindings=evaluator.arrays).control(result)
          )
          assert outputs is not None
          for slot, buf in attrs["outputs"]:
            dest = buf
            size = attrs["carry_sizes"][slot] if attrs["kind"] == "loop" and slot < attrs["n_carry"] else buf.attrs["size"]
            for at in range(size):
              dest = store(dest, const(at), outputs[slot][at], ())
            if not size:
              empty = RangeNode(
                RangeOp.RANGE, attrs={**attrs["range"].attrs, "domain": Dense(0), "axis_type": AxisType.LOOP}, dtype=attrs["range"].dtype
              )
              dest = store(dest, const(0), const(0, buf.dtype), (empty,))
            invoked[name][slot] = dest
            scalarized.add(dest)
        result = invoked[name][attrs["output"]]
      elif node.op == RangeOp.INDEX:
        source, at = args
        if is_const(at) and source.op == RangeOp.STORE and source not in protected and (scalarize or source in scalarized):
          try:
            result = evaluator.array(source)[int(at.attrs["value"])]
          except _Dynamic:
            pass
        result = _fold(result)
      elif node.op in (RangeOp.STORE, RangeOp.REDUCE):
        offset = 3 if node.op == RangeOp.STORE else 2
        loops = args[offset:]
        deferred = offset == 2 and any(isinstance(domain_of(r), Compressed) and not is_const(r.args[0]) for r in loops)
        if not deferred and any(r.attrs["axis_type"] == AxisType.UNROLL for r in loops):
          result = expand(result, evaluator, reader, protected)
          if node.op == RangeOp.STORE:
            scalarized.add(result)
      elif node.op in (RangeOp.SCATTER_ADD, RangeOp.SPARSE_CONTRACT) and attrs.get("scalarize"):
        array = _Evaluator(work, templates=templates, force=True, bindings=evaluator.arrays).array(result)
        dest = result.args[result.attrs.get("result", 0)]
        while dest.op == RangeOp.STORE:
          dest = dest.args[0]
        for at in range(dest.attrs["size"]):
          dest = store(dest, const(at), array[at], ())
        result = dest
        scalarized.add(result)
      elif isinstance(node.op, ProgramOp) and (scalarize or not node.dtype.is_floating):
        result = _fold(result, memo=evaluator.simplified)
      rewritten[node] = result
      if node in protected:
        protected.add(result)
        evaluator.arrays[result] = _Buffer(result)
        reader.arrays[result] = _Buffer(result)
    return [rewritten[root] for root in roots]

  def fold_value(node: RangeNode, protected: set[RangeNode], reader: _Evaluator) -> RangeNode:
    memo: dict[RangeNode, RangeNode] = {}
    for n in toposort((node,), lambda n: () if n.op == RangeOp.STORE else n.args):
      if n.op == RangeOp.STORE:
        memo[n] = n
        continue
      result = _fold(RangeNode(n.op, tuple(memo[a] for a in n.args), n.attrs, dtype=n.dtype))
      if result.op == RangeOp.REDUCE and all(r.attrs["axis_type"] == AxisType.UNROLL for r in result.args[2:]):
        reduction, result = result, result.args[0]
        op = {"add": ProgramOp.ADD, "sub": ProgramOp.SUB, "max": ProgramOp.MAXIMUM, "min": ProgramOp.MINIMUM}[reduction.attrs["kind"]]
        for env in reader.points(reduction.args[2:], {}):
          body = fold_value(bind(reduction.args[1], env), protected, reader)
          result = _fold(alu(op, result, body))
      if result.op == RangeOp.INDEX and is_const(result.args[1]) and result.args[0].op == RangeOp.STORE and result.args[0] not in protected:
        try:
          result = reader.array(result.args[0])[int(result.args[1].attrs["value"])]
        except _Dynamic:
          pass
      memo[n] = result
    return memo[node]

  return graph(stores)
