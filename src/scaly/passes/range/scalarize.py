"""Expand bounded ranges and static carried loops before vector scheduling."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Container, Iterator, Sequence
from dataclasses import dataclass, field, replace
from functools import cache
import math

import numpy as np

from ...ir.program import ProgramOp
from ...ir.range import (
  CONTROL,
  AxisType,
  Carried,
  Compressed,
  Dense,
  Mapped,
  RangeGraph,
  RangeNode,
  RangeOp,
  SparseSlot,
  alu,
  const,
  domain_of,
  effectful,
  index,
  is_update,
  length,
  store,
  toposort,
  REDUCTIONS,
)
from ..arith import Arith, evaluate, fold
from .schedule import ScheduleTarget
from .symbolic import (
  WORK_LIMIT,
  affine_box,
  box_coords,
  box_of,
  is_const,
  is_table,
  ranges,
  rebuild,
  replace_ranges,
  scalar_args,
  simplify,
  static,
  buffer_of,
  substitute,
  tabulate,
  values,
)

_ARITH: Arith[RangeNode] = Arith(
  kind=lambda n: n.op.value if n.op.value in {"add", "sub", "mul", "div", "neg", "pow"} else None,
  const=lambda n: n.attrs["value"] if is_const(n) else None,
  fits=lambda a, n: a.dtype == n.dtype,
  scalar=lambda v, n: const(v, n.dtype),
  full=lambda v, n: const(v, n.dtype),
  build=lambda op, args, n: RangeNode(ProgramOp(op), args, dtype=n.dtype),
)


_FACTORS = {ProgramOp.MUL: 2, ProgramOp.DIV: 1}
"""How many of an operation's first operands make it zero when they are."""


class _Dynamic(Exception):
  """Why something cannot be written out. ``operation`` is the innermost loop, branch or call in which that showed."""

  operation = ""


class _OverBudget(_Dynamic):
  pass


class _Unwritten(_Dynamic):
  pass


_RUNTIME_STEPS = "its number of steps is known only at run time"
_RUNTIME_SELECTOR = "its selector is known only at run time"
_EFFECTS = "it prints or calls external code"
_TOO_LARGE = "it is too large to write out"


def _operation(node: RangeNode) -> str:
  """How a user knows the operation that lowered to ``node``."""
  attrs = node.attrs
  if node.op == RangeOp.STORE:
    return "an indexed update" if is_update(node) else f"a result of size {buffer_of(node).attrs['size']}"
  if node.op == RangeOp.SPARSE_CONTRACT:
    return "a sparse product"
  if attrs["kind"] == "loop":
    name = "sc.while_loop" if attrs["cond"] is not None else "sc.vmap" if node.op == RangeOp.CALL else "sc.scan"
    return f"`{name}` of `{attrs['body'].name}`"
  return "`sc.cond`" if attrs["kind"] == "cond" else f"the call to `{attrs['callee']}`"


@dataclass(frozen=True, slots=True)
class _ScalarFacts:
  reads: frozenset[RangeNode]
  indexed: bool
  reduces: bool
  unroll: bool
  masked: bool
  sparse: bool


@dataclass
class _Budget:
  remaining: int | None
  work: int | None = WORK_LIMIT
  longest: int | None = None  # the most terms of one sum, and the operations and results of a scan that became sums
  paid: Container[RangeNode] = field(default_factory=set)
  seen: set[RangeNode] = field(default_factory=set)

  def __contains__(self, value: RangeNode) -> bool:
    return value in self.seen or value in self.paid

  def charge(self, amount: int) -> None:
    if self.work is not None:
      self.work -= amount
      if self.work < 0:
        raise _Dynamic(_TOO_LARGE)

  def use(self, amount: int) -> None:
    if self.remaining is not None:
      self.remaining -= amount
      if self.remaining < 0:
        raise _OverBudget(_TOO_LARGE)

  def spend(self, value: RangeNode) -> None:
    if self.remaining is None or value in self:
      return
    for n in toposort((value,), lambda n: () if n.op == RangeOp.INDEX else n.args, self):
      self.seen.add(n)
      self.use(isinstance(n.op, ProgramOp) or n.op == RangeOp.REDUCE)


class _Buffer(dict[int, RangeNode]):
  def __init__(self, source: RangeNode | _Buffer | Callable[[int], RangeNode] | None = None) -> None:
    super().__init__()
    self.source = source

  def __missing__(self, at: int) -> RangeNode:
    source = self.source
    while isinstance(source, _Buffer):
      if at in source:
        return source[at]
      source = source.source
    if source is None:
      raise _Unwritten
    if isinstance(source, RangeNode):
      return index(source, at)
    value = self[at] = source(at)
    return value

  def written(self, size: int) -> Iterator[tuple[int, RangeNode]]:
    """The entries below ``size`` that have a value. Merged loops leave gaps in their results that nothing reads."""
    for at in range(size):
      try:
        yield at, self[at]
      except _Unwritten:
        pass


def _fold(node: RangeNode, *, strict: bool = False, memo: dict[RangeNode, RangeNode] | None = None) -> RangeNode:
  if not isinstance(node.op, ProgramOp):
    if node.op == RangeOp.INDEX and is_table(node.args[0]) and is_const(node.args[1]):
      data, at = values(node.args[0]), int(node.args[1].attrs["value"])
      if 0 <= at < len(data):
        return const(data[at].item(), node.dtype)
    return node
  if (strict or node.attrs.get("strict")) and node.dtype.is_floating and node.op != ProgramOp.SELECT:
    return RangeNode(node.op, node.args, {**node.attrs, "strict": True}, dtype=node.dtype)
  # As with an operand that is not a constant, a known zero stays zero whatever multiplies or divides it.
  if node.dtype.is_floating and any(is_const(a) and a.attrs["value"] == 0 for a in node.args[: _FACTORS.get(node.op, 0)]):
    return const(0, node.dtype)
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


def _drop_support(g: RangeGraph) -> RangeGraph:
  """``g`` without the selects that state a support: those that could fold have, and a known zero need not be made zero at run time."""
  memo: dict[RangeNode, RangeNode] = {}
  for n in toposort(g.roots):
    args = tuple(memo[a] for a in n.args)
    memo[n] = args[1] if n.attrs.get("support") else n if args == n.args else rebuild(n, args)
  return g.with_roots([memo[n] for n in g.roots])


class _Evaluator:
  """Partially evaluate scalar expressions and the arrays they read."""

  def __init__(
    self,
    budget: _Budget,
    *,
    strict: bool = False,
    bindings: dict[RangeNode, _Buffer] | None = None,
    templates: Callable[[str], RangeGraph] | None = None,
    store_buffer: Callable[[RangeNode], _Buffer | None] = lambda _: None,
    has_unroll: Callable[[RangeNode], bool] = lambda _: False,
    simplified: dict[RangeNode, RangeNode] | None = None,
    scans: dict[int, _Budget] | None = None,
  ) -> None:
    self.budget, self.strict = budget, strict
    self.templates = templates
    self.arrays = dict(bindings or {})
    self.controls: dict[str, dict[int, _Buffer]] = {}
    self.scans = {} if scans is None else scans  # what is left for each scan that became sums
    self.store_buffer, self.has_unroll = store_buffer, has_unroll
    self.simplified = {} if simplified is None else simplified
    self.scalars: dict[bool | None, dict[RangeNode, RangeNode]] = {None: {}, False: {}, True: {}}
    self.checked: set[RangeGraph] = set()

  def integer(self, node: RangeNode, env: dict[RangeNode, RangeNode]) -> int:
    value = self.value(node, env)
    if not is_const(value):
      raise _Dynamic("an index is known only at run time")
    return int(value.attrs["value"])

  def points(
    self,
    loops: Sequence[RangeNode],
    env: dict[RangeNode, RangeNode],
    node: RangeNode | None = None,
    auto: bool = False,
    kept: tuple[RangeNode, ...] = (),
  ):
    if not loops:
      yield env, kept
      return
    axis, *rest = loops
    r = axis if node is None else simplify(replace_ranges(axis, env))
    if node is not None:
      explicit = axis.attrs["axis_type"] == AxisType.UNROLL
      expand = (auto or explicit) and _can_expand(r)
      if explicit:
        # An ordered reduction cannot move an unrolled axis outside a rolled one.
        expand = expand and not (kept and node.op == RangeOp.REDUCE and node.attrs.get("ordered")) and not any(ranges(a) for a in r.args)
      if not expand:
        if explicit:
          axis_type = AxisType.LOOP if node.op == RangeOp.STORE else AxisType.REDUCE
          r = RangeNode(r.op, r.args, {**r.attrs, "axis_type": axis_type}, dtype=r.dtype)
        yield from self.points(rest, {**env, axis: r}, node, auto, (*kept, r))
        return
    domain = domain_of(r)
    if isinstance(domain, Compressed):
      at = self.integer(r.args[0], env if node is None else {})
      start, stop = domain.ptr[at : at + 2]
    else:
      start, stop = 0, length(domain)
      assert stop is not None
      if isinstance(domain, Carried) and r.args:
        stop = min(stop, max(0, self.integer(r.args[0], env if node is None else {})))
    self.budget.charge(stop - start)
    for at in range(start, stop):
      yield from self.points(rest, {**env, axis: const(at, r.dtype)}, node, auto, kept)

  def reduce(self, node: RangeNode, env: dict[RangeNode, RangeNode], auto: bool | None) -> RangeNode:
    if auto is not None and env:
      node, env = replace_ranges(node, env), {}
    start, body, *loops = node.args
    if auto is not None:
      auto = auto and all(map(_can_expand, loops))
      if not auto and not any(r.attrs["axis_type"] == AxisType.UNROLL for r in loops):
        operands = tuple(self.value(a, env, False) if self.has_unroll(a) else a for a in (start, body))
        return rebuild(node, (*operands, *loops))
    if (name := node.attrs.get("block")) is not None:
      error = _Dynamic(f"a `.block()` hint keeps `{name}` as loops")
      error.operation = f"`sc.scan` of `{name}`"
      raise error
    result = self.value(start, env, auto) if auto is None or self.has_unroll(start) else start
    op = REDUCTIONS[node.attrs["kind"]]
    memo = self.simplified if auto is None else None
    terms = 0
    for bindings, kept in self.points(loops, env, node if auto is not None else None, bool(auto)):
      term = self.value(body, bindings, auto)
      before, result = result, rebuild(node, (result, term, *kept)) if kept else _fold(alu(op, result, term), strict=self.strict, memo=memo)
      # Each term waits for the one before, so a long sum gains nothing from being written out.
      terms += result is not before and not is_const(result)
      if self.budget.longest is not None and terms > self.budget.longest:
        raise _OverBudget(_TOO_LARGE)
    if node.attrs.get("promoted") and self.budget.longest is not None:
      scan = self.scans.setdefault(node.attrs["promoted"], _Budget(self.budget.longest - 1, paid=self.budget))
      scan.use(result not in scan)
      scan.spend(result)
    return result

  def value(self, node: RangeNode, env: dict[RangeNode, RangeNode], auto: bool | None = None) -> RangeNode:
    # None requires static axes. A Boolean permits rolled axes and controls automatic expansion.
    keep_ranges = auto is not None
    memo = dict(env) if env else self.scalars[auto]
    pending = [node]
    while pending:
      n = pending[-1]
      if n in memo:
        pending.pop()
        continue
      if n.op == RangeOp.RANGE and not keep_ranges:
        raise _Dynamic("one of its ranges cannot be written out")
      args = () if n.op == RangeOp.REDUCE else scalar_args(n)
      if not keep_ranges and n.op == ProgramOp.SELECT:
        condition = memo.get(args[0])
        if condition is None:
          args = args[:1]
        elif is_const(condition):
          args = (args[1 if condition.attrs["value"] else 2],)
      for a in args:
        if a not in memo:
          pending.append(a)
          break
      if pending[-1] is not n:
        continue
      pending.pop()
      if n.op == RangeOp.INDEX:
        source, at = n.args[0], memo[args[0]]
        if is_const(at) and not is_table(source):
          buffer = self.store_buffer(source) if keep_ranges else self.array(source)
          result = buffer[int(at.attrs["value"])] if buffer is not None else index(source, at)
        elif keep_ranges or is_table(source) or source.op == RangeOp.PARAM and source.attrs["kind"] == "input" and source not in self.arrays:
          result = _fold(index(source, at))
        else:
          raise _Dynamic("an index is known only at run time")
      elif n.op == RangeOp.REDUCE:
        result = self.reduce(n, env, auto)
      elif n.op == ProgramOp.SELECT and len(args) == 1:
        result = memo[args[0]]
      elif n.op == RangeOp.CONST:
        result = n
      else:
        operands = tuple(memo[a] for a in args)
        rebuilt = n if operands == n.args else rebuild(n, operands) if keep_ranges else RangeNode(n.op, operands, n.attrs, dtype=n.dtype)
        result = _fold(rebuilt, strict=self.strict, memo=self.simplified)
      memo[n] = result
    return memo[node]

  def array(self, node: RangeNode) -> _Buffer:
    if node in self.arrays:
      return self.arrays[node]
    if node.op == RangeOp.PARAM:
      result = _Buffer(node if node.attrs["kind"] == "input" else None)
    elif is_table(node):
      result = _Buffer(lambda at: const(values(node)[at].item(), node.dtype))
    elif node.op == RangeOp.STORE:
      chain, base = [], node
      while base.op == RangeOp.STORE and base not in self.arrays:
        chain.append(base)
        base = base.args[0]
      result = self.array(base)
      for piece in reversed(chain):
        result = _Buffer(result)
        self.write(result, piece)
        self.arrays[piece] = result
    elif node.op == RangeOp.SPARSE_CONTRACT:
      # The regions run in turn at each outer step, so all that write one storage share one live array.
      outer, live = node.attrs["outer"], {}
      for env, _ in self.points(node.args[0].args[3 : 3 + outer], {}):
        for region in node.args:
          root = buffer_of(region)
          if root not in live:
            live[root] = _Buffer(self.array(region.args[0]))
          self.arrays[region] = live[root]
          self.write(live[root], region, env, outer)
      result = live[buffer_of(node)]
    elif node.op in CONTROL:
      invocation = node.attrs["invocation"]
      if invocation not in self.controls:
        self.controls[invocation] = self.control(node)
      result = self.controls[invocation][node.attrs["output"]]
    else:
      raise _Dynamic("one of its operations cannot be written out")
    self.arrays[node] = result
    return result

  def write(self, buffer: _Buffer, node: RangeNode, outer: dict[RangeNode, RangeNode] | None = None, skip: int = 0) -> None:
    _, position, body, *axes = node.args
    for env, _ in self.points(axes[skip:], outer or {}):
      self.budget.charge(1)
      at = self.integer(position, env)
      if at < 0 and node.attrs.get("guard"):
        continue
      value = self.value(body, env)
      if (combine := node.attrs.get("combine")) is not None:
        value = _fold(alu(REDUCTIONS[combine], buffer[at], value), strict=self.strict)
      self.budget.spend(value)
      buffer[at] = value

  def graph(self, graph: RangeGraph, inputs: Sequence[_Buffer], slots: Sequence[int] | None = None) -> list[_Buffer]:
    if graph not in self.checked:
      if graph.lowering in {"block", "opaque"}:
        raise _Dynamic(f"a `.block()` hint keeps `{graph.name}` as loops")
      if self.strict and any(n.dtype.is_floating and n.dtype.bits != 64 for n in toposort(graph.stores)):
        raise _Dynamic("it computes in a floating type other than float64")
      self.checked.add(graph)
    child = _Evaluator(
      self.budget,
      templates=self.templates,
      strict=self.strict,
      bindings=dict(zip(graph.inputs, inputs, strict=True)),
    )
    child.checked = self.checked
    return [child.array(graph.stores[j]) for j in (range(len(graph.stores)) if slots is None else slots)]

  def control(self, node: RangeNode) -> dict[int, _Buffer]:
    try:
      return self.expand(node)
    except _Dynamic as error:
      error.operation = error.operation or _operation(node)
      raise

  def expand(self, node: RangeNode) -> dict[int, _Buffer]:
    attrs = node.attrs
    if attrs.get("lowering") in {"block", "opaque"}:
      raise _Dynamic("a `.block()` hint keeps it")
    kind = attrs["kind"]
    if kind == "loop":
      return self.loop(node)
    if kind == "call" and attrs.get("pure") and self.templates is not None or kind == "cond":
      inputs = [self.array(a) for a in node.args]
      if kind == "cond":
        selector = inputs.pop(0)[0]
        if not is_const(selector):
          raise _Dynamic(_RUNTIME_SELECTOR)
        graph = attrs["branches"][min(max(int(selector.attrs["value"]), 0), len(attrs["branches"]) - 1)]
      else:
        assert self.templates is not None
        graph = self.templates(attrs["callee"])
        if graph.outline:
          raise _Dynamic("an `outline=True` hint keeps it")
      return dict(enumerate(self.graph(graph, inputs)))
    raise _Dynamic(_EFFECTS)

  def loop(self, node: RangeNode) -> dict[int, _Buffer]:
    attrs = node.attrs
    inputs = [self.array(a) for a in node.args]
    nc, count = attrs["n_carry"], attrs["length"]
    starts, strides = attrs["starts"], attrs["strides"]
    body = attrs["body"]
    if len(inputs) > nc + len(starts):
      trip = inputs[-1][0]
      if not is_const(trip):
        raise _Dynamic(_RUNTIME_STEPS)
      count = min(count, max(0, int(trip.attrs["value"])))
    self.budget.charge(count)
    carry = inputs[:nc]
    results = {i: _Buffer() for i, _ in attrs["outputs"]}
    slots = (*range(nc), *(j for j in range(nc, len(body.stores)) if j in results))
    count_slot = attrs["count_output"]
    steps: set[int] = set()
    for it in range(count):
      k = count - 1 - it if attrs["reverse"] else it
      args = list(carry)
      if attrs["index"]:
        step = _Buffer()
        step[0] = const(k)
        args.append(step)
      for source, start, stride in zip(inputs[nc : nc + len(starts)], starts, strides, strict=True):
        args.append(_Buffer(lambda at, source=source, offset=start + k * stride: source[offset + at]))
      if attrs["cond"] is not None:
        condition = self.graph(attrs["cond"], args)[0][0]
        if not is_const(condition):
          raise _Dynamic(_RUNTIME_STEPS)
        if not condition.attrs["value"]:
          break
      for j in attrs["trajectories"]:
        size = attrs["carry_sizes"][j]
        for at in range(size):
          results[count_slot + 1 + j][k * size + at] = carry[j][at]
      outputs = self.graph(body, args, slots)
      carry = outputs[:nc]
      for j, output in zip(slots[nc:], outputs[nc:], strict=True):
        for at, value in output.written(attrs["sizes"][j]):
          results[j][k * attrs["sizes"][j] + at] = value
      steps.add(k)
    for j in range(nc):
      if j in results:
        results[j] = carry[j]
    if count_slot in results:
      results[count_slot][0] = const(len(steps), dict(attrs["outputs"])[count_slot].dtype)
    for j, buf in attrs["outputs"]:
      if j >= nc and j != count_slot:
        row = buf.attrs["size"] // max(attrs["length"], 1)
        results[j].update((k * row + at, const(0, buf.dtype)) for at in range(row) for k in range(attrs["length"]) if k not in steps)
    return results


def enters_loop(node: RangeNode) -> bool:
  """Prove that a carried loop takes its first step without reading any runtime values."""
  attrs = node.attrs
  count = attrs["length"]
  nc, starts, strides = attrs["n_carry"], attrs["starts"], attrs["strides"]
  evaluator = _Evaluator(_Budget(None, work=1024), strict=True)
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
    args = [evaluator.array(arg) if formal in used else _Buffer() for arg, formal in zip(node.args[:nc], cond.inputs[:nc], strict=True)]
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


def _trips(r: RangeNode) -> int:
  domain = domain_of(r)
  if isinstance(domain, Compressed):
    return max((b - a for a, b in zip(domain.ptr, domain.ptr[1:])), default=0)
  size = length(domain)
  assert size is not None
  return size


def _can_expand(r: RangeNode) -> bool:
  domain = domain_of(r)
  return r.attrs["axis_type"] != AxisType.VECTOR and not (isinstance(domain, Carried) and domain.cond) and all(map(static, r.args))


def _empty_store(dest: RangeNode, axis: RangeNode) -> RangeNode:
  empty = RangeNode(RangeOp.RANGE, attrs={**axis.attrs, "domain": Dense(0), "axis_type": AxisType.LOOP}, dtype=axis.dtype)
  return store(dest, const(0), const(0, dest.dtype), (empty,))


def _store_cost(position: RangeNode, value: RangeNode, loops: Sequence[RangeNode]) -> int:
  """The operations left when a store is written out: what depends on its loops alone folds away."""
  pending, seen, cost = [(position, 1), (value, 1)], set(), 1
  while pending:
    n, count = pending.pop()
    if (n, count) in seen or static(n):
      continue
    seen.add((n, count))
    if n.op == RangeOp.REDUCE:
      nested = count * math.prod(_trips(r) for r in n.args[2:])
      cost += nested
      pending.extend(((n.args[0], count), (n.args[1], nested)))
    else:
      cost += count * isinstance(n.op, ProgramOp)
      pending.extend((a, count) for a in scalar_args(n))
  return math.prod(_trips(r) for r in loops) * cost


def _foldable_product(value: RangeNode, loops: Sequence[RangeNode], budget: int, work: int) -> bool:
  if value.op != RangeOp.REDUCE or value.attrs["kind"] != "add" or value.args[1].op != ProgramOp.MUL:
    return False
  axes = {*loops, *value.args[2:]}
  if not all(isinstance(domain_of(r), Dense) for r in axes):
    return False
  writes = math.prod(_trips(r) for r in loops)
  terms = writes * math.prod(_trips(r) for r in value.args[2:])
  if not 0 < terms <= work or writes > budget:
    return False
  for arg in value.args[1].args:
    if arg.op != RangeOp.INDEX or not is_table(arg.args[0]) or not static(arg.args[1]) or not ranges(arg.args[1]) <= axes:
      continue
    free, shape = box_of((arg.args[1],))
    (positions,) = tabulate((arg.args[1],), free, shape)
    nonzero = np.count_nonzero(values(arg.args[0])[positions]) * (terms // positions.size)
    if nonzero < terms and writes + 2 * nonzero <= budget:
      return True
  return False


def _reorders(store: RangeNode) -> bool:
  """Whether ``store`` only copies values, to places other than a shift of where it reads them."""
  _, position, value, *_ = store.args
  return value.op == RangeOp.INDEX and bool(ranges(simplify(position - value.args[1])))


def scalarize(stores: RangeGraph, target: ScheduleTarget, *, templates: Callable[[str], RangeGraph] | None = None) -> RangeGraph:
  """Expand small store nests and statically evaluable loops into shared scalar expressions."""
  growth, work_left = 16384, WORK_LIMIT
  effects: dict[RangeNode, bool] = {}

  @cache
  def box(piece: RangeNode):
    return affine_box(piece.args[1], piece.args[3:]) if all(map(_can_expand, piece.args[3:])) else None

  @cache
  def order(g: RangeGraph) -> list[RangeNode]:
    return toposort(g.roots)

  @cache
  def costs(g: RangeGraph) -> tuple[int, int]:
    stores, controls = 0, 0
    invocations = set()
    for node in order(g):
      if node.op == RangeOp.STORE:
        stores += _store_cost(node.args[1], node.args[2], node.args[3:])
        if stores > target.scalarize_budget:
          break
      elif node.op in CONTROL and node.attrs["invocation"] not in invocations:
        attrs = node.attrs
        invocations.add(attrs["invocation"])
        controls += sum(buf.attrs["size"] for _, buf in attrs["outputs"])
        for key in ("body", "cond"):
          if (nested := attrs.get(key)) is not None:
            controls += sum(costs(nested))
    return stores, controls

  branches: dict[RangeGraph, RangeGraph] = {}
  refused: dict[RangeNode | str, _Dynamic] = {}  # why a store, or the invocation of a loop, branch or call, stays as it is
  ignored: dict[tuple[str, str], None] = {}  # each function hinted ``scalar`` with an operation it keeps as loops

  @cache
  def loops_in(g: RangeGraph) -> bool:
    return any(map(rolled, order(g)))

  def rolled(n: RangeNode) -> bool:
    """Whether ``n`` runs as a loop, in its own procedure or in one it calls that no ``block`` hint keeps."""
    if n.op not in CONTROL:
      return (
        n.op == RangeOp.SPARSE_CONTRACT
        or n.op == RangeOp.STORE
        and any(a.op == RangeOp.RANGE and length(domain_of(a)) != 0 for a in toposort(n.args[1:], scalar_args))
      )
    kind = n.attrs["kind"]
    called = n.attrs["branches"] if kind == "cond" else (templates(n.attrs["callee"]),) if kind == "call" and templates is not None else ()
    return kind == "loop" or any(g.lowering not in {"block", "opaque"} and not g.outline and loops_in(g) for g in called)

  def report(g: RangeGraph) -> None:
    left = [n for n in order(g) if rolled(n)]
    for n in [n for n in left if n.attrs.get("invocation", n) in refused] or left:
      error = refused.get(n.attrs.get("invocation", n), _Dynamic("it cannot be written out"))
      ignored[g.name, f"{error.operation or _operation(n)} ({error})"] = None

  @cache
  def graph(
    g: RangeGraph,
    carried_body: bool = False,
    branch_budget: int | None = None,
    *,
    indexed_scan: bool = False,
    rolled: bool = False,
    site: tuple | None = None,
  ) -> RangeGraph:
    nonlocal growth, work_left
    roots = g.roots
    nodes = order(g)
    allowed = g.lowering not in {"block", "opaque"}
    forced = g.lowering == "scalar"
    enabled = allowed and (forced or g.auto_scalarize)
    remaining = target.scalarize_budget
    # The stores of an update that stays write one buffer in turn.
    frozen = set(
      toposort(
        (arg for node in nodes for arg in (node.args if node.op == RangeOp.SPARSE_CONTRACT else (node,) if is_update(node) and not forced else ())),
        lambda n: n.args[:1] if n.op == RangeOp.STORE else (),
      )
    )
    total, control_cost = costs(g)
    in_branch = branch_budget is not None
    available = max(0, (target.scalarize_budget if branch_budget is None else branch_budget) - total - control_cost)
    small = not rolled and total <= target.scalarize_budget
    exhausted = False
    small_carry = not carried_body or total < target.unroll_budget
    protected = set(g.hoisted)
    rewritten: dict[RangeNode, RangeNode] = {}
    sources: dict[RangeNode, _Buffer] = {}
    invocations: dict[str, dict[int, RangeNode]] = {}
    branch_limits: dict[str, int] = {}
    calls = Counter(dict((n.attrs["invocation"], n.attrs.get("callee")) for n in nodes if n.op == RangeOp.CALL).values())
    copies = [n for n in nodes if n.op == RangeOp.STORE and _reorders(n)]
    reordered = {*copies, *(n.args[2].args[0].attrs.get("invocation") for n in copies)} - {None}
    known: dict[RangeNode, _Buffer] = {}
    scalar_stores: dict[RangeNode, _Buffer] = {}
    simplify_memo: dict[RangeNode, RangeNode] = {}
    scans: dict[int, _Budget] = {}
    paid: set[RangeNode] = set()  # what the stores written out so far compute
    explicit_axes = any(n.op == RangeOp.RANGE and n.attrs["axis_type"] == AxisType.UNROLL for n in nodes)
    scan_index = g.inputs[0] if indexed_scan else None
    scalars: dict[RangeNode, _ScalarFacts] = {}

    def facts(value: RangeNode) -> _ScalarFacts:
      if value not in scalars:
        for node in toposort((value,), scalar_args, done=scalars):
          children = [scalars[arg] for arg in scalar_args(node)]
          reads = frozenset().union(*(a.reads for a in children))
          if node.op == RangeOp.INDEX:
            reads |= {node.args[0]}
          scalars[node] = _ScalarFacts(
            reads,
            (node.op == ProgramOp.SELECT and static(node.args[0]) or node.op == RangeOp.INDEX and is_table(node.args[0]))
            or any(a.indexed for a in children),
            node.op == RangeOp.REDUCE or any(a.reduces for a in children),
            (node.op == RangeOp.RANGE and node.attrs["axis_type"] == AxisType.UNROLL) or any(a.unroll for a in children),
            (scan_index is not None and node.op == ProgramOp.SELECT and scan_index in children[0].reads) or any(a.masked for a in children),
            node.op == RangeOp.RANGE and isinstance(domain_of(node), (Compressed, SparseSlot)) or any(a.sparse for a in children),
          )
      return scalars[value]

    def has_unroll(value: RangeNode) -> bool:
      return explicit_axes and facts(value).unroll

    def read(source: RangeNode, at: int, copied: bool = False) -> RangeNode:
      original = source
      while source.op == RangeOp.STORE and source not in protected:
        if (array := known.get(source, scalar_stores.get(source))) is not None:
          return array[at]
        dest, _, body, *_ = source.args
        if is_update(source) or (layout := box(source)) is None:
          break
        if (coords := box_coords(layout, at)) is not None:
          if not coords and (forced or copied and not carried_body and not frozen):  # else an update may come between
            return body
          if body.op == RangeOp.INDEX:
            position = substitute(body.args[1], {axis: const(c, axis.dtype) for axis, c in coords.items()}, memo=simplify_memo)
            if is_const(position):
              return input_buffer(body.args[0])[int(position.attrs["value"])]
          elif is_const(body):
            return body
          break
        source = dest
      if is_table(source):
        return _fold(index(source, at))
      return index(original, at)

    def input_buffer(source: RangeNode) -> _Buffer:
      if source not in sources:
        sources[source] = _Buffer(lambda at: read(source, at))
      return sources[source]

    def store_buffer(source: RangeNode) -> _Buffer | None:
      return input_buffer(source) if source.op == RangeOp.STORE and source not in protected else None

    def evaluator(limit: _Budget, inputs: Sequence[RangeNode], *, strict: bool = False) -> _Evaluator:
      def external_value(source: RangeNode, at: int) -> RangeNode:
        value = input_buffer(source)[at]
        limit.seen.add(value)
        return value

      bindings = {source: _Buffer(lambda at, source=source: external_value(source, at)) for source in inputs}
      return _Evaluator(limit, templates=templates, strict=strict, bindings=bindings)

    def commit(budget: _Budget, cap: int = target.scalarize_budget) -> int:
      nonlocal remaining, growth, work_left
      used = 0
      if budget.remaining is not None:
        used = min(remaining, growth, cap) - budget.remaining
        remaining -= used
        growth -= used
      assert budget.work is not None
      work_left = budget.work
      paid.update(budget.seen)
      return used

    def new_budget(cap: int = target.scalarize_budget) -> _Budget:
      return _Budget(None if forced else min(remaining, growth, cap), work=work_left, longest=None if forced else target.unroll_budget, paid=paid)

    def emit(dest: RangeNode, array: _Buffer, size: int) -> RangeNode:
      for at, value in array.written(size):
        dest = store(dest, const(at), value, ())
      known[dest] = array
      return dest

    def expand_store(node: RangeNode, partial: _Evaluator, auto: bool) -> RangeNode:
      dest, at, value, *loops = node.args
      result = dest
      written = None if is_update(node) else _Buffer(input_buffer(dest))
      for bindings, kept in partial.points(loops, {}, node, auto):
        body = partial.value(value, bindings, auto)
        if not kept and body.op == RangeOp.INDEX and body.args[0].op == RangeOp.STORE and is_const(body.args[1]):
          body = read(body.args[0], int(body.args[1].attrs["value"]), copied=True)
        position = partial.value(at, bindings, False) if has_unroll(at) else substitute(at, bindings)
        partial.budget.use(1)
        partial.budget.spend(position)
        partial.budget.spend(body)
        result = rebuild(node, (result, position, body, *kept))
        if written is not None and not kept and is_const(position):
          written[int(position.attrs["value"])] = body
        else:
          written = None
      if result is dest:
        result = _empty_store(dest, loops[0])
      if written is not None:
        scalar_stores[result] = written
      return result

    for node in nodes:
      args = tuple(rewritten[a] for a in node.args)
      result = node if args == node.args else rebuild(node, args)
      if node.op in CONTROL:
        attrs = dict(node.attrs)
        invocation = attrs["invocation"]
        carried = node.op == RangeOp.CARRIED_LOOP
        if invocation not in invocations:
          invocations[invocation] = writes = {}
          domain = domain_of(attrs["range"]) if attrs["kind"] == "loop" else None
          sequential = allowed and carried and isinstance(domain, Carried)
          small_call = available > 0 if in_branch else small
          unroll_map = isinstance(domain, Mapped) and (forced or target.vector_width == 1 or domain.length < target.mapped_width)
          callee_graph = templates(attrs["callee"]) if attrs["kind"] == "call" and templates is not None else None
          can_expand = unroll_map or attrs["kind"] == "cond" or (attrs.get("pure") and callee_graph is not None and not callee_graph.outline)
          # The entry expands its only call of a scalar callee when copies that reorder its arguments or results fold into it.
          moved = (
            (allowed and not enabled and calls[attrs.get("callee")] == 1 and attrs.get("pure"))
            and (invocation in reordered or not reordered.isdisjoint(node.args))
            and (callee_graph is not None and callee_graph.scalar_kernel and not callee_graph.outline)
          )
          if (sequential or moved or enabled and (forced or small_call) and can_expand) and not effectful(result, effects):
            cap = available if in_branch else target.scalarize_budget
            budget = _Budget(None if forced or attrs.get("lowering") == "scalar" else target.unroll_budget - 1) if sequential else new_budget(cap)
            sizes = {slot: attrs["carry_sizes"][slot] if carried and slot < attrs["n_carry"] else buf.attrs["size"] for slot, buf in attrs["outputs"]}
            try:
              budget.use(sum(sizes.values()))
              output = evaluator(budget, args, strict=sequential).control(result)
              for slot, size in sizes.items():
                for _, value in output[slot].written(size):
                  budget.spend(value)
              if not sequential:
                available = max(0, available - commit(budget, cap))
              for slot, buf in attrs["outputs"]:
                size = sizes[slot]
                writes[slot] = emit(buf, output[slot], size) if size else _empty_store(buf, attrs["range"])
            except _Dynamic as error:
              refused[invocation] = error
              exhausted |= not sequential and isinstance(error, _OverBudget)
        if attrs["output"] in invocations[invocation]:
          result = invocations[invocation][attrs["output"]]
        else:
          refused.setdefault(invocation, _Dynamic(_EFFECTS))
          branch_limit = branch_limits.setdefault(invocation, min(available, remaining)) if "branches" in attrs else None
          # A loop emits its body once, independently of the size of the caller's arrays. A body or
          # condition shared by several calls or enclosing copies is emitted once at each, so
          # ``site`` names the place and each copy spends the budget left there. Sibling results
          # of one call and a rolled retry see the same sites. A branch becomes a procedure, which
          # merge_procedures defines once for equal copies, so every copy takes the first one's expansion.
          if attrs.get("body") is not None:
            indexed = carried and attrs["index"] and not attrs["n_carry"]
            attrs["body"] = graph(attrs["body"], carried, None, indexed_scan=indexed, site=(site, invocation, "body"))
          if attrs.get("cond") is not None:
            attrs["cond"] = graph(attrs["cond"], False, None, indexed_scan=False, site=(site, invocation, "cond"))
          if "branches" in attrs:
            for branch in attrs["branches"]:
              if branch not in branches:
                branches[branch] = graph(branch, False, branch_limit)
            attrs["branches"] = tuple(branches[branch] for branch in attrs["branches"])
          result = RangeNode(node.op, args, attrs, dtype=node.dtype)
      elif node.op == RangeOp.STORE and not is_update(node) and (explicit_axes or enabled or allowed and known):
        dest, position, value, *loops = result.args
        scalar = facts(value)
        explicit_store = any(r.attrs["axis_type"] == AxisType.UNROLL for r in loops)
        explicit = explicit_store or has_unroll(value) or has_unroll(position)
        budget = new_budget()
        sparse_axes = scalar.sparse or any(facts(r).sparse for r in loops)
        # Writing out a small table known at compile time computes nothing, so it need not wait for a small graph.
        constants = static(value) and static(position) and not is_const(value) and _store_cost(position, value, loops) <= target.unroll_budget
        candidate = (
          enabled
          and (forced or sparse_axes or constants or small and (g.sparse or scalar.indexed or small_carry))
          or allowed
          and not known.keys().isdisjoint(scalar.reads)
        )
        # A product with constant zero factors can fit the budget after folding even when
        # executing the original nest would exceed it.
        foldable = enabled and not forced and not rolled and not in_branch and _foldable_product(value, loops, min(remaining, growth), work_left)
        passthrough = in_branch and value.op == RangeOp.INDEX and value.args[0] in g.inputs and value.args[1] is position
        # GCC 13 miscompiles unrolled stores masked by the scan index. See internal/notes/range_ir_merge_2026_12/.
        auto = (
          (candidate or foldable)
          and not scalar.masked
          and (forced or not passthrough)
          and node not in frozen
          and all(map(_can_expand, loops))
          and (bool(loops) or scalar.reduces)
        )
        auto = auto and (forced or not any(s.op in CONTROL for s in scalar.reads))
        if auto and not forced and not foldable and _store_cost(position, value, loops) > remaining:
          auto, exhausted = False, exhausted or not explicit
        if auto or explicit:
          if explicit:
            budget = _Budget(None, work=None)
          partial = _Evaluator(budget, store_buffer=store_buffer, has_unroll=has_unroll, simplified=simplify_memo, scans=scans)
          try:
            if loops and (auto or explicit_store):
              result = expand_store(result, partial, auto)
            else:
              body = partial.value(value, {}, auto)
              if has_unroll(position):
                position = partial.value(position, {}, False)
              result = rebuild(result, (dest, position, body, *loops))
              budget.spend(body)
            if not explicit:
              commit(budget)
          except _Dynamic as error:
            if explicit:
              raise
            refused[result] = error
            exhausted |= isinstance(error, _OverBudget)
      elif node.op == RangeOp.INDEX:
        source, at = args
        if is_const(at) and source.op == RangeOp.STORE and (enabled or source in known):
          result = input_buffer(source)[int(at.attrs["value"])]
        result = _fold(result)
      elif (is_update(node) or node.op == RangeOp.SPARSE_CONTRACT) and enabled:
        budget = new_budget()
        dest = buffer_of(args[node.attrs.get("result", 0)])
        try:
          size = dest.attrs["size"]
          budget.use(size)
          try:
            array = _Evaluator(budget, templates=templates, bindings=known).array(result)
            for at in range(size):
              budget.spend(array[at])
          except _Dynamic:
            if not (forced and is_update(result)):
              raise
            budget = new_budget()
            partial = _Evaluator(budget, store_buffer=store_buffer, has_unroll=has_unroll, simplified=simplify_memo, scans=scans)
            result = expand_store(result, partial, True)
          else:
            result = emit(dest, array, size)
          commit(budget)
        except _Dynamic as error:
          refused[result] = error
      elif isinstance(node.op, ProgramOp) and (enabled or not node.dtype.is_floating):
        result = _fold(result, memo=simplify_memo)
      rewritten[node] = result
      if node in protected:
        protected.add(result)
    if small and exhausted:
      # Expanded readers inline the stores that rolled readers load, so a partly expanded graph computes them twice.
      growth += target.scalarize_budget - remaining
      return graph(g, carried_body, branch_budget, indexed_scan=indexed_scan, rolled=True, site=site)
    expanded = g.with_roots([rewritten[n] for n in roots])
    if forced:
      report(expanded)
    expanded = _drop_support(expanded)
    scalar_kernel = (
      forced
      or allowed
      and not any(
        is_update(n) or n.op in (RangeOp.RANGE, RangeOp.CALL, RangeOp.CARRIED_LOOP, RangeOp.SPARSE_CONTRACT) for n in toposort(expanded.roots)
      )
    )
    return replace(expanded, scalar_kernel=scalar_kernel)

  return replace(graph(stores), refused=tuple(ignored))
