"""How a rewrite is defined and applied: patterns, matching, and one iterative walk-rebuild driver.

``ir/`` owns the machinery; it is generic over any node with ``.op`` and ``.args`` so both the
expression dialect (``Expr``) and the program dialect (``ProgramNode``) drive their passes through
it. The concrete rewrites live in ``passes/``.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Callable, Container, Hashable, Iterable, Protocol, cast

from .expr import Expr, ExprOp
from .types import Lowering


class _HasOpArgs(Protocol):
  @property
  def op(self) -> Any: ...
  @property
  def args(self) -> tuple[Any, ...]: ...


def toposort[Node: _HasOpArgs](
  roots: Iterable[Node], below: Callable[[Node], Iterable[Node]] | None = None, done: Container[Node] = ()
) -> list[Node]:
  """Every reachable node outside ``done``, each after its dependencies."""
  order: list[Node] = []
  seen: set[Node] = set()
  stack = [(root, False) for root in reversed(tuple(roots))]
  while stack:
    node, ready = stack.pop()
    if ready:
      order.append(node)
      continue
    if node in seen or node in done:
      continue
    seen.add(node)
    stack.append((node, True))
    for arg in reversed(node.args if below is None else tuple(below(node))):
      if arg not in seen:
        stack.append((arg, False))
  return order


@dataclass(frozen=True, slots=True)
class Pattern[Node: _HasOpArgs]:
  """One rewrite: nodes with op ``op`` (any op when ``None``) that satisfy ``predicate`` become ``replacement(node)``."""

  op: Hashable | None
  predicate: Callable[[Node], bool]
  replacement: Callable[[Node], Node]

  def matches(self, node: Node) -> bool:
    return (self.op is None or node.op == self.op) and self.predicate(node)


class PatternMatcher[Node: _HasOpArgs]:
  """An op-indexed set of rewrite ``Pattern``s.

  Indexing by op means a node is only tested against patterns that could match it, which is what
  keeps rewriting cheap as the pattern set grows.
  """

  def __init__(self, patterns: Iterable[Pattern[Node]]):
    self.any: list[Pattern[Node]] = []
    self.by_op: dict[Hashable, list[Pattern[Node]]] = defaultdict(list)
    for pattern in patterns:
      if pattern.op is None:
        self.any.append(pattern)
      else:
        self.by_op[pattern.op].append(pattern)

  def candidates(self, op: Hashable) -> Iterable[Pattern[Node]]:
    yield from self.any
    yield from self.by_op.get(op, ())

  def rewrite(self, node: Node) -> Node | None:
    for pattern in self.candidates(node.op):
      if pattern.matches(node):
        ret = pattern.replacement(node)
        if ret is not node:
          return ret
    return None


class _CountingMatcher[Node: _HasOpArgs](PatternMatcher[Node]):
  """Work done by one rewrite pass, including repeated visits across its walks."""

  def __init__(self, patterns: Iterable[Pattern[Node]]):
    super().__init__(patterns)
    self.attempts = self.visits = self.rewrites = 0
    self.seen: set[Node] = set()

  def candidates(self, op: Hashable) -> Iterable[Pattern[Node]]:
    for pattern in super().candidates(op):
      self.attempts += 1
      yield pattern


def _combined_lowering(own: Lowering, children: Iterable[Lowering]) -> Lowering:
  hints = {own, *children} - {"auto"}
  if "block" in hints or "opaque" in hints and len(hints) > 1:
    return "block"
  if "opaque" in hints:
    return "opaque"
  return "scalar" if "scalar" in hints else "auto"


def _apply_lowering(expr: Expr, lowering: Lowering, *, preserve_identity: bool = False) -> Expr:
  if lowering == "auto" or expr.lowering == lowering:
    return expr
  if expr.op == ExprOp.INPUT or preserve_identity and expr.op != ExprOp.CONST:
    return expr._lowering_identity(lowering)
  return expr.with_lowering(lowering)


def rebuild_expr(expr: Expr, args: tuple[Expr, ...]) -> Expr:
  """The expression-dialect adapter: ``expr`` with new ``args`` and everything else kept."""
  return Expr(expr.op, args, expr.type, expr.name, expr.value, dict(expr.attrs), expr.lowering)


def rewrite[Node: _HasOpArgs](
  root: Node,
  patterns: Iterable[Pattern[Node]] | PatternMatcher[Node],
  *,
  rebuild: Callable[[Node, tuple[Node, ...]], Node] | None = None,
  fixpoint: bool = True,
  revisit: bool = False,
  max_steps: int = 1_000_000,
  memo: dict[Node, Node] | None = None,
  leaf: Callable[[Node], bool] | None = None,
) -> Node:
  """Apply ``patterns`` across a graph, bottom up, and return the rewritten root.

  Iterative over an explicit stack, so depth in the graph never becomes depth on the Python
  stack. Each node is visited once with its already-rewritten children memoized by identity, so
  shared subgraphs stay shared. ``fixpoint`` retries the matcher on a node until nothing fires.
  ``revisit`` instead walks into a replacement's subgraph so nested rewrites collapse in one
  pass. ``max_steps`` bounds the total number of replacements. ``rebuild`` defaults to the
  expression adapter ``rebuild_expr``. Program adapters may reuse ``memo`` across roots with
  identical patterns, rebuild, and options. Expression nodes do not support caller memoization
  because their lowering hints depend on traversal provenance. A node other than the root that is a
  ``leaf`` stays as it is, with everything below it.
  """
  if memo is not None and not isinstance(root, Expr) and root in memo:
    return memo[root]
  return _rewrite_many((root,), patterns, rebuild=rebuild, fixpoint=fixpoint, revisit=revisit, max_steps=max_steps, memo=memo, leaf=leaf)[0]


def _rewrite_many[Node: _HasOpArgs](
  roots: tuple[Node, ...],
  patterns: Iterable[Pattern[Node]] | PatternMatcher[Node],
  *,
  rebuild: Callable[[Node, tuple[Node, ...]], Node] | None = None,
  fixpoint: bool = True,
  revisit: bool = False,
  max_steps: int = 1_000_000,
  memo: dict[Node, Node] | None = None,
  leaf: Callable[[Node], bool] | None = None,
) -> tuple[Node, ...]:
  """Rewrite all roots with shared state, bounding the new replacements made for each root."""
  if memo is not None and roots and isinstance(roots[0], Expr):
    raise ValueError("caller memoization is only supported for Program nodes")
  matcher = patterns if isinstance(patterns, PatternMatcher) else PatternMatcher(patterns)
  rebuild = rebuild or cast(Callable[[Node, tuple[Node, ...]], Node], rebuild_expr)
  done: dict[Node, Node] = {}
  lowerings: dict[Node, Lowering] = {}
  forward: dict[Node, Node] = {}
  steps = 0
  single = len(roots) == 1
  for root in roots:
    limit = steps + max_steps
    stack = [(root, False)]
    while stack:
      node, ready = stack.pop()
      if node in done:
        continue
      if memo is not None and node in memo:
        done[node] = memo[node]
        continue
      if leaf is not None and node not in roots and leaf(node):
        done[node] = node
        continue
      if not ready:
        stack.append((node, True))
        for arg in reversed(node.args):
          if arg not in done:
            stack.append((arg, False))
        continue
      if (target := forward.pop(node, None)) is not None:
        if target not in done:
          raise RuntimeError(f"rewrite replacement at {node.op} contains the node it replaces")
        done[node] = done[target]
        if isinstance(node, Expr):
          lowerings[node] = lowerings[target]
        if memo is not None:
          memo[node] = done[node]
        continue
      args = tuple(done[a] for a in node.args)
      cur = node if args == node.args else rebuild(node, args)
      lowering = _combined_lowering(node.lowering, (lowerings[arg] for arg in node.args)) if isinstance(node, Expr) else "auto"
      new = matcher.rewrite(cur)
      while new is not None:
        steps += 1
        if steps > limit:
          names = sorted({getattr(p.replacement, "__qualname__", repr(p.replacement)) for p in matcher.candidates(cur.op)})
          raise RuntimeError(f"rewrite exceeded {max_steps} steps at {cur.op} with patterns {names}")
        if isinstance(new, Expr) and lowering != "auto" and new.lowering != lowering:
          # Across results an interned replacement may come from an unrelated output.
          # Check the operands before wrapping it to preserve sharing.
          # A replacement cannot occur below its own operands.
          reused = new in lowerings and (
            single or new.op not in (ExprOp.CONST, ExprOp.INPUT) and (new in cur.args or new in toposort(cur.args, done=new.args))
          )
          new = cast(Node, _apply_lowering(new, lowering, preserve_identity=reused))
        if revisit:
          forward[node] = new
          stack.extend(((node, True), (new, False)))
          break
        cur = new
        new = matcher.rewrite(cur) if fixpoint else None
      else:
        done[node] = cur
        if isinstance(node, Expr):
          lowerings[node] = lowering
          if cur is not node:
            lowerings.setdefault(cur, lowering)
        if memo is not None:
          memo[node] = cur
  if isinstance(matcher, _CountingMatcher):
    matcher.visits += len(done)
    matcher.rewrites += steps
    matcher.seen.update(done)
  return tuple(done[root] for root in roots)


def _replace_args(expr: Expr, replacements: dict[int, Expr]) -> Expr:
  args = tuple(replacements.get(arg.id, arg) for arg in expr.args)
  return expr if all(a is b for a, b in zip(args, expr.args, strict=True)) else rebuild_expr(expr, args)
