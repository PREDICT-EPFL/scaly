"""Concrete expression-dialect rewrites: algebraic simplification, constant folding, CSE.

How a rewrite is defined and applied — ``Pattern``, ``PatternMatcher``, the walk-rebuild — is
``ir/match.py``; this module is the rule set built on it.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Iterable

import numpy as np

from ..ad.rules import ELEMENTWISE
from ..ir.expr import _index_values, Expr, ExprOp, _uniform, matmul, stack, topo
from ..ir.match import Pattern, _replace_args, rewrite
from ..ir.types import _uniform_value
from .arith import ARITH_EXPR, fold


def simplify(expr: Expr) -> Expr:
  """Apply algebraic identities and constant folding until the graph stops changing.

  Covers the shared arithmetic identities of ``passes/arith.py`` (neutral elements, zero
  annihilation, ``x - x``, negation normalization, small constant powers), folding of all-constant
  subgraphs, identity reshape, transpose and gather, reshape of reshape, ``pack(values(s))`` and
  ``values(pack(v))`` round trips, slice of slice, slice of stack, ``A.T @ v`` as
  ``v @ A`` (and ``v @ A.T`` as ``A @ v``), and a matmul with an all-ones vector as sums.
  Also folds elementwise and matrix products with no possible nonzero terms, and sums,
  gathers, scatters, stacks and concatenations of known zeros.
  """
  return rewrite(expr, SIMPLIFY_PATTERNS, fixpoint=False, revisit=True, max_steps=100_000)


def cse(expr: Expr) -> Expr:
  """Merge structurally equal subgraphs so each distinct computation appears once."""
  return cse_many([expr])[0]


def simplify_cse_fixpoint(expr: Expr, max_rounds: int = 4) -> Expr:
  """Run simplify ↔ cse to a fixpoint.

  CSE folds structurally-identical subgraphs, which can unlock simplifications (e.g. ``x - x``
  rewrites to zero only after both sides become the same node). simplify can in turn create
  newly-identical subgraphs (``x + 0`` rewrites both sides to ``x``). The fixpoint alternates
  the two passes until the graph stops shrinking.
  """
  for _ in range(max_rounds):
    new = simplify(cse(expr))
    if new is expr:
      return expr
    expr = new
  return expr


def cse_many(outputs: Iterable[Expr]) -> tuple[Expr, ...]:
  """Common-subexpression elimination across several outputs at once.

  Sharing is found *between* the outputs as well as inside each, which is the point of asking
  for several derivatives from one ``Function.factory`` call.
  """
  outputs = tuple(outputs)
  memo: dict[tuple[Any, ...], Expr] = {}
  replacements: dict[int, Expr] = {}
  for node in topo(outputs):
    cur = _replace_args(node, replacements)
    key = _structural_key(cur)
    cur = memo.setdefault(key, cur)
    replacements[node.id] = cur
  return tuple(replacements[out.id] for out in outputs)


def fuse_scatter_adds(outputs: tuple[Expr, ...]) -> tuple[Expr, ...]:
  """Add at the destinations of a zero-based scatter with at most one update per entry."""
  nodes = topo(outputs)
  uses = Counter(arg for node in nodes for arg in node.args if arg.op == ExprOp.SCATTER)
  if not uses:
    return outputs
  uses.update(outputs)
  replacements: dict[int, Expr] = {}
  for node in nodes:
    cur = _replace_args(node, replacements)
    if node.op == ExprOp.ADD:
      for i, term in enumerate(node.args):
        # A private runtime scatter would otherwise materialize a temporary. Static scatters can be read by coordinate.
        if term.op != ExprOp.SCATTER or uses[term] != 1 or term is not cur.args[i] or term.args[1].value is not None:
          continue
        total, (zero, indices, updates) = cur.args[1 - i], term.args
        if (
          term.attrs["combine"] == "add"
          and indices.size == 1
          and total.shape == term.shape == node.shape
          and total.type.dtype == term.type.dtype == node.type.dtype
          and total.type.pattern is term.type.pattern is node.type.pattern is None
          and zero.op == ExprOp.CONST
          and _is_zero(zero)
        ):
          cur = Expr(ExprOp.SCATTER, (total, indices, updates), node.type, attrs=dict(term.attrs), lowering=node.lowering)
          break
    replacements[node.id] = cur
  return tuple(replacements[out.id] for out in outputs)


def _structural_key(expr: Expr) -> tuple[Any, ...]:
  value_key = expr._value_key
  children = tuple(arg.id for arg in expr.args)
  if expr.op in {ExprOp.ADD, ExprOp.MUL}:
    children = tuple(sorted(children))
  key = (
    expr.op.value,
    expr.name,
    expr.type.shape,
    expr.type.dtype,
    expr.type.diff,
    expr.lowering,
    expr._attrs_key_cache,
    value_key,
    children,
  )
  return key if expr.type.pattern is None else (*key, ("pattern", expr.type.pattern.digest))


def _all_args_const(e: Expr) -> bool:
  return e.op != ExprOp.CALL and bool(e.args) and all(a.op == ExprOp.CONST for a in e.args)


def _constant_fold(e: Expr) -> Expr:
  vals = [a.value for a in e.args]
  if any(v is None for v in vals):
    return e
  args = [v for v in vals if v is not None]
  if e.args[0].type.dtype.is_floating and e.type.dtype.is_integer:
    value = args[0].flat[:1] if _uniform_value(args[0]) is not None else args[0]
    limit = 1 << (e.type.dtype.bits - 1)
    if not np.all(np.isfinite(value) & (value >= -limit) & (value < limit)):
      return e
  try:
    with np.errstate(divide="raise", invalid="raise", over="raise"):
      uniform = all(_uniform_value(v) is not None for v in args)
      if uniform and e.op in ELEMENTWISE:
        out = ELEMENTWISE[e.op].numpy(*(v.flat[0] for v in args))
        return _uniform(out, e.shape, dtype=e.type.dtype, lowering=e.lowering)
      out = _evaluate(e, args)
      out = None if out is None else np.asarray(out).astype(e.type.dtype.numpy())
  except FloatingPointError:
    return e
  return e if out is None else Expr.const(out, dtype=e.type.dtype, lowering=e.lowering)


def _evaluate(e: Expr, args: list[np.ndarray]) -> np.ndarray | np.generic | None:
  if e.op == ExprOp.RESHAPE:
    out = args[0].reshape(e.attrs["shape"])
  elif e.op == ExprOp.TRANSPOSE:
    out = np.transpose(args[0], axes=e.attrs["axes"])
  elif e.op == ExprOp.SLICE:
    out = args[0][e.attrs["index"]]
  elif e.op == ExprOp.GATHER:
    indices = _index_values(e)
    if e.attrs.get("mode") == "fill":
      if not args[0].size:
        return np.full(e.shape, e.attrs["fill_value"], dtype=args[0].dtype)
      valid = (indices >= 0) & (indices < args[0].size)
      out = np.where(valid, args[0].reshape(-1)[np.clip(indices, 0, args[0].size - 1)], e.attrs["fill_value"])
    else:
      out = args[0][np.unravel_index(indices, args[0].shape)] if args[0].ndim else np.broadcast_to(args[0], indices.shape)
  elif e.op == ExprOp.SCATTER:
    if e.size > max(1024, e.args[2].size):
      return None
    out = args[0].copy().reshape(-1)
    indices = _index_values(e).reshape(-1)
    combine = e.attrs["combine"]
    valid = (indices >= 0) & (indices < e.size)
    updates = args[2].reshape(-1)[valid]
    indices = indices[valid]
    if combine == "set":
      out[indices] = updates
    else:
      {"add": np.add, "max": np.maximum, "min": np.minimum}[combine].at(out, indices, updates)
    out = out.reshape(e.shape)
  elif e.op == ExprOp.STACK:
    out = np.stack(args, axis=e.attrs.get("axis", 0))
  elif e.op == ExprOp.CONCAT:
    out = np.concatenate(args, axis=e.attrs.get("axis", 0))
  elif e.op == ExprOp.REDUCE:
    value = args[0]
    kind, axes = e.attrs["kind"], e.attrs["axes"]
    count = int(np.prod([value.shape[axis] for axis in axes], dtype=np.int64))
    uniform = _uniform_value(value)
    if uniform is not None and value.size > 1024:
      result = (
        np.multiply(np.sum(value.flat[:1], dtype=e.type.dtype.numpy()), count, dtype=e.type.dtype.numpy())
        if kind == "add"
        else uniform
        if count
        else {"max": -np.inf, "min": np.inf}[kind]
      )
      out = np.broadcast_to(np.asarray(result, dtype=e.type.dtype.numpy()), e.shape)
    elif kind == "add":
      out = np.sum(value, axis=axes, dtype=e.type.dtype.numpy())
    else:
      out = (np.max if kind == "max" else np.min)(
        value,
        axis=axes,
        initial=(-np.inf if kind == "max" else np.inf)
        if e.type.dtype.is_floating
        else (np.iinfo(e.type.dtype.numpy()).min if kind == "max" else np.iinfo(e.type.dtype.numpy()).max),
      )
  elif e.op == ExprOp.MATMUL:
    out = args[0] @ args[1]
  elif e.op in ELEMENTWISE:
    out = ELEMENTWISE[e.op].numpy(*args)
  else:
    return None
  return out


def _const_value(e: Expr) -> np.ndarray | None:
  return e.value if e.op == ExprOp.CONST else None


def _is_zero(e: Expr) -> bool:
  return e.support == frozenset()


def _is_one(e: Expr) -> bool:
  value = _const_value(e)
  return value is not None and _uniform_value(value) == 1


def _arith(e: Expr) -> Expr:
  return fold(ARITH_EXPR, e)


def _zero_unary(e: Expr) -> Expr:
  return ARITH_EXPR.full(0, e)


def _all_args_zero(e: Expr) -> bool:
  return bool(e.args) and all(_is_zero(a) for a in e.args)


def _reshape_identity(e: Expr) -> Expr:
  return e.args[0] if e.args[0].shape == e.shape else e


def _reshape_of_reshape(e: Expr) -> Expr:
  source = e.args[0].args[0]
  if source.type.pattern is not None and e.args[0].type.pattern is None and len(e.shape) >= 2:
    return e  # A dense intermediate drops the pattern, and rebuilding one can enumerate every batch.
  result = source.reshape(e.shape)
  return result if result.type == e.type else e


def _round_trip(e: Expr) -> Expr:
  """``pack(values(s))`` with ``s``'s own pattern is ``s``, and ``values(pack(v))`` is ``v``."""
  source = e.args[0].args[0]
  return source if source.type == e.type else e


def _transpose_identity(e: Expr) -> Expr:
  axes = e.attrs["axes"]
  return e.args[0] if axes == tuple(range(len(axes))) else e


def _slice_of_slice_step1(e: Expr) -> bool:
  inner = e.args[0]
  if inner.op != ExprOp.SLICE:
    return False
  for item in inner.attrs["index"]:
    if isinstance(item, slice) and item.step not in (None, 1):
      return False
  for item in e.attrs["index"]:
    if isinstance(item, slice) and item.step not in (None, 1):
      return False
  return True


def _slice_of_slice(e: Expr) -> Expr:
  inner = e.args[0]
  base = inner.args[0]
  index1 = inner.attrs["index"]
  index2 = e.attrs["index"]
  combined: list[Any] = []
  outer_iter = iter(index2)
  for dim, item in enumerate(index1):
    if isinstance(item, int):
      combined.append(item if item >= 0 else base.shape[dim] + item)
      continue
    start1, stop1, _ = item.indices(base.shape[dim])
    outer = next(outer_iter, slice(None))
    if isinstance(outer, int):
      pos = outer if outer >= 0 else (stop1 - start1) + outer
      combined.append(start1 + pos)
    else:
      a2, b2, _ = outer.indices(stop1 - start1)
      combined.append(slice(start1 + a2, start1 + b2))
  result = base[tuple(combined)]
  return result if result.type.pattern is e.type.pattern else e


def _slice_of_stack_full(e: Expr) -> bool:
  stack_node = e.args[0]
  if stack_node.op != ExprOp.STACK:
    return False
  axis = stack_node.attrs.get("axis", 0)
  index = e.attrs["index"]
  if axis >= len(index) or not isinstance(index[axis], slice):
    return False
  start, stop, step = index[axis].indices(stack_node.shape[axis])
  return start == 0 and stop == stack_node.shape[axis] and step == 1


def _slice_of_stack(e: Expr) -> Expr:
  stack_node = e.args[0]
  axis = stack_node.attrs.get("axis", 0)
  index = e.attrs["index"]
  rest = index[:axis] + index[axis + 1 :]
  if not rest or all(isinstance(item, slice) and item.indices(d) == (0, d, 1) for item, d in zip(rest, stack_node.args[0].shape, strict=True)):
    return stack_node
  new_args = [arg[rest] for arg in stack_node.args]
  new_axis = sum(1 for item in index[:axis] if isinstance(item, slice))
  result = stack(new_args, axis=new_axis)
  return result if result.type.pattern is e.type.pattern else e


def _is_matrix_transpose(e: Expr) -> bool:
  return e.op == ExprOp.TRANSPOSE and len(e.shape) >= 2 and e.attrs["axes"] == (*range(len(e.shape) - 2), len(e.shape) - 1, len(e.shape) - 2)


def _matmul_of_transpose_and_vector(e: Expr) -> bool:
  a, b = e.args[:2]
  return (len(b.shape) == 1 and _is_matrix_transpose(a)) or (len(a.shape) == 1 and _is_matrix_transpose(b))


def _matmul_transpose_fold(e: Expr) -> Expr:
  """``A.T @ v -> v @ A`` and ``v @ A.T -> A @ v``: the same product with no transpose materialized."""
  a, b = e.args
  return matmul(b, a.args[0]) if len(b.shape) == 1 else matmul(b.args[0], a)


def _matmul_ones_vector(e: Expr) -> bool:
  a, b = e.args[:2]
  return len(a.shape) == 1 and _is_one(a) or len(b.shape) == 1 and _is_one(b)


def _matmul_ones(e: Expr) -> Expr:
  a, b = e.args
  return b.sum(-2 if len(b.shape) > 1 else -1) if len(a.shape) == 1 and _is_one(a) else a.sum(-1)


def _gather_identity(e: Expr) -> bool:
  if e.args[1].value is None:
    return False
  indices = _index_values(e)
  return indices.size == e.args[0].size and bool(np.array_equal(indices.reshape(-1), np.arange(indices.size)))


SIMPLIFY_PATTERNS: tuple[Pattern, ...] = (
  *(Pattern(op, _is_zero, _zero_unary) for op in (ExprOp.MUL, ExprOp.MATMUL)),
  Pattern(None, _all_args_const, _constant_fold),
  *(Pattern(op, lambda e: not _all_args_const(e), _arith) for op in (ExprOp.ADD, ExprOp.SUB, ExprOp.MUL, ExprOp.DIV, ExprOp.NEG, ExprOp.POW)),
  Pattern(ExprOp.RESHAPE, lambda e: e.args[0].shape == e.shape and not e.attrs.get("lowering_identity"), _reshape_identity),
  Pattern(ExprOp.RESHAPE, lambda e: e.args[0].op == ExprOp.RESHAPE and not e.attrs.get("lowering_identity"), _reshape_of_reshape),
  Pattern(ExprOp.PACK, lambda e: e.args[0].op == ExprOp.VALUES, _round_trip),
  Pattern(ExprOp.VALUES, lambda e: e.args[0].op == ExprOp.PACK, _round_trip),
  Pattern(ExprOp.TRANSPOSE, lambda e: e.attrs["axes"] == tuple(range(len(e.attrs["axes"]))), _transpose_identity),
  Pattern(ExprOp.MATMUL, _matmul_of_transpose_and_vector, _matmul_transpose_fold),
  Pattern(ExprOp.MATMUL, _matmul_ones_vector, _matmul_ones),
  Pattern(ExprOp.REDUCE, _is_zero, _zero_unary),
  Pattern(ExprOp.GATHER, lambda e: _is_zero(e.args[0]) and e.attrs.get("fill_value", 0) == 0, _zero_unary),
  Pattern(ExprOp.GATHER, _gather_identity, lambda e: e.args[0].reshape(e.shape)),
  Pattern(ExprOp.SCATTER, _is_zero, _zero_unary),
  Pattern(ExprOp.STACK, _all_args_zero, _zero_unary),
  Pattern(ExprOp.CONCAT, _all_args_zero, _zero_unary),
  Pattern(ExprOp.SLICE, _slice_of_stack_full, _slice_of_stack),
  Pattern(ExprOp.SLICE, _slice_of_slice_step1, _slice_of_slice),
)
