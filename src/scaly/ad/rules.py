"""The elementwise table: each op's local partials, NumPy fold, program op and C spelling, read by both AD modes."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from ..ir.expr import (
  Expr,
  ExprOp,
  _full_like,
  _scatter_zero,
  _uniform,
  cast,
  equal,
  gather,
  not_equal,
  pack,
  scatter,
  segment_sum,
  values,
  where,
  zeros_like,
)
from ..ir.match import toposort
from ..ir.program import ProgramOp
from ..ir.support import project_entries, reduce_entries
from ..ir.types import TensorType, _uniform_value, dtypes, stored_indices, stored_slots


def scatter_weights(expr: Expr) -> tuple[Expr, Expr]:
  """Return the base and update weights for an ordered scatter derivative."""
  base, index, updates = expr.args
  mode = expr.attrs["mode"]
  axis = expr.attrs.get("axis")
  one = _uniform(1, (), dtype=expr.type.dtype)
  if expr.attrs["combine"] == "set":
    positions = Expr.const(np.arange(updates.size, dtype=np.int64).reshape(updates.shape) + 1, dtype=dtypes.int64)
    winners = scatter(_uniform(0, base.shape, dtype=dtypes.int64), index, positions, axis=axis, combine="set", mode=mode)
    update_weight = cast(equal(gather(winners, index, axis=axis, mode=mode).reshape(updates.shape), positions), expr.type.dtype).reshape(
      updates.shape
    )
    base_weight = cast(equal(winners, _uniform(0, (), dtype=dtypes.int64)), expr.type.dtype)
    return base_weight, update_weight
  base_mask = cast(equal(base, expr), expr.type.dtype)
  update_mask = cast(equal(updates, gather(expr, index, axis=axis, mode=mode).reshape(updates.shape)), expr.type.dtype)
  count = scatter(base_mask, index, update_mask, axis=axis, mode=mode)
  denominator = where(equal(count, _uniform(0, (), dtype=expr.type.dtype)), one, count)
  base_weight = base_mask / denominator
  update_weight = update_mask / gather(denominator, index, axis=axis, mode=mode, fill_value=1).reshape(updates.shape)
  return base_weight, update_weight


@dataclass(frozen=True, slots=True)
class Mask:
  """A partial selected by ``condition``, optionally scaled by ``weight``, and zero elsewhere.

  A product with a mask is a select of the product, so the branch not chosen contributes an exact
  zero even where it, or its derivative, is NaN or infinite.
  """

  condition: Expr
  weight: Expr | None = None


type Local = Expr | int | tuple[Expr | int, Expr] | Mask
type Partial = Callable[[Expr], Local]


@dataclass(frozen=True, slots=True)
class Elementwise:
  """One row of the elementwise table.

  ``partials[i]`` builds the partial of a node with respect to operand ``i``, and is called only
  when that operand is active. A partial of ``1`` or ``-1`` passes the tangent through or negates
  it. A pair ``(numerator, denominator)`` is a quotient: the tangent is multiplied by the numerator
  before the division, so a finite product does not overflow or underflow through the partial. A
  ``Mask`` selects. An operand that is not floating is never active.
  ``partials`` is ``None`` for an op without a derivative. ``jvp`` replaces the sum of partials
  times tangents with a prescribed form, more stable or cheaper; it receives the tangents aligned
  with the output.
  ``c`` is the C spelling, a libm function, an operator or a template over the operands ``{0}``,
  ``{1}``, ``{2}`` and the result's C type ``{type}``, and ``c_integer`` a different spelling for
  integer operands. ``expensive`` marks a libm call that fusion must not duplicate.
  """

  program: ProgramOp
  numpy: Callable[..., np.ndarray | np.generic]
  c: str
  partials: tuple[Partial, ...] | None = None
  jvp: Callable[[Expr, Sequence[Expr | None]], Expr] | None = None
  c_integer: str | None = None
  expensive: bool = False


def zero_partial(e: Expr) -> int:
  """A structurally zero partial, shared by the derivative and sparsity traversals."""
  return 0


def _const(value: float, like: Expr) -> Expr:
  return Expr.const(value, dtype=like.type.dtype)


def _zero(like: Expr) -> Expr:
  return zeros_like(like) if like.type.pattern is not None else _const(0, like)


def _sqrt_one_minus_square(e: Expr) -> Expr:
  return (_const(1, e) - e.args[0] ** _const(2, e)).sqrt()


def _atan2_denominator(e: Expr) -> Expr:
  y, x = e.args
  return x * x + y * y


def _mul_jvp(e: Expr, tangents: Sequence[Expr | None]) -> Expr:
  if any(t is not None and _mask_of(t) is not None for t in tangents):
    return _tangent_sum(e, tangents)
  (x, y), (dx, dy) = e.args, tangents
  if x is y:
    assert dx is not None
    return _seed_axis(_const(2, e) * x) * dx
  left = None if dx is None else dx * _seed_axis(y, e)
  right = None if dy is None else _seed_axis(x, e) * dy
  if left is None:
    assert right is not None
    return right
  return left if right is None else left + right


def _div_jvp(e: Expr, tangents: Sequence[Expr | None]) -> Expr:
  dx, db = tangents
  quotient = _seed_axis(e)
  if any(t is not None and _mask_of(t) is not None for t in tangents):
    numerator = dx
    if db is not None:
      term = _masked(db, lambda t: -(quotient * t))
      numerator = term if dx is None else accumulate(dx, term)
    assert numerator is not None
    return _masked(numerator, lambda t: t / _seed_axis(e.args[1], e))
  numerator = dx if db is None else -(quotient * db) if dx is None else dx - quotient * db
  assert numerator is not None
  return numerator / _seed_axis(e.args[1], e)


def _inactive(e: Expr) -> Local:
  raise AssertionError("a bool condition is never active")


def _cast_jvp(e: Expr, tangents: Sequence[Expr | None]) -> Expr:
  assert tangents[0] is not None
  return _masked(tangents[0], lambda t: cast(t, e.type.dtype))


def _select_jvp(e: Expr, tangents: Sequence[Expr | None]) -> Expr:
  _, dx, dy = tangents
  zero = _const(0, e)
  condition = _seed_axis(e.args[0], e)
  result = where(condition, zero if dx is None else dx, zero if dy is None else dy)
  if any(t is not None and t.shape != result.shape for t in (dx, dy)):
    ones = _full_like(1, result)
    dx = None if dx is None else _masked(dx, lambda t: t * ones)
    dy = None if dy is None else _masked(dy, lambda t: t * ones)
    result = where(condition, zero if dx is None else dx, zero if dy is None else dy)
  masks = [None if t is None else cotangent_mask(t) for t in (dx, dy)]
  if any(mask is not None for mask in masks):
    branch_masks = [Expr.const(t is not None, dtype=condition.type.dtype) if mask is None else mask for t, mask in zip((dx, dy), masks, strict=True)]
    result = where(where(condition, *branch_masks), result, zeros_like(result))
  return result


def _extremum_partial(e: Expr, position: int) -> Mask:
  x, y = e.args[position], e.args[1 - position]
  chosen = x >= y if e.op == ExprOp.MAXIMUM else x <= y
  return Mask(chosen, where(equal(x, y), _const(0.5, e), _const(1, e)))


def reduction_partial(e: Expr) -> Mask:
  """Equal shares among the extrema of a dense operand."""
  x = e.args[0]
  shape = tuple(1 if i in e.attrs["axes"] else n for i, n in enumerate(x.shape))
  chosen = equal(x, e.reshape(shape))
  count = cast(chosen, e.type.dtype).sum(e.attrs["axes"], keepdims=True)
  return Mask(chosen, _const(1, e) / count)


def _stored_extremum(e: Expr) -> tuple[np.ndarray, Expr, Expr]:
  """``reduction_partial`` over a sparse operand's stored entries, with each entry's slot in the result's storage.

  Absent entries are tied zeros: each group counts its absent entries where its extremum is zero, without visiting them.
  """
  x, axes = e.args[0], e.attrs["axes"]
  slots = stored_slots(e.type, reduce_entries(stored_indices(x.type), x.shape, axes)).reshape(x.type.storage_shape)
  extremum = values(e).ravel()
  chosen = equal(values(x), gather(extremum, slots))
  count = segment_sum(cast(chosen, e.type.dtype).ravel(), slots.ravel(), extremum.size)
  absent = math.prod(x.shape[axis] for axis in axes) - np.bincount(slots.ravel(), minlength=extremum.size)
  if absent.any():
    count = count + where(equal(extremum, 0), Expr.const(absent.astype(e.type.dtype.numpy()), dtype=e.type.dtype), _const(0, e))
  return slots, chosen, _const(1, e) / gather(count, slots)


def stored_extremum_tangent(e: Expr, seed: Expr, nseed: int) -> Expr:
  """The tangent of a max or min over a sparse operand, from the stored entries of the operand's tangent."""
  x = e.args[0]
  slots, chosen, weight = _stored_extremum(e)
  stored = _sample_stored(seed, TensorType((nseed, *x.shape), x.type.dtype, pattern=x.type.pattern))
  contribution = times_partial(Mask(chosen.reshape((1, *slots.shape)), weight.reshape((1, *slots.shape))), stored).reshape((nseed, slots.size))
  tangent = _scatter_zero(contribution, slots.ravel(), (nseed, e.type.storage_size), axis=1).reshape((nseed, *e.type.storage_shape))
  return tangent if e.type.pattern is None else pack(tangent, e.type.pattern, shape=(nseed, *e.shape))


def stored_extremum_cotangent(e: Expr, cot: Expr) -> Expr:
  """The cotangent of a sparse operand of a max or min, on the operand's stored entries."""
  x = e.args[0]
  assert x.type.pattern is not None
  slots, chosen, weight = _stored_extremum(e)
  seed = move_mask(_sample_stored(cot, e.type), lambda c: gather(c.ravel(), slots))
  return pack(times_partial(Mask(chosen, weight), seed), x.type.pattern, shape=x.shape)


def times_partial(local: Mask, seed: Expr) -> Expr:
  """Apply a masked partial while preserving an outer mask on the seed."""
  return _masked(seed, lambda inner: _times_partial(local, inner))


# NumPy has no erf; frompyfunc keeps constant folding vectorized without adding SciPy.
def _erf(x: np.ndarray) -> np.ndarray:
  return np.asarray(np.frompyfunc(math.erf, 1, 1)(x), dtype=np.float64)


ELEMENTWISE: dict[ExprOp, Elementwise] = {
  ExprOp.NEG: Elementwise(ProgramOp.NEG, np.negative, "-", (lambda e: -1,)),
  ExprOp.SIN: Elementwise(ProgramOp.SIN, np.sin, "sin", (lambda e: e.args[0].cos(),), expensive=True),
  ExprOp.COS: Elementwise(ProgramOp.COS, np.cos, "cos", (lambda e: -e.args[0].sin(),), expensive=True),
  ExprOp.TAN: Elementwise(ProgramOp.TAN, np.tan, "tan", (lambda e: (1, e.args[0].cos() ** _const(2, e)),), expensive=True),
  ExprOp.ASIN: Elementwise(ProgramOp.ASIN, np.arcsin, "asin", (lambda e: (1, _sqrt_one_minus_square(e)),), expensive=True),
  ExprOp.ACOS: Elementwise(ProgramOp.ACOS, np.arccos, "acos", (lambda e: (-1, _sqrt_one_minus_square(e)),), expensive=True),
  ExprOp.ATAN: Elementwise(ProgramOp.ATAN, np.arctan, "atan", (lambda e: (1, _const(1, e) + e.args[0] ** _const(2, e)),), expensive=True),
  ExprOp.SINH: Elementwise(ProgramOp.SINH, np.sinh, "sinh", (lambda e: e.args[0].cosh(),), expensive=True),
  ExprOp.COSH: Elementwise(ProgramOp.COSH, np.cosh, "cosh", (lambda e: e.args[0].sinh(),), expensive=True),
  ExprOp.TANH: Elementwise(ProgramOp.TANH, np.tanh, "tanh", (lambda e: _const(1, e) - e * e,), expensive=True),
  ExprOp.ERF: Elementwise(
    ProgramOp.ERF, _erf, "erf", (lambda e: _const(2 / math.sqrt(math.pi), e) * (-(e.args[0] ** _const(2, e))).exp(),), expensive=True
  ),
  ExprOp.EXP: Elementwise(ProgramOp.EXP, np.exp, "exp", (lambda e: e,), expensive=True),
  ExprOp.LOG: Elementwise(ProgramOp.LOG, np.log, "log", (lambda e: (1, e.args[0]),), expensive=True),
  ExprOp.SQRT: Elementwise(ProgramOp.SQRT, np.sqrt, "sqrt", (lambda e: _const(0.5, e) / e,), expensive=True),
  ExprOp.ABS: Elementwise(
    ProgramOp.ABS,
    np.abs,
    "fabs",
    (lambda e: Mask(not_equal(e.args[0], 0), where(e.args[0] > 0, _const(1, e), where(e.args[0] < 0, _const(-1, e), e.args[0]))),),
    c_integer="(({type})({0} < 0 ? 0 - (uint64_t)({0}) : (uint64_t)({0})))",
  ),
  ExprOp.FLOOR: Elementwise(ProgramOp.FLOOR, np.floor, "floor", (zero_partial,)),
  ExprOp.CEIL: Elementwise(ProgramOp.CEIL, np.ceil, "ceil", (zero_partial,)),
  ExprOp.ADD: Elementwise(ProgramOp.ADD, np.add, "+", (lambda e: 1, lambda e: 1)),
  ExprOp.SUB: Elementwise(ProgramOp.SUB, np.subtract, "-", (lambda e: 1, lambda e: -1)),
  ExprOp.MUL: Elementwise(ProgramOp.MUL, np.multiply, "*", (lambda e: e.args[1], lambda e: e.args[0]), _mul_jvp),
  ExprOp.DIV: Elementwise(ProgramOp.DIV, np.divide, "/", (lambda e: (1, e.args[1]), lambda e: (-e, e.args[1])), _div_jvp),
  ExprOp.POW: Elementwise(
    ProgramOp.POW,
    np.power,
    "pow",
    (lambda e: e.args[1] * e.args[0] ** (e.args[1] - _const(1, e)), lambda e: e * e.args[0].log()),
    expensive=True,
  ),
  ExprOp.ATAN2: Elementwise(
    ProgramOp.ATAN2,
    np.arctan2,
    "atan2",
    (lambda e: (e.args[1], _atan2_denominator(e)), lambda e: (-e.args[0], _atan2_denominator(e))),
    expensive=True,
  ),
  ExprOp.MINIMUM: Elementwise(
    ProgramOp.MINIMUM,
    np.minimum,
    "scaly_minimum",
    (lambda e: _extremum_partial(e, 0), lambda e: _extremum_partial(e, 1)),
    c_integer="({0} < {1} ? {0} : {1})",
  ),
  ExprOp.MAXIMUM: Elementwise(
    ProgramOp.MAXIMUM,
    np.maximum,
    "scaly_maximum",
    (lambda e: _extremum_partial(e, 0), lambda e: _extremum_partial(e, 1)),
    c_integer="({0} > {1} ? {0} : {1})",
  ),
  ExprOp.LT: Elementwise(ProgramOp.LT, np.less, "<"),
  ExprOp.LE: Elementwise(ProgramOp.LE, np.less_equal, "<="),
  ExprOp.EQ: Elementwise(ProgramOp.EQ, np.equal, "=="),
  ExprOp.NE: Elementwise(ProgramOp.NE, np.not_equal, "!="),
  ExprOp.AND: Elementwise(ProgramOp.AND, np.logical_and, "&&"),
  ExprOp.OR: Elementwise(ProgramOp.OR, np.logical_or, "||"),
  ExprOp.NOT: Elementwise(ProgramOp.NOT, np.logical_not, "!"),
  # isfinite may return any nonzero int; a bool holds 0 or 1.
  ExprOp.ISFINITE: Elementwise(ProgramOp.ISFINITE, np.isfinite, "(isfinite({0}) != 0)"),
  ExprOp.SELECT: Elementwise(
    ProgramOp.SELECT,
    np.where,
    "({0} ? {1} : {2})",
    (_inactive, lambda e: Mask(e.args[0]), lambda e: Mask(~e.args[0])),
    _select_jvp,
    # Integer literals are C ints: the cast keeps a select between two of them in its own width.
    c_integer="(({type})({0} ? {1} : {2}))",
  ),
  # Constant folding converts to the node's dtype, so the fold itself is the identity.
  ExprOp.CAST: Elementwise(ProgramOp.CAST, lambda x: x, "(({type})({0}))", (lambda e: 1,), _cast_jvp),
  # NumPy's floor semantics, which C's / and % do not have; codegen/c.py defines the helpers.
  ExprOp.FLOORDIV: Elementwise(ProgramOp.FLOORDIV, np.floor_divide, "(({type})scaly_floordiv({0}, {1}))"),
  ExprOp.MOD: Elementwise(ProgramOp.FLOORMOD, np.remainder, "(({type})scaly_floormod({0}, {1}))"),
}


def tangent(expr: Expr, tangents: Sequence[Expr | None], nseed: int) -> Expr:
  """The tangent of an elementwise ``expr``, shaped ``(nseed, ...)``, from its operands' tangents.

  Each tangent is ``(nseed, *operand.shape)``, or ``None`` for an inactive operand, whose partial
  is never built.
  """
  if expr.type.pattern is not None:
    compact = _compact_elementwise(expr)
    seed_type = TensorType((nseed, *expr.shape), expr.type.dtype, pattern=expr.type.pattern)
    seeds = [
      None if t is None else _sample_stored(_broadcast_tangent(t, arg, expr, nseed), seed_type) for arg, t in zip(expr.args, tangents, strict=True)
    ]
    return pack(tangent(compact, seeds, nseed), expr.type.pattern, shape=seed_type.shape)
  row = ELEMENTWISE[expr.op]
  aligned = [None if t is None else _broadcast_tangent(t, arg, expr, nseed) for arg, t in zip(expr.args, tangents, strict=True)]
  return row.jvp(expr, aligned) if row.jvp is not None else _tangent_sum(expr, aligned)


def _tangent_sum(expr: Expr, aligned: Sequence[Expr | None]) -> Expr:
  partials = ELEMENTWISE[expr.op].partials
  assert partials is not None
  total: Expr | None = None
  for partial, dx in zip(partials, aligned, strict=True):
    if dx is None:
      continue
    local = partial(expr)
    if _mask_of(dx) is not None:
      term = _masked(dx, lambda inner: _times_partial(local, inner, lambda partial: _seed_axis(partial, expr)))
      total = term if total is None else accumulate(total, term)
      continue
    negate = isinstance(local, int) and local < 0
    term = dx if negate else _times_partial(local, dx, lambda partial: _seed_axis(partial, expr))
    total = (-term if negate else term) if total is None else total - term if negate else accumulate(total, term)
  assert total is not None
  return total


def cotangent(expr: Expr, cot: Expr, position: int) -> Expr:
  """The cotangent of operand ``position`` of an elementwise ``expr``: ``cot`` times the partial,
  summed over the axes the operand was broadcast along."""
  if expr.type.pattern is not None:
    compact = _compact_elementwise(expr)
    partials = ELEMENTWISE[expr.op].partials
    assert partials is not None
    local = partials[position](compact)
    contribution = _masked(_sample_stored(cot, expr.type), lambda t: _times_partial(local, t))
    operand = expr.args[position]
    projected = project_entries(stored_indices(expr.type), operand.shape, expr.shape)

    def transpose(c: Expr) -> tuple[Expr]:
      if operand.type.pattern is None:
        return (_scatter_zero(c, projected, operand.shape),)
      slots = stored_slots(operand.type, projected)
      keep = slots >= 0
      result = _scatter_zero(gather(c, np.flatnonzero(keep)), slots[keep], operand.type.storage_shape)
      return (pack(result, operand.type.pattern, shape=operand.shape),)

    (result,) = carry_mask(contribution, transpose)
    assert result is not None
    return _masked(result, lambda inner: cast(inner, operand.type.dtype))
  partials = ELEMENTWISE[expr.op].partials
  assert partials is not None
  local = partials[position](expr)
  # A cotangent a select masked keeps its mask outside the product, so a NaN or infinite partial
  # where the select did not choose this value stays out: where(c, t * partial, 0).
  product = _masked(cot, lambda inner: _times_partial(local, inner))
  arg = expr.args[position]
  (summed,) = carry_mask(product, lambda c: (_unbroadcast(c, arg.shape, expr.shape),))
  assert summed is not None
  return _masked(summed, lambda inner: cast(inner, arg.type.dtype))


def carry_mask(cot: Expr, transpose: Callable[[Expr], tuple[Expr | None, ...]]) -> tuple[Expr | None, ...]:
  """``transpose(cot)`` for a linear map with nonnegative weights, such as a sum, a slice or a
  reshape, each result masked where no entry the mask on ``cot`` keeps reaches it."""
  results = transpose(cot)
  mask = _mask_of(cot)
  if mask is None:
    return results
  ones = _full_like(1, cot) if cot.type.pattern is not None else Expr.const(np.ones(cot.shape, dtype=cot.type.dtype.numpy()), dtype=cot.type.dtype)
  weights = transpose(_masked(cot, lambda inner: ones))
  return tuple(
    r if r is None or w is None or r.op == ExprOp.CONST or _mask_of(r) is not None else where(cast(w, dtypes.bool_), r, _zero(r))
    for r, w in zip(results, weights, strict=True)
  )


def accumulate(total: Expr, cot: Expr) -> Expr:
  """Two cotangents of one node summed, under the union of their masks when both have one."""
  a, b = _mask_of(total), _mask_of(cot)
  if a is None or b is None:
    return total + cot
  if a[0] is b[0]:
    return where(a[0], accumulate(a[1], b[1]), _zero(total))
  a_condition, b_condition = cotangent_mask(total), cotangent_mask(cot)
  assert a_condition is not None and b_condition is not None
  if total.type.pattern is not None:
    combined = pack(_sample_stored(a_condition, total.type) | _sample_stored(b_condition, total.type), total.type.pattern, shape=total.shape)
    return where(combined, total + cot, zeros_like(total))
  return where(a_condition | b_condition, total + cot, _const(0, total))


def _accumulate_broadcast(total: Expr, cot: Expr) -> Expr:
  """Accumulate a loop cotangent at one address when its pointwise expression is zero everywhere else."""
  if cot.type.pattern is not None or cot.size <= 1:
    return total + cot

  zero_preserving = {ExprOp.ADD, ExprOp.SELECT}

  def operands(node: Expr) -> tuple[Expr, ...]:
    # Addition, selection and boolean ops cannot turn the sign of a scatter's zero into a nonzero value.
    pointwise = node.op in zero_preserving or (node.type.dtype.is_bool and node.op in ELEMENTWISE)
    return node.args if node.size > 1 and pointwise else ()

  address = None
  scalars: dict[Expr, Expr] = {}
  zero_elsewhere: set[Expr] = set()
  for node in toposort((cot,), operands):
    if node.type.pattern is not None:
      return total + cot
    if args := operands(node):
      scalars[node] = Expr(
        node.op, tuple(scalars[a] for a in args), TensorType((), node.type.dtype, node.type.diff), attrs=dict(node.attrs), lowering=node.lowering
      )
      # Only the value operands determine whether a select is zero away from the address.
      if node.op in zero_preserving and all(a in zero_elsewhere for a in args[-2:]):
        zero_elsewhere.add(node)
    elif node.op == ExprOp.SCATTER and node.shape == cot.shape and node.attrs["combine"] == "add":
      base, index, update = node.args
      initial = None if base.value is None else _uniform_value(base.value)
      if update.size != 1 or index.value is not None or initial is None or initial != 0 or np.signbit(initial):
        return total + cot
      location = (index, node.attrs["mode"])
      if address is not None and address != location:
        return total + cot
      address = location
      scalars[node] = update.reshape(())
      zero_elsewhere.add(node)
    elif node.value is not None and (constant := _uniform_value(node.value)) is not None:
      scalars[node] = Expr.const(constant, dtype=node.type.dtype)
      if constant == 0 and not np.signbit(constant):
        zero_elsewhere.add(node)
    elif node.size == 1:
      scalars[node] = node.reshape(())
    else:
      return total + cot
  if address is None or cot not in zero_elsewhere:
    return total + cot
  index, mode = address
  return scatter(total, index, scalars[cot], mode=mode)


# A flag is a top-level where(c, inner, 0), also recognised under PACK or with its branches reversed.
# Activity comes from c, never from the numerical value of a tangent or cotangent.
# Elementwise partials, movements, calls, maps and forward carried loops carry it. Reverse dense matrix products drop it;
# COND, custom derivative rules, externs and solver calls have no flag protocol.
# Sampled sparse products take it as an explicit condition on each operand, guarding every multiply.
# A sum with an unflagged active term has no flag; _accumulate skips proven-zero terms instead.
def _mask_of(cot: Expr) -> tuple[Expr, Expr] | None:
  """The chosen condition and inner value of a select with a constant zero branch."""
  if cot.op == ExprOp.PACK:
    mask = _mask_of(cot.args[0])
    if mask is None:
      return None
    assert cot.type.pattern is not None
    condition = mask[0] | Expr.const(np.zeros(cot.type.storage_shape, dtype=bool), dtype=mask[0].type.dtype)
    return pack(condition, cot.type.pattern, shape=cot.shape), pack(mask[1], cot.type.pattern, shape=cot.shape)
  if cot.op != ExprOp.SELECT:
    return None
  condition, x, y = cot.args
  for inner, other in ((x, y), (y, x)):
    zero = other.args[0] if other.op == ExprOp.PACK else other
    if zero.op == ExprOp.CONST and zero.value is not None and not np.any(zero.value) and inner.shape == cot.shape:
      if inner is y:
        if condition.type.pattern is None:
          condition = ~condition
        else:
          inverse = ~_sample_stored(condition, cot.type)
          condition = inverse if cot.type.pattern is None else pack(inverse, cot.type.pattern, shape=cot.shape)
      return condition, inner
  return None


def cotangent_mask(cot: Expr) -> Expr | None:
  """The conjunction of the select conditions enclosing a cotangent, independent of its value."""
  condition: Expr | None = None
  output = cot.type
  while (mask := _mask_of(cot)) is not None:
    if condition is None:
      condition = mask[0]
    elif output.pattern is None:
      condition = condition & mask[0]
    else:
      condition = pack(_sample_stored(condition, output) & _sample_stored(mask[0], output), output.pattern, shape=output.shape)
    cot = mask[1]
  return condition


def operand_mask(value: Expr) -> Expr | None:
  """The select conditions enclosing ``value``, with its shape and pattern."""
  condition = cotangent_mask(value)
  if condition is None or (condition.shape == value.shape and condition.type.pattern is value.type.pattern):
    return condition
  sampled = _sample_stored(condition, value.type)
  return sampled if value.type.pattern is None else pack(sampled, value.type.pattern, shape=value.shape)


def activity(tangent: Expr) -> Expr:
  """Zero or one from select conditions and structural zeros, independent of tangent values."""
  compact = values(tangent)
  if compact.op == ExprOp.CONST and compact.value is not None and not np.any(compact.value):
    return zeros_like(tangent)
  return _masked(tangent, lambda inner: _full_like(1, tangent))


def move_mask(tangent: Expr, transform: Callable[[Expr], Expr]) -> Expr:
  """Apply a linear movement and keep the select conditions on its result."""
  (result,) = carry_mask(tangent, lambda t: (transform(t),))
  assert result is not None
  return result


def carry_masks(
  tangents: Sequence[Expr], transform: Callable[[Sequence[Expr]], Expr], weights: Callable[[Sequence[Expr]], Expr] | None = None
) -> Expr:
  """Keep the union of selected activity through a linear combination of tangents."""
  result = transform(tangents)
  if not any(_mask_of(t) is not None for t in tangents):
    return result
  combined = (transform if weights is None else weights)([activity(t) for t in tangents])
  return where(cast(combined, dtypes.bool_), result, _zero(result))


def _masked(cot: Expr, product: Callable[[Expr], Expr]) -> Expr:
  mask = _mask_of(cot)
  if mask is None:
    return product(cot)
  inner = _masked(mask[1], product)
  return where(mask[0], inner, _zero(inner))


def _compact_elementwise(expr: Expr) -> Expr:
  return Expr(
    expr.op,
    tuple(_sample_stored(arg, expr.type) for arg in expr.args),
    TensorType(expr.type.storage_shape, expr.type.dtype, expr.type.diff),
    lowering=expr.lowering,
  )


def _sample_stored(expr: Expr, output: TensorType) -> Expr:
  return move_mask(expr, lambda e: _sample_stored_unmasked(e, output))


def _sample_stored_unmasked(expr: Expr, output: TensorType) -> Expr:
  if expr.shape == output.shape and expr.type.pattern is output.pattern:
    return values(expr)
  logical = project_entries(stored_indices(output), expr.shape, output.shape)
  if expr.type.pattern is None:
    return gather(expr, logical).reshape(output.storage_shape)
  slots = stored_slots(expr.type, logical)
  keep = slots >= 0
  sampled = gather(values(expr), slots[keep])
  return _scatter_zero(sampled, np.flatnonzero(keep), output.storage_shape)


def _times_partial(local: Local, t: Expr, align: Callable[[Expr], Expr] | None = None) -> Expr:
  """``t`` times a partial. Forward mode passes ``align`` to put the partial on the seed axis."""
  if isinstance(local, Mask):
    condition = local.condition if align is None else align(local.condition)
    weight = local.weight if align is None or local.weight is None else align(local.weight)
    product = t if weight is None else t * weight
    shape = np.broadcast_shapes(condition.shape, product.shape)
    if product.shape != shape:
      product = product * _uniform(1, shape, dtype=t.type.dtype)
    return where(condition, product, _const(0, t))
  if isinstance(local, tuple):
    numerator, denominator = local
    return _times_partial(numerator, t, align) / (denominator if align is None else align(denominator))
  if isinstance(local, int):
    return -t if local < 0 else t if local else _uniform(0, t.shape, dtype=t.type.dtype)
  return t * local if align is None else align(local) * t


def _seed_axis(expr: Expr, output: Expr | None = None) -> Expr:
  missing = 0 if output is None else len(output.shape) - len(expr.shape)
  return expr.reshape((1, *(1,) * missing, *expr.shape))


def _broadcast_tangent(tangent: Expr, operand: Expr, output: Expr, nseed: int) -> Expr:
  missing = len(output.shape) - len(operand.shape)
  if not missing:
    return tangent

  def reshape(t: Expr) -> Expr:
    compact = values(t).reshape((nseed, *(1,) * missing, *operand.type.storage_shape))
    return compact if t.type.pattern is None else pack(compact, t.type.pattern, shape=(nseed, *(1,) * missing, *operand.shape))

  return move_mask(tangent, reshape)


def _unbroadcast(cot: Expr, in_shape: tuple[int, ...], out_shape: tuple[int, ...]) -> Expr:
  if in_shape == out_shape:
    return cot
  padded = (1,) * (len(out_shape) - len(in_shape)) + in_shape
  axes = tuple(
    i for i, (small, large) in enumerate(zip(padded, out_shape, strict=True)) if i < len(out_shape) - len(in_shape) or small == 1 and large != 1
  )
  return cot.sum(axes).reshape(in_shape)
