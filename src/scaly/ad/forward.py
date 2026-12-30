"""Forward-mode AD through one iterative traversal with a leading seed axis."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..ir.expr import (
  Expr,
  ExprOp,
  is_map,
  _full_like,
  _index_values,
  _scatter_zero,
  _uniform,
  broadcast_to,
  callees_of,
  concat,
  from_dense,
  gather,
  invocation_key,
  matmul,
  pack,
  matmul_conditions,
  scatter,
  stack,
  to_dense,
  values,
)
from ..ir.types import CanonicalPattern, TensorType, stored_indices
from ..passes.expr import simplify_cse_fixpoint
from .calls import _call_jvp_many, _cond_jvp_many, _is_zero_const, _loop_jvp_many, _vmap_jvp_outputs, forward_call, read_args
from .rules import (
  ELEMENTWISE,
  Mask,
  _mask_of,
  _masked,
  carry_masks,
  operand_mask,
  move_mask,
  scatter_weights,
  reduction_partial,
  stored_extremum_tangent,
  times_partial,
  tangent as _elementwise_tangent,
)
from .sparsity import _prunable_support, _wrt_input


def jvp(expr: Expr, wrt: Expr, seed: Expr) -> Expr:
  """Forward-mode derivative: ``J(expr, wrt) @ seed``, with ``seed`` shaped like ``wrt``.

  ``wrt`` must be an independent input from ``sc.sym`` or a Function declaration.
  """
  if seed.shape != wrt.shape:
    raise ValueError(f"JVP expects seed shape {wrt.shape}, got {seed.shape}")
  if seed.type.pattern is not wrt.type.pattern:
    if seed.type.pattern is not None or wrt.type.pattern is None:
      raise ValueError("JVP seeds must have the primal's stored pattern")
    stored: CanonicalPattern = wrt.type.pattern
    seed = move_mask(seed, lambda s: from_dense(s, stored))
  tangent = jvp_many(expr, wrt, _reshape_tangent(seed, wrt, 1))
  if (pattern := expr.type.pattern) is not None:
    return move_mask(tangent, lambda t: pack(values(t).reshape(expr.type.storage_shape), pattern, shape=expr.shape))
  if tangent.op == ExprOp.CONST:
    assert tangent.value is not None
    return Expr.const(tangent.value.reshape(expr.shape), dtype=tangent.type.dtype, lowering=tangent.lowering)
  return move_mask(tangent, lambda t: t.reshape(expr.shape))


def jvp_many(expr: Expr, wrt: Expr, seeds: Expr) -> Expr:
  """Forward mode over seeds shaped ``(nseed, *wrt.shape)``, returning ``(nseed, *expr.shape)``.

  ``wrt`` must be an independent input from ``sc.sym`` or a Function declaration. One traversal
  shares primal work across all seeds. A missing derivative rule raises.
  """
  wrt = _wrt_input(wrt)
  if len(seeds.shape) < 1 or seeds.shape[1:] != wrt.shape:
    raise ValueError(f"multi-seed JVP expects seeds shape (nseed, *{wrt.shape}), got {seeds.shape}")
  if not wrt.type.dtype.is_floating or not expr.type.dtype.is_floating:
    raise TypeError("integer and boolean values have no tangent")
  if seeds.type.dtype != wrt.type.dtype:
    raise TypeError(f"JVP seeds must have primal dtype {wrt.type.dtype}, got {seeds.type.dtype}")
  if seeds.type.pattern is not wrt.type.pattern:
    if seeds.type.pattern is not None or wrt.type.pattern is None:
      raise ValueError("JVP seeds must have the primal's stored pattern")
    seeds = from_dense(seeds, wrt.type.pattern)
  seeds = simplify_cse_fixpoint(seeds)
  (ret,) = _pushforward((expr,), {wrt: seeds}, seeds.shape[0])
  assert ret is not None
  return ret


def _zero_tangent(expr: Expr, nseed: int) -> Expr:
  zero = _uniform(0, (nseed, *expr.type.storage_shape), dtype=expr.type.dtype, lowering=expr.lowering)
  return pack(zero, expr.type.pattern, shape=(nseed, *expr.shape)) if expr.type.pattern is not None else zero


def _reshape_tangent(tangent: Expr, primal: Expr, nseed: int) -> Expr:
  if (pattern := primal.type.pattern) is not None:
    return move_mask(tangent, lambda t: pack(values(t).reshape((nseed, *primal.type.storage_shape)), pattern, shape=(nseed, *primal.shape)))
  return move_mask(tangent, lambda t: t.reshape((nseed, *primal.shape)))


def _forward_graph(
  outputs: Sequence[Expr],
) -> tuple[dict[int, tuple[Expr, tuple[Expr, ...]]], dict[int, tuple[int, tuple[int, ...]]]]:
  """Read derivative dependencies and group the reachable selections of each map."""
  graph: dict[int, tuple[Expr, tuple[Expr, ...]]] = {}
  maps: dict[object, list[int]] = {}
  pending = list(outputs)
  while pending:
    result = pending.pop()
    if result.id in graph or not result.type.dtype.is_floating:
      continue
    mapped = is_map(result)
    expr = forward_call(result) if result.op == ExprOp.CALL or mapped else result
    args = read_args(expr)
    graph[result.id] = (expr, args)
    pending.extend(args)
    if mapped and len(expr.attrs["callee"].results) > 1:
      maps.setdefault(invocation_key(expr), []).append(result.id)

  shared = {}
  for siblings in maps.values():
    indices = tuple(sorted({graph[node][0].attrs["output"] for node in siblings}))
    if len(indices) > 1:
      args = tuple(dict.fromkeys(arg for node in siblings for arg in graph[node][1]))
      for node in siblings:
        graph[node] = (graph[node][0], args)
        shared[node] = (siblings[0], indices)
  return graph, shared


def _pushforward(outputs: Sequence[Expr], seeds: dict[Expr, Expr], nseed: int, callee: str = "<top-level>") -> tuple[Expr | None, ...]:
  """Keep floating zeros implicit internally; nonfloating outputs have no tangent."""
  graph, shared_maps = _forward_graph(outputs) if nseed else ({}, {})
  map_tangents: dict[int, dict[int, Expr]] = {}
  tangents: dict[int, Expr | None] = {}
  pending = [(out, False) for out in reversed(outputs)]
  while pending:
    result, visited = pending.pop()
    if result.id in tangents:
      continue
    expr, args = graph.get(result.id, (result, ()))
    if expr.type.dtype.is_floating and nseed and args and not visited:
      pending.append((result, True))
      pending.extend((arg, False) for arg in reversed(args) if arg.id not in tangents)
      continue
    if not expr.type.dtype.is_floating or not nseed or expr.op in {ExprOp.CONST, ExprOp.STOP_GRADIENT}:
      tangent = None
    elif expr.op == ExprOp.INPUT:
      tangent = seeds.get(expr)
    else:
      d = [tangents[arg.id] for arg in args]
      if all(t is None for t in d):
        tangent = None
      elif expr.op == ExprOp.PRINT:
        tangent = d[0]
      elif expr.op == ExprOp.EXTERN:
        raise NotImplementedError(f"active derivative through extern {expr.attrs['callee'].name!r} needs sc.custom_derivative on a wrapping Function")
      elif callees_of(expr):
        group, indices = shared_maps.get(result.id, (result.id, ()))
        if group in map_tangents:
          tangent = map_tangents[group].get(expr.attrs["output"])
        else:
          read = {arg.id for arg in args}
          call_tangents = [simplify_cse_fixpoint(t) if arg.id in read and (t := tangents[arg.id]) is not None else None for arg in expr.args]
          if indices:
            map_tangents[group] = _vmap_jvp_outputs(expr, indices, call_tangents, nseed, pushforward=_pushforward)
            tangent = map_tangents[group].get(expr.attrs["output"])
          else:
            rule = {ExprOp.CALL: _call_jvp_many, ExprOp.LOOP: _loop_jvp_many, ExprOp.COND: _cond_jvp_many}[expr.op]
            tangent = rule(expr, call_tangents, nseed, pushforward=_pushforward)
      elif expr.op in ELEMENTWISE:
        if ELEMENTWISE[expr.op].partials is None:
          raise NotImplementedError(f"JVP for nonsmooth op {expr.op!r} in callee {callee!r} is not implemented")
        tangent = _elementwise_tangent(expr, d, nseed)
      else:
        if expr.op == ExprOp.GATHER:
          args, d = args[:1], d[:1]
        elif expr.op == ExprOp.SCATTER:
          args, d = (args[0], args[2]), (d[0], d[2])
        elif expr.op == ExprOp.MATMUL:
          args, d = args[:2], d[:2]
        assert all(arg.type.dtype.is_floating for arg in args)
        d = [t if t is not None else _zero_tangent(arg, nseed) for arg, t in zip(args, d, strict=True)]
        if len(d) == 1:
          tangent = move_mask(d[0], lambda t: _pushforward_rule(expr, [t], nseed, callee))
        elif expr.op == ExprOp.MATMUL and any(_mask_of(t) is not None for t in d):
          weights = matmul(*(_coefficient_activity(arg) for arg in args), sampled=expr.attrs.get("sampled"), conditions=matmul_conditions(expr))
          tangent = carry_masks(
            d,
            lambda seeds: _pushforward_rule(expr, seeds, nseed, callee),
            lambda seeds: _pushforward_rule(weights, seeds, nseed, callee),
          )
        else:
          tangent = carry_masks(d, lambda seeds: _pushforward_rule(expr, seeds, nseed, callee))
        if expr.op in {
          ExprOp.REDUCE,
          ExprOp.RESHAPE,
          ExprOp.TRANSPOSE,
          ExprOp.SLICE,
          ExprOp.GATHER,
          ExprOp.SCATTER,
          ExprOp.STACK,
          ExprOp.CONCAT,
        } and all(t.op == ExprOp.CONST for t in d):
          tangent = simplify_cse_fixpoint(tangent)
      if tangent is not None and tangent.shape != (nseed, *expr.shape):
        tangent = _masked(tangent, lambda t: t * _uniform(1, (1, *expr.shape), dtype=expr.type.dtype))
      if tangent is not None and tangent.type.pattern is not expr.type.pattern:
        if expr.type.pattern is None:
          tangent = move_mask(tangent, to_dense)
        else:
          pattern = expr.type.pattern
          type_ = TensorType((nseed, *expr.shape), expr.type.dtype, pattern=pattern)
          tangent = move_mask(
            tangent, lambda t, pattern=pattern: pack(gather(t, stored_indices(type_)).reshape(type_.storage_shape), pattern, shape=type_.shape)
          )
    tangents[result.id] = None if tangent is not None and _prunable_support(tangent) == frozenset() else tangent
  return tuple(tangents[out.id] if tangents[out.id] is not None or not out.type.dtype.is_floating else _zero_tangent(out, nseed) for out in outputs)


def _both(a: Expr | None, b: Expr | None) -> Expr | None:
  if a is None or b is None:
    return b if a is None else a
  assert a.type.pattern is b.type.pattern
  return a & b if a.type.pattern is None else pack(values(a) & values(b), a.type.pattern, shape=a.shape)


def _coefficient_activity(arg: Expr) -> Expr:
  # A runtime coefficient that is zero can still change in a higher derivative.
  compact = simplify_cse_fixpoint(values(arg))
  if compact.op == ExprOp.CONST and compact.value is not None:
    nonzero = Expr.const((compact.value != 0).astype(arg.type.dtype.numpy()), dtype=arg.type.dtype)
    return nonzero if arg.type.pattern is None else pack(nonzero, arg.type.pattern, shape=arg.shape)
  return _full_like(1, arg)


def _pushforward_rule(expr: Expr, d: Sequence[Expr], nseed: int, callee: str) -> Expr:
  args = expr.args
  op = expr.op
  if op == ExprOp.PACK:
    assert expr.type.pattern is not None
    return pack(d[0], expr.type.pattern, shape=(nseed, *expr.shape))
  if op == ExprOp.VALUES:
    return values(d[0])
  if op == ExprOp.REDUCE:
    seed = d[0]
    if expr.attrs["kind"] != "add" and args[0].type.pattern is not None:
      return stored_extremum_tangent(expr, seed, nseed)
    if expr.attrs["kind"] != "add":
      local = reduction_partial(expr)
      assert local.weight is not None
      seed = times_partial(Mask(local.condition.reshape((1, *local.condition.shape)), local.weight.reshape((1, *local.weight.shape))), seed)
    tangent = seed.sum(tuple(axis + 1 for axis in expr.attrs["axes"]))
    return to_dense(tangent) if expr.type.pattern is None else from_dense(to_dense(tangent), expr.type.pattern)
  if op == ExprOp.RESHAPE:
    if args[0].type.pattern is not None:
      return d[0].reshape((nseed, *expr.shape))
    return _reshape_tangent(d[0], expr, nseed)
  if op == ExprOp.TRANSPOSE:
    return d[0].transpose((0, *(axis + 1 for axis in expr.attrs["axes"])))
  if op == ExprOp.SLICE:
    return d[0][(slice(None), *expr.attrs["index"])]
  if op == ExprOp.GATHER:
    if expr.args[1].value is None or expr.attrs.get("mode") == "fill":
      axis = expr.attrs.get("axis")
      source = d[0].reshape((nseed, args[0].size)) if axis is None else d[0]
      return gather(source, args[1], axis=1 if axis is None else axis + 1, mode=expr.attrs["mode"]).reshape((nseed, *expr.shape))
    indices = _index_values(expr).reshape(-1)
    if args[0].type.pattern is not None:
      source = stored_indices(args[0].type)
      reads = indices[stored_indices(expr.type)]
      slots = np.searchsorted(source, reads)
      valid = slots < len(source)
      valid[valid] &= source[slots[valid]] == reads[valid]
      slots = np.where(valid, slots, len(source))
      padded = concat((values(d[0]).reshape((nseed, len(source))), _uniform(0, (nseed, 1), dtype=expr.type.dtype, lowering=expr.lowering)), axis=1)
      full = (np.arange(nseed, dtype=np.int64)[:, None] * (len(source) + 1) + slots[None, :]).reshape(-1)
      return _reshape_tangent(gather(padded, full), expr, nseed)
    full = (np.arange(nseed, dtype=np.int64)[:, None] * args[0].size + indices[None, :]).reshape(-1)
    return gather(d[0], full).reshape((nseed, *expr.shape))
  if op == ExprOp.SCATTER:
    if expr.args[1].value is None or expr.attrs["mode"] == "fill" or expr.attrs["combine"] != "add":
      base, updates = d
      combine = expr.attrs["combine"]
      if combine in {"min", "max"}:
        base_weight, update_weight = scatter_weights(expr)
        base, updates = base * base_weight, updates * update_weight
      axis = expr.attrs.get("axis")
      if axis is None:
        base = base.reshape((nseed, expr.size))
        updates = updates.reshape((nseed, *args[1].shape))
      return scatter(
        base, args[1], updates, axis=1 if axis is None else axis + 1, mode=expr.attrs["mode"], combine="set" if combine == "set" else "add"
      ).reshape((nseed, *expr.shape))
    indices = _index_values(expr).reshape(-1)
    if args[2].type.pattern is not None:
      target = indices[stored_indices(args[2].type)]
      slots = np.searchsorted(stored_indices(expr.type), target) if expr.type.pattern is not None else target
      full = (np.arange(nseed, dtype=np.int64)[:, None] * expr.type.storage_size + slots[None, :]).reshape(-1)
      stored = _scatter_zero(values(d[1]).ravel(), full, (nseed * expr.type.storage_size,))
      scattered = _reshape_tangent(stored, expr, nseed)
      return scattered if d[0].support == frozenset() else d[0] + scattered
    full = (np.arange(nseed, dtype=np.int64)[:, None] * expr.size + indices[None, :]).reshape(-1)
    scattered = _scatter_zero(d[1].reshape((nseed * args[2].size,)), full, (nseed * expr.size,)).reshape((nseed, *expr.shape))
    return scattered if d[0].support == frozenset() else d[0] + scattered
  if op == ExprOp.STACK:
    return stack(d, axis=expr.attrs.get("axis", 0) + 1)
  if op == ExprOp.CONCAT:
    return concat(d, axis=expr.attrs.get("axis", 0) + 1)
  if op == ExprOp.MATMUL:
    sampled = expr.attrs.get("sampled")
    if sampled is None and len(expr.args) > 2:
      return _jvp_many_conditioned_matmul(expr, d, nseed)
    if sampled is not None:
      terms = []
      cx, cy = matmul_conditions(expr)
      if not _is_zero_const(d[0]):
        mask = operand_mask(d[0])
        terms.append(
          stack(matmul(d[0][i], args[1], sampled=sampled, conditions=(_both(cx, None if mask is None else mask[i]), cy)) for i in range(nseed))
        )
      if not _is_zero_const(d[1]):
        mask = operand_mask(d[1])
        terms.append(
          stack(matmul(args[0], d[1][i], sampled=sampled, conditions=(cx, _both(cy, None if mask is None else mask[i]))) for i in range(nseed))
        )
      return terms[0] if len(terms) == 1 else terms[0] + terms[1]
    if args[0] is args[1] and d[0] is d[1] and len(args[0].shape) == 1:
      return 2 * (d[0] @ args[0])
    if _is_zero_const(d[0]):
      return _jvp_many_matmul_right(args[0], args[1], d[1], nseed)
    if _is_zero_const(d[1]):
      return _jvp_many_matmul_left(args[0], args[1], d[0], nseed)
    return _jvp_many_matmul_left(args[0], args[1], d[0], nseed) + _jvp_many_matmul_right(args[0], args[1], d[1], nseed)
  raise NotImplementedError(f"JVP for op {op!r} in callee {callee!r} is not implemented")


def _jvp_many_conditioned_matmul(expr: Expr, d: Sequence[Expr], nseed: int) -> Expr:
  """The tangents of a dense product whose terms have conditions. Each tangent's own condition joins its operand's."""
  primal, conditions = expr.args[:2], matmul_conditions(expr)
  batch = max(len(x.shape) for x in primal)

  def seeded(value: Expr | None) -> Expr | None:
    return None if value is None else value.reshape((*(1,) * (batch - len(value.shape) + 1), *value.shape))

  terms = []
  for i, tangent in enumerate(d):
    if _is_zero_const(tangent):
      continue
    shape = (nseed, *(1,) * (batch - len(primal[i].shape)), *primal[i].shape)
    own, mask, other = seeded(conditions[i]), operand_mask(tangent), seeded(primal[1 - i])
    assert other is not None
    own = None if own is None else broadcast_to(own, shape)
    pair = [(tangent.reshape(shape), _both(own, None if mask is None else mask.reshape(shape))), (other, seeded(conditions[1 - i]))]
    (x, cx), (y, cy) = pair if i == 0 else reversed(pair)
    terms.append(matmul(x, y, conditions=(cx, cy)))
  return terms[0] if len(terms) == 1 else terms[0] + terms[1]


def _jvp_many_matmul_left(x: Expr, y: Expr, dx: Expr, nseed: int) -> Expr:
  unbatched = max(len(x.shape), len(y.shape)) <= 2
  if unbatched and x.type.pattern is not None:
    return to_dense((dx * y).sum(axis=2)) if len(y.shape) == 1 else stack(dx[i] @ y for i in range(nseed))
  if unbatched and y.type.pattern is not None:
    if len(x.shape) == 1:
      return dx @ y
    m, k = x.shape
    return (dx.reshape((nseed * m, k)) @ y).reshape((nseed, m, *y.shape[1:]))
  batch = max(len(x.shape) - 2, len(y.shape) - 2, 0)
  left = dx.reshape((nseed, *((1,) * (batch - len(x.shape[:-2]))), *((1, x.shape[0]) if len(x.shape) == 1 else x.shape)))
  right = y.reshape((*y.shape, 1)) if len(y.shape) == 1 else y
  return (left @ right).reshape((nseed, *(x @ y).shape))


def _jvp_many_matmul_right(x: Expr, y: Expr, dy: Expr, nseed: int) -> Expr:
  unbatched = max(len(x.shape), len(y.shape)) <= 2
  if unbatched and y.type.pattern is not None:
    return to_dense((x.reshape((1, x.size, 1)) * dy).sum(axis=1)) if len(x.shape) == 1 else stack(x @ dy[i] for i in range(nseed))
  if unbatched and x.type.pattern is not None:
    if len(y.shape) == 1:
      return (x @ dy.T).T
    k, n = y.shape
    product = x @ dy.transpose((1, 0, 2)).reshape((k, nseed * n))
    return product.reshape((x.shape[0], nseed, n)).transpose((1, 0, 2))
  batch = max(len(x.shape) - 2, len(y.shape) - 2, 0)
  left = x.reshape((1, *x.shape)) if len(x.shape) == 1 else x
  right = dy.reshape((nseed, *((1,) * (batch - len(y.shape[:-2]))), *y.shape, *((1,) if len(y.shape) == 1 else ())))
  return (left @ right).reshape((nseed, *(x @ y).shape))
