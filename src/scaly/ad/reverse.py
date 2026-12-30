"""Reverse-mode AD: ``vjp`` and the transpose rules of the structural ops."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from ..ir.expr import (
  _index_values,
  Expr,
  ExprOp,
  invocation_key,
  _uniform,
  callees_of,
  as_expr,
  cast,
  from_dense,
  gather,
  sparsify,
  matmul,
  scatter,
  matmul_conditions,
  pack,
  _scatter_zero,
  topo,
  to_dense,
  values,
  where,
  zeros_like,
)
from ..ir.support import slice_indices, support_indices
from ..ir.types import CanonicalPattern, dtypes, stored_indices
from .calls import _Pullback, _accumulate, _call_vjp, _cond_vjp, _loop_vjp, trajectory_over_limit
from .rules import (
  ELEMENTWISE,
  activity,
  operand_mask,
  _masked,
  carry_mask,
  move_mask,
  cotangent,
  _unbroadcast,
  reduction_partial,
  stored_extremum_cotangent,
  times_partial,
  zero_partial,
  scatter_weights,
)
from .sparsity import _depends_on, _prunable_support, _wrt_input


def vjp(outputs: Sequence[Expr], wrts: Sequence[Expr], cotangents: Sequence[Expr]) -> tuple[Expr, ...]:
  """Reverse-mode derivative: one adjoint per entry of ``wrts``, seeded by ``cotangents``.

  Each cotangent is shaped like its output. One sweep computes the derivative of a scalar with
  respect to every requested input at once, which is why gradients go through here.
  Every entry of ``wrts`` must be an independent input from ``sc.sym`` or a Function declaration.
  Results follow ``wrts`` order.
  """
  return _reverse(outputs, wrts, cotangents, vjp)


def sweep_vjp(outputs: Sequence[Expr], wrts: Sequence[Expr], cotangents: Sequence[Expr]) -> tuple[Expr, ...]:
  """``vjp`` for one reverse sweep of a Jacobian, whose dense products skip the terms that a condition leaves out.

  A sweep selects its rows with a condition, so it needs this to keep out the infinite partials of other rows.
  In an ordinary gradient the plain product is faster, and a ``where`` before it only loses its condition there.
  """
  return _reverse(outputs, wrts, cotangents, sweep_vjp)


def _reverse(outputs: Sequence[Expr], wrts: Sequence[Expr], cotangents: Sequence[Expr], pullback: _Pullback) -> tuple[Expr, ...]:
  """The body of ``vjp`` and ``sweep_vjp``. ``pullback`` is the one of them that also differentiates the callees."""
  if len(outputs) != len(cotangents):
    raise ValueError(f"expected {len(outputs)} cotangents, got {len(cotangents)}")
  if not all(out.type.dtype.is_floating for out in outputs):
    raise TypeError("integer and boolean values have no tangent")
  wrts = tuple(_wrt_input(wrt) for wrt in wrts)
  adjoints: dict[int, Expr] = {}
  nodes = topo(outputs)
  expr_ids = {e.id for e in nodes}
  dep_memo: dict[tuple[int, int], bool] = {}

  def needed(expr: Expr) -> bool:
    return any(_depends_on(expr, wrt, dep_memo, through_stops=False) for wrt in wrts)

  for out, cot in zip(outputs, cotangents, strict=True):
    if out.shape != cot.shape:
      raise ValueError(f"cotangent for output shape {out.shape} has shape {cot.shape}")
    if out.type.pattern is not None and cot.type.pattern is not out.type.pattern:
      cot = _on_pattern(cot, out)
    adjoints[out.id] = cot if out.id not in adjoints else _accumulate(adjoints[out.id], cot)

  loops: dict[tuple[Any, ...], list[Expr]] = {}
  for node in nodes:
    if node.op == ExprOp.LOOP:
      loops.setdefault(invocation_key(node), []).append(node)

  for expr in reversed(nodes):
    if expr.op == ExprOp.LOOP:
      siblings = loops[invocation_key(expr)]
      if expr is not siblings[0]:
        continue
      seeds: dict[int, Expr] = {}
      for node in siblings:
        if node.id in adjoints:
          output = node.attrs["output"]
          seeds[output] = adjoints[node.id] if output not in seeds else _accumulate(seeds[output], adjoints[node.id])
      if seeds and needed(expr):
        for arg, arg_cot in _loop_vjp(expr, seeds, wrts, dep_memo, pullback=pullback):
          if arg.id in expr_ids:
            adjoints[arg.id] = arg_cot if arg.id not in adjoints else _accumulate(adjoints[arg.id], arg_cot)
      continue
    cot = adjoints.get(expr.id)
    if (
      cot is None
      or expr.op in {ExprOp.INPUT, ExprOp.CONST, ExprOp.STOP_GRADIENT}
      or expr.op in ELEMENTWISE
      and ELEMENTWISE[expr.op].partials == (zero_partial,)
      or not needed(expr)
    ):
      continue
    active = (
      tuple(i for i, arg in enumerate(expr.args) if arg.type.dtype.is_floating and needed(arg))
      if expr.op in {ExprOp.CALL, ExprOp.COND, *ELEMENTWISE} or (expr.op == ExprOp.MATMUL and any(arg.type.pattern is not None for arg in expr.args))
      else None
    )
    transpose = lambda c: _local_vjp(expr, c, active, pullback)  # noqa: E731
    arg_cots = carry_mask(cot, transpose) if expr.op in _SELECTIONS else transpose(cot)
    for arg, arg_cot in zip(expr.args, arg_cots, strict=True):
      if arg_cot is not None and arg.type.dtype.is_floating and arg.id in expr_ids:
        if arg.type.pattern is not None and arg_cot.type.pattern is not arg.type.pattern:
          arg_cot = _on_pattern(arg_cot, arg)
        elif arg.type.pattern is None and arg_cot.type.pattern is not None:
          (arg_cot,) = carry_mask(arg_cot, lambda c: (to_dense(c),))
          assert arg_cot is not None
        adjoints[arg.id] = arg_cot if arg.id not in adjoints else _accumulate(adjoints[arg.id], arg_cot)

  return tuple(adjoints.get(wrt.id, zeros_like(wrt)) for wrt in wrts)


def reverse_agrees(outputs: Sequence[Expr]) -> bool:
  """Whether reverse mode computes the same derivative of ``outputs`` as forward mode, apart from overflow and rounding.

  Reverse mode also skips a constant's zeros under a condition, and inactive entries across products and
  conditional branches, so it can be finite where forward mode gives NaN.
  Three things rule reverse mode out. A custom rule applies to one mode or states each separately. An
  operation that changes the float dtype rounds tangents and cotangents at different places. A loop
  that may not store its trajectory has no reverse sweep.
  """
  seen: set[Any] = set()
  pending = [tuple(outputs)]
  while pending:
    for node in topo(pending.pop()):
      callees = callees_of(node)
      if any(callee.rules is not None for callee in callees) or trajectory_over_limit(node):
        return False
      if not callees and node.type.dtype.is_floating and any(arg.type.dtype.is_floating and arg.type.dtype != node.type.dtype for arg in node.args):
        return False
      pending.extend(callee.results for callee in callees if callee not in seen)
      seen.update(callees)
  return True


# Transpose rules with nonnegative weights let a select's mask pass through them.
_SELECTIONS = {
  ExprOp.PACK,
  ExprOp.VALUES,
  ExprOp.REDUCE,
  ExprOp.RESHAPE,
  ExprOp.TRANSPOSE,
  ExprOp.SLICE,
  ExprOp.GATHER,
  ExprOp.SCATTER,
  ExprOp.STACK,
  ExprOp.CONCAT,
}


def _local_vjp(expr: Expr, cot: Expr, active: tuple[int, ...] | None, pullback: _Pullback) -> tuple[Expr | None, ...]:
  args = expr.args
  if expr.op == ExprOp.PACK:
    return (values(cot),)
  if expr.op == ExprOp.VALUES:
    assert args[0].type.pattern is not None
    return (pack(cot, args[0].type.pattern, shape=args[0].shape),)
  if expr.op in ELEMENTWISE:
    if ELEMENTWISE[expr.op].partials is None:
      raise NotImplementedError(f"VJP for nonsmooth op {expr.op!r} is not implemented")
    assert active is not None
    return tuple(cotangent(expr, cot, i) if i in active else None for i in range(len(args)))
  if expr.op == ExprOp.REDUCE:
    shape = tuple(1 if i in expr.attrs["axes"] else n for i, n in enumerate(args[0].shape))
    if expr.attrs["kind"] != "add" and args[0].type.pattern is not None:
      return (stored_extremum_cotangent(expr, cot),)
    if expr.attrs["kind"] != "add":
      (seed,) = carry_mask(cot, lambda c: (to_dense(c).reshape(shape),))
      assert seed is not None
      return (times_partial(reduction_partial(expr), seed),)
    return (cot.reshape(shape) * _ones_like(args[0]),)
  if expr.op == ExprOp.RESHAPE:
    return (cot.reshape(args[0].shape),)
  if expr.op == ExprOp.PRINT:
    return (cot, *(zeros_like(arg) if arg.type.dtype.is_floating else None for arg in args[1:]))
  if expr.op == ExprOp.TRANSPOSE:
    axes = expr.attrs["axes"]
    inv = tuple(int(np.argsort(axes)[i]) for i in range(len(axes)))
    return (cot.transpose(inv),)
  if expr.op == ExprOp.SLICE:
    if args[0].type.pattern is not None:
      return (_stored_movement_vjp(expr, cot),)
    support = _prunable_support(cot)
    entries = support_indices(support) if support is not None and len(support) < cot.size else None
    indices = slice_indices(args[0].shape, expr.attrs["index"], entries)
    selected = gather(cot, entries) if entries is not None else cot
    return (_scatter_zero(selected, indices, args[0].shape),)
  if expr.op == ExprOp.GATHER:
    if args[0].type.pattern is not None:
      return (_stored_movement_vjp(expr, cot), None)
    if expr.args[1].value is None or expr.attrs.get("mode") == "fill":
      return (_scatter_zero(cot, expr.args[1], args[0].shape, axis=expr.attrs.get("axis"), mode=expr.attrs.get("mode", "promise_in_bounds")), None)
    return (_gather_vjp(cot, _index_values(expr), args[0].shape), None)
  if expr.op == ExprOp.SCATTER:
    if args[2].type.pattern is not None:
      return (cot, None, _stored_movement_vjp(expr, cot))
    axis, mode = expr.attrs["axis"], expr.attrs["mode"]
    selected = gather(cot, args[1], axis=axis, mode=mode).reshape(args[2].shape)
    if expr.attrs["combine"] == "set" and args[1].size == 1:
      return (scatter(cot, args[1], zeros_like(args[2]), axis=axis, mode=mode, combine="set"), None, selected)
    if expr.attrs["combine"] != "add":
      base_weight, update_weight = scatter_weights(expr)
      return (cot * base_weight, None, selected * update_weight)
    return (cot, None, selected)
  if expr.op == ExprOp.STACK:
    return _stack_vjp(cot, len(args), expr.attrs.get("axis", 0))
  if expr.op == ExprOp.CONCAT:
    return _concat_vjp(cot, args, expr.attrs.get("axis", 0))
  if expr.op == ExprOp.MATMUL:
    sweep, masked = pullback is sweep_vjp, operand_mask(cot) is not None
    if any(arg.type.pattern is not None for arg in args) or (masked or len(args) > 2) and expr.type.pattern is not None:
      return (*_stored_matmul_vjp(args[0], args[1], cot, active, matmul_conditions(expr), sweep), *(None,) * (len(args) - 2))
    if sweep and masked or len(args) > 2:
      return (*_conditioned_matmul_vjp(args[0], args[1], cot, matmul_conditions(expr)), *(None,) * (len(args) - 2))
    return _matmul_vjp(args[0], args[1], cot)
  if expr.op == ExprOp.CALL:
    return _call_vjp(expr, cot, active, pullback=pullback)
  if expr.op == ExprOp.EXTERN:
    raise NotImplementedError(f"active derivative through extern {expr.attrs['callee'].name!r} needs sc.custom_derivative on a wrapping Function")
  if expr.op == ExprOp.COND:
    assert active is not None
    return _cond_vjp(expr, cot, active, pullback=pullback)
  raise NotImplementedError(f"VJP for op {expr.op!r} is not implemented")


def _on_pattern(value: Expr, primal: Expr) -> Expr:
  pattern = primal.type.pattern
  assert pattern is not None
  (result,) = carry_mask(
    value, lambda c: (pack(gather(c, stored_indices(primal.type)).reshape(primal.type.storage_shape), pattern, shape=primal.shape),)
  )
  assert result is not None
  return result


def _stored_movement_vjp(expr: Expr, cot: Expr) -> Expr:
  src = expr.args[2] if expr.op == ExprOp.SCATTER else expr.args[0]
  pattern = src.type.pattern
  assert pattern is not None
  entries = stored_indices(src.type)
  if expr.op == ExprOp.SCATTER:
    selected = gather(cot, _index_values(expr).reshape(-1)[entries]).reshape(src.type.storage_shape)
  else:
    outputs = stored_indices(expr.type)
    inputs = slice_indices(src.shape, expr.attrs["index"], outputs) if expr.op == ExprOp.SLICE else _index_values(expr).reshape(-1)[outputs]
    slots = np.searchsorted(entries, inputs)
    keep = slots < len(entries)
    keep[keep] &= entries[slots[keep]] == inputs[keep]
    selected = _scatter_zero(gather(cot, outputs[keep]), slots[keep], src.type.storage_shape)
  return pack(selected, pattern, shape=src.shape)


def _stored_matmul_vjp(
  x: Expr, y: Expr, cot: Expr, active: tuple[int, ...] | None, conditions: tuple[Expr | None, Expr | None], sweep: bool
) -> tuple[Expr | None, ...]:
  if (
    max(len(x.shape), len(y.shape)) > 2
    or sweep
    and operand_mask(cot) is not None
    and (_known_nonzeros(x) is not None or _known_nonzeros(y) is not None)
  ):
    return _batched_stored_matmul_vjp(x, y, cot, active, conditions)
  if x.type.pattern is not None and y.type.pattern is not None:
    active = (0, 1) if active is None else active
    cx, cy = conditions
    return (
      _masked_sampled_matmul(cot, y.T, x.type.pattern, cx, None if cy is None else cy.T, left=True) if 0 in active else None,
      _masked_sampled_matmul(cot, x.T, y.type.pattern, cy, None if cx is None else cx.T, left=False) if 1 in active else None,
    )
  left = x.type.pattern is not None
  src, dense = (x, y) if left else (y, x)
  pattern = src.type.pattern
  assert pattern is not None
  row, col = np.asarray(pattern.rows, dtype=np.int64), np.asarray(pattern.cols, dtype=np.int64)
  active = (0, 1) if active is None else active
  sparse_cot = dense_cot = None
  if len(dense.shape) == 1:
    outer, inner = (row, col) if left else (col, row)
    (sampled,) = carry_mask(cot, lambda c: (gather(c, outer),))
    assert sampled is not None
    if (0 if left else 1) in active:
      contribution = _masked(sampled, lambda c: c * gather(dense, inner))
      (sparse_cot,) = carry_mask(contribution, lambda c: (pack(c, pattern),))
    if (1 if left else 0) in active:
      contribution = _masked(sampled, lambda c: values(src) * c)
      (dense_cot,) = carry_mask(contribution, lambda c: (_scatter_zero(c, inner, dense.shape),))
  else:
    width = dense.shape[1] if left else dense.shape[0]
    axis = np.arange(width, dtype=np.int64)
    cot_indices = row[:, None] * width + axis if left else col[:, None] + axis * src.shape[1]
    dense_indices = col[:, None] * width + axis if left else row[:, None] + axis * dense.shape[1]
    (sampled,) = carry_mask(cot, lambda c: (gather(c, cot_indices.reshape(-1)).reshape((pattern.nnz, width)),))
    assert sampled is not None
    if (0 if left else 1) in active:
      coefficients = gather(dense, dense_indices.reshape(-1)).reshape((pattern.nnz, width))
      contribution = _masked(sampled, lambda c: c * coefficients)
      (sparse_cot,) = carry_mask(contribution, lambda c: (pack(c @ _uniform(1, (width,), dtype=cot.type.dtype), pattern),))
    if (1 if left else 0) in active:
      contribution = _masked(sampled, lambda c: values(src).reshape((pattern.nnz, 1)) * c)
      (dense_cot,) = carry_mask(contribution, lambda c: (_scatter_zero(c.ravel(), dense_indices.reshape(-1), dense.shape),))
  return (sparse_cot, dense_cot) if left else (dense_cot, sparse_cot)


def _batched_stored_matmul_vjp(
  x: Expr, y: Expr, cot: Expr, active: tuple[int, ...] | None, conditions: tuple[Expr | None, Expr | None]
) -> tuple[Expr | None, Expr | None]:
  a, b = _as_matrices(x, y)
  (c,) = carry_mask(cot, lambda v: (v.reshape((*(a @ b).shape[:-2], a.shape[-2], b.shape[-1])),))
  assert c is not None
  active = (0, 1) if active is None else active
  condition = operand_mask(c)

  def adjoint(operand: Expr, factor: Expr, own: Expr | None, other: Expr | None, shape: tuple[int, ...], left: bool) -> Expr:
    coefficient, other = _swap_axes(factor), None if other is None else _swap_axes(other)
    dense = operand.type.pattern is None
    if dense and other is None and condition is None:
      result = c @ coefficient if left else coefficient @ c
    else:
      if coefficient.type.pattern is None and (condition is not None or other is not None):
        # Its structural zeros are absent terms too. The batch entries share one pattern, so a zero that
        # only some of them have needs a condition.
        present = _known_nonzeros(coefficient)
        coefficient = sparsify(coefficient)
        assert coefficient.type.pattern is not None
        if present is not None and np.count_nonzero(present) < coefficient.type.storage_size:
          other = as_expr(present) if other is None else other & as_expr(present)
        other = None if other is None else from_dense(other, coefficient.type.pattern)
      pattern = operand.type.pattern
      if pattern is None:
        m, n = operand.shape[-2:]
        pattern = CanonicalPattern((m, n), tuple(i for i in range(m) for _ in range(n)), tuple(j for _ in range(m) for j in range(n)))
      result = _masked_sampled_matmul(c, coefficient, pattern, None if dense else own, other, left=left)
      if dense:
        result = move_mask(result, to_dense)
    if dense and own is not None:
      result = where(own, result, zeros_like(result))
    return move_mask(result, lambda t: _unbroadcast(t, operand.shape, t.shape).reshape(shape))

  cx, cy = conditions
  da = adjoint(a, b, cx, cy, x.shape, True) if 0 in active else None
  db = adjoint(b, a, cy, cx, y.shape, False) if 1 in active else None
  return da, db


def _conditioned_matmul_vjp(x: Expr, y: Expr, cot: Expr, conditions: tuple[Expr | None, Expr | None]) -> tuple[Expr, Expr]:
  """The adjoints of a dense product when its cotangent or its terms have conditions.

  A term whose condition is false must add nothing, even against an infinite factor.
  """
  a, b = _as_matrices(x, y)
  c = move_mask(cot, lambda v: v.reshape((*(a @ b).shape[:-2], a.shape[-2], b.shape[-1])))
  condition = operand_mask(c)

  def adjoint(operand: Expr, factor: Expr, own: Expr | None, other: Expr | None, shape: tuple[int, ...], left: bool) -> Expr:
    coefficient, other = _swap_axes(factor), None if other is None else _swap_axes(other)

    def product(p: Expr, q: Expr, terms: tuple[Expr | None, Expr | None] = (None, None)) -> Expr:
      return matmul(p, q, conditions=terms) if left else matmul(q, p, conditions=terms[::-1])

    present = _known_nonzeros(coefficient)
    if present is not None:  # The structural zeros of the factor are absent terms too.
      other = as_expr(present) if other is None else other & as_expr(present)
    # The cotangent is zero where its condition is false, and a finite constant without zeros keeps that zero.
    finite = other is None and factor.value is not None and bool(np.isfinite(factor.value).all())
    result = product(c, coefficient) if finite else product(c, coefficient, (condition, other))
    # Activity counts structural paths, independently of coefficient values or cancellation.
    if other is not None:
      result = where(cast(product(activity(c), cast(other, c.type.dtype)), dtypes.bool_), result, zeros_like(result))
    elif condition is not None:
      result = where(condition.any(axis=-1 if left else -2, keepdims=True), result, zeros_like(result))
    if own is not None:
      result = where(own, result, zeros_like(result))
    return move_mask(result, lambda t: _unbroadcast(t, operand.shape, t.shape).reshape(shape))

  cx, cy = conditions
  return adjoint(a, b, cx, cy, x.shape, True), adjoint(b, a, cy, cx, y.shape, False)


def _as_matrices(x: Expr, y: Expr) -> tuple[Expr, Expr]:
  return x.reshape((1, *x.shape)) if len(x.shape) == 1 else x, y.reshape((*y.shape, 1)) if len(y.shape) == 1 else y


def _swap_axes(x: Expr) -> Expr:
  return x.transpose((*range(len(x.shape) - 2), len(x.shape) - 1, len(x.shape) - 2))


def _known_nonzeros(x: Expr) -> np.ndarray | None:
  """Where a dense matrix or vector may be nonzero, or ``None`` if that is everywhere."""
  if x.type.pattern is not None or x.support is None or len(x.support) == x.size:
    return None
  present = np.zeros(x.shape, dtype=np.bool_)
  present.reshape(-1)[support_indices(x.support)] = True
  return present


def _masked_sampled_matmul(cot: Expr, coefficient: Expr, pattern: CanonicalPattern, own: Expr | None, other: Expr | None, *, left: bool) -> Expr:
  """The adjoint of one operand of a sampled product: ``own`` and ``other`` are the primal's
  conditions on that operand and, transposed, on the coefficient."""
  conditions = (operand_mask(cot), other)

  def product(c: Expr, factor: Expr) -> Expr:
    return matmul(c, factor, sampled=pattern, conditions=conditions) if left else matmul(factor, c, sampled=pattern, conditions=conditions[::-1])

  result = product(cot, coefficient)
  if any(c is not None for c in conditions):
    # Activity counts structural paths, independently of coefficient values or cancellation.
    paths = product(_masked(cot, _ones_like), _ones_like(coefficient))
    result = where(cast(paths, dtypes.bool_), result, zeros_like(result))
  return result if own is None else where(own, result, zeros_like(result))


def _ones_like(expr: Expr) -> Expr:
  if expr.type.pattern is not None:
    return pack(_uniform(1, expr.type.storage_shape, dtype=expr.type.dtype, lowering=expr.lowering), expr.type.pattern, shape=expr.shape)
  return _uniform(1, expr.shape, dtype=expr.type.dtype, lowering=expr.lowering)


def _gather_vjp(cot: Expr, indices: np.ndarray, shape: tuple[int, ...]) -> Expr:
  return _scatter_zero(cot, indices, shape)


def _stack_vjp(cot: Expr, nargs: int, axis: int) -> tuple[Expr, ...]:
  ret: list[Expr] = []
  for i in range(nargs):
    index = tuple(i if dim == axis else slice(None) for dim in range(len(cot.shape)))
    ret.append(cot[index])
  return tuple(ret)


def _concat_vjp(cot: Expr, args: Sequence[Expr], axis: int) -> tuple[Expr, ...]:
  ret: list[Expr] = []
  start = 0
  for arg in args:
    index: list[Any] = [slice(None)] * len(cot.shape)
    index[axis] = slice(start, start + arg.shape[axis])
    ret.append(cot[tuple(index)])
    start += arg.shape[axis]
  return tuple(ret)


def _matmul_vjp(x: Expr, y: Expr, cot: Expr) -> tuple[Expr, Expr]:
  if len(x.shape) == 1 and len(y.shape) == 1:
    return cot * y, cot * x
  if len(x.shape) == 2 and len(y.shape) == 1:
    return cot.reshape((x.shape[0], 1)) @ y.reshape((1, x.shape[1])), x.T @ cot
  if len(x.shape) == 1 and len(y.shape) == 2:
    return y @ cot, x.reshape((x.shape[0], 1)) @ cot.reshape((1, y.shape[1]))
  if len(x.shape) == 2 and len(y.shape) == 2:
    return cot @ y.T, x.T @ cot
  a, b = _as_matrices(x, y)
  batch = (a @ b).shape[:-2]
  c = cot.reshape((*batch, a.shape[-2], b.shape[-1]))
  da, db = c @ _swap_axes(b), _swap_axes(a) @ c
  return _unbroadcast(da, a.shape, da.shape).reshape(x.shape), _unbroadcast(db, b.shape, db.shape).reshape(y.shape)
