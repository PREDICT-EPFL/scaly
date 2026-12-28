"""Structural (pattern-only) sparsity analysis.

Which entries of a Jacobian can be nonzero, tracked symbolically through the graph without any
values and without AD. Turning a pattern into values is ``sparse.py``; keeping the dependency
one-way is what lets AD ask this module for a pattern.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from ..ir.expr import (
  _index_values,
  COMMON_ELEMENTWISE_BINARY,
  COMMON_ELEMENTWISE_TERNARY,
  COMMON_ELEMENTWISE_UNARY,
  OP_INFO,
  Expr,
  ExprOp,
  is_map,
  callees_of,
  sampled_conditions,
)
from ..ir.support import (
  reduce_entries,
  Support,
  broadcast_entries,
  transpose_entries,
  slice_entries,
  support_indices,
  project_entries,
  specialize_support,
  _constant_condition,
)
from ..ir.types import SparsityPattern, TensorType, broadcast_shape, stored_indices
from .rules import ELEMENTWISE, zero_partial

if TYPE_CHECKING:
  from scipy import sparse

  from ..function.concrete import ConcreteFunction
  from ..function.extern import _Extern


def _stored_slots(type_: TensorType, entries: np.ndarray) -> np.ndarray:
  return entries if type_.pattern is None else np.searchsorted(stored_indices(type_), entries)


def _depends_on(expr: Expr, wrt: Expr, memo: dict[tuple[int, int], bool], *, through_stops: bool = True) -> bool:
  """Trace value dependencies, or derivative activity when ``through_stops`` is false."""
  stack = [(expr, False)]
  while stack:
    node, visited = stack.pop()
    key = (node.id, wrt.id)
    if key in memo:
      continue
    if node.id == wrt.id:
      memo[key] = True
    elif not through_stops and node.op == ExprOp.STOP_GRADIENT:
      memo[key] = False
    elif visited:
      memo[key] = any(memo[(arg.id, wrt.id)] for arg in node.args)
    else:
      stack.append((node, True))
      stack.extend((arg, False) for arg in reversed(node.args) if (arg.id, wrt.id) not in memo)
  return memo[(expr.id, wrt.id)]


def _wrt_input(wrt: Expr) -> Expr:
  wrt = wrt._without_lowering_identity()
  if wrt.op != ExprOp.INPUT:
    raise ValueError("wrt must be an independent input from sc.sym or a Function declaration")
  return wrt


def _prunable_support(expr: Expr) -> Support:
  """Known zeros that can be removed without dropping custom derivative paths."""
  support = expr.support
  if support is None or len(support) == expr.size:
    return support
  pending = [(expr, False)]
  while pending:
    node, visited = pending.pop()
    if node._custom_derivative_cache is not None:
      continue
    if node.op == ExprOp.STOP_GRADIENT:
      object.__setattr__(node, "_custom_derivative_cache", False)
      continue
    children = node.args
    if node.op == ExprOp.LOOP and not is_map(node):
      if not visited and node.attrs["callee"].rules is not None:
        object.__setattr__(node, "_custom_derivative_cache", True)
        continue
      children = (*children, *node.attrs["callee"].results)
    elif node.op == ExprOp.COND:
      output = node.attrs["output"]
      if not visited and any(_declared(branch, output) for branch in callees_of(node)):
        object.__setattr__(node, "_custom_derivative_cache", True)
        continue
      children = (*children, *(branch.outputs[output] for branch in callees_of(node)))
    elif callees_of(node):
      callee, output = node.attrs["callee"], node.attrs["output"]
      if not visited and _declared(callee, output):
        object.__setattr__(node, "_custom_derivative_cache", True)
        continue
      children = (*children, callee.results[output])
    if visited:
      object.__setattr__(node, "_custom_derivative_cache", any(child._custom_derivative_cache for child in children))
    else:
      pending.append((node, True))
      pending.extend((child, False) for child in children if child._custom_derivative_cache is None)
  if expr._custom_derivative_cache:
    return None
  return support


def jacobian_sparsity(expr: Expr, wrt: Expr) -> SparsityPattern:
  """Estimate structural sparsity of ``d ravel(expr) / d ravel(wrt)``.

  ``wrt`` must be an independent input from ``sc.sym`` or a Function declaration.
  This is purely symbolic: it tracks element dependencies through the graph without using
  numerical values. It is conservative for nonsmooth elementwise ops and block ops, but exact
  for the structural/arithmetic subset currently implemented here.
  """
  wrt = _wrt_input(wrt)
  return _mask_sparsity(_jac_mask(expr, wrt, {}))


def column_coloring(sparsity: SparsityPattern) -> tuple[int, ...]:
  """Assign each column a color, greedily, so no two columns sharing a row get the same one.

  Columns of one color can be recovered from a single forward pass, so the number of colors is
  the number of passes a compact Jacobian costs.
  """
  rows, inverse = np.unique(np.asarray(sparsity.rows, dtype=np.int64), return_inverse=True)
  mask = _incidence((len(rows), sparsity.shape[1]), inverse, np.asarray(sparsity.cols, dtype=np.int64))
  csr = mask.tocsr()
  if np.any(np.diff(csr.indptr) == sparsity.shape[1]):
    return tuple(range(sparsity.shape[1]))
  csc = mask.tocsc()
  row_ptr, col_ind = csr.indptr, csr.indices
  col_ptr, row_ind = csc.indptr, csc.indices
  colors: list[int] = []
  for col in range(sparsity.shape[1]):
    used = {colors[other] for row in row_ind[col_ptr[col] : col_ptr[col + 1]] for other in col_ind[row_ptr[row] : row_ptr[row + 1]] if other < col}
    color = 0
    while color in used:
      color += 1
    colors.append(color)
  return tuple(colors)


def color_groups(colors: tuple[int, ...]) -> tuple[tuple[int, ...], ...]:
  """Invert a coloring into the column indices belonging to each color."""
  if not colors:
    return ()
  return tuple(tuple(i for i, c in enumerate(colors) if c == color) for color in range(max(colors) + 1))


def _empty(shape: tuple[int, int]) -> sparse.coo_array:
  from scipy.sparse import coo_array

  return coo_array(shape, dtype=bool)


def _mask_sparsity(mask: sparse.coo_array) -> SparsityPattern:
  mask.sum_duplicates()
  return SparsityPattern(mask.shape, tuple(map(int, mask.row)), tuple(map(int, mask.col)))


def _or(x: sparse.coo_array, y: sparse.coo_array) -> sparse.coo_array:
  return _incidence(x.shape, np.concatenate((x.row, y.row)), np.concatenate((x.col, y.col)))


def _compose(outer: sparse.coo_array, inner: sparse.coo_array) -> sparse.coo_array:
  if not outer.nnz or not inner.nnz:
    return _empty((outer.shape[0], inner.shape[1]))
  from scipy.sparse import csr_array

  rows, ri = np.unique(outer.row, return_inverse=True)
  cols, ci = np.unique(inner.col, return_inverse=True)
  domain, inverse = np.unique(np.concatenate((outer.col, inner.row)), return_inverse=True)
  a = csr_array((outer.data, (ri, inverse[: outer.nnz])), shape=(len(rows), len(domain)))
  b = csr_array((inner.data, (inverse[outer.nnz :], ci)), shape=(len(domain), len(cols)))
  product = (a @ b).tocoo()
  return _incidence((outer.shape[0], inner.shape[1]), rows[product.row], cols[product.col])


def _incidence(shape: tuple[int, int], rows: np.ndarray, cols: np.ndarray) -> sparse.coo_array:
  from scipy.sparse import coo_array

  result = coo_array((np.ones(rows.size, dtype=bool), (rows, cols)), shape=shape)
  result.sum_duplicates()
  return result


def _supported_rows(mask: sparse.coo_array, support: Support) -> sparse.coo_array:
  if support is None:
    return mask
  keep = np.isin(mask.row, support_indices(support))
  return _incidence(mask.shape, mask.row[keep], mask.col[keep])


def _take_rows(mask: sparse.coo_array, indices: np.ndarray) -> sparse.coo_array:
  indices = np.asarray(indices).reshape(-1)
  incidence = _incidence((len(indices), mask.shape[0]), np.arange(len(indices)), indices)
  return _compose(incidence, mask)


@dataclass
class _JacContext:
  masks: dict[tuple[int, int], sparse.coo_array]
  support_of: Callable[[Expr], Support] = lambda node: node.support
  specializations: dict[Callable[[Expr], Support], _JacContext] = field(default_factory=dict)
  calls: dict[Expr, list[tuple[np.ndarray, _JacContext]]] = field(default_factory=dict)
  conditional_calls: dict[Expr, tuple[Expr, ...]] = field(default_factory=dict)


def _call_contexts(expr: Expr, context: _JacContext) -> list[tuple[np.ndarray, _JacContext]]:
  if expr in context.calls:
    return context.calls[expr]
  callee = expr.attrs["callee"]
  groups: dict[tuple[Support, ...], list[int]] = {}
  if expr.op == ExprOp.CALL:
    groups[tuple(context.support_of(arg) for arg in expr.args)] = [0]
  else:
    windows = []
    for arg, formal, start, stride in zip(expr.args, callee.inputs, expr.attrs["starts"], expr.attrs["strides"], strict=True):
      support = context.support_of(arg)
      windows.append((None if support is None else support_indices(support), formal.type, start, stride))
    for stage in range(expr.attrs["length"]):
      arguments = []
      for indices, type_, start, stride in windows:
        support = None
        if indices is not None:
          offset = start + stage * stride
          lo, hi = np.searchsorted(indices, (offset, offset + type_.storage_size))
          entries = indices[lo:hi] - offset
          support = frozenset(map(int, entries if type_.pattern is None else stored_indices(type_)[entries]))
        arguments.append(support)
      groups.setdefault(tuple(arguments), []).append(stage)
  contexts = []
  for arguments, stages in groups.items():
    support_of = specialize_support(callee, arguments, OP_INFO, is_map)
    if support_of not in context.specializations:
      context.specializations[support_of] = _JacContext({}, support_of, context.specializations)
    contexts.append((np.asarray(stages, dtype=np.int64), context.specializations[support_of]))
  context.calls[expr] = contexts
  return contexts


def _jac_mask(expr: Expr, wrt: Expr, memo: dict[tuple[int, int], sparse.coo_array] | _JacContext) -> sparse.coo_array:
  root = _JacContext(memo) if isinstance(memo, dict) else memo
  stack = [(expr, wrt, 0, root)]
  while stack:
    node, variable, phase, context = stack.pop()
    masks = context.masks
    key = (node.id, variable.id)
    if key in masks:
      continue
    if phase == 0:
      stack.append((node, variable, 1, context))
      if node.op != ExprOp.STOP_GRADIENT and (not is_map(node) or node.attrs["length"]):
        stack.extend((arg, variable, 0, context) for arg in reversed(node.args) if (arg.id, variable.id) not in masks)
    elif phase == 1 and node.op == ExprOp.COND:
      stack.append((node, variable, 2, context))
      stack.extend((call, variable, 0, context) for call in _cond_calls(node, context))
    elif phase == 1 and (node.op == ExprOp.CALL or is_map(node)):
      stack.append((node, variable, 2, context))
      callee = node.attrs["callee"]
      callee_out = callee.results[node.attrs["output"]]
      # Actual masks must be known before requesting callee masks for active formals.
      if (
        (node.op == ExprOp.CALL or node.attrs["length"])
        and not _declared(callee, node.attrs["output"])
        and any(masks[(arg.id, variable.id)].nnz for arg in node.args)
      ):
        for _, child in _call_contexts(node, context):
          for formal, actual in reversed(tuple(zip(callee.inputs, node.args, strict=True))):
            if masks[(actual.id, variable.id)].nnz and (callee_out.id, formal.id) not in child.masks:
              stack.append((callee_out, formal, 0, child))
    else:
      masks[key] = _jac_mask_uncached(node, variable, context)

  return root.masks[(expr.id, wrt.id)]


def _jac_mask_uncached(expr: Expr, wrt: Expr, memo: _JacContext) -> sparse.coo_array:
  if expr.op == ExprOp.INPUT:
    if expr.id != wrt.id:
      return _empty((expr.size, wrt.size))
    entries = support_indices(expr.support) if expr.support is not None else np.arange(wrt.size)
    return _incidence((wrt.size, wrt.size), entries, entries)
  # A bool or integer value, a predicate's or a cast's, has no derivative.
  if (
    expr.op in {ExprOp.CONST, ExprOp.STOP_GRADIENT}
    or not expr.type.dtype.is_floating
    or expr.op in ELEMENTWISE
    and ELEMENTWISE[expr.op].partials == (zero_partial,)
  ):
    return _empty((expr.size, wrt.size))
  if expr.op == ExprOp.PACK:
    child = _jac_mask(expr.args[0], wrt, memo)
    return _incidence((expr.size, wrt.size), stored_indices(expr.type)[child.row], child.col)
  if expr.op == ExprOp.VALUES:
    return _take_rows(_jac_mask(expr.args[0], wrt, memo), stored_indices(expr.args[0].type))
  if expr.op in COMMON_ELEMENTWISE_UNARY:
    return _jac_mask(expr.args[0], wrt, memo)
  if expr.op in COMMON_ELEMENTWISE_BINARY:
    x, y = expr.args
    rule = OP_INFO[expr.op]
    xs = x if rule.pattern_rule in ("intersection", "numerator") else None
    ys = y if rule.pattern_rule == "intersection" else None
    xm = _broadcast_mask(_jac_mask(x, wrt, memo), x.shape, expr.shape, ys, memo.support_of(ys) if ys is not None else None)
    ym = _broadcast_mask(_jac_mask(y, wrt, memo), y.shape, expr.shape, xs, memo.support_of(xs) if xs is not None else None)
    return _or(xm, ym)
  if expr.op in COMMON_ELEMENTWISE_TERNARY:
    condition, x, y = expr.args
    masks = []
    for branch, arg in ((True, x), (False, y)):
      mask = _broadcast_mask(_jac_mask(arg, wrt, memo), arg.shape, expr.shape)
      chosen = _constant_condition(condition, mask.row, expr.shape)
      if chosen is not None:
        keep = chosen == branch
        mask = _incidence(mask.shape, mask.row[keep], mask.col[keep])
      masks.append(mask)
    return _or(*masks)
  if expr.op == ExprOp.REDUCE:
    child = _jac_mask(expr.args[0], wrt, memo)
    rows = reduce_entries(child.row, expr.args[0].shape, expr.attrs["axes"])
    return _incidence((expr.size, wrt.size), rows, child.col)
  if expr.op in {ExprOp.RESHAPE, ExprOp.PRINT}:
    return _jac_mask(expr.args[0], wrt, memo)
  if expr.op == ExprOp.TRANSPOSE:
    child = _jac_mask(expr.args[0], wrt, memo)
    rows = transpose_entries(child.row, expr.args[0].shape, expr.attrs["axes"])
    return _incidence((expr.size, wrt.size), rows, child.col)
  if expr.op == ExprOp.SLICE:
    child = _jac_mask(expr.args[0], wrt, memo)
    rows, keep = slice_entries(child.row, expr.args[0].shape, expr.attrs["index"])
    return _incidence((expr.size, wrt.size), rows, child.col[keep])
  if expr.op == ExprOp.GATHER:
    if expr.args[1].value is None:
      child = _jac_mask(expr.args[0], wrt, memo)
      cols = np.unique(child.col)
      return _incidence((expr.size, wrt.size), np.repeat(np.arange(expr.size), len(cols)), np.tile(cols, expr.size))
    if expr.attrs.get("mode") == "fill":
      indices = _index_values(expr).reshape(-1)
      valid = (indices >= 0) & (indices < expr.args[0].size)
      child = _take_rows(_jac_mask(expr.args[0], wrt, memo), indices[valid])
      return _incidence((expr.size, wrt.size), np.flatnonzero(valid)[child.row], child.col)
    return _take_rows(_jac_mask(expr.args[0], wrt, memo), _index_values(expr))
  if expr.op == ExprOp.SCATTER:
    base = _jac_mask(expr.args[0], wrt, memo)
    child = _jac_mask(expr.args[2], wrt, memo)
    if expr.args[1].value is None:
      cols = np.unique(child.col)
      return _or(base, _incidence((expr.size, wrt.size), np.repeat(np.arange(expr.size), len(cols)), np.tile(cols, expr.size)))
    indices = _index_values(expr).reshape(-1)
    valid = (indices[child.row] >= 0) & (indices[child.row] < expr.size)
    if expr.attrs["combine"] == "set":
      lanes = np.flatnonzero((indices >= 0) & (indices < expr.size))
      destinations, reverse = np.unique(indices[lanes][::-1], return_index=True)
      winners = lanes[len(lanes) - 1 - reverse]
      valid &= np.isin(child.row, winners)
      keep = ~np.isin(base.row, destinations)
      base = _incidence(base.shape, base.row[keep], base.col[keep])
    return _or(base, _incidence((expr.size, wrt.size), indices[child.row[valid]], child.col[valid]))
  if expr.op == ExprOp.STACK:
    return _stack_mask(expr, wrt, memo)
  if expr.op == ExprOp.CONCAT:
    return _concat_mask(expr, wrt, memo)
  if expr.op == ExprOp.MATMUL:
    return _matmul_mask(expr, wrt, memo)
  if expr.op == ExprOp.CALL:
    return _call_mask(expr, wrt, memo)
  if is_map(expr):
    return _vmap_mask(expr, wrt, memo)
  if expr.op == ExprOp.EXTERN:
    ret = _empty((expr.size, wrt.size))
    for arg in expr.args:
      mask = _jac_mask(arg, wrt, memo)
      rows, cols = stored_indices(expr.type), stored_indices(arg.type)
      dense = _incidence((expr.size, arg.size), np.repeat(rows, len(cols)), np.tile(cols, len(rows)))
      ret = _or(ret, _compose(dense, mask))
    return ret
  if expr.op == ExprOp.COND:
    result = _empty((expr.size, wrt.size))
    for call in _cond_calls(expr, memo):
      result = _or(result, _jac_mask(call, wrt, memo))
    return result
  if expr.op == ExprOp.LOOP:
    return _loop_mask(expr, wrt, memo)
  raise NotImplementedError(f"jacobian sparsity for op {expr.op!r} is not implemented")


def _broadcast_mask(
  mask: sparse.coo_array, in_shape: tuple[int, ...], out_shape: tuple[int, ...], coefficient: Expr | None = None, support: Support = None
) -> sparse.coo_array:
  shape = (int(np.prod(out_shape, dtype=np.int64)), mask.shape[1])
  if not mask.nnz:
    return _empty(shape)
  if coefficient is not None and support is not None and len(support) == coefficient.size:
    support = None
  if in_shape == out_shape and (support is None or coefficient is not None and coefficient.shape == out_shape):
    return _supported_rows(mask, support)
  _ = broadcast_shape(in_shape, out_shape)
  if coefficient is not None and support is not None:
    if not len(support):
      return _empty(shape)
    bound_cost = len(support) * (shape[0] // coefficient.size)
    mask_cost = mask.nnz * (shape[0] // int(np.prod(in_shape, dtype=np.int64)))
    if bound_cost < mask_cost:
      rows = broadcast_entries(support_indices(support), coefficient.shape, out_shape)[0]
      source = project_entries(rows, in_shape, out_shape)
      return _compose(_incidence((shape[0], mask.shape[0]), rows, source), mask)
  rows, source = (mask.row, np.arange(mask.nnz)) if in_shape == out_shape else broadcast_entries(mask.row, in_shape, out_shape)
  if coefficient is not None and support is not None:
    keep = np.isin(project_entries(rows, coefficient.shape, out_shape), support_indices(support))
    rows, source = rows[keep], source[keep]
  return _incidence(shape, rows, mask.col[source])


def _stack_mask(expr: Expr, wrt: Expr, memo: _JacContext) -> sparse.coo_array:
  return _combine_children(expr, wrt, memo, stack=True)


def _concat_mask(expr: Expr, wrt: Expr, memo: _JacContext) -> sparse.coo_array:
  return _combine_children(expr, wrt, memo, stack=False)


def _combine_children(expr: Expr, wrt: Expr, memo: _JacContext, *, stack: bool) -> sparse.coo_array:
  rows, cols = [], []
  offset = 0
  axis = expr.attrs.get("axis", 0)
  for i, arg in enumerate(expr.args):
    mask = _jac_mask(arg, wrt, memo)
    coords = list(np.unravel_index(mask.row, arg.shape)) if arg.shape else []
    if stack:
      coords.insert(axis, np.full(mask.nnz, i))
    else:
      coords[axis] = coords[axis] + offset
      offset += arg.shape[axis]
    rows.append(np.ravel_multi_index(tuple(coords), expr.shape))
    cols.append(mask.col)
  return _incidence((expr.size, wrt.size), np.concatenate(rows), np.concatenate(cols))


def _matmul_mask(expr: Expr, wrt: Expr, memo: _JacContext) -> sparse.coo_array:
  x, y = expr.args[:2]
  m, k = (1, x.shape[0]) if len(x.shape) == 1 else x.shape[-2:]
  n = 1 if len(y.shape) == 1 else y.shape[-1]
  batch = expr.shape[: len(expr.shape) - (len(x.shape) > 1) - (len(y.shape) > 1)]

  def contribution(mask: sparse.coo_array, other: Expr, *, left: bool) -> sparse.coo_array:
    if not mask.nnz:
      return _empty((expr.size, wrt.size))
    support = memo.support_of(other)
    own_batch, other_batch = (x if left else y).shape[:-2], other.shape[:-2]
    entries = None if support is None else support_indices(support)
    if expr.attrs.get("sampled") is not None:
      # A term is computed only where both operands' conditions hold, so an entry whose condition is
      # known to be false acts as a known zero.
      conditions = sampled_conditions(expr)
      own, allowed = (None if c is None else memo.support_of(c) for c in (conditions if left else conditions[::-1]))
      if own is not None:
        kept = np.isin(mask.row, support_indices(own))
        mask = _incidence(mask.shape, mask.row[kept], mask.col[kept])
      if allowed is not None:
        entries = support_indices(allowed) if entries is None else np.intersect1d(entries, support_indices(allowed))
      # Only the sampled entries are computed: join each with the other operand's known nonzeros
      # over (its batch entry, free row or column).
      requested = stored_indices(expr.type)
      block, row, col = requested // (m * n), requested // n % m, requested % n
      if entries is None:
        term, inner = np.repeat(np.arange(len(requested)), k), np.tile(np.arange(k), len(requested))
      else:
        key = project_entries(block, other_batch, batch) * (n if left else m) + (col if left else row)
        other_key, other_inner = (entries // (k * n) * n + entries % n, entries // n % k) if left else (entries // k, entries % k)
        keys = int(np.prod(other_batch, dtype=np.int64)) * (n if left else m)
        joined = _compose(_incidence((len(requested), keys), np.arange(len(requested)), key), _incidence((keys, k), other_key, other_inner))
        term, inner = joined.row, joined.col
      block = project_entries(block[term], own_batch, batch)
      sources = (block * m + row[term]) * k + inner if left else (block * k + inner) * n + col[term]
      return _compose(_incidence((expr.size, x.size if left else y.size), requested[term], sources), mask)
    active, inverse = np.unique(mask.row, return_inverse=True)
    # Split each active entry into its batch entry, contraction index and free row or column, then
    # broadcast its batch entry over the result's batch.
    if left:
      block, inner, free = active // (m * k), active % k, active // k % m
    else:
      block, inner, free = active // (k * n), active // n % k, active % n
    outer, source = broadcast_entries(block, own_batch, batch)
    count = n if left else m
    if entries is None:
      term = np.repeat(np.arange(len(outer)), count)
      partner = np.tile(np.arange(count), len(outer))
    else:
      # Boolean join with the other operand's known nonzeros over (its batch entry, contraction index).
      key = project_entries(outer, other_batch, batch) * k + inner[source]
      other_key, other_free = (entries // n, entries % n) if left else (entries // (m * k) * k + entries % k, entries // k % m)
      keys = int(np.prod(other_batch, dtype=np.int64)) * k
      joined = _compose(_incidence((len(outer), keys), np.arange(len(outer)), key), _incidence((keys, count), other_key, other_free))
      term, partner = joined.row, joined.col
    row, col = (free[source[term]], partner) if left else (partner, free[source[term]])
    local = _incidence((expr.size, len(active)), (outer[term] * m + row) * n + col, source[term])
    compressed = _incidence((len(active), wrt.size), inverse, mask.col)
    return _compose(local, compressed)

  return _or(contribution(_jac_mask(x, wrt, memo), y, left=True), contribution(_jac_mask(y, wrt, memo), x, left=False))


def _declared(callee: ConcreteFunction[Any, Any] | _Extern, output: int) -> bool:
  """Whether the pattern of ``callee``'s result ``output`` is declared rather than read from its body."""
  return callee.rules is not None and callee.rules.tangent_output(output) < len(callee.outputs)


def _callee_mask(
  callee: ConcreteFunction[Any, Any], output: int, k: int, memo: dict[tuple[int, int], sparse.coo_array] | _JacContext
) -> sparse.coo_array:
  """The pattern of ``callee``'s result ``output`` in its input ``k``.

  A function with custom rules has the pattern it declares, or a dense one; its body need not
  describe the derivative its rules compute.
  """
  rules = callee.rules
  output = output if rules is None else rules.tangent_output(output)
  out, formal = callee.results[output], callee.inputs[k]
  if rules is None or output >= len(callee.outputs):
    return _jac_mask(out, formal, memo)
  if rules.sparsity is None:
    rows, cols = stored_indices(out.type), stored_indices(formal.type)
    return _incidence((out.size, formal.size), np.repeat(rows, len(cols)), np.tile(cols, len(rows)))
  pattern = rules.sparsity[output][k]
  rows, cols = np.asarray(pattern.rows, dtype=np.int64), np.asarray(pattern.cols, dtype=np.int64)
  keep = np.ones(len(rows), dtype=bool)
  if out.type.pattern is not None:
    keep &= np.isin(rows, stored_indices(out.type))
  if formal.type.pattern is not None:
    keep &= np.isin(cols, stored_indices(formal.type))
  return _incidence(pattern.shape, rows[keep], cols[keep])


def _cond_calls(expr: Expr, context: _JacContext) -> tuple[Expr, ...]:
  if expr not in context.conditional_calls:
    context.conditional_calls[expr] = tuple(
      Expr(ExprOp.CALL, expr.args[1:], branch.outputs[expr.attrs["output"]].type, attrs={"callee": branch, "output": expr.attrs["output"]})
      for branch in expr.attrs["branches"]
    )
  return context.conditional_calls[expr]


def _call_mask(expr: Expr, wrt: Expr, memo: _JacContext) -> sparse.coo_array:
  callee = expr.attrs["callee"]
  ret = _empty((expr.size, wrt.size))
  for k, actual in enumerate(expr.args):
    actual_dep = _jac_mask(actual, wrt, memo)
    if actual_dep.nnz:
      child = memo if _declared(callee, expr.attrs["output"]) else _call_contexts(expr, memo)[0][1]
      ret = _or(ret, _compose(_callee_mask(callee, expr.attrs["output"], k, child), actual_dep))
  return ret


def _vmap_mask(expr: Expr, wrt: Expr, memo: _JacContext) -> sparse.coo_array:
  callee = expr.attrs["callee"]
  length = expr.attrs["length"]
  starts = expr.attrs["starts"]
  strides = expr.attrs["strides"]
  ret = _empty((expr.size, wrt.size))
  if not length:
    return ret
  for formal_idx, actual_outer in enumerate(expr.args):
    formal = callee.inputs[formal_idx]
    outer_dep = _jac_mask(actual_outer, wrt, memo)
    if not outer_dep.nnz:
      continue
    start, stride = starts[formal_idx], strides[formal_idx]
    output = callee.results[expr.attrs["output"]]
    contexts = [(np.arange(length, dtype=np.int64), memo)] if _declared(callee, expr.attrs["output"]) else _call_contexts(expr, memo)
    for stages, child in contexts:
      callee_dep = _callee_mask(callee, expr.attrs["output"], formal_idx, child)
      rows = _stored_slots(output.type, callee_dep.row)
      cols = _stored_slots(formal.type, callee_dep.col)
      iterations = stages[:, None]
      windows = _incidence(
        (expr.size, actual_outer.size),
        (iterations * output.type.storage_size + rows).reshape(-1),
        (start + iterations * stride + cols).reshape(-1),
      )
      ret = _or(ret, _compose(windows, outer_dep))
  return ret


def _loop_mask(expr: Expr, wrt: Expr, memo: _JacContext) -> sparse.coo_array:
  """A boolean fixed point over the carries, each step reading the union of its slices over all steps.

  Stacked outputs read the converged carries and their own step's slices; trajectories repeat the
  converged carries at every slot.
  """
  callee, n_carry, length, output = expr.attrs["callee"], expr.attrs["n_carry"], expr.attrs["length"], expr.attrs["output"]
  n_ys, skip = len(callee.results) - n_carry, n_carry + expr.attrs["index"]
  support_of = specialize_support(callee, (None,) * len(callee.inputs), OP_INFO, is_map)
  child = memo.specializations.setdefault(support_of, _JacContext({}, support_of, memo.specializations))
  steps = np.arange(length, dtype=np.int64)[:, None]
  outers = []
  for k, (outer, formal, start, stride) in enumerate(
    zip(expr.args[n_carry:], callee.inputs[skip:], expr.attrs["starts"], expr.attrs["strides"], strict=False)
  ):
    mask = _jac_mask(outer, wrt, memo)
    if mask.nnz and length:
      outers.append((skip + k, formal, start, stride, outer.size, mask))

  def windows(
    size: int, rows: np.ndarray, formal: Expr, start: int, stride: int, cols: np.ndarray, outer_size: int, mask: sparse.coo_array
  ) -> sparse.coo_array:
    """Compose ``mask`` with the reads of formal entries ``cols`` at every step, landing in ``rows``."""
    at = start + steps * stride + _stored_slots(formal.type, cols)
    return _compose(_incidence((size, outer_size), np.broadcast_to(rows, at.shape).reshape(-1), at.reshape(-1)), mask)

  union = {
    k: windows(formal.size, (e := stored_indices(formal.type)), formal, start, stride, e, size, mask)
    for k, formal, start, stride, size, mask in outers
  }
  carries = [_jac_mask(init, wrt, memo) for init in expr.args[:n_carry]]

  def step(out: int, inputs: dict[int, sparse.coo_array]) -> sparse.coo_array:
    result = _empty((callee.results[out].size, wrt.size))
    for k, mask in inputs.items():
      if mask.nnz:
        result = _or(result, _compose(_callee_mask(callee, out, k, child), mask))
    return result

  for _ in range(length):
    grown = [_or(carry, step(j, {**dict(enumerate(carries)), **union})) for j, carry in enumerate(carries)]
    if all(new.nnz == old.nnz for new, old in zip(grown, carries, strict=True)):
      break
    carries = grown
  if n_carry <= output < n_carry + n_ys:
    out_type = callee.results[output].type
    own = step(output, dict(enumerate(carries)))
    rows = steps * out_type.storage_size + _stored_slots(out_type, own.row)
    result = _incidence((expr.size, wrt.size), rows.reshape(-1), np.broadcast_to(own.col, rows.shape).reshape(-1))
    for k, formal, start, stride, size, mask in outers:
      local = _callee_mask(callee, output, k, child)
      result = _or(
        result, windows(expr.size, steps * out_type.storage_size + _stored_slots(out_type, local.row), formal, start, stride, local.col, size, mask)
      )
    return result
  if output < n_carry:
    return carries[output]
  carry, carry_type = carries[output - n_carry - n_ys - 1], callee.inputs[output - n_carry - n_ys - 1].type
  rows = steps * carry_type.storage_size + _stored_slots(carry_type, carry.row)
  return _incidence((expr.size, wrt.size), rows.reshape(-1), np.broadcast_to(carry.col, rows.shape).reshape(-1))


def star_coloring(sparsity: SparsityPattern) -> tuple[int, ...]:
  """Greedily star-color a square sparsity pattern in column order.

  The pattern is treated as an undirected graph. A valid coloring is proper, and no simple path
  of three edges has only two colors. This is the coloring needed to recover a symmetric Hessian
  from compressed forward products. It is deliberately not distance-2 coloring.
  """
  rows, cols = sparsity.shape
  if rows != cols:
    raise ValueError(f"star coloring requires a square sparsity pattern, got {sparsity.shape}")

  preceding = [set() for _ in range(rows)]
  for row, col in zip(sparsity.rows, sparsity.cols, strict=True):
    if row < col:
      preceding[col].add(row)
    elif col < row:
      preceding[row].add(col)

  colors: list[int] = []
  # For each color, store its only neighbor or -1 once two exist.
  by_color: list[dict[int, int]] = []
  # The colors of neighboring centers in two-color stars with at least two leaves.
  center_colors: defaultdict[int, set[int]] = defaultdict(set)
  # Release each adjacency set as its color map takes over.
  preceding.reverse()
  for vertex in range(rows):
    adjacent = preceding.pop()
    current: dict[int, int] = {}
    forbidden: set[int] = set()
    for neighbor in adjacent:
      forbidden.update(center_colors.get(neighbor, ()))
      other_color = colors[neighbor]
      first = current.setdefault(other_color, neighbor)
      # For two neighbors of one color, forbid colors that would extend either end of the path.
      if first != neighbor:
        if first != -1:
          forbidden.update(by_color[first])
          current[other_color] = -1
        forbidden.update(by_color[neighbor])
    forbidden.update(current)
    color = 0
    while color in forbidden:
      color += 1
    colors.append(color)
    by_color.append(current)

    for neighbor in adjacent:
      other_color = colors[neighbor]
      if current[other_color] == -1:
        center_colors[neighbor].add(color)
      first = by_color[neighbor].setdefault(color, vertex)
      if first != vertex:
        center_colors[vertex].add(other_color)
        if first != -1:
          center_colors[first].add(other_color)
          by_color[neighbor][color] = -1
  return tuple(colors)


def _symmetrize_sparsity(sparsity: SparsityPattern) -> SparsityPattern:
  """Return the undirected union of a square structural pattern and its transpose."""
  from scipy.sparse import coo_array

  if sparsity.shape[0] != sparsity.shape[1]:
    raise ValueError(f"symmetric sparsity requires a square pattern, got {sparsity.shape}")
  rows = np.asarray(sparsity.rows, dtype=np.int64)
  cols = np.asarray(sparsity.cols, dtype=np.int64)
  mask = coo_array((np.ones(rows.size, dtype=bool), (rows, cols)), shape=sparsity.shape)
  return _mask_sparsity(_or(mask, coo_array(mask.T)))
