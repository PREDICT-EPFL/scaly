"""Call, map and branch derivative rules, helper construction, and mapped seed layout."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Iterable, Sequence, cast

import numpy as np

from ..function.concrete import ConcreteFunction, _JVP, _JVPMany, _VmapAdjoint
from ..function.sugar import _loop_node, _mapped_call, _cond_node
from ..ir.expr import (
  _full_like,
  _uniform,
  Expr,
  ExprOp,
  is_map,
  as_expr,
  cast as cast_expr,
  concat,
  gather,
  pack,
  _scatter_zero,
  stack,
  stop_gradient,
  substitute,
  substitute_many,
  topo,
  values,
  where,
  zeros_like,
)
from ..ir.types import TensorType, dtypes, _uniform_value
from ..passes.expr import simplify_cse_fixpoint
from .helpers import HelperKey, helper_name
from .rules import _mask_of, _masked, _sample_stored, accumulate, activity, carry_masks, cotangent_mask, move_mask
from .sparsity import _callee_mask, _depends_on, _incidence, _mask_sparsity, _prunable_support, _stored_slots, column_coloring

if TYPE_CHECKING:
  from scipy.sparse import csr_array

_Pushforward = Callable[[Sequence[Expr], dict[Expr, Expr], int, str], tuple[Expr | None, ...]]
_Pullback = Callable[[Sequence[Expr], Sequence[Expr], Sequence[Expr]], tuple[Expr, ...]]


def _stored_result(result: Expr, primal: Expr, batch: tuple[int, ...] = ()) -> Expr:
  compact = result.reshape((*batch, *primal.type.storage_shape))
  return pack(compact, primal.type.pattern, shape=(*batch, *primal.shape)) if primal.type.pattern is not None else compact


def _tangent_symbol(name: str, primal: Expr, batch: tuple[int, ...] = ()) -> Expr:
  return Expr(ExprOp.INPUT, type=TensorType((*batch, *primal.shape), primal.type.dtype, primal.type.diff, primal.type.pattern), name=name)


def _condition_symbol(name: str, seed: Expr) -> Expr:
  return Expr(ExprOp.INPUT, type=TensorType(seed.type.storage_shape, dtypes.bool_), name=name)


def _masked_seed(cot: Expr, condition: Expr) -> Expr:
  compact = values(cot)
  seed = where(condition, compact, zeros_like(compact))
  return seed if cot.type.pattern is None else pack(seed, cot.type.pattern, shape=cot.shape)


def _condition(cot: Expr) -> Expr | None:
  """The select conditions enclosing a cotangent, one per stored entry and without a derivative."""
  condition = cotangent_mask(_sample_stored(cot, cot.type))
  return None if condition is None else stop_gradient(condition | Expr.const(np.zeros(cot.type.storage_shape, dtype=bool), dtype=dtypes.bool_))


def _live(derivative: Expr) -> Expr:
  """Which stored entries of a tangent or cotangent some selected path reaches."""
  return stop_gradient(cast_expr(values(activity(derivative)), dtypes.bool_))


def _hides_condition(derivative: Expr, primal: set[Expr]) -> bool:
  """Whether ``derivative`` has a condition, or adds a term without one to a term that has."""
  return _mask_of(derivative) is not None or any(node not in primal and _mask_of(node) is not None for node in topo((derivative,)))


def body_tangents(
  callee: ConcreteFunction[Any, Any], outputs: Sequence[int], seeds: dict[int, Expr], nseed: int, pushforward: _Pushforward
) -> tuple[Expr | None, ...]:
  """Tangents of the selected results of ``callee``, with ``seeds`` keyed by input index.

  An output with a forward rule, ``jvp`` or ``tangent``, maps the single-seed rule over the seeds.
  A designated residual shares that rule. Other results differentiate the body with the caller's
  seed-axis traversal.
  """
  if callee.rules is not None:
    outputs = tuple(callee.rules.tangent_output(i) for i in outputs)
  ruled = _forward_rule(callee) is not None
  body = [i for i in outputs if not ruled or i >= len(callee.outputs)]
  tangents = dict(
    zip(body, pushforward([callee.results[i] for i in body], {callee.inputs[k]: seed for k, seed in seeds.items()}, nseed, callee.name))
  )
  return tuple(tangents[i] if i in tangents else _rule_tangent(callee, i, seeds, nseed) for i in outputs)


def _forward_rule(callee: ConcreteFunction[Any, Any]) -> ConcreteFunction[Any, Any] | None:
  """The forward rule of ``callee``, ``jvp`` or ``tangent``, or ``None``."""
  rules = callee.rules
  return None if rules is None else rules.jvp or rules.tangent


def _rule_tangent(callee: ConcreteFunction[Any, Any], output: int, seeds: dict[int, Expr], nseed: int) -> Expr:
  """The rule mapped over the seeds. A ``tangent`` rule reads the residuals of a call of ``callee``
  on its own inputs, which a forward helper receives from its caller's invocation. Simplify absent
  directions before collecting residuals so unused work stays out of the call."""
  rule = _forward_rule(callee)
  assert rule is not None and callee.rules is not None
  leading = callee._call(callee.inputs)[len(callee.outputs) :] if rule is callee.rules.tangent else callee.inputs
  if rule is callee.rules.tangent:
    leading = tuple(res if res.op == ExprOp.INPUT else arg for res, arg in zip(callee.rules.residuals, leading, strict=True))
  else:
    reads = _reads(callee, output)
    seeds = {i: seed for i, seed in seeds.items() if reads[i]}
  specs = [(values(value).ravel(), 0, 0) for value in leading]
  for k, inp in enumerate(callee.inputs):
    seed = seeds.get(k)
    specs.append((values(zeros_like(inp)).ravel(), 0, 0) if seed is None else (values(seed).ravel(), 0, inp.type.storage_size))
  if rule is callee.rules.tangent and rule.rules is None and len(seeds) < len(callee.inputs):
    inactive = {formal: zeros_like(formal) for k, formal in enumerate(rule.inputs[len(leading) :]) if k not in seeds}
    rule = rule._replace(outputs=tuple(simplify_cse_fixpoint(substitute(result, inactive)) for result in rule.outputs))
    used = set(rule.nodes)
    specs = [spec if formal in used else (values(zeros_like(formal)).ravel(), 0, 0) for formal, spec in zip(rule.inputs, specs, strict=True)]
  return _stored_result(_mapped_call(rule, nseed, specs, output), callee.outputs[output], (nseed,))


def _reads(callee: ConcreteFunction[Any, Any], output: int) -> tuple[bool, ...]:
  """Which input tangents the derivative of ``callee``'s result ``output`` reads."""
  rule = None if output >= len(callee.outputs) else _forward_rule(callee)
  if rule is None:
    if callee.role != "forward":
      return (True,) * len(callee.inputs)
    seen: set[int] = set()
    pending = [callee.results[output]]
    while pending:
      node = pending.pop()
      if node.id in seen or not node.type.dtype.is_floating:
        continue
      seen.add(node.id)
      if node.op == ExprOp.CALL or is_map(node):
        node = forward_call(node)
      pending.extend(read_args(node))
    return tuple(inp.id in seen for inp in callee.inputs)
  memo: dict[tuple[int, int], bool] = {}
  return tuple(_depends_on(rule.outputs[output], tangent, memo) for tangent in rule.inputs[len(rule.inputs) - len(callee.inputs) :])


def read_args(expr: Expr) -> tuple[Expr, ...]:
  """The arguments whose tangents can affect the derivative of ``expr``."""
  if expr.op == ExprOp.STOP_GRADIENT:
    return ()
  if expr.op == ExprOp.PRINT:
    return expr.args[:1]
  if expr.op == ExprOp.COND:
    reads = tuple(any(items) for items in zip(*(_reads(branch, expr.attrs["output"]) for branch in expr.attrs["branches"]), strict=True))
    return tuple(arg for arg, read in zip(expr.args[1:], reads, strict=True) if read)
  if expr.op == ExprOp.CALL or is_map(expr):
    return tuple(arg for arg, read in zip(expr.args, _reads(expr.attrs["callee"], expr.attrs["output"]), strict=True) if read)
  return expr.args


def body_cotangents(callee: ConcreteFunction[Any, Any], output: int, wrts: Sequence[int], cotangent: Expr, pullback: _Pullback) -> tuple[Expr, ...]:
  """Cotangents of the inputs ``wrts`` of ``callee`` given the cotangent of its result ``output``.

  An output with a reverse rule calls ``bwd`` on the residuals, as results of a call of ``callee``
  on its own inputs, so a caller substituting its actuals shares the invocation with the primal.
  Every other result differentiates the body with the caller's reverse traversal.
  """
  rules = callee.rules
  if rules is None or rules.bwd is None or output >= len(callee.outputs):
    return pullback((callee.results[output],), tuple(callee.inputs[k] for k in wrts), (cotangent,))
  residuals = callee._call(callee.inputs)[len(callee.outputs) :]
  cotangents = tuple(cotangent if j == output else zeros_like(out) for j, out in enumerate(callee.outputs))
  grads = rules.bwd._call((*residuals, *cotangents))
  return tuple(grads[k] for k in wrts)


def _cond_jvp_many(expr: Expr, tangents: Sequence[Expr | None], nseed: int, *, pushforward: _Pushforward) -> Expr:
  branches = expr.attrs["branches"]
  active = tuple(i for i, tangent in enumerate(tangents[1:]) if tangent is not None)
  outputs = (expr.attrs["output"],)
  helpers = []
  for branch in branches:
    key = HelperKey.of(branch, "forward", outputs, active, nseed=nseed, conditional=True)
    if key not in branch._memo.helpers:
      seeds = {i: _tangent_symbol(f"fwd:{branch.input_names[i]}", branch.inputs[i], (nseed,)) for i in active}
      results = body_tangents(branch, outputs, seeds, nseed, pushforward)
      assert all(result is not None for result in results)
      fn = ConcreteFunction._from_exprs(
        helper_name(branch, key),
        (*branch.inputs, *seeds.values()),
        tuple(branch._inherit_lowering(simplify_cse_fixpoint(result)) for result in results if result is not None),
        (*branch.input_names, *(f"fwd:{branch.input_names[i]}" for i in active)),
        tuple(f"fwd:{branch.output_names[i]}" for i in outputs),
        role="forward",
      )
      branch._memo.helpers[key] = fn
    helpers.append(cast(ConcreteFunction, branch._memo.helpers[key]))
  args = (*expr.args, *(tangents[i + 1] for i in active))
  return _cond_node(tuple(helpers), cast(tuple[Expr, ...], args), 0)


def _cond_adj_function(
  branch: ConcreteFunction[Any, Any], output: int, formals: tuple[int, ...], masked: bool, pullback: _Pullback
) -> tuple[ConcreteFunction[Any, Any], bool]:
  """The adjoint of one branch, and whether it computes a condition its results do not return.

  A ``masked`` adjoint takes the cotangent's condition and returns one per result, after the results.
  """
  key = HelperKey.of(branch, "adjoint", (output,), formals, conditional=True, masked=masked)
  if key not in branch._memo.helpers:
    name = branch.output_names[output]
    lam = _tangent_symbol(f"lam:{name}", branch.outputs[output])
    inputs, input_names = (*branch.inputs, lam), (*branch.input_names, f"lam:{name}")
    seed = lam
    if masked:
      condition = Expr(ExprOp.INPUT, type=TensorType(lam.type.storage_shape, dtypes.bool_), name=f"mask:{name}")
      seed = _masked_seed(lam, condition)
      inputs, input_names = (*inputs, condition), (*input_names, f"mask:{name}")
    results = tuple(simplify_cse_fixpoint(result) for result in body_cotangents(branch, output, formals, seed, pullback))
    primal = set(topo(branch.results))
    outputs, output_names = results, tuple(f"adj:{branch.input_names[i]}" for i in formals)
    if masked:
      outputs = (*outputs, *(_live(result) for result in results))
      output_names = (*output_names, *(f"mask:{name}" for name in output_names))
    fn = ConcreteFunction._from_exprs(
      helper_name(branch, key), inputs, tuple(branch._inherit_lowering(out) for out in outputs), input_names, output_names, role="adjoint"
    )
    branch._memo.helpers[key] = (fn, not masked and any(_hides_condition(result, primal) for result in results))
  return cast(tuple[ConcreteFunction[Any, Any], bool], branch._memo.helpers[key])


def _cond_vjp(expr: Expr, cot: Expr, active: tuple[int, ...], *, pullback: _Pullback) -> tuple[Expr | None, ...]:
  formals = tuple(i - 1 for i in active)
  if not formals:
    return (None,) * len(expr.args)
  condition = _condition(cot)

  def helpers(masked: bool) -> tuple[tuple[ConcreteFunction[Any, Any], bool], ...]:
    return tuple(_cond_adj_function(branch, expr.attrs["output"], formals, masked, pullback) for branch in expr.attrs["branches"])

  chosen = helpers(condition is not None)
  if any(hides for _, hides in chosen):
    condition = Expr.const(np.ones(cot.type.storage_shape, dtype=bool), dtype=dtypes.bool_)
    chosen = helpers(True)
  args = (*expr.args, cot) if condition is None else (*expr.args, cot, condition)
  results: list[Expr | None] = [None] * len(expr.args)
  for j, i in enumerate(active):
    result = _cond_node(tuple(fn for fn, _ in chosen), args, j)
    results[i] = result if condition is None else _masked_seed(result, _cond_node(tuple(fn for fn, _ in chosen), args, len(active) + j))
  return tuple(results)


def _is_zero_const(expr: Expr) -> bool:
  compact = values(expr)
  return compact.op == ExprOp.CONST and compact.value is not None and compact.support == frozenset()


def _call_jvp_many_function(
  callee: ConcreteFunction[Any, Any],
  output_indices: tuple[int, ...],
  formal_indices: tuple[int, ...],
  nseed: int,
  constants: tuple[np.ndarray | None, ...],
  *,
  pushforward: _Pushforward,
  masked: tuple[int, ...] = (),
) -> _JVPMany:
  key = HelperKey.of(
    callee,
    "forward",
    output_indices,
    formal_indices,
    nseed=nseed,
    constants=tuple(None if value is None else (value.dtype.str, value.tobytes()) for value in constants),
    masked=masked or False,
  )
  cache = callee._memo.helpers
  if key not in cache:
    names = {*callee.input_names, *(inp.name for inp in callee.inputs)}

    def fresh(name: str) -> str:
      while name in names:
        name = f"fwd:{name}"
      names.add(name)
      return name

    seed_names = {i: fresh(f"fwd:{callee.input_names[i]}") for i in formal_indices}
    mask_names = {i: fresh(f"mask:{seed_names[i]}") for i in masked}
    active = tuple(range(nseed))
    if all(value is not None for value in constants):
      active = tuple(row for row in range(nseed) if any(value is not None and np.any(value[row] != 0) for value in constants))
    seeds = {
      i: _tangent_symbol(seed_names[i], callee.inputs[i], (nseed,))
      if value is None
      else _stored_result(Expr.const(value[list(active)], dtype=callee.inputs[i].type.dtype), callee.inputs[i], (len(active),))
      for i, value in zip(formal_indices, constants, strict=True)
    }
    masks = {i: Expr(ExprOp.INPUT, type=TensorType(seeds[i].type.storage_shape, dtypes.bool_), name=mask_names[i]) for i in masked}
    masked_seeds = {i: _masked_seed(seed, masks[i]) if i in masks else seed for i, seed in seeds.items()}
    single_constant = len(formal_indices) == 1 and constants[0] is not None
    outputs = []
    output_names = []
    for i, deriv in zip(output_indices, body_tangents(callee, output_indices, masked_seeds, len(active), pushforward), strict=True):
      assert deriv is not None
      deriv = callee._inherit_lowering(simplify_cse_fixpoint(deriv))
      output_name = f"fwd:{callee.result_names[i]}"
      if single_constant:
        output_name += f":{callee.input_names[formal_indices[0]]}"
      outputs.append(deriv)
      output_names.append(output_name)
      if _mask_of(deriv) is not None:
        outputs.append(stop_gradient(cast_expr(values(activity(deriv)), dtypes.bool_)))
        output_names.append(f"mask:{output_name}")
    outputs, residuals = _residual_inputs(callee, outputs, names)
    dep_memo: dict[tuple[int, int], bool] = {}
    used = tuple(i for i, inp in enumerate(callee.inputs) if any(_depends_on(out, inp, dep_memo) for out in outputs))
    arg_indices = used + tuple(residuals)
    seed_indices = tuple(
      i for i, value in zip(formal_indices, constants, strict=True) if value is None and any(_depends_on(out, seeds[i], dep_memo) for out in outputs)
    )
    inputs = tuple(callee.inputs[i] for i in used) + tuple(residuals.values()) + tuple(seeds[i] for i in seed_indices)
    input_names = (
      tuple(callee.input_names[i] for i in used)
      + tuple(cast(str, res.name) for res in residuals.values())
      + tuple(seed_names[i] for i in seed_indices)
    )
    inputs += tuple(masks.values())
    input_names += tuple(mask_names.values())
    fn = ConcreteFunction._from_exprs(
      helper_name(callee, key),
      inputs,
      outputs,
      input_names,
      output_names,
      role="forward",
    )
    cache[key] = (fn, arg_indices, seed_indices, active)
  return cast(_JVPMany, cache[key])


def _residual_inputs(callee: ConcreteFunction[Any, Any], outputs: list[Expr], taken: set[str | None]) -> tuple[list[Expr], dict[int, Expr]]:
  """Make the residuals that a ``tangent`` rule reads inputs of the forward helper.

  ``_rule_tangent`` reads them as results of a call of ``callee`` on its own inputs. Each becomes an
  input, keyed by its position after ``callee``'s inputs, so the caller passes the residuals of the
  invocation that computes its outputs, which `call_argument` and `map_window` build.
  """
  n_in, n_out = len(callee.inputs), len(callee.outputs)
  if callee.rules is None or callee.rules.tangent is None:
    return outputs, {}
  symbols: dict[int, Expr] = {}
  replacements: dict[int, Expr] = {}
  for node in topo(tuple(outputs)):
    own = node.op == ExprOp.CALL and node.attrs["callee"] is callee and all(a is b for a, b in zip(node.args, callee.inputs, strict=True))
    if own and node.attrs["output"] >= n_out:
      j = node.attrs["output"]
      if j not in symbols:
        # Always ``res:``, never ``fwd:``: helpers that share a map pack their inputs together, and
        # every seed is ``fwd:<input>``. A clash with a name in ``taken`` lengthens the prefix.
        name = f"res:{callee.result_names[j]}"
        while name in taken:
          name = f"res:{name}"
        taken.add(name)
        symbols[j] = Expr(ExprOp.INPUT, type=callee.results[j].type, name=name)
      replacements[node.id] = symbols[j]
  if not replacements:
    return outputs, {}
  return [_substitute(out, replacements) for out in outputs], {n_in + j - n_out: symbols[j] for j in sorted(symbols)}


def _sibling(expr: Expr, result: int) -> Expr:
  """Result ``result`` of the invocation that ``expr``, a call or a map, reads one result of.

  Every attribute but the output is kept, so lowering sees one invocation.
  """
  callee = expr.attrs["callee"]
  if expr.op == ExprOp.CALL:
    template = callee._call(expr.args)[result]
  else:
    template = _mapped_call(callee, expr.attrs["length"], list(zip(expr.args, expr.attrs["starts"], expr.attrs["strides"], strict=True)), result)
  return Expr(expr.op, expr.args, template.type, attrs={**expr.attrs, "output": result}, lowering=expr.lowering)


def forward_call(expr: Expr) -> Expr:
  """Use the same call result for a forward rule and the saved copies that share it."""
  result = expr.attrs["output"]
  rules = expr.attrs["callee"].rules
  output = result if rules is None else rules.tangent_output(result)
  return expr if result == output else _sibling(expr, output)


def _inline_residuals(callee: ConcreteFunction[Any, Any], exprs: Sequence[Expr | None]) -> tuple[Expr | None, ...]:
  """Read ``callee``'s residuals in ``exprs`` from its own results, where they are built over its inputs.

  A body that also computes ``callee``'s outputs from its results, such as a loop's forward body,
  then computes outputs and residuals once.
  """
  n_out = len(callee.outputs)
  if callee.rules is None or callee.rules.tangent is None:
    return tuple(exprs)
  present = [e for e in exprs if e is not None]
  replacements = {
    node.id: callee.results[node.attrs["output"]]
    for node in topo(tuple(present))
    if node.op == ExprOp.CALL
    and node.attrs["callee"] is callee
    and node.attrs["output"] >= n_out
    and all(a is b for a, b in zip(node.args, callee.inputs, strict=True))
  }
  return tuple(None if e is None or not replacements else _substitute(e, replacements) for e in exprs) if replacements else tuple(exprs)


def call_argument(expr: Expr, index: int) -> Expr:
  """Argument ``index`` of a forward helper of the call ``expr``: an argument of the call, or past
  them a residual of the same invocation."""
  callee, n_in = expr.attrs["callee"], len(expr.args)
  return expr.args[index] if index < n_in else _sibling(expr, len(callee.outputs) + index - n_in)


def map_window(expr: Expr, index: int, phase: int = 0, period: int = 1) -> tuple[Expr, int, int]:
  """``(outer, start, stride)`` of argument ``index`` of a forward helper mapped over the map ``expr``,
  on every ``period``-th iteration from ``phase``. Past the map's arguments, a residual of the same
  invocations, which the map computes with its outputs."""
  callee, n_in = expr.attrs["callee"], len(expr.args)
  starts, strides = expr.attrs["starts"], expr.attrs["strides"]
  if index < n_in:
    return expr.args[index], starts[index] + phase * strides[index], strides[index] * period
  result = len(callee.outputs) + index - n_in
  size = callee.results[result].type.storage_size
  return _sibling(expr, result), phase * size, size * period


def _call_jvp_many_const_function(
  callee: ConcreteFunction[Any, Any],
  output_index: int,
  formal_index: int,
  seed_value: np.ndarray,
  *,
  pushforward: _Pushforward,
) -> _JVP:
  """Specialize the joint JVP helper for one formal with a constant seed."""
  fn, arg_indices, seed_indices, active = _call_jvp_many_function(
    callee, (output_index,), (formal_index,), seed_value.shape[0], (seed_value,), pushforward=pushforward
  )
  assert not seed_indices
  return fn, arg_indices, active


def _pack_jvp_maps(callee: ConcreteFunction[Any, Any], maps: list[Expr], *, separate_results: bool = False) -> dict[Expr, Expr]:
  """Share specialized tangent bodies in one mapped invocation, preserving each seed layout."""
  groups: list[tuple[int, dict[Expr, tuple[Expr, int, int]], list[Expr]]] = []
  for mapped in maps:
    fn = mapped.attrs["callee"]
    specs = dict(zip(fn.inputs, zip(mapped.args, mapped.attrs["starts"], mapped.attrs["strides"], strict=True), strict=True))
    for length, bindings, members in groups:
      if length == mapped.attrs["length"] and all(formal not in bindings or bindings[formal] == spec for formal, spec in specs.items()):
        bindings.update(specs)
        members.append(mapped)
        break
    else:
      groups.append((mapped.attrs["length"], specs, [mapped]))
  replacements = {}
  cache = callee._memo.helpers
  for length, bindings, members in groups:
    if len(members) == 1:
      continue
    functions = tuple(mapped.attrs["callee"] for mapped in members)
    inputs = tuple(bindings)
    selected = tuple(member.attrs["output"] for member in members)
    selected_outputs = tuple(fn.outputs[index] for fn, index in zip(functions, selected, strict=True))
    output_groups = tuple(dict.fromkeys(out.type.dtype for out in selected_outputs))
    key = HelperKey.of(callee, "forward", selected if any(selected) else (), (), members=functions, separate_results=separate_results)
    if key not in cache:
      packed = (
        selected_outputs
        if separate_results
        else [
          callee._inherit_lowering(simplify_cse_fixpoint(concat([values(out).ravel() for out in selected_outputs if out.type.dtype == dtype])))
          for dtype in output_groups
        ]
      )
      names = {inp: name for fn in functions for inp, name in zip(fn.inputs, fn.input_names, strict=True)}
      output_names = ["fwd", *(f"fwd:{i}" for i in range(1, len(packed)))]
      cache[key] = ConcreteFunction._from_exprs(
        helper_name(callee, key), inputs, packed, [names[inp] for inp in inputs], output_names, role="forward"
      )
    fn = cast(ConcreteFunction[Any, Any], cache[key])
    mapped_outputs = [_mapped_call(fn, length, list(bindings.values()), i) for i in range(len(fn.outputs))]
    if separate_results:
      replacements.update(zip(members, mapped_outputs, strict=True))
      continue
    offsets = [0] * len(fn.outputs)
    for member, out in zip(members, selected_outputs, strict=True):
      group = output_groups.index(out.type.dtype)
      width = fn.outputs[group].size
      size = out.type.storage_size
      indices = (np.arange(length)[:, None] * width + offsets[group] + np.arange(size)).reshape(-1)
      replacements[member] = gather(mapped_outputs[group], indices)
      offsets[group] += size
  return replacements


def _periodic_seed_tiles(
  tangent: Expr, nseed: int, outer_size: int, start: int, stride: int, formal_size: int, length: int
) -> tuple[np.ndarray, int] | None:
  if not length or tangent.op != ExprOp.CONST or tangent.value is None:
    return None
  flat = np.asarray(tangent.value).reshape(nseed, outer_size)
  tiles = np.stack([flat[:, start + it * stride : start + it * stride + formal_size] for it in range(length)])
  period = next(
    (k for k in range(1, min(8, length // 2) + 1) if length % k == 0 and np.array_equal(tiles, np.tile(tiles[:k], (length // k, 1, 1)))),
    None,
  )
  return None if period is None else (tiles, period)


def _local_seed_colors(
  callee: ConcreteFunction[Any, Any], outputs: tuple[int, ...], formal: int, nseed: int
) -> tuple[tuple[csr_array, ...], tuple[int, ...]] | None:
  if nseed <= 1:
    return None
  from scipy.sparse import vstack

  inp = callee.inputs[formal]
  masks = []
  memo = {}
  for i in outputs:
    mask = _callee_mask(callee, i, formal, memo)
    out = callee.results[i]
    if out.type.pattern is not None or inp.type.pattern is not None:
      mask = _incidence((out.type.storage_size, inp.type.storage_size), _stored_slots(out.type, mask.row), _stored_slots(inp.type, mask.col))
    masks.append(mask)
  combined = masks[0] if len(masks) == 1 else vstack(masks, format="coo")
  colors = column_coloring(_mask_sparsity(combined)) if combined.nnz else ()
  return (tuple(mask.tocsr() for mask in masks), colors) if colors and max(colors) + 1 < nseed else None


def _accumulate(total: Expr, tangent: Expr) -> Expr:
  """Add derivatives without letting a proven-zero term erase an existing condition."""
  if _mask_of(total) is not None and _prunable_support(tangent) == frozenset():
    return total
  if _mask_of(tangent) is not None and _prunable_support(total) == frozenset():
    return tangent
  return accumulate(total, tangent)


def _loop_jvp_many(expr: Expr, tangents: Sequence[Expr | None], nseed: int, *, pushforward: _Pushforward) -> Expr:
  if is_map(expr):
    return _vmap_jvp_many(expr, tangents, nseed, pushforward=pushforward)
  attrs = dict(expr.attrs)
  attrs.pop("max_trajectory", None)
  callee, cond = attrs.pop("callee"), attrs.pop("cond")
  output = attrs.pop("output")
  nc, length = attrs["n_carry"], attrs["length"]
  skip = nc + int(attrs["index"])
  carries = tuple(i for i in range(nc) if callee.inputs[i].type.dtype.is_floating)
  floating = tuple(i for i in range(nc, len(callee.results)) if callee.results[i].type.dtype.is_floating)
  present_tangents = {i: tangent for i, tangent in enumerate(tangents) if tangent is not None}
  outers = tuple(i for i in range(len(attrs["starts"])) if nc + i in present_tangents)
  active = (*carries, *(skip + i for i in outers))
  masked_outers = tuple(i for i in outers if _mask_of(present_tangents[nc + i]) is not None)
  masked = (
    *tuple(i for i in carries if i in present_tangents and _mask_of(present_tangents[i]) is not None),
    *(skip + i for i in masked_outers),
  )
  key = HelperKey.of(callee, "forward", tuple(range(len(callee.results))), active, nseed=nseed, n_carry=nc, masked=masked or False)
  cache = callee._memo.helpers
  if key not in cache:
    names = set(callee.input_names)

    def fresh(name: str) -> str:
      while name in names:
        name += "_"
      names.add(name)
      return name

    seeds = {i: _tangent_symbol(fresh(f"fwd:{callee.input_names[i]}"), callee.inputs[i], (nseed,)) for i in active}
    masks: dict[int, Expr] = {}
    masked_formals = set(masked)
    primal_nodes = set(topo(callee.results))
    while True:
      for i in sorted(masked_formals):
        if i not in masks:
          masks[i] = Expr(ExprOp.INPUT, type=TensorType(seeds[i].type.storage_shape, dtypes.bool_), name=fresh(f"mask:{seeds[i].name}"))
      body_seeds = {i: _masked_seed(seed, masks[i]) if i in masks else seed for i, seed in seeds.items()}
      derivs = {
        i: deriv
        for i, deriv in enumerate(_inline_residuals(callee, body_tangents(callee, tuple(range(len(callee.results))), body_seeds, nseed, pushforward)))
        if deriv is not None
      }
      # An unflagged carry seed can hide a masked contribution in a sum.
      propagated = masked_formals | {
        i
        for i in carries
        if _mask_of(derivs[i]) is not None or any(node not in primal_nodes and _mask_of(node) is not None for node in topo((derivs[i],)))
      }
      if propagated == masked_formals:
        break
      masked_formals = propagated
    masked_carries = tuple(i for i in carries if i in masked_formals)
    masked_results = tuple(i for i in floating if _mask_of(derivs[i]) is not None)
    inputs = (
      *callee.inputs[:nc],
      *(seeds[i] for i in carries),
      *(masks[i] for i in masked_carries),
      *callee.inputs[nc:],
      *(seeds[skip + i] for i in outers),
      *(masks[skip + i] for i in masked_outers),
    )
    outputs = (
      *callee.results[:nc],
      *(derivs[i] for i in carries),
      *(stop_gradient(cast_expr(values(activity(derivs[i])), dtypes.bool_)) for i in masked_carries),
      *callee.results[nc:],
      *(derivs[i] for i in floating),
      *(stop_gradient(cast_expr(values(activity(derivs[i])), dtypes.bool_)) for i in masked_results),
    )
    helper_key = HelperKey.of(
      callee,
      "forward",
      tuple(range(len(callee.results))),
      active,
      nseed=nseed,
      n_carry=nc,
      masked=tuple(sorted(masked_formals)) or False,
    )
    if helper_key not in cache:
      fn = ConcreteFunction._from_exprs(
        helper_name(callee, helper_key), inputs, outputs, [str(x.name) for x in inputs], [f"out{i}" for i in range(len(outputs))], role="forward"
      )
      cache[helper_key] = (fn, masked_carries, masked_results)
    cache[key] = cache[helper_key]
  fn, masked_carries, masked_results = cast(_JVP, cache[key])
  if cond is not None:
    cond_key = HelperKey.of(cond, "forward", (), active, nseed=nseed, n_carry=nc, members=(fn,))
    if cond_key not in cond._memo.helpers:
      replacements = dict(zip(cond.inputs, callee.inputs, strict=True))
      cond._memo.helpers[cond_key] = ConcreteFunction._from_exprs(
        helper_name(cond, cond_key), fn.inputs, [substitute(cond.outputs[0], replacements)], fn.input_names, ["go"], role="forward"
      )
    cond = cast(ConcreteFunction, cond._memo.helpers[cond_key])

  def zero(i: int) -> Expr:
    primal = callee.inputs[i]
    return _stored_result(Expr.const(np.zeros((nseed, *primal.type.storage_shape)), dtype=primal.type.dtype), primal, (nseed,))

  initial_tangents = {i: present_tangents[i] if i in present_tangents else zero(i) for i in carries}
  args = [
    *expr.args[:nc],
    *initial_tangents.values(),
    *(stop_gradient(cast_expr(values(activity(simplify_cse_fixpoint(initial_tangents[i]))), dtypes.bool_)) for i in masked_carries),
    *expr.args[nc : nc + len(attrs["starts"])],
  ]
  starts, strides = list(attrs["starts"]), list(attrs["strides"])
  outer_tangents = [(i, present_tangents[nc + i]) for i in outers]
  outer_tangents.extend((i, stop_gradient(cast_expr(values(activity(present_tangents[nc + i])), dtypes.bool_))) for i in masked_outers)
  for i, tangent in outer_tangents:
    formal = callee.inputs[skip + i]
    width = formal.type.storage_size
    start, stride = attrs["starts"][i], attrs["strides"][i]
    count = length if stride else 1
    indices = (
      np.arange(nseed)[None, :, None] * expr.args[nc + i].size + start + np.arange(count)[:, None, None] * stride + np.arange(width)[None, None, :]
    )
    args.append(gather(values(tangent), indices.reshape(-1)))
    starts.append(0)
    strides.append(nseed * width if stride else 0)
  args.extend(expr.args[nc + len(attrs["starts"]) :])
  n_tangent_carries = len(carries) + len(masked_carries)
  attrs.update(n_carry=nc + n_tangent_carries, starts=tuple(starts), strides=tuple(strides))
  mask_result = None
  if output < nc:
    result = nc + carries.index(output)
    if output in masked_carries:
      mask_result = nc + len(carries) + masked_carries.index(output)
  elif output < len(callee.results):
    result = len(callee.results) + n_tangent_carries + floating.index(output)
    if output in masked_results:
      mask_result = len(callee.results) + n_tangent_carries + len(floating) + masked_results.index(output)
  else:
    carry = output - len(callee.results) - 1
    result = len(fn.results) + 1 + nc + carries.index(carry)
    if carry in masked_carries:
      mask_result = len(fn.results) + 1 + nc + len(carries) + masked_carries.index(carry)
  tangent = _loop_node(fn, cond, tuple(args), attrs, result)
  if mask_result is not None:
    tangent = _masked_seed(tangent, _loop_node(fn, cond, tuple(args), attrs, mask_result))
  if output < nc:
    return tangent
  width = expr.size // length if length else 0
  return move_mask(tangent, lambda t: t.reshape((length, nseed, width)).transpose((1, 0, 2)).reshape((nseed, *expr.shape)))


def _map_seed_buffer(expr: Expr, formal: int, tangent: Expr, nseed: int) -> Expr:
  width = expr.attrs["callee"].inputs[formal].type.storage_size
  start, stride = expr.attrs["starts"][formal], expr.attrs["strides"][formal]
  iterations = np.arange(expr.attrs["length"], dtype=np.int64)[:, None, None]
  seeds = np.arange(nseed, dtype=np.int64)[None, :, None]
  entries = np.arange(width, dtype=np.int64)[None, None, :]
  indices = (seeds * expr.args[formal].size + start + iterations * stride + entries).reshape(-1)
  return move_mask(tangent, lambda t: gather(t, indices))


def _map_reads_tangent(expr: Expr, formal: int, tangent: Expr) -> bool:
  length = expr.attrs["length"]
  width = expr.attrs["callee"].inputs[formal].type.storage_size
  if not length or not width:
    return False
  support = _prunable_support(values(tangent))
  if support is None or len(support) == tangent.size:
    return True
  outer_size = expr.args[formal].size
  positions = {i % outer_size for i in support}
  start, stride = expr.attrs["starts"][formal], expr.attrs["strides"][formal]
  return bool(positions) and any(start + k * stride + j in positions for k in range(length) for j in range(width))


def _runtime_map_helper(
  expr: Expr, outputs: tuple[int, ...], seeds: dict[int, Expr], nseed: int, pushforward: _Pushforward
) -> tuple[ConcreteFunction[Any, Any], list[tuple[Expr, int, int]]]:
  callee = expr.attrs["callee"]
  formals = tuple(seeds)
  masked = tuple(i for i, t in seeds.items() if _mask_of(t) is not None)
  fn, primal_arg_indices, seed_indices, _ = _call_jvp_many_function(
    callee, outputs, formals, nseed, (None,) * len(formals), pushforward=pushforward, masked=masked
  )
  specs = [map_window(expr, i) for i in primal_arg_indices]
  specs.extend((seeds[i], 0, nseed * callee.inputs[i].type.storage_size) for i in seed_indices)
  specs.extend((stop_gradient(cast_expr(values(activity(seeds[i])), dtypes.bool_)), 0, nseed * callee.inputs[i].type.storage_size) for i in masked)
  return fn, specs


def _periodic_map_helper(
  expr: Expr, outputs: tuple[int, ...], formal: int, tiles: np.ndarray, pushforward: _Pushforward
) -> tuple[ConcreteFunction[Any, Any], list[tuple[Expr, int, int]]]:
  """Select a constant-seed specialization inside the map, so individual zero entries stay structural."""
  callee = expr.attrs["callee"]
  period, nseed, _ = tiles.shape
  shape = (nseed, *callee.inputs[formal].type.storage_shape)
  phases = [_call_jvp_many_function(callee, outputs, (formal,), nseed, (tile.reshape(shape),), pushforward=pushforward) for tile in tiles]
  key = HelperKey.of(callee, "forward", outputs, (formal,), nseed=nseed, members=tuple(fn for fn, _, _, _ in phases), conditional=True)
  cache = callee._memo.helpers
  if key not in cache:
    bindings = {i: x for fn, indices, _, _ in phases for i, x in zip(indices, fn.inputs, strict=True)}
    inputs = tuple(bindings.values())
    names = tuple(cast(str, x.name) for x in inputs)
    taken = {*callee.input_names, *(x.name for x in callee.inputs)}
    phase_name = f"phase:{formal}"
    while phase_name in taken:
      phase_name = f"phase:{phase_name}"
    phase = Expr(ExprOp.INPUT, type=TensorType((), dtypes.int64), name=phase_name)
    name = helper_name(callee, key)
    branches = []
    result_names = tuple(label for i in outputs for label in (f"fwd:{callee.result_names[i]}", f"mask:{callee.result_names[i]}"))
    for r, (fn, indices, _, active) in enumerate(phases):
      selected = fn._call(tuple(bindings[i] for i in indices))
      results = []
      positions = (pos for pos, out in enumerate(selected) if not out.type.dtype.is_bool)
      for i, pos in zip(outputs, positions, strict=True):
        value = selected[pos]
        if pos + 1 < len(selected) and selected[pos + 1].type.dtype.is_bool:
          value = _masked_seed(value, selected[pos + 1])
        value = move_mask(value, lambda t: values(t).ravel())
        if len(active) != nseed:
          width = callee.results[i].type.storage_size
          slots = (np.asarray(active, dtype=np.int64)[:, None] * width + np.arange(width)).reshape(-1)
          value = move_mask(value, lambda t: _scatter_zero(t, slots, (nseed * width,)))
        results.extend((value, stop_gradient(cast_expr(activity(value), dtypes.bool_))))
      branches.append(ConcreteFunction._from_exprs(f"{name}_{r}", inputs, results, names, result_names, role="forward"))
    selectors = tuple(_cond_node(tuple(branches), (phase, *inputs), i) for i in range(len(result_names)))
    fn = ConcreteFunction._from_exprs(name, (*inputs, phase), selectors, (*names, phase_name), result_names, role="forward")
    cache[key] = (fn, tuple(bindings), (), tuple(range(nseed)))
  fn, indices, _, _ = cast(_JVPMany, cache[key])
  phase_spec = (Expr.const(np.arange(expr.attrs["length"], dtype=np.int64) % period, dtype=dtypes.int64), 0, 1)
  return fn, [*(map_window(expr, i) for i in indices), phase_spec]


def _mapped_tangent(fn: ConcreteFunction[Any, Any], length: int, specs: list[tuple[Expr, int, int]], position: int, maps: list[Expr]) -> Expr:
  mapped = _mapped_call(fn, length, specs, position)
  maps.append(mapped)
  if position + 1 < len(fn.outputs) and fn.outputs[position + 1].type.dtype.is_bool:
    condition = _mapped_call(fn, length, specs, position + 1)
    maps.append(condition)
    mapped = where(condition, mapped, zeros_like(mapped))
  return mapped


def _mapped_tangents(fn: ConcreteFunction[Any, Any], length: int, specs: list[tuple[Expr, int, int]], maps: list[Expr]) -> Iterable[Expr]:
  return (_mapped_tangent(fn, length, specs, pos, maps) for pos, out in enumerate(fn.outputs) if not out.type.dtype.is_bool)


def _local_seed_basis(formal: Expr, colors: tuple[int, ...]) -> np.ndarray:
  width = formal.type.storage_size
  seeds = np.zeros((max(colors) + 1, width), dtype=formal.type.dtype.numpy())
  seeds[list(colors), np.arange(width)] = 1.0
  return seeds.reshape((-1, *formal.type.storage_shape))


def _recover_local_jvp(
  expr: Expr,
  formal: int,
  tangent: Expr,
  nseed: int,
  mapped: Expr,
  mask: csr_array,
  colors: tuple[int, ...],
  active: tuple[int, ...],
  total: Expr | None,
) -> Expr | None:
  """Gather the one input coefficient per output row and local color, then restore the caller's seed order."""
  length = expr.attrs["length"]
  start, stride = expr.attrs["starts"][formal], expr.attrs["strides"][formal]
  outer_size = expr.args[formal].size
  width = mask.shape[0]
  rows, cols = mask.nonzero()
  color = np.asarray(colors)[cols]
  unique_j = np.zeros((max(colors) + 1, width), dtype=np.int64)
  unique_j[color, rows] = cols
  c_arr = np.arange(nseed, dtype=np.int64).reshape(nseed, 1, 1)
  it_arr = np.arange(length, dtype=np.int64).reshape(1, length, 1)
  if tangent.op == ExprOp.CONST and tangent.value is not None:
    local_support = np.zeros(unique_j.shape, dtype=bool)
    local_support[color, rows] = True
    indices = c_arr[..., None] * outer_size + start + it_arr[..., None] * stride + unique_j[list(active)][None, None, :, :]
    coefficients = tangent.value.reshape(-1)[indices]
    coefficients = np.where(local_support[list(active)][None, None, :, :], coefficients, 0)
    chosen = coefficients != 0
    if not chosen.any():
      return total
    sources = np.broadcast_to(np.arange(length * len(active) * width).reshape(1, length, len(active), width), chosen.shape)[chosen]
    targets = np.broadcast_to(np.arange(nseed * length * width).reshape(nseed, length, 1, width), chosen.shape)[chosen]
    weights = None if (coefficients[chosen] == 1).all() else Expr.const(coefficients[chosen], dtype=mapped.type.dtype)
    term = move_mask(
      mapped,
      lambda t: _scatter_zero(gather(t, sources) if weights is None else weights * gather(t, sources), targets, (nseed, length * width)),
    )
    return term if total is None else _accumulate(total, term)

  mapped_3d = move_mask(mapped, lambda t: t.reshape((length, len(active), width)))
  for pos, c_local in enumerate(active):
    flat_idx = (c_arr * outer_size + start + it_arr * stride + unique_j[c_local].reshape(1, 1, width)).reshape(-1)
    gathered = move_mask(tangent, lambda t: gather(t, flat_idx).reshape((nseed, length, width)))
    if _prunable_support(gathered) == frozenset():
      continue
    mapped_slice = move_mask(mapped_3d, lambda t: t[:, pos, :].reshape((1, length, width)))
    contribution = move_mask(
      _masked(gathered, lambda coefficient: _masked(mapped_slice, lambda inner: cast_expr(coefficient, mapped.type.dtype) * inner)),
      lambda t: t.reshape((nseed, length * width)),
    )
    total = contribution if total is None else _accumulate(total, contribution)
  return total


def _vmap_jvp_outputs(
  expr: Expr, outputs: tuple[int, ...], tangents: Sequence[Expr | None], nseed: int, *, pushforward: _Pushforward
) -> dict[int, Expr]:
  """Differentiate sibling results together in one helper invocation."""
  active = {i: t for i, t in enumerate(tangents) if t is not None and _map_reads_tangent(expr, i, t)}
  callee = expr.attrs["callee"]
  reads = {i: _reads(callee, i) for i in outputs}
  outputs = tuple(i for i, used in reads.items() if any(used[j] for j in active))
  if not outputs:
    return {}
  if len(outputs) == 1:
    (i,) = outputs
    selected = tuple(active.get(j) if used else None for j, used in enumerate(reads[i]))
    return {i: _vmap_jvp_many(_sibling(expr, i), selected, nseed, pushforward=pushforward)}
  length = expr.attrs["length"]
  maps: list[Expr] = []
  results: dict[int, Expr] = {}
  unmasked: dict[int, Expr] = {}
  runtime_groups: list[tuple[dict[int, Expr], Expr | None]] = []

  def add_tangents(
    indices: tuple[int, ...],
    fn: ConcreteFunction[Any, Any],
    specs: list[tuple[Expr, int, int]],
    *,
    guard: Expr | None = None,
    rows: tuple[int, ...] | None = None,
  ) -> None:
    count = nseed if rows is None else len(rows)
    for i, mapped in zip(indices, _mapped_tangents(fn, length, specs, maps), strict=True):
      width = callee.results[i].type.storage_size
      if guard is not None:
        aligned = move_mask(mapped, lambda t: t.reshape((length, count, width)))
        mapped = where(guard, aligned, zeros_like(aligned))
      term = move_mask(mapped, lambda t: t.reshape((length, count, width)).transpose((1, 0, 2)).reshape((count, length * width)))
      if rows is not None and count != nseed:
        slots = (np.asarray(rows)[:, None] * length * width + np.arange(length * width)).reshape(-1)
        term = move_mask(term, lambda t: _scatter_zero(t.ravel(), slots, (nseed, length * width)))
      results[i] = _accumulate(results[i], term) if i in results else term

  for formal, tangent in active.items():
    indices = tuple(i for i in outputs if reads[i][formal])
    if not indices:
      continue
    inp = callee.inputs[formal]
    if inp.type.storage_size > 1:
      periodic = _periodic_seed_tiles(
        tangent, nseed, expr.args[formal].size, expr.attrs["starts"][formal], expr.attrs["strides"][formal], inp.type.storage_size, length
      )
      if periodic is not None:
        tiles, period = periodic
        tiles = tiles[:period]
        nonzero = tiles != 0
        if np.any(nonzero.any(axis=2) & ~nonzero.all(axis=2)):
          if period == 1:
            seed = tiles[0].reshape((nseed, *inp.type.storage_shape))
            fn, args, _, rows = _call_jvp_many_function(callee, indices, (formal,), nseed, (seed,), pushforward=pushforward)
            add_tangents(indices, fn, [map_window(expr, i) for i in args], rows=rows)
          else:
            fn, specs = _periodic_map_helper(expr, indices, formal, tiles, pushforward)
            add_tangents(indices, fn, specs)
          continue
    local = _local_seed_colors(callee, indices, formal, nseed)
    if local is not None:
      masks, colors = local
      basis = _local_seed_basis(inp, colors)
      fn, args, _, present = _call_jvp_many_function(callee, indices, (formal,), basis.shape[0], (basis,), pushforward=pushforward)
      specs = [map_window(expr, i) for i in args]
      for i, mask, mapped in zip(indices, masks, _mapped_tangents(fn, length, specs, maps), strict=True):
        recovered = _recover_local_jvp(expr, formal, tangent, nseed, mapped, mask, colors, present, results.get(i))
        if recovered is not None:
          results[i] = recovered
      continue

    seed = _map_seed_buffer(expr, formal, tangent, nseed)
    compact = values(tangent)
    if compact.op == ExprOp.CONST and compact.support is not None and len(compact.support) < compact.size:
      # Runtime windows must guard the zeros that constant-seed specialization would fold away.
      seed = where(cast_expr(seed, dtypes.bool_), seed, zeros_like(seed))
    if _mask_of(seed) is None:
      unmasked[formal] = seed
    else:
      # Custom rules and conditionals consume numeric seeds. Guard wholly inactive directions on return.
      width = inp.type.storage_size
      guard = cast_expr(values(activity(seed)), dtypes.bool_).reshape((length, nseed, width)).any(axis=2, keepdims=True)
      runtime_groups.append(({formal: seed}, guard))
  if unmasked:
    runtime_groups.append((unmasked, None))
  for seeds, guard in runtime_groups:
    indices = tuple(i for i in outputs if any(reads[i][j] for j in seeds))
    fn, specs = _runtime_map_helper(expr, indices, seeds, nseed, pushforward)
    add_tangents(indices, fn, specs, guard=guard)
  if len({mapped.attrs["callee"] for mapped in maps}) > 1:
    replacements = _pack_jvp_maps(callee, maps, separate_results=True)
    return dict(zip(results, substitute_many(tuple(results.values()), replacements), strict=True))
  return results


def _vmap_jvp_many(
  expr: Expr,
  tangents: Sequence[Expr | None],
  nseed: int,
  *,
  pushforward: _Pushforward,
) -> Expr:
  callee = expr.attrs["callee"]
  output_idx = expr.attrs["output"]
  length = expr.attrs["length"]
  starts = expr.attrs["starts"]
  strides = expr.attrs["strides"]
  slice_size = callee.results[output_idx].type.storage_size

  maps: list[Expr] = []

  generic_seeds: dict[int, Expr] = {}
  ret: Expr | None = None
  for formal_idx, (actual_outer, actual_tan) in enumerate(zip(expr.args, tangents, strict=True)):
    if actual_tan is None or _is_zero_const(actual_tan):
      continue
    formal = callee.inputs[formal_idx]
    formal_size = formal.type.storage_size
    outer_size = actual_outer.size
    start = starts[formal_idx]
    stride = strides[formal_idx]

    # A constant tangent whose per-iteration tiles repeat with a short period (at most 8, and at
    # least twice, so a short horizon of distinct tiles is not unrolled) is baked into one
    # const-seed callee per tile: the 0/1 products fold inside the body and no seed table or
    # gather is emitted. Iteration ``it`` uses tile ``it % period``; residue class ``r`` is mapped
    # with start ``start + r * stride`` and stride ``stride * period``.
    periodic = _periodic_seed_tiles(actual_tan, nseed, outer_size, start, stride, formal_size, length)
    if periodic is not None:
      tiles, period = periodic
      n = length // period
      zero_rows = Expr.const(np.zeros((n, slice_size), dtype=expr.type.dtype.numpy()), dtype=expr.type.dtype)
      parts: list[Expr] = []
      for r in range(period):
        inner_fn, primal_arg_indices, active = _call_jvp_many_const_function(
          callee,
          output_idx,
          formal_idx,
          tiles[r].reshape((nseed, *formal.type.storage_shape)),
          pushforward=pushforward,
        )
        if not active:
          parts.append(Expr.const(np.zeros((nseed, n, slice_size), dtype=expr.type.dtype.numpy()), dtype=expr.type.dtype))
          continue
        primal_specs = [map_window(expr, i, r, period) for i in primal_arg_indices]
        mapped_3d = move_mask(_mapped_tangent(inner_fn, n, primal_specs, 0, maps), lambda t: t.reshape((n, len(active), slice_size)))
        if len(active) == nseed:
          parts.append(move_mask(mapped_3d, lambda t: t.transpose((1, 0, 2))))
        else:
          active_pos = {row: i for i, row in enumerate(active)}
          parts.append(
            move_mask(mapped_3d, lambda t: stack([t[:, active_pos[row], :] if row in active_pos else zero_rows for row in range(nseed)], axis=0))
          )
      if all(_is_zero_const(part) for part in parts):
        continue
      term = carry_masks(parts, lambda pieces: (pieces[0] if period == 1 else stack(pieces, axis=2)).reshape((nseed, length * slice_size)))
      ret = term if ret is None else _accumulate(ret, term)
      continue

    # Local coloring of the callee's Jacobian tile w.r.t. this formal. When this gives c_f < nseed
    # local colors, baking those local seeds into the per-iteration JVP callee yields a body of
    # size O(c_f) instead of O(nseed). The global compressed JVP is then assembled back by, for
    # each local color `c_local`, gathering the unique nonzero column of `actual_tan` for each
    # output row and multiplying with the per-iter compressed-JVP slice.
    local = _local_seed_colors(callee, (output_idx,), formal_idx, nseed)
    if local is not None:
      (mask,), colors = local
      basis = _local_seed_basis(formal, colors)
      inner_fn, primal_arg_indices, active = _call_jvp_many_const_function(callee, output_idx, formal_idx, basis, pushforward=pushforward)
      primal_specs = [map_window(expr, i) for i in primal_arg_indices]
      mapped = _mapped_tangent(inner_fn, length, primal_specs, 0, maps)
      ret = _recover_local_jvp(expr, formal_idx, actual_tan, nseed, mapped, mask, colors, active, ret)
      continue

    generic_seeds[formal_idx] = _map_seed_buffer(expr, formal_idx, actual_tan, nseed)
  if generic_seeds:
    inner_fn, specs = _runtime_map_helper(expr, (output_idx,), generic_seeds, nseed, pushforward)
    mapped_flat = _mapped_tangent(inner_fn, length, specs, 0, maps)
    term = move_mask(mapped_flat, lambda t: t.reshape((length, nseed, slice_size)).transpose((1, 0, 2)).reshape((nseed, length * slice_size)))
    ret = term if ret is None else _accumulate(ret, term)
  ret = Expr.const(np.zeros((nseed, *expr.shape), dtype=expr.type.dtype.numpy()), dtype=expr.type.dtype) if ret is None else ret
  replacements = _pack_jvp_maps(callee, maps)
  return substitute(ret, replacements) if replacements else ret


def _call_jvp_many(expr: Expr, tangents: Sequence[Expr | None], nseed: int, *, pushforward: _Pushforward) -> Expr:
  formals = tuple(i for i, tangent in enumerate(tangents) if tangent is not None and not _is_zero_const(tangent))
  if not formals:
    return _stored_result(
      Expr.const(np.zeros((nseed, *expr.type.storage_shape), dtype=expr.type.dtype.numpy()), dtype=expr.type.dtype), expr, (nseed,)
    )
  active_tangents = {i: t for i in formals if (t := tangents[i]) is not None}
  masked = tuple(i for i, t in active_tangents.items() if _mask_of(t) is not None)
  constants = tuple(values(t).value if values(t).op == ExprOp.CONST else None for t in active_tangents.values())
  fn, arg_indices, seed_indices, active = _call_jvp_many_function(
    expr.attrs["callee"], (expr.attrs["output"],), formals, nseed, constants, pushforward=pushforward, masked=masked
  )
  if not active:
    return _stored_result(
      Expr.const(np.zeros((nseed, *expr.type.storage_shape), dtype=expr.type.dtype.numpy()), dtype=expr.type.dtype), expr, (nseed,)
    )
  call_args = [call_argument(expr, i) for i in arg_indices] + [active_tangents[i] for i in seed_indices]
  call_args.extend(stop_gradient(cast_expr(values(activity(active_tangents[i])), dtypes.bool_)) for i in masked)
  outputs = fn._call(call_args)
  ret = outputs[0] if len(outputs) == 1 else _masked_seed(outputs[0], outputs[1])
  if len(active) != nseed:
    active_pos = {row: i for i, row in enumerate(active)}
    ret = move_mask(
      ret,
      lambda t: _stored_result(
        stack(
          [
            values(t)[active_pos[row]]
            if row in active_pos
            else Expr.const(np.zeros(expr.type.storage_shape, dtype=expr.type.dtype.numpy()), dtype=expr.type.dtype)
            for row in range(nseed)
          ],
          axis=0,
        ),
        expr,
        (nseed,),
      ),
    )
  return ret


def _substitute(expr: Expr, replacements: dict[int, Expr]) -> Expr:
  memo: dict[int, Expr] = {}
  for node in topo((expr,)):
    if node.id in replacements:
      memo[node.id] = replacements[node.id]
      continue
    args = tuple(memo[arg.id] for arg in node.args)
    memo[node.id] = (
      node
      if all(a is b for a, b in zip(args, node.args, strict=True))
      else Expr(node.op, args, node.type, node.name, node.value, dict(node.attrs), node.lowering)
    )
  return memo[expr.id]


def _vmap_adj_function(
  callee: ConcreteFunction[Any, Any], output_index: int, active_formals: tuple[int, ...], *, pullback: _Pullback, masked: bool = False
) -> _VmapAdjoint:
  key = HelperKey.of(callee, "adjoint", (output_index,), active_formals, masked=masked)
  cache = callee._memo.helpers
  if key not in cache:
    lam_name = f"lam:{callee.result_names[output_index]}"
    lam = _tangent_symbol(lam_name, callee.results[output_index])
    mask_name = f"mask:{callee.result_names[output_index]}"
    # The condition travels as nondifferentiable 0/1 values in the cotangent's dtype.
    mask = Expr(ExprOp.INPUT, type=TensorType(lam.type.storage_shape, lam.type.dtype), name=mask_name) if masked else None
    seed = lam if mask is None else _masked_seed(lam, cast_expr(mask, dtypes.bool_))
    grads = tuple(simplify_cse_fixpoint(grad) for grad in body_cotangents(callee, output_index, active_formals, seed, pullback))
    # One concatenated result needs one dtype: float64 holds every float32 and integer cotangent exactly.
    common = grads[0].type.dtype if len({grad.type.dtype for grad in grads}) == 1 else dtypes.float64
    parts = [cast_expr(values(grad), common).ravel() for grad in grads]
    if masked or any(_mask_of(grad) is not None for grad in grads):
      parts.extend(cast_expr(values(activity(grad)), common).ravel() for grad in grads)
    adj = callee._inherit_lowering(simplify_cse_fixpoint(concat(parts)))
    dep_memo: dict[tuple[int, int], bool] = {}
    arg_indices = tuple(i for i, inp in enumerate(callee.inputs) if _depends_on(adj, inp, dep_memo))
    inputs = tuple(callee.inputs[i] for i in arg_indices) + (lam,)
    input_names = tuple(callee.input_names[i] for i in arg_indices) + (lam_name,)
    if mask is not None:
      inputs += (mask,)
      input_names += (mask_name,)
    fn = ConcreteFunction._from_exprs(
      helper_name(callee, key), inputs, [adj], input_names, [f"adj:{callee.result_names[output_index]}"], role="adjoint"
    )
    cache[key] = (fn, arg_indices)
  return cast(_VmapAdjoint, cache[key])


def sweeps(result: Expr, wrts: Sequence[Expr], seeds: np.ndarray, pullback: _Pullback) -> tuple[Expr, ...]:
  """For each of ``wrts``, its adjoints from every sweep in turn, where sweep ``k`` seeds the stored entries ``seeds[k]`` of ``result`` selects."""
  adjoints = []
  for selected in seeds:
    # The condition keeps the entries of other sweeps out even where their partials are infinite.
    seed = _masked_seed(_full_like(1, result), Expr.const(selected.reshape(result.type.storage_shape), dtype=dtypes.bool_))
    adjoints.append(pullback((result,), wrts, (seed,)))
  return tuple(concat([values(adjoint).ravel() for adjoint in per_sweep]) for per_sweep in zip(*adjoints, strict=True))


def _call_sweeps_function(
  callee: ConcreteFunction[Any, Any], output: int, formals: tuple[int, ...], seeds: np.ndarray, *, pullback: _Pullback
) -> _VmapAdjoint:
  """A helper returning ``sweeps`` of one result, one output per formal, and the indices of the inputs it reads."""
  key = HelperKey.of(callee, "adjoint", (output,), formals, nseed=len(seeds), constants=((seeds.dtype.str, seeds.tobytes()),))
  cache = callee._memo.helpers
  if key not in cache:
    adjoints = sweeps(callee.results[output], tuple(callee.inputs[k] for k in formals), seeds, pullback)
    outputs = tuple(callee._inherit_lowering(simplify_cse_fixpoint(adjoint)) for adjoint in adjoints)
    used = set(topo(outputs))
    arg_indices = tuple(i for i, inp in enumerate(callee.inputs) if inp in used)
    fn = ConcreteFunction._from_exprs(
      helper_name(callee, key),
      tuple(callee.inputs[i] for i in arg_indices),
      outputs,
      tuple(callee.input_names[i] for i in arg_indices),
      tuple(f"adj:{callee.input_names[k]}" for k in formals),
      role="adjoint",
    )
    cache[key] = (fn, arg_indices)
  return cast(_VmapAdjoint, cache[key])


def _trajectory_size(loop: Expr) -> int:
  return loop.attrs["length"] * sum(inp.type.storage_size for inp in loop.attrs["callee"].inputs[: loop.attrs["n_carry"]])


def trajectory_over_limit(expr: Expr) -> bool:
  """Whether ``expr`` is a loop whose reverse sweep would store more than its ``max_trajectory``."""
  limit = expr.attrs.get("max_trajectory")
  return limit is not None and _trajectory_size(expr) > limit


def _loop_vjp(
  expr: Expr, cots: dict[int, Expr], wrts: Sequence[Expr], dep_memo: dict[tuple[int, int], bool], *, pullback: _Pullback
) -> list[tuple[Expr, Expr]]:
  if is_map(expr):
    return [
      contribution
      for output, cot in cots.items()
      for contribution in _vmap_vjp(
        _loop_node(expr.attrs["callee"], None, expr.args, dict(expr.attrs), output), cot, wrts, dep_memo, pullback=pullback
      )
    ]
  attrs = dict(expr.attrs)
  callee, cond = attrs.pop("callee"), attrs.pop("cond")
  attrs.pop("output")
  nc, length = attrs["n_carry"], attrs["length"]
  skip = nc + int(attrs["index"])
  live = {i if i < len(callee.results) else i - len(callee.results) - 1 for i in cots}
  masks = {}
  while True:
    reached = {i for i in range(nc) if callee.inputs[i].type.dtype.is_floating and any(_callee_mask(callee, out, i, masks).nnz for out in live)}
    if reached <= live:
      break
    live.update(reached)
  carries = tuple(i for i in range(nc) if i in live and callee.inputs[i].type.dtype.is_floating)
  outers = tuple(
    i
    for i in range(len(attrs["starts"]))
    if expr.args[nc + i].type.dtype.is_floating and any(_depends_on(expr.args[nc + i], wrt, dep_memo, through_stops=False) for wrt in wrts)
  )
  params = tuple(i for i in outers if attrs["strides"][i] == 0)
  sliced = tuple(i for i in outers if attrs["strides"][i] != 0)
  active = (*carries, *(skip + i for i in outers))
  selected = tuple(sorted(cots))
  conditions = {i: condition for i, cot in cots.items() if (condition := _condition(cot)) is not None}
  masked_steps = tuple(i for i in selected if i >= nc and i in conditions)
  masked = (masked_steps or True) if conditions else False
  key = HelperKey.of(callee, "adjoint", selected, active, n_carry=nc, broadcasts=params, index=attrs["index"], masked=masked)
  cache = callee._memo.helpers
  if key not in cache:
    names = set(callee.input_names)

    def fresh(name: str) -> str:
      while name in names:
        name += "_"
      names.add(name)
      return name

    def symbol(name: str, primal: Expr) -> Expr:
      return _tangent_symbol(fresh(name), primal)

    lams = {i: symbol(f"loop:lam:{i}", callee.inputs[i]) for i in carries}
    sums = {i: symbol(f"loop:sum:{i}", callee.inputs[skip + i]) for i in params}
    seeds = {
      i: symbol(f"loop:seed:{i}", callee.results[i] if i < len(callee.results) else callee.inputs[i - len(callee.results) - 1])
      for i in selected
      if i >= nc
    }
    running = {**lams, **{skip + i: total for i, total in sums.items()}}
    step_masks = {i: _condition_symbol(fresh(f"mask:{seeds[i].name}"), seeds[i]) for i in masked_steps}
    seeded = {i: _masked_seed(seed, step_masks[i]) if i in step_masks else seed for i, seed in seeds.items()}
    body_outputs = (*carries, *(i for i in selected if nc <= i < len(callee.results)))
    formals = tuple(callee.inputs[i] for i in active)
    primal_nodes = set(topo(callee.results))
    # A cotangent the caller did not send is inactive, so one with a condition gives every running cotangent one.
    running_masks = {i: _condition_symbol(fresh(f"mask:{total.name}"), total) for i, total in running.items()} if conditions else {}
    while True:
      totals = {i: _masked_seed(total, running_masks[i]) if i in running_masks else total for i, total in running.items()}
      body_seeds = tuple(totals[i] if i < nc else seeded[i] for i in body_outputs)
      if callee.rules is None or callee.rules.bwd is None:
        # Broadcasts start from their running cotangents, so one sweep over every result adds each contribution directly.
        outs = (*(callee.inputs[skip + i] for i in params), *(callee.results[i] for i in body_outputs))
        grads = dict(zip(active, pullback(outs, formals, (*(totals[skip + i] for i in params), *body_seeds)), strict=True))
      else:
        terms = [body_cotangents(callee, i, active, seed, pullback) for i, seed in zip(body_outputs, body_seeds, strict=True)]
        grads = {i: _sum_exprs(term[j] for term in terms) if terms else zeros_like(callee.inputs[i]) for j, i in enumerate(active)}
        for i in params:
          grads[skip + i] = totals[skip + i] + grads[skip + i]
      for i in carries:
        trajectory = len(callee.results) + 1 + i
        if trajectory in seeds:
          grads[i] = _accumulate(grads[i], seeded[trajectory])
      # Dropping a condition the body adds would let the next step multiply its zero by an infinite partial.
      found = [i for i in running if i not in running_masks and _hides_condition(grads[i], primal_nodes)]
      if not found:
        break
      running_masks.update({i: _condition_symbol(fresh(f"mask:{running[i].name}"), running[i]) for i in found})
    masked_running = tuple(i for i in running if i in running_masks)
    masked_slices = tuple(i for i in sliced if _mask_of(grads[skip + i]) is not None)
    outputs = (
      *(grads[i] for i in running),
      *(_live(grads[i]) for i in masked_running),
      *(grads[skip + i] for i in sliced),
      *(_live(grads[skip + i]) for i in masked_slices),
    )
    used = set(topo(outputs))
    history = tuple(carry for carry in callee.inputs[:nc] if carry in used)
    inputs = (
      *running.values(),
      *(running_masks[i] for i in masked_running),
      *callee.inputs[nc:skip],
      *history,
      *callee.inputs[skip:],
      *seeds.values(),
      *step_masks.values(),
    )
    fn = ConcreteFunction._from_exprs(
      helper_name(callee, key), inputs, outputs, [str(x.name) for x in inputs], [f"out{i}" for i in range(len(outputs))], role="adjoint"
    )
    cache[key] = (fn, masked_running, masked_slices)
  fn, masked_running, masked_slices = cast(_JVP, cache[key])
  if trajectory_over_limit(expr):
    raise ValueError(
      f"loop {callee.name!r} would store {_trajectory_size(expr)} trajectory elements, "
      f"exceeding max_trajectory={attrs['max_trajectory']}; use sc.custom_derivative"
    )
  initial = {i: cots.get(i, zeros_like(expr.args[i])) for i in carries}
  initial.update({skip + i: zeros_like(callee.inputs[skip + i]) for i in params})
  args = [*initial.values(), *(conditions[i] if i < nc and i in conditions else _live(initial[i]) for i in masked_running)]
  starts, strides = [], []
  formals = set(fn.inputs)
  for i, carry in enumerate(callee.inputs[:nc]):
    if carry in formals:
      args.append(_loop_node(callee, cond, expr.args, attrs, len(callee.results) + 1 + i))
      starts.append(0)
      strides.append(carry.type.storage_size)
  # The primal step number occupies the backward body's index formal.
  args += list(expr.args[nc : nc + len(attrs["starts"])])
  starts += list(attrs["starts"])
  strides += list(attrs["strides"])
  for i, value in (*((i, values(cots[i])) for i in selected if i >= nc), *((i, conditions[i]) for i in masked_steps)):
    seed = simplify_cse_fixpoint(value.ravel())
    formal = callee.results[i] if i < len(callee.results) else callee.inputs[i - len(callee.results) - 1]
    uniform = _uniform_value(seed.value) if seed.op == ExprOp.CONST and seed.value is not None else None
    args.append(seed if uniform is None else _uniform(uniform, (formal.type.storage_size,), dtype=seed.type.dtype))
    starts.append(0)
    strides.append(formal.type.storage_size if uniform is None else 0)
  if cond is not None:
    args.append(_loop_node(callee, cond, expr.args, attrs, len(callee.results)))
  else:
    args += list(expr.args[nc + len(attrs["starts"]) :])
  backward = {
    **attrs,
    "n_carry": len(carries) + len(params) + len(masked_running),
    "starts": tuple(starts),
    "strides": tuple(strides),
    "reverse": not attrs["reverse"],
  }

  backward.pop("max_trajectory", None)

  def result(i: int, mask: int | None) -> Expr:
    value = _loop_node(fn, None, tuple(args), backward, i)
    return value if mask is None else _masked_seed(value, _loop_node(fn, None, tuple(args), backward, mask))

  running = (*carries, *(skip + i for i in params))
  ret = []
  for j, i in enumerate(running):
    grad = result(j, len(running) + masked_running.index(i) if i in masked_running else None)
    if i < nc:
      ret.append((expr.args[i], grad))
      continue
    i -= skip
    entries = attrs["starts"][i] + np.arange(callee.inputs[skip + i].type.storage_size)
    shape = expr.args[nc + i].shape
    ret.append((expr.args[nc + i], move_mask(grad, lambda t: _scatter_zero(values(t).ravel(), entries, shape))))
  for j, i in enumerate(sliced):
    grad = result(backward["n_carry"] + j, backward["n_carry"] + len(sliced) + masked_slices.index(i) if i in masked_slices else None)
    entries = attrs["starts"][i] + np.arange(length)[:, None] * attrs["strides"][i] + np.arange(callee.inputs[skip + i].type.storage_size)
    shape = expr.args[nc + i].shape
    ret.append((expr.args[nc + i], move_mask(grad, lambda t: _scatter_zero(t, entries.reshape(-1), shape))))
  return ret


def _vmap_vjp(
  vmap_expr: Expr, cot: Expr, wrts: Sequence[Expr], dep_memo: dict[tuple[int, int], bool], *, pullback: _Pullback
) -> list[tuple[Expr, Expr]]:
  callee = vmap_expr.attrs["callee"]
  output_idx = vmap_expr.attrs["output"]
  length = vmap_expr.attrs["length"]
  if length == 0:
    return []
  starts = vmap_expr.attrs["starts"]
  strides = vmap_expr.attrs["strides"]
  slice_size = callee.results[output_idx].type.storage_size
  active_formals = tuple(
    k
    for k, arg in enumerate(vmap_expr.args)
    if arg.type.dtype.is_floating and any(_depends_on(arg, wrt, dep_memo, through_stops=False) for wrt in wrts)
  )
  if not active_formals:
    return []

  mask = cotangent_mask(_sample_stored(cot, cot.type))
  adj_fn, arg_indices = _vmap_adj_function(callee, output_idx, active_formals, pullback=pullback, masked=mask is not None)
  primal_specs = [(vmap_expr.args[i], starts[i], strides[i]) for i in arg_indices]
  seed_specs = [(cot, 0, slice_size)]
  if mask is not None:
    seed_specs.append(
      (stop_gradient(cast_expr(mask | Expr.const(np.zeros(cot.type.storage_shape, dtype=bool), dtype=dtypes.bool_), cot.type.dtype)), 0, slice_size)
    )
  mapped = _mapped_call(adj_fn, length, [*primal_specs, *seed_specs])
  adj_size = sum(callee.inputs[k].type.storage_size for k in active_formals)
  result_size = adj_fn.outputs[0].size
  carries_masks = result_size > adj_size
  ret: list[tuple[Expr, Expr]] = []
  offset = 0
  for k in active_formals:
    arg, start, stride = vmap_expr.args[k], starts[k], strides[k]
    formal_size = callee.inputs[k].type.storage_size
    assembled = []
    for part_offset in (offset, adj_size + offset) if carries_masks else (offset,):
      if formal_size == 0:
        vbar = zeros_like(arg)
      elif stride == 0:
        indices = np.asarray([it * result_size + part_offset + j for it in range(length) for j in range(formal_size)], dtype=np.int64)
        segments = gather(mapped, indices).reshape((length, formal_size))
        vbar = Expr.const(np.ones(length, dtype=mapped.type.dtype.numpy()), dtype=mapped.type.dtype) @ segments
        if start != 0 or formal_size != arg.size:
          vbar = _scatter_zero(vbar, start + np.arange(formal_size, dtype=np.int64), arg.shape)
      else:
        pieces: list[Expr] = []
        groups = -(-formal_size // stride)
        for group in range(groups):
          iterations = range(group, length, groups)
          indices = np.asarray([it * result_size + part_offset + j for it in iterations for j in range(formal_size)], dtype=np.int64)
          destinations = np.asarray([start + it * stride + j for it in iterations for j in range(formal_size)], dtype=np.int64)
          if indices.size:
            pieces.append(_scatter_zero(gather(mapped, indices), destinations, arg.shape))
        vbar = _sum_exprs(pieces)
      assembled.append(vbar)
    value = cast_expr(assembled[0], arg.type.dtype)
    vbar = where(assembled[1] > 0.0, value, zeros_like(arg)) if carries_masks else value
    ret.append((arg, vbar))
    offset += formal_size
  return ret


def _call_vjp(expr: Expr, cot: Expr, active: tuple[int, ...] | None, *, pullback: _Pullback) -> tuple[Expr, ...]:
  args = expr.args
  callee = expr.attrs["callee"]
  output_idx = expr.attrs["output"]
  callee_out = callee.results[output_idx]
  # Differentiate the callee body against a fresh cotangent symbol, then graft the real ``cot``
  # in via the same substitution that maps formals to actuals. Passing ``cot`` directly into the
  # inner vjp would make it part of the substituted graph: if the caller reuses a callee formal
  # symbol (the usual construction pattern), occurrences of that symbol *inside the cotangent*
  # would be rewritten to this call's actuals, corrupting the adjoint.
  lam = _tangent_symbol(f"lam:{callee.result_names[output_idx]}", callee_out)
  replacements = dict(zip((inp.id for inp in callee.inputs), args, strict=True))
  replacements[lam.id] = cot
  condition = _condition(cot)
  seed = lam
  if condition is not None:
    mask = Expr(ExprOp.INPUT, type=TensorType(lam.type.storage_shape, dtypes.bool_), name=f"mask:{callee.result_names[output_idx]}")
    replacements[mask.id] = condition
    seed = _masked_seed(lam, mask)
  indices = tuple(range(len(args))) if active is None else active
  grads = body_cotangents(callee, output_idx, indices, seed, pullback)
  adjoints = dict(zip(indices, grads, strict=True))
  return tuple(_substitute(adjoints[i], replacements) if i in adjoints else zeros_like(arg) for i, arg in enumerate(args))


def _sum_exprs(exprs: Iterable[Expr]) -> Expr:
  ret: Expr | None = None
  for expr in exprs:
    ret = expr if ret is None else ret + expr
  return as_expr(0.0) if ret is None else ret
