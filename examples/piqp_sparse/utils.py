"""What the other modules share: PIQP's infinity, C++-style extrema, masked norms, and named groups of values for Scaly loops and branches."""

from __future__ import annotations

import copy
import functools
import itertools
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

import scaly as sc

# PIQP_INF: a bound at or beyond it is absent.
INF = 1e30

F64 = sc.dtypes.float64
BOOL = sc.dtypes.bool_
I32 = sc.dtypes.int32
I64 = sc.dtypes.int64


def const_bool(value: bool) -> sc.Expr:
  return sc.const(np.array(value), dtype=BOOL)


def const_int(value: int) -> sc.Expr:
  """An int32 constant, the type of the status and of every counter."""
  return sc.const(np.array(value, dtype=np.int32), dtype=I32)


def index(values: Any) -> sc.Expr:
  """An int64 table read by ``sc.gather`` or ``sc.segment_sum``."""
  return sc.const(np.asarray(values, dtype=np.int64), dtype=I64)


def zeros(size: int) -> sc.Expr:
  return sc.const(np.zeros(size))


def to_float(mask: sc.Expr) -> sc.Expr:
  return sc.cast(mask, F64)


def _expr(x: Any) -> sc.Expr:
  return x if isinstance(x, sc.Expr) else sc.const(float(x))


def std_max(a: Any, b: Any) -> sc.Expr:
  """``std::max(a, b)``, which returns ``a`` when either is NaN, unlike ``sc.maximum``."""
  a, b = _expr(a), _expr(b)
  return sc.where(a < b, b, a)


def std_min(a: Any, b: Any) -> sc.Expr:
  """``std::min(a, b)``, which returns ``a`` when either is NaN."""
  a, b = _expr(a), _expr(b)
  return sc.where(b < a, b, a)


def empty_sparse(rows: int, cols: int) -> sc.Expr:
  """A sparse ``rows x cols`` matrix with no stored entries, as ``SparseMat::resize`` leaves it."""
  pattern, _ = sc.SparsityPattern((rows, cols), rows=(), cols=()).canonicalize()
  return sc.pack(sc.const(np.zeros(0)), pattern)


def check_input_data(
  n: int,
  p: int,
  m: int,
  P: sc.Expr | None = None,
  c: sc.Expr | None = None,
  A: sc.Expr | None = None,
  b: sc.Expr | None = None,
  G: sc.Expr | None = None,
  h_l: sc.Expr | None = None,
  h_u: sc.Expr | None = None,
  x_l: sc.Expr | None = None,
  x_u: sc.Expr | None = None,
  *,
  setup: bool = False,
) -> None:
  """The sizes of a QP's data, the ones ``setup`` and ``update`` check: each part given must fit ``n``, ``p`` and ``m``.

  With ``setup``, the parts a problem cannot leave out must also be given: ``b`` when there are
  equality constraints, and ``h_l`` or ``h_u`` when there are inequality constraints.
  """
  if P is not None and (P.shape[0] != n or P.shape[1] != n):
    raise ValueError("P must be square")
  if A is not None and (A.shape[0] != p or A.shape[1] != n):
    raise ValueError("A must have correct dimensions")
  if G is not None and (G.shape[0] != m or G.shape[1] != n):
    raise ValueError("G must have correct dimensions")
  if c is not None and c.shape[0] != n:
    raise ValueError("c must have correct dimensions")
  if (b is not None and b.shape[0] != p) or (setup and b is None and p > 0):
    raise ValueError("b must have correct dimensions")
  if h_l is not None and h_l.shape[0] != m:
    raise ValueError("h_l must have correct dimensions")
  if h_u is not None and h_u.shape[0] != m:
    raise ValueError("h_u must have correct dimensions")
  if setup and h_l is None and h_u is None and m > 0:
    raise ValueError("h_l or h_u should be provided")
  if x_l is not None and x_l.shape[0] != n:
    raise ValueError("x_l must have correct dimensions")
  if x_u is not None and x_u.shape[0] != n:
    raise ValueError("x_u must have correct dimensions")


def upper_triangular(P: sc.Expr) -> sc.Expr:
  """PIQP's ``P.triangularView<Upper>()``: the stored entries of ``P`` on and above the diagonal."""
  rows, cols = np.asarray(P.type.pattern.rows), np.asarray(P.type.pattern.cols)
  keep = np.flatnonzero(rows <= cols)
  pattern, _ = sc.SparsityPattern(P.shape, rows=tuple(rows[keep].tolist()), cols=tuple(cols[keep].tolist())).canonicalize()
  return sc.pack(sc.gather(P.values(), sc.const(keep, dtype=I64)), pattern)


def set_head(x: sc.Expr, source: sc.Expr, count: int) -> sc.Expr:
  """Eigen's ``x.head(count) = source.head(count)``: the rest of ``x`` keeps its values."""
  if count == 0:
    return x
  head = index(np.arange(count))
  return sc.index_set(x, head, sc.gather(source, head))


def inf_norm(x: sc.Expr) -> sc.Expr:
  """Eigen's ``lpNorm<Infinity>``, zero for an empty vector."""
  return sc.const(0.0) if x.size == 0 else sc.norm_inf(x)


def masked_min(x: sc.Expr, mask: sc.Expr) -> sc.Expr:
  """The smallest entry of ``x`` where ``mask`` holds, ``inf`` when none does."""
  return sc.const(np.inf) if x.size == 0 else sc.where(mask, x, np.inf).min()


def all_true(mask: sc.Expr) -> sc.Expr:
  return const_bool(True) if mask.size == 0 else (to_float(mask).min() > 0.5)


def all_finite(*vectors: sc.Expr) -> sc.Expr:
  """Eigen's ``allFinite`` over several vectors."""
  return functools.reduce(lambda a, b: a & b, (all_true(sc.isfinite(v)) for v in vectors))


def any_true(mask: sc.Expr) -> sc.Expr:
  return const_bool(False) if mask.size == 0 else (to_float(mask).max() > 0.5)


_names = itertools.count()


def unique_name(stem: str) -> str:
  """A Function name no other generated Function shares."""
  return f"{stem}_{next(_names)}"


@dataclass(frozen=True)
class Layout:
  """Named values as one Scaly tree: ``sc.group`` takes at most eight parts, so wider layouts nest."""

  names: tuple[str, ...]
  types: tuple[sc.TensorType, ...]
  # Names in one Function's inputs and outputs must differ, so two layouts that share a name,
  # such as the data's c and the scaling's c, declare theirs under different prefixes.
  prefix: str = ""

  @classmethod
  def of(cls, values: Mapping[str, sc.Expr], prefix: str = "") -> Layout:
    return cls(tuple(values), tuple(v.type for v in values.values()), prefix)

  def tree(self) -> Any:
    # A sparse value crosses a loop or branch in the graph's own row-major order.
    declare = lambda name, type_: sc.arg(self.prefix + name, type_, layout="csr" if type_.pattern is not None else None)
    return _nest([declare(name, type_) for name, type_ in zip(self.names, self.types, strict=True)], sc.group)

  def pack(self, values: Mapping[str, Any]) -> Any:
    return _nest([values[name] for name in self.names], lambda *parts: parts)

  def unpack(self, tree: Any) -> dict[str, sc.Expr]:
    return dict(zip(self.names, _flatten(tree), strict=True))


def _nest(parts: list[Any], group: Callable[..., Any]) -> Any:
  while len(parts) > 8:
    parts = [group(*parts[i : i + 8]) if len(parts[i : i + 8]) > 1 else parts[i] for i in range(0, len(parts), 8)]
  return group(*parts)


def _flatten(tree: Any) -> list[sc.Expr]:
  if isinstance(tree, tuple):
    return [leaf for part in tree for leaf in _flatten(part)]
  return [tree]


def branch(
  selector: sc.Expr,
  operands: Mapping[str, sc.Expr],
  if_false: Callable[[dict[str, sc.Expr]], Mapping[str, sc.Expr]],
  if_true: Callable[[dict[str, sc.Expr]], Mapping[str, sc.Expr]],
  outputs: Layout,
  name: str,
) -> dict[str, sc.Expr]:
  """``sc.cond`` over named operands: only the selected function runs in the generated code."""
  inputs = Layout.of(operands, "in_")
  outputs = Layout(outputs.names, outputs.types, "out_")

  def make(fn: Callable[[dict[str, sc.Expr]], Mapping[str, sc.Expr]], stem: str) -> sc.Function:
    @sc.function(inputs.tree(), outputs=outputs.tree(), name=unique_name(stem))
    def traced(tree: Any) -> Any:
      return outputs.pack(fn(inputs.unpack(tree)))

    return traced

  result = sc.cond(selector, (make(if_false, f"{name}_no"), make(if_true, f"{name}_yes")), inputs.pack(operands))
  return outputs.unpack(result)


def loop(
  keep_going: Callable[[dict[str, sc.Expr], dict[str, sc.Expr]], sc.Expr],
  step: Callable[[dict[str, sc.Expr], dict[str, sc.Expr]], Mapping[str, sc.Expr]],
  state: Mapping[str, sc.Expr],
  params: Mapping[str, sc.Expr],
  max_iter: int,
  name: str,
) -> dict[str, sc.Expr]:
  """``sc.while_loop`` over a named state, with named parameters every step reads whole."""
  carry, fixed = Layout.of(state, "carry_"), Layout.of(params, "param_")
  go = sc.arg("go", sc.TensorType((), BOOL))
  if params:

    @sc.function(carry.tree(), fixed.tree(), outputs=go, name=unique_name(f"{name}_cond"))
    def cond(tree: Any, param_tree: Any) -> sc.Expr:
      return keep_going(carry.unpack(tree), fixed.unpack(param_tree))

    @sc.function(carry.tree(), fixed.tree(), outputs=carry.tree(), name=unique_name(f"{name}_body"))
    def body(tree: Any, param_tree: Any) -> Any:
      return carry.pack(step(carry.unpack(tree), fixed.unpack(param_tree)))

    final, _ = sc.while_loop(cond, body, (carry.pack(state),), max_iter=max_iter, params=(fixed.pack(params),))
  else:

    @sc.function(carry.tree(), outputs=go, name=unique_name(f"{name}_cond"))
    def cond_alone(tree: Any) -> sc.Expr:
      return keep_going(carry.unpack(tree), {})

    @sc.function(carry.tree(), outputs=carry.tree(), name=unique_name(f"{name}_body"))
    def body_alone(tree: Any) -> Any:
      return carry.pack(step(carry.unpack(tree), {}))

    final, _ = sc.while_loop(cond_alone, body_alone, (carry.pack(state),), max_iter=max_iter)
  return carry.unpack(final)


def declare(groups: tuple[dict[str, sc.Expr], ...]) -> tuple[Any, tuple[tuple[sc.Expr, ...], ...]]:
  """The ``sc.arg`` declarations of named values, one ``sc.group`` per dict, and the values in the same nesting.

  Each value is declared with its name and its own type. A sparse value crosses a loop or a
  branch in row-major order, the order its values are stored in.
  """
  args = sc.group(
    *(
      sc.group(*(sc.arg(name, value.type, layout="csr" if value.type.pattern is not None else None) for name, value in group.items()))
      for group in groups
    )
  )
  return args, tuple(tuple(group.values()) for group in groups)


def with_values(obj: Any, **values: sc.Expr) -> Any:
  """A copy of ``obj`` with these attributes set: how a loop body or branch holds its inputs, since it sees only its arguments."""
  obj = copy.copy(obj)
  for name, value in values.items():
    setattr(obj, name, value)
  return obj


def get_fields(objects: Any, fields: Mapping[str, tuple[str, ...]]) -> dict[str, sc.Expr]:
  """The attributes listed in ``fields`` (member name to attribute names) of ``objects``' members, named ``member__attribute``."""
  return {f"{member}__{name}": getattr(getattr(objects, member), name) for member, names in fields.items() for name in names}


def set_fields(objects: Any, values: Mapping[str, sc.Expr]) -> None:
  """Set the values named ``member__attribute`` on ``objects``' members: the inverse of ``get_fields``."""
  for key, value in values.items():
    member, name = key.split("__")
    setattr(getattr(objects, member), name, value)


def ones_at(size: int, idx: np.ndarray) -> sc.Expr:
  """A vector of ``size`` zeros with ones at ``idx``, both known when the solver is generated: Eigen's ``setZero`` and a loop setting ones."""
  values = np.zeros(size)
  values[idx] = 1.0
  return sc.const(values)
