"""What every module shares, whatever the backend: PIQP's infinity, C++-style extrema, masked norms, and named groups of values for Scaly loops and branches."""

from __future__ import annotations

import contextlib
import contextvars
import copy
import functools
import itertools
from collections.abc import Callable, Generator, Iterator, Mapping
from dataclasses import dataclass
from typing import Annotated, Any

import numpy as np

import scaly as sc

# PIQP_INF: a bound at or beyond it is absent.
INF = 1e30

F64 = sc.dtypes.float64
BOOL = sc.dtypes.bool_
I32 = sc.dtypes.int32
I64 = sc.dtypes.int64


def unset() -> Any:
  """The default of a member that ``resize``, ``init`` or the solve sets before it is read, as PIQP sizes its members there.

  It is ``None`` until then, typed as what the member will hold, so that no use needs a check for ``None``.
  """
  return None


def const_bool(value: bool) -> sc.Expr:
  return sc.const(np.array(value), dtype=BOOL)


def const_int(value: int) -> sc.Expr:
  """An int32 constant, the type of the status and of every counter."""
  return sc.const(np.array(value, dtype=np.int32), dtype=I32)


def index(values: Any) -> sc.Expr:
  """An int64 table read by ``sc.gather`` or ``sc.segment_sum``."""
  return sc.const(np.asarray(values, dtype=np.int64), dtype=I64)


def transpose(M: sc.Expr) -> sc.Expr:
  """``M^T``, as ``AT`` and ``GT`` store ``A`` and ``G``: the default `Problem.transpose`."""
  return M.T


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


def set_head(x: sc.Expr, source: sc.Expr, count: int) -> sc.Expr:
  """Eigen's ``x.head(count) = source.head(count)``: the rest of ``x`` keeps its values."""
  if count == 0:
    return x
  head = index(np.arange(count))
  return sc.index_set(x, head, sc.gather(source, head))


def at_rows(v: sc.Expr, idx: np.ndarray) -> sc.Expr:
  """The entries of ``v``, a vector over the rows of ``G``, at the rows ``idx`` of one side's finite bounds."""
  if len(idx) == v.shape[0]:
    return v
  return sc.gather(v, index(idx)) if len(idx) > 0 else zeros(0)


def on_rows(v: sc.Expr, idx: np.ndarray, m: int) -> sc.Expr:
  """One side's vector, entry ``i`` for row ``idx[i]``, as a vector over the ``m`` rows of ``G``, zero on the others."""
  if len(idx) == m:
    return v
  return sc.index_set(zeros(m), index(idx), v) if len(idx) > 0 else zeros(m)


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


_names: contextvars.ContextVar[Iterator[int]] = contextvars.ContextVar("_names", default=itertools.count())


def unique_name(stem: str) -> str:
  """A Function name no other Function of the same solver shares (see `fresh_names`)."""
  return f"{stem}_{next(_names.get())}"


@contextlib.contextmanager
def fresh_names() -> Generator[None]:
  """Number `unique_name`'s names from zero while the block runs.

  A solver built in the block names its Functions the same in every process, whatever was built
  before it, so the JIT's cache recognizes it.
  """
  token = _names.set(itertools.count())
  try:
    yield
  finally:
    _names.reset(token)


@dataclass(frozen=True)
class Layout:
  """Named values as one Scaly tree: ``sc.Tup.of`` takes at most eight parts, so wider layouts nest."""

  names: tuple[str, ...]
  types: tuple[sc.TensorType, ...]
  # Names in one Function's inputs and outputs must differ, so two layouts that share a name,
  # such as the data's c and the scaling's c, declare theirs under different prefixes.
  prefix: str = ""

  @classmethod
  def of(cls, values: Mapping[str, sc.Expr], prefix: str = "") -> Layout:
    return cls(tuple(values), tuple(v.type for v in values.values()), prefix)

  def annotation(self) -> Any:
    # A sparse value crosses a loop or branch in the graph's own row-major order.
    declare = lambda name, type_: Annotated[sc.AnyTensor, type_, self.prefix + name, sc.CSR if type_.pattern is not None else sc.RowMajor]
    return _nest([declare(name, type_) for name, type_ in zip(self.names, self.types, strict=True)], sc.Tup.of)

  def pack(self, values: Mapping[str, Any]) -> Any:
    return _nest([values[name] for name in self.names], lambda *parts: parts)

  def unpack(self, tree: Any) -> dict[str, sc.Expr]:
    return dict(zip(self.names, _flatten(tree), strict=True))


class Outlined:
  """A function generated once and called from every place that uses it, as a C function is, rather than traced into each caller.

  ``fn`` maps named inputs to named outputs. The first call traces it; every later call passes
  inputs of the same names and types and calls the same Function, which the generated C defines
  once.
  """

  def __init__(self, fn: Callable[[dict[str, sc.Expr]], Mapping[str, sc.Expr]], name: str) -> None:
    self._fn, self._name = fn, name
    self._function: sc.Function | None = None
    self._inputs: Layout | None = None
    self._outputs: list[str] = []

  def __call__(self, inputs: Mapping[str, sc.Expr]) -> dict[str, sc.Expr]:
    # a constant and a computed value of one type call the same Function
    layout = Layout(tuple(inputs), tuple(sc.TensorType(v.type.shape, v.type.dtype, pattern=v.type.pattern) for v in inputs.values()), "in_")
    if self._function is None:
      self._inputs = layout
      names = self._outputs

      def body(tree: Any) -> Any:
        out = self._fn(layout.unpack(tree))
        names.extend(out)
        return _nest([out[name] for name in names], lambda *parts: parts)

      self._function = sc.Function.build(body, (layout.annotation(),), name=unique_name(self._name))
    elif layout != self._inputs:
      raise ValueError(f"{self._name}: called with other inputs than at its first call")
    return dict(zip(self._outputs, _flatten(self._function(layout.pack(inputs))), strict=True))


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
    def traced(tree: Any) -> Any:
      return outputs.pack(fn(inputs.unpack(tree)))

    return sc.Function.build(traced, (inputs.annotation(),), outputs.annotation(), unique_name(stem))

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
  carry_tree = carry.annotation()
  go = Annotated[sc.DenseTensor, sc.TensorType((), BOOL), "go"]
  if params:

    def cond(tree: Any, param_tree: Any) -> sc.Expr:
      return keep_going(carry.unpack(tree), fixed.unpack(param_tree))

    def body(tree: Any, param_tree: Any) -> Any:
      return carry.pack(step(carry.unpack(tree), fixed.unpack(param_tree)))

    inputs = (carry_tree, fixed.annotation())
    condition = sc.Function.build(cond, inputs, go, unique_name(f"{name}_cond"))
    iteration = sc.Function.build(body, inputs, carry_tree, unique_name(f"{name}_body"))
    final, _ = sc.while_loop(condition, iteration, (carry.pack(state),), max_iter=max_iter, params=(fixed.pack(params),))
  else:

    def cond_alone(tree: Any) -> sc.Expr:
      return keep_going(carry.unpack(tree), {})

    def body_alone(tree: Any) -> Any:
      return carry.pack(step(carry.unpack(tree), {}))

    condition = sc.Function.build(cond_alone, (carry_tree,), go, unique_name(f"{name}_cond"))
    iteration = sc.Function.build(body_alone, (carry_tree,), carry_tree, unique_name(f"{name}_body"))
    final, _ = sc.while_loop(condition, iteration, (carry.pack(state),), max_iter=max_iter)
  return carry.unpack(final)


def declare(groups: tuple[dict[str, sc.Expr], ...]) -> tuple[Any, tuple[Any, ...]]:
  """The ``tensor`` declarations of named values, one ``sc.Tup.of`` per dict, and the values in the same nesting.

  Each value is declared with its name and its own type. A sparse value crosses a loop or a
  branch in row-major order, the order its values are stored in. A dict of more than eight values
  nests, as `Layout` does, since ``sc.Tup.of`` takes at most eight parts.
  """
  args = sc.Tup.of(
    *(
      _nest(
        [Annotated[sc.AnyTensor, value.type, name, sc.CSR if value.type.pattern is not None else sc.RowMajor] for name, value in group.items()],
        sc.Tup.of,
      )
      for group in groups
    )
  )
  return args, tuple(_nest(list(group.values()), lambda *parts: parts) for group in groups)


def named(groups: list[list[str]], tree: Any) -> dict[str, sc.Expr]:
  """The values of a loop's or a branch's nested argument, by name: ``groups`` lists the names of each group."""
  return {name: value for names, values in zip(groups, tree) for name, value in zip(names, _flatten(values), strict=True)}


def nested(groups: list[list[str]], values: dict[str, sc.Expr]) -> tuple[Any, ...]:
  """Named values in the nesting of a loop's or a branch's argument: the inverse of ``named``."""
  return tuple(_nest([values[name] for name in names], lambda *parts: parts) for names in groups)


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
