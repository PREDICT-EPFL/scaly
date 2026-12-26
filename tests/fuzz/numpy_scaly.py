"""A stand-in for ``scaly`` that runs the text of a random program in NumPy, one operation at a time."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

_choose: Callable[[Any], Any] | None = None  # what `along` does with a choice


def _choice(value: Any) -> Any:
  """A value that changes in jumps, such as a comparison or a rounded number."""
  return value if _choose is None else _choose(value)


class Array(np.ndarray):
  """A NumPy array with the methods of ``Expr`` that random programs use. A scalar stays an array of rank zero."""

  def __array_wrap__(self, array: np.ndarray, context: Any = None, return_scalar: bool = False) -> Array:
    return _array(_choice(array) if array.dtype == bool else array)

  def block(self) -> Array:
    return self

  scalar = block

  def abs(self) -> Array:
    return _array(np.abs(self) if _exact(self) else _choice(np.sign(self.real)) * self)

  def max(self, axis: int | None = None) -> Array:  # ty: ignore[incompatible-method-override]
    return _array(np.max(np.asarray(self), axis)) if _exact(self) else self._share(np.max(np.asarray(self.real), axis, keepdims=True), axis)

  def min(self, axis: int | None = None) -> Array:  # ty: ignore[incompatible-method-override]
    return _array(np.min(np.asarray(self), axis)) if _exact(self) else self._share(np.min(np.asarray(self.real), axis, keepdims=True), axis)

  def _share(self, extreme: np.ndarray, axis: int | None) -> Array:
    """The mean of the entries equal to ``extreme``, which is how a maximum shares its derivative among ties."""
    held = np.asarray(self.real == extreme)
    mean = np.sum(np.asarray(self) * _choice(held / held.sum(axis, keepdims=True)), axis)
    return _array(mean - mean.real + extreme.reshape(mean.shape))  # a mean of equal values can round to another one

  def floor(self) -> Array:
    return _array(_choice(np.floor(self.real)))

  def ceil(self) -> Array:
    return _array(_choice(np.ceil(self.real)))

  def sin(self) -> Array:
    return _array(np.sin(self))

  def tanh(self) -> Array:
    return _array(np.tanh(self))

  def sqrt(self) -> Array:
    return _array(np.sqrt(self))

  def exp(self) -> Array:
    return _array(np.exp(self))

  def cast(self, dtype: str) -> Array:
    if dtype == "int64":
      return _array(_choice(self.real.astype(dtype)))
    return self if self.dtype.kind == "c" else _array(self.astype(dtype))


def _array(x: Any) -> Array:
  return np.asarray(x).view(Array)


def _exact(x: np.ndarray) -> bool:
  return _choose is None or x.dtype.kind not in "fc"


def along(body: Callable, xs: Sequence[np.ndarray], ds: Sequence[np.ndarray | None]) -> tuple[list[np.ndarray], list[np.ndarray]]:
  """The results of ``body`` at ``xs``, and their derivatives along ``ds``.

  The derivative is the imaginary part of the results for ``x + i h d``, over ``h``. No difference is taken, so ``h`` can be
  small enough to be exact. The second run repeats the choices of the first, since a complex number has no order.
  """
  global _choose
  made: list[Any] = []
  h = 1e-30
  runs = []
  try:
    for step in (0, h):
      again = iter(made)
      _choose = (lambda value: made.append(value) or value) if not step else (lambda value, again=again: next(again))
      out = body(*(_array(x if d is None or not step else x + 1j * step * d) for x, d in zip(xs, ds, strict=True)))
      runs.append([np.asarray(y) for y in (out if isinstance(out, tuple) else (out,))])
  finally:
    _choose = None
  return runs[0], [y.imag / h for y in runs[1]]


def function(body: Callable) -> Callable:
  return body


def const(x: Any) -> Array:
  return _array(x)


def tup(*xs: Array) -> tuple[Array, ...]:
  return xs


def where(cond: Array, yes: Array, no: Array) -> Array:
  return _array(np.where(cond, yes, no))


def maximum(x: Array, y: Any) -> Array:
  if _exact(x):
    return np.maximum(x, y)
  share = _choice((np.sign(x.real - np.real(y)) + 1) / 2)  # half at a tie
  return _array(share * x + (1 - share) * y)


def minimum(x: Array, y: Any) -> Array:
  return np.minimum(x, y) if _exact(x) else -maximum(-x, -y)


def equal(x: Array, y: Any) -> Array:
  return np.equal(x, y)


def not_equal(x: Array, y: Any) -> Array:
  return np.not_equal(x, y)


def stack(xs: list[Array], *, axis: int) -> Array:
  return _array(np.stack(xs, axis))


def concat(xs: tuple[Array, ...], *, axis: int) -> Array:
  return _array(np.concatenate(xs, axis))


def flip(x: Array, *, axis: int) -> Array:
  return _array(np.flip(x, axis))


def gather(x: Array, indices: Any, *, axis: int) -> Array:
  return _array(np.take(x, indices, axis))


def scatter(base: Array, indices: Any, value: Array, *, axis: int, combine: str) -> Array:
  out, indices = np.moveaxis(np.array(base, np.result_type(base, value)), axis, 0), np.asarray(indices)
  rows = np.moveaxis(value, axis, 0) if indices.ndim else [value]
  for at, row in zip(indices.reshape(-1), rows, strict=True):
    out[at] = row if combine == "set" else out[at] + row
  return _array(np.moveaxis(out, 0, axis))


class broadcast:  # noqa: N801 -- it stands in for ``sc.broadcast``
  def __init__(self, x: Array) -> None:
    self.x = x


def _row(x: Any, k: int) -> Array:
  return x.x if isinstance(x, broadcast) else _array(x[k])


def _stack(rows: list[Any]) -> Any:
  return tuple(_stack(list(column)) for column in zip(*rows, strict=True)) if isinstance(rows[0], tuple) else _array(np.stack(rows))


def vmap(body: Callable, length: int) -> Callable:
  return lambda *xs: _stack([body(*(_row(x, k) for x in xs)) for k in range(length)])


def scan(body: Callable, init: Any, xs: tuple = (), *, length: int, trip: Any = None, index: bool = False, reverse: bool = False) -> Any:
  def step(carry: tuple, k: int) -> tuple:
    out = body(*carry, *([_array(np.int64(k))] if index else []), *(_row(x, k) for x in xs))
    return out if isinstance(out, tuple) else (out,)

  carry = init if isinstance(init, tuple) else (init,)
  steps = length if trip is None else min(max(int(trip), 0), length)
  ys = [[np.zeros_like(y)] * length for y in step(carry, 0)[len(carry) :]]
  for k in reversed(range(steps)) if reverse else range(steps):
    out = step(carry, k)
    carry = out[: len(carry)]
    for y, row in zip(ys, out[len(carry) :], strict=True):
      y[k] = row
  return (carry if isinstance(init, tuple) else carry[0]), tuple(_array(np.stack(y)) for y in ys)


def while_loop(cond: Callable, body: Callable, init: Array, *, max_iter: int, params: tuple = (), index: bool = False) -> tuple[Array, Array]:
  k = 0
  while k < max_iter:
    args = (init, *([_array(np.int64(k))] if index else []), *params)
    if not cond(*args):
      break
    init, k = body(*args), k + 1
  return init, _array(np.int64(k))


def cond(selector: Array, branches: tuple[Callable, ...], *operands: Array) -> Any:
  return branches[min(max(int(selector), 0), len(branches) - 1)](*operands)
