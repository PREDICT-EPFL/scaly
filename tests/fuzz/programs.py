"""Draw random Scaly programs as source text.

No operation of a drawn program rounds: every entry is a multiple of a power of two, and a value whose bound does not fit
its dtype is not drawn. NumPy must therefore agree with the compiled program exactly, whatever the order of a sum or the
use of fused multiply-adds. Only a smooth program, which is meant for derivatives, may round its values.

A program is text so that a failure can be read, and pasted into a test. To cover a new operation, add one ``@op`` function.
It picks its operands with ``pick``, which finds none where nothing fits, writes the operation as text, and hands it to ``let``
with the kind of the result. The bound of that kind must hold for every value the operands can have. ``let`` leaves out a
statement whose values might not fit their dtype. An operation that starts a function gets its operands from ``arguments``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
import math
from random import Random
import re

import numpy as np

EXACT = {"float64": 2**50, "float32": 2**22, "int64": 2**50, "bool": 1}
SMOOTH = {**EXACT, "float64": 2**20, "float32": 2**12}  # leaves digits for the derivatives
SMALL = 64  # the bound of what enters and leaves a nested function


@dataclass(frozen=True)
class Kind:
  """What is known of a value without running the program: each entry is a multiple of ``2**-bits`` and at most ``bound``."""

  shape: tuple[int, ...]
  bound: int = 4
  bits: int = 0
  dtype: str = "float64"

  def __str__(self) -> str:
    return f'T({self.shape}, "{self.dtype}")'

  @property
  def rank(self) -> int:
    return len(self.shape)


FLAG = Kind((), 1, 0, "bool")


def number(k: Kind) -> bool:
  return k.dtype != "bool"


def real(k: Kind) -> bool:
  return k.dtype.startswith("float")


def array(k: Kind) -> bool:
  return number(k) and k.rank > 0


def flag(k: Kind) -> bool:
  return k.dtype == "bool" and not k.rank


def index(k: Kind) -> bool:
  return k.dtype == "int64" and not k.rank


class Body:
  """The body of one function while it is drawn: its lines, and the kind of each name."""

  def __init__(self, random: Random, ops: list, functions: list[str], depth: int, smooth: bool) -> None:
    self.random, self.ops, self.functions, self.depth, self.smooth = random, ops, functions, depth, smooth
    self.offset = 0.3 if smooth else 0.0  # so that no comparison is with a limit that rounding reaches, such as 1 for tanh
    self.stored = random.choice([0, 3, 6])  # how many of ten arrays get storage of their own
    self.lines: list[str] = []
    self.kinds: dict[str, Kind] = {}

  def integer(self, low: int, high: int) -> int:
    return self.random.randint(low, high)

  def coin(self) -> bool:
    return self.random.random() < 0.5

  def one_of(self, *choices):
    return self.random.choice(choices)

  def pick(self, test: Callable[[Kind], bool]) -> str | None:
    """A value that fits, mostly one of the latest, so that a result depends on most of the program."""
    fits = [name for name in reversed(self.kinds) if test(self.kinds[name])]
    if not fits:
      return None
    k = self.integer(0, 3)
    return fits[k if k < min(3, len(fits)) else self.integer(0, len(fits) - 1)]

  def like(self, name: str) -> str:
    k = self.kinds[name]
    found = self.pick(lambda other: other.shape == k.shape and other.dtype == k.dtype)
    assert found is not None
    return found

  def let(self, text: str, kind: Kind) -> str | None:
    if kind.bound * 2**kind.bits > (SMOOTH if self.smooth else EXACT)[kind.dtype]:
      return None
    if array(kind) and self.integer(0, 9) < self.stored:
      text = f"({text}).block()"
    name = f"v{len(self.kinds)}"
    self.lines.append(f"{name} = {text}")
    self.kinds[name] = kind
    return name

  def small(self, name: str) -> str:
    """``name`` as a value that may enter or leave a function: of at most ``SMALL``, with no fraction unless it is smooth."""
    k = self.kinds[name]
    if k.bits and not self.smooth:
      name = self.let(f"{name}.floor()", replace(k, bits=0, bound=k.bound + 1)) or name
    if self.kinds[name].bound > SMALL:
      limit = f"{float(SMALL)}" if real(k) else f"{SMALL}"
      name = self.let(f"sc.minimum(sc.maximum({name}, -{limit}), {limit})", replace(k, bits=0, bound=SMALL)) or name
    return name

  def arguments(self, count: int, test: Callable[[Kind], bool]) -> tuple[list[str], list[Kind]]:
    """Up to ``count`` values to pass to a function, and the kinds of its parameters for them."""
    names = [self.small(x) for _ in range(count) if (x := self.pick(test))]
    return names, [replace(self.kinds[name], bound=SMALL, bits=0) for name in names]

  def results(self, call: str, kinds: list[Kind], text: str = "") -> None:
    """Name the results of a call. ``text`` says how they are unpacked, with a number for each result."""
    names = [f"v{len(self.kinds) + j}" for j in range(len(kinds))]
    self.lines.append(f"{text.format(*names) or ', '.join(names)} = {call}")
    self.kinds.update(zip(names, kinds, strict=True))

  def merged(self, *names: str, bound: Callable[..., int] = max) -> Kind:
    ks = [self.kinds[n] for n in names]
    return replace(ks[0], bound=bound(k.bound for k in ks), bits=max(k.bits for k in ks))

  def steps(self, count: int) -> None:
    ops = [op for op, nested in self.ops if self.depth or not nested]
    for _ in range(count):
      made = len(self.kinds)
      for _ in range(4):  # an operation without a fitting operand does nothing
        if len(self.kinds) == made and len(self.lines) + 4 * len(self.functions) < (20 if self.smooth else 50):
          self.random.choice(ops)(self)

  def function(self, inputs: list[Kind], outputs: list[Kind]) -> str:
    """Draw a function. Each output is the latest value of its kind, or an input returned as it is."""
    body = Body(self.random, self.ops, self.functions, self.depth - 1, self.smooth)
    params = [f"x{j}" for j in range(len(inputs))]
    body.kinds = dict(zip(params, inputs, strict=True))
    body.steps(self.integer(0, 5))
    results = []
    for out in outputs:
      if out == FLAG:
        _flag(body)
      found = body.pick(lambda k, out=out: k.shape == out.shape and k.dtype == out.dtype)
      results.append(body.small(found) if found else body.let(f'sc.const(np.zeros({out.shape}, "{out.dtype}"))', out))
    name = f"f{len(self.functions)}"
    head = ", ".join(f"{p}: {k}" for p, k in zip(params, inputs, strict=True))
    result = results[0] if len(results) == 1 else f"sc.tup({', '.join(map(str, results))})"
    self.functions.append(f"@sc.function\ndef {name}({head}):\n  " + "\n  ".join([*body.lines, f"return {result}"]))
    return name


OPS: list[tuple[Callable[[Body], object], bool]] = []


def op(weight: int = 1, *, nested: bool = False) -> Callable:
  """Register an operation. ``nested`` operations draw functions of their own."""

  def register(draw: Callable[[Body], object]) -> Callable[[Body], object]:
    OPS.extend([(draw, nested)] * weight)
    return draw

  return register


@op(3)
def _add(p: Body) -> None:
  if x := p.pick(number):
    k = p.kinds[x]
    if y := p.pick(lambda other: other.dtype == k.dtype and other.shape in ((), k.shape)):
      p.let(f"{x} {p.one_of('+', '-')} {y}", p.merged(x, y, bound=sum))


@op(2)
def _multiply(p: Body) -> None:
  if x := p.pick(number):
    k = p.kinds[x]
    if y := p.pick(lambda other: other.dtype == k.dtype and other.shape in ((), k.shape)):
      other = p.kinds[y]
      p.let(f"{x} * {y}", replace(k, bound=k.bound * other.bound, bits=k.bits + other.bits))


@op()
def _halve(p: Body) -> None:
  if x := p.pick(real):
    p.let(f"{x} * 0.5", replace(p.kinds[x], bits=p.kinds[x].bits + 1))


@op(2)
def _extremum(p: Body) -> None:
  if x := p.pick(number):
    y = p.like(x)
    p.let(f"sc.{p.one_of('maximum', 'minimum')}({x}, {y})", p.merged(x, y))


@op()
def _unary(p: Body) -> None:
  if x := p.pick(number):
    p.let(p.one_of(f"{x}.abs()", f"-{x}"), p.kinds[x])


@op()
def _round(p: Body) -> None:
  if x := p.pick(real):
    p.let(p.one_of(f"{x}.floor()", f"{x}.ceil()"), replace(p.kinds[x], bits=0, bound=p.kinds[x].bound + 1))


@op(2)
def _curve(p: Body) -> None:
  """A function whose value is rounded, which only the programs that are compared with a tolerance can have."""
  if p.smooth and (x := p.pick(real)):
    y = p.like(x)
    text = p.one_of(f"{x}.sin()", f"{x}.tanh()", f"{x} / ({y} * {y} + 1.0)", f"({x} * {x} + 1.0).sqrt()", f"(-({x} * {x})).exp()")
    p.let(text, replace(p.kinds[x], bound=p.kinds[x].bound + 1))


@op()
def _cast(p: Body) -> None:
  if x := p.pick(lambda k: not k.bits):
    dtype = p.one_of(*sorted({"float64", "float32", "int64"} - {p.kinds[x].dtype}))
    p.let(f'{x}.cast("{dtype}")', replace(p.kinds[x], dtype=dtype))


@op(3)
def _compare(p: Body) -> None:
  if x := p.pick(number):
    k = p.kinds[x]
    y = p.like(x) if p.coin() else str(p.integer(-2, 4)) + (".0" if real(k) else "")
    test = p.one_of(f"{x} < {y}", f"{x} > {y}", f"{x} <= {y}", f"{x} >= {y}", f"sc.equal({x}, {y})", f"sc.not_equal({x}, {y})")
    p.let(test, Kind(k.shape, 1, 0, "bool"))


@op(2)
def _logic(p: Body) -> None:
  if x := p.pick(lambda k: k.dtype == "bool"):
    p.let(p.one_of(f"{x} & {p.like(x)}", f"{x} | {p.like(x)}", f"~{x}"), p.kinds[x])


def _bound(p: Body) -> str | None:
  """A test on every entry of an array, which may stop at the first entry that fails it."""
  if x := p.pick(lambda k: array(k) and real(k)):
    c = p.integer(0, min(p.kinds[x].bound, 9)) + p.offset
    return p.let(p.one_of(f"{x}.abs().max() < {c}", f"{x}.max() <= {c}", f"{x}.min() > -{c}", f"{c} > {x}.max()"), FLAG)
  return None


def _flag(p: Body) -> str | None:
  """An earlier flag, or a new one, or both together."""
  how = p.one_of("old", "new", "both", "both")
  old = p.pick(flag)
  if old and how == "old":
    return old
  if p.coin():
    new = _bound(p)
  else:
    x = p.pick(lambda k: number(k) and not k.rank)
    new = x and p.let(f"{x} {p.one_of('<', '>', '<=', '>=')} {p.integer(-2, 4) + (p.offset if real(p.kinds[x]) else 0)}", FLAG)
  return p.let(f"{old} {p.one_of('&', '&', '|')} {new}", FLAG) if old and new and how == "both" else new or old


@op(2)
def _test(p: Body) -> None:
  _flag(p)


@op(8)
def _where(p: Body) -> None:
  if x := p.pick(number):
    y, k = p.like(x), p.kinds[x]
    c = p.pick(lambda other: other.dtype == "bool" and other.shape == k.shape) if p.one_of(False, False, True) else None
    if c := c or _flag(p):
      p.let(f"sc.where({c}, {x}, {y})", p.merged(x, y))


@op(6)
def _work_under_a_test(p: Body) -> None:
  """Work that only one side of a choice reads, so that it may be left out."""
  if (x := p.pick(array)) and (c := _flag(p)):
    first = len(p.kinds)
    p.steps(p.integer(1, 3))
    k = p.kinds[x]
    made = [name for name in list(p.kinds)[first:] if p.kinds[name].shape == k.shape and p.kinds[name].dtype == k.dtype]
    if made:
      p.let(f"sc.where({c}, {made[-1]}, {x})", p.merged(x, made[-1]))


@op(2)
def _reduce(p: Body) -> None:
  if x := p.pick(array):
    k = p.kinds[x]
    axis = p.one_of(*range(k.rank), None)
    size = math.prod(k.shape) if axis is None else k.shape[axis]
    shape = () if axis is None else k.shape[:axis] + k.shape[axis + 1 :]
    how = p.one_of("sum", "max", "min") if real(k) else "sum"
    p.let(f"{x}.{how}({'' if axis is None else f'axis={axis}'})", replace(k, shape=shape, bound=k.bound * (size if how == "sum" else 1)))


@op(2)
def _product(p: Body) -> None:
  if x := p.pick(lambda k: array(k) and real(k)):
    k = p.kinds[x]
    if y := p.pick(lambda o: array(o) and o.dtype == k.dtype and o.shape[0] == k.shape[-1]):
      o = p.kinds[y]
      p.let(f"{x} @ {y}", replace(k, shape=k.shape[:-1] + o.shape[1:], bound=k.bound * o.bound * o.shape[0], bits=k.bits + o.bits))


@op()
def _outer(p: Body) -> None:
  if x := p.pick(lambda k: array(k) and k.rank == 1):
    k = p.kinds[x]
    if y := p.pick(lambda o: o.rank == 1 and o.dtype == k.dtype):
      o = p.kinds[y]
      p.let(f"{x}[:, None] * {y}[None, :]", replace(k, shape=k.shape + o.shape, bound=k.bound * o.bound, bits=k.bits + o.bits))


@op()
def _transpose(p: Body) -> None:
  if x := p.pick(lambda k: k.rank == 2):
    p.let(f"{x}.T", replace(p.kinds[x], shape=p.kinds[x].shape[::-1]))


@op()
def _flip(p: Body) -> None:
  if x := p.pick(array):
    p.let(f"sc.flip({x}, axis={p.integer(0, p.kinds[x].rank - 1)})", p.kinds[x])


def _cut(x: str, axis: int, low: int | str, high: int | str) -> str:
  return f"{x}[{':, ' * axis}{low}:{high}]"


@op()
def _join(p: Body) -> None:
  """Pieces of arrays one after the other, each from any of a few places."""
  if x := p.pick(array):
    axis = p.integer(0, p.kinds[x].rank - 1)
    n = p.kinds[x].shape[axis]
    ends = [0, *sorted(p.random.sample(range(1, n), min(p.integer(1, 3), n - 1))), n] if n > 1 else []
    pieces = []
    for low, high in zip(ends, ends[1:], strict=False):
      at = p.one_of(low, 0, n - (high - low))
      pieces.append((p.like(x), at, at + high - low))
    if pieces:
      p.let(f"sc.concat(({', '.join(_cut(y, axis, a, b) for y, a, b in pieces)}), axis={axis})", p.merged(*(y for y, _, _ in pieces)))


@op()
def _stack(p: Body) -> None:
  if x := p.pick(lambda k: number(k) and k.rank < 2):
    k = p.kinds[x]
    rows = [x, *(p.like(x) for _ in range(p.integer(0, 2)))]
    axis = p.integer(0, k.rank)
    p.let(f"sc.stack([{', '.join(rows)}], axis={axis})", replace(p.merged(*rows), shape=(*k.shape[:axis], len(rows), *k.shape[axis:])))


@op()
def _window(p: Body) -> None:
  if x := p.pick(array):
    k, axis = p.kinds[x], p.integer(0, p.kinds[x].rank - 1)
    size = p.integer(1, max(1, k.shape[axis] - 1))
    low = p.integer(0, k.shape[axis] - size)
    p.let(_cut(x, axis, low, low + size), replace(k, shape=(*k.shape[:axis], size, *k.shape[axis + 1 :])))


@op()
def _reorder(p: Body) -> None:
  if x := p.pick(array):
    k, axis = p.kinds[x], p.integer(0, p.kinds[x].rank - 1)
    n = k.shape[axis]
    p.let(f"sc.gather({x}, np.array({[p.integer(0, n - 1) for _ in range(n)]}), axis={axis})", k)


def _index(p: Body, n: int) -> str | None:
  """A position below ``n`` that is known when the program is built, or only when it runs."""
  if i := p.pick(index):
    if p.coin() and (at := p.let(f"{i}.abs() % {n}", Kind((), n, 0, "int64"))):
      return at
  return f"np.int64({p.integer(0, n - 1)})"


@op(2)
def _row(p: Body) -> None:
  if x := p.pick(lambda k: k.rank > 0):
    k, axis = p.kinds[x], p.integer(0, p.kinds[x].rank - 1)
    p.let(f"sc.gather({x}, {_index(p, k.shape[axis])}, axis={axis})", replace(k, shape=k.shape[:axis] + k.shape[axis + 1 :]))


@op(3)
def _set_row(p: Body) -> None:
  if x := p.pick(lambda k: k.rank > 0):
    k, axis = p.kinds[x], p.integer(0, p.kinds[x].rank - 1)
    row = p.pick(lambda o: o.dtype == k.dtype and o.shape == k.shape[:axis] + k.shape[axis + 1 :])
    if row:
      how = "set" if k.dtype == "bool" else p.one_of("set", "add")
      at = _index(p, k.shape[axis])
      p.let(f'sc.scatter({x}, {at}, {row}, axis={axis}, combine="{how}")', p.merged(x, row, bound=max if how == "set" else sum))


@op(3)
def _set_rows(p: Body) -> None:
  if x := p.pick(array):
    y, k, axis = p.like(x), p.kinds[x], p.integer(0, p.kinds[x].rank - 1)
    n = k.shape[axis]
    size = p.integer(1, n)
    low, start = p.integer(0, n - size), p.integer(0, n - size)
    at = p.one_of(list(range(low, low + size)), list(range(low, low + size))[::-1], p.random.sample(range(n), size))
    how = p.one_of("set", "add")
    text = f'sc.scatter({x}, np.array({at}), {_cut(y, axis, start, start + size)}, axis={axis}, combine="{how}")'
    p.let(text, p.merged(x, y, bound=max if how == "set" else sum))


@op(2)
def _versions(p: Body) -> None:
  """Several updates of one array, each built on any earlier version, with every version read afterwards."""
  if x := p.pick(array):
    first = len(p.kinds)
    for _ in range(p.integer(2, 4)):
      _set_rows(p) if p.coin() else _set_row(p)
    k = p.kinds[x]
    total = x
    for name in list(p.kinds)[first:]:
      if p.kinds[name].shape == k.shape and p.kinds[name].dtype == k.dtype:
        total = p.let(f"{total} {p.one_of('+', '-')} {name}", p.merged(total, name, bound=sum)) or total


@op()
def _mask(p: Body) -> None:
  """A product with fixed zeros and ones, which gives the value a sparsity pattern."""
  if x := p.pick(array):
    k = p.kinds[x]
    if k.rank == 2:
      size = f"{k.shape[0]}, {k.shape[1]}"
      mask = p.one_of(f"np.tri({size})", f"np.eye({size})", f"np.tri({size}, {p.integer(-2, 2)})")
    else:
      mask = f"(np.arange({k.shape[0]}) {p.one_of('<', '>=', '!=')} {p.integer(0, k.shape[0])})"
    p.let(f'{x} * sc.const({mask}.astype("{k.dtype}"))', k)


@op(2)
def _hint(p: Body) -> None:
  if x := p.pick(array):
    if x.startswith("v"):  # a hint directly on an input is refused: https://github.com/PREDICT-EPFL/scaly/issues/695
      p.let(f"{x}.{p.one_of('block', 'block', 'scalar')}()", p.kinds[x])


@op(3, nested=True)
def _call(p: Body) -> None:
  args, kinds = p.arguments(p.integer(1, 3), number)
  if args:
    outs = [p.one_of(*kinds) for _ in range(p.integer(1, 2))]
    p.results(f"{p.function(kinds, outs)}({', '.join(args)})", outs)


@op(3, nested=True)
def _vmap(p: Body) -> None:
  if x := p.pick(array):
    n = p.kinds[x].shape[0]
    rows, stacked = p.arguments(p.integer(1, 2), lambda k: array(k) and k.shape[0] == n)
    shared, kinds = p.arguments(p.integer(0, 1), number)
    kinds = [*(replace(k, shape=k.shape[1:]) for k in stacked), *kinds]
    if outs := [k for k in kinds if k.rank < 2]:
      out = p.one_of(*outs)
      args = ", ".join([*rows, *(f"sc.broadcast({s})" for s in shared)])
      p.let(f"sc.vmap({p.function(kinds, [out])}, {n})({args})", replace(out, shape=(n, *out.shape)))


@op(4, nested=True)
def _scan(p: Body) -> None:
  carries, kinds = p.arguments(p.integer(1, 2), number)
  length = p.integer(1, 7)
  rows, stacked = p.arguments(p.integer(0, 1), lambda k: array(k) and k.shape[0] >= length)
  shared, extra = p.arguments(p.integer(0, 1), number)
  extra = [*(replace(k, shape=k.shape[1:]) for k in stacked), *extra]
  outs = [k for k in (p.one_of(*kinds, *extra) for _ in range(p.integer(0, 1))) if k.rank < 2]
  body = p.function([*kinds, Kind((), length, 0, "int64"), *extra], [*kinds, *outs])
  xs = [*(f"{r}[:{length}]" for r in rows), *(f"sc.broadcast({s})" for s in shared)]
  options = f"length={length}, index=True"
  if p.coin() and (i := p.pick(index)):
    options += f", trip={i}"
  if p.coin():
    options += ", reverse=True"
  first, last = (f"({', '.join(carries)})", "({}, {})") if len(carries) > 1 else (carries[0], "{}")
  call = f"sc.scan({body}, {first}, ({''.join(x + ', ' for x in xs)}), {options})"
  p.results(call, [*kinds, *(replace(k, shape=(length, *k.shape)) for k in outs)], f"{last}, {'({},)' if outs else '_'}")


@op(2, nested=True)
def _while(p: Body) -> None:
  start, kinds = p.arguments(1, number)
  params, extra = p.arguments(p.integer(0, 1), number)
  step = Kind((), p.integer(1, 7), 0, "int64")
  inputs = [*kinds, step, *extra]
  test, body = p.function(inputs, [FLAG]), p.function(inputs, kinds)
  options = f"max_iter={step.bound}, params=({''.join(x + ', ' for x in params)}), index=True"
  p.results(f"sc.while_loop({test}, {body}, {start[0]}, {options})", [*kinds, step])


@op(3, nested=True)
def _cond(p: Body) -> None:
  args, kinds = p.arguments(p.integer(1, 3), number)
  if chosen := _flag(p) if p.coin() else p.pick(index):
    outs = [p.one_of(*kinds) for _ in range(p.integer(1, 2))]
    branches = [p.function(kinds, outs) for _ in range(2 if flag(p.kinds[chosen]) else p.integer(2, 3))]
    p.results(f"sc.cond({chosen}, ({', '.join(branches)}), {', '.join(args)})", outs)


@dataclass(frozen=True)
class Program:
  """The source of a function named ``program``, and what to call it with."""

  source: str
  inputs: tuple[Kind, ...]
  outputs: tuple[Kind, ...]
  seed: int
  smooth: bool = False

  def __repr__(self) -> str:
    return f'Program("""{self.source}""",\n  {self.inputs},\n  {self.outputs},\n  seed={self.seed}, smooth={self.smooth})'

  def points(self, count: int) -> list[list[np.ndarray]]:
    """Inputs that are small in some points and large in others, so that the tests of the program go both ways.

    Those of a smooth program have a long fraction, so that no two are equal: a maximum has no derivative at a tie.
    """
    rng = np.random.default_rng(self.seed)

    def draw(k: Kind) -> np.ndarray:
      scale = 2**16 if self.smooth and real(k) else 1
      high = scale * rng.integers(1 if self.smooth else 0, k.bound + 1)
      return np.asarray(rng.integers(0 if k.dtype == "int64" else -high, high + 1, k.shape) / scale, k.dtype)

    return [[draw(k) for k in self.inputs] for _ in range(count)]


def draw(seed: int, *, smooth: bool = False) -> Program:
  """The program of a seed, over a few vectors, matrices and scalars."""
  random = Random(seed)
  n, m = random.choice([1, 2, 3, 4, 5, 6, 8, 9, 12, 17, 40]), random.choice([1, 2, 3, 4, 8, 9])
  names, inputs = (
    "istABxyz",
    (Kind((), n, 0, "int64"), Kind(()), Kind(()), Kind((n, m)), Kind((m, n)), Kind((n,), dtype="float32"), Kind((n,)), Kind((n,))),
  )
  functions: list[str] = []
  # A program with a few operations combines them more often than one with every operation.
  share = random.choice([0.2, 0.5, 0.9])
  chosen = {op for op in dict.fromkeys(op for op, _ in OPS) if random.random() < share} | {_where}
  body = Body(random, [(op, nested) for op, nested in OPS if op in chosen], functions, 2, smooth)
  body.kinds = dict(zip(names, inputs, strict=True))
  body.steps(random.randint(1, 40))
  read = {word for line in body.lines for word in re.findall(r"\w+", line.split(" = ", 1)[1])}
  returned = [name for name in body.kinds if name not in read and name not in names and (not smooth or real(body.kinds[name]))] or ["z"]
  returned = returned[-random.choice([1, 2, 4, 100]) :]
  head = ", ".join(f"{name}: {k}" for name, k in zip(names, inputs, strict=True))
  result = returned[0] if len(returned) == 1 else f"sc.tup({', '.join(returned)})"
  functions.append(f"@sc.function\ndef program({head}):\n  " + "\n  ".join([*body.lines, f"return {result}"]))
  return Program("\n\n\n".join(functions), inputs, tuple(body.kinds[r] for r in returned), seed, smooth)
