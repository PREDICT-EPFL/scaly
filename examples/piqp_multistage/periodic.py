"""Loops over stored entries whose index tables repeat stage after stage, written as a loop over the stages with one stage's tables.

A multistage problem stores the same entries at every stage, shifted: the entries of stage ``k + 1``
follow those of stage ``k`` ``w`` positions later, and each index table moves by the same amount at
every stage, the stage size for a variable or the block size for a slot of ``Psi``'s blocks, or
not at all for an entry of the arrow. `find_run` finds that stretch of a loop's tables:

    table[start + k w + j] = base[j] + k stride[j],   0 <= k < count, 0 <= j < w,

and `EntryLoop` runs it as an ``sc.scan`` over ``k`` whose body reads ``w`` entries of ``base`` and
``stride``. The entries before and after it, the first and last stages, keep their own tables.
The generated C then holds tables of one stage's size whatever the horizon, and loops more often
as it grows. `Periodic` is ``piqp_sparse``'s `Entries` written this way.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache
from typing import Any

import numpy as np

import scaly as sc

from piqp_sparse.entries import Entries, Part, Read, read
from piqp_sparse.utils import I64, index, unique_name

I64_SCALAR = sc.TensorType((), I64)
# the entries around one position of the run that a candidate period is first checked on
_WINDOW = 64


@dataclass(frozen=True)
class Run:
  """``count`` repetitions of ``width`` entries from ``start``; ``base`` and ``stride`` give each table's entries in it."""

  start: int
  width: int
  count: int
  base: tuple[np.ndarray, ...]
  stride: tuple[np.ndarray, ...]

  @property
  def stop(self) -> int:
    return self.start + self.width * self.count


def _extent(T: np.ndarray, w: int, at: int) -> tuple[int, int]:
  """The entries around ``at`` over which every table's step ``T[:, e + w] - T[:, e]`` repeats with period ``w``: ``[first, stop)``."""
  step = T[:, w:] - T[:, :-w]
  same = (step[:, :-w] == step[:, w:]).all(axis=0)  # same[e]: step at e equals step at e + w
  breaks = np.flatnonzero(~same)
  first = int(breaks[breaks < at].max(initial=-1)) + 1
  last = int(breaks[breaks >= at].min(initial=len(same)))
  # the steps repeat on [first, last + w), so the tables are affine on [first, last + 2w)
  return first, last + 2 * w


def _candidates(T: np.ndarray, at: int, window: int) -> list[int]:
  """The periods ``w`` for which every table's step from ``e`` to ``e + w`` equals the step from ``e + w`` to ``e + 2w`` on ``window`` entries from ``at``."""
  size = T.shape[1]
  entries = np.arange(at, at + window)
  limit = (size - at - window) // 2
  out: list[int] = []
  for chunk in range(1, limit + 1, 2048):
    W = np.arange(chunk, min(chunk + 2048, limit + 1))
    a = T[:, entries][:, None, :]
    b = T[:, entries[None, :] + W[:, None]]
    c = T[:, entries[None, :] + 2 * W[:, None]]
    out += W[((b - a) == (c - b)).all(axis=(0, 2))].tolist()
  return out


def find_run(tables: Sequence[np.ndarray], size: int, *, min_count: int = 3) -> Run | None:
  """The longest stretch of ``size`` entries over which every table repeats with a shift, the shortest period on a tie, or ``None``.

  Periods are tried on a few entries from an eighth to half of the way into the loop, where
  the regular stages are; those that pass are then extended as far as they hold, shortest first,
  until one covers most entries.
  """
  window = min(_WINDOW, size // 16)
  if not tables or window < 4:
    return None
  T = np.stack([np.asarray(t, dtype=np.int64) for t in tables])
  best: tuple[int, int, int] | None = None  # (covered, -w, first)
  for at in dict.fromkeys((size // 3, size // 2, size // 4, size // 6, size // 8)):
    for w in _candidates(T, at, window):
      if best is not None and (min_count * w > size or best[0] >= 0.9 * size):
        break
      first, stop = _extent(T, w, at)
      count = (stop - first) // w
      if count >= min_count and (best is None or count * w > best[0]):
        best = (count * w, -w, first)
    if best is not None and best[0] >= 0.9 * size:
      break
  if best is None:
    return None
  covered, w, first = best[0], -best[1], best[2]
  return Run(first, w, covered // w, tuple(t[first : first + w] for t in T), tuple(t[first + w : first + 2 * w] - t[first : first + w] for t in T))


@cache
def _run_of(key: tuple[int, tuple[bytes, ...]]) -> Run | None:
  size, raw = key
  return find_run([np.frombuffer(b, dtype=np.int64) for b in raw], size)


def run_of(tables: Sequence[np.ndarray], size: int) -> Run | None:
  """`find_run`, remembered for tables seen before."""
  return _run_of((size, tuple(np.ascontiguousarray(t, dtype=np.int64).tobytes() for t in tables)))


class EntryLoop:
  """The loop over ``size`` entries that read ``reads`` and, with `scatter`, write at ``ids``: the entries before the run, the run by stages, the entries after it.

  A read without a table reads its value entry by entry, so its value has ``size`` entries; the
  run's body takes it sliced by stages and the other reads whole.
  """

  def __init__(self, reads: Sequence[Read], size: int, ids: np.ndarray | None = None) -> None:
    self.reads = list(reads)
    self.size = size
    self.ids = None if ids is None else np.asarray(ids, dtype=np.int64)
    # the tables, the target's first: each read's table is at its position in `slots`
    tables = [] if self.ids is None else [self.ids]
    self.slots: list[int | None] = []
    for r in self.reads:
      if r.table is None:
        assert r.x.size == size, "a read without a table reads one value per entry"
        self.slots.append(None)
      else:
        self.slots.append(len(tables))
        tables.append(np.asarray(r.table, dtype=np.int64))
    self.tables = tables
    self.run = run_of(tables, size)

  def _whole(self, piece: slice) -> list[sc.Expr]:
    """The reads of the entries of ``piece``, with their own tables."""
    out = []
    for r, k in zip(self.reads, self.slots, strict=True):
      if k is None:
        out.append(r.x if (piece.start, piece.stop) == (0, self.size) else r.x[piece.start : piece.stop])
      else:
        out.append(read(Read(r.x, self.tables[k][piece], r.fill)))
    return out

  def _at(self, k: int, i: sc.Expr) -> sc.Expr:
    """Table ``k`` at stage ``i`` of the run: ``base + i stride``."""
    assert self.run is not None
    base, stride = self.run.base[k], self.run.stride[k]
    if (stride == stride[0]).all():
      return index(base) if stride[0] == 0 else index(base) + i * int(stride[0])
    return index(base) + i * index(stride)

  def _xs(self) -> tuple[sc.Expr, ...]:
    assert self.run is not None
    run = self.run
    return tuple(
      r.x[run.start : run.stop].reshape((run.count, run.width)) if k is None else sc.broadcast(r.x)
      for r, k in zip(self.reads, self.slots, strict=True)
    )

  def _stage(self, xs: Sequence[sc.Expr], i: sc.Expr) -> list[sc.Expr]:
    """The reads of stage ``i`` of the run, inside its body."""
    out = []
    for r, k, x in zip(self.reads, self.slots, xs, strict=True):
      if k is None:
        out.append(x)
      elif r.fill is None:
        out.append(sc.gather(x, self._at(k, i)))
      else:
        out.append(sc.gather(x, self._at(k, i), mode="fill", fill_value=r.fill))
    return out

  def _declare(self) -> Any:
    return sc.group(*(sc.arg(f"x{j}", dtype=...) for j in range(len(self.reads))))

  def _around(self) -> list[slice]:
    assert self.run is not None
    return [p for p in (slice(0, self.run.start), slice(self.run.stop, self.size)) if p.stop > p.start]

  def map(self, fn: Callable[..., sc.Expr]) -> sc.Expr:
    """``fn`` of each entry's reads, one value per entry."""
    if self.run is None:
      return fn(*self._whole(slice(0, self.size)))
    run = self.run
    pieces = {p.start: fn(*self._whole(p)) for p in self._around()}

    @sc.function(sc.arg("i", I64_SCALAR), self._declare(), name=unique_name("ms_entries_map"))
    def body(i: sc.Expr, xs: tuple[sc.Expr, ...]) -> tuple[sc.Expr]:
      return (fn(*self._stage(xs, i)),)

    _, (ys,) = sc.scan(body, (), (self._xs(),), length=run.count, index=True)
    pieces[run.start] = ys.reshape((run.count * run.width,))
    parts = [pieces[k] for k in sorted(pieces)]
    return parts[0] if len(parts) == 1 else sc.concat(parts)

  def scatter(self, target: sc.Expr, fn: Callable[..., sc.Expr], combine: str) -> sc.Expr:
    """``target`` with ``fn`` of each entry's reads combined at ``ids``, entry by entry in order."""
    assert self.ids is not None
    if self.run is None:
      return sc.scatter(target, index(self.ids), fn(*self._whole(slice(0, self.size))), combine=combine)
    run = self.run
    head, tail = slice(0, run.start), slice(run.stop, self.size)
    if head.stop > head.start:
      target = sc.scatter(target, index(self.ids[head]), fn(*self._whole(head)), combine=combine)

    @sc.function(sc.arg("target", dtype=...), sc.arg("i", I64_SCALAR), self._declare(), name=unique_name(f"ms_entries_{combine}"))
    def body(t: sc.Expr, i: sc.Expr, xs: tuple[sc.Expr, ...]) -> tuple[sc.Expr]:
      return (sc.scatter(t, self._at(0, i), fn(*self._stage(xs, i)), combine=combine),)

    target, _ = sc.scan(body, target, (self._xs(),), length=run.count, index=True)
    if tail.stop > tail.start:
      target = sc.scatter(target, index(self.ids[tail]), fn(*self._whole(tail)), combine=combine)
    return target


class Periodic(Entries):
  """``piqp_sparse``'s loops over stored entries, each run by stages over the stretch of its tables that repeats."""

  def map(self, fn: Callable[..., sc.Expr], *reads: Read) -> sc.Expr:
    size = next(len(r.table) if r.table is not None else r.x.size for r in reads)
    return EntryLoop(reads, size).map(fn)

  def segment(self, parts: Sequence[Part], size: int, combine: str = "add", fill: float = 0.0) -> sc.Expr:
    target = sc.const(np.full(size, fill))
    for part in parts:
      target = EntryLoop(part.reads, len(part.ids), part.ids).scatter(target, part.fn, combine)
    return target


PERIODIC = Periodic()
