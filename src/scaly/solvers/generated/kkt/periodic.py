"""Periodic stage loops over stored entries whose index tables repeat stage after stage."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache
from typing import Annotated, Any, NamedTuple

import numpy as np

from ....function.annotated import DenseTensor, Tup
from ....function.model import Function
from ....function.sugar import broadcast, scan
from ....ir.expr import Expr, concat, gather, scatter
from ....ir.types import TensorType
from ..common import I64, index, unique_name

I64_SCALAR = TensorType((), I64)
_WINDOW = 64


class Read(NamedTuple):
  """What one entry reads: ``x`` entry by entry without a ``table``, or ``x[table]`` with one."""

  x: Expr
  table: np.ndarray | None = None


@dataclass(frozen=True)
class Run:
  """``count`` repetitions of ``width`` entries from ``start`` with affine index tables."""

  start: int
  width: int
  count: int
  base: tuple[np.ndarray, ...]
  stride: tuple[np.ndarray, ...]

  @property
  def stop(self) -> int:
    return self.start + self.width * self.count


def _extent(T: np.ndarray, w: int, at: int) -> tuple[int, int]:
  step = T[:, w:] - T[:, :-w]
  same = (step[:, :-w] == step[:, w:]).all(axis=0)
  breaks = np.flatnonzero(~same)
  first = int(breaks[breaks < at].max(initial=-1)) + 1
  last = int(breaks[breaks >= at].min(initial=len(same)))
  return first, last + 2 * w


def _candidates(T: np.ndarray, at: int, window: int) -> list[int]:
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
  """Find the longest span of ``size`` entries over which every table repeats with a constant stride."""
  window = min(_WINDOW, size // 16)
  if not tables or window < 4:
    return None
  T = np.stack([np.asarray(t, dtype=np.int64) for t in tables])
  best: tuple[int, int, int] | None = None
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
  return _run_of((size, tuple(np.ascontiguousarray(t, dtype=np.int64).tobytes() for t in tables)))


class EntryLoop:
  """Run an entry-wise map or scatter over ``size`` entries as a stage loop where tables are periodic."""

  def __init__(self, reads: Sequence[Read], size: int, ids: np.ndarray | None = None) -> None:
    self.reads = list(reads)
    self.size = size
    self.ids = None if ids is None else np.asarray(ids, dtype=np.int64)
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

  def _whole(self, piece: slice) -> list[Expr]:
    out = []
    for r, k in zip(self.reads, self.slots, strict=True):
      if k is None:
        out.append(r.x if (piece.start, piece.stop) == (0, self.size) else r.x[piece.start : piece.stop])
      else:
        out.append(gather(r.x, index(self.tables[k][piece])))
    return out

  def _at(self, k: int, i: Expr) -> Expr:
    assert self.run is not None
    base, stride = self.run.base[k], self.run.stride[k]
    if (stride == stride[0]).all():
      return index(base) if stride[0] == 0 else index(base) + i * int(stride[0])
    return index(base) + i * index(stride)

  def _xs(self) -> tuple[Expr, ...]:
    assert self.run is not None
    run = self.run
    return tuple(
      r.x[run.start : run.stop].reshape((run.count, run.width)) if k is None else broadcast(r.x) for r, k in zip(self.reads, self.slots, strict=True)
    )

  def _stage(self, xs: Sequence[Expr], i: Expr) -> list[Expr]:
    return [x if k is None else gather(x, self._at(k, i)) for k, x in zip(self.slots, xs, strict=True)]

  def _declare(self) -> Any:
    return Tup.of(*(Annotated[DenseTensor, f"x{j}"] for j in range(len(self.reads))))

  def map(self, fn: Callable[..., Expr]) -> Expr:
    if self.run is None:
      return fn(*self._whole(slice(0, self.size)))
    run = self.run
    pieces = {p.start: fn(*self._whole(p)) for p in (slice(0, run.start), slice(run.stop, self.size)) if p.stop > p.start}

    def step(i: Expr, xs: tuple[Expr, ...]) -> tuple[Expr]:
      return (fn(*self._stage(xs, i)),)

    body = Function.build(step, (Annotated[DenseTensor, I64_SCALAR], self._declare()), name=unique_name("ms_entries_map"))
    _, (ys,) = scan(body, (), (self._xs(),), length=run.count, index=True)
    pieces[run.start] = ys.reshape((run.count * run.width,))
    parts = [pieces[k] for k in sorted(pieces)]
    return parts[0] if len(parts) == 1 else concat(parts)

  def scatter(self, target: Expr, fn: Callable[..., Expr], combine: str) -> Expr:
    assert self.ids is not None
    if self.run is None:
      return scatter(target, index(self.ids), fn(*self._whole(slice(0, self.size))), combine=combine)
    run = self.run
    head, tail = slice(0, run.start), slice(run.stop, self.size)
    if head.stop > head.start:
      target = scatter(target, index(self.ids[head]), fn(*self._whole(head)), combine=combine)

    def step(t: Expr, i: Expr, xs: tuple[Expr, ...]) -> tuple[Expr]:
      return (scatter(t, self._at(0, i), fn(*self._stage(xs, i)), combine=combine),)

    body = Function.build(
      step,
      (Annotated[DenseTensor, "target"], Annotated[DenseTensor, I64_SCALAR], self._declare()),
      name=unique_name(f"ms_entries_{combine}"),
    )
    target, _ = scan(body, target, (self._xs(),), length=run.count, index=True)
    if tail.stop > tail.start:
      target = scatter(target, index(self.ids[tail]), fn(*self._whole(tail)), combine=combine)
    return target
