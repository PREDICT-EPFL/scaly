"""Static integer maps: affine boxes, tiled regions, affine runs and scatter fan-in.

A static map is a NumPy integer array over a box of ranges: a gather's table, a pattern's
coordinates, a composite of tables, or a scatter's places. Rangeify and the symbolic rules ask here
whether a map is affine on its box, which tiles or affine runs compress it, and which source
entries a static scatter sends to each entry a reader reads.
"""

from __future__ import annotations

import numpy as np


def affine(data: np.ndarray) -> tuple[int, tuple[int, ...]] | None:
  """``(base, strides)`` with ``data[i] == base + strides . i`` everywhere on its box, else ``None``."""
  data = np.asarray(data, dtype=np.int64)
  if data.size == 0:
    return 0, (0,) * data.ndim
  base = int(data.flat[0])
  strides = tuple(int(data[tuple(1 if k == axis else 0 for k in range(data.ndim))]) - base if n > 1 else 0 for axis, n in enumerate(data.shape))
  grid = np.indices(data.shape, sparse=True)
  predicted = base + sum((s * g for s, g in zip(strides, grid, strict=True)), np.int64(0))
  return (base, strides) if np.array_equal(data, np.broadcast_to(predicted, data.shape)) else None


def runs(data: np.ndarray) -> list[tuple[int, int]]:
  """The greedy maximal affine runs of a one-axis map, as ``(start, stop)`` pairs covering it in order."""
  data = np.asarray(data, dtype=np.int64)
  out: list[tuple[int, int]] = []
  start = 0
  while start < len(data):
    stop = start + 1
    while stop + 1 < len(data) and int(data[stop + 1]) - int(data[stop]) == int(data[start + 1]) - int(data[start]):
      stop += 1
    out.append((start, min(stop + 1, len(data))))
    start = out[-1][1]
  return out


def periodic(data: np.ndarray) -> tuple[int, int, int] | None:
  """A tiled region covering at least three quarters of every row, as ``(start, stop, tile)``.

  Each tile's entries advance by the same per-entry strides. Three tiles are needed to
  distinguish repetition from an arbitrary pair of tables. Probe short windows, verify the
  entire region, and keep the longest found, stopping once it covers nine tenths of the map.
  """
  size = data.shape[1]
  window = min(64, size // 16)
  if window < 2:
    return None
  bends = ((data[:, 2:] - data[:, 1:-1]) != (data[:, 1:-1] - data[:, :-2])).any(axis=0)
  if not bends.any():
    return None
  bends_at = np.array([bends.argmax() + 1, len(bends) - bends[::-1].argmax()])
  minimum = (3 * size + 3) // 4
  best: tuple[int, int, int] | None = None
  for at in dict.fromkeys((size // 3, size // 2, size // 4, size // 6, size // 8)):
    entries = np.arange(at, at + window)
    for chunk in range(1, (size - at - window) // 2 + 1, 256):
      widths = np.arange(chunk, min(chunk + 256, (size - at - window) // 2 + 1))
      span = np.maximum(3, (minimum + widths - 1) // widths) * widths
      fits = span <= size
      widths, span = widths[fits], span[fits]
      # Any region of length span contains the shifted comparisons in [size - span, span - 2*w).
      # Probe near slope changes in that interval, or reuse the original probe if it is empty.
      lo, hi = (size - span)[:, None], (span - 2 * widths - 1)[:, None]
      points = np.where(lo <= hi, np.clip(bends_at, lo, hi), at)
      first, second, third = (data[:, points + k * widths[:, None]] for k in range(3))
      widths = widths[((third - second) == (second - first)).all(axis=(0, 2))]
      if not widths.size:
        continue
      first, second, third = (data[:, entries[None, :] + k * widths[:, None]] for k in range(3))
      candidates = widths[((third - second) == (second - first)).all(axis=(0, 2))]
      for width in candidates:
        w = int(width)
        same = ((data[:, 2 * w :] - data[:, w:-w]) == (data[:, w:-w] - data[:, : -2 * w])).all(axis=0)
        breaks = np.flatnonzero(~same)
        start = int(breaks[breaks < at].max(initial=-1)) + 1
        end = int(breaks[breaks >= at].min(initial=len(same))) + 2 * w
        stop = start + (end - start) // w * w
        if stop - start >= max(3 * w, minimum):
          best = start, stop, w
          if stop - start >= size * 0.9:
            return best
          minimum = stop - start + 1
  return best


def fan_in(read: np.ndarray, place: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  """Group the sources of a static scatter by the entry each reader reads.

  ``place[k_src]`` is where source ``k_src`` lands and ``read[k_out]`` the entry reader ``k_out``
  reads. Returns ``(ptr, src)``: reader ``k_out``'s sources are ``src[ptr[k_out]:ptr[k_out + 1]]``
  in increasing source order, the scatter's own order. Sorting, not a bucket per target entry,
  keeps the work proportional to ``len(read) + len(place)`` however large the target is.
  """
  read, place = np.asarray(read, dtype=np.int64).reshape(-1), np.asarray(place, dtype=np.int64).reshape(-1)
  by_place = np.argsort(place, kind="stable")
  sorted_place = place[by_place]
  lo, hi = np.searchsorted(sorted_place, read, "left"), np.searchsorted(sorted_place, read, "right")
  counts = hi - lo
  ptr = np.concatenate(([0], np.cumsum(counts))).astype(np.int64)
  src = by_place[np.repeat(lo - ptr[:-1], counts) + np.arange(ptr[-1])] if ptr[-1] else np.empty(0, dtype=np.int64)
  return ptr, src.astype(np.int64)
