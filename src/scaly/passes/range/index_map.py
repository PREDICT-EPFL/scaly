"""Static integer maps: their affine structure, their affine runs, and the fan-in of a static scatter.

A static map is a NumPy integer array over a box of ranges: a gather's table, a pattern's
coordinates, a composite of tables, or a scatter's places. Rangeify and the symbolic rules ask here
whether a map is affine on its box, where a one-axis map splits into affine runs, and which source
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
    while stop + 1 < len(data) and data[stop + 1] - data[stop] == data[start + 1] - data[start]:
      stop += 1
    out.append((start, min(stop + 1, len(data))))
    start = out[-1][1]
  return out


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
