"""The loops over a structure's stored entries: each one reads index tables of one entry per stored value.

Every computation that walks the stored values of ``P``, ``A`` or ``G`` goes through `Entries`: the
products with the data, the column norms and scaling of the equilibration, ``P``'s diagonal and
the rows of ``G`` that ``make_data`` disables. `Entries` writes each loop out whole, with tables as
long as the matrices, as PIQP's sparse mode does. ``piqp_multistage`` supplies one that runs the
part of each loop that repeats stage after stage as a loop over the stages instead.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import NamedTuple

import numpy as np

import scaly as sc

from .utils import index


class Read(NamedTuple):
  """What one entry reads: ``x`` itself, entry by entry, without a ``table``; ``x[table]`` with one, or ``fill`` where the table holds ``-1``."""

  x: sc.Expr
  table: np.ndarray | None = None
  fill: float | None = None


class Part(NamedTuple):
  """Entries whose values ``fn(*reads)`` go to the positions ``ids`` of a `Entries.segment`."""

  fn: Callable[..., sc.Expr]
  reads: Sequence[Read]
  ids: np.ndarray


def read(r: Read) -> sc.Expr:
  """``r`` read whole, from tables of one entry per stored value."""
  if r.table is None:
    return r.x
  if r.fill is None:
    return sc.gather(r.x, index(r.table))
  return sc.gather(r.x, index(r.table), mode="fill", fill_value=r.fill)


class Entries:
  """Loops over stored entries written out whole: one table entry per stored value."""

  def map(self, fn: Callable[..., sc.Expr], *reads: Read) -> sc.Expr:
    """``fn`` of each entry's reads, one value per entry."""
    return fn(*(read(r) for r in reads))

  def segment(self, parts: Sequence[Part], size: int, combine: str = "add", fill: float = 0.0) -> sc.Expr:
    """The values of ``parts``, in order, summed (``combine="add"``) or maximized (``"max"``, empty positions ``fill``) into a vector of ``size``."""
    values = [part.fn(*(read(r) for r in part.reads)) for part in parts]
    joined = values[0] if len(values) == 1 else sc.concat(values)
    ids = index(parts[0].ids if len(parts) == 1 else np.concatenate([part.ids for part in parts]))
    if combine == "add":
      assert fill == 0.0
      return sc.segment_sum(joined, ids, size)
    return sc.segment_max(joined, ids, size, fill_value=fill)


WHOLE = Entries()
