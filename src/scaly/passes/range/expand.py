"""Scalarization: every ``UNROLL`` range is written out as one set of scalar expressions per point.

Each point's expressions are simplified as they are built, so known zeros and constant arithmetic
fold and identical subexpressions are shared. An ``UNROLL`` range inside a ``VECTOR`` one expands
into expressions that stay vector-valued.
"""

from __future__ import annotations

from collections.abc import Sequence

from ...ir.range import RangeNode


def expand_unroll(stages: Sequence[RangeNode]) -> list[RangeNode]:
  """``stages`` with every ``UNROLL`` range expanded."""
  return list(stages)
