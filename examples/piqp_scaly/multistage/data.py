"""The sparse backend's data, with ``A`` and ``G`` transposed stage by stage."""

from __future__ import annotations

from ..sparse import SparseProblem
from .utils import transpose_by_stages


class MultistageProblem(SparseProblem):
  """``SparseProblem`` whose ``transpose`` reorders the values stage by stage, so that the generated C keeps one stage's index table whatever the horizon."""

  transpose = staticmethod(transpose_by_stages)
