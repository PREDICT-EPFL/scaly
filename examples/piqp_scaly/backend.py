"""What a backend supplies to the shared solver: its data, its equilibration and its KKT solver."""

from __future__ import annotations

from dataclasses import dataclass

from .data import Problem
from .kkt import KKT
from .preconditioner import RuizEquilibration


@dataclass(frozen=True)
class Backend:
  """The classes ``setup`` builds the solver from. ``piqp_scaly.sparse.SPARSE``, ``piqp_scaly.dense.DENSE``, ``piqp_scaly.multistage.SPARSE_MULTISTAGE`` and ``piqp_scaly.multistage.SPARSE_MULTISTAGE_SKIP_ZEROS`` are the backends."""

  name: str
  problem: type[Problem]
  preconditioner: type[RuizEquilibration]
  kkt: type[KKT]
