"""What a backend supplies to the shared solver: its data, its equilibration and its KKT solver."""

from __future__ import annotations

from dataclasses import dataclass

from .data import Problem
from .kkt import KKT
from .preconditioner import RuizEquilibration


@dataclass(frozen=True)
class Backend:
  """The classes ``setup`` builds the solver from. ``piqp_scaly.sparse.SPARSE``, ``piqp_scaly.dense.DENSE``, ``piqp_scaly.multistage.MULTISTAGE_DENSE_BLOCKS`` and ``piqp_scaly.multistage.MULTISTAGE_DENSE_BLOCKS_SPARSE_DATA`` are the backends."""

  name: str
  problem: type[Problem]
  preconditioner: type[RuizEquilibration]
  kkt: type[KKT]
