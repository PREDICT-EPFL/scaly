"""PIQP 0.7.0's ``SparseSolver`` with ``kkt_solver = sparse_multistage``: the condensed KKT matrix factored by stages.

As in PIQP, where ``SparseSolver`` runs the same setup, equilibration and iteration whatever its
KKT solver, the data and equilibration are the sparse backend's, with ``MultistageKKT``.
``MultistageProblem`` and ``MultistageRuizEquilibration`` only run their loops over stored entries
stage by stage, so the generated C keeps one stage's index tables. ``multistage_kkt`` finds the
blocks from the pattern of the condensed KKT matrix, and ``kkt`` builds, factors and solves with
them on dense blocks. ``SPARSE_MULTISTAGE_SKIP_ZEROS`` keeps the pattern of the problem data inside
the blocks, with ``SkipZerosMultistageKKT``. ``setup``, ``solve``, ``update`` and ``build_solver``
are the package's own.
"""

from ..backend import Backend
from .data import MultistageProblem
from .kkt import MultistageKKT, SkipZerosMultistageKKT
from .preconditioner import MultistageRuizEquilibration

SPARSE_MULTISTAGE = Backend("sparse_multistage", MultistageProblem, MultistageRuizEquilibration, MultistageKKT)
# SPARSE_MULTISTAGE whose products with the problem data skip the zeros inside the stage blocks
SPARSE_MULTISTAGE_SKIP_ZEROS = Backend("sparse_multistage_skip_zeros", MultistageProblem, MultistageRuizEquilibration, SkipZerosMultistageKKT)

__all__ = [
  "SPARSE_MULTISTAGE",
  "SPARSE_MULTISTAGE_SKIP_ZEROS",
  "MultistageKKT",
  "MultistageProblem",
  "MultistageRuizEquilibration",
  "SkipZerosMultistageKKT",
]
