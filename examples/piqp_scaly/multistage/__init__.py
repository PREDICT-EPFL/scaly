"""PIQP 0.7.0's ``SparseSolver`` with ``kkt_solver = sparse_multistage``: the condensed KKT matrix factored by stages.

As in PIQP, where ``SparseSolver`` runs the same setup, equilibration and iteration whatever its
KKT solver, the data and equilibration are the sparse backend's, with ``MultistageKKT``.
``MultistageProblem`` and ``MultistageRuizEquilibration`` only run their loops over stored entries
stage by stage, so the generated C keeps one stage's index tables. ``multistage_kkt`` finds the
blocks from the pattern of the condensed KKT matrix, and ``kkt`` builds, factors and solves with
them on dense blocks. ``MULTISTAGE_DENSE_BLOCKS_SPARSE_DATA`` keeps the pattern of the problem
data inside the blocks, with ``SparseDataMultistageKKT``. ``setup``, ``solve``, ``update`` and
``build_solver`` are the package's own.
"""

from ..backend import Backend
from .data import MultistageProblem
from .kkt import MultistageKKT, SparseDataMultistageKKT
from .preconditioner import MultistageRuizEquilibration

MULTISTAGE_DENSE_BLOCKS = Backend("multistage_dense_blocks", MultistageProblem, MultistageRuizEquilibration, MultistageKKT)
# MULTISTAGE_DENSE_BLOCKS whose blocks of the problem data store only their entries
MULTISTAGE_DENSE_BLOCKS_SPARSE_DATA = Backend("multistage_dense_blocks_sparse_data", MultistageProblem, MultistageRuizEquilibration, SparseDataMultistageKKT)

__all__ = [
  "MULTISTAGE_DENSE_BLOCKS",
  "MULTISTAGE_DENSE_BLOCKS_SPARSE_DATA",
  "MultistageKKT",
  "MultistageProblem",
  "MultistageRuizEquilibration",
  "SparseDataMultistageKKT",
]
