"""PIQP 0.7.0's ``SparseSolver`` with ``kkt_solver = sparse_multistage``: the condensed KKT matrix factored by stages.

Only the KKT solver changes, as in PIQP, where ``SparseSolver`` runs the same setup, equilibration
and iteration whatever its KKT solver: the sparse backend's data and equilibration with
``MultistageKKT``. ``multistage_kkt`` finds the blocks from the pattern of the condensed KKT matrix,
and ``kkt`` builds, factors and solves with them on dense blocks. ``setup``, ``solve``, ``update``
and ``build_solver`` are the package's own.
"""

from ..backend import Backend
from ..sparse import SparseProblem, SparseRuizEquilibration
from .kkt import MultistageKKT

SPARSE_MULTISTAGE = Backend("sparse_multistage", SparseProblem, SparseRuizEquilibration, MultistageKKT)

__all__ = ["SPARSE_MULTISTAGE", "MultistageKKT"]
