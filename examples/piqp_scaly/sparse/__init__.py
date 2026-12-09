"""The sparse backend, PIQP 0.7.0's ``SparseSolver`` with ``kkt_solver = sparse_ldlt_cond``: sparse matrices on patterns fixed at generation time, and an LDLt factorization."""

from ..backend import Backend
from .data import SparseProblem
from .kkt import SparseKKT
from .preconditioner import SparseRuizEquilibration

SPARSE = Backend("sparse", SparseProblem, SparseRuizEquilibration, SparseKKT)

__all__ = ["SPARSE", "SparseKKT", "SparseProblem", "SparseRuizEquilibration"]
