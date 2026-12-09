"""The dense backend, PIQP 0.7.0's ``DenseSolver`` with ``kkt_solver = dense_cholesky``: whole matrices and a Cholesky factorization."""

from ..backend import Backend
from .data import DenseProblem
from .kkt import DenseKKT
from .preconditioner import DenseRuizEquilibration

DENSE = Backend("dense", DenseProblem, DenseRuizEquilibration, DenseKKT)

__all__ = ["DENSE", "DenseKKT", "DenseProblem", "DenseRuizEquilibration"]
