"""A dense QP interior-point solver generated with Scaly that reproduces PIQP 0.7.0's ``DenseSolver``.

The modules follow PIQP's dense sources: ``data`` (``dense/data.hpp``), ``preconditioner`` (Ruiz
equilibration, ``dense/preconditioner.hpp``), ``kkt`` (``dense::KKT``, the Cholesky factorization
of ``Psi``) and ``solver`` (``DenseSolver`` and ``build_solver``). The settings, the results, the
Newton system and the iteration are ``piqp_sparse``'s, as PIQP shares them between its modes.
``reference`` runs the PIQP library the ``scaly-piqp`` plugin vendors, in its dense mode.
"""

from piqp_sparse.results import Info, Result, Status
from piqp_sparse.settings import Settings
from piqp_sparse.solver import pack_raw

from .solver import DENSE, DenseSolver, build_solver

__all__ = ["DENSE", "DenseSolver", "Info", "Result", "Settings", "Status", "build_solver", "pack_raw"]
