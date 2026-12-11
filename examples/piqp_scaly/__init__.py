"""A QP interior-point solver generated with Scaly that reproduces PIQP 0.7.0, with a sparse, a dense and a multistage backend.

The modules here are what every backend shares, as PIQP shares ``solver.tpp`` and ``kkt_system.tpp``
between its modes: ``settings``, ``results``, ``variables``, ``data``, ``preconditioner`` (Ruiz
equilibration), ``kkt`` (the KKT solver's interface), ``kkt_system``, ``setup``, ``solver`` and
``update``, and ``build``, which generates ``setup``, ``solve`` and ``update`` as three Functions. ``sparse`` and ``dense`` supply the matrix storage and the KKT solver of each backend, and
``multistage`` the KKT solver that factors by stages on the sparse backend's data.
``reference`` runs the PIQP library the ``scaly-piqp`` plugin vendors, for comparison.
``benchmark_problems`` builds random multistage QPs for the tests and checks.
"""

from .backend import Backend
from .build import Solver, build_solver
from .dense import DENSE
from .results import Info, Result, Status
from .settings import Settings
from .setup import setup
from .solver import solve
from .sparse import SPARSE
from .update import update

__all__ = ["DENSE", "SPARSE", "Backend", "Info", "Result", "Settings", "Solver", "Status", "build_solver", "setup", "solve", "update"]
