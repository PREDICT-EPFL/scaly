"""Small dense QP example and benchmark helpers for ``qp_ipm``.

The solver algorithm itself now lives in ``scaly.solvers.generated.qp_ipm`` and is invoked via
``sc.solver(problem, "qp_ipm", options={"linear_solver": ...})``.
"""

from scaly.solvers.generated.qp_ipm import (
  DENSE,
  FROM_SCALY_STATUS,
  INFO_FIELDS,
  MULTISTAGE_DENSE_BLOCKS,
  MULTISTAGE_DENSE_BLOCKS_SPARSE_DATA,
  MatrixQPSolver as Solver,
  QPBackend as Backend,
  QPSettings as Settings,
  SOLUTION_FIELDS,
  SPARSE,
  Status,
  build_qp_solver as build_solver,
  setup,
  solve_impl as solve,
  update,
)
from scaly.solvers.generated.qp_ipm.types import Info, Result

__all__ = [
  "DENSE",
  "FROM_SCALY_STATUS",
  "INFO_FIELDS",
  "MULTISTAGE_DENSE_BLOCKS",
  "MULTISTAGE_DENSE_BLOCKS_SPARSE_DATA",
  "SOLUTION_FIELDS",
  "SPARSE",
  "Backend",
  "Info",
  "Result",
  "Settings",
  "Solver",
  "Status",
  "build_solver",
  "setup",
  "solve",
  "update",
]
