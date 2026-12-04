"""PIQP 0.7.0's ``SolverBase::setup_impl`` (``solver.tpp``) for the dense solver: store the problem and allocate the solver's vectors."""

from __future__ import annotations

import numpy as np

import scaly as sc

from piqp_sparse.data import SolverVars
from piqp_sparse.results import Result
from piqp_sparse.settings import Settings
from piqp_sparse.utils import check_input_data

from .data import Problem
from .kkt import KKT
from .kkt_system import KKTSystem
from .preconditioner import RuizEquilibration
from .utils import upper_triangular


def setup(
  P: sc.Expr,
  c: sc.Expr,
  A: sc.Expr | None = None,
  b: sc.Expr | None = None,
  G: sc.Expr | None = None,
  h_l: sc.Expr | None = None,
  h_u: sc.Expr | None = None,
  x_l: sc.Expr | None = None,
  x_u: sc.Expr | None = None,
  *,
  h_l_idx: np.ndarray | None = None,
  h_u_idx: np.ndarray | None = None,
  x_l_idx: np.ndarray | None = None,
  x_u_idx: np.ndarray | None = None,
  settings: Settings,
) -> tuple[Problem, Result, SolverVars, RuizEquilibration, KKTSystem, KKT]:
  """``setup_impl`` up to and including ``init_workspace``. ``P``, ``A`` and ``G`` are dense.

  ``h_l_idx``, ``h_u_idx``, ``x_l_idx`` and ``x_u_idx`` list the finite entries of each bound. They
  are chosen when the solver is generated; a bound given without its list is finite everywhere.
  """
  problem = Problem()
  problem.resize(P.shape[0], A.shape[0] if A is not None else 0, G.shape[0] if G is not None else 0)

  # The sizes are known when the solver is generated, so a wrong one stops the generation.
  check_input_data(problem.n, problem.p, problem.m, P, c, A, b, G, h_l, h_u, x_l, x_u, setup=True)

  problem.P_utri = upper_triangular(P)
  if A is not None:
    problem.AT = A.T
  if G is not None:
    problem.GT = G.T

  problem.c = c
  if b is not None:
    problem.b = b
  problem.set_h_l(h_l, np.arange(problem.m) if h_l_idx is None else h_l_idx)
  problem.set_h_u(h_u, np.arange(problem.m) if h_u_idx is None else h_u_idx)
  problem.disable_inf_constraints()
  problem.set_x_l(x_l, np.arange(problem.n) if x_l_idx is None else x_l_idx)
  problem.set_x_u(x_u, np.arange(problem.n) if x_u_idx is None else x_u_idx)

  # init_workspace
  result = Result()
  result.resize(problem.n, problem.p, problem.m)

  # variables used throughout the solve loop
  solver_vars = SolverVars()
  solver_vars.resize(problem.n, problem.p, problem.m)

  preconditioner = RuizEquilibration()
  preconditioner.init(problem)
  preconditioner.scale_data(problem, False, settings.preconditioner_scale_cost, settings.preconditioner_iter)

  kkt_system = KKTSystem()
  kkt_system.init(problem)

  # the dense_cholesky backend, which PIQP builds in init_kkt_solver
  kkt = KKT(problem)

  return problem, result, solver_vars, preconditioner, kkt_system, kkt
