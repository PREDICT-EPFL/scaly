"""PIQP 0.7.0's ``SolverBase::update_impl`` (``solver.tpp``): new values for the problem ``setup`` stored."""

from __future__ import annotations

import numpy as np

import scaly as sc

from .data import Problem
from .kkt import KKT, KKTUpdateOptions
from .kkt_system import KKTSystem
from .preconditioner import RuizEquilibration
from .settings import Settings
from .utils import check_input_data, upper_triangular


def update(
  problem: Problem,
  preconditioner: RuizEquilibration,
  kkt_system: KKTSystem,
  kkt: KKT,
  P: sc.Expr | None = None,
  c: sc.Expr | None = None,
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
) -> None:
  """``update_impl``: replace the given parts of the problem; what is left out keeps its values.

  ``P``, ``A`` and ``G`` are sparse, with the patterns ``setup`` was given. ``h_l_idx``, ``h_u_idx``,
  ``x_l_idx`` and ``x_u_idx`` list the finite entries of each bound given, as in ``setup``.
  """
  # The sizes are known when the solver is generated, so a wrong one stops the generation.
  check_input_data(problem.n, problem.p, problem.m, P, c, A, b, G, h_l, h_u, x_l, x_u)

  preconditioner.unscale_data(problem)

  update_options = KKTUpdateOptions.KKT_UPDATE_NONE

  # PIQP's update_P, update_A and update_G copy the new values into the stored matrices, whose
  # patterns are fixed. Here the patterns are known when the solver is generated, so a different
  # one stops the generation.
  if P is not None:
    P_utri = upper_triangular(P)
    if P_utri.type.pattern != problem.P_utri.type.pattern:
      raise ValueError("P nonzeros mismatch")
    problem.P_utri = P_utri
    update_options |= KKTUpdateOptions.KKT_UPDATE_P

  if A is not None:
    if A.T.type.pattern != problem.AT.type.pattern:
      raise ValueError("A nonzeros mismatch")
    problem.AT = A.T
    update_options |= KKTUpdateOptions.KKT_UPDATE_A

  if G is not None:
    if G.T.type.pattern != problem.GT.type.pattern:
      raise ValueError("G nonzeros mismatch")
    problem.GT = G.T
    update_options |= KKTUpdateOptions.KKT_UPDATE_G

  if c is not None:
    problem.c = c

  if b is not None:
    problem.b = b

  if h_l is not None:
    problem.set_h_l(h_l, np.arange(problem.m) if h_l_idx is None else h_l_idx)
  if h_u is not None:
    problem.set_h_u(h_u, np.arange(problem.m) if h_u_idx is None else h_u_idx)
  if h_l is not None or h_u is not None:
    problem.disable_inf_constraints()

  if x_l is not None:
    problem.set_x_l(x_l, np.arange(problem.n) if x_l_idx is None else x_l_idx)
  if x_u is not None:
    problem.set_x_u(x_u, np.arange(problem.n) if x_u_idx is None else x_u_idx)

  # which inputs are given is known at generation, so these are plain Python values
  reuse_preconditioner = settings.preconditioner_reuse_on_update
  if update_options == KKTUpdateOptions.KKT_UPDATE_NONE:
    reuse_preconditioner = True

  preconditioner.scale_data(problem, reuse_preconditioner, settings.preconditioner_scale_cost, settings.preconditioner_iter)

  if not reuse_preconditioner:
    # Rescaling can change all matrices, including those omitted from the update.
    update_options = KKTUpdateOptions.KKT_UPDATE_P | KKTUpdateOptions.KKT_UPDATE_A | KKTUpdateOptions.KKT_UPDATE_G

  kkt_system.update_data(problem, update_options, kkt)
