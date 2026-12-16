"""PIQP 0.7.0's ``SolverBase::update_impl`` (``solver.tpp``): new values for the problem ``setup`` stored."""

from __future__ import annotations

import numpy as np

import scaly as sc

from .data import Problem
from .kkt import KKT, KKTUpdateOptions
from .kkt_system import KKTSystem
from .preconditioner import RuizEquilibration
from .settings import Settings
from .utils import INF, all_true, check_input_data, const_bool, on_rows, to_float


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
) -> sc.Expr:
  """``update_impl``: replace the given parts of the problem; what is left out keeps its values.

  ``P``, ``A`` and ``G`` are stored as at setup; a sparse backend needs the patterns ``setup`` was
  given. ``h_l_idx``, ``h_u_idx``, ``x_l_idx`` and ``x_u_idx`` list the finite entries of each bound
  given, as in ``setup``.

  Which bounds are finite is fixed when the solver is generated, so an update cannot make a bound
  finite or infinite. A different list of finite entries stops the generation. The returned flag
  checks the values when the generated code runs: it is false when a bound that setup made finite
  is now beyond ``INF`` in magnitude, or one it made infinite is now finite. The update is then
  invalid.
  """
  # The sizes are known when the solver is generated, so a wrong one stops the generation.
  check_input_data(problem.n, problem.p, problem.m, P, c, A, b, G, h_l, h_u, x_l, x_u)

  bounds_kept = const_bool(True)
  for name, bound, idx, finite, size, lower in (
    ("h_l", h_l, h_l_idx, problem.h_l_finite, problem.m, True),
    ("h_u", h_u, h_u_idx, problem.h_u_finite, problem.m, False),
    ("x_l", x_l, x_l_idx, problem.x_l_finite, problem.n, True),
    ("x_u", x_u, x_u_idx, problem.x_u_finite, problem.n, False),
  ):
    if bound is not None:
      bounds_kept = bounds_kept & _keeps_finite_entries(name, bound, np.arange(size) if idx is None else idx, finite, lower)

  preconditioner.unscale_data(problem)

  update_options = KKTUpdateOptions.KKT_UPDATE_NONE

  # PIQP's update_P, update_A and update_G copy the new values into the stored matrices. A sparse
  # backend's patterns are fixed, and known when the solver is generated, so a different one stops
  # the generation.
  if P is not None:
    P_utri = problem.upper_triangular(P)
    if not problem.same_structure(P_utri, problem.P_utri):
      raise ValueError("P nonzeros mismatch")
    problem.P_utri = P_utri
    update_options |= KKTUpdateOptions.KKT_UPDATE_P

  # AT and GT keep the pattern setup gave them: the new values of A and G are written into it, in
  # the order of AT's entries, as PIQP's transpose_no_allocation does
  if A is not None:
    AT = problem.transpose(A)
    if not problem.same_structure(AT, problem.AT):
      raise ValueError("A nonzeros mismatch")
    problem.AT = AT
    update_options |= KKTUpdateOptions.KKT_UPDATE_A

  if G is not None:
    GT = problem.transpose(G)
    if not problem.same_structure(GT, problem.GT):
      raise ValueError("G nonzeros mismatch")
    problem.GT = GT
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
    # The rows setup disabled hold the finite bounds -1 and 1. The bound not given goes back to the
    # finite entries setup was given, so that disable_inf_constraints disables the same rows again
    # and the bounds keep the finite entries the generated solve was built for.
    if h_l is None:
      problem.set_h_l(on_rows(problem.h_l, problem.h_l_idx, problem.m), problem.h_l_finite)
    if h_u is None:
      problem.set_h_u(on_rows(problem.h_u, problem.h_u_idx, problem.m), problem.h_u_finite)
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

  return bounds_kept


def _keeps_finite_entries(name: str, bound: sc.Expr, idx: np.ndarray, finite: np.ndarray, lower: bool) -> sc.Expr:
  """Whether ``bound`` is finite exactly where setup made it finite: ``idx`` must list those entries, and the values must agree when the code runs.

  As in PIQP's ``set_h_l`` and the others, a lower bound is finite above ``-INF`` and an upper bound
  below ``INF``.
  """
  if not np.array_equal(np.unique(np.asarray(idx, dtype=np.int64)), finite):
    raise ValueError(f"the update changes which entries of {name} are finite; generate a new solver for them")
  is_finite = bound > -INF if lower else bound < INF
  expected = np.zeros(bound.shape[0])
  expected[finite] = 1.0
  return all_true(sc.equal(to_float(is_finite), sc.const(expected)))
