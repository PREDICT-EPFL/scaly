"""A QP's data, PIQP 0.7.0's ``sparse::Data`` and ``dense::Data``: what both keep, and the matrix operations each backend supplies.

The QP is

    minimize    1/2 x^T P x + c^T x
    subject to  A x = b,  h_l <= G x <= h_u,  x_l <= x <= x_u,

and a bound at or beyond ``INF`` in magnitude is absent.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field

import numpy as np

import scaly as sc

from .utils import index, transpose, unset, zeros
from .variables import BasicVariables, Variables


@dataclass
class Problem:
  """PIQP's ``Data``: the problem the solver works on, filled by ``setup``.

  The vectors and the bounds are the same for every backend. How ``P_utri``, ``AT`` and ``GT`` are
  stored is the backend's: a subclass supplies the methods marked as such below.
  """

  n: int = 0  # number of variables
  p: int = 0  # number of equality constraints
  m: int = 0  # number of inequality constraints

  P_utri: sc.Expr = unset()  # upper triangular part of P
  AT: sc.Expr = unset()  # A transpose
  GT: sc.Expr = unset()  # G transpose

  c: sc.Expr = unset()
  b: sc.Expr = unset()
  h_l: sc.Expr = unset()  # the n_h_l finite lower bounds, the one of row h_l_idx[i] of G at i
  h_u: sc.Expr = unset()  # the n_h_u finite upper bounds, the one of row h_u_idx[i] of G at i
  x_l: sc.Expr = unset()  # the n_x_l finite lower bounds, the one of variable x_l_idx[i] at i
  x_u: sc.Expr = unset()  # the n_x_u finite upper bounds, the one of variable x_u_idx[i] at i

  # which bounds are finite is chosen when the solver is generated, so these are plain numbers
  n_h_l: int = 0
  n_h_u: int = 0
  n_x_l: int = 0
  n_x_u: int = 0

  # stores the indexes of the finite bounds: all of h_l_idx and h_u_idx, in increasing order, and the
  # first n_x_l and n_x_u fields of x_l_idx and x_u_idx
  h_l_idx: np.ndarray = unset()
  h_u_idx: np.ndarray = unset()
  x_l_idx: np.ndarray = unset()
  x_u_idx: np.ndarray = unset()

  # the finite entries of each bound as setup was given them, before disable_inf_constraints. They
  # are fixed for the generated solver, so an update must keep them.
  h_l_finite: np.ndarray = unset()
  h_u_finite: np.ndarray = unset()
  x_l_finite: np.ndarray = unset()
  x_u_finite: np.ndarray = unset()

  x_b_scaling: sc.Expr = unset()  # scaling of x_l and x_u, i.e. x_l <= x_b_scaling .* x <= x_u

  # ------------------ supplied by the backend ------------------

  # whether P_utri, AT and GT keep only the entries of patterns fixed at generation
  stores_pattern = False

  @staticmethod
  def zero_matrix(rows: int, cols: int) -> sc.Expr:
    """A ``rows x cols`` matrix, as ``resize`` leaves it."""
    raise NotImplementedError

  # how setup and update store A and G transposed in AT and GT
  transpose = staticmethod(transpose)

  @staticmethod
  def upper_triangular(P: sc.Expr) -> sc.Expr:
    """PIQP's ``P.triangularView<Upper>()``, as the backend stores it."""
    raise NotImplementedError

  def same_structure(self, new: sc.Expr, old: sc.Expr) -> bool:
    """Whether an update's matrix ``new`` fits where ``old`` is stored: PIQP's sparse update refuses a different pattern."""
    raise NotImplementedError

  def set_G_row_zero(self, row: int) -> None:
    """PIQP's ``GT.col(row).setZero()``: row ``row`` of ``G`` is column ``row`` of ``GT``."""
    raise NotImplementedError

  def P_diagonal(self) -> sc.Expr:
    """The diagonal of ``P_utri``, which ``KKTSystem.extract_P_diag`` copies."""
    raise NotImplementedError

  # ------------------ shared ------------------

  def resize(self, n: int, p: int, m: int) -> None:
    self.n = n
    self.p = p
    self.m = m

    self.P_utri = self.zero_matrix(n, n)
    self.AT = self.zero_matrix(n, p)
    self.GT = self.zero_matrix(n, m)

    self.c = zeros(n)
    self.b = zeros(p)
    self.h_l = zeros(0)
    self.h_u = zeros(0)
    self.x_l = zeros(n)
    self.x_u = zeros(n)

    self.h_l_idx = np.zeros(0, dtype=np.int64)
    self.h_u_idx = np.zeros(0, dtype=np.int64)
    self.x_l_idx = np.zeros(n, dtype=np.int64)
    self.x_u_idx = np.zeros(n, dtype=np.int64)

    self.x_b_scaling = sc.const(np.ones(n))

  def variable_sizes(self) -> tuple[int, int, int, int, int, int]:
    """What ``Variables.resize`` takes: the sizes of ``x`` and ``y``, and of the vectors of each side of the bounds."""
    return self.n, self.p, self.n_h_l, self.n_h_u, self.n_x_l, self.n_x_u

  # In the set_* functions below, the *_idx argument lists the finite entries of the bound. It is
  # chosen when the solver is generated, so only the bound's values are read when it runs.

  # PIQP keeps a field per row of G for h_l and h_u, infinite where there is no bound. Only the
  # finite bounds exist here, in the order of their rows.

  def set_h_l(self, h_l: sc.Expr | None, h_l_idx: np.ndarray) -> None:
    self.h_l_idx = np.unique(np.asarray(h_l_idx if h_l is not None else (), dtype=np.int64))
    self.n_h_l = len(self.h_l_idx)
    self.h_l = sc.gather(h_l, index(self.h_l_idx)) if h_l is not None and self.n_h_l > 0 else zeros(0)

  def set_h_u(self, h_u: sc.Expr | None, h_u_idx: np.ndarray) -> None:
    self.h_u_idx = np.unique(np.asarray(h_u_idx if h_u is not None else (), dtype=np.int64))
    self.n_h_u = len(self.h_u_idx)
    self.h_u = sc.gather(h_u, index(self.h_u_idx)) if h_u is not None and self.n_h_u > 0 else zeros(0)

  def disable_inf_constraints(self) -> None:
    disabled = np.setdiff1d(np.arange(self.m), np.union1d(self.h_l_idx, self.h_u_idx))
    for i in disabled:
      self.set_G_row_zero(int(i))
    if len(disabled) > 0:
      # printed when the solver is generated, since the disabled rows are known then
      print(f"h_l[i] and h_u[i] are both close to -/+ infinity for i = {disabled[0]} (and potentially other indices).", file=sys.stderr)
      print("PIQP is setting the corresponding rows in G to zero (sparsity structure preserving).", file=sys.stderr)
      print("Consider removing the corresponding constraints for faster solves.", file=sys.stderr)
      # recalculate idx: the disabled rows now have the finite bounds -1 and 1
      self.h_l, self.h_l_idx = _with_rows(self.h_l, self.h_l_idx, disabled, -1.0)
      self.h_u, self.h_u_idx = _with_rows(self.h_u, self.h_u_idx, disabled, 1.0)
      self.n_h_l, self.n_h_u = len(self.h_l_idx), len(self.h_u_idx)

  def set_x_l(self, x_l: sc.Expr | None, x_l_idx: np.ndarray) -> None:
    self.n_x_l = 0
    if x_l is not None:
      self.n_x_l = len(x_l_idx)
      self.x_l_idx = np.asarray(x_l_idx, dtype=np.int64)
    # PIQP keeps the finite bounds in the first n_x_l of n fields; only those exist here
    self.x_l = sc.gather(x_l, index(self.x_l_idx)) if x_l is not None and self.n_x_l > 0 else zeros(self.n_x_l)

  def set_x_u(self, x_u: sc.Expr | None, x_u_idx: np.ndarray) -> None:
    self.n_x_u = 0
    if x_u is not None:
      self.n_x_u = len(x_u_idx)
      self.x_u_idx = np.asarray(x_u_idx, dtype=np.int64)
    # PIQP keeps the finite bounds in the first n_x_u of n fields; only those exist here
    self.x_u = sc.gather(x_u, index(self.x_u_idx)) if x_u is not None and self.n_x_u > 0 else zeros(self.n_x_u)


def _with_rows(h: sc.Expr, h_idx: np.ndarray, rows: np.ndarray, value: float) -> tuple[sc.Expr, np.ndarray]:
  """The finite bounds ``h`` of the rows ``h_idx`` with ``value`` added on ``rows``, and the rows of the result."""
  idx = np.union1d(h_idx, rows)
  added = sc.const(np.full(len(idx), value))
  return sc.index_set(added, index(np.searchsorted(idx, h_idx)), h) if len(h_idx) > 0 else added, idx


@dataclass
class SolverVars:
  """The work vectors of PIQP's ``SolverBase``, allocated by ``init_workspace``."""

  res_nr: BasicVariables = field(default_factory=BasicVariables)  # non-regularized residuals
  res: Variables = field(default_factory=Variables)  # residuals
  step: Variables = field(default_factory=Variables)  # primal and dual steps
  prox_vars: BasicVariables = field(default_factory=BasicVariables)  # proximal variables (xi, lambda, nu)
  delta_vars: BasicVariables = field(
    default_factory=BasicVariables
  )  # displacement from the proximal variables (infeasibility certificate candidates)

  # work vectors of the infeasibility certificates
  cert_work_n_1: sc.Expr = unset()
  cert_work_n_2: sc.Expr = unset()
  cert_work_p: sc.Expr = unset()
  cert_work_m_1: sc.Expr = unset()
  cert_work_m_2: sc.Expr = unset()

  # c^T x and b^T y - h_l^T z_l + h_u^T z_u - x_l^T z_bl + x_u^T z_bu, at the iterate (cert_*), at the
  # proximal centers (prox_*) and their difference (delta_*), which the certificates read
  cert_c_x: sc.Expr = unset()
  cert_dual_lin: sc.Expr = unset()
  prox_c_x: sc.Expr = unset()
  prox_dual_lin: sc.Expr = unset()
  delta_c_x: sc.Expr = unset()
  delta_dual_lin: sc.Expr = unset()

  # switched on when a factorization fails
  enable_iterative_refinement: sc.Expr = unset()

  def resize(self, data: Problem) -> None:
    for variables in (self.res_nr, self.res, self.step, self.prox_vars, self.delta_vars):
      variables.resize(*data.variable_sizes())
    self.cert_work_n_1 = zeros(data.n)
    self.cert_work_n_2 = zeros(data.n)
    self.cert_work_p = zeros(data.p)
    self.cert_work_m_1 = zeros(data.m)
    self.cert_work_m_2 = zeros(data.m)
    self.cert_c_x = sc.const(0.0)
    self.cert_dual_lin = sc.const(0.0)
    self.prox_c_x = sc.const(0.0)
    self.prox_dual_lin = sc.const(0.0)
    self.delta_c_x = sc.const(0.0)
    self.delta_dual_lin = sc.const(0.0)
