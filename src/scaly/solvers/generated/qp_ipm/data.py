"""QP problem data containers for dense, sparse, and multistage ``qp_ipm`` (adapted from PIQP 0.7.0, Copyright (c) 2023, EPFL, BSD-2)."""

from __future__ import annotations

import sys
from dataclasses import dataclass, field

import numpy as np

from ....ir.expr import Expr, diag, gather, index_set, pack
from ..common import const_bool, index, unset, zeros
from ..kkt import KKT
from ..kkt.block_utils import transpose_by_stages
from ..kkt.dense import row_vec, upper_triangular_dense
from ..kkt.sparse import empty_sparse, pattern_of, rows_cols, upper_triangular_sparse
from .types import BasicVariables, Variables


def _default_transpose(M: Expr) -> Expr:
  return M.T


@dataclass
class QPProblem:
  """PIQP's ``Data`` container with optional runtime active masks for parametric bounds."""

  n: int = 0
  p: int = 0
  m: int = 0

  P_utri: Expr = unset()
  AT: Expr = unset()
  GT: Expr = unset()

  c: Expr = unset()
  b: Expr = unset()
  h_l: Expr = unset()
  h_u: Expr = unset()
  x_l: Expr = unset()
  x_u: Expr = unset()

  # Runtime active masks (float64 1.0/0.0) when bounds are parametric; None when all bounds are static.
  h_l_mask: Expr | None = None
  h_u_mask: Expr | None = None
  x_l_mask: Expr | None = None
  x_u_mask: Expr | None = None
  # Runtime validity flags for bounds (crossed lo > hi or NaN)
  bounds_crossed: Expr = unset()
  bounds_nan: Expr = unset()

  n_h_l: int = 0
  n_h_u: int = 0
  n_x_l: int = 0
  n_x_u: int = 0

  h_l_idx: np.ndarray = unset()
  h_u_idx: np.ndarray = unset()
  x_l_idx: np.ndarray = unset()
  x_u_idx: np.ndarray = unset()

  h_l_finite: np.ndarray = unset()
  h_u_finite: np.ndarray = unset()
  x_l_finite: np.ndarray = unset()
  x_u_finite: np.ndarray = unset()

  x_b_scaling: Expr = unset()
  # Tiny-cost normalization factor (>= 1.0; 1.0 for normal-scale problems).
  cost_boost: Expr = unset()

  stores_pattern = False

  @staticmethod
  def zero_matrix(rows: int, cols: int) -> Expr:
    raise NotImplementedError

  transpose = staticmethod(_default_transpose)

  @staticmethod
  def upper_triangular(P: Expr) -> Expr:
    raise NotImplementedError

  def same_structure(self, new: Expr, old: Expr) -> bool:
    raise NotImplementedError

  def set_G_row_zero(self, row: int) -> None:
    raise NotImplementedError

  def P_diagonal(self) -> Expr:
    raise NotImplementedError

  def P_inf_norm(self) -> Expr:
    raise NotImplementedError

  def scale_P_scalar(self, s: Expr) -> Expr:
    raise NotImplementedError

  @property
  def has_runtime_masks(self) -> bool:
    return any(m is not None for m in (self.h_l_mask, self.h_u_mask, self.x_l_mask, self.x_u_mask))

  def resize(self, n: int, p: int, m: int) -> None:
    self.n, self.p, self.m = n, p, m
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
    self.x_b_scaling = Expr.const(np.ones(n))
    self.cost_boost = Expr.const(1.0)
    self.bounds_crossed = const_bool(False)
    self.bounds_nan = const_bool(False)

  def variable_sizes(self) -> tuple[int, int, int, int, int, int]:
    return self.n, self.p, self.n_h_l, self.n_h_u, self.n_x_l, self.n_x_u

  def set_h_l(self, h_l: Expr | None, h_l_idx: np.ndarray, mask: Expr | None = None) -> None:
    self.h_l_idx = np.unique(np.asarray(h_l_idx if h_l is not None else (), dtype=np.int64))
    self.n_h_l = len(self.h_l_idx)
    self.h_l = gather(h_l, index(self.h_l_idx)) if h_l is not None and self.n_h_l > 0 else zeros(0)
    self.h_l_mask = mask

  def set_h_u(self, h_u: Expr | None, h_u_idx: np.ndarray, mask: Expr | None = None) -> None:
    self.h_u_idx = np.unique(np.asarray(h_u_idx if h_u is not None else (), dtype=np.int64))
    self.n_h_u = len(self.h_u_idx)
    self.h_u = gather(h_u, index(self.h_u_idx)) if h_u is not None and self.n_h_u > 0 else zeros(0)
    self.h_u_mask = mask

  def disable_inf_constraints(self, *, quiet: bool = True) -> None:
    disabled = np.setdiff1d(np.arange(self.m), np.union1d(self.h_l_idx, self.h_u_idx))
    for i in disabled:
      self.set_G_row_zero(int(i))
    if len(disabled) > 0:
      if not quiet:
        print(f"h_l[i] and h_u[i] are both close to -/+ infinity for i = {disabled[0]}.", file=sys.stderr)
      self.h_l, self.h_l_idx, self.h_l_mask = _with_rows(self.h_l, self.h_l_idx, self.h_l_mask, disabled, -1.0)
      self.h_u, self.h_u_idx, self.h_u_mask = _with_rows(self.h_u, self.h_u_idx, self.h_u_mask, disabled, 1.0)
      self.n_h_l, self.n_h_u = len(self.h_l_idx), len(self.h_u_idx)

  def set_x_l(self, x_l: Expr | None, x_l_idx: np.ndarray, mask: Expr | None = None) -> None:
    self.n_x_l = 0
    if x_l is not None:
      self.n_x_l = len(x_l_idx)
      self.x_l_idx = np.asarray(x_l_idx, dtype=np.int64)
    self.x_l = gather(x_l, index(self.x_l_idx)) if x_l is not None and self.n_x_l > 0 else zeros(self.n_x_l)
    self.x_l_mask = mask

  def set_x_u(self, x_u: Expr | None, x_u_idx: np.ndarray, mask: Expr | None = None) -> None:
    self.n_x_u = 0
    if x_u is not None:
      self.n_x_u = len(x_u_idx)
      self.x_u_idx = np.asarray(x_u_idx, dtype=np.int64)
    self.x_u = gather(x_u, index(self.x_u_idx)) if x_u is not None and self.n_x_u > 0 else zeros(self.n_x_u)
    self.x_u_mask = mask


def _with_rows(h: Expr, h_idx: np.ndarray, mask: Expr | None, rows: np.ndarray, value: float) -> tuple[Expr, np.ndarray, Expr | None]:
  idx = np.union1d(h_idx, rows)
  added = Expr.const(np.full(len(idx), value))
  h_new = index_set(added, index(np.searchsorted(idx, h_idx)), h) if len(h_idx) > 0 else added
  if mask is None:
    return h_new, idx, None
  m_added = Expr.const(np.ones(len(idx)))
  m_new = index_set(m_added, index(np.searchsorted(idx, h_idx)), mask) if len(h_idx) > 0 else m_added
  return h_new, idx, m_new


class DenseQPProblem(QPProblem):
  """Dense ``QPProblem`` storing full arrays."""

  @staticmethod
  def zero_matrix(rows: int, cols: int) -> Expr:
    return Expr.const(np.zeros((rows, cols)))

  @staticmethod
  def upper_triangular(P: Expr) -> Expr:
    return upper_triangular_dense(P)

  def same_structure(self, new: Expr, old: Expr) -> bool:
    return True

  def set_G_row_zero(self, row: int) -> None:
    keep = np.ones(self.m)
    keep[row] = 0.0
    self.GT = self.GT * row_vec(Expr.const(keep))

  def P_diagonal(self) -> Expr:
    return diag(self.P_utri)

  def P_inf_norm(self) -> Expr:
    return Expr.const(0.0) if self.P_utri.size == 0 else self.P_utri.abs().max()

  def scale_P_scalar(self, s: Expr) -> Expr:
    return self.P_utri * s


class SparseQPProblem(QPProblem):
  """Sparse ``QPProblem`` storing entries on fixed sparsity patterns."""

  stores_pattern = True

  @staticmethod
  def zero_matrix(rows: int, cols: int) -> Expr:
    return empty_sparse(rows, cols)

  @staticmethod
  def upper_triangular(P: Expr) -> Expr:
    return upper_triangular_sparse(P)

  def same_structure(self, new: Expr, old: Expr) -> bool:
    return new.type.pattern == old.type.pattern

  def set_G_row_zero(self, row: int) -> None:
    in_row = np.flatnonzero(np.asarray(pattern_of(self.GT).cols) == row)
    if len(in_row) > 0:
      self.GT = pack(index_set(self.GT.values(), index(in_row), zeros(len(in_row))), pattern_of(self.GT))

  def P_diagonal(self) -> Expr:
    rows, cols = rows_cols(self.P_utri)
    on_diagonal = np.flatnonzero(rows == cols)
    if len(on_diagonal) == 0:
      return zeros(self.n)
    return index_set(zeros(self.n), index(cols[on_diagonal]), gather(self.P_utri.values(), index(on_diagonal)))

  def P_inf_norm(self) -> Expr:
    vals = self.P_utri.values()
    return Expr.const(0.0) if vals.size == 0 else vals.abs().max()

  def scale_P_scalar(self, s: Expr) -> Expr:
    if pattern_of(self.P_utri).nnz == 0:
      return self.P_utri
    return pack(self.P_utri.values() * s, pattern_of(self.P_utri))


class MultistageQPProblem(SparseQPProblem):
  """Sparse ``QPProblem`` whose matrix transpose runs stage by stage."""

  transpose = staticmethod(transpose_by_stages)


@dataclass
class SolverVars:
  """PIQP's ``SolverBase`` work vectors."""

  res_nr: BasicVariables = field(default_factory=BasicVariables)
  res: Variables = field(default_factory=Variables)
  step: Variables = field(default_factory=Variables)
  prox_vars: BasicVariables = field(default_factory=BasicVariables)
  delta_vars: BasicVariables = field(default_factory=BasicVariables)

  cert_work_n_1: Expr = unset()
  cert_work_n_2: Expr = unset()
  cert_work_p: Expr = unset()
  cert_work_m_1: Expr = unset()
  cert_work_m_2: Expr = unset()

  cert_c_x: Expr = unset()
  cert_dual_lin: Expr = unset()
  prox_c_x: Expr = unset()
  prox_dual_lin: Expr = unset()
  delta_c_x: Expr = unset()
  delta_dual_lin: Expr = unset()

  enable_iterative_refinement: Expr = unset()

  def resize(self, data: QPProblem) -> None:
    for variables in (self.res_nr, self.res, self.step, self.prox_vars, self.delta_vars):
      variables.resize(*data.variable_sizes())
    self.cert_work_n_1 = zeros(data.n)
    self.cert_work_n_2 = zeros(data.n)
    self.cert_work_p = zeros(data.p)
    self.cert_work_m_1 = zeros(data.m)
    self.cert_work_m_2 = zeros(data.m)
    self.cert_c_x = Expr.const(0.0)
    self.cert_dual_lin = Expr.const(0.0)
    self.prox_c_x = Expr.const(0.0)
    self.prox_dual_lin = Expr.const(0.0)
    self.delta_c_x = Expr.const(0.0)
    self.delta_dual_lin = Expr.const(0.0)


@dataclass(frozen=True)
class QPBackend:
  """Bundle of problem, equilibration, and KKT classes for one ``qp_ipm`` linear-solver backend."""

  name: str
  problem: type[QPProblem]
  preconditioner: type
  kkt: type[KKT]


def check_input_data(
  n: int,
  p: int,
  m: int,
  P: Expr | None = None,
  c: Expr | None = None,
  A: Expr | None = None,
  b: Expr | None = None,
  G: Expr | None = None,
  h_l: Expr | None = None,
  h_u: Expr | None = None,
  x_l: Expr | None = None,
  x_u: Expr | None = None,
  *,
  setup: bool = False,
) -> None:
  if P is not None and (P.shape[0] != n or P.shape[1] != n):
    raise ValueError("P must be square")
  if A is not None and (A.shape[0] != p or A.shape[1] != n):
    raise ValueError("A must have correct dimensions")
  if G is not None and (G.shape[0] != m or G.shape[1] != n):
    raise ValueError("G must have correct dimensions")
  if c is not None and c.shape[0] != n:
    raise ValueError("c must have correct dimensions")
  if (b is not None and b.shape[0] != p) or (setup and b is None and p > 0):
    raise ValueError("b must have correct dimensions")
  if h_l is not None and h_l.shape[0] != m:
    raise ValueError("h_l must have correct dimensions")
  if h_u is not None and h_u.shape[0] != m:
    raise ValueError("h_u must have correct dimensions")
  if setup and h_l is None and h_u is None and m > 0:
    raise ValueError("h_l or h_u should be provided")
  if x_l is not None and x_l.shape[0] != n:
    raise ValueError("x_l must have correct dimensions")
  if x_u is not None and x_u.shape[0] != n:
    raise ValueError("x_u must have correct dimensions")
