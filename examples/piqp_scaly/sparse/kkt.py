"""PIQP 0.7.0's ``sparse::KKT`` with ``KKT_ALL_ELIMINATED`` (``kkt_solver = sparse_ldlt_cond``): the condensed KKT matrix and its LDLt factorization."""

from __future__ import annotations

import numpy as np

import scaly as sc
from scaly.ir.types import CanonicalPattern
from scaly.linalg import symbolic
from scaly.linalg.symbolic import LDLSymbolic, Ordering

from ..data import Problem
from ..kkt import KKT, KKTUpdateOptions
from ..utils import index, unset, zeros
from .utils import empty_sparse, pattern_of, upper_triangular


class SparseKKT(KKT):
  """PIQP's ``sparse::KKT<T, I, KKT_ALL_ELIMINATED>``.

  Both the equality and the inequality rows are eliminated, so the matrix it factorizes is ``n x n``:
  ``P + diag(x_reg) + 1/delta * AT A + GT W^-1 G``, factored as ``L D L^T``.
  """

  # the field tables of KKT: what the factorization writes, what solve reads, what only setup and
  # update write
  factor_fields = ("m_delta", "m_z_reg_inv", "GT_W_delta_inv_G", "LT", "D", "D_inv")
  # what solve reads, and P_strict_utri, which eval_P_x reads in the iterative refinement
  solve_fields = ("m_delta", "m_z_reg_inv", "LT", "D_inv", "P_strict_utri")

  def param_fields(self, data: Problem) -> tuple[str, ...]:
    return ("AT_A", "P_strict_utri")

  m_delta: sc.Expr

  m_z_reg_inv: sc.Expr

  # the fill-reducing ordering, chosen when the solver is generated: one of symbolic.ORDERINGS
  ordering: Ordering = "amd"

  # One analysis of the KKT pattern, which also holds PIQP's ordering, PKPt and PKi:
  # - the ordering: perm[new] = old and iperm[old] = new (PIQP's ordering.perm and ordering.inv)
  # - PKPt, the permuted KKT matrix: a_ptr and a_rows, its lower triangle column by column, which
  #   is its upper triangle row by row. Its values are not stored: the numeric factorization reads
  #   the KKT's values through a_source.
  # - PKi: a_source[t] is the KKT entry that entry t of PKPt reads, the inverse of PIQP's PKi
  # - the symbolic factorization of PKPt: the elimination tree (parent) and the pattern of L
  #   (l_ptr, l_rows)
  ldlt: LDLSymbolic

  # the numeric factorization of PKPt = L D L^T, in the permuted numbering: LT = L^T, unit upper
  # triangular, stored row by row, which is L column by column (PIQP's L_vals), and the diagonal
  # of D (PIQP's D)
  LT: sc.Expr
  D: sc.Expr
  D_inv: sc.Expr  # 1 / D, so that each solve multiplies

  work_z: sc.Expr  # working variable
  rhs: sc.Expr  # stores the rhs and the solution
  rhs_perm: sc.Expr  # permuted rhs

  # KKT_ALL_ELIMINATED's workspace (kkt_all_eliminated.hpp)
  AT_A: sc.Expr  # upper triangle of AT A
  GT_W_delta_inv_G: sc.Expr  # upper triangle of GT W^-1 G

  # the entries of P_utri above the diagonal, for eval_P_x: built once here, so that each product
  # reads them as stored instead of copying them out of P_utri
  P_strict_utri: sc.Expr

  # Where each stored entry of P_utri, AT_A and GT_W_delta_inv_G lands in the KKT matrix's values.
  # Patterns are fixed when the solver is generated, so these are NumPy arrays of the generator.
  P_utri_to_Ki: np.ndarray
  AT_A_to_Ki: np.ndarray
  GT_G_to_Ki: np.ndarray
  diag_to_Ki: np.ndarray  # where each diagonal entry is, which PIQP finds from PKPt's column starts

  # the KKT matrix's pattern, upper triangle. PIQP keeps it local to the constructor.
  KKT_pattern: CanonicalPattern

  def __init__(self, data: Problem) -> None:
    n_kkt = self.kkt_size(data)

    # PIQP's sparse KKT never sets m_delta before init_workspace reads it. Its value does not
    # matter there: GT_W_delta_inv_G is recomputed from z_reg before every factorization.
    self.m_delta = sc.const(1.0)

    # init workspace
    self.m_z_reg_inv = zeros(data.m)
    self.work_z = zeros(data.m)
    self.rhs = zeros(n_kkt)
    self.rhs_perm = zeros(n_kkt)

    self.ldlt = unset()
    self.LT = unset()
    self.D = unset()
    self.D_inv = unset()

    self.init_workspace(data)
    self.KKT_pattern = self.create_kkt_matrix(data)

    self.permute_and_factorize()

  @staticmethod
  def kkt_size(data: Problem) -> int:
    """PIQP's ``kkt_size`` for ``KKT_ALL_ELIMINATED``: only the ``n`` primal rows remain."""
    return data.n

  def init_workspace(self, data: Problem) -> None:
    """``init_workspace`` of ``kkt_all_eliminated.hpp``.

    PIQP also stores ``A`` and ``G`` (the transposes of ``AT`` and ``GT``), a ``tmp_scatter`` work
    vector and the ``*_to_Ki`` maps. Here the patterns are known when the solver is generated, so the
    products below are written out entry by entry with no scatter vector or stored transpose, and
    the maps become NumPy index arrays of the generator, with no memory in the generated code.
    """
    # The products' patterns are found at generation; only their values are computed, and only above the diagonal.
    self.AT_A = empty_sparse(data.n, data.n)
    self.update_AT_A(data)
    self.update_P_strict_utri(data)
    if data.m > 0:
      GT_G = upper_triangular(data.GT @ data.GT.T)
      W_delta_inv = 1.0 / (1.0 + self.m_delta)
      self.GT_W_delta_inv_G = sc.pack(GT_G.values() * W_delta_inv, pattern_of(GT_G))
    else:
      self.GT_W_delta_inv_G = empty_sparse(data.n, data.n)

  def create_kkt_matrix(self, data: Problem) -> CanonicalPattern:
    """``create_kkt_matrix`` of ``kkt_all_eliminated.hpp``: the pattern of ``P_utri + I + AT_A + GT_W_delta_inv_G`` and the ``*_to_Ki`` maps.

    Its values are not computed: PIQP's are never factorized, since ``update_kkt_cost_scalings``
    zeroes them and the three blocks are added through the maps before every factorization. The
    identity only makes sure every diagonal entry is stored, for ``x_reg`` and for the LDLt pivots.
    A map's index ``k`` counts the source's entries in the order of its ``values()``.
    """
    n = data.n
    sources = (data.P_utri, self.AT_A, self.GT_W_delta_inv_G)
    patterns = [(np.arange(n), np.arange(n))]  # diagonal_rho
    patterns += [(np.asarray(pattern_of(M).rows, dtype=np.int64), np.asarray(pattern_of(M).cols, dtype=np.int64)) for M in sources]
    assert all(np.all(rows <= cols) for rows, cols in patterns), "the KKT matrix is stored upper triangular"

    # one key per entry, row by row: Scaly's order for a sparse value
    keys = np.unique(np.concatenate([rows * n + cols for rows, cols in patterns]))
    KKT_pattern, _ = sc.SparsityPattern((n, n), rows=tuple((keys // n).tolist()), cols=tuple((keys % n).tolist())).canonicalize()

    # compute mappings
    self.P_utri_to_Ki, self.AT_A_to_Ki, self.GT_G_to_Ki = (np.searchsorted(keys, rows * n + cols) for rows, cols in patterns[1:])
    self.diag_to_Ki = np.searchsorted(keys, np.arange(n) * n + np.arange(n))
    return KKT_pattern

  def permute_and_factorize(self) -> None:
    """The end of PIQP's constructor: ``ordering.init(KKT)``, ``permute_sparse_symmetric_matrix`` and ``ldlt.factorize_symbolic_upper_triangular(PKPt)``.

    ``symbolic.ldl`` does all three in one analysis of the KKT pattern, when the solver is
    generated, and ``ldlt`` holds the ordering, the pattern of PKPt with its map to the KKT, and
    the pattern of L (see the comment on ``ldlt``).
    """
    self.ldlt = symbolic.ldl(self.KKT_pattern, self.ordering)

    # PIQP's factorize_symbolic also resizes L_vals, D and D_inv. Here they get their pattern and size,
    # values are zero until update_scalings_and_factor runs. Row k of LT is column k of L with its diagonal.
    n = self.ldlt.n
    rows = np.concatenate([np.repeat(np.arange(n), np.diff(self.ldlt.l_ptr)), np.arange(n)])
    cols = np.concatenate([np.asarray(self.ldlt.l_rows, dtype=np.int64), np.arange(n)])
    order = np.lexsort((cols, rows))
    LT_pattern = CanonicalPattern((n, n), tuple(rows[order].tolist()), tuple(cols[order].tolist()))
    self.LT = sc.pack(zeros(LT_pattern.nnz), LT_pattern)
    self.D = zeros(n)
    self.D_inv = zeros(n)

  def update_scalings_and_factor(self, data: Problem, delta: sc.Expr, x_reg: sc.Expr, z_reg: sc.Expr) -> sc.Expr:
    """PIQP's ``update_scalings_and_factor``: write the KKT matrix's values for ``delta``, ``x_reg`` and ``z_reg``, then factor it numerically.

    Returns whether every pivot is usable, PIQP's ``n == PKPt.cols()``. Scaly's test is stricter
    than PIQP's, which only fails on a zero pivot: a pivot no larger than machine epsilon times its
    diagonal entry, or an infinite one, fails too.
    """
    self.m_delta = delta
    self.m_z_reg_inv = 1.0 / z_reg

    # update_GT_W_delta_inv_G: GT (W + delta)^-1 G, with (W + delta)^-1 = 1 / z_reg on each row of G
    if data.m > 0:
      G_rows = np.asarray(pattern_of(data.GT).cols, dtype=np.int64)  # a column of GT is a row of G
      GT_W = sc.pack(data.GT.values() * sc.gather(self.m_z_reg_inv, index(G_rows)), pattern_of(data.GT))
      GT_W_G = upper_triangular(GT_W @ data.GT.T)
      assert pattern_of(GT_W_G).digest == pattern_of(self.GT_W_delta_inv_G).digest
      self.GT_W_delta_inv_G = GT_W_G

    # update_kkt_cost_scalings, update_kkt_equality_scalings and update_kkt_inequality_scaling:
    # each entry of the KKT matrix is the sum of the entries the maps send to it
    delta_inv = 1.0 / self.m_delta
    parts = [(data.P_utri.values(), self.P_utri_to_Ki), (x_reg, self.diag_to_Ki)]
    parts += [(self.AT_A.values() * delta_inv, self.AT_A_to_Ki), (self.GT_W_delta_inv_G.values(), self.GT_G_to_Ki)]
    parts = [(values, to_Ki) for values, to_Ki in parts if len(to_Ki) > 0]
    values = sc.segment_sum(sc.concat([v for v, _ in parts]), index(np.concatenate([k for _, k in parts])), self.KKT_pattern.nnz)
    KKT = sc.pack(values, self.KKT_pattern)

    # ldlt.factorize_numeric_upper_triangular(PKPt): reads the KKT's values through ldlt.a_source
    self.LT, self.D, status = sc.linalg.ldl(KKT, ordering=self.ordering, transpose=True)
    self.D_inv = 1.0 / self.D
    return sc.equal(status, 0)

  def solve(self, data: Problem, rhs_x: sc.Expr, rhs_y: sc.Expr, rhs_z: sc.Expr) -> tuple[sc.Expr, sc.Expr, sc.Expr]:
    """PIQP's ``solve``: the condensed right-hand side, its solve with the factorization, then ``lhs_y`` and ``lhs_z`` from ``lhs_x``.

    Returns ``(lhs_x, lhs_y, lhs_z)``.
    """
    delta_inv = 1.0 / self.m_delta

    self.rhs = rhs_x
    if data.m > 0:
      self.work_z = self.m_z_reg_inv * rhs_z
      self.rhs = self.rhs + data.GT @ self.work_z
    if data.p > 0:
      self.rhs = self.rhs + delta_inv * (data.AT @ rhs_y)
    self.rhs_perm = sc.gather(self.rhs, index(self.ldlt.perm))

    self.rhs_perm = self.solve_ldlt_in_place(self.rhs_perm)

    # we reuse the memory of rhs for the solution
    self.rhs = sc.gather(self.rhs_perm, index(self.ldlt.iperm))

    lhs_x = self.rhs
    lhs_y = delta_inv * (data.AT.T @ lhs_x) - delta_inv * rhs_y if data.p > 0 else zeros(0)
    lhs_z = (data.GT.T @ lhs_x - rhs_z) * self.m_z_reg_inv if data.m > 0 else zeros(0)
    return lhs_x, lhs_y, lhs_z

  def solve_ldlt_in_place(self, x: sc.Expr) -> sc.Expr:
    """PIQP's ``solve_ldlt_in_place``: ``x`` with ``L D L^T x = b`` for ``b`` in the permuted numbering.

    PIQP's lsolve, dsolve and ltsolve: both triangular solves read ``LT`` as stored, and
    ``trans=True`` solves with ``L``. The generated code can overwrite ``b``'s buffer, as PIQP does.
    """
    x = sc.linalg.solve_triangular(self.LT, x, lower=False, trans=True, unit_diagonal=True)  # L y = b
    x = x * self.D_inv
    return sc.linalg.solve_triangular(self.LT, x, lower=False, unit_diagonal=True)  # L^T x = y

  def eval_P_x(self, data: Problem, alpha: float, x: sc.Expr) -> sc.Expr:
    """PIQP's ``eval_P_x``: ``alpha * P x``, with ``P`` from its upper triangle and the transpose of its strictly upper one."""
    return alpha * (data.P_utri @ x) + alpha * (self.P_strict_utri.T @ x)

  def eval_A_xn_and_AT_xt(self, data: Problem, alpha_n: float, alpha_t: float, xn: sc.Expr, xt: sc.Expr) -> tuple[sc.Expr, sc.Expr]:
    """PIQP's ``eval_A_xn_and_AT_xt``: ``(alpha_n * A xn, alpha_t * AT xt)``."""
    if data.p == 0:
      return zeros(0), zeros(data.n)
    return alpha_n * (data.AT.T @ xn), alpha_t * (data.AT @ xt)

  def eval_G_xn_and_GT_xt(self, data: Problem, alpha_n: float, alpha_t: float, xn: sc.Expr, xt: sc.Expr) -> tuple[sc.Expr, sc.Expr]:
    """PIQP's ``eval_G_xn_and_GT_xt``: ``(alpha_n * G xn, alpha_t * GT xt)``."""
    if data.m == 0:
      return zeros(0), zeros(data.n)
    return alpha_n * (data.GT.T @ xn), alpha_t * (data.GT @ xt)

  def update_P_strict_utri(self, data: Problem) -> None:
    """``P_strict_utri``: the entries of ``P_utri`` above the diagonal, picked out by positions found at generation."""
    P_pattern = pattern_of(data.P_utri)
    rows, cols = np.asarray(P_pattern.rows), np.asarray(P_pattern.cols)
    strict = np.flatnonzero(rows < cols)
    pattern, _ = sc.SparsityPattern(P_pattern.shape, rows=tuple(rows[strict].tolist()), cols=tuple(cols[strict].tolist())).canonicalize()
    self.P_strict_utri = sc.pack(sc.gather(data.P_utri.values(), index(strict)), pattern)

  def update_data(self, data: Problem, options: KKTUpdateOptions) -> None:
    """``update_data_impl`` of ``kkt_all_eliminated.hpp``: the workspace that depends on the matrices an update changed.

    PIQP also refreshes its copies ``A`` and ``G`` with ``transpose_no_allocation``. There are no such
    copies here: every product reads ``AT`` and ``GT`` through index tables found at generation.
    ``GT_W_delta_inv_G`` is recomputed from ``GT`` before every factorization, so a new ``G`` needs
    nothing here.
    """
    # P_strict_utri is this port's copy of P_utri's entries above the diagonal (for eval_P_x)
    if options & KKTUpdateOptions.KKT_UPDATE_P:
      self.update_P_strict_utri(data)

    if options & KKTUpdateOptions.KKT_UPDATE_A:
      self.update_AT_A(data)

  def update_AT_A(self, data: Problem) -> None:
    """``update_AT_A``: the values of ``AT_A`` for new values of ``A``, on its fixed pattern.

    Entry ``(i, j)`` of ``AT A``, ``i <= j``, sums ``A[k, i] * A[k, j]`` over the rows ``k`` of ``A``,
    which are the entries ``(i, k)`` and ``(j, k)`` of ``AT``. Which pairs of stored entries of ``AT``
    meet in a column, and which entry of ``AT_A`` each pair adds to, is found at generation. The
    generated code multiplies each pair and adds it into its entry, with no scatter vector, and
    computes no entry below the diagonal.
    """
    if data.p == 0:
      return
    n = data.n
    rows, cols = np.asarray(pattern_of(data.AT).rows), np.asarray(pattern_of(data.AT).cols)
    left, right = [], []
    for k in range(data.p):
      in_col = np.flatnonzero(cols == k)  # the stored entries of column k of AT, row k of A
      s, t = np.meshgrid(in_col, in_col, indexing="ij")
      upper = rows[s] <= rows[t]
      left.append(s[upper])
      right.append(t[upper])
    left, right = np.concatenate(left), np.concatenate(right)
    # AT_A's pattern is the entries the pairs reach; it is row-major, so an entry's position is found from row * n + col
    target = rows[left].astype(np.int64) * n + rows[right]
    # the pairs are taken in the order of the entries they add to, so each entry sums a contiguous run of pairs
    order = np.argsort(target, kind="stable")
    left, right, target = left[order], right[order], target[order]
    keys = np.unique(target)
    pattern, _ = sc.SparsityPattern((n, n), rows=tuple((keys // n).tolist()), cols=tuple((keys % n).tolist())).canonicalize()
    position = np.searchsorted(keys, target)
    values = data.AT.values()
    products = sc.gather(values, index(left)) * sc.gather(values, index(right))
    self.AT_A = sc.pack(sc.segment_sum(products, index(position), pattern.nnz), pattern)
