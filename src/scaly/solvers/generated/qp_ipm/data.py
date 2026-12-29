"""Static compile-time QP structure (``QPForm``, ``QPBackend``) and input checks for ``qp_ipm``."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ....ir.expr import Expr, index_set, pack, zeros
from ..common import index
from ..kkt import KKT, KKTMatrices
from ..kkt.block import MultistageKKT, SparseDataMultistageKKT
from ..kkt.block_utils import transpose_by_stages
from ..kkt.dense import DenseKKT
from ..kkt.sparse import SparseKKT, empty_sparse, pattern_of


@dataclass(frozen=True)
class QPBackend:
  """Compile-time linear-solver choice for ``qp_ipm``."""

  name: str
  is_sparse: bool
  kkt_cls: Callable[[KKTMatrices], KKT]
  use_stage_loops: bool = False

  def zero_matrix(self, rows: int, cols: int) -> Expr:
    return empty_sparse(rows, cols) if self.is_sparse else zeros((rows, cols))

  def transpose(self, M: Expr) -> Expr:
    return transpose_by_stages(M) if self.use_stage_loops else M.T

  def same_structure(self, new: Expr, old: Expr) -> bool:
    return (not self.is_sparse) or new.type.pattern == old.type.pattern


DENSE = QPBackend("dense", False, DenseKKT)
SPARSE = QPBackend("sparse", True, SparseKKT)
MULTISTAGE_DENSE_BLOCKS = QPBackend("multistage_dense_blocks", True, MultistageKKT, use_stage_loops=True)
MULTISTAGE_DENSE_BLOCKS_SPARSE_DATA = QPBackend("multistage_dense_blocks_sparse_data", True, SparseDataMultistageKKT, use_stage_loops=True)


def zero_disabled_G_rows(backend: QPBackend, m: int, disabled: np.ndarray, GT: Expr) -> Expr:
  """Zero out statically disabled rows of ``G`` (columns of ``GT``) before equilibration or scaling."""
  if disabled.size == 0 or m == 0:
    return GT
  if not backend.is_sparse:
    keep = np.ones(m, dtype=np.float64)
    keep[disabled] = 0.0
    return GT * Expr.const(keep)[None, :]
  pat = pattern_of(GT)
  cols = np.asarray(pat.cols, dtype=np.int64)
  in_disabled = np.flatnonzero(np.isin(cols, disabled))
  if in_disabled.size == 0:
    return GT
  return pack(index_set(GT.values(), index(in_disabled), zeros(int(in_disabled.size))), pat)


@dataclass(frozen=True, eq=False)
class QPForm:
  """Static compile-time structure of one QP: dimensions, active bound indices, mask flags, and KKT analyzer."""

  n: int
  p: int
  m: int
  backend: QPBackend
  kkt: KKT

  h_l_finite: np.ndarray
  h_u_finite: np.ndarray
  x_l_finite: np.ndarray
  x_u_finite: np.ndarray

  disabled_h: np.ndarray
  h_l_idx: np.ndarray
  h_u_idx: np.ndarray
  x_l_idx: np.ndarray
  x_u_idx: np.ndarray

  # Precomputed partitions of inequality indices for condensed KKT recovery.
  h_both: np.ndarray
  h_both_l: np.ndarray
  h_both_u: np.ndarray
  h_l_only: np.ndarray
  h_l_only_pos: np.ndarray
  h_u_only: np.ndarray
  h_u_only_pos: np.ndarray

  has_h_l_mask: bool
  has_h_u_mask: bool
  has_x_l_mask: bool
  has_x_u_mask: bool

  @property
  def n_h_l(self) -> int:
    return int(self.h_l_idx.size)

  @property
  def n_h_u(self) -> int:
    return int(self.h_u_idx.size)

  @property
  def n_x_l(self) -> int:
    return int(self.x_l_idx.size)

  @property
  def n_x_u(self) -> int:
    return int(self.x_u_idx.size)

  @property
  def has_runtime_masks(self) -> bool:
    return self.has_h_l_mask or self.has_h_u_mask or self.has_x_l_mask or self.has_x_u_mask

  def variable_sizes(self) -> tuple[int, int, int, int, int, int]:
    return self.n, self.p, self.n_h_l, self.n_h_u, self.n_x_l, self.n_x_u

  def zero_disabled_G_rows(self, GT: Expr) -> Expr:
    return zero_disabled_G_rows(self.backend, self.m, self.disabled_h, GT)

  @classmethod
  def build(
    cls,
    *,
    n: int,
    p: int,
    m: int,
    mats: KKTMatrices,
    backend: QPBackend,
    h_l_finite: np.ndarray,
    h_u_finite: np.ndarray,
    x_l_finite: np.ndarray,
    x_u_finite: np.ndarray,
    has_h_l_mask: bool,
    has_h_u_mask: bool,
    has_x_l_mask: bool,
    has_x_u_mask: bool,
  ) -> QPForm:
    disabled_h = np.setdiff1d(np.arange(m, dtype=np.int64), np.union1d(h_l_finite, h_u_finite))
    h_l_idx = np.union1d(h_l_finite, disabled_h) if disabled_h.size > 0 else h_l_finite
    h_u_idx = np.union1d(h_u_finite, disabled_h) if disabled_h.size > 0 else h_u_finite

    h_both = np.intersect1d(h_l_idx, h_u_idx)
    h_l_only = np.setdiff1d(h_l_idx, h_u_idx)
    h_u_only = np.setdiff1d(h_u_idx, h_l_idx)
    kkt = backend.kkt_cls(mats)
    return cls(
      n=n,
      p=p,
      m=m,
      backend=backend,
      kkt=kkt,
      h_l_finite=h_l_finite,
      h_u_finite=h_u_finite,
      x_l_finite=x_l_finite,
      x_u_finite=x_u_finite,
      disabled_h=disabled_h,
      h_l_idx=h_l_idx,
      h_u_idx=h_u_idx,
      x_l_idx=x_l_finite,
      x_u_idx=x_u_finite,
      h_both=h_both,
      h_both_l=np.searchsorted(h_l_idx, h_both),
      h_both_u=np.searchsorted(h_u_idx, h_both),
      h_l_only=h_l_only,
      h_l_only_pos=np.searchsorted(h_l_idx, h_l_only),
      h_u_only=h_u_only,
      h_u_only_pos=np.searchsorted(h_u_idx, h_u_only),
      has_h_l_mask=has_h_l_mask,
      has_h_u_mask=has_h_u_mask,
      has_x_l_mask=has_x_l_mask,
      has_x_u_mask=has_x_u_mask,
    )


def pack_bound_side(
  bound: Expr | None,
  raw_idx: np.ndarray,
  disabled: np.ndarray,
  disabled_fill: float,
  mask: Expr | None,
) -> tuple[Expr, Expr]:
  """Compact one inequality bound side onto ``union(raw_idx, disabled)`` and pad its optional runtime mask."""
  idx = np.unique(np.asarray(raw_idx if bound is not None else (), dtype=np.int64))
  vals = bound[idx] if bound is not None and idx.size > 0 else zeros(0)
  if disabled.size > 0:
    full_idx = np.union1d(idx, disabled)
    added = Expr.const(np.full(full_idx.size, disabled_fill))
    vals = index_set(added, index(np.searchsorted(full_idx, idx)), vals) if idx.size > 0 else added
    if mask is not None:
      m_added = Expr.const(np.ones(full_idx.size))
      mask = index_set(m_added, index(np.searchsorted(full_idx, idx)), mask) if idx.size > 0 else m_added
  return vals, (zeros(0) if mask is None else mask)


def pack_box_side(bound: Expr | None, idx: np.ndarray, mask: Expr | None) -> tuple[Expr, Expr]:
  """Compact one variable bound side onto ``idx`` and return ``(vals, mask_or_empty)``."""
  vals = bound[idx] if bound is not None and idx.size > 0 else zeros(0)
  return vals, (zeros(0) if mask is None else mask)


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
