"""Reusable matrix factorizations: ``analyze(K)`` fixes the pattern and ordering at generation and provides ``factor`` and ``solve``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, overload

import numpy as np

from ..ir.expr import Expr, as_expr, gather, promote_dtype
from ..ir.layout import _is_scipy_sparse
from ..ir.types import CanonicalPattern, DType, TensorType, dtypes
from . import dense, sparse
from .entry import _sparse_right_hand_side, solve_triangular
from .symbolic import ORDERINGS, Ordering

type Assume = Literal["sym", "pos"]


@dataclass(frozen=True, eq=False)
class Factorization:
  """Base class for a reusable factorization of one matrix structure, dense or sparse.

  Created by `analyze`. Subclasses `LDLFactorization` (``assume="sym"``) and `CholeskyFactorization`
  (``assume="pos"``) expose typed ``factor`` and ``solve`` methods returning plain ``Expr`` arrays
  that cross loops and branches like any other values.
  """

  assume: Assume
  shape: tuple[int, int]
  pattern: CanonicalPattern | None
  ordering: Ordering | None
  perm: np.ndarray | None
  iperm: np.ndarray | None
  factor_pattern: CanonicalPattern | None

  @property
  def is_sparse(self) -> bool:
    return self.pattern is not None

  def _check_matrix(self, K: Expr) -> None:
    if K.type.dtype not in (dtypes.float32, dtypes.float64):
      raise TypeError(f"Factorization.factor takes a float32 or float64 matrix, got {K.type.dtype}")
    if K.shape != self.shape:
      raise ValueError(f"Factorization.factor expected matrix of shape {self.shape}, got {K.shape}")
    if self.pattern is None:
      if K.type.pattern is not None:
        raise TypeError("Factorization was analyzed for a dense matrix, got a sparse one")
    else:
      if K.type.pattern is None:
        raise TypeError("Factorization was analyzed for a sparse matrix, got a dense one")
      if K.type.pattern.digest != self.pattern.digest:
        raise ValueError("Factorization.factor received a sparse matrix with a different sparsity pattern")


@dataclass(frozen=True, eq=False)
class LDLFactorization(Factorization):
  """Reusable symmetric quasi-definite ``L D L^T`` factorization."""

  def factor(self, K: Any) -> tuple[Expr, Expr, Expr]:
    """Factor ``K`` into ``(L, d, status)`` (``L`` is ``L^T`` in reordered numbering when sparse)."""
    K_expr = as_expr(K)
    self._check_matrix(K_expr)
    if self.pattern is not None:
      assert self.ordering is not None
      return sparse.ldl(K_expr, self.ordering, transpose=True)
    if self.shape == (0, 0):
      dt = K_expr.type.dtype.numpy()
      return Expr.const(np.zeros((0, 0), dtype=dt)), Expr.const(np.zeros((0,), dtype=dt)), Expr.const(0, dtype=dtypes.int32)
    return dense.ldl(K_expr)

  def solve(self, L: Expr, d: Expr, b: Any, /) -> Expr:
    """Solve ``K x = b`` from ``(L, d)`` returned by `factor`, reordering sparse ``b`` and ``x`` automatically."""
    L, d, b_expr = as_expr(L), as_expr(d), as_expr(b)
    n = self.shape[0]
    if self.pattern is not None:
      assert self.perm is not None and self.iperm is not None
      b_expr = _sparse_right_hand_side("LDLFactorization.solve", L, b_expr)
      promote_dtype(L, d)
      if d.shape != (n,):
        raise ValueError(f"LDLFactorization.solve expected diagonal of shape {(n,)}, got {d.shape}")
      y = gather(b_expr, Expr.const(self.perm, dtype=dtypes.int64), axis=0)
      y = solve_triangular(L, y, lower=False, trans=True, unit_diagonal=True)
      y = y / (d if len(y.shape) == 1 else d.reshape((n, 1)))
      y = solve_triangular(L, y, lower=False, unit_diagonal=True)
      return gather(y, Expr.const(self.iperm, dtype=dtypes.int64), axis=0)
    out_dt = promote_dtype(L, b_expr)
    promote_dtype(L, d)
    if b_expr.shape[:1] != (n,) or len(b_expr.shape) > 2:
      raise ValueError(f"LDLFactorization.solve: the right-hand side has shape {b_expr.shape}, expected {(n,)} or {(n, 'k')}")
    if d.shape != (n,):
      raise ValueError(f"LDLFactorization.solve expected diagonal of shape {(n,)}, got {d.shape}")
    if n == 0:
      return Expr.const(np.zeros(b_expr.shape, dtype=out_dt.numpy()))
    y = solve_triangular(L, b_expr, lower=True, unit_diagonal=True)
    y = y / (d if len(y.shape) == 1 else d.reshape((n, 1)))
    return solve_triangular(L, y, lower=True, trans=True, unit_diagonal=True)


@dataclass(frozen=True, eq=False)
class CholeskyFactorization(Factorization):
  """Reusable symmetric positive definite ``L L^T`` factorization."""

  def factor(self, K: Any) -> tuple[Expr, Expr]:
    """Factor ``K`` into ``(L, status)`` (``L`` is ``L^T`` in reordered numbering when sparse)."""
    K_expr = as_expr(K)
    self._check_matrix(K_expr)
    if self.pattern is not None:
      assert self.ordering is not None
      return sparse.cholesky(K_expr, self.ordering, transpose=True)
    if self.shape == (0, 0):
      dt = K_expr.type.dtype.numpy()
      return Expr.const(np.zeros((0, 0), dtype=dt)), Expr.const(0, dtype=dtypes.int32)
    return dense.cholesky(K_expr)

  def solve(self, L: Expr, b: Any, /) -> Expr:
    """Solve ``K x = b`` from ``L`` returned by `factor`, reordering sparse ``b`` and ``x`` automatically."""
    L, b_expr = as_expr(L), as_expr(b)
    n = self.shape[0]
    if self.pattern is not None:
      assert self.perm is not None and self.iperm is not None
      b_expr = _sparse_right_hand_side("CholeskyFactorization.solve", L, b_expr)
      y = gather(b_expr, Expr.const(self.perm, dtype=dtypes.int64), axis=0)
      y = solve_triangular(L, y, lower=False, trans=True)
      y = solve_triangular(L, y, lower=False)
      return gather(y, Expr.const(self.iperm, dtype=dtypes.int64), axis=0)
    out_dt = promote_dtype(L, b_expr)
    if b_expr.shape[:1] != (n,) or len(b_expr.shape) > 2:
      raise ValueError(f"CholeskyFactorization.solve: the right-hand side has shape {b_expr.shape}, expected {(n,)} or {(n, 'k')}")
    if n == 0:
      return Expr.const(np.zeros(b_expr.shape, dtype=out_dt.numpy()))
    y = solve_triangular(L, b_expr, lower=True)
    return solve_triangular(L, y, lower=True, trans=True)


@overload
def analyze(K: Any, *, assume: Literal["sym"] = "sym", ordering: Ordering | None = None) -> LDLFactorization: ...


@overload
def analyze(K: Any, *, assume: Literal["pos"], ordering: Ordering | None = None) -> CholeskyFactorization: ...


@overload
def analyze(K: Any, *, assume: Assume, ordering: Ordering | None = None) -> LDLFactorization | CholeskyFactorization: ...


def analyze(K: Any, *, assume: Assume = "sym", ordering: Ordering | None = None) -> LDLFactorization | CholeskyFactorization:
  """Analyze the structure of ``K`` at generation time and return a reusable `Factorization`.

  ``K`` may be a square 2D ``Expr`` (dense or sparse), a SciPy sparse matrix, a ``CanonicalPattern``
  or a ``TensorType``. ``assume`` is ``"sym"`` (LDL^T without pivoting, the default) or ``"pos"``
  (Cholesky). For a sparse matrix, ``ordering`` defaults to ``"amd"`` and the symbolic ordering and
  fill-in tables are computed once here; ``.factor(K)`` returns plain arrays in the reordered
  numbering and ``.solve(...)`` applies and undoes the permutation automatically.
  """
  if assume not in ("sym", "pos"):
    raise ValueError(f"analyze: assume must be 'sym' or 'pos', got {assume!r}")

  pattern: CanonicalPattern | None
  shape: tuple[int, ...]
  dtype: DType | None = None
  if isinstance(K, CanonicalPattern):
    pattern = K
    shape = K.shape
  elif isinstance(K, TensorType):
    pattern = K.pattern
    shape = K.shape
    dtype = K.dtype
  else:
    K_expr = as_expr(K) if _is_scipy_sparse(K) or not isinstance(K, Expr) else K
    pattern = K_expr.type.pattern
    shape = K_expr.shape
    dtype = K_expr.type.dtype

  if dtype is not None and dtype not in (dtypes.float32, dtypes.float64):
    raise TypeError(f"analyze takes a float32 or float64 matrix, got {dtype}")
  if len(shape) != 2 or shape[0] != shape[1]:
    raise ValueError(f"analyze needs a square 2D matrix, got shape {shape}")

  cls: type[LDLFactorization | CholeskyFactorization] = LDLFactorization if assume == "sym" else CholeskyFactorization
  if pattern is None:
    if ordering is not None:
      raise TypeError("analyze: ordering applies to a sparse matrix, and this one is dense")
    return cls(assume=assume, shape=(shape[0], shape[1]), pattern=None, ordering=None, perm=None, iperm=None, factor_pattern=None)

  if ordering is None:
    ordering = "amd"
  elif ordering not in ORDERINGS:
    raise ValueError(f"analyze: ordering must be one of {ORDERINGS}, got {ordering!r}")
  tables = sparse._tables(pattern, ordering)
  analysis = tables.analysis
  perm = np.asarray(analysis.perm, dtype=np.int64)
  iperm = np.asarray(analysis.iperm, dtype=np.int64)
  perm.flags.writeable = False
  iperm.flags.writeable = False
  LT_pattern = sparse._factor_patterns(analysis)[0]
  return cls(
    assume=assume,
    shape=(shape[0], shape[1]),
    pattern=pattern,
    ordering=ordering,
    perm=perm,
    iperm=iperm,
    factor_pattern=LT_pattern,
  )
