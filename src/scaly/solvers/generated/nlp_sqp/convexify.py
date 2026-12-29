"""The positive definite QP Hessian of ``nlp_sqp``: curvature added normal to the equality constraints first, then on the diagonal, as in ``scaly-sqp``."""

from __future__ import annotations

from dataclasses import dataclass

from typing import NamedTuple

import numpy as np

from ....function.sugar import while_loop
from ....ir.expr import Expr, gather, index_add, norm_inf, pack, segment_sum, values as stored_values, where, zeros
from ....ir.types import CanonicalPattern, SparsityPattern
from ....linalg.sparse import positive_shift
from ..common import const_int, index
from ..kkt.sparse import rows_cols

_NORMAL_ATTEMPTS = 10


class _ConvexCarry(NamedTuple):
  P: Expr
  shift: Expr
  weight: Expr
  count: Expr


@dataclass(frozen=True, eq=False)
class Convexifier:
  """Builds ``P = H + s A^T A + diag(e) + regularization I`` on one fixed pattern, the upper triangle of ``P``.

  ``A^T A`` is constant on the linearized equality constraints, so it adds curvature without shortening the
  steps that satisfy them, which a diagonal term does.
  """

  pattern: CanonicalPattern
  regularization: float
  hess_slots: np.ndarray
  diag_slots: np.ndarray
  left: np.ndarray
  right: np.ndarray
  normal_slots: np.ndarray

  @classmethod
  def of(cls, hess: Expr, A: Expr | None, regularization: float) -> Convexifier:
    n = hess.shape[0]
    hess_rows, hess_cols = rows_cols(hess)
    left = right = np.zeros(0, dtype=np.int64)
    if A is not None:
      a_rows, a_cols = rows_cols(A)
      starts = np.searchsorted(a_rows, np.arange(A.shape[0] + 1))
      pairs = [np.triu_indices(stop - start) for start, stop in zip(starts[:-1], starts[1:], strict=True)]
      left = np.concatenate([start + i for start, (i, _) in zip(starts[:-1], pairs, strict=True)])
      right = np.concatenate([start + j for start, (_, j) in zip(starts[:-1], pairs, strict=True)])
      normal_keys = a_cols[left] * n + a_cols[right]
    else:
      normal_keys = left
    hess_keys, diag_keys = hess_rows * n + hess_cols, np.arange(n) * (n + 1)
    keys = np.unique(np.concatenate([hess_keys, diag_keys, normal_keys]))
    pattern, _ = SparsityPattern((n, n), tuple((keys // n).tolist()), tuple((keys % n).tolist())).canonicalize()
    slots = (np.searchsorted(keys, k) for k in (hess_keys, diag_keys, normal_keys))
    hess_slots, diag_slots, normal_slots = slots
    return cls(pattern, regularization, hess_slots, diag_slots, left, right, normal_slots)

  def _shifted(self, base: Expr) -> tuple[Expr, Expr]:
    """``base`` with the diagonal raised until it is positive definite, and the largest entry of what was added."""
    base = index_add(base, index(self.diag_slots), Expr.const(np.full(self.diag_slots.size, self.regularization)))
    shift = positive_shift(pack(base, self.pattern), self.regularization, "natural")
    return index_add(base, index(self.diag_slots), shift), norm_inf(shift)

  def _on_pattern(self, hess: Expr) -> Expr:
    entries = stored_values(hess)
    return zeros(self.pattern.nnz) if entries.size == 0 else index_add(zeros(self.pattern.nnz), index(self.hess_slots), entries)

  def on_diagonal(self, hess: Expr) -> Expr:
    """``P`` with no curvature normal to the constraints."""
    return pack(self._shifted(self._on_pattern(hess))[0], self.pattern)

  def __call__(self, hess: Expr, A: Expr) -> tuple[Expr, Expr]:
    """``P`` with the smallest weight tried that needs no diagonal shift, or with the last one, and the largest diagonal shift."""
    H = self._on_pattern(hess)
    a = stored_values(A)
    normal = segment_sum(gather(a, index(self.left)) * gather(a, index(self.right)), index(self.normal_slots), self.pattern.nnz)

    def attempt(st: _ConvexCarry) -> _ConvexCarry:
      P, shift = self._shifted(H + st.weight * normal)
      weight = where(st.count < 1, 1.0, 10.0 * st.weight)
      return _ConvexCarry(P=P, shift=shift, weight=weight, count=st.count + const_int(1))

    done, _ = while_loop(
      lambda st: st.shift > 0.0, attempt, _ConvexCarry(H, Expr.const(1.0), Expr.const(0.0), const_int(0)), max_iter=_NORMAL_ATTEMPTS
    )
    return pack(done.P, self.pattern), done.shift
