"""Settings of ``nlp_sqp``: those fixed at generation, and the tolerances and iteration limits read at run time."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from ....ir.expr import Expr
from ..common import I32
from ..qp_ipm.types import QPSettings, RuntimeQPSettings


class RuntimeSQPSettings(NamedTuple):
  """The settings a generated ``nlp_sqp`` reads at each call."""

  tol: Expr
  dual_tol: Expr
  max_iter: Expr  # int32
  qp_tol: Expr
  qp_max_iter: Expr  # int32

  @classmethod
  def from_vector(cls, vec: Expr) -> RuntimeSQPSettings:
    return cls(vec[0], vec[1], vec[2].cast(I32), vec[3], vec[4].cast(I32))

  def qp(self) -> RuntimeQPSettings:
    """The QP's settings. As in ``scaly-sqp``, one tolerance sets every test of PIQP."""
    return RuntimeQPSettings(*(self.qp_tol,) * 6, max_iter=self.qp_max_iter)


@dataclass(frozen=True)
class SQPSettings:
  """The settings of ``scaly-sqp`` with its defaults, and three more.

  ``tol``, ``dual_tol``, ``max_iter``, ``qp_tol`` and ``qp_max_iter`` are read at run time, the two limits
  under the compiled caps ``max_iter_cap`` and ``qp_max_iter_cap``. The others are fixed at generation.

  ``tiny_cost_threshold`` multiplies a cost whose gradient and Hessian at the start are all smaller than
  it, so that the largest is one. The tolerances are absolute, and a tiny cost would meet them anywhere.
  Zero disables it. ``qp_reuse_scaling`` keeps the QP equilibration of the first iteration.
  """

  max_iter: int = 50
  max_iter_cap: int = 100
  tol: float = 1e-6
  dual_tol: float = 1e-4
  line_search_beta: float = 0.7
  merit: float = 10.0
  regularization: float = 1e-6
  qp_max_iter: int = 50
  qp_max_iter_cap: int = 250
  qp_tol: float = 1e-6
  watchdog: int = 0
  globalization: str = "filter"
  hessian: str = "exact"
  tiny_cost_threshold: float = 0.05
  qp_reuse_scaling: bool = False

  def __post_init__(self) -> None:
    for name in ("max_iter", "max_iter_cap", "qp_max_iter", "qp_max_iter_cap", "watchdog"):
      value, least = getattr(self, name), 0 if name == "watchdog" else 1
      if isinstance(value, bool) or not isinstance(value, int) or value < least:
        raise ValueError(f"nlp_sqp: {name} must be an integer of at least {least}, got {value!r}")
    for name in ("tol", "dual_tol", "line_search_beta", "merit", "regularization", "qp_tol"):
      value = getattr(self, name)
      if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"nlp_sqp: {name} must be finite and positive, got {value!r}")
    if self.line_search_beta >= 1.0:
      raise ValueError(f"nlp_sqp: line_search_beta must be below 1, got {self.line_search_beta!r}")
    if self.globalization not in ("filter", "l1"):
      raise ValueError(f"nlp_sqp: globalization must be 'filter' or 'l1', got {self.globalization!r}")
    if self.globalization == "filter" and self.watchdog:
      raise ValueError("nlp_sqp: watchdog applies only to globalization='l1'")
    if self.hessian not in ("exact", "objective"):
      raise ValueError(f"nlp_sqp: hessian must be 'exact' or 'objective', got {self.hessian!r}")

  @property
  def compiled_max_iter(self) -> int:
    return max(self.max_iter, self.max_iter_cap)

  def qp(self) -> QPSettings:
    return QPSettings(max_iter=self.qp_max_iter, max_iter_cap=self.qp_max_iter_cap)

  def runtime_vector(self) -> np.ndarray:
    return np.array([self.tol, self.dual_tol, self.max_iter, self.qp_tol, self.qp_max_iter], dtype=np.float64)
