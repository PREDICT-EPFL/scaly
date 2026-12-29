"""Immutable records, settings, runtime-settings vector, and linear-solver status flags for ``nlp_ipm`` (WB06 / F23 / Fatrop 1.2.0)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from ....ir.expr import Expr, zeros
from ..kkt import LinsolFlag

__all__ = ["Filter", "Iterate", "LinsolFlag", "NLPResult", "NLPSettings", "RuntimeNLPSettings", "Step"]


class Iterate(NamedTuple):
  """Primal variables, inequality slacks, and equality/bound multipliers of one ``nlp_ipm`` iterate."""

  x: Expr
  s: Expr
  lam_e: Expr
  lam_i: Expr
  z_xl: Expr
  z_xu: Expr
  z_sl: Expr
  z_su: Expr


class Step(NamedTuple):
  """Primal-dual Newton search direction for ``Iterate``."""

  dx: Expr
  ds: Expr
  dlam_e: Expr
  dlam_i: Expr
  dz_xl: Expr
  dz_xu: Expr
  dz_sl: Expr
  dz_su: Expr

  @classmethod
  def zeros(cls, n: int, m_e: int, m_i: int) -> Step:
    return cls(zeros(n), zeros(m_i), zeros(m_e), zeros(m_i), zeros(n), zeros(n), zeros(m_i), zeros(m_i))


class Filter(NamedTuple):
  """Fixed-capacity ``(theta, phi)`` line-search filter."""

  theta: Expr
  phi: Expr
  length: Expr


class NLPResult(NamedTuple):
  """Outcome of an ``nlp_ipm`` solve: primal solution, multipliers, status, and solver diagnostics."""

  x: Expr
  lam_box: Expr
  lam_e: Expr
  lam_i: Expr
  status: Expr
  iter: Expr
  obj: Expr
  primal_viol: Expr
  step_inf: Expr
  alpha: Expr
  backtracks: Expr


class RuntimeNLPSettings(NamedTuple):
  """Tolerances and iteration limit passed as a runtime ``float64`` vector under a compiled cap."""

  tol: Expr
  constr_viol_tol: Expr
  dual_inf_tol: Expr
  compl_inf_tol: Expr
  tol_acceptable: Expr
  max_iter: Expr
  mu_init: Expr

  @classmethod
  def from_vector(cls, vec: Expr) -> RuntimeNLPSettings:
    return cls(*(vec[i] for i in range(len(cls._fields))))


@dataclass(frozen=True)
class NLPSettings:
  """Configuration for ``nlp_ipm`` (reproducing Fatrop 1.2.0 / WB06 filter interior-point method).

  Runtime fields (``tol``, ``constr_viol_tol``, ``dual_inf_tol``, ``compl_inf_tol``,
  ``tol_acceptable``, ``max_iter``, ``mu_init``) can be varied at solve time under the
  compile-time ``compiled_max_iter`` cap. Algorithmic constants are fixed at code generation.
  """

  # Convergence tolerances (WB06 §2.1 & Ipopt/Fatrop defaults)
  tol: float = 1e-8
  constr_viol_tol: float = 1e-4
  dual_inf_tol: float = 1.0
  compl_inf_tol: float = 1e-4
  tol_acceptable: float = 1e-6
  acceptable_iter: int = 15
  acceptable_constr_viol_tol: float = 1e-2

  # Iteration caps
  max_iter: int = 500
  compiled_max_iter: int | None = None

  # Barrier update (WB06 §2.1 Eqs. (5)-(8) & Fatrop 1.2.0 fast monotone decrease)
  mu_init: float = 0.1
  mu_min: float = 1e-11
  kappa_mu: float = 0.2
  theta_mu: float = 1.5
  kappa_eps: float = 10.0
  mu_allow_fast_monotone_decrease: bool = True
  tau_min: float = 0.99

  # Initialization & bound damping (Fatrop BSD IpInitializer / IpEqMultInitializer / IpIterate)
  bound_push: float = 1e-2
  bound_frac: float = 1e-2
  lam_max: float = 1e3
  kappa_d: float = 1e-5
  s_max: float = 100.0
  kappa_sigma: float = 1e10

  # Inertia correction (Fatrop BSD IpSearchDirImpl)
  delta_w0: float = 1e-4
  delta_wmin: float = 1e-20
  kappa_wmin: float = 1.0 / 3.0
  kappa_wplus: float = 8.0
  kappa_wplusem: float = 100.0
  delta_w_max: float = 1e20
  delta_c_stripe: float = 1e-6
  kappa_c: float = 0.25
  max_inertia_tries: int = 24

  # Filter line search & second-order correction (WB06 §§2.3-2.4)
  gamma_theta: float = 1e-5
  gamma_phi: float = 1e-8
  eta_phi: float = 1e-8
  delta_switch: float = 1.0
  s_theta: float = 1.1
  s_phi: float = 2.3
  alpha_min_frac: float = 0.05
  max_backtracks: int = 32
  max_soc: int = 4
  kappa_soc: float = 0.99
  filter_capacity: int = 64
  max_filter_resets: int = 5
  filter_reset_trigger: int = 5

  # Soft & hard restoration (WB06 §3.3 & Fatrop BSD IpNlpResto / IpInitializerResto)
  soft_resto_factor: float = 0.9999
  resto_max_iter: int = 100
  resto_rho: float = 1000.0
  resto_tol: float = 1e-6
  required_infeasibility_reduction: float = 0.9

  # Automatic objective scaling (WB06 §3.8 + tiny-cost normalization for scaled_cost)
  nlp_scaling_max_gradient: float = 100.0
  tiny_cost_threshold: float = 1e-3

  # Condensed Cholesky / SQD static perturbation & iterative refinement
  cholesky_delta: float = 1e-8
  it_ref_max_iter: int = 15
  it_ref_tol: float = 1e-10

  @property
  def max_iter_cap(self) -> int:
    return max(int(self.max_iter), 500) if self.compiled_max_iter is None else int(self.compiled_max_iter)

  def runtime_vector(self) -> np.ndarray:
    return np.array(
      [
        float(self.tol),
        float(self.constr_viol_tol),
        float(self.dual_inf_tol),
        float(self.compl_inf_tol),
        float(self.tol_acceptable),
        float(self.max_iter),
        float(self.mu_init),
      ],
      dtype=np.float64,
    )
