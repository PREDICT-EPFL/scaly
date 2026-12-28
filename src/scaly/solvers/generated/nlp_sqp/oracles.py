"""The nonlinear program that ``nlp_sqp`` iterates on: its functions and derivatives, bounds, and optimality measures."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any

import numpy as np

from ....ir.expr import Expr, concat, equal, maximum, values as stored_values, where
from ...problem import Problem
from ..bounds import BoundClassification
from ..common import inf_norm, std_max, zeros

# ``scaly-sqp`` treats a bound at or beyond this magnitude as absent.
SQP_INF = 1e19


@dataclass(frozen=True, eq=False)
class Bounds:
  """The variable bounds and one bound pair for each constraint row, zero on both sides for the declared equalities."""

  x_lb: Expr
  x_ub: Expr
  g_lb: Expr
  g_ub: Expr


@dataclass(frozen=True, eq=False)
class Oracles:
  """The stacked functions of a ``Problem``: ``f(x)``, and ``g(x)`` with the declared equalities before the inequalities.

  Every method takes the parameters as their flat leaves. The bounds that ``cls`` proved equal are
  equality rows of the QP, and stay inequality rows of ``g`` everywhere else.
  """

  problem: Problem[Any, Any]
  cls: BoundClassification

  @property
  def n(self) -> int:
    return self.cls.n

  @property
  def n_g(self) -> int:
    return self.cls.n_eq_orig + self.cls.n_ineq_orig

  @property
  def eq_rows(self) -> np.ndarray:
    return np.concatenate([np.arange(self.cls.n_eq_orig), self.cls.n_eq_orig + self.cls.eq_from_ineq])

  @property
  def ineq_rows(self) -> np.ndarray:
    return self.cls.n_eq_orig + self.cls.ineq_kept

  def fixed(self, leaves: tuple[Expr, ...], bounds: Bounds) -> dict[str, Expr]:
    """The parameters and bounds under the names that carry them into loops and branches."""
    return {f"param{i}": leaf for i, leaf in enumerate(leaves)} | {f"bounds_{name}": side for name, side in vars(bounds).items()}

  def unpack(self, values: Mapping[str, Expr]) -> tuple[tuple[Expr, ...], Bounds]:
    """Inverse of ``fixed``, from any values that hold its names."""
    leaves = tuple(values[f"param{i}"] for i in range(len(self.problem._param_symbols)))
    return leaves, Bounds(**{field.name: values[f"bounds_{field.name}"] for field in fields(Bounds)})

  def params(self, leaves: tuple[Expr, ...]) -> Any:
    return self.problem.params.unflatten(leaves)

  def base(self, x: Expr, leaves: tuple[Expr, ...]) -> tuple[Expr, Expr]:
    out = self.problem._nlp.base.symbolic_call(x, self.params(leaves))
    return out if self.n_g > 0 else (out, zeros(0))

  def grad(self, x: Expr, leaves: tuple[Expr, ...]) -> Expr:
    return self.problem._nlp.grad.symbolic_call(x, self.params(leaves))

  def jac(self, x: Expr, leaves: tuple[Expr, ...]) -> Expr | None:
    jac = self.problem._nlp.jac
    return None if jac is None else jac.symbolic_call(x, self.params(leaves))

  def hess(self, x: Expr, leaves: tuple[Expr, ...], lam_f: Expr, lam_g: Expr) -> Expr:
    """The upper triangle of the Hessian of ``lam_f * f + lam_g . g``."""
    return self.problem._nlp.hess("upper").symbolic_call(x, self.params(leaves), (lam_f, lam_g) if self.n_g > 0 else lam_f)

  def bounds(self, leaves: tuple[Expr, ...]) -> Bounds:
    out = self.problem._nlp.bounds.symbolic_call(*leaves)
    g_lb, g_ub = out[2:] if self.cls.n_ineq_orig > 0 else (zeros(0), zeros(0))
    eq = zeros(self.cls.n_eq_orig)
    return Bounds(out[0], out[1], concat([eq, g_lb]), concat([eq, g_ub]))


def excess(v: Expr, lo: Expr, hi: Expr) -> Expr:
  """How far each entry of ``v`` lies outside its bounds."""
  return maximum(lo - v, 0.0) + maximum(v - hi, 0.0)


def violation(x: Expr, g: Expr, bounds: Bounds) -> Expr:
  """The one-norm of the constraint violation, which both globalizations use."""
  return excess(g, bounds.g_lb, bounds.g_ub).sum() + excess(x, bounds.x_lb, bounds.x_ub).sum()


def primal_residual(x: Expr, g: Expr, bounds: Bounds) -> Expr:
  return std_max(inf_norm(excess(g, bounds.g_lb, bounds.g_ub)), inf_norm(excess(x, bounds.x_lb, bounds.x_ub)))


def complementarity(v: Expr, lam: Expr, lo: Expr, hi: Expr) -> Expr:
  """The largest product of a multiplier and the distance to the bound its sign names, or the multiplier alone when that bound is absent."""
  upper = lam > 0.0
  distance = where(upper, (hi - v).abs(), (v - lo).abs())
  absent = where(upper, hi >= SQP_INF, lo <= -SQP_INF)
  return inf_norm(where(equal(lam, 0.0), 0.0, lam.abs() * where(absent, 1.0, distance)))


def stationarity(grad: Expr, jac: Expr | None, lam_box: Expr, lam_g: Expr) -> Expr:
  dual = grad + lam_box
  return inf_norm(dual if jac is None else dual + jac.T @ lam_g)


def largest(*parts: Expr | None) -> Expr:
  """The largest magnitude among the entries of vectors and sparse matrices."""
  out = Expr.const(0.0)
  for part in parts:
    if part is not None:
      out = std_max(out, inf_norm(part if part.type.pattern is None else stored_values(part)))
  return out
