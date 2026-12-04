"""Ruiz equilibration, PIQP 0.7.0's ``dense::RuizEquilibration``: the dense version of ``piqp_sparse.preconditioner``.

The iteration and the scaling it returns are the sparse one's. What changes is how the norms are
taken and the matrices scaled: by whole columns and rows of ``P_utri``, ``A`` and ``G``.
"""

from __future__ import annotations

import numpy as np

import scaly as sc

from piqp_sparse.data import Data
from piqp_sparse.preconditioner import Scaling, limit_scaling, scale_bounds
from piqp_sparse.settings import Settings
from piqp_sparse.utils import inf_norm, loop

from .data import Structure


def _row(v: sc.Expr) -> sc.Expr:
  return v.reshape((1, v.shape[0]))


def _column(v: sc.Expr) -> sc.Expr:
  return v.reshape((v.shape[0], 1))


def P_column_norms(P: sc.Expr) -> sc.Expr:
  """The largest magnitude in each column of ``P``, from its upper triangle: PIQP's ``max(P_utri.col(k).head(k), P_utri.row(k).tail(n - k))``."""
  P = P.abs()
  return sc.maximum(P.max(axis=0), P.max(axis=1))


def kkt_scaling(s: Structure, data: dict[str, sc.Expr]) -> sc.Expr:
  """The largest magnitude in each column of the full KKT matrix, PIQP's dense ``kkt_scaling`` block.

  [ P AT GT D ]
  [ A 0  0  0 ]
  [ G 0  0  0 ]
  [ D 0  0  0 ]
  """
  delta_x = sc.maximum(P_column_norms(data["P"]), data["x_b_scaling"]) if s.n else data["x_b_scaling"]
  parts = []
  if s.p:
    A = data["A"].abs()
    delta_x = sc.maximum(delta_x, A.max(axis=0))
    parts.append(A.max(axis=1))
  if s.m:
    G = data["G"].abs()
    delta_x = sc.maximum(delta_x, G.max(axis=0))
    parts.append(G.max(axis=1))
  return sc.concat([delta_x, *parts]) if parts else delta_x


def cost_scaling(s: Structure, data: dict[str, sc.Expr]) -> sc.Expr:
  """``gamma``, PIQP's ``cost_scaling`` block: one over the mean column norm of ``P``, at least ``|c|_inf``."""
  col_norm = P_column_norms(data["P"])
  # average over the columns of P which are actually populated, since empty
  # columns carry no cost and would only drag the average towards zero
  n_populated = sc.cast(col_norm > 0.0, sc.dtypes.float64).sum()
  gamma_sum = sc.where(col_norm > 0.0, col_norm, 0.0).sum()
  gamma = sc.where(n_populated > 0.0, gamma_sum / n_populated, 0.0)
  gamma = limit_scaling(gamma)
  gamma = sc.maximum(gamma, inf_norm(data["c"]))
  gamma = limit_scaling(gamma)
  return 1.0 / gamma


def scale_cost_A_G(s: Structure, data: dict[str, sc.Expr], delta_x: sc.Expr, delta_y: sc.Expr, delta_z: sc.Expr) -> None:
  """The ``scale cost``, ``scale AT`` and ``scale GT`` blocks of ``scale_data``, without ``c``.

  ``P_utri.col(k).head(k + 1) *= d(k)`` and then ``P_utri.row(k).tail(n - k) *= d(k)``: each entry
  by its column's scaling and then by its row's. ``AT = diag(d_x) AT diag(d_y)``, so ``A`` by its
  column's and then by its row's, and ``G`` alike.
  """
  # scale cost
  data["P"] = data["P"] * _row(delta_x) * _column(delta_x)
  # scale AT
  if s.p:
    data["A"] = data["A"] * _row(delta_x) * _column(delta_y)
  # scale GT
  if s.m:
    data["G"] = data["G"] * _row(delta_x) * _column(delta_z)


def scale_data(s: Structure, data: Data, settings: Settings) -> tuple[Data, Scaling]:
  """PIQP's dense ``scale_data`` without ``reuse_prev_scaling``: at most ``preconditioner_iter`` Ruiz iterations."""
  n, p = s.n, s.p
  epsilon = 1e-3

  # init scaling in case max_iter is 0
  state = {
    "P": data.P,
    "c": data.c,
    "A": data.A,
    "G": data.G,
    "x_b_scaling": data.x_b_scaling,
    "cost": sc.const(1.0),
    "delta": sc.const(np.ones(n + p + s.m)),
    "delta_b": sc.const(np.ones(n)),
    "delta_iter": sc.const(np.zeros(n + p + s.m)),
    "delta_iter_b": sc.const(np.zeros(n)),
  }

  def check_exit_cond(st: dict[str, sc.Expr], _: dict[str, sc.Expr]) -> sc.Expr:
    """PIQP's loop condition: some scaling of the last iteration is more than ``epsilon`` away from one."""
    return sc.maximum(inf_norm(1.0 - st["delta_iter"]), inf_norm(1.0 - st["delta_iter_b"])) > epsilon

  def ruiz_iteration(st: dict[str, sc.Expr], _: dict[str, sc.Expr]) -> dict[str, sc.Expr]:
    st = dict(st)

    # calculate scaling of full KKT matrix
    delta_iter = kkt_scaling(s, st)
    delta_iter_b = st["x_b_scaling"]

    delta_iter = limit_scaling(delta_iter)
    delta_iter_b = limit_scaling(delta_iter_b)

    delta_iter = 1.0 / delta_iter.sqrt()
    delta_iter_b = 1.0 / delta_iter_b.sqrt()
    delta_x, delta_y, delta_z = delta_iter[:n], delta_iter[n : n + p], delta_iter[n + p :]

    # scale cost, AT and GT
    scale_cost_A_G(s, st, delta_x, delta_y, delta_z)
    st["c"] = st["c"] * delta_x

    # scale box scalings
    st["x_b_scaling"] = st["x_b_scaling"] * (delta_iter_b * delta_x)

    st["delta"] = st["delta"] * delta_iter
    st["delta_b"] = st["delta_b"] * delta_iter_b

    if settings.preconditioner_scale_cost:
      # scaling for the cost
      gamma = cost_scaling(s, st)

      # scale cost
      st["P"] = st["P"] * gamma
      st["c"] = st["c"] * gamma

      st["cost"] = st["cost"] * gamma

    st["delta_iter"], st["delta_iter_b"] = delta_iter, delta_iter_b
    return st

  final = loop(check_exit_cond, ruiz_iteration, state, {}, settings.preconditioner_iter, "ruiz") if settings.preconditioner_iter else state

  delta = final["delta"]
  scaling = Scaling(final["cost"], delta[:n], delta[n : n + p], delta[n + p :], final["delta_b"])
  scaled = data._asdict()
  scaled.update({name: final[name] for name in ("P", "c", "A", "G", "x_b_scaling")})

  # scale bounds
  scale_bounds(scaled, scaling)
  return Data(**scaled), scaling


def reuse_scaling(s: Structure, data: Data, scaling: Scaling) -> Data:
  """PIQP's dense ``scale_data`` with ``reuse_prev_scaling``: the previous scaling applied to new data."""
  scaled = data._asdict()

  # scale cost
  scaled["P"] = scaled["P"] * scaling.c
  scale_cost_A_G(s, scaled, scaling.delta_x, scaling.delta_y, scaling.delta_z)
  scaled["c"] = scaled["c"] * (scaling.c * scaling.delta_x)

  # scale box scalings
  scaled["x_b_scaling"] = scaled["x_b_scaling"] * (scaling.delta_b * scaling.delta_x)

  # scale bounds
  scale_bounds(scaled, scaling)
  return Data(**scaled)
