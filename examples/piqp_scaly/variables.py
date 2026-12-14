"""The primal, dual and slack variables of PIQP 0.7.0's ``piqp/variables.hpp``, as Scaly values."""

from __future__ import annotations

from dataclasses import dataclass

import scaly as sc

from .utils import unset, zeros


@dataclass
class BasicVariables:
  """PIQP's ``BasicVariables``: the primal variables and the duals."""

  x: sc.Expr = unset()
  y: sc.Expr = unset()
  z_l: sc.Expr = unset()
  z_u: sc.Expr = unset()
  z_bl: sc.Expr = unset()
  z_bu: sc.Expr = unset()

  def resize(self, n: int, p: int, m: int, n_x_l: int | None = None, n_x_u: int | None = None) -> None:
    """PIQP sizes the box bounds' vectors ``n``. Which bounds are finite is known when the solver is
    generated, so here they hold only the ``n_x_l`` and ``n_x_u`` finite ones, the heads PIQP uses."""
    self.x = zeros(n)
    self.y = zeros(p)
    self.z_l = zeros(m)
    self.z_u = zeros(m)
    self.z_bl = zeros(n if n_x_l is None else n_x_l)
    self.z_bu = zeros(n if n_x_u is None else n_x_u)


@dataclass
class Variables(BasicVariables):
  """PIQP's ``Variables``: ``BasicVariables`` and the slacks."""

  s_l: sc.Expr = unset()
  s_u: sc.Expr = unset()
  s_bl: sc.Expr = unset()
  s_bu: sc.Expr = unset()

  def resize(self, n: int, p: int, m: int, n_x_l: int | None = None, n_x_u: int | None = None) -> None:
    super().resize(n, p, m, n_x_l, n_x_u)
    self.s_l = zeros(m)
    self.s_u = zeros(m)
    self.s_bl = zeros(n if n_x_l is None else n_x_l)
    self.s_bu = zeros(n if n_x_u is None else n_x_u)
