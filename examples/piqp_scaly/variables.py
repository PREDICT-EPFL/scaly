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

  def resize(self, n: int, p: int, n_h_l: int, n_h_u: int, n_x_l: int, n_x_u: int) -> None:
    """PIQP sizes the inequality bounds' vectors ``m`` and the box bounds' ``n``. Which bounds are
    finite is known when the solver is generated, so here each holds only its side's finite ones:
    entry ``i`` belongs to row ``h_l_idx[i]`` of ``G``, or to variable ``x_l_idx[i]``."""
    self.x = zeros(n)
    self.y = zeros(p)
    self.z_l = zeros(n_h_l)
    self.z_u = zeros(n_h_u)
    self.z_bl = zeros(n_x_l)
    self.z_bu = zeros(n_x_u)


@dataclass
class Variables(BasicVariables):
  """PIQP's ``Variables``: ``BasicVariables`` and the slacks."""

  s_l: sc.Expr = unset()
  s_u: sc.Expr = unset()
  s_bl: sc.Expr = unset()
  s_bu: sc.Expr = unset()

  def resize(self, n: int, p: int, n_h_l: int, n_h_u: int, n_x_l: int, n_x_u: int) -> None:
    super().resize(n, p, n_h_l, n_h_u, n_x_l, n_x_u)
    self.s_l = zeros(n_h_l)
    self.s_u = zeros(n_h_u)
    self.s_bl = zeros(n_x_l)
    self.s_bu = zeros(n_x_u)
