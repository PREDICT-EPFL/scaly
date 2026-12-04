"""The primal, dual and slack variables of PIQP 0.7.0's ``piqp/variables.hpp``, as Scaly values."""

from __future__ import annotations

from dataclasses import dataclass

import scaly as sc

from .utils import zeros


@dataclass
class BasicVariables:
  """PIQP's ``BasicVariables``: the primal variables and the duals."""

  x: sc.Expr | None = None
  y: sc.Expr | None = None
  z_l: sc.Expr | None = None
  z_u: sc.Expr | None = None
  z_bl: sc.Expr | None = None
  z_bu: sc.Expr | None = None

  def resize(self, n: int, p: int, m: int) -> None:
    self.x = zeros(n)
    self.y = zeros(p)
    self.z_l = zeros(m)
    self.z_u = zeros(m)
    self.z_bl = zeros(n)
    self.z_bu = zeros(n)


@dataclass
class Variables(BasicVariables):
  """PIQP's ``Variables``: ``BasicVariables`` and the slacks."""

  s_l: sc.Expr | None = None
  s_u: sc.Expr | None = None
  s_bl: sc.Expr | None = None
  s_bu: sc.Expr | None = None

  def resize(self, n: int, p: int, m: int) -> None:
    super().resize(n, p, m)
    self.s_l = zeros(m)
    self.s_u = zeros(m)
    self.s_bl = zeros(n)
    self.s_bu = zeros(n)
