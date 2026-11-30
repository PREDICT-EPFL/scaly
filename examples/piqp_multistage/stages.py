"""The factorization of ``Psi`` by stages, PIQP's block-tridiagonal-arrow Cholesky factorization, on blocks that either solver supplies.

The blocks follow the layout `MultistageKKT` finds: a run of ``R`` regular stages whose diagonal
blocks ``D_i`` are all ``d x d``, one last stage ``D_T`` that takes in the terminal state, and the
corner ``D_N`` of the arrow, ``a`` wide:

    [D_0                                   ]
    [B_0 D_1                               ]
    [    B_1 ...                           ]
    [          B_{R-1} D_T                 ]
    [E_0 E_1 ... E_{R-1} E_T          D_N  ]

``B_i`` is ``o x d``: the first ``o`` rows of the next block, ``o`` the largest coupling of the run.
A stage that couples to fewer rows, such as the first one of the chain-mass problem, holds zeros in
the rest, so every regular stage has the same shapes and runs the same kernels. `Blocks` holds the
blocks of one ``Psi``, stacked over the regular stages; ``backends.py`` reads them out of
``piqp_dense``'s whole ``Psi`` or ``piqp_sparse``'s stored values, and nothing here depends on which.

The factorization ``Psi = L L^T`` runs, stage after stage,

    L_i = chol(D_i - C_{i-1} C_{i-1}^T)        factor_D, the update on the first o rows and columns
    C_i = B_i L_i^{-T}                         factor_B
    F_i = (E_i - F_{i-1} C_{i-1}^T) L_i^{-T}   factor_E, which also adds F_i F_i^T to the corner's sum
    L_N = chol(D_N - sum_i F_i F_i^T)          factor_corner

and a solve is a forward and a backward substitution through the same blocks. Each step is one
``sc.function``, a function of the generated C. The regular stages run in one ``sc.scan`` whose
body calls them, so the code is the same at every horizon; the last stage and the corner call the
same functions at their own sizes, which generates their own copies. The blocks are dense, and so
are the kernels: they compute every entry of a block, which is what ``DENSE_BLOCKS`` counts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

import scaly as sc
from scaly import linalg

from piqp_sparse.utils import BOOL, all_true

from .multistage_kkt import MultistageKKT


@dataclass(frozen=True)
class StageLayout:
  """The block layout the factorization takes: ``R`` regular stages of size ``d`` coupled through ``o`` rows, one last stage of size ``t``, an arrow of width ``a``."""

  n: int
  R: int  # regular stages
  d: int  # size of each regular D_i
  o: int  # rows of each B_i, the largest coupling of the run
  t: int  # size of the last stage, D_T
  a: int  # width of the arrow, the corner D_N

  @classmethod
  def of(cls, analysis: MultistageKKT) -> StageLayout:
    """The layout of the blocks `MultistageKKT` finds, or ``ValueError`` when they do not have this shape."""
    *stages, corner = analysis.block_info
    if len(stages) < 2:
      raise ValueError("the stage factorization needs at least one regular stage and a last stage")
    *run, last = stages
    d = run[0].diag_size
    o = max(b.off_diag_size for b in run)
    starts = [b.start for b in stages]
    if any(b.diag_size != d for b in run):
      raise ValueError(f"the regular stages must all have one size, got {[b.diag_size for b in run]}")
    if starts != [i * d for i in range(len(run) + 1)] or corner.start != last.start + last.diag_size or corner.start + corner.diag_size != analysis.n:
      raise ValueError("the blocks must follow one another from the first variable to the last")
    if not 0 < o <= min(d, last.diag_size) or last.off_diag_size:
      raise ValueError("each regular stage must couple to the next one, and the last stage to none")
    if corner.diag_size == 0:
      raise ValueError("the stage factorization needs an arrow")
    return cls(analysis.n, len(run), d, o, last.diag_size, corner.diag_size)

  @property
  def tail(self) -> int:
    """Where the last stage starts."""
    return self.R * self.d

  @property
  def arrow(self) -> int:
    """Where the arrow starts."""
    return self.tail + self.t


class Blocks(NamedTuple):
  """The lower-triangle blocks of one ``Psi``, the regular stages' stacked."""

  D_run: sc.Expr  # (R, d, d)
  B_run: sc.Expr  # (R, o, d)
  E_run: sc.Expr  # (R, a, d)
  D_tail: sc.Expr  # (t, t)
  E_tail: sc.Expr  # (a, t)
  D_corner: sc.Expr  # (a, a)


class StageFactor(NamedTuple):
  """``L`` by blocks: per regular stage ``L_i``, ``C_i`` and ``F_i`` stacked, the last stage's ``L_T`` and ``F_T``, the corner's ``L_N``, and whether every pivot is positive."""

  L_run: sc.Expr  # (R, d, d)
  C_run: sc.Expr  # (R, o, d)
  F_run: sc.Expr  # (R, a, d)
  L_tail: sc.Expr  # (t, t)
  F_tail: sc.Expr  # (a, t)
  L_corner: sc.Expr  # (a, a)
  ok: sc.Expr


def block_shapes(g: StageLayout) -> dict[str, tuple[int, ...]]:
  """The shape of each field of `Blocks`, and of `StageFactor` without ``ok``."""
  return {"run_D": (g.R, g.d, g.d), "run_B": (g.R, g.o, g.d), "run_E": (g.R, g.a, g.d), "tail_D": (g.t, g.t), "tail_E": (g.a, g.t), "corner": (g.a, g.a)}


def empty_factor(g: StageLayout) -> dict[str, sc.Expr]:
  """Zeros of the types of a `StageFactor`'s blocks, which start the loop that retries the factorization."""
  names = ("L_run", "C_run", "F_run", "L_tail", "F_tail", "L_corner")
  return {name: sc.const(np.zeros(shape)) for name, shape in zip(names, block_shapes(g).values(), strict=True)}


# The kernels. Each is one function of the generated C for each size it is called at.


def _embed(M: sc.Expr, size: int) -> sc.Expr:
  """``M``, ``o x o``, as the top left of a ``size x size`` matrix of zeros."""
  o = M.shape[0]
  return M if o == size else sc.pad(M, ((0, size - o), (0, size - o)))


def _positive_diagonal(L: sc.Expr) -> sc.Expr:
  # Eigen's LLT test, as piqp_dense's: every pivot positive, NaN or zero past a failed one
  return all_true(sc.diag(L) > 0.0)


@sc.function(sc.arg("D", dtype=...), sc.arg("C_prev", dtype=...), name="ms_factor_D")
def factor_D(D: sc.Expr, C_prev: sc.Expr) -> tuple[sc.Expr, sc.Expr]:
  """``L_i = chol(D_i - C_{i-1} C_{i-1}^T)``, the update on the first ``o`` rows and columns."""
  L, _ = linalg.cholesky(D - _embed(C_prev @ C_prev.T, D.shape[0]))
  return L, _positive_diagonal(L)


@sc.function(sc.arg("B", dtype=...), sc.arg("L", dtype=...), name="ms_factor_B")
def factor_B(B: sc.Expr, L: sc.Expr) -> sc.Expr:
  """``C_i = B_i L_i^{-T}``, as ``(L_i^{-1} B_i^T)^T``."""
  return linalg.solve_triangular(L, B.T, lower=True).T


@sc.function(sc.arg("E", dtype=...), sc.arg("F_prev", dtype=...), sc.arg("C_prev", dtype=...), sc.arg("L", dtype=...), sc.arg("acc", dtype=...), name="ms_factor_E")
def factor_E(E: sc.Expr, F_prev: sc.Expr, C_prev: sc.Expr, L: sc.Expr, acc: sc.Expr) -> tuple[sc.Expr, sc.Expr]:
  """``F_i = (E_i - F_{i-1} C_{i-1}^T) L_i^{-T}``, the update on the first ``o`` columns, and the corner's sum plus ``F_i F_i^T``."""
  size, o = E.shape[1], C_prev.shape[0]
  update = F_prev @ C_prev.T
  if o != size:
    update = sc.pad(update, ((0, 0), (0, size - o)))
  F = linalg.solve_triangular(L, (E - update).T, lower=True).T
  return F, acc + F @ F.T


@sc.function(sc.arg("D", dtype=...), sc.arg("acc", dtype=...), name="ms_factor_corner")
def factor_corner(D: sc.Expr, acc: sc.Expr) -> tuple[sc.Expr, sc.Expr]:
  """``L_N = chol(D_N - sum_i F_i F_i^T)``."""
  L, _ = linalg.cholesky(D - acc)
  return L, _positive_diagonal(L)


@sc.function(sc.arg("L", dtype=...), sc.arg("b", dtype=...), sc.arg("z_prev", dtype=...), name="ms_forward_D")
def forward_D(L: sc.Expr, b: sc.Expr, z_prev: sc.Expr) -> sc.Expr:
  """``y_i = L_i^{-1} (b_i - z_{i-1})``, ``z_{i-1} = C_{i-1} y_{i-1}`` on the first ``o`` entries."""
  o = z_prev.shape[0]
  r = b - (z_prev if o == b.shape[0] else sc.pad(z_prev, ((0, b.shape[0] - o),)))
  return linalg.solve_triangular(L, r, lower=True)


@sc.function(sc.arg("C", dtype=...), sc.arg("y", dtype=...), name="ms_forward_B")
def forward_B(C: sc.Expr, y: sc.Expr) -> sc.Expr:
  """``z_i = C_i y_i``, what the next stage subtracts."""
  return C @ y


@sc.function(sc.arg("F", dtype=...), sc.arg("y", dtype=...), sc.arg("s", dtype=...), name="ms_forward_E")
def forward_E(F: sc.Expr, y: sc.Expr, s: sc.Expr) -> sc.Expr:
  """``s + F_i y_i``, the sum the corner subtracts."""
  return s + F @ y


@sc.function(sc.arg("L", dtype=...), sc.arg("r", dtype=...), name="ms_backward_D")
def backward_D(L: sc.Expr, r: sc.Expr) -> sc.Expr:
  """``x_i = L_i^{-T} r_i``."""
  return linalg.solve_triangular(L, r, lower=True, trans=True)


@sc.function(sc.arg("C", dtype=...), sc.arg("w", dtype=...), sc.arg("r", dtype=...), name="ms_backward_B")
def backward_B(C: sc.Expr, w: sc.Expr, r: sc.Expr) -> sc.Expr:
  """``r_i - C_i^T w``, ``w`` the first ``o`` entries of ``x_{i+1}``."""
  return r - C.T @ w


@sc.function(sc.arg("F", dtype=...), sc.arg("x_N", dtype=...), sc.arg("y", dtype=...), name="ms_backward_E")
def backward_E(F: sc.Expr, x_N: sc.Expr, y: sc.Expr) -> sc.Expr:
  """``y_i - F_i^T x_N``."""
  return y - F.T @ x_N


# The loops over the regular stages: one body each, calling the kernels.


@sc.function(
  sc.arg("C_prev", dtype=...), sc.arg("F_prev", dtype=...), sc.arg("acc", dtype=...), sc.arg("ok", dtype=...),
  sc.arg("D", dtype=...), sc.arg("B", dtype=...), sc.arg("E", dtype=...),
  name="ms_factor_stage",
)  # fmt: skip
def _factor_stage(C_prev: sc.Expr, F_prev: sc.Expr, acc: sc.Expr, ok: sc.Expr, D: sc.Expr, B: sc.Expr, E: sc.Expr) -> tuple[sc.Expr, ...]:
  """One regular stage of the factorization: ``factor_D``, ``factor_B`` and ``factor_E``."""
  L, ok_i = factor_D(D, C_prev)
  C = factor_B(B, L)
  F, acc = factor_E(E, F_prev, C_prev, L, acc)
  return C, F, acc, ok & ok_i, L, C, F


@sc.function(sc.arg("z_prev", dtype=...), sc.arg("s", dtype=...), sc.arg("L", dtype=...), sc.arg("C", dtype=...), sc.arg("F", dtype=...), sc.arg("b", dtype=...), name="ms_forward_stage")
def _forward_stage(z_prev: sc.Expr, s: sc.Expr, L: sc.Expr, C: sc.Expr, F: sc.Expr, b: sc.Expr) -> tuple[sc.Expr, ...]:
  """One regular stage of the forward substitution: ``forward_D``, ``forward_B`` and ``forward_E``."""
  y = forward_D(L, b, z_prev)
  return forward_B(C, y), forward_E(F, y, s), y


@sc.function(sc.arg("w", dtype=...), sc.arg("L", dtype=...), sc.arg("C", dtype=...), sc.arg("F", dtype=...), sc.arg("y", dtype=...), sc.arg("x_N", dtype=...), name="ms_backward_stage")
def _backward_stage(w: sc.Expr, L: sc.Expr, C: sc.Expr, F: sc.Expr, y: sc.Expr, x_N: sc.Expr) -> tuple[sc.Expr, ...]:
  """One regular stage of the backward substitution, from the last regular stage to the first; ``w`` carries the first ``o`` entries of ``x_{i+1}``."""
  x = backward_D(L, backward_B(C, w, backward_E(F, x_N, y)))
  return x[: C.shape[0]], x


def factor(blocks: Blocks, g: StageLayout) -> StageFactor:
  """``Psi = L L^T`` by stages, PIQP's ``MultistageKKT::factor_kkt``."""
  zeros = lambda *shape: sc.const(np.zeros(shape))  # noqa: E731
  init = (zeros(g.o, g.d), zeros(g.a, g.d), zeros(g.a, g.a), sc.const(np.array(True), dtype=BOOL))
  (C_last, F_last, acc, ok), (L_run, C_run, F_run) = sc.scan(_factor_stage, init, (blocks.D_run, blocks.B_run, blocks.E_run), length=g.R)
  # the last stage, then the corner
  L_tail, ok_tail = factor_D(blocks.D_tail, C_last)
  F_tail, acc = factor_E(blocks.E_tail, F_last, C_last, L_tail, acc)
  L_corner, ok_corner = factor_corner(blocks.D_corner, acc)
  return StageFactor(L_run, C_run, F_run, L_tail, F_tail, L_corner, ok & ok_tail & ok_corner)


def solve(factor: StageFactor, b: sc.Expr, g: StageLayout) -> sc.Expr:
  """``Psi^-1 b`` by blocks: a forward substitution over the stages, the corner, and a backward substitution."""
  b_run = b[: g.tail].reshape((g.R, g.d))
  b_tail, b_arrow = b[g.tail : g.arrow], b[g.arrow :]

  # forward: y_i = L_i^{-1} (b_i - C_{i-1} y_{i-1}), and s = sum_i F_i y_i
  init = (sc.const(np.zeros(g.o)), sc.const(np.zeros(g.a)))
  (z_last, s), (y_run,) = sc.scan(_forward_stage, init, (factor.L_run, factor.C_run, factor.F_run, b_run), length=g.R)
  y_tail = forward_D(factor.L_tail, b_tail, z_last)
  s = forward_E(factor.F_tail, y_tail, s)
  y_N = forward_D(factor.L_corner, b_arrow, s)

  # backward: x_N = L_N^{-T} y_N, then x_i = L_i^{-T} (y_i - C_i^T x_{i+1} - F_i^T x_N)
  x_N = backward_D(factor.L_corner, y_N)
  x_tail = backward_D(factor.L_tail, backward_E(factor.F_tail, x_N, y_tail))
  xs = (factor.L_run, factor.C_run, factor.F_run, y_run, sc.broadcast(x_N))
  _, (x_run,) = sc.scan(_backward_stage, x_tail[: g.o], xs, length=g.R, reverse=True)
  return sc.concat([x_run.reshape((g.R * g.d,)), x_tail, x_N])
