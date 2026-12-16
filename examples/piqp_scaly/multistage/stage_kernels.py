"""The kernels of the multistage factorization and solves: how many there are, which stages each one covers, and the generated step of each.

``extract_arrow_structure`` cuts the condensed KKT matrix into the blocks of each stage ``i``:

    D_i   d x d   the stage's own variables
    B_i   o x d   its coupling to the first o variables of stage i+1
    E_i   a x d   its rows of the arrow, a the width of the arrow

The Cholesky factorization and the two substitutions do the same work at every stage, on blocks of
these shapes. A *stage kernel* is that work for one choice of ``(d, o, E or not)``: three Functions,
the factorization step and the forward and backward substitution steps, generated once and called
on every stage it covers, each time on that stage's blocks. Only the data changes from call to call.

`StageKernels.of` decides, when the solver is generated, how many kernels the problem needs and
which stages each one covers:

1. Consecutive stages with the same ``D`` and ``E`` shapes are grouped, and a stage whose ``B_i``
   couples to fewer rows than the others, or to none, has its ``B_i`` padded with zero rows to the
   largest coupling of the group. The zero rows factor to zero, so the factor is the same.
2. Groups with the same ``D`` and ``E`` shapes, wherever they lie in the horizon, then share the
   kernel of the largest coupling among them whose padding still fits each one.

The padding must stay within the next stage's variables: a stage only couples to the first ``o``
variables of the next one. A group whose largest coupling would reach past them keeps its last
stage apart, with its own coupling.

Each kernel lists its *kernel ranges*, the consecutive stages it covers in one loop. Each kernel
range is one ``sc.scan`` calling the kernel once per stage. A kernel with one range is expanded
into its loop; a kernel with several is one C procedure that each of its loops calls. ``kkt_fac`` and the triangular solves'
vectors are stored by kernel range, so the loop reads one block per step. The data matrices are
stored by segment instead (`block_structure`).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Any

import scaly as sc

from ..utils import zeros
from .block_structure import BlockInfo, BlockLayout, BlockPattern, cut_where_changed


@dataclass(frozen=True, eq=False)
class StageKernel:
  """One kernel: the steps for a stage with blocks ``D`` ``d x d``, ``B`` ``o x d`` (none when ``o`` is 0) and ``E`` ``a x d`` (none without ``has_E``), and the ranges of stages that call it."""

  number: int
  d: int
  o: int
  a: int
  has_E: bool
  # the ranges of consecutive stages the kernel covers, each one loop over its stages
  stages: tuple[range, ...]

  @property
  def has_B(self) -> bool:
    return self.o > 0

  @property
  def m(self) -> int:
    """The size of what a stage passes to the next, padded to fit both ``D`` and ``B``."""
    return max(self.d, self.o)

  @property
  def name(self) -> str:
    return f"d{self.d}_o{self.o}{'_E' if self.has_E else ''}"

  def __str__(self) -> str:
    B = f"{self.o}x{self.d}" if self.has_B else "none"
    E = f"{self.a}x{self.d}" if self.has_E else "none"
    covered = ", ".join(f"{r[0]}" if len(r) == 1 else f"{r[0]}-{r[-1]}" for r in self.stages)
    one = len(self.stages) == 1 and len(self.stages[0]) == 1
    return f"kernel {self.number}: D {self.d}x{self.d}, B {B}, E {E}, on {'stage' if one else 'stages'} {covered}"

  def _step(self, name: str) -> Callable[[Callable[[Any, Any], Any]], sc.Function]:
    """The step ``body`` as the Function an ``sc.scan`` calls.

    The compiler expands a scan's step into its loop. A kernel with several ranges would then be
    generated once per range, so its step calls the body instead, hinted to stay one procedure
    (``block``) that every loop calls.
    """

    def make(body: Callable[[Any, Any], Any]) -> sc.Function:
      if len(self.stages) == 1:
        return sc.function(name)(lambda first, blocks: body(first, blocks))
      shared = sc.function(name)(lambda first, blocks: _blocked(body(first, blocks)))
      return sc.function(f"call_{name}")(lambda first, blocks: shared(first, blocks))

    return make

  @cached_property
  def factor(self) -> sc.Function:
    """The factorization step: one stage's ``L_i``, ``C_i`` and ``F_i``.

    For stage ``i``, with ``C_{i-1}`` and ``F_{i-1}`` from the stage before:

    - ``L_i = chol(D_i - C_{i-1} C_{i-1}^T)``, ``blasfeo_dsyrk_ln`` then ``blasfeo_dpotrf_l``
    - ``C_i = B_i L_i^{-T}``, ``blasfeo_dtrsm_rltn``
    - ``F_i = (E_i - F_{i-1} C_{i-1}^T) L_i^{-T}``, ``blasfeo_dgemm_nt`` then ``blasfeo_dtrsm_rltn``
    - ``D_N -= F_i F_i^T``, ``blasfeo_dsyrk_ln``

    The carry is ``ok``, then with ``B`` ``S = C_{i-1} C_{i-1}^T`` and, with ``E`` too,
    ``T = F_{i-1} C_{i-1}^T``, both padded to ``m``, then with ``E`` the corner ``D_N``. The
    blocks are ``D_i``, then ``B_i`` and ``E_i`` where they exist. It returns the carry for the
    next stage and ``L_i``, then ``C_i`` and ``F_i``.
    """
    d, o, m, has_B, has_E = self.d, self.o, self.m, self.has_B, self.has_E

    @self._step(f"factor_stage_{self.name}")
    def step(carry: tuple[sc.Expr, ...], blocks: tuple[sc.Expr, ...]) -> tuple[tuple[sc.Expr, ...], tuple[sc.Expr, ...]]:
      c, x = iter(carry), iter(blocks)
      ok = next(c)
      S = next(c) if has_B else None
      T = next(c) if has_B and has_E else None
      corner = next(c) if has_E else None
      D = next(x)
      B = next(x) if has_B else None
      E = next(x) if has_E else None

      # L_i = chol(D_i - C_{i-1} * C_{i-1}^T)
      L, status = sc.linalg.cholesky(D if S is None else D - S[:d, :d])
      out_carry: list[sc.Expr] = [ok & sc.equal(status, 0)]
      out: list[sc.Expr] = [L]

      C = None
      if B is not None:
        # C_i = B_i * L_i^{-T}
        C = sc.linalg.solve_triangular(L, B.T, lower=True).T
        out.append(C)
        out_carry.append(sc.pad(C @ C.T, ((0, m - o), (0, m - o))))

      if E is not None:
        # F_i = (E_i - F_{i-1} * C_{i-1}^T) * L_i^{-T}
        F = sc.linalg.solve_triangular(L, (E if T is None else E - T[:, :d]).T, lower=True).T
        out.append(F)
        if C is not None:
          out_carry.append(sc.pad(F @ C.T, ((0, 0), (0, m - o))))
        assert corner is not None
        # L_N -= F_i * F_i^T, of which the factorization reads the lower triangle
        out_carry.append(corner - F @ F.T)
      return tuple(out_carry), tuple(out)

    return step

  @cached_property
  def forward(self) -> sc.Function:
    """The forward substitution step: ``y_i = L_i^{-1} (b_i - u)``, ``u = C_{i-1} y_{i-1}`` padded to ``m``.

    The blocks are ``L_i``, ``b_i``, then ``C_i`` with ``B``. It returns ``C_i y_i`` padded to
    ``m``, zero without ``B``, and ``y_i``.
    """
    d, o, m, has_B = self.d, self.o, self.m, self.has_B

    @self._step(f"solve_forward_stage_{self.name}")
    def step(u: sc.Expr, blocks: tuple[sc.Expr, ...]) -> tuple[sc.Expr, sc.Expr]:
      L, b_i = blocks[0], blocks[1]
      # y_i = L_i^{-1} * (b_i - C_{i-1} * y_{i-1})
      y = sc.linalg.solve_triangular(L, b_i - u[:d], lower=True)
      if not has_B:
        return zeros(m), y
      C = blocks[2]
      return sc.pad(C @ y, ((0, m - o),)), y

    return step

  @cached_property
  def backward(self) -> sc.Function:
    """The backward substitution step: ``x_i = L_i^{-T} (z_i - C_i^T w[:o])``, ``w = x_{i+1}`` padded to ``m``.

    The blocks are ``L_i``, ``z_i``, ``y_i`` less the arrow's ``F_i^T x_N``, then ``C_i`` with
    ``B``. It returns ``x_i`` padded to ``m``, for the stage before, and ``x_i``.
    """
    d, o, m, has_B = self.d, self.o, self.m, self.has_B

    @self._step(f"solve_backward_stage_{self.name}")
    def step(w: sc.Expr, blocks: tuple[sc.Expr, ...]) -> tuple[sc.Expr, sc.Expr]:
      L, z = blocks[0], blocks[1]
      if has_B:
        C = blocks[2]
        # x_i = y_i - C_i^T * x_{i+1}
        z = z - C.T @ w[:o]
      # x_i = L_i^{-T} * x_i
      x = sc.linalg.solve_triangular(L, z, lower=True, trans=True)
      return sc.pad(x, ((0, m - d),)), x

    return step


@dataclass(frozen=True)
class StageKernels:
  """The kernels a problem needs, and the order the factorization and the solves call them in.

  ``loops`` lists every range of stages in the order of the stages, each with the kernel that runs
  it; the kernels' ``stages`` are the same ranges, grouped by kernel. ``str()`` prints one kernel
  per line.
  """

  block_info: tuple[BlockInfo, ...]
  kernels: tuple[StageKernel, ...]
  loops: tuple[tuple[range, StageKernel], ...]

  @classmethod
  def of(cls, block_info: tuple[BlockInfo, ...], kkt_fac: BlockPattern) -> StageKernels:
    """The kernels for the stages of ``block_info``, whose blocks of the factor are those ``kkt_fac`` has."""
    stages = block_info[:-1]
    a = block_info[-1].diag_size
    count = len(stages)
    d = [b.diag_size for b in stages]
    # the rows B_i couples to, 0 without B_i, and whether E_i exists
    coupling = [b.off_diag_size if i < len(kkt_fac.B) and kkt_fac.B[i] else 0 for i, b in enumerate(stages)]
    has_E = [bool(kkt_fac.E[i]) and a > 0 for i in range(count)]
    # how many rows the padded B_i may reach: the variables of the next stage, none after the last
    room = [d[i + 1] if i + 1 < count else 0 for i in range(count)]

    # 1. consecutive stages with the same D and E shapes, B padded to the largest coupling among them
    groups: list[tuple[range, int]] = []
    for group in cut_where_changed([(d[i], has_E[i]) for i in range(count)]):
      o = max(coupling[i] for i in group)
      if len(group) > 1 and o > room[group[-1]]:
        groups += [(group[:-1], max(coupling[i] for i in group[:-1])), (group[-1:], coupling[group[-1]])]
      else:
        groups.append((group, o))

    # 2. groups with the same D and E shapes share the largest coupling among them that fits each
    def shape(group: range) -> tuple[int, bool]:
      return d[group[0]], has_E[group[0]]

    def padded(group: range, o: int) -> int:
      return max(other for g, other in groups if shape(g) == shape(group) and o <= other <= room[group[-1]])

    loops = _merged([(group, (*shape(group), padded(group, o))) for group, o in groups])

    keys = list(dict.fromkeys(key for _, key in loops))
    kernels = tuple(StageKernel(n, key[0], key[2], a, key[1], tuple(group for group, k in loops if k == key)) for n, key in enumerate(keys))
    by_key = dict(zip(keys, kernels, strict=True))
    return cls(block_info, kernels, tuple((group, by_key[key]) for group, key in loops))

  @property
  def layout(self) -> BlockLayout:
    """How ``kkt_fac`` and the solves' vectors are stored: by the ranges of ``loops``, ``B`` with the kernel's coupling."""
    return BlockLayout(self.block_info, tuple(group for group, _ in self.loops), tuple(kernel.o for _, kernel in self.loops))

  def __str__(self) -> str:
    return "\n".join([f"{len(self.kernels)} stage kernels for {len(self.block_info) - 1} stages:", *(f"  {k}" for k in self.kernels)])


def _blocked(tree: Any) -> Any:
  """``tree`` with every leaf hinted ``block``."""
  return tuple(_blocked(t) for t in tree) if isinstance(tree, tuple) else tree.block()


def _merged(loops: Sequence[tuple[range, tuple]]) -> list[tuple[range, tuple]]:
  """``loops``, consecutive ranges covering the stages in order, with neighbouring ranges of the same kernel joined into one range."""
  per_stage = [key for group, key in loops for _ in group]
  return [(group, per_stage[group[0]]) for group in cut_where_changed(per_stage)]
