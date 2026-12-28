"""Stage factorization and triangular-solve kernels for the multistage block Cholesky KKT solver."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Any

from .... import linalg
from ....function.api import function
from ....function.model import Function
from ....ir.expr import Expr, equal, pad
from ..common import zeros
from .block_structure import BlockInfo, BlockLayout, BlockPattern, cut_where_changed


@dataclass(frozen=True, eq=False)
class StageKernel:
  """One block Cholesky kernel for stages sharing block shapes ``(d, o, has_E)``."""

  number: int
  d: int
  o: int
  a: int
  has_E: bool
  stages: tuple[range, ...]

  @property
  def has_B(self) -> bool:
    return self.o > 0

  @property
  def m(self) -> int:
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

  def _step(self, name: str) -> Callable[[Callable[[Any, Any], Any]], Function[Any, Any]]:
    def make(body: Callable[[Any, Any], Any]) -> Function[Any, Any]:
      if len(self.stages) == 1:
        return function(name)(lambda first, blocks: body(first, blocks))
      shared = function(name)(lambda first, blocks: _blocked(body(first, blocks)))
      return function(f"call_{name}")(lambda first, blocks: shared(first, blocks))

    return make

  @cached_property
  def factor(self) -> Function[Any, Any]:
    d, o, m, has_B, has_E = self.d, self.o, self.m, self.has_B, self.has_E

    @self._step(f"factor_stage_{self.name}")
    def step(carry: tuple[Expr, ...], blocks: tuple[Expr, ...]) -> tuple[tuple[Expr, ...], tuple[Expr, ...]]:
      c, x = iter(carry), iter(blocks)
      ok = next(c)
      S = next(c) if has_B else None
      T = next(c) if has_B and has_E else None
      corner = next(c) if has_E else None
      D = next(x)
      B = next(x) if has_B else None
      E = next(x) if has_E else None

      L, status = linalg.cholesky(D if S is None else D - S[:d, :d])
      out_carry: list[Expr] = [ok & equal(status, 0)]
      out: list[Expr] = [L]

      C = None
      if B is not None:
        C = linalg.solve_triangular(L, B.T, lower=True).T
        out.append(C)
        out_carry.append(pad(C @ C.T, ((0, m - o), (0, m - o))))

      if E is not None:
        F = linalg.solve_triangular(L, (E if T is None else E - T[:, :d]).T, lower=True).T
        out.append(F)
        if C is not None:
          out_carry.append(pad(F @ C.T, ((0, 0), (0, m - o))))
        assert corner is not None
        out_carry.append(corner - F @ F.T)
      return tuple(out_carry), tuple(out)

    return step

  @cached_property
  def forward(self) -> Function[Any, Any]:
    d, o, m, has_B = self.d, self.o, self.m, self.has_B

    @self._step(f"solve_forward_stage_{self.name}")
    def step(u: Expr, blocks: tuple[Expr, ...]) -> tuple[Expr, Expr]:
      L, b_i = blocks[0], blocks[1]
      y = linalg.solve_triangular(L, b_i - u[:d], lower=True)
      if not has_B:
        return zeros(m), y
      C = blocks[2]
      return pad(C @ y, ((0, m - o),)), y

    return step

  @cached_property
  def backward(self) -> Function[Any, Any]:
    d, o, m, has_B = self.d, self.o, self.m, self.has_B

    @self._step(f"solve_backward_stage_{self.name}")
    def step(w: Expr, blocks: tuple[Expr, ...]) -> tuple[Expr, Expr]:
      L, z = blocks[0], blocks[1]
      if has_B:
        C = blocks[2]
        z = z - C.T @ w[:o]
      x = linalg.solve_triangular(L, z, lower=True, trans=True)
      return pad(x, ((0, m - d),)), x

    return step


@dataclass(frozen=True)
class StageKernels:
  block_info: tuple[BlockInfo, ...]
  kernels: tuple[StageKernel, ...]
  loops: tuple[tuple[range, StageKernel], ...]

  @classmethod
  def of(cls, block_info: tuple[BlockInfo, ...], kkt_fac: BlockPattern) -> StageKernels:
    stages = block_info[:-1]
    a = block_info[-1].diag_size
    count = len(stages)
    d = [b.diag_size for b in stages]
    coupling = [b.off_diag_size if i < len(kkt_fac.B) and kkt_fac.B[i] else 0 for i, b in enumerate(stages)]
    has_E = [bool(kkt_fac.E[i]) and a > 0 for i in range(count)]
    room = [d[i + 1] if i + 1 < count else 0 for i in range(count)]

    groups: list[tuple[range, int]] = []
    for group in cut_where_changed([(d[i], has_E[i]) for i in range(count)]):
      o = max(coupling[i] for i in group)
      if len(group) > 1 and o > room[group[-1]]:
        groups += [(group[:-1], max(coupling[i] for i in group[:-1])), (group[-1:], coupling[group[-1]])]
      else:
        groups.append((group, o))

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
    return BlockLayout(self.block_info, tuple(group for group, _ in self.loops), tuple(kernel.o for _, kernel in self.loops))

  def __str__(self) -> str:
    return "\n".join([f"{len(self.kernels)} stage kernels for {len(self.block_info) - 1} stages:", *(f"  {k}" for k in self.kernels)])


def _blocked(tree: Any) -> Any:
  return tuple(_blocked(t) for t in tree) if isinstance(tree, tuple) else tree.block()


def _merged(loops: Sequence[tuple[range, tuple[int, bool, int]]]) -> list[tuple[range, tuple[int, bool, int]]]:
  per_stage = [key for group, key in loops for _ in group]
  return [(group, per_stage[group[0]]) for group in cut_where_changed(per_stage)]
