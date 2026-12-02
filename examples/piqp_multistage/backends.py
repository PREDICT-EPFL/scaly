"""``piqp_sparse`` and ``piqp_dense`` with ``Psi`` factored by stages: the same analysis and factorization, two ways of reading ``Psi``.

Both solvers keep their own data, equilibration and assembly of ``Psi`` and run the iteration they
share. For the factorization, both find the stage layout with `MultistageKKT` and hand `Blocks` to
``stages.factor`` and ``stages.solve``. What differs is only where the blocks come from:

- ``piqp_sparse`` assembles the blocks directly from the stored values of ``P``, ``A`` and ``G``,
  without ``Psi`` or ``A^T A`` as whole matrices: each stored value, and each product of two
  entries of a row of ``A`` or ``G``, is added at its place among the blocks. Those loops, and every
  other loop of ``piqp_sparse`` over stored entries, run by stages with `periodic.Periodic`, so
  their tables hold one stage's entries whatever the horizon.
- ``piqp_dense`` assembles ``Psi`` whole. A loop over the stages reads each stage's blocks at an
  offset from tables of one block's size, so no table grows with the horizon.

Both factor dense blocks, so both place the arrow with ``DENSE_BLOCKS``, PIQP's flop counts.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property, partial
from typing import Any, ClassVar, NamedTuple, cast

import numpy as np

import scaly as sc

from piqp_dense.kkt import KKT as DenseKKT
from piqp_dense.solver import DENSE, DenseSolver
from piqp_sparse.data import Data, Structure, make_data
from piqp_sparse.entries import Entries, Read
from piqp_sparse.kkt import KKT as SparseKKT
from piqp_sparse.preconditioner import reuse_scaling, scale_data
from piqp_sparse.settings import Settings
from piqp_sparse.solver import SPARSE, SparseSolver, _method
from piqp_sparse.utils import F64, I64, zeros

from . import stages
from .multistage_kkt import DENSE_BLOCKS, MultistageKKT
from .periodic import PERIODIC, EntryLoop
from .stages import Blocks, StageFactor, StageLayout

I64_SCALAR = sc.TensorType((), I64)


def _index(values: Any) -> sc.Expr:
  return sc.const(np.asarray(values, dtype=np.int64), dtype=I64)


# piqp_sparse: the blocks, assembled from the stored values.


def block_slots(g: StageLayout, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
  """For each stored entry ``(rows[k], cols[k])`` of ``Psi``'s upper triangle, its place among the blocks, concatenated in the order of `Blocks` and flattened.

  An upper entry ``(i, j)`` stands for its mirror ``(j, i)`` in the lower triangle, where the blocks
  are. ``ValueError`` when an entry falls outside every block.
  """
  shapes = stages.block_shapes(g)
  base = dict(zip(shapes, np.cumsum([0, *(int(np.prod(s)) for s in shapes.values())])[:-1], strict=True))
  r, c = np.asarray(cols, dtype=np.int64), np.asarray(rows, dtype=np.int64)  # the lower-triangle position
  slots = np.full(len(r), -1, dtype=np.int64)

  def place(mask: np.ndarray, name: str, stage: np.ndarray | int, row: np.ndarray, col: np.ndarray) -> None:
    shape = shapes[name]
    inside = mask & (row >= 0) & (row < shape[-2]) & (col >= 0) & (col < shape[-1])
    slot = base[name] + np.asarray(stage) * (shape[-2] * shape[-1] if len(shape) == 3 else 0) + row * shape[-1] + col
    slots[inside & (slots < 0)] = np.broadcast_to(slot, r.shape)[inside & (slots < 0)]

  regular_c, tail_c, arrow_c = c < g.tail, (c >= g.tail) & (c < g.arrow), c >= g.arrow
  stage_c = np.minimum(c // g.d, g.R - 1)
  place(regular_c & (r // g.d == stage_c) & (r < g.tail), "run_D", stage_c, r - stage_c * g.d, c - stage_c * g.d)
  place(regular_c & (r < g.arrow), "run_B", stage_c, r - (stage_c + 1) * g.d, c - stage_c * g.d)
  place(regular_c & (r >= g.arrow), "run_E", stage_c, r - g.arrow, c - stage_c * g.d)
  place(tail_c & (r < g.arrow), "tail_D", 0, r - g.tail, c - g.tail)
  place(tail_c & (r >= g.arrow), "tail_E", 0, r - g.arrow, c - g.tail)
  place(arrow_c, "corner", 0, r - g.arrow, c - g.arrow)
  if (slots < 0).any():
    k = int(np.flatnonzero(slots < 0)[0])
    raise ValueError(f"Psi's entry ({r[k]}, {c[k]}) is outside the stage blocks")
  return slots


def _split(storage: sc.Expr, g: StageLayout) -> Blocks:
  """The blocks of one flat storage, in the order of `Blocks`."""
  out, offset = [], 0
  for shape in stages.block_shapes(g).values():
    size = int(np.prod(shape))
    out.append(storage[offset : offset + size].reshape(shape))
    offset += size
  return Blocks(*out)


class _Pairs(NamedTuple):
  """For a matrix ``M``, the products ``M[k, i] M[k, j]``, ``i <= j``, row by row: the positions of both entries among ``M``'s values, the row, and the slot among the blocks of ``(j, i)``."""

  i: np.ndarray
  j: np.ndarray
  row: np.ndarray
  slot: np.ndarray


def _pairs(g: StageLayout, rows: np.ndarray, cols: np.ndarray) -> _Pairs:
  """The products of two entries of one row of a row-major pattern that ``M^T M``'s upper triangle sums, rows in order as PIQP's column loop adds them."""
  ptr = np.searchsorted(rows, np.arange(int(rows.max(initial=-1)) + 2))
  i, j = [], []
  for start, stop in zip(ptr[:-1], ptr[1:], strict=True):
    a, b = np.triu_indices(stop - start)
    i.append(start + a)
    j.append(start + b)
  pi = np.concatenate(i) if i else np.zeros(0, dtype=np.int64)
  pj = np.concatenate(j) if j else np.zeros(0, dtype=np.int64)
  return _Pairs(pi, pj, rows[pi], block_slots(g, cols[pi], cols[pj]))


@dataclass(frozen=True, eq=False)
class SparseMultistageKKT(SparseKKT):
  """``piqp_sparse``'s KKT system with ``Psi`` factored by stages, in the given order of the variables.

  ``Psi`` is never formed: its blocks are assembled from the stored values, and ``A^T A``, which
  ``setup`` computes once, is kept as the blocks it adds to.
  """

  Factor: ClassVar[type[StageFactor]] = StageFactor  # ty: ignore[incompatible-attribute-override]
  entries: ClassVar[Entries] = PERIODIC

  @cached_property
  def analysis(self) -> MultistageKKT:
    return MultistageKKT(self.pattern, DENSE_BLOCKS)

  @cached_property
  def layout(self) -> StageLayout:
    return StageLayout.of(self.analysis)

  @cached_property
  def _size(self) -> int:
    """The entries of all the blocks, stored one after another in the order of `Blocks`."""
    return sum(int(np.prod(s)) for s in stages.block_shapes(self.layout).values())

  @cached_property
  def _P_slots(self) -> np.ndarray:
    return block_slots(self.layout, self.structure.P_rows, self.structure.P_cols)

  @cached_property
  def _diagonal_slots(self) -> np.ndarray:
    n = np.arange(self.structure.n)
    return block_slots(self.layout, n, n)

  @cached_property
  def _A_pairs(self) -> _Pairs:
    return _pairs(self.layout, self.structure.A_rows, self.structure.A_cols)

  @cached_property
  def _G_pairs(self) -> _Pairs:
    return _pairs(self.layout, self.structure.G_rows, self.structure.G_cols)

  @cached_property
  def AtA_type(self) -> sc.TensorType:
    """``A^T A`` as the blocks it adds to, ``Blocks`` stored one after another."""
    return sc.TensorType((self._size if self.structure.A.nnz else 0,), F64)

  def init_AtA(self, data: Data) -> sc.Expr:
    """``A^T A`` as blocks: each product ``A[k, j] A[k, i]`` added at its place, rows in order, PIQP's ``update_AT_A``."""
    if not self.structure.A.nnz:
      return zeros(0)
    q = self._A_pairs
    loop = EntryLoop([Read(data.A, q.i), Read(data.A, q.j)], len(q.slot), q.slot)
    return loop.scatter(zeros(self._size), lambda a_i, a_j: a_j * a_i, "add")

  def _GT_W_G(self, data: Data, z_reg: sc.Expr) -> sc.Expr:
    """``G^T diag(z_reg)^-1 G`` as blocks, PIQP's ``update_GT_W_delta_inv_G``."""
    q = self._G_pairs
    loop = EntryLoop([Read(data.G, q.i), Read(data.G, q.j), Read(z_reg, q.row)], len(q.slot), q.slot)
    return loop.scatter(zeros(self._size), lambda g_i, g_j, z: g_j * g_i / z, "add")

  def assemble_blocks(self, data: Data, AtA: sc.Expr, delta: sc.Expr, x_reg: sc.Expr, z_reg: sc.Expr) -> Blocks:
    """``Psi``'s blocks in PIQP's order of addition: ``P``, then ``x_reg`` on the diagonal, ``A^T A / delta`` and ``G^T diag(z_reg)^-1 G``."""
    s = self.structure
    blocks = zeros(self._size)
    if s.P.nnz:
      blocks = EntryLoop([Read(data.P)], s.P.nnz, self._P_slots).scatter(blocks, lambda p: p, "add")
    blocks = EntryLoop([Read(x_reg)], s.n, self._diagonal_slots).scatter(blocks, lambda x: x, "add")
    if s.A.nnz:
      blocks = blocks + (1.0 / delta) * AtA
    if s.G.nnz:
      blocks = blocks + self._GT_W_G(data, z_reg)
    return _split(blocks, self.layout)

  def empty_factor(self, data: Data, AtA: sc.Expr) -> dict[str, sc.Expr]:
    return stages.empty_factor(self.layout)

  def update_scalings_and_factor(self, data: Data, AtA: sc.Expr, delta: sc.Expr, x_reg: sc.Expr, z_reg: sc.Expr) -> StageFactor:  # ty: ignore[incompatible-method-override]
    """Assemble ``Psi``'s blocks and factor them by stages."""
    return stages.factor(self.assemble_blocks(data, AtA, delta, x_reg, z_reg), self.layout)

  def solve_ldlt_in_place(self, factor: StageFactor, b: sc.Expr) -> sc.Expr:  # ty: ignore[incompatible-method-override]
    return stages.solve(factor, b, self.layout)


# piqp_dense: the whole Psi, read stage by stage.


def _block(rows: int, cols: int, n: int) -> np.ndarray:
  """The flat offsets of a ``rows x cols`` block of an ``n x n`` matrix from its top left entry."""
  return np.arange(rows)[:, None] * n + np.arange(cols)[None, :]


@dataclass(frozen=True)
class MultistageStructure:
  """``piqp_dense``'s structure, the sizes, with the stage layout of its matrices' nonzero entries."""

  n: int
  p: int
  m: int
  layout: StageLayout


def structure_of(P: Any, A: Any, G: Any) -> MultistageStructure:
  """The sizes of ``P``, ``A`` and ``G`` and the stage layout `MultistageKKT` finds from their nonzero entries."""
  P, A, G = (np.asarray(M.toarray() if hasattr(M, "toarray") else M, dtype=np.float64) for M in (P, A, G))
  layout = StageLayout.of(MultistageKKT.from_matrices(P, A, G, DENSE_BLOCKS))
  return MultistageStructure(P.shape[0], A.shape[0], G.shape[0], layout)


@dataclass(frozen=True, eq=False)
class DenseMultistageKKT(DenseKKT):
  """``piqp_dense``'s KKT system with ``Psi`` factored by stages; its ``structure`` is a ``MultistageStructure``."""

  Factor: ClassVar[type[StageFactor]] = StageFactor  # ty: ignore[incompatible-attribute-override]

  @cached_property
  def layout(self) -> StageLayout:
    return cast(MultistageStructure, self.structure).layout

  @cached_property
  def _read_stage(self) -> sc.Function:
    """Stage ``i``'s ``D_i``, ``B_i`` and ``E_i`` of the whole ``Psi``, at an offset from tables of one block's size."""
    g = self.layout
    D_offsets, B_offsets, E_offsets = _index(_block(g.d, g.d, g.n)), _index(_block(g.o, g.d, g.n)), _index(_block(g.a, g.d, g.n))

    @sc.function(sc.arg("i", I64_SCALAR), sc.arg("psi", dtype=...), name="ms_read_stage")
    def read(i: sc.Expr, psi: sc.Expr) -> tuple[sc.Expr, sc.Expr, sc.Expr]:
      start = i * g.d
      D = sc.gather(psi, D_offsets + (start * g.n + start))
      B = sc.gather(psi, B_offsets + ((start + g.d) * g.n + start))
      E = sc.gather(psi, E_offsets + (g.arrow * g.n + start))
      return D, B, E

    return read

  def blocks(self, psi: sc.Expr) -> Blocks:
    """The blocks of the whole ``Psi``."""
    g = self.layout
    flat = psi.reshape((g.n * g.n,))
    _, (D_run, B_run, E_run) = sc.scan(self._read_stage, (), (sc.broadcast(flat),), length=g.R, index=True)
    read = lambda rows, cols, row, col: sc.gather(flat, _index(_block(rows, cols, g.n) + row * g.n + col))  # noqa: E731
    return Blocks(D_run, B_run, E_run, read(g.t, g.t, g.tail, g.tail), read(g.a, g.t, g.arrow, g.tail), read(g.a, g.a, g.arrow, g.arrow))

  def empty_factor(self, data: Data, AtA: sc.Expr) -> dict[str, sc.Expr]:
    return stages.empty_factor(self.layout)

  def update_scalings_and_factor(self, data: Data, AtA: sc.Expr, delta: sc.Expr, x_reg: sc.Expr, z_reg: sc.Expr) -> StageFactor:  # ty: ignore[incompatible-method-override]
    """Assemble ``Psi`` whole, as ``piqp_dense`` does, and factor it by stages."""
    return stages.factor(self.blocks(self.assemble(data, AtA, delta, x_reg, z_reg)), self.layout)

  def solve_ldlt_in_place(self, factor: StageFactor, b: sc.Expr) -> sc.Expr:  # ty: ignore[incompatible-method-override]
    return stages.solve(factor, b, self.layout)


# The solvers.

SPARSE_MULTISTAGE = replace(
  SPARSE,
  name="piqp_sparse_multistage",
  kkt=SparseMultistageKKT,
  make_data=partial(make_data, entries=PERIODIC),
  scale_data=partial(scale_data, entries=PERIODIC),
  reuse_scaling=partial(reuse_scaling, entries=PERIODIC),
)
DENSE_MULTISTAGE = replace(DENSE, name="piqp_dense_multistage", kkt=DenseMultistageKKT, key=lambda s: (s.n, s.p, s.m, s.layout))


class SparseMultistageSolver(SparseSolver):
  """``piqp_sparse.SparseSolver`` with ``Psi`` factored by stages, in the given order of the variables instead of an AMD ordering."""

  backend = SPARSE_MULTISTAGE


class DenseMultistageSolver(DenseSolver):
  """``piqp_dense.DenseSolver`` with ``Psi`` factored by stages.

  ``setup`` finds the stage layout from the nonzero entries of the matrices it is given; ``update``
  takes any values, but a value that becomes nonzero outside the layout is not read.
  """

  backend = DENSE_MULTISTAGE

  @staticmethod
  def _structure_of(P: Any, A: Any, G: Any) -> tuple[Any, Any, Any, Any]:
    return structure_of(P, A, G), P, A, G


def build_solver(
  P: Any, A: Any = None, G: Any = None, settings: Settings | None = None, *, backend: str = "dense", name: str | None = None
) -> tuple[sc.Function, sc.Function, sc.Function]:
  """The generated ``setup``, ``solve`` and ``update`` of ``piqp_sparse`` or ``piqp_dense`` with ``Psi`` factored by stages.

  ``backend`` is ``"sparse"`` or ``"dense"``. The raw inputs are the backend's: the stored values of
  ``P``'s upper triangle, ``A`` and ``G`` for ``"sparse"``, the whole matrices for ``"dense"``.
  """
  from scipy import sparse as scipy_sparse

  settings = settings or Settings()
  if backend == "sparse":
    P = scipy_sparse.csc_array(P)
    n = P.shape[0]
    A = scipy_sparse.csc_array((0, n)) if A is None else scipy_sparse.csc_array(A)
    G = scipy_sparse.csc_array((0, n)) if G is None else scipy_sparse.csc_array(G)
    method = _method(Structure.from_matrices(P, A, G)[0], settings, name or SPARSE_MULTISTAGE.name, SPARSE_MULTISTAGE)
  elif backend == "dense":
    n = np.shape(P)[0]
    A = np.zeros((0, n)) if A is None else A
    G = np.zeros((0, n)) if G is None else G
    method = _method(structure_of(P, A, G), settings, name or DENSE_MULTISTAGE.name, DENSE_MULTISTAGE)
  else:
    raise ValueError(f"backend must be 'sparse' or 'dense', got {backend!r}")
  return method.setup_function, method.solve_function, method.update_function
