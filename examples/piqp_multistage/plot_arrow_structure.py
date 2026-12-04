"""Draw the arrow structure that ``extract_arrow_structure`` finds on ``Psi`` and on its Cholesky factor ``L``.

    uv run examples/piqp_multistage/plot_arrow_structure.py [out_dir] [piqp/tests/data]

For each problem, generates the factorization of ``Psi``, factors it, checks ``L L^T = Psi`` and
that both stay inside the blocks, and saves a figure with three panels: ``Psi``, ``L``, and ``L``
with the entries that differ from the previous stage's in red. The problems are random
multistage QPs and, given the directory, PIQP's own multistage test problems.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from scipy import sparse

# piqp_multistage and piqp_sparse are packages in examples/, one level up.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import scaly as sc  # noqa: E402
from scaly import linalg  # noqa: E402

from piqp_multistage import MultistageKKT  # noqa: E402
from piqp_multistage.problems import QP, banded_qp, mpc_qp  # noqa: E402
from piqp_sparse.data import Structure, make_data  # noqa: E402
from piqp_sparse.kkt import KKT as SparseKKT  # noqa: E402
from piqp_sparse.utils import F64, INF  # noqa: E402

# categorical slots 1 to 4 of the dataviz palette, one per kind of block, and red for a change
COLORS = {"D": "#2a78d6", "B": "#eb6834", "E": "#1baf7a", "corner": "#eda100"}
LABELS = {"D": "D_i, diagonal", "B": "B_i, coupling to the next block", "E": "E_i, arrow", "corner": "D_N, corner of the arrow"}
INK, MUTED, CHANGED = "#0b0b0b", "#a9a8a2", "#e34948"


def _symmetric(P: sparse.csc_array) -> sparse.csr_array:
  """``P`` as PIQP reads it: its upper triangle and the mirror of it."""
  upper = sparse.triu(sparse.csr_array(P))
  return sparse.csr_array(upper + sparse.triu(upper, k=1).T)


def x_reg(qp: QP) -> float:
  """A regularization that makes ``Psi`` positive definite even for an indefinite ``P``, by Gershgorin's bound."""
  P = _symmetric(qp.P)
  diagonal = P.diagonal()
  off = np.asarray(abs(P).sum(axis=1)).ravel() - abs(diagonal)
  return 1.0 + max(0.0, float(np.max(off - diagonal, initial=0.0)))


def factor(qp: QP) -> sparse.csc_array:
  """``L`` from ``piqp_sparse``'s assembly of ``Psi`` and a general sparse Cholesky factorization in the given order, with ``delta`` and ``z_reg`` at one and ``x_reg`` from `x_reg`."""
  s, P, A, G = Structure.from_matrices(qp.P, qp.A, qp.G)
  kkt = SparseKKT(s)
  vector = lambda name, size: sc.arg(name, sc.TensorType((size,), F64))  # noqa: E731
  const = lambda value, size: sc.const(np.full(size, value))  # noqa: E731
  reg = x_reg(qp)

  @sc.function(vector("P", s.P.nnz), vector("A", s.A.nnz), vector("G", s.G.nnz), name="piqp_multistage_factor")
  def piqp_multistage_factor(P: sc.Expr, A: sc.Expr, G: sc.Expr) -> tuple[sc.Expr, sc.Expr]:
    n, p, m = s.n, s.p, s.m
    data = make_data(s, P, const(0.0, n), A, const(0.0, p), G, const(-1.0, m), const(1.0, m), const(-INF, n), const(INF, n))
    Psi = sc.pack(kkt.assemble(data, kkt.init_AtA(data), sc.const(1.0), const(reg, n), const(1.0, m)), kkt.pattern)
    L, status = linalg.cholesky(Psi, ordering="natural")
    return L, sc.equal(status, 0)

  L, ok = piqp_multistage_factor(P, A, G)
  assert bool(np.asarray(ok)), "a pivot of Psi is unusable"
  return sparse.csc_array(L)


def dense_factor(qp: QP) -> np.ndarray:
  """``L`` from ``piqp_dense``'s generated factorization of the same ``Psi`` as `factor`'s, every matrix dense."""
  from piqp_dense import data as dense_data
  from piqp_dense.kkt import KKT as DenseKKT

  P, A, G = (np.asarray(M.toarray()) for M in (qp.P, qp.A, qp.G))
  s = dense_data.Structure.of(P, A, G)
  kkt = DenseKKT(s)
  reg = x_reg(qp)
  types = dense_data.raw_types(s)
  const = lambda value, size: sc.const(np.full(size, value))  # noqa: E731

  @sc.function(*(sc.arg(name, types[i]) for i, name in ((0, "P"), (2, "A"), (4, "G"))), name="piqp_multistage_dense_factor")
  def piqp_multistage_dense_factor(P: sc.Expr, A: sc.Expr, G: sc.Expr) -> tuple[sc.Expr, sc.Expr]:
    n, p, m = s.n, s.p, s.m
    data = dense_data.make_data(s, P, const(0.0, n), A, const(0.0, p), G, const(-1.0, m), const(1.0, m), const(-INF, n), const(INF, n))
    factor = kkt.update_scalings_and_factor(data, kkt.init_AtA(data), sc.const(1.0), const(reg, n), const(1.0, m))
    return factor.L, factor.ok

  L, ok = piqp_multistage_dense_factor(P, A, G)
  assert bool(np.asarray(ok)), "a pivot of Psi is not positive"
  return np.asarray(L)


def psi(qp: QP) -> sparse.csc_array:
  """``Psi`` as `factor` assembles it, in NumPy."""
  n = qp.P.shape[0]
  return sparse.csc_array(_symmetric(qp.P) + x_reg(qp) * sparse.eye_array(n) + qp.A.T @ qp.A + qp.G.T @ qp.G)


# Stages.


def _origin(kkt: MultistageKKT, kind: str, i: int) -> tuple[int, int]:
  """The top left corner of block ``kind`` of stage ``i``, whether or not the stage stores that block."""
  start, diag, _ = kkt.block_info[i]
  rows = {"D": start, "B": start + diag, "E": kkt.n - kkt.arrow_width}[kind]
  return rows, start


def stage_changes(kkt: MultistageKKT) -> tuple[np.ndarray, np.ndarray, list[int]]:
  """The entries of each stage of ``L`` absent from the previous stage, those of the previous stage absent from it, as global ``(row, col)`` pairs, and the count per stage."""
  added: list[tuple[int, int]] = []
  missing: list[tuple[int, int]] = []
  counts = [0] * kkt.stages
  for change in kkt.stage_changes():
    counts[change.stage] += len(change.added) + len(change.removed)
    # an entry of a block the previous stage has but this one lacks is drawn where it would sit
    r0, c0 = _origin(kkt, change.kind, change.stage)
    added += [(r0 + r, c0 + c) for r, c in change.added]
    missing += [(r0 + r, c0 + c) for r, c in change.removed]
  as_array = lambda xs: np.asarray(xs, dtype=np.int64).reshape(-1, 2)  # noqa: E731
  return as_array(added), as_array(missing), counts


# Figures.


def _frame(ax, kkt: MultistageKKT, n: int, title: str) -> None:
  from matplotlib.patches import Rectangle

  for block in kkt.blocks:
    kind = "corner" if block.kind == "D" and block.index == len(kkt.block_info) - 1 else block.kind
    r, c = block.rows, block.cols
    ax.add_patch(Rectangle((c.start - 0.5, r.start - 0.5), len(c), len(r), facecolor=COLORS[kind], alpha=0.22, edgecolor=COLORS[kind], linewidth=0.8))
  ax.set_xlim(-0.5, n - 0.5)
  ax.set_ylim(n - 0.5, -0.5)
  ax.set_aspect("equal")
  ax.set_title(title, fontsize=10, color=INK)
  ax.tick_params(labelsize=8, colors="#52514e")
  for spine in ax.spines.values():
    spine.set_color("#c3c2b7")


RASTER = 300  # from this size on, entries are pixels of an image, as markers would vanish
MISSING_FILL = "#f4a6a5"  # the previous stage's entries in an image, which cannot draw a hollow marker


def _marker(n: int) -> float:
  return max(0.6, min(6.0, 2.0 * (120 / n) ** 2))


def _entries(ax, rows: np.ndarray, cols: np.ndarray, n: int, color: str, *, scale: float = 1.0, hollow: bool = False) -> None:
  """Mark the entries ``(rows[k], cols[k])``: square markers on a small matrix, pixels of an image on a large one."""
  if n < RASTER:
    if hollow:
      ax.scatter(cols, rows, s=scale * _marker(n), marker="s", facecolors="none", edgecolors=color, linewidths=0.6)
    else:
      ax.scatter(cols, rows, s=scale * _marker(n), marker="s", color=color, linewidths=0)
    return
  from matplotlib.colors import to_rgba

  image = np.zeros((n, n, 4))
  keep = (rows >= 0) & (rows < n) & (cols >= 0) & (cols < n)
  image[rows[keep], cols[keep]] = to_rgba(MISSING_FILL if hollow else color)
  ax.imshow(image, interpolation="nearest", extent=(-0.5, n - 0.5, n - 0.5, -0.5), zorder=3)


def draw(ax, matrix: sparse.csc_array, kkt: MultistageKKT, title: str) -> None:
  lower = sparse.tril(matrix).tocoo()
  n = matrix.shape[0]
  _frame(ax, kkt, n, f"{title}, {lower.nnz} entries")
  _entries(ax, lower.row, lower.col, n, INK)


def draw_changes(ax, L: sparse.csc_array, kkt: MultistageKKT) -> int:
  added, missing, counts = stage_changes(kkt)
  lower = sparse.tril(L).tocoo()
  n = L.shape[0]
  changed = sum(counts)
  _frame(ax, kkt, n, f"L, {changed} entries differ from the previous stage, in {len(kkt.changed_stages())} of {kkt.stages} stages")
  _entries(ax, lower.row, lower.col, n, MUTED)
  _entries(ax, added[:, 0], added[:, 1], n, CHANGED, scale=2.5)
  _entries(ax, missing[:, 0], missing[:, 1], n, CHANGED, scale=2.5, hollow=True)
  return changed


def problems(piqp_data: Path | None) -> Iterator[tuple[str, str, QP]]:
  """``(file stem, title, QP)`` for every problem the port was compared on."""
  for horizon, nx, nu, n_global, seed in [(12, 6, 3, 3, 0), (5, 3, 2, 0, 0), (8, 4, 2, 2, 1), (20, 6, 3, 3, 2), (10, 2, 1, 0, 3), (40, 5, 2, 1, 4)]:
    title = f"mpc_qp: {horizon} stages, nx = {nx}, nu = {nu}, {n_global} shared parameters, seed {seed}"
    yield f"mpc_qp_{horizon}_{nx}_{nu}_{n_global}_{seed}", title, mpc_qp(horizon, nx, nu, n_global, seed=seed)
  for n, bandwidth, density, n_global, seed in [(16, 4, 0.3, 2, 3), (16, 2, 0.3, 0, 2)]:
    title = f"banded_qp: n = {n}, bandwidth {bandwidth}, density {density}, {n_global} shared, seed {seed}"
    yield f"banded_qp_{n}_{bandwidth}_{density}_{n_global}_{seed}", title, banded_qp(n, bandwidth, density, n_global, seed=seed)
  if piqp_data is None:
    return
  from scipy import io

  for path in sorted(piqp_data.glob("*.mat")):
    mat = io.loadmat(path, spmatrix=False)
    if mat["P"].shape[0] > 2000:
      continue
    matrix = lambda key: sparse.csc_array(mat[key]) if mat[key].size else sparse.csc_array(mat[key].shape)  # noqa: E731
    vector = lambda key: np.asarray(mat[key], dtype=np.float64).ravel()  # noqa: E731
    qp = QP(matrix("P"), vector("c"), matrix("A"), vector("b"), matrix("G"), vector("h_l"), vector("h_u"), vector("x_l"), vector("x_u"))
    yield path.stem, f"PIQP's {path.stem}", qp


def plot(stem: str, title: str, qp: QP, out_dir: Path) -> Path:
  import matplotlib

  matplotlib.use("Agg")
  import matplotlib.pyplot as plt
  from matplotlib.lines import Line2D
  from matplotlib.patches import Patch

  kkt = MultistageKKT.from_matrices(qp.P, qp.A, qp.G)
  Psi, L = psi(qp), factor(qp)
  assert np.allclose((L @ L.T).toarray(), Psi.toarray(), atol=1e-9 * abs(Psi).max())
  mask = kkt.block_mask()
  for name, matrix in (("Psi", Psi), ("L", L)):
    lower = sparse.tril(matrix).tocoo()
    assert mask[lower.row, lower.col].all(), f"{name} has entries outside the blocks"

  fig, axes = plt.subplots(1, 3, figsize=(18, 6.6), facecolor="#fcfcfb")
  draw(axes[0], Psi, kkt, "Psi")
  draw(axes[1], L, kkt, "Cholesky factor L, natural order")
  changed = draw_changes(axes[2], L, kkt)
  handles: list[Patch | Line2D] = [Patch(facecolor=COLORS[k], alpha=0.5, edgecolor=COLORS[k], label=LABELS[k]) for k in COLORS]
  handles += [
    Line2D([], [], marker="s", linestyle="", color=CHANGED, label="in this stage, not the previous"),
    Line2D([], [], marker="s", linestyle="", markerfacecolor="none", markeredgecolor=CHANGED, label="in the previous stage, not this")
    if kkt.n < RASTER
    else Line2D([], [], marker="s", linestyle="", color=MISSING_FILL, label="in the previous stage, not this"),
  ]
  fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, fontsize=9)
  stages = len(kkt.block_info) - 1
  fig.suptitle(f"{title}\nn = {kkt.n}, {stages} stages and an arrow {kkt.arrow_width} wide", fontsize=12, color=INK)
  fig.tight_layout(rect=(0, 0.05, 1, 0.97))
  out = out_dir / f"{stem}.png"
  fig.savefig(out, dpi=130 if kkt.n < RASTER else 220)
  plt.close(fig)
  print(f"{stem:32s} n = {kkt.n:4d}  stages = {stages:3d}  arrow = {kkt.arrow_width:3d}  changed entries = {changed:5d}  -> {out}")
  return out


def main(out_dir: Path, piqp_data: Path | None) -> None:
  out_dir.mkdir(parents=True, exist_ok=True)
  for stem, title, qp in problems(piqp_data):
    plot(stem, title, qp, out_dir)


if __name__ == "__main__":
  main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("arrow_structure"), Path(sys.argv[2]) if len(sys.argv) > 2 else None)
