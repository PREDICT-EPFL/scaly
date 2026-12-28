"""The multistage backend of ``examples/piqp_scaly``: PIQP 0.7.0's blocks, its factorization, solve and products by stages against NumPy, and its decisions against PIQP's ``sparse_multistage``."""

from typing import Annotated
import importlib
import importlib.util
import sys
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import scaly as sc
from scaly.function.model import as_concrete
from scaly.ir.expr import callees_of, topo
from scipy import sparse

from tests.integration.test_piqp_sparse import EXAMPLES, assert_same_result, build_solver, check_functions, piqp_scaly, reference, solve, update

multistage = importlib.import_module("piqp_scaly.multistage")
benchmark_problems = importlib.import_module("piqp_scaly.benchmark_problems")
extract_arrow_structure = importlib.import_module("piqp_scaly.multistage.multistage_kkt").extract_arrow_structure
block_structure = importlib.import_module("piqp_scaly.multistage.block_structure")
StageKernels = importlib.import_module("piqp_scaly.multistage.stage_kernels").StageKernels
mpc_qp, banded_qp, oscillating_masses = benchmark_problems.mpc_qp, benchmark_problems.banded_qp, benchmark_problems.oscillating_masses
MultistageKKT, MULTISTAGE_DENSE_BLOCKS = multistage.MultistageKKT, multistage.MULTISTAGE_DENSE_BLOCKS
SparseDataMultistageKKT, MULTISTAGE_DENSE_BLOCKS_SPARSE_DATA = multistage.SparseDataMultistageKKT, multistage.MULTISTAGE_DENSE_BLOCKS_SPARSE_DATA
Settings, Status = piqp_scaly.Settings, piqp_scaly.Status

_chain_spec = importlib.util.spec_from_file_location("chain_mass_scenario_problem", EXAMPLES / "case_studies" / "chain_mass_scenario" / "problem.py")
assert _chain_spec is not None and _chain_spec.loader is not None
chain_mass = sys.modules.setdefault("chain_mass_scenario_problem", importlib.util.module_from_spec(_chain_spec))
if not hasattr(chain_mass, "ChainMassScenarioProblem"):
  _chain_spec.loader.exec_module(chain_mass)


def _pattern(M):
  M = sparse.coo_array(M)
  return sc.SparsityPattern(M.shape, rows=tuple(M.row.tolist()), cols=tuple(M.col.tolist())).canonicalize()[0]


def _patterns(P, A, G):
  """The patterns the multistage KKT reads: ``P``'s upper triangle, ``A^T`` and ``G^T``."""
  return _pattern(sparse.triu(sparse.csr_array(P))), _pattern(sparse.csr_array(A).T), _pattern(sparse.csr_array(G).T)


def _data(patterns, values):
  """The scaled data as ``MultistageKKT`` reads it, with ``values`` stored on ``patterns``."""
  (pU, pA, pG), (vP, vA, vG) = patterns, values
  return SimpleNamespace(n=pU.shape[0], p=pA.shape[1], m=pG.shape[1], P_utri=sc.pack(vP, pU), AT=sc.pack(vA, pA), GT=sc.pack(vG, pG))


def _dense(pattern, values):
  M = np.zeros(pattern.shape)
  M[np.asarray(pattern.rows, dtype=int), np.asarray(pattern.cols, dtype=int)] = values
  return M


def _chain_mass(M, N):
  m = chain_mass.ChainMassScenarioProblem(M=M, Ns=1, N=N).matrices
  return m["P"], m["A"], m["G"]


# PIQP's MultistageKKT::block_info for these problems, printed by
# internal/notes/piqp_multistage_arrow_2026-11-26/block_info.cpp
PIQP_BLOCK_INFO = {
  (mpc_qp, 5, 3, 2, 0, 0): [(0, 5, 3), (5, 5, 3), (10, 5, 3), (15, 5, 3), (20, 8, 0), (28, 0, 0)],
  (mpc_qp, 8, 4, 2, 2, 1): [(0, 6, 4), (6, 6, 4), (12, 6, 4), (18, 6, 4), (24, 6, 4), (30, 6, 4), (36, 6, 4), (42, 10, 0), (52, 2, 0)],
  (mpc_qp, 10, 2, 1, 0, 3): [*((3 * k, 3, 2) for k in range(9)), (27, 5, 0), (32, 0, 0)],
  (mpc_qp, 20, 6, 3, 3, 2): [*((9 * k, 9, 6) for k in range(19)), (171, 14, 0), (185, 4, 0)],
  # irregular blocks, which reach the ratio that closes a block and the rounding of a block's halves
  (banded_qp, 16, 4, 0.3, 2, 3): [(0, 6, 3), (6, 8, 0), (14, 2, 0)],
  (banded_qp, 16, 2, 0.3, 0, 2): [(0, 1, 0), (1, 2, 1), (3, 2, 0), (5, 1, 0), (6, 1, 0), (7, 5, 0), (12, 4, 0), (16, 0, 0)],
}


@pytest.mark.parametrize("problem", PIQP_BLOCK_INFO, ids=lambda key: f"{key[0].__name__}{key[1:]}")
def test_block_info_is_piqps(problem):
  make, *args, seed = problem
  qp = make(*args, seed=seed)
  patterns = _patterns(qp.P, qp.A, qp.G)
  data = _data(patterns, tuple(sc.const(np.ones(p.nnz)) for p in patterns))
  assert [tuple(b) for b in extract_arrow_structure(data)] == PIQP_BLOCK_INFO[problem]


def _blocks_against_numpy(name, P, A, G, seed=0, kkt_class=MultistageKKT):
  """The factorization, ``solve`` and the three products by stages against NumPy on the condensed matrix ``Psi`` of random values on the pattern of ``P``, ``A`` and ``G``.

  The factor is compared entry by entry: each stage's panel against ``Psi``'s Cholesky factor.
  """
  delta = 0.7
  patterns = _patterns(P, A, G)
  structure = _kkt_of(P, A, G, kkt_class)
  loops, block_info = structure.stage_kernels.loops, structure.block_info
  has_corner = block_info[-1].diag_size > 0
  pU, pA, pG = patterns
  n, p, m = pU.shape[0], pA.shape[1], pG.shape[1]
  rng = np.random.default_rng(seed)
  vP = 0.3 * rng.standard_normal(pU.nnz)
  U = _dense(pU, vP)
  P_full = np.triu(U) + np.triu(U, 1).T
  vA, vG = rng.standard_normal(pA.nnz), rng.standard_normal(pG.nnz)
  x_reg, z_reg = 1 + np.abs(P_full).sum(1), rng.random(m) + 0.5
  rx, ry, rz = rng.standard_normal(n), rng.standard_normal(p), rng.standard_normal(m)
  vectors = (
    Annotated[sc.Expr[np.ndarray], (n,), "x_reg"],
    Annotated[sc.Expr[np.ndarray], (m,), "z_reg"],
    Annotated[sc.Expr[np.ndarray], (n,), "rx"],
    Annotated[sc.Expr[np.ndarray], (p,), "ry"],
    Annotated[sc.Expr[np.ndarray], (m,), "rz"],
  )
  factor_names = ("panels", *(("L_N",) if has_corner else ()))
  outputs = sc.Tup.of(
    sc.Tup.of(*(Annotated[sc.Expr[np.ndarray], k] for k in ("ok", "lx", "ly", "lz"))),
    sc.Tup.of(*(Annotated[sc.Expr[np.ndarray], k] for k in ("Px", "Ax", "ATy", "Gx", "GTz"))),
    sc.Tup.of(*(Annotated[sc.Expr[np.ndarray], k] for k in factor_names)),
  )

  def blocks_body(vP, vA, vG, x_reg, z_reg, rx, ry, rz):
    data = _data(patterns, (vP, vA, vG))
    kkt = kkt_class(data)
    ok = kkt.update_scalings_and_factor(data, sc.const(delta), x_reg, z_reg)
    panels = sc.concat([panel.reshape((panel.shape[0] * panel.shape[1],)) for panel in kkt.kkt_fac.D], axis=0)
    factor = (panels, *((kkt.kkt_fac.D_corner,) if has_corner else ()))
    Ax, ATy = kkt.eval_A_xn_and_AT_xt(data, -1.5, 0.7, rx, ry)
    Gx, GTz = kkt.eval_G_xn_and_GT_xt(data, 1.3, -2.0, rx, rz)
    return (ok, *kkt.solve(data, rx, ry, rz)), (kkt.eval_P_x(data, -0.8, rx), Ax, ATy, Gx, GTz), factor

  blocks = sc.Function.build(
    blocks_body,
    (
      Annotated[sc.Expr[np.ndarray], (pU.nnz,), "vP"],
      Annotated[sc.Expr[np.ndarray], (pA.nnz,), "vA"],
      Annotated[sc.Expr[np.ndarray], (pG.nnz,), "vG"],
      *vectors,
    ),
    outputs=outputs,
    name=f"multistage_blocks_{name}",
  )

  (ok, lx, ly, lz), products, factor = blocks(vP, vA, vG, x_reg, z_reg, rx, ry, rz)
  AT, GT = _dense(pA, vA), _dense(pG, vG)
  z_inv = 1 / z_reg
  Psi = P_full + AT @ AT.T / delta + GT @ np.diag(z_inv) @ GT.T + np.diag(x_reg)
  L = np.linalg.cholesky(Psi)
  panels = np.asarray(factor[0])
  for stages, kernel in loops:
    expected = np.concatenate([_panel_of(L, kernel, block_info, i) for i in stages])
    ours, panels = panels[: len(expected)], panels[len(expected) :]
    np.testing.assert_allclose(ours, expected, rtol=1e-10, atol=1e-12, err_msg=f"panels of {kernel.name} on stages {stages}")
  assert len(panels) == 0
  if has_corner:
    corner = block_info[-1].start
    np.testing.assert_allclose(np.tril(np.asarray(factor[-1])), L[corner:, corner:], rtol=1e-10, atol=1e-12, err_msg="L_N")
  ex = np.linalg.solve(Psi, rx + GT @ (z_inv * rz) + AT @ ry / delta)
  expected = (ex, (AT.T @ ex - ry) / delta, (GT.T @ ex - rz) * z_inv)
  assert bool(ok)
  for label, ours, theirs in zip(("x", "y", "z"), (lx, ly, lz), expected, strict=True):
    np.testing.assert_allclose(np.asarray(ours), theirs, rtol=1e-9, atol=1e-9, err_msg=label)
  expected = (-0.8 * P_full @ rx, -1.5 * AT.T @ rx, 0.7 * AT @ ry, 1.3 * GT.T @ rx, -2.0 * GT @ rz)
  for label, ours, theirs in zip(("Px", "Ax", "ATy", "Gx", "GTz"), products, expected, strict=True):
    np.testing.assert_allclose(np.asarray(ours), theirs, rtol=0, atol=1e-12, err_msg=label)


def _panel_of(L, kernel, block_info, i):
  """Stage ``i``'s panel read out of the Cholesky factor ``L`` of the whole matrix: column by column, the pivot's reciprocal, the rest of ``L_i``'s column, then ``C_i``'s and ``F_i``'s."""
  d, o, a = kernel.d, kernel.o, kernel.a
  start = block_info[i].start
  rows = [*range(start, start + d)]
  if kernel.has_B:
    rows += range(block_info[i + 1].start, block_info[i + 1].start + o)
  if kernel.has_E:
    rows += range(block_info[-1].start, block_info[-1].start + a)
  panel = []
  for j in range(d):
    panel += [1 / L[start + j, start + j], *L[rows[j + 1 :], start + j]]
  assert len(panel) == kernel.panel_size
  return np.array(panel)


BLOCK_PROBLEMS = {
  "mpc_arrow": lambda: (lambda q: (q.P, q.A, q.G))(mpc_qp(10, 4, 2, 3, seed=0)),
  "mpc_no_arrow": lambda: (lambda q: (q.P, q.A, q.G))(mpc_qp(5, 4, 2, 0, seed=0)),
  "banded": lambda: (lambda q: (q.P, q.A, q.G))(banded_qp(40, 3, 0.3, 0, seed=0)),
  "chain_mass": lambda: _chain_mass(2, 15),
  "banded_irregular": lambda: (lambda q: (q.P, q.A, q.G))(banded_qp(16, 2, 0.3, 0, seed=2)),
}


def _kkt_of(P, A, G, kkt_class=MultistageKKT):
  patterns = _patterns(P, A, G)
  data = _data(patterns, tuple(sc.const(np.ones(p.nnz)) for p in patterns))
  return kkt_class(data)


def test_stages_alike_share_one_segment():
  """Chain mass: the first two stages and the last differ from the others, and the eleven alike between them are one segment, stored as one array."""
  assert _kkt_of(*_chain_mass(2, 15)).layout.segments == (range(0, 1), range(1, 2), range(2, 13), range(13, 14))


def _covered(kernels) -> list[tuple[range, ...]]:
  return [kernel.stages for kernel in kernels.kernels]


def test_a_stage_that_couples_to_fewer_rows_shares_the_kernel_of_the_others_padded():
  """Chain mass: stage 0 couples to 4 rows of stage 1, the others to 5. With ``B_0`` padded by a zero row, one kernel covers stages 0 to 12."""
  kkt = _kkt_of(*_chain_mass(2, 15))
  assert [b.off_diag_size for b in kkt.block_info[:3]] == [4, 5, 5]
  kernels = kkt.stage_kernels
  assert _covered(kernels) == [(range(0, 13),), (range(13, 14),)]
  assert (kernels.kernels[0].d, kernels.kernels[0].o) == (5, 5)


def test_a_stage_apart_pads_its_coupling_to_share_a_kernel():
  """Stages 0 and 2 are 2 wide, with stage 1, 3 wide, between them, and couple to 2 and 1 rows of the next stage. The stage after 2 has 2 variables, so its ``B`` is padded to 2 rows and it runs in stage 0's kernel."""
  BlockInfo = block_structure.BlockInfo
  block_info = (BlockInfo(0, 2, 2), BlockInfo(2, 3, 2), BlockInfo(5, 2, 1), BlockInfo(7, 2, 0), BlockInfo(9, 0, 0))
  pattern = block_structure.BlockPattern(D=(True,) * 5, B=(True,) * 3, E=(False,) * 4)
  kernels = StageKernels.of(block_info, pattern)
  assert [(k.d, k.o, k.stages) for k in kernels.kernels] == [(2, 2, (range(0, 1), range(2, 3))), (3, 2, (range(1, 2),)), (2, 0, (range(3, 4),))]


def test_stages_apart_call_one_kernel_in_the_generated_c():
  """Irregular blocks: stage 0 and stages 3 and 4 share a kernel. Its factorization step is one C procedure that both loops call."""
  import re

  from scaly.codegen.aot import render_c_source

  q = banded_qp(16, 2, 0.3, 0, seed=2)
  assert [k.stages for k in _kkt_of(q.P, q.A, q.G).stage_kernels.kernels][0] == (range(0, 1), range(3, 5))
  solver = piqp_scaly.build_solver(q.P, q.A, q.G, q.h_l, q.h_u, settings=Settings(), backend=MULTISTAGE_DENSE_BLOCKS, name="banded_irregular")
  source = render_c_source(solver.solve)
  assert len(re.findall(r"^static[^\n(]* factor_stage_d1_o0\w*\(.*\{$", source, flags=re.MULTILINE)) == 1
  assert len(re.findall(r"^ +factor_stage_d1_o0\w*\(", source, flags=re.MULTILINE)) == 2


@pytest.mark.slow
def test_stage_code_is_the_same_at_every_horizon(tmp_path):
  """The loops over the run of regular stages have bodies of the same size at horizons 40 and 60, both too long to be written out."""
  import re

  from scaly.codegen import write_module

  bodies = {}
  for N in (40, 60):
    problem = dict(chain_mass.ChainMassScenarioProblem(M=2, Ns=1, N=N).matrices)
    solver = build_solver(problem, Settings(eps_abs=1e-6, eps_rel=1e-6), MULTISTAGE_DENSE_BLOCKS, f"chain_mass_N{N}")
    write_module(solver.solve, tmp_path)
    text = re.sub(r"\d+", "0", (tmp_path / f"chain_mass_N{N}_solve.c").read_text().replace(f"< {N - 4};", "< STAGES;"))
    loops = re.finditer(r"^( *)for \(long long (\w+) = 0; \2 < STAGES; \+\+\2\) \{\n", text, flags=re.MULTILINE)
    bodies[N] = sorted(text.index(f"\n{loop[1]}}}\n", loop.end()) - loop.end() for loop in loops)
  assert bodies[40], "the regular stages run in a loop"
  assert bodies[40] == bodies[60]


@pytest.mark.parametrize("name", BLOCK_PROBLEMS)
def test_blocks_follow_numpy(name):
  _blocks_against_numpy(name, *BLOCK_PROBLEMS[name]())


def test_blocks_that_keep_their_pattern_follow_numpy():
  """Oscillating masses, whose ``P``, ``AT`` and ``GT`` blocks keep their pattern along a run of six stages, here with values that differ by stage, which the solves' problems do not."""
  q = oscillating_masses(8)
  _blocks_against_numpy("oscillating_masses", q.P, q.A, q.G, kkt_class=SparseDataMultistageKKT)


def test_products_keep_their_pattern_beside_a_dense_block():
  """Oscillating masses with a full 4 x 4 coupling block of ``A`` at stage 4, beside sparse ones, against NumPy; and an ``A`` whose stage blocks reach two stages, whose ``AtA`` keeps 10 of a ``D`` block's 36 entries though the coupling blocks are full."""
  q = oscillating_masses(8)
  A = sparse.lil_array(q.A)
  A[20:24, 30:34] = 1.0
  _blocks_against_numpy("dense_coupling", q.P, A, q.G, kkt_class=SparseDataMultistageKKT)

  # row i couples variable 6i of one stage with the four first of the next
  A = sparse.lil_array((7, q.P.shape[0]))
  for i in range(7):
    A[i, [6 * i, *range(6 * i + 6, 6 * i + 10)]] = 1.0
  kkt = _kkt_of(sparse.csc_array(q.P + A.T @ A), A, q.G, SparseDataMultistageKKT)
  assert kkt.AtA.D[1].type.pattern.nnz == 10


def _paths(kernel):
  """The branches of the kernel's code: with ``B`` or not, with ``E`` or not, one loop or one procedure several loops call."""
  return {("B" if kernel.has_B else "no B", "E" if kernel.has_E else "no E"), "shared" if len(kernel.stages) > 1 else "one loop"}


def test_the_block_problems_reach_every_kernel_path():
  """`test_blocks_follow_numpy` compares a kernel of each path against NumPy."""
  reached = set().union(*(_paths(k) for f in BLOCK_PROBLEMS.values() for k in _kkt_of(*f()).stage_kernels.kernels))
  assert reached == {(b, e) for b in ("B", "no B") for e in ("E", "no E")} | {"shared", "one loop"}


SIZED_PROBLEMS = {
  **{f"masses_{M}": (lambda M=M: (lambda q: (q.P, q.A, q.G))(oscillating_masses(10, masses=M))) for M in (1, 3, 4)},
  "masses_2_horizon_116": lambda: (lambda q: (q.P, q.A, q.G))(oscillating_masses(116)),
  "chain_mass_3": lambda: _chain_mass(3, 15),
  "mpc_wide_arrow": lambda: (lambda q: (q.P, q.A, q.G))(mpc_qp(8, 6, 3, 6, seed=1)),
}


@pytest.mark.slow
@pytest.mark.parametrize("name", SIZED_PROBLEMS)
def test_blocks_follow_numpy_at_every_size(name):
  """The blocks against NumPy at larger stages, a wider arrow and the long horizon."""
  _blocks_against_numpy(name, *SIZED_PROBLEMS[name]())


@pytest.mark.slow
def test_stage_kernels_are_the_same_at_every_horizon(tmp_path):
  """Oscillating masses at horizons 10 and 116: each loop of a kernel over its stages, the factorization and the two substitutions, has the same C."""
  import re

  from scaly.codegen import write_module

  bodies = {}
  for T in (10, 116):
    solver = build_solver(_qp_dict(oscillating_masses(T)), Settings(), MULTISTAGE_DENSE_BLOCKS, f"masses_T{T}")
    write_module(solver.solve, tmp_path)
    # the backward loop counts down from the last of the T - 1 stages
    text = (tmp_path / f"masses_T{T}_solve.c").read_text().replace(f"< {T - 1};", "< STAGES;").replace(f"({T - 1} - 1)", "(STAGES - 1)")
    loops = re.finditer(r"^( *)for \(long long (i_loop\w*) = 0; \2 < STAGES; \+\+\2\) \{\n", text, flags=re.MULTILINE)
    bodies[T] = [text[loop.end() : text.index(f"\n{loop[1]}}}\n", loop.end())] for loop in loops]
  assert len(bodies[10]) == 3
  assert bodies[10] == bodies[116]


def test_an_empty_row_of_G_is_an_empty_block():
  P, A, G = BLOCK_PROBLEMS["mpc_arrow"]()
  _blocks_against_numpy("empty_g_row", P, A, sparse.vstack([sparse.csr_array(G), sparse.csr_array((1, G.shape[1]))]))


def test_stages_share_a_segment_only_when_the_patterns_inside_their_blocks_agree():
  """Oscillating masses, 2 masses: ``P`` and ``G`` are diagonal, so a regular stage's ``P`` and ``GT`` blocks keep 6 of their 36 entries.

  With a second entry in the first row of ``G`` at stage 4, its ``GT`` and ``GtG`` blocks have other
  patterns than its neighbours' and the same sizes, and only the blocks that keep their pattern cut
  the segment there. With two entries of that row in stage 5 instead, stage 5's own blocks are its
  neighbours', but the coupling adds an entry to its ``GtG``, which alone cuts it from stage 6.
  """
  q = oscillating_masses(8)
  regular = _kkt_of(q.P, q.A, q.G, SparseDataMultistageKKT)
  assert regular.layout.segments == _kkt_of(q.P, q.A, q.G).layout.segments == (range(0, 1), range(1, 7), range(7, 8))
  assert [regular.P.D[1].type.pattern.nnz, regular.GT.D[1].type.pattern.nnz] == [6, 6]

  # G is the identity on the stages' variables: row `start` bounds the first variable of stage 4
  start = regular.block_info[4].start
  G = sparse.lil_array(q.G)
  G[start, start + 1] = 1.0
  assert _kkt_of(q.P, q.A, G).layout.segments == (range(0, 1), range(1, 7), range(7, 8))
  irregular = _kkt_of(q.P, q.A, G, SparseDataMultistageKKT)
  assert irregular.layout.segments == (range(0, 1), range(1, 4), range(4, 5), range(5, 7), range(7, 8))
  assert [irregular.GT.D[r].type.pattern.nnz for r in range(5)] == [6, 6, 7, 6, 6]

  G = sparse.lil_array(q.G)
  G[start, [start + 7, start + 8]] = 1.0
  assert _kkt_of(q.P, q.A, G).layout.segments == (range(0, 1), range(1, 4), range(4, 5), range(5, 7), range(7, 8))
  coupled = _kkt_of(q.P, q.A, G, SparseDataMultistageKKT)
  assert coupled.layout.segments == (range(0, 1), range(1, 4), range(4, 5), range(5, 6), range(6, 7), range(7, 8))
  assert [coupled.GT.D[r].type.pattern.nnz for r in range(6)] == [6, 6, 6, 6, 6, 6]


def test_an_indefinite_matrix_fails_to_factor():
  qp = mpc_qp(5, 4, 2, 2, seed=0)
  patterns = _patterns(qp.P, qp.A, qp.G)
  pU, pA, pG = patterns
  n, m = pU.shape[0], pG.shape[1]
  x_reg = np.ones(n)
  x_reg[n // 2] = -1e3

  @sc.function("multistage_indefinite")
  def factor(x_reg: Annotated[sc.VectorXd, n]):
    data = _data(patterns, tuple(sc.const(np.ones(p.nnz)) for p in patterns))
    return MultistageKKT(data).update_scalings_and_factor(data, sc.const(1.0), x_reg, sc.const(np.ones(m)))

  assert not bool(factor(x_reg))


def _qp_dict(qp):
  return {key: value for key, value in qp._asdict().items() if value is not None}


def _one_sided(qp) -> dict[str, Any]:
  """``h_l <= G x <= h_u`` as ``[G; -G] x <= [h_u; -h_l]``, without ``h_l``: the standard form of QOCO."""
  both = {"G": sparse.vstack([qp.G, -qp.G], format="csc"), "h_u": np.concatenate([qp.h_u, -qp.h_l])}
  return {key: value for key, value in (_qp_dict(qp) | both).items() if key != "h_l"}


def _partly_one_sided(qp):
  """The problem with every third lower bound infinite, and the upper bound of every third row after those."""
  h_l, h_u = qp.h_l.copy(), qp.h_u.copy()
  h_l[::3], h_u[1::3] = -np.inf, np.inf
  return _qp_dict(qp) | {"h_l": h_l, "h_u": h_u}


PROBLEMS = {
  "chain_mass_2_15": lambda: dict(chain_mass.ChainMassScenarioProblem(M=2, Ns=1, N=15).matrices),
  "chain_mass_3_15": lambda: dict(chain_mass.ChainMassScenarioProblem(M=3, Ns=1, N=15).matrices),
  "chain_mass_2_40": lambda: dict(chain_mass.ChainMassScenarioProblem(M=2, Ns=1, N=40).matrices),
  "mpc_arrow": lambda: _qp_dict(mpc_qp(10, 4, 2, 3, seed=0)),
  "mpc_no_inequalities": lambda: {k: v for k, v in _qp_dict(mpc_qp(10, 4, 2, 0, seed=1)).items() if k not in ("G", "h_l", "h_u")},
  "banded_no_equalities": lambda: {k: v for k, v in _qp_dict(banded_qp(40, 3, 0.3, 2, seed=0)).items() if k not in ("A", "b")},
  "oscillating_masses_20": lambda: _qp_dict(oscillating_masses(20)),
  "oscillating_masses_76": lambda: _qp_dict(oscillating_masses(76)),
  "one_sided_masses": lambda: _one_sided(oscillating_masses(6)),
  "partly_one_sided_masses": lambda: _partly_one_sided(oscillating_masses(6)),
}


def _cases(names):
  marks = {"chain_mass_2_15": (), "chain_mass_2_40": pytest.mark.nightly, "oscillating_masses_76": pytest.mark.nightly}
  return [pytest.param(name, marks=marks.get(name, pytest.mark.slow)) for name in names]


@pytest.mark.parametrize("backend", [piqp_scaly.SPARSE, MULTISTAGE_DENSE_BLOCKS], ids=lambda backend: backend.name)
@pytest.mark.parametrize("name", ["one_sided_masses", "partly_one_sided_masses"])
def test_inequality_sides_are_sized_by_their_finite_bounds(name, backend):
  """The main loop carries one entry per finite bound of each side, and a side with none is not an input of ``solve``."""
  problem = PROBLEMS[name]()
  solve = as_concrete(build_solver(problem, Settings(), backend).solve)
  (iteration,) = {callee for node in topo(solve.outputs) for callee in callees_of(node) if callee.name == "iteration"}
  carried = {key: value.type.shape for key, value in zip(iteration.input_names, iteration.inputs, strict=True)}
  inputs = {key: value.type.shape for key, value in zip(solve.input_names, solve.inputs, strict=True)}
  outputs = {key: value.type.shape for key, value in zip(solve.output_names, solve.outputs, strict=True)}

  m = problem["G"].shape[0]
  for side in ("l", "u"):
    finite = int(np.isfinite(problem.get(f"h_{side}", np.full(m, np.inf))).sum())
    assert inputs.get(f"problem__h_{side}") == ((finite,) if finite else None)
    sizes = {key: shape for key, shape in carried.items() if key.endswith((f"_z_{side}", f"_s_{side}", f"_z_{side}_inv"))}
    assert set(sizes.values()) == {(finite,)}
    assert outputs[f"result_z_{side}"] == outputs[f"result_s_{side}"] == ((m,) if finite else (0,))


# the generated multistage backends, each checked against PIQP's sparse_multistage
BACKENDS = {"dense_blocks": MULTISTAGE_DENSE_BLOCKS, "sparse_data": MULTISTAGE_DENSE_BLOCKS_SPARSE_DATA}


@pytest.mark.solver("piqp")
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("name", _cases(name for name in PROBLEMS if name != "partly_one_sided_masses"))
def test_solve_follows_piqp(name, backend):
  """The status, iterations and solution of PIQP's ``sparse_multistage`` solver, from both generated multistage backends and, once per problem, the plain sparse one."""
  problem, settings = PROBLEMS[name](), Settings(eps_abs=1e-6, eps_rel=1e-6)
  ours = solve(problem, settings, BACKENDS[backend], name=f"piqp_{BACKENDS[backend].name}_{name}")
  ref = reference.solve(**problem, settings=settings, kkt_solver=reference.SPARSE_MULTISTAGE)
  assert ours.status == ref.status == Status.SOLVED
  assert ours.info["iter"] == ref.info["iter"]
  assert_same_result(ours.result, ref, rtol=1e-6)
  if backend == "dense_blocks":
    plain = solve(problem, settings, piqp_scaly.SPARSE, name=f"piqp_sparse_{name}")
    assert plain.status == Status.SOLVED
    assert plain.info["iter"] == ref.info["iter"]
    assert_same_result(plain.result, ref, rtol=1e-6)


@pytest.mark.solver("piqp")
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("name", _cases(PROBLEMS))
def test_update_follows_piqp(name, backend):
  """New ``P``, ``A`` and ``c``, then new bounds, against PIQP solving each problem afresh."""
  problem, settings, generated = PROBLEMS[name](), Settings(), BACKENDS[backend]
  ours = solve(problem, settings, generated, name=f"piqp_{generated.name}_update_{name}")
  solve_ref = lambda p: reference.solve(**p, settings=settings, kkt_solver=reference.SPARSE_MULTISTAGE)  # noqa: E731
  ref = solve_ref(problem)
  assert ours.status == ref.status == Status.SOLVED
  assert ours.info["iter"] == ref.info["iter"]
  assert_same_result(ours.result, ref, rtol=1e-6)

  rng = np.random.default_rng(11)
  P = problem["P"].copy()
  P.data *= 1.5
  changed = problem | {"P": P, "c": rng.standard_normal(len(problem["c"]))}
  if "A" in problem:
    # a new A also recomputes AtA
    A = problem["A"].copy()
    A.data *= 1.1
    changed["A"] = A
  ours = update(ours, changed)
  ref = solve_ref(changed)
  assert ours.status == ref.status == Status.SOLVED
  assert ours.info["iter"] == ref.info["iter"]
  assert_same_result(ours.result, ref, rtol=1e-6)
  if "G" not in problem:
    return

  # Only a vector: PIQP reuses the scaling, and so does an update generated for h_u alone.
  wider = changed | {"h_u": changed["h_u"] + 0.5}
  ours = update(ours, wider, build_solver(problem, settings, generated, name=f"piqp_{generated.name}_update_h_u_{name}", update_parts=("h_u",)))
  ref = solve_ref(wider)
  assert ours.status == ref.status
  assert ours.info["iter"] == ref.info["iter"]
  assert_same_result(ours.result, ref, rtol=1e-6)


def test_functions_return_int32_scaly_status():
  check_functions(PROBLEMS["mpc_arrow"](), "OK", MULTISTAGE_DENSE_BLOCKS, "piqp_multistage_dense_blocks")
