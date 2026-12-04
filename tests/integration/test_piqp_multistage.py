"""The arrow structure of ``examples/piqp_multistage`` is PIQP 0.7.0's, and the factor of ``Psi`` stays inside it."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


def _load(name: str):
  spec = importlib.util.spec_from_file_location(name, EXAMPLES / name / "__init__.py", submodule_search_locations=[str(EXAMPLES / name)])
  assert spec is not None and spec.loader is not None
  if name not in sys.modules:
    sys.modules[name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sys.modules[name])
  return sys.modules[name]


_load("piqp_sparse")
_load("piqp_dense")
piqp_multistage = _load("piqp_multistage")
problems = importlib.import_module("piqp_multistage.problems")
mpc_qp, banded_qp = problems.mpc_qp, problems.banded_qp
Structure = importlib.import_module("piqp_sparse.data").Structure


def _kkt(qp):
  return piqp_multistage.MultistageKKT.from_matrices(qp.P, qp.A, qp.G)


# PIQP's MultistageKKT::block_info for these problems, printed by
# internal/notes/piqp_multistage_arrow_2026-11-26/block_info.cpp
PIQP_BLOCK_INFO = {
  (mpc_qp, 5, 3, 2, 0, 0): [(0, 5, 3), (5, 5, 3), (10, 5, 3), (15, 5, 3), (20, 8, 0), (28, 0, 0)],
  (mpc_qp, 8, 4, 2, 2, 1): [(0, 6, 4), (6, 6, 4), (12, 6, 4), (18, 6, 4), (24, 6, 4), (30, 6, 4), (36, 6, 4), (42, 10, 0), (52, 2, 0)],
  (mpc_qp, 10, 2, 1, 0, 3): [
    (0, 3, 2),
    (3, 3, 2),
    (6, 3, 2),
    (9, 3, 2),
    (12, 3, 2),
    (15, 3, 2),
    (18, 3, 2),
    (21, 3, 2),
    (24, 3, 2),
    (27, 5, 0),
    (32, 0, 0),
  ],
  (mpc_qp, 20, 6, 3, 3, 2): [*((9 * k, 9, 6) for k in range(19)), (171, 14, 0), (185, 4, 0)],
  # irregular blocks, which reach the ratio that closes a block and the rounding of a block's halves
  (banded_qp, 16, 4, 0.3, 2, 3): [(0, 6, 3), (6, 8, 0), (14, 2, 0)],
  (banded_qp, 16, 2, 0.3, 0, 2): [(0, 1, 0), (1, 2, 1), (3, 2, 0), (5, 1, 0), (6, 1, 0), (7, 5, 0), (12, 4, 0), (16, 0, 0)],
}


@pytest.mark.parametrize("problem", PIQP_BLOCK_INFO, ids=lambda key: f"{key[0].__name__}{key[1:]}")
def test_block_info_is_piqps(problem):
  make, *args, seed = problem
  kkt = _kkt(make(*args, seed=seed))
  assert [tuple(b) for b in kkt.block_info] == PIQP_BLOCK_INFO[problem]


def test_factor_stays_inside_the_blocks():
  qp = mpc_qp(horizon=6, nx=4, nu=2, n_global=2, seed=5)
  kkt = _kkt(qp)
  plot = importlib.import_module("piqp_multistage.plot_arrow_structure")
  Psi, L = plot.psi(qp), plot.factor(qp)
  np.testing.assert_allclose((L @ L.T).toarray(), Psi.toarray(), atol=1e-10 * abs(Psi).max())
  mask = kkt.block_mask()
  for matrix in (Psi, L):
    lower = sparse.tril(matrix).tocoo()
    assert mask[lower.row, lower.col].all()
  # the arrow holds the shared parameters, and L fills every coupling block
  assert kkt.arrow_width >= 2
  for block in kkt.blocks:
    if block.kind == "B":
      assert (L.toarray()[block.rows.start : block.rows.stop, block.cols.start : block.cols.stop] != 0).any()


def test_factor_pattern_is_the_generated_ls():
  qp = mpc_qp(horizon=6, nx=4, nu=2, n_global=2, density=0.4, seed=0)
  kkt = _kkt(qp)
  plot = importlib.import_module("piqp_multistage.plot_arrow_structure")
  generated = sparse.tril(plot.factor(qp)).tocoo()
  expected = kkt.factor_pattern.tocoo()
  assert set(zip(generated.row.tolist(), generated.col.tolist(), strict=True)) == set(zip(expected.row.tolist(), expected.col.tolist(), strict=True))


def test_stages_with_one_pattern_change_only_where_the_last_block_merges():
  # dense stage matrices give every stage the same pattern, until the last stage block takes in the terminal state
  kkt = _kkt(mpc_qp(horizon=6, nx=4, nu=2, n_global=2, density=1.0, seed=0))
  assert kkt.changed_stages() == (5,)
  assert [(c.kind, c.previous_shape, c.shape) for c in kkt.stage_changes()] == [("D", (6, 6), (10, 10)), ("B", (4, 6), None), ("E", (2, 6), (2, 10))]


def test_stage_patterns_drawn_at_random_change():
  kkt = _kkt(mpc_qp(horizon=6, nx=4, nu=2, n_global=2, density=0.4, seed=0))
  assert kkt.changed_stages() == (3, 4, 5)
  assert [(c.stage, c.kind) for c in kkt.stage_changes() if c.stage < 5] == [(3, "B"), (4, "B")]


def test_one_entry_missing_from_a_stage_flags_it_and_the_next():
  kkt = _kkt(mpc_qp(horizon=6, nx=4, nu=2, n_global=2, density=1.0, seed=0))
  start = kkt.block_info[2].start
  L = kkt.factor_pattern.tolil()
  L[start + 3, start + 1] = False
  kkt.__dict__["factor_pattern"] = sparse.csc_array(L)
  changes = [(c.stage, c.kind, c.added, c.removed) for c in kkt.stage_changes() if c.stage < 5]
  assert changes == [(2, "D", (), ((3, 1),)), (3, "D", ((3, 1),), ())]


# The same analysis for piqp_dense: the problem comes as dense matrices, and Psi is factored whole.
DENSE_PROBLEMS = {
  "stages_alike": lambda: mpc_qp(horizon=6, nx=4, nu=2, n_global=2, density=1.0, seed=0),
  "stages_random": lambda: mpc_qp(horizon=6, nx=4, nu=2, n_global=2, density=0.4, seed=0),
  "banded": lambda: banded_qp(16, 2, 0.3, 0, seed=2),
}


@pytest.mark.parametrize("key", DENSE_PROBLEMS)
def test_dense_matrices_give_the_same_structure(key):
  """Dense matrices give ``Psi`` the pattern of their nonzero entries, and so the blocks of the same problem given sparse."""
  qp = DENSE_PROBLEMS[key]()
  dense = _kkt(qp._replace(P=qp.P.toarray(), A=qp.A.toarray(), G=qp.G.toarray()))
  assert dense.block_info == _kkt(qp).block_info


@pytest.mark.parametrize("key", DENSE_PROBLEMS)
def test_dense_factor_changes_where_the_symbolic_pattern_does(key):
  """``piqp_dense``'s factor of ``Psi`` is nonzero exactly on the symbolic pattern of ``L``, so its stages change where the pattern's do."""
  qp = DENSE_PROBLEMS[key]()
  kkt = _kkt(qp)
  plot = importlib.import_module("piqp_multistage.plot_arrow_structure")
  L, Psi = plot.dense_factor(qp), plot.psi(qp).toarray()
  np.testing.assert_allclose(L @ L.T, Psi, atol=1e-10 * abs(Psi).max())
  np.testing.assert_array_equal(np.tril(L) != 0, kkt.factor_pattern.toarray())
  assert kkt.stage_changes(L) == kkt.stage_changes()
  assert kkt.changed_stages(L) == {"stages_alike": (5,), "stages_random": (3, 4, 5), "banded": (1, 2, 3, 5, 6)}[key]


# piqp_dense with Psi factored by stages, on the chain-mass scenario problem of examples/case_studies.
_chain_spec = importlib.util.spec_from_file_location("chain_mass_scenario_problem", EXAMPLES / "case_studies" / "chain_mass_scenario" / "problem.py")
assert _chain_spec is not None and _chain_spec.loader is not None
chain_mass = sys.modules.setdefault("chain_mass_scenario_problem", importlib.util.module_from_spec(_chain_spec))
if not hasattr(chain_mass, "ChainMassScenarioProblem"):
  _chain_spec.loader.exec_module(chain_mass)


def _dense_matrices(problem):
  return {k: v.toarray() if hasattr(v, "toarray") else v for k, v in problem.matrices.items()}


def _backend_inputs(problem, backend):
  """The problem as the backend takes it: sparse matrices, or dense arrays."""
  return dict(problem.matrices) if backend == "sparse" else _dense_matrices(problem)


BACKENDS = ("sparse", "dense")


def test_the_analysis_is_the_same_for_both_backends():
  """Dense matrices and the sparse structure give one ``Psi`` pattern, so the same blocks, changes, kernels and stage layout."""
  backends = importlib.import_module("piqp_multistage.backends")
  stages = importlib.import_module("piqp_multistage.stages")
  problem = chain_mass.ChainMassScenarioProblem(M=2, Ns=1, N=15)
  sparse_m, dense_m = _backend_inputs(problem, "sparse"), _backend_inputs(problem, "dense")
  from_sparse = piqp_multistage.MultistageKKT.from_matrices(sparse_m["P"], sparse_m["A"], sparse_m["G"])
  from_dense = piqp_multistage.MultistageKKT.from_matrices(dense_m["P"], dense_m["A"], dense_m["G"])
  assert from_sparse.pattern is from_dense.pattern
  assert from_sparse.block_info == from_dense.block_info
  assert from_sparse.stage_changes() == from_dense.stage_changes()
  assert from_sparse.stage_kernels() == from_dense.stage_kernels()
  # 13 stages of (x_i, u_i), the last stage with the terminal state, and (x_0, u_0) in the arrow;
  # the first stage couples to 4 rows of the next and is read with the 5 of the others
  layout = stages.StageLayout(n=79, R=13, d=5, o=5, t=9, a=5)
  assert stages.StageLayout.of(from_sparse) == layout
  assert backends.structure_of(dense_m["P"], dense_m["A"], dense_m["G"]).layout == layout
  assert backends.SparseMultistageKKT(Structure.from_matrices(sparse_m["P"], sparse_m["A"], sparse_m["G"])[0]).layout == layout
  # each scenario ends with its own last stage, which this layout takes only once, at the end
  m = _dense_matrices(chain_mass.ChainMassScenarioProblem(M=2, Ns=2, N=15))
  with pytest.raises(ValueError, match="the regular stages must all have one size"):
    backends.structure_of(m["P"], m["A"], m["G"])


def test_every_stored_entry_of_psi_has_a_block():
  """``piqp_sparse``'s values scatter into the blocks one to one, and an entry outside them is refused."""
  backends = importlib.import_module("piqp_multistage.backends")
  stages = importlib.import_module("piqp_multistage.stages")
  m = chain_mass.ChainMassScenarioProblem(M=2, Ns=1, N=15).matrices
  kkt = backends.SparseMultistageKKT(Structure.from_matrices(m["P"], m["A"], m["G"])[0])
  rows, cols = np.asarray(kkt.pattern.rows), np.asarray(kkt.pattern.cols)
  slots = backends.block_slots(kkt.layout, rows, cols)
  assert len(set(slots.tolist())) == len(slots)
  total = sum(int(np.prod(shape)) for shape in stages.block_shapes(kkt.layout).values())
  assert slots.min() >= 0 and slots.max() < total
  # stage 0 coupled to stage 2 is in no block
  with pytest.raises(ValueError, match=r"Psi's entry \(10, 0\) is outside the stage blocks"):
    backends.block_slots(kkt.layout, np.append(rows, 0), np.append(cols, 10))


def _factor_and_solve(backend, problem, rhs):
  """``Psi``'s factor by stages and ``Psi^-1 rhs``, from the backend's assembly of ``Psi`` with ``delta`` and ``z_reg`` at one."""
  import scaly as sc

  backends = importlib.import_module("piqp_multistage.backends")
  plot = importlib.import_module("piqp_multistage.plot_arrow_structure")
  qp = problems.QP(**problem.matrices)
  reg = plot.x_reg(qp)
  const = lambda value, size: sc.const(np.full(size, value))  # noqa: E731
  if backend == "sparse":
    data_module = importlib.import_module("piqp_sparse.data")
    s, P, A, G = Structure.from_matrices(qp.P, qp.A, qp.G)
    kkt = backends.SparseMultistageKKT(s)
    types = tuple(sc.TensorType((size,), sc.dtypes.float64) for size in (s.P.nnz, s.A.nnz, s.G.nnz))
  else:
    data_module = importlib.import_module("piqp_dense.data")
    P, A, G = (M.toarray() for M in (qp.P, qp.A, qp.G))
    s = backends.structure_of(P, A, G)
    kkt = backends.DenseMultistageKKT(s)
    types = (sc.TensorType((s.n, s.n), sc.dtypes.float64), sc.TensorType((s.p, s.n), sc.dtypes.float64), sc.TensorType((s.m, s.n), sc.dtypes.float64))

  @sc.function(sc.arg("P", types[0]), sc.arg("A", types[1]), sc.arg("G", types[2]), sc.arg("rhs", (s.n,)), name=f"test_stage_factorization_{backend}")
  def factor_and_solve(P, A, G, rhs):
    n, p, m = s.n, s.p, s.m
    data = data_module.make_data(s, P, const(0.0, n), A, const(0.0, p), G, const(-1.0, m), const(1.0, m), const(-1e30, n), const(1e30, n))
    factor = kkt.update_scalings_and_factor(data, kkt.init_AtA(data), sc.const(1.0), const(reg, n), const(1.0, m))
    return kkt.solve_ldlt_in_place(factor, rhs), factor.ok, factor.L_run, factor.L_tail, factor.L_corner

  return (*factor_and_solve(P, A, G, rhs), kkt.layout)


@pytest.mark.parametrize("backend", BACKENDS)
def test_stage_factorization_solves_psi(backend):
  """The factor and solve by stages against NumPy on the same ``Psi``, and the stage blocks of ``L`` against the dense factor's."""
  plot = importlib.import_module("piqp_multistage.plot_arrow_structure")
  problem = chain_mass.ChainMassScenarioProblem(M=2, Ns=1, N=15)
  qp = problems.QP(**problem.matrices)
  rhs = np.random.default_rng(1).standard_normal(qp.P.shape[0])
  x, ok, L_run, L_tail, L_corner, g = _factor_and_solve(backend, problem, rhs)
  Psi, L = plot.psi(qp).toarray(), plot.dense_factor(qp)
  assert bool(ok)
  expected = np.linalg.solve(Psi, rhs)
  np.testing.assert_allclose(x, expected, rtol=0, atol=1e-12 * np.abs(expected).max())
  for i in range(g.R):
    np.testing.assert_allclose(np.asarray(L_run)[i], L[i * g.d : (i + 1) * g.d, i * g.d : (i + 1) * g.d], atol=1e-13)
  np.testing.assert_allclose(L_tail, L[g.tail : g.arrow, g.tail : g.arrow], atol=1e-13)
  np.testing.assert_allclose(L_corner, L[g.arrow :, g.arrow :], atol=1e-13)


@pytest.mark.solver("piqp")
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(("M", "N"), [(2, 15), (3, 15), (2, 40)])
def test_stage_factorization_follows_piqp(backend, M, N):
  """Each solver with the stage factorization takes the decisions of PIQP's solver of its kind: its status, iterations and solution."""
  backends = importlib.import_module("piqp_multistage.backends")
  base = importlib.import_module(f"piqp_{backend}")
  reference = importlib.import_module(f"piqp_{backend}.reference")
  settings = base.Settings(eps_abs=1e-6, eps_rel=1e-6)
  m = _backend_inputs(chain_mass.ChainMassScenarioProblem(M=M, Ns=1, N=N), backend)
  solver = (backends.SparseMultistageSolver if backend == "sparse" else backends.DenseMultistageSolver)(settings)
  solver.setup(**m)
  status = solver.solve()
  ref = reference.solve(**m, settings=settings)
  assert status == ref.status == base.Status.SOLVED
  assert solver.result.info.iter == ref.info["iter"]
  np.testing.assert_allclose(solver.result.x, ref.variables["x"], rtol=0, atol=1e-8)


@pytest.mark.default_lowering("counts named stage procedures, and Range IR writes carried bodies inline; #562 revisits it")
@pytest.mark.parametrize("backend", BACKENDS)
def test_stage_code_is_the_same_at_every_horizon(backend, tmp_path):
  """The generated C defines the same stage functions at horizons 15 and 40, one body for each loop over the stages."""
  import re

  from scaly.codegen import write_module

  backends = importlib.import_module("piqp_multistage.backends")
  settings = importlib.import_module("piqp_sparse").Settings(eps_abs=1e-6, eps_rel=1e-6)
  definitions = {}
  for N in (15, 40):
    m = _backend_inputs(chain_mass.ChainMassScenarioProblem(M=2, Ns=1, N=N), backend)
    _, solve, _ = backends.build_solver(m["P"], m["A"], m["G"], settings, backend=backend, name=f"chain_mass_{backend}_N{N}")
    write_module(solve, tmp_path)
    text = (tmp_path / f"chain_mass_{backend}_N{N}_solve.c").read_text()
    definitions[N] = sorted(re.findall(r"^static inline void (ms_[a-z]+_(?:D|B|E|corner|stage))_\w*_raw\(", text, flags=re.MULTILINE))
    assert re.search(rf"< {N - 2}; \+\+i_loop\w*\)", text), "the regular stages run in a loop"
  # one body per loop over the stages; the regular stages' kernels may be written into it
  assert definitions[15] == definitions[40]
  assert all(definitions[15].count(f"ms_{loop}_stage") == 1 for loop in ("factor", "forward", "backward"))


# Which flagged stages fit another stage's kernel with zeros: stage_kernels.


def _stage_kernels(P, A, G):
  return piqp_multistage.MultistageKKT.from_matrices(P, A, G).stage_kernels()


def test_chain_mass_stages_share_kernels_once_the_first_b_is_padded():
  """The kernels found by hand for the chain-mass problem: ``B_0`` stores one row fewer, which it passes as zeros."""
  m = chain_mass.ChainMassScenarioProblem(M=2, Ns=1, N=15).matrices
  kernels = _stage_kernels(m["P"], m["A"], m["G"])
  assert [(k.shape, k.stages) for k in kernels.D] == [((5, 5), tuple(range(13))), ((9, 9), (13,))]
  assert [(k.shape, k.stages) for k in kernels.E] == [((5, 5), tuple(range(13))), ((5, 9), (13,))]
  ((B, padded),) = [(k, k.padded) for k in kernels.B]
  assert (B.shape, B.stages) == ((5, 5), tuple(range(13)))
  assert list(padded) == [0] and all(row == 4 for row, _ in padded[0])
  assert [(r.first, r.last, r.D, r.B, r.E) for r in kernels.runs] == [(0, 12, 0, 0, 0), (13, 13, 1, None, 1)]


def test_scenarios_run_the_same_kernels():
  """Every scenario of the chain-mass problem has the stages of the first, so the runs repeat with the same kernels."""
  m = chain_mass.ChainMassScenarioProblem(M=3, Ns=2, N=5).matrices
  kernels = _stage_kernels(m["P"], m["A"], m["G"])
  assert [(r.first, r.last, r.D, r.B, r.E) for r in kernels.runs] == [(0, 2, 0, 0, 0), (3, 3, 1, None, 1), (4, 6, 0, 0, 0), (7, 7, 1, None, 1)]
  assert set(kernels.B[0].padded) == {0, 4}


def test_patterns_that_do_not_contain_each_other_keep_their_kernels():
  """Random stage patterns: the ``B`` of stages 3 and 4 each store an entry the others lack, so neither fits another's kernel."""
  qp = mpc_qp(horizon=6, nx=4, nu=2, n_global=2, density=0.4, seed=0)
  kernels = _stage_kernels(qp.P, qp.A, qp.G)
  assert [k.stages for k in kernels.B] == [(0, 1, 2), (3,), (4,)]
  assert [(r.first, r.last) for r in kernels.runs] == [(0, 2), (3, 3), (4, 4), (5, 5)]


@pytest.mark.parametrize("problem", PIQP_BLOCK_INFO, ids=lambda key: f"{key[0].__name__}{key[1:]}")
def test_every_stage_fits_its_kernel(problem):
  """Each stage's block is its kernel's pattern with the ``padded`` entries left out; ``D`` and ``E`` keep their shape, ``B`` gains rows only of the next block."""
  make, *args, seed = problem
  kkt = _kkt(make(*args, seed=seed))
  kernels, patterns = kkt.stage_kernels(), kkt.stage_patterns()
  for kind in ("D", "B", "E"):
    assigned = [stage for kernel in getattr(kernels, kind) for stage in kernel.stages]
    assert sorted(assigned) == [i for i, stage in enumerate(patterns) if kind in stage]
    for kernel in getattr(kernels, kind):
      for i in kernel.stages:
        (rows, cols), entries = patterns[i][kind]
        assert entries <= kernel.entries and set(kernel.padded.get(i, ())) == kernel.entries - entries
        if kind == "B":
          assert cols == kernel.shape[1] and rows <= kernel.shape[0] <= kkt.block_info[i + 1].diag_size
        else:
          assert (rows, cols) == kernel.shape
