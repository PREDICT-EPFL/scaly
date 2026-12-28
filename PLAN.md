# Generated Solvers Experiment Plan

Branch: `ted/generated-solvers` (rebased onto `origin/main` at `3463e601`).
Design reference: [internal/notes/generated_solvers_design_2026_12_28.md](internal/notes/generated_solvers_design_2026_12_28.md).
Clean-room rule: **No EPL-2.0 Fatrop code** (none of the twelve EPL `.hpp`/`.hxx` files, none of PR 698's `nipm_scaly.py` / `nmpc/ipm.h`, none of `generated_solvers_2026_12_28`). All NLP interior-point logic is written from Wächter & Biegler (2006), Vanroye et al. (2023), Fatrop 1.2.0's BSD-2 files, and black-box probes of Fatrop 1.2.0.

## Architecture Overview

Everything except the solver iteration itself is shared under `src/scaly/solvers/generated/`:

- `src/scaly/linalg/analyze.py` — `sc.linalg.analyze(K, *, assume="sym", ordering=None)` returning a reusable `Factorization` with `.factor(K)` and `.solve(..., b)` (both sparse and dense, handling permutation internally).
- `src/scaly/solvers/generated/common.py` — shared loop/branch helpers (`Layout`, `Outlined`, `branch`, `loop`, `fresh_names`), safe norms/extrema, runtime-settings packaging, `SolverStats` assembly.
- `src/scaly/solvers/generated/bounds.py` — shared bound classification: provably equal bounds become equalities at generation; parametric equal bounds stay two-sided inequalities; provably infinite sides are dropped at generation; parametric infinite sides are masked at run time; crossed bounds (`lo > hi`) are caught at run time.
- `src/scaly/solvers/generated/kkt/` — shared linear solvers over `[H + D_x, A^T, G^T; A, -D_e, 0; G, 0, -D_i]`:
  - `dense.py`: dense Cholesky and dense LDL^T
  - `sparse.py`: sparse LDL^T via `sc.linalg.analyze`
  - `block.py` (+ `block_structure.py`, `stage_kernels.py`, `periodic.py`, `arrow.py`): multistage block Cholesky moved from `examples/piqp_scaly/multistage/`, shared by `qp_ipm` and `nlp_ipm`
  - `riccati.py`: stagewise Riccati recursion for `StageLayout` / `DiscreteOCP` (including segmented stage shapes for HoloHover `shot`)
- `src/scaly/solvers/generated/qp_ipm/` — PIQP 0.7.0 proximal IPM (BSD-2 notice preserved), grouped `CStruct` data (`cost`, `eq`, `ineq`, `scaling`), `setup` / partial updates (`update_cost`, `update_eq`, `update_ineq`, `update_vectors`, plus Python expression-level `update`) / `solve`.
- `src/scaly/solvers/generated/nlp_ipm/` — Fatrop 1.2.0 filter IPM with soft & hard restoration (clean-room from WB06 + F23 + Fatrop BSD-2 files), on dense/sparse LDL^T, shared block Cholesky (with `delta=1e-8` + iterative refinement), and Riccati recursion.
- `src/scaly/solvers/generated/nlp_sqp/` — laOPT SQP method from `plugins/scaly-sqp` rewritten in Scaly control flow, calling `qp_ipm` and its partial updates inside the loop.

## Milestones & Status

- [done] **M1: `sc.linalg.analyze` and small language helpers**
  - `sc.linalg.analyze(K, *, assume="sym", ordering=None)` with `.factor` and `.solve` (sparse & dense)
  - `x[index_array]` (1D int/bool NumPy array indexing), `sc.zeros`, `sc.eye`, `sc.clip`, empty-vector `norm_inf`, `IntEnum` preserving `int32` in `Expr.const`/`where`
  - Tests in `tests/linalg/test_analyze.py` and `tests/ir/test_language_helpers.py`; 380 tests + ruff + ty + byte-identical C snapshots passing
- [done] **M2: Shared generated-solver core + `qp_ipm`**
  - Shared `common.py`, `bounds.py`, `kkt/` (dense, sparse, block Cholesky)
  - `qp_ipm` with `setup`, partial updates (`cost`, `eq`, `ineq`, `vectors`), `solve`, runtime tolerances + `max_iter` under compiled cap, tiny-cost normalization (`tiny_cost_threshold=1e-3`, exact no-op for normal QPs), runtime parametric bound masks and crossed-bound detection
  - Hooked into `sc.solver(problem, "qp_ipm", options=...)`, refusing derivatives through a solve (`CustomRules.refuse_derivative`), populating `SolverStats`
  - Moved algorithm out of `examples/piqp_scaly/` (leaving `dense_example.py`, `reference.py`, `benchmark_problems.py`, thin `__init__.py` shim), updated `benchmarks/problems/oscillating_masses.py` and existing tests
  - Verified exact PIQP iteration parity on `small_qp`, `masses10`, `masses40`, `oscillating_masses`, `scaled_cost`, `wrong_ok`, partial updates (`preconditioner_reuse_on_update=True`), and 98 tests + ruff + ty + smoke + byte-identical C snapshots passing
- [done] **M3: `nlp_ipm` (Fatrop's algorithm with restoration, clean-room)**
  - Phase 3a: Clean-room WB06 + F23 + Fatrop BSD-2 filter IPM with monotone barrier update, inertia correction, SOC, soft restoration, and L1-elastic hard restoration (`src/scaly/solvers/generated/nlp_ipm/`) on dense Cholesky, sparse LDL^T (`sc.linalg.analyze`), and shared multistage block Cholesky (`MultistageKKT` + iterative refinement)
  - Phase 3b: General stagewise Riccati recursion (`src/scaly/solvers/generated/kkt/riccati.py`) using `sc.scan` over identical stage segments + Woodbury-Cholesky soft dynamics for restoration, supporting both uniform `DiscreteOCP` and varying-shape stages (HoloHover `shot`)
  - Verified on `hs71` (8 iters, exact `17.01401729` across dense/sparse/block), `cartpole20` (12 iters matching Fatrop on sparse/block/riccati, `max|z-zf| <= 1.5e-11`), `cartpole60` (12 iters vs Fatrop 14 on sparse/block/riccati, `max|z-zf| <= 3.3e-10`), `scaled_cost` (`1e-6`/`1`/`1e6` all `< 3e-9`), `wrong_ok` (`opening`/`opening_inf`/`crossed`), hard restoration (infeasible detection + recovery), and HoloHover `shot` (62/62 valid solves `OK` on both `riccati` at 1.19 ms/solve and `block` at 1.65 ms/solve; exact 19==19 iters at `tol=1e-8`, `max|xr-xf|=2.58e-6`)
  - Fixed `test_determinism` (`itertools.count` removed from `common.py`) and `test_public_api` (`oscillating_masses.py`)
  - 43 tests + ruff + ty + byte-identical C snapshots passing
- [in_progress] **M4: `nlp_sqp` (laOPT SQP in Scaly with `qp_ipm` inside)** (completed by `claude-opus-5-6` at `0ba480ed`; integrating next)
  - Modified LDL^T / normal-space convexification in Scaly
  - SQP loop with `qp_ipm` setup + partial updates, filter and L1-merit/watchdog globalization
  - Verify against `scaly-sqp` on `hs71`, `cartpole20`, `cartpole60`, `scaled_cost`, `wrong_ok`
- [pending] **M5: Multi-function C module (if available), benchmarks, cross-reviews, full checks**
  - Rebase onto multi-function C module branch if ready and export `setup`/updates/`solve` in one C module
  - Benchmark cases in `benchmarks/problems/` + smoke test + indicative timings
  - Cross-review (Opus / Fable / Astra), update `pytest_nodeids.txt`, run full suite + lint + ty + docs build

## Decisions Taken (Reversible)

1. **`sc.linalg.analyze` signature**: `sc.linalg.analyze(K, *, assume="sym", ordering=None) -> Factorization` where `assume` is `"sym"` (LDL^T) or `"pos"` (Cholesky), accepting sparse `Expr`, SciPy sparse, `CanonicalPattern`, or dense `Expr`/`TensorType`. Sparse defaults to `ordering="amd"` and stores `L^T` internally (avoiding transpose copy); `.solve` accepts 1D or 2D dense RHS and handles permutation internally. Alternative: sparse-only LDL-only `analyze(K)`. Chosen design is strictly more general and shares the exact same API across dense and sparse callers.
2. **Runtime settings vs compiled cap**: Tolerances and `max_iter` are passed as a runtime `float64` settings vector under a compile-time `max_iter_cap` (default `max(max_iter, 250)` for QP, `max(max_iter, 500)` for NLP, `max(max_iter, 100)` for SQP). All algorithmic flags remain compile-time constants.
3. **Python update exposure (`sc.solver` for `qp_ipm`)**: Provide BOTH explicit methods (`s.setup(params)`, `s.update(params, parts=...)`, `s.update_cost(params)`, `s.update_eq(params)`, `s.update_ineq(params)`, `s.update_vectors(params)`, `s.solve(warm=...)`) AND automatic incremental updates in `s(params)` using parameter-dependency tracking (`_depends_on`). Rescaling policy follows `preconditioner_reuse_on_update` (False by default to match PIQP; True reuses scaling across matrix updates until `setup` is called again).
4. **Generated solver registration**: Keep a lightweight dict registry in `scaly.solvers.generated` that `sc.solver` checks alongside entry-point plugins, so third-party registration via an entry point can be added trivially later without changing callers.
5. **No EPL code**: Every component of `nlp_ipm` is implemented purely from WB06, F23, Fatrop's BSD-2 files (preserving BSD-2 notices), and black-box Fatrop runs.
