# Generated Solvers Experiment Plan

> Note: This file is the overnight experiment log kept at the worktree root for handoff; remove or move it before merging to `main`.

Branch: `ted/generated-solvers` (rebased onto `ted/multi-function-module`, PR #769, which provides multi-function C module export).
Design reference: [internal/notes/generated_solvers_design_2026_12_28.md](internal/notes/generated_solvers_design_2026_12_28.md).
Clean-room rule: **No EPL-2.0 Fatrop code** (none of the twelve EPL `.hpp`/`.hxx` files, none of PR 698's `nipm_scaly.py` / `nmpc/ipm.h`, none of `generated_solvers_2026_12_28`). All NLP interior-point logic is written from Wächter & Biegler (2006), Vanroye et al. (2023), Fatrop 1.2.0's BSD-2 files, and black-box probes of Fatrop 1.2.0. Full third-party BSD-2-Clause notices are carried in `THIRD_PARTY_LICENSES.md` and packaged via `pyproject.toml`.

## Architecture Overview

Everything except the solver iteration itself is shared under `src/scaly/solvers/generated/`:

- `src/scaly/linalg/analyze.py` — `sc.linalg.analyze(K, *, assume="sym", ordering=None)` returning a reusable `Factorization` with `.factor(K)` and `.solve(..., b)` (both sparse and dense, including `0x0`, handling permutation internally).
- `src/scaly/solvers/generated/common.py` — shared loop/branch helpers (`Layout`, `Outlined`, `branch`, `loop`, `fresh_names`), safe norms/extrema, runtime-settings packaging, `SolverStats` assembly.
- `src/scaly/solvers/generated/bounds.py` — shared bound classification: entry-by-entry provably equal bounds become equalities at generation; parametric equal bounds stay two-sided inequalities; provably infinite sides are dropped at generation; parametric infinite sides are masked at run time; crossed bounds (`lo > hi`) and `NaN` bounds are caught at run time (including promoted equal rows).
- `src/scaly/solvers/generated/kkt/` — shared linear solvers over `[H + D_x, A^T, G^T; A, -D_e, 0; G, 0, -D_i]`:
  - `dense.py`: dense Cholesky and dense LDL^T
  - `sparse.py`: sparse LDL^T via `sc.linalg.analyze`
  - `block.py` (+ `block_structure.py`, `stage_kernels.py`, `periodic.py`, `arrow.py`): multistage block Cholesky moved from `examples/piqp_scaly/multistage/`, shared by `qp_ipm` and `nlp_ipm`
  - `riccati.py`: stagewise Riccati recursion for `StageLayout` / `DiscreteOCP` (using `sc.scan` over identical stage segments, including varying-shape stages such as HoloHover `shot`, and Woodbury-Cholesky soft dynamics for restoration)
- `src/scaly/solvers/generated/qp_ipm/` — PIQP 0.7.0 proximal IPM (BSD-2), grouped `CStruct` data (`cost`, `eq`, `ineq`, `scaling`), `setup` / partial updates (`update_cost`, `update_eq`, `update_ineq`, `update_vectors`) / `solve`, and `export_functions()` for multi-function C module export via `write_module`.
- `src/scaly/solvers/generated/nlp_ipm/` — Fatrop 1.2.0 filter IPM with soft & hard restoration (clean-room from WB06 + F23 + Fatrop BSD-2 files), on dense Cholesky, sparse LDL^T, shared block Cholesky (with `delta=1e-8` + iterative refinement), and Riccati recursion.
- `src/scaly/solvers/generated/nlp_sqp/` — laOPT SQP method from `plugins/scaly-sqp` rewritten in Scaly control flow, calling `qp_ipm` and its partial updates inside the loop, with `sc.linalg.sparse.positive_shift` for normal-space convexification.

## Milestones & Status

- [done] **M1: `sc.linalg.analyze` and small language helpers**
  - `sc.linalg.analyze(K, *, assume="sym", ordering=None)` with `.factor` and `.solve` (sparse & dense, including `0x0`)
  - `x[index_array]` (1D int/bool NumPy array indexing matching NumPy's mixed int/slice/array axis-placement rule), `sc.zeros`, `sc.eye`, `sc.clip`, empty-vector `norm_inf`, `IntEnum` preserving `int32` in `Expr.const`/`where`
  - Tests in `tests/linalg/test_analyze.py` and `tests/ir/test_language_helpers.py`
- [done] **M2: Shared generated-solver core + `qp_ipm`**
  - Shared `common.py`, `bounds.py`, `kkt/` (dense, sparse, block Cholesky)
  - `qp_ipm` with `setup`, partial updates (`cost`, `eq`, `ineq`, `vectors`), `solve`, runtime tolerances + `max_iter` under compiled cap, history-independent tiny-cost normalization (`tiny_cost_threshold=1e-3`), runtime parametric bound masks, crossed/NaN bound detection, and `inf_norm` box-bound residual fix (fixing an upstream PIQP 0.7.0 `std::abs` omission)
  - Hooked into `sc.solver(problem, "qp_ipm", options=...)`, refusing derivatives through a solve (`CustomRules.refuse_derivative`), populating `SolverStats`
  - Moved algorithm out of `examples/piqp_scaly/` (leaving `dense_example.py`, `reference.py`, `benchmark_problems.py`, thin `__init__.py` shim), updated `benchmarks/problems/oscillating_masses.py` and existing integration tests
  - Tests in `tests/solvers/test_qp_ipm.py` and `tests/integration/test_piqp_{dense,sparse,multistage}.py`
- [done] **M3: `nlp_ipm` (Fatrop's algorithm with restoration, clean-room)**
  - Clean-room WB06 + F23 + Fatrop BSD-2 filter IPM with monotone barrier update, inertia correction, SOC, soft restoration, and L1-elastic hard restoration (`src/scaly/solvers/generated/nlp_ipm/`) on dense Cholesky, sparse LDL^T (`sc.linalg.analyze`), shared multistage block Cholesky (`MultistageKKT` + iterative refinement), and general stagewise Riccati recursion (`RiccatiAugmentedKKT`)
  - Handles fixed variables / parametric equal bounds via symmetric `1e-9` barrier relaxation, nested parameter tuples, `ACCEPTABLE` status, nonfinite objectives/bounds, and compiled `max_iter_cap`
  - Tests in `tests/solvers/test_nlp_ipm.py`
- [done] **M4: `nlp_sqp` (laOPT SQP in Scaly with `qp_ipm` inside)**
  - Modified LDL^T (`src/scaly/linalg/sparse.py:positive_shift`) + normal-space convexification in Scaly
  - SQP loop calling `qp_ipm` setup + partial updates, filter and L1-merit/watchdog globalization
  - Tests in `tests/solvers/test_nlp_sqp.py` and `tests/linalg/test_sparse.py`
- [done] **M5: Multi-function C module export, benchmarks, cross-reviews, and full checks**
  - Rebased onto `ted/multi-function-module` and exported `qp_ipm`'s `setup`, part-wise updates, and `solve` into one C module (`qp.h`/`qp.c`) via `write_module(solver.export_functions(), out_dir, name=...)`, verified end-to-end by compiling and running `setup -> solve -> update_cost -> solve` in C against Python
  - Added `benchmarks/problems/cart_pole.py` (`cart_pole/solve/{scaly_nlp_ipm_block,scaly_nlp_ipm_riccati,scaly_nlp_sqp_multistage,fatrop,sqp}`) and fixed standalone harness rpath (`cell.py`) and JSON output file (`gbench.py`)
  - Independent reviews by Astra (correctness/edge-case hunt), Opus (taste/architecture on `analyze`/`qp_ipm`/`nlp_ipm`/`riccati`), and Fable (`nlp_sqp` + `positive_shift`); all must-fix and high-value should-fix items addressed with regression tests
  - Added `THIRD_PARTY_LICENSES.md`, regenerated `tests/baseline/pytest_nodeids.txt`, verified full suite, C snapshots, lint, format, `ty`, docs build, private-names check, and benchmark smoke

## Decisions Taken (Reversible)

1. **`sc.linalg.analyze` signature**: `sc.linalg.analyze(K, *, assume="sym", ordering=None) -> Factorization` where `assume` is `"sym"` (LDL^T) or `"pos"` (Cholesky), accepting sparse `Expr`, SciPy sparse, `CanonicalPattern`, or dense `Expr`/`TensorType`. Sparse defaults to `ordering="amd"` and stores `L^T` internally (avoiding transpose copy); `.solve` accepts 1D or 2D dense RHS and handles permutation internally. Alternative: sparse-only LDL-only `analyze(K)`. Chosen design shares one API across dense and sparse callers.
2. **Runtime settings vs compiled cap**: Tolerances and `max_iter` are passed as a runtime `float64` settings vector under a compile-time cap (`max(max_iter, 250)` for QP, `max(max_iter, 500)` for NLP, `max(max_iter, 100)` for SQP). All algorithmic flags remain compile-time constants.
3. **Python update exposure (`sc.solver` for `qp_ipm`)**: Provide both explicit methods (`setup`, `update_cost`, `update_eq`, `update_ineq`, `update_vectors`, `solve`) and automatic incremental updates in `__call__(params)` using parameter-dependency tracking (`_part_param_deps`). Manual updates invalidate `__call__`'s parameter cache. `export_functions()` feeds directly into `scaly.codegen.write_module(..., name=...)`.
4. **Tiny-cost normalization default**: Enabled by default (`tiny_cost_threshold=1e-3` in `qp_ipm`/`nlp_ipm`, `0.05` in `nlp_sqp`) so `scaled_cost` (`1e-6`) solves to full accuracy without disturbing O(1) problems; configurable to `0.0` to disable. Flagged for Ted to confirm default on/off.
5. **Fixing PIQP 0.7.0's missing `std::abs` on box residuals**: Upstream PIQP 0.7.0 omits `std::abs` on `z_bl`/`z_bu` in `primal_res_nr`, `primal_res_r`, `primal_prox_inf`, and `primal_rel_norm` (`solver.tpp:1192-1234`), which causes false `OK` on negative upper-bound violations (e.g. `min 0.5*x^2` s.t. `x <= -0.001`). `qp_ipm` uses `inf_norm(...)`, fixing the bug while preserving exact iteration counts on all benchmark problems.
6. **Generated solver registration**: Lightweight dict registry in `scaly.solvers.generated` checked alongside entry-point plugins in `sc.solver`, keeping third-party entry-point registration trivial to add later.
7. **No EPL code**: Every component of `nlp_ipm` is implemented from WB06, F23, Fatrop's BSD-2 files, and black-box Fatrop runs.

## Left for Follow-Up (If Merged)

- Controlled benchmark measurements on `la015` (unavailable during this run; only indicative laptop timings from `bestiav2` were collected).
- Slow random fuzzer (`uv run -m tests.fuzz.slice`) for compiler changes in `ir/expr.py` (`_array_getitem`) and `linalg/sparse.py` (`positive_shift`).
- Optional cleanup from reviews: unify the `KKT` and `AugmentedKKT` protocols and share a single NLP oracle wrapper across `nlp_ipm` and `nlp_sqp`; refactor `nlp_ipm/iteration.py` to shrink duplicated bound-elimination blocks and skip Hessian/KKT work on the already-converged final iteration; add a second-order correction / feasibility restoration design for `nlp_sqp` if desired (not in `plugins/scaly-sqp`).
- Remove this `PLAN.md` before merging to `main`.
