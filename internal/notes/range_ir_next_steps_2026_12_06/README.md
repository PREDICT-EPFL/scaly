# Range IR Next Steps: Performance, Compiler Simplification, and Introspection

**Date:** 2026-12-06 (decisions settled 2026-12-07)  
**Baseline revision:** `a1a16c88` on `main` (includes [#582](https://github.com/PREDICT-EPFL/scaly/issues/582), [#583](https://github.com/PREDICT-EPFL/scaly/issues/583), [#589](https://github.com/PREDICT-EPFL/scaly/issues/589), [#590](https://github.com/PREDICT-EPFL/scaly/issues/590), [#591](https://github.com/PREDICT-EPFL/scaly/issues/591); [#531](https://github.com/PREDICT-EPFL/scaly/issues/531) merged in [PR #592](https://github.com/PREDICT-EPFL/scaly/pull/592))  
**Purpose:** Record the benchmark/profiler evidence and settled 2-week plan for landing the Range Intermediate Representation (IR) cutover ([#562](https://github.com/PREDICT-EPFL/scaly/issues/562)), merging the `piqp_scaly` rewrite ([PR #580](https://github.com/PREDICT-EPFL/scaly/pull/580)) when Gonçalo returns on Wednesday, and closing the highest-leverage post-cutover compiler and solver gaps.  
**Study reports & north-star artifacts (tracked here):**
- Performance benchmark study: [perf_study_summary.md](perf_study_summary.md)
- Compiler stage & profiler study: [compiler_profile_stages.md](compiler_profile_stages.md)
- Overnight verification & north-star results: [wave2_timings.md](wave2_timings.md), [chain_north_star/README.md](chain_north_star/README.md), [piqp_dense_report.md](piqp_dense_report.md)

---

## Executive Summary & Settled Decisions (2026-12-07)

1. **Cutover sprint on [#562](https://github.com/PREDICT-EPFL/scaly/issues/562): HOLD only for the 4 cutover blockers + [#588](https://github.com/PREDICT-EPFL/scaly/issues/588), aiming to land before Wednesday.**  
   Range IR passes 100% of correctness checks across all 27 pre-cutover sweep cells, 168 dense/sparse linear-algebra runs, 12 Proximal Interior Point Quadratic Programming (PIQP) solver builds, and 12 TinyMPC runs. It already beats the default lowering decisively on dense Cholesky and LDLᵀ factorizations (2.3–3.8× faster at `n = 32..128`, often zero workspace), multistage sparse PIQP (beating both default and native PIQP 0.7.0), `CVXQP1_M` sparse PIQP (parity with native PIQP and −58% workspace), `chain_jac` (2.8–4.5× faster), forward Jacobians (1.85× faster), and wide-input TinyMPC (`nu = 32`).  
   **However**, on the matched four-lane `la015` sweep at `a1a16c88`, Range IR regresses by more than 5% on **22 of 27 cells** (up to **5.84× slower** on `npmpc_decoder_jac W=64`), and `chain M=9` fails the zero-dense-buffer gate (1.25 MB caller workspace, 3.65 MB C, 134.4 s Clang compile versus 6.49 s default). Overnight prototype testing confirmed that a one-line `constant_predicate` fix ([#593](https://github.com/PREDICT-EPFL/scaly/issues/593)) immediately clears **6 of 14 retested regressions** (including all three `npmpc_decoder` Hessians). Moving [#588](https://github.com/PREDICT-EPFL/scaly/issues/588) ahead of `#562` eliminates `place_invariants`'s quadratic `toposort` hotspot and cleans `schedule.py` while keeping C snapshot regeneration to a single pass at `#562`. The five pre-cutover prerequisites are [#593](https://github.com/PREDICT-EPFL/scaly/issues/593), [#588](https://github.com/PREDICT-EPFL/scaly/issues/588), [#594](https://github.com/PREDICT-EPFL/scaly/issues/594), [#595](https://github.com/PREDICT-EPFL/scaly/issues/595), and [#596](https://github.com/PREDICT-EPFL/scaly/issues/596).

2. **Sequencing verdict on [PR #580](https://github.com/PREDICT-EPFL/scaly/pull/580): merge Wednesday when Gonçalo returns (after [#562](https://github.com/PREDICT-EPFL/scaly/issues/562)).**  
   Gonçalo is out until Wednesday (2026-12-09), so Ted will land `#562` first during Monday–Tuesday. PR `#580` has zero API overlap with `#562` (it only adds `transpose: bool = False` on `sc.linalg.cholesky` / `ldl` and restructures `examples/piqp_scaly/`), and landing `#562` first also lets PR `#580` / [#581](https://github.com/PREDICT-EPFL/scaly/issues/581) rebase onto the single post-cutover compiler before running any formal [#518](https://github.com/PREDICT-EPFL/scaly/issues/518) solver timings.

3. **Compiler compile-time surprise — and [#531](https://github.com/PREDICT-EPFL/scaly/issues/531) merged in [PR #592](https://github.com/PREDICT-EPFL/scaly/pull/592):**  
   The 104.3 s generation time on `CVXQP1_M` and 31.2 s on `YAO` were **not** caused by Range IR: **95.4% (99.5 s)** of `CVXQP1_M` and **81.5% (25.4 s)** of `YAO` were spent in `_normalize_function` -> `_loop_support` ([`src/scaly/ir/support.py:243`](../../../src/scaly/ir/support.py#L243)), feeding 2.47 billion duplicate broadcast coordinates into `np.unique`. [PR #592](https://github.com/PREDICT-EPFL/scaly/pull/592) cuts `CVXQP1_M` generation **11.0×** (104.34 -> **9.48 s** Range IR; 141.58 -> **12.53 s** default) and `YAO` **5.0×** (31.21 -> **6.27 s** Range IR) with byte-identical C and header, and makes `POWELL20` generate in **7.36 s** Range IR (previously out of memory at 6 GiB). With `#531` merged, Range IR lowers sparse QP solvers *faster* than default; the remaining Range IR compile-time bottleneck is quadratic per-store `toposort` traversal on heavily scalarized graphs (`chain M=9`: 78.6 s generation, 133,221 `toposort` calls), addressed by [#588](https://github.com/PREDICT-EPFL/scaly/issues/588) and [#598](https://github.com/PREDICT-EPFL/scaly/issues/598).

4. **Handwritten C north stars (`chain M=9` measured; full PIQP tracked in [#600](https://github.com/PREDICT-EPFL/scaly/issues/600)):**  
   To ground post-cutover optimization in hardware limits rather than incremental comparisons against the old compiler, we built and verified the **`chain M=9` handwritten C north star** overnight on `la015`:
   - **Tier 1 (compiler-reachable, 4-lane Single Instruction Multiple Data (SIMD), 0 B workspace, 4.8 KB C):** **72.2 µs** (**3.55× faster than default's 256.3 µs**, **5.88× faster than Range IR's 424.3 µs**).
   - **Tier 2 (link-local block-sparse ceiling, 6.6 KB C):** **39.3 µs** (**6.52× faster than default**, **10.80× faster than Range IR**).  
   Even default Scaly emits zero 256-bit YMM instructions on `chain M=9`. Building a matching **full PIQP handwritten C north star** ([#600](https://github.com/PREDICT-EPFL/scaly/issues/600): `multistage N=15`/`oscmass` + `YAO` with exact minimal Random Access Memory (RAM), in-place `L^T`, and chunked/supernodal LDLᵀ) will give both maintainers the same speed-of-light runtime ceiling and minimum-RAM floor for `piqp_scaly` and [#576](https://github.com/PREDICT-EPFL/scaly/issues/576).

5. **Settled choices (2-week execution target):**
   - **Initiative 1 (Performance):** **Option 1B** — Two-stage track compressed into two weeks: land [#593](https://github.com/PREDICT-EPFL/scaly/issues/593), [#588](https://github.com/PREDICT-EPFL/scaly/issues/588), [#594](https://github.com/PREDICT-EPFL/scaly/issues/594), [#595](https://github.com/PREDICT-EPFL/scaly/issues/595), [#596](https://github.com/PREDICT-EPFL/scaly/issues/596) -> `#562` Mon–Tue; merge PR `#580` -> `#581` starting Wednesday; build the PIQP north star ([#600](https://github.com/PREDICT-EPFL/scaly/issues/600)) and close the top measured gaps ([#597](https://github.com/PREDICT-EPFL/scaly/issues/597) dense-PIQP loops, [#576](https://github.com/PREDICT-EPFL/scaly/issues/576) workspace, [#584](https://github.com/PREDICT-EPFL/scaly/issues/584) zero-fill, [#492](https://github.com/PREDICT-EPFL/scaly/issues/492) target budgets).
   - **Initiative 2 (Compiler & Introspection):** **Option 2B (without `scaly.viz`)** — Land [#588](https://github.com/PREDICT-EPFL/scaly/issues/588) pre-cutover, then [#598](https://github.com/PREDICT-EPFL/scaly/issues/598) (linear-time `toposort`/read-set fixes, verifier caching, retiring `name_products`/`prepare_scalar` duplication), [#587](https://github.com/PREDICT-EPFL/scaly/issues/587) support-variant deduplication, and [#599](https://github.com/PREDICT-EPFL/scaly/issues/599) (rich `render_range_assembly` + text-first `scaly.inspect`). `scaly.viz` stays untouched and moves to a separate post-0.2 milestone.
   - **TinyMPC example ([#72](https://github.com/PREDICT-EPFL/scaly/issues/72) / [#601](https://github.com/PREDICT-EPFL/scaly/issues/601)):** Land a clean box-constrained QP-MPC port in `examples/tinympc/` matching `piqp_scaly`'s `build_solver` / `Solver` interface to close [#72](https://github.com/PREDICT-EPFL/scaly/issues/72) immediately; second-order cone projections, `safety_filter.py`, `rocket_landing.py`, and 52-instance MCU parity move to [#601](https://github.com/PREDICT-EPFL/scaly/issues/601), with `needs:decision` on [#208](https://github.com/PREDICT-EPFL/scaly/issues/208).

---

## Initiative 1: Performance & Cutover Readiness

### 1a. Where It Stands

All performance numbers below were measured fresh on `la015` (CPU 3, performance governor, boost off, four SIMD lanes, `-march=native -mno-avx512f -fno-math-errno`, matching [`internal/notes/benchmark_protocol.md`](../benchmark_protocol.md)).

**Where Range IR already beats the default lowering (and sometimes native C/C++ libraries):**

- **Dense factorizations and single-Right-Hand-Side (RHS) triangular solves (`n = 32..128`):** Range IR promotes the Crout dot product to four independent accumulators (auto-vectorized to 256-bit AVX2 by GCC) and eliminates intermediate carry copies. At `n = 64` (`-O3`), Cholesky drops from 32.64 to **11.67 µs (0.358×)** with 0 B versus 32 KB workspace (beating single-thread SciPy's 16.11 µs); LDLᵀ drops from 40.18 to **13.01 µs (0.324×)** with 0 B versus 65 KB workspace; `solve_triangular` (1 RHS) drops from 1.24 to **0.52 µs (0.418×)**. At `n = 128` (`-O3`), Cholesky drops from 252.6 to **95.8 µs (0.379×)** and LDLᵀ from 312.5 to **98.8 µs (0.316×)**.
- **Sparse factorizations and solves (`multistage_39` `n = 240`, `YAO` `n = 2002`, `CVXQP1_M` `n = 1000`):** Range IR wins by **5–33%** on `multistage_39` and `YAO` (e.g., `YAO` LDLᵀ `-O2` 49.76 -> 33.35 µs, `-O3` 35.02 -> 30.34 µs; `multistage_39` symmetric solve 12.94 -> 11.25 µs with 0 B versus 13 KB workspace). On `CVXQP1_M`, Range IR matches runtime (3.07 versus 3.42 ms on `solve_pos -O3`; 3.12 versus 2.99 ms on LDLᵀ `-O3`) while cutting workspace **in half** (2.22 -> 1.11 MB for factor; 1.70 -> 0.59 MB for solve).
- **PIQP Multistage Sparse (`N = 15, 40`):** Range IR beats **both** default lowering **and** vendored native PIQP 0.7.0 `sparse_multistage`:
  - `N = 15`: Range **0.195 ms** versus Native **0.219 ms** versus Default **0.245 ms** (workspace 148 KB versus 229 KB).
  - `N = 40`: Range **0.491 ms** versus Native **0.562 ms** versus Default **0.621 ms** (workspace 418 KB versus 597 KB).
- **PIQP Sparse `CVXQP1_M`:** Range **46.31 ms** matches Native **46.50 ms** and beats Default **50.24 ms**, cutting solve workspace **58%** (7.72 -> 3.22 MB).
- **Forward Jacobian ([#481](https://github.com/PREDICT-EPFL/scaly/issues/481) Example 2, `(12, 13) @ (13, 40)`):** Range **2.90 µs** versus Default **5.37 µs (0.540×)** using a 4×4 register-blocked SIMD panel that writes directly into the Jacobian.
- **Large chain Jacobians & wide TinyMPC:** `chain_jac` improves to **0.359×** at `M = 5` (110.9 -> 39.8 µs) and **0.220×** at `M = 9` (472.4 -> 104.1 µs). TinyMPC at `nx = 10, nu = 32, N = 10` (`-O3`) improves from 6.31 to **5.81 µs/iter (0.921×)** while shrinking `.text` from 36.1 to 25.1 KB (202 versus 36 static AVX2 ops — directly addressing DevRush's 0.80× Eigen gap at `nu = 32`), and `N = 50` improves from 7.12 to **6.75 µs/iter (0.948×)** with −33% workspace (134 -> 89 KB).
- **Neural-Process Model Predictive Control (NP-MPC) & decoder Hessians (verified on `ted/range-cutover-fixes`):** Once `constant_predicate` permits inner loop indices, `npmpc 6` (`0.74×`), `npmpc 12` (`0.92×`), `npmpc_jac 6` (`0.79×`), and all three `npmpc_decoder` Hessians (`0.90×`, `0.96×`, `0.83×`) immediately beat default lowering.

**Where Range IR currently fails the cutover gate ([#562](https://github.com/PREDICT-EPFL/scaly/issues/562)) or still trails native solvers:**

- **Pre-cutover 27-cell sweep:** At `a1a16c88`, 22 of 27 cells regress by more than 5%. With `constant_predicate` fixed on the scratch prototype, 6 of 14 retested cells clear immediately; the remaining regressions are `npmpc 200` (`1.11×`), `npmpc_jac 12/200` (`1.57×`), `npmpc_decoder_jac 64/256` (`2.13×`/`1.55×`), all 3 `chain` Hessians (`1.50–1.74×`, plus 81 KB–1.25 MB scratch and 118 s Clang at `M = 9`), all 3 `race_cars` Hessians (`1.12–3.05×`), `race_cars_jac 50/400` (`1.48–1.50×`), `chain_jac M = 3` (`1.06×`), and `unbumpercars C = 2, 32` (`1.08–1.10×`).
- **PIQP gaps:** `YAO` sparse slows from 27.66 to **31.90 ms (1.15×)** and sits **2.63×** behind native PIQP (12.11 ms). Multistage **dense** PIQP slows from 0.347 to **0.472 ms (1.36×)** at `N = 15` and from 1.541 to **2.667 ms (1.73×)** at `N = 40` — now completely diagnosed to three Range IR loops (below).
- **Linear-algebra gaps:** Dense Cholesky at `n = 128` is still **1.54×** behind single-thread SciPy (93.4 versus 60.6 µs) because it remains a 1×1 Crout recurrence rather than a blocked panel factorization. Multi-RHS `solve_triangular` (16 RHS) regresses **1.08–1.84×** at `n = 16..64` because Range IR loops over RHS on the outside with stride-16 loads instead of vectorizing across four adjacent RHS.
- **TinyMPC carry copies & `-O2` sensitivity:** In the Sunday study script (which packed all arrays into one flat carry), the `N = 50` Alternating Direction Method of Multipliers (ADMM) loop ping-ponged two 5,585-double carry buffers and copied 2,400 unchanged reference/bound entries every iteration. The landed `examples/tinympc/` port already avoids those copies by passing loop-invariant references and bounds via `sc.while_loop(..., params=...)`. At `nx = 10, nu = 4` (`-O2`), Range IR is 26% slower (1,184 versus 937 ns/iter) because its four-output scalar-reduction tiles rely on GCC `-O3` auto-vectorization.

### 1b. The Evidence & Verified Root Causes

#### Pre-cutover sweep summary (matched four-lane `la015`, Clang 20 `-O3`)

Prototype column shows the measured effect of `constant_predicate` + 1-lane `LaneBuilder` skip (`ted/range-cutover-fixes`) on the 15 affected cells:

| Family | Cells | Baseline Range / Default | Prototype / Default | Workspace (Default -> Range) | Remaining cutover fix |
| --- | --- | ---: | ---: | ---: | --- |
| `chain` Hessian | M = 3, 5, 9 | 1.68×, 1.50×, 1.65× | 1.69×, 1.50×, 1.74× | 0 B -> **81 KB / 346 KB / 1.25 MB** | **#3** Mapped-stage packed-output fusion |
| `chain_jac` | M = 3, 5, 9 | 1.06×, **0.36×, 0.22×** | *(not rerun)* | 0->0, 161->161, 529->432 KB | M=3: **#3** extra stack slab |
| `race_cars` Hessian | N = 5, 50, 400 | 1.27×, 1.12×, 3.05× | *(not rerun)* | 0->0, 0->0, **0 -> 307 KB** | **#3** Split passes + scalar dynamics slab |
| `race_cars_jac` | N = 5, 50, 400 | **0.59×**, 1.50×, 1.48× | *(not rerun)* | 0->0, 0->0, 64->64 KB | **#4** Invariant parameter hoisting |
| `npmpc` Hessian | N = 6, 12, 200 | 1.10×, 1.71×, 1.67× | **0.74×, 0.92×**, 1.11× | 0->0, 0->0, 302->**58 KB** | **#1** `constant_predicate` (clears 6/12; 200 near parity) |
| `npmpc_jac` | N = 6, 12, 200 | 1.07×, 2.84×, 2.94× | **0.79×**, 1.57×, 1.57× | 0 -> 0 B | **#1 + #2** Shared forward pass across seed loops |
| `npmpc_decoder` | W = 16, 64, 256 | 1.19×, 1.83×, 2.09× | **0.90×, 0.96×, 0.83×** | 0->0, 12->**0 KB**, 164->147 KB | **Cleared by #1** (`W=256`: 1,468 -> 580 µs vs 703 µs) |
| `npmpc_decoder_jac` | W = 16, 64, 256 | **0.62×**, 5.84×, 4.20× | **0.35×**, 2.13×, 1.55× | 0->0, 0->0, 49->66 KB | **#1 + #2** Shared forward pass across seed loops |
| `unbumpercars` | C = 2, 8, 32 | 1.08×, **0.87×**, 1.10× | *(not rerun)* | 0->25 KB, 281->**199 KB**, 9.44->**4.52 MB** | C=2: **#4**; C=32: **#3** 772 KB assembly tables |

#### PIQP and Linear Algebra highlights (`la015`, GCC 13, 4 lanes)

| Benchmark | Native / SciPy | Default lowering | Range IR | Range / Default | Workspace (Default -> Range) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense Cholesky `n = 64` (`-O3`) | 16.11 µs | 32.64 µs | **11.67 µs** | **0.358×** | 32 KB -> **0 B** |
| Dense LDLᵀ `n = 64` (`-O3`) | 57.61 µs | 40.18 µs | **13.01 µs** | **0.324×** | 65 KB -> **0 B** |
| Dense Cholesky `n = 128` (`-O3`) | **60.63 µs** | 252.60 µs | 95.82 µs | **0.379×** | 262 KB -> **0 B** |
| Dense `solve_tri` 16 RHS `n = 64` (`-O3`) | 13.71 µs | **7.49 µs** | 8.06 µs | 1.077× | 0 -> 0 B |
| Sparse LDLᵀ `YAO` `n = 2002` (`-O3`) | — | 35.02 µs | **30.34 µs** | **0.866×** | 160 -> 176 KB |
| Sparse solve `CVXQP1_M` `n = 1000` (`-O3`) | — | 3.42 ms | **3.07 ms** | **0.898×** | 1.70 MB -> **0.59 MB** |
| PIQP Multistage `N = 15` sparse (`-O2`) | 0.219 ms | 0.245 ms | **0.195 ms** | **0.796×** | 229 -> **148 KB** |
| PIQP Multistage `N = 40` sparse (`-O2`) | 0.562 ms | 0.621 ms | **0.491 ms** | **0.790×** | 597 -> **418 KB** |
| PIQP Multistage `N = 40` dense (`-O2`) | — | **1.541 ms** | 2.667 ms (**1.620 ms** w/ 3 loop fixes) | 1.731× (**1.051×**) | 1.12 MB -> **681 KB** |
| PIQP Sparse `CVXQP1_M` (`-O2`) | 46.50 ms | 50.24 ms | **46.31 ms** | **0.922×** | 7.72 MB -> **3.22 MB** |
| PIQP Sparse `YAO` (`-O2`) | **12.11 ms** | 27.66 ms | 31.90 ms | 1.153× | 5.64 -> **4.84 MB** |
| TinyMPC `nx=10, nu=32, N=10` (`-O3`) | — | 6.31 µs/it | **5.81 µs/it** | **0.921×** | 43.6 -> 43.6 KB (`.text` −31%) |
| TinyMPC `nx=12, nu=4, N=50` (`-O3`) | — | 7.12 µs/it | **6.75 µs/it** | **0.948×** | 134 -> **89 KB** |

#### Verified root causes behind the cutover blockers and solver gaps

1. **Cutover Blocker #1 (proven fixed on prototype): `constant_predicate` omitted inner `RangeOp.RANGE`.**  
   In [`src/scaly/passes/range/schedule.py:388-391`](../../../src/scaly/passes/range/schedule.py#L388-L391), `CONCAT`/`STACK` inside a mapped stage lowers to `SELECT` on an inner integer loop counter (`i_7 < 5`). Omitting non-mapped `RangeOp.RANGE` from `constant_predicate` caused `mapped()` to reject outer-stage SIMD across all 12 `npmpc`/`npmpc_decoder` cells. Accepting inner (non-mapped) `RangeOp.RANGE` restored four-wide `sin`/`cos` and weight broadcast across stages, immediately clearing 6 of 14 retested cells and speeding up `npmpc_decoder_jac W=64` by **2.74×** (`144.4 -> 52.7 µs`).

2. **Cutover Blocker #2: Duplicated forward pass in `npmpc_jac` / `npmpc_decoder_jac`.**  
   Even with four-lane stage SIMD restored, `npmpc_jac 12/200` (`1.57×`) and `npmpc_decoder_jac W=64/256` (`2.13×`/`1.55×`) still compute the stage features, `sin`/`cos`, and 32-element `exp` / hidden layer twice — once in the control-seeded loop (`lanes_4`) and once in the state-seeded loop (`lanes_6`). Fusing or sharing that forward pass across the two mapped seed loops closes the remaining gap.

3. **Cutover Blocker #3: Un-fused mapped-stage slabs (`chain`, `race_cars`, `chain_jac M=3`, `unbumpercars C=32`).**  
   [`src/scaly/passes/range/rangeify.py:211-214`](../../../src/scaly/passes/range/rangeify.py#L211-L214) treats mapped `ExprOp.LOOP` as a hard `WHOLE` boundary. On `chain` (`M = 3, 5, 9`) and `race_cars` (`N = 5, 50, 400`), Range IR writes a full dense directional-derivative slab across all horizon stages (40 × 42 × 93 doubles = **1.25 MB** at `chain M = 9`; 19,200 doubles = **307 KB** at `race_cars N = 400`), fills unused entries with literal zeros, and runs hundreds of table-indexed 4-lane gather helpers (886 helpers on `chain M = 9`) to pack the sparse Hessian. Overnight testing confirmed that skipping 1-lane `LaneBuilder` ([`vector.py:67-80`](../../../src/scaly/passes/program/vector.py#L67-L80)) cleanly drops `SCALY_WIDTH_1_1_1_1` and cuts loops (`14,771 -> 5,990`) and Clang time (`134.4 -> 118.1 s`), **but leaves `chain M = 9` runtime at 447 µs and workspace at 1.25 MB** — proving that **mapped-stage packed-output fusion** is the real fix needed for `chain` and `race_cars`.

4. **Cutover Blocker #4: Missing invariant parameter hoisting (`race_cars_jac N=50/400`, `unbumpercars C=2`).**  
   Default lowering runs `hoist_invariant` to pull parameter-only arithmetic out of the mapped stage loop (470 ops/stage on `race_cars_jac`), whereas Range IR keeps repeated parameter loads and derivative subexpressions inside the stage loop (960 ops/stage, `1.48–1.50×` slower).

5. **Diagnosed `multistage dense N=40` PIQP slowdown (`1.541 -> 2.667 ms`, 1.73×): three Range IR compiler loops (NOT cache misses).**  
   Callgrind, Cachegrind, and native retired-instruction counters ([piqp_dense_report.md](piqp_dense_report.md)) showed simulated cache misses actually *fell* in Range IR; the slowdown comes almost 1:1 from retiring **1.71× more native instructions** (`29.50M` versus `17.26M`) in three Range IR loops:
   - `_store_product` ([`schedule.py:77`](../../../src/scaly/passes/range/schedule.py#L77)) only schedules the first contraction in `P @ x + triu(P, 1).T @ x`, leaving the transposed product as four separate strided scalar reductions (fixing it alone: `2.667 -> 2.062 ms`, **1.29×**).
   - `triu` strict-upper copy emits a branch-per-entry scalar loop (`2.667 -> 2.370 ms`, **1.13×**).
   - `sc.diag(x_reg)` scatter pullback embeds `SELECT(i == j, ...)` into `P.T + diag(reg) + AtA / delta`, disabling vectorization of KKT assembly (`2.667 -> 2.441 ms`, **1.09×**).  
   Replacing all three loops in scratch C dropped retired instructions to **16.42M (5% below default)** and solve time to **1.620 ms (1.65× speedup, within 5% of default)** with byte-identical outputs across all 9 batches. Fixing affine predicates (`i < j`, `i == j`) and multi-contraction stores belongs in Range IR (`schedule.py` / `rangeify.py`).

6. **Post-cutover solver & linear-algebra gaps (verified against `origin/devrush`):**
   - **Dense Cholesky/LDLᵀ (`n >= 64`) and multi-RHS triangular solve:** Still 1×1 Crout recurrences (the frozen `origin/devrush` branch showed 4×4 register-tiled Crout gave 3.3× at `n = 300`, and right-looking Basic Linear Algebra Subprograms for Embedded Optimization (BLASFEO) panel `dsyrk + dpotrf` adds another 2–2.9×). Multi-RHS `solve_triangular` needs to vectorize across adjacent RHS columns instead of keeping RHS outer. Dense `solve_pos`/`solve_sym` at `n = 32` also over-scalarizes into 69–71 KB C.
   - **Sparse LDLᵀ and `YAO` (31.9 ms Range vs 12.1 ms native):** Storing `L` instead of `L^T` forces a double permutation (fixed by [PR #580](https://github.com/PREDICT-EPFL/scaly/pull/580), −23% to −35% KKT solve instructions), dead zero-fills of `Lx`/`d`/`w` ([#584](https://github.com/PREDICT-EPFL/scaly/issues/584), 7.4–9.8M memory-routine instructions), and missing supernode/column-chunk register accumulation (`SymbolicLDL.chunks` on `origin/devrush`, worth 1.5–2.2×).
   - **Workspace ([#576](https://github.com/PREDICT-EPFL/scaly/issues/576)):** Range IR already cuts PIQP workspace 30–58%, but [`pack_workspace.py:266-280,319-325`](../../../src/scaly/passes/program/pack_workspace.py#L266-L280) still places every callee's workspace strictly *after* all of the caller's spilled buffers — even those already dead before the call. Lifetime-aware cross-`CALL` packing plus PR `#580` and carry cleanup unlocks the `<= 2× QOCOGEN` target.
   - **TinyMPC ([#72](https://github.com/PREDICT-EPFL/scaly/issues/72)):** The Sunday study script copied unchanged bounds/references between ping-pong buffers every ADMM iteration; the landed `examples/tinympc/` port eliminates those copies via `sc.while_loop(..., params=...)`. Remaining post-cutover headroom is explicit SIMD at `-O2` for small `nx, nu` and automatic loop-invariant carry exclusion for general `while_loop` callers.

#### Handwritten C North Stars (`chain M=9` Measured; Full PIQP Next)

1. **`chain M=9, N=40` Hessian north star (built & verified overnight on `la015`, 32,643 packed entries, `1.24e-14` max abs error, 0 B caller workspace):**

   | Implementation | Time (µs/call) | Speedup vs default | Speedup vs Range IR | C bytes | Object `.text` | Approx. ops/stage |
   | --- | ---: | ---: | ---: | ---: | ---: | ---: |
   | Archived Range IR | 424.3 | 0.60× | 1.00× | 3,645 KB | 923 KB | 67,208 |
   | Archived Default | 256.3 | 1.00× | 1.66× | 903 KB | 398 KB (0 YMM) | 46,736 |
   | **Handwritten Tier 1 (compiler-reachable, 4-lane AVX2)** | **72.2** | **3.55×** | **5.88×** | **4.8 KB** | **24.4 KB** | **25,797** |
   | **Handwritten Tier 2 (link-local block-sparse ceiling)** | **39.3** | **6.52×** | **10.80×** | **6.6 KB** | **21.9 KB** | **15,645** |

   Even default Scaly emits zero 256-bit YMM instructions on `chain M=9` and runs **3.55×** behind a straightforward rolled 4-lane C kernel (and **6.52×** behind the Automatic Differentiation (AD) / structural ceiling). Tier 1 sets the exact compiler target for Range IR's mapped-stage fusion; Tier 2 quantifies the headroom in AD itself (color-blocking, triangle-only Hessian differentiation, avoiding linear-variable directional seeds).

2. **Full PIQP solver north star ([#600](https://github.com/PREDICT-EPFL/scaly/issues/600), `multistage N=15`/`oscmass` + `YAO` / `CVXQP1_M`):**
   - Minimal-RAM, zero-copy in-place `L^T` sparse factorization + supernode/chunked column updates + fused primal/dual vector passes + single flat static workspace buffer.
   - Measures both the **speed-of-light runtime ceiling** (against native PIQP 0.7.0 and `piqp_scaly`) and the **minimum-RAM floor** (directly grounding [#576](https://github.com/PREDICT-EPFL/scaly/issues/576) and separating solver formulation from Range IR codegen and `pack_workspace.py`).

### 1c. Options & Recommendation (Initiative 1)

| Option | Scope | Pros | Cons |
| --- | --- | --- | --- |
| **Option 1A:** Minimal cutover rescue only | Fix the 4 remaining sweep blockers, land `#562`, defer linalg/solver work. | Fastest path to deleting ~5,900 lines of legacy lowering. | Leaves `YAO` (2.63× native), dense multistage (3 compiler loops), `solve_triangular` 16-RHS, and `#576` workspace unaddressed with no solver north star. |
| **Option 1B (Recommended):** Two-stage Performance Track + Handwritten C North Stars | **Stage 1 (1–2 weeks):** Land the 4 remaining Range IR cutover fixes -> pass 27-cell gate -> land `#562`; in parallel unhold & merge PR `#580` + `#581`. **Stage 2 (post-cutover):** Build the full PIQP handwritten C north star (joining the completed `chain M=9` north star), then close the top measured gaps (the 3 dense-PIQP Range IR loops, cross-`CALL` workspace packing `#576`, `#584` zero-fill, `#492` target budgets, blocked dense Cholesky + multi-RHS TRSM, sparse supernode chunks, TinyMPC `#72`, AD color-blocking). | Unblocks both Ted and Gonçalo immediately; deletes legacy lowering cleanly after passing the real gate; every post-cutover optimization targets a verified hardware ceiling. | Requires 1–2 weeks of focused compiler work before flipping `#562`. |
| **Option 1C:** Full DevRush kernel & AD overhaul before cutover | Hold `#562` until blocked Cholesky, supernodal sparse LDLᵀ, AD color-blocking, and TinyMPC carry elimination all land. | Huge headline numbers at cutover. | Keeps ~5,900 lines of frozen legacy passes alive for months, stalls `#492`, `#74`, `#587`, `#588`, and increases merge friction. |

**Recommendation: Option 1B.** The four cutover blockers are completely understood (with `constant_predicate` already proven on `la015`), while unholding PR `#580` immediately puts `piqp_scaly` on `main` so Gonçalo is never blocked waiting on `#562`.

### 1d. Work Split for Initiative 1

- **Ted:** Promote `constant_predicate` + 1-lane `LaneBuilder` skip, share the forward pass on `npmpc_jac`/`npmpc_decoder_jac`, implement mapped-stage packed-output fusion (`chain`/`race_cars`) and invariant parameter hoisting (`race_cars_jac`), re-run the 27-cell gate + Fatrop/copy checks, and land [#562](https://github.com/PREDICT-EPFL/scaly/issues/562). Post-cutover: fix the 3 Range IR loops behind `multistage dense` (`_store_product` multi-contraction scheduling + affine predicates `i < j` / `i == j`), add cross-`CALL` packing in `pack_workspace.py`, and pursue Tier 1/Tier 2 `chain M=9` gaps.
- **Gonçalo:** Unhold and land [PR #580](https://github.com/PREDICT-EPFL/scaly/pull/580) (`piqp_scaly` + `L^T`) and [#581](https://github.com/PREDICT-EPFL/scaly/issues/581), build the **handwritten C PIQP north star** (`multistage N=15`/`oscmass` + `YAO`), drive [#576](https://github.com/PREDICT-EPFL/scaly/issues/576) (solver carry cleanup + cross-`CALL` packing requirements with Ted), drive [#492](https://github.com/PREDICT-EPFL/scaly/issues/492) (`Target` hardware parameters), and lead dense/sparse linalg + TinyMPC ([#72](https://github.com/PREDICT-EPFL/scaly/issues/72), [#584](https://github.com/PREDICT-EPFL/scaly/issues/584)) improvements.

---

## Initiative 2: Compiler Compile-Time, Simplification & Introspection

### 2a. Where It Stands

1. **Compile times (`la015`, 26 cold builds + [PR #592](https://github.com/PREDICT-EPFL/scaly/pull/592) verification):**
   - With [PR #592](https://github.com/PREDICT-EPFL/scaly/pull/592) fixing `#531`, **Range IR is faster than default lowering on all three sparse Quadratic Program (QP) solves**: `CVXQP1_M` **9.48 s** versus 12.53 s default, `YAO` **6.27 s** versus 8.92 s default, `POWELL20` **7.36 s** versus 10.83 s default.
   - On heavily scalarized Hessians (`chain M=9`), Range IR is still **4.7× slower in Python generation** (78.61 s versus 16.65 s) and **18–20× slower in Clang** (118–135 s versus 6.63 s) because of per-`STORE` quadratic `toposort` calls and the 886 un-fused gather helpers.
   - On multistage PIQP (`N = 15, 40`), Range IR generation is **1.16–1.53×** slower than default (5.92–6.73 s versus 4.40–5.10 s) and GCC compile is **1.46–2.55×** slower (3.57–6.36 s versus 2.24–2.60 s), driven by `normalize`, `scalarize`, `bufferize`, `schedule`, and duplicated `_support` variants ([#587](https://github.com/PREDICT-EPFL/scaly/issues/587)).
   - Verification (`verify_range` + `verify_program`) is a modest **2–7%** on most real workloads (0.30 s on `CVXQP1_M`, 0.44 s on `multistage N=15`, 2.62 s on `chain M=9`), easy to trim via caching without disabling checks.

2. **Pass complexity (`src/scaly/passes/range/` = 4,814 lines + surviving `passes/program/`):**
   - `passes/range/` is cleanly structured around 5 passes (`rangeify`, `inline_stores`, `scalarize`, `schedule`, `bufferize`), much smaller than the ~5,900 lines of legacy lowering + Program passes that `#562` deletes.
   - Still, it accumulated **~250–350 lines of duplication** (tracked in [#588](https://github.com/PREDICT-EPFL/scaly/issues/588)) plus **redundant post-Range Program passes** (`name_products.py` exists only for the legacy `widen_ranges` pass; `prepare_scalar.py` re-schedules scalar statements that `bufferize` already scheduled; post-fold cleanup walks every procedure twice).

3. **IR printers and `scaly.viz`:**
   - [`src/scaly/ir/text.py`](../../../src/scaly/ir/text.py) (517 lines) already has clean assembly printers (`render_expr_assembly`, `render_range_assembly`, `render_program_assembly`), but `render_range_assembly` **omits key scheduling attributes** (`vector_width`, `outer_reduction`, `output_batch`, `ordered`, `promoted`, `batched`, `stage_read`) and prints nested `CALL`/`CARRIED_LOOP` subgraphs flat without indentation. Program printing is also duplicated (`render_program_assembly` versus `format_program`).
   - [`src/scaly/viz/`](../../../src/scaly/viz/__init__.py) (756 lines across 4 files) has not been touched for months and is **effectively broken for Range IR and real models**: `RenderObserver` has no `add_range` hook, `viz/graph.py` has no `range_graph` and misses newer opcodes, `viz/serve.py`'s JavaScript layout hangs when `viz/graph.py` dumps every scalar `ProgramNode` as an SVG box, and `viz/recording.py` re-parses and re-writes a single monolithic `recordings.json` containing full assembly + listing + Directed Acyclic Graph (DAG) + C for every step.
   - Meanwhile, during December's Range IR investigations, engineers wrote **five bespoke scripts** under `internal/notes/` (`lowering_time.py`, `procedure_sizes.py`, `audit.py`, `measure.py`, `hessian_ops.py`) to answer the questions `scaly.viz` cannot: pass timings, per-procedure C sizes and duplicates, copy/zero-fill/vectorization counts, workspace/call-tree lifetimes, and scheduled op counts.

### 2b. The Evidence

#### Cold build breakdown (`la015`, wall seconds)

| Workload | Default gen / cc | Range gen / cc | Range `normalize` | Range 5 passes (`rng/inl/scl/sch/buf`) | `verify_range` + `verify_prog` | Program + `render_c` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `CVXQP1_M` solve (with [PR #592](https://github.com/PREDICT-EPFL/scaly/pull/592)) | **12.53** / 2.28 s *(was 141.58 s)* | **9.48** / 3.70 s *(was 104.34 s)* | **4.72 s** *(was 99.52 s)* | 1.99 / 0.32 / 0.10 / 0.27 / 1.30 s | 0.23 + 0.07 s (3.1%) | 0.25 + 0.25 s |
| `YAO` solve (with [PR #592](https://github.com/PREDICT-EPFL/scaly/pull/592)) | **8.92** / 3.51 s *(was 40.41 s)* | **6.27** / 5.93 s *(was 31.21 s)* | **1.94 s** *(was 25.45 s)* | 2.14 / 0.27 / 0.62 / 0.42 / 1.21 s | 0.23 + 0.15 s (6.0%) | 0.42 + 0.25 s |
| `POWELL20` solve (with [PR #592](https://github.com/PREDICT-EPFL/scaly/pull/592)) | **10.83 s** *(was OOM)* | **7.36 s** *(was OOM)* | **2.98 s** | — | — | — |
| `Multistage N=15` sparse | 4.40 / 2.49 s | 6.73 / 6.36 s | 1.66 s | 0.74 / 0.37 / 1.02 / 0.87 / 0.88 s | 0.33 + 0.12 s (6.6%) | 0.49 + 0.20 s |
| `Multistage N=40` sparse | 4.76 / 2.24 s | 6.55 / 3.86 s | 1.65 s | 0.74 / 0.33 / 0.96 / 0.89 / 0.80 s | 0.38 + 0.12 s (7.6%) | 0.42 + 0.20 s |
| `Unbumpercars C=8` Hess | 1.19 / 1.49 s | 1.98 / 3.14 s | 0.04 s | 0.54 / 0.22 / 0.06 / 0.16 / 0.41 s | 0.07 + 0.04 s (5.7%) | 0.17 + 0.25 s |
| `Chain M=9` Hess | 16.65 / 6.63 s | **78.61 / 134.72 s** | 0.02 s | 6.85 / 5.63 / **30.74 / 17.92 / 8.32 s** | 1.76 + 0.86 s (3.3%) | 2.46 + 3.55 s |
| `Race cars N=200` Hess | 0.74 / 0.22 s | 0.88 / 0.26 s | 0.01 s | 0.26 / 0.09 / 0.05 / 0.08 / 0.14 s | 0.03 + 0.03 s (6.1%) | 0.12 + 0.05 s |
| `NP-MPC N=200` Hess | 1.07 / 0.50 s | **0.62 / 0.39 s** | 0.01 s | 0.30 / 0.11 / 0.01 / 0.06 / 0.05 s | 0.01 + 0.01 s (3.8%) | 0.03 + 0.03 s |
| Dense Cholesky `n=64` | 0.23 / 0.07 s | **0.04 / 0.06 s** | 0.002 s | 0.01 / 0.002 / 0.002 / 0.004 / 0.006 s | 0.003 + 0.001 s (10.8%) | 0.005 + 0.003 s |
| Sparse LDLᵀ `n=240` | 0.90 / 0.10 s | **0.40 / 0.08 s** | 0.25 s | 0.03 / 0.005 / 0.006 / 0.01 / 0.03 s | 0.006 + 0.002 s (1.9%) | 0.02 + 0.02 s |

#### Concrete compile-time & pass-simplification inventory

| Target | Location | Measured cost / redundancy | Simplification / fix |
| --- | --- | --- | --- |
| **Per-`STORE` quadratic `toposort`s** | [`schedule.py:169`](../../../src/scaly/passes/range/schedule.py#L169), [`bufferize.py:100,800`](../../../src/scaly/passes/range/bufferize.py#L800), [`scalarize.py:96`](../../../src/scaly/passes/range/scalarize.py#L96) | **133,221 `toposort` calls** in 36 s on `chain M=9`: `place_invariants` 9.12 s (runs twice even on 0-loop stores!), `_Sharing.__init__` 5.51 s, `fold_value` 5.69 s; 107,999 calls on `multistage N=15` | Early-exit 0-loop stores in `place_invariants` (and skip second scan if `split` is a no-op); compute buffer read sets bottom-up once per graph in `_Sharing` and `_Bufferize.share` (O(E) instead of O(S×E)); memoize `fold_value` across shared sub-expressions. |
| **Pass deduplication ([#588](https://github.com/PREDICT-EPFL/scaly/issues/588))** | [`passes/range/`](../../../src/scaly/passes/range/__init__.py) | ~250–350 duplicated lines (`_Evaluator` vs `read`/`expand` in `scalarize.py`; 5 copies of box tabulation & affine inversion; two-pass `prepare=True/False` in `schedule.py`; custom traversal in `bufferize.fresh`) | Unify evaluator/box helpers, delinearize before `ending_ranges` to drop `prepare` two-pass in `schedule.py`, reuse `RangeGraph.roots`/`with_roots`. |
| **Obsolete / duplicate Program C-prep passes** | [`name_products.py`](../../../src/scaly/passes/program/name_products.py), [`prepare_scalar.py`](../../../src/scaly/passes/program/prepare_scalar.py), [`range/__init__.py:173`](../../../src/scaly/passes/range/__init__.py#L173) | `name_products` (118 lines, 0.39 s on `chain M=9`) explicitly exists only because legacy `widen_ranges` deferred 2-use products; `prepare_scalar` (74 lines, 1.01 s on `chain M=9`, 0.23 s on `multistage`) re-runs `schedule_values` over statements `bufferize` already scheduled; `post_fold_cleanup` walks each procedure twice | Retire `name_products` once `#562` deletes `widen_ranges` (inline the 2-use rule directly in `schedule_values`), fold `prepare_scalar` into `bufferize` (or skip already-scheduled blocks), merge `post_fold_cleanup` into one pass. |
| **Support-variant deduplication ([#587](https://github.com/PREDICT-EPFL/scaly/issues/587))** | [`passes/range/__init__.py`](../../../src/scaly/passes/range/__init__.py) | ~131 KB duplicate C in multistage PIQP; slows GCC 1.5–2.5× | Outline or share identical support-specialized bodies across call sites. |
| **Verifier caching** | [`ir/range_spec.py:34`](../../../src/scaly/ir/range_spec.py#L34), [`ir/program_spec.py:14`](../../../src/scaly/ir/program_spec.py#L14) | 2–10.8% of generation; re-verifies identical unchanged nested graphs 4× per template; O(P²) prefix slice in `verify_program` | Cache verified `(id(graph), spec)` pairs; single-pass `verify_program` with a `set` for procedure names. |
| **`fold_reorders.py` (318 lines, post-cutover)** | [`passes/program/fold_reorders.py`](../../../src/scaly/passes/program/fold_reorders.py) | 0.01–0.17 s, but duplicates a Program IR interpreter just for constant index permutations at call boundaries | Keep for `#562`; evaluate replacing with Range-level boundary specialization post-cutover. |

### 2c. Options & Recommendation (Initiative 2)

| Option | Scope | Pros | Cons |
| --- | --- | --- | --- |
| **Option 2A:** Stop at [PR #592](https://github.com/PREDICT-EPFL/scaly/pull/592), delete `scaly.viz` | Leave Range passes as-is, remove broken `scaly.viz`, keep current `render_*_assembly`. | Minimal code to maintain. | `chain M=9` stays 78 s; `render_range_assembly` still hides scheduling attrs; engineers keep writing one-off scripts in `internal/notes/` for timings, workspace, and copies. |
| **Option 2B (Chosen, without `scaly.viz`):** Fast Linear-Time Passes + Text-First `scaly.inspect` / Rich Printers | 1. Land [#588](https://github.com/PREDICT-EPFL/scaly/issues/588) pre-cutover, then [#598](https://github.com/PREDICT-EPFL/scaly/issues/598) (linear-time `toposort`/read-set fixes, verifier caching, retiring `name_products`/`prepare_scalar` duplication) and [#587](https://github.com/PREDICT-EPFL/scaly/issues/587). 2. Upgrade `render_range_assembly` (all scheduling attrs + indented nested graphs + `RangeGraph` entry point) and unify Program printing ([#599](https://github.com/PREDICT-EPFL/scaly/issues/599)). 3. Add a lightweight text/CLI `scaly.inspect` report (pass timings, pass-to-pass IR diff, per-procedure C size / op / copy / zero-fill / vector-lane audit, and `#576` call-tree workspace breakdown — usable from CLI, tests, and agents). 4. Leave `scaly.viz` untouched for now; track a proper `scaly.viz` overhaul in a separate post-0.2 milestone. | Cuts `chain M=9` compile time sharply; replaces all 5 ad-hoc scripts from December with one maintained tool for humans and agents; zero browser/JS maintenance drag during the 2-week push. | Browser visualization waits for its own post-0.2 milestone. |
| **Option 2C:** Full tinygrad-style interactive web UI rewrite of `scaly.viz` | Build a rich browser-based graph explorer, flamegraph, and interactive IR stepper first. | Impressive interactive demos. | High JavaScript/HTML maintenance burden; slower for day-to-day debugging and unusable by coding agents compared to diffable text/CLI reports. |

**Decision: Option 2B without `scaly.viz`.** Every real compiler investigation in December needed five things: pass timings, readable scheduled Range IR with all attributes printed, pass-to-pass diffs, per-procedure C/copy/vectorization audits, and call-tree workspace breakdowns. Putting those in a text-first `scaly.inspect` module ([#599](https://github.com/PREDICT-EPFL/scaly/issues/599)) serves both humans and agents immediately, while deferring `scaly.viz` to a dedicated post-0.2 milestone keeps scope lean.

### 2d. Work Split for Initiative 2

- **Ted:** Own the compiler speed & simplification passes ([#588](https://github.com/PREDICT-EPFL/scaly/issues/588) pre-cutover, [#598](https://github.com/PREDICT-EPFL/scaly/issues/598), [#587](https://github.com/PREDICT-EPFL/scaly/issues/587)) and build the upgraded `render_range_assembly` + text-first `scaly.inspect` report ([#599](https://github.com/PREDICT-EPFL/scaly/issues/599)).
- **Gonçalo:** Review and co-design the **workspace & call-tree lifetime view** and **copy/zero-fill audit** inside `scaly.inspect` (directly serving [#576](https://github.com/PREDICT-EPFL/scaly/issues/576) and `piqp_scaly` debugging).

---

## Settled 2-Week Execution Plan & Work Split

Gonçalo is away until Wednesday (2026-12-09), so Ted sprints to land [#562](https://github.com/PREDICT-EPFL/scaly/issues/562) during Monday–Tuesday before [PR #580](https://github.com/PREDICT-EPFL/scaly/pull/580) merges. File ownership stays disjoint so branches and snapshot regenerations do not collide:

| Window | Ted (Core Compiler, Range IR, Cutover & Introspection) | Gonçalo (Solvers, Linear Algebra, `#492` & `#576`) | Files / Boundaries |
| --- | --- | --- | --- |
| **Week 1 Mon–Tue (Pre-Cutover Sprint)** | *(Done: [#531](https://github.com/PREDICT-EPFL/scaly/issues/531) merged in [PR #592](https://github.com/PREDICT-EPFL/scaly/pull/592); `chain M=9` north star built; box-constrained `examples/tinympc/` closing [#72](https://github.com/PREDICT-EPFL/scaly/issues/72).)*<br>1. Land [#593](https://github.com/PREDICT-EPFL/scaly/issues/593) (`constant_predicate`), then [#588](https://github.com/PREDICT-EPFL/scaly/issues/588) (`passes/range/` dedup + `place_invariants` removal).<br>2. Land [#594](https://github.com/PREDICT-EPFL/scaly/issues/594) (`npmpc_jac`/`npmpc_decoder_jac` shared forward pass), [#595](https://github.com/PREDICT-EPFL/scaly/issues/595) (mapped-stage packed-output fusion for `chain`/`race_cars`), and [#596](https://github.com/PREDICT-EPFL/scaly/issues/596) (invariant parameter hoisting for `race_cars_jac`).<br>3. Re-run 27-cell sweep + Fatrop/copy checks -> land [#562](https://github.com/PREDICT-EPFL/scaly/issues/562). | *(Out until Wednesday; [PR #580](https://github.com/PREDICT-EPFL/scaly/pull/580) waits for Wednesday.)* | Ted: `passes/range/`, `passes/program/`, `docs/`, `tests/`.<br>Single snapshot regen at `#562`. |
| **Week 1 Wed–Fri + Week 2 (Post-Cutover Cleanup, Dense PIQP, `#576` & `scaly.inspect`)** | 1. Fix the 3 diagnosed Range IR loops behind `multistage dense` ([#597](https://github.com/PREDICT-EPFL/scaly/issues/597): `_store_product` multi-contraction scheduling, `triu` & `sc.diag` affine predicates — recovering 1.65×).<br>2. Land [#598](https://github.com/PREDICT-EPFL/scaly/issues/598) (linear `toposort`/read-sets, verifier cache, retire `name_products` / duplicate `prepare_scalar`) and [#587](https://github.com/PREDICT-EPFL/scaly/issues/587) (support-variant dedup).<br>3. Implement cross-`CALL` lifetime packing in `pack_workspace.py` (unblocking [#576](https://github.com/PREDICT-EPFL/scaly/issues/576)).<br>4. Land [#599](https://github.com/PREDICT-EPFL/scaly/issues/599) (`render_range_assembly` + text-first `scaly.inspect`). | 1. Rebase and merge [PR #580](https://github.com/PREDICT-EPFL/scaly/pull/580) (`piqp_scaly` + `L^T` sparse storage) and land [#581](https://github.com/PREDICT-EPFL/scaly/issues/581) (port multistage/tests/case studies + restore `test_sparse_unrolled.py`).<br>2. Build the **handwritten C PIQP north star** ([#600](https://github.com/PREDICT-EPFL/scaly/issues/600): `multistage N=15`/`oscmass` + `YAO`) on `la015` to establish the speed-of-light runtime ceiling and minimum-RAM floor.<br>3. Complete [#576](https://github.com/PREDICT-EPFL/scaly/issues/576) (verify `<= 2× QOCOGEN` workspace), drive [#492](https://github.com/PREDICT-EPFL/scaly/issues/492) (`Target` hardware facts), close `YAO` dead zero-fills ([#584](https://github.com/PREDICT-EPFL/scaly/issues/584)), and run post-cutover [#518](https://github.com/PREDICT-EPFL/scaly/issues/518) solver timings. | Ted: `passes/range/`, `passes/program/pack_workspace.py`, `ir/text.py`, `inspect`.<br>Gonçalo: `linalg/`, `examples/piqp_scaly/`, `target` API (`#492`), `benchmarks/`.<br>**Zero file overlap.** |
| **Follow-On (Ceiling-Closing Performance & Post-0.2)** | 1. Multi-RHS `solve_triangular` vectorization, blocked dense Cholesky/LDLᵀ (`4×4` register-tiled or right-looking panel), and automatic loop-invariant carry exclusion for general `while_loop` callers (already avoided manually via `params=` in `examples/tinympc/`).<br>2. AD improvements toward `chain M=9` Tier 2 (`39.3 µs`: color-blocking / triangle-only Hessian).<br>3. Separate post-0.2 milestone for a proper `scaly.viz`. | 1. Supernode / column-chunk sparse LDLᵀ (`SymbolicLDL.chunks` from `origin/devrush`) and blocked dense Cholesky/LDLᵀ formulations in `linalg/`.<br>2. TinyMPC second-order cone projections & MCU parity ([#601](https://github.com/PREDICT-EPFL/scaly/issues/601)) + microcontroller benchmark decision ([#208](https://github.com/PREDICT-EPFL/scaly/issues/208)).<br>3. Refresh published benchmark pages with `benchmark-study`. | Coordinated via the two handwritten C north-star targets. |

---

## Settled Decisions Log (2026-12-07)

1. **Cutover gate ([#562](https://github.com/PREDICT-EPFL/scaly/issues/562)):** Land [#593](https://github.com/PREDICT-EPFL/scaly/issues/593), [#588](https://github.com/PREDICT-EPFL/scaly/issues/588), [#594](https://github.com/PREDICT-EPFL/scaly/issues/594), [#595](https://github.com/PREDICT-EPFL/scaly/issues/595), and [#596](https://github.com/PREDICT-EPFL/scaly/issues/596), re-verify the 27-cell sweep, and land `#562` Mon–Tue before Gonçalo returns Wednesday.
2. **`piqp_scaly` ([PR #580](https://github.com/PREDICT-EPFL/scaly/pull/580)):** Do not merge before Wednesday; rebase and merge `#580` -> `#581` once Gonçalo is back, then run formal [#518](https://github.com/PREDICT-EPFL/scaly/issues/518) solver timings once on the post-cutover compiler.
3. **Full PIQP handwritten C north star ([#600](https://github.com/PREDICT-EPFL/scaly/issues/600)):** Build the matching full PIQP solver north star (`multistage N=15`/`oscmass` + `YAO`) alongside the completed `chain M=9` north star (`72.2 µs` Tier 1 / `39.3 µs` Tier 2).
4. **Introspection (Option 2B without `scaly.viz`):** Build upgraded `render_range_assembly` + text-first `scaly.inspect` ([#599](https://github.com/PREDICT-EPFL/scaly/issues/599)); drop `scaly.viz` work from this plan and move it to a separate post-0.2 milestone.
5. **TinyMPC ([#72](https://github.com/PREDICT-EPFL/scaly/issues/72), [#601](https://github.com/PREDICT-EPFL/scaly/issues/601), [#208](https://github.com/PREDICT-EPFL/scaly/issues/208)):** Land the box-constrained QP-MPC port in `examples/tinympc/` matching `piqp_scaly`'s `build_solver` / `Solver` interface to close `#72`; track second-order cone projections, `safety_filter.py`, `rocket_landing.py`, and 52-instance parity in `#601`; mark `#208` `needs:decision` on whether MCU benchmarks include cones or QP-only.
