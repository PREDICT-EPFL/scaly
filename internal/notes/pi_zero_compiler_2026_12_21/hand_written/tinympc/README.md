# North-star C study and ranked optimization ideas (Cortex-A53)

This probe establishes how fast hand-written C can run the two study solvers on the Raspberry Pi Zero 2 W (ARM Cortex-A53 at 1 GHz, in-order, two-wide, 32 KB four-way Level-1 data cache, 32 KB two-way Level-1 instruction cache, 512 KB shared Level-2 cache, double-precision NEON two-lane vectors), and separates what general compiler rules can capture from what requires solver-specific knowledge.

All work ran locally on macOS (`arm64`). The Raspberry Pi was not contacted and no tracked files were modified.

## Variants and verification

[make_variants.py](make_variants.py) generates three single-cell variants from the frozen study sources (checking SHA-256 source hashes before writing):

- `ns-exact` (parent `t-parent`, TinyMPC rule-B C): full drop-in replacement of `SCALY_KERNEL_safety_filter_nx4_N20_solve` keeping every floating-point operation in the same order and producing byte-identical outputs.
- `ns-relaxed` (parent `t-parent`, TinyMPC rule-B C): drop-in replacement within the case check (identical status and iteration count, values within `1e-9` relative and absolute).
- `ns-piqp` (parent `p-parent`, baseline PIQP C): surgical replacement of three hot regions inside `piqp_sparse_multistage_solve.c` (`factor_kkt_21_raw`, `kkt_solve_23_raw` plus the matching block loop in `eval_A_xn_and_AT_xt_25_raw`, and step-length minima plus `fabs`/boolean/clamped extrema), byte-identical outputs. It deliberately does **not** duplicate `p-guard`'s certificate guard so the two gains remain orthogonal.

### Native output checks

Every variant was compiled both for Cortex-A53 (`zig cc -target aarch64-linux-musl -mcpu=cortex_a53 -O3 -fno-math-errno -static`) and natively (`cc -O3 -fno-math-errno`), and checked with `board.py plan`, `run-local`, and `check --local` (2 pairs × 16 calls per sample) plus out-of-sample stress inputs:

| Variant | Batch (`--local`) | Standard samples | Extra stress checks | Output match vs parent |
| --- | --- | --- | --- | --- |
| `ns-exact` | `native-north-star-ns-exact` | 12/12 blocks pass `Sample.check` | 500-iter cap (`status=2, iter=500`, SHA `8486d52dffa8ef20...`); synthetic non-zero `xref` (`status=0, iter=15`) | **Byte-identical** on all 3 samples + cap + non-zero `xref` (`f0c368639b0c2f8e`, `8fdd00f6058b5ba3`, `3347a765d95f0f5f`) |
| `ns-relaxed` | `native-north-star-ns-relaxed` | 12/12 blocks pass `Sample.check` | 500-iter cap (`status=2, iter=500`, max abs diff `2.73e-12`); synthetic non-zero `xref` (`status=0, iter=15`, max abs diff `6.66e-16`) | Status and iteration counts equal; max abs diff `7.77e-16` / `5.55e-16` / `9.99e-16` (samples 0/1/2) |
| `ns-piqp` | `native-north-star-ns-piqp` | 4/4 blocks pass `Sample.check` | Primal-infeasible certificate input (`status=3`, SHA `62c739364cb5b964ddb15b6dbbf1ffffb8eab790e9eea8d4ee06194a492e98d9`) | **Byte-identical** on sample 0 (`cc249d98aacc8052`) and primal-infeasible input (`62c739364cb5b964`). Dual certificate acceptance remains untested (same limitation as `probes/headroom`). |

Native Apple Silicon timings are not board evidence, only a sanity check: `ns-exact` ran `2.55×` faster than `t-parent` on sample 0 (`4,666 -> 1,833 ns`), `ns-relaxed` ran `3.20×` faster (`1,458 ns`), and `ns-piqp` ran `1.48×` faster than `p-parent` (`57,000 -> 38,396 ns`).

### Planned board batches (frozen, not pushed or started)

All batches use 500 ms warm-up, 64 calls per block, 30 s timeout.

| Batch name | Baseline | Candidate | Pairs / sample | Seed | Blocks |
| --- | --- | --- | ---: | ---: | ---: |
| `north-star-ns-exact` | `t-parent` | `ns-exact` | 40 | 5101 | 240 |
| `north-star-ns-relaxed` | `t-parent` | `ns-relaxed` | 40 | 5102 | 240 |
| `north-star-ns-piqp` | `p-parent` | `ns-piqp` | 60 | 5103 | 120 |

---

## Cortex-A53 instruction-count comparison

All counts below come directly from `llvm-objdump -d` of the AArch64 `kernel.o` objects built by `board.py compile` (which also preserves `kernel.s`).

### TinyMPC: executed instructions per continuing iteration

A continuing iteration is one where the two-entry probe fails on the fourth test at index 0 (35 of 36 non-terminal iterations across the three samples). All hot loops in `ns-exact` and `ns-relaxed` have **zero stack spills**.

| Variant | Cost prep + backward | `k=0` + probe | Forward + clip + dual + `k=19` | Slack copy | **Total / continuing iter** | vs `t-parent` | Kernel `.text` (B) | Stack (B, native) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `t-parent` (`rule-b`) | `289 + 855 = 1,144` | `31` | `672 + 500 + 265 = 1,437` | `172` | **2,784** | 1.00× | 8,900 | 3,128 |
| `t-all` (headroom) | `281 + 304 = 585` | `27` | `221 + 631 = 852` | `85` | **1,549** | 1.80× fewer | 7,764 | — |
| `ns-exact` | `511` (`0x420..0x51c`, 9×56+7) | `90` (`0x520..0x68c`, ~76 on iter>0 fail) | `519` (`0x690..0x7c8`, 9×55+24) | `0` (pointer swap) | **1,120** (~1,106) | **2.49× fewer** | **4,444** | 5,112 |
| `ns-relaxed` | `367` (`0x430..0x4ec`, 9×40+7) | `64` (`0x4f0..0x5ec`, 62 on iter>0) | `481` (`0x5f0..0x710`, 9×51+22) | `0` (pointer swap) | **912** (910) | **3.05× fewer** | **4,348** | 5,112 |

Why `ns-exact` and `ns-relaxed` should beat `t-all` by even more than the raw instruction ratio on Cortex-A53:

- In `t-all`, the fused clip-and-dual loop (`0x1030..0x133c`) still executes `fadd -> fcmgt -> bsl -> fcmgt -> bit -> fsub` as a 20-cycle serial chain on the same registers (`v1, v2`), stalling the in-order pipeline for ~1,180 cycles per iteration.
- In `ns-exact` (`0x690..0x768`) and `ns-relaxed` (`0x5f0..0x6b8`), clipping uses two-instruction `fmax` + `fmin`, and clip-and-dual for `x[k]` and `u[k]` runs **inside** the 16-to-24-cycle serial dependency shadow of the forward Riccati recurrence (`x[k] -> u[k] -> x[k+1]`), with zero vector spills.
- In `ns-relaxed`, the two-step unrolled backward loop (`0x450..0x4ec`) is **40 instructions for two full stages** (20 instructions/stage: 13 NEON arithmetic ops, zero `mov`s, zero spills, one paired `stp` store for two stages).

### PIQP: AArch64 static and executed instruction counts in the edited regions

| Region / symbol | Metric | `p-parent` | `ns-piqp` | Change |
| --- | --- | ---: | ---: | ---: |
| Whole `kernel.o` `.text` | bytes | **180,492** | **127,256** | **-53,236 B (-29.5%)** |
| `SCALY_KERNEL_piqp_sparse_multistage_solve` | static insns / `fdiv` / `fmax` / `fcsel` | 34,184 / 368 / 0 / 2,026 | 23,092 / 248 / 174 / 288 | **-32.4% insns**, -120 `fdiv`, -85.8% `fcsel` |
| `factor_kkt_21_raw` (called 8×) | static insns / `fdiv` / `fsqrt` / `fcsel` | 2,464 / 109 / 36 / 11 | 1,908 / 83 / 26 / 0 | **-22.6% insns**, -26 `fdiv`, -10 `fsqrt` |
| `factor_kkt_21_raw` 9-block Cholesky loop | per-block insns (`fdiv`, `fsqrt`) × 9 | 515 (48, 11) × 9 = **4,635** (432, 99) | 362 (27, 6) × 9 = **3,258** (243, 54) | **-29.7% insns**, **-43.8% `fdiv`**, **-45.5% `fsqrt`** |
| `factor_kkt_21_raw` D0/D1/D2 assembly | length-6 dot products per call | `36 + 8×36 + 54 + 100 + 10 = 488` | `21 + 8×21 + 55 = 244` | **-50.0% dot products** |
| `kkt_solve_23_raw` (called 15×) | static insns | 1,948 | 1,440 | **-26.1% insns** |
| `kkt_solve_23_raw` forward + backward 6×6 solves | per-block insns × 9 | `(103 + 103) × 9 = 1,854` | `(86 + 90) × 9 = 1,584` | **-14.6% insns** |
| `kkt_solve_23_raw` `AT_D1 + AT_B1` recovery | per-block insns × 8 | `191 × 8 = 1,528` | `65 × 8 = 520` | **-66.0% insns** |
| Step-length minima (4 pairs × 7 steps = 28 calls) | insns / pair (typical 3 updates) | ~1,800 (~30–60 `fdiv`s) | ~645 (~3 `fdiv`s) | **-64% insns**, **~90% fewer `fdiv`s** |
| Sample 60-element `fabs`-max loop | insns / loop body (static body) | ~510 (93 insns / 11 elems) | **135** (9 insns / 4 elems) | **-73.5% insns**, ~10× smaller L1I footprint |

---

## Ranked optimization ideas

Estimates for TinyMPC are given in percentage points of the original `pilot` solve time (`101.3 µs` on sample 0) and as incremental gain over `t-parent` (`rule-b`, `78.2 µs`). Estimates for PIQP are in percentage points of the `pilot` solve time (`1.81 ms`). Ideas marked *(not implemented)* were analyzed but left out of the C variants.

### 1. Keep small scan carries in registers + pair independent lanes (TinyMPC + PIQP)

- **What it is.** Replace two-slot stack ring buffers (`s9[8]`, `s10[8]` in TinyMPC lines 321–373; `s1[12]`, `s4[12]` in PIQP `kkt_solve_23_raw` lines 1076–1225; `s0[36]` Schur carry in PIQP `factor_kkt_21_raw` lines 5367–5563) with local scalar or vector variables, and pair decoupled lanes (`(0,1)` and `(2,3)` in TinyMPC; `(col 0,1)` and `(col 2,3)` of `L_B` in PIQP) in `float64x2_t`.
- **Mechanism on Cortex-A53.** Eliminates address masking (`(i % 2) * 4`), 4-to-10-cycle store-to-load forwarding stalls across every scan step on the in-order core, and exposes two-wide NEON vectorization across independent axes without increasing the serial dependency chain.
- **Estimated payoff.** TinyMPC: **~18–19 points** of original time (already confirmed by `headroom-t-carry` at `1.315×` over `t-parent`, `78.2 -> 59.3 µs`). PIQP: **~1.5–2 points** across `kkt_solve` and `factor_kkt`.
- **Byte-identical?** Yes.
- **General compiler rule?** **Yes.** In `bufferize.py`, detect fixed-trip carried loops whose carry buffer is private, small (`<= 16` scalars), written completely each step, and accessed at constant offsets; emit local carry variables (snapshot-compute-commit) and let Clang's SLP vectorizer or Scaly's own lane pairing pack identical decoupled lanes. Proof obligation: no dynamic indexing into the carry buffer and no escaped pointer.

### 2. Fuse pointwise producers/consumers into scan loops + software-pipeline inside recurrence shadows (TinyMPC + PIQP)

- **What it is.** In TinyMPC, fold `q = s0 - 100*(vnew - g)` and `r = s1 - 100*(znew - y)` directly into the backward scan (eliminating `s5`, `s6`, `s7`), fold `x + g`, box clamp, and dual updates directly into the forward scan (eliminating `s11`), carry `pn` in registers from forward `k=19` to backward `k=18`, and carry `d[0]` in a register from backward `k=0` to forward `k=0`. In PIQP `kkt_solve_23_raw` lines 1308–1467, keep the 4/6/8-element `A@x` and `G@x` accumulators in NEON registers instead of storing and reloading `s0` on every inner `r` step.
- **Mechanism on Cortex-A53.** On an in-order core, TinyMPC's backward and forward Riccati scans have 16-to-24-cycle serial dependency chains per step. Fusing the independent cost-prep and clip/dual instructions into those loops fills the idle FP-pipe cycles *inside* the recurrence latency shadow, making most of the 8.9% cost-prep and 22.2% clip/dual phases nearly free, while cutting L1D traffic and eliminating intermediate arrays (`s5, s6, s7, s11`).
- **Estimated payoff.** TinyMPC: **~16–22 points** of original time on top of register carries (`t-carry -> ns-exact` drops `59.3 µs` to an estimated `~26–30 µs`, roughly half from fusion+`fmax/fmin` and half from pointer swapping and dead-store skipping below). PIQP `kkt_solve` register-resident recovery: **~2–3 points**.
- **Byte-identical?** Yes.
- **General compiler rule?** **Yes.** Range-level producer-consumer fusion across scan boundaries: when a pure pointwise loop produces an array read exactly once per step in matching index order by an adjacent scan (or consumes a scan's per-step output once per step with no aliasing to the scan's read-only inputs), inline it into the scan body and eliminate the intermediate buffer. Proof obligation: exact 1:1 stage correspondence, no external consumers of the fused intermediate, and disjoint buffers for the fused outputs (verified by local buffer allocation or ABI no-alias).

### 3. Vectorizable IEEE `fmax`/`fmin` for non-negative `fabs` reductions, non-zero-bound clamps, and clamped-above-1 maxima (TinyMPC + PIQP)

- **What it is.** Emit `__builtin_elementwise_maximum` / `__builtin_elementwise_minimum` (compiling to AArch64 `fmax`/`fmin`, 2-way interleaved with `unroll(disable)`) whenever `+0.0/-0.0` ties cannot occur or cannot be observed: (a) `max(fabs(...))` (sign bit is always 0; 60 loops in PIQP), (b) clamps against finite non-zero constant bounds (`[-1.5, 1.5]` and `[-2.0, 2.0]` in TinyMPC), and (c) maxima feeding `max(1.0, ...)` (6 loops in PIQP lines 4740–4786). Also lower `(double)(bool)` min/max reductions (15 loops in PIQP) to integer `&= / |=` reductions.
- **Mechanism on Cortex-A53.** Replaces 4-instruction `fcmgt + bsl + fcmgt + bit` (12 cycles) with 2-instruction `fmax + fmin` (8 cycles, half the instructions) in clamps, and replaces 9-cycle serial `fcmp -> fccmp -> fcsel` chains with 2-way interleaved NEON `fmax v.2d` (~2.25 cycles/element). Equally important on PIQP: disabling Clang's 11×–16× unrolling of these loops shrinks `SCALY_KERNEL` by **~44 KB** against the **32 KB 2-way L1I cache**.
- **Estimated payoff.** PIQP: **~8–11 points** (from the 19.5% extrema share, plus L1I miss reduction). TinyMPC: **~4–5 points** in clipping (`fcmgt+bsl` -> `fmax+fmin` across 118 elements/iter).
- **Byte-identical?** Yes for all finite, infinite, and `±0.0` inputs, and preserves NaN propagation (only distinct NaN payload bits could differ if multiple distinct NaN payloads occur in one array, which standard IEEE arithmetic never distinguishes).
- **General compiler rule?** **Yes.** This is a stronger, proved-exact version of Astra's Rule A: in `bufferize.py`/C emission, track two one-bit value facts — `nonneg_zero_free` (produced by `fabs`, non-negative constants, or `0/1` boolean casts) and `bounds_nonzero` (finite constant `c != 0`) — and lower `scaly_maximum`/`scaly_minimum` and extrema recurrences to IEEE `fmax`/`fmin` whenever those facts hold. Lower `(double)(bool)` extrema directly to boolean `all`/`any`.

### 4. Eliminate dead upper-triangle assembly and duplicate diagonal/Cholesky recomputation (PIQP)

- **What it is.** In `factor_kkt_21_raw` (lines 5274–5600): (a) compute only the lower triangle `j <= i` of the 6×6 and 10×10 KKT diagonal blocks (cutting 488 length-6 dot products to 244), (b) fold `+ in_x_reg` directly into `j == i` instead of recomputing all 64 diagonal dot products in a second pass (lines 5323–5341 and 5590–5600), (c) eliminate the duplicate 6×6 Cholesky factorization emitted back-to-back inside the 9-block loop (lines 5377–5411 vs 5426–5456 — 15 `fdiv`, 5 `fsqrt`, and 30 MACs repeated 9×8 = 72 times because Clang failed to CSE across `out0[0]` and `s0`), and (d) compute only the 10 lower-triangle entries of the symmetric 4×4 Schur complement `L_B L_B^T`.
- **Mechanism on Cortex-A53.** Every double-precision `fdiv` and `fsqrt` takes ~18–20 non-pipelined cycles on Cortex-A53. Removing 135 `fdiv`s and 45 `fsqrt`s per factorization (1,080 `fdiv`s and 360 `fsqrt`s per solve) plus halving the 488 dot products directly eliminates ~7–9% of the entire solver's cycles.
- **Estimated payoff.** PIQP: **~9–11 points** (out of the 20.1% `factor_kkt_21_raw` share).
- **Byte-identical?** Yes.
- **General compiler rule?** **Yes, three distinct general rules:**
  1. *Lower-triangle demand propagation / static mask splitting*: when a masked array write `k[i,j] ? expr : 0` feeds only a lower-triangle consumer (such as Cholesky), restrict the loop domain to `j <= i` and drop dead upper-triangle stores.
  2. *Diagonal update fusion*: when a `diag(A) += d` scatter overwrites diagonal entries of a freshly assembled block, fuse the diagonal add into `j == i` instead of re-evaluating the dot product.
  3. *CSE of shared Cholesky factors across PD-status and factor outputs*: Scaly emitted Cholesky twice (once for the positive-definite status flag, once for the factor + `L_B` solve). Sharing the `Expr`/Range node before lowering eliminates the duplicate `sqrt`/`fdiv` tree by construction.

### 5. Split piecewise-indexed loops with static masks and integer `/k`, `%k` (PIQP)

- **What it is.** In `kkt_solve_23_raw` (lines 1023–1072, 8.75% of PIQP), split `for (i = 0..63)` into its three static pieces (`0..5`, `8 blocks × 6`, `54..63`), eliminating 5–6 unused dot products per row, integer `/6` and `%6`, and clamping masks. Similarly split `i_13 < 7` vs `i_13 == 7` in `kkt_solve_23_raw` lines 1331–1351 and `eval_A_xn_and_AT_xt_25_raw` lines 528–547, and vectorize the contiguous 4-row inner product in `float64x2_t`.
- **Mechanism on Cortex-A53.** Removes ~70% of the dot-product work, removes 64-bit integer divide/modulo overhead in the inner loop, and replaces scalar strided loads with two-wide NEON `ldp`/`fmla`.
- **Estimated payoff.** PIQP: **~7–9 points** (5–6 from lines 1023–1072, 2–3 from lines 1331–1351 and 528–547).
- **Byte-identical?** Yes.
- **General compiler rule?** **Yes.** Range domain splitting on concatenated/piecewise-indexed tensors: whenever a loop body branches on `i < C` or indexes `i / B, i % B` over a concatenation of static blocks, split the loop into the constituent block loops before code generation. Proof obligation: constant block boundaries (already known in Scaly's multistage tensor shapes).

### 6. Guarded NEON bound-check for ratio step-length minima (PIQP)

- **What it is.** In PIQP's four step-length pairs (`min(1.0, min_{ds[r] < 0} (-s[r] / ds[r]))`, lines 4403–4585), maintain a running upper bound `neg_acc_hi = -acc * (1 + 1e-9)` starting at `-1.000000001`. Check 4 entries at a time branchlessly in NEON: `need = (ds < 0) & !(s > ds * neg_acc_hi)`. Only execute the exact `-(s[r] / ds[r])` division on the ~2–4 entries per 120 where `need != 0` (with exact scalar fallback on `NaN`).
- **Mechanism on Cortex-A53.** Avoids ~90% of the 20-cycle `fdiv`s and avoids branch mispredictions on fluctuating signs of `ds`, while shrinking 4×437 = ~1,750 instructions of unrolled code to one 20-instruction NEON loop.
- **Estimated payoff.** PIQP: **~3–4 points** (most of the step-length minima share uncovered by the corrected compare attribution).
- **Byte-identical?** Yes (the conservative `1 + 1e-9` factor guarantees any entry that could beat `acc` — or is NaN/Inf/subnormal — executes the exact IEEE division; exact NaN fallback preserves NaN semantics).
- **General compiler rule?** **Borderline (pattern rule for ratio-test minima, or library primitive).** A compiler could match `min(C, min_r (d[r] < 0 ? -s[r]/d[r] : +Inf))` with finite positive `C`, proof obligation: `s[r] > (-d[r]) * acc * (1 + eps)` implies `-s[r]/d[r] > acc` under IEEE round-to-nearest. It is specialized to interior-point/simplex ratio tests, though those appear in every primal-dual QP/LP solver.

### 7. Hoist cheap stopping probe to `k = 0` + skip dead trajectory stores + pointer-swap carried state (TinyMPC)

- **What it is.** Because the two-entry probe only needs stage `k = 0` (`x[0], u[0], vnew[0], znew[0], v_old[0], z_old[0]`), evaluate it immediately after `k = 0` of the forward scan. When it fails and `iter < max_iter - 1` (36 of 39 iterations), run a fast path that: (a) never writes `result_x` or `result_u` (they are overwritten every iteration and only read after loop exit), (b) never loads `v_old` or `z_old` for `k >= 1`, and (c) swaps double-buffered slack pointers (`cur ^= 1`) instead of copying 80 + 38 doubles. Move the rare convergence/cap path into a `noinline` cold function so its live variables do not spill constants in the hot loop.
- **Mechanism on Cortex-A53.** Eliminates 118 double stores (`result_x, result_u`), 118 double copies (`v, z`), and 118 double loads per continuing iteration, and keeps all hot constants in the 32 NEON registers with zero spills.
- **Estimated payoff.** TinyMPC: **~5–8 points** of original time (on top of carry + fusion).
- **Byte-identical?** Yes.
- **General compiler rule?** **Partly general, partly loop-peeling heuristic.**
  - *Pointer-swapped double buffering* for `sc.where(done, old, new)` carries + materializing outputs only on exit: **100% general compiler rule** in `bufferize.py` (proof obligation: `old` is only read before the swap and returned if `done` is true; no aliasing with caller output buffers, satisfied by local stack working buffers).
  - *Dead non-carried output elimination (`result_x`, `result_u`)* when `done` is known false before `k = 1`: **general if combined with Rule B** when all probe indices lie in the peeled first step of a scan (here index 0 and 1 are both in `k = 0`!).
  - *Cold-path outlining (`noinline`)* for the convergence/exit branch of a `while_loop`: **100% general** in C codegen.

### 8. Pack stage-aligned state into cache-line AoS structs + cap loop unrolling to 2× (TinyMPC)

- **What it is.** Group `(g[4], y[2], s1[2])` into a 64-byte stage struct (`StageDual`, one Cortex-A53 cache line per stage) and `(v[4], z[2])` into a 48-byte double-buffered struct (`StageSlack`), and cap Clang's inner-loop unrolling to `#pragma clang loop unroll_count(2)`.
- **Mechanism on Cortex-A53.** Without the unroll cap, Clang 21 unrolled TinyMPC's fused loops by 9×, ran out of the 32 NEON registers, spilled constants/intermediates to `[sp]` every step, and scheduled all 9 serial `x -> u -> x_next` recurrences back-to-back before clipping. Capping at 2× eliminated every single stack spill (`0` stack refs in both inner loops), paired consecutive `d` stores into one `stp`, and halved `.text` (`6,852 -> 4,444 B`). Packing per-stage arrays into AoS reduces pointer registers from 8 to 3 and lets Clang emit 256-bit `ldp`/`stp` pairs.
- **Estimated payoff.** TinyMPC: **~3–5 points** (principally from preventing Clang's 9× over-unroll spills and preserving latency-shadow interleaving).
- **Byte-identical?** Yes.
- **General compiler rule?** **Yes.** Unroll capping (`#pragma clang loop unroll_count(2)` or `unroll(disable)` for fused scan bodies with >8 live vector constants on 32-register AArch64) is a straightforward target-aware codegen rule. Stage-AoS packing is a general layout pass for mapped stage arrays sharing the same horizon dimension `N`.

### 9. Factor `1 / rho` out of the backward pass + reassociate `e = q - K^T r` + store `-d` (TinyMPC, relaxed tier)

- **What it is.** Scale the entire backward Riccati recursion by `1 / rho = 1 / 100`: `p_tilde = p / 100`, `q_tilde = -xref - (vnew - g)`, `r_tilde = -2*uref - (znew - y)`, folding `-100 * Quu_inv` directly into the `d_k` coefficients so the backward pass stores `-d_k`. Reassociate `p_next = fmla(fmla(q_tilde - K^T r_tilde, a0, p01), a1, p23)`.
- **Mechanism on Cortex-A53.** Eliminates 59 multiplies by `100.0`, eliminates 19 outer multiplies by `Quu_inv`, eliminates 19 `fneg` + 19 `fsub` in the forward pass (shortening the `x -> u` latency chain by 8 cycles!), and shortens the backward `p -> p_next` dependency chain from 20 cycles to 12 cycles (15 `v.2d` ops/step instead of 20).
- **Estimated payoff.** TinyMPC (`ns-exact -> ns-relaxed`): **~4–6 points** of original time (~15–20% faster than `ns-exact`).
- **Byte-identical?** No (rounding changes by `<= 1e-15` on the 3 samples, `2.7e-12` after 500 iterations; iteration counts identical).
- **General compiler rule?** **Partially.** Reassociating `q + (A p) - (K^T r)` to `(q - K^T r) + A p` and folding a scalar negation (`-d`) across a producer-consumer boundary are general relaxed-FP rules (requiring a relaxed-FP flag). Discovering the global homogeneity scaling `p_tilde = p / rho` across a linear recurrence is **human/algebraic solver knowledge** (unless Scaly explicitly detects linear-homogeneity scaling of scan states).

### 10. Runtime zero-`xref` specialization (TinyMPC, relaxed tier)

- **What it is.** Check once before the ADMM loop whether `xref[0..79]` is identically zero (`~40` cycles once). If so, skip computing `s0`/`s2` and drop `qref[k] +` from the backward pass (`2` loads + `2` `fsub`s saved per stage × 19 = 38 loads + 38 FP ops per iteration).
- **Mechanism on Cortex-A53.** Cuts the backward loop from 29 insns/stage to 20 insns/stage (40 insns per 2 stages), saving ~76 cycles per iteration (~1.1 µs over 15 iterations).
- **Estimated payoff.** TinyMPC (`ns-relaxed`): **~1–1.5 points** of original time (~5–6% of `ns-relaxed`).
- **Byte-identical?** In `ns-exact` it would still be bit-identical (for `xref == 0`, `(-0.0) - 100*(v - g) == -(100*(v - g))`, except possibly `-0.0` sign when `v == g`), so we put it only in `ns-relaxed`.
- **General compiler rule?** **Domain / data-dependent specialization** (a compiler could emit a runtime all-zero fast path for any loop-invariant additive input array, but deciding which inputs are commonly zero is domain knowledge and duplicates loop code).

### 11. Ideas NOT implemented (and why)

1. **Certificate guard in PIQP (`p-guard`, ~9.5 points, byte-identical, general rule).** Already implemented and measured in `probes/headroom` (`1.105×` over `p-parent`). Additive with `ns-piqp`.
2. **Code-size reduction / outlining in PIQP `SCALY_KERNEL` *(not implemented beyond extrema/step-length)*.** Even after `ns-piqp` shrank `SCALY_KERNEL` from `136.7 KB` to `92.4 KB`, it is still `2.9×` larger than Cortex-A53's 32 KB 2-way L1I cache. Stopping Clang from inlining `returned_no_28_2_raw`, `numerics_no_29_2_raw`, and `first_factorization_no_22_2_raw` into one giant function — and adding `#pragma clang loop unroll(disable)` on the remaining `lanes_*` loops (lines 5844–6400) — would likely cut `SCALY_KERNEL` below 35–45 KB and save another **~3–6 points** from L1I miss reduction, **byte-identical** and a **100% general codegen rule** for small-L1I targets.
3. **PIQP relaxed tier: skip `sqrt(1 / z_reg)` in `G^T diag(1/z_reg) G` + pre-invert Cholesky diagonals *(not implemented)*.**
   - `factor_kkt_21_raw` computes `s1 = sqrt(1/z_reg)`, scales `s2 = G^T * s1`, and forms `s2 * s2^T` — paying 60 `fsqrt`s (1,200 cycles × 8 = ~10 µs) plus 480 multiplies just to avoid multiplying by `1/z_reg` inside the dot product. In a relaxed tier, `sum_r (G^T[i,r] * z_inv[r]) * G^T[j,r]` eliminates all 60 `fsqrt`s (**~0.6–1.0 points**).
   - Storing `1 / L_ii` (reciprocal diagonal of Cholesky factors) converts **158 `fdiv`s per `kkt_solve_23_raw` call** (15 calls × 158 = 2,370 `fdiv`s × ~15 extra cycles over `fmul` = **~35 µs = ~2 points**) and **24 `fdiv`s per `factor_kkt_21_raw` block** (8 × 9 × 24 = 1,728 `fdiv`s -> **~25 µs = ~1.4 points**) into 4-cycle `fmul`s! Total relaxed Cholesky/solve gain: **~4–5 points**. Cannot be byte-identical because `a * (1.0 / d)` differs by up to 1 ULP from `a / d`.
4. **PIQP relaxed tier: `lanes_156` harmonic-mean division rewrite (`1 / (1/(a+d) + 1/(b+d))`, line 5919) *(not implemented)*.** Line 5919 had 57 hits (~0.6%) doing **three vector `fdiv`s per 2 elements** (`b / ((b / x) + (b / y))`). Algebraically that is `(x * y) / (x + y)` — **1 `fdiv` instead of 3**, saving **~0.5–0.8 points** in a relaxed tier (not byte-identical).
5. **PIQP: fuse the 10+ consecutive length-60 `lanes_*` sweeps in `numerics_no_29_2_raw` and `returned_no_28_2_raw` (lines 4379–4538, 5844–5940) *(not implemented)*.** Currently PIQP executes ~25 separate passes over 60-double arrays per iteration, paying repeated loop overhead and store/load traffic on `s0..s15`. Fusing adjacent pointwise sweeps on the same length-60 domain is a **general Range fusion rule** worth an estimated **~3–5 points**, byte-identical.
6. **TinyMPC: 2-step / 4-step lookahead (recursive doubling) on the linear Riccati recurrences *(not implemented)*.** We analyzed `x_{k+2} = M^2 x_k + (M b_k + b_{k+1})` and proved it is **counterproductive on Cortex-A53**: once clip/dual and cost-prep are fused into the forward/backward loops, each stage has 13–17 `v.2d` FP ops = 26–34 cycles of FP-pipe throughput (Cortex-A53's NEON FP pipe is 64-bit wide, 2 cycles per `v.2d` op), which already exceeds the 12-to-20-cycle recurrence latency! Adding `M^2` lookahead ops would increase FP-pipe work and slow the loop down.
7. **TinyMPC: single-precision (`float32`) ADMM iterations with `float64` polish *(not implemented)*.** Doubles NEON lane width from 2 to 4, but changes rounding and risks iteration-count drift near the `1e-2` tolerance; out of scope for double-precision rules.

---

## Where I disagree with `astra/round4.md`

1. **TinyMPC ceiling (`1.47×–1.64×`, "no supported route to 2× yet") is far too pessimistic.**
   - Astra estimated `6–10` original points for register carries (`t-carry`) and `4–7` for clip/dual fusion (`t-fuse`). On the board, `headroom-t-carry` alone saved **18.7 original points** (`1.315×` over `t-parent`), and `headroom-t-all` already reached **1.99× over baseline** (`1.290 × 1.5425`).
   - Why the underestimate? Astra assumed "the floating-point dependency chain remains" and treated memory traffic as a modest fraction of the scans. In reality, promoting the carry ring to locals unlocked Clang's 2-wide NEON pairing across the two decoupled axes *and* removed store-to-load forwarding stalls on the in-order core.
   - More importantly, `astra/round4.md` missed **three large general compiler wins on TinyMPC**: (a) fusing cost-prep (`s5, s6, s7`) into the backward scan and clip+dual into the forward scan so independent FP ops hide inside the in-order recurrence latency bubbles, (b) using `fmax`/`fmin` for constant non-zero box clamps (cutting the 20-cycle `fcmgt/bsl` serial stall chain in `t-fuse`), and (c) hoisting the `k=0` probe to skip dead `result_x`/`result_u` stores and pointer-swapping `v`/`z` instead of copying. All three are **byte-identical** and push TinyMPC well past **3× over original baseline**!
2. **PIQP target (`1.2×–1.3×`) is also too conservative.**
   - Astra estimated only `2–4` points for scaling/assembly, `2–4` for solves, and `2–3` for residuals/stopping.
   - Checking the actual AArch64 disassembly revealed two huge wins Astra did not count: (a) **`factor_kkt_21_raw` literally executes the 6×6 Cholesky factorization TWICE per block** (Clang did not CSE `5377–5411` with `5426–5456` — 1,080 wasted `fdiv`s and 360 wasted `fsqrt`s!), (b) **step-length minima (`4403–4585`) execute ~1,700 `fdiv`s** that a guarded NEON bound check eliminates while staying byte-identical, and (c) **all 60 `fabs`-max loops are bit-identical under IEEE `fmax`** (since `fabs` never produces `-0.0`), cutting `SCALY_KERNEL` by 44 KB and directly relieving Cortex-A53's 32 KB 2-way L1I cache.
   - Combining `p-guard` (~9.5 points, measured `1.105×`) + `ns-piqp` (~25–30 points) + general pointwise loop fusion & L1I unroll control (~6–10 points) reaches **~1.65×–1.85× on PIQP in the exact tier** — and **~1.8×–2.0× in the relaxed tier**!
3. **Rule A (`fmax`/`fmin`) was dismissed too narrowly for exact semantics.**
   - `astra/round3.md` restricted Rule A to `max(abs(...))` feeding only a comparison. In fact, because `fabs` clears the sign bit (eliminating `-0.0` entirely) and constant non-zero bounds never tie with `±0.0`, IEEE `fmax`/`fmin` is **bit-identical** for *returned* `norm_inf` values too (all 60 `fabs`-max loops in PIQP) and for box clamps (all of TinyMPC's clipping).

---

## Honest estimate of best achievable speedup on Cortex-A53

All numbers are relative to the frozen `pilot` baseline (`TinyMPC: 101.3 / 88.0 / 74.7 µs`; `PIQP: 1.81 ms`).

| Solver | Tier | Projected speedup of current variants (over `pilot`) | Best achievable with general compiler rules | Best achievable hand-written C (north star) | What blocks going further |
| --- | --- | --- | --- | --- | --- |
| **TinyMPC** | **Exact** (byte-identical) | `ns-exact`: **~3.3×–3.8×** (`~27–31 µs` on s0; ~2.5×–2.9× over `t-parent`) | **~3.2×–3.7×** (nearly all of `ns-exact` is general rules!) | **~3.5×–4.0×** (`~25–29 µs`) | Cortex-A53's 64-bit NEON FP pipe throughput: exact arithmetic requires ~380 `v.2d` FP ops/iter × 2 cyc = ~760 cycles floor, plus loads/stores, `k=0` probe, init/exit copies, and final full-scan iteration. |
| **TinyMPC** | **Relaxed** (`1e-9`, same iters) | `ns-relaxed`: **~4.0×–4.6×** (`~22–25 µs` on s0; ~3.1×–3.6× over `t-parent`) | **~3.8×–4.3×** (without `1/rho` algebraic scaling and `xref==0` specialization) | **~4.2×–4.8×** (`~21–24 µs`) | Hard FP-pipe throughput floor: 285 backward + 323 forward `v.2d` FP ops = ~608 ops × 2 cyc = ~1,216 cycles/iter (~1.22 µs/iter × 15 = ~18.3 µs) + ~2.5 µs init/final/exit. Going much below 20 µs requires changing the algorithm (fewer ADMM iterations) or dropping to `float32`. |
| **PIQP** | **Exact** (byte-identical) | `ns-piqp` alone: **~1.35×–1.45×**; with `p-guard`: **~1.50×–1.62×** | **~1.65×–1.85×** (adding pointwise sweep fusion + L1I-aware unroll/inlining limits + `eval_G`/`eval_P` cleanup) | **~1.8×–2.0×** (`~0.9–1.0 ms`) | Inherent flat profile of PIQP (7 IPM steps × 8 factorizations + 15 KKT solves + 30 matrix-vector products + ~150 vector sweeps), non-pipelined 20-cycle `fdiv`/`fsqrt` in exact Cholesky/solves (~70 µs floor), and large code+data working set hitting the 32 KB L1I and shared 512 KB L2 caches. |
| **PIQP** | **Relaxed** (`1e-9`, same iters) | *(not built)* | **~1.8×–2.05×** (adding reciprocal Cholesky diagonals, `G^T D G` without `sqrt`, `(xy)/(x+y)` harmonic mean, FMA reassociation) | **~2.0×–2.3×** (`~0.8–0.9 ms`) | Once `fdiv`/`fsqrt` are mostly gone and `SCALY_KERNEL` fits in L1I, PIQP hits A53's 64-bit NEON throughput + L1D/L2 bandwidth across the ~150 vector operations and 15 banded solves per solve. Reaching 3×+ requires algorithmic changes (e.g. sparser/diagonal `G` representation or fewer IPM steps) or `float32`. |

## Could not verify locally

- **Board wall-clock speedups on the Raspberry Pi Zero 2 W**: all three batches (`north-star-ns-exact`, `north-star-ns-relaxed`, `north-star-ns-piqp`) are planned and ready to push/run, but actual Cortex-A53 timings (including L1I miss effects on PIQP and exact dual-issue/pipeline timing on TinyMPC) are unmeasured until run on the board.
- **PIQP dual-infeasibility certificate path**: verified on sample 0 and the primal-infeasible certificate input (`status = 3`), not on a dual-infeasible input.
- **Stack usage on AArch64 musl**: stack byte counts above are from the native macOS harness; AArch64 stack frames are slightly smaller/larger depending on callee-saved spills (easily verified when the board batches run).


---

## Follow-up: Board Results, Leave-One-Out Ablations, Exactness Audit, and `ns-piqp2`

### Board measurements from Round 1

All three Round 1 batches ran at 1000 MHz on the Raspberry Pi Zero 2 W, passed `Sample.check`, and matched their parents byte-for-byte (`ns-exact` and `ns-piqp`):

| Variant | Parent | Board ratio (`candidate / parent`) | Speedup vs parent | Speedup vs frozen `pilot` | Round 1 predicted range |
| --- | --- | ---: | ---: | ---: | --- |
| `ns-exact` | `t-parent` (`rule-b`) | **0.3614** (0.3588 / 0.3611 / 0.3644) | **2.767×** (78.5 → 28.0 µs on s0) | **3.57×** | 2.5–2.9× over `t-parent` (3.3–3.8× over pilot) |
| `ns-relaxed` | `t-parent` (`rule-b`) | **0.3203** (0.3174 / 0.3198 / 0.3236) | **3.122×** (24.8 µs on s0) | **4.03×** | 3.1–3.6× over `t-parent` (4.0–4.6× over pilot) |
| `ns-piqp` | `p-parent` (`pilot`) | **0.7228** [0.7208, 0.7244] | **1.384×** (1.831 → 1.325 ms) | **1.384×** | 1.35–1.45× over `p-parent` |

All new variants below are generated by [make_ablations.py](make_ablations.py) (keeping [make_variants.py](make_variants.py) and the frozen board-measured builds `ns-exact`, `ns-relaxed`, and `ns-piqp` untouched).

---

### 1. TinyMPC leave-one-out ablations (`nsx-*` vs `ns-exact`)

All 7 requested ideas are cleanly separable. One nuance to note when reading the board ratios: in `nsx-no-fuse-fwd`, unfusing clip-and-dual out of the forward scan into separate `t-fuse`-style loops forces the forward scan to store `result_x` and `result_u` to memory so the clip-and-dual loop can read them, so `nsx-no-fuse-fwd` necessarily pays trajectory store+reload traffic as well as losing recurrence latency-shadow overlap. Conversely, `nsx-no-skip` keeps forward+clip+dual fused and isolates storing `result_x`/`result_u` every iteration plus moving the probe to the end of the forward pass.

**Native verification:** Every `nsx-*` variant passed **6/6 byte-exact** checks against `t-parent`:
- Standard samples 0, 1, 2 (`f0c368639b0c2f8e`, `8fdd00f6058b5ba3`, `3347a765d95f0f5f`)
- 500-iteration cap (`status=2, iter=500`, SHA `8486d52dffa8ef20`)
- Synthetic non-zero `xref` (`status=0, iter=15`, SHA `9232a754acb8c0e4`)
- First-step convergence with unequal initial slacks `v != vnew`, `z != znew` (`status=0, iter=1`, SHA `49ffe78290ab0a47`)

| Variant / Batch (20 pairs vs `ns-exact`) | Seed | What is removed from `ns-exact` | AArch64 `.text` (B) | Hot loop change (from `llvm-objdump`) | Predicted ratio (`nsx / ns-exact`) |
| --- | ---: | --- | ---: | --- | ---: |
| `nsx-no-fuse-back` | 5211 | Cost prep unfused into separate `q_buf`/`r_buf` loops before backward scan | 4,460 | Back+cost `504 → 781` insns (`10×19 + 15×19 + 34×9`), cost prep no longer hides in 20-cycle `p` recurrence | **1.24** [1.20, 1.28] |
| `nsx-no-fuse-fwd` | 5212 | Clip+dual unfused into separate `t-fuse`-style loops (`fmax/fmin` kept) | 4,180 | Fwd+clip+dual `495 → ~715` insns, loses recurrence shadow + stores/reloads 118 trajectory doubles | **1.27** [1.22, 1.32] |
| `nsx-no-minmax` | 5213 | Clamps reverted to `t-parent`'s ordered compare-and-select (`scaly_maximum/minimum`) | 4,576 | Forward 2× loop `55 → 67` insns (`12 fmax/fmin → 24 fcm/bsl`, `+120` insns/iter) | **1.09** [1.06, 1.12] |
| `nsx-no-skip` | 5214 | `result_x`/`result_u` stored every iter; probe moved after forward `k=19` | 4,212 | Forward 2× loop `55 → 62` insns (`7 → 11` vector stores), backward `56 → 60` (`+~100` insns/iter, +59 128-bit stores) | **1.10** [1.07, 1.13] |
| `nsx-no-swap` | 5215 | Separate `slk_v`/`slk_vn` arrays copied under `if (!done)` instead of pointer swap | 4,604 | Adds 6-insn copy loop × 19 (`+114` insns/iter: 57 vector loads + 57 vector stores) | **1.09** [1.07, 1.12] |
| `nsx-no-pack` | 5216 | Flat SoA arrays (`g_buf, y_buf, v_buf, z_buf`) instead of AoS stage structs | 3,884 | Back `56 → 58` (`ld 12→10`), Fwd `55 → 55` (`ld 5→4, st 7→6`, 0 spills); SoA pairs more `ldp`/`stp` across `k, k+1` | **1.00** [0.98, 1.03] |
| `nsx-no-unroll-cap` | 5217 | All `#pragma clang loop` pragmas removed | 6,780 | Clang unrolls 9×: back `56 → 281` insns (**51 `[sp]` spills**), fwd `55 → 296` insns (**55 `[sp]` spills**) | **1.23** [1.18, 1.28] |

Note the surprising disassembly finding on `nsx-no-pack`: flat Structure-of-Arrays (SoA) actually lets Clang emit **fewer** load/store instructions (`ld 10` vs `12` in backward, `ld 4, st 6` vs `ld 5, st 7` in forward, still 0 spills, and `560 B` smaller `.text`) because adjacent stages `k` and `k+1` are contiguous and pair into 256-bit `ldp`/`stp` instructions. So AoS packing may turn out neutral (`~1.00×`), meaning Scaly likely does **not** need a layout-packing pass for TinyMPC once register carries, scan fusion, `fmax/fmin`, skip/swap, and unroll capping are in place!

---

### 2. PIQP leave-one-out ablations (`nsp-*` vs `ns-piqp`)

**Native verification:** Every `nsp-*` variant passed **2/2 byte-exact** checks against `p-parent` on sample 0 (`cc249d98aacc8052`) and the primal-infeasible certificate input (`status=3`, SHA `62c739364cb5b964`). Disassembly confirmed each ablation changes only its target symbol(s).

| Variant / Batch (40 pairs vs `ns-piqp`) | Seed | What is removed from `ns-piqp` | AArch64 `.text` (B) | Target AArch64 change vs `ns-piqp` | Predicted ratio (`nsp / ns-piqp`) |
| --- | ---: | --- | ---: | --- | ---: |
| `nsp-no-extrema` | 5301 | Original ordered `fabs`-max, clamped-max, and boolean loops + Clang unrolling | 169,600 (+43.3 KB) | `SCALY_KERNEL` `23,092 → 32,428` insns (`fmax 174→0`, `fcsel 288→1,902`) | **1.160** [1.14, 1.18] |
| `nsp-no-triangle` | 5302 | Full 6×6 / 10×10 assembly + separate diagonal `+ in_x_reg` pass in `factor_kkt` | 127,072 (+752 B) | `factor_kkt` `1,908 → 2,096` insns, restores 488+ length-6 dot products × 8 calls | **1.065** [1.055, 1.075] |
| `nsp-no-chol-share` | 5303 | Duplicated 6×6 Cholesky factorization restored inside `factor_kkt` 9-block loop | 126,736 (+416 B) | `factor_kkt` `1,908 → 2,012` insns (`+15 fdiv`, `+5 fsqrt` per block × 72 = +1,080 `fdiv`, +360 `fsqrt`) | **1.033** [1.028, 1.038] |
| `nsp-no-split` | 5304 | Unsplit `i_4 = 0..63` RHS loop with `/6`, `%6` in `kkt_solve` + unsplit `eval_A` L528 | 125,920 (-400 B) | `kkt_solve` restores L1023–1072 (4.01% baseline bucket), `eval_A` `868 → 916` insns | **1.048** [1.038, 1.058] |
| `nsp-no-steplen` | 5305 | Original 4 scalar step-length minimum pairs (removes `ns_step_alpha_pair`) | 132,988 (+6.7 KB) | `SCALY_KERNEL` `23,092 → 24,904` (`+120` static `fdiv`, `+2,384` executed `fdiv`s on s0) | **1.050** [1.042, 1.058] |
| `nsp-no-recovery` | 5306 | Original `s0`/`s1` memory-accumulating recovery loops in `kkt_solve` (L1308–1467) | 127,936 (+1.6 KB) | `kkt_solve` `1,440 → 1,844` insns (restores `s0`/`s1` store-reload loops, ~6.2% baseline) | **1.050** [1.042, 1.058] |

---

### 3. Exactness audit responses (addressing `astra/round6.md` and `round6-native.txt`)

#### A. Guarded step-length minimum (`ns_step_alpha_pair`): signed-zero counterexample, fix, `fdiv` trace, and cost

- **Reproduction (`verify/test_exactness.c`):** On `s0 = [+0.0, -0.0, 1.0, ...]`, `ds0 = [-1.0, -1.0, +1.0, ...]`, `s1 = [1.0, ...]`, `ds1 = [+1.0, ...]`:
  - Original Scaly scan: `r=0` gives `-(+0.0 / -1.0) = +0.0`, `r=1` gives `-(-0.0 / -1.0) = -0.0`; `+0.0 < -0.0` is false so the last tie wins (`a0 = -0.0`), returning **`0x8000000000000000`** (`-0.0`).
  - Old `ns_step_alpha_pair` in `ns-piqp`: updated on strict `cand < acc`, leaving `acc = +0.0`, returning **`0x0000000000000000`** (`+0.0`). Reproduced!
- **Fix (implemented in `PIQP2_STEP_HELPER` in [make_ablations.py](make_ablations.py) and included in `ns-piqp2`; frozen `builds/ns-piqp` left unchanged so Round 1 and `nsp-*` baselines stay immutable):**
  1. Add `if (__builtin_expect(acc == 0.0, 0)) goto exact_scalar;` before `return acc * 0.99;`. Because IEEE 754 binary64 has a unique bit representation for every finite non-zero value and `NaN` already jumps to `exact_scalar`, the only possible tie with distinct bits is `+0.0` vs `-0.0` (where `acc == 0.0` is true for both signs).
  2. Replace `neg_acc_hi = acc * -1.000000001` with exact `neg_acc = (acc > 0.0) ? (-acc) : 0.0` (Clang folds this into a single `fminnm` against `0.0`). As Astra confirmed, for any representable `s > fl((-d) * a)` in round-to-nearest-even, `s >= nextup(fl((-d) * a)) > (-d) * a` (exact real inequality), so `fl(-(s/d)) >= a` holds for all binary64 numbers including subnormals.
  3. Add the inner lane guard `if (d < 0.0 && !(s > d * neg_acc))` inside a flagged 4-element group so non-flagged negative lanes in the same group do not divide.
- **Verification (`verify/test_exactness.c`):** 11/11 edge cases pass bit-for-bit against original Scaly: `[+0, -0]` (`8000000000000000`), `[-0, +0]` (`0000000000000000`), cross-array `a0=-0, a1=+0` and `a0=+0, a1=-0`, negative `s` followed by NaN, two distinct NaN payloads, signaling NaN (`sNaN`), `Inf / -Inf`, subnormal ratios, negative `acc` followed by `-Inf/-Inf`, and `d = -Inf` with finite `s`.
- **Actual `fdiv` trace on PIQP sample 0 (`verify/trace_divs` across all 28 calls):**
  - `p-parent` (original): **2,724 `fdiv`s** (97.3 / call).
  - Old `ns-piqp` (flagged 4-element group divided all negative lanes): **340 `fdiv`s** (12.1 / call, 3.0 flagged groups / call, **-87.5%**).
  - Fixed `ns_step_alpha_pair` (with inner lane guard): **70 `fdiv`s** (**2.5 / call**, matching the exact 70 minimum updates — **-97.4%** vs `p-parent`, zero wasted divisions!).
- **Cost of the fix (AArch64 `zig cc -mcpu=cortex_a53 -O3`):**
  - Minimal signed-zero fix alone (`if (acc == 0.0) goto exact_scalar;`): `145 → 148` static insns (**+12 B**, +2 executed instructions `fcmp d, #0.0; b.eq` once at exit ≈ **0.01% of PIQP**).
  - Full fix (with exact `-acc` and inner lane guard, as used in `ns-piqp2`): `145 → 149` static insns (**+16 B**, `580 → 596 B`), while eliminating **270 `fdiv`s** (~5,100 cycles ≈ **5 µs** saved on sample 0) — net **faster** than the unfixed version!

#### B. Exactness taxonomy for `fmax`/`fmin` (`__builtin_elementwise_maximum`/`minimum`) and NaN-lane test

Scaly's ordered max (`((acc != acc) || (v < acc)) ? acc : v`) preserves the **first NaN in source order with its exact bit pattern (including signaling-NaN quiet bit 51 unmodified)**. Hardware `FMAX` (`__builtin_elementwise_maximum`) propagates NaNs (unlike C99 `fmax`/`FMAXNM`, which drops a lone NaN), **quiets** signaling NaNs, and in a 2-lane / 2-way interleaved vector reduction can return a later lane's NaN payload over an earlier lane's payload.

Precise bit-exactness classification by use site:

| Use category | Bit-exact with bare `FMAX`/`FMIN`? | Condition / required fix for 100% bit-exactness |
| --- | --- | --- |
| **Comparison-only `fabs`-max** (only feeds `< / <= / > / >=`, never returned or stored to state) | **Yes** | All NaNs compare unordered (`false`) regardless of payload or quiet/signaling bit (under standard non-trapping FP). Examples: TinyMPC stopping tests, PIQP certificate threshold checks. |
| **Boolean-cast min/max (`(double)(cond)`)** | **Yes** (when `N >= 1`) | Operands are strictly `0.0` or `1.0` (no `-0.0`, no NaN). Requires compile-time `N >= 1` proof (or empty-loop guard returning `±INFINITY`). |
| **Clamps with finite non-zero constant bounds** (`min(hi, max(lo, t))`, `lo < hi`, `lo != 0`, `hi != 0`) | **Yes** if `t` cannot be a raw `sNaN` | No `±0.0` tie and only one variable operand (no two-NaN payload choice). In TinyMPC, `t = x + g` and `t = u + y` are results of `fadd`, which already quiet any `sNaN` before the clamp. If `t` were a raw unoperated input load, `FMAX`/`FMIN` would quiet an `sNaN`. |
| **Returned or state-propagating `fabs`-max norms** (e.g., PIQP `info_primal_res`, `info_dual_res`, `info_primal_res_reg`, `info_dual_res_reg`, `rho`/`delta` updates) | **No** (for multi-NaN payloads or raw `sNaN`) | **Fix:** Append a 2-instruction cold NaN replay right after the vectorized loop: `if (__builtin_expect(acc != acc, 0)) { /* exact scalar ordered loop */ }`. Zero hot-loop change; costs 1 `fcmp` + 1 untaken `b.vs` per norm. |

- **Native NaN-lane tests (`verify/test_exactness.c`, `verify/test_snan.c`, and end-to-end PIQP on `preconditioner__delta_inv`):**
  - Standalone `fabs`-max64 with `a[1] = qNaN(0x111)` (lane 1) and `a[4] = qNaN(0x222)` (lane 0): original returns `7ff8000000000111`, bare vectorized `FMAX` returns `7ff8000000000222`, vectorized `FMAX` + cold NaN replay returns `7ff8000000000111`.
  - Standalone `noinline` `fabs`-max64 with `a[7] = sNaN(0x055)` (`7ff0000000000055`): original returns `7ff0000000000055`, bare vectorized `FMAX` quiets it to `7ff8000000000055`, vectorized `FMAX` + cold NaN replay returns `7ff0000000000055`.
  - **End-to-end PIQP test** injecting `preconditioner__delta_inv[1] = qNaN(0x111)` and `preconditioner__delta_inv[4] = qNaN(0x222)` (feeding returned dual residual outputs `out[20,21,24,25,29]`):
    - `p-parent`: SHA `a6f59fa777a8927d`, returned norms = `7ff8000000000111`.
    - `ns-piqp` (bare `FMAX`): SHA `1ce7a72dfb046066`, returned norms = `7ff8000000000222` (reproduced lane-swapped NaN payload!).
    - `ns-piqp2` (with cold NaN replay): SHA `a6f59fa777a8927d`, returned norms = `7ff8000000000111` (**100% bit-exact**!).

#### C. Zero-trip check for Boolean reductions

Every rewritten boolean reduction in `piqp_sparse_multistage_solve.c` has a strictly positive compile-time constant trip count:
- **13 `bool_min` loops:** `L1717` (`n=64`), `L1722` (`n=44`), `L1727` (`n=60`), `L1841` (`n=64`), `L1846` (`n=44`), `L1851` (`n=60`), `L1858` (`n=64`), `L1863` (`n=44`), `L1868` (`n=60`), `L7400` (`n=60`), `L7405` (`n=60`), `L7437` (`n=60`), `L7442` (`n=60`).
- **2 `bool_max` loops:** `L6292` (`n=60`), `L6297` (`n=60`).

None can have zero trips. A general compiler rule must require a statically proved `trip_count >= 1` (or emit `n == 0 ? (±INFINITY) : (double)acc` for dynamic bounds).

---

### 4. Remaining PIQP time after `p-guard + ns-piqp`, and Tier-2 `ns-piqp2`

After `ns-piqp` (`1.325 ms`, `-27.7%` of `p-parent`) and `p-guard` (`~7.0%` incremental after overlap with `ns-piqp`'s certificate extrema and `eval_A`, bringing `ns-piqp + p-guard` to **`~1.19–1.20 ms`** = `~65%` of `p-parent`), the remaining `~1.20 ms` breaks down roughly as:
1. **Band Cholesky & KKT triangular solves (~14–16% of `p-parent`, `~260–290 µs`):** single 6×6 Cholesky × 9 + 10×10 Cholesky (× 8 factorizations) + 244 length-6 dot products in `factor_kkt`, plus 15 calls to 6×6/10×10 triangular solves in `kkt_solve` (exact `fdiv`/`fsqrt` floor).
2. **Consecutive length-60/64/44 pointwise sweeps in `numerics_no_29_2_raw`, `returned_no_28_2_raw`, and `SCALY_KERNEL` (~14–17% of `p-parent`, `~260–310 µs`):** ~150 separate `lanes_*` loops per solve, including 31 consecutive length-60 sweeps around the two KKT solves (`L4284–4616`), 24 in `SCALY_KERNEL` (`L7479–7583`), and 34 in `returned_no_28_2_raw` (`L6028–6450`).
3. **Instruction-cache footprint / misses (~5–8% of `p-parent`):** in `ns-piqp`, `SCALY_KERNEL` is still **92,368 B** (`2.9×` Cortex-A53's 32 KB 2-way L1I) because Clang inlines `first_factorization_no/yes`, `numerics_yes`, and unrolls ~150 `lanes_*` loops by 4×–8×.
4. **Certificate carry ring-buffer copies (`L7463–7478`, ~2.6% of `p-parent`, `~47 µs`):** 4 scalar loops copying 228 doubles per outer iteration while re-evaluating the 6-compare `v456` and `s118`/`s22` flags inside every loop.
5. **Residual matrix-vector products `eval_A` + `eval_P` + `eval_G` (~4.5% of `p-parent`, `~80 µs`), `solve_check_finite`, initialization, and ABI/control (~8–10%).**

Because items (2) + (3) + (4) + `eval_G` + `p-guard` comfortably exceed 5% even beyond `p-guard` alone (predicted **~7–12% beyond `ns-piqp + p-guard`**, and **~16–22% faster than `ns-piqp`**), we built **`ns-piqp2`** (100% byte-identical to `p-parent`) combining:
- Full `ns-piqp` bundle + **both exactness fixes** (signed-zero fallback + inner lane guard in `ns_step_alpha_pair`, cutting `fdiv`s `340 → 70`; cold NaN replay on all 61 `fabs`-max loops)
- **`p-guard`** (certificate guard from `probes/headroom`) + **hoisted certificate carry copies** (`L7463–7478` → compact NEON vector copies when `!v453 && !v455`) + hoisted `if (!v456)` around `lanes_146..149` (`L7560–7583`)
- **L1I footprint shrinkage:** `__attribute__((noinline))` on cold functions (`first_factorization_no_22_2_raw`, `first_factorization_yes_27_2_raw`, `numerics_yes_30_2_raw`, `solve_refine_4_raw`) + `#pragma clang loop unroll(disable)` on all remaining `lanes_*` loops (`164` loops capped)
- **Fused consecutive length-60 sweeps in `numerics_no_29_2_raw`:** 31 consecutive length-60 loops fused into **5 compact NEON loops** (eliminating `s2, s4, s5, s7, s9, s10, s11` intermediate stack traffic around both KKT solves)
- **Register-resident NEON `eval_G_xn_and_GT_xt_26_raw` (`out0`):** drops `eval_G` from `2,156 → 1,272 B` (`-41%`).

**Resulting AArch64 `.text` reduction:**
- `p-parent`: `180,492 B` (`SCALY_KERNEL` = `136,736 B`)
- `ns-piqp`: `126,320 B` (`SCALY_KERNEL` = `92,368 B`)
- `ns-piqp2`: **`82,064 B`** (**-35.0% vs `ns-piqp`, -54.5% vs `p-parent`**; `SCALY_KERNEL` = **`37,656 B`**, `-59.2%` vs `ns-piqp` and `-72.5%` vs `p-parent`, with cold paths placed out of the hot loop).

**Native verification of `ns-piqp2`:**
- `native-north-star-ns-piqp2` (`board.py check --local`): 4/4 blocks pass `Sample.check`.
- **Byte-identical to `p-parent`** on sample 0 (`cc249d98aacc8052`), primal-infeasible input (`status=3`, `62c739364cb5b964`), AND the end-to-end distinct-lane NaN test (`preconditioner__delta_inv[1]=qNaN(111), [4]=qNaN(222)`, SHA `a6f59fa777a8927d`).

**Predicted board ratio (`ns-piqp2 / ns-piqp`):** **`0.81` [0.78, 0.84]** (~**1.23×** faster than `ns-piqp`, ~**1.71×** over `p-parent`, `1.831 → ~1.07 ms`).

---

### Complete table of planned follow-up board batches (frozen, not pushed or started)

All 14 batches use `--warmup-ms 500 --calls 64 --timeout 30`.

| Batch name | Baseline | Candidate | Pairs / sample | Seed | Blocks | Native verification | Predicted ratio (`cand / base`) |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: |
| `nsx-no-fuse-back` | `ns-exact` | `nsx-no-fuse-back` | 20 | 5211 | 120 | 6/6 byte-exact vs `t-parent` | **1.24** [1.20, 1.28] |
| `nsx-no-fuse-fwd` | `ns-exact` | `nsx-no-fuse-fwd` | 20 | 5212 | 120 | 6/6 byte-exact vs `t-parent` | **1.27** [1.22, 1.32] |
| `nsx-no-minmax` | `ns-exact` | `nsx-no-minmax` | 20 | 5213 | 120 | 6/6 byte-exact vs `t-parent` | **1.09** [1.06, 1.12] |
| `nsx-no-skip` | `ns-exact` | `nsx-no-skip` | 20 | 5214 | 120 | 6/6 byte-exact vs `t-parent` | **1.10** [1.07, 1.13] |
| `nsx-no-swap` | `ns-exact` | `nsx-no-swap` | 20 | 5215 | 120 | 6/6 byte-exact vs `t-parent` | **1.09** [1.07, 1.12] |
| `nsx-no-pack` | `ns-exact` | `nsx-no-pack` | 20 | 5216 | 120 | 6/6 byte-exact vs `t-parent` | **1.00** [0.98, 1.03] |
| `nsx-no-unroll-cap` | `ns-exact` | `nsx-no-unroll-cap` | 20 | 5217 | 120 | 6/6 byte-exact vs `t-parent` | **1.23** [1.18, 1.28] |
| `nsp-no-extrema` | `ns-piqp` | `nsp-no-extrema` | 40 | 5301 | 80 | 2/2 byte-exact vs `p-parent` | **1.160** [1.14, 1.18] |
| `nsp-no-triangle` | `ns-piqp` | `nsp-no-triangle` | 40 | 5302 | 80 | 2/2 byte-exact vs `p-parent` | **1.065** [1.055, 1.075] |
| `nsp-no-chol-share` | `ns-piqp` | `nsp-no-chol-share` | 40 | 5303 | 80 | 2/2 byte-exact vs `p-parent` | **1.033** [1.028, 1.038] |
| `nsp-no-split` | `ns-piqp` | `nsp-no-split` | 40 | 5304 | 80 | 2/2 byte-exact vs `p-parent` | **1.048** [1.038, 1.058] |
| `nsp-no-steplen` | `ns-piqp` | `nsp-no-steplen` | 40 | 5305 | 80 | 2/2 byte-exact vs `p-parent` | **1.050** [1.042, 1.058] |
| `nsp-no-recovery` | `ns-piqp` | `nsp-no-recovery` | 40 | 5306 | 80 | 2/2 byte-exact vs `p-parent` | **1.050** [1.042, 1.058] |
| `north-star-ns-piqp2` | `ns-piqp` | `ns-piqp2` | 60 | 5310 | 120 | 3/3 byte-exact + `Sample.check` | **0.81** [0.78, 0.84] |
