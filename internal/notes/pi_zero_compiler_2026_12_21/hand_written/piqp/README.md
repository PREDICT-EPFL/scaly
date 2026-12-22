# Hand-written C for the quadcopter PIQP cell, and the compiler rules it suggests

Everything here ran on the laptop. The Raspberry Pi was not contacted. No tracked file and no existing study file was changed, and no batch was sent.

**Predicted results.** All cycle counts and ratios below come from a timing model unless marked "board".

- `nsq-exact` takes 0.330 of `quad-base`'s time (about 3.0x faster), with identical output bytes.
- `nsm-exact` takes 0.794 of `ns-piqp2`'s time, with identical output bytes. With the board's 1.654x for `ns-piqp2`, that is about 2.1x over the masses baseline.
- Two small mechanical rules, applied by script to the compiler's current best output, give 0.891 on the quadcopter and 0.772 on masses. No hand-written kernel is involved. They are the cheapest next step.

The model has never been checked against a board time for the quadcopter, because none existed. It was fitted on masses and TinyMPC. Run `nsq-exact` first: it tests the model as well as the code.

## 1. Planned batches and predictions

All use `--warmup-ms 500 --calls 64 --timeout 30`. 23 batches, 4,400 blocks. The ratio is candidate time / parent time; three values are samples 0, 1, 2.

| Batch | Parent | Pairs | Seed | Predicted ratio | Reason |
|---|---|---:|---:|---|---|
| `nsq-exact` | `quad-base` | 60 | 6101 | **0.330** (0.328 / 0.333 / 0.328) | all ideas together; I would accept 0.32 to 0.37 |
| `nsq-no-tile` | `nsq-exact` | 40 | 6201 | **1.61** (1.61 / 1.60 / 1.62) | Cholesky and the 16x12 triangular solve go back to one dot product at a time |
| `nsq-no-regacc` | `nsq-exact` | 40 | 6202 | **1.29** (1.29 / 1.29 / 1.29) | products load and store every partial sum |
| `nsq-no-split` | `nsq-exact` | 40 | 6203 | **1.13** (1.12 / 1.14 / 1.12) | P times x goes back to full squares with masks |
| `nsq-no-ahead` | `nsq-exact` | 40 | 6204 | **1.11** (1.11 / 1.11 / 1.11) | loads sit next to their use and the core waits |
| `nsq-no-kkt` | `nsq-exact` | 40 | 6205 | **1.11** (1.11 / 1.10 / 1.11) | generated right-hand side and substitution |
| `nsq-no-rules` | `nsq-exact` | 40 | 6206 | **1.15** (1.16 / 1.14 / 1.16) | starts from `quad-base` instead of `quad-final`, so rules B to J are missing |
| `nsq-keep-fill` | `nsq-exact` | 40 | 6207 | **1.15** (1.15 / 1.15 / 1.16) | puts back zero fills that nothing reads |
| `nsq-no-unswitch` | `nsq-exact` | 40 | 6208 | **1.05** (1.05 / 1.05 / 1.05) | element-by-element selects on a fixed condition |
| `nsq-no-restrict` | `nsq-exact` | 40 | 6209 | **1.05** (1.05 / 1.05 / 1.05) | loads cannot move above stores |
| `nsq-no-tri` | `nsq-exact` | 40 | 6210 | **1.03** (1.03 / 1.03 / 1.03) | full Schur square; tiled products are already cheap |
| `nsq-no-fuse` | `nsq-exact` | 40 | 6211 | **1.015** (1.01 / 1.02 / 1.02) | A x and A' y read the matrix separately; may be inside the noise |
| `nsq-rule-both` | `quad-final3` | 40 | 6212 | **0.891** (0.89 / 0.89 / 0.89) | rules 2 and 3 below, on compiler output |
| `nsq-rule-restrict` | `quad-final3` | 40 | 6213 | **0.913** (0.91 / 0.91 / 0.91) | rule 2 only |
| `nsq-rule-unswitch` | `quad-final3` | 40 | 6214 | **0.977** (0.98 / 0.98 / 0.98) | rule 3 only |
| `nsm-exact` | `ns-piqp2` | 60 | 6301 | **0.794** | four ideas, listed next |
| `nsm-no-gram` | `nsm-exact` | 40 | 6302 | **1.080** | matrix assembly one dot product at a time |
| `nsm-no-rhs` | `nsm-exact` | 40 | 6303 | **1.041** | right-hand side with masks and unused dot products |
| `nsm-no-unswitch` | `nsm-exact` | 40 | 6304 | **1.047** | as on the quadcopter |
| `nsm-no-restrict` | `nsm-exact` | 40 | 6305 | **1.081** | as on the quadcopter; many short loops that store then load |
| `nsm-rule-both` | `nsm-final3` | 40 | 6306 | **0.772** | rules 2 and 3 on compiler output |
| `nsm-rule-restrict` | `nsm-final3` | 40 | 6307 | **0.848** | rule 2 only |
| `nsm-rule-unswitch` | `nsm-final3` | 40 | 6308 | **0.913** | rule 3 only |

`nsm-final3` is the masses cell of `final3` on its own, because `plan` requires both builds to hold the same cells. Its machine code is byte-equal to `final3`'s. The masses cell has one sample.

If board time is short, run `nsq-exact`, `nsm-exact`, `nsq-rule-both`, `nsm-rule-both`, `nsq-no-tile`, `nsq-no-regacc` and `nsq-keep-fill`.

**Board profile requested:** `nsq-exact` and `quad-final3`. There is no board profile of the quadcopter cell, and these two would check the model function by function.

**An extra prediction for your queue 17.** The same model says switching unrolling off for the whole file makes both PIQP cells slower, although the code gets much smaller:

| Extra flag | quadcopter, all rules | masses, all rules | quadcopter baseline | masses baseline |
|---|---:|---:|---:|---:|
| `-fno-unroll-loops` | 1.44 | 1.55 | 1.40 | 1.74 |
| `-Os` | 1.39 | 1.45 | | |

Sample 0 only. Unrolling is what puts distance between a load and its use on this core. If the board disagrees, the model undervalues instruction-cache misses, and the ablations that change code size need rereading.

## 2. How the hot spots were found

[sim/sim.py](sim/sim.py) runs the real A53 machine code under the Unicorn emulator, records every instruction and address, and replays the trace through a small in-order timing model ([sim/a53sim.c](sim/a53sim.c)): two-wide issue, latencies, caches, branch prediction and the divider. Against 28 board medians, PIQP masses points are within 2.5%, except `ns-piqp2` at +4.5%. TinyMPC is mostly within 6%.

`quad-base`, sample 0, 9.48M cycles: `factor_kkt` 23.4% (more than half of it in the 12x12x16 Schur product, which stores and reloads its partial sums), `kkt_solve` 12.0%, `eval_P` 10.9%, the 16x12 triangular solve 10.8%, the 16-wide Cholesky 8.9%, the numerics sweep 8.4%, `memset` 5.4%, `eval_A` 5.3%. Instruction-cache misses are only 1.3%.

`nsq-exact`, 3.11M cycles: numerics sweeps 18%, triangular solve 13%, Cholesky 11%, and nothing else above about 6%. Division and square root occupy 0.70M cycles, 23% of the total.

## 3. Verification

| What | Result |
|---|---|
| `nsq-exact` and 11 ablations, A53 machine code under Unicorn | same bytes as `quad-base` on 3 samples and 7 extra inputs, each |
| `nsq-rule-*` (3) | same bytes on 3 samples and the 7 extra inputs |
| `nsm-exact`, 4 ablations, `nsm-rule-*` (3) | same bytes as `p-parent` on the sample and 7 extra inputs, each |
| All 23 variants compiled natively | `check --local` passes; one output hash per sample across both variants |
| Per-function test of old against new kernels, both compilers | no difference in any non-NaN value |
| Factor upper triangles filled with NaN before use | outputs unchanged, so nothing reads them |

The extra inputs, with the status each one reaches on the quadcopter: benchmark problem as a control (0), primal infeasible (3), dual infeasible (4), NaN payloads 0x111 and 0x222 in lanes 1 and 4 of `preconditioner__delta_inv` (2, after 250 iterations), one NaN in the constraint matrix (5), one NaN in the cost (5), one infinity in the cost (5). The infeasible ones follow `rule-e2/scripts/quad_certificates.py` and keep the benchmark's sparsity.

**Where "identical" depends on the compiler.** The C allows a multiply and an add to be fused into one rounding, and clang decides. In the frozen A53 binary its vectoriser un-fused one place, the 24-term products with the first stage's 16x24 block. Apple's compiler fuses them. So `quad-base` itself rounds differently on the laptop and on the board. My kernels follow whichever binary is the reference (`NSQ_MA` in [kernels_solve.c](kernels_solve.c)). A new clang version could move this boundary with no change in Scaly.

**One incident.** While testing the division idea I changed the kernel file after the verified builds, and briefly regenerated the 12 `nsq-*` sources wrongly. I restored them and compared all 12 hashes with those recorded before. The source hashes in every planned payload match the current `generated/` files.

## 4. Code size and stack

Bytes. "Stack" is the worst case over the call graph of the A53 build. The harness column is what the native run measured.

| Build | Kernel text | Stack | Harness stack | Native time ratio |
|---|---:|---:|---:|---:|
| `quad-base` | 144,032 | 38,672 | 35,576 | 1 |
| `quad-final3` | 142,464 | 39,088 | | |
| `nsq-rule-restrict` | 133,104 | 39,376 | 37,280 | 0.736 |
| `nsq-rule-unswitch` | 136,112 | 39,168 | 35,696 | 0.725 |
| `nsq-rule-both` | 126,632 | 39,408 | 36,256 | 0.720 |
| **`nsq-exact`** | **102,364** | 39,392 | 35,880 | 0.465 |
| `nsq-no-tile` | 106,588 | 39,392 | | 0.584 |
| `nsq-no-regacc` | 105,260 | 40,256 | | 0.545 |
| `nsq-no-split` | 102,468 | 39,328 | | 0.516 |
| `nsq-no-ahead` | 101,148 | 39,344 | | 0.464 |
| `nsq-no-kkt` | 113,004 | 39,136 | | 0.477 |
| `nsq-no-rules` | 118,316 | 38,976 | | 0.641 |
| `nsq-keep-fill` | 102,556 | 39,392 | | 0.483 |
| `nsq-no-unswitch` | 108,812 | 39,312 | 36,856 | 0.490 |
| `nsq-no-restrict` | 106,460 | 39,296 | | 0.465 |
| `nsq-no-tri` | 102,300 | 39,392 | | 0.479 |
| `nsq-no-fuse` | 108,556 | 39,392 | | 0.470 |
| `p-parent` | 180,492 | 46,304 | 44,784 | 1 |
| `ns-piqp2` | 82,064 | 47,296 | | |
| `final3`, masses | 147,876 | 46,160 | | |
| `nsm-rule-restrict` | 145,784 | 47,152 | 44,640 | 0.589 |
| `nsm-rule-unswitch` | 133,332 | 46,000 | 45,592 | 0.560 |
| `nsm-rule-both` | 129,384 | 46,368 | 45,648 | 0.554 |
| **`nsm-exact`** | **74,560** | 47,024 | 43,456 | 0.461 |
| `nsm-no-gram` | 75,008 | 47,024 | 43,088 | 0.460 |
| `nsm-no-rhs` | 73,984 | 47,376 | 43,456 | 0.461 |
| `nsm-no-unswitch` | 81,840 | 47,648 | 43,472 | 0.469 |
| `nsm-no-restrict` | 76,464 | 47,056 | 43,536 | 0.461 |

**No variant grows text or stack by more than 10% over its baseline.** Text shrinks everywhere; the largest stack growth is 4.8%. Two ablations are more than 10% larger than `nsq-exact` itself: `nsq-no-kkt` (+10.4%) and `nsq-no-rules` (+15.6%).

Native ratios are a rough check only. The laptop core reorders instructions, so it shows nothing for `restrict` or look-ahead loads.

## 5. Ranked compiler rules

Payoffs are shares of solve time from the model. "On output" means applied to `final3`/`quad-final3`. "Ablation" means the slowdown when the idea is removed from the fast hand-written code. The two do not add up.

### Rule 1. Keep partial sums in registers and compute several outputs at once

- **Mechanism.** A multiply-add result takes about 7 cycles, or 4 into another accumulation, but one can start every cycle or two. One dot product at a time waits on itself. A 4x4 tile has enough independent sums to fill the wait, and reuses each loaded pair four times. Partial sums kept in memory also pay a load and a store per term.
- **Payoff.** Quadcopter: the largest item. In `nsq-rule-both` the factorization, its triangular solve and its Cholesky calls take 4.08M of 7.06M cycles; the hand-written versions take about 1.12M, helped by rules 4, 6 and 7. Ablations 1.61 (tiles) and 1.29 (register sums). Masses: ablations 1.08 and 1.04, because its blocks are 6 to 10 wide.
- **General rule.** For a loop nest whose outputs are independent reductions over the same axis, unroll the output axes by a tile that fits the registers and put the reduction axis innermost. Local proof for products. Cholesky and triangular solve need a recognised form, which Scaly has because it emits them itself.
- **Proof.** Every output keeps its own order of terms, accumulator split (even/odd where present) and multiply-add boundaries. Outputs of one tile do not read each other, or the dependent part is done in order at the tile's edge. The first failing pivot is still the one reported. Tile sums fit in 32 vector registers.
- **Must not fire.** A prefix sum or an in-place update, where one output reads another. A single long dot product: splitting it reorders the sum.
- **Where.** Range scheduling (`passes/range/schedule.py`) chooses the tile. `_Bufferize` emits local sums. Cholesky and triangular solve change in their own lowering. This generalises `SCALY_EXP_LOCAL_CARRIES`, which covers only small scan carries.

### Rule 2. Declare internal pointer arguments as non-overlapping

- **Mechanism.** Without `restrict`, clang must assume any store may change any later load. In unrolled loops it cannot move loads up, and an in-order core stalls at each one.
- **Payoff.** On output: quadcopter **-8.7%**, masses **-15.2%**. Ablations 1.05 and 1.08.
- **General rule.** Add `restrict` to pointer parameters of internal `_raw` functions when every written argument is a different buffer from all others at every call. Local proof over call sites.
- **Proof.** At each call, resolve each argument to its buffer and offset range, and require written ranges to be disjoint from the rest. Repeat after `pack_workspace` and `merge_procedures`, since both change what is shared. Two read-only arguments may overlap.
- **Must not fire.** `f(x, x)` with the second argument written in place. A merged procedure where one caller passes overlapping slices. The public entry point: the documentation makes no promise about overlapping caller buffers.
- **Caution.** Public pointers are forwarded into internal functions here too. A caller who overlaps an input with an output would get undefined behaviour. Two existing switches (`SCALY_EXP_FUSE_CLIP_DUAL`, `SCALY_EXP_FUSE_INTO_SCANS`) already assume that callers do not. That promise should be written down once, in the interface documentation, before this ships.
- **Where.** The proof is a final Program pass that marks parameters; `_render_raw_callee` in `codegen/c.py` prints them. MSVC spells it `__restrict`.

### Rule 3. Test a fixed condition once, and drop copies of an array onto itself

- **Mechanism.** `x[i] = c ? a[i] : x[i]` with `c` fixed reads two arrays, selects, and writes back. If `c` is false there is nothing to do.
- **Payoff.** On output: quadcopter **-2.3%**, masses **-8.7%**. Together with rule 2: **-10.9%** and **-22.8%**. Ablations 1.05 and 1.05.
- **General rule.** If a select's condition does not depend on the loop index, move the test outside the loop. If one branch then stores each element onto itself, delete it. Local proof.
- **Proof.** The condition reads nothing the loop writes. The untaken side has no effect that must happen, such as an integer division by zero.
- **Must not fire.** A condition loaded from an array the loop writes. A "self-copy" that shifts the index. A body with many different conditions, where the copies multiply code; use a size limit.
- **Where.** Bufferization, next to `SCALY_EXP_GUARD_IDENTITY_COPIES`, which should become the special case with an empty branch. The vector `lanes_*` helpers hide the select, so the rule must run before `passes/program/vector.py` builds them.

### Rule 4. Do not write zeros that nobody reads

- **Mechanism.** The Cholesky lowering clears its whole square and then fills the lower triangle. The clears become `memset` calls, 0.51M cycles in `nsq-rule-both`.
- **Payoff.** Quadcopter: up to -7% on output, ablation 1.15. Masses: none visible.
- **General rule.** Remove a fill when every element is overwritten before being read or is never read. Local proof using the readers found by `SCALY_EXP_DEMANDED_COORDS`.
- **Proof.** Extend that pass from "coordinates a producer computes" to "coordinates a fill writes", through outlined calls.
- **Must not fire.** A factor returned to the user, whose zero upper triangle is part of the result. A read of the whole square, for example by a finite check. A partly skipped loop that leaves old values behind.
- **Where.** `passes/program/demanded_coords.py`.

### Rule 5. Compute a masked triangle as a triangle

- **Mechanism.** P times x runs over full squares and multiplies the inactive part by a masked zero. One pass over the triangle does half the work and reads each entry once for both products.
- **Payoff.** Quadcopter: ablation 1.13; about -5% on output. Masses: about 1% (`eval_P` is 1.4% there). The masses right-hand side (ablation 1.04) is already mostly covered by rule L.
- **General rule.** Rule L split the loops but kept `0 * x`, because `0 * infinity` is NaN. Drop the inactive terms and check afterwards: if every x is finite and no result is -0.0, the answer is unchanged. Otherwise run the original loop. Local proof plus a fallback.
- **Proof.** For finite x the dropped terms are +0 or -0, and adding them changes a sum only if it is -0.0. The original inputs must still be available for the second run.
- **Must not fire.** An output that overwrites x. A sum so short that the check costs more than it saves. Entries that are zero only in this problem's data: that is a value, not structure.
- **Where.** `passes/program/static_pieces.py`, as an extension of `SCALY_EXP_SPLIT_STATIC_PIECES`.

### Rule 6. Load the next iteration's values during this iteration's arithmetic

- **Mechanism.** A 16-byte load costs about 7 cycles before its value can be used. Clang schedules one loop body at a time and does not see that the next iteration will wait.
- **Payoff.** Quadcopter: ablation 1.11. Masses: not tried; I guess 1 to 3%.
- **General rule.** In a reduction tile, start the loop with the first loads done, and place the next loads between arithmetic groups. For in-order targets only.
- **Proof.** The last iteration must not load past the end. Nothing in the loop may write what is loaded early.
- **Must not fire.** A loop that stores into the array it reads next. An out-of-order target. A tile that already uses all 32 registers.
- **Where.** C emission, as part of rule 1's tiles, for a named target. My version holds the order with an empty `asm` statement, which is fragile. Do it last.

### Rule 7. Carry "only the lower triangle is read" through the Schur product

- **Mechanism.** The factorization reads one triangle, so the other need not be formed.
- **Payoff.** Quadcopter: ablation 1.03. More before rule 1: about 40% of the Schur product's work. Masses: already in `ns-piqp2`.
- **General rule and proof.** As `SCALY_EXP_DEMANDED_COORDS`. What is missing is reading the vector loads that currently make the pass give up on the Schur buffer.
- **Must not fire.** A second reader of the full square. A vector load that crosses the diagonal, unless the extra lane is proved unused.
- **Where.** `passes/program/demanded_coords.py`. If rule 1 picks the tile in Range scheduling, demand should be known there too, so this analysis may have to move up.

### Rule 8. Share one pass over a matrix between A x and A' y

- **Payoff.** Quadcopter 1.015. Masses under 1%. Low priority.
- **Rule, proof and home.** Fuse two loop nests that read the same block when neither writes the other's inputs; keep each output's own order of terms. Bufferization, next to `_fuse`.
- **Must not fire.** When y depends on A x.

### Rules that need your decision, because they change bits

- **Emit fused multiply-adds explicitly.** Section 3 shows that rounding now depends on clang's vectoriser. Explicit `fma` would make every toolchain on AArch64 agree. It changes the baseline once. I would do this before upstreaming any "byte-identical" claim.
- **Multiply by one reciprocal per pivot.** In the quadcopter factorization alone, the model gives a further **-10.3%** over `nsq-exact`. The native build passes `Sample.check` on all three samples, but the bytes differ. Scaly has `hoist_reciprocals.py` for permitted cases.

I estimate 0.80 to 0.85 of `nsq-exact`'s time for a full relaxed tier: reciprocals in the substitutions too, and backward substitution in the order that avoids its dependency chain. I did not build `nsq-relaxed`.

### Tried and rejected

**Reciprocal plus corrections, giving the exactly rounded quotient.** I expected about -8% on the quadcopter. The outputs are identical on all ten inputs, but the model says it is **4.5% slower**: the extra multiply-adds and range checks cost more than the divider saves. It is outside the brief's exact rules anyway. Kept as [division/corrected_division.patch](division/corrected_division.patch).

### The existing switches

Together, rules B to J are still worth 1.15 on the fast quadcopter code. Beyond the changes named above: keep the ratio-minimum guard and the vector maximum as they are.

## 6. Where I disagree with earlier notes

1. **Register sums (Astra, round 8): "If Clang already eliminates the scratch traffic, move on."** It does not. The Schur product stores and reloads its sums in the A53 binary.
2. **Priority of the triangle (Astra, round 8).** Cutting 144 dot products to 78 matters before tiling. After it, only 3%. Tiles come first.
3. **Missing from both studies: `restrict`.** By the model it is worth more than most rules built so far, and it is among the smallest changes.
4. **Unrolling (first north-star study).** It credits less unrolling with a large gain through the instruction cache. That holds for the maximum loops it measured. As a general setting, the model says the opposite; see the flag table in section 1.
5. **The masses ceiling (first north-star study): 1.8x to 2.0x exact.** I expect slightly more, about 2.1x.
6. **Fusing the pointwise sweeps (both studies).** I did not test it. The sweeps are the largest group left in `nsq-exact`, but no single line exceeds about 0.5%. I would expect a few percent for a complicated rule.

I agree with Astra that raising the carry limit from 8 to 12 cannot fix the quadcopter's 16- and 28-wide factors.

## 7. Best exact speedup I expect

| Cell | Rules 2 and 3 added to `final3` (built, verified) | All general rules | Hand-written C |
|---|---:|---:|---:|
| Quadcopter PIQP | 1.33x | 2.3x to 2.7x (estimate) | **3.0x** (`nsq-exact`) |
| Masses PIQP | 1.73x | 1.8x to 1.95x (estimate) | **about 2.1x** (`nsm-exact`) |

The first column is the model's ratio to the frozen baseline. The gap between the last two columns is mainly rule 6 and hand-chosen tile shapes. The masses hand-written figure uses the board's 1.654x; the model alone gives 1.97x.

What blocks more, without changing bits:

- **Division and square root:** 23% of `nsq-exact`, 21% of `nsm-exact`, and the unit is not pipelined.
- **Backward substitution:** the fixed order of terms makes each step wait for the last. About 4% on the quadcopter, more on masses.
- **A flat tail:** many short sweeps over the state, none large.

One exact idea is left untried: run the next tile's dot products while a division is in progress. I estimate 3 to 4% on the quadcopter.

Beyond that lies solver knowledge the compiler cannot prove, such as P being mostly zero in this problem.

**Is masses worth more exact work?** `nsm-exact` contains four ideas worth 4 to 8% each. I see no further exact idea above 5%, so I would treat it as the floor.

## 8. Files

- [make.py](make.py), [make_masses.py](make_masses.py), [make_rules.py](make_rules.py): generators; each idea is a flag. The first two check the source hash.
- [check.sh](check.sh), [native.sh](native.sh), [native_equal.py](native_equal.py), [plan.sh](plan.sh), [sizes.py](sizes.py): verification, planning and sizes.
- [sim/](sim/): emulator, timing model, calibration. [unit/](unit/): per-function test. `inputs/`, `inputs_masses/`: extra inputs.
- `nsq-dev`, `nsm-dev` and `nsm-tiny-dev` under `generated/` and `builds/` are scratch. Do not measure them.
