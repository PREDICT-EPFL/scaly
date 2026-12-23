# Pi Zero 2 W compiler study, phase 2: defaults, devrush and the ceiling

The pilot ([report.md](report.md)) showed 1.97x on three cells with seventeen rules behind
switches that were off by default. Phase 2 was set three questions before the study could be
called done:

1. Are we on par with the frozen `origin/devrush` branch, or better?
2. Where is the ceiling?
3. Is every rule we want on by default and already tuned, and where one is not, is there a
   measured reason?

Everything is still experimental, on branch `ted/pi-zero-compiler-experiment` from main
`365713a7`, and nothing is proposed for merging. [rules.md](rules.md) has one card per rule.
[journal.md](journal.md) has every measurement in the order it was taken.

Ratios below are time of the candidate divided by time of the reference, measured on the board
with the pilot's protocol (one process per block, 64 timed calls after a 500 ms warm-up,
seeded balanced pairs, one core). "1.66x" means the reference takes 1.66 times as long. A
family's score is the geometric mean over its cells; families are weighted equally.

## 1. Short answers

- **Devrush: partial parity.** We are ahead on the TinyMPC safety filter (2.86x) and on the
  oscillating masses (1.20x), and 4.4% behind on the quadcopter. One further experimental
  rule, built and not adopted, brings the average quadcopter solve time within 0.2% of
  devrush. On the two interior-point solvers devrush generates and compiles far faster and
  emits less code; on TinyMPC those three favor us. We use less working memory on all
  three. Section 3.
- **Ceiling.** Hand-written C with the same output bytes is 1.20x to 1.64x faster than the
  frozen defaults, and 1.30x to 1.81x with relaxed arithmetic. On the quadcopter, the largest
  gap, three compiler capabilities account for about 35% of today's time. Section 4.
- **Defaults.** All seventeen rules are on by default with tuned parameters and an opt-out
  each. The defaults were chosen on the Cortex-A53 and then scored once on twelve cells that
  never informed them: 1.21x, largest slowdown 0.3%. On x86 with GCC one rule (L) is the
  largest known unresolved regression and smaller ones are recorded; the x86 repeat of the
  frozen set is outstanding. Sections 2, 5 and 6.

## 2. The frozen defaults on the board

"Frozen" is the branch with no `SCALY_EXP_*` variable set. "Baseline" is the same branch with
[all_off_env.sh](all_off_env.sh) sourced, which reproduces main's C byte for byte. The exit
measurement timed or reused 6,440 blocks, and every one passed its case's numerical check.
4,160 of them compare frozen with baseline on one backend, and there both arms returned
identical output bytes in every pair. The rest compare different backends or devrush
(section 3), where bytes are not expected to match.

| Group | Cells | Frozen against baseline | Worst sample |
|---|---|---:|---|
| Pilot cells, 60 pairs | 3 | **1.974x** | each cell's worst sample is within 1.3% of its median |
| Calibration cells, 20 pairs | 23 | 1.299x | 0.2% slower, interval includes no change |
| Held-out cells, 20 pairs, one run | 12 | **1.205x** | 0.3% slower (chain Jacobian, 9 masses) |

Pilot cells (the pilot measured 1.972x with the switches set by hand):

| Cell | Speed | Worst sample |
|---|---:|---:|
| TinyMPC safety filter, horizon 20 | 2.791x | 2.761x |
| Oscillating masses, multistage interior-point solver, horizon 10 | 1.657x | one sample |
| Quadcopter tracking, multistage interior-point solver, horizon 10 | 1.662x | 1.643x |

Calibration families (used while tuning):

| Family | Speed |
|---|---:|
| TinyMPC safety filter, horizons 10 and 30 | 2.186x |
| TinyMPC on random problems, horizons 6 and 10 | 1.325x |
| Oscillating masses: dense, multistage and sparse solvers at horizons 3, 10, 20 | 1.279x |
| Neural-network controller Jacobian and Hessian, and its decoder, two sizes each | within 0.1% in aggregate |
| Standalone Cholesky factor, 4 and 16 wide | identical code |

Held-out families (locked until the defaults were pushed, then timed once, no ablations):

| Family | Speed |
|---|---:|
| Random multistage interior-point problem, horizon 4 | 1.500x |
| Unbumpercars Hessian, 2 and 4 cars | 1.430x |
| TinyMPC on a random problem, horizon 15 | 1.186x |
| Chain Jacobian and Hessian, 3 and 9 masses | within 0.1% in aggregate |
| Race cars Jacobian and Hessian, sizes 5 and 25 | within 0.1% in aggregate |

- The rules act on generated solvers and on one Hessian family. The other derivative
  families are neither faster nor slower; a few of their kernels change by some tens of
  bytes.
- **The quadcopter figure depends on which backend you start from.** The rules change the
  fastest of main's backends on that cell from sparse to multistage. Fastest frozen against
  fastest baseline is 1.221x (worst sample 1.209x), not 1.662x. With that substitution the
  three pilot families score 1.781x. Both numbers are correct; they answer different
  questions.
- Costs against the brief's flags: no same-backend comparison is flagged. Code size
  falls on every solver cell. Peak stack plus workspace rises at most 8.2% (quadcopter, best
  backend to best backend). Generation time on one backend rises 12% to 21% on the pilots;
  cold compile time rises at most 24.3% (held-out interior-point problem; the flag is 25%).
  Quadcopter generation from the fastest baseline backend to the fastest frozen one rises
  49.7% (7.4 s to 11.0 s), because the multistage backend generates more slowly than the
  sparse one.

## 3. Devrush

Devrush's generated TinyMPC and interior-point solvers were built from an export of
`origin/devrush` and timed on the board against ours on the same numerical instances, with the
study's original numerical checks on both arms (the algorithms differ, so bytes do not match
across branches). 60 pairs per sample. The interior-point timings cover each
implementation's solve and its own share of the setup; devrush still scales matrices and
assembles invariant factor data inside its timed call, so the boundary is close but not
identical.

| Cell | Ours against devrush | Worst sample |
|---|---:|---:|
| TinyMPC safety filter, horizon 20, fixed bounds | 2.862x faster | 2.808x |
| Oscillating masses, horizon 10 | 1.195x faster | one sample |
| Quadcopter, our fastest (multistage) against devrush sparse | 4.4% slower | 5.5% slower |
| Quadcopter, our sparse against devrush sparse | 7.3% slower | 7.3% slower |

- Before the rules, main's fastest quadcopter backend took 27% longer than devrush's
  (measured directly, sparse against sparse, in the parity study).
- Devrush's advantages on the interior-point solvers that the rules do not address,
  quadcopter figures: it generates the
  solver in 0.8 s and compiles it in 0.8 s where main needs 9.1 s and 1.9 s at the baseline
  (11.0 s and 2.0 s frozen), and its code is 80,704 bytes against our 134,448. On one
  identical 16 by 16 Cholesky recurrence written on both branches, devrush's plain loop is
  about 6% faster than ours. On the TinyMPC safety filter the same three costs favor us
  (5,556 bytes against 25,628, generation 0.11 s against 0.20 s).
- Our advantage there: stack plus workspace of 206,480 bytes against devrush's 308,304.
- Different algorithms show end-to-end competitiveness, not compiler parity. The shared
  Cholesky recurrence is the one like-for-like compiler comparison.

### One further rule reaches devrush on the quadcopter, and is not adopted

A prototype tiles the independent entries of a Cholesky column: four outputs of the column's
reduction scan at once, each keeping its own partial sums, combine order and scalar tail, with
a scalar replay of the column when a result is not a number. It is on branch
`ted/pi-zero-compiler-experiment-cholesky-tile`, switch `SCALY_EXP_TILE_CHOLESKY_COLUMN`, off
by default. Its card is in [rules.md](rules.md) and its report in
[summaries/cholesky_tile.md](summaries/cholesky_tile.md).

| Quadcopter, multistage, horizon 10, 60 pairs | Ratio | 95% interval | Worst sample |
|---|---:|---:|---:|
| Tiled against frozen defaults (identical bytes) | 0.9542 | 0.9519 to 0.9575 | 0.9580 |
| Tiled against devrush sparse | 1.0013 | 0.9989 to 1.0039 | 1.0137 |
| Frozen defaults against devrush sparse | 1.0436 | | 1.0546 |

- With this switch the quadcopter solve is level with devrush on average: the interval
  spans parity, one of three samples is 1.4% behind and one 1.0% ahead.
- 26 cells were inspected: the 25 distinct pilot and calibration cells and the quadcopter
  with the sparse backend. The rule also fires on the standalone 16-wide factor (14% faster)
  and the three dense masses cells (7% to 10% faster), and emits identical code on the
  other 21.
- **Why it is not adopted.**
  - The confirmed gain on the quadcopter is 4.6%, under the 5% set for it beforehand.
  - On the 64- and 124-wide factors of the dense masses solvers the output bytes change
    (the numerical checks pass). Both versions emit the same C statement for the sum. Clang
    vectorizes the frozen loop on those sizes and rounds each product before adding it; it
    keeps the tiled loop scalar and fuses multiply and add. So the frozen compiler's own
    bits on wide factors already depend on a cost decision inside the C compiler. Bytes
    match again with contraction off or with loop vectorization off.
  - The 16-wide factor grows 52% in code and 32% in stack (2,916 to 4,436 and 304 to 400
    bytes).
  - It was not measured on x86.
- **What would turn it on:** generated code that states its rounding (fused or separate)
  so both schedules agree on the supported toolchains, then matching bytes on the wide factors and a
  fresh confirmation.
- The hand-written reference tiles across columns as well and writes the factor in place.
  This prototype tests a narrower schedule, so it does not bound what tiling can give.

## 4. The ceiling

Hand-written C for each pilot cell, timed directly against the frozen baseline (60 pairs):

| Cell | Frozen defaults | Hand-written, same bytes | Hand-written, relaxed arithmetic |
|---|---:|---:|---:|
| TinyMPC safety filter, horizon 20 | 2.79x | 3.57x | 4.03x |
| Oscillating masses, horizon 10 | 1.66x | 1.99x | 2.15x |
| Quadcopter, horizon 10 | 1.66x | 2.72x | 3.00x |

- The relaxed column mixes different relaxations per cell (fused multiply-adds, one
  reciprocal per pivot, a specialized zero reference, a changed substitution order). Read it
  as orientation.
- **Quadcopter.** Three capabilities carry most of the gap. The figures are estimates of
  the time each could save, from replacing that part by hand-written code, not measured
  shares of the run time: a tiled Cholesky factorization and triangular solve with several
  right-hand sides, about 25% of today's time; assembling the block to factor in register
  tiles and one triangle only, about 5%; a product with a symmetric matrix that reads one
  triangle, 5.4%. Together about 35.5%. Recovering half of that gives 2.02x over the
  baseline, three quarters 2.26x, all of it 2.58x.
- **TinyMPC.** Our reading: what is left is the order of dependent instructions inside one
  loop body, which the C compiler decides today.
- **Masses.** Our reading: items of 4% to 6% each, none worth a rule of its own.
- A hand-written version's ablation measures removing one idea from that version. It does
  not predict what a general rule gains: buffer rotation and store skipping promised 1.12
  and 1.08 and measured 1.03 and 0.95 as rules.

## 5. Defaults

[rules.md](rules.md) is the handoff for an implementer: per rule, what it does, when it is
legal, its premises, the default and why, where it fires, its worst measured case, a case
where it emits identical code, what evidence would reverse the choice, its tests, and what a
production form should look like.

- **One default set everywhere,** chosen on the Cortex-A53 evidence, with no conditioning on
  vector width or C compiler. A rule that alone costs more than 5% on two related sizes needs
  a recorded reason, a structural guard or removal.
- **Tuned on the board** in 43,200 blocks. The values that moved from the pilot: threshold
  probes need a reduction of at least 8 entries (was 16); the extrema unroll cap applies to
  long axes only, with short axes up to 8 entries spared; partial-store sinking no longer
  interchanges the loop over lanes when the loop's operands exceed 40,960 bytes (dense
  masses at horizon 20 was 4.4% slower without the limit). The other values held: for
  example output tiles stay 4 wide.
- **One premise is now part of the interface and documented:** the caller's workspace is
  private, and every output is disjoint from every input and from the other outputs.
  Read-only inputs may still overlap each other. `-DSCALY_DEBUG_BUFFERS` checks it.
- **Byte equality is an observation, not a guarantee.** On the board, every tested build
  of the frozen rules returned the baseline's bytes with Clang's default contraction, which
  is limited to one statement. The tiling prototype of section 3 shows the limit of that:
  the same statement is fused or not depending on whether Clang vectorizes the loop. On
  x86 only the pilot's switch set was measured, before the freeze: there GCC's default
  contraction across statements changes last bits under two of the rules, and that was
  accepted (section 6). The frozen set has no x86 measurement.
- **Opt-in only:** `restrict` on the caller's own pointers (`RESTRICT_INTERNAL=public`),
  which leans on the output half of the buffer contract: 5.7% faster on one cell, 6.2%
  slower on another.
- **Built and not adopted:** buffer rotation and store skipping (branch
  `ted/pi-zero-compiler-experiment-rejected`), and Cholesky column tiling (section 3).
- **For the implementer to decide first:** whether generated code states its rounding
  explicitly. Three findings of this study point at it: GCC's contraction across statements,
  Clang un-fusing one group on the board target, and the vectorizer's choice on wide
  factors.
- The suite passes with the defaults (6,277 passed, 32 skipped, 13 expected failures) and
  with everything off, where the six refreshed C snapshots are the only failures, as
  expected. Every changed snapshot byte is an added `SCALY_RESTRICT` qualifier or the macro
  that defines it.

## 6. x86

One pass ran on la015 (Zen 4, GCC 13.3, four double lanes, `-O2 -march=native
-mno-avx512f`) with the pilot's switch set, before the tuning and the freeze. 62,320 blocks
passed their checks. It is a transfer check of the rules, not of the frozen defaults.

| Cell | Baseline against pilot set |
|---|---:|
| TinyMPC safety filter, horizons 10, 20, 30 | 1.65x, 2.00x, 1.72x |
| TinyMPC on random problems, horizons 6, 10 | 1.03x, 1.10x |
| Masses multistage, horizons 3, 10, 20 | 1.21x, 1.37x, 1.30x |
| Masses sparse and dense | 1.04x to 1.12x |
| Quadcopter multistage, horizon 10 | 1.32x |
| Derivative families, standalone Cholesky | within 0.6%, identical |

- **Byte equality needs contraction off under GCC.** 38 of 64 samples change last bits with
  GCC's default contraction across statements, under rule C and under store sinking. All 38
  disappear with `-ffp-contract=off`. Status and iteration counts agree in every one of
  those samples. This is the difference that was accepted.
- **A follow-up of 8,400 blocks looked at what contraction changes.** With contraction off
  on both arms the three pilot cells give 1.98x, 1.31x and 1.30x, mean 1.50x. Near stopping
  boundaries contraction changed the iteration count by one in 1 of 96 TinyMPC probes and
  52 of 281 masses probes; no status changed, and none of 256 ordinary probes changed.
  The baseline's own bytes are not stable across compilers either: GCC `-O3` and Clang each
  change the masses cell on 4 of 4 samples. This is the strongest argument for stating the
  rounding in the generated code.
- **Rule L is the largest known cost.** In leave-one-out, both random TinyMPC cells run
  about 6% longer with L than without it (ratios 0.944 and 0.943, repeated), while the
  safety filter at horizon 20 and masses multistage at horizon 10 gain 12%. By the default
  rule it needs a recorded reason, a structural guard or removal on that compiler; it stays
  on because the board evidence decides the default, and the cause on GCC is not found. H's
  loss on random TinyMPC at horizon 10 is 4.1% with L and 1.5% without it.
- **Smaller recorded losses,** each a leave-one-out effect on the pilot set: H 4% on random
  TinyMPC at horizon 10; vector extrema 1% to 2.9% on four cells; K, S and `restrict` 1.3% to 2.9% on
  the quadcopter; G 2.7% and store sinking 1.5% on masses multistage at horizon 3; D 1.4% on
  the safety filter at horizon 30; N 1.4% on random TinyMPC at horizon 6; O 1.6% to 1.9% on
  two dense masses cells.
- **Rules F, R and T left the C unchanged** in that recipe, and the extrema unroll cap is a
  Clang pragma that GCC ignores. Rule F was generalized afterwards and has not been tried
  there.
- **Outstanding:** the same measurement with the frozen defaults and with Clang, the
  held-out cells once, and leave-one-out for L, the extrema rule, K with S, G and the
  sinking limit. The machine has been unreachable since 2026-12-22, so none of it ran. The
  prepared request is in the journal.

## 7. Tooling lessons from phase 2

These add to section 6 of the pilot report.

1. **Did every rule still fire after this change?** The Cholesky tiling prototype first
   measured 2.9% slower. A count of `memset` call sites in the assembly showed that its
   replay loop had silently undone the dead-fill rule's proof. Rewritten so the proof holds
   again, it measured 5.6% faster in the screen and 4.6% in the confirmation (the rewrite
   also changed control flow, so not all of the swing is the clears). Nothing in the
   compiler's output said a proof had been lost. Recommendation: a per-build report of
   which rules fired where, diffed between two builds, before board time is spent.
2. **Can this measurement be reused?** Twenty calibration comparisons and one 60-pair
   devrush comparison were reused instead of re-timed, on a proof that the loaded executable
   image, the inputs and the source match. That saved hours of board time. Recommendation:
   name builds by the content of what is loaded, so reuse is a lookup and not a proof.
3. **Batch missing, or board unreachable?** The queue could not tell the two apart and a
   retry loop hid a dead connection. Recommendation: every board step reports an explicit
   success, and the two failures have different messages.
4. **Which rule owns this slowdown?** Leave-one-out on the full set gives each rule's
   benefit in the company of the others, which is what a default needs. It does not prove
   the rule is the only cause. Adding rules one at a time, as the pilot did, attributes
   interactions to whichever rule came last.
5. **Is a threshold a mechanism or two data points?** The sinking limit was first proposed
   as a trip count fitted to two sizes. Two extra unscored sizes bracketed where the
   decision flips and the limit became a footprint in bytes. That is an empirical boundary;
   the explanation by cache size was dropped because it was not measured.

## 8. Not done

- The x86 repeat of the frozen defaults (section 6).
- A real laptop-sleep recovery test. A killed connection mid-batch was tested and recovered.
- The tool prototypes (emulator traces, timing model, counting scripts) are still in the raw
  study directory. They are evidence, not designs.
- Choosing a solver backend per problem. The quadcopter result shows it matters as much as
  several rules.

## 9. Where things are

- Tracked, in this directory: the brief, both reports, the rule cards, the journal, the
  all-off environment, the board scripts, the exit measurement tables (`summaries/`) and the
  hand-written C generators.
- Raw study directory, gitignored, on bestiav2 only: `benchmarks/results/pi_zero_2026-12-21/`
  (generated C, builds, assembly, per-call times, review rounds, the devrush and ceiling
  studies).
- Branches: `ted/pi-zero-compiler-experiment` (frozen defaults),
  `ted/pi-zero-compiler-experiment-rejected` (rules P and Q),
  `ted/pi-zero-compiler-experiment-cholesky-tile` (the tiling prototype, switch off).
