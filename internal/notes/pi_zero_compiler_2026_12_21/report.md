# Pi Zero 2 W compiler study: pilot report

Question: can one compiler halve solver time on a Raspberry Pi Zero 2 W, with the same Python
programs, the same precision and one core?

**Superseded in part by [phase2.md](phase2.md):** the rules are now on by default with tuned
parameters, and the results at those defaults, the comparison with devrush and the ceiling
are there. This file is kept as the pilot's record.

Everything here is experimental and behind off-by-default switches on branch
`ted/pi-zero-compiler-experiment`, which starts from main `365713a7` and is not meant to be
merged. `journal.md` in this directory has every measurement in the order it was taken,
including the ones that went wrong. The pilot ran for about 14 of its 48 hours.

This directory holds the brief, this report, the journal, the three shell scripts that drove
the board, the summaries of the two final batches and the hand-written C generators
(`hand_written/`). The raw study directory, about 31 GB of generated C, builds, assembly,
per-call times and review rounds, is gitignored and exists only on bestiav2 under
`benchmarks/results/pi_zero_2026-12-21/`. Paths such as `batches/`, `generated/`, `builds/`,
`probes/` and `astra/` in the journal and in the hand-written READMEs point into it.

## 1. Result

Time of the frozen baseline divided by time of the experimental compiler, measured on the
board: one process per block, 64 timed calls after a 500 ms warm-up, baseline and candidate
interleaved in seeded balanced pairs, 60 pairs per sample (three samples for TinyMPC and the
quadcopter, one for masses), pinned to CPU 3 under the `ondemand` governor with 1000 MHz read
after warm-up and after timing. A sample's ratio is the median of its paired ratios; samples,
then sizes, then families are combined by geometric mean with equal weights. Every block's
outputs were checked and are byte-identical to the baseline's.

| Cell | Rules B to L | B to O | B to S | **Final, B to T** | Hand-written C, same bytes |
|---|---:|---:|---:|---:|---:|
| TinyMPC safety filter, horizon 20 | 2.545 | 2.544 | 2.545 | **2.792** | 3.57 |
| Oscillating masses, generated PIQP, horizon 10 | 1.359 | 1.631 | 1.657 | **1.654** | 1.99 |
| Quadcopter tracking, generated PIQP, horizon 10 | 1.196 | 1.485 | 1.661 | **1.661** | 2.72 |
| Two pilots, geometric mean | 1.860 | 2.037 | 2.054 | **2.149** | 2.66 |
| **Three families** | 1.605 | 1.834 | 1.913 | **1.972** | 2.68 |

TinyMPC is a model predictive control solver built on the alternating direction method of
multipliers. PIQP is a proximal interior-point solver for quadratic programs.

- The geometric mean of the two cells the brief named is past 2x (TinyMPC 2.79x, masses 1.65x,
  so masses alone is not). With the third family the score is 1.972x.
- The hand-written TinyMPC and masses figures are chained from two batches each (hand version
  against an intermediate build, times that build against the baseline); the quadcopter one
  is direct.
- The quadcopter cell was chosen and frozen before any timing of it, scored against the
  unchanged baseline, and its role (third equally weighted family) fixed at that point. The
  first seven rules (B to H) did not change one byte of its code; all of its 1.66x comes from rules
  written after it was added, so it is no longer an untouched held-out case.
- Rule work stopped at 1.972x on purpose. More tuning on three known cells would say less and
  less about other problems (section 4 has the one transfer check, and it is a warning).
- Repeatability, baseline against itself at one code layout: TinyMPC 0.1%, masses under 1%,
  quadcopter 0.5%.
- Batches behind the final column: [final7-base](summaries/final7-base.txt) and
  [quad-final6-1](summaries/quad-final6-1.txt).

## 2. Costs against the brief's flags

| Flag | Limit | Final build |
|---|---|---|
| Slowdown on any scored case | 5% | none. Rule I alone was 8% slower on TinyMPC until its cap was fixed (now 2.5% faster) |
| Executable code | +10% | kernel text smaller: TinyMPC 8.7 to 5.6 KB, masses 180 to 138 KB, quadcopter 144 to 134 KB |
| Peak working memory | +10% | state and workspace unchanged. Stack measured on the board: quadcopter 35.0 to 37.7 KB (+7.6%), masses 42.6 to 42.6 KB, TinyMPC 3.6 to 1.6 KB |
| Generation time | +25% | +9% TinyMPC, +9% masses, +11% quadcopter (rules B to O, three shuffled fresh-process runs). Single renders of the final set: +11%, +14%, +18% |
| Compile time | +25% | cold cache, final build: 0.78, 0.93 and 1.06 of baseline |

## 3. The rules

Each is a general rule with its own switch, a differential test against the switch off, a
must-not-fire set and mutations its tests catch. None selects on a benchmark name. With every
switch off the generated C is byte-identical to the frozen baseline, and the full suite passes
with the switches off (6,255 passed, 32 skipped, 13 xfailed on the final tip). Rules F and H
require the caller's input, output and workspace buffers to be disjoint (`env.py`, line 63). "Effect" is the board measurement of
that rule alone, added to the rules before it or to the baseline.

| Rule | Switch (`SCALY_EXP_...`) | What it does | Effect | Counterexample or limit |
|---|---|---|---|---|
| B | `PROBE_THRESHOLDS` | tests two entries before a conjunction of max-abs threshold tests | TinyMPC 1.29x | two entries is a cost guess; no gain once the probe passes |
| C | `LOCAL_CARRIES` | scan carries in scalar locals, up to 8 lanes | TinyMPC 1.32x | at 12 lanes Clang spills: 13% slower on the diagnostic |
| D | `GUARD_IDENTITY_COPIES` | branches around a conditional whole-array copy onto itself | TinyMPC 1.07x | 2.7% slower on the diagnostic; rule N covers it |
| E | `GUARD_PRODUCERS` | runs a group of pure private producers under one scalar test | masses 1.11x, quadcopter 1.10x | depends on statement grouping |
| F | `FUSE_CLIP_DUAL` | fuses a clip with its dual update | TinyMPC 1.09x | scalar constant bounds only |
| G | `SHARE_ACROSS_FILLS` | shares square roots and divisions across constant fills | masses 1.02x | not placement-tested |
| H | `FUSE_INTO_SCANS` | fuses stage-local work into fixed-trip scans | TinyMPC 1.27x | **on the diagnostic B+F+H is 5.3% slower than B alone** |
| I | `VECTOR_EXTREMA`, `EXTREMA_NO_UNROLL=short-inner` | exact vector minimum and maximum; the unroll cap spares nested innermost axes of at most four elements | masses 1.05x, quadcopter 1.02x; TinyMPC alone 1.03x, the cap change on top of B to S 1.02x | with the cap on every axis: 8% slower alone on TinyMPC |
| J | `GUARD_RATIO_MIN` | skips divisions that cannot lower a ratio minimum | masses 1.03x, quadcopter 1.01x | a recognised idiom, not a general rewrite |
| K | `DEMANDED_COORDS` | computes only coordinates a later reader observes | masses 1.05x, quadcopter none | gives up at vector reads (rule S) |
| L | `SPLIT_STATIC_PIECES` | splits loops over statically piecewise index domains | masses 1.07x, quadcopter 1.06x | keeps `0 * x` terms, as exactness requires |
| M | `RESTRICT_INTERNAL=1`, `SINK_PARTIAL_STORES` | marks internal pointers non-overlapping; stores a partial sum once | masses 1.12x, quadcopter 1.14x | assumes the workspace does not overlap arguments, which the docs do not state yet |
| N | `UNSWITCH_SELECTS` | tests a loop-invariant condition once, drops self-copies | masses 1.07x, quadcopter 1.02x | size limit when conditions multiply |
| O | `DROP_DEAD_FILLS` | removes zero fills nobody reads | quadcopter 1.06x | a factor returned to the caller |
| R | `TILE_OUTPUTS` | four independent reduction outputs at once | quadcopter 1.09x | reaches only the triangular solve's right-hand sides |
| S | `DEMANDED_COORDS_VECTOR` | follows triangle demand through vector reads | quadcopter 1.03x, masses 1.02x | not placement-tested |
| T | `SHIFT_SCAN_CONSUMERS` | runs a scan's pointwise consumer on the incoming carry | TinyMPC 1.08x | 2% more instructions; with two-step unrolling 4% slower |

Built, measured, not adopted:

- **P** (rotate slack buffers instead of copying): 3% faster on TinyMPC, board stack 1,552 to
  4,560 bytes.
- **Q** (skip trajectory stores that are overwritten): 4.7% slower with 2% fewer instructions.
  P and Q together: 6.5% slower. They were the fourth and fifth items of the hand version's
  ablation (1.12 and 1.08).
- **`restrict` with the extra promise that caller buffers never overlap**: 1 to 3% more.
- **Compiler flags on the same C**: `-fno-unroll-loops` halves the code and is 1.35x to 1.54x
  slower on all three cells; `-Os` 1.27x to 1.45x slower. On the baseline C,
  `-fno-unroll-loops` is 1.4x to 2.5x slower. Smaller binaries ran slower; this does not
  isolate what the instruction cache costs.
- **A reciprocal with corrections that reproduces the quotient** (same bytes on the tested
  inputs): modelled 4.5% slower.

## 4. Does it transfer? One check, and it is a warning

A TinyMPC solver for the quadcopter (12 states, 4 inputs) was built as a candidate third cell.
It could not be scored: its active-bound sample hits the iteration cap and misses the
reference by 0.4, so it fails the output gate. Timed as an unscored diagnostic it is the only
problem in the study the TinyMPC rules were not developed on. Against rule B alone there:
F is 1.9% faster, D is 2.7% slower, **B+F+H is 5.3% slower** (so H costs about 7% on top of
B+F, by division), the capped I was 4.4% slower and rules B to I together were 3.1% slower
than B alone. Chained to the baseline that is **1.08x, against 2.5x on the pilot**. The
diagnostic predates rules J to T and the I fix; its batches (`quadt-*`) are in the
second implementer's worktree on bestiav2 and were not kept anywhere else.

The PIQP rules were measured on two cells with different block sizes (6 to 10 wide, and 12 to
28 wide) and most fire on both, which is some evidence. A problem that was never looked at
during rule writing is still missing.

## 5. Remaining opportunity

Hand-written C with identical output bytes (diagnostic, never scored) reaches 3.57x, 1.99x and
2.72x, which leaves 1.28x, 1.20x and 1.64x over the final rule set.

- **Quadcopter (1.64x left).** Board ablations of the hand version (each is the effect of
  removing one idea from that version, not a bound on a rule): tiling the factorization and
  its solves 1.61 (this arm also restores clears and transposes; 42% of its extra instructions
  are `memset`), dead fills 1.17, register sums 1.17, masked triangles 1.10. Rules M, O
  and R took the first slices of these. Next: tiles for the Schur product and for Cholesky
  with its pivot kept in order; masked triangles computed as triangles with a fallback when an
  input is not finite or a result is negative zero. Division and square root occupy the
  divider for a modelled 23% of the hand version; no faster replacement that keeps the bits
  was found.
- **TinyMPC (1.28x left).** The final gap on sample 1 is 6.9 microseconds per solve (31.6
  against 24.6). A trace of the rules B to O build put most of the difference in the 12
  continuing iterations, in the forward scan: the hand version runs the same 99-operation
  chain with dependent steps spaced apart. Rule T cut solve time by 7% and the tightly coupled
  max-to-min pairs from 59 to 16. What remains is scheduling inside one loop body, which the C
  compiler currently decides.
- **Masses (1.20x left).** Blocked Gram assembly 1.06, the rest in items of 4 to 5%. Not worth
  a rule of its own.
- **Outside the exact tier.** One reciprocal per pivot in the factorization is modelled at a
  further 10% on the quadcopter; a prototype ran natively, passed the output check and
  produced different bytes. A full relaxed variant was not built.

## 6. Tooling: recurring questions, ranked by frequency times cost

Each item gives one concrete input, the answer a maintainer needed, and a recommendation. The
prototypes used to answer them (emulator traces, a timing model, counting scripts under
`probes/`, `astra/` and `internal/scratch/`) are evidence, not designs. None is proposed for
merging, and none is tracked: they stay in the raw study directory.

1. **Where does the time go in this emitted loop, and what did the board execute?** Asked every
   round; the most expensive question, answered by tooling rebuilt by three agents.
   - Input: the forward scan of the TinyMPC kernel (rules B to O, sample 1, second iteration)
     and of the hand version.
   - Answer needed: 651 against 576 instructions, 120 against 71 stores, and 59 of 59 dependent
     max-to-min pairs within two instructions against 2 of 59.
   - Why it matters: instruction counts alone pointed the wrong way four times (Q: 2% fewer
     instructions, 4.7% slower; T: 2% more, 7.6% faster).
   - Recommendation: **new capability.** One trace tool that maps an emitted loop to executed
     instructions, loads, stores, stack traffic and producer-to-use distance.
2. **Is this difference real?** Every batch.
   - Input: quadcopter baseline against itself gave pair ratios from 0.86 to 1.14.
   - Answer needed: whole blocks ran 15% slow every 22 seconds, the period of the queue's own
     ssh status poll; the stored per-call times showed it once plotted against time. The
     involuntary context switch count pointed the wrong way.
   - Recommendation: **small extension** of the board harness: block on the runner instead of
     polling (done), flag a block by its own median over minimum (done), plot per-call times by
     default. Keep one process per block, seeded pairs and the output check as they are.
3. **Why did the rule not fire here?** Every rule on every new cell.
   - Input: rule K on the quadcopter Schur buffer.
   - Answer needed: "declined: retained vector reads", which became rule S.
   - Recommendation: **small extension.** Proposal: every pass reports, per candidate, work
     absent, proof failed or cost limit. Rules K, M, N and O report aggregate reasons today.
4. **Does the compiler see what the hand version exploits?** Found late, three times.
   - Input: the masses factorization.
   - Answer needed: five redundant square roots and fifteen redundant divisions (a fill
     duplicated them), 524 assembly dot products computed where 329 are read, and on the
     quadcopter zero fills nobody reads.
   - Recommendation: **small extension** of the compiler report: counts of expensive nodes per
     pass, and written against read coordinates per private buffer.
5. **How much is this idea worth before building it?**
   - Input: ablating the hand version promised 1.12 and 1.08 for buffer rotation and store
     skipping; the general rules measured 1.03 and 0.95.
   - Answer needed: an ablation measures removing one idea from the hand version's schedule;
     it does not predict what a general rule gains on the compiler's schedule.
   - Recommendation: **existing workflow** with that caveat. The fitted timing model was within
     2 to 11% on whole kernels and wrong on load placement (predicted 1.11, measured 0.99).
6. **Is the output still identical?** Constant and cheap: hashes per block, infeasible inputs,
   NaN payloads. **Existing workflow.** One caveat: Clang un-fuses one group of multiply-adds
   on this target that Apple's compiler fuses, so "identical" holds per toolchain.
7. **How many bytes does a copy move per solve?** (the brief's example). Answered by the trace
   in item 1; a static count inside a runtime loop undercounts by the trip count. No separate
   tool.

The most consequential observation: **emulated traces that map an emitted loop to its executed
memory traffic and to the spacing of dependent instructions exposed changes that counts alone
missed, and they changed which transformations were tried.** The board timings establish the
gains; they do not prove that spacing caused every surprise.

## 7. What a production version would take (nothing is proposed for merge)

- **Candidates to propose first**, after a repeat on la015 and on one problem not used here:
  M (with the workspace rule written into the interface documentation), N (retiring D), O,
  K with S, L, C, G, B.
- **Replace by something more general:** F, forward H and T are three matchers for one idea,
  fusing a producer with its consumer inside a scan; H needs a cost test first, given the
  diagnostic.
- **Move into the solver source:** E (an ordinary branch around the infeasibility
  certificates), J (a ratio-minimum primitive).
- **Keep narrow:** I, with the cap on long axes only; R until it reaches more than one loop.
- **Decide separately:** emitting fused multiply-adds explicitly, so rounding does not depend
  on the C compiler's vectoriser.

## 8. Reproducing and what was touched

- Final switch set: every `SCALY_EXP_*` switch in `src/scaly/utils/env.py` set to `1`, except
  `EXTREMA_NO_UNROLL=short-inner`, with `LOCAL_CARRY_LANES` left at its default. P and Q are
  not on this branch. They are two commits on top of the rule M commit, kept on branch
  `ted/pi-zero-compiler-experiment-rejected`.
- `uv run benchmarks/board/board.py generate|compile|plan|push|start|pull|check|analyze`;
  `queue.sh` and `driver.sh` here run planned batches one after another from the raw study
  directory, and `board.sh` is the ssh wrapper they use. Generated C, builds with assembly,
  plans, raw per-call times and summaries are under `generated/`, `builds/` and `batches/`
  there.
- Changed outside the repository: the SD card (flashed once at setup, as authorized); on the
  board only `~/scaly-bench/` and `~/scaly-attribution/`. No system setting was changed.
- Not done: a real laptop-sleep recovery (a killed connection mid-batch was tested and
  recovered); a placement check on the PIQP cells for effects under 3% (G, S; the TinyMPC one
  for the I fix held at four offsets); any second machine; any problem unseen during rule
  writing.
- Forecast record, kept because it was useful: Astra's numeric forecasts before each batch were
  close on rule sets (2.73 / 1.38 / 1.17 against 2.55 / 1.36 / 1.20; the TinyMPC one 7% high)
  and wrong in sign on Q, on P with Q, on D with F, and on unrolling.
- Smallest test per rule, all under `tests/passes/range/`: B `test_threshold_probe.py`, C
  `test_local_carries.py`, D `test_identity_copies.py`, E `test_guard_producers.py`, F
  `test_pointwise_pair_fusion.py`, G `test_share_across_fills.py`, H and T
  `test_scan_fusion.py`, I `test_vector_extrema.py`, J `test_ratio_min.py`, K and S
  `test_demanded_coords.py`, L `test_static_pieces.py`, M `test_restrict_internal.py` and
  `test_sink_partial_stores.py`, N `test_unswitch_selects.py`, O `test_dead_fills.py`, R
  `test_tile_outputs.py`. Owning code: `passes/range/bufferize.py` for B to J and T,
  `passes/range/schedule.py` with it for R, and one module each under `passes/program/` for
  K and S and O (`demanded_coords.py`), L (`static_pieces.py`), M (`restrict_internal.py`,
  `sink_partial_stores.py`) and N (`unswitch_selects.py`).
