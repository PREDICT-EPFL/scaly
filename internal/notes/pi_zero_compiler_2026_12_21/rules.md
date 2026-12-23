# Pi Zero 2 W compiler study: one card per rule

This file is for whoever implements these rules properly. The code on
`ted/pi-zero-compiler-experiment` is a prototype to learn from, not to merge. Each card says
what the rule does, when it is legal, what default the study settled on and why, and what
measurement would change that default.

`phase2.md` has the results at the frozen defaults, `report.md` the pilot's, and
`journal.md` every measurement in order. Paths such as
`batches/` point into the gitignored study directory described in the report.

## How to read a card

- **Switch.** Every rule has an environment variable with the prefix `SCALY_EXP_`. After the
  freeze the adopted rules are on with nothing set, and `=0` turns one off. With every switch
  at `0` the generated C is byte-identical to the frozen baseline (main `365713a7`). A
  production version has no switches.
- **Legal when.** The condition the compiler checks, and the function that checks it. A
  proof is about the bytes of observable results on valid, initialized storage. Timing,
  floating-point exception flags and the number of unobservable loads and stores are outside
  it.
- **Premises.** What the proof assumes and does not check.
- **Pi.** Raspberry Pi Zero 2 W, Cortex-A53, Clang (`zig cc`) at `-O3`, two double lanes.
  Ratios are time with the rule on divided by time with it off unless stated, measured in
  seeded balanced pairs, one process per block, with every output byte compared.
- **x86.** One Zen 4 server, GCC 13.3 at `-O2 -march=native -mno-avx512f`, four double
  lanes, leave-one-out against the pilot's full set. Only effects over 1% that repeated are
  listed.
- **Fires on.** Number of the study's 35 corpus cells whose C changes when the rule is
  removed from the full set.
- **Horizons.** `h10` means a horizon of 10 knots.

## Two premises shared by several rules

**Caller buffers.** The generated interface now states that the workspace is private during
a call and disjoint from every input and output, and that each output is disjoint from every
input and every other output. Read-only inputs may overlap. Compiling with
`-DSCALY_DEBUG_BUFFERS` checks this on entry. Rules F, H, T and M rely on it; before it was
written down they could only be applied where the compiler proved disjointness itself, which
left the TinyMPC pilot cell at 1.93x instead of 2.79x.

**Contraction.** Every rule keeps the order of floating-point operations. Results are
byte-identical when the C compiler contracts a multiply and an add only within one statement
(Clang's default) or not at all. GCC's default contracts across statements, so replacing a
store and reload by a local (rules C and M's store sinking) lets it fuse differently: 38 of
64 samples change in the last bits under GCC, none with `-ffp-contract=off`. The maintainer
accepted this on 2026-12-22. `__builtin_assoc_barrier` at the removed memory boundary would
restore the rounding point under GCC; its cost was not measured.

## Defaults at a glance

| Rule | Switch | Default | Tuned values | One-line reason |
|---|---|---|---|---|
| B | `PROBE_THRESHOLDS` | on | 2 probes, minimum length 8 | without it the TinyMPC cells are 18.5% slower |
| C | `LOCAL_CARRIES` | on | 8 lanes | 20 to 25% on the safety filter |
| D | `GUARD_IDENTITY_COPIES` | on | minimum size 16 | 3 to 6% on the safety filter; N does not replace it |
| E | `GUARD_PRODUCERS` | on | none | 9 to 12% on every generated PIQP multistage cell |
| F | `FUSE_CLIP_DUAL` | on | none | 5 to 9% on all five TinyMPC cells |
| G | `SHARE_ACROSS_FILLS` | on | none | speed flat, 336 to 416 bytes smaller |
| H | `FUSE_INTO_SCANS` | on | live-value budget 16 | 9 to 20% on the safety filter, 2 to 7% on random |
| I | `VECTOR_EXTREMA` | on | `EXTREMA_NO_UNROLL=long-only`, short-axis bound 8 | 5 to 11% on random TinyMPC over the pilot setting |
| J | `GUARD_RATIO_MIN` | on | none | 4.0 to 4.5% on masses multistage |
| K | `DEMANDED_COORDS` | on | analysis limits unchanged | 3.5 to 5% |
| L | `SPLIT_STATIC_PIECES` | on | analysis limits unchanged | 13% on masses multistage h10, 5% on the quadcopter |
| M | `RESTRICT_INTERNAL` | on | level `1` | 9 to 10% on masses multistage and the quadcopter |
| M | `SINK_PARTIAL_STORES` | on | 8 lanes, operand limit 40,960 bytes | 9.7% on the quadcopter; the limit avoids a 4.4% loss on large dense blocks |
| N | `UNSWITCH_SELECTS` | on | 96 nodes | 6.5 to 8.6% on masses multistage |
| O | `DROP_DEAD_FILLS` | on | analysis limits unchanged | 7.4% on the quadcopter |
| R | `TILE_OUTPUTS` | on | width 4 | 8% on the quadcopter, the only cell it fires on |
| S | `DEMANDED_COORDS_VECTOR` | on | analysis limits unchanged | 4.2% on the quadcopter |
| T | `SHIFT_SCAN_CONSUMERS` | on | mode `1` | 4 to 5% on the safety filter |

Not adopted: P (rotate slack buffers instead of copying; 3% faster, stack 1,552 to 4,560
bytes) and Q (skip overwritten trajectory stores; 4.7% slower). Both are on the branch
`ted/pi-zero-compiler-experiment-rejected`. Cholesky column tiling was built last and is not
adopted either; it has its own card after rule T.

The rule for a default: one set everywhere, chosen on the Pi evidence. A rule that alone
costs more than 5% on two related sizes on any measured machine needs a recorded reason, a
structural guard, or removal. Only L meets that bar, on x86; see its card.

## B. Stopping probes

`PROBE_THRESHOLDS`, with `PROBE_COUNT` and `PROBE_MIN_LENGTH`.

- **What.** A solver's stopping test is a conjunction of "largest absolute value below a
  tolerance" over several arrays. Before running the full reductions, B tests the first two
  entries of each. If one already exceeds its tolerance the whole test is false and the
  reductions are skipped.
- **Legal when.** `bufferize._threshold_reduction`, `_probe_predicate` and `store`: a whole
  scalar Boolean store of a single-use conjunction of strict finite tolerances over float64
  max-abs reductions seeded with negative infinity. A probed entry is an actual term of the
  reduction, so a failing probe forces the comparison false, including for overflow and NaN.
  A passing probe runs the original test unchanged.
- **Premises.** The probed entry is computed with the same arithmetic as in the reduction
  and the input does not change between the two evaluations.
- **Default.** On, 2 probes, minimum length 8 (the pilot used 16).
- **Pi.** No probing against 2 probes / 16: 1.185, worst sample 1.64. Minimum length 8
  against 16: 0.959 balanced over five cells; the C changes only on random TinyMPC h6, where
  solves of 1, 108 and 14 iterations take 1.027, 0.750 and 0.781. One probe at minimum 8:
  0.962 but 3.9% and 4.4% worse on two safety-filter samples. Confirmed at 60 pairs and
  three code placements on random h6: 1.027, 0.750, 0.780 at every placement, 0.844 for the
  cell, for 176 bytes of text and 48 bytes of stack.
- **x86.** 1.30 to 1.57 on the safety filter.
- **Fires on.** The TinyMPC cells whose shortest reduction reaches the minimum length
  (shortest lengths 18, 38, 58, 10, 18 on the five calibration cells).
- **Worst case.** 2.7% (52 ns) on a solve that stops at its first test.
- **When does it pay.** Roughly when P(probe rejects) x cost(full conjunction) > cost(probes
  and branch). Measured rejection rates per sample: 0 on the final, passing test by
  construction; 8/9 to 491/493 on continuing iterations of the safety filter and random h6;
  17/106 and 3/15 on random h10.
- **If it does not fire.** Look at the scalar Boolean store and every reduction feeding the
  conjunction. One shared, non-dense, short or already lowered reduction vetoes the whole
  test.
- **Identical code.** Minimum 8 and 16 differ only on random h6. Minimum 32 removes probes
  on safety h10 and both random cells. Safety h20 and h30 are the same at 8, 16 and 32.
- **Reverse if.** A workload whose tests mostly pass (many short solves) loses more than the
  long solves gain, or one probe keeps the gain with a smaller worst case.
- **Tests.** `tests/passes/range/test_threshold_probe.py`; must-not-fire set in
  `test_threshold_probe_rejects_ineligible_reductions`.
- **Production form.** Keep the transformation; replace the two constants by the inequality
  above with a work estimate for the whole conjunction, so that one short reduction no longer
  vetoes probing the long ones.

## C. Scan carries in locals

`LOCAL_CARRIES`, with `LOCAL_CARRY_LANES`.

- **What.** A fixed-trip scan carries its state between iterations through a two-slot
  buffer. C keeps the carried lanes in scalar locals instead.
- **Legal when.** `loop` and `_local_carry_body`: a positive fixed trip count, no early exit
  or trajectory, straight-line body, every ring load and store resolved to one exact lane,
  every outgoing lane written once. All new values are computed before the carry is
  committed.
- **Premises.** The ring is compiler scratch with no alias through a caller workspace.
- **Default.** On, 8 lanes.
- **Pi.** B+C against B: 20 to 25% on the safety filter. Largest loss 0.6% on random h6.
- **x86.** 1.23 to 1.38 on the safety filter, 1.04 to 1.11 on the random cells. Changes
  bytes under GCC's default contraction (see above).
- **Fires on.** 7 cells: the TinyMPC cells and masses multistage h10 and h20.
- **Worst case.** At 12 lanes on a 12-state TinyMPC diagnostic Clang spilled and the cell was
  13% slower; that is why the limit is 8.
- **If it does not fire.** Compare the scan's total lane count with the limit; then look for
  a trajectory output, an early exit, or a lane that is not written exactly once.
- **Identical code.** Limits 8, 12 and 16 give the same source on every calibration cell.
  Limit 4 stops reverse H on random h10: 0.876 of the baseline's time against 0.820 at 8.
- **Reverse if.** Spills at 8 lanes on a wider scan, or a larger limit that wins on one.
- **Tests.** `tests/passes/range/test_local_carries.py`.
- **Production form.** Make locals the ordinary lowering of fixed-trip scan carries. The
  limit is a register-pressure estimate and belongs with the target description. The same
  number currently also caps each reverse H segment; give the two quantities separate names.

## D. Guard around whole-array identity copies

`GUARD_IDENTITY_COPIES`, with `IDENTITY_COPY_MIN_SIZE`.

- **What.** `x = cond ? x : y` over a whole array, with a scalar condition, copies `x` onto
  itself when the condition holds. D branches around the copy, and puts several copies under
  the same condition behind one branch.
- **Legal when.** `identity_copy`: dense whole-buffer store, scalar Boolean predicate loaded
  from a different private base, one arm a byte-identical view of the destination.
- **Premises.** The predicate does not depend on any destination write and is available at
  the guard.
- **Default.** On, minimum size 16.
- **Pi.** With N on: 0.940 and 0.969 on safety h20 and h30. Without N: 0.900 and 0.923.
- **x86.** 1.3% slower on safety h30.
- **Fires on.** 8 cells: TinyMPC and masses sparse.
- **Worst case.** 0.35% on masses sparse h3, interval spans 1. On the 12-state diagnostic of
  the pilot, 2.7% slower.
- **If it does not fire.** Check for a whole-buffer store, a private scalar predicate and a
  same-location arm; then the minimum size.
- **Identical code.** 17 of 25 calibration cells are unchanged by D, with N on or off.
- **Reverse if.** N learns to hoist a condition out of a loop nest and to batch two nests;
  then D is redundant.
- **Tests.** `tests/passes/range/test_identity_copies.py`.
- **Production form.** Fold into N once N handles nested bodies.

## E. One test around a group of producers

`GUARD_PRODUCERS`.

- **What.** When a group of private intermediate arrays is read only under a cheap
  condition on the inputs, E computes the group only when the condition holds.
- **Legal when.** `_necessary`, `_guards`, `_owned`, `_guard`, `_guarded_reads`: contiguous
  pure producers that exclusively write private, unshared storage; every escaping read is
  dominated by the same cheap test or depends on a flag proved false when skipped.
- **Premises.** Callee purity annotations and recorded reads are sound.
- **Default.** On.
- **Pi.** Off against on: 1.122 on the quadcopter, 1.088 to 1.100 on masses multistage. All
  39 changed samples are faster with E. Smallest gain 1.6% (sparse h3).
- **x86.** 1.04 to 1.11 on all ten PIQP cells.
- **Fires on.** 10 cells, all generated PIQP solvers.
- **Worst case.** None measured.
- **If it does not fire.** At the first missing guard, look for a contiguous group of
  private, wholly written producers, a cheap necessary predicate, and any unguarded reader
  or opaque call.
- **Identical code.** 15 of 25 calibration cells.
- **Reverse if.** Inputs that almost always need the guarded work show a loss from the
  branch.
- **Tests.** `tests/passes/range/test_guard_producers.py`.
- **Production form.** The grouping depends on statement order today; make it a property of
  the dependence graph.

## F. Fuse a clip with its dual update

`FUSE_CLIP_DUAL`.

- **What.** TinyMPC clips `z = clamp(x + y)` and then updates the dual `y = y + x - z`. F
  computes both in one loop from one sum.
- **Legal when.** `clip_dual_stores` and `clip_dual_pairs`: matching contiguous float64
  layouts and lane widths, the original bounds and operand order (constant or loaded at run
  time, any width with a scalar tail), one pointwise read of the previous dual, the same sum
  at both sites, and no conflicting store in between.
- **Premises.** The caller-buffer contract. Without it the pair is fused only when the
  compiler proves the two destinations disjoint.
- **Default.** On. `ASSUME_DISJOINT_ARGUMENTS=0` restricts it to proved cases.
- **Pi.** B+C+F against B+C: 5.1 to 8.6% on the five TinyMPC cells. Smallest gain 3.2%.
- **x86.** No change in the C at four lanes.
- **Fires on.** All five TinyMPC calibration cells since the extension to run-time bounds
  and odd widths; before it, the two safety-filter cells only.
- **Worst case.** None measured.
- **If it does not fire.** Compare the two destinations, the operand order and the shared
  sum. Look for a second consumer of the sum, differing active spans or an intervening
  access.
- **Reverse if.** A loss with many run-time bound loads or spills.
- **Tests.** `tests/passes/range/test_pointwise_pair_fusion.py`, including
  `test_pointwise_pair_fusion_preserves_overlapping_native_leaves`.
- **Production form.** This is one idiom. The general rule is fusing pointwise stores that
  share an operand under proved or contracted disjointness.

## G. Share square roots and divisions across fills

`SHARE_ACROSS_FILLS`.

- **What.** Moves constant fills past plain scalar stores so that a square root or division
  computed twice is computed once.
- **Legal when.** `share_across_fills` and `independent_fills`: known windows in private
  targets, no conflicting crossed read or write. Arithmetic order is unchanged.
- **Default.** On, for code size.
- **Pi.** Off against on: 1.0017, 1.0013, 1.0022 on masses multistage h3, h10, h20. Kernels
  336 to 416 bytes smaller. Three 60-pair placement checks on h3: 1.0019, 1.0012, 1.0028.
- **x86.** 2.7% slower on masses multistage h3 under GCC. This is the known
  counterexample to a decision taken for code size.
- **Fires on.** 4 cells (masses multistage and the random multistage PIQP cell).
- **Worst case.** 0.35% on one sample, interval includes 1. A 0.57% loss seen in the
  20-pair screen did not repeat at 60 pairs.
- **Identical code.** 22 of 25 calibration cells.
- **Reverse if.** A repeatable loss from keeping the shared value alive across fills.
- **Tests.** `tests/passes/range/test_share_across_fills.py`.
- **Production form.** Low value on its own. Worth keeping only if ordinary common
  subexpression sharing is extended across fills anyway.

## H. Fuse stage-local work into scans

`FUSE_INTO_SCANS`, with `SCAN_FUSION_LIVE_VALUES`.

- **What.** Pointwise work that produces a scan's input (reverse direction) or consumes its
  output (forward direction) is moved into the scan's loop, so the values stay in registers.
- **Legal when.** `plan_scan_producers`, `emit_scan_producers`, `plan_scan_consumers`,
  `emit_scan_consumers`: fixed-trip scan with a straight-line body; the producer is wholly
  written, has no other reader and uses only simple arithmetic on the same axis; the
  consumer is an F pair reading exactly the emitted stage row. Every crossed store is checked
  against resolved spans.
- **Premises.** The caller-buffer contract, as for F.
- **Default.** On, live-value budget 16. The budget sums carried lanes, fused lanes and new
  floating-point constants.
- **Pi.** Adding H to B+C+F: 9.0 to 19.9% on the safety filter, 2.0 to 4.6% on random.
  60-pair factorial with L on random h6 / h10: H on against off 0.949 / 0.934, the same with
  and without L.
- **x86.** 4.0% slower on random h10 in the full set; 1.5% faster on random h6.
- **Fires on.** 5 cells, all TinyMPC.
- **Worst case.** On the pilot's 12-state TinyMPC diagnostic (before the budget existed)
  B+F+H was 5.3% slower than B. That cell scores 17 and 18 against the budget of 16 and is
  no longer fused.
- **If it does not fire.** Read each candidate's direction and score. Forward needs F and an
  exact emitted row; reverse needs a single-use producer and exact lanes. Scratch span
  conflicts and a score over the budget also reject.
- **Identical code.** Budgets 16, 20 and 32 give the same source. Budget 12 drops the second
  forward consumer on the safety filter and costs 2.3 to 3.5% (0.976 at 60 pairs, three
  placements).
- **Reverse if.** A wider scan where fusion at budget 16 spills.
- **Tests.** `tests/passes/range/test_scan_fusion.py`, including
  `test_scan_pressure_and_unproven_aliases_keep_the_prepared_input`.
- **Production form.** The budget is a register count in disguise; derive it from the
  target. Forward fusion should not depend on F having matched first.

## I. Vector minimum and maximum

`VECTOR_EXTREMA`, with `EXTREMA_NO_UNROLL` and `EXTREMA_SHORT_AXIS_BOUND`.

- **What.** Lowers max-abs and min/max reductions to vector operations that give the same
  bytes as the ordered loop, and uses native minimum and maximum in pointwise clamps.
  Separately, it tells Clang not to unroll these loops except on short axes.
- **Legal when.** `_vector_extremum`, `vector_extremum`, `_quiet_float`, `_ieee_clamp`: dense
  nonempty reduction with the matching infinite identity. If the result is NaN and its
  payload is observable, an ordered loop replays the reduction. Clamps need finite nonzero
  constant bounds and operands known quiet.
- **Premises.** IEEE ordering and the C builtins' semantics.
- **Default.** On, `EXTREMA_NO_UNROLL=long-only`, short-axis bound 8 (the pilot used
  `short-inner`, bound 4). The unroll pragmas are Clang-only; other compilers ignore them.
- **Pi.** `long-only` 8 against the pilot setting: 0.886 and 0.948 on random h6 and h10, all
  six samples faster; 23 of 25 cells unchanged. Confirmed at 60 pairs on random h10: 0.951,
  samples 0.956 / 0.948 / 0.950, with 96 bytes less text. Together with B's minimum length 8
  (60 pairs): random h6 0.805 with all three samples faster, including the solve that stops
  at once (0.947); random h10 0.965. The two h10 numbers differ in what they are measured
  on: 0.951 on the full rule set, 0.965 on B, C, F, H and T only.
- **x86.** 1 to 2.9% slower on safety h10 and h30, masses sparse h10 and multistage h3 under
  GCC. Not explained; the pragmas do nothing there, so it is the vector form itself.
- **Fires on.** 15 cells.
- **Worst case.** With the cap on every axis: 14.1% slower on random h6 (8% on the pilot
  cell). `short-inner` with bound 2: 6.5% slower. No cap at all: 0.7% better on the mean, but
  masses text grows 22 to 47 KB and dense h10 is 3.3% slower.
- **If it does not fire.** Look for a dense reduction with the right identity and a
  supported form, then at the axis trip counts and the emitted `clang loop unroll(disable)`
  pragmas, which are a separate decision from vectorizing.
- **Identical code.** `long-only` and `short-inner` agree at bounds 2 and 4. At bound 8 they
  agree on random h10, and `long-only` 8 equals no cap on random h6.
- **Reverse if.** A wider shape where sparing short axes grows text substantially, or GCC
  on x86 keeps losing once the cause is found.
- **Tests.** `tests/passes/range/test_vector_extrema.py`.
- **Production form.** Two separate things: an exact vector lowering of extrema, and an
  unroll policy that belongs with the C compiler description.

## J. Skip divisions in a ratio minimum

`GUARD_RATIO_MIN`.

- **What.** A step-length computation takes the minimum of `-a[i] / d[i]` over entries with
  `d[i] < 0`. J divides only when the quotient could be below the current minimum.
- **Legal when.** `_ratio_minimum`, `ratio_minimum`: dense ordered float64 minimum of a
  direction-negative quotient with positive infinity on the inactive branch. The division is
  skipped only for a strictly positive incumbent and a numerator strictly above the rounded
  product `direction * -incumbent`; monotonic rounding then proves the quotient cannot be
  smaller.
- **Default.** On.
- **Pi.** Off against on: 1.040, 1.042, 1.045 on masses multistage h3, h10, h20.
- **x86.** Nothing over 1%.
- **Fires on.** 10 cells, all generated PIQP solvers.
- **Worst case.** 0.20% on masses dense h10, interval spans 1.
- **Identical code.** 15 of 25 calibration cells.
- **Reverse if.** Inputs where the product and branch rarely avoid the division.
- **Tests.** `tests/passes/range/test_ratio_min.py`, including
  `test_rounded_product_is_not_a_proof`.
- **Production form.** A recognized idiom in the reduction lowering. Keep it that way.

## K and S. Compute only the coordinates someone reads

`DEMANDED_COORDS` (scalar) and `DEMANDED_COORDS_VECTOR` (through lane helpers).

- **What.** A square matrix is assembled in full although later code reads one triangle. K
  skips the unread coordinates. S follows the same demand through vectorized readers and
  shortens vector loops.
- **Legal when.** `demanded_coords._squares`, `_Demand`, `_vector_column`,
  `_vector_squares`, `_restrict_vector`: an exclusive private writer with pure coordinates
  and values; a may-read set gathered through bounded loops, branches and proved call
  slices. A coordinate is skipped only if no path can read it. Unknown helpers count as
  readers.
- **Premises.** Private storage has no observer through an overlapping caller workspace.
- **Default.** Both on, analysis limits unchanged.
- **Pi.** K off against on: 1.035 on the quadcopter, 1.041 to 1.050 on masses multistage. S
  off against on: 1.042 on the quadcopter, 1.032 on short masses multistage.
- **x86.** 1.3 to 2.9% slower on the quadcopter.
- **Fires on.** 4 cells each (multistage PIQP).
- **Worst case.** None on the Pi. K adds 1,088 bytes of text on the quadcopter and S 368;
  stack unchanged.
- **If it does not fire.** Run `coordinate_report` on the program before packing and read
  `vector_demand_counts`. Look for an opaque reader or an exhausted analysis budget.
- **Identical code.** 21 of 25 cells for each. Turning K and S off together equals turning
  K off.
- **Reverse if.** Shorter trip counts hurt downstream scheduling more than the skipped work
  helps; the x86 loss is the place to start.
- **Tests.** `tests/passes/range/test_demanded_coords.py`.
- **Production form.** One demand analysis, not two switches. O uses the same machinery and
  belongs with it.

## L. Split loops over static pieces

`SPLIT_STATIC_PIECES`, with seven `STATIC_PIECES_MAX_*` limits.

- **What.** A loop whose body selects on the index (block boundaries, masks from tables) is
  split into pieces in which the selection is constant, and each piece is specialized.
- **Legal when.** `static_pieces._SplitProc.split`, `_plan`, `_emit_pieces`: conditions
  enumerated in bounded counted loops or cut by a proved affine bound; the pieces cover the
  original iterations in order. Floating-point work is kept, including `0 * x`.
- **Default.** On, limits unchanged (256 trips, 8 pieces, growth 224 per loop and 576 per
  procedure).
- **Pi.** Off against on: 1.132 on masses multistage h10, 1.052 on the quadcopter. On random
  TinyMPC, 60-pair factorial with H: 0.997 to 1.001, neutral.
- **x86.** **5.6% slower on both random TinyMPC cells under GCC**, 1.12 faster on safety h20
  and masses multistage h10. This is the one rule over the 5% bar. It stays on because the
  Pi shows no loss and the gains elsewhere are larger, and it needs an investigation on x86
  with both GCC and Clang to tell the compiler from the hardware.
- **Fires on.** 19 cells.
- **Worst case.** Pi: 0.81% on masses sparse h20, interval spans 1. Text +1,600 bytes and
  stack +264 bytes on masses multistage h10; text -3,312 bytes on the quadcopter.
- **If it does not fire.** Read the `static_pieces` pass report: reason, piece count and
  tiling per loop.
- **Identical code.** 9 of 25 cells. No other limits were screened.
- **Reverse if.** The x86 loss is traced to the split itself and not to GCC's handling of
  the pieces.
- **Tests.** `tests/passes/range/test_static_pieces.py`.
- **Production form.** A pass of its own with a cost model in place of seven limits.

## M. Non-overlap promises and partial sums in registers

`RESTRICT_INTERNAL` (level `1` or `public`) and `SINK_PARTIAL_STORES`, with
`SINK_PARTIAL_MAX_LANES`.

- **What.** The first half marks internal pointers `restrict` where a region analysis
  proves they cannot overlap. The second keeps a running sum in a local and stores it once
  after the loop, instead of loading and storing the destination every term.
- **Legal when.** `restrict_internal._bindings` and `_qualify`: byte ranges traced from
  each backing allocation or workspace bank, joined over all call sites; any unresolved or
  overlapping pair with a write blocks the qualifier. `sink_partial_stores._sink`: a
  nonempty counted reduction with one read-modify-write of an invariant address, and every
  other load disjoint by the same analysis.
- **Premises.** The caller-buffer contract (workspace disjoint from leaves). Level `public`
  also uses the output-disjointness half of the contract.
- **Default.** Restrict on at level `1`. Sinking on, 8 lanes, with
  `SINK_PARTIAL_MAX_OPERAND_BYTES` 40,960.
- **Pi, restrict.** Without the qualifiers: +10.1% and +9.8% on masses multistage h10 and
  h20, +9.2% on the quadcopter. Largest apparent loss with them 0.69% (`npmpc/hess` h6,
  interval spans 1). Level `public` against `1`: 5.7% faster on random TinyMPC h6 and 2.4%
  on masses multistage h10, but **6.2% slower on safety h20** (three samples, +5.9 to
  +6.4%), 3.0% slower on safety h30, and up to 1,600 bytes more stack. `public` stays an
  opt-in level.
- **Pi, sinking.** Off against on: 1.097 on the quadcopter, 1.032 on masses dense h10,
  **0.957 on masses dense h20** (sinking is 4.5% slower there, while saving 4,952 bytes of
  text and 304 bytes of stack). Both dense cells sink the same 23 two-lane reductions; they
  differ in the operand rectangle each one walks: 33,280 bytes at h10, 124,000 at h20,
  on a machine with a 32 KiB first-level data cache. Sinking makes the term loop the inner
  one, so the rectangle is walked once per output chunk instead of once. Confirmed at 60
  pairs on h20 (4.4% slower), and on two unscored sizes in between: 1.5% slower at h14
  (smallest sunk rectangle 42,944 bytes) and 0.8% at h17. The limit is empirical: any value
  from 33,280 to 42,943 bytes decides these shapes the same way, and it is not a measured
  cache crossover (even h20 touches only about 9 KiB of cache lines per inner pass; stride,
  reuse distance and size all grow together here). With the limit, h20 emits exactly the
  code without sinking: 4,952 bytes more text and 304 bytes more stack than with it.
- **x86.** Sinking 1.15 on the quadcopter, 1.5% slower on masses multistage h3; restrict 1.3
  to 2.9% slower on the quadcopter. Sinking changes bytes under GCC's default contraction.
- **Fires on.** 33 cells (restrict changes nearly everything; sinking 7 of 25).
- **Worst case.** Sinking on masses dense h20, above.
- **If it does not fire.** Read `restrict_counts` after workspace packing and
  `sunk_partial_stores`. Unresolved regions, opaque procedures and overlapping actuals with
  a write block a qualifier; a competing read, a non-invariant address or a partial vector
  chunk blocks sinking.
- **Identical code.** Sinking lane limits 2, 4 and 8 give the same source, and 0 equals
  sinking off, on the quadcopter and both dense cells. Restrict level `1` and off agree only
  on the two Cholesky cells.
- **Reverse if.** For `public`: a workload like random h6 matters more than the safety
  filter. For sinking: a compiler that changes rounding outside the accepted contraction
  behavior, or spills that eat the saved memory traffic. For the limit: an experiment
  that varies the rectangle's aspect ratio at a fixed number of bytes would say whether
  size, stride or reuse distance is the cause.
- **Tests.** `tests/passes/range/test_restrict_internal.py`,
  `tests/passes/range/test_sink_partial_stores.py`.
- **Production form.** Restrict belongs in the emitter, fed by the region analysis, with
  the workspace premise taken from the interface contract. Sinking is a loop interchange
  with a register accumulator; its profitability test should be a model of the access
  pattern, of which the byte limit is a first stand-in.

## N. Test a loop-invariant condition once

`UNSWITCH_SELECTS`, with `UNSWITCH_MAX_NODES`.

- **What.** A select on a condition that does not change inside the loop becomes two loops
  behind one test. If one arm copies the destination onto itself, that loop disappears.
- **Legal when.** `unswitch_select`: positive static trip count, straight-line body with one
  floating-point select store, a predicate that cannot alias the destination.
- **Default.** On, 96 nodes.
- **Pi.** With D on: 0.914, 0.934, 0.935 on masses multistage h3, h10, h20.
- **x86.** 1.03 to 1.06 faster on masses; 1.4% slower on random h6.
- **Fires on.** 11 cells.
- **Worst case.** 0.56% on masses dense h20.
- **If it does not fire.** Read `unswitch_counts`: body shape, size, trip count,
  loop-dependent predicate, alias risk.
- **Identical code.** With D on, N changes nothing on the safety filter. 14 of 25 cells
  unchanged with D on, 10 with D off.
- **Reverse if.** Code growth or a branch penalty on nested selects.
- **Tests.** `tests/passes/range/test_unswitch_selects.py`, including
  `test_identity_arm_preserves_nan_payload_and_signed_zero`.
- **Production form.** Extend to nested bodies and to several nests under one condition;
  that absorbs D.

## O. Drop zero fills nobody reads

`DROP_DEAD_FILLS`.

- **What.** Removes a fill of a private array with zeros when every filled byte is
  overwritten before it is read.
- **Legal when.** `drop_dead_fills` with `_Demand`: a full positive-zero fill of private
  storage or of a callee formal proved exclusively owned; fill bytes are tracked through
  overwrites along every path, and any read or unknown effect keeps the fill.
- **Default.** On.
- **Pi.** Off against on: 1.074 on the quadcopter, 1.045 on masses dense h3, flat on dense
  h10 and h20.
- **x86.** 1.6 to 1.9% slower on masses dense h3 and h20.
- **Fires on.** 7 of 25 calibration cells.
- **Worst case.** 0.29% on one dense h10 sample, interval spans 1. Text shrinks in every
  changed cell; stack does not grow.
- **If it does not fire.** Read `dead_fill_counts`: public or unresolved alias, may-read,
  may-escape.
- **Reverse if.** Removing a fill changes layout enough to cost more than the stores saved.
- **Tests.** `tests/passes/range/test_dead_fills.py`.
- **Production form.** Part of the demand analysis with K and S.

## R. Several reduction outputs at once

`TILE_OUTPUTS`, with `OUTPUT_TILE_WIDTH`.

- **What.** A triangular solve computes each right-hand-side column with its own reduction
  loop. R runs four independent columns through one loop, keeping each column's own
  two-accumulator order.
- **Legal when.** `schedule._runtime_output_tile`, `tile_disjoint`, `runtime_tile`: a
  width-two run-time reduction of an ordered negative product into a private contiguous
  output, with columns independent of each other.
- **Default.** On, width 4.
- **Pi.** Widths 2 / 4 / 8 against 1: 0.948 / 0.920 / 0.926. At width 4 every sample gains
  7.9 to 8.2%. Text 134,576 / 134,448 / 135,696 against 134,880 bytes; stack unchanged.
- **Identical code.** None: all four widths differ.
- **Reverse if.** A second eligible shape shows register pressure at width 4. Width 4 was
  chosen on text size with time within 1% of width 8 (which is 1,248 bytes larger); the
  measurement does not establish a unique best width.
- **x86.** No change in the C at four lanes.
- **Fires on.** One cell, the quadcopter. This is the narrowest rule of the set.
- **Tests.** `tests/passes/range/test_tile_outputs.py`.
- **Production form.** The hand-written reference gets 1.39x on the quadcopter from tiling
  the Cholesky factorization and its solves; R reaches only the solves' right-hand sides.
  The general rule tiles independent entries of a Cholesky column too; a prototype of that
  is the "not adopted" card below.

## T. Run a scan's consumer on the incoming carry

`SHIFT_SCAN_CONSUMERS`.

- **What.** After H, a forward scan computes its new state and then the pointwise work that
  reads it, in one long dependent chain. T moves that work one iteration later, onto the
  carry that is already available, and finishes the last row after the loop.
- **Legal when.** `_incoming_consumer`, `incoming_consumer`: a forward H consumer at an
  exact one-row offset with a separate seed piece, lanes promoted by C, and each emitted
  successor identical to the committed carry.
- **Premises.** As H.
- **Default.** On, mode `1`.
- **Pi.** Against H without T, 60 pairs: 0.960 and 0.949 on safety h10 and h30. Smallest
  gain 1.1% (random h10).
- **x86.** No change in the C at four lanes.
- **Fires on.** The TinyMPC cells where the consumer has a seed piece.
- **Worst case.** Mode `unroll2` was 4% slower in the pilot and is not used.
- **If it does not fire.** Look for the one-row offset and the separate seed. The input pair
  of the random cells has no seed piece.
- **Reverse if.** A shape where the extra loop after the scan or a spilled carry costs more
  than the shorter chain saves.
- **Tests.** `test_shift_scan_consumer` and
  `test_shift_scan_consumer_reads_bounds_for_the_absolute_row` in
  `tests/passes/range/test_scan_fusion.py`.
- **Production form.** Part of H: a scheduling choice inside the fused loop.

## Not adopted: tile the entries of a Cholesky column

`TILE_CHOLESKY_COLUMN` (off by default), with `CHOLESKY_COLUMN_TILE_WIDTH` (4). On branch
`ted/pi-zero-compiler-experiment-cholesky-tile`, three commits on top of the frozen
defaults. Full report: [summaries/cholesky_tile.md](summaries/cholesky_tile.md).

- **What.** The entries of one Cholesky column below the pivot are independent of each
  other and share one range of terms. The rule runs four of them through one loop, each
  with its own even and odd partial sums, combine order and scalar tail, and leaves the
  remaining entries to the original loop.
- **Legal when.** `bufferize._tile_scan_reduction`: a forward
  indexed scalar scan with no carry and no early exit, one contiguous private output, two
  multiply operands that are reads with one invariant across outputs, and a destination
  buffer absent from every read, including the term bounds and the final subtraction.
- **Premises.** Exact bytes also need the C compiler to contract both schedules alike and
  to keep not-a-number payloads through the replay; neither is checked. Pivot order, the
  pivot test, the first failing column, the returned partial factor and the upper-triangle
  zeros stay where they were.
- **Not-a-number results.** Clang may commute a multiply's operands in the tiled body,
  which can select a different payload. When a tiled result is not a number, the original
  scalar loop replays the column from entry zero before anything reads it.
- **Default.** Off. Three reasons, all measured:
  - The confirmed gain on the quadcopter is 4.6% (0.9542, interval 0.9519 to 0.9575, 60
    pairs, identical bytes), under the 5% required of it beforehand.
  - On the 64- and 124-wide factors of the dense masses solvers (h10, h20) output bytes
    change while the numerical checks pass. Both versions emit `acc = acc + x * y`. Clang
    vectorizes the frozen loop on those sizes and rounds each product before the add; it
    keeps the tiled loop scalar and emits fused multiply-adds. Equality returns with
    `-ffp-contract=off` or `-fno-vectorize`. Sizes 16, 22 and 28 match because the frozen
    loop is not vectorized there.
  - The standalone 16-wide factor grows 52% in text and 32% in stack (2,916 to 4,436 and
    304 to 400 bytes), over the brief's 10% flags.
- **Pi.** Widths 2 / 4 / 8 against frozen on the quadcopter, 20 pairs: 0.969 / 0.944 /
  0.955; width 4 also has the least text. Other cells at width 4, 20 pairs: 16-wide factor
  0.857, dense masses h3 0.934, h10 0.900, h20 0.910. Against devrush sparse on the
  quadcopter, 60 pairs: 1.0013 (interval 0.9989 to 1.0039), where the frozen defaults are
  at 1.0436.
- **x86.** Not measured.
- **Fires on.** 5 of 26 inspected cells: the 25 distinct pilot and calibration cells and
  the quadcopter with the sparse backend. Held-out cells were not touched.
- **Identical code.** The 4 by 4 factor, whose reductions are already scalar when the
  matcher runs; quadcopter sparse; masses sparse and multistage.
- **Interaction with O, the lesson of this prototype.** The first lowering chose where the
  replay loop starts with a select on the not-a-number test. The coordinate analysis cannot
  evaluate that test, treated the loop as opaque, and kept both factor clears that O
  normally removes (24.7 KB cleared per factorization). That build was 2.9% slower than
  frozen. Emitting the replay as an explicit branch between the full scalar scan and the
  scalar remainder gives each path known bounds, and O's proof holds again. Only a count
  of `memset` call sites in the assembly revealed it. A new rule that adds control flow
  near a private buffer should be checked against O's `dead_fill_counts` before timing.
- **Smallest reproducer.** `sc.linalg.cholesky` of a 7 by 7 dense matrix at
  `vector_width=2` with tile width 3: column 3 has four outputs, one tile and one original
  iteration.
- **Turn on if.** Generated code states its rounding (fused or separate) so the frozen and
  the tiled schedule agree on the supported toolchains; then bytes match on the wide
  factors, a fresh confirmation clears 5%, and the text and stack growth on small factors
  is accepted or guarded by a cost rule. A legality guard at the size where Clang happens
  to start vectorizing was refused: it would tie correctness to one optimizer's cost model.
- **Tests.** `test_tile_cholesky_column` and the overlapping-read test in
  `tests/passes/range/test_tile_outputs.py` on that branch.
- **Production form.** Carry the independence of the outputs through range scheduling so
  the matcher does not have to rediscover it in the emitted loop, and choose the width from
  register budget, trip counts and remainder cost. The hand-written reference goes further:
  it tiles across columns and writes the factor in place.

## How the rules depend on each other

- F makes the pairs that forward H consumes. T needs H, F and C together.
- C's lane limit also caps each reverse H segment, even with C off.
- D hides selects from N. With D on, N changes nothing on the safety filter.
- L runs before K, S and O and can expose bounds to them. S takes priority over K where both
  match. O uses the private-formal analysis written for M.
- K, S and O run before workspace packing and change what M and the fusion proofs see.
- B's probe runs before the reductions I vectorizes. Both change the stopping test, so they
  were confirmed together.
