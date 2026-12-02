# Plan for #71: vector lanes over loop nests and block callees inlined into their maps

Issue: https://github.com/PREDICT-EPFL/scaly/issues/71. Gates accepted 2026-12-01 (issue comment).
This branch, `ted/implement-issue-71`, holds the plan and the last part, which closes the issue.
Each earlier part lands from its own branch off `origin/main` in a pull request that says
`Part of #71`.

Snapshot-regenerating pull requests land in this order: #435, #375, #377, #427, then the parts
here. A part that regenerates the C snapshots stays in draft until every open one ahead of it has
merged. A part that changes the emitted vector code checks the nightly clang-18 job and #543
before it is marked ready.

## Parts

State: `todo`, `running`, `merged-here` (on this branch), `pr` (its own pull request), `landed`.

| Part | Examples served | Owns | Snapshots | State |
| --- | --- | --- | --- | --- |
| P1 Sign of a zero sum | *The sign of a zero sum is not specified* | `tests/passes/lowering/test_reduce.py` (one test), `internal/notes/compiler_run_2026_11_10/tensor_operations/checks.py`, `docs/how_it_works/lowering.md` (*Arithmetic semantics*) | byte-identical | pr #549 (`ted/issue-71-signed-zero`), ready, reviewed |
| P2 Loaded-bound reductions and float32 lanes | *Lanes on a reduction whose bounds are loaded* (loaded bounds, float32) | `passes/lowering/schedule.py`, loaded-bound guards in `passes/program/widen_ranges.py`, tests | byte-identical | merged-here; pr #552 (`ted/issue-71-loaded-reductions`), ready, reviewed |
| P2b Partial sums for the remaining reductions | *Lanes on a reduction whose bounds are loaded* (`trisolve`'s own partial sums), and the roadmap's "per-lane accumulators on any reduction" | `linalg/sparse.py::_upper_sweep` (its dot as a loaded-bound sum inside one trip), `widen_ranges.py::_split_loaded_sum` (max and min with loaded bounds, dense sums to a scalar) | byte-identical (after the rework) | merged-here (`ted/loaded-extrema-lanes`); pr #557 (`ted/issue-71-loaded-extrema`, stacked on #552), draft until #552 merges; reviewed (Opus), reduced per review |
| P3 Nested lifetimes | *Temporaries inside a nest share storage by lifetime* | `passes/program/pack_workspace.py`, tests | byte-identical | merged-here; pr #553 (`ted/issue-71-nested-lifetimes`), ready, reviewed |
| P4 Carried loop body | *A carried loop is vectorized inside one trip only* | the `auto_scalarize` choice for a carried body callee (`passes/lowering/calls.py`, `ctx.py::lower_function`), `tests/passes/test_carried_ranges.py` | byte-identical | merged-here; pr #554 (`ted/issue-71-carried-bodies`), ready, reviewed |
| P5 Transposed operand by strides | *A transposed operand is read in place or copied by its strides* | `passes/lowering/contraction.py`, `passes/lowering/fusion.py` (transpose materialization only) | byte-identical | merged-here; pr #555 (`ted/issue-71-transpose-strides`, ca9872d1), draft until #553 merges (its `[copied]` sweep test expects #553's packing): reworked so a reused right transpose with unit reduction stride is copied when the copied output-column loop has two lane groups at the build width (`auto` checks at eight), else read in place; matches the Gram timing at 1, 4 and 8 lanes, picks the copy at 2 lanes where Clang ran it 1.22× slower. Opus review: `auto` was never timed and widens the copied 8-column loop, unlike fixed 8 lanes; mapped callees copy without gaining lanes; a left transpose is copied even when the right operand decides the schedule (`J.T @ J`); the `[copied]` sweep test is dropped, which removes the #553 dependency. Second rework (sol) running, with `auto` timed natively and at `SCALY_LANES=4` and `2` |
| P6 Lanes over nests (P6a: slices and broadcasts; P6b: affine derivative maps and the seed axis) | *Strided slice copies and broadcasts become nests again*, *Derivative index maps stay affine*, seed-axis lanes | `passes/program/widen_ranges.py`, `passes/lowering/movement.py::_lower_slice`, `passes/lowering/elementwise.py`, `tests/passes/lowering/test_nest.py` | regenerates | P6a: pr #556 (`ted/issue-71-nest-lanes`, a4b9d450), ready: reviewed, timing gate passed (unbumpercars C=8 −0.3%), #543 checked, byte-identical snapshots. P6b merged here (`ted/affine-derivative-maps-2`, a1269843): M = 6 Hessian 0 of 138 widened loops with `/` or `%` (32 of 146 on the base), seed loops get lanes, snapshots byte-identical; Opus review asked for changes: recovery at widening is replaced by affine demand loops at the source (`emit_domain`) and a window rule for independent outputs; rework done on `ted/affine-demand-loops` (1c1e142c; M = 6 Hessian 8 of 146 widened loops divide, all `/3` scatters; unbumpercars C=8's two 196-entry scatter loops keep main's `/7` until P8), merged here (4,389 tests pass). The 8 scatter `/3` sites wait for #427 and go to P8 |
| P7 Block callees in maps, loop order | *A mapped matrix-vector product runs like a matrix product* | `widen_ranges.py` (a copy of a reused mapped input before `_inline_calls`) | regenerates | merged-here (`ted/stage-reused-inputs`, 3576d507; snapshots byte-identical; three sweep scratch counts grow by 24 doubles); bug hunt found two regressions written in program IR (a write through an aliased argument hidden by the copy; a 32-bit view index rejected), both fixed with regression tests and merged here (b6e724cc); timing: `mapped` at 0.12 of `explicit_product` (gate passes on base and head) and 12.5% faster than the base |
| P8 Seed-support forward helpers | maintainer's 2026-12-01 hand-over from #427 | `plans.py::plan_seed_map`, `contraction.py::_lower_supported_matmul`, `reduce.py::_lower_supported_reduce` | regenerates | todo, after P5 and #427 merges |
| P9 Measurements | *The regressions C-79 left open*, *Alignment is measured before the ABI changes*, every timing gate | `internal/notes/issue71_<date>/` | none | partly done: 2026-12-02 study (#556 gate, matvec gate, Gram), Fatrop gate workload and #452 regression found; C-79 against `e7f80e1f`, alignment, short rows, matvec16 carried body and M=15 remain |

P2 and P6 both edit `widen_ranges.py`, so P6 starts from a branch that has P2. P5 and P8 both
edit `contraction.py`, so P8 starts after P5. P8 also waits for #427, which reports the
unused-entry counts of the three helpers and edits `demand.py`, `gather.py` and `ctx.py::_narrows`.

## Probes on main (2026-12-02, `ted/implement-issue-71` at c51a57cc)

- `render_c_module(mapped_pipeline, lanes=4)`: eleven `double[128]` and one `double[512]`, as the issue says.
- The scan example: the 20-step range is a carried scalar loop, but the step callee `step_raw` is
  auto-scalarized into 64 straight-line statements, so the 64-entry body loop has no lanes.
- An elementwise float32 kernel already gets a float32 vector typedef. Float32 lanes on a reduction
  are untested.

## Decisions

- P2 (implementer's choice): loaded-bound sums are split in `widen_ranges`, so the number of partial
  sums follows the requested lane count (4 under `auto`); the partial sums are scalars in the
  kernel's dtype. Alternative: fix the width during lowering in `schedule.py`, as #45 does for its
  output-axis lanes.
- P3 (implementer's choice): promoted lane buffers count as iteration-local inside a mapped scope,
  and a smaller slot of lane buffers may live in the unused suffix of a larger slot when no buffer
  live at the same time reaches that offset. Alternative: reorder whole-slot assignment, which
  cannot reduce horizon 6.
- P4 (implementer's choice): with lanes on, a callee used only as a carried body keeps its
  loops when one is a floating-point loop of at least 16 trips. Alternative: lower every carried
  body as a root, which would remove scalarization from small steps.
- #552 bug hunt, not acted on: a loaded range whose bounds overflow `stop - start` (impossible for
  the compiler's monotone pattern tables), and reassociation overflowing to infinity where the
  reference order stays finite (allowed by decision 13; stated in the description).
- P6a (orchestrator's choice): variant B, plain nests widened by the existing rules, goes forward. It removes #275's workaround with no new widening code and keeps `/` and `%` out of the nests, as *Derivative index maps stay affine* wants. Variant A re-linearized marked nests before widening (about 60 more lines); its resync counts were similar and neither showed #275's replay. The three-way timing in P9 can still overturn this. Alternative: A, if it is measurably faster on unbumpercars C=8.
- #556 (orchestrator's choice, from its review): every elementwise operation lowers to a nest over its output and `_merge` folds same-shape kernels back into one loop, so a broadcast or slice fused into its reader stops dividing too. Alternative: nests only when an operand broadcasts, which left `a[:, 9:18].sin()` dividing.
- P7 (orchestrator's choice, from Opus's design review): widening copies a mapped call input into a private buffer when the input moves with the batch at a stride other than 0 or 1 and the callee reads it again, so batch lanes read it at unit stride. Block callees are already inlined into widened maps by `widen_ranges._inline_calls`, so inlining stays there, and only when lanes apply. Alternative, set aside: a recognizer for a constant matrix times one input, inlined in `fuse_ranges` at every width; it missed bias, `tanh`, two layers and the neural MPC stage, and duplicated constant tables.
- P7 pin reading, for the maintainer: the copy itself reads the row-major input at stride 512, once per lane group, with scalar loads and no gather instructions. The part reads "the loads are unit stride" as the reduction's loads and says so in its pull request. Its timing covers the base too, since the base may already meet the 2× gate.
- P7 has no size threshold for the copy, so three scratch counts in `tests/benchmarks/test_sweep.py` grow. Alternative: skip inputs under some size, which needs a measured number.
- P2b (from Opus's review): land loaded-bound max/min only. Dense scalar sums are left out: the 16/32 thresholds were fitted to tests that pin the opposite rule (19-term sums keep order), the rule was not monotone, and it regenerates `workspace.c` without a measurement. Alternative: split at `count >= 2*width` everywhere, rewrite the three order tests, regenerate with a measurement; filed as follow-up.
- P6b (from Opus's review): affine derivative indices come from emission, not from recovery at widening, as roadmap item #27 says. `emit_domain` emits one nest per row-aligned box of the demanded entries; `_split_index_rows` goes. Recovery at widening only helped widened loops, fired on 40+ tests' kernels and on unbumpercars C=8, and took lanes from rows narrower than the lane threshold. Alternative: keep it behind a threshold guard as a recorded shortcut.
- P6b's seed-axis lanes use a window rule: stores share one stride along the axis and their offsets at iteration 0 fit in a window narrower than it. The first version only worked for exactly four output rows, and the old single-store rule accepted overlapping stores.
- The 8 scatter `/3` sites of the M = 6 Hessian come from `gather.py::lower_scatter_sum`, which #427 and #532 change; they move to P8, after #427.
- P4 found the cause on main: callees are lowered with `auto_scalarize=True`, the root without, so a
  carried body is scalarized and its trip axis cannot take lanes.

- Failing tests are written by the part that implements them, as its first commit, and shown to
  fail on main in its report. Alternative: write every example's test on this branch before
  delegating, which would front-load eight areas of reading into one thread.
- The signed-zero guide line goes in *Arithmetic semantics* of `docs/how_it_works/lowering.md`,
  the page's list of differences from NumPy. Alternative: `docs/guide/functions.md` beside the
  reduction paragraph, which states behaviour rather than its differences from NumPy.

## Left out

To file with `update-issues` when the last part merges:

- Per-lane partial sums for dense scalar sums: `count >= 2*width` wherever the matcher applies, the three order-keeping tests (`test_reduction_stages_loads_but_keeps_original_sum_order`, `test_float32_lane_reduction_keeps_sequential_rounding[assign-*]`, `test_scalar_accumulator_is_staged_only_for_an_ordered_update[ordered]`) rewritten to pin `lanes=1` and the store-form reduction, `workspace.c` regenerated with a measurement.
- `trisolve`'s backward dot: a carried `scan` with one entry per trip, so it cannot be split. Either an expression primitive for a sum over `ptr[j]` to `ptr[j+1]` with `j` a scan index, or lowering a scan whose carry is only updated as `carry ± f(t)` to a reduction loop; the second bends the roadmap's carried-loop rule, so it is a roadmap decision.

## Subagents

| Part | Thread | Branch | Started |
| --- | --- | --- | --- |
| P2 | `#71 P2: lanes on loaded-bound reductions` | `ted/loaded-reduction-lanes` | 2026-12-02, done, merged here |
| P3 | `#71 P3: nested lifetimes in pack_workspace` | `ted/reuse-nested-temporaries` | 2026-12-02, done, merged here |
| P4 | `#71 P4: lanes inside one carried trip` | `ted/vectorize-carried-loop-bodies` | 2026-12-02, done, merged here |
| P5 | `#71 P5: transposed operands by strides` | `ted/transpose-stride-scheduling` | 2026-12-02, done, merged here |
| P6a | `#71 P6a: slice copies and broadcasts as nests` | `ted/nest-lanes-contiguous-stores` | 2026-12-02, done (variant A) |
| P6a-B | `#71 P6a-B: pure nests and a three-way measurement` | `ted/nest-lanes-pure` | 2026-12-02, done, merged here |
| P7 | `#71 P7: mapped matvec runs like a matrix product` | `ted/mapped-matvec-order` | 2026-12-02, done |
| P7 rework | `#71 P7 rework: copy reused mapped inputs` | `ted/stage-reused-inputs` | 2026-12-02, done, merged here |
| P6b | `#71 P6b: affine derivative maps and seed-axis lanes` | `ted/affine-derivative-maps` | 2026-12-02, done |
| P2b | `#71 P2b: partial sums for the remaining reductions` | `ted/remaining-partial-sums` | 2026-12-02, done |

Reviews done: Opus (xhigh) and sol (bug hunt) on #552, #553 and #554, fixes confirmed; Fable (low) on #549. #555 is reviewed after its timing picks a rule. #556: sol bug hunt found nothing (1,202 NumPy comparisons over both dialects and lanes 1/2/4/8/auto); Opus (xhigh) review found nine items (notes measured the integration branch, a local-only hash, a stale docs listing, a lanes test whose cells mostly get no lanes, fused broadcasts still dividing); all fixed in a4b9d450 and the description updated. Opus (low) fix check: fixed, `pack_masks` change correct; its one question (an extra copy in the `hoist_invariant` listing) is main's own output, the listing on main was stale and the example's C is byte-identical.

For the closing part: update `internal/notes/core_compiler_roadmap.md` (two passages still describe the flat slice and broadcast form) once #556's timing passes.

To file at the end: the `c` dialect's `memset` over interleaved lane scratch (pre-existing, found by #553's bug hunt).

## Validation

- Timing study (P9 part): plan posted on #71 (comment 7345597318); first start at 13:38 stopped at the lock, held by #427's measurement; a T3 scheduled check retries at 14:15 with `run_study.sh` from the clean worktree `wt-measure` at b3228e16.
- Timing study, first part (14:15, `b3228e16` against `origin/main` `c51a57cc`, GCC `-O2 -march=native`, 25 mapped stages, five processes per cell): Fatrop stage derivatives in µs per call, base / head: M=3 Jacobian 99.13 / 100.83, Hessian 5,007 / 5,386; M=6 Jacobian 490.3 / 482.8, Hessian 17,012 / 16,633; M=15 Jacobian 3,683 / 3,596. The tmux server died before M=15's Hessian. The M=6 Hessian is 18 times the 912 µs gate on both revisions, while the Jacobian is close to the 2026-11-09 note's 568 µs; the Hessian gap is not in index arithmetic and needs a profile, and how this script's Hessian relates to the note's 2,419 µs must be checked first.
- Fatrop gate workload settled (2026-12-02, `internal/notes/issue71_fatrop_hessian_2026_12/`): the 912 µs gate is the November paper-chain oracle (unguarded `norm_2`, explicit path constraints), not the December script's, whose square-root guard costs about 4×. On the November workload with the November native timer: November compiler 2,422 µs, main `c51a57cc` 4,516 µs, this branch `b3228e16` 4,376 µs. Main regressed 1,832 → 4,260 µs at `f6010125` (#452, fusion moved to lowering); omitting `fuse_elementwise` from its parent reproduces it. 24 scalar product-store loops take about half the cycles. #427 emits byte-identical C for this oracle. Replaying the historical affine pass before widening gives 634 µs on #452's parent, so the gate needs both the lost fusion and affine coordinates. Restoring the fusion is outside #71's parts; asked on #71 whether it is a separate regression issue the gate depends on (recommended) or a part here. Later gate measurements use that note's `build.sh` and `run.sh`, not P6b's `measure.py`.
- #543 check (2026-12-02, issue branch at 0ecfb475 with P2–P7): clang 18.1.6 (zig 0.13), `test_piqp_multistage.py -k "follows_piqp and sparse"` gives the same 2 failed, 1 passed as main. The nightly's `ubuntu-24.04 clang-18` toolchain job already fails on main (run 46703509568, with `clang-14`, `clang-22` and `zig cc`), so it cannot tell a part's effect; the local reproduction is the check.

- `wt hook pre-merge --yes` passed at 757b84c7 (P1 and P2 merged): 5,676 passed, 18 skipped.
