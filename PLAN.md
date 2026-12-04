# #560: Range IR scheduler, vectorization and scalarization

Issue: https://github.com/PREDICT-EPFL/scaly/issues/560. Design: `internal/notes/range_ir_2026_12_02/design.md` §6.
Thread owner: Opus 5.5 (high). Implementer: `gpt-6.1-sol` (xhigh, priority).

## Shape of the solution

`rangeify → remove_stage → schedule → expand_unroll → bufferize`, with `verify_range` after `schedule`
and `verify_range(spec_expanded)` after `expand_unroll`.

- `schedule` (`passes/range/schedule.py`) gives every range an `AxisType`: `VECTOR`, `UNROLL`, or a
  scalar `LOOP`/`REDUCE`/`CARRIED`, for one `ScheduleTarget`.
- `expand_unroll` (`passes/range/expand.py`) writes out every `UNROLL` range point by point,
  simplifying as it goes (known zeros, constant arithmetic, CSE). Static carried-loop partial
  evaluation is `UNROLL` on a `Carried` range.
- `bufferize` emits a `VECTOR` range in the program form the C renderer already reads: a chunk `FOR`
  carrying `vector_helper`/`vector_count`/`vector_mapped`, an inner `RangeKind.VECTOR` range with the
  `lane_*` attrs, views with `lane_layout`/`lane_stride`/`lane_storage`. The decision is made in
  Range IR, where strides are exact symbolic facts; the emission reuses what `codegen/c.py` renders.

## Parts

| Part | Examples | Owns | State |
| --- | --- | --- | --- |
| 0. Vocabulary and wiring | 4 (axis types, verifier) | `ir/range.py`, `ir/range_spec.py`, `ir/text.py`, `passes/range/{__init__,schedule,expand}.py` skeletons, CI | done (me) |
| 1. Scalarization | 4 (static carried loops #470/#496, small/sparse/`.scalar()`/width-1 bodies), suite parity on the 22 tests marked `#560` | `passes/range/expand.py`, the `UNROLL` choice in `schedule.py` (`_unroll` function), shared scalar naming across stores in `bufferize.py`, proc attrs in `__init__.py` | merged |
| 1b. Substitution scans | 4 (12×12 stage solve and banded solves at the budget orders straight-line; seed-pair callee parity) | `passes/range/expand.py`, `_unroll` in `schedule.py`, a new Range IR test for the procedure-shaped checks | merged; seed-pair callee left for Part 4 |
| T. Port harvested tests | 2, 3, 4, harvested slice 1–3 | new files `tests/passes/range/test_vectorize.py`, `tests/passes/range/test_schedule.py` | merged: 76 of 98 cases fail for the issue's reasons |
| 2. Vectorization (starts after Part 1 merges, since both edit `bufferize.py`) | 2, 3, 4 (mapped, dense, seed axes, loaded and dense reductions, carried bodies), test_vmap / public mapped block | `passes/range/bufferize.py`, the `VECTOR` choice in `schedule.py`, a shared lane-form builder taken out of `passes/program/widen_ranges.py` | merged; 23 cases left for Part 3 |
| 3. Contraction staging, invariant placement, and the demanded-slice box count (`test_demanded_slice_emits_affine_boxes` sees four boxes, three expected) | 2, 3, hoisting; the 23 cases Part 2 left (strided operand staging, transpose copy, Gram batching, transpose deferral, affine boxes, DIV/MOD in the plain stage Hessian) | `schedule.py` staging, `bufferize.py` | merged |
| 4. Callee support specialization | `test_mapped_partly_zero_tangents_match_numpy_and_skip_zero_pairs` (240 operations, 60 allowed): a `.block()` callee specialized to the zero support of its arguments | `rangeify.py`, `lower_function_range` | merged |
| 5. Lowering-time profile | the Risks entry | measurements only, no edits | done |
| 6. Lowering-time fixes | the Risks entry: unroll budget, growth cap, caches | `schedule.py`, `expand.py`, `utils/names.py` | merged; the `rangeify` profile (6b) moved to https://github.com/PREDICT-EPFL/scaly/issues/570 |
| 7. Lane-width safety | Range IR suite at 2 and 8 lanes, eligibility holes claimed by the outside review, `mapped_support_groups` public | `schedule.py`, `expand.py`, `bufferize.py`, `passes/program/vector.py`, `ir/support.py` | merged |
| 8. Fusion cost and reduction accumulators | 2 (mapped matvec 75–94 µs vs main 26.5 µs), Unbumpercars C = 8 (262 ms vs 0.40 ms) | reduction planning in `schedule.py`, `bufferize.py` | merged; the Unbumpercars runtime gate moved to #571 |
| M. Measurements on la015 | 1, 2, 3, Unbumpercars | `internal/notes/range_ir_schedule_2026_12/` | done at 11a5cf6d; matvec and Unbumpercars cells rerun after Part 8 |

## Decisions

- Vector emission reuses the existing vector program form and C renderer rather than a new
  `ProgramNode` vocabulary. Alternative: new program ops for vectors. Rejected for now: the renderer
  is proven and #562 can still slim it.
- Ported harvested tests go to new files under `tests/passes/range/` and use the `range_ir` fixture,
  so the frozen legacy test files stay untouched until #562 deletes them. Alternative: edit the
  legacy files in place.
- `ScheduleTarget.vector_libm` exists but `lower_function_range` does not take it yet: nothing in
  the build recipe passes it to lowering today.
- The files whose `#560` marks were removed join CI's `--range-ir` step, so the parity gate runs in CI.
- Temporary shortcut: `lower_function_range` reuses `passes.program.scalarize._fold_reorders` to fold
  boundary layout copies into fully expanded callees (the `_reordered` procedures the sparse tests pin).
  #562 deletes `scalarize.py` and must move this function. Alternative: native Range IR layout
  specialization of callees, which belongs with #561's layout work.

- The carried variant of `test_loaded_bound_reduce_splits_only_when_not_carried` uses a carry that
  is not a sum (`0.5 * c + x`). The harvested `c + x` scan is promoted to a `REDUCE` by #559's
  carry-to-reduce promotion, and the issue pins that a promoted reduction (`trisolve`'s backward
  dot) splits into lanes; only a reduction that stays carried must never split. Alternative: keep the
  harvested scan and stop promoting scans with a runtime trip. Added
  `test_trisolve_backward_dot_splits_into_lanes` for the promoted case.
- `test_gram_transpose_switches_the_reduction_schedule` expects a copy at fixed 8 lanes on 8 × 16, as
  example 3 pins; the harvested test expected none, which was the cliff.
- Promoted reductions are built `ordered` (and `sub` must be ordered), so the verifier forbids
  `VECTOR` on them. Part 2 decides when a promoted add/sub may split (design Decision 4).
- A range on a `Carried` domain may be `VECTOR` only as the reduction range of an unordered
  `REDUCE` (a scan promoted by #559, which has no carry dependency left); a `CARRIED_LOOP` range and
  an ordered `REDUCE` never are. Alternative: a separate runtime-bound reduction domain, a larger
  vocabulary change, left out of #560.

- `schedule` alone decides `VECTOR`: it keeps a range scalar when any operation reachable from its
  body, including a `CALL`'s `scalar_body` that `expand_unroll` may inline, is one the lane form does
  not render. Alternatives: demote unsupported `VECTOR` ranges after expansion (a second place that
  decides), or extend the C renderer (the default lowering does not vectorize these either).

- A static carried loop's budget counts only its own arithmetic: the argument arrays it reads are
  prepared before its budget starts, so a substitution no longer pays for the factorization before it.
- Vectorizing a promoted add or sub reduction reassociates it; a sub becomes an add of negated terms
  with the same initial value. Width 1 and explicitly ordered reductions keep sequential order.
  `test_a_carried_running_sum_keeps_its_order` therefore pins exact order at width 1 only, as #559
  promises (maintainer's decision). It passed at 8 lanes only because its 9 trips are under the
  `2 * width` threshold, so the sum was never split.
- A shared nest selects at most one `VECTOR` axis, even when its stages would prefer different ones.
- A static `SELECT` may sit in a vector body only when every range of its condition is `UNROLL`, so
  expansion removes it. Every floating value in a mapped helper has one dtype, constants included.
- With `vector_width="auto"`, helpers take their width from the C macros, while scalar partial
  reductions plan for four accumulators. On AVX-512 hardware reductions therefore stay narrower than
  helpers; Part M shows whether that costs anything.

- A strided read-only operand of a vectorized contraction is staged into chunk-local storage so the
  reduction reads it at unit stride; per-row summation order and broadcast weights stay as they were.
- A reused strided transpose operand is copied when the vectorized output axis runs at least one full
  vector group; inside a vectorized mapped axis the contraction runs at width 1 and skips the copy.
- Loop-invariant values are computed in the outermost scope that binds all their ranges, except that
  reads stay inside a range that may be empty.
- Adjacent translated affine boxes merge, and vectorized mapped helpers keep their multidimensional
  coordinates, so no integer `DIV`/`MOD` decodes an index inside them.

- Scalarization budgets: 4,096 scalar operations per nest, 256 for a static carried loop's
  operations and result stores. `"auto"` width counts as 4 lanes when deciding whether a dense axis
  is short enough to scalarize. LDL^T switches from unrolled to looped between orders 12 and 13, and
  Cholesky between 15 and 16, the same sizes as the default lowering.
- `schedule` alone accepts scalar expansion, before vector selection. A nested reduction's trips
  count toward its consumer's cost, and a candidate whose exact check cannot finish stays rolled or
  keeps its `CALL`. Each accepted candidate's exact cost is charged, in acceptance order, against
  4,096 per graph and, across one procedure's nested graphs, 16,384 growth and 65,536 work, in the
  default scalarizer's units (unique emitted scalar arithmetic plus stores). Costs ignore sharing
  between candidates, so expansion never exceeds them; `expand_unroll` has no fallback. Separately
  lowered procedures do not share a budget. A static carried loop is rejected early when its output
  stores alone exceed its 256 budget.
- A reduction built from a static scatter or a fused scatter sum is `ordered`: it accumulates in
  index order, as NumPy's `add.at` does, at every lane width. Reductions over stored entries and
  promoted scans may still split.
- A non-floating value computed from floating operands (a cast, a comparison, `isfinite`) keeps
  its ranges scalar unless it is static and fully unrolled, and every stage of a vectorized mapped
  body must be eligible, integer stages included. Both are decided before vector selection.

- A callee is lowered once per distinct argument support, at most 32 variants per callee, after
  which calls use the general procedure; full support keeps the original procedure. A mapped body
  binds the union of its input windows' supports. Reductions narrow to the support only in a
  specialized callee, and procedure boundaries stay.

## Debt to settle before review

All three listed below move to follow-ups (maintainer's decision after an outside review): the
first to https://github.com/PREDICT-EPFL/scaly/issues/571, the other two to
https://github.com/PREDICT-EPFL/scaly/issues/570. Part 7 made `mapped_support_groups` public.

- `schedule.py` imports private `_Budget`, `_Evaluator`, `_static_loop` from `expand.py`.
- Hints travel as stage attrs (`lowering`, `sparse`, `auto_scalarize`, `scalar_kernel`).
- Every pure `CALL` carries a second rangeified copy of its callee (`scalar_body`).

## Found along the way

- The Zen 4 finding below led to https://github.com/PREDICT-EPFL/scaly/pull/569, which turns
  AVX-512 off for native builds by default (`SCALY_AVX512=1` restores it). Merged into this branch;
  measurements and baselines from here on are without AVX-512.

- `tests/linalg/test_sparse.py::test_factors_and_solves_match_scipy[arrow, hub first-amd]` fails
  under `--range-ir` on la015 only, from a CPU bug, not a lowering bug. With `-march=native`,
  GCC 13.3 loads halves with `vmovhpd mem, %xmmN, %xmm26`; on Zen 4 (Ryzen 9 7940HS, microcode
  0xa704108) a VEX `vmov{h,l}p{s,d}` into xmm16–31 sometimes merges the wrong half (reported by
  Tavis Ormandy, oss-security 2023-09-21; no AMD fix). Evidence: wrong in most free-running calls,
  right in every single-stepped run, right with `lfence` after any one of the loads, right with clang,
  `-mno-avx512f` or `x86-64-v3`. It threatens any `-march=native` build on la015, benchmarks
  included, under either lowering. Raised with the maintainer; not worked around here.

- Every Range IR suite before Part 6 ran at 8 lanes, since la015 built with AVX-512. At 4 lanes,
  f877f5c0 failed 83 tests (66 rolled extrema `SELECT`s in vector bodies, 10 stale staged reads on
  `UNROLL` axes, 2 compressed bounds on a shared vector axis, 2 stale `output_batch` annotations,
  the running sums, the seed pair). Part 6 fixed them in `_vectorize`. Measurements and gates run at
  4 lanes from here on.
- Part 7 ran the full Range IR suite with lanes forced to 2 and 8 as well. At 2 lanes a scatter of
  five terms onto one index was split into partial sums (fixed above); at 4 and 8 lanes it stayed
  sequential only because 5 is under `2 * width`. Two eligibility holes an outside review claimed
  reproduced as invalid GNU C at 2 and 4 lanes (fixed above); the third, dependent compressed
  output stages, is unreachable because sparse contraction regions are frozen.

- Part M, at 4 lanes against main at 4 lanes: Fatrop M = 6 passes (622 µs against 4,647 µs on
  main and the 912 µs gate; zero `DIV`/`MOD`; CasADi within 1.1e-14). The mapped and explicit
  matrix-vector products are within 1.07× of each other, but mapped is 2.8–3.5× slower than main
  (one accumulator per output row). Gram copies the transpose in every cell. Unbumpercars C = 8
  is 651× slower than main: `remove_stage` fuses an invariant 256-term dot product into loops it
  does not depend on. Part 8 fixes both regressions.
- Part 8: the cause of the repeated dot product was affine splitting, not `remove_stage`. A dense
  reduction nested inside loops it does not depend on is now computed once into a private buffer
  over its own ranges, and a vectorized matrix-vector reduction advances four output rows, each in
  order. Quick replays: Unbumpercars C = 8 at 6.4 ms (from 262 ms; main 0.40 ms), mapped matvec
  at 30–31 µs (from 75–94 µs; main 26.5 µs). The rest of the Unbumpercars gap needs its two
  derivative maps vectorized across cars: the mapped-body check counts hoisted weight copies, and
  three floating `SELECT`s on a rolled six-term reduction cannot be rendered in lanes. The
  maintainer moved that gate to https://github.com/PREDICT-EPFL/scaly/issues/571 (example 4) and
  #560's acceptance line now says so.
- Example 3's timing pin (fixed 8 lanes matching native 8 lanes) cannot be measured with AVX-512
  off, where 8 lanes are two 256-bit halves on both branches; the maintainer accepted it as not
  measurable. Its schedule pin holds. The same holds for example 2's absolute "near or below 18 µs"
  (an 8-lane AVX-512 figure): mapped matvec measures 30.7 µs at 4 lanes against 26.5 µs on main, so
  its within-2× pin passes and the absolute figure is accepted as not measurable on the same grounds.
- The cross-review found two reduction bugs, both fixed with tests at widths 1, 2 and 4:
  `combine_reduction` treated `sub` as `min` (an ordered `sc.scan` subtraction returned 1 instead
  of 92), and lane-split extrema merged partials by lane number, so `max` over +0.0 then -0.0
  returned +0.0. Partials now carry their winning input position and merge in input order.
- Unbumpercars C = 8 still executes 3.3× main's per-car arithmetic (3,207,624 against 976,438
  operations); its once-per-point pin is tested on a smaller stand-in. Both belong with #571's gate.

## Risks

- Range IR lowering is still slower than the default lowering. After Part 6, on CPU 1 at 4 lanes
  (lowering wall / C bytes): `ms2x15` default 5.0 s / 484 KB, Range IR 16.2 s / 356 KB (was 140 s /
  1.69 MB); `ms2x40` default 4.7 s / 492 KB, Range IR 33.8 s / 358 KB (was 195 s / 3.68 MB). Most of
  the rest is preparing producer arrays for carried loops that are then rejected (18 s on ms2x40),
  and `rangeify` graph construction (50 of 52.5 s on the sparse Gram Hessian `[coordinates]` test).

## Left out

- The remaining lowering-time gap and the callee graph copies: sharing callee graphs, removing
  `scalar_body`, moving hints off stages and splitting `select` chains in one pass go to
  https://github.com/PREDICT-EPFL/scaly/issues/570 (before #561). Deciding and expanding
  scalarization in one pass before vector scheduling, lazy static-loop inputs and multi-width CI
  go to https://github.com/PREDICT-EPFL/scaly/issues/571 (before #562). Moving `_fold_reorders`
  joined #561's scope.
- Two vector-selection gaps also go to https://github.com/PREDICT-EPFL/scaly/issues/571, which
  restructures that selection: lanes go on the innermost eligible axis rather than the unit-stride
  one (design §6.1; a column-major `(8, 64)` store picks the stride-8 axis), and reductions that
  `place_reductions` hoists are always scalar. So does the nested-graph walk that `schedule.py`
  repeats five times, and its use of `calls.STATIC_LOOP_BUDGET`.
- Test Sicko's two suggestions stay open: a test that only the 65,536 work cap rejects, and a long
  sparse scan at 4 lanes.

- `tests/benchmarks/test_sweep.py` dispatch metrics for a vectorized mapped call
  (`count_retained_vmap_work_per_iteration`, `count_shared_scalar_arithmetic_once`) count lane
  scratch, like the six neighbours already marked for #561's workspace and lane-scratch packing.

- `tests/codegen/test_vmap.py::test_vmap_sparse_hessian_c_source_is_one_mapped_loop[1]` under
  `--range-ir`: at width 1 the mapped result is copied into a staging buffer before its consumer.
  Writing it straight into the consumer's view is example 1 of
  https://github.com/PREDICT-EPFL/scaly/issues/561.

## Subagents

Parts 1, T, 1b, 2, 3, 4, 6, 7, M and 8 merged, Part M rerun after Part 8, and the cross-review
fixes merged. Next: the delta check on the fixes, then the pull request.
