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
| 1b. Substitution scans | 4 (12×12 stage solve and banded solves at the budget orders straight-line; seed-pair callee parity) | `passes/range/expand.py`, `_unroll` in `schedule.py`, a new Range IR test for the procedure-shaped checks | delegated, parallel with 2 |
| T. Port harvested tests | 2, 3, 4, harvested slice 1–3 | new files `tests/passes/range/test_vectorize.py`, `tests/passes/range/test_schedule.py` | merged: 76 of 98 cases fail for the issue's reasons |
| 2. Vectorization (starts after Part 1 merges, since both edit `bufferize.py`) | 2, 3, 4 (mapped, dense, seed axes, loaded and dense reductions, carried bodies), test_vmap / public mapped block | `passes/range/bufferize.py`, the `VECTOR` choice in `schedule.py`, a shared lane-form builder taken out of `passes/program/widen_ranges.py` | delegated, parallel with 1b |
| 3. Contraction staging, invariant placement, and the demanded-slice box count (`test_demanded_slice_emits_affine_boxes` sees four boxes, three expected) | 2, 3, hoisting | `schedule.py` staging, `bufferize.py` | after 2 |
| M. Measurements on la015 | 1, 2, 3, Unbumpercars | `internal/notes/range_ir_schedule_2026_12/` | last |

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

- Scalarization budgets: 4,096 scalar operations per nest, 256 for a static carried loop's
  operations and result stores. `"auto"` width counts as 4 lanes when deciding whether a dense axis
  is short enough to scalarize. LDL^T switches from unrolled to looped between orders 12 and 13, and
  Cholesky between 15 and 16, the same sizes as the default lowering.

## Debt to settle before review

- `schedule.py` imports private `_Budget`, `_Evaluator`, `_static_loop` from `expand.py`.
- Hints travel as stage attrs (`lowering`, `sparse`, `auto_scalarize`, `scalar_kernel`).
- Every pure `CALL` carries a second rangeified copy of its callee (`scalar_body`).

## Found along the way

- `tests/linalg/test_sparse.py::test_factors_and_solves_match_scipy[arrow, hub first-amd]` fails
  under `--range-ir` on la015 only, from a CPU bug, not a lowering bug. With `-march=native`,
  GCC 13.3 loads halves with `vmovhpd mem, %xmmN, %xmm26`; on Zen 4 (Ryzen 9 7940HS, microcode
  0xa704108) a VEX `vmov{h,l}p{s,d}` into xmm16–31 sometimes merges the wrong half (reported by
  Tavis Ormandy, oss-security 2023-09-21; no AMD fix). Evidence: wrong in most free-running calls,
  right in every single-stepped run, right with `lfence` after any one of the loads, right with clang,
  `-mno-avx512f` or `x86-64-v3`. It threatens any `-march=native` build on la015, benchmarks
  included, under either lowering. Raised with the maintainer; not worked around here.

## Left out

- `tests/codegen/test_vmap.py::test_vmap_sparse_hessian_c_source_is_one_mapped_loop[1]` under
  `--range-ir`: at width 1 the mapped result is copied into a staging buffer before its consumer.
  Writing it straight into the consumer's view is example 1 of
  https://github.com/PREDICT-EPFL/scaly/issues/561.

## Subagents

Parts 1 and T merged. Running in worktrees on `gpt-6.1-sol` (xhigh, priority): Part 1b (substitution scans, seed-pair callee) and Part 2 (vectorization).
