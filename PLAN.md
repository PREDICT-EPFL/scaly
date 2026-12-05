# Issue #571: scalarize Range IR before vector scheduling

Issue: https://github.com/PREDICT-EPFL/scaly/issues/571. Design: `internal/notes/range_ir_2026_12_02/design.md`
section 6 and decisions 10, 12, 13.

Pipeline after this issue: `rangeify → inline_stores → scalarize → verify_range(spec_expanded) → schedule →
verify_range(spec_expanded) → bufferize`.

## Baseline (main `e3948e92`, la015)

The `--range-ir` CI files plus `tests/ad` and `tests/codegen/test_extrema.py`, with the new
`--vector-width` option: widths 1, 2 and 4 pass (3,415 passed, 18 skipped). After `bb4a8c64` (the
first width-8 run used glibc eight-lane math without AVX-512), width 8 and auto fail only the new
tests of this branch.

C's failing tests: `test_a_scalar_store_does_not_keep_its_readers_scalar`,
`test_a_mapped_body_with_a_contraction_vectorizes_its_batch`,
`test_a_column_major_store_vectorizes_its_unit_stride_axis`, the four- and auto-lane cases of
`test_mapped_matvec_widens_the_batch_under_the_ordered_reduction` (tests/passes/range/test_vectorize.py),
`test_mapped_runtime_weights_block_four_output_rows` and
`test_a_transposed_runtime_matvec_reduces_outside_its_lanes` (tests/passes/range/test_schedule.py).
Promoted-scan reassociation (example 3) is already covered by `test_trisolve_backward_dot_splits_into_lanes`.

## Parts

| Part | Examples | Owner | Files | State |
| --- | --- | --- | --- | --- |
| Tests | all | thread | `conftest.py`, tests | A and B tests in `1bd94170`, C tests in the next commit |
| A. `scalarize` | 1, 2 | implementer | `passes/range/expand.py` → `scalarize.py`, `passes/range/__init__.py`, `_unroll` and its imports in `passes/range/schedule.py`, `ir/range.py`, `ir/range_spec.py`, `tests/passes/range/test_scalarize.py`, `tests/test_import_layering.py` | running since 2026-12-05 11:50 UTC, delegated thread "Range IR scalarize before schedule", branch reported on completion |
| B. Vector `SELECT` | 3 (second bullet) | implementer | `codegen/c.py`, `passes/program/vector.py`, the floating `SELECT` clause of `eligible()` in `schedule.py`, `tests/codegen/` | running since 2026-12-05 11:52 UTC, delegated thread "Range IR vector SELECT", branch reported on completion |
| C. Scheduler rules | 3, 4, 5 | implementer, after A and B merge | `passes/range/schedule.py`, `passes/range/bufferize.py`, `tests/passes/range/test_{schedule,vectorize,vector_safety,carried}.py` | not started |
| D. Widths, CI, simplification | 6 | thread | `.github/workflows/ci.yml`, `passes/range/` trims | CI step done; trims after C |
| Measurements | 1, 5 | thread with `benchmark-study` | `internal/notes/range_ir_scalarize_2026_12/` | not started |

Shared contract between A, B and C: after `scalarize`, no `RANGE` has `AxisType.UNROLL` and no
`CARRIED_LOOP` that scalarize accepted remains; `schedule` never assigns `UNROLL`. `RangeGraph.scalar_kernel`
keeps its meaning (set by `scalarize`) until C decides whether `schedule` still needs it.

## Decisions

1. Tests force the vector width with a `--vector-width {1,2,4,8,auto}` pytest option next to
   `--range-ir`. It replaces the lanes of the JIT's native build recipe, so a test that sets its own
   lanes keeps them. Alternative: an environment variable read by the lowering.
2. The legacy `LDL^T` 12→13 and Cholesky 15→16 pins become sanity ranges: straight-line code at
   order 12 (Cholesky, positive definite solve) and 10 (`LDL^T`, symmetric solve), loops at 18 and 15.
   Alternative: pin the new budget's exact boundaries.
3. `tests/passes/range/test_expand.py` moves to `test_scalarize.py` with its module.
4. CI's `--range-ir` step gains `tests/ad` and `tests/codegen/test_extrema.py` (reductions are in
   `tests/passes/lowering/test_reduce.py`, already there). The two-lane run covers the scheduling
   files only (`tests/passes/lowering`, `tests/passes/range`, `tests/codegen/test_{vectors,vmap,extrema}.py`),
   2.5 minutes on four workers on la015. Alternative: the whole Range IR file set at two lanes.

## Open risk

Example 5 (Unbumpercars C = 8 within 5% of main) was 3.4× slower after #570 (1,370 µs against
402 µs). The maintainer wants no decision on it yet: if part C cannot close the gap, consult the
big-picture reviewer through `cross-review` on what to do before asking the maintainer again.

## Left out

None yet.
