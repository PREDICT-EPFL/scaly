# Issue #571: scalarize Range IR before vector scheduling

Issue: https://github.com/PREDICT-EPFL/scaly/issues/571. Design: `internal/notes/range_ir_2026_12_02/design.md`
section 6 and decisions 10, 12, 13.

Pipeline after this issue: `rangeify → inline_stores → scalarize → verify_range(spec_expanded) → schedule →
verify_range(spec_expanded) → bufferize`.

## Baseline (main `e3948e92`, la015)

The `--range-ir` CI files plus `tests/ad` and `tests/codegen/test_extrema.py`, with the new
`--vector-width` option: width 4 and width 1 pass (3,415 passed, 18 skipped). Widths 2, 8 and auto:
see below once recorded.

## Parts

| Part | Examples | Owner | Files | State |
| --- | --- | --- | --- | --- |
| Tests | all | thread | `conftest.py`, tests | A and B tests committed in `1bd94170`; C tests pending |
| A. `scalarize` | 1, 2 | implementer | `passes/range/expand.py` → `scalarize.py`, `passes/range/__init__.py`, `_unroll` and its imports in `passes/range/schedule.py`, `ir/range.py`, `ir/range_spec.py`, `tests/passes/range/test_scalarize.py`, `tests/test_import_layering.py` | running since 2026-12-05 11:50 UTC, delegated thread "Range IR scalarize before schedule", branch reported on completion |
| B. Vector `SELECT` | 3 (second bullet) | implementer | `codegen/c.py`, `passes/program/vector.py`, the floating `SELECT` clause of `eligible()` in `schedule.py`, `tests/codegen/` | running since 2026-12-05 11:52 UTC, delegated thread "Range IR vector SELECT", branch reported on completion |
| C. Scheduler rules | 3, 4, 5 | implementer, after A and B merge | `passes/range/schedule.py`, `passes/range/bufferize.py`, `tests/passes/range/test_{schedule,vectorize,vector_safety,carried}.py` | not started |
| D. Widths, CI, simplification | 6 | thread | `.github/workflows/ci.yml`, `passes/range/` trims | not started |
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

## Left out

None yet.
