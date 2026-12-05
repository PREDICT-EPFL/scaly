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
| Tests | all | thread | `conftest.py`, tests | done |
| A. `scalarize` | 2 | implementer | `passes/range/expand.py` → `scalarize.py`, `passes/range/__init__.py`, `_unroll` and its imports in `passes/range/schedule.py`, `ir/range.py`, `ir/range_spec.py`, `tests/passes/range/test_scalarize.py`, `tests/test_import_layering.py` | merged (`73cb5b16`, `d40f930c`) |
| B. Vector `SELECT` | 3 (second bullet) | implementer | `codegen/c.py`, `passes/program/vector.py`, the floating `SELECT` clause of `eligible()` in `schedule.py`, `tests/codegen/` | merged (`a1a8986f`) |
| A2. PIQP lowering | 1 | implementer | `passes/range/{scalarize,rangeify,inline_stores,__init__}.py`, `tests/passes/range/test_scalarize.py`, `tests/test_import_layering.py`, `internal/notes/range_ir_piqp_2026_12/` | merged (`a55c51ae`); C size still above the default lowering's, see Open risk |
| C. Scheduler rules | 3, 4, 5 | implementer | `passes/range/schedule.py`, minimal `passes/range/bufferize.py` (#582 rewrites it), `tests/passes/range/test_{schedule,vectorize,vector_safety,carried}.py`, `internal/notes/range_ir_scheduler_2026_12/` | merged (`95fcf253`): Unbumpercars C = 8 at 352.94 µs against 402.99 µs (load 3.6–4.8) |
| E. Consult fixes | 1 | implementer | `passes/range/{schedule,scalarize}.py`, `tests/passes/range/` | merged (`48b2ee20`): PIQP lowering 1.37–1.91×, C 726–860 KB |
| D. Widths, CI, simplification | 6 | thread (CI), implementer (trims) | `.github/workflows/ci.yml`; `passes/range/` except `bufferize.py` (#582), checked by hashes of the emitted C | CI done; trims merged (`2a762cf9`): 4,356 → 4,304 lines with all 984 emitted-C hashes unchanged; see Open risk |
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

5. `scalarize` expands dense ranges by one graph-wide budget, the same at every width, and reads a static
   carried loop's inputs lazily through an on-demand cache that resolves affine copies. A static loop's
   budget counts its own distinct arithmetic and result stores, not its producers.
6. Vector `SELECT` blends lanes bitwise in the GNU dialect and per lane in `c`. `eligible()` admits it only
   when the condition is a floating comparison or a boolean input: integer and index masks changed a
   scan's rounding, vectorized a mapped body the growth cap had rejected, and put index division into
   Hessian chunks. Part C may revisit this.
7. Range IR reads `calls.STATIC_LOOP_BUDGET` through `conftest.py` (it routes the value into
   `ScheduleTarget.unroll_budget`), so tests that patch the default lowering's budget patch both.
8. `test_scan_keeps_scalar_body_when_vectorization_is_unwanted` drops its width-one case: a scan expanded
   at width one and rolled at width four contradicts width-independent scalarization.

9. Part C keeps a general invariant placement in `schedule.py`: a reduction or an expensive expression
   (division, transcendental, reduction) is materialized over its own free axes when unrelated nonempty
   dense loops would repeat it. `place_reductions` is gone, but `ending_ranges` alone missed reductions
   whose axes only an affine split separates. Portable `auto` schedules with four lanes and uses two as
   the mapped-axis minimum; `scalar_kernel` stays at the call boundary for sparse layout copies.

## Open risk

Example 5 closed in part C's development run; the thread repeats it under the lock.

Example 6's line target (~2,800–3,200) is not reachable by behaviour-preserving deletion: coverage of
`passes/range/` is 97% and the trims kept every emitted C byte. Together with example 1's C size, it went
to the big-picture reviewer on 2026-12-05; its memo is
`internal/notes/range_ir_pins_2026_12/big_picture_consult.md` (verdict `fix-here`). Part E fixes its
findings 1 and 2 (dense `max`/`min` partial reductions bloating the PIQP C after part C; `scalar_kernel =
g.sparse` force-inlining sparse callees, which keeps 15 sparse above 2×) and the `stage_read` stride
floor. Findings 3 and 4 (remaining C-size gap split between #561 and an unowned outlining of carried and
cond bodies; the line target) go to the maintainer with the pull request.

Example 1 after A2 (loaded machine, load 11–38; the thread repeats it under the lock): lowering-time
ratios 2.40× (15 sparse), 1.42× (15 dense), 1.71× (40 sparse), 1.18× (40 dense); Range IR C is 834,492,
609,088, 674,067 and 618,910 bytes against 504,262, 484,599, 515,129 and 492,815. A2 places the
remaining bytes in inline carried and solver bodies (named stage procedures, #562) and carry and layout
copies (#561). Both lowerings solve in 10 iterations; `x` differs by at most 1.93e-11, first at the
last-stage Cholesky pivot, where Range IR sums a dot product in four accumulators. Ask the big-picture
reviewer, with example 5, whether the C-size pin waits for #561 and #562.

## Left out

The maintainer moved these out on 2026-12-05, after the big-picture consult:

- Example 1's C-size pin. After part E Range IR's PIQP C is 242–355 KB above the default lowering's.
  About 80–89 KB is copy and zero-trip loops: #561 (destination passing). About 150 KB is the
  `_support` procedure variants duplicating inlined carried-loop and cond bodies: a new issue, filed
  after merge, to share those bodies. About 88 KB is part B's vector `SELECT` blend helpers, kept
  because they make the sparse solve 8–13% faster (dense 4–6% slower).
- Example 6's line target (~2,800–3,200). The package stays at about 4,300 lines. The unification the
  consult found (about 250–350 lines: one partial evaluator in `scalarize.py`, shared box tabulation
  and affine-box inversion, delinearizing before `ending_ranges` instead of `split` and
  `place_invariants` in `schedule.py`) waits until #561 and #562 land: a new issue, filed after merge.
