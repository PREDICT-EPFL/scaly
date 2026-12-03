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
| 1. Scalarization | 4 (static carried loops #470/#496, small/sparse/`.scalar()`/width-1 bodies), suite parity on the 22 tests marked `#560` | `passes/range/expand.py`, the `UNROLL` choice in `schedule.py` (`_unroll` function) | implemented; checks below |
| T. Port harvested tests | 2, 3, 4, harvested slice 1–3 | new files `tests/passes/range/test_vectorize.py`, `tests/passes/range/test_schedule.py` | not started |
| 2. Vectorization | 2, 3, 4 (mapped, dense, seed axes, loaded and dense reductions, carried bodies), test_vmap / public mapped block | `passes/range/bufferize.py`, the `VECTOR` choice in `schedule.py`, a shared lane-form builder taken out of `passes/program/widen_ranges.py` | after T |
| 3. Contraction staging and invariant placement | 2, 3, hoisting | `schedule.py` staging, `bufferize.py` | after 2 |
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

## Left out

(none yet)

## Subagents

(none running)

## Scalarization worktree

- [x] Read the settled design and legacy policies; record the 90-failure parity baseline.
- [x] Implement bounded scalar evaluation and expansion of selected ranges and static carried loops.
- [x] Carry lowering hints and select UNROLL without consuming dense vector candidates.
- [x] Name shared scalar values across stores and derive procedure attributes from expansion.
- [x] Run formatting, lint, types, the assigned Range gates and the default suite; commit focused changes.

The coordinator authorized narrow `bufferize.py` changes for scalar sharing across stores and
`__init__.py` changes for procedure attributes. Vector emission stays with the next part.

Scalar expansion keeps floating-point operations ordered in static carried loops. It declines
runtime-dependent bounds, narrow floating stores, effects and blocked callees. Automatic support
masks use stored coordinates and the existing 4,096-operation estimate. Pure call templates live
under `scalar_body`, separate from executable nested graphs. Hoisted stages remain stored reads.

The coordinator also authorized temporary reuse of `program.scalarize._fold_reorders` for fully
expanded procedures. Move that helper when https://github.com/PREDICT-EPFL/scaly/issues/562 retires
the legacy module. Procedure boundaries in rolled carried bodies and argument-support
specialization remain with the coordinator. The scalarization worktree must report their failing
tests, including source-symbol assertions, without changing those boundaries or the tests.

The ten expansion regressions cover empty tables and domains, dependent compressed bounds,
runtime call reads, long stage chains, reduction scope, constant masks and bounded expansion.
The assigned Range/core gate has 1,167 passes, two skips and six known failures: the stage procedure
boundary, the rolled column procedure symbols, the remaining `_reordered` solve names and seed-pair
argument support. The four sparse PIQP integration regressions pass after preserving runtime reads
while expanding compressed reductions. The default suite has 5,906 passes and 18 skips. The full
Range run has 5,860 passes, 53 skips and 11 failures: the six above, four excluded vector cases and
`test_factors_and_solves_match_scipy[arrow, hub first-amd]`. The last case's symmetric solve is wrong
only with reorder folding enabled; disabling it restores agreement within 1.12e-16. Reusing the
helper on the strided `b[:, 0]` copy needs followup outside this part. Formatting, lint and strict
types pass.
