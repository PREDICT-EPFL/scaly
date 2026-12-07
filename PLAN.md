# Plan: remove the duplicated evaluation, box and staging code in the Range IR passes (#588)

Issue: https://github.com/PREDICT-EPFL/scaly/issues/588. Moved ahead of #562, so the C snapshots
(default lowering) must stay byte-identical, and nothing under `src/scaly/passes/lowering/` or
`src/scaly/passes/program/` changes.

## Equivalence gate

`internal/notes/range_ir_dedup_2026_12_07/render.py OUT` renders the C snapshot corpus and small
benchmark kernels (chain M=3, race cars N=5, NP-MPC N=6, Unbumpercars C=2 and C=8) through Range IR
at 1, 4, 8 and auto lanes. The baseline from main (`b2ba55e4`) is in the scratchpad; each part
compares against it with `diff -r` (ignoring `times.json`).

- Parts 1 and 2 are refactors: Range IR C byte-identical.
- The box fix changes Range IR C; every changed file is read and the change explained in
  `internal/notes/range_ir_dedup_2026_12_07/README.md`.

## Parts

| Part | Examples | Files owned | Writer | State |
| --- | --- | --- | --- | --- |
| 1. One box tabulation and one affine-box inversion | One definition each | `symbolic.py`, `inline_stores.py`, `bufferize.py`, `rangeify.py` (`tabulate`, `_box_position`, `split`'s grid), `scalarize.py` (`box`, `read`'s inversion only) | this thread | done, Range IR C byte-identical |
| 2. One partial-evaluation path in `scalarize.py` | One definition each; Same output | `scalarize.py` | implementer, [Unify scalarize partial evaluators](t3-thread://v2/7075bcae-2339-46b8-a255-d2b542f6a20d/thread:delegated-task:command%3Amcp%3Ae28bb882-c9b7-4fa4-9fd3-293f30e0a698%3Adelegate-task%3Ad6eb3a9e-6819-4795-90a4-994bf9af4a8c), from `9fe97195`, started 2026-12-07 | merged (`0c9abde3`), Range IR C byte-identical |
| 3. Staging owned by `ending_ranges`; one-pass `schedule` | One definition each; Same output | `schedule.py`, `rangeify.py` (`run`'s staging rule, `split`), `tests/passes/range/test_schedule.py`, design note §5.3 and §6.2 | implementer | built, then reverted on the maintainer's decision after review (see Left out) |
| 4. Staged boxes sized to the box | Same output | `rangeify.py` (`demand`, `read`, `staged_position`), `tests/passes/range/test_rangeify.py` | this thread | done; 14 of 68 Range IR C files change, only in sizes and offsets |

Parts 2 and 3 own different files and start together once part 1 is merged.

## Tests

Both examples are structural or preservation statements: no new test. "One definition each" is
checked by reading the diff; "Same output" by `tests/test_c_snapshot.py` (default lowering), the
Range IR suite at 1, 4 and 8 lanes (`pytest --range-ir --vector-width W`), the equivalence gate, and
the Unbumpercars C=8 Hessian measured with `benchmark-study` against 352.3 µs on la015.
`test_a_matrix_read_in_overlapping_slices_stages_the_demand_box` now asserts the staged buffer's
size, which fails without part 4.

## Decisions

- **Part 3 is not in this pull request.** Review found that its point count, which compares trip
  counts with coordinate bound spans, does twice main's work on strided and diagonal reads and
  stages masked reads in the NP-MPC Hessian; that its rangeify split hardcodes a four-lane threshold
  in a pass that does not know the target; and that chain M=9 lowering got 9% slower. The
  maintainer chose to land parts 1, 2 and 4 and rework part 3 separately.
- **Part 2: one `_Evaluator` with a mode argument.** `value(node, env, auto=None)` evaluates
  statically; `auto=True/False` keeps ranges, replacing the separate `expand` and `fold_value`
  closures.

## Left out

- Part 3 (`place_invariants` and the two-pass `prepare` loop): stays with #588, which remains open,
  with the review's findings recorded there.
