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
- Part 3 moves a decision between passes: Range IR C may change; every changed file is read and
  the change explained in `internal/notes/range_ir_dedup_2026_12_07/README.md`.

## Parts

| Part | Examples | Files owned | Writer | State |
| --- | --- | --- | --- | --- |
| 1. One box tabulation and one affine-box inversion | One definition each | `symbolic.py`, `inline_stores.py`, `bufferize.py`, `rangeify.py` (`tabulate`, `_box_position`, `split`'s grid), `scalarize.py` (`box`, `read`'s inversion only) | this thread | done, Range IR C byte-identical |
| 2. One partial-evaluation path in `scalarize.py` | One definition each; Same output | `scalarize.py` | implementer, [Unify scalarize partial evaluators](t3-thread://v2/7075bcae-2339-46b8-a255-d2b542f6a20d/thread:delegated-task:command%3Amcp%3Ae28bb882-c9b7-4fa4-9fd3-293f30e0a698%3Adelegate-task%3Ad6eb3a9e-6819-4795-90a4-994bf9af4a8c), from `9fe97195`, started 2026-12-07 | merged (`0c9abde3`), Range IR C byte-identical |
| 3. Staging owned by `ending_ranges`; one-pass `schedule` | One definition each; Same output | `schedule.py`, `rangeify.py` (`run`'s staging rule, `split`), `tests/passes/range/test_schedule.py`, design note §5.3 and §6.2 | implementer, [Move invariant staging to ending_ranges](t3-thread://v2/7075bcae-2339-46b8-a255-d2b542f6a20d/thread:delegated-task:command%3Amcp%3Ae28bb882-c9b7-4fa4-9fd3-293f30e0a698%3Adelegate-task%3A876ca56f-8060-4ad8-8f9c-d8fe8c291472), from `9fe97195`, started 2026-12-07 | merged (`956e9009`); 24 of 68 Range IR C files changed, audited in the notes README; Unbumpercars C=8 Hessian 351.22 µs (main 352.12) |

Parts 2 and 3 own different files and start together once part 1 is merged.

## Tests

Both examples are structural or preservation statements: no new test. "One definition each" is
checked by reading the diff; "Same output" by `tests/test_c_snapshot.py` (default lowering), the
Range IR suite at 1, 4 and 8 lanes (`pytest --range-ir --vector-width W`), the equivalence gate, and
the Unbumpercars C=8 Hessian measured with `benchmark-study` against 352.3 µs on la015.
`test_a_dot_leaves_unrelated_loops_exposed_by_an_affine_split` calls `schedule` directly on a
hand-built graph to pin invariant placement; part 3 lowers a traced function instead, so the
test now covers rangeify's point count while still asserting what `schedule` produces.

## Decisions

- **Part 3: `ending_ranges` counts points instead of comparing range sets.** A request is staged when
  the loops around it run more points than its coordinates can take (product of coordinate bound
  spans). This catches what `place_invariants` placed after splitting a flat range (a reduction
  read at `r % 3` inside a 21-point loop) without delinearizing on `Expr`. Alternative: delinearize
  output and staged ranges by the shapes their reshapes pass through before propagation; rejected
  as more code and a second notion of the coordinates a value is asked at.
- **Part 3: constant `//`/`%` delinearization moves into `rangeify.split`.** Rangeify already
  compresses static index maps per store; splitting by constant divisors there replaces the
  short-only prepare split. `schedule` keeps one split, after vectorization, for divisors that
  `inline_stores` and `scalarize` introduce. Alternative (fallback if the gate shows lost vector
  axes at auto or 4 lanes): fold the short split into `_vectorize`'s own pass.
- **Part 3: copies, and splits whose two factors are both shorter than four, stay in `schedule`.**
  Splitting them in rangeify broke two sparse assemblies and replaced contiguous vector axes with
  strided ones; after vectorization, auto can still use the narrow inner axis.
- **Part 3: the point count skips clamped coordinates.** A join clamps each branch's address for
  iterations that select another branch, so comparing that span to the whole loop counts reads that
  never happen; unguarded, it changed staging in the two-car Unbumpercars adjoint and slowed it.
- **Part 2: one `_Evaluator` with a mode argument.** `value(node, env, auto=None)` evaluates
  statically; `auto=True/False` keeps ranges, replacing the separate `expand` and `fold_value`
  closures.

## Left out

- Chain M=9 Hessian lowering at four lanes is about 9% slower (82 → 89 s): the stores rangeify now
  stages cost more in scalarization (`expand_store`), more than removing `place_invariants` saves.
  #598 does not cover `expand_store`, and this runs against the reason #588 moved ahead of #562, so
  it is open for the maintainer (big-picture review, escalated).
