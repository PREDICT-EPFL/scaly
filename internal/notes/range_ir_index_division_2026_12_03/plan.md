# Range index division

Part F of [issue 559](https://github.com/PREDICT-EPFL/scaly/issues/559) removes runtime integer
division from the sparse Cortex-M solves through the Range compiler. Index values remain int64.
Guarded reads must remain safe even when the scheduler hoists their loads. The default compiler,
C snapshots, existing assertions and test-node baseline stay untouched.

The implementation starts from the Range design sections 4 and 5, the earlier index-map and sparse
contraction work, `symbolic.py`, `remove_stage.py` and the embedded solve tests. Work is sequential
on `part-f-index-division`, with a commit after each fix passes its narrow tests. Logs and generated
C remain untracked here. `status.md` records the latest restart point after each commit.

The fix reuses the existing gather clamp for promised indices too. Valid promised indices keep
their values, and the clamp gives coordinate decoding finite bounds. The alternative was carrying
value bounds through staged buffers and nested graph parameters. This change needs no new metadata.

- [x] Run both full suites before editing production code.
- [x] Trace the generated divisions to their Range constructs and add small failing regressions.
- [x] Fix each cause, check guarded reads and the relevant Range tests, then commit.
- [x] Run formatting, lint, type checks, Range and IR tests, embedded tests and slow index-map tests.
- [x] Run both full suites again and report results, decisions and remaining work.
