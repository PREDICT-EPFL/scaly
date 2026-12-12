# Reduce cold generation work

Issue [#598](https://github.com/PREDICT-EPFL/scaly/issues/598) targets the Range and Program passes on merged main. The native compiler investigation belongs to [#632](https://github.com/PREDICT-EPFL/scaly/issues/632). Draft: [#635](https://github.com/PREDICT-EPFL/scaly/pull/635). One writer, no subagents.

## Parts

- [x] Reproduce repeated Range verification and per-store read discovery in focused tests (de171de3).
- [x] Reuse Range and Program read facts, scalarize traversal results, and Range verification results. Program verification runs in one walk and keeps its scope checks.
- [x] Remove `name_products` and duplicate scalar preparation. `schedule_values` now names every shared product, which is the two-use rule `name_products` restored. Snapshots byte-identical.
- [ ] C equality on chain M=9, multistage N=15/N=40, CVXQP1_M and the first PIQP multistage solve, from generation alone, before the controlled run.
- [ ] Controlled run on la015 with `internal/notes/generation_passes_2026_12_12/study.sh`, after the #633 and #632 studies release `~/.scaly-measuring` and hand over. Record visits, generation, native build and execution timings, and output equality.
- [ ] Finish: rebase, simplify, prune-tests, pre-merge hook, cross-review, description, watch.

## Decisions

- `schedule_values` names every floating product used twice instead of leaving it at both uses. The exemption existed for the register estimate of the deleted `widen_ranges` (#166). Alternative: keep a separate naming pass after preparation, which is the walk this issue removes.
- `prepare_scalar` skips the statements `bufferize` already scheduled, identified by node identity, so any statement a later pass rewrites is prepared again. Alternative: fold all preparation into `bufferize`, which would need `pack_workspace` and `coalesce_stores` to schedule their own output.
- The Range verification cache lives for one `lower_function` call, keyed by graph identity and spec, and keeps each graph alive so its identity cannot be reused.

## Left out

- `place_invariants` and box-helper deduplication: #588.
- Support-variant deduplication: #587.
- The C emitter and GCC build cost: #632.
