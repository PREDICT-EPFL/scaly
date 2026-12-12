# Reduce cold generation work

Issue [#598](https://github.com/PREDICT-EPFL/scaly/issues/598) targets the Range and Program passes on merged main. The native compiler investigation belongs to [#632](https://github.com/PREDICT-EPFL/scaly/issues/632). Draft: [#635](https://github.com/PREDICT-EPFL/scaly/pull/635). One writer, no subagents.

## Parts

- [x] Reproduce repeated Range verification and per-store read discovery in focused tests (de171de3).
- [x] Reuse Range and Program read facts, scalarize traversal results, and Range verification results. Program verification runs in one walk and keeps its scope checks.
- [x] Remove `name_products` and duplicate scalar preparation. `bufferize` names a product used twice outside lane code, which is the rule `name_products` applied. Snapshots byte-identical.
- [x] C equality from generation alone (`study.sh counts`): chain M=9 byte-identical; CVXQP1_M, multistage N=15/N=40 and the first PIQP solve differ only at three sites each, where a scalar loop that contains a vector loop now names `10.0 * v` or `0.0001 * acc` used twice. Same value, so same results.
- [x] prune-tests: Test Sicko (gpt-6.2-sol, thread `Test Sicko: prune #598 tests`, branch `ted/prune-generation-tests`, no commits) deleted nothing. Its SUGGEST became `test_sharing_names_values_without_walking_each_store`. Open REWRITE flags: count verification rule checks per graph and spec; check that a rewritten statement is prepared again.
- [x] Added by the thread: `schedule.py` per-store traversals, the largest remaining cost after the above (chain M=9: `place_invariants` 4.7M visits, `stage_reads`, `_store_product` and `_vectorize` 2.4M each). Stores without loops return early from `place_invariants`, `contraction` and the first store loop of `_vectorize.run`; `stage_reads` reads a per-node list of product reductions. Chain M=9 toposort visits 17.8M → 1.45M, C unchanged. Test: `test_scheduling_reads_a_value_once_across_the_stores_that_share_it`.
- [ ] Controlled run on la015 with `internal/notes/generation_passes_2026_12_12/study.sh`, after the #633 and #632 studies release `~/.scaly-measuring` and hand over. Record visits, generation, native build and execution timings, and output equality.
- [ ] Finish: rebase, simplify, prune-tests, pre-merge hook, cross-review, description, watch.

## Decisions

- `schedule_values(lanes=False)` names a floating product of two locals used twice; `bufferize` passes it outside lane helpers and vector loops. Naming them everywhere grew chain M=9 C from 852 KB to 963 KB. `name_products` also skipped scalar loops that merely contain a vector loop; the new rule names those three sites per PIQP solve. Alternative: reproduce that skip, which needs a walk of each loop.
- `prepare_scalar` skips the statements `bufferize` already scheduled, identified by node identity, so any statement a later pass rewrites is prepared again. Alternative: fold all preparation into `bufferize`, which would need `pack_workspace` and `coalesce_stores` to schedule their own output.
- The Range verification cache lives for one `lower_function` call, keyed by graph identity and spec, and keeps each graph alive so its identity cannot be reused.

## Left out

- `place_invariants` and box-helper deduplication: #588.
- Support-variant deduplication: #587.
- The C emitter and GCC build cost: #632. The emitter's `_ordered_accumulators` and `_lane_defines` walks are now the largest node walks on chain M=9.
- Removing `place_invariants` itself: #588 was closed as not planned; this issue only makes it skip stores without loops.
