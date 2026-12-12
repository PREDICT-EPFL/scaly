# Reduce cold generation work

Issue [#598](https://github.com/PREDICT-EPFL/scaly/issues/598) targets the Range and Program passes on merged main. The native compiler investigation belongs to [#632](https://github.com/PREDICT-EPFL/scaly/issues/632). Draft: [#635](https://github.com/PREDICT-EPFL/scaly/pull/635). One writer, no subagents.

## Parts

- [x] Reproduce repeated Range verification and per-store read discovery in focused tests (de171de3).
- [x] Reuse Range and Program read facts, scalarize traversal results, and Range verification results. Program verification runs in one walk and keeps its scope checks.
- [x] Remove `name_products` and duplicate scalar preparation. `bufferize` names a product of two locals used twice within one run of stores outside lane code. `name_products` worked per block, across runs and in `IF` branches; the corpus has no product that only that reach named. Snapshots byte-identical.
- [x] C equality from generation alone (`study.sh counts`, `normalize_c.py`): chain M=9 byte-identical; multistage N=15/N=40, CVXQP1_M and the first PIQP solve identical apart from generated value numbers, and the multistage N=15 solve object's machine code is identical to main's.
- [x] prune-tests: Test Sicko (gpt-6.2-sol, thread `Test Sicko: prune #598 tests`, branch `ted/prune-generation-tests`, no commits) deleted nothing. Its SUGGEST became `test_sharing_names_values_without_walking_each_store`. Open REWRITE flags: count verification rule checks per graph and spec; check that a rewritten statement is prepared again.
- [x] Added by the thread: `schedule.py` per-store traversals, the largest remaining cost after the above (chain M=9: `place_invariants` 4.7M visits, `stage_reads`, `_store_product` and `_vectorize` 2.4M each). `place_invariants` returns early from flags memoized across stores (costly work below, a reduction below); stores without loops return early from `contraction` and the first store loop of `_vectorize.run`; `stage_reads` reads a per-node list of product reductions. Chain M=9 toposort visits 17.8M → 1.45M, C unchanged. Test: `test_scheduling_reads_a_value_once_across_the_stores_that_share_it`.
- [ ] Controlled run on la015 with `internal/notes/generation_passes_2026_12_12/study.sh`, after the #633 and #632 studies release `~/.scaly-measuring` and hand over. Record visits, generation, native build and execution timings, and output equality.
- [ ] Finish: rebase, simplify, prune-tests, pre-merge hook, cross-review, description, watch.

## Decisions

- `schedule_values(lanes=False)` names a floating product of two locals used twice; `bufferize` passes it outside lane code: not in lane helpers or vector loops, not in a loop whose statements contain a widened range (`contains_lanes`, memoized), and not in the body a control loop inlines when its Range IR has a vector range (`in_lanes`, decided before inlining because the loop is built after its body). This is `name_products`' skip of widened loops, decided during lowering. Naming them everywhere grew chain M=9 C from 852 KB to 963 KB; naming them in loop bodies with lanes changed GCC's output at three sites per PIQP solve; with this rule the solves compile to main's machine code. Alternative: a post-pass over each loop, which is what `name_products` was.
- `prepare_scalar` skips the statements `bufferize` already scheduled, identified by node identity, so any statement a later pass rewrites is prepared again. Alternative: fold all preparation into `bufferize`, which would need `pack_workspace` and `coalesce_stores` to schedule their own output.
- The Range verification cache lives for one `lower_function` call, keyed by graph identity and spec, and keeps each graph alive so its identity cannot be reused.

## Left out

- Removing `place_invariants` and the two-pass `prepare` loop: #605. This issue only makes `place_invariants` skip, from flags memoized across stores, a store with nothing to place.
- Support-variant deduplication: #587.
- GCC build cost of the generated C: #632.
- Python walks in the C emitter (`codegen/c.py`: `_ordered_accumulators` 458K and `_lane_defines` 229K node visits on chain M=9, the largest walks left after this change): no issue. The emitter belongs to the #632 thread while its study changes it; editing it here would collide.

## Rebase

- If #639 merges first: its `_Bufferize.branch` child must also get `scheduled=self.scheduled`, or prepare_scalar revisits branch statements bufferization already scheduled.

## Review

- Big-picture (gpt-6.3-astra high) at dd2cc1af: `fix-here`. Fixed: read sets are now a compressed read graph walked once per statement (`_Reads`), `RangeGraph.with_roots` keeps identity for unchanged roots so the verification cache hits (25% fewer Range rule checks on the snapshot functions), reduction terms are marked scheduled and name two-use products outside lanes, Left out owners corrected. Measured, not changed: the per-store tagging `rewrite` in `_Bufferize.share` takes 0.0% (chain M=9) and 0.2% (multistage N=15) of profiled generation (`profile_share.py`).
- Bugs (gpt-6.2-sol xhigh) at dd2cc1af: changes needed. Fixed: `place_invariants` again moves work out of reductions inside stores without loops, now through flags memoized across stores (costly work below, a reduction below); `verify_program` checks every node's rule before reading attributes, and a PROGRAM rule rejects non-PROC children; reductions keep the two-use product rule; the quadratic read cache is gone (`_Reads`). Regression tests for each.
- Taste (claude-fable-5-2 xhigh) at dd2cc1af: changes needed. Its `place_invariants` and read-memory findings are the bug review's, fixed as above (8000 reads: 3.2 MB, main 3.5 MB). Restored the widened-loop products test with a scalar twin (`test_lanes_keep_a_product_used_twice_and_scalar_loops_name_it`) and the load case of the `schedule_values` test; both fail under the reviewer's mutations. The timing study records peak memory. The C recheck found that marking reduction updates scheduled lost the naming of an extremum's term (`fabs(x)` written twice in `max`); `reduce` now schedules the combined update, the C matches the reviewed structure again (value numbers blanked by `normalize_c.py`), and `test_a_scalar_reduction_names_a_term_it_writes_twice` pins it, with the bug review's product case. Notes taken: the schedule cost test does not reach `stage_reads`; `_fuse` with mapped loop calls and the tagging rewrite still walk per store.
- Delta checks at 3c92ccc4 (same models, low effort): bugs approve (4/4 resolved), big-picture approve (5/5 resolved), taste approve (4/4 resolved). Taste's optional follow-up taken: the reduction test now pins `reduce`'s `lanes` flag with the bug review's product case. Not taken: requiring both flags for a store without loops, since a REDUCE counts as costly and the check would change nothing.
- Loop-lanes fix (6fddfbaa, made after the delta checks because the C recheck showed three sites per PIQP solve compiling to different machine code): delta check by claude-fable-5-2 (low) approves. Open, not reproduced: `_has_lanes` also counts a loop's hoisted prologue and vector-reduction ranges, which main's widened-loop check did not, so such a loop could keep a two-local product at both uses where main named it; the reviewer's three attempts matched main.
