# Plan: issue #570, shared Range IR callee graphs and fusion boundaries

Branch `ted/implement-issue-570`. Measurements and scripts go in
`internal/notes/range_ir_callee_graphs_2026_12/`.

## Baseline (la015, main `2eb699eb`)

Sparse Gram test (`coordinates`), lowering time over the test's 7 lowerings: default 0.96 s,
Range IR 56.8 s (59×). Nearly all of it was `_Rangeify.split` re-simplifying whole store trees
through `substitute` without the shared simplify memo. Passing `memo=self.memo` to `split`'s
substitutions (first commit) brings it to 4.0 s (4.2×). The rest: duplicate callee rangeify
(the forward helper twice; PIQP solve: 702 graph builds over 63 distinct keys) and `split`'s peeling.

## Parts

| Part | Examples | Owns | State |
| --- | --- | --- | --- |
| A. Honest `inline_stores` cost | 6 | `src/scaly/passes/range/inline_stores.py`, `tests/passes/range/test_inline_stores.py` | merged (`8ef6bb43`); the agent dropped twice on provider errors, so the coordinator ran its suites |
| C. Callee graph table, hints on graphs, renamed inlines | 1 (rangeified once), 2, 3, 7 | `rangeify.py` (`run`'s return, `control`, `nested`), `ir/range.py`, `ir/range_spec.py`, `passes/range/__init__.py`, `schedule.py`, `expand.py`, `bufferize.py`, `tests/passes/range/test_callee_graphs.py`, tests that put hints on stores | merged (`487314d9`); the agent dropped twice on provider errors, so the coordinator ran its suites |
| B. `ending_ranges`, view hoisting, one-pass `split` | 1 (time), 4, 5 | `rangeify.py` (`run`'s staging rule, `nested`'s invariants, `split`), `tests/passes/range/test_rangeify.py` | merged (`62d5fca6`); examples 4 and 5 pass; it left the timing at 3.5×, which decision 7 brings to 2.4–2.5× |

Failing tests already on the branch:
- `test_callee_graphs.py`: forward helper rangeified once (1), one graph per key and nested graphs
  verified and no `scalar_body` (2), shared graphs hoist their own invariants (3, passes on main,
  guards the sharing), no hints on stores (7).
- `test_rangeify.py`: `test_a_producer_read_under_an_added_loop_axis_runs_on_its_own_domain` (4),
  `test_a_mapped_body_reads_invariant_views_in_place_and_hoists_invariant_work` (5).
- `test_inline_stores.py`: `test_a_store_in_pieces_is_never_inlined_across_a_loop`,
  `test_cheap_work_is_not_recomputed_across_a_large_loop` (6). The Fatrop pin is
  `test_the_stage_hessian_keeps_its_link_products_fused` (existing).

Measurement pins (scripts in the notes directory): example 1's ratio
(`lowering_time.py`), Unbumpercars C = 8 Hessian counts for 4, 5 and 6, Fatrop M = 6 stage
Hessian time for 6.

## Decisions

1. **Hints live on `RangeGraph`.** `RangeGraph` gains `lowering`, `sparse`, `auto_scalarize` and
   `scalar_kernel` fields. `rangeify` returns a `RangeGraph` for the procedure, and `inline_stores`,
   `schedule`, `expand_unroll` and `verify_range` take and return the top-level graph, using the
   same code path as nested graphs. Alternative: a separate hints argument per pass beside a store
   list, which keeps two code paths.
2. **A pure call's template is the callee's own procedure graph, after its own pipeline.**
   `lower_function_range` keeps one table from the callee's specialized symbol (callee and argument
   support) to its graph after `inline_stores`, `schedule` and `expand_unroll`, built on first
   lookup. Callers look it up where they consider inlining: `_unroll`'s probe, `_vectorize`'s
   eligibility walk and `expand_unroll`'s evaluator. The callee's procedure is bufferized from the
   same graph. CALL nodes keep `callee` and mark purity (replacing the presence of `scalar_body`).
   Alternative: keep transforming a raw template in each caller's passes, which needs a per-pass
   table threaded through every pass and builds context-dependent copies. A side effect: templates
   now use the callee's declared input and output layouts, as its call sites do, where
   `scalar_body` assumed canonical layouts.
3. **Loop bodies, loop conditions and branches are cached per (callee, argument support, varying
   inputs)** in one table shared by every procedure of the lowering, and stay `body`, `cond` and
   `branches` attributes, since they are always inlined. Hoisting moves into the one `_Rangeify`
   that builds the graph, which records `argument_support` and `varying`.
4. **`bufferize` gives each inline site fresh private names.** Before inlining a graph, it renames
   the graph's private buffers to names allocated in the caller's scope, once per call or loop
   node, so that the hoisted prologue and the body share them and two sites never share one.
5. **A store reading a call whose callee is a scalar kernel does not vectorize.** The old
   eligibility walk saw the raw template's `SPARSE_CONTRACT` and kept such stores scalar; the
   expanded template no longer contains it, so `_vectorize` now asks the template's
   `scalar_kernel` instead. Without this, a layout copy after a call to a sparse callee
   vectorized and `fold_reorders` could not fold it
   (`test_layout_copies_move_into_the_expanded_callee_they_feed[csr]` under `--range-ir`).
   Alternative: keep each callee's rangeify-stage graph for the walk, a second lookup.
6. **`inline_stores` prices the substituted read** (part A). `_cost` counts the index arithmetic
   `_read` generates, excluding the consumer's own position, takes the highest cost among the
   reads, and keeps `_MEMORY_COST` at 4. The `once` rule still bypasses costing.
7. **`from_box` reuses its result for the same data over the same ranges** (coordinator, after
   part B). Lowering the Gram Hessian called it 8,218 times on 2,957 distinct inputs, nearly all
   from `fold_table` re-folding tables it had just built. The cache is weak on the first range.
   Range nodes were never freed, because `symbolic.ranges` cached each range under a weak key with
   a value holding that same range. A range's own entry now stays empty, so the cache and every
   range die with the lowering. Three runs: 2.54×, 2.44×, 2.42× (`boxes_time_*.json`). A weak
   cache of `simplify` results and stopping `inline_stores`' read costing at the first rejected
   read each moved the ratio by less than run-to-run noise, so neither is kept. Part B's cache
   of sparse lookups stays: the review measured no gain, but dropping it raised the pinned
   Range IR lowering time from 2.44 s to 2.62 s, 184 more tabulations of sparse positions.
8. **`CONCAT` and `STACK` stay views, except where a read repeats** (review). Each read of them
   picks a source with a select. They are planned afresh per request like the other views, but
   under a loop axis their coordinates do not use, and as invariants of a mapped or carried body,
   they are staged or hoisted once. This stages Unbumpercars' six-element input `CONCAT`
   (example 4) without staging every `CONCAT` asked at two coordinates. Alternative: part B's
   first version, which dropped them from the views altogether and departed from the design
   note's treatment of views.

## Left out

Nothing yet. Part B's runs and profiles are in `fusion_time_*.json` and `fusion_profile_*.txt`
(profiles trimmed to their first 120 lines).

## Part B execution

- [x] Confirm the three producer cases and the invariant-view case fail on the starting tree.
- [x] Record three baseline lowering runs, a profile, and Unbumpercars fusion/copy counts.
- [x] Stage nontrivial work when consumers add loop axes, and leave invariant views inline.
- [x] Partition static SELECT conditions together, respecting unreachable branches.
- [x] Check perturbations, record after measurements and profile, and run the assigned checks.
- [x] Commit each verified step and hand off the branch to the coordinator.

Part B's final checks: Ruff format and lint, ty, 319 Range pass tests, and 358 passing tests with
2 skips under the requested Range IR integration selection. All four supplied cases fail on the
baseline, pass after the changes, and fail under their respective staging/view perturbations.
The Unbumpercars counts pass both boundary pins. The three final lowering ratios are 3.558,
3.512 and 3.490, so example 1 still needs work before the issue can close.

