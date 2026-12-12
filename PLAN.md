# Multistage native compilation

[Issue 632](https://github.com/PREDICT-EPFL/scaly/issues/632): GCC time of the first compiled
multistage PIQP solve after the Range IR cutover. The #598 owner (PR #635) owns Python pass speed
in `bufferize.py` and `passes/range/__init__.py`. Expect small textual conflicts in `bufferize()`,
`_Bufferize.__init__` and the `lower()` bufferize call; whoever merges second rebases.

## Parts

- [x] Profile the first solve (`benchmarks/results/issue-632/diagnostic/`, raw, ignored). GCC 13.3
  `-ftime-report`: 87% of 54 s in RTL expansion of one 20,903-line kernel; register liveness
  (`df live regs`, `df live&initialized regs`) 15 s against 0.7 s before the cutover, PRE 4.9 s
  against 1.1 s. Pre-cutover C kept each `cond` branch as its own procedure (largest 5.3k lines);
  the cutover splices branches inline in `_Bufferize.control`.
- [x] Diagnostic C rewrites of the cutover source (`variants/`, `outline.py`, single runs):
  `noinline` lane helpers 54 → 29 s but solve 227 → 262 µs; workspace pointers as macros, no
  change; every `cond` branch outlined as `static inline`, 54 → 29 s, solve 227 µs.
- [x] Fix: `cond` branches lower to procedures called from the `IF` chain, decision #53
  (`internal/notes/core_compiler_roadmap.md`). Single run on `mpc_arrow`: GCC 23.3 s, solve
  218 µs, source 1.78 MB, same PIQP status, iterations and solution. Banded: GCC 12.9 → 5.8 s,
  solve 16.5 → 16.0 µs.
- [x] Test: `tests/passes/range/test_bufferize.py::test_each_cond_branch_runs_in_its_own_procedure`
  fails on main (inline `FOR`), passes on the branch.
- [x] Full suite (not slow): 5,960 passed; C snapshots byte-identical. Draft PR #639.
- [x] Controlled study (local `benchmarks/results/issue-632/`, README in `notes/`): GCC 48.5 → 17.9 s
  and 13.3 → 5.6 s, solve 228 → 217 µs and 16.4 → 16.1 µs, PIQP agreement on every build.
  la015 handed to the #598 owner at 15:56; no heavy local job until they release it.
- [x] Rebased on main, node-ID baseline.
- [x] prune-tests: Test Sicko (gpt-6.2-sol) kept the one test, which alone fails with branches inlined.
- [x] Light pre-merge steps (ty, format, lint, docs, private names) at `e0ba9900`.
- [x] Cross-review at `e0ba9900`. Big picture (gpt-6.3-astra high), `fix-here`: workspace growth
  reported, diagnostic claims corrected; `update-downstream`: #587 duplication, #635 `scheduled`
  handoff (told the #598 owner). Taste (Fable 5.2 xhigh), changes needed: branch parameters
  renamed in the caller's scope, forward branches keep `noinline`, `branch_symbols` verified, a
  test for an aliased output, study data moved out of `internal/notes/` (skill after #638). Bug
  review (gpt-6.2-sol xhigh) missing: both attempts failed on the provider's content filter.
- [x] Delta check (Fable 5.2 low) at `f0e03884`: approve. Fixes 1 and 2 have no regression test; fix 1
  could not be reproduced on the old head either.
- [ ] Heavy pre-merge steps (pytest -n=auto, benchmark smoke) and the slow reproduction test once
  la015's lock is free (held by #634, then #598 measures).
- [ ] Description, ready, watch.

## Decisions

- Restore decision #53 inside `bufferize`: each branch is bufferized on its own, exactly as when it
  was inlined, then wrapped in a `PROC`. Rejected: a C-emitter outliner, which would rediscover
  regions and capture hundreds of hoisted buffers per branch; `noinline` lane helpers, which slow
  the solve 15%; re-lowering each branch function through `lower(symbol)`, which would re-schedule
  and re-scalarize branches under the callee policy and change the code inside them.
- A passthrough output aliased to its input binds to the input parameter inside the procedure, so
  no self-copy is emitted. A branch with no statements emits no call.
- Branch procedures are named after the branch function's symbol through the global name scope,
  and stay `static inline`, so GCC keeps small ones inlined. A forward-mode branch is `noinline`,
  as every forward-role procedure is (the macOS clang workaround).

## Left out

- Sharing the private buffers of branch procedures across calls in `pack_workspace`. The banded
  workspace grows from 11,328 to 24,128 B (the arrow one shrinks, 150,528 to 148,736 B). A packing
  redesign widens the issue beyond compile time. Owner: #587, its option (b).
- Emitting one procedure for identical branch bodies within one caller: `solve_refine_5_raw` and
  `solve_refine_6_raw` match after renaming. Deduplication is code size, not this issue's
  compile-time goal. Owner: #587, which does not say so yet (it covers `_support` variants).
