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
- [x] Controlled study (`internal/notes/multistage_native_compile_2026_12_12/`): GCC 48.5 → 17.9 s
  and 13.3 → 5.6 s, solve 228 → 217 µs and 16.4 → 16.1 µs, PIQP agreement on every build.
  la015 handed to the #598 owner at 15:56; no heavy local job until they release it.
- [x] Rebased on main, node-ID baseline.
- [ ] prune-tests (Test Sicko on gpt-6.2-sol, task "Prune tests for #632").
- [ ] Pre-merge hook and the slow reproduction test after the #598 study; cross-review (Fable
  xhigh for taste, sol for bugs, astra big picture); description; ready.

## Decisions

- Restore decision #53 inside `bufferize`: each branch is bufferized on its own, exactly as when it
  was inlined, then wrapped in a `PROC`. Rejected: a C-emitter outliner, which would rediscover
  regions and capture hundreds of hoisted buffers per branch; `noinline` lane helpers, which slow
  the solve 15%; re-lowering each branch function through `lower(symbol)`, which would re-schedule
  and re-scalarize branches under the callee policy and change the code inside them.
- A passthrough output aliased to its input binds to the input parameter inside the procedure, so
  no self-copy is emitted. A branch with no statements emits no call.
- Branch procedures are named after the branch function through the global name scope, and stay
  `static inline`, so GCC keeps small ones inlined.

## Left out

- None yet.
