# #629: one generated Function per measurement, closed loops as Scaly-only examples

Landing: two pull requests (maintainer, 2026-12-13). Part A, the function harness, lands first
from its own branch off `origin/main` as "Part of #629". Parts B1 and B2 stay on this branch, whose
draft closes #629 once A has merged and the branch is rebased.

## Parts

| Part | Examples served | Owns | State |
|---|---|---|---|
| A. Function harness | One harness for three functions; cold builds; sequences of inputs; 27 cells reproducible | `benchmarks/harness/function.py`, `benchmarks/harness/function_driver.c`, `benchmarks/cases.py`, `run.py` `function` subcommand, `sweep.py` sampling (`sample_values`, harvested inputs removed), `tests/benchmarks/test_function.py`, `benchmarks/README.md` harness section | delegated 2026-12-13 to gpt-6.2-sol, thread "Part A: function harness for #629", own worktree |
| B1. Closed-loop examples | Readable closed-loop examples (Pin 1 to 3) | `examples/closed_loop/**`, the four `foxglove-layout.json` moved there, the examples' tests | merged from `ted/closed-loop-examples` (gpt-6.2-sol); four IPOPT examples at the canonical points, `tests/test_closed_loop_examples.py` |
| B2. Retire the paired runners | Readable closed-loop examples (retirement, docs, CI) | `benchmarks/harness/{closed_loop,casadi_ipopt,recording,timing,study,report}.py`, `benchmarks/problems/*` closed-loop code and paired gates, `run.py` closed-loop/modes/study parts, `.github/`, `docs/benchmarks/`, `docs/dev/contributing.md`, `benchmarks/README.md` closed-loop sections, `tests/benchmarks/` closed-loop tests, `tests/viz/test_recording.py` | delegated 2026-12-13 to gpt-6.2-sol, thread "Part B2: retire paired closed-loop runners for #629", own worktree |

Shared contracts:

- A and B2 both edit `run.py` (A adds `function`, B2 removes `closed-loop`, `modes` and the study's
  closed-loop part) and `benchmarks/README.md` (different sections). Merged by the coordinator.
- B2 moves `race_cars` NLP helpers out of `problems/race_cars/closed_loop.py` and fixes the import
  lines in `sweep.py`; A edits `sweep.py`'s sampling. Generated C and samples of the 27 cells stay
  byte-identical: checked with a hash script over `build_kernel` and `sample_values` for every
  cell of `internal/notes/perf_2026_11_12/run.py`'s `GRID`, before and after.
- B1 names the examples `examples/closed_loop/{chain,race_car,neural_mpc,unbumpercars}.py`. B2's CI
  and docs call them by those paths.

## Decisions

- **Build like the JIT.** The harness renders with the host recipe and compiles with the JIT's
  flags (`compile_flags`, no-gather, no-SLP, vector libm, `SCALY_CC_OPT` honoured), but to an
  object linked into a plain C driver. Alternative: the sweep's `-O3 -march=native` through Google
  Benchmark; rejected because the issue measures what a user's first call builds and runs.
- **Plain C driver.** Batched `clock_gettime` timing, median and minimum per call over batches,
  no C++ or Google Benchmark. Alternative: generate a Google Benchmark wrapper per case.
- **Stack measured, not estimated.** The driver runs one call on a painted pthread stack and
  reports the high-water mark less a no-op baseline; Scaly's `frame_bytes` estimate is recorded
  beside it. Alternative: `-fstack-usage`, which gives frames without the call graph.
- **One binary for checks and timings.** The driver dumps each call's outputs; Python runs the
  case's check before the timing run, and a failed check records no timing. The measured function
  is generated and compiled once.
- **Cold by default.** Each case runs in a fresh process with an empty `SCALY_CACHE_DIR`; `--cache`
  reuses a directory, and the record keeps the entry count found at start.
- **Sweep cells are cases.** `sweep:<workload>:<size>` wraps any Scaly sweep kernel with its
  samples and dense reference, so the chain Hessian, and the other 26 cells, run unchanged.
  The sweep stays for the CasADi comparisons.
- **No harvested inputs.** Sweeps no longer read `representative_fe_inputs.npz`; the closed-loop
  runners that wrote it are retired in B2.
- **PIQP checks.** `solve` is compared with PIQP (status, iterations, solution); `setup` and
  `update` by solving their output state with the JIT `solve` and comparing with PIQP on the same
  or updated problem.
- **Profiling counters not collected.** The driver binary runs under `perf` or Cachegrind as is;
  which counters to collect by default waits on Gonçalo's answer on the issue.
- **B1 tests written by B1.** The example layout is left free by the issue, so B1 writes its tests
  first, against its own layout, and shows them failing.

## Left out

(none yet)
