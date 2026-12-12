# Investigate Linux test scheduling

The default four-worker run in [issue 633](https://github.com/PREDICT-EPFL/scaly/issues/633) slowed down around the sparse factorization cases. Use merged main at `95cbe399` as the reference. Keep the generated code, optimization, solver requirements and test selection fixed.

Owner: the thread "Shorten the four-worker Linux CI run", which took over from the delegated run on 2026-12-12. No subagents are running. Raw evidence lives in `build/ci-633` (gitignored) until it is committed under `internal/notes/ci_scheduling_2026-12-12/`.

- [x] Read the issue, workflow and repository rules. Check active changes and the branch base.
- [x] Inspect historical logs and compare the Platforms incident with runs on merged main. In parallel, prepare temporary worker timing and compiler instrumentation.
- [x] Compare isolated banded cases and cold full runs on GitHub-hosted Linux. Collect worker start and finish times, compiler elapsed time, test counts and total duration. Try scheduling alternatives with the same worker count and compiler settings.
  - Diagnostic run 48982247004 (head `e04d3a6e`), all 5,982 tests passed, same executed node-ID digest `903593cd…`. Load 2,050.7 s (EPYC 9V74), two-test batches 1,995.5 s (9V74), worksteal 1,064.8 s (EPYC 9V45, AVX-512, vector width 8). Worker busy fraction 49%, 52%, 92%. Under load, gw2 holds every `tests/integration/test_piqp_*` file and runs alone for 1,054 s; the other three idle about 1,500 s. Total test time 4,020 s (load) vs 3,917 s (worksteal), so the gain is distribution, not faster hardware. The banded compiles take 150–265 s in the full suite against 80–85 s isolated, all of it compiler CPU time.
  - The runner pool mixes CPUs, so the second diagnostic repeats load and worksteal (twice each, CPU recorded) and reduces the GCC 15 cost to one routine and one pass on a hosted runner (`internal/notes/ci_scheduling_2026_12_12/repro.sh`). Two-test batches are dropped: they did not help.
  - Isolation, same three node IDs, empty cache: GCC 13.3 on ubuntu-24.04 6.3 s (0.7 s per compile); GCC 15.2 on ubuntu-latest 252.5 s (80–85 s per compile, all of it in the child compiler).
  - la015 replay of one source (`ceba5763…`), identical flags `-O2 -march=native -mno-avx512f -fno-math-errno -fPIC`: GCC 13.3 0.54 s, GCC 15.2 135.6 s. GCC 15 time: dominator optimization 62%, backwards jump threading 20%, tree VRP 18%. The runner's `-march=x86-64-v4 -mtune=native` (AVX10 host) is therefore not the cause. Lock released 15:02 CET; la015 handed to the #632 owner.
- [x] Use the measurements to select a minimal change. Share a focused reproduction with the parent if the compiler needs separate work. Remove temporary instrumentation from the PR diff.
  - Second diagnostic run 48986038650: Xeon 6975P load 1,746.7 s and 1,884.3 s vs worksteal 1,114.8 s; EPYC 9V74 worksteal 1,402.8 s vs 2,050.7 s load in the first run. Hosted GCC: 13 3.4 s, 14 75.5 s, 15 82.5 s; `-fno-thread-jumps` 9.9 s; the `sparse_cholesky` call alone 35.3 s. Its end is a 14-step `(pivot ok || prev != 0) ? prev : k` status chain.
  - Change: `--dist=worksteal` in `.github/actions/test/action.yml`. Evidence and reproduction in `internal/notes/ci_scheduling_2026_12_12/`. Instrumentation moved there as `worker_timing.py`.
  - Pending: time `status_chain.c` with GCC 15 on la015 once the measurement lock is free (issue-598 holds it), to confirm whether the chain alone reproduces.
- [ ] Validate the final diff with PR CI and the Platforms run. Update the linked draft PR with results and known failures. Delete this plan once the work is complete.

## Decisions

- Work stealing applies to every platform the shared test action runs, not only Linux: restricting it needs a per-platform switch, and work stealing only moves tests that are still waiting. Alternative: Linux only.
- Local `uv run pytest -n=auto` keeps xdist's default; the issue is about CI. Alternative: `--dist=worksteal` in `addopts`.
- Compiler reductions run on GitHub-hosted runners, not la015, while other owners hold la015 measurement windows.

## Left out

- The GCC 15 compile-time blowup on the generated sparse factorization C: a compiler-side fix changes generated code and is separate work, as the issue's Pin says. Owner: no issue yet; file one with the focused reproduction after this merges, unless the maintainer assigns it earlier.
