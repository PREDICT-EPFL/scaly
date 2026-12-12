# Controlled timing, before and after #598

`study.sh` on la015 under `~/.scaly-measuring`, 2026-12-12 17:18–17:43 CET: performance governor,
boost off, pinned to core 3, GCC 13.3 with `-O2 -march=native -mno-avx512f`. Before is the merge
base 95cbe399, after is 6fddfbaa. Each case runs three times per revision, alternating which runs
first. Medians, made by `summarize_timing.py`. Generation is Scaly's Python time to write the C;
native build is GCC; run time is the median solve (chain: one kernel call). Peak memory is the
generating process's maximum resident size.

| Case | Generation (s) | Native build (s) | Run time (us) | Peak memory (MB) | C, three runs each |
| --- | ---: | ---: | ---: | ---: | --- |
| chain M=9 | 40.90 → 24.90 (-39.1%) | 4.79 → 4.97 (+3.7%) | 267.4 → 267.1 (-0.1%) | 402 → 394 (-2.0%) | stable |
| multistage N=15 | 16.83 → 15.62 (-7.2%) | 25.38 → 25.38 (+0.0%) | 303.4 → 306.8 (+1.1%) | 334 → 358 (+7.1%) | stable |
| multistage N=40 | 17.02 → 15.59 (-8.4%) | 20.27 → 20.47 (+1.0%) | 769.7 → 767.9 (-0.2%) | 352 → 374 (+6.1%) | stable |
| CVXQP1_M | 13.31 → 13.02 (-2.2%) | 9.70 → 9.70 (-0.0%) | 43105.9 → 43187.0 (+0.2%) | 419 → 436 (+4.2%) | stable |
| first PIQP multistage solve | 23.22 → 22.03 (-5.1%) | 48.16 → 48.20 (+0.1%) | 228.3 → 227.7 (-0.3%) | 367 → 418 (+13.7%) | see counts |

- Generation is faster in every case: chain M=9 by 39%, the multistage solves by 7–8%, the first
  PIQP multistage solve by 5%, CVXQP1_M by 2%.
- Native build and run time are unchanged: the solve and setup objects of multistage N=15, N=40 and
  CVXQP1_M have main's machine code (`counts.md`), and chain's C is byte-identical, so their
  differences here (up to 3.7% on chain's build, 1.1% on N=15's run) are run-to-run noise.
- Peak memory is 4–14% higher on the PIQP cases. Releasing the verification cache's graphs does
  not change it (first solve, generation alone: 409 MB with the cache as committed, 414 MB with
  its graphs released, 394 MB on main); its source is not identified.
