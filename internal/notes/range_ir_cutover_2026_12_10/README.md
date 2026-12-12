# Range IR cutover (#562)

## Pre-cutover gate

`run.sh` measured the default lowering against Range IR, routed by the `--range-ir` shadow switch,
on one clean checkout of `main` at `577b3a1b` (`pre_cutover/main.revision`), on la015 under the
measurement lock, four lanes, AVX-512 off, glibc libmvec, one core (`taskset -c 3`). It ran
2026-12-10 from 11:25 to 11:50. A documentation subagent was editing pages on the same machine at
the time; it builds the docs site and runs short examples, so treat differences under about 3% as
noise.

```bash
bash internal/notes/range_ir_cutover_2026_12_10/run.sh "$main_checkout" benchmarks/results/range-ir-cutover-562 3
uv run python internal/notes/range_ir_cutover_2026_12_10/compare.py benchmarks/results/range-ir-cutover-562
```

The pre-cutover 27-cell comparison, raw sweep files, and triage notes (`pre_cutover/`, `triage/`) were pruned after merge and live in git history.

| Gate | Default lowering | Range IR |
| --- | ---: | ---: |
| Fatrop M = 6 Hessian (under 912 µs), median of 5 processes | 4,646 µs | 782 µs |
| `CVXQP1_M` generation + C compile | 12.3 + 2.4 s | 9.5 + 4.0 s |
| `CVXQP1_M` solve | 50.7 ms | 48.6 ms |
| `YAO` generation + C compile | 10.3 + 3.8 s | 7.1 + 6.4 s |
| `YAO` solve | 26.3 ms | 29.3 ms |

Range IR is faster or within noise in 21 of the 27 cells. It is slower on `chain` M = 3, 5 and 9
(1.12, 1.05 and 1.06; #611 profiles these), on Unbumpercars C = 32 (1.08; #623 narrows its index
tables) and on `race_cars_jac` N = 50 (1.01, noise). `race_cars` N = 400 keeps 38,432 doubles of
caller workspace that the default lowering does not (#619). Generation is slower on `chain`
(19.4 s to 45.8 s at M = 9; #598 and #605).

## Final measurements

`final.sh` ran on la015 using detached checkouts of `origin/main` at `767838fc` and of the
finished cutover branch, after the review fixes. Each had its own locked `uv` environment. The run
used core 3, the performance governor, boost and AVX-512 off, four vector elements, glibc libmvec
and single-threaded BLAS. Clang 20 built the sweep kernels. GCC 13 built the Fatrop and PIQP
kernels. The first checkout alternated at each size and solver case. Each sweep cell used three
fresh processes per checkout.

```bash
git fetch origin main
bash internal/notes/range_ir_cutover_2026_12_10/final.sh benchmarks/results/range-ir-final-rerun
```

The run log (`final/run.log` in git history) covers 25 min 6 s on 2026-12-10. The lock was free. Checkout and
sync took 68 s, followed by 120 s waiting for the one-minute load average to fall to 2. The sweep
took 21 min 45 s and the Fatrop and PIQP cases 2 min 21 s.

| Gate | Main | Range IR |
| --- | ---: | ---: |
| Fatrop M = 6 Hessian (under 912 µs), median of 5 processes | 4,650 µs | 789 µs |
| `CVXQP1_M` generation + C compile | 12.26 + 2.44 s | 9.32 + 3.99 s |
| `CVXQP1_M` solve | 50.22 ms | 44.45 ms |
| `YAO` generation + C compile | 10.29 + 3.79 s | 6.74 + 6.34 s |
| `YAO` solve | 26.22 ms | 28.85 ms |

[The comparison](final/compare.md) gives the medians for all 27 cells (the raw per-cell sweep CSVs and provenance JSONs were pruned after merge and live in git history).

Range IR ran more than 3% faster in 21 cells: every neural MPC and decoder Hessian, the Chain and
neural MPC Jacobians, the decoder Jacobians at W = 16 and 64, the race-car Hessians, the race-car
Jacobians at N = 5 and 400, and Unbumpercars at C = 2 and 8. The decoder Jacobian at W = 256 and
the race-car Jacobian at N = 50 were within 3% of main. The four slower cells use the ratio of
Range IR time to main time.

| Cell | Run time ratio | Follow-up |
| --- | ---: | --- |
| `chain` M = 3 | 1.120× | Stage loops [#619](https://github.com/PREDICT-EPFL/scaly/issues/619), with profiles in [#611](https://github.com/PREDICT-EPFL/scaly/issues/611) |
| `chain` M = 5 | 1.052× | Stage loops [#619](https://github.com/PREDICT-EPFL/scaly/issues/619), with profiles in [#611](https://github.com/PREDICT-EPFL/scaly/issues/611) |
| `chain` M = 9 | 1.041× | Stage loops [#619](https://github.com/PREDICT-EPFL/scaly/issues/619), with profiles in [#611](https://github.com/PREDICT-EPFL/scaly/issues/611) |
| `unbumpercars` C = 32 | 1.085× | Narrower index tables [#623](https://github.com/PREDICT-EPFL/scaly/issues/623) |

An earlier run of this study found the neural MPC Hessians at N = 6 and 200 and the decoder
Hessian at W = 16 12 to 30% slower than main. [The regression note](npmpc_regression/README.md)
bisects that slowdown to the limit on cheap output pieces and the contiguous call views, and
records the fix. Those cells are now 6 to 13% faster than main.

The `race_cars` N = 400 Hessian still uses 307,456 bytes of caller workspace with Range IR. Main
uses zero. The stage-loop work covers this case. [#619](https://github.com/PREDICT-EPFL/scaly/issues/619)

The 27 median generation times add up to 64.2 s on main and 98.7 s on Range IR. Generation took
more than 3% longer in 16 cells and more than 3% less time in 11. The Chain M = 9 Hessian had the
biggest increase, from 19.16 s to 41.92 s. Its Jacobian went from 4.84 s to 10.34 s. The generation
work covers pass traversals and invariant staging. [#598](https://github.com/PREDICT-EPFL/scaly/issues/598), [#605](https://github.com/PREDICT-EPFL/scaly/issues/605)

C compile time grew 1.9 to 2.7 times for the race-car Hessians, whose source roughly doubles, and
3.1 times for Unbumpercars C = 32 (2.32 to 7.27 s), whose source grows from 379 to 1,161 kB, mostly
constant index tables.

### C snapshot sizes

The 21 files in `tests/baseline/c/` total 59,797 fewer bytes with Range IR, a 36.5% reduction.
Most of it is `wide.c`, whose 40 by 40 constant matrix is now read through index tables.

| File | Main bytes | Range IR bytes |
| --- | ---: | ---: |
| `float32.c` | 2705 | 2595 |
| `float32.h` | 2275 | 2282 |
| `forward.c` | 2598 | 2488 |
| `forward.h` | 2046 | 2053 |
| `jac.c` | 6995 | 8576 |
| `jac.h` | 2431 | 2438 |
| `seed_pairs.c` | 9294 | 6979 |
| `seed_pairs.h` | 2171 | 2178 |
| `solver.c` | 4518 | 4563 |
| `solver.extern.c` | 9445 | 9445 |
| `solver.h` | 3683 | 3690 |
| `spjac.c` | 11134 | 8593 |
| `spjac.h` | 3093 | 3100 |
| `vmap.c` | 7051 | 8270 |
| `vmap.h` | 2030 | 2037 |
| `vmap_multi.c` | 5821 | 5151 |
| `vmap_multi.h` | 2200 | 2207 |
| `wide.c` | 74780 | 17631 |
| `wide.h` | 2025 | 2032 |
| `workspace.c` | 5364 | 5547 |
| `workspace.h` | 2109 | 2116 |
| Total | 163768 | 103971 |

## Test triage

`triage/` lists the tests that failed once the legacy lowering was gone and the two triage reports
that classified them. The maintainer kept, on 2026-12-10, Range IR's behaviour for a constant zero
times NaN or Inf: NaN in looped code, as NumPy gives, and 0 in scalarized code, which folds known
zeros. The maintainer also chose to fix as many of the remaining gaps as possible in #562, leaving
to their existing issues the ones those already own.
