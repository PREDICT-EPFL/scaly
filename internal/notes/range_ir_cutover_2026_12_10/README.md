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

`pre_cutover/compare.md` holds the 27 cells, medians of three fresh processes each. The raw rows,
the Fatrop timings and the PIQP tables are beside it.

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

## Test triage

`triage/` lists the tests that failed once the legacy lowering was gone and the two triage reports
that classified them. The maintainer kept, on 2026-12-10, Range IR's behaviour for a constant zero
times NaN or Inf: NaN in looped code, as NumPy gives, and 0 in scalarized code, which folds known
zeros. The maintainer also chose to fix as many of the remaining gaps as possible in #562, leaving
to their existing issues the ones those already own.
