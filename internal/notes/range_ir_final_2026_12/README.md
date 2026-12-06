# Final Range IR measurements for issue #571

[Issue #571](https://github.com/PREDICT-EPFL/scaly/issues/571), revision in [raw/revision](raw/revision)
(`dcc6c34c`, with the PIQP script's lock change from the next commit). la015, CPU 3, four lanes without
AVX-512, GCC 13, performance governor, boost off, under `~/.scaly-measuring`. The one-minute load
stayed below 0.95. The default lowering and Range IR come from the same checkout; Range IR is routed by
`internal/notes/range_ir_schedule_2026_12/sitecustomize.py`.

## Run times

Medians of five fresh processes; the full samples are in [raw/range-ir-final.log](raw/range-ir-final.log)
and the sweep CSVs.

| Kernel | Default, µs | Range IR, µs |
| --- | ---: | ---: |
| Mapped matrix-vector product | 26.48 | 26.33 |
| Explicit matrix-vector product | 128.95 | 26.23 |
| Unbumpercars Hessian, eight cars | 402.16 | 353.39 |

Both matrix-vector products meet the 26.5 µs reference of example 4. Unbumpercars passes its oracle in
every process and Range IR is 12% faster than the default lowering (example 5: within 5%).

## Multistage PIQP lowering

[raw/piqp_lowering_time.json](raw/piqp_lowering_time.json), from
`internal/notes/range_ir_piqp_2026_12/lowering_time.py`.

| Case | Default, s | Range IR, s | Ratio | Default C bytes | Range IR C bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| N = 15, sparse | 4.4 | 8.1 | 1.84 | 504,262 | 859,553 |
| N = 15, dense | 5.0 | 6.6 | 1.31 | 484,599 | 726,357 |
| N = 40, sparse | 4.8 | 7.7 | 1.61 | 515,129 | 821,864 |
| N = 40, dense | 4.8 | 6.5 | 1.37 | 492,815 | 736,618 |

Every case lowers in under 2× the default lowering's time. Both lowerings solve with status 1 in 10
iterations, but the results are not bitwise equal: in every case `x`, `y`, `z_bl`, `z_bu`, `s_bl` and
`s_bu` differ. `x` differs in 64 to 193 entries, by at most 2.2e-11 (well inside the test's 1e-8
tolerance). The first difference is the last-stage Cholesky pivot, where Range IR sums a dot product in
four accumulators (`internal/notes/range_ir_piqp_2026_12/kkt_trace.txt`). Only `z_l`, `z_u`, `s_l` and
`s_u` are bitwise equal. The C size is larger
in every case; the maintainer moved that pin out of the issue (see the pull request).

### After the review fixes

The review fixes (`dd3d04f6`) leave the Unbumpercars and matrix-vector C byte-identical, so the run times
above stand. They change the PIQP C, which was measured again under the lock
([raw/piqp_lowering_time_after_review.json](raw/piqp_lowering_time_after_review.json)). Other jobs
ignored the lock: the one-minute load was 9.3 to 16.5.

| Case | Default, s | Range IR, s | Ratio | Default C bytes | Range IR C bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| N = 15, sparse | 4.4 | 7.8 | 1.77 | 504,262 | 788,985 |
| N = 15, dense | 5.1 | 6.6 | 1.28 | 484,599 | 706,457 |
| N = 40, sparse | 4.8 | 8.2 | 1.70 | 515,129 | 790,008 |
| N = 40, dense | 5.7 | 6.5 | 1.13 | 492,815 | 704,746 |

Status, iterations and the differing outputs are as before.

## After merging main (#582)

`2dcfef7a` merges #582's destination passing into the branch. Everything above was measured again with
the same script under the lock, at a one-minute load of 1.7 to 4.5
([raw/after_main_merge/](raw/after_main_merge/)).

| Kernel | Default, µs | Range IR, µs |
| --- | ---: | ---: |
| Mapped matrix-vector product | 26.47 | 26.48 |
| Explicit matrix-vector product | 130.08 | 26.23 |
| Unbumpercars Hessian, eight cars | 402.16 | 352.27 |

| Case | Default, s | Range IR, s | Ratio | Default C bytes | Range IR C bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| N = 15, sparse | 4.4 | 9.4 | 2.16 | 504,262 | 1,331,938 |
| N = 15, dense | 6.0 | 8.2 | 1.37 | 484,599 | 1,274,482 |
| N = 40, sparse | 4.9 | 9.2 | 1.89 | 515,129 | 1,330,388 |
| N = 40, dense | 4.6 | 7.9 | 1.71 | 492,815 | 1,277,549 |

#582's bufferizer makes the PIQP C and its lowering larger. On main at `d79b2966` Range IR lowers
15 sparse in 4.08× and 40 sparse in 4.36× the default lowering's time, with 1,417,962 and 1,150,270
bytes of C ([raw/after_main_merge/piqp_lowering_time_main_d79b2966.json](raw/after_main_merge/piqp_lowering_time_main_d79b2966.json);
main has no `--vector-width`, so that run used `--range-ir` alone, which builds at the host's four lanes).
15 sparse therefore misses example 1's 2× by 8%; the maintainer accepted that for this pull request.
A profile of the merged 15-sparse case shows no single hotspot: `rangeify` 5.9 s (mostly normalization
the default lowering shares), `schedule` 4.9 s, `scalarize` 4.3 s, `bufferize` 3.7 s and `pack_workspace`
1.7 s, against 14.9 s for the whole default lowering under the profiler.

Status and iterations still agree; the differing outputs are the same six as above, `x` by at most
1.6e-11.

## Reproduce

```bash
internal/notes/range_ir_final_2026_12/run.sh benchmarks/results/range-ir-final
```
