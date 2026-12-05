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

## Reproduce

```bash
internal/notes/range_ir_final_2026_12/run.sh benchmarks/results/range-ir-final
```
