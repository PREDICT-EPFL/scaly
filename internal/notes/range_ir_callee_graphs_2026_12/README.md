# Range IR callee graphs and fusion boundaries

Measurements for [issue #570](https://github.com/PREDICT-EPFL/scaly/issues/570), on la015 on
2026-12-04. Two studies compared `main` at `2eb699eb` (default lowering) with the branch under
Range IR: `study/` at `dabdae3e`, and `study_r2/` at `bbd4b3f8`, after the review fixes.
`study.sh` drove both: it reruns the [#560 grid](../range_ir_schedule_2026_12/README.md)
unchanged and then example 1's lowering-time measurement. CPU 3 used the `performance` governor with boost off, and the build used four lanes.
Each timing is the median of five fresh processes.

## Example 1: lowering time of the sparse Gram test

`lowering_time.py` times every lowering that
`test_mpc_weighted_normal_equations_and_gram_derivatives[coordinates]` performs, in fresh
processes with an empty compilation cache, once with the default lowering and once with Range
IR.

| Revision | Range IR / default |
| --- | ---: |
| `main` `2eb699eb` | 59× (56.8 s against 0.96 s) |
| Branch, after part B (`fusion_time_after_*.json`) | 3.49–3.56× |
| Branch `dabdae3e`, five runs on CPU 3 (`study/lowering/`) | 2.50, 2.58, 2.61, 2.61, 2.67× |
| Branch `bbd4b3f8`, after the review dropped the sparse lookup cache (`study_r2/lowering/`) | 2.75, 2.78, 2.83, 2.85, 2.88× |
| Branch `b370e17b`, lookup cache restored (`study_r2/lowering_b370e17b/`) | 2.68, 2.70, 2.75, 2.76, 2.82× |
| Branch `ea4f711c` (`study_r2/lowering_ea4f711c/`) | 2.71, 2.73, 2.74, 2.74, 2.76× |

The 59× came from three sources:

- `split` re-simplified whole store trees without the shared memo.
- Callee graphs were rebuilt: the forward helper twice, and 702 builds over 63 keys for the PIQP
  solve.
- `from_box` rebuilt the same table thousands of times.

The default lowering takes 0.92–0.98 s in every run. Against `dabdae3e`, the final Range IR time
rose from 2.40–2.49 s to 2.54–2.56 s. The review's fixes cost that: walking reduction bodies in
`split`, and computing free ranges without keeping every range alive.

## Example 6: Fatrop paper chain stage Hessian, M = 6, N = 25

| Lowering | Median, µs | Range | Max absolute error vs CasADi |
| --- | ---: | --- | ---: |
| Main | 4,648.1 | 4,644.1–4,657.0 | 1.07e-14 |
| Range IR, `dabdae3e` | 621.7 | 620.2–625.2 | 1.02e-14 |
| Range IR, `bbd4b3f8` | 592.0 | 590.1–595.4 | 1.02e-14 |
| Range IR, #560 second run | 622.0 | 621.2–623.8 | 1.11e-14 |

The branch stays 290 µs or more under the issue's 912 µs. The fusion pin is
`test_the_stage_hessian_keeps_its_link_products_fused`.

## The rest of the grid

Every other Range IR cell is within 1.5% of the #560 second run (`study/summary.csv` against
`../range_ir_schedule_2026_12/rerun_f9072f1b/summary.csv`). The exception is Unbumpercars C = 8:
its Range IR step time fell from 6,374 µs to 1,370 µs, now that it stages the first layer's
producers and reads `pw` in place. That is still 3.4× main's 402 µs. One cell is noisy: the gcc
`auto` Gram cell on the branch has a coefficient of variation of 13.9%, but its median, 115.9 ns,
matches the 4-lane cell. Main's medians are within 1.4% of the #560 run, but its two
explicit-product cells varied by 5.4% and 7.6% here, against 1.5% and 0.7% in #560. No conclusion
rests on those two cells, which measure the default lowering this branch leaves unchanged.

In the second study, every cell is within 3% of the first. The exception is Fatrop, 4.8% faster.
Each study directory holds the per-process timings in `raw/`, `summary.csv` and the grid's
`run.log`. `study_r2/c/` holds the generated C at `bbd4b3f8`. The two later commits, which
restore the sparse lookup cache and read free ranges directly in `symbolic._free`, leave the
lowered programs of the sparse Gram Hessian and the Unbumpercars C = 8 Hessian byte-identical.
