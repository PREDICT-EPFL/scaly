# Affine indices in stage derivatives

[Issue #71](https://github.com/PREDICT-EPFL/scaly/issues/71) asks for affine
indices in widened derivative loops. This probe uses the three-dimensional
Fatrop paper chain with M = 6 free masses, 39 states and 25 shooting intervals.
It builds both oracles through `DiscreteOCP.stage_problem()`. The
[November investigation](../fatrop_stages_2026-11-09/README.md#causes-ranked-by-their-measured-effect)
shows an earlier instance of the problem in the M = 3 Hessian.

## Generated loops

```sh
uv run --no-sync internal/notes/issue71_affine_derivatives_2026_12/measure.py \
  .venv/affine-derivatives-probe --probe-only --masses 6
```

The script compares `ted/implement-issue-71` and `HEAD` by default. It emits C
and records the affected loop names, trip counts and operators in each
`build.json`. It counts integer division and remainder in widened bodies.
The generated C also uses constant remainder expressions to size tail groups.

| Stage oracle | Base loops with integer `/` or `%` | Updated loops with integer `/` or `%` |
| --- | ---: | ---: |
| Jacobian | 0 of 35 | 0 of 35 |
| Hessian | 32 of 146 | 0 of 138 |

The base lowers elementwise operations over their output axes, merging adjacent
axes when the accesses are contiguous. That already gives the two 756-entry
Hessian sites, `i_t318` and `i_t439`, a 42-by-18 nest with affine reads. This
replaces the earlier `through_slice` change.

The base still widens these flat Hessian ranges:

| Trips | Ranges before widening | Integer operators | Cause |
| ---: | --- | --- | --- |
| 39 | `i_t176`, `i_t180`, `i_t186`, `i_t193`, `i_t199`, `i_t205`, `i_t226`, `i_t230`, `i_t236`, `i_t243`, `i_t249`, `i_t255`, `i_t283`, `i_t287`, `i_t293`, `i_t300`, `i_t306`, `i_t312` | `/6`, `%6` | `emit_domain` enumerates a demanded slice from offset 3. It visits three entries of the first row and six full rows. |
| 39 | `i_t330`, `i_t336`, `i_t342`, `i_t451`, `i_t457`, `i_t463` | `/6`, `%6`, `/18` | A second slice divides the recovered source index by 18 to find its row. |
| 18 or 21 | `i_t51`, `i_t100`, `i_t378`, `i_t503` and each range's `_2` variant | `/3` | `lower_scatter_sum` skips three unused adjoint components per link when copying or adding into consecutive slots. |

Widening now follows index temporaries and splits a flat range only when it can
fold every quotient and remainder in each segment. For example, `i_t330` now
copies the first three entries in a scalar loop, then widens six consecutive
entries for each of the six full rows. The load in the full-row helper uses
`i_t330_row` directly:

```c
for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k)
  v438[k] = (((i_t330_row + 1) * 18) + ((3 + (3 + ((i + k) < 5 ? (i + k) : 5))) - 6));
if (n == SCALY_WIDTH_8_8_8_8)
  l = *(const lanes_8_8_8_8_vec_mem*)(&s87[((36 + ((i_t330_row + 1) * 36)) + v438[0])]);
else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k)
  l[k] = s87[((36 + ((i_t330_row + 1) * 36)) + v438[k])];
```

No widened sites remain. Scalar loops still decode some demanded entries.
For example, `i_t331` uses `/39` to select a tangent direction and `%39` to
look up an entry in the index tables.
The eight scatter ranges now have three-column inner loops. With automatic
lane selection those loops run scalar, which accounts for the lower total
number of widened Hessian loops.

## Regression checks

On the base, `test_widening_recovers_rows_from_shifted_index_temporary` found
integer division and remainder and `test_forward_matvec_widens_seed_axis` found
no widened 17-trip seed loop. The derivative slice test passed on the base.
All three pass with the change.

Each removal below was tested with the other changes applied. The Jacobian
stayed at zero affected loops in every run.

| Removed change | Hessian loops with integer `/` or `%` | Test that failed |
| --- | ---: | --- |
| `_split_index_rows` | 32 of 146 | Shifted index temporary |
| Carry folding in `fold_arith` | 24 of 138 | Shifted index temporary |
| `batch_axis` marker | 0 of 138 | Forward matvec seed axis |
| `_independent_outputs` in place of the base's contiguous-store check | 0 of 138 | Forward matvec seed axis |

The carry folds a remainder interval lying entirely in a later quotient band.
The forward matvec writes four adjacent entries per seed. The marker lets
widening consider the batch loop, and the output check proves that each stride
advances a full row. Each lane preserves the order of its dot product.

## Measure on la015

```sh
CXX=clang++ uv run --no-sync internal/notes/issue71_affine_derivatives_2026_12/measure.py \
  benchmarks/results/fatrop-affine-derivatives
```

Use `--check-only --masses 6` to compile the generated kernels and check them
against a CasADi reference without timing. GCC uses
`-O2 -march=native -fno-math-errno` and the driver links glibc vector math.
The input and reference files matched byte for byte on both revisions. Each
revision had a maximum normalized error of `2.29e-16` for the Jacobian and
`2.60e-14` for the Hessian.

A timed run takes `~/.scaly-measuring`, pins CPU 3 and checks the governor and
boost settings before and after the run. By default it builds the M = 3, 6
and 15 stage Jacobians and Hessians. Google Benchmark calls each compiled
function directly with preallocated arrays. The script runs one process at a
time, alternates revision order and reports the median of five processes.
`study.json` holds the per-process results, revision medians and the 912 µs
Hessian target. See the [benchmark protocol](../benchmark_protocol.md#kernel-comparisons)
and the [C-79 closure](../c77_c79_implementation.md#the-c-79-todo-entry-at-closure).
