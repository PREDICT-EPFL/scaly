# Table-driven narrowing thresholds

Each cell compares computing a whole value before a gather with computing only the gathered
entries. The picks are a sorted prefix of a seeded random permutation and must need an index
table. The requested fractions are 5%, 10%, 20%, 30%, 40%, 50%, 60%, two thirds, 75%, and 90%.
The result records the actual fraction after rounding to a whole number of entries.

| Case | Operation | Sizes |
| --- | --- | --- |
| `arithmetic` | Elementwise `a*b + a` | 984 and 8,192 entries |
| `sin` | Elementwise sine | 984 and 8,192 entries |
| `row_sum` | Sum across columns | 246 × 3 and 1,024 × 32 |
| `matvec` | Matrix times vector | 246 × 3 and 1,024 × 32 matrices |
| `matmat` | Matrix times matrix | 4 × 3 by 3 × 246 and 32 × 32 by 32 × 64 |
| `composed_scatter_sum` | A gather of a sum of two scatters of stored values | 984 and 8,192 entries, from two scatters of 738 and 6,144 values |

The ordinary variants force `LowerCtx._narrows` to refuse or accept the demanded domain.
Both elementwise variants keep the gather's producer stored so that lowering does not
inline it into the gather. All variants use Scaly's block lowering to keep the loop schedules.
Before optimization, the script counts a representative floating-point operation over the loop
trips and checks whether that computation reads an index table.

For matrix products, `narrowed` uses Scaly's existing strided schedule. `dot` uses the same
dense inputs, index tables, and gather, with a lowering patch that accumulates each dot in a
scalar before storing it. `sampled` calls Scaly's sampled matrix product directly, with both
input patterns fully populated in row-major order and the output pattern set to the picks.
That variant includes the sampled kernel's sparse index bookkeeping and writes compact output.
Its loop bounds are dynamic, so the lowered-program check reports the scalar accumulator
and table use in place of a static operation count.

For the sum of scatters, `whole` adds the scattered values into a dense buffer that the gather
reads, as before #427, and `narrowed` stores each value landing on a read entry straight into the
gather's output through its composed tables. Each scatter places its values at random entries of a
sum a third larger, so some read entries receive two values, some one and some none.

From the repository root, validate one tiny cell per case with one repetition.

```sh
uv run --no-sync internal/notes/hessian_assembly_2026_12_02/thresholds/study.py --check
```

On idle la015, run the full grid under the project's benchmark procedure. Allow about 2 to 4
minutes for the 100 cells.

```sh
uv run --no-sync internal/notes/hessian_assembly_2026_12_02/thresholds/study.py
```

The full run holds `~/.scaly-measuring`, requires a one-minute load average of at most 1.0,
and checks for the `performance` governor with boost disabled before and after measuring.
All variants use Clang with `-O3 -march=native -fno-math-errno -fveclib=libmvec`. The native
driver checks each result against NumPy and the whole kernel on the same fixed inputs. It
rotates variant order and takes seven batches per variant, calibrated to last about 20 ms or longer.
`results.json` beside the script holds the settings, raw batch times and call counts, and
the minimum and median nanoseconds per call. The smoke check writes no results.
