# Gram product transpose schedules

The timing study for [#71](https://github.com/PREDICT-EPFL/scaly/issues/71) compared
an 8 × 16 matrix times its transpose on la015. The [measurement script](measure.py)
forced each schedule for five fresh processes per cell. All 80 paired runs gave
bitwise-equal results. The glibc vector math runs agreed with these scalar math
library runs within measurement noise.

| Compiler | Lanes | In place, median ns | Copied, median ns | Copied / in place |
| --- | ---: | ---: | ---: | ---: |
| GCC | 1 | 220.8 | 303.1 | 1.37 |
| GCC | 2 | 220.9 | 172.0 | 0.78 |
| GCC | 4 | 221.0 | 97.7 | 0.44 |
| GCC | 8 | 220.8 | 303.9 | 1.38 |
| Clang | 1 | 161.4 | 302.5 | 1.87 |
| Clang | 2 | 161.6 | 197.9 | 1.22 |
| Clang | 4 | 162.1 | 85.0 | 0.52 |
| Clang | 8 | 162.4 | 304.5 | 1.88 |

The in-place schedule emits four scalar accumulators. The copied schedule
widens the transpose copy, output zero fill, and eight-column update inside
the sum at two and four fixed lanes. At eight fixed lanes only the 64-entry
zero fill widens. Eight columns are one group and the fixed-width trip test
requires two.

## Automatic width

Both compilers selected eight lanes with `-march=native` on la015. The generated
C selects eight with AVX-512 Foundation, four with AVX or a Scalable Vector
Extension width of at least 256 bits, two with SSE2 or AArch64, and one
otherwise. The preprocessor confirmed widths of eight, four and two in the
three runs. The four- and two-lane overrides keep the native compiler target
and change the generated width only.

In every automatic case the copied C uses `SCALY_WIDTH_8_8_8_8` for the
transpose copy, the zero fill and the eight-column update inside the sum.
The in-place C uses four scalar accumulators and emits no lane helpers.

| Compiler | Automatic width | In place, median ns | Copied, median ns | Copied / in place |
| --- | --- | ---: | ---: | ---: |
| GCC 13.3 | Native (8) | 220.8 | 126.5 | 0.57 |
| GCC 13.3 | Forced 4 | 221.0 | 98.0 | 0.44 |
| GCC 13.3 | Forced 2 | 221.0 | 172.4 | 0.78 |
| Clang 20.1 | Native (8) | 161.7 | 83.4 | 0.52 |
| Clang 20.1 | Forced 4 | 162.2 | 85.3 | 0.53 |
| Clang 20.1 | Forced 2 | 162.4 | 198.6 | 1.22 |

Each median comes from five fresh processes per schedule. The runs used
CPU 3, the `performance` governor, boost off and `-ffp-contract=off`.
The one-minute load was 0.51 when timing began. Both schedules passed the
NumPy reference check before timing and produced the same bits at all three
widths for each compiler. The [raw CSV](auto.csv) records all 30 pairs.
Run from the repository root on an idle la015:

```bash
OPENBLAS_NUM_THREADS=1 taskset -c 3 uv run --no-sync \
  internal/notes/issue71_transpose_schedules_2026_12/measure.py \
  benchmarks/results/gram-auto-review --auto --repetitions 5
```

## Lowering rule

For a reused right transpose whose sum reads contiguous memory and whose
columns are strided, use the copy when the output-column loop can widen.
Automatic widening requires four columns for this elementwise loop and lets
the compiler select the width. A fixed width above one needs two groups of
columns. A widened map uses its lanes across calls, so its body makes the
copy decision at one lane.

The copy wins at native width and at four lanes under both compilers. Clang
takes 22 percent longer at two lanes with either the fixed width or the
automatic override. The rule uses the same trip test for both compilers.

A right transpose with contiguous columns stays in place. A left transpose
with a strided sum is copied when that lets both operands read the sum
contiguously.
