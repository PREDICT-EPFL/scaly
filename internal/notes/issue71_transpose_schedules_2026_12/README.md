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

The in-place schedule emits four scalar accumulators and no explicit lane
loops. The copied schedule widens the transpose copy, output zero fill, and
eight-column update inside the reduction at two and four lanes. At eight
fixed lanes only the 64-entry zero fill widens. The column loop has eight
trips and widening requires two groups. A forced copy with `lanes="auto"`
widens all three loops because automatic widening admits the eight-trip
column loop and leaves the width to the C compiler.

A dense floating-point matrix product copies a reused right transpose with
unit reduction stride when its copied output-column loop meets the fixed-width
trip-count threshold. With one lane, it reads the transpose in place. With
`lanes="auto"`, it applies the fixed-width threshold at eight lanes, the
widest automatic width. The 8 × 8 result therefore reads in place with
`auto` on AVX2 and gives up the roughly 2× speedup measured at four lanes.
At two fixed lanes the rule chooses the copy even though Clang ran it slower
on la015.
