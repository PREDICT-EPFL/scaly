# #71 timing study, 2026-12-02

Raw results from la015 for the timing gates of #71, run with each part's own `measure.py` under the
measurement lock (`performance` governor, boost off, one pinned process per cell on CPU 3, seeded
cell order, reference check before timing). The plan is on #71. The tmux server on la015 was
killed twice during the study, at about 14:2x and 14:53, so two scripts stopped early; what they
finished is below and says so.

## Fatrop paper chain stage derivatives

`issue71_affine_derivatives_2026_12/measure.py`, `origin/main` (`c51a57cc`) against the issue
branch at `b3228e16` (P2 to P7, with the first P6b, which recovered rows at widening). GCC 13 `-O2
-march=native`, 25 mapped stages through `DiscreteOCP.stage_problem()`, five processes per cell,
µs per call (`fatrop_study.json`):

| M | Kernel | Main | Branch | CV main / branch |
| ---: | --- | ---: | ---: | --- |
| 3 | Jacobian | 99.1 | 100.8 | 1.5% / 3.1% |
| 3 | Hessian | 5,007 | 5,386 | 4.3% / 4.3% |
| 6 | Jacobian | 490.3 | 482.8 | 0.7% / 1.1% |
| 6 | Hessian | 17,012 | 16,633 | 0.4% / 2.8% |
| 15 | Jacobian | 3,683 | 3,596 | 18% / 18% |

M = 15's Hessian did not run, and its Jacobian's spread makes it unusable. The M = 6 Hessian is 18
times the 912 µs gate on both revisions, although the branch has no widened loop with `/` or `%`
(main has 34 of 146). The Jacobian is close to the 2026-11-09 note's 568 µs while the Hessian is 7
times its 2,419 µs, so how this script's Hessian relates to the note's must be settled before the
gate is judged.

## Slices and elementwise operations as nests (#556)

`issue71_nest_lanes_2026_12/measure.py study`, main merge base `c51a57cc` against #556's head
`a4b9d450`, Clang 20 `-O3 -march=native`, ns per call (`nest_lanes_runs.txt`). The run stopped
after three processes per unbumpercars cell.

| Hessian | Main | #556 | Change |
| --- | --- | --- | ---: |
| Unbumpercars C=8 | 371,578 · 371,689 · 372,227 | 370,672 · 370,546 · 370,506 | −0.3% (medians) |
| Chain M=9 (identical binaries) | median 503,284 of 5 | median 531,345 of 5 | spread 502,882–564,934 |

The unbumpercars gate (within 5% of main) passes. The chain binaries are byte-identical, so its
spread on #556's cells measures the machine, not the change.

## Mapped matrix-vector product

`issue71_mapped_matvec_2026_12/measure.py`, the issue branch before the mapped-input copy
(`eff38278^1`) against `b3228e16`, `--lanes auto`, Clang 20 kernels, one process per cell, run five
times (`matvec-1.json` to `matvec-5.json`), µs per call:

| Kernel | Base | Head |
| --- | --- | --- |
| `mapped` | 20.06 · 20.14 · 20.02 · 20.11 · 20.10 | 17.81 · 17.56 · 17.58 · 17.73 · 17.56 |
| `explicit_product` | 106.7 · 156.5 · 153.9 · 148.8 · 158.5 | 159.5 · 154.4 · 151.7 · 151.1 · 164.1 |

`explicit_product`'s C is byte-identical on both revisions; its first base run is an outlier.
`mapped` runs at about 0.12 of `explicit_product`, so the 2× gate passes on both revisions, and the
input copy makes `mapped` 12.5% faster.

## Gram product schedules (#555)

`issue71_transpose_schedules_2026_12/measure.py --repetitions 5` at `b3228e16`: the 8 × 16
`a @ a.T` with the transpose read in place or copied, five processes per cell, median ns per call
(`gram.csv`). All 80 runs gave bitwise-equal results.

| Compiler | Lanes | In place | Copied | Copied / in place |
| --- | ---: | ---: | ---: | ---: |
| GCC | 1 | 220.8 | 303.1 | 1.37 |
| GCC | 2 | 220.9 | 172.0 | 0.78 |
| GCC | 4 | 221.0 | 97.7 | 0.44 |
| GCC | 8 | 220.8 | 303.9 | 1.38 |
| Clang | 1 | 161.4 | 302.5 | 1.87 |
| Clang | 2 | 161.6 | 197.9 | 1.22 |
| Clang | 4 | 162.1 | 85.0 | 0.52 |
| Clang | 8 | 162.4 | 304.5 | 1.88 |

(`libm` none; the glibc rows agree within noise.) Copying wins only when the copied schedule's
output loop takes lanes: the 8 × 8 result has eight columns, below widening's threshold of two lane groups at eight lanes,
so it runs scalar. So the faster schedule depends on the lane count the build picks (`auto` is eight
on la015, four on AVX2), not on the strides alone.
