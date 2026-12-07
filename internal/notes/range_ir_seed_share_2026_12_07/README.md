# Shared stage forward pass in Range IR (#594)

`run.sh` times the Neural-Process Model Predictive Control (NP-MPC) Jacobians `npmpc_jac` (N = 6,
12, 200) and `npmpc_decoder_jac` (W = 16, 64, 256) on la015 through three routes: the default
lowering and Range IR on the branch, and Range IR on `origin/main` at `0443e21b`. It also times the
race-car N = 5 and Unbumpercars C = 2 and C = 8 Hessians, the other benchmark kernels whose Range IR
C the change touches. Each cell runs five fresh processes on CPU 3 under the measurement lock, with
the performance governor, boost off, four lanes with AVX-512 disabled, glibc vector math and the
sweep's Clang 20 `-O3` build. `summarize.py` prints the medians.

```bash
internal/notes/range_ir_seed_share_2026_12_07/run.sh MAIN_WORKTREE OUT_DIR 5 [WORKLOAD:SIZES ...]
uv run internal/notes/range_ir_seed_share_2026_12_07/summarize.py OUT_DIR
```

`raw/` holds three runs, each with its run log, revisions and sweep CSVs. The revisions predate a
rebase onto #607, which touched only tests, and the fixes from review. Those leave the C of all six
NP-MPC cells byte-identical and change the Unbumpercars Hessians only by a repeated select on three
scalar statements, which was not re-measured.

## Sharing alone (`raw/sharing`)

Merging the state-seeded and control-seeded mapped loops computes `sin`, `cos` and the hidden-layer
`exp` once per stage, and Range IR got 17–35% faster than on main. It still ran 1.27–1.29× the
default lowering on `npmpc_jac` and 1.76× on `npmpc_decoder_jac` W = 64. The other machines' load
made this run noisy (max/min up to 1.38).

The rest of the gap was not duplicated work. Counting executed operations, Range IR ran 82,716
floating-point selects at N = 12 that the default lowering does not, about 6,900 per stage. Seed
x[1] never reaches the network, so the tangent of every layer is absent in that seed's row, and
`_Rangeify.plan` wrapped each read of a view of the tangent in `select(present, value, 0)`, once
per term of the next layer's product. The value behind the view was already masked where it was
stored.

## Sharing and one mask per value (`raw/masks`)

Without the repeated mask on views, selects drop to 15,516 at N = 12 and from 259,644 to 27,804
at W = 64. All six gate cells pass:

| cell | default µs | main Range µs | branch Range µs | branch / default | branch / main | max/min |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| npmpc_jac 6 | 5.15 | 8.14 | 4.88 | 0.947 | 0.600 | 1.038 |
| npmpc_jac 12 | 7.78 | 12.27 | 7.27 | 0.935 | 0.593 | 1.030 |
| npmpc_jac 200 | 128.46 | 204.33 | 120.96 | 0.942 | 0.592 | 1.013 |
| npmpc_decoder_jac 16 | 11.38 | 3.93 | 2.66 | 0.234 | 0.678 | 1.037 |
| npmpc_decoder_jac 64 | 24.95 | 52.62 | 23.94 | 0.960 | 0.455 | 1.011 |
| npmpc_decoder_jac 256 | 328.53 | 505.42 | 324.97 | 0.989 | 0.643 | 1.012 |

The NP-MPC C grows from about 57 KB to 60 KB, apart from W = 256, which shrinks to 50 KB.
Generation and Clang compile times stay within 4% of main.

The same run showed the eight-car Unbumpercars Hessian at 498.6 µs against 352.4 µs on main. There
the merge joined a body that calls `ctdt_pose_dot_raw` with a sibling that ran four stages per
vector, so the sibling ran one stage at a time.

## Bodies with calls left alone (`raw/calls`)

A body with calls or loops never runs across lanes, so the branch no longer merges it. The Hessians
match main, and the NP-MPC C is byte-identical to the `raw/masks` run, so its timings stand:

| cell | default µs | main Range µs | branch Range µs | branch / main | max/min | C bytes main -> branch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| race_cars 5 | 1.34 | 2.61 | 2.61 | 0.999 | 1.024 | 319,192 -> 316,607 |
| unbumpercars 2 | 155.36 | 139.61 | 139.72 | 1.001 | 1.003 | 239,204 -> 239,092 |
| unbumpercars 8 | 402.66 | 352.37 | 349.63 | 0.992 | 1.014 | 443,513 -> 392,721 |

Two pairs of call-free Unbumpercars bodies still merge, and the width tag of one merged length-8
loop changes from `4_4_4_4` to `2_4_4_4`. The timings show it is neutral.
