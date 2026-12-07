# Wave 2 timings on la015

All four blocks ran sequentially under one measurement lock on CPU 3. The host used the performance governor, with boost disabled. Generated kernels used four lanes with AVX-512 disabled. `OMP_NUM_THREADS` and `OPENBLAS_NUM_THREADS` were both 1. The sweep used Clang 20 `-O3 -march=native -mno-avx512f -fno-math-errno -fveclib=libmvec`. The solve blocks used the archived GCC 13 `-O2` recipe with the same native, AVX-512, and math-errno flags.

## A. Prototype Range IR cutover fixes

**6 of the 22 archived regressions cleared** the 1.05× default threshold. Wave 2 retested 14 of those 22. The other 8 cells are outside this sweep. The cells that cleared were `npmpc 6`, `npmpc 12`, `npmpc_jac 6`, `npmpc_decoder 16`, `npmpc_decoder 64`, `npmpc_decoder 256`.

For `chain M=9`, the Range IR kernel compile time went from 134.376 to 118.058 s (-12.1%). Runtime went from 424.362 to 447.238 µs (+5.4%). The prototype ran at 1.740× the archived default time.

15/15 prototype cells passed the stock sweep correctness checks. The saved input samples match both archived routes byte for byte in 15/15 cells. Each group of three values reads archived default / archived Range IR / prototype Range IR. Codegen includes graph construction and rendering. Clang compile excludes the benchmark wrapper and linker. The status column gives compile + runtime.

| Cell | Runtime (µs) | Range / default | Prototype / default | Prototype / Range | C (B) | Workspace (B) | Codegen (ms) | Clang compile (ms) | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `chain 3` | 15.958 / 26.744 / 26.969 | 1.676 | 1.690 | 1.008 | 90,206 / 694,736 / 694,736 | 0 / 80,640 / 80,640 | 2,179.3 / 6,570.9 / 6,753.5 | 219.2 / 11,383.6 / 11,230.6 | ok + ok / ok + ok / ok + ok |
| `chain 5` | 97.528 / 146.410 / 146.466 | 1.501 | 1.502 | 1.000 | 350,355 / 1,494,967 / 1,301,782 | 0 / 345,600 / 345,600 | 8,176.9 / 23,645.6 / 23,380.5 | 1,283.7 / 52,002.1 / 50,131.5 | ok + ok / ok + ok / ok + ok |
| `chain 9` | 257.052 / 424.362 / 447.238 | 1.651 | 1.740 | 1.054 | 902,504 / 3,645,299 / 2,858,797 | 0 / 1,249,920 / 1,249,920 | 19,245.8 / 81,845.8 / 81,914.5 | 6,490.9 / 134,376.0 / 118,057.8 | ok + ok / ok + ok / ok + ok |
| `npmpc 6` | 10.832 / 11.869 / 8.051 | 1.096 | 0.743 | 0.678 | 68,101 / 67,242 / 85,099 | 0 / 0 / 0 | 1,094.4 / 578.7 / 614.3 | 305.5 / 397.9 / 815.9 | ok + ok / ok + ok / ok + ok |
| `npmpc 12` | 13.288 / 22.657 / 12.244 | 1.705 | 0.921 | 0.540 | 85,519 / 68,995 / 86,946 | 0 / 0 / 0 | 1,217.2 / 585.6 / 633.3 | 476.7 / 364.1 / 524.0 | ok + ok / ok + ok / ok + ok |
| `npmpc 200` | 236.950 / 394.886 / 262.640 | 1.667 | 1.108 | 0.665 | 211,165 / 70,898 / 89,780 | 302,400 / 57,600 / 57,600 | 1,320.5 / 871.5 / 902.6 | 497.4 / 389.3 / 606.1 | ok + ok / ok + ok / ok + ok |
| `npmpc_jac 6` | 10.319 / 11.077 / 8.097 | 1.073 | 0.785 | 0.731 | 35,865 / 25,000 / 55,487 | 0 / 0 / 0 | 798.7 / 347.5 / 367.1 | 225.4 / 233.6 / 470.9 | ok + ok / ok + ok / ok + ok |
| `npmpc_jac 12` | 7.848 / 22.302 / 12.281 | 2.842 | 1.565 | 0.551 | 61,529 / 25,031 / 55,617 | 0 / 0 / 0 | 834.1 / 345.7 / 377.8 | 304.1 / 229.9 / 297.0 | ok + ok / ok + ok / ok + ok |
| `npmpc_jac 200` | 129.252 / 379.973 / 203.441 | 2.940 | 1.574 | 0.535 | 61,651 / 25,084 / 55,772 | 0 / 0 / 0 | 914.2 / 412.9 / 448.7 | 310.3 / 239.4 / 301.4 | ok + ok / ok + ok / ok + ok |
| `npmpc_decoder 16` | 5.386 / 6.419 / 4.821 | 1.192 | 0.895 | 0.751 | 85,489 / 68,981 / 87,012 | 0 / 0 / 0 | 672.4 / 588.0 / 629.5 | 446.6 / 647.6 / 485.5 | ok + ok / ok + ok / ok + ok |
| `npmpc_decoder 64` | 51.202 / 93.522 / 49.325 | 1.827 | 0.963 | 0.527 | 85,643 / 70,946 / 89,789 | 12,288 / 0 / 0 | 3,093.4 / 578.1 / 641.7 | 454.7 / 385.7 / 508.4 | ok + ok / ok + ok / ok + ok |
| `npmpc_decoder 256` | 702.994 / 1,467.847 / 580.462 | 2.088 | 0.826 | 0.395 | 85,912 / 71,280 / 90,137 | 163,840 / 12,288 / 147,456 | 581.5 / 765.5 / 724.6 | 448.0 / 407.3 / 500.8 | ok + ok / ok + ok / ok + ok |
| `npmpc_decoder_jac 16` | 11.333 / 7.002 / 3.922 | 0.618 | 0.346 | 0.560 | 300,899 / 25,022 / 55,580 | 0 / 0 / 0 | 997.8 / 350.0 / 372.8 | 406.5 / 466.2 / 270.5 | ok + ok / ok + ok / ok + ok |
| `npmpc_decoder_jac 64` | 24.715 / 144.448 / 52.657 | 5.844 | 2.131 | 0.365 | 61,537 / 25,033 / 55,631 | 0 / 0 / 0 | 2,114.8 / 362.8 / 376.7 | 283.5 / 221.4 / 289.4 | ok + ok / ok + ok / ok + ok |
| `npmpc_decoder_jac 256` | 327.734 / 1,377.165 / 508.737 | 4.202 | 1.552 | 0.369 | 61,732 / 39,090 / 56,661 | 49,152 / 0 / 65,536 | 483.0 / 467.9 / 474.0 | 287.5 / 226.7 / 283.7 | ok + ok / ok + ok / ok + ok |

[Comparison CSV](../../../benchmarks/results/monday-2026-12-06/overnight/wave2-timings/A/comparison.csv) · [Archived sweep CSV](../../../benchmarks/results/monday-2026-12-06/perf-study/sweep.csv)

## B. Handwritten chain M=9 Hessian

The archived runner checked all four kernels against the default packed Hessian at the study sample with absolute tolerance below 1e-11, then ran nine rotated batches of at least 0.5 s of CPU time per kernel. The speedup columns show wall / CPU time.

| Kernel | Wall (µs/call) | CPU (µs/call) | Speedup vs default | Speedup vs Range IR |
| --- | --- | --- | --- | --- |
| Archived default | 256.299 | 256.284 | — | — |
| Archived Range IR | 424.322 | 424.258 | — | — |
| Handwritten Tier 1 | 72.203 | 72.197 | 3.550× / 3.550× | 5.877× / 5.876× |
| Handwritten Tier 2 | 39.295 | 39.290 | 6.522× / 6.523× | 10.798× / 10.798× |

[Raw batches](../../../benchmarks/results/monday-2026-12-06/overnight/wave2-timings/B/overnight/chain_north_star/timing.csv)

## C. Cold solve generation for [#531](https://github.com/PREDICT-EPFL/scaly/issues/531)

Fresh processes used the Monday compiler-profile instrumentation and the archived CVXQP1_M and YAO datasets. Generation measures the render through C and header materialization, with expression construction and GCC's subsequent compile timed separately. Each generation column gives wall / CPU seconds. Normalize gives archived / Wave 2 wall time.

| Solve | Route | Archived gen. (s) | Wave 2 gen. (s) | Wall speedup | Normalize (s) | C | Header | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CVXQP1_M | default | 141.584 / 141.561 | 12.534 / 12.532 | 11.296× | 100.764 / 5.386 | Identical | Identical | ok |
| CVXQP1_M | range | 104.344 / 104.321 | 9.475 / 9.473 | 11.013× | 99.522 / 4.717 | Identical | Identical | ok |
| YAO | default | 40.411 / 40.403 | 8.919 / 8.918 | 4.531× | 29.313 / 3.066 | Identical | Identical | ok |
| YAO | range | 31.215 / 31.208 | 6.265 / 6.264 | 4.983× | 25.448 / 1.936 | Identical | Identical | ok |
| POWELL20 | default | — / — | 10.829 / 10.827 | — | — / 4.048 | No archive | No archive | ok |
| POWELL20 | range | — / — | 7.363 / 7.362 | — | — / 2.980 | No archive | No archive | ok |

[Generated file SHA-256 checksums](../../../benchmarks/results/monday-2026-12-06/overnight/wave2-timings/C/sha256.csv) · [Archived compiler profile](../../../benchmarks/results/monday-2026-12-06/compiler-profile/stage-tables.md)

## D. Multistage dense N=40 solve

Each variant used the archived input bytes and setup object for its route. Each of nine rotated batches ran setup once, warmed with eight solves, then timed 150 solves. Output checks cover the full solve output buffer after every batch. Speedups use wall time.

| Variant | Wall (ms/solve) | CPU (ms/solve) | Speedup vs Range | Speedup vs default | Bytes match route archive | Bytes match Range archive |
| --- | --- | --- | --- | --- | --- | --- |
| Archived default | 1.541 | 1.541 | 1.731× | 1.000× | 9/9 | 0/9 |
| Archived Range IR | 2.667 | 2.667 | 1.000× | 0.578× | 9/9 | 9/9 |
| All three fixes | 1.620 | 1.620 | 1.646× | 0.951× | 9/9 | 9/9 |
| Triangle materialization | 2.370 | 2.369 | 1.126× | 0.650× | 9/9 | 9/9 |
| KKT assembly | 2.441 | 2.440 | 1.093× | 0.631× | 9/9 | 9/9 |
| Transposed product | 2.062 | 2.062 | 1.294× | 0.747× | 9/9 | 9/9 |

The archived default and Range IR both converged in 10 iterations. The largest absolute difference in their decision vector was 2.2e-11.

[Raw batches](../../../benchmarks/results/monday-2026-12-06/overnight/wave2-timings/D/timing.csv) · [Byte checks](../../../benchmarks/results/monday-2026-12-06/overnight/wave2-timings/D/verify.csv) · [Input SHA-256 checksums](../../../benchmarks/results/monday-2026-12-06/overnight/wave2-timings/D/input-sha256.txt)

## Load and worktree checks

| Time | Block | Point | 1 min | 5 min | 15 min | Runnable / total |
| --- | --- | --- | --- | --- | --- | --- |
| 2026-12-06T19:50:19+01:00 | A | before | 0.29 | 3.83 | 4.72 | 1/903 |
| 2026-12-06T19:57:18+01:00 | A | after | 1.15 | 1.77 | 3.39 | 1/902 |
| 2026-12-06T19:57:21+01:00 | B | before | 1.15 | 1.77 | 3.39 | 2/902 |
| 2026-12-06T19:57:40+01:00 | B | after | 1.10 | 1.72 | 3.33 | 1/903 |
| 2026-12-06T19:57:43+01:00 | C | before | 1.10 | 1.72 | 3.33 | 1/895 |
| 2026-12-06T19:59:07+01:00 | C | after | 1.11 | 1.57 | 3.14 | 1/904 |
| 2026-12-06T19:59:11+01:00 | D | before | 1.02 | 1.54 | 3.12 | 1/904 |
| 2026-12-06T19:59:29+01:00 | D | after | 0.96 | 1.49 | 3.07 | 1/896 |

The quiet check sampled host and core activity for three seconds before each block. Block A waited for a second sample before starting.

```text
2026-12-06T19:50:11+01:00 cpu=5.3% cpu3=12.0% cpu11=7.7%
2026-12-06T19:50:19+01:00 cpu=0.1% cpu3=0.0% cpu11=1.0%
2026-12-06T19:57:21+01:00 cpu=0.5% cpu3=0.3% cpu11=0.0%
2026-12-06T19:57:43+01:00 cpu=0.1% cpu3=0.0% cpu11=0.0%
2026-12-06T19:59:11+01:00 cpu=0.1% cpu3=0.3% cpu11=0.0%
```

The exit trap removed `~/.scaly-measuring` at 2026-12-06T19:59:29+01:00. Both measurement branches were clean before and after. The report worktree had only the pre-existing untracked design note. The before and after Git snapshots match for all three worktrees.

[Host and toolchain](../../../benchmarks/results/monday-2026-12-06/overnight/wave2-timings/host.txt) · [Raw load log](../../../benchmarks/results/monday-2026-12-06/overnight/wave2-timings/load.log) · [Git before](../../../benchmarks/results/monday-2026-12-06/overnight/wave2-timings/git-before.txt) · [Git after](../../../benchmarks/results/monday-2026-12-06/overnight/wave2-timings/git-after.txt) · [Lock release](../../../benchmarks/results/monday-2026-12-06/overnight/wave2-timings/lock-release.txt)
