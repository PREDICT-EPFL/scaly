# Fatrop paper-chain Hessian regression

The [912 µs gate in issue #71](https://github.com/PREDICT-EPFL/scaly/issues/71) applies to the November paper-chain stage oracle. With its original model, inputs and timer, the M = 6 Hessian takes **4,516 µs on main** and **4,376 µs on the issue branch**. The November compiler takes 2,422 µs in the same replay. Most of the extra time in December's 17 ms result comes from its square-root guard. The regression on the November model starts at [PR #452](https://github.com/PREDICT-EPFL/scaly/pull/452).

## 1. Which kernel the gate times (measured)

The tracked November `measure.py` runs complete solves on the benchmark chain, with M = 3 or 5 and N = 10 or 25. The 2,419 µs row came from the separate `kernels.py` and `time_kernel.c` listed in the same note's reproduction section. The original study's execution record retained those files. Both recovered files match the SHA-256 hashes in `kernel_summary.json`. The replay here extracts only the stage model, point and reference from `kernels.py` and uses the byte-identical native timer. [November report and script](https://github.com/PREDICT-EPFL/scaly/tree/bfc796dd74c7a448faad28c3bb8c8710482ceb20/internal/notes/fatrop_stages_2026-11-09)

| | November gate | December study |
| --- | --- | --- |
| Model | 3D paper chain, six free masses, 39 states, 3 controls, 25 stages, one Runge–Kutta step of 0.08 s per stage | Same dimensions, constants, stage cost and integration scheme |
| Link and gravity | `norm_2(d)`, acceleration `(f_right - f_left) / mass + gravity` | `where(sumsqr(d) > 0, sqrt(sumsqr(d)), 0)`, acceleration `(1 / mass) * (f_right - f_left + mass * gravity)` |
| Control limits | Explicit path function returning the three controls | Direct `u_bounds` |
| Hessian oracle | `stage_oracles(ocp.stage_problem()).hess`. Input sizes 1,089, 39, 1, 1,089. Outputs 25 × 43 × 42 and 40 × 39 | Same entry construction and output shapes. Last input has 1,014 entries. The gradient rows drop 75 control-constraint multiplier additions |
| Jacobian oracle | Returns 25 × 39 × 42 dynamics blocks, the initial identity, 25 × 3 × 42 path blocks and an empty terminal block | Same dynamics and initial blocks. Path and terminal blocks are empty |
| Data | Seed-0 perturbed trajectory, initial state from the unperturbed guess, scale 1, draws for dynamics, initial and control multipliers in that order. CasADi scalar-expression reference | Bitwise-identical trajectory, initial state from three simulated steps, scale 1, initial multipliers drawn ahead of dynamics. CasADi matrix-expression reference |
| Native scope | One full mapped application binary interface call, including stage Hessians and Lagrangian gradients, the initial contribution and the terminal output. The native driver restores the argument and result pointers per call | Same scope for December's oracle. Google Benchmark reuses the pointer arrays and workspace. Both time native calls outside Python and Fatrop |
| Build and timer | GCC 13.3.0 `-O2 -march=native -fno-math-errno`, eight Scaly lanes, glibc vector math, `-shared -fPIC -lmvec -lm`. One process, upper median of 200 elapsed-time batches, each calibrated to at least 1 ms | Same optimizer flags, eight lanes selected by `auto`, same math libraries. Kernel object linked into the benchmark executable. Median of CPU-time results from five fresh processes, each with a 0.5 s minimum run |

The issue's November table and replay use the explicit-path oracle in the left column. With the same native timer, a one-process December replay gives 16,686 µs on main and 16,434 µs on the issue branch. December previously reported 17,012 µs and 16,633 µs with coefficients of variation of 0.4% and 2.8%. On main, adding only the guard to November's model and keeping its inputs produces 16,746 µs. Switching only the control bounds gives 4,524 µs. The guard accounts for almost all of the difference between the two workloads. [December study](../issue71_timings_2026_12_02/README.md)

A short Jacobian replay gives 576 µs on the November compiler and 580 µs on main with the November workload. December's Jacobian on main gives 486 µs. The similar Jacobian times coexist with the Hessian regression on the same oracle contract.

## 2. Main replay and regression (measured)

Each value in the second column is the median of 200 native batches in a fresh process. The final column reports the median of the five process medians and their sample coefficient of variation. CPU 3 on la015, performance governor, boost off. The cell order alternated between repetitions. Every output passed the CasADi check before timing. The maximum normalized error of the three gate builds is 1.89e-16.

| November workload | Five process medians, µs | Median, µs | CV |
| --- | --- | ---: | ---: |
| November compiler `5638c2f7` | 2427.77, 2433.57, 2422.31, 2313.81, 2419.04 | 2422.31 | 2.09% |
| Main `c51a57cc` | 4513.88, 4516.17, 4517.99, 4520.82, 4515.31 | 4516.17 | 0.059% |
| Issue branch `b3228e16` | 4378.52, 4376.00, 4376.59, 4375.66, 4375.93 | 4376.00 | 0.026% |

The November record is 2,419.40 µs with a 17.12 µs sample standard deviation over its 200 batches. The reconstructed C is 280,012 bytes with 74,085 doubles of workspace, both exactly as recorded. The parent of the cited note (`e5b22706`) produces byte-identical C. The first main revision with stage Functions (`e7f80e1f`) already includes [PR #275](https://github.com/PREDICT-EPFL/scaly/pull/275).

The history sweep used one process and 41 batches per revision with the same model, point and compiler.

| Revision | µs |
| --- | ---: |
| Parent of November note `e5b22706` | 2422 |
| Stage Functions on main, after #275, `e7f80e1f` | 2378 |
| Ordered accumulators, `5a933fc3` | 2120 |
| Parent of seed-list lowering, `34da29b7` | 2137 |
| Seed-list lowering, `0e31245b` | 1837 |
| Sparse kernel simplification, `1aeb88e6` | 1874 |
| Parent of #452, `0a618a71` | 1832 |
| Move fusion to lowering, `f6010125` | 4260 |

The adjacent revisions isolate a 2.33× jump at `f6010125`, *Decide movement and elementwise fusion during lowering*. The loop-nest change predates that jump. Removing the old `fuse_elementwise` pass from the parent reproduces the slowdown. Removing only `combine_scatter_sums` costs about 3%. These controls alter the pass list in the measurement process. [PR #452](https://github.com/PREDICT-EPFL/scaly/pull/452)

| Fusion control | Median of three processes, µs | Range, µs |
| --- | ---: | ---: |
| Parent `0a618a71` | 1872 | 1825–1876 |
| Parent with `fuse_elementwise` omitted | 4361 | 4359–4364 |
| Parent with `combine_scatter_sums` omitted | 1921 | 1919–1922 |
| After `f6010125` | 4263 | 4258–4277 |

## 3. Where the CPU cycles go (measured)

`perf record -e cycles:u -F 997` pinned to CPU 3 captured 2,337 samples on main and 2,269 on the issue branch. `perf report` attributes 98.29% and 98.59% of self cycles to `paper_M6_N25_stages_stage_hess_hoisted_1_raw.isra.0`, the per-stage Hessian body called 25 times. The mapped entry accounts for 0.30% and 0.22%. Each separately emitted spring-adjoint or dynamics-forward helper accounts for at most 0.35%.

| Build | Three hottest generated C lines | What runs there |
| --- | --- | --- |
| Main | 5539 (2.87%), 5828 (2.78%), 6056 (2.48%) | Scalar indexed product stores in 1,638-trip loops |
| Issue branch | 5810 (3.14%), 5277 (2.62%), 5528 (2.51%) | The same loops, with different line numbers |
| November | 2209 (4.35%), 1969 (4.31%), 29 (4.01%) | Per-lane index calculation in fused product sums and the widened store |
| December main | 7655 (0.86%), 7511 (0.86%), 7269 (0.80%) | The indexed product stores. Line 6638 (0.77%) is a representative predicate-expansion store |

The main and issue C each have 24 scalar product-store sites sampled at a combined 48.3% and 50.6% of cycles. These are link-adjoint second-derivative coefficients applied to the 42 forward directions of the Runge–Kutta step. Main's `i_t24` loop, for example, uses a 39-entry direction row and two tables to recover the link and its component. It then divides the flattened source index by 42 and 6, multiplies one tangent by one coefficient, and writes a scratch array. Adjacent loops do that for other components and run again to add the temporary arrays. In this example the tables satisfy `6*k25[column] + k26[column] = column + 3`. The loop can express the same addresses directly with the direction and column as separate induction variables. On the November compiler several of the corresponding products appear in one widened sum, for example `lanes_31`.

The guarded December kernel spends over 99% in its corresponding stage body. Alongside the product loops, it builds direction-sized predicate arrays from link masks. For example, lines 6123–6129 in December main gather a mask through `/39`, `/6`, `%7` and `%6`, expanding it through Boolean-to-double-to-Boolean conversions. Further 1,638-trip loops combine predicate arrays with OR. The same work appears on the issue branch. This explains why the absence of quotient and remainder in **widened** loops misses the hot scalar loops.

## 4. What can bring it under 912 µs

**Measured.** [Issue #427](https://github.com/PREDICT-EPFL/scaly/issues/427) at `be5d7eef` emits byte-identical C to main for the November gate, with the same 695,168 bytes of workspace. It takes 4,519 µs in the short run. The output is a dense 42 × 42 block per stage. The hot operations build intermediate link derivative products. The sparse-Hessian optimization composes a gather through a sum of scatters and leaves this case untouched.

**Measured.** The issue branch gains about 3.1% and still takes 4.80× the target. The later demanded-box and lane variant `1c1e142c` takes 4,384 µs in the short run. With Scaly's explicit widening disabled, main and `b3228e16` take 4,465 and 4,481 µs. Replaying the historical affine pass before widening and workspace packing gives 790.4 µs (three process medians, 790.3–791.3) on the November compiler and 633.5 µs (630.3–635.3) on the parent of the fusion change. Both pass the gate's time limit. The November study recorded 794.84 µs with a 7.59 µs batch standard deviation. [November affine control](https://github.com/PREDICT-EPFL/scaly/blob/bfc796dd74c7a448faad28c3bb8c8710482ceb20/internal/notes/fatrop_stages_2026-11-09/README.md#causes-ranked-by-their-measured-effect)

**Inferred.** Fix the fusion regression first. Keep the link products and their sum in one loop over the direction and output component, and recover that loop's affine coordinates before choosing lanes. Fusion belongs with lowering. Making the fused loop a good lane candidate belongs to [issue #71](https://github.com/PREDICT-EPFL/scaly/issues/71). Measure the two changes together on main. The current branch needs a 79% cut, and the 24 hottest stores account for about half the profile. For the guarded workload, also preserve each link predicate across the direction axis so the derivative can reuse it without building full masks on each use.

## Reproduction

Build the kernels before taking the measurement lock. `build.sh` archives a revision's `src/scaly` and compiles the oracle with GCC. The replay uses the original timer and builds the kernel with `-g` for source-level profiling. Today's typed workspace entry uses a small adapter in a separate translation unit. The [November model](november_paper.py) and [native timer](time_kernel.c) come from the recovered tools. `--december` imports the existing December model and sample. `--guard` and `--box-bounds` make the one-change controls on the November model.

```sh
note=internal/notes/issue71_fatrop_hessian_2026_12
out=benchmarks/results/issue71_fatrop_hessian_2026_12
bash "$note/build.sh" 5638c2f7 original
bash "$note/build.sh" c51a57cc main
bash "$note/build.sh" b3228e16 issue
bash "$note/run.sh" timing 5 200 "$out/original" "$out/main" "$out/issue"
bash "$note/run.sh" profile 1 450 "$out/main" "$out/issue" "$out/original"
perf report --stdio -i "$out/main/perf.data" --sort dso,symbol
perf report --stdio -i "$out/main/perf.data" --sort symbol,srcline
```

For the history check use the named revisions above and `timing 1 41`. For the December profile use `--december` when building and `profile 1 120` for the two cells. Build the fusion controls with `--omit-pass fuse_elementwise`, `--omit-pass combine_scatter_sums` or `--historical-affine`, and time them with `timing 3 100`. The affine control fetches the frozen pass from Git and adapts the `ProgramNode` constructor for the later revision. The runner checks CPU settings and load, acquires `~/.scaly-measuring` before running the native timer, and releases it on exit. Build records, generated C, inputs, raw samples and profiles are in the ignored output directory.
