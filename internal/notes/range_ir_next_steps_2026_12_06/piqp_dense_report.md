# Why dense multistage PIQP slows down under Range IR

At N=40, Range IR loses packed execution in three loops. The dense Hessian product `dense_eval_P_x` rebuilds the strict upper triangle with scalar branches and computes its transposed product with four separate strided reductions. Karush–Kuhn–Tucker (KKT) assembly adds a second scalar, branch-per-entry matrix sweep. These three loops also explain N=15. At N=40, replacing just those loops cut native retired instructions from 29.50 million to 16.42 million per solve, below default's 17.26 million, with byte-identical Range solve outputs.

## Exact drivers on la015

Four calls to the solve entry per original driver under Valgrind 3.24.0, with setup excluded from collection. Both variants used the same input file bytes, GCC 13 at `-O2 -march=native -mno-avx512f -fno-math-errno`, and ten solver iterations. Each driver reproduced its archived output byte for byte. The native counter was enabled around 16 warmed solves using the same archived setup and solve objects. Two native repetitions agreed within 536 instructions out of at least 67 million. [Default build flags](../../../benchmarks/results/monday-2026-12-06/perf-study/piqp/N40/dense/default/solve/compile.log) · [Range build flags](../../../benchmarks/results/monday-2026-12-06/perf-study/piqp/N40/dense/range/solve/compile.log) · [profile.sh](../../../benchmarks/results/monday-2026-12-06/overnight/piqp_dense_diagnosis/profile.sh) · [retired.sh](../../../benchmarks/results/monday-2026-12-06/overnight/piqp_dense_diagnosis/retired.sh)

| Case | Recorded solve ms, default → Range | Callgrind instructions / solve | Native retired instructions / solve |
|---|---:|---:|---:|
| N=40 dense | 1.510 → 2.643 (1.75×) | 21.222M → 29.519M (1.39×) | 17.263M → 29.496M (1.71×) |
| N=15 dense | 0.347 → 0.472 (1.36×) | 4.879M → 6.093M (1.25×) | 4.235M → 6.092M (1.44×) |
| N=40 sparse | 0.621 → 0.491 (0.79×) | 7.965M → 6.331M (0.79×) | 6.332M → 5.531M (0.87×) |

Callgrind counts iterations of x86 `rep stosb` as instructions. The default dense N=40 driver's `memset` at libc address `0x18984a` accounts for 15,650,096 such events across four solves. This accounts for almost all of the difference between the default's simulated and native instruction counts. The fills still move data. The native counter captures their x86 instruction cost and tracks the 1.75× time ratio more closely. [Valgrind counting rules](https://valgrind.org/docs/manual/cg-manual.html#cg-manual.annopts.accuracy) · [N40-dense-default/retired.log](../../../benchmarks/results/monday-2026-12-06/overnight/piqp_dense_diagnosis/N40-dense-default/retired.log) · [N40-dense-range/retired.log](../../../benchmarks/results/monday-2026-12-06/overnight/piqp_dense_diagnosis/N40-dense-range/retired.log)

### N=40 dense by procedure

These are exclusive costs across four solves. Rows group GCC's inlined and out-of-line procedures by role. Entries show default → Range. Last-level misses below are data misses. The model uses 32 KiB for each L1 and 16 MiB for the last level. [Default function counts](../../../benchmarks/results/monday-2026-12-06/overnight/piqp_dense_diagnosis/N40-dense-default/functions.tsv) · [Range function counts](../../../benchmarks/results/monday-2026-12-06/overnight/piqp_dense_diagnosis/N40-dense-range/functions.tsv)

| Procedure group | Instructions | Data reads | Data writes | L1 instruction misses | L1 data misses | Last-level data misses |
|---|---:|---:|---:|---:|---:|---:|
| `dense_eval_P_x` | 21,169,344 → 49,264,992 | 8,067,360 → 10,706,472 | 2,630,796 → 3,522,120 | 4,352 → 660 | 1,548,956 → 1,554,968 | 0 → 104 |
| `factor_kkt*`, Cholesky and stage factor helpers | 13,287,760 → 27,694,328 | 6,017,176 → 5,204,232 | 1,226,412 → 2,373,888 | 11,265 → 16,684 | 1,053,500 → 806,688 | 8,378 → 6,835 |
| `kkt_solve*` and forward/back substitution helpers | 12,801,852 → 15,110,060 | 6,361,572 → 5,494,148 | 884,772 → 1,022,028 | 4,180 → 4,828 | 801,992 → 790,108 | 155 → 410 |
| Main kernel, iteration and inequality procedures | 21,824,808 → 25,975,316 | 8,002,576 → 7,459,052 | 1,441,120 → 1,014,580 | 34,596 → 19,796 | 1,022,150 → 945,842 | 2,845 → 3,166 |
| libc `memset` | 15,687,956 → 15,944 | 1,224 → 304 | 15,666,208 → 7,808 | 43 → 120 | 251,768 → 3,594 | 5,640 → 104 |
| libc `memcpy` | 114,368 → 13,340 | 34,000 → 4,016 | 31,816 → 3,788 | 8 → 48 | 20,168 → 1,836 | 667 → 102 |
| Total, including entry and dispatch | 84,889,912 → 118,075,456 | 28,485,740 → 28,868,816 | 21,881,464 → 7,944,560 | 54,537 → 42,261 | 4,699,204 → 4,103,250 | 17,685 → 10,721 |

The dense Hessian product runs 21 times per solve in both binaries. Its increase is 85% of the net Callgrind increase at N=40 and 106% at N=15, where savings elsewhere exceed the other increases. The N=40 sparse route works on stored entries and stage blocks. Its `eval_P_x_150_raw` shrinks from 547,344 to 459,312 instructions across four solves. The two libc memory routines save 3.41M simulated instructions together in the sparse case. [N15-dense-default/functions.tsv](../../../benchmarks/results/monday-2026-12-06/overnight/piqp_dense_diagnosis/N15-dense-default/functions.tsv) · [N15-dense-range/functions.tsv](../../../benchmarks/results/monday-2026-12-06/overnight/piqp_dense_diagnosis/N15-dense-range/functions.tsv) · [N40-sparse-default/functions.tsv](../../../benchmarks/results/monday-2026-12-06/overnight/piqp_dense_diagnosis/N40-sparse-default/functions.tsv) · [N40-sparse-range/functions.tsv](../../../benchmarks/results/monday-2026-12-06/overnight/piqp_dense_diagnosis/N40-sparse-range/functions.tsv) · [examples/piqp_multistage/backends.py](../../../examples/piqp_multistage/backends.py:176)

### N=40 dense by loop

These are exact instruction address ranges from the archived binaries, across four solves. The strict-upper row excludes libc calls. The Range transposed product row includes the final adds and output stores emitted inside its four-column block. The assembly row includes the Range support clone and excludes the separate default diagonal fill. [Default loop counts and address attribution](../../../benchmarks/results/monday-2026-12-06/overnight/piqp_dense_diagnosis/N40-dense-default/loops-ip.tsv) · [Range loop counts and address attribution](../../../benchmarks/results/monday-2026-12-06/overnight/piqp_dense_diagnosis/N40-dense-range/loops-ip.tsv) · [audit.py](../../../benchmarks/results/monday-2026-12-06/overnight/piqp_dense_diagnosis/audit.py)

| Loop | Instructions | Data reads | Data writes | L1 instruction misses | L1 data misses | Last-level data misses |
|---|---:|---:|---:|---:|---:|---:|
| Row-order `P @ x` | 7,038,612 → 7,903,980 | 1,092,420 → 1,092,420 | 4,284 → 0 | 132 → 176 | 439,152 → 439,152 | 0 → 0 |
| Materialize strict upper triangle | 7,882,476 → 26,355,756 | 1,722,336 → 5,235,216 | 1,747,956 → 3,500,028 | 4,132 → 88 | 666,120 → 668,348 | 0 → 26 |
| Transposed strict upper product | 6,220,704 → 15,002,568 | 5,243,616 → 4,378,248 | 873,936 → 21,420 | 44 → 308 | 439,152 → 447,216 | 0 → 78 |
| Assemble full `Psi` | 7,871,952 → 23,894,112 | 4,119,984 → 3,671,184 | 457,776 → 1,831,104 | 132 → 44 | 919,992 → 691,944 | 6,387 → 5,202 |

The independent Cachegrind run also finds fewer instruction- and data-cache misses overall. Replacing the 16 MiB last-level cache model with a 1 MiB model gives 1.64M → 1.33M data misses. That model approximates L2 capacity in a separate run. It does not model L2 and L3 together, hardware prefetching, or cycles. Text grows from 92,637 to 110,590 bytes, but total L1 instruction misses fall and last-level instruction misses rise by only 183 in four solves. Instruction-cache misses are a poor explanation for the observed slowdown. [Default Cachegrind](../../../benchmarks/results/monday-2026-12-06/overnight/piqp_dense_diagnosis/N40-dense-default/solve-debug-1024k.cachegrind.log) · [Range Cachegrind](../../../benchmarks/results/monday-2026-12-06/overnight/piqp_dense_diagnosis/N40-dense-range/solve-debug-1024k.cachegrind.log) · [Default section sizes](../../../benchmarks/results/monday-2026-12-06/perf-study/piqp/N40/dense/default/solve/sections.txt) · [Range section sizes](../../../benchmarks/results/monday-2026-12-06/perf-study/piqp/N40/dense/range/solve/sections.txt)

Each of the four Range transposed inner loops executes 3,714,228 instructions, at `0x9ad0–0x9b22`, `0x9b40–0x9b92`, `0x9bb0–0x9c02`, and `0x9c20–0x9c72`. They each issue 1,092,420 data reads. The first pass takes all 445,032 simulated L1 data misses across these loops. The next three reuse those cache lines but still execute all their loads and scalar adds. [Range inner loops](../../../benchmarks/results/monday-2026-12-06/overnight/piqp_dense_diagnosis/N40-dense-range/exact.disasm:6870)

At N=15, source-line profiles show the same three changes in the 79×79 code. Across four solves, the strict-upper copy grows from about 1.19M to 4.00M instructions, the transposed product from 0.88M to 3.71M, and the main matrix assembly sweep from 1.31M to 3.88M. These source-line counts omit costs attributed to shared inlined helpers and include both assembly copies. The Cachegrind profiles use debug builds whose driver `.text` matched the archived binaries byte for byte. [N=15 Range product](../../../benchmarks/results/monday-2026-12-06/perf-study/piqp/N15/dense/range/solve/piqp_dense_multistage_solve.c:147) · [N=15 Range assembly](../../../benchmarks/results/monday-2026-12-06/perf-study/piqp/N15/dense/range/solve/piqp_dense_multistage_solve.c:3128) · [N=15 default profile](../../../benchmarks/results/monday-2026-12-06/overnight/piqp_dense_diagnosis/N15-dense-default/solve-debug-16384k.cachegrind) · [N=15 Range profile](../../../benchmarks/results/monday-2026-12-06/overnight/piqp_dense_diagnosis/N15-dense-range/solve-debug-16384k.cachegrind)

## Where the extra instructions come from

**1. Materializing the triangle.** The example expresses a full strict-upper copy as an indexed scan. Range preserves that loop and stages the column-number vector at the control boundary. The scan body therefore sees an integer predicate on two inputs. `blendable` accepts floating-point comparisons, and `constant_predicate` rejects this runtime predicate, so `eligible` leaves the copy scalar. GCC emits a load of the column number and a branch for each matrix entry. Default has the same materialized matrix but expands the row and pairs its loads and stores. Split each row into a zero prefix and a contiguous copy, or lower the triangular product over its actual triangular domain. [examples/piqp_dense/data.py](../../../examples/piqp_dense/data.py:49) · [src/scaly/passes/range/rangeify.py](../../../src/scaly/passes/range/rangeify.py:211) · [src/scaly/passes/range/rangeify.py](../../../src/scaly/passes/range/rangeify.py:391) · [src/scaly/passes/range/schedule.py](../../../src/scaly/passes/range/schedule.py:376) · [src/scaly/passes/range/schedule.py](../../../src/scaly/passes/range/schedule.py:414) · [P_x.schedule.range](../../../benchmarks/results/monday-2026-12-06/overnight/piqp_dense_diagnosis/P_x.schedule.range:12) · [default generated C, line 1662](../../../benchmarks/results/monday-2026-12-06/perf-study/piqp/N40/dense/default/solve/piqp_dense_multistage_solve.c:1662) · [range generated C, line 144](../../../benchmarks/results/monday-2026-12-06/perf-study/piqp/N40/dense/range/solve/piqp_dense_multistage_solve.c:144) · [range disassembly, line 6797](../../../benchmarks/results/monday-2026-12-06/overnight/piqp_dense_diagnosis/N40-dense-range/exact.disasm:6797)

```c
// Range C line 151, inside the two 204-trip loops
s1[((i_loop * 204) + i_2)] = ((s0[((0 + (0 * i_loop)) + i_2)] <= v) ? 0.0 : P[((0 + (204 * i_loop)) + i_2)]);
```

```asm
9984: cmp    %rdi,(%r8,%rcx,1)
9988: jle    998f
998a: vmovsd (%rax,%rcx,1),%xmm0
998f: vmovsd %xmm0,(%rdx,%rcx,1)
```

**2. Scheduling the sum of two products.** `_store_product` returns the first reduction in the output expression, the row-order product with unit stride along its reduction axis. `choose` and `contraction` use that one product to pick four-output scalar batching. `bufferize.batched` shares only the selected reduction. The other term stays in the per-output expression and lowers through `reduce` four times with a 1,632-byte matrix stride. Default uses contiguous four-wide fused multiply-adds across outputs for this term. GCC vectorizes some multiplications in the Range scalar dot loops but then gathers strided data and accumulates each result in scalar lanes. Schedule both reductions independently before the final add, with the reduction outermost and contiguous output lanes for the transposed term. [examples/piqp_dense/kkt.py](../../../examples/piqp_dense/kkt.py:36) · [src/scaly/passes/range/schedule.py](../../../src/scaly/passes/range/schedule.py:77) · [src/scaly/passes/range/schedule.py](../../../src/scaly/passes/range/schedule.py:263) · [src/scaly/passes/range/schedule.py](../../../src/scaly/passes/range/schedule.py:467) · [src/scaly/passes/range/bufferize.py](../../../src/scaly/passes/range/bufferize.py:194) · [src/scaly/passes/range/bufferize.py](../../../src/scaly/passes/range/bufferize.py:228) · [P_x.program](../../../benchmarks/results/monday-2026-12-06/overnight/piqp_dense_diagnosis/P_x.program:25) · [default generated C, line 1826](../../../benchmarks/results/monday-2026-12-06/perf-study/piqp/N40/dense/default/solve/piqp_dense_multistage_solve.c:1826) · [range generated C, line 169](../../../benchmarks/results/monday-2026-12-06/perf-study/piqp/N40/dense/range/solve/piqp_dense_multistage_solve.c:169) · [default disassembly, line 4140](../../../benchmarks/results/monday-2026-12-06/overnight/piqp_dense_diagnosis/N40-dense-default/exact.disasm:4140) · [range disassembly, line 6870](../../../benchmarks/results/monday-2026-12-06/overnight/piqp_dense_diagnosis/N40-dense-range/exact.disasm:6870)

```c
// Range C lines 170–172. The next three outputs repeat the same loop.
for (long long r_2 = 0; r_2 < 204; ++r_2) {
  acc_5 = (acc_5 + (x[r_2] * s1[((i_3 + 0) + (r_2 * 204))]));
}
```

```asm
6819: vfmadd132pd -0x51b00(%rcx,%rax,1),%ymm7,%ymm0  # default, 4 outputs
9af7: add    $0x1980,%rax                          # Range, 4 strided rows
9b01: vaddsd %xmm4,%xmm0,%xmm4
9b0f: vaddsd %xmm4,%xmm7,%xmm7
```

**3. Assembling the KKT matrix.** `sc.diag(x_reg)` is a static scatter. Range's scatter pullback embeds it as `SELECT(i == j, reg[j], 0)` in the dense addition. The two-axis integer predicate survives scheduling for the same eligibility reason as the triangle mask. Both factor variants emit branches and one scalar fused multiply-add per matrix entry. Default materializes the diagonal separately and uses packed fused multiply-adds for assembly. Separate the regular diagonal update from the vectorized arithmetic, or partition the diagonal and off-diagonal domains. A larger example-level change could build only the blocks read by the multistage factor. `A^T A` itself is computed in setup. The solve assembles `P^T + diag(x_reg) + A^T A / delta` and then factors stage blocks. [src/scaly/ir/expr.py](../../../src/scaly/ir/expr.py:1664) · [src/scaly/passes/range/rangeify.py](../../../src/scaly/passes/range/rangeify.py:1024) · [src/scaly/passes/range/schedule.py](../../../src/scaly/passes/range/schedule.py:414) · [Psi.schedule.range](../../../benchmarks/results/monday-2026-12-06/overnight/piqp_dense_diagnosis/Psi.schedule.range:5) · [examples/piqp_dense/kkt.py](../../../examples/piqp_dense/kkt.py:57) · [examples/piqp_dense/kkt.py](../../../examples/piqp_dense/kkt.py:87) · [examples/piqp_multistage/backends.py](../../../examples/piqp_multistage/backends.py:262) · [default generated C, line 856](../../../benchmarks/results/monday-2026-12-06/perf-study/piqp/N40/dense/default/solve/piqp_dense_multistage_solve.c:856) · [range generated C, line 3124](../../../benchmarks/results/monday-2026-12-06/perf-study/piqp/N40/dense/range/solve/piqp_dense_multistage_solve.c:3124) · [range generated C, line 4024](../../../benchmarks/results/monday-2026-12-06/perf-study/piqp/N40/dense/range/solve/piqp_dense_multistage_solve.c:4024) · [default disassembly, line 4368](../../../benchmarks/results/monday-2026-12-06/overnight/piqp_dense_diagnosis/N40-dense-default/exact.disasm:4368) · [range disassembly, line 11479](../../../benchmarks/results/monday-2026-12-06/overnight/piqp_dense_diagnosis/N40-dense-range/exact.disasm:11479)

```c
// Range C line 3130
s14[v228] = ((in_data_P[(v229 + (i_15 + (i_16 * 204)))] + (((i_15 <= i_16) && (i_16 < v_5)) ? s12[i_16] : 0.0)) + (v_6 * in_AtA[(v229 + v228)]));
```

```asm
 6c9e: vfmadd231pd 0x0(%r13,%rax,8),%ymm2,%ymm0
10c2d: vfmadd231sd (%rsi,%rax,8),%xmm2,%xmm3
10c52: jge    10c59
```

The tail 9×9 Cholesky falls from about 231k to 160k instructions across four solves in the source-line profile. The default tail multi-right-hand-side triangular code accounts for about 107k instructions and Range's out-of-line `ms_factor_E` accounts for 46k including its triangular work. The standalone dense Cholesky result concerns a different workload. Here `factor_kkt` is hot because it builds the full matrix 11 times per solve before factoring its small blocks. Each solve uses Range's initial support clone once and its main factor ten times. [Default line costs](../../../benchmarks/results/monday-2026-12-06/overnight/piqp_dense_diagnosis/N40-dense-default/loops-16384k.tsv) · [Range line costs](../../../benchmarks/results/monday-2026-12-06/overnight/piqp_dense_diagnosis/N40-dense-range/loops-16384k.tsv) · [examples/piqp_multistage/stages.py](../../../examples/piqp_multistage/stages.py:237)

## Countercheck and fix order

I changed one generated C loop at a time in scratch copies and repeated with all three changes. The triangle change uses a zero prefix and a contiguous copy. The transposed product uses four contiguous output lanes and preserves the original order of each sum. The assembly change uses packed arithmetic and overwrites the diagonal separately. All four variants produced the same output bytes as archived Range IR under Valgrind and on the host. [counterfactual.py](../../../benchmarks/results/monday-2026-12-06/overnight/piqp_dense_diagnosis/counterfactual.py) · [counterfactual.sh](../../../benchmarks/results/monday-2026-12-06/overnight/piqp_dense_diagnosis/counterfactual.sh)

| N=40 dense Range variant | Callgrind instructions / solve | Native retired instructions / solve | Native reduction vs original Range |
|---|---:|---:|---:|
| Archived Range | 29.519M | 29.496M | |
| Triangle materialization only | 23.728M | 23.415M | 6.081M |
| KKT assembly only | 24.913M | 24.891M | 4.606M |
| Transposed product only | 27.128M | 27.104M | 2.392M |
| All three | 16.737M | 16.423M | 13.073M |

Start with affine integer predicates in matrix stores, covering triangle copies and diagonal updates. Then schedule each reduction in an output expression by its own access pattern. Regression cases should pin the schedules for `P @ x + triu(P, 1).T @ x` and `P.T + diag(reg) + alpha * AtA`, and compare the numerics with a reference. The counterchecks establish the cause and the instruction savings. A short Wave 2 run on quiet la015 would measure the recovered solve time and hardware cycles and could quantify any remaining effects from branch prediction or cache behavior. No new wall-clock measurements were used here.

