# Initiative 1 performance on la015

## Cutover readiness

Range IR is more than 5% slower in 22 of 27 matched cells, with the largest regression at decoder Jacobian width 64 (5.84×). Chain M=9 fails the no-dense-buffer performance check. Treat the eight-lane archive as historical context. The matched four-lane A/B measures the cost of switching lowerings on this revision. The formal release gate still calls for a fresh four-lane measurement of the historical baseline under matched compiler flags, as well as the Fatrop and solver copy-count checks. [Cutover gate](https://github.com/PREDICT-EPFL/scaly/issues/562) · [Compiler-run recovery](https://github.com/PREDICT-EPFL/scaly/issues/481)

## Run and artifacts

Revision a1a16c88e503fee4d3cd5b1610890afbfff4e45c. Both routes use four lanes, CPU 3, the performance governor, boost off, and -march=native -mno-avx512f -fno-math-errno. The sweep and Jacobian use Clang 20 -O3 and glibc vector math. The other generated kernels use GCC 13. The sweep runs one fresh benchmark process per cell, with a 0.5-second timing minimum. The direct C harness uses the median of seven batches. PIQP reports the median native solve after setup. NumPy and SciPy calls include Python and allocation overhead, with one OpenBLAS thread per library. [Load before and after each block](../../../benchmarks/results/monday-2026-12-06/perf-study/load.log), [run log](../../../benchmarks/results/monday-2026-12-06/perf-study/run.log), [runner](../../../benchmarks/results/monday-2026-12-06/perf-study/run.sh), [verification](../../../benchmarks/results/monday-2026-12-06/perf-study/verification.txt).

## 1. Pre-cutover sweep

27 of 27 cells passed correctness on both routes. Each pair lists default first and Range IR second. A ratio above 1 is slower. Dispatch arithmetic counts floating-point operations per iteration of the dominant retained mapped family, and an empty count means the harness could not assign one. The archived e7f80e1f data used eight lanes before AVX-512 was disabled. Its other available metrics are in the CSV. [Sweep CSV](../../../benchmarks/results/monday-2026-12-06/perf-study/sweep.csv), [C source audit](../../../benchmarks/results/monday-2026-12-06/perf-study/sweep-source-audit.json), [historical archive](../../../docs/assets/benchmarks/compiler_run_ratios.csv).

| Workload | Time (µs) | Range / default | Historical time (µs, 8 lanes) | Dispatch ops | Workspace (B) | Compile + run status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| chain 3 | 15.958 / 26.744 | 1.676 | 21.237 | 3,285 / 3,968 | 0 / 80,640 | ok + ok / ok + ok |
| chain 5 | 97.528 / 146.410 | 1.501 | 96.277 | 17,383 / 21,526 | 0 / 345,600 | ok + ok / ok + ok |
| chain 9 | 257.052 / 424.362 | 1.651 | 3,633.162 | 46,736 / 67,208 | 0 / 1,249,920 | ok + ok / ok + ok |
| chain_jac 3 | 6.912 / 7.355 | 1.064 | 6.401 | 1,348 / 1,352 | 0 / 0 | ok + ok / ok + ok |
| chain_jac 5 | 110.926 / 39.784 | 0.359 | 105.675 | 6,529 / 6,113 | 161,280 / 161,280 | ok + ok / ok + ok |
| chain_jac 9 | 472.427 / 104.079 | 0.220 | 573.714 | 17,328 / 16,025 | 529,344 / 432,000 | ok + ok / ok + ok |
| race_cars 5 | 1.578 / 2.003 | 1.270 | 1.017 | 1,146 / 3,960 | 0 / 0 | ok + ok / ok + ok |
| race_cars 50 | 8.953 / 10.011 | 1.118 | 3.675 | 1,189 / 3,960 | 0 / 0 | ok + ok / ok + ok |
| race_cars 400 | 69.817 / 213.215 | 3.054 | 25.545 | 1,189 / 3,960 | 0 / 307,456 | ok + ok / ok + ok |
| race_cars_jac 5 | 1.108 / 0.656 | 0.592 | 0.410 | 465 / 960 | 0 / 0 | ok + ok / ok + ok |
| race_cars_jac 50 | 2.983 / 4.476 | 1.500 | 4.316 | 470 / 960 | 0 / 0 | ok + ok / ok + ok |
| race_cars_jac 400 | 23.655 / 34.967 | 1.478 | 33.422 | 470 / 960 | 64,000 / 64,000 | ok + ok / ok + ok |
| npmpc 6 | 10.832 / 11.869 | 1.096 | 7.804 | 28,915 / 27,652 | 0 / 0 | ok + ok / ok + ok |
| npmpc 12 | 13.288 / 22.657 | 1.705 | 14.821 | 28,915 / 27,652 | 0 / 0 | ok + ok / ok + ok |
| npmpc 200 | 236.950 / 394.886 | 1.667 | 197.649 | 28,915 / 27,652 | 302,400 / 57,600 | ok + ok / ok + ok |
| npmpc_jac 6 | 10.319 / 11.077 | 1.073 | 4.903 | 17,026 / 19,935 | 0 / 0 | ok + ok / ok + ok |
| npmpc_jac 12 | 7.848 / 22.302 | 2.842 | 10.540 | 17,026 / 19,935 | 0 / 0 | ok + ok / ok + ok |
| npmpc_jac 200 | 129.252 / 379.973 | 2.940 | 127.529 | 17,026 / 19,935 | 0 / 0 | ok + ok / ok + ok |
| npmpc_decoder 16 | 5.386 / 6.419 | 1.192 | 6.182 | 9,395 / 8,772 | 0 / 0 | ok + ok / ok + ok |
| npmpc_decoder 64 | 51.202 / 93.522 | 1.827 | 40.083 | 98,675 / 96,140 | 12,288 / 0 | ok + ok / ok + ok |
| npmpc_decoder 256 | 702.994 / 1,467.847 | 2.088 | 516.200 | 1,377,395 / 1,367,180 | 163,840 / 12,288 | ok + ok / ok + ok |
| npmpc_decoder_jac 16 | 11.333 / 7.002 | 0.618 | 7.292 | 4,543 / 6,447 | 0 / 0 | ok + ok / ok + ok |
| npmpc_decoder_jac 64 | 24.715 / 144.448 | 5.844 | 27.388 | 58,562 / 68,415 | 0 / 0 | ok + ok / ok + ok |
| npmpc_decoder_jac 256 | 327.734 / 1,377.165 | 4.202 | 456.904 | 823,874 / 962,443 | 49,152 / 0 | ok + ok / ok + ok |
| unbumpercars 2 | 154.382 / 166.791 | 1.080 | 112.929 | 279,095 / 970,198 | 0 / 24,576 | ok + ok / ok + ok |
| unbumpercars 8 | 403.784 / 351.662 | 0.871 | 380.326 | 976,438 / 982,517 | 281,088 / 198,912 | ok + ok / ok + ok |
| unbumpercars 32 | 3,245.728 / 3,569.253 | 1.100 | 7,491.227 | 976,438 / 982,517 | 9,438,208 / 4,515,328 | ok + ok / ok + ok |

| Workload | C (B) | C constants (B) | Object code + data (B) | Object constants (B) | Codegen (ms) | Kernel compile (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| chain 3 | 90,206 / 694,736 | 0 / 993 | 28,714 / 116,117 | 112 / 968 | 2,179.3 / 6,570.9 | 219.2 / 11,383.6 |
| chain 5 | 350,355 / 1,494,967 | 0 / 2,093 | 151,080 / 491,077 | 112 / 4,136 | 8,176.9 / 23,645.6 | 1,283.7 / 52,002.1 |
| chain 9 | 902,504 / 3,645,299 | 0 / 145,814 | 398,232 / 1,089,389 | 112 / 166,024 | 19,245.8 / 81,845.8 | 6,490.9 / 134,376.0 |
| chain_jac 3 | 54,137 / 58,117 | 0 / 341 | 11,404 / 12,133 | 56 / 672 | 1,420.5 / 1,391.4 | 124.4 / 141.5 |
| chain_jac 5 | 156,372 / 202,893 | 8,214 / 1,812 | 85,740 / 57,021 | 9,336 / 3,096 | 3,186.2 / 3,891.0 | 964.3 / 596.7 |
| chain_jac 9 | 314,119 / 513,595 | 47,797 / 5,248 | 186,395 / 142,861 | 71,952 / 8,280 | 4,909.1 / 9,288.9 | 1,889.5 / 2,774.6 |
| race_cars 5 | 55,285 / 99,157 | 391 / 2,780 | 32,299 / 17,407 | 1,176 / 1,952 | 854.3 / 988.1 | 175.2 / 233.0 |
| race_cars 50 | 77,821 / 104,978 | 3,632 / 6,178 | 40,875 / 40,783 | 9,880 / 11,456 | 915.6 / 1,019.8 | 215.2 / 317.8 |
| race_cars 400 | 103,112 / 130,556 | 28,832 / 31,446 | 108,075 / 101,130 | 77,080 / 78,616 | 1,197.3 / 1,166.2 | 226.2 / 263.9 |
| race_cars_jac 5 | 15,417 / 94,449 | 137 / 140 | 6,752 / 17,722 | 184 / 168 | 352.2 / 587.1 | 74.3 / 415.2 |
| race_cars_jac 50 | 37,575 / 94,625 | 137 / 140 | 12,180 / 19,130 | 136 / 160 | 391.4 / 611.9 | 167.6 / 439.5 |
| race_cars_jac 400 | 37,793 / 94,893 | 137 / 140 | 7,188 / 10,810 | 120 / 160 | 513.6 / 713.9 | 128.8 / 296.5 |
| npmpc 6 | 68,101 / 67,242 | 3,945 / 3,202 | 32,365 / 24,461 | 4,936 / 1,896 | 1,094.4 / 578.7 | 305.5 / 397.9 |
| npmpc 12 | 85,519 / 68,995 | 7,348 / 4,872 | 51,745 / 27,037 | 10,400 / 4,456 | 1,217.2 / 585.6 | 476.7 / 364.1 |
| npmpc 200 | 211,165 / 70,898 | 132,684 / 4,533 | 223,425 / 27,469 | 182,432 / 2,760 | 1,320.5 / 871.5 | 497.4 / 389.3 |
| npmpc_jac 6 | 35,865 / 25,000 | 550 / 928 | 22,433 / 19,993 | 248 / 324 | 798.7 / 347.5 | 225.4 / 233.6 |
| npmpc_jac 12 | 61,529 / 25,031 | 600 / 928 | 20,042 / 19,305 | 216 / 324 | 834.1 / 345.7 | 304.1 / 229.9 |
| npmpc_jac 200 | 61,651 / 25,084 | 600 / 928 | 20,618 / 20,089 | 232 / 324 | 914.2 / 412.9 | 310.3 / 239.4 |
| npmpc_decoder 16 | 85,489 / 68,981 | 7,348 / 4,872 | 43,169 / 35,229 | 10,400 / 4,440 | 672.4 / 588.0 | 446.6 / 647.6 |
| npmpc_decoder 64 | 85,643 / 70,946 | 7,348 / 4,676 | 38,937 / 32,637 | 10,400 / 4,456 | 3,093.4 / 578.1 | 454.7 / 385.7 |
| npmpc_decoder 256 | 85,912 / 71,280 | 7,348 / 4,676 | 38,329 / 30,333 | 10,400 / 4,456 | 581.5 / 765.5 | 448.0 / 407.3 |
| npmpc_decoder_jac 16 | 300,899 / 25,022 | 112 / 928 | 57,383 / 22,385 | 216 / 268 | 997.8 / 350.0 | 406.5 / 466.2 |
| npmpc_decoder_jac 64 | 61,537 / 25,033 | 600 / 930 | 15,389 / 22,553 | 216 / 260 | 2,114.8 / 362.8 | 283.5 / 221.4 |
| npmpc_decoder_jac 256 | 61,732 / 39,090 | 600 / 321 | 15,917 / 15,221 | 216 / 176 | 483.0 / 467.9 | 287.5 / 226.7 |
| unbumpercars 2 | 141,679 / 180,519 | 615 / 1,965 | 75,416 / 63,452 | 1,004 / 1,296 | 1,265.5 / 1,577.4 | 654.5 / 659.4 |
| unbumpercars 8 | 257,573 / 438,788 | 7,454 / 39,281 | 98,177 / 158,836 | 11,752 / 60,496 | 1,699.7 / 2,459.4 | 1,492.5 / 3,176.9 |
| unbumpercars 32 | 377,754 / 1,264,596 | 126,815 / 772,341 | 268,617 / 1,196,308 | 179,552 / 1,044,496 | 4,221.2 / 5,418.1 | 1,593.5 / 7,687.5 |

### Sweep diagnoses

#### Chain Hessian

| M | Default → Range, µs | Default → Range C, B | Default → Range Clang, s | Extra caller scratch |
| ---: | ---: | ---: | ---: | ---: |
| 3 | 15.96 → 26.74 | 90,206 → 694,736 | 0.22 → 11.38 | 80,640 B |
| 5 | 97.53 → 146.41 | 350,355 → 1,494,967 | 1.28 → 52.00 | 345,600 B |
| 9 | 257.05 → 424.36 | 902,504 → 3,645,299 | 6.49 → 134.38 | 1,249,920 B |

All three cases retain the 40-stage map. The default C computes the derivatives and sends demanded entries straight from its stage loop into the packed Hessian. Range IR stores the stage derivatives first. Its 40-stage scratch grows as 12 × 21, 24 × 45 and 42 × 93 doubles per stage. The last dimension includes both the current decision block and the next state even though the next state enters the equality linearly. At M=9 the main procedure first copies 1,800 multipliers, then calls a one-lane helper across the 40 stages. The helper addresses each 3,906-double slab by stage index and writes explicit zeros as well as derivatives. Next, table-indexed loops and four-lane helpers gather the slabs back to the 816 stored Hessian entries per stage. For example, one 40 × 249 loop selects a single value from each slab entry and adds a chain of literal zeros on the way to the packed output. The generated C has 887 numbered lane helpers and 14,771 loop sites, up from one helper and 2,325 sites in the default C. Many loops have a single lane or a fixed short bound. Clang must optimize those copies, zero stores, and repeated sum expressions in the same large kernel. The workspace is the staged directional derivative, and the final Hessian is still packed. [Default M=9](../../../benchmarks/results/monday-2026-12-06/perf-study/sweep/default/chain/repeat_1/chain/scaly_M9/chain_M9_N40_hess_lower.c:10234) · [Range M=9 writer](../../../benchmarks/results/monday-2026-12-06/perf-study/sweep/range/chain/repeat_1/chain/scaly_M9/chain_M9_N40_hess_lower.c:86) · [Range M=9 gather](../../../benchmarks/results/monday-2026-12-06/perf-study/sweep/range/chain/repeat_1/chain/scaly_M9/chain_M9_N40_hess_lower.c:41947)

#### Chain Jacobian

M=3 takes 7.35 µs versus 6.91 µs. The default stage helper writes directly into the packed Jacobian. Range IR writes a 40 × 108 derivative slab into a 34,560-byte stack array, fills the linear next-state terms separately, and reads the slab through a static index table to pack the nonlinear entries. The stage computation uses four lanes in both routes. The extra pass explains the small-workload regression. M=5 and M=9 are faster despite larger source, with Range IR using four numbered lane helpers at each size versus 20 and 49 in the default C. [Default M=3](../../../benchmarks/results/monday-2026-12-06/perf-study/sweep/default/chain_jac/repeat_1/chain_jac/scaly_M3/chain_M3_N40_jac.c:818) · [Range M=3](../../../benchmarks/results/monday-2026-12-06/perf-study/sweep/range/chain_jac/repeat_1/chain_jac/scaly_M3/chain_M3_N40_jac.c:1015)

#### Race-car Hessian

At N=5, 50 and 400, Range IR takes 1.27×, 1.12× and 3.05× the time. The default C specializes the boundary stages and writes packed derivatives directly. Its N=50 and N=400 interior stages use a single four-lane helper. Range IR runs separate traversals for the state cost, the reference terms and the interstage constraint. It also copies multipliers to scratch, writes the dynamics adjoint into a zero-filled 48-entry slab per stage inside a scalar stage loop, then reads that slab and the other partial results to form the packed output. This adds runtime even at N=5. At N=400 the 19,200-double dynamics slab and the other scratch arrays need 307,456 bytes of caller workspace. At N=50 they fit in the stack. The scalar dynamics loop holds the dominant arithmetic while the four-lane loops cover other terms and the packing. [Default N=400](../../../benchmarks/results/monday-2026-12-06/perf-study/sweep/default/race_cars/repeat_1/race_cars/scaly_N400/race_car_closed_loop_N400_hess_lower.c:1205) · [Range N=5](../../../benchmarks/results/monday-2026-12-06/perf-study/sweep/range/race_cars/repeat_1/race_cars/scaly_N5/race_car_closed_loop_N5_hess_lower.c:609) · [Range N=400](../../../benchmarks/results/monday-2026-12-06/perf-study/sweep/range/race_cars/repeat_1/race_cars/scaly_N400/race_car_closed_loop_N400_hess_lower.c:635)

#### Race-car Jacobian

At N=5 the Range C is 6.13× as large and Clang takes 5.59× as long, but the kernel is faster (0.59×). The default emits the interstage Jacobian in a separate routine called for each of the five stages. Range IR writes the corridor derivative, the linear next-state entries and the nonlinear interstage derivative in separate passes, with the interstage arithmetic in four-lane, inlined helper code. This avoids the small default case's per-stage calls while making the source larger. At N=50 and 400 the default also uses a four-lane stage helper and moves shared parameter arithmetic out via two hoisted procedures. The Range helper keeps parameter loads and repeated derivative expressions in the loop. The harness counts 960 arithmetic operations per stage versus 470, consistent with 1.50× and 1.48× runtime despite the same workspace. [Default N=5](../../../benchmarks/results/monday-2026-12-06/perf-study/sweep/default/race_cars_jac/repeat_1/race_cars_jac/scaly_N5/race_car_closed_loop_N5_jac.c:248) · [Default N=50](../../../benchmarks/results/monday-2026-12-06/perf-study/sweep/default/race_cars_jac/repeat_1/race_cars_jac/scaly_N50/race_car_closed_loop_N50_jac.c:627) · [Range N=50](../../../benchmarks/results/monday-2026-12-06/perf-study/sweep/range/race_cars_jac/repeat_1/race_cars_jac/scaly_N50/race_car_closed_loop_N50_jac.c:330)

#### Neural-process MPC

Range IR runs the Hessian in 1.10×, 1.71× and 1.67× the default time at N=6, 12 and 200. It shrinks the N=200 kernel to a third of the source and a fifth of the workspace. The default N=12 and N=200 C vectorizes across four stages, including their sine and cosine. Range IR keeps a scalar horizon loop around the nonlinear dynamics. It splits the 32-neuron calculation into within-stage contractions, scalar trigonometric argument preparation, and passes over the resulting arrays. Its four output-row accumulators operate within a single stage. The packed object references four-wide exponential and cosine, while the scalar dynamics loop still computes sine and cosine for one stage at a time. At N=6 both routes evaluate the dynamics one stage at a time. The Range route adds staging and a separate pass for the cost and packing. [Default N=200](../../../benchmarks/results/monday-2026-12-06/perf-study/sweep/default/npmpc/repeat_1/npmpc/scaly_N200/npmpc_N200_hess_lower.c:1137) · [Range N=200](../../../benchmarks/results/monday-2026-12-06/perf-study/sweep/range/npmpc/repeat_1/npmpc/scaly_N200/npmpc_N200_hess_lower.c:812)

In the Jacobian the same schedule changes raise runtime to 1.07×, 2.84× and 2.94×. Range IR computes the control-seeded and state-seeded parts in separate scalar stage loops. Both loops recompute the stage feature vector, sine and cosine, and the 32-element exponential response. The default at N=12 and N=200 uses a batched stage helper and its object calls four-wide sine, cosine and exponential. Range Jacobian objects only call four-wide exponential. Both routes keep the Jacobian output packed, with zero caller workspace. [Default N=200 Jacobian](../../../benchmarks/results/monday-2026-12-06/perf-study/sweep/default/npmpc_jac/repeat_1/npmpc_jac/scaly_N200/npmpc_N200_jac.c) · [Range N=6 Jacobian](../../../benchmarks/results/monday-2026-12-06/perf-study/sweep/range/npmpc_jac/repeat_1/npmpc_jac/scaly_N6/npmpc_N6_jac.c:249)

#### Decoder width sweep

The decoder Hessian at widths 16, 64 and 256 takes 1.19×, 1.83× and 2.09× the default time. The default broadcasts each weight across four stages so the same weight load serves four stage-specific products. At width 256, for example, its 256-term hidden-layer contraction holds four vector accumulators, one for each output row in a group. Range IR keeps the horizon loop outside the contractions. Its corresponding loop holds four scalar accumulators for four output rows of a single stage and visits the weight matrix again at the next stage. Later transpose products use four lanes across adjacent outputs within the stage, with repeated loads and stores of the partial output vector. The reduction in workspace leaves this main scheduling cost in place. [Default W=256](../../../benchmarks/results/monday-2026-12-06/perf-study/sweep/default/npmpc_decoder/repeat_1/npmpc_decoder/scaly_W256/npmpc_N12_hess_lower.c:332) · [Range W=256](../../../benchmarks/results/monday-2026-12-06/perf-study/sweep/range/npmpc_decoder/repeat_1/npmpc_decoder/scaly_W256/npmpc_N12_hess_lower.c:919)

The Jacobian gets the same loss of stage packing at widths 64 and 256 and takes 5.84× and 4.20× the default time. Range IR repeats the nonlinear hidden-layer work in the control-seeded and state-seeded loops, with several separate reductions over the width in the former. The default switches at these widths to rolled, four-lane stage helpers. At width 16 the default uses two stage lanes for the nonlinear passes and emits 300,899 bytes of largely expanded C. Range IR's rolled loops take 0.62× the time there and shrink the C to 25,022 bytes. [Default W=16](../../../benchmarks/results/monday-2026-12-06/perf-study/sweep/default/npmpc_decoder_jac/repeat_1/npmpc_decoder_jac/scaly_W16/npmpc_N12_jac.c:4299) · [Default W=64](../../../benchmarks/results/monday-2026-12-06/perf-study/sweep/default/npmpc_decoder_jac/repeat_1/npmpc_decoder_jac/scaly_W64/npmpc_N12_jac.c:929) · [Range W=64](../../../benchmarks/results/monday-2026-12-06/perf-study/sweep/range/npmpc_decoder_jac/repeat_1/npmpc_decoder_jac/scaly_W64/npmpc_N12_jac.c:249)

#### Unbumpercars Hessian

At two cars Range IR is 8.0% slower. In the default C, the dynamics derivative runs through small named routines with parameter-only work hoisted. Range IR uses scalar car loops containing the contractions, including separate passes over the two cars. It creates 24,576 bytes of caller scratch for intermediate vectors and contraction results. At eight cars the Range schedule drops to 0.87× runtime and clears the cutover's 5% timing check, while kernel compilation rises from 1.49 s to 3.18 s. At 32 cars it runs 10.0% slower, with workspace cut from 9,438,208 B to 4,515,328 B. It preserves the 496-pair loops, but builds pair states with two 3,472-entry indexed copies and assembles contributions through table-driven gathers and reductions. One assembly loop processes 64 groups of 3,379 positions, with separate index and mask tables. C grows from 378 KB to 1.26 MB, including 772 KB of Range constant declarations, and Clang goes from 1.59 s to 7.69 s. The extra tables and split packing loops account for the size and compile-time increases even as workspace falls. [Range C=2](../../../benchmarks/results/monday-2026-12-06/perf-study/sweep/range/unbumpercars/repeat_1/unbumpercars/scaly_C2/ctdt_scaly_problem_N2_walls_hess_lower.c:908) · [Range C=8](../../../benchmarks/results/monday-2026-12-06/perf-study/sweep/range/unbumpercars/repeat_1/unbumpercars/scaly_C8/ctdt_scaly_problem_N8_walls_hess_lower.c:5708) · [Range C=32](../../../benchmarks/results/monday-2026-12-06/perf-study/sweep/range/unbumpercars/repeat_1/unbumpercars/scaly_C32/ctdt_scaly_problem_N32_walls_hess_lower.c:6980)

## 2. Forward Jacobian

The differentiated function is W @ (V @ x). Both matrices are inputs and the Jacobian is with respect to the 40 entries of x. The oracle is NumPy W @ V. [Jacobian CSV](../../../benchmarks/results/monday-2026-12-06/perf-study/jac.csv).

| Opt | Time (ns) | Range / default | C (B) | Compile (ms) | Arithmetic ops | Max absolute error | Status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| -O3 | 5,366.92 / 2,896.03 | 0.540 | 12,201 / 11,955 | 114.6 / 114.8 | 54,080 / 54,080 | 0.000000000000000 / 0.000000000000000 | ok / ok |

### Forward-Jacobian schedule

Range IR takes 2,896 ns versus 5,367 ns, with equal outputs and 54,080 scheduled floating-point operations on both routes. Both keep the 13 × 40 product of the inner matrix with the forward seed identity, which accounts for 41,600 operations. For the final 12 × 13 by 13 × 40 contraction, the default loops over 40 seed columns with scalar accumulators for four output rows and writes a 480-element temporary that it transposes afterward. Range IR packs a 13 × 4 weight panel once per four output rows. Its inner reduction runs for 13 terms, with four SIMD accumulators covering four output rows by four seed columns, and writes straight into the Jacobian. It keeps a 52-double panel and the shared 520-double intermediate. [Default C](../../../benchmarks/results/monday-2026-12-06/perf-study/jac/default/forward_jac.c:115) · [Range C](../../../benchmarks/results/monday-2026-12-06/perf-study/jac/range/forward_jac.c:146)

## 3. Factorization and solves

The dense Cholesky and positive solve use seeded positive-definite matrices. Dense LDLᵀ and symmetric solve use seeded quasi-definite matrices with both signs on the diagonal. Triangular solve uses the lower triangle with one or 16 right-hand sides. Sparse measurements use the condensed PIQP pattern, regularized to be positive definite, with approximate minimum degree ordering. Sparse validation compares Cholesky and LDLᵀ against SciPy and the solves against SciPy's sparse direct solver. [Linear algebra CSV](../../../benchmarks/results/monday-2026-12-06/perf-study/linalg.csv).

| Pattern | n | Kernel | Opt | Time (µs) | Range / default | C (B) | Workspace (B) | SciPy (µs) | NumPy (µs) | Status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| dense | 8 | cholesky | -O2 | 0.192 / 0.162 | 0.845 | 8,201 / 9,488 | 0 / 0 | 2.708 | 2.805 | ok / ok |
| dense | 8 | cholesky | -O3 | 0.147 / 0.144 | 0.981 | 8,201 / 9,488 | 0 / 0 | 2.708 | 2.805 | ok / ok |
| dense | 8 | ldl | -O2 | 0.299 / 0.220 | 0.737 | 11,296 / 12,105 | 0 / 0 | 20.987 | — | ok / ok |
| dense | 8 | ldl | -O3 | 0.189 / 0.164 | 0.870 | 11,296 / 12,105 | 0 / 0 | 20.987 | — | ok / ok |
| dense | 8 | solve_pos | -O2 | 0.319 / 0.115 | 0.361 | 11,346 / 7,528 | 0 / 0 | 13.197 | 3.230 | ok / ok |
| dense | 8 | solve_pos | -O3 | 0.239 / 0.115 | 0.481 | 11,346 / 7,528 | 0 / 0 | 13.197 | 3.230 | ok / ok |
| dense | 8 | solve_sym | -O2 | 0.354 / 0.094 | 0.266 | 13,852 / 8,351 | 0 / 0 | 13.679 | 3.224 | ok / ok |
| dense | 8 | solve_sym | -O3 | 0.237 / 0.094 | 0.396 | 13,852 / 8,351 | 0 / 0 | 13.679 | 3.224 | ok / ok |
| dense | 8 | solve_triangular_1 | -O2 | 0.010 / 0.010 | 1.000 | 3,535 / 3,535 | 0 / 0 | 5.688 | — | ok / ok |
| dense | 8 | solve_triangular_1 | -O3 | 0.010 / 0.010 | 1.000 | 3,535 / 3,535 | 0 / 0 | 5.688 | — | ok / ok |
| dense | 8 | solve_triangular_16 | -O2 | 0.554 / 0.082 | 0.148 | 10,716 / 17,373 | 0 / 0 | 6.601 | — | ok / ok |
| dense | 8 | solve_triangular_16 | -O3 | 0.113 / 0.082 | 0.723 | 10,716 / 17,373 | 0 / 0 | 6.601 | — | ok / ok |
| dense | 16 | cholesky | -O2 | 0.850 / 0.582 | 0.685 | 8,360 / 18,981 | 0 / 0 | 3.207 | 3.304 | ok / ok |
| dense | 16 | cholesky | -O3 | 0.532 / 0.536 | 1.009 | 8,360 / 18,981 | 0 / 0 | 3.207 | 3.304 | ok / ok |
| dense | 16 | ldl | -O2 | 1.816 / 0.752 | 0.414 | 12,643 / 22,284 | 0 / 0 | 24.546 | — | ok / ok |
| dense | 16 | ldl | -O3 | 0.616 / 0.732 | 1.189 | 12,643 / 22,284 | 0 / 0 | 24.546 | — | ok / ok |
| dense | 16 | solve_pos | -O2 | 1.430 / 0.854 | 0.597 | 15,815 / 27,943 | 0 / 0 | 15.327 | 4.415 | ok / ok |
| dense | 16 | solve_pos | -O3 | 0.954 / 0.779 | 0.816 | 15,815 / 27,943 | 0 / 0 | 15.327 | 4.415 | ok / ok |
| dense | 16 | solve_sym | -O2 | 1.951 / 0.796 | 0.408 | 18,130 / 27,726 | 0 / 0 | 17.087 | 4.520 | ok / ok |
| dense | 16 | solve_sym | -O3 | 0.760 / 0.766 | 1.008 | 18,130 / 27,726 | 0 / 0 | 17.087 | 4.520 | ok / ok |
| dense | 16 | solve_triangular_1 | -O2 | 0.137 / 0.040 | 0.290 | 7,359 / 5,688 | 0 / 0 | 5.784 | — | ok / ok |
| dense | 16 | solve_triangular_1 | -O3 | 0.130 / 0.040 | 0.306 | 7,359 / 5,688 | 0 / 0 | 5.784 | — | ok / ok |
| dense | 16 | solve_triangular_16 | -O2 | 1.115 / 0.829 | 0.744 | 10,775 / 24,102 | 0 / 0 | 7.364 | — | ok / ok |
| dense | 16 | solve_triangular_16 | -O3 | 0.417 / 0.768 | 1.841 | 10,775 / 24,102 | 0 / 0 | 7.364 | — | ok / ok |
| dense | 32 | cholesky | -O2 | 4.685 / 2.159 | 0.461 | 8,522 / 6,594 | 0 / 0 | 4.680 | 5.002 | ok / ok |
| dense | 32 | cholesky | -O3 | 4.819 / 2.135 | 0.443 | 8,522 / 6,594 | 0 / 0 | 4.680 | 5.002 | ok / ok |
| dense | 32 | ldl | -O2 | 7.776 / 2.726 | 0.351 | 17,417 / 12,073 | 0 / 0 | 32.727 | — | ok / ok |
| dense | 32 | ldl | -O3 | 5.093 / 2.816 | 0.553 | 17,417 / 12,073 | 0 / 0 | 32.727 | — | ok / ok |
| dense | 32 | solve_pos | -O2 | 6.037 / 3.405 | 0.564 | 15,977 / 68,596 | 0 / 0 | 20.140 | 8.049 | ok / ok |
| dense | 32 | solve_pos | -O3 | 5.343 / 3.476 | 0.651 | 15,977 / 68,596 | 0 / 0 | 20.140 | 8.049 | ok / ok |
| dense | 32 | solve_sym | -O2 | 9.340 / 3.198 | 0.342 | 18,262 / 70,575 | 0 / 0 | 24.969 | 8.015 | ok / ok |
| dense | 32 | solve_sym | -O3 | 5.867 / 3.138 | 0.535 | 18,262 / 70,575 | 0 / 0 | 24.969 | 8.015 | ok / ok |
| dense | 32 | solve_triangular_1 | -O2 | 0.350 / 0.408 | 1.167 | 7,360 / 32,947 | 0 / 0 | 5.935 | — | ok / ok |
| dense | 32 | solve_triangular_1 | -O3 | 0.349 / 0.394 | 1.129 | 7,360 / 32,947 | 0 / 0 | 5.935 | — | ok / ok |
| dense | 32 | solve_triangular_16 | -O2 | 2.224 / 2.731 | 1.228 | 10,776 / 5,077 | 0 / 0 | 9.117 | — | ok / ok |
| dense | 32 | solve_triangular_16 | -O3 | 1.752 / 2.353 | 1.343 | 10,776 / 5,077 | 0 / 0 | 9.117 | — | ok / ok |
| dense | 64 | cholesky | -O2 | 32.283 / 11.285 | 0.350 | 9,671 / 6,594 | 32,768 / 0 | 16.110 | 16.042 | ok / ok |
| dense | 64 | cholesky | -O3 | 32.637 / 11.670 | 0.358 | 9,671 / 6,594 | 32,768 / 0 | 16.110 | 16.042 | ok / ok |
| dense | 64 | ldl | -O2 | 47.219 / 13.613 | 0.288 | 37,016 / 21,289 | 65,536 / 0 | 57.612 | — | ok / ok |
| dense | 64 | ldl | -O3 | 40.183 / 13.014 | 0.324 | 37,016 / 21,289 | 65,536 / 0 | 57.612 | — | ok / ok |
| dense | 64 | solve_pos | -O2 | 34.857 / 14.219 | 0.408 | 17,178 / 11,662 | 65,536 / 0 | 41.980 | 23.835 | ok / ok |
| dense | 64 | solve_pos | -O3 | 35.625 / 14.858 | 0.417 | 17,178 / 11,662 | 65,536 / 0 | 41.980 | 23.835 | ok / ok |
| dense | 64 | solve_sym | -O2 | 48.476 / 12.634 | 0.261 | 19,466 / 13,643 | 65,536 / 0 | 49.660 | 23.132 | ok / ok |
| dense | 64 | solve_sym | -O3 | 40.868 / 12.807 | 0.313 | 19,466 / 13,643 | 65,536 / 0 | 49.660 | 23.132 | ok / ok |
| dense | 64 | solve_triangular_1 | -O2 | 1.238 / 0.557 | 0.450 | 7,360 / 4,480 | 0 / 0 | 6.297 | — | ok / ok |
| dense | 64 | solve_triangular_1 | -O3 | 1.242 / 0.519 | 0.418 | 7,360 / 4,480 | 0 / 0 | 6.297 | — | ok / ok |
| dense | 64 | solve_triangular_16 | -O2 | 8.544 / 9.135 | 1.069 | 10,791 / 5,080 | 0 / 0 | 13.710 | — | ok / ok |
| dense | 64 | solve_triangular_16 | -O3 | 7.487 / 8.064 | 1.077 | 10,791 / 5,080 | 0 / 0 | 13.710 | — | ok / ok |
| dense | 128 | cholesky | -O2 | 254.111 / 93.401 | 0.368 | 10,510 / 6,655 | 262,144 / 0 | 60.631 | 88.799 | ok / ok |
| dense | 128 | cholesky | -O3 | 252.597 / 95.819 | 0.379 | 10,510 / 6,655 | 262,144 / 0 | 60.631 | 88.799 | ok / ok |
| dense | 128 | ldl | -O2 | 308.620 / 97.519 | 0.316 | 111,619 / 58,322 | 393,216 / 131,072 | 159.137 | — | ok / ok |
| dense | 128 | ldl | -O3 | 312.525 / 98.814 | 0.316 | 111,619 / 58,322 | 393,216 / 131,072 | 159.137 | — | ok / ok |
| dense | 128 | solve_pos | -O2 | 259.463 / 95.371 | 0.368 | 18,130 / 11,933 | 393,216 / 131,072 | 127.298 | 101.864 | ok / ok |
| dense | 128 | solve_pos | -O3 | 259.741 / 96.074 | 0.370 | 18,130 / 11,933 | 393,216 / 131,072 | 127.298 | 101.864 | ok / ok |
| dense | 128 | solve_sym | -O2 | 323.718 / 103.069 | 0.318 | 20,448 / 13,918 | 393,216 / 131,072 | 140.888 | 102.899 | ok / ok |
| dense | 128 | solve_sym | -O3 | 327.724 / 109.246 | 0.333 | 20,448 / 13,918 | 393,216 / 131,072 | 140.888 | 102.899 | ok / ok |
| dense | 128 | solve_triangular_1 | -O2 | 5.040 / 1.359 | 0.270 | 7,449 / 4,534 | 0 / 0 | 7.219 | — | ok / ok |
| dense | 128 | solve_triangular_1 | -O3 | 5.097 / 1.343 | 0.264 | 7,449 / 4,534 | 0 / 0 | 7.219 | — | ok / ok |
| dense | 128 | solve_triangular_16 | -O2 | 33.533 / 35.293 | 1.052 | 11,533 / 5,127 | 0 / 0 | 28.380 | — | ok / ok |
| dense | 128 | solve_triangular_16 | -O3 | 30.907 / 30.603 | 0.990 | 11,533 / 5,127 | 0 / 0 | 28.380 | — | ok / ok |

### Dense factorization and substitution schedules

At n=16 and 64, Cholesky and LDLᵀ still compute one pivot column at a time using a Crout-style recurrence. Range IR emits four independent scalar accumulators over contiguous entries of the prior-column dot product, followed by their sum and a scalar tail. GCC packs the four accumulators into 256-bit arithmetic at both optimization levels. LDLᵀ also forms the diagonal-weighted row before the dot. The default's dot is a single scalar accumulator, with separate vectorized work for some row preparation and copies. At n=16 Range IR writes the initial matrix zeros out as literals, increasing C size. At n=64 it uses a counted initialization loop. Range Cholesky writes its carried factor directly to the result. Range LDLᵀ keeps a combined factor before unpacking L and D. At n=64 both Range factors fit in the output and stack, while the default uses 32,768 B for Cholesky and 65,536 B for LDLᵀ. At -O3, n=64 time falls from 32.64 to 11.67 µs and from 40.18 to 13.01 µs, respectively. [Range Cholesky n=16](../../../benchmarks/results/monday-2026-12-06/perf-study/linalg/dense/cholesky_n16/range/cholesky_n16.c:319) · [Range Cholesky n=64](../../../benchmarks/results/monday-2026-12-06/perf-study/linalg/dense/cholesky_n64/range/cholesky_n64.c:65) · [Range LDLᵀ n=16](../../../benchmarks/results/monday-2026-12-06/perf-study/linalg/dense/ldl_n16/range/ldl_n16.c:341) · [Range LDLᵀ n=64](../../../benchmarks/results/monday-2026-12-06/perf-study/linalg/dense/ldl_n64/range/ldl_n64.c:87)

At n=64 with one right-hand side, Range IR likewise unrolls the contiguous dot into four accumulators and GCC vectorizes it. At -O3 it takes 0.52 µs versus 1.24 µs. With 16 right-hand sides, Range IR instead uses an outer loop over right-hand sides and a four-way unrolled dot that reads X at stride 16. The default uses four adjacent right-hand sides per vector and broadcasts a triangle coefficient across them. GCC -O2 emits scalar multiply-adds in the Range dot and packed divisions afterward. At -O3 the Range dot has some two-lane instructions but keeps strided scalar work. With 16 right-hand sides, Range IR takes 8.06 µs versus 7.49 µs at -O3. The corresponding SciPy call takes 13.71 µs including dispatch. [Range one RHS](../../../benchmarks/results/monday-2026-12-06/perf-study/linalg/dense/solve_triangular_1_n64/range/solve_triangular_1_n64.c:57) · [Range 16 RHS](../../../benchmarks/results/monday-2026-12-06/perf-study/linalg/dense/solve_triangular_16_n64/range/solve_triangular_16_n64.c:58) · [Default 16 RHS](../../../benchmarks/results/monday-2026-12-06/perf-study/linalg/dense/solve_triangular_16_n64/default/solve_triangular_16_n64.c:84)

| Pattern | n | Kernel | Opt | Time (µs) | Range / default | C (B) | Workspace (B) | SciPy (µs) | NumPy (µs) | Status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| multistage_39 | 240 | cholesky | -O2 | 15.529 / 13.003 | 0.837 | 87,733 / 83,730 | 0 / 0 | — | — | ok / ok |
| multistage_39 | 240 | cholesky | -O3 | 11.066 / 10.465 | 0.946 | 87,733 / 83,730 | 0 / 0 | — | — | ok / ok |
| multistage_39 | 240 | ldl | -O2 | 14.927 / 12.561 | 0.841 | 88,018 / 83,936 | 0 / 0 | — | — | ok / ok |
| multistage_39 | 240 | ldl | -O3 | 10.705 / 9.851 | 0.920 | 88,018 / 83,936 | 0 / 0 | — | — | ok / ok |
| multistage_39 | 240 | solve_pos | -O2 | 16.837 / 13.053 | 0.775 | 75,964 / 70,128 | 13,056 / 0 | — | — | ok / ok |
| multistage_39 | 240 | solve_pos | -O3 | 14.478 / 12.914 | 0.892 | 75,964 / 70,128 | 13,056 / 0 | — | — | ok / ok |
| multistage_39 | 240 | solve_sym | -O2 | 15.613 / 11.598 | 0.743 | 76,981 / 71,279 | 13,056 / 0 | — | — | ok / ok |
| multistage_39 | 240 | solve_sym | -O3 | 12.938 / 11.254 | 0.870 | 76,981 / 71,279 | 13,056 / 0 | — | — | ok / ok |
| YAO | 2002 | cholesky | -O2 | 55.495 / 42.527 | 0.766 | 301,035 / 170,043 | 160,256 / 208,320 | — | — | ok / ok |
| YAO | 2002 | cholesky | -O3 | 38.730 / 36.966 | 0.954 | 301,035 / 170,043 | 160,256 / 208,320 | — | — | ok / ok |
| YAO | 2002 | ldl | -O2 | 49.764 / 33.345 | 0.670 | 301,323 / 170,220 | 160,256 / 176,256 | — | — | ok / ok |
| YAO | 2002 | ldl | -O3 | 35.022 / 30.341 | 0.866 | 301,323 / 170,220 | 160,256 / 176,256 | — | — | ok / ok |
| YAO | 2002 | solve_pos | -O2 | 80.820 / 63.095 | 0.781 | 236,024 / 171,444 | 208,512 / 160,256 | — | — | ok / ok |
| YAO | 2002 | solve_pos | -O3 | 72.880 / 63.351 | 0.869 | 236,024 / 171,444 | 208,512 / 160,256 | — | — | ok / ok |
| YAO | 2002 | solve_sym | -O2 | 55.004 / 45.599 | 0.829 | 237,070 / 173,552 | 224,576 / 160,256 | — | — | ok / ok |
| YAO | 2002 | solve_sym | -O3 | 47.140 / 41.748 | 0.886 | 237,070 / 173,552 | 224,576 / 160,256 | — | — | ok / ok |
| CVXQP1_M | 1000 | cholesky | -O2 | 3,186.371 / 3,274.334 | 1.028 | 2,241,831 / 2,713,231 | 2,217,344 / 1,108,672 | — | — | ok / ok |
| CVXQP1_M | 1000 | cholesky | -O3 | 3,040.773 / 3,157.424 | 1.038 | 2,241,831 / 2,713,231 | 2,217,344 / 1,108,672 | — | — | ok / ok |
| CVXQP1_M | 1000 | ldl | -O2 | 3,063.887 / 3,476.818 | 1.135 | 2,242,116 / 2,711,829 | 2,217,344 / 1,108,672 | — | — | ok / ok |
| CVXQP1_M | 1000 | ldl | -O3 | 2,994.669 / 3,117.399 | 1.041 | 2,242,116 / 2,711,829 | 2,217,344 / 1,108,672 | — | — | ok / ok |
| CVXQP1_M | 1000 | solve_pos | -O2 | 3,427.510 / 3,398.439 | 0.992 | 1,303,008 / 1,297,130 | 1,694,848 / 594,176 | — | — | ok / ok |
| CVXQP1_M | 1000 | solve_pos | -O3 | 3,416.733 / 3,067.190 | 0.898 | 1,303,008 / 1,297,130 | 1,694,848 / 594,176 | — | — | ok / ok |
| CVXQP1_M | 1000 | solve_sym | -O2 | 3,070.772 / 3,363.889 | 1.095 | 1,304,051 / 1,298,285 | 1,702,848 / 594,176 | — | — | ok / ok |
| CVXQP1_M | 1000 | solve_sym | -O3 | 3,450.128 / 3,378.945 | 0.979 | 1,304,051 / 1,298,285 | 1,702,848 / 594,176 | — | — | ok / ok |

### Sparse factorization schedules

The 240-variable case uses the compiler profile's 39-stage pattern, with four states, two inputs, a four-state terminal block and two shared variables. As in YAO and CVXQP1_M, the factor follows sparse column pointers in a scalar left-looking recurrence. Range IR inlines the load, update and store loops and reuses the factor and work-column arrays in place. The work column is initialized once. Within each pivot it clears the consumed entries by sparse index after writing the strict factor. The final factor permutation still copies entries. The solve adds forward and backward sparse substitutions and two right-hand-side permutations. Range IR uses four-way unrolling in the backward dot and vector helpers for some preparation and output copies. The indirect pivot updates remain scalar. [Multistage LDLᵀ](../../../benchmarks/results/monday-2026-12-06/perf-study/linalg/multistage_39/ldl_n240/range/ldl_n240.c:138) · [Multistage solve](../../../benchmarks/results/monday-2026-12-06/perf-study/linalg/multistage_39/solve_sym_n240/range/solve_sym_n240.c:222)

At n=240 both Range factorizations use zero caller workspace, and both solves go from 13,056 B to zero. At -O3 the Range symmetric solve takes 11.25 µs versus 12.94 µs. YAO's Range Cholesky similarly uses scalar pivot work, then groups the regular stretches of its output packing in four-lane loops. It takes 36.97 µs versus 38.73 µs at -O3, with an extra 48,064 B of workspace. Its Range symmetric solve uses 160,256 B versus 224,576 B and takes 41.75 µs versus 47.14 µs. [YAO Cholesky](../../../benchmarks/results/monday-2026-12-06/perf-study/linalg/YAO/cholesky_n2002/range/cholesky_n2002.c:148) · [YAO solve](../../../benchmarks/results/monday-2026-12-06/perf-study/linalg/YAO/solve_sym_n2002/range/solve_sym_n2002.c)

CVXQP1_M Cholesky and LDLᵀ use 1,108,672 B versus 2,217,344 B. Range IR retains initialization of the 68,787-entry strict factor and the work column. It keeps one in-place column traversal and uses a mix of four-lane runs and an indexed permutation to pack the output. The default C copies the full factor into and out of a separate carry buffer. Range IR preserves the dominant scalar indirect column updates and the -O3 time moves from 3.04 to 3.16 ms for Cholesky and from 2.99 to 3.12 ms for LDLᵀ. [Default CVXQP1_M Cholesky](../../../benchmarks/results/monday-2026-12-06/perf-study/linalg/CVXQP1_M/cholesky_n1000/default/cholesky_n1000.c:217) · [Range CVXQP1_M Cholesky](../../../benchmarks/results/monday-2026-12-06/perf-study/linalg/CVXQP1_M/cholesky_n1000/range/cholesky_n1000.c:189)

For CVXQP1_M's compiled solves, Range IR removes the factor carry copies and uses 594,176 B with either factorization. The default uses about 1.70 MB. At -O3, Range IR lowers the positive solve from 3.42 to 3.07 ms and the symmetric solve from 3.45 to 3.38 ms. At -O2 the symmetric solve instead rises from 3.07 to 3.36 ms. The timing differences are small beside the size of the scalar sparse factorization. All 168 factorization and solve measurements pass the SciPy checks. [Linear algebra CSV](../../../benchmarks/results/monday-2026-12-06/perf-study/linalg.csv) · [OpenBLAS thread checks](../../../benchmarks/results/monday-2026-12-06/perf-study/linalg-threadpools.json)

The object audit confirms that the sparse factorization updates have scalar floating-point arithmetic. In the -O3 symmetric solves, the default YAO object has eight static relocations to memcpy and the Range object has one. CVXQP1_M goes from seven to zero. Range still has three static memset sites in each solve. These are static call sites in the standalone linear algebra objects. They do not count how many times a site runs inside a PIQP solve. [Native source and object audit](../../../benchmarks/results/monday-2026-12-06/perf-study/native-source-audit.csv)

## 4. PIQP

The C driver receives the outputs of generated setup and times the solve directly. The native PIQP 0.7.0 reference reports its own solve time exclusive of setup and uses the vendored library's build. Its allocated workspace and source size are unavailable through the reference interface. [PIQP CSV](../../../benchmarks/results/monday-2026-12-06/perf-study/piqp.csv).

| Problem | Size | Backend | Lowering | Solve (ms) | Iterations | Solve C (B) | Solve workspace (B) | Status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| YAO | 2002 | sparse_ldlt_cond | native | 12.1074 | 57 | — | — | ok |
| YAO | 2002 | sparse | default | 27.6555 | 57 | 1,141,672 | 5,643,968 | ok |
| YAO | 2002 | sparse | range | 31.8981 | 57 | 1,227,671 | 4,841,536 | ok |
| CVXQP1_M | 1000 | sparse_ldlt_cond | native | 46.5029 | 12 | — | — | ok |
| CVXQP1_M | 1000 | sparse | default | 50.2374 | 12 | 4,002,605 | 7,724,096 | ok |
| CVXQP1_M | 1000 | sparse | range | 46.3141 | 12 | 4,848,920 | 3,215,680 | ok |
| multistage | 15 | sparse_multistage | native | 0.2188 | 10 | — | — | ok |
| multistage | 15 | sparse | default | 0.2449 | 10 | 504,305 | 229,120 | ok |
| multistage | 15 | sparse | range | 0.1949 | 10 | 653,531 | 148,416 | ok |
| multistage | 15 | dense | default | 0.3470 | 10 | 484,685 | 263,936 | ok |
| multistage | 15 | dense | range | 0.4724 | 10 | 587,332 | 180,736 | ok |
| multistage | 40 | sparse_multistage | native | 0.5617 | 10 | — | — | ok |
| multistage | 40 | sparse | default | 0.6208 | 10 | 515,261 | 597,440 | ok |
| multistage | 40 | sparse | range | 0.4905 | 10 | 651,887 | 417,536 | ok |
| multistage | 40 | dense | default | 1.5098 | 10 | 492,901 | 1,121,024 | ok |
| multistage | 40 | dense | range | 2.6429 | 10 | 590,375 | 681,280 | ok |

### PIQP results

On YAO, Range IR uses 14.2% less solve workspace and takes 15.3% longer than the default, at 31.90 versus 27.66 ms. Native PIQP takes 12.11 ms. All three converge in 57 iterations. On CVXQP1_M, Range IR takes 46.31 ms, close to the native 46.50 ms and below the default 50.24 ms. Solve workspace drops from 7.72 MB to 3.22 MB despite C growing from 4.00 MB to 4.85 MB. All three converge in 12 iterations. Under the same solve settings, the two generated routes agree with the native solution on these sparse cases to within 1e-11 in the primal variables. [PIQP CSV](../../../benchmarks/results/monday-2026-12-06/perf-study/piqp.csv) · [Native library provenance](../../../benchmarks/results/monday-2026-12-06/perf-study/piqp-native-library.txt)

The four multistage pairs all agree with native PIQP to within 4.8e-11 in the primal variables and converge in 10 iterations. The Range sparse route improves both horizons, from 0.245 to 0.195 ms at N=15 and from 0.621 to 0.491 ms at N=40. Native sparse multistage takes 0.219 and 0.562 ms. The generated dense route slows from 0.347 to 0.472 ms and from 1.510 to 2.643 ms. Range uses less caller workspace in all four pairs. Each generated pair uses GCC 13 -O2 and four lanes. The native reference uses the vendored PIQP library, whose object identifies GCC 13.3.0. Its optimization level and vector width follow that library build. [PIQP CSV](../../../benchmarks/results/monday-2026-12-06/perf-study/piqp.csv) · [Native library provenance](../../../benchmarks/results/monday-2026-12-06/perf-study/piqp-native-library.txt)

## 5. TinyMPC

The port uses the DevRush seeded random MPC generator and box-constrained alternating direction method of multipliers. It runs 20 cold-start iterations, with a tight stopping tolerance and an input box of ±0.3 to exercise projection. The backward scan uses main's reverse traversal, which writes feedforward terms in forward stage order. The check compares the full output state, the first control and the stopping decision with NumPy. [TinyMPC CSV](../../../benchmarks/results/monday-2026-12-06/perf-study/tinympc.csv).

| nx | nu | N | Opt | Time (ns/iter) | Range / default | C (B) | .text (B) | Workspace (B) | Compile (ms) | Status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 4 | 10 | -O3 | 960.3 / 970.3 | 1.010 | 59,169 / 54,190 | 12,329 / 17,577 | 0 / 0 | 264.7 / 566.8 | ok / ok |
| 10 | 4 | 10 | -O2 | 937.2 / 1,184.2 | 1.264 | 59,169 / 54,190 | 9,001 / 11,113 | 0 / 0 | 264.7 / 364.8 | ok / ok |
| 10 | 32 | 10 | -O3 | 6,306.1 / 5,810.2 | 0.921 | 135,034 / 112,745 | 36,105 / 25,065 | 43,648 / 43,648 | 564.8 / 766.0 | ok / ok |
| 10 | 32 | 10 | -O2 | 6,322.2 / 6,386.5 | 1.010 | 135,034 / 112,745 | 35,705 / 19,673 | 43,648 / 43,648 | 565.2 / 566.7 | ok / ok |
| 12 | 4 | 50 | -O3 | 7,121.8 / 6,750.8 | 0.948 | 63,611 / 60,142 | 12,329 / 17,401 | 134,144 / 89,408 | 264.3 / 464.8 | ok / ok |
| 12 | 4 | 50 | -O2 | 7,121.5 / 7,304.8 | 1.026 | 63,611 / 60,142 | 11,225 / 10,809 | 134,144 / 89,408 | 265.1 / 315.4 | ok / ok |

### TinyMPC generated C

At nx=10, nu=32 and N=10, Range IR emits a four-output tile around scalar reductions for the backward Riccati matrix-vector products. GCC recognizes four-wide vector work in the 32-term inverse-Hessian contraction at both optimization levels. The default's generated backward procedure at this size expands the corresponding constant-matrix products, and it leaves many more scalar arithmetic sites in the object. Range IR -O3 has 202 packed 256-bit floating-point arithmetic sites versus 36 in the default object. It takes 5,810 versus 6,306 ns per iteration and reduces .text from 36,105 to 25,065 bytes. At -O2 the two routes take 6,386 and 6,322 ns per iteration. These counts describe static instructions across the object. [Range Riccati contraction](../../../benchmarks/results/monday-2026-12-06/perf-study/tinympc/x10_u32_N10/range/tinympc_x10_u32_N10.c:529) · [GCC -O3 vectorization log](../../../benchmarks/results/monday-2026-12-06/perf-study/tinympc/x10_u32_N10/range/O3/gcc-vectorization.txt) · [Object audit](../../../benchmarks/results/monday-2026-12-06/perf-study/native-source-audit.csv)

At N=50 both routes keep 49-trip backward and forward sweeps inside the 20-iteration ADMM loop. The Range route inlines the sweeps and uses 89,408 B of caller scratch versus 134,144 B. It still alternates between two 5,585-double carry buffers. The body copies 2,400 unchanged reference and bound values from one buffer to the other on every iteration, and full-carry copies remain at entry and exit. It takes 6,751 versus 7,122 ns per iteration at -O3. The smallest case is within 1.1% at -O3 and 26% slower in Range IR at -O2. All runs take 20 iterations and match the NumPy state to within 2.5e-13. The initial TinyMPC trace used reshape with an inferred negative dimension. It stopped before any compilation or timing. The corrected port uses ravel and the retry reacquired the lock for all 12 measurements. [Range N=50](../../../benchmarks/results/monday-2026-12-06/perf-study/tinympc/x12_u4_N50/range/tinympc_x12_u4_N50.c:408) · [Carry copies](../../../benchmarks/results/monday-2026-12-06/perf-study/tinympc/x12_u4_N50/range/tinympc_x12_u4_N50.c:200) · [Retry log](../../../benchmarks/results/monday-2026-12-06/perf-study/tinympc-retry.log)
