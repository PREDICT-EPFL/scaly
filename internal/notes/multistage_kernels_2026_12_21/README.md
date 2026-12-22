# Multistage PIQP: the solve by phase and the stage kernels

The study of [#670](https://github.com/PREDICT-EPFL/scaly/issues/670): where `piqp_scaly`'s
multistage solver spends its time on the oscillating masses (`osc_mass.py`, seed 123, native
two-sided form, eps 1e-6), what its generated stage kernels do, and what to change. It compares
three solvers on the Raspberry Pi Zero 2 W ("rpi0", Cortex-A53 at 1 GHz, 32 kB L1D, 512 kB L2,
performance governor, core 3), all cross-compiled on the PC with GCC 13.3 `-O3 -mcpu=cortex-a53
-fno-math-errno`:

- **Scaly:** `SPARSE_MULTISTAGE` from two source trees: *before*, `main` before the two compiler
  changes below, and *now*, with them. The changes continue in #666 on the `666-vector-work` branch,
  so *now* is not on `main`.
- **PIQP C++:** 0.7.0 through its own C interface, `kkt_solver = sparse_multistage`, BLASFEO 0.1.4.3
  built for `ARMV8A_ARM_CORTEX_A53`, the settings `osc_mass.py` gives Scaly.
- **QOCOGEN:** 1.7.5, the same data in QOCO's standard form (`G = [I; -I]`), at QOCO's 1e-7 and at 1e-6.

The maintainer dropped the PC column of #670 on 2026-12-22: every number here is from the rpi0.
These are initial measurements: one round of 100 cold solves per solver (50 for the largest QOCOGEN
cases), not the protocol of `internal/notes/benchmark_protocol.md`.

## The whole solve

Median solve in µs, iterations in parentheses:

| M | T | Scaly before | Scaly now | before → now | PIQP C++ | QOCOGEN 1e-7 | QOCOGEN 1e-6 |
|--:|--:|--:|--:|--:|--:|--:|--:|
| 2 | 10 | 2,113 (7) | 1,782 (7) | −15.7% | 2,168 (7) | 903 (4) | 906 (4) |
| 2 | 20 | 3,743 (7) | 3,086 (7) | −17.5% | 4,246 (7) | 2,302 (5) | 1,903 (4) |
| 2 | 76 | 16,089 (7) | 14,425 (7) | −10.3% | 20,253 (7) | 14,036 (5) | 11,821 (4) |
| 2 | 116 | 25,714 (7) | 23,499 (7) | −8.6% | 34,000 (7) | 25,679 (5) | 25,601 (5) |
| 4 | 10 | 6,209 (7) | 5,522 (7) | −11.1% | 4,218 (7) | 3,256 (5) | 2,597 (4) |
| 4 | 20 | 13,750 (7) | 12,439 (7) | −9.5% | 8,606 (7) | 10,396 (5) | 8,566 (4) |
| 4 | 76 | 57,984 (7) | 56,074 (7) | −3.3% | 44,495 (7) | 54,173 (5) | 54,155 (5) |
| 4 | 116 | 92,645 (7) | 90,969 (7) | −1.8% | 72,422 (7) | 81,171 (5) | 81,886 (5) |

Scaly and PIQP C++ take the same 7 iterations everywhere, and Scaly's two trees give the same
solution to the bit. QOCOGEN takes 4 or 5. The rest of this note compares cost per iteration,
which the iteration count does not affect.

## The time, split

Five phases that mean the same work in the three solvers, in µs per iteration (per solve divided by
iterations, so the initial factorization and KKT solve are spread over the iterations):

- **Assembly:** the KKT values from the new scalings. Scaly: `factor_kkt` before its stage loop.
  PIQP: `update_scalings_and_factor` minus `factor_kkt`. QOCOGEN: `compute_WtW`, as its `ldl` reads
  WᵀW in place.
- **Factor:** the block Cholesky (Scaly's stage loop and last stage, PIQP's `factor_kkt`), or
  QOCOGEN's unrolled `ldl`.
- **Substitutions:** forward and backward, refinement's included (Scaly: the two loops of
  `kkt_solve`; PIQP: `solve_llt_in_place`; QOCOGEN: `tri_solve`).
- **Rest of the KKT solves:** right-hand side, recovery of y and z, refinement residuals (QOCOGEN:
  `kkt_solve` and `KKT_perm_product`).
- **Rest of the IPM:** everything else.

Scaly and QOCOGEN are split by perf samples (shares of the solve's cycles times the median solve);
Scaly's KKT totals agree with its procedure timers within 5%. PIQP is split by timers patched into
its source, which cost under 1% (2,176 against 2,167 µs).

| M | T | Solver | Assembly | Factor | Substitutions | Rest of KKT solves | Rest of IPM | Total |
|--:|--:|---|--:|--:|--:|--:|--:|--:|
| 2 | 10 | Scaly now | 24 | 22 | 14 | 52 | 143 | 255 |
| | | PIQP C++ | 44 | 22 | 31 | 62 | 152 | 310 |
| | | QOCOGEN | 1 | 20 | 49 | 41 | 116 | 226 |
| 2 | 20 | Scaly now | 54 | 33 | 25 | 53 | 276 | 441 |
| | | PIQP C++ | 86 | 42 | 62 | 120 | 298 | 607 |
| | | QOCOGEN | 1 | 41 | 116 | 80 | 222 | 461 |
| 2 | 76 | Scaly now | 225 | 126 | 110 | 420 | 1,177 | 2,061 |
| | | PIQP C++ | 590 | 196 | 272 | 559 | 1,279 | 2,893 |
| | | QOCOGEN | 18 | 451 | 697 | 647 | 995 | 2,807 |
| 2 | 116 | Scaly now | 381 | 201 | 172 | 693 | 1,906 | 3,357 |
| | | PIQP C++ | 991 | 302 | 477 | 896 | 2,195 | 4,857 |
| | | QOCOGEN | 29 | 761 | 1,506 | 1,179 | 1,661 | 5,136 |
| 4 | 10 | Scaly now | 122 | 167 | 21 | 121 | 354 | 789 |
| | | PIQP C++ | 86 | 49 | 60 | 117 | 299 | 603 |
| | | QOCOGEN | 3 | 152 | 166 | 100 | 231 | 651 |
| 4 | 20 | Scaly now | 259 | 291 | 48 | 449 | 727 | 1,777 |
| | | PIQP C++ | 179 | 105 | 128 | 231 | 596 | 1,230 |
| | | QOCOGEN | 8 | 745 | 443 | 313 | 570 | 2,079 |
| 4 | 76 | Scaly now | 1,267 | 1,012 | 308 | 1,974 | 3,444 | 8,011 |
| | | PIQP C++ | 1,221 | 424 | 657 | 1,197 | 2,952 | 6,356 |
| | | QOCOGEN | 40 | 3,179 | 3,139 | 2,078 | 2,399 | 10,835 |
| 4 | 116 | Scaly now | 2,045 | 1,543 | 554 | 3,172 | 5,677 | 12,996 |
| | | PIQP C++ | 1,847 | 663 | 1,153 | 1,972 | 4,671 | 10,346 |
| | | QOCOGEN | 52 | 4,825 | 4,539 | 3,097 | 3,721 | 16,234 |

What it shows:

- **Per iteration Scaly is cheaper than QOCOGEN from T = 20 at both sizes, and cheaper than
  PIQP C++ at every T with 2 masses.** With 4 masses PIQP C++ is the cheapest at every T, and at
  T = 10 QOCOGEN is cheaper than Scaly too.
- **At M = 2 Scaly wins on overhead.** Its factorization costs the same as BLASFEO's (22 µs per
  iteration); PIQP loses in assembly, substitutions and the rest of the KKT solve, where its many
  BLASFEO and Eigen calls on 6×6 blocks cost as much as the arithmetic.
- **At M = 4 BLASFEO wins on arithmetic.** The blocks are 12×12, 8×12 and 20×20, multiples of its
  4×4 register blocks. Scaly's factorization is 3.4× slower at T = 10 and 2.3× at T = 116, while its
  substitutions stay 2–3× faster. Against PIQP C++ at T = 116 Scaly loses 880 µs per iteration in
  the factorization, 1,200 in the rest of the KKT solves and 1,006 in the rest of the IPM, and gains
  599 in the substitutions.
- **QOCOGEN's assembly is nearly free** (WᵀW is diagonal and `ldl` reads it in place), where Scaly
  and PIQP form dense GᵀWG blocks. Its unrolled `ldl` and `tri_solve` grow fastest with T.
- **The rest of the IPM is 44–56% of Scaly's time per iteration** at every size.
- **Scaly's rest of the KKT solves grows faster than T** (M = 4: 57, 209, 921 and 1,480 µs per
  solve at T = 10, 20, 76 and 116), as PIQP's does from T = 20. Scaly's workspace grows with T,
  past the 512 kB L2 from T = 76 at M = 2.

## Generated code

| M | T | Scaly now: generation / compile / solve.c / workspace | Scaly before: solve.c | QOCOGEN: generation / compile / source |
|--:|--:|---|--:|---|
| 2 | 10 | 17 s / 10 s / 547 kB / 32 kB | 470 kB | 2 s / 12 s / 0.35 MB |
| 2 | 20 | 16 s / 10 s / 559 kB / 122 kB | 482 kB | 9 s / 57 s / 0.67 MB |
| 2 | 76 | 25 s / 8 s / 538 kB / 536 kB | 461 kB | 87 s / 396 s / 2.5 MB |
| 2 | 116 | 18 s / 8 s / 539 kB / 832 kB | 461 kB | 301 s / 733 s / 3.9 MB |
| 4 | 10 | 23 s / 13 s / 625 kB / 151 kB | 548 kB | 9 s / 113 s / 1.2 MB |
| 4 | 20 | 25 s / 14 s / 623 kB / 309 kB | 546 kB | 37 s / 963 s / 2.4 MB |
| 4 | 76 | 26 s / 10 s / 587 kB / 1,233 kB | 509 kB | 637 s / 2,081 s / 9.4 MB |
| 4 | 116 | 24 s / 10 s / 588 kB / 1,882 kB | 511 kB | 1,464 s / 3,402 s / 14.5 MB |

Compile is setup.c plus solve.c for Scaly and the sum of the five files for QOCOGEN, timed on the
PC while at most one other compile ran. Scaly's source, machine code (110–180 kB of `.text`) and
compile time do not depend on T; its workspace does. QOCOGEN's static workspace was 1.03 MB at
M = 4, T = 116 in the 2026-12-15 build, against Scaly's 1.88 MB.

## The kernels, read (M = 2, T = 10)

Read in the generated C, with instruction counts from valgrind and times on the PC (GCC 11 `-O3`);
then the regions timed one call at a time on the rpi0 against hand-written C and BLASFEO
(`regions/`):

- **Right-hand side.** One loop over all 64 entries computes the products of the first, middle and
  last stage segments for every entry and keeps one: 2,816 multiply-adds where the dense blocks
  need 824. `_Rangeify.split` in `rangeify.py` can split such a loop, but its `keep_box` guard turns
  that off when a private buffer reads another staged buffer. With the guard off in a scratch copy
  the loop splits by segment and `kkt_solve` went from about 3.7 to 1.9 µs on the PC, same iterates;
  what the guard protects was not worked out. No issue covers it yet.
- **Assembly.** `GᵀWG` is computed as full squares, then masked to the lower triangle: 3,144
  multiply-adds, where the lower triangles need 1,464 and the nonzeros of `G` 60 (#625).
- **Stage factorization.** The stage loop stays a loop and the 6×6 Cholesky is fully unrolled with
  constant indices, as a hand-written small kernel would be. But it does 39 divisions and 6 square
  roots per stage, where reciprocal pivots need 6 divisions; it is scalar at `-O2` and partly
  vectorized at `-O3`; and the C writes the shared Cholesky arithmetic twice, once for `status` and
  once for `L`, because each output of one step becomes its own group of statements that recomputes
  what it needs. GCC merges the copies, so they cost source size, not time.
- **Substitutions** divide by the pivots again on every solve and are mostly scalar.

One call of each region at T = 10 on the rpi0, µs:

| Region | M = 2: Scaly | dense C | diagonal-aware C | BLASFEO | M = 4: Scaly | dense C | diagonal-aware C | BLASFEO |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| Assembly | 21.1 | 14.9 | 4.3 | 36.9 | 107.9 | 81.0 | 18.9 | 92.4 |
| Stage factorization | 16.7 | 4.8 | 4.8 | 14.5 | 122.7 | 79.1 | 79.1 | 36.3 |
| Last stage | 2.3 | 0.8 | 0.8 | 1.8 | 21.8 | 8.9 | 8.9 | 5.0 |
| Right-hand side | 18.2 | 5.9 | 3.7 | 10.9 | 22.8 | 19.8 | 9.5 | 22.4 |
| Forward and last stage | 3.7 | 1.4 | 1.4 | 6.3 | 6.5 | 5.3 | 5.3 | 11.9 |
| Backward | 2.7 | 1.4 | 1.4 | 5.7 | 2.2 | 5.5 | 5.5 | 11.3 |
| Recovery of y and z | 6.1 | 4.3 | 2.7 | 10.5 | 33.6 | 14.4 | 7.2 | 23.2 |

"Dense C" is the same algebra on the same dense blocks with better loops: one division per pivot,
each entry accumulated in a register, every loop fully unrolled. At 12×12 that is not enough:
BLASFEO's register blocks load each entry once for four multiply-adds. With 4 masses part of the
backward substitution is probably counted under recovery.

## The two questions from #666

- **Which part of the KKT solves costs the difference.** In Scaly it is the right-hand side and the
  recovery, not the substitutions: at M = 2, T = 76 they are 420 of the 530 µs per iteration of the
  KKT solves. In time Scaly's KKT solves cost 2.5× less than QOCOGEN's there (530 against 1,343 µs
  per iteration). The instruction counts of #666 were not repeated.
- **Cycles per instruction.** Not counted on the board. `llvm-mca`'s Cortex-A53 model gives 2.9 to
  4.5 cycles per instruction in Scaly's stage loops against 1.9 to 2.6 in the hand-written ones,
  which fits divisions and dependency chains. A measured case: the reverted one-pass factorization
  added about 95 divisions per stage and 22 µs per `factor_kkt` call, about 25 cycles per division,
  which the A53 does not pipeline. The stall counters #670 suggests were not used.

## Changes tried

Measured on M = 2, T = 10 (`metric/`), one round of 100 cold solves, generation the median of three:

| Change | Solve | Generation | Compile solve.c | solve.c | `.text` | Workspace |
|---|--:|--:|--:|--:|--:|--:|
| base | 2114 µs | 14.7 s | 5.1 s | 470 kB | 82.4 kB | 32,448 B |
| factor L, C and the next S in one pass (reverted) | 2295 µs | 16.0 s | 6.2 s | 555 kB | | 35,072 B |
| 1. split min/max reductions | 1887 µs (−10.7%) | 14.9 s | 6.5 s | 584 kB | 101.8 kB | 32,448 B |
| 2. fused elementwise loops, copies tested once | 1999 µs (−5.5%) | 14.6 s | 4.7 s | 434 kB | 80.9 kB | 32,448 B |
| 1 and 2 | 1787 µs (−15.5%) | 15.2 s | 6.1 s | 547 kB | 100.4 kB | 32,448 B |

- **One pass** made the compiler recompute each scaled column wherever it is used: 86 → 181
  divisions per `factor_kkt`. `_cost` in `inline_stores.py` counts a division as cheap as an integer
  operation. Worth retrying once shared values are computed once.
- **Change 1** keeps four partial accumulators compared without the NaN test, plus a NaN flag, and
  reruns the serial loop on a NaN, or on a zero extremum when an entry can be −0. Its fallback
  copies are most of the 77 kB it adds to `solve.c`; one shared helper would remove them.
- **Change 2** lowers consecutive one-loop stores in one loop when every buffer one writes the
  others read only at the same entry, and tests the loop-invariant condition of `x = c ? a : x` once.
  At M = 4, T = 116 the fused loops are 4.0 ms slower (+36%), cancelling most of change 1's 4.3 ms
  there: fused runs need a limit on the vectors one loop reads.
- Both gain only in the rest of the IPM, so their share falls as T and M grow (table above). They
  are compiler changes, outside #670's scope, and continue in #666, which still needs the shared
  fallback helper and the limit on fused runs before they can be reviewed.

## The gaps, ranked

| # | Gap | Evidence | Issue |
|--:|---|---|---|
| 1 | Zeros of the problem data in assembly, right-hand side and recovery | Diagonal-aware C saves about 23% (M = 2) and 24% (M = 4) of the solve at T = 10 | #625 |
| 2 | Stage kernels sized to the block: unrolled for small blocks, 4×4 register blocks from about 12 | Factorization 3.4× PIQP's at M = 4, T = 10; about 6% and 15% of the solve at T = 10 | #687 |
| 3 | The rest of the IPM: one pass and one buffer per intermediate | 44–56% of Scaly's time per iteration; +1,006 µs per iteration against PIQP at M = 4, T = 116 | #666 |
| 4 | Memory at long horizons: workspace past the L2, KKT work growing faster than T | 1.88 MB at M = 4, T = 116 | #665 |
| 5 | The right-hand-side loop kept whole by `keep_box` | `kkt_solve` 3.7 → 1.9 µs on the PC with the guard off | none yet |
| 6 | Iteration count | 7 against QOCO's 4–5; PIQP C++ also takes 7 | none: PIQP's algorithm |

On the measured T = 10 regions, #687 and #625 together would take M = 4 from 5,522 to about
3,390 µs, 20% under PIQP C++. At long horizons the same shares are not assured: the working set is
past the cache there, so #665 and #666 matter as much.

## Scripts

The measurements behind every table are in `results/`, as text and JSON:

| Folder | What it holds |
|---|---|
| `results/metric/` | `metrics.json` of each change at M = 2, T = 10 (`base`, `onepass`, `reduce`, `fuse`, `both`), the base's `categories.json` and the generation times |
| `results/regions/` | The region table (`table.md`), the board outputs of `kernels.c` for each variant and M, Scaly's `metrics.json` and `categories.json` for M = 2 and 4, and QOCOGEN's board outputs and generation times |
| `results/split/` | `split.md` and `split.json`, the tables of this note; Scaly's `metrics.json` and `categories.json` for each tree and size; the board outputs of PIQP C++ (`piqpc/`) and QOCOGEN (`qocogen/`) |

The generated C, the binaries, the solutions and the third-party builds stayed in the gitignored
`benchmarks/results/` of the worktree the study ran in.

### The kernel reading, M = 2, T = 10 on the PC (this folder)

The C came from `main` at e4e359a4, generated with
`examples/case_studies/multistage/osc_mass.py --T 10 --masses 2 --backend sparse_multistage --out gen`.
These scripts expect the layout they ran in: a folder holding `k/` (these files), `gen/` (the
generated solver) and `src/` (the source export). `build.sh` takes the BLASFEO 0.1.4.3
install from `BLASFEO_DIR`.

| File | What it is |
|---|---|
| `dump.py` | Builds and sets up the solver for M = 2, T = 10 and writes `data.h` with the real `kkt_*` blocks |
| `split.py` | Cuts the generated `factor_kkt` and `kkt_solve` into one noinline function per region (`regions.c`), without changing the loop bodies |
| `bench.c` | First benchmark, kept as the base `patch.py` edits |
| `patch.py` | Writes `bench2.c` from `bench.c` |
| `bench2.c` | The benchmark: checks each region against the whole functions, then times the generated regions, the BLASFEO versions (`-DBF`) and the hand-written versions; `-DCOUNT` gives one call of each for callgrind |
| `build.sh` | Builds `bench2.c` at `-O2` and `-O3`, for timing (`b_*`) and for callgrind (`c_*`) |
| `whole.c` | Times the whole `factor_kkt` and `kkt_solve` of one generated source (`-DSRC`), to compare two generated variants |
| `same.py` | Solves with two source trees and saves both solutions, to check that a compiler change leaves the result alone |
| `tab.py` | Instructions per call from callgrind, with the scalar, packed and division counts of each function |
| `cnt.py` | Floating-point instruction counts per function from `objdump` |
| `mca.py`, `mca2.py` | `llvm-mca -mcpu=cortex-a53` on the loop bodies of the AArch64 build |

Timings are medians of 301 batches of 200 calls after 400 warm-up calls, pinned with
`taskset -c 5` on the Ryzen 7 4800H under WSL2, with GCC 11 and
`-march=native -mno-avx512f -fno-math-errno`, the flags Scaly builds with.

### `metric/`: the board metric for each change

The metric for every change to the generated solver is M = 2, T = 10 on rpi0 (Raspberry Pi Zero
2 W, Cortex-A53 at 1 GHz, performance governor, core 3):

1. `generate.py OUT --tree TREE [--check]` generates setup and solve from the source tree `TREE`
   and records generation time, C source size and workspace size. `--check` also solves through
   the JIT and compares with PIQP C++. Generation runs on the PC: three fresh runs per variant,
   interleaved, median.
2. `run.py RESULTS VARIANT...` cross-compiles each variant with `aarch64-linux-gnu-gcc -O3
   -mcpu=cortex-a53 -fno-math-errno` (GCC 13.3), timing each file three times, and copies two
   binaries to the board: `bench` (bench.c, glue.c and the solver) and `bench_phases`, whose
   solve.c `instrument.py` rewrites to time `factor_kkt` and `kkt_solve`. It runs the variants
   interleaved (`--rounds`, `--reps`) and prints one table. `--no-board` builds again and takes the
   board's output from the last run. `bench.c` is shared with `split/`: built with `-DLATSUM` it
   also reads the timers patched into PIQP.
3. `bench_phases` times every generated procedure (`instrument.py`): self time without the
   procedures it calls, inclusive time and calls per solve, so the self times add up to the solve.
4. `profile.py RESULTS VARIANT` samples the cycles of a debug build on the board with
   `perf record -e cycles:u`, maps every sample to its line of solve.c (`addr2line -i`, past the
   inlined `lanes_*` helpers) and sums them per statement. `categories.py RESULTS/VARIANT` groups
   those statements by what they do: the KKT phases by line, the solver's own statements by their
   text (infinity norms, step-length tests, elementwise updates, conditional copies and so on).

### `regions/`: one call of each KKT region, M = 2 and 4

| File | What it is |
|---|---|
| `dump_kkt.py` | Writes the scaled KKT blocks of the problem after setup as a C header, for any M |
| `kernels.c` | Each KKT region for any M, timed one call at a time in a loop: hand-written C on dense blocks (Scaly's algebra), hand-written C on the diagonal P, Gᵀ and coupling blocks, and BLASFEO as PIQP calls it; checked against each other and against `Φx = r` |
| `table.py` | Builds the tables below from the board outputs |

Scaly's regions are its share of the solve's perf samples (`profile.py`, `categories.py`) over its
calls; `run.py`'s `bench_hot` also times one hot call of `factor_kkt` and `kkt_solve` directly, and
the two agree within 5%. Its QOCOGEN solvers were CVXPY conversions with twice the variables
(1,264 µs at M = 2, T = 10, against 903 µs in QOCO's standard form); `split/` replaces them.

### `split/`: the solve by phase, three solvers, M = 2 and 4, T = 10 to 116

`env.sh` names the results folder (`RESULTS`, by default
`benchmarks/results/multistage_split_2026_12_22/`) and the toolchain, and requires `BLASFEO_DIR`,
`EIGEN3_DIR`, `PIQP_SRC` and `PIQP_PLAIN` (PIQP's C library built without the timers) in the
environment.

| File | What it is |
|---|---|
| `scaly.sh gen BEFORE_TREE`, `scaly.sh run` | Generates Scaly's solver from this checkout (the *now* tree: run it from the `666-vector-work` branch) and from `BEFORE_TREE` for every size, then runs `metric/run.py`, `profile.py` and `categories.py` on each |
| `piqp_lib.sh` | Copies PIQP v0.7.0, inserts the timers (`patch_piqp.py`, `lat_timer.h`) and cross-builds it for the A53 |
| `piqp.sh` | Writes each size's data and settings (`gen_piqp_c.py`), links `adapter_piqp.c` with `bench.c`, with and without the timers, and runs both on the board |
| `qocogen.sh` | Generates each size in QOCO's standard form (`gen_qocogen.py`), compiles it once, links `adapter_qocogen.c` at 1e-7 and 1e-6, and times and perf-samples both on the board |
| `split.py` | The tables of this note, into `RESULTS/split.md` |

QOCOGEN's `ldl.c` takes up to 49 minutes to compile at M = 4, T = 116; `qocogen.sh` does not
compile a size twice. Five of the eight QOCOGEN builds of this study reuse the objects of the
2026-12-15 board study: their code is the generated code of today, and their data differ in the
last digit, from an older SciPy.
