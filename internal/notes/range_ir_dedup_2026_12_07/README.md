# C audit for Range staging

`render.py` renders the snapshot corpus and small benchmark kernels through the Range Intermediate
Representation (Range IR) compiler at one, four, eight and auto lanes. The baseline includes the
shared box helpers. The comparison uses `diff -rq -x times.json BASE NEW` on the two external
render directories.

## Staging and splits

The placement test lowers the dot and division through a traced function. Both its seed and
reduction coordinates use quotient or remainder arithmetic, so the source coordinates mention
every enclosing range. Removing the point-count test makes all four variants lose the staged store.
With the test in place, one lane runs 32 floating-point divisions or 672 multiplies, and four lanes
vectorize the 8-wide axis of the staged 4-by-8 store.

The first early-split attempt broke two sparse assemblies and changed vector chunks in a flat copy
and the six-point periodic arithmetic case. Copy splitting can change the boxes that scalarization
and store inlining see. It can also replace one contiguous vector axis with two strided traversals.
The scheduler handles copies and splits whose two factors are shorter than four, where auto can
still use the narrow inner axis after selecting a vector axis on the flat store. The existing tests
retain their assembly, operation count and vector chunk assertions.

The point-count comparison skips clamped coordinates. A join clamps each branch's address for
iterations that select another branch. Comparing that branch's coordinate span to the entire loop
then counts reads that never occur. This mattered in the two-car Unbumpercars adjoint, where an
unguarded count changed staging and slowed the generated kernel in an early local timing. With the
guard, the kernel timings below show the two-car Hessian unchanged.

## Changed C

24 of 68 files differ. File sizes are in bytes. Helper counts are for emitted C vector loop
bodies. A helper can disappear when a store is fused into another loop.

| File | Before | After | Vector helpers |
| --- | ---: | ---: | ---: |
| `chain_hess_3.1.c` | 253,898 | 254,868 | 0 → 0 |
| `chain_hess_3.4.c` | 694,576 | 699,742 | 361 → 365 |
| `chain_hess_3.8.c` | 521,283 | 525,535 | 202 → 205 |
| `chain_hess_3.auto.c` | 706,851 | 712,025 | 361 → 365 |
| `npmpc_hess_6.1.c` | 29,800 | 30,005 | 0 → 0 |
| `npmpc_hess_6.4.c` | 81,756 | 84,374 | 6 → 8 |
| `npmpc_hess_6.8.c` | 48,339 | 48,541 | 19 → 19 |
| `npmpc_hess_6.auto.c` | 83,384 | 86,002 | 6 → 8 |
| `race_cars_hess_5.1.c` | 81,283 | 39,148 | 0 → 0 |
| `race_cars_hess_5.4.c` | 313,594 | 178,215 | 7 → 8 |
| `race_cars_hess_5.8.c` | 86,175 | 44,043 | 2 → 2 |
| `race_cars_hess_5.auto.c` | 315,009 | 179,945 | 7 → 8 |
| `seed_pairs.1.c` | 3,046 | 3,116 | 0 → 0 |
| `seed_pairs.4.c` | 6,157 | 6,187 | 3 → 3 |
| `seed_pairs.8.c` | 3,046 | 3,116 | 0 → 0 |
| `seed_pairs.auto.c` | 6,900 | 6,928 | 2 → 2 |
| `unbumpercars_hess_2.1.c` | 123,882 | 123,931 | 0 → 0 |
| `unbumpercars_hess_2.4.c` | 180,344 | 178,008 | 47 → 44 |
| `unbumpercars_hess_2.8.c` | 172,501 | 170,173 | 37 → 34 |
| `unbumpercars_hess_2.auto.c` | 236,550 | 235,113 | 10 → 9 |
| `unbumpercars_hess_8.1.c` | 127,915 | 127,877 | 0 → 0 |
| `unbumpercars_hess_8.4.c` | 433,722 | 432,313 | 22 → 22 |
| `unbumpercars_hess_8.8.c` | 426,537 | 425,499 | 16 → 16 |
| `unbumpercars_hess_8.auto.c` | 435,980 | 434,598 | 22 → 22 |

At each width, the chain Hessian stages three 12-by-3 products and three 3-entry products. The new
nests reuse these products across the seed directions. The one-lane operation counter saves 432
multiplies in exchange for 117 stores. Four and auto lanes also gain vector axes of lengths 6
and 12. Eight lanes gain vector axes of length 12.

The neural-process model predictive control (NP-MPC) Hessian adds a division and a multiply stage
over six points, plus one scalar multiply and one scalar negation stage. The scalar loop count
stays at 63, and the one-lane counter changes by 31 additions, 44 multiplies, five divisions and
14 stores, with the same exponential count. At four and auto lanes, the two six-point stages gain
vector axes. Eight lanes keep the same vector axes.

The race-car Hessian rolls groups of scalar stores into short loops over guarded stages. At one
lane, it uses 5,258 multiplies and 312 divisions, down from 13,623 and 1,047. Four and auto gain
one four-point vector axis. Eight lanes keep their vector axes. Each file shrinks by roughly half
or more. This gain is not the staging change itself: the extra staged stores push a mapped stage
over the 4,096-operation `scalarize_budget`, so it stays rolled. Sweeping the budget at one lane
shows the cliff on both sides:

| `scalarize_budget` | main multiplies / divisions / stores | branch multiplies / divisions / stores |
| ---: | ---: | ---: |
| 2,000 | 5,258 / 312 / 2,252 | 5,258 / 312 / 2,552 |
| 4,096 | 13,623 / 1,047 / 1,882 | 5,258 / 312 / 2,552 |
| 10,000 | 7,993 / 607 / 1,122 | 13,698 / 1,032 / 1,562 |

Scalarizing a stage only partly costs more than leaving it rolled or scalarizing it fully, so the
operation count is not monotonic in the budget.

In the seed-pair kernel, the cosine stage reads its input in direct order. The consumer now
recovers the original index with its existing stride and a remainder. The early split hoists the
affine row offsets out of the innermost loop. The vector loads change places at four lanes, and
the same loops and temporary sizes appear at every width. At one lane, both versions execute
12 cosines, 180 multiplies and 192 stores.

In the two-car Hessian, two adds over 14 and 56 points become guarded 2-by-7 and 2-by-4-by-7
stores. The 128- and 256-point elementwise multiply stages disappear as separate stores.
The separate vector axes on those products and on the 14-point add disappear with the stores.
At one lane, the 983,604 multiplies increase by 768, and the 85,815 stores decrease by 768.
The counter finds the same divisions and square roots. Four and eight lanes
emit three fewer helpers. Auto emits one fewer on the restructured add.

The eight-car Hessian folds three separate elementwise product stores of lengths 2, 128 and 256
into their consumers. This removes two or three loops from the C, depending on the width. The
contractions keep their vector axes and lane counts at all widths, and each file is smaller.

## Lowering time

`render.py` and `chain_time.py` ran alternately on `origin/main` (`b2ba55e4`) and this branch, pinned
to CPU 3 of an otherwise quiet la015, twice each (`raw/lowering_time.txt`). Times include rendering.

| | main (s) | branch (s) |
| --- | ---: | ---: |
| Corpus, all 68 files | 46.5, 45.3 | 41.8, 41.4 |
| Chain M=9 Hessian, four lanes | 82.53, 81.63 | 89.24, 89.50 |

The corpus lowers about 10% faster, mostly in the race-car and chain M=3 Hessians. The chain M=9
Hessian lowers about 9% slower: removing `place_invariants` shortens scheduling, but the stores
rangeify now stages cost more in scalarization. Its C shrinks from 3,645,139 to 3,590,098 bytes.
Chain M=9 generation time is the subject of #598.

## Kernel timings

`run.sh` timed the Lagrangian Hessians whose C changed, both sides through Range IR, five fresh
processes per cell, alternating main and branch per cell, under the measurement lock on CPU 3 with
the performance governor and boost off (`raw/`). Every process passed its correctness check.

| Hessian | main median (min–max) µs | branch median (min–max) µs | branch / main |
| --- | ---: | ---: | ---: |
| Unbumpercars C=8 | 352.12 (351.66–357.55) | 351.22 (350.95–352.82) | 0.997 |
| Unbumpercars C=2 | 139.59 (139.56–141.52) | 139.87 (139.55–140.46) | 1.002 |
| Chain M=3 | 26.69 (26.65–26.76) | 26.02 (25.96–26.06) | 0.975 |
| Race cars N=5 | 2.62 (2.61–2.64) | 0.99 (0.98–1.01) | 0.378 |
| NP-MPC N=6 | 10.20 (8.60–11.22) | 8.24 (8.17–8.40) | 0.808 |

The eight-car Unbumpercars Hessian stays at the 352.3 µs reference. The race-car Hessian runs 2.6×
faster with half the C, from the budget cliff above rather than from staging. Main's NP-MPC samples spread widely, so its ratio is not a measured gain;
the branch is not slower.

## Staged boxes

Review found that a staged elementwise value read in a box still allocated its whole tensor: a
gather of two entries of a 10,000-by-10,000 product asked for 800 MB. Main had the same fault for
values read at two coordinates; the point count reached it with a single read. Staged boxes now
allocate only the box and index it from the box's corner. Fourteen files change: the chain M=3,
race-car N=5 and eight-car Unbumpercars Hessians at every width, and the NP-MPC Hessian at one and
eight lanes. Only buffer sizes, strides and constant offsets differ, apart from one Unbumpercars
temporary that moves from the workspace to the stack and offset additions that cancel.
