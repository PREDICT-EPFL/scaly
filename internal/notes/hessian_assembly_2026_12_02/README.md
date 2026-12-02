# Hessian assembly from scattered values, #427

The base is main at `c51a57cc`. Three changes:

- **Entries that depend on no stage.** `fuse_ranges` gave up on the chain M=9 Hessian's main
  procedure because three terminal-cost entries belong to no mapped stage. It now stores such
  entries beside the fused stage loops, one loop per value, and the fused stage drops the values
  nobody reads.
- **A gather reads a sum of scatters in place.** When a gather alone reads a sum of scatters into
  zeros, possibly through deferred movement, and reads no entry twice, each scatter stores the
  values that land on a read entry straight into the gather's output. Its targets are composed
  with the gather's table, so no buffer of the sum's size is formed. The output is zeroed where
  the first scatter does not write, and the later scatters add, in the sum's order.
- **Measured thresholds.** `LowerCtx._narrows` follows the study in `thresholds/`. A narrowed
  product of two matrices read through a table is one scalar dot per entry.

## Measurements against main

`measure.py` builds each kernel once per revision on la015, with the base's `src/` from a source
archive and this checkout's harness. Counts and sizes are exact. Generation is one observation
on a shared machine.

| Kernel | Operations per stage, main / #427 | C bytes, main / #427 | Caller workspace doubles, main / #427 | Generation ms, main / #427 |
|---|---:|---:|---:|---:|
| chain M=5 Hessian | 21,679 / 17,383 | 788,826 / 350,760 | 66,744 / 0 | 15,425 / 13,382 |
| chain M=9 Hessian | 58,541 / 46,736 | 2,321,147 / 902,909 | 238,776 / 0 | 36,294 / 28,467 |
| chain_jac M=5 | 6,529 / 6,529 | 157,684 / 157,684 | 20,160 / 20,160 | 4,164 / 4,903 |
| race_cars N=5 | 1,189 / 1,189 | 74,887 / 74,894 | 0 / 0 | 1,184 / 1,158 |
| race_cars N=50 | 1,189 / 1,189 | 78,219 / 78,226 | 0 / 0 | 945 / 1,024 |
| race_cars_jac N=5 | 470 / 470 | 39,900 / 39,900 | 0 / 0 | 288 / 407 |
| unbumpercars C=8 | 976,438 / 976,438 | 268,257 / 268,084 | 59,648 / 59,648 | 2,603 / 2,268 |
| npmpc N=12 | 28,915 / 28,915 | 92,426 / 95,248 | 1,536 / 1,536 | 1,997 / 1,648 |
| npmpc N=100 | 28,915 / 28,915 | 133,543 / 161,426 | 19,744 / 18,912 | 1,726 / 1,549 |
| npmpc_jac N=100 | 17,026 / 17,026 | 64,593 / 64,593 | 0 / 0 | 1,161 / 1,393 |
| npmpc_decoder W=128 | 361,075 / 361,075 | 92,708 / 95,530 | 20,480 / 20,480 | 576 / 667 |

`measurements-before.json` and `measurements-after.json` hold the raw numbers with each source's
SHA-256. The threshold change of the last commit leaves every one of these sources byte-identical.

- **Chain.** M=5 has 17,383 operations from the first change alone (351,194 bytes) and loses its
  24 × 981 assembly buffer with the second. The Hessian values agree with main to 4.4e-16 at M=5
  and M=9.
- **npmpc.** The gathered sum has 3,535 entries, of which the gather reads 1,511, from seven
  scatters that keep 39% to 57% of their values at irregular places. Each scatter now carries two
  tables, which is the 28 KB. The study below measured composed tables as faster at every
  fraction.
- **race_cars N=5.** Two stage-peeled store groups move between stages: stage 1 now writes entries
  12 and 15 to 20, and the last stage writes 64 instead of 68. The operation count is unchanged,
  and the Hessian is bit-identical to main on a random input, as is npmpc N=100's.
- **C snapshots.** Byte-identical to main.

## Chain timings

`chain_timings.py` alternates main and the branch over five fresh-process sweeps of chain M=5 and
M=9, with `--headline --boost off`, and writes `chain_timings/rows.json`. It ran from 13:53 on
2026-12-02 on quiet la015 under `~/.scaly-measuring`, with Clang 20.1.8 at
`-O3 -march=native -fno-math-errno -fveclib=libmvec`. The branch side was the measurement checkout
at `9468ef4c`, whose chain sources are byte-identical to this branch's head. `git_dirty` is its
untracked `third_party` link. Medians of five, with the range of the evaluation:

| Kernel | Evaluation µs, main / #427 | Generation ms, main / #427 | Clang compile ms, main / #427 |
|---|---:|---:|---:|
| chain M=5 Hessian | 164.2 (163.4–164.5) / 93.7 (93.7–93.8) | 9,415 / 7,979 | 3,750 / 2,000 |
| chain M=9 Hessian | 497.8 (496.0–500.0) / 251.1 (251.1–252.7) | 25,290 / 19,472 | 20,449 / 7,491 |

The chain M=9 gate holds: 46,736 operations per stage, 902,909 bytes of C, and 251 µs, against
47,000, 1.65 MB and 507 µs. The October study's build reached 282 µs.

## Thresholds

`thresholds/README.md` describes the study and `thresholds/results.json` holds every batch.
It ran at 13:37 on 2026-12-02 on quiet la015, under `~/.scaly-measuring`, with the
`performance` governor, boost off and Clang 20.1.8. `git_dirty` in its provenance is the untracked
`third_party` link of the measurement checkout. Narrowed time over whole time, from the minimum of
seven batches:

| Operation | Size | 5% | 10% | 20% | 30% | 50% | 67% | 90% |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `a*b + a` | 984 | 0.68 | 1.17 | 1.97 | 2.62 | 3.42 | 3.57 | 3.68 |
| `a*b + a` | 8,192 | 0.42 | 0.71 | 0.97 | 1.06 | 1.23 | 1.46 | 1.56 |
| sine | 984 | 0.15 | 0.32 | 0.58 | 0.84 | 1.26 | 1.64 | 2.09 |
| sine | 8,192 | 0.62 | 1.20 | 2.19 | 3.09 | 5.16 | 6.36 | 8.02 |
| row sum | 1,024 × 32 | 0.05 | 0.11 | 0.23 | 0.33 | 0.54 | 0.70 | 0.94 |
| matrix × vector | 1,024 × 32 | 0.06 | 0.13 | 0.23 | 0.34 | 0.55 | 0.72 | 0.94 |
| matrix × matrix, strided | 4 × 3 · 3 × 246 | 0.35 | 0.76 | 1.44 | 2.03 | 3.05 | 3.78 | 4.38 |
| matrix × matrix, one dot each | 4 × 3 · 3 × 246 | 0.39 | 0.82 | 1.41 | 2.01 | 3.04 | 3.73 | 4.15 |
| matrix × matrix, strided | 32 × 32 · 32 × 64 | 0.42 | 0.79 | 1.63 | 2.44 | 4.55 | 5.63 | 7.23 |
| matrix × matrix, one dot each | 32 × 32 · 32 × 64 | 0.20 | 0.42 | 0.84 | 1.14 | 2.02 | 2.59 | 3.50 |
| matrix × matrix, sampled kernel | 32 × 32 · 32 × 64 | 1.21 | 2.17 | 4.24 | 5.73 | 9.94 | 13.07 | 17.54 |
| gathered sum of scatters | 984 | 0.06 | 0.10 | 0.18 | 0.28 | 0.45 | 0.57 | 0.82 |
| gathered sum of scatters | 8,192 | 0.07 | 0.15 | 0.24 | 0.33 | 0.56 | 0.69 | 0.91 |

The smaller row sum and matrix-vector product are below 0.53 everywhere. The rule that follows:

- A reduction along some axes and a product with a vector operand narrow at any fraction, as
  before.
- An elementwise value narrows along an affine run, or through a table at a twentieth of its
  entries or fewer. That is the point where both classes pay at both sizes. The earlier rule let
  a value that calls libm narrow up to two thirds, where it is 1.6 to 6.4 times slower.
- A product of two matrices narrows through a table at a tenth of its entries or fewer, as one
  scalar dot per entry. Where narrowing pays, the dot is within 11% of the strided schedule with an
  inner dimension of 3 and twice as fast with 32. The sampled kernel never paid.
- A gather of a sum of scatters reads it through composed tables at any fraction.

## Unused entries on the paths #75 left whole

`unused_entries.py` counts, per kernel, entries computed on each path that no reader uses
(`unused_entries.json`):

| Kernel | Sparse compact maps | Seed-support plans, unused of computed | In-place carry bodies |
|---|---:|---:|---:|
| chain M=5 | none | 1,584 of 25,203 | none |
| chain M=9 | none | 2,142 of 66,945 | none |
| race_cars N=5 | none | 88 of 299 | none |
| npmpc N=100 | none | 0 of 21 | none |
| npmpc_jac N=100 | none | 0 of 36 | none |
| chain_jac M=5 | none | 0 of 8,187 | none |

No benchmark kernel has a sparse compact map or a carry body updated in place, so those two paths
stay as they are. The forward helpers planned by seed support stay as they are for #71, which
takes them over.

## Checks that fail when the change is undone

Each of these makes a test fail, and the code was restored after:

- the stage-independent store at the wrong index, or dropped
- the gather's no-repeat check removed
- the transpose's map left out of the composed table
- the gathered sums disabled
- the matrix-matrix or the elementwise threshold reverted, or the dot per entry replaced by the
  strided schedule

## Reproduction

From the repository root, with `SRC` a revision's `src/`:

```sh
PYTHONPATH=SRC:. PYTHONHASHSEED=0 SCALY_VECTOR_LIBM=glibc uv run --no-sync internal/notes/hessian_assembly_2026_12_02/measure.py OUT.json
PYTHONPATH=src:. PYTHONHASHSEED=0 uv run --no-sync internal/notes/hessian_assembly_2026_12_02/unused_entries.py OUT.json
PYTHONHASHSEED=0 uv run --no-sync internal/notes/hessian_assembly_2026_12_02/thresholds/study.py
uv run --no-sync internal/notes/hessian_assembly_2026_12_02/chain_timings.py c51a57cc OUT_DIR
```

The last two hold `~/.scaly-measuring` and refuse a busy machine.
