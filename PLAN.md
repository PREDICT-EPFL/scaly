# GCC 13 slowdowns on x86, part of #74

Cause (one for all three programs): sums that run side by side reach the C compiler as separate scalars. GCC 13
vectorizes the loop over their terms, transposes the operand and adds in order.

| Part | Files | State |
|---|---|---|
| Tests of the issue's examples | `tests/passes/range/test_kernels.py` | done, 19 fail on main |
| A group of sums fills four registers, columns first and then rows | `schedule.py`, `bufferize.py` | done |
| Partial sums of a group of rows are in registers of their own | `bufferize.py`, `vector.py` | done |
| Counts on 33 programs with GCC 13, GCC 15 and Clang, timing on the Mac and with GCC 13 on ARM | `internal/scratch/gcc13_2026-12-27/` | done |
| Ask Ted for one timing run on hosted x86 machines | | next |
| Docs | `docs/how_it_works/lowering.md` | done |
| Snapshots, pruning, review | | after the first of the three pull requests has merged |

## Decisions
- Registers are written out in the C, instead of stopping GCC's loop vectorizer at these loops: the latter needs an
  empty `asm` with GCC 13 and leaves the Cholesky loop with 1.8 times the instructions, and GCC 15 has the same problem there.
- Vectors have the target's own size. GCC 13 keeps a vector wider than the machine's in memory on ARM, up to 6 times slower.
- A row whose outputs and reads are contiguous always runs in lanes, instead of the longer loop around it. The 64x512x12
  product gains a factor of 3 to 5, so the test that pinned its old schedule now covers only the mapped product.
- A group of four columns without other rows takes two registers of two lanes, so that a two-lane machine runs it once.
- Inside a body that already runs in lanes, four outputs fill four registers, so no rows are added (`npmpc_decoder` lost 5%).
- The loop interchange for sums that overflow L1 still does not see through promised bounds. Letting it do so made transposed
  triangular solves 10 to 59% slower on the Mac.

## Left out
