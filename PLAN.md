# GCC 13 slowdowns on x86, part of #74

Cause (one for all three programs): sums that run side by side reach the C compiler as separate scalars. GCC 13
vectorizes the loop over their terms, transposes the operand and adds in order.

| Part | Files | State |
|---|---|---|
| Tests of the issue's examples | `tests/passes/range/test_kernels.py` | done, 19 fail on main |
| A group of 4 contiguous outputs is a register, and takes the next rows with it | `schedule.py`, `bufferize.py` | started |
| Partial sums of a group of rows are one register per row | `bufferize.py` | not started |
| Counts on 17 programs with GCC 13, GCC 15 and Clang, timing on the Mac and GCC on ARM | `internal/scratch/gcc13_2026-12-27/` | not started |
| Ask Ted for one timing run on hosted x86 machines | | not started |
| Docs, snapshots, pruning, review | | after the first of the three pull requests has merged |

## Decisions
- Registers are written out in the C, instead of stopping GCC's loop vectorizer at these loops: the latter needs an
  empty `asm` with GCC 13 and leaves the Cholesky loop with 1.8 times the instructions, and GCC 15 has the same problem there.
- Vectors have the target's own size. GCC keeps a 4-lane vector in memory on ARM.

## Left out
