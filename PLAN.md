# GCC 13 slowdowns on x86, part of #74

Cause (one for all three programs): sums that run side by side reach the C compiler as separate scalars. GCC 13
vectorizes the loop over their terms, transposes the operand and adds in order.

| Part | Files | State |
|---|---|---|
| Tests of the issue's examples | `tests/passes/range/test_kernels.py` | done, 19 fail on main |
| A group of sums fills four registers, columns first and then rows | `schedule.py`, `bufferize.py` | done |
| Partial sums of a group of rows are in registers of their own | `bufferize.py`, `vector.py` | done |
| Counts on 33 programs with GCC 13, GCC 15 and Clang, timing on the Mac and with GCC 13 on ARM | `internal/scratch/gcc13_2026-12-27/` | done |
| One timing run on two hosted x86 machines (Ted agreed to one) | `internal/scratch/gcc13_2026-12-27/hosted_runs/`, `hosted_cmp.py` | done |
| Docs | `docs/how_it_works/lowering.md` | done |
| Pruning (Sol): 14 cases deleted, 10 restored, one assertion tightened | tests | done, 289 to 275 tests |
| Snapshots, node-ID baseline, review | | after the first of the three pull requests has merged |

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
- Accepted cost: with Clang on x86, a triangular solve with exactly four right-hand sides is 26 to 29% slower than main (still 28
  to 41% faster than before #703), because the lone group of four takes two registers of two lanes there. One register of four
  lanes would fix it and make the same solve 54% slower with GCC 13 on ARM. Writing both and choosing in C would grow every such kernel.

## Left out
- The 64x512x12 product is 17 to 26% slower than before #703 with both compilers on x86 (main is 2.7 to 3.8 times slower). Its sums
  do not fit in L1, so `accumulate` interchanges the loops instead of grouping the sums. Owner: #74, which does not say so yet.

## To do once #706 has merged

- It writes every loop of one step out in place (`remove_trivial_loops` in `_Bufferize.run`), so the one-step case of `steps` in
  `bufferize.py` is no longer needed. Remove it, then check that the emitted C does not change.
- It conflicts with this branch in `tests/passes/range/test_nest.py` only.
- #709, #710, #712 and #713 are on main too: run `uv sync` (ty 1.5.0), then `uv run ty check --error-on-warning` (`ConcreteFunction` is
  `[Parameters, Result]`, `Solver` is `[V, P]`), and refresh the node-ID baseline against main, checked with `uv run pytest --collect-only -q -m=`.
