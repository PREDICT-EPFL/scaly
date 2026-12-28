# #687: stage kernels sized to the block

Examples: the four regions of the generated multistage PIQP solver on rpi0 (osc_mass, seed 123,
T = 10, GCC 13.3 `-O3 -mcpu=cortex-a53`) within 10% of 4.8 / 0.8 / 1.4 / 1.4 µs (2 masses) and
36.3 / 5.0 / 5.3 / 2.2 µs (4 masses); iterates unchanged; the C independent of T (10 and 116);
source size, compile time and workspace reported.

## Parts

| Part | Files | State |
|---|---|---|
| 1. Kernels in the example: one panel per stage (reciprocal pivots, L and C column by column), `C C^T` carried packed, unrolled scalar code | `examples/piqp_scaly/multistage/stage_kernels.py`, `kkt.py` | wired into `kkt.py`: factored `kkt_fac` holds each range's panels in `D`, `F_i` read out of them for the arrow products |
| 2. Aliasing in the generated C: outputs pin the order of loads and stores on the in-order A53 | `src/scaly/codegen/` | moved to #742 (blocks #518); #687 lands without it and reports the gap |
| 1b. LDL^T instead of LL^T: one division a pivot, no square root, on the chain every stage waits for | `stage_kernels.py` | deferred by the maintainer (2026-12-28) |
| 3. Register-blocked ordering for 12x12 and 20x20 | `stage_kernels.py` | after 2 |
| 4. Tests (Tudor's request): in the default suite, one small factor and solve against NumPy for each distinct kernel path (with and without `B`, with and without `E`, unrolled and register-blocked); behind `pytest.mark.slow`, the horizon sweep (T = 10 and 116, C independent of T) and the block-size sweep, reusing the multistage cases. The expanded suite (`-m ""`) runs before the PR is marked ready | `tests/integration/test_piqp_multistage.py` | written: panels against NumPy's Cholesky in `_blocks_against_numpy`, a pin that its cases reach every path, the slow size sweep and the slow horizon check (kernel loops only; the assembly loops still differ with T, outside #687) |
| 5. Measurements: regions in the solver, source, compile, workspace | PR description | |

Harness: `internal/scratch/stage_kernels_2026_12_22/regions.py` (the four regions as Functions,
checked against NumPy, timed one call at a time on rpi0 as #670's `kernels.c`),
`restrict.sh` (the same C with `restrict` on output pointers). Results in
`benchmarks/results/stage_kernels_2026_12_22/`.

## Decisions

- The factor of a stage is one panel, column by column: the reciprocal of the pivot, the rest of
  L's column, then C's and F's. The solves multiply by the stored reciprocal. *Alternative: L and C
  as separate d x d and o x d blocks, as before; costs 15 zero stores a stage and an output group
  each.*
- `S = C C^T` is carried as its packed lower triangle. *Alternative: m x m padded and mirrored.*

## Left out
