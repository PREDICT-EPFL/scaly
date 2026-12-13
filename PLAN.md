# #626 Share stage kernels across the horizon in the multistage PIQP backend

Branch `t3/implement-issue-626`, written by this thread alone: every part edits
`examples/piqp_scaly/multistage/kkt.py`.

Measurements and scripts: `internal/notes/multistage_stage_kernels_2026_12_11/`. Sizes are measured
on main after #624 (Range IR) and #639, with earlier compilers for comparison.

## Parts

1. **Tests** (done): oscillating masses in `benchmark_problems.py`; padding, sharing,
   oscillating-masses solve and update tests in `tests/integration/test_piqp_multistage.py`; the
   restored horizon test in `tests/passes/range/test_index_map.py`.
2. **Outline the factorization, the solve and the products** (done): `Outlined` in
   `piqp_scaly/utils.py`. `MultistageKKT.update_scalings_and_factor`, `solve`, `eval_P_x`,
   `eval_A_xn_and_AT_xt` and `eval_G_xn_and_GT_xt` each become one named Function that every call
   site calls. Serves: the C and generation examples.
3. **Stage kernels** (done): `multistage/stage_kernels.py`, `multistage/kkt.py`,
   `block_structure.py`. Serves: Pin 2 and the C example.
4. **Index tables of setup and update** (done; added by the thread, it serves the goal's
   "index tables that do not grow with the horizon"): `multistage/periodic.py` (the old
   `EntryLoop`), `multistage/preconditioner.py`, `multistage/data.py`, `scatter_blocks` and
   `transpose_by_stages` in `multistage/utils.py`, and the `Problem.transpose` hook.
5. **Measure** (done): `measure.py` (C and generation), `tables.py` (index tables),
   `padding.py` and `padding_c.py` (padding) in the notes; the raw results and the forwarding and
   branch analysis in `internal/scratch/multistage_stage_kernels_2026_12_11/`, which is not committed.

## Results

C of setup + solve + update on the oscillating masses (2 masses), generation in parentheses. The
first two rows are main after #624 and #639 (b9fd734f), the final numbers:

| compiler | N | branch | port | old package |
|---|---|---|---|---|
| b9fd734f | 20 | 900 kB (16.3 s) | 1,412 kB (27.0 s) | 802 kB (15.4 s) |
| b9fd734f | 76 | 809 kB (16.5 s) | 1,593 kB (30.8 s) | 769 kB (12.3 s) |
| #624 | 20 | 877 kB (18.5 s) | 1,461 kB (33.2 s) | 801 kB (17.7 s) |
| #624 | 76 | 787 kB (17.5 s) | 1,637 kB (34.8 s) | 769 kB (14.9 s) |
| main before #624 | 20 | 1,484 kB (19.6 s) | 2,468 kB (29.6 s) | 699 kB (12.7 s) |
| main before #624 | 76 | 1,243 kB (26.3 s) | 2,086 kB (38.4 s) | 684 kB (15.4 s) |

- The branch beats the port at both horizons on every compiler: on b9fd734f by 36% of C at N = 20
  and 49% at N = 76, generating in 40 to 46% less time. Against the old package it is 12% larger at
  N = 20 and 5% at N = 76, and generates 1 to 4 s slower.
- Largest index table, from the compiler's index-table metadata (`tables.py`): 48 / none / 48
  (setup / solve / update) at both horizons; the port's setup and update reach 1,616 at N = 20 and
  6,096 at N = 76, and its solve has none either.
- **Padding.** It pads two of the four problems checked. On the chain mass (N = 15), stage 0's
  `B` grows from 4 to 5 rows, +70 multiply-adds on that stage's 338 (21% of one stage of 14), for
  2 kernels instead of 3. That saves 42 kB of C on b9fd734f (940 to 899 kB), 45 kB before #624.
  The irregular banded problem pads one 1-row `B` (+7 multiply-adds) for 4 kernels instead of 5.
  The oscillating masses and `mpc_qp` pad nothing.
- **State forwarding.** Each early return's `_yes` arm only forwards the carry. Before #624 the
  port's `first_factorization_yes` was 394 kB because the compiler unrolled each forwarded field
  entry by entry, 4,170 copies, the inlined factor's blocks first; the branch's was 35 kB of
  loops. Since #624 the unrolling is gone: on b9fd734f, where #639 emits each arm as a function,
  the three forwarding arms total 66 kB on the branch and 68 kB on the port. The gap is in the
  computing arms (`numerics_no` 55 against 140 kB, `first_factorization_no` 46 against 103 kB).
- **Duplicated branches.** The compiler emits one copy of a branch function per call site. On
  b9fd734f the copies beyond the first are 67 kB on the branch and 205 kB on the port, all from the
  three calls of the iterative refinement's `solve_refine` (26 against 164 kB) and
  `solve_check_finite` (41 kB on both). Before #624 they were 57 and 350 kB.

## Decisions

- **Outlining.** The factorization, the solve and the three products are named Functions, called
  from every site, as the old package's `factor_kkt` and `kkt_solve` were. Only the multistage
  backend does this; the shared solver and the other backends are unchanged. The alternative was
  outlining in `KKTSystem` for every backend, which would change the sparse and dense backends' C
  outside this issue.
- **Stage kernels and kernel ranges** (settled with the maintainer). `MultistageKKT.__init__` has
  three steps: the multistage structure; the stage kernels, `StageKernels.of`, each kernel a
  factorization step and two substitution steps for one `(d, o, E or not)` with the kernel ranges
  it covers; the storage. Kernels are chosen from the factor's block pattern, fill-in included.
  Pass 1 groups consecutive stages of the same `D` and `E` shapes, `B` padded with zero rows to
  the group's largest coupling, a group's last stage split off when the padding would reach past
  the next stage. Pass 2 lets groups apart share the largest coupling that fits each. The old
  greedy covering of `stage_kernels` also padded entries inside blocks; dense blocks have no inner
  pattern, so the rule reduces to block shapes.
- **Segments stay for the data** (settled with the maintainer). `P`, `AT`, `GT`, `AtA` and `GtG` are
  stored and multiplied by segment, consecutive stages whose blocks of these matrices have the
  same sizes, with no padding, as on main. `kkt_fac` is stored by kernel range. Each segment lies
  inside one kernel range, so the assembly joins whole segments. The alternative, the data padded
  to the kernel ranges, would shrink the C but multiply zeros in every product.
- **A kernel with several ranges is one C procedure.** Range IR expands a scan's step into its
  loop, so a kernel shared by two ranges was generated twice. `StageKernel._step` gives such a
  kernel a step that calls its body, hinted `block` so it stays one procedure each loop calls. A
  kernel with one range keeps the expanded step, so the oscillating masses and the chain mass are
  byte-identical. On irregular banded problems with shared kernels of 4x4 to 9x9 it saves 14 to
  37 kB of `solve` C (3 to 8%); on the 1x1 kernel of the test problem it costs 3 kB.
- **Padding `B` always pays here.** Each padded stage factors and solves `o_kernel - o_i` zero rows
  and leaves every pivot unchanged. In exchange a kernel is shared. The cost is reported per
  problem.
- **Transpose** (settled with the maintainer). `utils.transpose` is `M.T`, the default of
  `Problem.transpose`, which setup and update call. `MultistageProblem` sets it to
  `transpose_by_stages`, which reorders the values with `EntryLoop` so the table holds one stage.
  `periodic.py` stays in `multistage/`; the shared code imports nothing from it.
- **Periodic loops attach by subclasses.** `MultistageProblem` and `MultistageRuizEquilibration`
  subclass the sparse ones, so the stage logic stays out of the sparse backend.

## Left out

- **Padding `D`**, moved to #625 by the maintainer: a smaller `D` padded with an identity block
  could share a larger kernel, at the flops of the larger block.
- **Setup and update tables on the chain mass.** `solve` carries no index table at any horizon,
  which is what the issue pins. `setup` and `update` keep tables of `n + p + m + 1` entries (140 at
  N = 15, 365 at N = 40, three of 725 at N = 80) from the Ruiz column maxima. The owner is Range
  IR's scatter lowering (`Rangeify.pullback`): a short static scatter-max with a repeated
  destination, placed between two scans that carry the target, reduces through row pointers over
  the whole target. `test_short_scatter_between_two_scans_keeps_its_tables_short` in
  `tests/passes/range/test_index_map.py` reproduces it, a strict xfail until the follow-up lands. Writing each cluster into its own slice in the backend broke the fusion of the
  loop's scatter and made the tables larger (1,820 at N = 40).
