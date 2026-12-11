# #626 Share stage kernels across the horizon in the multistage PIQP backend

Branch `t3/implement-issue-626`, written by this thread alone: every part edits
`examples/piqp_scaly/multistage/kkt.py`.

Measurements and scripts: `internal/notes/multistage_stage_kernels_2026_12_11/`. Sizes are measured
on #624's compiler (Range IR, the default once it lands) by putting its `src` first on `PYTHONPATH`.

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
5. **Measure** (done): `measurements.jsonl` (C and generation of setup + solve + update),
   `padding.txt` and `padding_c.jsonl` (padding), `branches.txt` (forwarding and duplicated
   branches), one build per process, run one after another.

## Results

C of setup + solve + update on the oscillating masses (2 masses), generation in parentheses:

| compiler | N | branch | port | old package |
|---|---|---|---|---|
| #624 | 20 | 877 kB (18.5 s) | 1,461 kB (33.2 s) | 801 kB (17.7 s) |
| #624 | 76 | 787 kB (17.5 s) | 1,637 kB (34.8 s) | 769 kB (14.9 s) |
| main | 20 | 1,484 kB (19.6 s) | 2,468 kB (29.6 s) | 699 kB (12.7 s) |
| main | 76 | 1,243 kB (26.3 s) | 2,086 kB (38.4 s) | 684 kB (15.4 s) |

- The branch beats the port at both horizons on both compilers, by 40 to 52% of C on #624 and
  about half the generation time. Against the old package on #624 it is 9% larger at N = 20 and 2%
  at N = 76.
- Largest index table: 60 / 100 / 60 (setup / solve / update) at both horizons; the port's setup
  and update reach 1,616 at N = 20 and 6,096 at N = 76.
- **Padding.** It pads two of the four problems checked. On the chain mass (N = 15), stage 0's
  `B` grows from 4 to 5 rows, +70 multiply-adds on that stage's 338 (21% of one stage of 14), for
  2 kernels instead of 3. That saves 45 kB of C (1,589 to 1,544 kB). The irregular banded problem
  pads one 1-row `B` (+7 multiply-adds) for 4 kernels instead of 5. The oscillating masses and
  `mpc_qp` pad nothing.
- **State forwarding.** Each early return's `_yes` arm only forwards the carry. On main's compiler
  the port's `first_factorization_yes` is 394 kB because the compiler unrolls each forwarded field
  entry by entry, 4,170 copies, the inlined factor's blocks first; the branch's is 35 kB of
  loops, like the port's other two `_yes` arms. On #624 the forwarding arms total 50 kB on both:
  the unrolling is gone, and the gap is in the computing arms (235 kB on the branch, 700 kB on
  the port).
- **Duplicated branches.** Main's compiler emits one copy of a function per call site. The copies
  beyond the first are 350 kB on the port (`refine_step` x3 alone 175 kB) and 57 kB on the branch.
  On #624 the arms are inlined, so the duplication shows only in the computing arms' sizes.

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
  which is what the issue pins. `setup` and `update` keep two tables of `n + p + m + 1` entries
  (140 at N = 15, 365 at N = 40): Range IR lowers each short scatter-max of the Ruiz column
  maxima, the stages before and after the loop, as a segment reduction whose row pointers span
  the whole target. Writing each cluster into its own slice broke the fusion of the loop's
  scatter and made the tables larger (1,820 at N = 40). The fix belongs to the scatter's
  lowering in `passes/range`; a follow-up issue. `tables.py` in the notes reproduces it.
