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
5. **Measure** (to do): old package, port on main, branch, at N = 20 and 76, sequentially. Then the
   padding cost, and state forwarding and branch duplication apart from outlining.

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
