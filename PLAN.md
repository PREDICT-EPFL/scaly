# #626 Share stage kernels across the horizon in the multistage PIQP backend

Branch `t3/implement-issue-626`, written by this thread alone: every part edits
`examples/piqp_scaly/multistage/kkt.py`.

Measurements and scripts: `internal/notes/multistage_stage_kernels_2026_12_11/`. Sizes are measured
on #624's compiler (Range IR, the default once it lands) by putting its `src` first on `PYTHONPATH`.

## Parts

1. **Tests** (done): oscillating masses in `benchmark_problems.py`; padding, sharing,
   oscillating-masses solve and update tests in `tests/integration/test_piqp_multistage.py`; the
   restored horizon test in `tests/passes/range/test_index_map.py`.
2. **Outline the factorization, the solve and the products** (done): `Kernel` in
   `piqp_scaly/utils.py`. `MultistageKKT.update_scalings_and_factor`, `solve`, `eval_P_x`,
   `eval_A_xn_and_AT_xt` and `eval_G_xn_and_GT_xt` each become one named Function that every call
   site calls. Serves: the C and generation examples.
3. **Factorization runs with padding, steps shared by signature** (done): `block_structure.py`,
   `multistage/kkt.py`, `multistage/utils.py`. `kkt_fac` lives on its own runs, cut only on what the
   factorization reads. Serves: Pin 2 and the C example.
4. **Index tables of setup and update** (done; added by the thread, it serves the goal's
   "index tables that do not grow with the horizon"): `multistage/periodic.py` (the old
   `EntryLoop`), `multistage/preconditioner.py`, `multistage/data.py`, a `Problem.transpose` hook
   in `data.py`, `setup.py` and `update.py`, and `scatter_blocks` in `multistage/utils.py`. The
   horizon test checks setup and update too.
5. **Measure** (to do): old package, port on main, branch, at N = 20 and 76, sequentially. Then report the
   padding cost and the breakdown of `solve`.

## Decisions

- **Outlining.** The factorization, the solve and the three products are named Functions, called
  from every site, as the old package's `factor_kkt` and `kkt_solve` were. Only the multistage
  backend does this; the shared solver and the other backends are unchanged. The alternative was
  outlining in `KKTSystem` for every backend, which would change the sparse and dense backends' C
  outside this issue.
- **Runs of the factorization.** Data runs (every container's pattern and row counts) stay as
  before. The factorization and the substitutions run on their own runs: maximal stretches of
  consecutive stages with the same `d` and the same arrow block in `kkt_fac`. Each stage's `B` is
  padded with zero rows to the largest coupling `o` of its run. A stage stays out of the run when
  the next stage has fewer than `o` variables, or when it is the last stage. Data runs refine
  factorization runs, so each factorization run is a union of whole data runs. The alternative
  was the old greedy covering of `stage_kernels`, which picks patterns stage by stage and also
  pads entries inside a block. Dense blocks have no inner pattern to pad, so the rule reduces to
  the coupling.
- **Padding always pays here.** Each padded stage factors and solves `o_run - o_i` zero rows. In
  exchange a loop is shared rather than emitted again. The cost is reported per problem.
- **Steps shared by signature.** A step of the factorization or of a substitution depends only
  on its run's `(d, o, has_B, has_E)`. What enters a run from the stage before is subtracted from
  its first block before the loop. Runs with one signature, also apart, call one Function. Whether
  that Function stays a C function is the compiler's choice: #624's lowering inlines small steps
  into each loop.

## Left out

- **Setup and update tables on the chain mass.** `solve` carries no index table at any horizon,
  which is what the issue pins. `setup` and `update` keep two tables of `n + p + m + 1` entries
  (140 at N = 15, 365 at N = 40): Range IR lowers each short scatter-max of the Ruiz column
  maxima, the stages before and after the loop, as a segment reduction whose row pointers span
  the whole target. Writing each cluster into its own slice broke the fusion of the loop's
  scatter and made the tables larger (1,820 at N = 40). The fix belongs to the scatter's
  lowering in `passes/range`, part of the Range IR sequence; to raise as a follow-up issue.
  `internal/notes/multistage_stage_kernels_2026_12_11/tables.py` reproduces it.

## Decisions, continued

- **Periodic loops attach by subclasses and one hook.** `MultistageProblem` and
  `MultistageRuizEquilibration` subclass the sparse ones. `Problem.transpose` is a new hook, `M.T`
  by default, because setup and update transposed inline. The alternative was hooks inside
  `SparseRuizEquilibration`, which would put the stage logic into the sparse backend.
