# Fusing mapped-stage packing in Range IR, measured on la015

[Issue #595](https://github.com/PREDICT-EPFL/scaly/issues/595) and
[pull request #617](https://github.com/PREDICT-EPFL/scaly/pull/617). The study compares the default
lowering, Range IR on this branch and Range IR on main at `c471fff0` (after #616) on `chain`
M = 3, 5, 9, `chain_jac` M = 3 and `race_cars` N = 5, 400. [`summary.md`](summary.md) holds the
table (the raw sweep files, log and pre-cutover runner were pruned after merge and live in git history).

Each cell ran five fresh processes on CPU 3 with the performance governor and boost off, Clang with
`-march=native -mno-avx512f` and four lanes, under `~/.scaly-measuring`. Every timed cell passed its
numerical gate, and no cell failed or timed out.

```bash
internal/notes/range_ir_fuse_mapped_2026_12_08/run.sh MAIN_WORKTREE OUT_DIR 5
uv run internal/notes/range_ir_fuse_mapped_2026_12_08/summarize.py OUT_DIR
```

## Results

- `chain` reaches 0 B of caller workspace at every size, against 10,080 to 156,240 doubles on main.
  `chain_jac` keeps none, and its stack slab is gone.
- `chain` M = 9 compiles in 4.9 s, against 7.1 s for the default lowering and 128 s for main.
- `chain` runs 25 to 31% faster than main, and 5 to 13% slower than the default lowering.
- `race_cars` generates the same C as main. N = 400 keeps 38,432 doubles of workspace. The
  [scope brief](race_cars_scope_brief.md) and its [review](race_cars_scope_review.md) explain why
  this fusion cannot reach it.

## Earlier runs

Two earlier studies measured against main at `00471d12`, before #616. Their raw files are not kept.

- **Before pruning.** The fused stage still wrote every entry of its per-stage results, including
  entries that no fused store reads. `chain` matched main's run time within 2.5%, and `chain` M = 9
  took 12.5 s to compile. Skipping those stores removed both gaps, which verifies dead writes as
  their cause.
- **Reading a sum of reshaped scatters.** Treating every such sum as one scatter made `race_cars`
  20 to 28% slower than main. Joining terms only when they mostly land on different entries
  overfit `chain` M = 9 (4.7 MB of C, 1,294 µs). The rule kept joins reshaped scatters only where a
  source repeats, as a stage block placed once per stage does.
