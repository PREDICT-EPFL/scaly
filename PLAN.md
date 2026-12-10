# #562 Range IR cutover

Branch `ted/range-ir-cutover`, from `origin/main` at `577b3a1b`.

## Parts

| # | Part | Examples | Files | State |
| --- | --- | --- | --- | --- |
| 0 | Pre-cutover gate: 27-cell shadow sweep, Fatrop M = 6 Hessian, PIQP YAO / CVXQP1_M | 3 | `internal/notes/range_ir_cutover_2026_12_10/` | running (tmux `study-range-ir-cutover-562`, out `benchmarks/results/range-ir-cutover-562`) |
| 1 | Relocate the nine helpers out of `passes/lowering/` | 2 | `passes/range/`, new homes | todo |
| 2 | Switch the default to `passes/range/`, delete `passes/lowering/` and superseded `passes/program/` passes, remove `--range-ir` plumbing, port or delete their tests | 2 | `passes/`, `codegen/`, `conftest.py`, `tests/`, CI | todo |
| 3 | `test_sparse_unrolled.py` arrow, hub last LDL^T within budget | 2 | `tests/linalg/test_sparse_unrolled.py` | todo |
| 4 | Rename `lanes` to `vector_width` | 1 | API, CLI, C macros, tests, docs | todo |
| 5 | Docs: three dialects, `render_range_assembly` export, codebase map, freeze notice | 1, 2 | `docs/`, `AGENTS.md`, `scaly/__init__.py` | todo |
| 6 | Snapshots, node-ID baseline, measurements, review | 3 | `tests/`, `internal/notes/range_ir_cutover_2026_12_10/` | todo |

## Decisions

## Left out

- The historical `e7f80e1f` comparison: #481, after this merges (maintainer, scope comment on #562).
