# #562 Range IR cutover

Branch `ted/range-ir-cutover`, from `origin/main` at `577b3a1b`.

## Parts

| # | Part | Examples | Files | State |
| --- | --- | --- | --- | --- |
| 0 | Pre-cutover gate: 27-cell shadow sweep, Fatrop M = 6 Hessian, PIQP YAO / CVXQP1_M | 3 | `internal/notes/range_ir_cutover_2026_12_10/` | done: `internal/notes/range_ir_cutover_2026_12_10/pre_cutover/` |
| 1 | Relocate the nine helpers out of `passes/lowering/` | 2 | `passes/range/`, new homes | done (2be75790) |
| 2 | Switch the default to `passes/range/`, delete `passes/lowering/` and superseded `passes/program/` passes, remove `--range-ir` plumbing, port or delete their tests | 2 | `passes/`, `codegen/`, `conftest.py`, `tests/`, CI | switched (ced9caaf); 198 failing tests in triage, see below |
| 3 | `test_sparse_unrolled.py` arrow, hub last LDL^T within budget | 2 | `tests/linalg/test_sparse_unrolled.py` | todo |
| 4 | Rename `lanes` to `vector_width` | 1 | API, CLI, C macros, tests, docs | done in src and tests (ced9caaf), docs todo |
| 5 | Docs: three dialects, `render_range_assembly` export, codebase map, freeze notice | 1, 2 | `docs/`, `AGENTS.md`, `scaly/__init__.py` | done (docs merged from Fable's branch, reviewed); regenerate the page listings after the gap fixes, since the C and programs change |
| 6 | Snapshots, node-ID baseline, measurements, review | 3 | `tests/`, `internal/notes/range_ir_cutover_2026_12_10/` | todo |

## Triage subagents (started 2026-12-10, from be316ca9)

- A, `tests/passes/` (129 tests): sol, [Triage pass tests after cutover](t3-thread://v2/7075bcae-2339-46b8-a255-d2b542f6a20d/thread:delegated-task:command%3Amcp%3A0e82cf3a-fa55-4e2d-a1b1-6c3eca2c8d17%3Adelegate-task%3A0a1c6d39-a49e-405f-822d-0b44024d1f54)
- B, other tests (69): sol, [Triage non-pass tests after cutover](t3-thread://v2/7075bcae-2339-46b8-a255-d2b542f6a20d/thread:delegated-task:command%3Amcp%3A0e82cf3a-fa55-4e2d-a1b1-6c3eca2c8d17%3Adelegate-task%3A76e76d84-6244-4109-b2af-6f0107551c13)
- Docs (part 5 except the export): Fable, [Docs for the Range IR cutover](t3-thread://v2/7075bcae-2339-46b8-a255-d2b542f6a20d/thread:delegated-task:command%3Amcp%3A0e82cf3a-fa55-4e2d-a1b1-6c3eca2c8d17%3Adelegate-task%3A46354b6e-dcc4-412c-a633-3d291fd45c0e), from the export commit
- Kept here: `tests/test_c_snapshot.py`, `tests/viz/test_assembly.py`, `tests/integration/test_piqp_multistage.py`.

## Gap fixes (maintainer, 2026-12-10: fix as many as possible here, leave to existing issues what they own)

Lists in `internal/notes/range_ir_cutover_2026_12_10/triage/fix_*.txt`, from the full run after both triages merged (77 failures: 67 gaps and 10 snapshots).

| Group | Tests | Owns | State |
| --- | --- | --- | --- |
| masks | 17 (`test_pack_masks`, overlapping-stage Hessian) | `passes/program/pack_masks.py` | done, merged (all 17 pass; overlapping-stage Hessian tables 466 B at 8 stages, 1,784 B at 30) |
| schedule | 10 (`test_nest` empty extents, reciprocals, `fold_reorders` memory, `test_scalarize`, `test_schedule_lowering`) | `passes/range/{schedule,scalarize,rangeify,inline_stores,index_map,symbolic,__init__}.py`, `passes/program/{hoist_reciprocals,fold_reorders,prepare_scalar,scheduling}.py` | done, merged (9 of 10; the strided product moved to the demand group) |
| demand | 10 (`test_demand`, `test_reduce`, `test_program`) | `passes/range/{rangeify,index_map,symbolic,inline_stores}.py` | done, merged (8 of 11; 2 to #605, reverse broadcast to #435) |
| bufferize | 30 (`test_in_place`, `test_fusion`, `test_fuse_ranges`, `test_sparse_products`, `test_kkt_assembly`, `test_vmap`, `test_sparse_plans`) | `passes/range/{bufferize,in_place,contract}.py`, `passes/program/{pack_workspace,coalesce_stores,_common}.py` | done, merged (14 of 30; 9 to #619, 1 to #613, 6 to the rest group) |

| rest | 6 (`fix_rest.txt`: index divisions, agreeing readers, KKT assembly, sparse mapped stage) and the `render_range_assembly` KeyError | `passes/range/{rangeify,schedule,scalarize}.py`, `ir/text.py` | done, merged (6 of 6, and the KeyError) |

| cleanup | simplify, alias buffers, `scalarize_mode`, error classes, printer indent, `add(0, …)` indices | `src/` | done, merged (`src/` −179 lines) |

| call views (added by the thread) | `test_a_call_reads_a_contiguous_slice_or_reshape_in_place`: main passed a contiguous slice or reshape to a call as a view; Range IR copies it | `passes/range/`, `codegen/c.py` | done, merged |

| prune | Test Sicko over the 95 test files the branch touched | `tests/` (deletions only) | done, merged (12 tests and orphaned helpers, 236 lines; race-car gate rewritten to a fixed ceiling) |

| docs refresh | listings and the prose describing them after the fixes | `docs/` | running: Fable, [Refresh Range IR docs listings](t3-thread://v2/7075bcae-2339-46b8-a255-d2b542f6a20d/thread:delegated-task:command%3Amcp%3A948e11bd-af28-4b41-b03c-ea15863af3f2%3Adelegate-task%3Aa567cb7e-2f6d-4fea-a6c2-9dfb40de2bc7), from 4c7809e3 |

| measurements | final 27 cells, Fatrop M = 6, YAO and CVXQP1_M against main; snapshot sizes | `internal/notes/range_ir_cutover_2026_12_10/` | running: sol, [Range IR cutover final measurements](t3-thread://v2/7075bcae-2339-46b8-a255-d2b542f6a20d/thread:delegated-task:command%3Amcp%3A948e11bd-af28-4b41-b03c-ea15863af3f2%3Adelegate-task%3Ad0a035b7-26d8-463d-8ed5-335002935b14), from 97aa6496 |

Tests left to an owning issue carry `xfail(strict=True)` naming it: #619 (9), #613 (1), #605 (2), #435 (1).

## Decisions

- Range IR's behaviour for a constant zero times NaN or Inf is kept (maintainer, 2026-12-10): NaN in looped code, as NumPy gives, and 0 in scalarized code, which folds known zeros as `docs/guide/sparse_matrices.md` documents. The question to the maintainer wrongly said Range IR was IEEE in both forms; the report corrects it.

- `lower_function` lives in `scaly.passes.range`; `scaly.passes.program.optimize_program` keeps only the C-preparation pipeline. Alternative: keep a `passes/lowering` facade.
- `tests/passes/lowering/` moved to `tests/passes/range/`; tests of deleted passes are deleted or re-observed through Range IR by the triage rules.
- Tests override budgets by patching `ScheduleTarget` with `functools.partial`, the only knob Range IR has (public budgets stay #492).
- The Program IR `RANGE` attribute is renamed `vector_width` along with the public option.

## Left out

- The historical `e7f80e1f` comparison: #481, after this merges (maintainer, scope comment on #562).
