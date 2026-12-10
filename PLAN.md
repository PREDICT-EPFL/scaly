# #562 Range IR cutover

Branch `ted/range-ir-cutover`, from `origin/main` at `577b3a1b`.

## Parts

| # | Part | Examples | Files | State |
| --- | --- | --- | --- | --- |
| 0 | Pre-cutover gate: 27-cell shadow sweep, Fatrop M = 6 Hessian, PIQP YAO / CVXQP1_M | 3 | `internal/notes/range_ir_cutover_2026_12_10/` | done: `internal/notes/range_ir_cutover_2026_12_10/pre_cutover/` |
| 1 | Relocate the nine helpers out of `passes/lowering/` | 2 | `passes/range/`, new homes | done (2be75790) |
| 2 | Switch the default to `passes/range/`, delete `passes/lowering/` and superseded `passes/program/` passes, remove `--range-ir` plumbing, port or delete their tests | 2 | `passes/`, `codegen/`, `conftest.py`, `tests/`, CI | switched (ced9caaf); 198 failing tests in triage, see below |
| 3 | `test_sparse_unrolled.py` arrow, hub last LDL^T within budget | 2 | `tests/linalg/test_sparse_unrolled.py` | done: the four pass, straight-line assertions unchanged, from the cutover commit (ced9caaf) on |
| 4 | Rename `lanes` to `vector_width` | 1 | API, CLI, C macros, tests, docs | done |
| 5 | Docs: three dialects, `render_range_assembly` export, codebase map, freeze notice | 1, 2 | `docs/`, `AGENTS.md`, `scaly/__init__.py` | done (docs merged from Fable's branch, reviewed); regenerate the page listings after the gap fixes, since the C and programs change |
| 6 | Snapshots, node-ID baseline, measurements, review | 3 | `tests/`, `internal/notes/range_ir_cutover_2026_12_10/` | snapshots (97aa6496) and node-ID baseline (3719ca04) done; measurements running; review todo |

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

| docs refresh | listings and the prose describing them after the fixes | `docs/` | done, merged |

| measurements | final 27 cells, Fatrop M = 6, YAO and CVXQP1_M against main; snapshot sizes | `internal/notes/range_ir_cutover_2026_12_10/` | done, merged (main 767838fc against 97aa6496; README *Final measurements*) |

| npmpc regression | `npmpc` Hessian 25 to 50% slower than the pre-cutover Range IR (N = 200: 206 to 307 µs, main 236 µs) and `npmpc_decoder` W = 16; bisect and fix | `passes/range/`, `passes/program/` | done, merged: caused by 6c557d0b (cheap-assembly heuristic) and 4c7809e3 (call views for vectorized maps); all three npmpc horizons back to the pre-cutover speed; notes in `npmpc_regression/` |

| review | at 4898f425: taste Opus (xhigh), bugs sol (xhigh), big picture Gemini 4 Neon (high) | none | running: [taste](t3-thread://v2/7075bcae-2339-46b8-a255-d2b542f6a20d/thread:delegated-task:command%3Amcp%3Ac6536f47-f8d9-4715-bce7-37c8c3989b14%3Adelegate-task%3Af3b54163-0aaf-4d1e-a2c4-10d010d77d06), [bugs](t3-thread://v2/7075bcae-2339-46b8-a255-d2b542f6a20d/thread:delegated-task:command%3Amcp%3Ac6536f47-f8d9-4715-bce7-37c8c3989b14%3Adelegate-task%3Ae39a6361-ac1b-464e-afe8-9a9285ecb7ec), [big picture](t3-thread://v2/7075bcae-2339-46b8-a255-d2b542f6a20d/thread:delegated-task:command%3Amcp%3Ac6536f47-f8d9-4715-bce7-37c8c3989b14%3Adelegate-task%3A3882ba48-654f-4034-b955-3731be0ca176) |

Tests left to an owning issue carry `xfail(strict=True)` naming it: #619 (9), #613 (1), #605 (2), #435 (1).

## Decisions

- Range IR's behaviour for a constant zero times NaN or Inf is kept (maintainer, 2026-12-10): NaN in looped code, as NumPy gives, and 0 in scalarized code, which folds known zeros as `docs/guide/sparse_matrices.md` documents. The question to the maintainer wrongly said Range IR was IEEE in both forms; the report corrects it.
- `lower_function` lives in `scaly.passes.range`; `scaly.passes.program.optimize_program` keeps only the C-preparation pipeline. Alternative: keep a `passes/lowering` facade.
- `tests/passes/lowering/` moved to `tests/passes/range/`; tests of deleted passes are deleted or re-observed through Range IR by the triage rules.
- Tests override budgets by patching `ScheduleTarget` with `functools.partial`, the only knob Range IR has (public budgets stay #492).
- The Program IR `RANGE` attribute is renamed `vector_width` along with the public option.
- A call reads a contiguous slice or reshape through a view, except when its source is written before the call's last read, or when the callee is scalar code whose copy `fold_reorders` folds into the callee instead. Alternative: always pass the view and drop the fold for slices.
- An output assembly with at most two cheap floating-point operations (the KKT assembly: a sign change and a diagonal addition) splits into at most one piece per four points; anything with more arithmetic keeps splitting per predicate (`_MAX_INDEXED_ARITHMETIC` and `max_pieces` in `rangeify.py`). A wider rule (6c557d0b) slowed the `npmpc` Hessian by 25 to 50%. Alternative: never split cheap assemblies, which loses the affine runs the demand tests pin.
- A vectorized map keeps a private copy of a caller input it reads instead of a view, so the C compiler can tell its reads from writes to caller storage (the view made `npmpc` slower).
- The race-car Jacobian stage gate compared Range IR with the legacy lowering; it now has a fixed ceiling, 493 operations per stage (the legacy 470 plus 5%). Range IR does 478.
- The big-picture review asked to escalate (stack size, `bufferize.py` doing mid-level optimization, revived density cutoffs, fitted assembly rules). The maintainer chose to merge, then shrink (2026-12-10): the cutover lands after the review fixes, and a follow-up sets a size and boundary target for `bufferize.py` and `passes/program`.
- The 10% and 5% density cutoffs in `rangeify.py` stay as a measured exception, recorded in the design note's *Zero fitted thresholds* item (maintainer, 2026-12-10).
- `_MAX_INDEXED_ARITHMETIC = 2` and the vector-map private copy stay, with their tests (maintainer, 2026-12-10).
- The chain benchmark's hint check now asserts that the `.scalar()` stage Hessian is straight-line code inside the stage loop (no loop or call in it), since Range IR inlines the per-stage procedure the old check looked for.

## Left out

- The historical `e7f80e1f` comparison: #481, after this merges (maintainer, scope comment on #562).
- 13 gaps marked `xfail(strict=True)` with their owner: #619 (9: mapped stages that pack their output in place, align shifted ranges, keep only surviving stage stores, share scalars across chained maps; chained map fusion and gather-consumer fusion, which #619 does not say yet), #605 (1: a repeated gather computed once per entry), no issue (2: a rolled store narrows to its known support, design note lines 245 to 248; the review showed #613 and #435 do not cover them), no issue (1: hoisting sees through nested pure callees; #605's examples do not cover it).
- `wide.c` stores its 40 by 40 constant matrix as two 1,600-entry `int64` index tables into seven values, one per orientation, because `symbolic.fold_table` always builds the palette: #623, which does not say so yet, narrows index tables and gates the palette; #89 shares constant tables.
- `wide.c` lost its SIMD loop to the four-row output batches in `schedule.py`. No issue.
- `vmap.c` and the *Sums of scattered pieces* gradient keep private buffers and an extra loop that main did not: #619, which does not say so yet.
- A size and boundary target for `bufferize.py` (1,692 lines) and `passes/program`, ordering #619, #605, #598 and #623 under it. No issue (maintainer, 2026-12-10).
- A cost rule measured on Range IR to replace the density cutoffs. No issue (maintainer, 2026-12-10).
- A cost-based output-assembly rule to replace `_MAX_INDEXED_ARITHMETIC`, and a decision on `restrict`-qualified kernel pointers to replace the vector-map private copy. No issue (maintainer, 2026-12-10).
- Chain and CUTEst generation is slower than on main (chain M = 9 19.2 s to 41.9 s): #598 (linear pass traversals) and #605.
- Chain M = 3, 5 and 9 (1.12, 1.05, 1.04) and Unbumpercars C = 32 (1.09) run slower than main: #611 and #619 for chain, #623 for Unbumpercars (`final/compare.md`).
- Unbumpercars C = 32 C source grows from 379 to 1,162 kB and its compile time triples (2.3 to 7.3 s): #623, which does not say so yet. Race-car compile time grows 1.9 to 2.7 times: #93, which does not say so yet.
- YAO solves 10% slower (26.2 to 28.9 ms) and its C compiles 1.67 times longer than on main. No issue.
- A solver call's support procedure routes the two discarded solver outputs into local scratch, and the caller fills the zero warm start with a loop instead of a constant table (`tests/baseline/c/solver.c`). No issue. It costs two doubles and a two-element loop. Fixing it needs output demand through solver calls, beyond the cutover.
- Two different scalar callees that read the same contiguous slice keep one copy of it, since `fold_reorders` folds only one of them. No issue. Rare, and it costs one copy.
- A gradient of overlapping slices still adds a floating-point zero (`prog.add(0, ...)` in *Sums of scattered pieces*, `docs/how_it_works/lowering.md`). No issue. Folding `0 + x` for floats changes `-0.0` results, so it needs a decision on signed zeros.
