# Plan: Range IR core (#558)

Issue: https://github.com/PREDICT-EPFL/scaly/issues/558. Design: `internal/notes/range_ir_2026_12_02/design.md`
Sections 2–5 and Decision 16. Branch `ted/build-range-ir`, worktree on la015.

## Parts

All parts are written by this thread: the modules share one node contract and one coordinate
convention, so splitting them across writers would split single functions.

| Part | Files | Examples | State |
| --- | --- | --- | --- |
| Vocabulary | `passes/range/ir.py` | all | todo |
| Index algebra | `passes/range/symbolic.py`, `passes/range/index_map.py` | 1, 2 | todo |
| Range propagation | `passes/range/rangeify.py` | 1, 2, 3 | todo |
| Bufferization and entry point | `passes/range/bufferize.py`, `passes/range/__init__.py` | all | todo |
| Test routing | `conftest.py` (`--range-ir`) | 4 | todo |
| Registration | `tests/test_import_layering.py`, `docs/dev/codebase.md` | 4 | todo |

## Decisions

- Coordinates are flat: `INDEX(source, position)` takes one flat integer position, as `VIEW` does.
  Alternative: one coordinate per axis, flattened in bufferization.
- No `valid` operand on `INDEX`; an absent entry is `SELECT(valid, INDEX(...), 0)` with clamped
  in-bounds positions, so every load is safe to hoist. Alternative: the design's `valid` operand.
- A buffer write is `STAGE(dest, position, value, *ranges)`, where `dest` is the `PARAM` or the
  previous `STAGE` writing the same buffer, so pieces of one kernel chain like memory versions.
- Domains: `Dense`, `Compressed`, `SparseSlot` now. `Mapped` and `Carried` arrive with the mapped
  and carried loops of #559 that create them.
- Test routing is a `--range-ir` pytest option that swaps the lowering codegen calls and turns
  the JIT index off; no source file outside `passes/range/` changes.

## Left out

(filled in as work proceeds)
