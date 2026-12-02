# Plan: Range IR core (#558)

Issue: https://github.com/PREDICT-EPFL/scaly/issues/558. Design: `internal/notes/range_ir_2026_12_02/design.md`
Sections 2–5 and Decision 16. Branch `ted/build-range-ir`, worktree on la015.

## Parts

All parts are written by this thread: the modules share one node contract and one coordinate
convention, so splitting them across writers would split single functions.

| Part | Files | Examples | State |
| --- | --- | --- | --- |
| Vocabulary | `passes/range/ir.py` | all | done |
| Index algebra | `passes/range/symbolic.py`, `passes/range/index_map.py` | 1, 2 | done |
| Range propagation | `passes/range/rangeify.py` | 1, 2, 3 | done |
| Bufferization and entry point | `passes/range/bufferize.py`, `passes/range/__init__.py` | all | done |
| Test routing | `conftest.py` (`--range-ir`) | 4 | done |
| Registration | `tests/test_import_layering.py`, `docs/dev/codebase.md` | 4 | done |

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
  the JIT index off; no source file outside `passes/range/` changes. CI's lint job runs the
  lowering, Range IR and sparse boundary tests with it.
- A movement op or static gather asked at several coordinates is planned once per request instead
  of staged (design 5.2: movement allocates no buffer). Alternative: stage on disagreement, then
  let #559's `remove_stage` inline views.
- `CONCAT`/`STACK` read only the parts the coordinate's bounds can reach.
- A stage's loop is split where its index atoms (table reads, `/`, `%`, comparisons of that loop
  alone) change affine run, when the pieces average at least 4 points. This is the demanded-box
  part of the design's piecewise-affine maps; periodic maps stay with #559.
- A sum of static add-scatters onto zeros pulls back as one scatter of all their sources (one
  compressed fan-in), when each later scatter lands at most one source per entry, so the
  additions keep their order and grouping. With a select-of-loads rule
  (`SELECT(c, b[p], b[q]) -> b[SELECT(c, p, q)]`) the M = 9 Hessian reads `h[k[r]]` through two
  tables. Alternative: one pullback per scatter, which emitted 18 tables of 252 entries.
- Where a scatter's places repeat, a lone source still adds into the zero it lands on
  (`0.0 + v`); with unique places it is stored as is. Both match NumPy and the default lowering's
  sign of zero, which `test_a_narrowed_scatter_keeps_the_sign_of_zero` and
  `test_scatter_accumulates_in_index_order` pin. Alternative: never add, as decision 13 allows.
- The simplifier rewrites with `revisit=True`, so the children a rule builds are simplified too.
- Range ids are numbered per lowering (`_Rangeify.range`), not by a module counter.
- `vector_width` is accepted and threaded from `lanes`; every width emits scalar loops until #560.
- "One fewer index table" in `csr_to_csc`: the default lowering's first program has two
  (`k0`, `k2`), Range IR's has one, the composed CSR-to-CSC order.

## Left out

- Exact demand for staged values (design 5.3): a staged value covers its whole domain. Waits on
  #559's cost-based `remove_stage`, which decides what stays staged.
- Vectorized emission at `vector_width > 1`: #560.
