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
- A stage's loop is split where its index atoms (table reads, `/`, `%` of that loop alone) change
  affine run and its comparisons change value, when the pieces average at least 4 points; a piece
  of one point is emitted without a loop. This is the demanded-box part of the design's
  piecewise-affine maps; periodic maps stay with #559.
- A value read at several coordinates is staged only at the entries its readers read (design
  5.3), when those are known statically and are not all of them: a dense range over the sorted
  positions, read back through their rank. Otherwise it is staged over its whole domain.
- `REDUCE` carries a start value, so a scatter adds its sources into a non-zero base one by one in
  index order, as NumPy does. Alternative: sum the sources, then add the base.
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
- Float tables are never folded to one constant by their bounds, which compare `-0.0` equal to `0.0`.

## Needs the maintainer

- "One fewer index table" in `csr_to_csc` cannot be met as written: the default lowering's program
  has one index table (`k2`; `k0` is the scalar 2.0), and so does Range IR's, the composed
  CSR-to-CSC order. Proposed wording: "no more index tables than main; none when input and output
  share the stored order". The pull request stays in draft until this is settled.

## Left out

- Vectorized emission at `vector_width > 1`: #560.
- Hoisting loop-invariant work out of inner loops (for example a table read that depends only on
  an outer range): #560's scheduler orders and places loops.
- Push-style emission for a static scatter that is read densely (one pass over the sources instead
  of a fan-in table per target): a follow-up; pullback is what the issue asks for.
- The entry point imports `_function_names` and `_normalize_function` from the frozen
  `passes/lowering/ctx.py`; #562 deletes that module and moves them.
- Small costs noted in review: `split` re-simplifies each piece, the scatter-sum fan-in recognises
  only left-nested sums and walks them twice, and the 4-point threshold splits a loop entirely or
  not at all.
