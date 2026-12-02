# Promote Range IR to a third IR dialect (#564)

Branch `ted/6865369e`, based on `origin/main` at `652752b3` (the Decision 16 revision).

## Parts

| Part | Examples | Files | Owner | State |
| --- | --- | --- | --- | --- |
| A. Move the vocabulary to `ir/range.py`, docs, layering table, `observe_range` hook | 1, 4 | `src/scaly/ir/range.py` (moved), `src/scaly/passes/range/{__init__,bufferize,rangeify,symbolic}.py`, `src/scaly/ir/{__init__,spec,types}.py` docstrings, `docs/dev/{codebase,conventions,contributing}.md`, `tests/test_import_layering.py`, `tests/test_import_boundaries.py` | this thread | done |
| B. `verify_range` and its wiring before `bufferize` | 2 | `src/scaly/ir/range_spec.py` (new), the `verify_range` call in `src/scaly/passes/range/__init__.py` | implementer `gpt-6.1-sol`, child thread "verify_range for the Range dialect", branch `ted/bdd51c3d` at `77f48658`, started 2026-12-02 | merged |
| C. `render_range_assembly` | 3 | `src/scaly/ir/text.py` | this thread | done |

Failing tests: `tests/ir/test_range_spec.py` (B), `tests/ir/test_text.py` (C),
`tests/test_import_layering.py` and `tests/test_import_boundaries.py` (A and B).

## Decisions

- Stages stay a sequence of `RangeNode`s; no `RangeGraph` container until #559 needs callees.
  Alternative: a `RangeGraph` now, which nothing would use yet.
- Phase checks take an optional `spec` argument, as `verify_program` does. Alternative: a `phase`
  string, which would need a table of phases nothing defines yet.
- `lower_function_range` gains a keyword `observe_range(phase, stages)`, mirroring `observe` and
  `observe_expr`. The printer tests capture the stages through it, and #559–#561 will report their
  passes through it. Alternative: tests repeat the setup `lower_function_range` does before
  `rangeify`.
- `verify_range` runs every node rule over all nodes first, then requires every root to be a
  `STAGE`, then checks range scoping. Node rules run before scoping so that a node that is
  malformed is reported as such and not as a scoping failure.
- A `STAGE` may not write an `input` parameter (rule `stage-operands`).
- `render_range_assembly(stages, *, name=None)`: input and output `PARAM`s form the header, inputs
  first; private `PARAM`s, tables, ranges, `REDUCE`s and `STAGE`s get a line each, and so does a
  scalar node read by two or more nodes; other scalars print inline. Ranges are numbered `%rK`,
  tables `%kK` and other bound values `%K` in order of first appearance, never by `id`.

## Left out

- `scaly.viz` recording and graph JSON for Range IR, `scaly/__init__.py` exports and
  `docs/how_it_works/`: out of scope by the issue (#562).
