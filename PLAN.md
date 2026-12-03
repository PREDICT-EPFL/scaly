# Plan for #559: control flow, sparse contractions, periodic maps and stage removal in Range IR

Goal: every `ExprOp` lowers through Range IR at `vector_width=1`, so `pytest --range-ir` passes the
whole suite, with the default lowering and the C snapshots untouched.

## Starting point (main `42116c1b`)

`uv run pytest --range-ir -n 12 tests`: 4,391 passed, 1,202 skipped, 23 failed.

| Skips | Reason |
| ---: | --- |
| 1,039 | calls to other functions (any callee: `CALL`, `LOOP`, `COND`, `EXTERN`) |
| 96 | a product with a sparse operand |
| 36 | `PRINT` |
| 15 | a scatter at runtime indices |
| 16 | environment (toolchain extra, qemu, acados, Windows) |

The 23 failures: 12 JIT index tests (the harness turned the index off; fixed in `conftest.py`), 5 C
snapshots, and 6 tests that pin default-lowering behaviour Range IR gains later (scalarization,
vectorized stores, workspace spilling, pass names). See part H.

## Parts

| Part | Examples | Owns | State |
| --- | --- | --- | --- |
| A. Calls, maps, conditionals, prints | 4 (dialect: `mapped<`, `range.call`), 1,075 suite skips | `passes/range/__init__.py`, call rules in `rangeify.py`, `bufferize.py`, `ir/range.py`, `ir/range_spec.py`, `ir/text.py` | implemented and checked on `part-a-control-flow`; integration remains |
| B. Carried loops | 3, 4 (`range.carried_loop`, `carried<`) | same files as A, implemented together | implemented with A |
| C. Sparse contractions and runtime scatters | 1, 4 (`range.sparse_contract`, `range.scatter_add`), 111 suite skips | new `passes/range/contract.py`, `_matmul`/`_scatter` in `rangeify.py`, their lowering in `bufferize.py`, `ir/expr.py` `matmul`, `ad/` rules for batched sparse products, `ir/range*.py`, `ir/text.py` | after D |
| D. Static index maps | 2 | `passes/range/index_map.py`, `_Rangeify.split`, `_from_box`, `tabulate` in `rangeify.py`, `passes/range/symbolic.py` | to start |
| E. Cost-based `remove_stage` | 4 (Fatrop fusion, guarded predicates, `remove_stage` phase) | new `passes/range/remove_stage.py`, its wiring in `passes/range/__init__.py` | after A and B; Fatrop tests written when it starts |
| H. Harness and parity (this thread) | 4 (suite parity, snapshots) | `conftest.py`, markers on default-only tests | in progress |

Failing tests committed for the examples: `tests/passes/range/test_contract.py` (1),
`test_index_map.py` (2), `test_carried.py` (3), `test_dialect.py` (4, op and domain coverage and the
two verified phases). `tests/passes/range/counting.py` counts the floating-point operations a
lowered program runs.

## Decisions

- Part A keeps plain calls as shared procedures and rangeifies mapped and carried bodies recursively.
  Conditional branches are nested graphs too, emitted only under their selected branch.
  Alternatives: inline plain calls too, or keep loop bodies and conditional branches behind procedures.
- Nested graphs use canonical storage internally; declared sparse layouts are converted at the enclosing
  procedure or plain-call boundary. Condition-side invariants remain in the loop. Carry reuse remains
  for [#561](https://github.com/PREDICT-EPFL/scaly/issues/561), with explicit hints validated now.
- Promoted subtractions use ordered `REDUCE(kind="sub")`, initialized from the carry. Runtime trip
  counts are integer dependencies of the reduction range. This preserves sequential rounding without
  constructing a separate final addition to the initial carry.
- Part A phases: add vocabulary and recursive verification; lower calls, branches and prints;
  lower mapped and carried graphs with invariants and ordered carry reductions; run the part's
  checks and both suites, then commit the assigned files. Parts C and D remain independent.

- The explicit `range_ir` fixture fails on `Unsupported` instead of skipping, so the example tests
  fail rather than skip; `--range-ir` still skips until the last part lands. Alternative: skip in
  both, which hides the failing examples.
- Range IR builds get their own JIT index key (`<key>-range`) instead of no index, so the JIT index
  tests run under `--range-ir`. Alternative: keep the index off and skip those tests.
- "No source growth" in example 2 compares the Range IR C source of each assembly with the default
  lowering's at `lanes=1`.

## Left out

- Part A leaves condition-side invariant hoisting and physical carry buffer reuse for later.
- Part A exposes default-lowering structural assertions and known-zero arithmetic checks that calls
  previously skipped. The enclosing task must classify them alongside parts C, D and E.
- Adding `RangeOp.CALL` exposes a `ty` narrowing error in `symbolic.py`'s `_COMPARE[op]` lookup.
  Part D owns that file; use `ProgramOp(op)` as the lookup key at integration.
