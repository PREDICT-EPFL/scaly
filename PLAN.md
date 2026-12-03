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

The 23 failures were all tests that pin the default lowering's output or share artifacts with a
default build: 9 JIT index tests (the harness turned the index off; fixed in `conftest.py`), 3 cache
tests whose child process builds the default way, 5 C snapshots, and 6 tests of behaviour Range IR
gains later (scalarization and known-zero folding #560, workspace spilling #561, pass names #562).
These now carry `@pytest.mark.default_lowering(reason)`, which `--range-ir` skips with the reason.

## Parts

| Part | Examples | Owns | State |
| --- | --- | --- | --- |
| A. Calls, maps, conditionals, prints, carried loops | 3, 4 (dialect: `mapped<`, `carried<`, `range.call`, `range.carried_loop`), 1,075 suite skips | `passes/range/__init__.py`, control-flow rules in `rangeify.py`, `bufferize.py`, `ir/range.py`, `ir/range_spec.py`, `ir/text.py` | merged (`32c7616d`) |
| C. Sparse contractions and runtime scatters | 1, 4 (`range.sparse_contract`, `range.scatter_add`), 111 suite skips | new `passes/range/contract.py`, `_matmul`/`_scatter` in `rangeify.py`, their lowering in `bufferize.py`, `ir/expr.py` `matmul`, `ad/` rules for batched sparse products, `ir/range*.py`, `ir/text.py` | merged (`5bd87424`); notes in `internal/notes/range_ir_sparse_contract_2026_12_03/` |
| D. Static index maps | 2 | `passes/range/index_map.py`, `_Rangeify.split`, `_from_box`, `tabulate`, `_box_position` in `rangeify.py`, `passes/range/symbolic.py` | merged (`a462a4c1`); notes in `internal/notes/range_ir_index_maps_2026_12_03/` |
| D2. Index maps after the control-flow merge | 2, suite parity | as D | merged (`b4222f3f`); status in `internal/notes/range_ir_index_maps_2026_12_03/d2_status.md` |
| E. Cost-based `remove_stage` | 4 (Fatrop fusion, guarded predicates, `remove_stage` phase) | new `passes/range/remove_stage.py`, its wiring in `passes/range/__init__.py` | merged (`a56f9186`); finished in this thread after the delegate's provider stream closed three times |
| F. No runtime 64-bit division in index arithmetic | 4 (suite parity: `test_cortex_m_float32_solve_links_no_double_precision_helper[*-sparse *]`) | `_gather` in `rangeify.py` | merged (`a2686f6f`): promised gathers are clamped like fill gathers, so decodes have bounds |
| H. Harness and parity (this thread) | 4 (suite parity, snapshots) | `conftest.py`, markers on default-only tests | markers done (`83e097e3` adds 20 more after part A); `split` no longer substitutes into nested stages (`925e62a6`); at the end, drop the `Unsupported` skip from `--range-ir` |

Failing tests committed for the examples: `tests/passes/range/test_contract.py` (1),
`test_index_map.py` (2), `test_carried.py` (3), `test_dialect.py` (4, op and domain coverage and the
two verified phases). `tests/passes/range/counting.py` counts the floating-point operations a
lowered program runs.

## Decisions

- Plain calls stay shared procedures behind `CALL`; mapped bodies, carried bodies and conditional
  branches are nested Range graphs (`RangeGraph`) inside a `CALL`/`CARRIED_LOOP` boundary, and a
  branch runs only when selected. The design has a mapped call's `Mapped` range propagate into the
  callee's graph, fusing it with the caller; that fusion is left to #560's scheduler, which needs it
  for vectorizing mapped axes. Alternatives: inline plain calls too, or keep every body a procedure.
- Nested graphs use canonical sparse storage; declared layouts convert at procedure and call
  boundaries. Condition-side invariants stay in the loop (left free by the issue).
- A promoted running difference is an ordered `REDUCE(kind="sub")` started from the carry, so its
  rounding matches the sequential loop.
- The explicit `range_ir` fixture fails on `Unsupported` instead of skipping, so the example tests
  fail rather than skip; `--range-ir` still skips until the last part lands. Alternative: skip in
  both, which hides the failing examples.
- Range IR builds get their own JIT index key (`<key>-range`) instead of no index, so the JIT index
  tests run under `--range-ir`. Alternative: keep the index off and skip those tests.
- Tests that pin default-lowering output carry `default_lowering(reason)` naming the issue that
  brings the behaviour to Range IR, and `--range-ir` skips them. Alternative: route them anyway and
  accept failures, which leaves "the suite passes" unmeasurable until #562.
- A multi-axis pointwise value is staged over its whole domain rather than its exact demand, so
  `remove_stage` can substitute it at its reads (part D2; it stops the vmapped MLP Hessian's source
  from growing with the horizon). Alternative: exact demand with flat index maps, which `remove_stage`
  cannot invert.
- The new Pin of 2026-12-03 (a chain reading each value twice lowers in linear time) holds because
  `remove_stage` keeps a value read twice staged when its body is expensive.
  `test_a_chain_reading_each_value_twice_lowers_in_linear_time` counts the nodes `name_products`
  walks (a shared subtree once per occurrence) instead of timing the lowering, which failed under a
  loaded machine: 14,015 at depth 2,000 against 1,415 at depth 200, while the default lowering doubles
  per level (458,760 at depth 16).
- "No source growth" in example 2 compares the Range IR C source of each assembly with the default
  lowering's at `lanes=1`.

## Left out

- A mapped call's callee is not specialized to the known zeros of its arguments, so
  `test_mapped_partly_zero_tangents_match_numpy_and_skip_zero_pairs` runs 240 products where the
  default lowering runs 60. Plain calls stay shared procedures (decision above); known-zero folding
  across calls goes to #560 with the rest of known-zero folding, and the test is marked.
- `test_stage_code_is_the_same_at_every_horizon` counts named `ms_*_stage` procedures; Range IR
  writes carried bodies inline (decision above), so it is marked for #562 to revisit. Its check that
  both horizons define the same code passes.
- Condition-side invariant hoisting and physical reuse of carry buffers (part A) go to #561.
