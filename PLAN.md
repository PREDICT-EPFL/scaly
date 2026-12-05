# #561 Range IR destination passing, in-place reuse and chunk-scoped lifetimes

Goal: Range IR bufferization writes results straight into their destinations, updates carries,
scatter targets and sparse layouts in place, drops dead zero fills and identity reorders, and packs
chunk-scoped vector temporaries, with the default lowering and the 11 C snapshots byte-identical.

Starting point (measured on `e3948e92`, `--range-ir`): `vmap` without `.ravel()` keeps a `s0[32]`
staging buffer and a copy loop; `bufferize.loop()` gives every carry two ping-pong slots and copies
the whole carry three times per step even when `in_place` is proved; `index_add` in fill mode cannot
be proved in place. The fast `piqp_sparse` integration tests pass under `--range-ir`.

## Parts

| Part | Examples | Owns | Writer | State |
| --- | --- | --- | --- | --- |
| A. `fold_reorders` C-prep pass | issue text (lets #562 delete `scalarize.py`) | new `passes/program/fold_reorders.py`, its test, `passes/program/scalarize.py` (removal of `_fold_reorders` and helpers only), the import in `passes/range/__init__.py`, `tests/test_import_layering.py` | implementer | not started |
| B. Chunk-scoped lifetimes, interleaved-lane zeroing | 4 | `passes/program/pack_workspace.py`, `tests/codegen/test_vectors.py`, `codegen/c.py` if needed; in `bufferize.py` only `vector()` and the `zero_fill` lines of `compound()` | implementer | not started |
| C. Destination passing, in-place carries and scatter targets, fill-mode proofs | 1, 3 | `passes/range/bufferize.py` (all but Part B's lines), `passes/range/rangeify.py` (loop control), `passes/lowering/in_place.py`, `ir/{range,range_spec,text}.py`, `tests/passes/range/test_bufferize.py` | me | in progress |
| D. YAO / CVXQP1_M copy storm | 2 | follows C in the same files; sparse carries, dead zero fills, identity layout reorders, `cond` passthrough; `internal/notes/range_ir_copies_2026_12/` | implementer, after C merges | not started |

Failing tests on the branch: `tests/passes/range/test_bufferize.py` (Examples 1 and 3).

## Decisions

- Destination passing treats a function's inputs and outputs as distinct buffers, as Range IR's
  existing whole-output forwarding and the default lowering's `.ravel()` path already do. The
  aliased input/output harvested test checks the case where a mapped stage reads its input slice
  before writing its output slice. Alternative: stage whenever the producer reads a function input,
  which would keep Example 1's staging buffer.
- Range IR updates every carry `carry_reuse` proves in place, not only the ones `in_place=` names,
  as the default lowering does; `in_place=` only adds the error when the proof fails.
- One bufferize rule serves Examples 1–3: a private buffer whose only reader copies it into a
  contiguous destination view is bound to that view, and a store that copies a buffer onto itself
  is skipped.
- Under Range IR loop bodies are inlined, so two in-place scans of one body emit no helper
  procedure at all; the Example 3 test asserts at most one.
- Part B ports the six harvested lifetime tests itself (they build programs with `widen_ranges`,
  which #562 deletes) and shows them failing before its change.

## Left out

(none yet)
