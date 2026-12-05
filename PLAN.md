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
| A. `fold_reorders` C-prep pass | issue text (lets #562 delete `scalarize.py`) | new `passes/program/fold_reorders.py`, its test, `passes/program/scalarize.py` (removal of `_fold_reorders` and helpers only), the import in `passes/range/__init__.py`, `tests/test_import_layering.py` | implementer, [thread](t3-thread://v2/7075bcae-2339-46b8-a255-d2b542f6a20d/thread:delegated-task:command%3Amcp%3A9d78ec3e-74c2-47ac-9178-1b1645b7418b%3Adelegate-task%3Ac05c1a65-6eca-4e10-b81e-a532cf85926b), started 2026-12-05 from `6ca59cc1` | merged (`3a49c0d5`); budget and C snapshots unchanged |
| B. Chunk-scoped lifetimes, interleaved-lane zeroing | 4 | `passes/program/pack_workspace.py`, `tests/codegen/test_vectors.py`, `codegen/c.py` if needed; in `bufferize.py` only `vector()` and the `zero_fill` lines of `compound()` | implementer, [thread](t3-thread://v2/7075bcae-2339-46b8-a255-d2b542f6a20d/thread:delegated-task:command%3Amcp%3A9d78ec3e-74c2-47ac-9178-1b1645b7418b%3Adelegate-task%3Ac2f807fe-5de4-4158-818a-6c111965957a), started 2026-12-05 from `6ca59cc1` | merged (`f67982a1`, `dad7b8eb`); its zeroing regression now scales the scatter so the result stays in lane scratch |
| C. Destination passing, in-place carries and scatter targets, fill-mode proofs | 1, 3 | `passes/range/bufferize.py` (all but Part B's lines), `passes/range/rangeify.py` (loop control), `passes/lowering/in_place.py`, `ir/{range,range_spec,text}.py`, `tests/passes/range/test_bufferize.py` | me | Examples 1 and 3 pass (`7fa3f20f`, `a2c8f506`); static-scatter carries keep their own slot; full suite passes with and without `--range-ir` |
| D. YAO / CVXQP1_M copy storm | 2 | follows C in the same files; sparse carries, dead zero fills, identity layout reorders, `cond` passthrough; `internal/notes/range_ir_copies_2026_12/` | implementer, [thread](t3-thread://v2/7075bcae-2339-46b8-a255-d2b542f6a20d/thread:delegated-task:command%3Amcp%3A9d78ec3e-74c2-47ac-9178-1b1645b7418b%3Adelegate-task%3A410add5f-a053-40ae-bfa9-b74aaed020f7), started 2026-12-05 from `4a7758a3` | merged (`73be9c8c`); YAO meets every pin; the merged branch reproduces its counts (YAO 3.28M memory-routine instructions vs PIQP 3.75M; CVXQP1_M 7.42M vs 0.57M) |
| E. Dead factor fill on CVXQP1_M | 2 (CVXQP1_M) | `_dead_fills` and the fill lines of `loop()` in `passes/range/bufferize.py`, `tests/passes/range/test_bufferize.py`, `internal/notes/range_ir_copies_2026_12/` | implementer, [thread](t3-thread://v2/7075bcae-2339-46b8-a255-d2b542f6a20d/thread:delegated-task:command%3Amcp%3A9446bf3a-35f3-48b0-bc93-eb051ec84b5c%3Adelegate-task%3A3bcf36f1-36c5-46f8-ab7d-8780ca59c5c0), started 2026-12-05 from `019643f5` | merged (`5d56a5e1`), removed in F by the maintainer's decision (2026-12-05) |
| F. One buffer-sharing check in bufferize; remove `_overwritten_fills` | 1, 2 (YAO), 3, 4 | `passes/range/bufferize.py` (sharing rules, `loop()`, `compound()`, `control()`), `passes/range/rangeify.py` (`control()` loop proof, `_scatter`), `passes/range/symbolic.py` (`evaluate_integer`), `tests/passes/range/test_bufferize.py`, `internal/notes/range_ir_copies_2026_12/` | implementer, [thread](t3-thread://v2/7075bcae-2339-46b8-a255-d2b542f6a20d/thread:delegated-task:command%3Amcp%3Aca205420-e4b4-463b-9c1f-16ac5f974fa7%3Adelegate-task%3Aed2ed987-7fab-46a8-a2e8-c29af33feff6), started 2026-12-05 from `e49b787a` | merged (`2ab064b9`); Fable's spread/add_g and sol's scatter reproductions pass; YAO 9.77M memory-routine instructions per solve (374.3M total), CVXQP1_M 7.43M (726.9M total); both full suites pass, snapshots unchanged |

Tests: `tests/passes/range/test_bufferize.py` (Examples 1 and 3, passing), the six ported lifetime tests and the zeroing regression in `tests/codegen/test_vectors.py` (Example 4, passing). Example 2: `tests/passes/range/test_bufferize.py` sparse tests and `internal/notes/range_ir_copies_2026_12/` (both problems meet the pin). Neural MPC counts: `internal/notes/range_ir_lifetimes_2026_12/` (Range IR beats every cell counting all procedures).

Finishing: no rebase needed (`origin/main` unchanged); tests pruned (`72e5361e`); full suites and
`wt hook pre-merge --yes` passed at `c73897da`. Review at `c73897da`:

- gemini-4-neon (big picture): **escalate**. `_overwritten_fills` is a Program IR interpreter with
  budgets sized to CVXQP1_M that buys 1% of its instructions to meet the memset pin; the fill comes
  from `linalg/sparse.py`'s zero initial value. The middle end is about 6,700 lines against the
  design's 2,800–3,200, and `bufferize.py` stacks six order-dependent sharing rules.
- gpt-6.2-sol (bugs, retry after a provider filter stopped the first run): three wrong results from
  scatters reading a carry version that shares their buffer; fixed in `fd7b0182`, `d9aa223a`,
  confirmed by its delta check. `fcfcadb7` lowers static scatters of proved chains in place.
- claude-fable-5-2 (taste): changes needed. Finding 2 is still open at `fcfcadb7`: a value gathered
  from the carry before an inner in-place loop is re-read after it
  (`spread`/`add_g`, outputs `[4, 16, 28, 12]` instead of `[2, 8, 14, 12]`). Its findings 4–7 (tests
  for the constant-table fix and for the guards of `run()` and `_overwritten_fills`) are not done.

**Decided by the maintainer (2026-12-05):** decide carry sharing in bufferize on the final graph (Part F); drop `_overwritten_fills` and relax Example 2's CVXQP1_M memset clause; consolidate bufferize's sharing rules here and record the size target on #562. Background: The shared proof (`carry_chains`) assumes readers of an old carry
value are stored before the update, as the default lowering does. Range IR fuses readers into their
uses, and the passes after rangeify (`inline_stores`, `schedule`, `expand_unroll`) forward reads
through stores and evaluate small bodies symbolically, so a reader can move after a write even when
rangeify stores it first. The local branch `ted/561-pinned-readers-wip` (`0f471939`) stores and
orders such readers; it fixes Fable's three reproductions but `expand_unroll` then rewrites
`test_deferred_reads_keep_the_value_before_an_indexed_write[carry]` into reads after writes. The
sound place for the decision is bufferize, on the final graph's emission order.

## Decisions

- Destination passing treats a function's inputs and outputs as distinct buffers, as Range IR's
  existing whole-output forwarding and the default lowering's `.ravel()` path already do. The
  aliased input/output harvested test checks the case where a mapped stage reads its input slice
  before writing its output slice. Alternative: stage whenever the producer reads a function input,
  which would keep Example 1's staging buffer.
- Range IR updates every carry `carry_reuse` proves in place, not only the ones `in_place=` names,
  as the default lowering does; `in_place=` only adds the error when the proof fails. A scatter in
  a proved chain lowers as an in-place runtime scatter even when its indices are static. Range IR
  evaluates a scatter's indices and values inside its write loop, after the chain's earlier
  writes, so a carry keeps its own slots when one of its scatters reads any version of the carry
  other than its own base, or reads its base in more than one update. `in_place=` then still
  lowers without error, as in the default lowering, but copies the carry each step. Alternative:
  raise for `in_place=` there, which the default lowering accepts.
- One bufferize rule serves Examples 1–3: a private buffer copied into a contiguous piece of an
  output that no other store of that output overlaps (checked with symbolic bounds) is bound to
  that piece; a private initial value read only by its in-place loop is bound to the loop's
  result; an in-place scatter's base copy is bound to the base; and a store or copy of a buffer
  onto itself is skipped.
- Under Range IR loop bodies are inlined, so two in-place scans of one body emit no helper
  procedure at all; the Example 3 test asserts none and checks both scans against NumPy.
- A `fill`-mode runtime scatter writes an out-of-range update at position -1, which bufferization
  guards with `0 <= position`, instead of keeping a spare slot past the end of the buffer, so the
  update can run in the carry's own buffer. Alternative: keep the spare slot outside in-place chains.
- `carry_chains` (in `passes/lowering/in_place.py`) returns why each carry is not proved, and its
  `fill` flag admits fill-mode scatters only for Range IR, so the default lowering is unchanged.
  #562 moves this proof when it deletes `passes/lowering/`.
- Part B ports the six harvested lifetime tests itself (they build programs with `widen_ranges`,
  which #562 deletes) and shows them failing before its change.

- **Part F design.** Bufferize decides every buffer share with one rule, on the graph it emits:
  *a read of a buffer version runs before any later write to the storage that version lives in.*
  A version is a buffer node (a `PARAM`, or the `STORE`, `SCATTER_ADD` or loop/call result that
  produces it); sharing puts several roots in one storage. In the emission order, a read of
  version X is stale when a write into X's storage that does not produce X is emitted between X's
  creation and the read. A statement may read the version it overwrites only per element: a single
  write, or every read of that version at the same position expression as the write. Each share
  that the rules propose (output piece, loop carry slot, in-place scatter base, taken initial
  value, cond passthrough, borrowed identity copy, private scatter base) is accepted only if its
  storage stays valid; a rejected share falls back to its own buffer or ping-pong slots. A loop's
  carry share is checked against its body graph, with the body's own shares inside it. The
  rangeify proof (`carry_chains`) only marks candidates (`in_place` on loops and scatters); the
  read filter in `rangeify.control()`, `_pinned`-style staging, `_mutations`, `_last_reads` and
  the special cases they guard go. Alternatives: keep the rangeify proof and teach every later
  pass to keep stored readers (the WIP branch), which binds future passes to it.

## Left out

- The sparse factor's double permutation on CVXQP1_M (about 16 million indexed-copy instructions
  per solve: the triangular solves gather column-order `Lx` into their own order on every call, and
  the factorization permutes it again on exit). It lives in `linalg/sparse.py`'s factor layouts,
  outside bufferization, and Example 2 pins only memory routines. Owner: no issue.
- Generation time of CVXQP1_M under Range IR (263–798 s for the solve, under varying load). It
  varied with machine load between builds that emitted byte-identical C, and was already 392 s
  before the fill proof; this change does not target it. Owner:
  #562, which does not say so yet.
- Example 2's dead-fill clauses, relaxed by the maintainer for both problems: the factor's zero
  fills stay until the factorization can start without one. Measured with the proof disabled at
  `f00f9bb4`: YAO 9.79M memory-routine instructions per solve (PIQP 3.75M; 3.28M with the proof),
  376.6M total (369.8M with it), 57 iterations; CVXQP1_M 7.42M (PIQP 0.57M). Owner: no issue (an uninitialized carry initial value or a fill-free factor
  formulation in `linalg/sparse.py`); file at merge.
