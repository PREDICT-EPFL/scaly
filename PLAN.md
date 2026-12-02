# Plan for #71: vector lanes over loop nests and block callees inlined into their maps

Issue: https://github.com/PREDICT-EPFL/scaly/issues/71. Gates accepted 2026-12-01 (issue comment).
This branch, `ted/implement-issue-71`, holds the plan and the last part, which closes the issue.
Each earlier part lands from its own branch off `origin/main` in a pull request that says
`Part of #71`.

Snapshot-regenerating pull requests land in this order: #435, #375, #377, #427, then the parts
here. A part that regenerates the C snapshots stays in draft until every open one ahead of it has
merged. A part that changes the emitted vector code checks the nightly clang-18 job and #543
before it is marked ready.

## Parts

State: `todo`, `running`, `merged-here` (on this branch), `pr` (its own pull request), `landed`.

| Part | Examples served | Owns | Snapshots | State |
| --- | --- | --- | --- | --- |
| P1 Sign of a zero sum | *The sign of a zero sum is not specified* | `tests/passes/lowering/test_reduce.py` (one test), `internal/notes/compiler_run_2026_11_10/tensor_operations/checks.py`, `docs/how_it_works/lowering.md` (*Arithmetic semantics*) | byte-identical | todo (me) |
| P2 Loaded-bound reductions and float32 lanes | *Lanes on a reduction whose bounds are loaded* (loaded bounds, float32) | `passes/lowering/schedule.py`, loaded-bound guards in `passes/program/widen_ranges.py`, tests | regenerates | todo |
| P3 Nested lifetimes | *Temporaries inside a nest share storage by lifetime* | `passes/program/pack_workspace.py`, tests | regenerates | todo |
| P4 Carried loop body | *A carried loop is vectorized inside one trip only* | `passes/program/scalarize.py` policy for a carried body callee, `tests/passes/test_carried_ranges.py` | probably regenerates | todo |
| P5 Transposed operand by strides | *A transposed operand is read in place or copied by its strides* | `passes/lowering/contraction.py`, `passes/lowering/fusion.py` (transpose materialization only) | regenerates | todo |
| P6 Lanes over nests | *Strided slice copies and broadcasts become nests again*, *Derivative index maps stay affine*, seed-axis lanes | `passes/program/widen_ranges.py`, `passes/lowering/movement.py::_lower_slice`, `passes/lowering/elementwise.py`, `tests/passes/lowering/test_nest.py` | regenerates | todo, after P2 |
| P7 Block callees in maps, loop order | *A mapped matrix-vector product runs like a matrix product* | `passes/program/fuse_ranges.py`, `widen_ranges.py` interchange | regenerates | todo, after P6 |
| P8 Seed-support forward helpers | maintainer's 2026-12-01 hand-over from #427 | `plans.py::plan_seed_map`, `contraction.py::_lower_supported_matmul`, `reduce.py::_lower_supported_reduce` | regenerates | todo, after P5 and #427 merges |
| P9 Measurements | *The regressions C-79 left open*, *Alignment is measured before the ABI changes*, every timing gate | `internal/notes/issue71_<date>/` | none | todo, last |

P2 and P6 both edit `widen_ranges.py`, so P6 starts from a branch that has P2. P5 and P8 both
edit `contraction.py`, so P8 starts after P5. P8 also waits for #427, which reports the
unused-entry counts of the three helpers and edits `demand.py`, `gather.py` and `ctx.py::_narrows`.

## Probes on main (2026-12-02, `ted/implement-issue-71` at c51a57cc)

- `render_c_module(mapped_pipeline, lanes=4)`: eleven `double[128]` and one `double[512]`, as the issue says.
- The scan example: the 20-step range is a carried scalar loop, but the step callee `step_raw` is
  auto-scalarized into 64 straight-line statements, so the 64-entry body loop has no lanes.
- An elementwise float32 kernel already gets a float32 vector typedef. Float32 lanes on a reduction
  are untested.

## Decisions

- Failing tests are written by the part that implements them, as its first commit, and shown to
  fail on main in its report. Alternative: write every example's test on this branch before
  delegating, which would front-load eight areas of reading into one thread.
- The signed-zero guide line goes in *Arithmetic semantics* of `docs/how_it_works/lowering.md`,
  the page's list of differences from NumPy. Alternative: `docs/guide/functions.md` beside the
  reduction paragraph, which states behaviour rather than its differences from NumPy.

## Left out

None yet.

## Subagents

None running.
