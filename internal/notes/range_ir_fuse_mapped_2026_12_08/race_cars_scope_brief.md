# Brief: does race_cars N = 400 belong in #595?

For the big-picture reviewer. One decision, asked by the maintainer before the full review.

## The decision

Issue #595 ("Fuse mapped-stage packed outputs in Range IR to eliminate dense directional-derivative
slabs") pins: "`chain` M=3, 5, 9 and `race_cars` N=400 have 0 B caller workspace (passing the #562
zero-dense-buffer gate)". Pull request #617 implements the fusion the issue describes. It reaches
0 B on every `chain` cell and removes `chain_jac`'s stack slab, but `race_cars` N = 400 keeps about
269 KB of caller workspace (307 KB on main).

The implementing thread's diagnosis, posted on #595: what remains on `race_cars` N = 400 is not a
mapped result packed stage by stage, so fusing a mapped call's consumers into its loop cannot reach
it. The default lowering reaches 0 B on that cell by peeling stages 0, 1 and 400 and recomputing
the neighbouring stage's work inside a 4-lane loop over stages 2..399; Range IR would need that
restructuring plus passing call arguments as views or tables instead of copies.

Choose one:

1. Drop `race_cars` N = 400 from #595's 0 B item, and name the owner of that work (an open issue
   whose goal covers it, an issue that does not say so yet, or a new issue).
2. Keep it in #595, which then grows to include the restructuring above.

The maintainer leans towards dropping it. Give your recommendation, its main risks, and the owner.

## Entry points

- Issue #595, its comments (the diagnosis is the second-to-last comment), and its milestone.
- Pull request #617, branch `ted/range-fuse-mapped-packed`; `git diff origin/main...HEAD` in this
  checkout. Its measurement comments list the caller workspace and C size per cell.
- Design: `internal/notes/range_ir_next_steps_2026_12_06/README.md` (sections "Verified root causes
  behind the cutover blockers and solver gaps" and "Handwritten C North Stars"), and
  `internal/notes/core_compiler_roadmap.md`.
- The default lowering's mapped groups: `src/scaly/passes/lowering/calls.py` (`_lower_map_group`).
- To see the buffers yourself, lower the cell through Range IR at 4 lanes (about a second):
  `uv run python -c` with `conftest._route_range_ir(pytest.MonkeyPatch(), "4")`, then
  `benchmarks.harness.sweep._descriptor_kernel(_race_car_nlp(EpisodeConfig(horizon=400)), "hess")`
  from `benchmarks.problems.race_cars.closed_loop`, and
  `scaly.codegen.aot.render_c_module(kernel, header_name="k.h", source_name="k.c", lanes=4)`;
  `.workspace_size` and `.source` give the workspace and the C. Without the routing call you get
  the default lowering.

Check the diagnosis against the emitted C and the tracker yourself rather than taking it from this
brief. Query the tracker for the open and recently closed issues in #595's milestone and any issue
that already covers stage peeling, neighbour-stage recomputation, or call arguments passed as views
in Range IR.

## Scope

Do not edit files. Do not comment on the pull request or the issue. Do not run benchmarks or the
test suite: another thread is measuring on this machine under `~/.scaly-measuring`; lowering one
function as above is fine. Return the recommendation, the owner, at most five supporting findings
each backed by code, emitted C or tracker evidence, and the risks of the option you reject.
