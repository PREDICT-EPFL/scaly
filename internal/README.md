# Internal notes

Material kept in the repository but deliberately **not** published to the documentation site.
Zensical builds everything under `docs/`, so anything that should stay unpublished lives here
instead.

- [GitHub Issues](https://github.com/PREDICT-EPFL/scaly/issues) is the single actionable list.
  [Tracking work](../docs/dev/issue_tracking.md) defines the contributor and agent workflow.
- [`notes/`](notes/) holds maintained design and process documents, minimal compiler-bug
  reproducers cited by production code, and study summaries or reusable scripts still referenced by
  open issues. Raw benchmark dumps, emitted C snapshots, and one-off PR review artifacts stay out
  of `internal/notes/` in gitignored storage (`benchmarks/results/` or `internal/scratch/`).

References to retired tasks that were completed before the GitHub import remain historical
identifiers. They have no new issue number; find their original descriptions in git history.
Devrush's identifiers belong to its separate frozen backlog and must never be mapped to main's issues.

For how scaly works now, see [`docs/how_it_works/architecture.md`](../docs/how_it_works/architecture.md) and [`docs/dev/codebase.md`](../docs/dev/codebase.md).

## What is in `notes/`

| Note | What it records |
| --- | --- |
| `core_compiler_roadmap.md` | compiler decisions, release scope, and implementation order, linked to GitHub issues |
| `agent_workflow.md` | how maintainers plan, dispatch, and review agent-assisted work |
| `refactorings.md` | open refactorings decided on but not yet carried out |
| `benchmark_protocol.md` | benchmark measurement protocol and the reasoning behind each rule |
| `benchmark_comparison_history.md` | cross-study benchmark comparisons moved out of published docs |
| `benchmark-buildout.md` | frozen record of how the benchmark suite was built (cited by `unbumpercars`) |
| `compiler_maintenance_context.md` | implementation details kept out of the public compiler guide |
| `vendored_solvers.md` | vendored solver build constraints, packaging history, and license survey |
| `ci_and_native_builds_2026_11_02.md` | CI, nightly, and native-build decisions linked from open CI issues |
| `release_workflow_design.md` | how `ci.yml` builds release artifacts and `release.yml` publishes them |
| `fuzzing.md` | future fuzz-testing and agent-based validation design |
| `macos_clang_call_miscompile.md`, `range_ir_merge_2026_12/`, `llvm18_slp_gather_2026_12_07/` | minimal compiler-bug reproducers justifying live codegen/lowering workarounds |
| `range_ir_2026_12_02/`, `range_ir_next_steps_2026_12_06/`, `range_ir_regressions_2026_12_08/`, `range_ir_cutover_2026_12_10/`, `range_ir_fuse_mapped_2026_12_08/`, `range_ir_copies_2026_12/`, `range_ir_schedule_2026_12/` | active Range IR design, cutover baseline, and study drivers referenced by open issues |
| `perf_2026_11_12/`, `piqp_multistage_arrow_2026-11-26/`, `sparse_structure_2026_11_11/`, `perf_2026_09_07/`, `algebraic_simplification_2026_09_08.md`, `typing_audit_2026_10_21.md` | design investigations and reusable scripts linked from open issues |
| `logos/` | SVG logo assets and generator script referenced by `docs/stylesheets/extra.css` |
