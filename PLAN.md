# Post-holiday updates to the agent rules, the roadmap and the CI checks

No issue. The request came from the planning thread on 2026-12-28 and lists what the maintainer
approved. This file is removed before review.

## Parts

| Part | Files it owns | State |
|---|---|---|
| A. Risk classes, the rebuild rules and consent | `AGENTS.md`, `internal/notes/compiler_maintenance_context.md` | todo |
| B. Workflow note and skills | `internal/notes/agent_workflow.md`, `.agents/skills/` except `benchmark-study/` | todo |
| C. Roadmap and FMA | `internal/notes/core_compiler_roadmap.md`, `docs/how_it_works/generated_interface.md` | todo |
| D. Test budget | `docs/dev/contributing.md`, root `conftest.py` docstring | todo |
| E1. Poisoned memory, the watched slice and its CI job | `tests/fuzz/test_memory_poison.py`, `tests/fuzz/slice.py`, `.github/workflows/ci.yml` | todo |
| E2. Every guide example runs | `tests/test_guide_examples.py`, `tests/test_docs_prose.py` (its runnable-example test moves out), guide pages whose examples fail | delegated, see below |

At the end: `tests/baseline/pytest_nodeids.txt`, `docs/dev/codebase.md` if a module is added.

## Must not touch

`tests/fuzz/test_random_programs.py`, `.github/workflows/nightly.yml` (another thread owns them),
`internal/notes/benchmark_protocol.md`, `.agents/skills/benchmark-study/`. C snapshots stay
byte-identical.

## Delegated

None yet.

## Decisions

None yet.

## Left out

None yet.
