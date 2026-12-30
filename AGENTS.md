# Scaly

A pure-Python symbolic compiler for optimal-control problems: named `Function`s over one sparse
typed expression graph, typed derivative requests, first-class call nodes, preserved mapped
structure, mixed scalar/block lowering. It generates C, compiles through a universal C ABI on first
call, and caches the resulting shared library.

If `AGENTS.local.md` exists next to this file, read it too: it holds the maintainer's private
context, and not every agent loads it on its own.

Read before changing anything:

- [Architecture](docs/how_it_works/architecture.md) — the pipeline, the three dialects, what each stage owns
- [The codebase](docs/dev/codebase.md) — the package map, the import-layer table, *Where to add things*
  (a new scalar operation touches seven files) and the rules that keep the tree in shape. These
  rules bind agents exactly as they bind human contributors; follow them, do not work around them.
- [Conventions](docs/dev/conventions.md) — naming, code style, which side of the
  tests-versus-benchmarks line a check belongs on
- [Contributing](docs/dev/contributing.md) — the checks and where tests live

Everything under `docs/` is published to the documentation site, all of it, because Zensical has no
exclusion mechanism. Anything unpublished lives in `internal/`:

- [GitHub Issues](https://github.com/PREDICT-EPFL/scaly/issues) is the single actionable list.
  Each issue's status tracks its progress and its milestone names its capability.
  Follow [Tracking work](docs/dev/issue_tracking.md).
- `internal/notes/agent_workflow.md` is the maintained note on how work is planned, given to
  agents and reviewed, with the reasons for each rule.
- `internal/notes/` holds maintained design and process notes, minimal compiler-bug reproducers
  cited in code, and reusable study summaries or scripts still needed by open issues. Raw benchmark
  dumps, emitted C snapshots and temporary review material stay in gitignored `benchmarks/results/`
  or `internal/scratch/`.
- `internal/notes/core_compiler_roadmap.md` is the maintained design and order of the core compiler
  work linked from compiler and API issues. Read its decisions, order of work and open questions
  before starting one of those items.
- `origin/devrush` is a frozen experimental branch. Take ideas and test cases from it and merge
  nothing. Its todo ids name different items than main's, so cite its work by file and title.

`internal/notes/benchmark_protocol.md` owns what comparisons hold constant, the measurement
protocol, the reference machine and the evidence behind each rule. Put rationale there and put the
corresponding task in GitHub Issues. Do not repeat the same prose.

`docs/` is written for people reading the site, not as a record between sessions. Keep a page to
what a reader needs to understand the topic: the main results, the decisions that shape them, the
limits. Every implementation decision, full result tables and study bookkeeping do not belong on a
page. If something really must be kept, put it in `internal/notes/`. Prefer a figure to a large
table of results.

Publish only features finished enough for a user to rely on. Anything experimental, partly
implemented, only reachable through a debugging switch, or still awaiting implementation in GitHub
Issues stays out of the user guide, *How it works*, the benchmark pages and the API reference. Filter its names
out of the API page (as `docs/api/core.md` does for `Expr.opaque` and `Function.with_device`) and
keep roadmap or migration wording out of any docstring that renders. A known limitation of a
finished feature is different: document it next to the behaviour it affects.

## Talking to the maintainer

Answer direct questions and raise blockers and decisions as soon as the maintainer needs to act.
Otherwise work quietly, including when a check finishes or another thread sends a message.
If an update is required, name only the current activity. When the only reason to reply is
that a turn must end on a wait, give one sentence naming the wait. Save conclusions for one
self-contained handoff.

The thread implementing a pull request owns its watch and asks the maintainer directly for
decisions. Delegated subagents report to their parent, which owns any watch and asks on their
behalf. Never watch the same pull request from two threads.

For a batch of top-level implementation threads, name the coordinating thread in each launch
message. Each implementer sends its first review handoff only to that coordinator. The
coordinator collects results without echoing receipts or decisions and sends one handoff
when the batch is ready, unless a part must land early. Keep each pull request's status and
review guidance. After maintainer feedback, the implementer hands the fixes back directly.

## Issues, pull requests and review

What planning, implementing or reviewing a Scaly change needs to know, whatever workflow drives it:

- **Tracking.** Tasks are GitHub issues, tracked as [Tracking work](docs/dev/issue_tracking.md)
  describes.
- **Design.** Compiler and API design is decided in `internal/notes/core_compiler_roadmap.md`: its
  decisions, *Order of work*, *Release scope* and *Rules for every item*. Other designs are dated
  notes in `internal/notes/`. Compiler work also reads `internal/notes/compiler_maintenance_context.md`
  and *Where to add things* in `docs/dev/codebase.md`.
- **Checks.** The [pre-merge command](#commands) runs `ty`, both Ruff checks, the full suite,
  the benchmark smoke, the documentation build and the private-name check.
- **Compiler changes** come in two classes, told apart by what the change does and not by the
  directory it touches. Both run the full suite.
  - *A refactor that keeps the generated C.* Code in `ir/`, `ad/` or `passes/` is moved, renamed
    or simplified, and no value, derivative or line of C can change. The full suite with
    byte-identical C snapshots is its proof, and it gets the ordinary single review.
  - *High risk.* A change to semantics, code generation or differentiation. It gets a differential
    test against NumPy or an unrolled reference, the slow random programs
    (`uv run -m tests.fuzz.slice`, which CI runs on these pull requests with a time limit per
    program), a review for bugs and, unless it is a small bug fix, a big-picture review. Its C
    snapshots stay byte-identical too,
    unless the issue says to regenerate them. Then the pull request shows the reviewed diff and
    measurements of source size, generation time and run time.

  A refactor that changes a snapshot or what a test expects is high risk from then on.
  [Compiler maintenance context](internal/notes/compiler_maintenance_context.md) holds the rules
  for writing either kind.
- **Consent.** A question that starts with "what if" is brainstorming. Answer it, and start no
  thread, worktree or subagent for it. Merging or queueing a pull request, pushing to the default
  branch, and running a release or deployment workflow each need the maintainer's explicit consent,
  given for that action. The repository's ruleset requires the merge queue and the `ci` check but
  no approval from a maintainer, and no deny rule in an agent's settings blocks these actions, by
  the maintainers' choice. The rule holds only because you follow it.
- **Other proof.** A user-visible feature updates its guide page and API entries and keeps the
  README and `examples/` running. A performance claim needs a measurement with `benchmark-study`;
  a Python-level timing is never evidence.
- **Ordering.** Pull requests that regenerate the C snapshots land one after another: the next one
  is marked ready once the previous has merged, as
  [Parallel work](docs/dev/issue_tracking.md#parallel-work) explains. Changes to `plugins/*/hatch_build.py` are grouped, since each costs a cold solver
  rebuild, and so are renames of generated C symbols.
- **Writing and notes.** Published prose follows `.agents/skills/write-docs/brief.md`. Raw
  benchmark outputs, emitted C dumps and temporary review or design-panel memos go in gitignored
  `benchmarks/results/<topic>_<date>/` or `internal/scratch/<topic>_<date>/`. Commit under
  `internal/notes/` only durable design documents, minimal bug reproducers cited by code, or
  reusable scripts needed by open issues.

Scaly's procedures are skills. The workflow is `record-decisions` to end a design discussion with
issues, `plan-next` to choose what starts, `implement` to build an issue, and `cross-review` and
`prune-tests` as its finishing steps. Beside them are `design-bakeoff` for competing architecture prototypes, `fresh-eyes` for a
context-free simplicity audit of a multi-part branch, `inspect-issues` and `update-issues` for the
tracker, `write-docs` for published prose, `benchmark-study` for measurements and the benchmark
pages, and `port-from-devrush` for tests and examples from the frozen branch. Use them only when
the user or another skill asks for one by name. They name roles, such as the reviewer for taste,
and each maintainer's private instructions say which model fills each role.

## Commands

On la015, run every full suite through the shared runner. Use `~/.scaly-suite/run` for
pre-merge or `~/.scaly-suite/run uv run pytest -n=auto` for the suite alone. It runs up to
two suites at a time with six workers each. Run it as a background task and wait for its
result so a long queue does not time out the shell. Elsewhere use `wt hook pre-merge --yes`
or the pytest command below directly.

Only controlled timings reserve la015 with `~/.scaly-measuring`. Leave ordinary builds,
counts, smoke tests and pre-merge checks outside the reservation. The runner waits for
timings to finish. Defer other tests and builds while the reservation exists. Let running
suites finish before timing. Follow the [study locking instructions](.agents/skills/benchmark-study/SKILL.md#run-as-a-persistent-job).
If the recorded process has exited, report the process ID and output directory to the
maintainer for cleanup. Never remove another job's reservation.

- `uv run pytest -n=auto` — the suite; it collects `tests/` and `plugins/`
- `uv run ruff format` · `uv run ruff check` · `uv run ty check` — always through `uv run`. A bare
  `ruff` or `ty` is likely a globally installed one at a different version, which will format the
  tree or report types differently from the pinned tools CI uses.
- `uv run --only-group docs zensical serve` — docs preview, `build` to render into `site/`
- `uv run path/to/script.py` runs a script. Not `uv run python path/to/script.py`: `uv run` takes
  the file directly, and the extra `python` buys nothing. Never activate the venv.

Run the whole suite for any change touching the IR, differentiation or code generation. Those paths
break subtly and are expensive to debug later.

A test needing a built solver is marked `@pytest.mark.solver("piqp"|"ipopt")` and the root
`conftest.py` handles the skip. Never hand-roll a "is the solver loadable" condition.

## Words

Use these; they were settled deliberately.

**Oracle** — a function that supplies a solver with a problem quantity or derivative: an objective,
constraint, Lagrangian, gradient, Jacobian or Hessian. Not "callback".

**Function evaluation** — all the work needed to evaluate the oracles a solver asks for, values and
derivatives together. Not "objective evaluation", when the whole set is meant.

Identifier spellings, several of which reach the generated C:

- `_grad`, `_jac`, `_hess` — never `_gradient`, `_jacobian`, `_hessian`. The long forms exist only
  as the user-facing wrappers `sc.gradient`, `sc.jacobian`, `sc.hessian`.
- `zprev`, `z`, `znext` for multistage stage variables — never `zm`/`zp`.
- `Expr*` for expression-dialect names, `Range*` for range-dialect names, and `Program*` for
  program-dialect names. Retired names ("semantic IR" and the `P`-prefixed spellings) stay gone.
- Derived outputs are `{kind}_{of}_{wrt}`. These become C symbols and the sparsity-table prefixes in
  the generated header, so renaming one moves symbols in everyone's build.

## Changing the compiler

> Solve problems with a few general ideas, each in the one place it belongs. A special case is a
> sign that the design is wrong. Prefer deleting to adding.

Never recognize a node by its shape. A pass that needs a fact about a node reads it from the one
place that owns it: an attribute, a type, or an analysis that other passes consume too. It does not
infer the fact from what the node happens to look like.
[Compiler maintenance context](internal/notes/compiler_maintenance_context.md) gives the reasons.

## Traps

- **Never edit `examples/closed_loop/*.foxglove-layout.json`.** They are Foxglove Desktop exports,
  not source: undocumented panel ids, split trees and camera state that a hand edit gets wrong and
  that the next re-export silently discards. If a recorder change leaves one stale, say what to
  toggle in Desktop and let the user re-export.
- **Never cite a commit hash made on the current branch** — not in code, comments, docs, tests or
  commit messages. Branches land squashed through `wt merge`, so such a hash stops existing the
  moment the work merges. Name the file, function or change instead. Hashes already on `main` are
  safe to cite.
- **No `tinygrad` or `torch` imports.** NumPy and SciPy are the only runtime
  dependencies and that is worth defending; for PyTorch checkpoints use `scaly.utils.load_torch_state_dict`.
- **A new module needs an `IMPORT_LAYERS` entry in `tests/test_import_layering.py`** and a one-line docstring
  saying what it owns. Imports go down import layers, never up. A new public name needs a docstring too:
  the API reference is generated from them and `tests/test_import_boundaries.py` pins the surface.
- **Never let a benchmark be the only thing exercising an IR, AD or codegen path.** Copy a small
  self-contained reproduction into `tests/`, differential against an unrolled or NumPy reference,
  before changing or retiring the benchmark. Prove a new gate can fail by perturbing what it checks.
- **The vendored solver hooks are their own world.** The `$ORIGIN` escaping, the METIS
  `-march=native` strip, and the macOS `install_name` rewriting and re-signing are each explained in a
  comment beside the code in `plugins/*/hatch_build.py` — read them there before editing.
  `internal/notes/vendored_solvers.md` records the build constraints and license survey.
  A cold rebuild is 5 to 8 minutes.
