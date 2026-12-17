# Plan: make the benchmark suite simple (#629, PR #657)

The branch already has one registry, the Google Benchmark wrapper for typed inputs and several
outputs, Python checks before timing, Cholesky and PIQP problems, and the closed-loop examples.
What it does not have is the simplicity the issue asked for. This plan is the cleanup. It adds no
feature and changes no measurement.

## What the maintainer asked for, and what the branch still lacks

| Asked | State on the branch before this cleanup |
| --- | --- |
| "One call to a generated `sc.Function` is the unit of measurement. Each case supplies the function, representative inputs and correctness checks." | A problem supplies a builder that returns an untyped `info` dict, which the cell runner, the wrapper generator and the output reader all pick apart by key. |
| "Adding a case requires no workload-specific logic in the timing driver." | `harness/sweep.py` (1,196 lines) holds every problem's builder and sampler: chain, race cars, npmpc, Unbumpercars, Cholesky and PIQP, with their CasADi encodings. |
| "A restructuring and cleanup of our benchmark suite to make space for more benchmarks." | `benchmarks/problems/` is four packages of different shapes (1 to 6 modules each), none of which registers itself. |
| "Drop compatibility with old registries and what not." | Three separate lists name problems or cells for smoke alone: `SMOKE_PROBLEMS`, `SMOKE_CELLS` and `QUICK_CHECKS`. The per-problem `CHECKS` tables are a second registry with their own runner, solver requirements and `-O0` switch. |
| "Move the demonstrations to `examples/`", "retire the paired closed-loop runners". | The closed-loop support code stayed in `benchmarks/problems/`: episode and closed-loop configurations, the motion planner, track loading, plants, reference episodes, OCP and fatrop builders, a width study, and about 1,500 lines of formulation checks, most of them about closed-loop behaviour. The examples read their data from `benchmarks/`. |
| "Smoke takes a list of problems just like the others." | It does, but then runs a different set of cells and a different kind of check per problem. |

## Target

```text
benchmarks/
  run.py            the command line: sweep, smoke, study, report. No problem names.
  harness/          builds, checks and times one function. No problem names, no import of problems.
  problems/         one module per problem, all of the same shape, plus the registry
examples/closed_loop/   the four controllers, their recorder, layouts and data
```

### The interface between a problem and the harness

- A problem is a module in `benchmarks/problems/`. It owns everything about that problem: the
  formulation in Scaly, the same formulation in CasADi when it has comparisons, its sizes, how to
  sample inputs and how to check outputs.
- For each implementation ("backend" in the CSV) it supplies a builder, `size -> function`. The
  function is an `sc.Function` or a `casadi.Function`. Nothing else is accepted.
- It supplies a sampler, `(size, function) -> input sets and a check`. The check is Python and
  raises on a wrong output.
- The harness times the builder, renders C, compiles, writes the inputs, runs the check on the
  outputs and only then times. It knows two calling conventions, Scaly's and CasADi's, and nothing
  about any problem.
- Inside the harness a rendered function is a typed dataclass, not a dict.
- The four NLP problems share one helper for "sparse derivative of an NLP against a dense
  reference", in Scaly and in the CasADi encodings. It lives in one module and holds no problem
  name.

### One registry

- `PROBLEMS` is the only list. Each entry has its sizes, its size letter, its backends and the
  three callables above.
- `sweep` runs cells of it. `smoke` runs each selected problem at its smallest size with a short
  timing, through the same cell runner, and fails on anything but `ok`. `study` runs `sweep` on
  the grid of the published study with the headline settings and the reservation, then `report`.
- No `SMOKE_CELLS`, `QUICK_CHECKS`, `CHECKS` tables or check runner. What smoke runs is derived
  from the registry. `SWEEP_GRID` stays in `study.py`: it defines the published study, whose sizes
  differ from the sweep's defaults.

### What happens to the formulation checks

A benchmark problem now exists to produce kernels that are checked and timed. Its gate is the
cell's own check: the compiled result of every backend against an independent dense reference.
Each function in a `checks.py` goes one of three ways:

1. **It tests closed-loop or solver behaviour, restates constants, or checks data only the paired
   runners used** (planner, track, plant, reference episode, initial guess, fatrop against IPOPT,
   builder against hand-written, default constants, parameter layout): delete it with the code and
   data only it uses. The examples' tests own solver success, feasibility and trajectory behaviour.
2. **It checks that Scaly and CasADi compute the same thing**: delete it when the cell check
   already compares both backends with the same reference at the same inputs. Keep the property
   only if it covers something the measured kernels do not.
3. **It asserts a property of generated code** (a loop is preserved, no dense buffer, narrow index
   tables, an exact Hessian is used): move it to `tests/benchmarks/test_kernel_gates.py` unless a
   test there or elsewhere in `tests/` already asserts it. Tests reach problems through the
   registry, never by importing `benchmarks.problems`.

`AGENTS.md` forbids a benchmark being the only thing that exercises a compiler path. Before
deleting a check of kind 3, name the test that still covers the path.

### Closed loops

Nothing about running a controller in a loop stays under `benchmarks/`. The examples are
self-contained: their data is in `examples/closed_loop/data/` (the track and the two checkpoints
moved there in the first commit of this cleanup), and benchmark problems that need a trained
checkpoint as an input value read it from there.

## Fixed, not to be changed

- The measurement: Google Benchmark wrapper behaviour, compilers, flags, compile steps, fresh
  process and empty cache per cell, the stack probe, the order of backends for a given seed.
- The CSV columns and their meaning, the `sweep`, `study` and `report` options, the cell directory
  layout. `smoke` keeps `--problems`; `--full` may change meaning or go.
- The generated C, headers, inputs and dense references of the 27 comparison cells of
  `internal/notes/perf_2026_11_12/run.py`, for Scaly and the CasADi control. The baseline is
  `internal/scratch/pr_657/hashes_after_667/main.json` (54 records, gitignored, present in this
  checkout). `internal/scratch/pr_657/hashes_after_667/hash_cells.py` produced it and needs
  adapting to the new interface.
- PIQP times `solve` only, with `setup` run by the sampler.
- No `sc.extern` wrapping of CasADi and no renaming of problems, backends or selectors. That is
  the next discussion with the maintainer. The interface above is meant to make it a small step:
  when CasADi becomes an `sc.Function`, the second calling convention goes.

## Parts

| Part | Owns | State |
| --- | --- | --- |
| A. Interface, harness, registry, smoke; chain, Cholesky and PIQP as the finished examples of a problem module; the other three problems moved behind the interface without cleaning them | `benchmarks/harness/**`, `benchmarks/run.py`, `benchmarks/problems/**`, `tests/benchmarks/**`, `.github/actions/test/action.yml` | running since 2026-12-17 09:50, claude-opus-5-5 high, thread "#629 cleanup A: one problem interface, harness, registry", own worktree started from the data-move commit |
| B. Examples: self-contained, as simple as they can be, recorder kept | `examples/closed_loop/**`, `tests/test_closed_loop_examples.py`, `tests/viz/**` | running since 2026-12-17 09:50, claude-opus-5-5 high, thread "#629 cleanup B: self-contained closed-loop examples", own worktree started from the data-move commit |
| C. Race cars, npmpc and Unbumpercars cleaned to the shape of chain, one agent each, after A | `benchmarks/problems/<problem>*`, that problem's tests in `tests/benchmarks/test_kernel_gates.py` | waits for A |
| D. Prose: `benchmarks/README.md`, problem READMEs, `docs/benchmarks/*`, `docs/dev/conventions.md`, `docs/dev/contributing.md`, `AGENTS.md` trap on layouts, the two skills that mention `checks.py` | those files | waits for C |

## Decisions

- **Checks are not a second registry.** See above. Alternative: keep `checks.py` and its runner.
- **Checkpoints live with the examples** and the benchmarks read them from there. Alternative: the
  examples read from `benchmarks/`, which makes an example depend on the benchmark tree.
- **Two calling conventions in the harness, no `sc.extern`.** Alternative: wrap CasADi in an
  `sc.Function` now, which changes what the CasADi cells measure before the maintainer has agreed
  to it.

## Left out

- CasADi and native solvers as `sc.Function`s through `sc.extern`, and the naming and selectors
  that go with it. Owner: no issue; the maintainer wants to discuss it first.
- Gonçalo's additional solver metrics. Owner: no issue; the maintainer discusses it with him.
- Archived study scripts under `internal/notes/` that call old harness functions. They record
  past runs at their own revisions. Owner: #481 for its copy of `perf_2026_11_12/run.py`.
