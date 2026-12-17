# Plan: make the benchmark suite simple (#629, PR #657)

The branch already has one registry, the Google Benchmark wrapper for typed inputs and several
outputs, Python checks before timing, Cholesky and PIQP problems, and the closed-loop examples.
What it does not have is the simplicity the issue asked for. This plan is the cleanup. It adds no
feature. It changes one thing about the measurement: a CasADi kernel is called through a Scaly
wrapper, like every other function.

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

Every benchmarked thing is one `sc.Function`. There are no backends in the harness.

- A problem is a module in `benchmarks/problems/`. It owns everything about that problem: the
  formulation in Scaly, the same formulation in CasADi when it has comparisons, its sizes, how to
  sample inputs and how to check outputs.
- It registers cases. A case has a name, its sizes, a builder `size -> sc.Function` and a sampler
  `(size, function) -> input sets and a check`. The check is Python and raises on a wrong output.
- A CasADi kernel is a case like any other: the problem generates CasADi's C, declares its entry
  point with `sc.extern` and `sc.CLibrary`, and returns the `sc.Function` that calls it. The same
  route will carry native PIQP and QOCO later.
- The harness times the builder, renders C, compiles it and the function's C libraries with the
  same compiler and flags, writes the inputs, runs the check on the outputs and only then times.
  It knows one calling convention and nothing about any problem or implementation.
- Inside the harness a rendered function is a typed dataclass, not a dict.
- The four NLP problems share one helper for "sparse derivative of an NLP against a dense
  reference", from Scaly's solver descriptor and from CasADi's oracle in its encodings. It lives
  in one module and holds no problem name.

### Names and selectors

- A case is named `<problem>/<kernel>/<implementation>`: `chain/hess/scaly`,
  `chain/jac/casadi_map_sx`, `cholesky/factor/scaly`, `oscillating_masses/solve/scaly_sparse`.
  Cases that differ only in the last part compute the same thing and can be compared. The docs
  choose which to compare. The raw data treats every case alike.
- The CSV has one `case` column in place of `problem` and `backend`.
- One selector replaces `--problems`, `--backends` and `--sizes`: a name, a name prefix or a glob,
  with optional sizes. `sweep chain/hess:3,5 'race_cars/*/scaly'`, `smoke npmpc`.

### One registry

- The registry of cases is the only list. `sweep` runs the selected cells. `smoke` runs the
  selected cases at their smallest size with a short timing, through the same cell runner, and
  fails on anything but `ok`. `study` runs `sweep` on the grid of the published study with the
  headline settings and the reservation, then `report`.
- No `SMOKE_CELLS`, `QUICK_CHECKS`, `CHECKS` tables or check runner. Smoke's default is a selector
  pattern, not a list of problems. The study grid stays in `study.py` as selectors with sizes: it
  defines the published study, whose sizes differ from the sweep's defaults.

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

- The measurement of a function: Google Benchmark wrapper behaviour, compilers, flags, compile
  steps, fresh process and empty cache per cell, the stack probe, and the order in which the
  implementations of one kernel run for a given seed.
- The meaning of every CSV column other than `problem` and `backend`.
- The generated C, headers, inputs and dense references of the 27 comparison cells of
  `internal/notes/perf_2026_11_12/run.py`: Scaly's kernel and CasADi's generated source. The
  baseline is `internal/scratch/pr_657/hashes_after_667/main.json` (54 records, gitignored,
  present in this checkout). `hash_cells.py` beside it produced it and needs adapting. A CasADi
  cell now also has a Scaly wrapper and a few lines of C that adapt CasADi's calling convention.
- PIQP times `solve` only, with `setup` run by the sampler.
- The published study data under `docs/assets/benchmarks/` goes back to what main has. It records
  a past study and does not follow the CSV of this branch.

## Parts

| Part | Owns | State |
| --- | --- | --- |
| A. Interface, harness, registry, smoke; chain, Cholesky and PIQP as the finished examples of a problem module; the other three problems moved behind the interface without cleaning them | `benchmarks/harness/**`, `benchmarks/run.py`, `benchmarks/problems/**`, `tests/benchmarks/**`, `.github/actions/test/action.yml` | done 2026-12-17: its three commits are on this branch; 54 of 54 hash records equal the baseline |
| B. Examples: self-contained, as simple as they can be, recorder kept | `examples/closed_loop/**`, `tests/test_closed_loop_examples.py`, `tests/viz/**` | done 2026-12-17: both commits are on this branch, the four example tests pass |
| C. Race cars, npmpc and Unbumpercars cleaned to the shape of chain, one agent each, after A | `benchmarks/problems/<problem>*`, that problem's tests in `tests/benchmarks/test_kernel_gates.py` | running since 2026-12-17, three agents on claude-opus-5-5 high, one worktree each: "#629 cleanup C1: race cars problem", "C2: neural-process MPC problem", "C3: Unbumpercars problem" |
| D. Prose: `benchmarks/README.md`, problem READMEs, `docs/benchmarks/*`, `docs/dev/conventions.md`, `docs/dev/contributing.md`, `AGENTS.md` trap on layouts, the two skills that mention `checks.py` | those files | running since 2026-12-17, claude-opus-5-5 high, thread "#629 cleanup D: prose for the simplified benchmark suite"; the problem READMEs belong to the C agents |

## Decisions

- **Checks are not a second registry.** See above. Alternative: keep `checks.py` and its runner.
- **Checkpoints live with the examples** and the benchmarks read them from there. Alternative: the
  examples read from `benchmarks/`, which makes an example depend on the benchmark tree.
- **CasADi kernels are `sc.Function`s through `sc.extern`, decided by the maintainer on
  2026-12-17.** A CasADi cell now times CasADi's generated C called through a Scaly wrapper. Part A
  measures what the wrapper adds. Alternative: a second calling convention in the harness.
- **Three-part case names and one selector**, as proposed to the maintainer on 2026-12-16.
  Alternative: keep `--problems`, `--backends` and `--sizes`, which keeps "backend" as a special
  notion in the data.

## Left out

- Native PIQP and QOCO as cases. Owner: no issue; the maintainer discusses the comparisons with
  Gonçalo first.
- Gonçalo's additional solver metrics. Owner: no issue; the maintainer discusses it with him.
- Archived study scripts under `internal/notes/` that call old harness functions. They record
  past runs at their own revisions. Owner: #481 for its copy of `perf_2026_11_12/run.py`.
