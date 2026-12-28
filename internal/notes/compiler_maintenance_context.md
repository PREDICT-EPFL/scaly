# Compiler maintenance context

What to know before changing the compiler: the rules the December 2026 rebuild taught, what a
change must show before it merges, and implementation details that the published explanations
leave out. Check the named implementation before relying on a detail below. Each describes the
compiler when it was written.

## How to write a compiler change

> Solve problems with a few general ideas, each in the one place it belongs. A special case is a
> sign that the design is wrong. Prefer deleting to adding.

The rebuild of the loop compiler ([#703](https://github.com/PREDICT-EPFL/scaly/pull/703), with
its reasons in `compiler_rebuild_2026_12_25/design.md`) is where this comes from. A study had
added seventeen rules that each recognised one shape in one kind of problem, in 3,800 lines. One
order of passes, deciding everything on values and choosing storage last, replaced most of them
in about as many lines as before the study, and was faster than the seventeen rules on all but
one solver. Three of its gains came from deleting a promise or an estimate, not from a better
rule: which zero a maximum returns, the cap on the vector width, and the separate proof that a
carry may be updated in place.

In practice:

- **Before adding a rule, look for the statement that makes it unnecessary.** Ask which general
  step should already produce the result, and why it does not. A rule that names one operation,
  one shape or one benchmark is the special case of the quote.
- **Never recognize a node by its shape.** A pass that needs a fact about a node reads it from
  the one place that owns it: an attribute, a type, or an analysis that other passes consume too.
  It does not infer the fact from what the node happens to look like, because another node will
  one day look the same. Both wrong results that the final review of the rebuild found had this
  cause, in `demand.py`: a test was recognised by the shape of a store. Each statement now
  carries its one test.
- **One owner for each fact and each decision.** Later passes consume it and do not work it out
  again.
- **Test that an optimization happens.** During the rebuild a wrong filter turned all fusion off
  and every test passed. A test of a result alone does not notice.

## What a change must show

There are two classes, told apart by what the change does and not by the directory it touches.
Both run the full suite.

| | A refactor that keeps the generated C | High risk |
|---|---|---|
| What it is | Code in `ir/`, `ad/` or `passes/` is moved, renamed or simplified. No value, derivative or line of C can change | A change to semantics, code generation or differentiation |
| C snapshots | Byte-identical, which with the full suite is the proof | Byte-identical unless the issue says to regenerate them. Then the reviewed diff and measurements of source size, generation time and run time |
| Tests | No new test, unless the refactor exposes a path that nothing exercised | A differential test against NumPy or an unrolled reference for what changes |
| Random programs | The fixed ones of the default suite | Also the slow ones, with `uv run -m tests.fuzz.slice`. CI runs them on a pull request that touches `ir/`, `ad/`, `passes/`, `codegen/`, `function/` or `tests/fuzz/` |
| Review | The ordinary single review | Beside the main one, a review for bugs and, unless the change is a small bug fix, a big-picture review |

A refactor that changes a snapshot or what a test expects is high risk from then on. Calling
every edit under `ir/`, `ad/` and `passes/` high risk made the label mean nothing: a rename got
the review for bugs and the raised effort that a new pass gets.

The slow random programs are in the list because the reviews miss what they find. The slow tests
were left out of the runs of [#706](https://github.com/PREDICT-EPFL/scaly/pull/706), and one of
them, run for [#707](https://github.com/PREDICT-EPFL/scaly/pull/707), found C that did not compile.
In #707 itself they found a dropped mask after three reviews had passed it.

## Rendering and recording

`codegen/aot.py` lowers the functions of a module once into a render context. `CModule` derives its header,
source, workspace size, and link flags from that context. Link flags remain lazy so rendering a
solver module to text does not itself require the native solver libraries.

`viz/recording.py` installs an observer factory in `codegen/aot.py`. Running the implementation
module directly with `python -m scaly.codegen.aot` can create a second module instance and observer
registry. The supported command is `scaly_codegen`, with `python -m scaly.codegen` retained as a
compatibility entry point.

## Mapped derivative construction

Forward-mode helper cache keys include the active formal indices, seed count, and specialized
constant seed values. Helpers omit primal and seed arguments that their expressions do not use.
For mapped constant seeds, `ad/calls.py` can specialize periodic seed tiles with periods up to
eight. Compatible specialized results can share a concatenated mapped output, with gathers
recovering the requested layouts.

The structured sparse Jacobian path in `ad/sparse.py` first tries mapped pieces whose outer
inputs match the differentiated expression. If per-formal contributions partition the nonzeros,
it concatenates their compact values and adjusts coordinate order. Overlapping contributions use
scatters and addition. Sparse Hessians instead use global star coloring and a recovery table.

## Program optimization

Automatic scalarization and static-loop unrolling use the budgets of `ScheduleTarget` in
`passes/range/schedule.py`. Explicit scalar requests bypass them.

Expression rewrites use the iterative driver in `ir/match.py`. Statement nesting and callee
recursion are separate from expression depth. `prepare_scalar` bounds emitted scalar expression
depth, while range expressions retain their original evaluation frequency.

Callees stay `static inline` unless lowering marks them `noinline`, which `passes/range/__init__.py`
does for forward-derivative helpers. Read the declaration code in `codegen/c.py` before changing
that policy.
