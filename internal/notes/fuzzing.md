# Fuzzing and agent-based validation

The failure cases a compiler's authors never thought to test are the ones that reach users. The
current strategy is to make scaly work well on a small number of benchmark problems, use it
internally, then hand it to external beta users before asking anyone to switch. This note records
the systems that could find those failures systematically, and how they relate. System 1 exists, in
`tests/fuzz/`. The others do not.

Each system tests either the core in isolation (IR, automatic differentiation, codegen, no solver in
the loop) or the core together with a solver on end-to-end optimal-control workloads. The two find
almost disjoint failure classes.

## System 1: differential graph fuzzer (core in isolation)

`tests/fuzz/` draws random programs, compiles them, and compares what they compute with NumPy.
Csmith did this for C compilers and NNSmith for machine-learning compilers.

**A program is Scaly source text.** `programs.py` draws the text. `run.py` executes it twice, once
with `sc` bound to Scaly and once with `sc` bound to `numpy_scaly.py`, a stand-in of about 200 lines
that runs each operation in NumPy at once. The reference therefore shares no code with the compiler,
not even the evaluators in `OP_INFO`. A failure is a program one can read and paste into a test.

**A failure is cut down on its text.** `shrink.py` replaces values by zeros or by an earlier value,
drops what nothing reads, and keeps a change when the program still fails in the same way. Programs of
about a hundred lines come back with 4 to 21 lines within a minute. Cutting down the random draws
instead, as Hypothesis does, took five minutes on one program and returned a large one, because a
change to one draw changes every draw after it.

**Values are compared exactly.** No operation of a value program rounds. Every entry is a multiple of
a power of two, and the generator tracks a bound on each value and drops an operation whose result
might not fit its dtype. The order of a sum, fused multiply-adds and lanes then change nothing, so any
difference at all is a bug and there is no tolerance to choose.

**Derivatives have an exact reference.** A second kind of program allows rounded functions such as
`sin`. It compares values with numbers such as 1.3 and never with 1, which `tanh` reaches in one library
and not in another. The stand-in runs it with a complex step, which gives a derivative without the error of finite
differences. It takes every branch, maximum and rounding as the real run did, and shares the
derivative at a tie as Scaly documents. Forward mode must agree with that. Reverse mode, the dense and
the sparse Jacobian must then agree with forward mode. For second derivatives, the gradient of a
directional derivative, the derivative of the gradient, and the dense and the sparse Hessian must
agree with each other.

**Every program runs in a separate process**, with inputs and outputs allocated at their exact size,
and inputs checked for changes. Before each call the outputs, the workspace and the stack below the
call are filled with a pattern that reads as NaN in a double or a float, as a huge integer and as
neither value of a flag, so a result that depends on memory nothing wrote cannot agree with NumPy by
luck. A third
of the runs use AddressSanitizer and UndefinedBehaviorSanitizer, where the compiler has them. A crash is then a result like any other.
A batch of programs shares one library, because macOS takes about 0.4 s to load a new one.

What the generator needed in order to find bugs, measured by planting some and counting how many
programs it takes to notice:

- Give each program only some of the operations, chosen anew for each program. With all of them
  available, the few that must meet for a bug rarely do.
- Build operands mostly from the latest values, so that a result depends on most of the program.
- Give many arrays storage of their own with `.block()`. Without it nearly everything is fused into
  one loop, and nothing exercises storage sharing or skipped work.
- Draw inputs of different sizes, small at some points and large at others, so that tests go both ways.
- Run it for long now and then. Ten minutes on six cores found bugs that the fixed programs and the
  first thousand new ones had missed.
- When you plant a bug, run the unchanged compiler on the same programs. Otherwise a real bug can pass
  for the planted one.

Eight bugs planted in differentiation were all found. Six took at most 32 programs. The slowest, a
sparsity pattern too small in a loop, took between 100 and 200.

In 400 programs it reaches 38 of the 56 expression operations, in 564 pairs where one reads the
other. It does not draw sparse inputs, `EXTERN`, custom derivatives or integer division, nor does it
check `sc.lagrangian_hessian`. The remaining mathematical functions are covered one by one in the
ordinary tests.

What it has found so far:

- The gradient of a map that reads integers computed by another map raised `TypeError`.
  `_vmap_vjp` asked for a derivative with respect to the integers. Fixed, with a test in
  `tests/ad/test_vmap.py`.
- The Hessian through a map whose arguments are `float32` and `float64` raised `TypeError`. Fixed, with
  a test in the same file.
- Three wrong results of the lowering that `passes/range/` had before it was rebuilt in December 2026. A choice between an
  array and a gather that repeats one entry read past the end of a stage's value. A value that one result and one choice
  read was computed for the choice alone. The gradient of a choice between an array and a concatenation of pieces of a map
  over it read a buffer that nothing wrote. The three programs are in `test_programs_that_once_failed`.
- Four wrong results of the rebuilt lowering, before it merged: the result of a loop that a condition skips, two scalar
  carries that swap, work of each step moved in front of the loop, and a row that a loop shifts in place. Fixed, with tests in
  `tests/passes/range/`.
- Two bugs in splitting a store into several loops, both older than the rebuild and fixed with it. The gradient of two gathers
  with the same indices was wrong, because the split could unroll the inner sum for the outer one. A loop over a mask with
  hundreds of equal runs raised `RecursionError`. Tests in `tests/passes/range/test_rangeify.py`.
- The pass that finds which entries are read kept one set of entries per store, so a derivative with thousands of
  single-entry stores took more than 23 GB. Fixed, with a test in `tests/passes/range/test_demand.py`.
- Compiler bugs. LLVM 19, and so Apple Clang 17 from Xcode 16.4, crashes in its SLP vectorizer on about one program in two thousand.
  `-fno-slp-vectorize` avoids it but made the benchmark programs 13% slower on Apple silicon, so the JIT does not add it. The
  tester compiles such a program again without optimization, as it does programs with more than a megabyte of C.
- A maximum over a 40×40 array in the condition of a loop is written out as 1,600 nested `scaly_maximum` calls, with two branches each.
  GCC 15 needs 6 to 8 s for that file, and more than 20 minutes for one such program with the sanitizers. The limit is 4,096 operations,
  so `main` before the rebuild did the same up to about 1,000 entries of a matrix. Not fixed. Spelling the helper as
  `(x != x) | (x > y) ? x : y` gives the same values and compiles ten times faster, but GCC then makes longer code for a clip on
  x86, so time that first. The tester stops the compiler after five minutes and compiles the program without optimization.
- It avoids one known bug,
  [#695](https://github.com/PREDICT-EPFL/scaly/issues/695), by never putting `.block()` or `.scalar()`
  directly on an input. Remove that exception from `_hint` when the issue is fixed.

Ideas not done yet:

- Structural checks: the flop count of the C in proportion to the nonzeros of the reported sparsity,
  no dense fallback on a sparse pattern, and graphs that grow at most linearly. Do not compare
  wall-clock times on random programs: that is noise.
- Metamorphic tests: rewrite a program in a way that keeps its meaning, such as unrolling a map, and
  compare the two. The stand-in already checks both, so this only adds something for programs whose
  results round.
- Keep the solver out of it. Random optimal-control problems are routinely infeasible or badly
  conditioned, and "IPOPT did not converge" is not a sign of a bug.

A campaign is also evidence of correctness a compiler can cite, as Csmith and NNSmith do: how many
random programs were compared, and which bugs they found.

## System 2: agent-based workload recreation (core and solver)

A separate repository, run on a schedule, in which an agent finds concrete optimal-control workloads
(papers, the acados examples directory, do-mpc, the COPS collection, Betts' book problems) and
recreates them end-to-end with scaly. It is an internal benchmark set nobody reads until it detects
something worth a human's attention. It finds what no graph fuzzer can: "scaly cannot express this
formulation", "the obvious way to write this is 50 times slower than the clever way", "this error
message sends you down the wrong path". That is the class of failure that shows up in adoption.

Triage decides whether the system is useful. Experience building control systems with agents shows
that a large fraction of failures are the agent's, so the agent's raw success rate is too volatile to
measure scaly by, and unfiltered agent reports would erode trust until nobody reads them. The
pipeline that makes the signal reliable:

1. The recreator agent implements each workload twice, once in a reference stack (CasADi or acados)
   and once in scaly, and may only escalate when the twins agree on values and derivatives but
   scaly diverges, errors, or is anomalously slow. One agent's scaly code failing is not a signal.
2. Every escalation carries a minimal reproducible example, not a pointer into the workload
   repository.
3. A second, independent filter agent reproduces the minimal example and tries to attribute the
   failure to the recreation. Only findings that survive become a GitHub issue for a human.

This system's findings are only actionable once the frontend API stops moving. Launched earlier it
mostly measures roadmap churn, and every recreation goes stale with each API change. It belongs at
the core-freeze milestone, where it doubles as the beta program's advance scout. Its main
prerequisite is documentation quality (accurate reference documentation, a small formulation
cookbook, good error messages), since the agent works from the same documentation an external beta
user would.

## System 3: agent-based codegen review (core in isolation, performance-driven)

An agent reads the generated C for a set of graphs, fixed (the benchmark problems) or fuzzed, and
looks for optimization opportunities: redundant recomputation the common-subexpression elimination
missed, loops that should have fused, workspace traffic that could be registers, a sparsity pattern
handled densely, code CasADi generates visibly better for the same graph.

- The output is qualitative suggestions (tickets with the graph, the generated code excerpt, and
  the proposed improvement), so it needs no performance oracle. A human judges whether the
  opportunity is real, and the existing benchmark harness measures any resulting change.
- CasADi-generated code for the same graph, placed side by side, turns "this looks slow" into "the
  other compiler does X here and we do not".
- It composes with System 1. The fuzzer's generator supplies diverse graphs, and interesting ones
  (largest generated source per graph size, worst flop-to-nonzero ratio) form the review queue.
- Unlike System 2 it is useful before the API freezes, because it reads generated code, not the
  frontend.

The same trust discipline applies as in System 2. A second agent or a cheap measurement gate filters
suggestions before they reach a human, or the stream becomes noise.

## What none of these cover

Performance regressions on the canonical problems (the existing benchmark gates own that) and
numerical robustness of the solvers on hard instances (curated problems own that).

## Suggested sequencing

1. System 3, the codegen-review agent. The programs of System 1 can already feed it, and it is useful
   before the freeze.
2. System 2, the workload recreator. Specify it now, launch it at core freeze alongside the external
   beta.
