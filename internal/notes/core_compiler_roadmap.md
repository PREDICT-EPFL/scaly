> Planned work, maintained like `refactorings.md`. It records the design of the core compiler
> features that come before GPU support and before application libraries (splines, integrators,
> model predictive control). [GitHub Issues](https://github.com/PREDICT-EPFL/scaly/issues) holds
> the actionable work and links here for the reasoning. Delete a section once all of its items have landed.

# Core compiler roadmap

Drafted 2026-09-29 from a survey of main at `e4f3a64` and of the experimental `origin/devrush`
branch, then revised after two independent reviews. Rewritten 2026-10-01 after devrush's
restructure: the core opset is cut to about 50 ops in a closed language, every linear-algebra
algorithm becomes a library `Function`, sparsity is carried as a stored pattern in the type plus a
derived support on every node, sparse kernels are planned in lowering in TACO's manner, and the work
is ordered as three milestones. The reasoning, the alternatives and the investigations behind the
rewrite are in `small_core_static_sparsity_2026_09_30.md` (archived in git history);
this document states the result and does not repeat the argument.

Devrush implemented most of this list in a few weeks, with many examples and benchmarks, including
a TinyMPC solver and a PIQP-style interior-point method (IPM) generated from Scaly and specialized
to one problem structure. Its reports say both run faster than the libraries they reproduce. That
is the evidence that every feature below is within reach, not a promise about our timings.
Devrush's code is not the plan: its 2026-09-27 review reproduced 13 bugs, found each derivative
formula written three times, a 2,300-line `lowering.py` and a Function object that collected
attributes after construction, and its restructure moved the linear algebra out of the core as
eight registered ops rather than removing them. We reimplement each feature on main one reviewable
pull request at a time, and use devrush's tests and measurements as targets.

Devrush stays a frozen experimental branch. Its code is a source of ideas and test cases; nothing
merges from it. Its old todo identifiers name different tasks from main's retired identifiers.
For example, devrush's `while_loop` task is unrelated to main's lowering package split
below. Cite devrush work by file and title only.

Abbreviations: AD is automatic differentiation, ABI the generated C calling convention, JIT the
just-in-time compile path in `codegen/jit.py`, CSC and CSR compressed sparse column and row storage,
KKT the Karush–Kuhn–Tucker system of an IPM, TACO the Tensor Algebra Compiler.

## Contents

1. [Decisions](#decisions)
2. [The core language](#the-core-language)
3. [Order of work](#order-of-work)
4. [Release scope](#release-scope)
5. [Rules for every item](#rules-for-every-item)
6. [Foundations](#foundations)
7. [One AD engine](#one-ad-engine)
8. [Dtypes and the scalar vocabulary](#dtypes-and-the-scalar-vocabulary)
9. [Tensor core and the loop compiler](#tensor-core-and-the-loop-compiler)
10. [Signatures and templates](#signatures-and-templates)
11. [Sparse tensors](#sparse-tensors)
12. [Loops, conditionals and printing](#loops-conditionals-and-printing)
13. [Linear algebra as library Functions](#linear-algebra-as-library-functions)
14. [Runtime indexing, in-place updates and external code](#runtime-indexing-in-place-updates-and-external-code)
15. [Milestone checks](#milestone-checks)
16. [What devrush gives us](#what-devrush-gives-us)
17. [Devrush as a source of tests and examples](#devrush-as-a-source-of-tests-and-examples)
18. [Open questions](#open-questions)
19. [Evidence from devrush](#evidence-from-devrush)
20. [How this roadmap was made](#how-this-roadmap-was-made)

## Decisions

The rest of the roadmap is built from these. All were confirmed by the maintainer on 2026-09-29 or
2026-10-01.

1. **One forward traversal, one table of elementwise partials.** A forward rule is written once,
   with the tangent carrying a leading seed axis, and reverse mode reads the same partials. No new
   differentiable op gets its AD rules before [#19] and [#20] land; otherwise each op is written
   three times, as on devrush. The IR and lowering halves of new ops may land earlier.
2. **A closed language.** The expression dialect has about 50 ops, most of them rows of one
   elementwise table that no pass names individually (listed in [The core language](#the-core-language)).
   There is no op registry, no traits, no public pass slots. An op belongs in the core only if a
   pass needs a rule for it that composing other core ops cannot supply without losing derivative
   or structural sparsity, a loop staying a loop, work proportional to the real data, or a lowering
   decision that cannot be recovered afterwards. Everything else is a builder (Python producing
   core ops) or a library `Function`. Since the 2026-10-22 reordering its hardest test, the
   library sparse LDL^T of [#54], comes after fusion and lanes. The maintainer accepted that risk:
   if [#54] needs an op, the op table grows and fusion and lanes learn the op, which is bounded.
3. **Keep `MATMUL`, make it batched, make `einsum` a builder.** Every analysis in Scaly walks the
   graph node by node, and a matrix product written as a broadcast multiply and a sum would show
   each of them an `(m, k, n)` intermediate larger than its operands and its result. One node per
   pairwise contraction avoids that. A contraction of several operands is a sequence of pairwise
   ones whose order is a cost decision, made once by the `einsum` builder. No `dot_general` and no
   einsum op; if the transposes around `MATMUL` ever stop being free, `MATMUL` becomes a pairwise
   contraction with labelled axes.
4. **Sparsity is a stored pattern in the type plus a support on every node.** A tensor type gains
   an optional canonical, interned pattern over its last two axes, with leading batch axes sharing
   it; its shape stays mathematical and its storage is `(*batch, nnz)`. The pattern is set by fixed
   rules when the graph is built, like shape inference, so storage is a contract: an op whose rule
   gives no pattern refuses a sparse operand instead of densifying, and buffer sizes and the ABI do
   not change when an analysis gets sharper. The code inside a kernel may: scalar expansion skips
   entries the support proves zero, and reverse differentiation compacts cotangents to their known
   support. Separately, every node has a lazily computed, cached support, the
   entries that may be nonzero whatever the storage, used by simplification, derivative sparsity
   and lowering. A support lets a pass skip or fold the entries it proves zero; it never obliges a
   pass to make them zero. Only a stored pattern or an explicit `sc.where` guarantees that an
   `inf * 0` or `0 / 0` the user wrote in an absent entry of a dense value is not computed, and
   whether such an entry folds to zero or evaluates to NaN is unspecified. No pass emits run-time
   masks to zero it, and code the compiler generates on its own, such as derivative code, guards
   what it needs explicitly. *Added 2026-12-08 in [#594]: masking every partly supported value at
   run time cost Range IR a select per reduction term and gave a called function and the same
   code at the root different results.* Derivative sparsity stays a third analysis, which consults the support of
   coefficients, and bounds a node's derivative by the node's own support only when no custom
   derivative is upstream: a registered custom derivative may be nonzero where the value is
   identically zero. Inside the graph stored values
   are in canonical row-major order and lowering converts at boundaries; at the ABI a sparse leaf
   declares its layout (CSC, CSR or a given coordinate order). *Replaced in the compiler run,
   2026-11-10: "generated C does not change when an analysis gets sharper", because zero skipping
   ([#276]) and cotangent compaction ([#41]) change kernel code but never buffers or the ABI; and
   "the order of stored values inside the graph belongs to lowering", because [#42] fixes the
   canonical order in the IR until [#46]'s iteration plans can choose it.*
5. **Sparse kernels are planned in lowering, in TACO's manner.** Every pattern is known at build
   time, so the index merging and output-pattern assembly TACO does at run time happen in Python.
   Lowering builds a private iteration plan per kernel (domains, access maps, the scalar body,
   reduction order, workspace, writes) and chooses per region among straight-line code, loops over
   constant tables, affine loops and dense blocks. The dense loop nest of [#27] is the all-dense
   case of these plans, so there is one loop compiler. Sparse kernels do not wait for fusion, but
   the plan's interface is designed for both before [#27] fixes it. *Revised 2026-12-02: per-kernel
   iteration plans are replaced by the internal Range IR of decision 16 (`passes/range/`), which
   unifies dense nests, sparse traversals, fusion, demand, scheduling, and bufferization in one
   functional representation rather than separate lowering planners and imperative program passes.*
6. **One loop op for maps, scans and while loops.** `LOOP` has an optional condition, a static
   bound, a trip count that may be given at run time under that bound, and documented numbered
   results: final carries, stacked outputs including custom-rule residuals, the trip count as int64,
   and per-carry trajectories. The count follows all of the callee's results, including residuals. A
   map is a `LOOP` with no carry and no condition; `VMAP` folds into it once `LOOP` exists, as a
   rename that keeps every snapshot byte for byte. Devrush had separate `SCAN` and `WHILE` ops, a
   hidden `output=-1` trajectory node and duplicated AD builders. *Revised 2026-12-02: a carried
   `LOOP` without a condition whose carry has no trajectory output and no other read in the body,
   updating strictly as `c ± term(t)` or `max`/`min(c, term(t))` with carry-independent `term(t)`,
   may be promoted to `REDUCE` during Range IR lowering so loaded-bound reductions such as
   `trisolve`'s backward dot vectorize automatically. Rejected: keeping every carried scan strictly
   sequential or adding a separate ragged-dot core op, because the carry-to-`REDUCE` rewrite is
   local (~25 lines) and keeps the core language closed.*
7. **One node per output, grouped by an invocation key.** `CALL` already emits one node per output.
   Every callee op (`CALL`, `LOOP`, `COND`, `EXTERN`) shares one `invocation_key`, and lowering emits
   each invocation once with all its used results, including the residuals a custom forward rule
   returns for its backward rule. No tuple type.
8. **No global options.** Devrush's `sc.options` context variable keyed every
   derivative cache on every option and still missed cases. A choice that shapes the graph is an
   explicit builder argument. Nonsmooth derivatives follow one convention: ties split equally, as in
   JAX and PyTorch; `floor` and `ceil` have zero derivative; `abs` has zero slope at zero.
9. **Two indexing ops, `GATHER` and `SCATTER`, with the index as an operand.** A constant index is
   the static case, a computed int64 index the runtime case; `SCATTER` takes a base, a `combine`
   (`set`, `add`, `max`, `min`) and a `mode`. `TAKE`, `PUT`, `PUT_ADD`, `SEGMENT_REDUCE`,
   `INDEX_ADD` and `INDEX_SET` never exist on main; segment reductions are builders.
10. **Algorithms are library Functions; custom behaviour lives at Function boundaries.**
    Factorizations, solves, KKT assembly and interpolation search are `Function`s over core ops.
    `sc.custom_derivative` sets rules when a Function is built, in JAX's `custom_vjp` form: a forward
    rule returns outputs and residuals, a backward rule consumes them, so a solve's derivatives
    reuse its factorization. External C is its own construct, `sc.extern`, always concrete, with the
    build description in `sc.CLibrary`. There is no expression-level customization. Since
    2026-11-19 ([#491]) a forward rule may also reuse the residuals: `tangent(residuals,
    directions)` mirrors `bwd(residuals, weights)` and needs `fwd`, so every seed direction of a
    solve reuses the one factorization. `jvp(*inputs, *directions)` stays for rules without
    residuals. *Rejected: giving `jvp` the residuals as a leading argument whenever `fwd` is
    passed, because a rule whose arguments depend on the other keywords fails without an error.*
11. **One typed workspace struct per Function, with one array per dtype ([#372]).** The entry
    takes the Function's `<fn>_workspace_t`, which holds an array for each dtype the Function uses
    and no member for the others, so every temporary of every dtype can go to caller memory and the
    caller's storage is typed. A `void* w` byte workspace stays for the CasADi-compatible interface,
    which is not an embedded deployment target. How the two coexist, how callers share scratch and
    how a callee's workspace nests in its caller's are settled in [#372]. Integers and booleans
    cross as their own C types, never as doubles. *Replaced 2026-11-18: "the entry signature
    follows the leaf dtypes" (`double* w`, `float* w`, or a byte workspace for anything else),
    because a single-dtype workspace keeps every temporary of another dtype on the stack whatever
    the frame budget, and a byte buffer that the caller declares as `unsigned char` and the code
    reads as `double` breaks C's aliasing rules.*
12. **The annotated signature declares the function.** The [functions guide](../../docs/guide/functions.md)
    defines the surface. Each positional parameter has one declaration. The return annotation
    describes the result, or tracing supplies it. A `Function` caches one `ConcreteFunction` per binding
    of the leaf shapes, dtypes and patterns. Derived functions use `lift` to transform those instances.
    On 2026-12-08, [#579](https://github.com/PREDICT-EPFL/scaly/issues/579)
    replaced the float64 default for bare `@sc.function()` inputs with the dtype-hole binding rule.
    Python scalars take their dtype from `np.asarray`. Direct calls, maps, loops and branches use
    the same rule so one helper binds the same operands consistently. Declared leaves keep their dtypes.
13. **A reference schedule, not bits fixed by definition.** Each kernel has one reproducible
    reference schedule. Target schedules (lanes, blocking, unrolling) may round differently and are
    checked by numerical and solver-robustness tests against it. This replaces the earlier rule
    that a factorization's summation order is part of its definition. The sign of a zero result
    is one of those bits (decided 2026-11-19 on [#429], since folded into [#71]): a sum of
    negative zeros may be `-0.0` under one lowering and `+0.0` under another or in NumPy, and
    tests compare values without the sign of zero. *Rejected: NumPy's `+0.0`, which costs one
    addition in every scalar-lowered sum.* *Extended 2026-12-25 and 2026-12-28 with what the compiler
    rebuild ([#703]) settled or left open.* (1) The order of a sum may depend on the straight-line size
    budget: a five-term sum is written out in order when its function has room for it, and is a
    loop with partial sums when it does not, so the same expression may round differently
    depending on how much else is written out. This was already so before the rebuild. (2) Fused
    multiply-adds are left to the C compiler by default. Scaly emits no `FP_CONTRACT` pragma and
    passes no `-ffp-contract` flag, so results can differ in the last bits between compilers and
    targets, and [the generated interface page](../../docs/how_it_works/generated_interface.md#build-recipe)
    says so. *Rejected: `#pragma STDC FP_CONTRACT OFF` in every generated file, which fixes the
    rounding at some cost in speed.* (3) A maximum of two zeros may return either
    zero, and which one depends on the machine: `maximum(0.0, -0.0)` is `0.0` on ARM and `-0.0` on
    x86. NumPy and C do not promise one either. Dropping the promise let a maximum be split into
    several accumulators like a sum, without tracking the position of each winner.
14. **Predictable lowering.** Users and libraries write performance-critical kernels, such as
    register-blocked dense products with tile sizes chosen in Python, as ordinary expressions.
    Lowering keeps the structure they wrote (Function boundaries, loops, lowering hints), keeps
    small loop carries in C locals, reads affine slices in place and hoists packing out of loops.
    Scaly does not try to rediscover BLASFEO's kernels by itself. Devrush's later speed work
    (register tiles, cache panels and blocked factorizations chosen in lowering) is a study for
    after this roadmap, not part of it. *Revised 2026-12-25 with the compiler rebuild ([#703]) and
    its follow-ups:*
    - *Callers promise that buffers do not overlap.* The generated C marks its pointers
      `restrict` ([#74]). Results may overlap neither the inputs nor each other, so
      `step(x, u, x)` from C is no longer allowed. The user guide and the generated header say so,
      and debug builds check it.
    - *The `in_place=` keyword is gone.* It had become an assertion that changed no generated
      code. Loops share the storage of their carries whenever that is safe, and that is decided
      when storage is assigned, with no separate proof ([#36]).
    - *The compiler groups sums further than the author wrote.* Sums are written out up to 256
      terms, and up to sixteen independent outputs are computed together, enough to fill four
      vector registers: sixteen columns of one row, eight of two rows or four of four ([#705]).
      Nothing larger is chosen by the compiler, and block sizes beyond that stay the author's.
      One C file uses one vector width, and the cap that narrowed a loop with many live values is
      gone.
    - *Direction, not on main yet ([#743], for [#741]):* one rule for sums and products,
      "neighbouring sums run together until they fill eight registers", in place of the
      separate choices `schedule.py` makes for products, and no loop interchange for the cache.
15. **One target description, read only by lowering, the program passes and code generation
    (settled 2026-11-19 for [#492]).** A frozen target value holds hardware facts (cache sizes,
    vector width, alignment, stack limit) and the compiler's budgets, each derived from the facts
    and open to an override. Named presets cover the common chips, so a user rarely sets a number
    and an autotuner can sweep all of them. `BuildRecipe` holds the target. Only
    `passes/lowering/`, `passes/program/` and `codegen/` may read it, which the import-layer test
    enforces: the expression graph, derivative helpers and library Functions are the same for every
    target, so a derivative cache or a template instance never keeps the choices of the target it
    was first built under (devrush read its target while building seed groups, and its caches kept
    the first target's grouping). Nothing decided while a graph is traced may therefore depend on
    the target. A library Function that wants a schedule chosen by size says so with a lowering
    hint, which lowering resolves against the target. Which facts and budgets the target holds,
    their defaults and the presets are [#492]'s to propose. *Replaced 2026-11-19: "processor
    knowledge reaches lowering only, as build options, and there is no target object" (flat
    `BuildRecipe` fields `cpu`, `lanes`, `dialect`, `vector_libm`, `reciprocal`, one added per
    need), because the thresholds an expert tunes per chip are too many to stay flat fields and
    most follow from a few hardware facts.*
16. **Range IR dialect, loop compiler, vectorization terminology, and `vector_width=` (settled
    2026-12-02; revised 2026-12-02 and 2026-12-04; design in
    [`range_ir_2026_12_02/design.md`](range_ir_2026_12_02/design.md)).** Lowering moves through a
    third hash-consed functional IR dialect — the Range dialect (`src/scaly/ir/range.py`,
    `src/scaly/ir/range_spec.py`, `render_range_assembly` in `src/scaly/ir/text.py`, Import Layer 1;
    passes in `src/scaly/passes/range/`) — between `Expr` and `ProgramNode`, sharing `ProgramOp`'s
    scalar op subset (`RangeOp | ProgramOp`) rather than duplicating scalar ops: five typed range
    domains (`Dense`, `Compressed`, `SparseSlot`, `Mapped`, `Carried`), symbolic index algebra
    (`divandmod`, interval bounds, piecewise-affine and periodic static index maps, static
    scatter-gather relational pullback), unified range propagation (including loop-multiplicative
    `ending_ranges` staging, zero-cost invariant views, and cached callee graphs) and honest
    cost-based `inline_stores`, unified pre-scheduling `scalarize` (decide + expand `UNROLL`,
    including lazy static carried-loop partial evaluation under one budget rule), one local
    pre-bufferization `schedule` pass driven by an internal `ScheduleTarget` choosing directly among
    **vectorization** (`VECTOR`, with vector `SELECT` in `codegen/c.py`, top-down outer `Mapped`
    lanes, unit-stride inner axis selection, unified two-case contractions, amortized `stage_read`,
    and promoted-scan reassociation matching Decision 13) and **looping** (`LOOP`/`REDUCE`/`CARRIED`),
    explicit `SPARSE_CONTRACT` for Gustavson/sampled/batched sparse products, and view-aware
    destination passing. The Range dialect stays internal (nothing exported
    from `scaly/__init__.py` and no `docs/how_it_works/` edits) until cutover in `#562`, when
    `docs/how_it_works/` switches to three dialects (`expr` -> `range` -> `prog` using `range.store`)
    and `sc.render_range_assembly` is re-exported alongside `sc.render_expr_assembly` and
    `sc.render_program_assembly`. Retire "lane widening" and `widen_ranges` in favor of
    **vectorization** vs **scalarization**, and rename `lanes=` / `--lanes` / `SCALY_LANES` to
    `vector_width=` / `--vector-width` / `SCALY_VECTOR_WIDTH` (used inside `passes/range/` from the
    first slice, and switched on the public API, CLI, C macros, docs, and snapshots once at
    cutover). Build `passes/range/` in parallel behind an internal switch across `#558`, `#564`,
    `#559`, `#560`, `#573`, `#570`, `#571`, and `#561` (zero snapshot churn, zero disruption to
    unblocked work), then cut over, delete the superseded `passes/lowering/` and `passes/program/`
    passes, and regenerate the 11 C snapshots once in `#562`. *Revised 2026-12-25 by the compiler
    rebuild ([#703], design in
    [`compiler_rebuild_2026_12_25/design.md`](compiler_rebuild_2026_12_25/design.md)): everything
    is decided on values, and storage is assigned last. The order of `passes/range/` is now:
    expressions become stores (`rangeify`), stores are split where they do different things
    (`split_stores`), cheap values are inlined (`inline_stores`), stages over different horizons
    are lined up (`stages`, [#707]), work around a loop is fused into it (`fuse`), small ranges
    are written out (`scalarize`), only entries that are read are written (`demand`), loops are
    scheduled (`schedule`), each statement gets the test under which it runs (`demand` again), and
    storage is assigned (`bufferize`). Retired with it: the separate in-place proof
    (`passes/range/in_place.py`) and the `in_place=` keyword, the scatter-add operation, the
    vector width cap, and the program passes `fold_reorders`, `pack_masks` and `coalesce_stores`.
    [#706] then removed the statement of known zeros at every operation (they are stated only at
    sums, at inputs and at values stored outside the loop that reads them, with no size
    threshold), loops of one step, and `.scalar()` hints that were ignored without a warning.
    Tried and dropped ([#704]): storing every value whole and cutting the stored entries in one
    late pass, as tinygrad's rangeify rewrite does. `rangeify` builds index tables and must know
    the entries first, and the trial computed 262,144 sines where 15 were read. Do not try it
    again without an answer to that.* *Revised
    2026-12-04: (1) renamed `RangeOp.STAGE` → `RangeOp.STORE` and `remove_stage` → `inline_stores`
    (`#573`, before `#570`/`#561`) so Range IR does not collide with optimal-control time stages
    (rejected: `BUFFERIZE`, `fuse_stores`, or folding into `#570`); (2) moved unified `scalarize`
    before `schedule` (`#571`), replacing the tinygrad-style `schedule → expand_unroll` order that
    forced prediction of expansion and caused 78 of 83 4-lane failures after `#569`; (3) added
    `ending_ranges` loop-multiplicative staging, zero-cost invariant view hoisting, and honest
    `inline_stores` cost (`#570`), replacing multi-consumer-only staging and `place_reductions` that
    caused Unbumpercars' 3.3× op blowup; (4) replaced `is_table` branching, `wide_inner` on
    contraction bodies, and unconditional 8-lane `stage_read` with a unified two-case contraction
    law, amortized staging, local `eligible()`, vector `SELECT` in `codegen/c.py`, and
    promoted-scan reassociation (`#571`); (5) required matched `-mno-avx512f` benchmarking and a
    pre-cutover 27-cell shadow sweep for `#481`/`#562` after `#569` disabled AVX-512 by default.*
    *Revised 2026-12-02: promoted Range IR from an internal module in `passes/range/ir.py` (with no
    verifier or text form) to a third dialect in `src/scaly/ir/` (`#564`, before `#559`; `scaly.viz`
    deferred while unmaintained), because Range IR now owns fusion, scheduling, and scalarization
    and needs verified pass boundaries (`verify_range`) and stable assembly listings
    (`render_range_assembly`) across `#559`–`#561`. Rejected: waiting until `#562` to promote it
    (forfeits verifier checks during `#559`–`#561` and moves files later) or copying `ProgramOp`'s
    scalar ops into `RangeOp` (breaks the three-file scalar-op rule). Earlier rejected alternatives:
    continuing to patch the 7,402-line imperative lowering and program-pass stack (interacting
    phase-ordering regressions across fusion, scalarization, widening, and workspace packing);
    incremental op-by-op replacement (repeated adapter glue and snapshot churn); synthesizing
    Gustavson sparse workspaces from pull-based `REDUCE` (explicit `SPARSE_CONTRACT` guarantees
    O(nnz) work and can be revisited later); keeping `lanes=` on the public API (`vector_width=` is
    clearer to users outside SIMD compiler work).*

## The core language

| Family | Ops |
|---|---|
| leaves | `INPUT`, `CONST` (with a uniform form, so `zeros_like` of a 10⁵×10⁵ matrix is O(1)) |
| elementwise table | the 17 unary math ops on main; `ADD SUB MUL DIV POW ATAN2 MINIMUM MAXIMUM`; `FLOORDIV MOD`; `LT LE EQ NE AND OR NOT ISFINITE`; `SELECT`; `CAST` |
| shape | `RESHAPE`, `TRANSPOSE`, `SLICE` (with steps), `CONCAT` |
| reduction and contraction | `REDUCE(x; kind=add\|max\|min, axes)`, `MATMUL(a, b)` batched |
| indexing | `GATHER(x, idx; axis, mode)`, `SCATTER(base, idx, values; axis, combine, mode)` |
| sparse boundary | `PACK(values; pattern)`, `VALUES(x)` |
| callees | `CALL`, `LOOP`, `COND` |
| effects and external code | `PRINT`, `EXTERN` |

`stack`, `pad`, `split`, `broadcast_to`, `diag`, `einsum`, `argmax`, `argmin`, the norms,
`segment_sum`, `take`, `dynamic_slice`, `to_dense`, `from_dense`, `copysign` and `where` over
several branches are builders. `COPYSIGN` leaves the vocabulary: `sc.copysign` over `where`, `abs`
and a comparison differs only in the sign of zeros and NaNs. Main has 38 ops today, devrush 65
(57 built in and 8 registered by `scaly.linalg`), and the previous version of this roadmap ended
near 67.

What devrush's registered ops needed from the compiler, and the core capability that replaces each:

| Devrush op (`linalg/ops/`) | What it needed | Core capability, item |
|---|---|---|
| `ragged_add`, `ragged_dot` | inner runs `lo[g] <= p < hi[g]` of run-time length | a run-time trip count on `LOOP` under a static bound, [#31] |
| `ragged_add` on the work column, row swaps in `lu`, the sweeps' updates | updating a large carry without copying it | buffer reuse in lowering with an in-place contract, [#36] |
| `cholesky`, `ldl`, `trisolve` with `Unroll` | straight-line code on small sizes | unrolling static loops by a straight-line budget, [#50] |
| `trisolve`'s four partial sums, `blocked_sum` | lanes on a reduction whose bounds are loaded | lanes with a remainder loop, [#71] |

## Order of work

> **Freeze & Range IR rebuild (2026-12-02; revised 2026-12-04).** `src/scaly/passes/lowering/` and
> `src/scaly/passes/program/` are frozen while the loop compiler is rebuilt around the Range
> dialect (`src/scaly/ir/range.py`, `src/scaly/ir/range_spec.py`, `src/scaly/passes/range/`,
> Decision 16, [`range_ir_2026_12_02/design.md`](range_ir_2026_12_02/design.md), harvested `#71`
> tests and measurements in [`range_ir_2026_12_02/harvested_issue71_gates.md`](range_ir_2026_12_02/harvested_issue71_gates.md)).
> Execution chain: `#558` (core + dense/sparse rangeify, done `160f5b8f`) -> `#564` (third dialect
> in `ir/range.py`, `ir/range_spec.py`, `ir/text.py`, done) -> `#559` (control flow,
> `SPARSE_CONTRACT`, periodic maps, `remove_stage`, done) -> `#560` (initial vectorization,
> scalarization, static loop partial evaluation, done `9c26a180`) -> `#573` (rename
> `STAGE`/`remove_stage` to `STORE`/`inline_stores`) -> `#570` (callee cache, one-pass `split`,
> `ending_ranges` staging, zero-cost invariant views, honest `inline_stores` cost) -> `#571`
> (unified `scalarize` before `schedule`, 6-rule scheduler, vector `SELECT`, Unbumpercars gate,
> simplification) in parallel with `#561` (destination passing, in-place reuse, chunk-scoped
> lifetimes) -> pre-cutover 27-cell shadow sweep -> `#562` (cutover, three-dialect docs,
> `vector_width=` rename, legacy deletion, single snapshot regeneration, `#481` benchmark gate at
> matched `-mno-avx512f`). Superseded issues (`#71`, `#532`, `#376`, `#473`, `#446`, `#467`) are
> folded into that chain; `#403` narrows to `ad/sparsity.py`, and `#74` and `#481` wait on `#562`.
> Work outside lowering and program passes (`ir/expr.py`, `ad/`, `linalg/`, `solvers/`, `codegen/`,
> `examples/`) remains unblocked.

Revised 2026-10-22. The 2026-10-01 order ended milestone 1 with loops, so that generated solvers
could start early. On main those solvers would have run without fusion, lanes or blocked kernels,
slower and larger than devrush's, while dtypes, sparse matrices and fused kernels already improve
what Scaly does today. Control flow therefore moves last, after the sparse IR and the loop
compiler. A December solver slice built on devrush, or on main without those kernels, was
rejected for the same reason.

After 0.1.0 the work is three milestones, all shipped in one release, 0.2.0 (revised 2026-11-18;
until then each milestone was its own release, 0.2.0 to 0.4.0, see [Release scope](#release-scope)).
These three are steps of this order, numbered here and nowhere else. In the tracker a milestone is
a capability ([Tracking work](../../docs/dev/issue_tracking.md#milestones)), and an issue carries
one of four: `Fully sparse IR` for the sparse work of milestone 1, `Loop compiler` for milestone 2
with the hand-written kernels and the compiler's thresholds, and `Control flow support` and
`Generated solvers` for the two halves of milestone 3. The milestone on the issue is the reference.
Each milestone ends with something a user can rely on; inside a milestone, items run in lanes,
sequential inside a lane, with arrows as hard dependencies. One rule holds across lanes: a pull
request that regenerates C snapshots is never ready for review or queued at the same time as
another one ([#19],
[#27], [#45], [#28], [#69] and [#46] regenerate them). Edits to the shared vocabulary (`ir/expr.py`,
`ir/program.py`, the verifiers) used to merge one at a time as a second rule. The merge queue now
does that by testing each pull request on top of the ones ahead of it, so they run in parallel.

```
0.1.0: the foundations, sc.print, templates, the AD lane, zig cc and Windows (Release scope)

Milestone 1: dtypes, sparse matrices into generated C, and the lowering foundations
  foundations  #27 loop nests and the iteration-plan interface -> #45 accumulators
               #28 invocation model (after #27) -> #29 carried ranges
               independent: #64 JIT index key, #76 frame budget
  dtypes       #25 coercion -> #30 predicates, select, cast (after #27) -> #55 float32 lowering
               -> #56 typed entry signature -> #207 bare-metal Cortex-M builds (after #76)
  sparse       #39 pattern in TensorType -> #40 support on every node -> #41 no full-size work
               -> #42 sparse boundary -> #43 interfaces
               #46 sparse kernels and the sampled adjoint (after #42, #45) -> #47 sparse-sparse products
               #359 sparse SELECT (after #30, #46)
               #221 call support from argument support (after #40)
               -> #225 seed-axis tangents over their nonzero pairs (after #46)
               if they fit: #44 pattern holes (after #43), #48 sparse derivative outputs (after #43, #47)

Milestone 2: the loop compiler
  tensor       #66 axis reductions (after #45) -> #67 batched matmul -> #68 einsum
  fusion       #69 lowering-time fusion, sparse-aware (after #29, #45, #46, #68)
               -> #71 lanes and block callees (after #55)
               #75 demanded entries (after #40), designed with #69

Milestone 3: control flow, dense and sparse linear algebra, and generated solvers
  loops        #35 GATHER and SCATTER with index operands (after #30)
               #31 LOOP (after #29, #30) -> #36 in-place carries (after #35)
               after #31: #34 VMAP folded into LOOP, #50 unrolling static loops, #53 COND,
               #32 forward AD -> #33 reverse AD
  linalg       #51 dense factorizations and solves (after #31, #36, #50) -> #52 dense LDL^T and LU
  sparse       #495 symbolic analysis -> #54 sparse LDL^T, Cholesky and solves, written as loops
               (after #46, #52, #53) -> #70 generated sparse IPM
               #470 lowering unrolls loops whose inner trip counts and indices become constants
               #54, #470 -> #496 small sparse factorizations lower to straight-line code
               -> #497 multistage KKT with sparse or dense stage blocks over a stage loop
  kernels      #74 predictable lowering of hand-written kernels (after #69, #31)
  solvers      #72 TinyMPC (after #51, #71); #205 stagewise IPM and #206 SQP-RTI (after #51, #36;
               their timings after #71) -> #208 microcontroller benchmarks (after #72, #207)

Added to 0.2.0 on 2026-11-18, outside the milestones
  #372 typed workspace struct (before #69's last part); #480 publish sc.extern and sc.CLibrary;
  #479 NumPy names; #491 custom jvp rules reuse fwd residuals; #492 compiler thresholds as
  parameters; #493 Cortex-A53 builds under emulation
  release gate: #481 no benchmark kernel slower than at e7f80e1f (after #69, #75, #71)

Added to 0.2.0 on 2026-11-19
  #509 float32 and int32 statuses in scaly.linalg (before #205 and #206)
  #470 unrolling loops with inner trip counts and indices from constant tables (before #496)

Outside the release, independently of the loop compiler
  #58 Function-level jvp/vjp -> #59 npmpc example and guide
  #73 reverse call boundaries and primal reuse, #375 forward helpers, #435 finite derivatives

In a capability milestone, with no place in this order yet
  #78 checked builds (after #35, #77; Control flow support)

After 0.2.0 (Release scope): #746 a suite of generated solvers, #748 SIMD and several cores for
vmap on the CPU, #109 the GPU milestone definition.
```

Why this order:

- 0.1.0 comes first: it fixes silent wrong answers found on main during the survey, settles what
  users write and link against, and gives every later item one derivative engine. The lowering
  package split went before every other lowering edit, so nothing rebased across a file move.
- Dtypes and the sparse IR come first after it because both improve the oracles Scaly already
  generates: float32 code and typed entry points make them deployable on embedded targets, and
  sparse inputs close a gap with CasADi. Neither needs `LOOP`; [#46] reads static position tables,
  not run-time index operands.
- [#28] and [#29] are cheap and stay in milestone 1, so fusion ([#69]) is designed knowing that
  carried ranges exist, and its guard that never splits one is tested before `LOOP` does.
- Fusion and lanes come before control flow and after the sparse kernels, because they change the
  emitted code of everything before them and must know about sparse traversals ([#69]). Dropping
  [#46] as a prerequisite of [#69] was considered and rejected: fusion would be written twice.
- Control flow comes last, with the dense linear algebra and the solvers built on it, so that
  generated solvers test a finished compiler instead of being its first user. [#31] adds the loop
  rules to [#40]'s support, and [#69]'s fusion and [#71]'s lanes add theirs (see [#31]); those
  analyses are written against [#27]'s plans and [#29]'s carried ranges, so this is an addition,
  not a redesign.
- [#221] and [#225] joined the sparse lane on 2026-10-27, from the chain study in [#220]. Array
  lowering computes every (seed, entry) pair of a tangent. At chain M=9 that is 270,299 operations
  per stage, about 95% of them structural zeros, where a hand-built loop over the nonzero pairs
  needs 56,773 and keeps array-sized code. They close milestone 1 so that the regression in [#214]
  is fixed before the loop compiler. [#75] moved into milestone 2 because the remaining cost in that
  measurement is the dense Hessian assembly, which [#69] and [#75] remove together.
- [#54], the test of decision 2, needs loops, `COND` and dense LDL^T, so it comes at the end of
  milestone 3. The maintainer accepted testing decision 2 last.
- Sparse stage blocks joined milestone 3 on 2026-11-18 ([#495] to [#497]): a multistage solver
  whose stages are themselves sparse unrolls each stage's factorization over its pattern and loops
  over the stages, so its code size does not grow with the horizon. See
  [Block-structured solvers](#linear-algebra-as-library-functions).
- [#82] (`zig cc` as the JIT's compiler) landed in 0.1.0, before every later milestone's gates,
  because changing the JIT's compiler shifts every timing. It also comes before [#83], because
  `CLibrary`'s flags are then written in one clang dialect on every operating system.

## Release scope

Settled 2026-10-02, for a release planned around the end of October. 0.1.0 takes what changes what
users write or link against, and the fixes for silent wrong answers; work that is internal or only
adds things waits for later 0.x releases, which may break interfaces anyway (`docs/dev/versioning.md`).
Nothing outside this list is started before 0.1.0 ships, so nothing reaches it half done.

- Fixes: [#9], then [#10] and [#26]; [#60], [#61], [#62], [#38], [#79], [#80].
- Templates, the critical path: [#16], [#7], [#8], [#11] (shape holes only, keyed on the whole
  leaf type so dtype and pattern holes are additive), [#12], then [#13] on today's `VMAP`.
  [#11] ships the templates page of `docs/guide/functions.md`. [#57] any time.
- `sc.print`: [#77], float64 only.
- The AD lane, whole: [#15] -> [#17] -> [#18] -> [#19] -> [#20] -> [#21] -> [#22]. Added
  2026-10-09 (it was first left for after 0.1.0 as internal work): a single derivative engine makes
  the code people read in 0.1.0 simpler, and two weeks remained before the release.
- Toolchain: [#63], then [#82].
- Windows: [#84], in parallel with all of the above.
- Release: [#81], the status admonition in `docs/index.md`, Windows in the CI and release matrices,
  release notes. [#81] freezes measurements only after [#77], [#82] and the AD lane have landed, so
  the archive measures the code that ships; [#19] changes the generated C.

Everything else follows 0.1.0 in the compiler order above; [#64] is the first candidate after it.

### 0.2.0

Settled 2026-11-18, with no date: the three milestones of the order of work ship as one release,
whose aim is code generation of entire solvers that fit on microcontrollers. In the tracker the
release is a list of capability milestones, and 0.2.0 is these four: `Fully sparse IR`,
`Loop compiler`, `Control flow support` and `Generated solvers`. An issue belongs to the release
through its milestone and carries no release field. *Replaced 2026-11-18: one release
per milestone (0.2.0, 0.3.0 and 0.4.0, settled 2026-10-22), because the first two would have shipped
without the generated solvers that justify the dtypes, the sparse matrices and the loop compiler.
Replaced 2026-11-25: one `scaly 0.2.0` milestone holding every issue of the release, which held 95
issues and said nothing about progress on any capability.*

- It announces float32 code and typed entry points, oracle builds for bare-metal Cortex-M
  targets ([#207]), and static sparse matrices through expressions, derivatives and generated C.
  Sparse support is published only as that whole unit, [#39] to [#43] with [#46] and [#47]. After
  [#46] alone it would not reach the C interfaces, and `A.T @ A` with a sparse `A` would raise; until
  the unit is complete the new names stay out of the user guide and are filtered from the API page.
  [#44] and [#48] may follow in a later release; [#48] changes the derivative-output interface
  whenever it lands.
- Alongside it, settled 2026-10-29: a public discrete-time multistage OCP builder ([#88]), a Fatrop
  plugin ([#236]) and acados examples ([#241]). They touch `src/scaly/solvers/` and `plugins/`, not
  lowering. The builder lowers to an ordinary `sc.problem` and to a stage form for stage-structured
  solvers; global variables stay global in the first and become constant states in the second.
- Sparse work outside that unit, and anything else not in a release, may be picked up when it does
  not edit `passes/lowering/` or workspace allocation while a release item there is open, and does
  not regenerate snapshots while a release item's snapshot change is open.
- It also brings the loop compiler, measured on the existing benchmark problems; control flow with
  its derivatives; the dense and sparse library factorizations; and the generated solvers ([#72],
  [#205], [#206], [#497], [#70]) with the microcontroller benchmarks of [#208] on a Crazyflie 2.1's
  STM32F405. The solvers stay in `examples/`, and only the factorizations and solves of [#51],
  [#52], [#495] and [#54] join `scaly.linalg`.
- Conditions for the tag, decided 2026-11-18: the sparse interface stays as published (tensor annotations
  with a pattern and a layout, `sc.pack`, `sc.values`, `to_dense`, `sc.sparsify`, and per-leaf
  header tables for the leaf's own layout), and changes to it after the tag are ABI changes; no
  benchmark kernel is slower than at `e7f80e1f` without an explanation ([#481]); and the chain
  M=9 Hessian stage keeps the straight-line build accepted in [#214], with its operation count and
  build cost left to [#427] after [#75].
- What the tag freezes, listed 2026-11-25. A change to any of these after the tag is a breaking
  change:
  - the default entry signature and the typed workspace struct ([#372]), and the `casadi=True`
    entry;
  - the C type of a leaf for each dtype, and the per-leaf header tables of sparse leaves;
  - the sparse interface, as the conditions above list it;
  - `scaly.linalg`: `solve`, `solve_triangular`, `cholesky`, `ldl` and `lu_factor`, their
    keywords (`assume=`, `ordering=`, `lower=`) and the int32 status;
  - the rule signatures of `sc.custom_derivative` (`jvp`, `fwd`, `bwd`, `tangent`);
  - `sc.scan` and `sc.while_loop` with `max_trajectory=`, and `sc.cond`;
  - `sc.extern` and `sc.CLibrary`;
  - the builder for optimal-control problems ([#88]);
  - the target description of decision 15, if [#492] makes it public before the tag.

  Everything under `examples/` stays free to change, the generated solvers included.
- An issue is one coherent result with one capability milestone. Work is not planned as parent
  issues with sub-issues. *Replaced 2026-11-25: "parent issues keep their place; a release
  milestone goes on the leaves".*

The current milestone and issue states are tracked in GitHub. This paragraph preserves the
release decisions; it is not a separate completion checklist. Release execution is tracked in
[#85].

### After 0.2.0

Directions recorded 2026-12-28. None has a design yet. [#746] and [#748] each list what a
maintainer must settle before the issue is split into work.

- **A suite of generated solvers ([#746]).** Quadratic programs, second-order cone programs, a
  nonlinear interior-point method and sequential quadratic programming, each for dense, sparse
  and multistage problems. The seeds are `examples/piqp_scaly` and the nonlinear interior-point
  prototype of the Radxa study, which ran within 1.18 times of hand-written C on one Cortex-A55
  core. 0.2.0 keeps its generated solvers in `examples/`. This direction ships them, and first
  needs decisions on packaging and naming, on the structure the solvers share, and on how many of
  their tests run on pull requests ([the test budget](../../docs/dev/contributing.md#tests-for-a-generated-solver)).
- **SIMD and several cores for `vmap` on the CPU ([#748]).** Sampling controllers on small ARM
  boards run 20 to 100 times slower through today's `vmap` lowering than hand-written NEON on
  four cores. The capabilities it names are lanes across samples, vector math on AArch64, fusing
  a rollout with its weighted average, float16 state, and threads across samples.
- **The GPU milestone ([#109]), with a narrower target.** It aims at desktop and Jetson-class
  NVIDIA GPUs, and no longer at the GPUs of small embedded boards: on the Radxa Zero 3W, four
  Cortex-A55 cores beat the onboard Mali-G52 at every sample count from 256 to 65,536, through
  OpenGL ES, Vulkan and OpenCL alike. Sampling on such boards is [#748]'s.

## Rules for every item

- The whole suite, `uv run ruff format`, `uv run ruff check`, `uv run ty check`, the import-layer
  and public-name tests. A new module gets an `IMPORT_LAYERS` entry, a one-line docstring and a line
  in the package map of `docs/dev/codebase.md`.
- Before an item changes an IR, AD or codegen path that only a benchmark exercises, copy a small
  reproduction into `tests/` (AGENTS.md). Every new gate is shown to fail by perturbing what it
  checks.
- Look in devrush's tests and examples for the feature the item adds, and port the ones that show
  it working (see [Devrush as a source of tests and examples](#devrush-as-a-source-of-tests-and-examples)).
- C snapshots stay byte-identical unless the item says it regenerates them, and a regeneration comes
  with the reviewed diff and measurements of source size, generation time and run time on the
  benchmark problems.
- A new op is added to the elementwise table or to one of the families above, never as a one-off;
  [#38]'s coverage test lists every op in every pass.
- The pull request that finishes a user-visible feature ships its guide page and API entries.
  Anything unfinished stays out of `docs/`, filtered from the API page, and free of roadmap wording
  in rendered docstrings.

## Foundations

0.1.0, except [#64], which is in 0.2.0. Each item is small and removes a class of bugs the later
tracks would multiply.

**[#9]. Lowering becomes a package.** Split `passes/lowering.py` into
`passes/lowering/{ctx,elementwise,movement,reduce,contraction,calls,gather}.py`, registration
unchanged, and refuse a second `@lowers` for one op. Delete the unused multi-index `VIEW` door
(`program.py:320`'s `rank` attr, the per-component branch at `program_spec.py:76`, the renderer
error at `c.py:336`): the emitter keeps a view a single index expression. Snapshots byte-identical.

**[#10]. Callees keyed by identity, and one name authority.** Verified on main:
`_ensure_callee` stores procedures in `ctx.callees[callee.name]` and `_lower_call` deduplicates
invocations by `(callee.name, arg_names)`. Two different Functions named `f` (or two decorated
lambdas, both `<lambda>`) therefore share one procedure, and the second silently returns the first's
result. Key procedures, invocations, `solver_fns` and solver-oracle references by Function identity,
and map each to its emitted symbol in one place. Replace `utils/names.py::c_ident`'s five reserved
words and `passes/program/_common.py::allocated_name` with one `NameScope`:

- a program scope seeded with C23 and C++ keywords, reserved patterns (leading `_[A-Z]`, any `__`),
  libm and libc names including the `f` variants, the ABI parameter names and generated globals
  (`k{n}` tables, vector typedefs, `SCALY_*` macros);
- the exported entry symbol kept exactly as given, with a clash raising (a Function called `log`
  collides with `<math.h>` today), and deterministic renames for internal `_raw` procedures;
- a child scope per procedure for parameters, buffers, loop variables and temporaries, used by
  lowering's `i_{name}` loop variables (they collide with an input called `i_y`), `hoist_invariant`,
  `widen_ranges`, `hoist_reciprocals` and the renderer's `_h{n}` temporaries, which closes the
  collision guard C-53 left open;
- a header scope seeded with C++ keywords for `abi.buffer_idents` and `cpp._sparse_namespace`.

Tests in `tests/codegen/test_name_clash.py`: two same-named callees called on the same arguments, a
Function named `log`, input `i_y` beside output `y`, inputs named `new` and `default`, a self-named
sparse output in the `.hpp`.

**[#60]. Interning sets fields once, floats are keyed by bits, and constants are frozen.** On an
intern hit, `Expr` and `ProgramNode` return the cached node and the dataclass `__init__` then
reassigns every field, so a later construction replaces `value` and `attrs` and resets `_key_cache`.
`Expr.const` keeps the caller's array, so mutating that array changes an interned node.
`ir/program.py::_attrs_key` keys floats by value, so `const_float(0.0) is const_float(-0.0)` and a
constant's sign can flip. Use `@dataclass(init=False)` and set fields only on a miss, in both
dialects; encode floats by their bits in both `_attrs_key` functions (signed zeros stay distinct, a
NaN attribute matches itself) and key bools, ints and floats by kind, so `1`, `True` and `1.0` are
three nodes, NumPy's scalars included (devrush found a hit turning `take(fill=0.0)` into
`take(fill=-0.0)` in an existing Function, and `1` into `True` in a program node); copy and
freeze constants, index tables and patterns (`writeable=False`) and freeze `attrs` mappings. A
determinism test forbids module-level counters in `src/`, since generated names must stay
content-derived.

**[#61]. Refuse what silently computes wrong results at the boundary.**

- `CompiledFunction` converts every input to float64, and `L.flatten_numerical` casts a float to an
  int without complaint. Until [#56], lowering and the JIT raise for any *input or
  output leaf* that is not float64. Boolean and integer values inside a function stay allowed, so
  [#30] is not blocked.
- `SOLVER_CALL` has a hard-wired zero derivative in `ad/forward.py`, `ad/reverse.py` and
  `ad/sparsity.py`. An active derivative through a solver raises instead. Solver derivatives through
  the implicit function theorem come later with their own design.
- [#65] replaces the earlier `fmin`/`fmax` choice with NaN-propagating elementwise extrema,
  so folding and generated C both follow `np.minimum`/`np.maximum`.

**[#16]. An immutable concrete function.** `Function.build` traces a callable using explicit
annotations. `ConcreteFunction.build` takes the resolved signature and existing expressions.
The constructor validates the expressions and records the solver descriptor and derivative role.
`_replace` validates copies and gives them fresh caches. `_from_exprs` handles flat lists of
expressions from internal builders.

**[#62]. Remove the GPU placeholders.** The `DeviceSpec` entries for cuda, opencl and metal,
`BACKEND_SUPPORT`, the `KERNEL`/`LAUNCH`/`BARRIER` program ops, and the range kinds `THREAD`,
`LOCAL`, `WARP` and `GROUP_REDUCE` exist only to raise "deferred". `GLOBAL`, `REDUCE`, `VECTOR`,
`SERIAL` (the `range_` default, used by `widen_ranges` for its chunk loop) and `UNROLL` stay. [#109]
defines what a GPU target needs, and it should not inherit guesses.

**[#38]. Verification, op coverage, and no recursion.** `verify_expr` is never called in the
pipeline, and `SLICE` and `SOLVER_CALL` have no verifier rule. Run it when a Function is built and
before lowering. Add one test that classifies every `ExprOp` in the verifier, forward and reverse AD,
`ad/sparsity.py`, the support rules (after [#40]), lowering and (after [#64]) the graph digest, so a
new op cannot be half-wired, and that no pass names an individual member of the elementwise table.
Make `ad/sparsity.py::_depends_on`, `_jac_mask` and `Expr.structural_key` iterative: devrush found
800 unrolled Euler steps overflow the Python stack in walks of this kind.

**[#26]. Accumulating scatter.** The `SCATTER` docstring says repeated indices accumulate, but the
builder rejects them (`expr.py:688`) and lowering overwrites. Accept duplicates. Lowering keeps
today's plain store loop when the indices are unique (so results stay bit-identical, including
signed zeros) and emits an accumulate loop, summing in index order, when they repeat.
`segment_sum(values, ids, n)` is a builder over it, not a new op. `ad/reverse.py::_gather_vjp`
becomes one scatter (devrush: 1.3 s to 1.6 ms at n = 2000), `_unbroadcast` stops building
per-element `gather().sum()` stacks, and `combine_scatter_sums` accepts accumulate loops. This is
the first step of [#35]'s `SCATTER`: today's op is `SCATTER(zeros, idx, values, add)`.

**[#63]. The host and the compiler in the JIT cache key.** Absorbs C-85. `_compute_cache_key` hashes
the flag string `-march=native`, not the CPU it resolves to, and not the compiler. Hash the full
output of the `cc -march=native -dM -E` probe that `toolchain.native_recipe` already runs (the CPU
features and the compiler's version macros), the compiler's `--version` output and real path, and the
full command and effective flags, so a wrapper or a patched compiler at the same path still misses.
`Compiler` becomes a command tuple so [#82]'s `zig cc` drops in. Bump the cache version.

**[#64]. A JIT index key that skips lowering.** Today every warm process lowers and renders the C
before it can find its library (devrush: 1.4 s of a 1.8 s warm start). Add an index keyed on:

- `graph_digest(fun)` from a new `function/digest.py`, iterative and memoized per immutable
  Function, hashing each node's op, type (patterns by digest), name, lowering hint, value bytes and
  attrs through an explicit encoder (floats by bits, callees by digest, custom rules, solver
  descriptors, externs and their libraries by content) that raises on an unknown attr type;
- the scaly version and a digest of the installed scaly and plugin sources, computed once per
  process, since a codegen change no longer shows up in the key by itself;
- the render options and `BuildRecipe`, [#63]'s fingerprint, compile and link flags, the
  generation-affecting environment variables, and the libc version when `vector_libm="glibc"`.

The index maps to the rendered-C hash, which still names the artifact directory. Writes are atomic,
through `os.replace`, whose semantics also hold on Windows ([#84]), and paths in the index are stored
relative to the cache root;
a missing artifact behind a valid index entry is rebuilt; `invalidate_cache` neither renders nor
reads the index: it moves this process's next build of the Function to a fresh path and deletes
nothing. *Replaced in the compiler run, 2026-11-10: "`invalidate_cache` uses the index instead of
rendering", because deleting a shared cache entry broke other processes compiling or loading it
([#193]), so invalidation no longer needs the entry's key at all.* Test: a subprocess with a different `PYTHONHASHSEED` loads from the cache and never
calls `lower_function`.

Devrush built this key (`codegen/structure.py`, its "JIT finds a library from the graph"), and two
reviews of it found fifteen ways for one key to cover two renderings. Each is a test here: a pass
inserted in the pipeline; an option read while rendering; a source file replaced with its
modification time kept, or edited before scaly loads; stale bytecode; a symlink or directory
swapped under a live process; a rule that carries state (a closure, a bound method, a partial); a
wrapper carrying a scaly function's name; a dtype equal by name to another C type; a class defined
inside a function; nodes numbered by object address. Where the digest cannot be sure, there is no
key and the Function renders as today. A `SCALY_JIT_KEY=verify` mode renders on every hit and
raises when the rendered C, the workspace size or the link flags differ from the entry's; CI runs
the suite under it. Devrush measured a second process's first result from 1.3 s to 0.17 s on its
IPM solvers, with the digest about 1% of a render.

## One AD engine

0.1.0, except [#73], which can land independently of the loop compiler release. The maintainer's four-step plan, with the
details filled in.

**[#15]. The differential harness, before any change.** A parameterized test under `tests/ad/`
comparing, for every `ExprOp`: the current single-seed `jvp` stacked per seed, the current
structural `jvp_many` with the fallback disabled where it is supported, central finite differences
on smooth domains, and the reverse product through `<Jv, l> = <v, J^T l>`. Nonsmooth points are
tested separately against the stated convention, and every unsupported op is listed and its refusal
tested, rather than skipped. Cover scalar operands, unequal broadcast ranks, empty dimensions, zero,
one and several seeds, repeated operands, the four `MATMUL` cases and every structural op. Extend
`test_joint_jvp.py`, `test_vmap.py` and `test_const_seed_bake.py` with nested calls, shared formal
symbols, several active formals, mixed constant and runtime seeds, zero-length maps, overlapping
windows, periodic and non-periodic tiles, local coloring and packed contributions, and compare a
baked constant seed with the same seed passed at run time. Prove the harness fails on a perturbed
partial and on a wrong seed permutation. The unrolled path is the oracle during the migration only.

**[#17]. One derivative-helper cache and one naming rule.** A new `ad/helpers.py` owns the key of
every derived callee: callee identity, requested outputs, active inputs, direction, seed count and
layout, constant seed bytes and dtype, custom rules, inherited lowering hint. Names are a readable
stem plus a digest of the key, checked for collisions and reserved through [#10]'s scope. Helpers
are built with [#16]'s `role`. Lowering reads the role to mark procedures that must not be
inlined, and `codegen/c.py` prints the mark; this replaces `_force_noinline_raw`'s
`"_fwd" in proc_name`, which also matches a user function called `car_fwd`. Byte-identical where
names do not change. The helpers themselves are stored in the callee's `_memo`, where
[#147](https://github.com/PREDICT-EPFL/scaly/pull/147) moved the four module-level weak tables;
`ad/helpers.py` owns the key and the name, not a cache of its own (decided 2026-10-09, replacing a
cache inside `ad/helpers.py`, so a helper lives exactly as long as its callee).

**[#18]. Call rules move to `ad/calls.py`.** `body_tangents`, `body_cotangents`, helper construction,
mapped seed layout, constant-seed baking, `_periodic_seed_tiles`, `_local_seed_colors` and
`_pack_jvp_maps` move out of `forward.py` and `reverse.py` into one module shared by both modes. No
behaviour change; snapshots byte-identical. This makes [#19] a rewrite of rules, not of call
plumbing.

**[#19]. One forward traversal with a leading seed axis.** Replace `_jvp` and
`_jvp_many_structural` with one iterative routine taking several outputs and a map from independent
expressions to seed tensors, so several active Function inputs need no joint vector. `jvp` adds a
seed axis of length one and removes it; `jvp_many` checks `(nseed, *wrt.shape)`.

- Structural ops shift their axes by one: `SLICE` prefixes `slice(None)`, `GATHER` offsets each
  seed by `input.size`, `TRANSPOSE` maps `axes` to `(0, *(a + 1))`, `STACK`/`CONCAT` add one to the
  axis, `SUM` reduces primal axes only. Remove the rank-4 cap in `_lower_transpose`, which already
  emits one range per axis, since the seed axis adds a rank.
- `MATMUL` keeps the seed axis as a batch axis. Until [#67] adds batched matmul, fold it into the
  matrix dimension: the left term as `dA.reshape(s*m, k) @ B`, the right term by arranging `dB` as
  `(k, s*n)`, multiplying by `A` and restoring seed-major order. This deletes
  `_jvp_many_matmul_left/right`'s per-seed Python loops.
- `_seed_axis` stacks `nseed` references to the primal and inserts missing broadcast dimensions.
  Nothing needs the copies for correctness; broadcasting already works, and scalars already skip the
  stack. The copies were free on the scalarized tape and cost `nseed` copy loops under block
  lowering. Replace it with an alignment helper returning shape `(1, *missing_ones, *shape)`.
- Callee bodies are differentiated with the same traversal through `ad/calls.py`, instead of the
  per-seed unrolling inside callees today. Constant-seed baking, periodic tiles, local coloring and
  packing stay, as schedules around the one engine.
- Zero tangents are structural: a known zero never builds `0 * x`, which the QP affinity proof would
  read as a dependence. Integer and boolean values have no tangent at all, which is different from a
  zero tangent. Zeros, ones and seeds take the primal's dtype.
- Delete `_JVPManyUnsupported`, `_jvp_many_structural`, `_jvp_many_unrolled` and
  `SCALY_STRICT_JVP_MANY` (step 3). A missing rule raises with the op and the callee named; nothing
  catches it and unrolls.

Regenerates snapshots where seed broadcasting changes the C.

**[#20]. A shared table of partials, and reverse-mode cleanup.** A new `ad/rules.py` maps each
elementwise op to a function returning its local partials for the requested operand positions,
built lazily (an inactive exponent must not build `log(x)`). The table is the elementwise table of
decision 2: one row per op also gives its NumPy fold and its C spelling by dtype. Forward contracts
partials with tangents; reverse multiplies by the cotangent and reduces broadcast axes. An entry may
prescribe a stable contraction form, as division does today (`(dx - y * db) / b`), so the
finite-scale cases in `test_joint_jvp.py` keep passing. Structural ops keep explicit pushforward
and transpose rules in their mode modules. The helper that applies a partial to a cotangent is also
where masked cotangents live once `SELECT` lands ([#30]). `vjp_many` has
already left the public API in [#57], before 0.1.0.

**[#21]. Independent differentiation inputs and `sc.stop_gradient`.** Expression derivative
builders accept any result expression, but every `wrt` must be an independent input created by
`sc.sym` or a Function declaration. Computed expressions, slices and constants raise a clear
`ValueError` in both modes, dense and sparse derivative builders, and sparsity analysis, including
empty shapes and zero seeds. An unused independent input still has a zero derivative. Partial
derivatives state what is held fixed through separate Function inputs. A Newton step in a carry
body defines its energy as a Function of state and parameters, then calls the state's gradient
and Hessian Functions with the carry slices. `sc.stop_gradient` explicitly treats its value as
constant in derivatives and sparsity without changing its evaluated value or generated C.

Revised 2026-10-22 during maintainer review. This replaces the planned devrush stand-in
substitution for intermediate `wrt`s: its implicit choice of what stays fixed depended on the
recorded expressions and surprised users. The Newton case works with explicit Function inputs,
so arbitrary intermediate selections and preserving them through mapped views are not required.

**[#22]. `sc.custom_derivative` with residuals.** `sc.custom_derivative(fn, jvp=, fwd=, bwd=,
sparsity=)` returns a new Function through [#16]'s constructor; the rules are fields, never set
afterwards. A JVP rule takes primal inputs and tangents. The reverse rule is JAX's `custom_vjp`
pair: `fwd` takes the primal inputs and returns the outputs plus residuals (a factorization, a loop
trajectory), and `bwd` takes the residuals and the output cotangents. The residuals are results of
the same invocation (decision 7), so the primal computes them once; they keep their dependence on
the inputs, since freezing them gives wrong Hessians. Every derivative of a Function body goes
through `body_tangents` and `body_cotangents`, so `CALL`, `LOOP` and the map case all honour the
rule, library Functions included. Tangents the rule never reads are not built, so an implicit solve
does not differentiate a factorization. Several seeds call a single-seed JVP rule through one map
over the seeds. Nested differentiation differentiates the rule graph. Declared sparsity becomes
pattern blocks at construction, which `ad/sparsity.py` reads without importing Function; without a
declaration the pattern is dense. A sparse output's stored pattern needs no rule: it is part of the
declared output type. Tests: randomized linearity and duality of the rules, forward over reverse,
forward over forward, and a solve whose derivative reuses its factorization. Devrush measured an
implicit-rule gradient of a solve 5.6 times faster than differentiating through the steps, and
exact.

**[#73]. Reverse mode keeps the call boundary.** Reverse mode through
`CALL` inlines the callee's adjoint by substitution today, so no call survives. Emit one adjoint
helper call per invocation instead, sharing the cotangents of sibling outputs, and route map
adjoints through the accumulating scatter, which also handles stride-0 and overlapping windows.
Lowering decides whether to inline a small helper. Measured on every benchmark problem. A call's
value and its derivative compute the callee's forward pass twice today (devrush's DiffMPC episode
ran in 200 ms against 161 ms without the duplicate); [#90] shares it, through the residual
machinery of [#22].

## Dtypes and the scalar vocabulary

Milestone 1, except [#65], which landed in the compiler run. On main float32 is a type nothing
honours: `x_f32 * 2.0` raises, AD builds
float64 zeros and seeds, a float32 function reads `float` values through `double*` and calls double
`sin`, and neither dialect has a cast, comparison or select.

**[#25]. One coercion rule.** A helper `_coerce(x, like)` in `ir/expr.py`, used by every builder and
operator. Python scalars are weak and take `like`'s dtype: a Python int with a range check, and a
Python float beside an integer expression raises. NumPy scalars and arrays are strong and must match.
Mixed expression dtypes raise and ask for `sc.cast`. `sc.const(ndarray)` keeps the array's dtype,
which changes `sc.const(np.arange(3))`; lists and Python scalars stay float64. Numerical calls accept
`np.can_cast(src, leaf, "same_kind")` and raise otherwise. `Expr.__bool__` raises and points at
`sc.where`: comparisons raise today because `Expr` has no comparison operators, but a bare `if x:`
is silently true. `==` stays identity because interning depends on it, and `sc.equal` compares
values. Symbolic calls check dtypes, not only shapes. Integer indexing accepts NumPy integers
(`x[np.int64(2)]` is refused today).

**[#30]. Predicates, select, cast.** Rows of the elementwise table in both dialects: `LT LE EQ NE
AND OR NOT ISFINITE SELECT CAST`, plus integer `FLOORDIV` and `MOD` with NumPy floor semantics.
Predicates are boolean and not differentiable; `CAST` keeps its derivative only between float
dtypes. A float-to-integer cast of a value out of range, infinite or NaN follows the target's C
conversion, undefined in standard C, at no extra cost per cast; constant folding leaves such a cast
unfolded so the target evaluates it ([#365], decided 2026-11-18). Defining it more strictly than C
was rejected: results would stop matching the processor's documentation. The C renders operators,
`?:`, `isfinite` and casts; `isfinite` makes `-ffast-math` unsupported, which the toolchain asserts.
`scalarize` accepts int64 and bool along with float64: its gate exists because narrower stores round
or truncate, which cannot happen for these. `sc.print` gains its integer and boolean formats here.
The AD half waits for [#20]: `SELECT` forward selects tangents, reverse sends `where(c, t, 0)` and
`where(c, 0, t)`, and [#20]'s masked-partial helper keeps a NaN partial of the unchosen branch
(`sqrt` at 0) out of the result. Sparsity and support take the union of branches, and the QP
affinity proof treats a select condition as nonlinear; devrush's proof accepted `|x|` as quadratic
because its pattern ignored predicates. Inside a loop, when one branch is a load that cannot fault
and the other is no work, lowering computes the branch before the select: C does not evaluate the
untaken side of `?:`, so the compiler cannot hoist the load and keeps a branch in the loop (devrush:
a masked product 2.6 times faster).

**[#65]. Nonsmooth derivatives and extremum reductions.** Ties split equally, `floor` and `ceil`
have zero derivative, and `abs` has `sign(x)` with `sign(0) = 0` (main's `x/|x|` is NaN at 0).
`max` and `min` as `REDUCE` kinds; `argmax`, `argmin`, `norm_inf` and `norm_1` as
builders; full reductions now and over axes once [#66] lands. `max` and `min` propagate NaN, so a
convergence test on a NaN residual fails; a NaN-ignoring pair like NumPy's `fmax` and `fmin` may
come later ([#478]). They lower to [#45]'s accumulator form with a select;
lanes come from `widen_ranges` and later [#71], not from devrush's hand-written four-lane code.
*Replaced 2026-11-18: the names `reduce_max` and `reduce_min`, which landed with [#65], become
`sc.max` and `sc.min`, and `vec` becomes `ravel` ([#479]): public names follow NumPy wherever it
has one.*

**[#55]. float32 through lowering and the program passes.** Fold constants in the node's dtype
(`passes/arith.py`, `fold_arith`) and render float32 literals as `%.9g` with an `f` suffix; never
pass int64 constants through `float(v)` (`lowering.py:492`). libm names by dtype (`sinf`, `fabsf`,
`fminf`) and integer `abs`/`min`/`max`. The scalarize gate admits float32 once folding keeps each
store's rounding. `widen_ranges` handles float32 lanes. (`coalesce_stores` and `STORE_PAIR`,
which this item was to generalize or pin, were retired by [#703].) `pack_workspace` spills float64 buffers only.
Typed spilling is deferred to [#56] so that one layer owns the workspace format.
`ProgramNode` loses its float64 default so every implicit double shows up, and `verify_program`
checks that loads and stores match their buffer's dtype. Integer sums use integer accumulators.
Tests: a float32 twin of every op test against NumPy float32 with ulp tolerances.

**[#56]. A typed entry signature and workspace.** `codegen/abi.py::c_api_signature(fun)` replaces
the constant `C_API_SIGNATURE`. All float64 (leaves and every buffer the workspace holds): today's
signature and `double* w`, unchanged. All float32: `const float** arg, float** res, float* w`.
Anything else: `const void** arg, void** res, void* w`, with one cast per leaf in the prologue
(defined, because each pointer came from an object of that type) and a byte-addressed workspace in
which `SZ_W` counts bytes. This also enables spills of the non-float64 buffers left on the stack
by [#55]. In every workspace each spilled buffer starts at a 64-byte offset, with
the padding counted in `SZ_W`. Nothing runs faster for it yet, because the vector typedefs are
`aligned(8)`; it fixes the layout once for [#71]'s alignment measurement. Settle the
C spelling of that workspace in the header (a caller `malloc` or a union) with a test compiled under
`-fstrict-aliasing`. `int32_t`, `int64_t` and `bool` leaves cross as themselves (`<stdint.h>`,
`<stdbool.h>`). Headers and the C++ `Buffer<T, ...>` follow; the JIT passes `c_void_p` pointers and
allocates outputs in the leaf dtype. The CasADi layer and the solver wrappers (`codegen/solver.py`
and each plugin's `render_wrapper`) stay float64 and raise otherwise. `docs/dev/versioning.md`
states the rule as the stable signature. This removes [#61]'s guard and is the float32 parity gate:
every op test passes in float32, plus one float32 C snapshot. *Replaced in the compiler run,
2026-11-10: "enables spills of the non-float64 buffers left on the stack" for every function, by
spills of every dtype only in a byte workspace. A float64 or float32 workspace holds only its own
dtype, so the signature depends on the leaves alone and never on a spill decision or the frame
budget. Large temporaries of another dtype in a uniform function stay on the stack.*
*Replaced 2026-11-18 by decision 11's typed workspace struct ([#372]), which sends temporaries of
every dtype to caller memory; the signature above stays only where [#372] keeps a `void* w`.*

## Tensor core and the loop compiler

[#27], [#45] and [#76] are in milestone 1, the tensor lane, [#69] and [#71] in milestone 2, and
[#34] and [#74] in milestone 3; [#13] shipped in 0.1.0.
This track absorbs [#69], closes C-79's follow-up and deletes C-43's layout rules.

What main supports: `TensorType` has no rank limit, broadcasting is N-d, `transpose` takes any axes
at build time and stepped slices lower already. The limits are `matmul` (rank 2), lowering's
`TRANSPOSE` (rank 4), `SUM` (full reduction only), `vmap` (rank-1 outers, flat output) and
`jvp_many`'s rank-3 transpose. Downstream, every op is one flat loop with div/mod coordinates,
reductions accumulate into the output element, and matmul has hand-written layouts.

**[#27]. The loop-nest emitter and the iteration-plan interface.** `LowerCtx` gains
`nest(shape) -> (ranges, coords)`, `reduce(extents)` with bounds that may be expressions (sparse
rows need `rowptr[i]` to `rowptr[i+1]`), and `read(expr, coords)` returning a scalar program node.
These are the all-dense case of decision 5's iteration plans, so the interface takes access maps
that are affine or table-driven from the start, even though only dense ops use it here. A singleton
axis gets coordinate zero; a zero extent suppresses the nest, so an empty tensor emits no store. A
view index is the affine sum of strides times coordinates. A reshape after a transpose can leave an
index that is not affine in the consumer's coordinates; then the emitter uses quotient and
remainder on that axis only, or materializes the transpose, and a test pins which. This is
devrush's `delinearize_loops` idea done at emission, where the structure is known, instead of
recovered afterwards. Migrate elementwise ops, movement ops (`RESHAPE`, `TRANSPOSE`, `SLICE`,
`GATHER` through `index_at`), `STACK` and `CONCAT`; delete `_coord_p`, `_broadcast_index_p` and
`_flat_index_p`. A strided slice copy and a broadcasting elementwise op stay one flat loop with
quotient and remainder coordinates until [#71] (revised 2026-11-07 and 2026-11-09 on PR #275: as
nests, lanes store each row apart and the gathers reading the result back are replayed, chain M=9
1.4 times and unbumpercars C=8 1.07 times slower than flat). Tests: NumPy differential tests per op and shape class, transpose-reshape-slice
chains, empty dimensions. Gates: race-car N=200 within the C-79 limits, `test_fuse_ranges` and
`test_widen_ranges` still asserting the same properties, lowering time within 10%. Regenerates
snapshots.

**[#45]. Accumulators and the contraction schedule.** A reduction becomes `acc = identity; for k {
acc = acc op x }; out = acc`: `scalarize` learns `ASSIGN`, and `widen_ranges._ordered_reduction`
matches the new form. Empty reductions produce the identity. `SUM` and `MATMUL` (rank 2 as today)
move to it, and `_lower_matmul`'s layout branches and `_mm_accumulate` are deleted. The two C-43
layouts come back as one scheduling decision in `passes/lowering/schedule.py`: a unit-stride reduce
axis splits the neighbouring output axis into four `UNROLL` lanes with one accumulator each, and a
strided reduce axis goes outermost. Each output keeps the summation order of the reference schedule
(decision 13). Gates: npmpc N=12 and unbumpercars C=8 within 5% of the C-43 kernels. Regenerates
snapshots.

As built by [#45] (recorded 2026-11-11): the four lanes are written out during lowering under a
block range of the axis's own kind, each with its own accumulator and a tail range, instead of an
`UNROLL` range; the strided schedule carries its partial sums in the destination instead of
`ASSIGN` accumulators, because extra scalar assignments changed the automatic scalarization
budgets; and a reduce range with loaded bounds gets no lanes and no interchange until [#71]. The
run-time gate was not measured during the compiler run and is [#436].

**[#66]. Axis reductions.** `ExprOp.REDUCE` with `kind` (`add`, `max`, `min`) and `axes` replaces
`SUM`, a mechanical rename across `ad/`, `passes/expr.py` and lowering. `sum(axes, keepdims)`, `mean`
and `sc.diag` are builder sugar. AD: the reverse rule of an axis reduction is a broadcast, which
replaces [#26]'s interim `_unbroadcast` scatter. `A @ ones` and `ones @ A` fold to reductions, the
part of C-10 that waited for an axis reduction. A product reduction waits for a user: its derivative
at zeros needs the exclusive-product rule.
[#66] also covers max and min over stored entries, with absent entries included, moved from [#46]
because `REDUCE` with `kind` is introduced here.

**[#67]. Batched matmul.** `MATMUL` with NumPy semantics: leading axes broadcast, the last two
contract, rank-1 operands promote and drop as today. AD, sparsity (`_matmul_mask`) and
`_matmul_transpose_fold` generalize; [#19]'s folded seed-axis matmul becomes one batched node.

**[#68]. `einsum`.** A new `ir/einsum.py`: parse the spec with ellipses; extract diagonals for labels
repeated inside one operand (a gather, so `ii->i` and trace work); reduce labels that occur in one
operand only; contract operands pairwise, left to right, each pair as a batched `MATMUL` after
permuting to (batch, free, contracted) and reshaping; permute to the output. No contraction-order
search. Until [#69] lands, a transpose is a copy loop, so einsum is correct but copy-heavy; after [#69]
the transposes become index remaps.

**[#34]. `VMAP` folds into `LOOP`.** After [#31] and [#28]. `VMAP`'s attributes (`callee`, `length`,
`slice_size`, `starts`, `strides`, `output`) are a subset of `LOOP`'s, and a map is a `LOOP` with no
carry and no condition. Rename the op, and make `fuse_ranges`, `widen_ranges`, the periodic seed
tiles, structured sparse AD and the 14 files that name `ExprOp.VMAP` test "a loop without carries"
through one predicate beside `callees_of`. The forward and reverse rules become `LOOP`'s with no
carry, which removes a second invocation model and a second adjoint route. Snapshots byte-identical,
`vmap.c` included.

Custom-rule residuals keep their callee result indices among the stacked outputs. The trip count
and carry trajectories follow all callee results, so a mapped residual never selects the count.

**[#13]. Typed vmap.** The tensor track's leading-axis design merged with devrush's views plan and
the typed `vmap` design in `src/scaly/function/sugar.py`.
`sc.vmap(f, N)` returns a mapped callable whose call builds a map at the call site (a `CALL` would
hide the map from `fuse_ranges`, `widen_ranges` and structured sparse AD) and returns the callee's
result structure, each tensor shaped `(N, *shape)`. Argument resolution, first match wins:
`sc.window(x, start, stride)` for overlapping rank-1 windows (race-car's `(z, 0, 4)`);
`sc.broadcast(p)`; an array whose leading axis is `N`; the API-70 size rules. A view is read in
place by replaying its `SLICE`/`RESHAPE`/`TRANSPOSE` chain on `np.arange` to recover
`(base, start, stride)`, so the node equals the hand-written one and the C is byte-identical; a
non-affine view (`A.T`) is copied, which is semantics, not a fallback. A template callee is
instantiated from the resolved slice shapes. A sparse leaf mapped over `N` stages shares one local
pattern (decision 4's batch axes), once [#39] lands. It builds today's `VMAP` node, so it lands in
0.1.0; [#34] later turns that node into a `LOOP`, and lowering emits one loop
for all used outputs once [#28] lands, each used output being its own loop until then, as with
today's `vmap`. `vmap.c` stays byte-identical.

**[#69]. Fusion decided at lowering time.** The three cases of tinygrad's scheduler, applied in
`LowerCtx.read`, where consumer counts are known: movement ops are never materialized unless an
output or a non-affine composition requires it; an elementwise node with one consumer is inlined at
the consumer's coordinates; a node with several consumers, a call or map output, a scatter, a
reduction or an output is materialized. A producer read under a range it does not depend on is
materialized unless it is cheap, by the caps `fuse_elementwise` applies today. Fusion reads
iteration plans, not only consumer counts: a sparse producer is inlined only into a consumer that
shares its traversal, and otherwise kept in a workspace or materialized. The consumer-agreement
merge of tinygrad's `run_rangeify` (share a producer when all consumers index it the same way) is in
scope: devrush's many short IPM loops justify it (its IPM step is 213 loops, none above 5% of the
step, one pass per intermediate vector). `fuse_elementwise.py` and `inline_producer` are
deleted. Memoize `read` on `(expr, coords)`, since re-walking deferred subgraphs is what made
`fuse_ranges._rewrite` slow before. Gates from the old [#69]: race-car `SZ_W` zero at W = 1, chain M=5
workspace under 100k doubles (109,944 today), npmpc within 5%, `_assert_fused` still holds; plus the
IPM's KKT assembly in one fused loop, on a standalone assembly Function ported from devrush's
generated IPM as a test fixture, since generated solvers come after fusion. Regenerates snapshots.
`fuse_ranges`, `widen_ranges` and
`hoist_invariant` stay: inlining a scalarized callee into its mapped range is not something
lowering-time deferral can do.

**[#71]. Lanes over nests and block callees.** The `UNROLL` split for per-lane accumulators on any
reduction, including reduce ranges with loaded bounds, which get a remainder loop; `widen_ranges`
over nests and over the seed axis; float32 lanes (after [#55]); `fuse_ranges` inlining
non-scalarized callees, with loop order chosen by unit-stride accesses. The last part makes a `vmap`
of a matrix-vector product with one constant matrix run like a matrix product: the batch axis goes
innermost so the lanes run over it and the matrix entry is invariant (devrush's neural MPC case study
ran at 0.05 times PyTorch there). Gates: a `vmap` of a 12x512 matvec within 2x of the explicit
`X @ W.T`; the regressions C-79 left open (unbumpercars C=2, C=16, C=32 and the closed-loop function
evaluation), re-measured under the C-79 protocol. C-77 and C-79 close into this track; the C-79
design and gates are in `c77_c79_implementation.md`. Once lanes cover nests, measure alignment before changing
the 16-byte ABI: the C-79 benchmarks and the matvec gate on la015 (AVX2), and on an AVX-512 machine
if one is available, with every input, output and workspace buffer 64-byte aligned against every
pointer moved by 8 bytes. Aligning the buffers alone cannot help today, because unaligned loads cost
extra only across a cache line and sliced views, stage offsets and lane starts are rarely multiples
of the lane count. Under a few percent, keep the 16-byte ABI. Above that, raise the header and
`Buffer` alignment to 64, allocate 64-byte-aligned JIT arrays, start each unit-stride lane access on
a lane boundary in lowering and declare the alignment to the compiler. Stack-local buffers stay as
they are.
Lanes over nests also take back [#27]'s strided slice copies and broadcasting elementwise ops, which
stay flat loops until their nests no longer store rows apart before gathers read them back; gates:
chain M=9's and unbumpercars C=8's Hessians within 5% of the flat forms, measured with pipeline
resyncs (PR #275: chain M=9 2.1 million flat against 32.7 million as 7 x 9 rows; unbumpercars C=8
0.3 million against 22.8 million with nested broadcasts in the mapped network stage).

**[#74]. Predictable lowering of hand-written kernels.** Decision 14 as tests and the changes they
need. A register-blocked dense product written in Python (4×4 blocks of slices, a `LOOP` over the
`k` panels carrying the block accumulator) must lower to: the block as straight-line code over C
locals; the accumulator carry in C locals rather than workspace slots; slices read in place; a
packed layout the user materializes hoisted out of the loops; Function boundaries, loops and
lowering hints (`.scalar()`, `.block()`) kept. `restrict` goes on every pointer that no other
pointer of its procedure can overlap, and callers of the generated C promise the same of the entry's buffers. *Revised 2026-12-25:
devrush had measured it at 0.996 in geometric mean over 26 kernels on x86, so this decision was "no `restrict`". The
compiler rebuild measured a gain on ARM, and x86 is to be measured again (`internal/notes/compiler_rebuild_2026_12_25/design.md`).* Each property is a test on the generated C, and a small kernel library in
`tests/` (a 4×4 product, a panel Cholesky) is measured against the same kernels in BLASFEO.

**[#75]. Demanded entries.** The backward counterpart of support: which entries of a node any
consumer reads, computed in lowering, so a node is computed over its support intersected with its
demanded entries. Devrush's evidence: 984 entries computed where 527 are gathered, and a
parameter-dependent QP Hessian built dense every solve and then gathered (its QP Hessian investigation). It
generalizes [#46]'s sampled `MATMUL` adjoint to any producer of a gather. Devrush reached part of
this with rewrite rules in `passes/expr.py` (a gather read through a transpose, a slice, a sum, a
concatenation or a scatter, and a product with a mostly-zero constant placed as a scatter); its
IPOPT Jacobian of a mapped multiple-shooting chain ran in 0.39 to 0.42 of its time. Its cases are
the tests here, including the guards it found by measuring: a gather that repeats entries does not
distribute over a sum, and a computed part of a concatenation stays whole.

As built by [#75] (recorded 2026-11-19, PR #510): `passes/lowering/demand.py` walks back from the
outputs through the access maps `LowerCtx.read` evaluates, and a stored dense value is computed at
its demanded entries when the loop over them pays: always for an axis reduction and a product with
a vector operand; for an elementwise value that calls libm when it skips a third of its entries;
for anything else, matrix-matrix products included, only when the narrowed loop needs no new
index table (indicative review timings on la015 found table-driven matrix-matrix products and
libm-free arithmetic slower than computing whole at 30% of the entries and above, and faster for
reductions and matrix-vector products at 54%). Support is not intersected with
demand: sparse values and seed-support plans compute all they store, and a dense known zero is
still multiplied, as documented. A selected concatenation reads a computed part from storage.
Taking scattered values straight into their reader, without the dense buffer, is not done.

As built by [#427] (recorded 2026-12-02): a gather that alone reads a sum of scatters into zeros,
through deferred movement and without repeating an entry, stores each scattered value that lands
on a read entry straight into its output through composed tables, and the values landing nowhere
are not computed. `fuse_ranges` stores the entries of a fused output that depend on no stage
beside the stage loops instead of giving up. The narrowing thresholds are measured
(`hessian_assembly_2026_12_02/` in git history): a table-driven loop pays for an elementwise value
at a twentieth of its entries, for a matrix-matrix product at a tenth, as one scalar dot per entry,
and for an axis reduction, a product with a vector operand and a gathered sum of scatters at any
fraction. The chain M=9 Hessian takes 46,736 operations per stage, 0.90 MB of C and 251 µs on
la015. Sparse compact maps and in-place carry bodies stay whole (no benchmark kernel has either),
and seed-support plans go to [#71]. A gather evaluated inside its reader still reads the dense
buffer.

**[#76]. Frame budget.** As the todo describes. It can land any time after [#9]: a budget computed
over the final program stays valid as the schedules change.

Out of scope: `dot_general`, an einsum op, multi-index views, a product reduction, a device scheduler.

## Signatures and templates

0.1.0, except [#44] (sparse, after [#43]) and [#58] and [#59], which are not yet scheduled.
Decision 12 and the [functions guide](../../docs/guide/functions.md) define the signature and
instance model. Devrush's template work gives test cases and naming
tokens (`internal/notes/function_templates_plan_2026_09_27.md` on that branch); its object model,
with a `ConcreteFunction` subclass and 21 graph attributes forwarded through `__getattr__`, does
not apply.

**The instance model.** A `Function` is a body plus a declaration whose leaves may be
holes. It owns one `ConcreteFunction` per binding, which is everything that reaches C; a fully
declared Function has one instance, traced at the decorator and named after the function. The
compiler consumes only instances. Derived functions (the derivative wrappers, `vmap`, solver
descriptors) are made with `lift`, whose transform runs per source instance. A leaf whose pattern
is not known statically has the numerical type `np.ndarray | scipy.sparse.sparray`, so its
sparseness need not be declared, and a numerical call on a sparse output returns the union.

Dense annotations keep their NumPy type even when the shape or dtype is open. `AnyTensor`
allows both dense and sparse arrays. Derivative results and seeds use the numerical union unless
every candidate tensor on the relevant side of the signature is dense. Forward derivatives
inherit the result type. Gradients and adjoints inherit the input type. Selecting a tensor by
name cannot narrow a mixed signature statically. Bare calls and inferred results may still
use `Any`, which can match a dense overload even for sparse values ([#381]).

**What a binding carries.** Each bound tensor has a shape, dtype, differentiability flag
and stored pattern. The signature records the buffer layout separately. A dtype hole binds from an expression's dtype or a NumPy argument's ([#25]'s rules); a
pattern hole binds from a sparse expression's type or from a SciPy argument, and a dense argument
binds no pattern. Because patterns are interned, the key hashes in time proportional to the number
of leaves. Differentiability is declared, never a hole.

**[#7]. The declaration surface.** `@sc.function` reads annotated parameters and an optional return
type. `Tup` groups leaves and `tup` constructs a tuple result. For runtime declarations,
`Function.build` and `extern` take the same annotations, including `Tup.of(*fields)`. Inferred results keep the
function name for one leaf and use `out0`, `out1` and so on for several.

The `sc.CStruct` marker on a `Tup` requests a grouped C entry for the exported function.
See [records and grouped arguments](records_and_grouped_c_2026_12_16.md) for the
Python record experiments and the decision to keep tuple values in Python.

**[#8]. Parameter lists and zero-input functions.** `Function[Parameters, Result]` carries two
declarations. Each projects to symbolic and numerical types through `Dual`. A parameter list
has up to eight annotated parameters. Seeded modes append one parameter. A call with no arguments
is numerical, and `f.symbolic_call()` is the symbolic spelling. The static tests live in
`tests/typing/` and run under `ty check --error-on-warning`.

**[#11]. Instances, holes and names.** A declaration can leave shapes, dtypes and storage
patterns open. Tracing supplies missing result types. Use `instantiate` to bind a declaration for
ahead-of-time export. Bare functions infer their arguments from calls. A zero-parameter function
is fully declared and traces at decoration time ([#115]).

The declaration determines whether the instance name needs a suffix. Tokens encode dimensions
(`3x4` or `s` for a scalar), dtype (`f32`, `i64`), pattern (`p` and eight hex digits) and nesting
(`t` and six hex digits). Names avoid the double underscore reserved by C++. A collision raises.

**[#12]. Lifted derivatives.** The derivative wrappers use `lift` to cache each transformed
instance. Seeds and multipliers inherit the full tensor type. A forward seed of a float32 input
is float32. A sparse input supplies the seed pattern, and a sparse output supplies the
multiplier pattern. `of` and `wrt` default when unique. Binding checks inferred names.

**[#44]. Pattern holes and the numerical fast path.** A numerical call with a SciPy argument
canonicalizes it and digests its pattern to find the instance, which is O(nnz) per call; a concrete
sparse leaf also accepts its values vector directly, which is the fast path. With [#42].
Use `SparseTensor` to require a stored pattern or `AnyTensor` to also accept dense storage.
Both take an optional shape and bind the pattern and dtype at the call. The default
sparse layout is CSC. `instantiate` binds the declaration with a concrete `TensorType`.

**[#511]. Dtype holes.** `DenseTensor` and `AnyTensor` take their dtype from the call.
Use a `TensorType` to fix it. Each leaf
binds its own dtype: from an expression's dtype, a NumPy argument's, or a Python number's as
`np.asarray` reads it (float64, int64 or bool), since a hole has no dtype for a weak scalar to take.
Nothing ties two holed leaves together: the body is traced with the bound types, so a body that
combines a float32 leaf with a float64 one without `sc.cast` raises [#25]'s mixed-dtype error and no
instance is made. An integer binding gives the instance a concrete integer `TensorType` would:
integer arithmetic, mixing refused without a cast, a zero derivative with respect to that leaf.
An instance name has no dtype token when every dtype hole binds float64, and otherwise one token
per dtype hole, `f64` included, so two bindings never share a name. Seeds and multipliers whose
dtype is open take the bound source's dtype, as [#12] says.
A `TensorType` remains concrete. Only declarations can leave dimensions, dtype or pattern open.

**[#58]. Function-level `sc.jvp` and `sc.vjp`.** Arity ladders, built through `lift` and
`Function.build`, so AD-built callees keep their signatures and stop being `Any`-typed at run time. After
[#19]. Closes [#13]'s second half, as recorded in `refactorings.md`.

**[#59]. npmpc template example and the functions guide.** As the todo says, plus the template page
of `docs/guide/functions.md` that D-32 left out.

Overloads under one name, constraints on holes and static Python arguments remain deferred ([#86]). Closures and factory functions cover the last today.

## Sparse tensors

Milestone 1; [#44] and [#48] join a release when they fit. Decision 4 and decision 5; the
alternatives and the review that chose this design are
in the design note's "Sparsity" and "Sparse lowering" sections.

**[#39]. The stored pattern in `TensorType`.** `TensorType(shape, dtype, diff, pattern=P)`. `P` is a
canonical pattern over the last two axes, immutable, interned by content with a digest computed
once and compared by identity; `ir/expr.py::_attrs_key` keys it by identity instead of hashing index
arrays per construction. It lists the stored coordinates, explicit zeros included; everything else
is identically zero. Leading axes are batch axes sharing the pattern, which is how seed axes and
mapped outputs carry sparse values: `shape = (*batch, m, n)`, `storage_shape = (*batch, nnz)`.
`shape` and `size` keep their mathematical meaning. The existing `SparsityPattern` keeps its
arbitrary order for derivative outputs until [#48] and gains a canonicalization that returns the
canonical pattern and the value permutation. Each op's pattern rule is fixed, like its shape rule,
and shared with [#40]'s support rules restricted to sparse operands: union for addition and
subtraction, intersection for multiplication, the Boolean product for `MATMUL`, unchanged for
zero-preserving unary ops. A dense operand counts as every coordinate, so storage never depends on
values: `x + 0` for a sparse `x` has a full explicit pattern and `x * 0` keeps `x`'s pattern. A
`MATMUL` of a sparse matrix and a dense vector is dense. An op whose rule gives no pattern raises on a sparse operand at
construction (`exp` of a sparse matrix asks for `to_dense()`), and the verifier enforces the same.
`structural_key`, `substitute` and the verifier include the pattern. The 89 places on main that
assume `size` equals buffer length get a storage size; a missed one is a wrong address, so the audit
is a list in the pull request. Main removed an inert `TensorType.sparsity` as C-84; this one has a
meaning from its first commit.

**[#40]. Support on every node.** `Expr.support`, computed lazily, iteratively and cached per node,
never part of the intern key; `None` means any entry may be nonzero. One rule per op, defaulting to
`None`, so a missing rule is sound and only imprecise: the image under the static coordinate map for
movement ops, `GATHER`, `SCATTER` and `CONCAT`; union for `ADD`, `SUB`, `MAXIMUM`, `MINIMUM` and
`SELECT` (per entry when the condition is constant); intersection for `MUL`; the numerator for
`DIV`; unchanged for zero-preserving unary ops; the projection for `REDUCE`; the Boolean product for
`MATMUL`, computed with SciPy; for `CALL` the callee's own support, tiled over stages for maps,
and with [#221] the callee's support under its arguments' support; a fixed point over carries for `LOOP`. Constants give their nonzero entries and a sparse type bounds the
support by its pattern. Uses: `passes/expr.py::_is_zero` becomes "support is empty" and disjoint
products fold; `ad/sparsity.py` consults support in `MUL`, `DIV`, `SELECT` and `MATMUL`, so a dense
constant with zero blocks no longer gets a dense Jacobian. Relations cover stored coordinates and
the declared (or, undeclared, dense) rows of functions with custom derivatives and everything
downstream of them, never `expr.size` rows. *Replaced in the compiler run, 2026-11-10: "keeps its
relations only over each node's nonzero entries", because a registered custom derivative may be
nonzero where the value is identically zero, and filtering by value support made sparse and dense
Jacobians disagree.* Scalar expansion skips known zeros ([#276]) but still
writes every output entry; loop code evaluates them, so `[0, 1] / [0, 0]` gives `[0, inf]` expanded
and `[nan, inf]` as a loop, and the lowering page says so. A `PRINT` whose value only feeds a
product folded to zero disappears with it. A randomized
harness checks soundness: random values on random patterns, and every entry outside the support is
zero. Simplification over the reals already treats constant zeros as strong (`x * 0` folds to `0`
in `passes/arith.py`); the guide states that a sharper analysis may remove a NaN from a product with
a structural zero.

**[#41]. No work proportional to a matrix's full size.** A gate test builds, analyses,
differentiates and lowers a 10⁵×10⁵ matrix with 10⁶ entries under fixed time and memory limits.
What it catches on main today: `zeros_like` builds a full array, `passes/expr.py::_evaluate` folds a
scatter of constants by allocating the full shape, `ad/sparsity.py` allocates CSR row pointers of
length `expr.size`, transpose and slice rules build `arange(size)`, `_matmul_mask` enumerates the
dense contraction domain, and constant hashing serializes full arrays. Uniform constants
(`CONST`'s uniform form) fix the first; each of the others gets its own fix in this item.
Every bitwise-uniform constant is stored as a scalar-backed view, whatever its size or how it was
built. A uniform `SUM` over more than 1,024 entries folds to the value times the count, which can
round differently from NumPy. A scatter of constants folds only when its result has at most
`max(1024, len(values))` entries. Constants are keyed by a 32-byte digest of their compacted bytes
([#301] adds a byte comparison on a match). Derivative relations are coordinate lists with their
logical shape; only their occupied rows and columns are compressed.

**[#42]. The sparse boundary.** A sparse leaf declares its pattern (or a pattern hole, [#44]) and
its layout: CSC by default, CSR, or a coordinate list in an order the caller gives, for solvers that
read triplets in their own order. The layout is a field of the leaf, not of the pattern, and enters
the instance key. `sc.const` accepts SciPy sparse arrays (copied, duplicates summed, indices sorted,
explicit zeros kept) and `sc.const(values, pattern=P)` in the pattern's own order. Two ops convert:
`PACK(values; pattern)` makes a sparse tensor from a values vector, and `VALUES(x)` exposes the
stored values; `to_dense` is a builder over `SCATTER` and `from_dense(x, P)`, a projection that
drops entries outside the pattern, a builder over `GATHER` and `PACK`. An explicit `sc.sparsify(x)`
compacts a dense-typed value over its support. Lowering, calls and maps allocate and offset by
storage size. A symbolic call requires the exact pattern; a numerical call canonicalizes a copy and
checks it. Outputs come back as SciPy sparse arrays sharing the pattern's read-only index arrays.
A leaf is declared as `Annotated[sc.AnyTensor, sc.TensorType(shape, pattern=P), name, sc.CSR]`. A sparse constant
is `PACK` over a dense `CONST` of its values. A numerical sparse argument is a SciPy array or a
values vector in the declared layout; a batched sparse result comes back as an N-dimensional COO
array. Derived functions inherit layouts: a forward result takes the output's, an adjoint or
gradient the input's. Until [#46], the derivative of a product with a sparse operand goes through a
dense copy of that operand, so it allocates and works over its logical size.

**[#43]. Sparse inputs in the generated interfaces.** The ABI passes only values, in each leaf's
declared layout. The C and C++ headers publish dimensions, `nnz` and the pointer and index tables of
that layout for inputs as well as outputs; `casadi.py` stops forcing input patterns to `None`. A
batched sparse leaf publishes its local pattern once, which closes the header half of [#94]. An empty
pattern emits no zero-length C array; C++ publishes a zero-length `std::array`, and an empty sparse
leaf accepts a null data pointer. The tables are `csc_col_ptr` and `csc_row_ind`, `csr_row_ptr` and
`csr_col_ind`, or `rows` and `cols` for a coordinate order, each prefixed by the function and leaf
name. CasADi reads values in CSC only, so `casadi=True` refuses a CSR, coordinate-order or batched
sparse leaf instead of converting.

**[#46]. Sparse kernels and the sampled adjoint.** Decision 5's iteration plans for sparse
operands, in `passes/lowering/plans.py`. Absent entries are structural zeros, so a sparse product
skips them even where `0 * inf` would be NaN; documented and tested. The first kernels:

- one generic compact map, a loop over the output's stored entries that reads each operand
  through a static position table with a zero slot for absent entries. It covers movement ops,
  `CONCAT`, `GATHER`, `SCATTER` and elementwise ops, with the union and intersection
  regions of operands with different patterns computed in NumPy when the graph is built, so no
  index comparison runs in the generated code. KKT assembly is this kernel;
- `MATMUL` with a sparse operand: CSR row loops with loaded bounds for sparse times dense, the
  transposed traversal for dense times sparse, with the CSR order a lowering choice and the
  permutation folded into the tables;
- `SUM` over stored entries.

Moved max and min over stored entries to [#66] because `REDUCE` with `kind` is introduced there.
[#359] delivered sparse `SELECT`, which moved out of this item while its prerequisite [#30] was unmerged.

Each region takes one of four forms: straight-line code when small, a loop over constant tables when
irregular, an affine loop when `LowerCtx.index_at` recovers the index (regular runs, repeated stage
blocks), or a dense block. Output values are written straight into a boundary's declared layout.
As built by [#46] (recorded 2026-11-11), replacing four separate forms and unconditional direct
writes and loaded bounds: a region of at most four writes is straight-line code and any other is one
loop, and `LowerCtx.index_at` chooses a constant table, affine arithmetic or a dense block per
index map; a dense output with a declared layout and the results of calls, maps and loops are
written to a temporary and reordered, since dense kernels write row-major; and a product or sum
small enough for scalar expansion uses constant row bounds, with loaded bounds kept for block
kernels.
Movement operations returning a scalar or vector have dense storage, as do `A @ x` and `x @ A`
with a dense vector `x`.
AD: the tangent of a sparse value carries its pattern, several seeds store `(nseed, nnz)` against
one shared index table, and the elementwise partials of [#20] are evaluated on stored coordinates.
As built by [#46] (recorded 2026-11-11): the tangents of sparse `MATMUL`, `GATHER` and `SCATTER`
are a stack of one kernel per seed, whose index tables are shared by content, instead of one kernel
over `(nseed, nnz)`; the code growth with the number of seeds is left to [#225].
The reverse rule of `MATMUL` with a sparse operand samples the cotangent on the pattern
(`Abar[p] = ybar[row[p]] * x[col[p]]`) instead of building the outer product
`ybar[:, None] * x[None, :]` that `ad/reverse.py::_matmul_vjp` builds today. `ad/sparsity.py`'s
matmul rule walks the structural product. Three tests pin the contract with the loop compiler: an
accumulating scatter loop is never widened, a carried range is never split, a reduce range with
loaded bounds is never fused before [#69] says so. Gate: devrush's IPM KKT assembly and matrix-vector
products on its Maros–Meszaros subset with no dense `(m, n)` buffer and Jacobian patterns equal to
devrush's. This is the first usable sparse milestone.

**[#359]. Sparse SELECT.** Add `SELECT` to the compact map with its branches' union region,
narrowed per entry when the condition is constant. Forward and reverse rules stay on stored
coordinates and preserve masked partials of unchosen branches. Derivative sparsity and value
support follow the union rule. Moved from [#46] while its prerequisite [#30] was unmerged.

**[#47]. Sparse-sparse products.** The Boolean product pattern computed at build time, lowered as a
column loop over a dense accumulator column with the entries to clear known statically, instead of
devrush's enumeration of every scalar product pair (`linalg/sparse.py::_spgemm`). Work and fill grow
as the sum of squared row degrees, which no table can remove; tests pin bounded table and workspace
growth on `G.T @ diag(w) @ G`. Block assembly, `diagonal`, Kronecker products and repatterning are
compositions of existing ops and need no item.

Sparse adjoints use an internal `sampled` pattern on `MATMUL`. Its type holds exactly the
requested coordinates, without constructing the full Boolean product. Forward differentiation
keeps the sample; reverse differentiation samples each operand's adjoint in turn. Support bounds
and derivative relations use the requested coordinates. Lowering scatters one operand row's
stored-slot indices into one dense scratch row, computes dots only for requested outputs, and
clears the row. Absent factors take a zero-trip range; explicit stored zeros still multiply.
A select mask on an operand reaches the product as an explicit Boolean condition per operand, with
that operand's pattern, and lowering skips each multiply whose conditions fail. Differentiation
builds the conditions; lowering never infers them from how an operand was produced, so a select a
user wrote on a coefficient stays an ordinary value ([#442]). A product of dense matrices takes the
same conditions without a sampled pattern, and keeps the kernel of a plain dense product.
*Replaced in the compiler run, 2026-11-10: ordinary products followed by projection for sparse
adjoints, because they build the full Boolean pattern and forward-over-reverse materializes it.*

**[#221]. Support through calls.** A call's support comes from its callee's rules evaluated under
its arguments' support, with one specialisation per distinct argument support, cached and bounded.
Beyond the bound, it falls back to the callee's own support. On the chain Hessian the zeros come
from the caller: a forward helper sees a symbolic `[42, 45]` tangent, of which 249 and 567 pairs
can be nonzero at its two call sites.

**[#225]. Seed-axis tangents over their nonzero pairs.** Array lowering iterates a seed-axis value
over its nonzero (seed, entry) pairs, with one seed list per entry (constant tables, or affine bands
for windowed maps) and primal work outside the seed loops. [#46]'s single `(nseed, nnz)` pattern
shared by all seeds does not cover this case: its union over the seeds is nearly dense.

**[#48]. Sparse derivative outputs become sparse leaves.** `sparse_jacobian` and `sparse_hessian`
return sparse-typed outputs with a declared layout and triangle
(`sc.sparse_hessian(f, of, wrt, layout="csr", triangle="upper")`), and `Function.output_sparsities`
goes away, so a sparse output has one spelling. The header tables and CasADi queries read the
type, and the CasADi gather and `casadi_output_sparsities` go away. Values switch from arbitrary order to the declared layout,
which removes the two value-permutation tables: an interface change under `docs/dev/versioning.md`.
The mapped path (`ad/sparse.py::_sparse_jacobian_vmap`) keeps its local coloring and returns the
two-dimensional pattern of the whole map; `sc.vmap` of a stage's sparse derivative gives the batched
pattern of a map of independent stages. *Replaced in the compiler run, 2026-11-11: "returns a
batched pattern for a map of independent stages", because a result whose shape depended on the
structure the analysis finds would break consumers that expect the Jacobian's matrix shape, such
as the solver oracles and CasADi.*

Deferred, beside this track: different patterns per batch entry, dense-block and supernode
detection inside a pattern ([#91]), automatic compaction of dense-typed values. [#95] closed into
[#220], the study of problem structure.

Reverse mode computes the long rows of a Jacobian ([#96]). Two owners decide this. `reverse_agrees`
reads from the graph whether reverse mode gives the same derivative, with no list of supported
operations. `_plan` then compares colored forward directions with reverse sweeps, and counts four
directions as one sweep on every target, because differentiation may not read the target. The dense
Jacobian uses the same plan when it has fewer rows than a sixteenth of its columns, because its
single forward batch was up to 2.4 times faster on la015 above that. The limit is not a target
parameter of [#492], since differentiation may not read the target, and `mode` is its override.
`mode="forward"` or `mode="reverse"` on either Jacobian skips both questions, for a user who knows better. Hessians have no
such argument, because reverse over reverse has no known use. Each sweep seeds its
rows with a condition, and reverse mode carries conditions through reductions, movement, sparse
products, conditionals and loops for ordinary gradients too. Products of dense matrices keep them only
in sweeps (`sweep_vjp`): in ordinary gradients they made a rectifier layer 1.3 to 1.8 times slower
than main on la015, and the maintainer chose speed over the rare NaN. *Replaced on 2026-12-30: row coloring stays
deferred.*

## Loops, conditionals and printing

Milestone 3, except [#77] (0.1.0), [#28] and [#29] (milestone 1), and [#78], which is not
yet scheduled. Devrush's reports give the stakes: an RK4 rollout plus its gradient at N=200
built in 80 ms instead of 22 s unrolled, with 126 lines of C at any N. TinyMPC, the generated IPM,
adaptive integrators, Newton solvers and every factorization of decision 10 need loops.

**[#77]. `sc.print`.** Right after the foundations. `y = sc.print("x={} k={}", x, k)` returns `x`.
`PRINT` is an identity op that carries the format, so prints travel with data through substitution,
inlining, maps, `LOOP` and AD. The rule, documented with its limits: a print runs whenever generated
code computes its value. Once per step in a loop and once per trip in a map; identical prints
intern to one; independent prints have no guaranteed order; a callee whose outputs nothing uses is
never called, so its prints do not run. A derivative Function prints when it computes the primal
value, which forward and reverse rules usually do, since partials read the primal; the AD rule of
`PRINT` keeps the primal node rather than bypassing it. The tracer records the prints it creates
and raises if one is unreachable from the outputs. Lowering emits a `PRINT` statement;
`hoist_invariant`, `scalarize` and `widen_ranges` leave procedures containing one alone, and
`prune_procedures` keeps them. Formatting uses `{}` placeholders: `%.17g` for float64 here, then
`%.9g` for float32 ([#55]), `%lld` with a cast to `long long` for int64 and `%d` for int32 and bool
([#30]); tensors print flat as `[a, b, ...]`. The source defines `SCALY_PRINTF` as `printf` only
when it contains a print, so `-DSCALY_PRINTF(...)=` compiles prints out and an embedded target
routes them to a UART. JIT prints go to the process's C `stdout`, which some notebook front ends do
not capture, and which a Windows process ([#84]) may not share with Python's `sys.stdout`; the guide
says so, and the JIT flushes C `stdout` after each call that printed. JAX's effect tokens were rejected: they need an effect system
threaded through every transform.

**[#28]. The invocation model.** `callees_of(node)` in `ir/expr.py` replaces the hard-coded
`{CALL, VMAP}` sets in `solvers/graph.py`, `solvers/qp.py`, `codegen/aot.py`, `codegen/solver.py`,
`ir/text.py` and `function/model.py`. `invocation_key(node)` is the op, callees by identity, argument
ids and attrs except `output`. `LowerCtx` computes the used results of each invocation once from the
topological order it already walks, and the first sibling emits the invocation with all of them,
including the residuals of a custom rule ([#22]). This replaces the name-keyed
`call_invocations` and fixes `VMAP` lowering one full loop per selected output, which is why AD
packs derivative outputs into one today. Regenerates snapshots for the merged loops. Derived
callees come from [#17]'s cache so that siblings stay grouped.

`LOOP` derives each selected result's stored size from the callee, so the invocation key has no
result-size attribute to exclude.

**[#29]. Carried loops in the program dialect.** A `carried` attribute on a range marks a loop whose
trips depend on earlier trips. It is not `SERIAL`, which `widen_ranges` already emits for its chunk
loops. `BREAK_IF` is allowed only inside a carried range with `exit_var`, and `FOR(exit_var=)`
declares the loop variable before the loop so it holds the trip count. Pass guards, each pinned by a
test before `LOOP` exists: `scalarize.work` refuses carried ranges (it would unroll any constant-bound
loop, bounded under `auto` and unbounded under the scalar hint); `unroll_unit_loops` keeps exit
loops; `widen_ranges` and `fuse_ranges` refuse carried ranges; `hoist_invariant` may hoist a pure
prologue; `pack_workspace` and [#76] count trajectories.

**[#31]. `LOOP`.** A callee op with `args = (*inits, *outers[, trip])` and attrs `callee`, `cond`
(a Function with the body's inputs that returns one bool, or `None`), `n_carry`, `length`, `starts`,
`strides` (non-negative; stride 0 is a loop-invariant parameter), `index`, `reverse` and
`output`. The body is `(*carries, [k], *xs) -> (*carries', *ys)`; carries may have mixed dtypes, and
each carry's shape, dtype and pattern are the same at entry and exit. Semantics: `T = min(trip,
length)`; the condition is evaluated before each step on the entering carries, and the loop stops
at the first false; `k` counts `0..T-1`, or `T-1..0` with `reverse`. Results: the final carries, the
stacked ys, the int64 trip count, and one trajectory per carry, where `trajectory[k]` is the carry
entering step `k`. Stacked ys and trajectory slots at or past the trip count are zero-filled, which
costs a conditional loop an O(length) fill and a plain scan nothing. The condition sees only
carries and parameters, so any residual it needs must be a carry. Builders `scan(body, init, xs, *,
length, trip=None, index=False, reverse=False)` and `while_loop(cond, body, init, *,
max_iter, params=(), index=False)` share `vmap`'s slice resolver. The `trip` operand is user-facing:
it gives a run of run-time length under the static bound `length`, which is what devrush's
`ragged_add` and `ragged_dot` were for, and the reverse rule of a conditional loop also creates it.

Lowering: one carried range, `[call cond; BREAK_IF !flag;] call body`, with carries in two
alternating slots, in `length + 1` slots when a trajectory is used, or in one slot when [#36] proves
the update in place. Small carries live in C locals ([#74]). Sparsity is a boolean fixed point over
the carries plus the dependencies of stacked outputs. Any derivative raises until [#32]. Tests
against NumPy loops and Python-unrolled graphs: lengths 0 and 1, exit at step 0, `max_iter`
reached, a run-time trip count, index, reverse, parameters, mixed-dtype carries, nested loops, a
loop inside a map body.

`LOOP` lands after the sparse IR (the 2026-10-22 order), so it also adds the loop rules to analyses
written before it: [#40]'s support gets its fixed point over the carries. [#69]'s fusion and
[#71]'s lanes get their rules for loop bodies in those items. A carried range is never split,
widened or fused across trips; [#29] already guards today's passes, so these are additions.
*Replaced in the compiler run, 2026-11-11: "[#69]'s fusion and [#71]'s lanes get their rules for
loop bodies" as part of [#31], because [#31] landed before [#69] and [#71].* *Also applied by
[#31]: a `LOOP` with a condition cannot be `reverse` (its trip count is unknown before the loop),
and a negative `trip` counts as 0, so `T = clamp(trip, 0, length)`. Both are verifier or lowering
rules that a later item can lift.*

A scan is a `LOOP` with no condition and no `trip` operand, so its trip count is the static
`length` and every pass can read that from the attributes. The carried range has constant bounds,
stacked outputs and trajectories have exactly `length` slots and need no zero-fill, no `BREAK_IF` is
emitted, the backward loop of [#33] has the same static bound, and slice offsets are constants. What
a condition or a run-time trip costs (a flag per step, a runtime trip count, the zero-fill) is paid
only by loops that have one.

**[#32]. Forward AD through `LOOP`.** The tangent loop is the same loop with tangent carries added,
seed axis leading. The condition reads primal carries only, so the tangent loop takes the primal's
steps. Integer and boolean carries get no tangent. Selected tangent contributions carry parallel
boolean activity through iterations and results. A loop with no activity flags keeps its existing
generated code. Devrush's per-step Jacobian compression (when the seeded local dimension is smaller
than the seed count, form the body's Jacobian once per step and multiply) is a later optimization
with measured thresholds.

*Replaced in the compiler run, 2026-11-12: dropping forward select activity at carried `LOOP`
boundaries, because a clipped carry's zero tangent must remain inactive through a singular partial.*

**[#33]. Reverse AD through `LOOP`.** The rule requests the trajectory result of the same
invocation, so the primal loop stores it once. One backward loop (`reverse=True`, same starts and
strides) carries the carry cotangent plus one accumulator per differentiated parameter, and emits the
cotangents of the sliced inputs, scattered into their outers. A conditional loop passes its primal
trip count as the backward loop's `trip`, so the backward pass visits exactly the steps taken, in
reverse (devrush masked all `max_iter` steps, and value plus gradient cost 5.8 times the value).
Trajectory results are differentiable: a cotangent on `trajectory[k]` adds to the carry cotangent at
step `k`, which is what reverse over reverse needs. `max_trajectory=` is a per-loop argument counting
stored elements; nested loops each count their own, and the product is not bounded. Exceeding it
raises and names `sc.custom_derivative`. Tests: finite differences, duality, zero-trip and early-exit
loops, reverse scans, a trajectory output, and a Hessian of a while loop by forward over reverse.
*Clarified by [#33]: the limit counts a user loop's primal trajectory, replacing inheritance by
generated tangent and backward loops, which otherwise rejected Hessians at the gradient's limit.*

**[#50]. Unrolling static loops by a straight-line budget.** `LOOP` lowering unrolls a loop whose
length is static and whose per-step slices are constants when the body, times the length, fits a
straight-line budget, honouring the node's lowering hint. The budget is a constant in lowering, and
becomes a parameter in the form [#492] settles (decision 15). It counts what the unrolled code
writes: each distinct operation of a stored value once, however often the loops move the value, and
each store left in the C; reads, constants and loop variables cost nothing of their own. A loop with
constant bounds is estimated the same way before it unrolls (decided 2026-11-26 on [#496], replacing
a charge for every store, which counted a factorization each time it moved a value and missed the
operations nested in one value). A repeated computation, every right-hand side of a solve included,
is still counted each time, since each repeat computes new values: devrush counted one and a
Hessian's 100-seed solves became 860 KB of C. A library check, such as a pivot's status, costs its
operations like any other code. *Rejected: a larger budget, which would go on counting moves rather
than code; counting only stored values, which let 90 steps of 20 sines unroll into 1,800 calls; and
a reduced charge for status checks, which would let a chain of boolean operations unroll uncounted.* Constant folding then deletes
the masked terms of a triangle written with `where(iota < j, ...)`, so a library Cholesky of a small
dense block gives the straight-line code devrush's `Unroll` option produced, without an option.
Unrolling never changes the reference schedule's summation order (decision 13). A loop with a condition or any trip operand is not static, even when the trip operand is constant.
Departure for #50: narrow stores, preserved call boundaries, dynamic nested ranges and effectful bodies stay rolled even with a scalar hint, replacing unrestricted expansion there because the scalar interpreter cannot erase those stores, calls or control flow safely.

**[#53]. `COND`.** Once masked cotangents exist, `where` is correct in both AD modes, so `COND` is
about cost and about effects inside branches. `COND(selector, *operands)` with a tuple of branch
Functions; a boolean selector for two branches, an integer clamped like `lax.switch` for more, and
no separate `SWITCH`. Lowered to a program `IF` chain calling each branch procedure. Forward AD is a
`COND` over the branch tangent Functions; reverse is a `COND` over branch adjoints that recompute
their primal. Sparsity and support are the union of branches. `widen_ranges` refuses a map body
containing one.

**[#78]. Checked builds.** A render option `checks=True` emits `CHECK(cond, message)` statements:
bounds on `GATHER`/`SCATTER` with `mode="promise_in_bounds"`, non-finite values in loop carries and
procedure outputs, each message naming the function and the op as `format_expr` numbers it.
`SCALY_CHECK_FAILED` defaults to `fprintf(stderr, ...); abort()` and can be overridden.

## Linear algebra as library Functions

The dense solves [#51] and [#52], the sparse factorizations [#495] and [#54] with their
straight-line lowering [#496], and the multistage solve [#497] are in milestone 3. Decision 10:
every factorization and solve is a `Function` in `scaly.linalg` over
`LOOP`, `GATHER`, `SCATTER` and the elementwise table, with `sc.custom_derivative` on the solves.
None of them adds an op. Devrush's `linalg/ops/{dense,trisolve,sparse_ldl,ragged}.py` are the
reference for the algorithms and the measurements, not for the structure.

**Contract for every solve.** The matrix classes are stated per solve. A solve reads one stored
triangle of a symmetric matrix (the lower), and an off-diagonal stored entry stands for both
mirrored entries, so its cotangent is the sum of both mirrored contributions. A factorization that
meets an unusable pivot reports it through a status output, never through a NaN alone. A pivot is
unusable when it is zero or, finite, at most machine epsilon times the diagonal entry it came from,
with the epsilon of the matrix's dtype, float32 or float64, which every routine follows ([#509]).
The status is an int32 scalar per matrix, 0 or one plus the index of the first unusable pivot, in
the factored order when the matrix was reordered (decided 2026-11-19; int64 before). Why the
threshold:
devrush's sparse LDL^T passed pivots 12 to 30 orders below that, and QRECIPE took 74 IPM
iterations instead of 19 on steps of length 1e-25.
`solve(K, b)` is a semantic boundary built with `custom_derivative`: the forward rule returns the
solution and the factorization as residuals, so the primal and all derivative solves share one
factorization; forward is `dx = K^-1 (db - dK x)`, reverse is `bbar = K^-T xbar` with
`Kbar = -bbar x^T` sampled on the read triangle. Second-order tests have both the matrix and the
right-hand side active. Each factorization has one reference schedule (decision 13); lanes,
unrolling and chunking are checked against it numerically.
In that schedule back substitution subtracts each term from its row in turn, rows ascending, as
QDLDL does: `x[j] = (z[j] - L[i1, j] x[i1]) - L[i2, j] x[i2] ...` (decided 2026-11-26 on [#496]).
The C then holds exactly the factorization's flops. Each order overflows on inputs where the other
does not, and a test names one input of each kind. *Rejected: summing the terms from zero and
subtracting the sum, main's order before, which leaves a `0.0 +` and negations in the C.*

**[#51]. Triangular solves, Cholesky, and `solve(assume="pos")`.** Library Functions over `LOOP`:
lower or upper, transposed, unit diagonal, one or many right-hand sides. Small sizes become
straight-line code through [#50] rather than an `Unroll` option, and the partial sums of a long
reduction come from [#71]'s lanes rather than hand-written four-lane code (devrush's `CHOLESKY_TILE`
dropped terms for any value but 4). Gates: npmpc's and TinyMPC's dense blocks against devrush's
`linalg/ops/dense.py` and `trisolve.py` timings. `solve` has one entry point, chosen by the
matrix's type, so [#54] extends it for sparse matrices instead of adding a second spelling.
For a sparse matrix (decided 2026-11-19), `cholesky`, `ldl` and `solve` take `ordering=`, with the
values and default of the symbolic analysis ([#495]), and raise when it is passed with a dense
matrix. A sparse factor is a sparse value with the analysis' pattern of `L`, in the reordered
numbering; the permutation is static, so it is read from the analysis and is not an output, and
`solve` applies it itself.

**[#52]. Dense LDL^T and LU, and `solve(assume="sym"|"gen")`.** `LDL` without pivoting for
symmetric quasi-definite matrices, `LU` with partial pivoting for general ones; row swaps are
same-index updates that [#36] keeps in place. The factor outputs refuse differentiation: they are
declared with `diff=False`, which [#477] makes a declared output enforce by raising on a derivative
request that reaches it (decided 2026-11-19, with no new keyword; a rule's own residuals are
exempt). The solves are differentiable through the contract above.

**Block-structured solvers.** Multistage solvers ([#72], [#205], [#206], [#497]) loop over a
leading stage axis, the batch axes of decision 4, with stage derivatives from a mapped stage
Function, and need no global sparse Jacobian. A stage block is dense or sparse. A sparse stage
block is factored by straight-line code over its pattern ([#496], from [#495]'s symbolic analysis),
unrolled inside one stage of the loop, so the generated C grows with the stage's pattern and not
with the horizon. Lowering does that unrolling, never the library while tracing (decided
2026-11-19): [#54]'s looped Function is the only sparse factorization, [#470] lets lowering unroll
a loop whose inner trip counts and gather and scatter indices become constants once the outer loop
is unrolled, and [#496] is the check that a small pattern then gives straight-line code. A pattern
over the budget stays [#54]'s loops, and the budget is the target's (decision 15). *Replaced
2026-11-19: "that unrolling happens while tracing at first", a second, trace-time implementation
in `scaly.linalg` chosen by size, because a choice made while tracing cannot follow the target and
the library would carry two factorizations.* The solvers themselves are examples under
`examples/`, not library code. Whether they later solve
problems from the OCP builder of [#88] is open. *Replaced 2026-11-18: dense stage blocks only, with
the sparse route waiting, because densifying a sparse stage multiplies its work and the target
users write sparse multistage solvers.*

**[#54]. Sparse LDL^T.** A symbolic analysis module below `Function` ([#495]: natural, RCM and
minimum-degree orderings, the elimination tree, the pattern of L, column chunks), immutable and
named by a digest of its tables; it replaces `scaly-sqp`'s private `_ldl_symbolic` and runs on a
sparse type's pattern. The factorization is a library Function: an outer
`LOOP` over columns carrying `L`, `D` and a dense work column, inner loops with run-time trip counts
over each column's runs ([#31]), gathers and accumulating scatters through the analysis tables, and
automatic reuse of the carry buffers. Chunks of up to eight columns sharing rows are a `COND` over
chunk widths, each branch summing in registers (devrush: 1.5 to 2.2 times faster than its scan schedule);
measure the code size of eight widths on the Maros–Meszaros subset before keeping them. The pivot
status follows the contract; `inertia()` and `health()` come with it; iterative refinement is a
`LOOP` around the solve. Gate, and the test of decision 2: the generated C has the loop structure of
devrush's direct lowering (`linalg/ops/sparse_ldl.py::_lower_sparse_ldl`) and runs within its
measured times (within 1.04 to 1.5 times QDLDL-class C with loops). If it needs an op to get there,
decision 2 is reopened.

## Runtime indexing, in-place updates and external code

[#35] and [#36] are in milestone 3; [#83] landed in the compiler run and is published in 0.2.0
([#480], decided 2026-11-18).
Needed by interpolation search, the IPM's loops, every library factorization and
the solver plugins.

**[#35]. `GATHER` and `SCATTER` with index operands.** `GATHER(x, idx; axis, mode)` and
`SCATTER(base, idx, values; axis, combine, mode)`, with `idx` an int64 operand of any shape: a
constant index is the static case, and every rule that reads `attrs["indices"]` today reads the
constant operand (`LowerCtx.index_at`'s affine recovery from C-9, `ad/sparse.py`, the identity-gather
rule, `fuse_ranges._index_values`, the constant-seed bake). `combine` is `set`, `add`, `max` or
`min`; duplicates resolve in index order: the last write wins for `set`, `add` sums in order, `max`
and `min` include the base value and propagate NaN like the reductions. `mode` uses JAX's names:
`fill` reads through a clamped address and returns a fill value out of range, an empty source
returns the fill without reading, and an out-of-range write goes to a scratch slot so writes stay
unconditional; `promise_in_bounds` is a promise, breaking it is undefined, and checked builds catch
it. Lowering emits a memset instead of a copy when the base is a zero constant. AD: `GATHER` and
`SCATTER(add)` are adjoint to each other, `SCATTER(set)` masks the base cotangent at the winning
lanes, `max` and `min` split ties. Sparsity and support are exact for a constant index and a
conservative row otherwise. `scalarize` reports a data-dependent address as not eligible instead of
failing in `_Frame.pointer`. `segment_sum`, `segment_max`, `take`, `dynamic_slice`, `index_add` and
`index_set` are builders. Snapshots byte-identical for constant indices.
*Replaced in #35: constant-index zero-base add scatters in promise_in_bounds mode retain their zero-fill loops to preserve C snapshots; other zero-base scatters emit memset.*

**[#36]. In-place loop carries.** *Replaced 2026-12-25 by the compiler rebuild ([#703]): there is
no separate in-place pass and no proof. Every value gets one home when storage is assigned, the
output its copies end in if nothing interferes, a register for a small carry, otherwise a scratch
buffer, and whether two values share storage answers the question the proof used to. The three
rules below describe what that sharing must still get right.* Semantics stay
functional; writing into the old buffer is a lowering decision, by three rules, cheapest first:

1. *Last use.* A `SCATTER` writes into its base's buffer when nothing reads the base after it in the
   schedule; inside a loop step, the next carry reuses the old carry's slot when every read of the
   old carry is scheduled before the update. This covers a left-looking LDL^T: step `j` reads the
   columns of `L` before `j`, then writes column `j`.
2. *Same index.* `SCATTER(base, idx, f(GATHER(base, idx)))` reads only what it writes, so its read
   and write loops may be fused, for any index, including a pivot chosen at run time.
3. *Disjoint indices.* When the old value is read after an earlier write in the same step, devrush's
   proof applies: every index is evaluated at every step with one batched NumPy interpreter over the
   elementwise table, and the entries read must be disjoint from those later links write.

*Replaced in #36: unrestricted NumPy evaluation becomes exact bounded integer and boolean
evaluation, because floating NumPy and C math can choose different
indices.*

The entries an op reads are not its derivative pattern. Devrush's proof took `floor` and `ceil`,
whose derivative is zero, for ops that read nothing, and a body writing `floor` of the entries it
overwrote gave `[2.5, 2.5, 3.5]` where NumPy gives `[1.5, 2.5, 3.5]`. Every read rule is stated per
op, a missing one reads everything, and in-place forms take their names from [#10]'s scope, since a
user Function named like devrush's `<name>_inplace` took the procedure's place.

The `in_place=` keyword was removed because lowering already reuses carry storage when that is
safe. Devrush measured
an update of four entries in a 100k carry 354 times faster than with two alternating slots.

**[#83]. `sc.extern` and `sc.CLibrary`.** External C code is its own construct, not a Function body:

- `sc.CLibrary(name, sources=, headers=, include_dirs=, library_dirs=, defines=, compile_flags=, link=, versions=)`
  is a frozen description of how to compile and link some C. `library_dirs` locates installed
  dependencies. It is the unit of compilation: the C
  sources are compiled once however many symbols are taken from them, and their flags apply to that
  translation unit only. Flags are written in clang's dialect, which the JIT always speaks after
  [#82], and libraries to link are named, not spelled as `-l` or `.lib` flags: the toolchain
  resolves names to paths and flags per platform, so Windows ([#84]) adds a platform without
  changing the API. Shared-library loading, including a separate linker namespace where the
  platform has one, belongs to the JIT, not to the description. Its content (source text, flags, the identities and versions of linked
  libraries) enters [#64]'s digest. The JIT compiles or links the libraries a graph reaches into the
  same shared object; ahead-of-time export writes their flags into a build manifest beside the
  generated C, since Scaly does not own the user's build.
- `sc.extern(library, symbol, inputs=..., outputs=..., workspace=0)` declares one C function with a
  concrete signature: every leaf has a shape, dtype and pattern, so an extern is concrete by
  construction. Its calling convention is the generated one, one typed pointer per leaf and a
  workspace ([#56]). Calling it builds `EXTERN` nodes, one per output, grouped by invocation
  ([#28]).

A shape-generic C kernel is a Python function that builds one extern per shape, generating the
source if needed; the template machinery is not involved. The first contract allows only
deterministic, reentrant calls: inputs read only, outputs fully written, no retained pointers, no
hidden state, no aliasing; a failure status is an ordinary output. An extern has no derivative
unless a Function wrapping it gets `sc.custom_derivative`, and an active request raises otherwise;
its derivative sparsity is declared or dense. The solver plugins become externs over their plugin's
library, which removes `SOLVER_CALL` and [#61]'s zero-derivative guard, and replaces devrush's
`function.extern = callee` set after construction (`function/extern.py` on that branch).
`Expr.opaque()` stays a lowering hint.

Revised 2026-11-11 for #342: `CLibrary.library_dirs` replaces compiler-environment-only
lookup for installed plugins. Solver bridges retain their non-reentrant native workspace and
statistics and add per-bridge option-pointer state, replacing the blanket reentrant-extern
requirement for these bridges.


## Milestone checks

| After | A user can | Check |
|---|---|---|
| 0.1.0 | trust that generated code matches the graph; print from generated code; differentiate every op through one engine; write an implicit derivative; declare templates | the name-clash tests; prints inside a map; the AD harness with the fallback deleted |
| Milestone 1 | start a warm process without lowering; write float32 and integer code with typed entry points; build oracles for a bare-metal Cortex-M; pass sparse matrices through Functions in a chosen layout and into generated C; assemble and multiply them with derivatives | the cross-process cache test; float32 op twins; [#207]'s freestanding build in CI with flash and RAM recorded; the full-size-work gate; KKT assembly and matrix-vector products on devrush's Maros–Meszaros subset with no dense `(m, n)` buffer; sparse algebra against SciPy with finite differences |
| Milestone 2 | write N-d and einsum code; get fused kernels and lanes | einsum against NumPy; the [#69] workspace gates; [#71]'s matrix-vector gate |
| Milestone 3 | write loops with run-time trip counts and differentiate them; factor and solve dense systems with library Functions; write register-blocked kernels in Python; generate multistage solvers | an RK4 rollout with its gradient at N=200 in build time and C size constant in N; a Newton iteration inside a while loop, with early exit, zero-trip loops and a second derivative; [#74]'s kernel tests against BLASFEO; [#72] TinyMPC within 10% of devrush's reported timings; [#205] against PIQP; [#206] against acados; [#208] on the STM32F405 |
| Milestone 3, sparse | factor sparse systems; generate multistage solvers with sparse stage blocks; call external C | [#497]'s generated C the same size at horizons 10, 100 and 1000; the library sparse LDL^T against devrush's direct kernel; [#70] a generated sparse QP IPM passing devrush's Maros–Meszaros subset; PIQP and IPOPT through `sc.extern` |

## What devrush gives us

| Devrush work | Take | Leave |
|---|---|---|
| Predicates, select, cast | op set and semantics, masked cotangents | the separate masked traversal, two coercion helpers, `COPYSIGN` |
| `sc.options` | nothing | the context variable and cache over-keying |
| Accumulating scatter, segment ops | all of it, as `SCATTER` and builders | `SEGMENT_REDUCE` as an op |
| `scan`, `while_loop` | callee design, alternating slots, trajectory as storage, one backward loop | two ops, the hidden `output=-1` node, the sibling scan over the whole graph, float64 counters |
| Multi-seed through loops | `[c, Dc]` carries, the per-step Jacobian idea | global counters, exceptions as probes, id-keyed memos |
| `custom_derivative` | the `body_tangents`/`body_cotangents` funnel | attributes set after construction |
| Runtime indexing, in-place | `take`/`put` semantics, scratch-slot writes, the disjointness proof | five ops, two provers, `_inplace` names outside the name authority |
| `delinearize_loops` | the idea: no division in nests | the pass (recursive, exponential on shared graphs) |
| `SparseMatrix`, `sc.S` | build-time patterns, exact-pattern checks, values-only ABI | the wrapper type, the pattern outside the IR, gathers and segment sums standing for products, pair enumeration in `_spgemm`, sorting caller arrays in place |
| Op registry, `scaly.ext` | the idea that linear algebra is not core vocabulary | `register_op`, traits, pass slots, option namespaces |
| Linear algebra (`linalg/ops/`, `symbolic.py`) | algorithms, the symbolic analysis, the chunk schedule, the implicit rules, test problems and timings | eight registered ops, three schedules that round differently, string-keyed tables, process-global names, `CHOLESKY_TILE` |
| Extern callees (`function/extern.py`) | `BuildRequirements`' contents as `CLibrary` fields | `function.extern` set after construction, the render protocol |
| Templates | test cases and naming tokens | `__` in names, attribute forwarding, the `ConcreteFunction` subclass |
| Integrators, interpolation, MPC, IPM | test problems and timings for the milestone checks | the libraries themselves, for now |

## Devrush as a source of tests and examples

This roadmap builds a core small and solid enough that splines, interpolation, integrators, custom
linear-algebra routines, solvers, optimal-control formulations and examples from almost any field
are ordinary code on top of it. Devrush already wrote many of them, under `examples/`,
`tests/integration/`, `tests/linalg/` and its case studies. Each item should use them as a check:
when a feature lands, port the devrush tests and examples that exercise it, as tests that a small
example works or as examples that show it is effective. They are the quickest way to find what the
feature still misses, before a milestone check does. Port the problem and its reference values,
not devrush's code, and rewrite each one against main's API.

## Open questions

Choices this roadmap leaves open on purpose. Each names the item that settles it.

- **The C spelling of a mixed-dtype workspace** ([#56]): *settled 2026-11-10: caller storage without
  a declared type (`malloc`, or C++ byte storage) read through plain typed pointers, with sibling
  callee windows laid end to end so no byte changes type during a call; it changes no kernel code
  and leaves `memcpy` accessors open as a later, caller-compatible change.* *Replaced 2026-11-18
  by decision 11's typed struct ([#372]); the byte workspace remains only where [#372] keeps
  `void* w`.*
- **What the target description holds** ([#492], decision 15): *its form was settled
  2026-11-19, one target value with presets.* Which thresholds and hardware facts it holds, which
  are set and which derived, their defaults and the presets stay open until [#492]'s note.
- **Whether reverse mode should keep call boundaries** ([#73]). The design keeps them and lets
  lowering inline; the item lands only if the benchmark problems do not slow down after [#71].
- **Per-step Jacobian compression in loop derivatives** (after [#32]): devrush's idea, with
  thresholds to be measured rather than guessed.
- **Column chunk widths in the sparse LDL^T** ([#54]): one `COND` branch per width multiplies
  procedures; measure code size before keeping eight.
- **A product reduction** ([#66]): waits for a user, since its derivative at zeros needs the
  exclusive-product rule.
- **Derivatives through solver calls by the implicit function theorem**: [#61] makes them raise; a
  later design defines residuals, regularity assumptions and solve status, on `sc.extern`.
- **Batched sparse tensors with a different pattern per batch entry, automatic compaction of
  dense-typed values, and dense-block or supernode detection inside a pattern** ([#91]): after
  [#47], when a workload asks.
- **The GPU milestone** ([#109]): after this roadmap, for desktop and Jetson-class NVIDIA GPUs
  ([After 0.2.0](#after-020)); [#62] leaves nothing to inherit.

## Evidence from devrush

The measurements the roadmap's gates and priorities lean on, as devrush's reports state them. They
are targets and arguments, not results on main; each was measured on devrush's hardware and
protocol, not the reference machine of `benchmark_protocol.md`.

| Claim | Devrush source |
|---|---|
| RK4 rollout plus gradient at N=200 builds in 80 ms with `scan` against 22 s unrolled, 126 lines of C at any N | `internal/notes/tier1_summary_report.html`, `tests/integration/test_scan.py` |
| Straight-line code costs about 1.2 ms of generation per scalar op, which caps unrolling | devrush `internal/todo.md` "Generation time of straight-line code" |
| A warm process spends 1.4 s of a 1.8 s start rendering C before the cache lookup | `internal/notes/case_study_e8_report.html`, devrush `internal/todo.md` "A JIT cache hit still renders the C" |
| An in-place four-entry update of a 100k carry is 354 times faster than two alternating slots | `internal/notes/tier1_pr6_report.html` |
| An implicit-rule gradient of a solve is 5.6 times faster than differentiating through the steps | `internal/notes/tier1_pr7_report.html` |
| Multi-seed forward through loops: MPC Hessian 109 to 58 µs, RK4 Hessian 1079 to 93 µs at N = 100 | `internal/notes/tier1_implementation_status.md` |
| Linear-time gather adjoint: 1.3 s to 1.6 ms at n = 2000 | devrush `internal/todo.md` "Accumulating `scatter`, segment reductions, linear-time `gather` VJP" |
| Sparse KKT assembly of 42k nonzeros in 37 µs, 16 times SciPy's `bmat` | `internal/notes/tier2_pr4_report.html` |
| Generated sparse LDL^T within 1.04 to 1.5 times QDLDL-class C with loops, 4 to 5 times faster unrolled on small systems | `internal/notes/tier2_implementation_status.md`, `tier2_pr9_report.html` |
| The one-loop-nest factor op is 1.5 to 2.2 times faster than the scan schedule | `internal/notes/ipm_speed_report.html` |
| The generated sparse PIQP runs in 0.78 times PIQP's warmed solve time on the 38 problems above 50 µs; its decision traces match PIQP's on 48 of 48 problems | `internal/notes/ipm_speed_report.html`, `tier3_implementation_status.md` |
| TinyMPC written in Scaly: geometric-mean speed-ups of 1.38 to 2.79 over the library, losing at nu = 16 to 32 where Eigen's SIMD kernels win | `internal/notes/tinympc_benchmark_report.html` |
| A `vmap` of matrix-vector products with one constant matrix runs at 0.05 times PyTorch | `internal/notes/case_study_e2_report.html` |
| 74 colours on AC-OPF case9241 gave 277 MB of C | `internal/notes/case_study_e6_report.html` |
| A call's value and its derivative run the callee's forward pass twice; on DiffMPC's episode that is 200 against 161 ms | `internal/notes/case_study_e2_report.html`, `case_study_e5_report.html` |
| The dense backend cannot use matrix-vector kernels while every sparse product goes through index tables; a parameter-dependent QP Hessian is built dense every solve | `internal/notes/perf_gaps_proposal_2026_09_30.html` (A7), devrush `internal/todo.md` QP Hessian investigation |
| 984 entries computed where 527 are gathered | `internal/notes/codegen_speed_o7_report.html` |
| A graph-keyed JIT index takes a second process's first result from 1.3 s to 0.17 s; two reviews found fifteen holes in the key | devrush `internal/todo.md` "The JIT finds a library from the graph, without rendering", `internal/notes/perf_2026_09_30_gaps/` |
| `restrict` on every pointer: 0.996 in geometric mean over 26 kernels on x86, before stores were fused | `internal/notes/codegen_speed_plan_2026_09_30.html` |

## How this roadmap was made

Written 2026-09-29 so a later session can check or extend the reasoning. Five read-only surveys
covered main's IR, AD, lowering and codegen; devrush's control flow, indexing and AD; devrush's
sparse linear algebra, templates and float32 work; devrush's reviews and case studies; and every
item of the old `internal/todo.md`. Four design memos followed, one each for the tensor core and
loop compiler, AD and customization, templates with the float32 ABI and the foundations, and
control flow with printing and runtime indexing, plus one independent memo on the sparse IR. Two
independent reviews of the draft led to that text; their main corrections were the same-name
invocation key, the float64 guard that would have blocked predicates, batched sparse storage, the
`SERIAL` collision, and serializing snapshot-regenerating work.

Rewritten 2026-10-01 after devrush's restructure. Four independent investigations (the opset, the
sparse representation, TACO and its successors, and the whole system as an adversary of the
roadmap) and one adversarial review of the sparse design produced
`small_core_static_sparsity_2026_09_30.md` (archived in git history), and the
maintainer settled its decisions. The original template design came from the maintainer’s earlier typing experiments.

Checked the same day against devrush's codegen-speed and speed-gaps work (its todo's
"Generated-code speed review" and "Remaining speed gaps" sections). The maintainer kept that
work's tiling and blocking out of scope, added decision 15 instead of a target object, and folded
its correctness findings into [#60], [#64], [#30], [#36], [#74], [#75], [#50] and the solve
contract.

The devrush files worth rereading, all on `origin/devrush`:

- reviews and maps: `internal/notes/code_review_2026_09_27.html` (13 reproduced bugs, about 250
  findings), `scaly_capabilities_2026_09_27.html`, `pipeline_analysis_2026_09_22.html`,
  `claude_code_handoff.md` ("traps learned the hard way"), `restructure_plan_2026_09_28.md`;
- plans: `function_templates_plan_2026_09_27.md`, `vmap_views_plan_2026_09_28.md`,
  `tier1_primitives_plan_2026_09_25.html`, `piqp_plan_2026_09_26.html`,
  `perf_gaps_proposal_2026_09_30.html`, `codegen_speed_plan_2026_09_30.html`,
  `blasfeo_kernels_analysis_2026_09_30.html`;
- reports: `tier1_*`, `tier2_*`, `tier3_*`, `ipm_speed_report.html`, `tinympc_benchmark_report.html`,
  `case_study_e1_report.html` to `case_study_e9_report.html`, `codegen_speed_o1_report.html` to
  `codegen_speed_o7_report.html`;
- code: `src/scaly/ir/expr.py`, `passes/lowering.py`, `ad/forward.py`, `ad/reverse.py`,
  `function/{model,spec,annotated,api,sugar,extern}.py`, `linalg/{sparse,sparse_factor,symbolic,dense}.py`,
  `linalg/ops/`, `utils/options.py`, and the tests under `tests/integration/` and `tests/linalg/`
  that the items above cite as targets.

On main, the notes the design builds on are `perf_2026_09_07/tinygrad_rangeify.md` (the rangeify
model behind [#27] and [#69]), `c77_c79_implementation.md` (range fusion and lanes), `perf_2026_09_22/`
(the race-car kernel study), `refactorings_landed_2026_09.md` (what was read and rejected for the
affine index maps and mapped ranges) and `documentation_api_review.md` (API gaps found while
writing the guide).

[#19]: https://github.com/PREDICT-EPFL/scaly/issues/19
[#20]: https://github.com/PREDICT-EPFL/scaly/issues/20
[#27]: https://github.com/PREDICT-EPFL/scaly/issues/27
[#31]: https://github.com/PREDICT-EPFL/scaly/issues/31
[#36]: https://github.com/PREDICT-EPFL/scaly/issues/36
[#50]: https://github.com/PREDICT-EPFL/scaly/issues/50
[#71]: https://github.com/PREDICT-EPFL/scaly/issues/71
[#45]: https://github.com/PREDICT-EPFL/scaly/issues/45
[#28]: https://github.com/PREDICT-EPFL/scaly/issues/28
[#69]: https://github.com/PREDICT-EPFL/scaly/issues/69
[#46]: https://github.com/PREDICT-EPFL/scaly/issues/46
[#30]: https://github.com/PREDICT-EPFL/scaly/issues/30
[#54]: https://github.com/PREDICT-EPFL/scaly/issues/54
[#82]: https://github.com/PREDICT-EPFL/scaly/issues/82
[#63]: https://github.com/PREDICT-EPFL/scaly/issues/63
[#83]: https://github.com/PREDICT-EPFL/scaly/issues/83
[#84]: https://github.com/PREDICT-EPFL/scaly/issues/84
[#64]: https://github.com/PREDICT-EPFL/scaly/issues/64
[#77]: https://github.com/PREDICT-EPFL/scaly/issues/77
[#13]: https://github.com/PREDICT-EPFL/scaly/issues/13
[#9]: https://github.com/PREDICT-EPFL/scaly/issues/9
[#10]: https://github.com/PREDICT-EPFL/scaly/issues/10
[#26]: https://github.com/PREDICT-EPFL/scaly/issues/26
[#60]: https://github.com/PREDICT-EPFL/scaly/issues/60
[#61]: https://github.com/PREDICT-EPFL/scaly/issues/61
[#62]: https://github.com/PREDICT-EPFL/scaly/issues/62
[#38]: https://github.com/PREDICT-EPFL/scaly/issues/38
[#79]: https://github.com/PREDICT-EPFL/scaly/issues/79
[#80]: https://github.com/PREDICT-EPFL/scaly/issues/80
[#16]: https://github.com/PREDICT-EPFL/scaly/issues/16
[#7]: https://github.com/PREDICT-EPFL/scaly/issues/7
[#8]: https://github.com/PREDICT-EPFL/scaly/issues/8
[#11]: https://github.com/PREDICT-EPFL/scaly/issues/11
[#12]: https://github.com/PREDICT-EPFL/scaly/issues/12
[#57]: https://github.com/PREDICT-EPFL/scaly/issues/57
[#81]: https://github.com/PREDICT-EPFL/scaly/issues/81
[#85]: https://github.com/PREDICT-EPFL/scaly/issues/85
[#56]: https://github.com/PREDICT-EPFL/scaly/issues/56
[#109]: https://github.com/PREDICT-EPFL/scaly/issues/109
[#115]: https://github.com/PREDICT-EPFL/scaly/issues/115
[#191]: https://github.com/PREDICT-EPFL/scaly/issues/191
[#381]: https://github.com/PREDICT-EPFL/scaly/issues/381
[#40]: https://github.com/PREDICT-EPFL/scaly/issues/40
[#35]: https://github.com/PREDICT-EPFL/scaly/issues/35
[#15]: https://github.com/PREDICT-EPFL/scaly/issues/15
[#17]: https://github.com/PREDICT-EPFL/scaly/issues/17
[#18]: https://github.com/PREDICT-EPFL/scaly/issues/18
[#67]: https://github.com/PREDICT-EPFL/scaly/issues/67
[#21]: https://github.com/PREDICT-EPFL/scaly/issues/21
[#22]: https://github.com/PREDICT-EPFL/scaly/issues/22
[#73]: https://github.com/PREDICT-EPFL/scaly/issues/73
[#90]: https://github.com/PREDICT-EPFL/scaly/issues/90
[#25]: https://github.com/PREDICT-EPFL/scaly/issues/25
[#65]: https://github.com/PREDICT-EPFL/scaly/issues/65
[#66]: https://github.com/PREDICT-EPFL/scaly/issues/66
[#55]: https://github.com/PREDICT-EPFL/scaly/issues/55
[#68]: https://github.com/PREDICT-EPFL/scaly/issues/68
[#34]: https://github.com/PREDICT-EPFL/scaly/issues/34
[#39]: https://github.com/PREDICT-EPFL/scaly/issues/39
[#74]: https://github.com/PREDICT-EPFL/scaly/issues/74
[#75]: https://github.com/PREDICT-EPFL/scaly/issues/75
[#76]: https://github.com/PREDICT-EPFL/scaly/issues/76
[#44]: https://github.com/PREDICT-EPFL/scaly/issues/44
[#42]: https://github.com/PREDICT-EPFL/scaly/issues/42
[#58]: https://github.com/PREDICT-EPFL/scaly/issues/58
[#59]: https://github.com/PREDICT-EPFL/scaly/issues/59
[#86]: https://github.com/PREDICT-EPFL/scaly/issues/86
[#48]: https://github.com/PREDICT-EPFL/scaly/issues/48
[#41]: https://github.com/PREDICT-EPFL/scaly/issues/41
[#43]: https://github.com/PREDICT-EPFL/scaly/issues/43
[#94]: https://github.com/PREDICT-EPFL/scaly/issues/94
[#47]: https://github.com/PREDICT-EPFL/scaly/issues/47
[#91]: https://github.com/PREDICT-EPFL/scaly/issues/91
[#95]: https://github.com/PREDICT-EPFL/scaly/issues/95
[#96]: https://github.com/PREDICT-EPFL/scaly/issues/96
[#29]: https://github.com/PREDICT-EPFL/scaly/issues/29
[#32]: https://github.com/PREDICT-EPFL/scaly/issues/32
[#33]: https://github.com/PREDICT-EPFL/scaly/issues/33
[#53]: https://github.com/PREDICT-EPFL/scaly/issues/53
[#78]: https://github.com/PREDICT-EPFL/scaly/issues/78
[#51]: https://github.com/PREDICT-EPFL/scaly/issues/51
[#52]: https://github.com/PREDICT-EPFL/scaly/issues/52
[#72]: https://github.com/PREDICT-EPFL/scaly/issues/72
[#70]: https://github.com/PREDICT-EPFL/scaly/issues/70
[#205]: https://github.com/PREDICT-EPFL/scaly/issues/205
[#206]: https://github.com/PREDICT-EPFL/scaly/issues/206
[#207]: https://github.com/PREDICT-EPFL/scaly/issues/207
[#208]: https://github.com/PREDICT-EPFL/scaly/issues/208
[#88]: https://github.com/PREDICT-EPFL/scaly/issues/88
[#236]: https://github.com/PREDICT-EPFL/scaly/issues/236
[#241]: https://github.com/PREDICT-EPFL/scaly/issues/241
[#23]: https://github.com/PREDICT-EPFL/scaly/issues/23
[#24]: https://github.com/PREDICT-EPFL/scaly/issues/24
[#214]: https://github.com/PREDICT-EPFL/scaly/issues/214
[#220]: https://github.com/PREDICT-EPFL/scaly/issues/220
[#221]: https://github.com/PREDICT-EPFL/scaly/issues/221
[#225]: https://github.com/PREDICT-EPFL/scaly/issues/225
[#276]: https://github.com/PREDICT-EPFL/scaly/issues/276
[#301]: https://github.com/PREDICT-EPFL/scaly/issues/301
[#288]: https://github.com/PREDICT-EPFL/scaly/issues/288
[#334]: https://github.com/PREDICT-EPFL/scaly/issues/334
[#359]: https://github.com/PREDICT-EPFL/scaly/issues/359
[#193]: https://github.com/PREDICT-EPFL/scaly/issues/193
[#436]: https://github.com/PREDICT-EPFL/scaly/issues/436
[#365]: https://github.com/PREDICT-EPFL/scaly/issues/365
[#372]: https://github.com/PREDICT-EPFL/scaly/issues/372
[#427]: https://github.com/PREDICT-EPFL/scaly/issues/427
[#470]: https://github.com/PREDICT-EPFL/scaly/issues/470
[#478]: https://github.com/PREDICT-EPFL/scaly/issues/478
[#479]: https://github.com/PREDICT-EPFL/scaly/issues/479
[#480]: https://github.com/PREDICT-EPFL/scaly/issues/480
[#481]: https://github.com/PREDICT-EPFL/scaly/issues/481
[#492]: https://github.com/PREDICT-EPFL/scaly/issues/492
[#495]: https://github.com/PREDICT-EPFL/scaly/issues/495
[#496]: https://github.com/PREDICT-EPFL/scaly/issues/496
[#509]: https://github.com/PREDICT-EPFL/scaly/issues/509
[#491]: https://github.com/PREDICT-EPFL/scaly/issues/491
[#477]: https://github.com/PREDICT-EPFL/scaly/issues/477
[#429]: https://github.com/PREDICT-EPFL/scaly/issues/429
[#497]: https://github.com/PREDICT-EPFL/scaly/issues/497
[#511]: https://github.com/PREDICT-EPFL/scaly/issues/511
[#442]: https://github.com/PREDICT-EPFL/scaly/issues/442
[#594]: https://github.com/PREDICT-EPFL/scaly/issues/594
[#703]: https://github.com/PREDICT-EPFL/scaly/pull/703
[#704]: https://github.com/PREDICT-EPFL/scaly/pull/704
[#705]: https://github.com/PREDICT-EPFL/scaly/pull/705
[#706]: https://github.com/PREDICT-EPFL/scaly/pull/706
[#707]: https://github.com/PREDICT-EPFL/scaly/pull/707
[#741]: https://github.com/PREDICT-EPFL/scaly/issues/741
[#743]: https://github.com/PREDICT-EPFL/scaly/pull/743
[#746]: https://github.com/PREDICT-EPFL/scaly/issues/746
[#748]: https://github.com/PREDICT-EPFL/scaly/issues/748
