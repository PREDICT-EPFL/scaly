# The codebase

Use this page to find the files involved in a compiler change and check their allowed dependencies.
The [architecture guide](../how_it_works/architecture.md) explains the compilation process, and
[contributing](contributing.md) covers setup and validation.

## Package map

One line of ownership per module. Every module states the same thing in its own docstring, at more
length. If the two disagree, the docstring wins. The `__init__.py` files are not listed, and
each one's docstring says what its package owns.

```
src/scaly/
  __init__.py            curated public re-exports, and nothing else

  ir/                    dialect definitions, verification, text, pass infrastructure
    types.py             DType, DeviceSpec, TensorType, SparsityPattern
    layout.py            declared dense and sparse value orders and immutable boundary indices
    expr.py              ExprOp, OP_INFO, Expr, interning, builders, topo, format_expr
    einsum.py            labelled contractions built from existing tensor operations
    support.py           lazy value support over flat logical coordinates
    expr_spec.py         expression-dialect verify rules, verify_expr
    program.py           ProgramOp, RangeKind, ProgramNode, interning, builders
    program_spec.py      program-dialect verify rules, verify_program
    range.py             RangeOp, AxisType, range domains, RangeNode, interning, builders
    range_spec.py        range-dialect verify rules, verify_range
    spec.py              the shared Rule/Spec table machinery and the one VerifyError
    match.py             Pattern, PatternMatcher, rewrite: how a pass is defined and applied
    text.py              the stable assembly listing of each dialect

  passes/                every concrete IR-to-IR transformation
    arith.py             shared arithmetic identities and scalar constant evaluation (simplify_arith, fold_program)
    expr.py              simplify, constant folding, CSE            (Expr -> Expr)
    range/               the loop compiler: expressions to range stores to one program
      __init__.py        lower_function, which runs the passes below and then the program passes
      functions.py       names, normalization and types of the functions one lowering reaches, and LoweringError
      index_map.py       affine boxes, tiled regions, affine runs and scatter fan-in of static integer maps
      symbolic.py        exact bounds, evaluation, and the divandmod and table-folding rules
      rangeify.py        expressions to stores: coordinate rules, scatter pullback, sparse layouts
      split_stores.py    stores split where the rule that gives their entries changes
      inline_stores.py   cost-based substitution of private stores at indexed reads
      stages.py          maps cut, joined and read in stage order, so that one loop computes all that a stage writes
      fuse.py            stores around a loop moved into its body, and loop results nothing reads dropped
      scalarize.py       small ranges and static carried loops written out, with known zeros folded
      schedule.py        each remaining range vectorized or looped for a ScheduleTarget
      contract.py        stored-entry contraction regions and ordered runtime scatters
      demand.py          which entries are read and when, so that only those are computed
      bufferize.py       stores to the loop nests, buffers and accumulators of one procedure
    program/             C preparation of a bufferized program     (ProgramNode -> ProgramNode)
      __init__.py        explicit PASS_PIPELINE and optimize_program
      _common.py         shared buffer references, loop helpers and names
      scheduling.py      shared scalar value scheduling
      vector.py          the chunk, lane and local-storage form of a vectorized loop, built by bufferize
      general C preparation
        _common.py            prune_procedures, which drops procedures nothing calls
        merge_procedures.py   one definition for procedures equal up to their local names
        hoist_reciprocals.py  optional invariant divisor reciprocals with scalar-definition checks
        disjoint.py           the pointer parameters that nothing else overlaps, for restrict
        pack_workspace.py     buffer lifetime packing and spills to the caller's workspace
        prepare_scalar.py     depth bounds for statements that still need scalar scheduling
        narrow_tables.py      constant index tables stored at the width their entries need

  function/              the frontend
    model.py             Function declarations, instance registry, lifted transforms
    concrete.py          concrete expression graphs, graph validation, calls and factory
    extern.py            frozen C library descriptions and concrete external function declarations
    spec.py              runtime metadata for flattening arguments and rebuilding results
    annotated.py         tensor and tuple annotations and their interpretation
    digest.py            the digests of a graph and of the installed source that the JIT index keys on
    factory.py           the typed derivative specs and the AD each dispatches to
    api.py               the @function decorator and the convenience derivative wrappers
    sugar.py             typed mapped callables, markers, and the private LOOP node builder

  ad/                    derivative construction, all of it inside the expression dialect
    forward.py           jvp, jvp_many
    reverse.py           vjp and the transpose rules of the structural ops
    rules.py             the elementwise table: partials, NumPy folds, program ops and C spellings
    calls.py             call and map derivative rules, helper construction, mapped seed layout
    helpers.py           the key and the name of every forward and adjoint helper AD derives for a call
    derivatives.py       jacobian, gradient, hessian, finite_difference
    sparsity.py          structural sparsity patterns and greedy coloring; no AD in it
    sparse.py            sparse_jacobian, sparse_hessian: AD driven by a structural pattern

  codegen/
    abi.py               the pointer ABI: signature, status codes, mangling, the C types a module shares
    c.py                 ProgramNode -> GNU vector C or scalar C99 loops; no lowering policy of its own
    cpp.py               the C++ header: the Buffer template and a namespace per function
    casadi.py            the CasADi 3.8 layer: query functions, CSC encoding, layout checks
    __main__.py          compatibility shim for `python -m scaly.codegen`
    solver.py            solver extern libraries and their options/statistics interface
    aot.py               one lowering of one or several Functions -> CModule, the C header, the file-writing driver, the CLI
    jit.py               CModule -> compile, cache, dlopen, ctypes dispatch; the index that skips rendering on a hit
    toolchain.py         CPU build recipes, native feature detection, compiler discovery, cache root
    external.py          external-library fingerprints, object compilation and build-manifest export

  solvers/
    model.py             solver descriptors, stage oracle records and extern Functions
    problem.py           typed backend-free Problem declarations and their stacked NLP form
    ocp.py               the discrete-time OCP builder and its general and stage-form problems
    solver.py            backend selection and the parameter-based Solver call
    graph.py             the solver queries over a Function graph
    registry.py          plugin discovery and protocol validation
    paths.py             vendored solver library and header discovery
    stats.py             the versioned solver-statistics ABI and SolverStatus
    stages.py            stage layouts and their detection from NLP sparsity
    qp.py nlp.py         quadratic proof/extraction and the NLP solver descriptor
    _oracle.py           shared oracle-assembly helpers
    _stage.py            dense derivatives mapped over a builder's stage Functions

  linalg/                linear algebra as library Functions over LOOP, with custom derivative rules
    dense.py             triangular solves, Cholesky, LDL^T and LU, their solves and rules, stacks over leading axes
    entry.py             the solve, cholesky and ldl entry points, choosing dense or sparse by matrix type
    sparse.py            sparse Cholesky and LDL^T and their solves, loops over the symbolic analysis' tables
    symbolic.py          orderings, elimination tree and the pattern of L for sparse factorizations, from a pattern alone

  inspect.py             the text compiler report: pass times or work counts, intermediate stages, per-procedure counts

  viz/
    graph.py             graph JSON, colors and labels; presentation, not compiler text
    recording.py         records a render by registering into codegen's observer hook
    serve.py             the tiny recording browser

  utils/
    env.py               the environment variables and platform facts scaly reads
    names.py             NameScope allocation and C identifier spelling for passes and code generation
    torch_state_dict.py  reading PyTorch checkpoints without depending on torch
```

Solver backends are not in this tree. Each is a separate distribution under `plugins/`
(`scaly-piqp`, `scaly-ipopt`, `scaly-sqp`, `scaly-fatrop`) discovered through an entry point. See
[Solver plugins](solver_plugins.md). `tests/` mirrors this layout directory for directory.

## Import layers

Every module has an import layer. A module may import modules in its own import layer or a lower
one, never a higher one.

| Import layer | Modules | Why here |
| --- | --- | --- |
| 0 | `utils/*` | Leaves. Environment, identifier spelling and file parsing; no scaly concepts. |
| 1 | `ir/*` | The vocabulary. The three dialects, their verifiers, their text, and the machinery for defining passes. |
| 2 | `passes/arith`, `passes/expr`, `ad/rules`, `ad/sparsity`, `solvers/{stats,stages}`, `linalg/symbolic` | Above import layer 1 but below the frontend: shared arithmetic identities, expression rewrites, the elementwise table, structural sparsity, solver statistics, stage layouts and the symbolic analysis of sparse factorizations. Nothing here imports `Function` at run time. |
| 3 | `function/{model,concrete,spec,annotated,digest,extern}` | Function declarations, concrete graph instances, signature annotations and runtime metadata, external declarations, and the digest of a graph. |
| 4 | `ad/{forward,reverse,calls,helpers,derivatives,sparse}`, `function/sugar` | Differentiation, which has to look inside a callee, and the one builder that does too (`vmap`). |
| 5 | `function/{factory,api}`, the rest of `solvers/`, the rest of `linalg/` | The user-facing request layer: typed derivative specs, the decorator, the solver builders, and the library Functions built with them. |
| 6 | `passes/range/*`, `passes/program/*` | Lower whole Functions, including their solver callees, through the range dialect, and prepare the program for C. |
| 7 | `codegen/*` | The backend: render, compile, load, dispatch. |
| 8 | `inspect`, `viz/*` | Observe the backend. Nothing in the compiler depends on them. |
| 9 | `scaly/__init__` | The public names sit above everything they re-export. |

`passes/` straddles the frontend: its expression rewrites are below `Function` (import layer 2)
and its lowering is above it (import layer 6). `linalg/` does the same: its symbolic analysis
reads only a pattern and sits at import layer 2, while its factorizations are Functions at import
layer 5. Enforcement is per module, not per package, so this is legal. Package `__init__` files carry their own entry, set by what they re-export:
`scaly.function` re-exports names from import layer 3 and is import layer 3, while `scaly.passes`
re-exports nothing and sits at import layer 1, below both of its modules.

`tests/test_import_layering.py` checks this table against every Python module. It checks imports
inside functions as well as module-level imports, rejects cycles outside the recorded exceptions,
and verifies that each exception is still needed. It also imports each module first in a fresh
interpreter to catch failures caused by partially initialized packages.

The test excludes `if TYPE_CHECKING:` imports and dynamic plugin loading through `EntryPoint.load`.
These can still create dependencies, as the [text renderer example](#dependencies-the-table-cannot-see) shows.

### The two sanctioned exceptions

Numerical calls and visualization need connections that do not fit a simple import hierarchy.
They use the following arrangements:

1. `function/concrete.py`, at layer 3, imports `codegen/jit`, at layer 7, inside `_jit()`.
   Explicit compilation, numerical evaluation, recompilation, and solver statistics all use this helper. It is the only
   upward import recorded in `SEAM`, and the import-layer test checks that it remains one statement.
2. Visualization registers a hook with code generation. `codegen/aot.py` defines `RenderObserver`
   and `register_render_observer`, and `viz/recording.py` registers its observer when imported.
   This allows code generation to notify the visualizer without importing it. The import still
   runs from layer 8 to layer 7, so it needs no `SEAM` entry.

`scaly/__init__.py` does not import `scaly.viz`. An ordinary `import scaly` must not enable
recording for an application that never uses visualization.

### Dependencies the table cannot see

`ir/text.py` resolves a declared `Function` and renders its concrete instance by reading its `name`, `inputs`, `outputs`, `input_names`, and
`output_names` attributes. Its import exists only under `TYPE_CHECKING`, so the import-layer test
does not see this dependency. If you change those attributes, update the renderer and run
`tests/viz/test_assembly.py` too.

`ir/expr.py`, `ir/support.py` and `ad/sparsity.py` import `ConcreteFunction`, and the first and
last also `_Extern`, only under `TYPE_CHECKING`, to annotate the callees whose graphs and custom
rules they read. `function/concrete.py` imports `SolverDescriptor` the same way to type
`ConcreteFunction.descriptor`. These modules run without the import they name, and ty checks
their reads against its types.

## Where to add things

A scalar math op touches three files. Its row in the elementwise table carries everything the
passes need to know about it.

Every expression op also needs a support classification in `OP_INFO`: reuse its `pattern_rule`
or set `support_rule`. For deliberately unknown support, add the op to the unknown set in
`tests/test_op_coverage.py`.

A `rangeify` rule in `passes/range/rangeify.py` takes a node and the coordinates its reader asks
for. It returns the operands it reads, each with the coordinates it reads them at, and a function
that builds the value from those reads. An operand is computed only at the coordinates some rule
asked for, so a rule must list every read it makes.

| To add | Touch |
| --- | --- |
| A scalar math op | `ExprOp`, `OP_INFO` and the `COMMON_ELEMENTWISE_UNARY` or `_BINARY` set in `ir/expr.py`; a matching `ProgramOp` in `ir/program.py` and its category set; a row in `ELEMENTWISE` in `ad/rules.py` giving its partials, NumPy fold, program op, C spelling and whether it is an expensive libm call. Verification, both AD modes, constant folding, lowering, C rendering and fusion read these |
| A structural expression op | `ExprOp` and `OP_INFO` in `ir/expr.py`; a verify rule in `ir/expr_spec.py`; its pushforward in `ad/forward.py` and its transpose in `ad/reverse.py`; its own rule in `_RULES` in `passes/range/rangeify.py`; and a structural rule in `ad/sparsity.py` |
| An expression rewrite | a pattern in `passes/expr.py` |
| An arithmetic identity | a rule in `simplify_arith` in `passes/arith.py`; it reaches expression graphs, written-out ranges and program statements through their adapters |
| A range pass | a module in `passes/range/` and its call in `lower_function` in the package's `__init__.py`, followed by `verify_range` |
| A C-preparation pass | a module in `passes/program/` and an explicit entry in its `__init__.py` pipeline |
| A range op | `RangeOp` and its builder in `ir/range.py`; a rule in `ir/range_spec.py`; a branch in `render_range_assembly` in `ir/text.py`; its handling in the `passes/range/` passes that meet it. Scalar math reuses `ProgramOp` and needs none of these |
| A program op | `ProgramOp`, its builder, and the right op-category set (`SCALAR_OPS`, `UNARY_FN_OPS`, ...) in `ir/program.py`; a rule in `ir/program_spec.py`; a branch in `ir/text.py` for a statement op (scalars need none); the C spelling in `codegen/c.py` |
| A derivative kind | a frozen `DerivSpec` subclass in `function/factory.py`, plus a wrapper in `function/api.py` |
| A solver backend | a distribution under `plugins/`, an entry point, and a `render_wrapper` hook; see [Solver plugins](solver_plugins.md) |
| A public name | the re-export and `__all__` entry in `scaly/__init__.py`, or a subpackage's `__init__.py` for a lower-level name, and a `:::` entry on an [API page](../api/index.md). Only package `__init__.py` files and `function/factory.py`, which is `sc.factory`, define `__all__` |
| A module | an entry in `IMPORT_LAYERS` in `tests/test_import_layering.py`, a one-line ownership docstring, and a test file in the mirrored place under `tests/` |

## The rules that keep it this way

1. Keep imports within the allowed layers. Record a justified permanent exception in `SEAM`.
   Temporary migration exceptions go in `TOLERATED` and must be removed when the migration ends.
2. Give each concept one owning module. State that responsibility in the module docstring.
3. Do not load an intermediate-representation class under two module paths. Each node class shares
   structurally identical nodes through its own intern table. Loading a second copy creates a second
   table and breaks the identity assumptions used by differentiation and expression reuse.
4. Choose implementations in `passes/range/`. `codegen/c.py` renders those choices as C.
   An optimization implemented only in the renderer cannot be inspected or reused by compiler passes.
5. Lower once per render. The header, source, workspace size, and link flags must come from the
   same `_RenderCtx` so that all generated artifacts agree.
6. Keep visualization optional. Register the observer when `scaly.viz` is imported.
7. Raise for unsupported operations or a missing compiler. Scaly has no interpreter fallback.
8. Follow the [versioning policy](versioning.md) when changing public names or generated interfaces.

Two tests carry most of this. `tests/test_import_layering.py` holds the import-layer table and the
exceptions, and `tests/test_import_boundaries.py` pins the public names (`sc.Expr is ir.expr.Expr`,
every dialect verifies through the same `Spec` type, retired module paths and vocabulary stay gone).

