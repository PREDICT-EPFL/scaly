# Core API and compiler additions drafted alongside generated solvers

29 December 2026. Companion note to [generated_solvers_design_2026_12_28.md](generated_solvers_design_2026_12_28.md).

Writing the generated interior-point and sequential quadratic programming solvers (`qp_ipm`,
`nlp_ipm`, `nlp_sqp`) in idiomatic Scaly exposed several gaps in the core language, linear algebra,
and function boundary APIs. All of them are drafted and exercised in this branch so they can be
judged against real solver code before being extracted into standalone pull requests onto `main`.

This note lists every core addition drafted here, where it lives, what is settled, what still needs
a design decision, and a clean order to extract them.

## Inventory and extraction readiness

| Item | Main files | Ready to extract? | Notes |
|---|---|---|---|
| Expression constructors & indexing (`zeros`, `zeros_like`, `eye`, `clip`, NumPy/bool indexing, empty `norm_inf`, `IntEnum` -> `int32`) | `ir/expr.py` | Yes | Low risk, self-contained sugar and edge-case fixes |
| `triu` / `tril` (dense, batched, sparse pattern narrowing) | `ir/expr.py`, `linalg/dense.py` | Yes | Already replaces `_masked(..., np.tril(...))` in `linalg/dense.py` |
| `tree_map` and `all_finite` | `ir/expr.py` | `tree_map`: yes; `all_finite`: decide scope | `_where_tree` now builds on `_tree_map`; decide whether `all_finite` stays public or solver-local |
| `sc.nondifferentiable(fn)` | `function/api.py`, `ad/calls.py` | Yes | Replaces `custom_derivative(..., refuse=True)`; enforces refusal across calls and `vmap` |
| Zero-carry `scan` overloads | `function/sugar.py` | Yes | Typing-only addition (`xs: tuple[()] = ()` default) |
| `sc.linalg.analyze` & `Factorization` | `linalg/analyze.py`, `linalg/sparse.py`, `linalg/__init__.py` | Yes | Reusable symbolic sparse factorization handle used by all direct KKT backends |
| `@sc.function(..., outline=True)` boundary lowering hint | `function/{api,model,concrete,digest}.py`, `ir/range.py`, `passes/range/{__init__,scalarize,schedule}.py` | Review lowering policy first | Orthogonal to `.scalar()` / `.block()` and `symbolic_only=True`; marks `noinline` and blocks `scalarize` expansion |
| Method (`self`) binding on `@sc.function` | `function/{annotated,api,model}.py` | Review edge cases first | Per-instance `instance.__dict__` descriptor cache; no capture of outer `Expr`s |
| Exported `NamedTuple` / `CStruct` boundary & 8-argument `Tup` cap | *Not drafted — separate design thread* | Needs own design | Still forces `qp_ipm`/`nlp_ipm` export wrappers to flatten records into `Tup` and pack runtime settings into float vectors |

## Details by area

### 1. Expression helpers and indexing (`ir/expr.py`, `linalg/dense.py`)

- **Constructors and clipping**: `sc.zeros(shape, dtype=...)`, `sc.zeros_like(x)` (preserving
  dense and sparse patterns), `sc.eye(n, m=..., k=..., dtype=...)`, `sc.clip(x, lo, hi)`.
- **Indexing**: NumPy integer and boolean arrays directly in `expr[...]`, empty `norm_inf` returning
  `0.0`, and `IntEnum` constants coercing to `int32` instead of `float64`.
- **Triangular extraction**: `sc.triu(x, k=0)` and `sc.tril(x, k=0)` supporting dense matrices,
  batched inputs (rank >= 2), rectangular shapes, forward/reverse automatic differentiation (AD),
  and sparse inputs (narrowing the `CanonicalPattern` and gathering only surviving stored entries).
  `scaly.linalg.dense` now reuses `tril`/`triu` instead of its private `_masked` helper.

### 2. Tree utilities (`ir/expr.py`)

- **`sc.tree_map(fn, tree, *rest)`**: walks matching `NamedTuple`s and plain tuples (including
  nested combinations) and applies `fn` leaf-wise. `_where_tree` now delegates to `_tree_map`,
  eliminating duplicate tree walkers.
- **`sc.all_finite(*trees)`**: folds `isfinite(leaf).all()` over any mix of `Expr`s, tuples, and
  `NamedTuple`s. Integer and boolean leaves are treated as finite (matching NumPy) so mixed-dtype
  state records can be passed whole; `None` raises `TypeError` instead of silently becoming `NaN`.
- **Open question**: `tree_map` is clearly general-purpose; decide before extraction whether
  `all_finite` belongs on the top-level `sc.*` surface or inside `scaly.solvers.generated.common`.

### 3. Non-differentiable functions (`function/api.py`, `ad/calls.py`)

- **`sc.nondifferentiable(fn)`**: marks a `Function` so that active forward or reverse
  differentiation through either direct calls (`Call`) or mapped calls (`vmap`) raises
  `NotImplementedError` telling the user to attach `sc.custom_derivative`. Inactive dependencies
  pass through untouched, and wrapping the result with `sc.custom_derivative` overrides the refusal.
- Replaces the earlier `custom_derivative(..., refuse=True)` draft, which had mutually exclusive
  keyword arguments and a solver-specific error message.

### 4. Zero-carry `scan` typing (`function/sugar.py`)

- Adds `@overload` signatures for `sc.scan` with `init=()` and defaulted `xs=()`, covering indexed
  loops with no carry state (used in stage assembly and sweeps). Runtime behavior was already
  supported.

### 5. Reusable sparse factorization (`linalg/analyze.py`)

- **`sc.linalg.analyze(pattern, method="ldl"|"cholesky"|"lu", ...)`** returns a `Factorization`
  object holding the symbolic permutation, elimination tree, and factor sparsity pattern once,
  exposing `.factor(A)` and `.solve(factors, rhs)`.
- Used across the dense/sparse Karush-Kuhn-Tucker (KKT) backends for both quadratic programming
  (QP) and nonlinear programming (NLP).

### 6. Boundary lowering hint: `@sc.function(..., outline=True)`

- **What it means**: keep this function as its own C procedure at every call site.
  1. `passes/range/scalarize.py` never expands `CALL` nodes targeting an `outline=True` callee into
     their callers (neither in budget-driven expansion nor in single-call copy-folding).
  2. `passes/range/schedule.py` does not assume layout copies fold into an outlined scalar callee.
  3. `passes/range/__init__.py` marks the lowered `ProgramOp.PROC` with `noinline=True`, so
     `codegen/c.py` emits `static __attribute__((noinline))` (GNU dialect) or a `volatile` function
     pointer indirection (strict C dialect), and `pack_workspace.py` keeps its workspace frame
     separate.
  4. `function/digest.py` includes `outline` in the just-in-time (JIT) cache key.
- **Why it is distinct from `.scalar()` / `.block()` and `symbolic_only=True`**:
  - `.scalar()` and `.block()` govern how a function's *own body* lowers (straight-line scalar code
    versus loops over buffers).
  - `symbolic_only=True` governs the *typing and ABI boundary* (allowing `NamedTuple`,
    `tuple[Expr, ...]`, and bare `Expr` without a C ABI entry point).
  - `outline=True` governs the *call boundary* (keeping one shared C procedure at call sites). A
    helper can now have a `.scalar()` body *and* stay outlined as one `noinline` C procedure.
- **Open questions before extraction**:
  - Should the dual hint (`inline=True` / `boundary="auto" | "outline" | "inline"`) also exist, or
    is `outline: bool = False` the minimal surface?
  - Should `outline` be a decorator keyword on `@sc.function`, a chained method like `.outline()`
    matching `.scalar()` / `.block()`, or both? (Note: `.scalar()` and `.block()` currently live on
    `Expr`, not `Function`, because they are written on the returned expression inside a function
    body; putting `outline=True` on `@sc.function` keeps it explicitly attached to the procedure
    boundary.)

### 7. Method (`self`) binding on `@sc.function`

- Allows `@sc.function`, `@sc.function("name", ...)`, `@sc.function(bare=True, ...)`, and
  `@sc.function(symbolic_only=True, ...)` to decorate instance methods directly on Python classes
  (used by `MultistageKKT` in `kkt/block.py` and `RiccatiAugmentedKKT` in `kkt/riccati.py`,
  removing `__init__` closure boilerplate).
- **How it works**:
  - At class-definition time, when `@sc.function` runs inside a class body (`"__qualname__"` in the
    enclosing frame locals) and the first parameter is an unannotated receiver, `declarations`
    validates parameters `[1:]` eagerly and returns a `_MethodFunction` descriptor.
  - Accessing `obj.method` binds `functools.partial(fn, obj)` into a real `Function` cached on
    `obj.__dict__` (so nothing on the class retains dead instances, GC collects dead instances and
    their traced graphs cleanly, and `Tmp().method(...)` keeps the temporary alive; objects without
    `__dict__` fall back cleanly without caching).
  - Normal `Function` tracing rules apply unchanged: reading an outer symbolic `Expr` stored on
    `self` is refused by `trace_scope()`, avoiding any stale-capture cache bug.
  - `@staticmethod` above `@sc.function` continues to return an unbound `Function`.
- **Open questions before extraction**:
  - Behavior when a user explicitly annotates `self` (e.g. `self: Self` or `self: MyClass`) inside
    a class body: currently only an unannotated first parameter is treated as a receiver so that
    `@staticmethod @sc.function def f(x: sc.Vector2d)` stays unambiguous.
  - Whether mutating a Python scalar attribute on `self` after first trace is sufficiently clear
    under `@sc.function`'s trace-once semantics, or warrants a short note in the function guide.

### 8. Deferred: `NamedTuple` at the exported `@sc.function` / C ABI boundary

- Not implemented in this branch; tracked as its own design discussion (building on
  [records_and_grouped_c_2026_12_16.md](records_and_grouped_c_2026_12_16.md)).
- Today, `symbolic_only=True` allows `NamedTuple` records and > 8 parameters *inside* a graph, but
  exported entry points (`qp_setup`, `qp_update_*`, `qp_solve`, `nlp_solve`) still flatten records
  into `Tup[...]` (capped at 8 items) and pack runtime settings (including integer `max_iter`) into
  float vectors. Lifting records across the exported C ABI boundary would remove the remaining
  pack/unpack scaffolds in `qp_ipm/__init__.py`, `nlp_ipm/__init__.py`, and `nlp_sqp/__init__.py`.

## Suggested extraction order into `main`

1. **PR 1 — Small `ir/expr` ergonomics + `triu`/`tril` + `tree_map`** (`zeros`, `zeros_like`,
   `eye`, `clip`, NumPy/bool indexing, empty `norm_inf`, `IntEnum` -> `int32`, `triu`/`tril` with
   `linalg/dense.py` consolidation, `tree_map` with `_where_tree` consolidation, zero-carry `scan`
   overloads). Pure additions + internal cleanup, zero compiler risk.
2. **PR 2 — `sc.nondifferentiable`** (`function/api.py`, `ad/calls.py`, tests). Small, focused AD
   surface with clear semantics across direct and mapped calls.
3. **PR 3 — `sc.linalg.analyze` & `Factorization`** (`linalg/analyze.py`, `linalg/sparse.py`,
   `docs/api/linalg.md`). Independent of solvers, useful to any repeated sparse linear solve.
4. **PR 4 — `@sc.function(..., outline=True)` boundary hint & method binding** (after settling the
   open questions in Sections 6 and 7 above, plus snapshot/lowering review since it touches
   `passes/range/`).
5. **Separate design thread — Exported `NamedTuple` / `CStruct` boundary & 8-item `Tup` cap**.
6. **Generated solvers PR(s)** (`scaly.solvers.generated`), landing cleanly on top of PRs 1–4.
