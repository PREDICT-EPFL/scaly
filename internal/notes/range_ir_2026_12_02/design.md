# Range Intermediate Representation (Range IR) Loop Compiler Design

**Status:** Settled design (2026-12-02; revised 2026-12-02 to promote Range IR to a third dialect
in `src/scaly/ir/`; revised 2026-12-04 after [#560](https://github.com/PREDICT-EPFL/scaly/issues/560)
to rename `STAGE`/`remove_stage` to `STORE`/`inline_stores`, move unified `scalarize` before
`schedule`, add loop-multiplicative staging, and simplify contraction/vector scheduling), recorded
as Decision 16 in [`core_compiler_roadmap.md`](../core_compiler_roadmap.md#decisions) and tracked in
[#558](https://github.com/PREDICT-EPFL/scaly/issues/558) →
[#564](https://github.com/PREDICT-EPFL/scaly/issues/564) →
[#559](https://github.com/PREDICT-EPFL/scaly/issues/559) →
[#560](https://github.com/PREDICT-EPFL/scaly/issues/560) →
[#573](https://github.com/PREDICT-EPFL/scaly/issues/573) →
[#570](https://github.com/PREDICT-EPFL/scaly/issues/570) →
([#571](https://github.com/PREDICT-EPFL/scaly/issues/571) ∥
[#561](https://github.com/PREDICT-EPFL/scaly/issues/561)) →
[#562](https://github.com/PREDICT-EPFL/scaly/issues/562).

**Context:** Harvested tests, measurement scripts, and timing gates from the paused
[#71](https://github.com/PREDICT-EPFL/scaly/issues/71) pull requests live alongside this note in
[`harvested_issue71_gates.md`](harvested_issue71_gates.md) and [`issue71_studies/`](issue71_studies/).
Prior surveys and evidence informing this design:
[`core_compiler_roadmap.md`](../core_compiler_roadmap.md),
[`perf_2026_09_07/tinygrad_rangeify.md`](../perf_2026_09_07/tinygrad_rangeify.md),
`lowering_fusion_layer4_2026_11_19/README.md` (archived in git history),
[`piqp_multistage_arrow_2026-11-26/README.md`](../piqp_multistage_arrow_2026-11-26/README.md),
and tinygrad's `tinygrad/codegen/{rangeify,indexing,prepare,simplify}.py`, `codegen/opt/postrange.py`,
and `uop/divandmod.py`.

Abbreviations used below: **AD** (automatic differentiation), **ABI** (application binary interface),
**CSE** (common subexpression elimination), **CSR** and **CSC** (compressed sparse row and column
storage), **IR** (intermediate representation), **MPC** (model predictive control), **OCP** (optimal
control problem), **QP** (quadratic program), **SIMD** (single instruction, multiple data),
**SpGEMM** (sparse-sparse matrix multiplication), **ULP** (unit in the last place).

---

## 1. Why rebuild the loop compiler now

On `main` (`c4dba02a`), `src/scaly/passes/lowering/` (3,894 lines across 14 files) and
`src/scaly/passes/program/` (3,508 lines across 16 files) total **7,402 lines across 30 files**.
Both packages jump directly from `Expr` to imperative `ProgramNode` (explicit mutable buffers,
`STORE` statements, and flat loops) and then try to recover high-level structure afterward. Four
recurring failure modes trace back to that single missing middle layer:

1. **Fragmented fusion and demand.** Fusion is split across five mini-planners in `fusion.py`,
   a post-plan `demand.py` that cannot remove buffers already chosen by `plan_fusion`, imperative
   symbolic re-evaluation in `fuse_ranges.py`, and separate seed-map planning in `plans.py`. Moving
   elementwise fusion into lowering ([#452](https://github.com/PREDICT-EPFL/scaly/pull/452))
   regressed the Fatrop paper-chain M = 6 stage Hessian from **1,832 µs to 4,260–4,516 µs** (2.5×
   slower; `perf` attributes ~50% of cycles to 24 unfused scalar product-store loops), and
   [#427](https://github.com/PREDICT-EPFL/scaly/issues/427) / [#551](https://github.com/PREDICT-EPFL/scaly/pull/551)
   needed a 4-file `gathered_scatter_sum` special case plus fitted density thresholds (`1/20`,
   `1/10`) that still missed fused readers. Sparse CSR→CSC chains (`2 * tanh(sin(x))`,
   [#473](https://github.com/PREDICT-EPFL/scaly/issues/473)) cannot fuse across layouts.
2. **Scheduling, vectorization, and scalarization fight over pass order.** `scalarize` runs before
   `fuse_ranges`, which runs before `widen_ranges`, which runs before `pack_workspace`. Fixing one
   example breaks another: [#554](https://github.com/PREDICT-EPFL/scaly/pull/554) disabled
   scalarization on carried bodies to expose vectorizable loops (losing sparse constant folding on
   small carried bodies); [#555](https://github.com/PREDICT-EPFL/scaly/pull/555) threaded `lanes`
   back into lowering and emitted duplicate `_lanes` procedures; `X @ W.T` runs **8.6× slower**
   than `sc.vmap(W @ x, 64)` (154 µs vs 17.6 µs); and at fixed 8 lanes, the Gram product `a @ a.T`
   fell off a 304 ns cliff because 8 columns failed widening's two-group trip check.
3. **Eager bufferization creates copy storms.** Because `Expr` ops allocate private buffers before
   seeing consumers or in-place carries, `sc.vmap(stage, 8)(z)` without `.ravel()` allocates an
   8,960-byte staging buffer plus a copy loop on `main`, and generated sparse QP solvers spend
   **51M vs 4.1M `memcpy`/`memset` instructions** on `YAO` (35.6 ms vs PIQP's 12.3 ms,
   [#532](https://github.com/PREDICT-EPFL/scaly/issues/532)) and **54M vs 0.9M** on `CVXQP1_M`.
4. **Disconnected loop emitters and weak index algebra.** Dense nests, sparse stored plans,
   seed-support plans, and `CALL`/`LOOP` each emit `ProgramNode` separately. Batched sparse
   `MATMUL` ([#403](https://github.com/PREDICT-EPFL/scaly/issues/403)) raises `NotImplementedError`;
   `affine.py` cannot compress piecewise-affine or periodic maps ([#446](https://github.com/PREDICT-EPFL/scaly/issues/446),
   forcing 234 lines of user-space extraction in `examples/piqp_multistage/periodic.py`); and the
   Fatrop M = 6 Hessian still contains **273 scalar loops with `/` or `%`** even after `#548`'s
   demanded-box rewrite.

Rebuilding the middle layer around a **Range IR** before tagging `0.2.0` replaces these interacting
patches with one small, principled loop compiler (target ~2,200–2,800 lines) while keeping every
front-end, AD, linear algebra, solver, and C code-generation interface untouched.

### Terminology: vectorization vs scalarization

This design retires the phrase **"lane widening"** and the pass name `widen_ranges`. In the Range
IR, there is no post-hoc pass that widens an already-emitted scalar loop; one scheduler chooses
directly between:

- **Vectorization** (`AxisType.VECTOR`): keep a range as explicit SIMD lanes all the way to C.
- **Scalarization** (`AxisType.UNROLL`): expand a range into hash-consed scalar expressions so
  structural zeros fold away and common subexpressions collapse.
- **Looping** (`AxisType.LOOP`, `AxisType.REDUCE`, `AxisType.CARRIED`): emit a scalar C `for` loop.

The contrast between **vectorization** and **scalarization** matches what the compiler actually
does. The width parameter is likewise renamed from `lanes=` / `--lanes` / `SCALY_LANES` to
**`vector_width=`** / **`--vector-width`** / **`SCALY_VECTOR_WIDTH`** (used inside `passes/range/`
from Issue 1, and switched on the public API, CLI, C macros, and snapshots once in Issue 5).

---

## 2. Pipeline boundary and what stays untouched

Scaly moves to **three verified dialects**: `Expr` (`ir/expr.py`, whole-tensor math), `RangeNode`
(`ir/range.py`, functional indexed iteration and scheduling), and `ProgramNode` (`ir/program.py`,
imperative statements and memory). Range IR's vocabulary, verifier (`ir/range_spec.py`,
`verify_range`), and assembly printer (`render_range_assembly` in `ir/text.py`) sit at Import
Layer 1 alongside `expr` and `prog`, while its passes live in `src/scaly/passes/range/` — replacing
the private `IterationPlan`, `FusionPlan`, `DemandPlan`, and `SeedMapPlan` structures with one
hash-consed functional loop graph. *(Revised 2026-12-02: replaced "Scaly keeps two dialects and
Range IR stays private inside `passes/range/`", because Range IR now owns fusion, scheduling, and
scalarization and needs verified pass boundaries and readable assembly listings across
[#559](https://github.com/PREDICT-EPFL/scaly/issues/559)–[#561](https://github.com/PREDICT-EPFL/scaly/issues/561).
The dialect stays internal — nothing exported from `scaly/__init__.py` and no `docs/how_it_works/`
changes — until [#562](https://github.com/PREDICT-EPFL/scaly/issues/562) cuts over (which re-exports
`sc.render_range_assembly` alongside `sc.render_expr_assembly` and `sc.render_program_assembly`);
`scaly.viz` stays out of scope while unmaintained.)*

```
Expr (ir/expr.py, ad/, linalg/, solvers/)
  │
  ▼  1. mop_cleanup             (collapse trivial reshape/transpose/slice/pack chains on Expr)
  ▼  2. rangeify                (reverse-toposort range propagation, relational scatter-gather
  │                              pullback, multi-consumer + loop-multiplicative staging, exact
  │                              demand, zero-cost invariant views, cached callee graphs,
  │                              one-pass select split)
  ▼  3. symbolic + index_map    (divandmod, vmin/vmax bounds, piecewise-affine/periodic compression)
  ▼  4. inline_stores           (honest cost-based private store inlining vs materialization)
  ▼  5. scalarize               (unified decide + expand UNROLL with zero-folding, CSE, and lazy
  │                              static carried-loop partial evaluation — before vector scheduling)
  ▼  6. schedule                (local non-transitive vectorization, top-down outer Mapped lanes,
  │                              unit-stride axis choice, unified 2-case contractions, amortized
  │                              operand staging, loaded-bound/dense partial accumulators)
  ▼  7. bufferize               (STORE → BUFFER/STORE, destination passing, in-place reuse,
  │                              vector-aware chunk scoping)
  ▼
ProgramNode (ir/program.py)
  │
  ▼  Thin C-prep passes         (general: pack_workspace, hoist_reciprocals, name_products,
  │                              coalesce_stores, prepare_scalar, prune_procedures;
  │                              multistage/colored-Hessian: pack_masks, fold_reorders)
  ▼
C codegen & ABI (codegen/c.py [incl. vector SELECT], aot.py, jit.py)
```

**Untouched packages:** `ir/expr.py`, `ir/expr_spec.py`, `ir/types.py`, `ir/support.py`,
`ir/layout.py`, `ir/program.py` (at most minor cleanup of obsolete attrs at cutover), `function/`,
`ad/`, `linalg/`, `solvers/`, `plugins/`, and `examples/`. `codegen/c.py` gains only vector
`SELECT` lane blending (~15 lines, [#571](https://github.com/PREDICT-EPFL/scaly/issues/571)); the
rest of `codegen/`, the C ABI, typed workspace struct, sparse leaf header tables, and all public
Python APIs stay unchanged.

**Retired at cutover (Issue 5):** the old `src/scaly/passes/lowering/` stack (fusion, demand,
plans, schedule, movement, gather, contraction, reduce, elementwise, calls, in_place, ctx) and the
superseded imperative passes in `src/scaly/passes/program/` (`scalarize.py`, `fuse_ranges.py`,
`widen_ranges.py`, `fold_tiles.py`, `unroll_unit_loops.py`, `hoist_invariant.py`, and most of
`fold_arith.py`).

---

## 3. Range IR vocabulary

A `RangeNode` (in `src/scaly/ir/range.py`, verified by `src/scaly/ir/range_spec.py`, printed with
the `range.` prefix by `render_range_assembly` in `src/scaly/ir/text.py`) is a frozen, hash-consed
dataclass `(op, args, attrs, dtype)` — the same pattern as `Expr` and `ProgramNode`, so
`ir/match.py`'s `PatternMatcher` works on it directly. Scalar compute reuses `ProgramOp`'s
`SCALAR_OPS` (`op: RangeOp | ProgramOp`) rather than duplicating scalar math ops. Every node
represents a **pointwise value parameterized by the free `RANGE` nodes in its subgraph**, except
`STORE`, `SPARSE_CONTRACT`, `SCATTER_ADD`, `CALL`, and `CARRIED_LOOP`, which represent explicit
storage or control boundaries.

### 3.1 Typed range domains and scheduling tags

Tinygrad's `RANGE` carries only an integer bound `0..N`. Scaly's sparse matrices, ragged loops,
mapped stages, and carried loops need five domain kinds on `RangeDomain`, orthogonal to the
scheduler's `AxisType`:

| `RangeDomain` | Iteration space | Origin |
| --- | --- | --- |
| `Dense(length)` | `0 <= r < length` | Dense tensor axes, dense reductions, output coordinates |
| `Compressed(ptr, outer)` | `ptr[outer] <= r < ptr[outer + 1]` | CSR/CSC row/column scans, relational scatter fan-in, ragged `LOOP` bounds |
| `SparseSlot(pattern, order)` | `0 <= k < nnz(pattern)` with static `(row(k), col(k))` in `order` (`"csr"`, `"csc"`, `"canonical"`, or custom) | Stored sparse operands and sparse outputs ([#473](https://github.com/PREDICT-EPFL/scaly/issues/473)) |
| `Mapped(length)` | `0 <= m < length`, independent invocations | `sc.vmap` / carry-free `LOOP` |
| `Carried(bound, trip, cond)` | `0 <= t < min(bound, trip)` with optional `cond` early exit | `sc.scan` / `sc.while_loop` |

Every `RANGE` node also carries an `axis_type: AxisType`:

- `LOOP` — sequential loop axis (default before scheduling).
- `REDUCE` — reduction axis (bound by an enclosing `REDUCE` node; non-carried floating-point
  reductions permit associative splitting into per-lane partial accumulators when vectorized).
- `VECTOR` — vectorized SIMD axis (`width` lanes, kept explicit through bufferization to C).
- `UNROLL` — scalarized axis (expanded to hash-consed scalar/vector expressions before bufferization).
- `CARRIED` — sequential carry axis (never vectorized across trips, never fused with independent
  consumers; inner axes inside one trip remain eligible for `VECTOR` or `UNROLL`).

### 3.2 Closed op set (`RangeOp`)

1. **Bindings and indexing:**
   - `PARAM(name, shape, pattern, layout, intent)` — function input, output, or loop carry slot.
   - `CONST(value)` — scalar constant or static read-only table (data arrays, `rowptr`/`colidx`,
     compressed index tables).
   - `RANGE(id, domain, axis_type)` — index variable (`int64` / `int32`).
   - `INDEX(source, coords..., valid=True)` — read `source` at symbolic integer coordinate(s),
     returning `0` when `valid` is statically or dynamically false. `source` may be a `PARAM`,
     `CONST`, `STORE`, `SPARSE_CONTRACT`, `SCATTER_ADD`, `CALL`, or `CARRIED_LOOP` output.
2. **Scalar / pointwise compute:**
   - The exact scalar subset of `ProgramOp` (unary math, binary arithmetic, comparisons, boolean
     ops, `SELECT`, `CAST`, `FLOORDIV`, `MOD`, `ISFINITE`). No tensor-level elementwise ops exist
     in Range IR.
3. **Reduction:**
   - `REDUCE(kind, body, ranges...)` where `kind ∈ {ADD, MAX, MIN, PROD}` and `attrs["ordered"]`
     records whether exact left-to-right order is pinned (e.g., `vector_width=1` or explicit order
     test). Promoted floating-point carried reductions (`attrs["promoted"]`) may reassociate across
     SIMD lanes when vectorized (consistent with Decision 13).
4. **Buffer materialization (`STORE`, renamed from `STAGE` in [#573](https://github.com/PREDICT-EPFL/scaly/issues/573)):**
   - `STORE(dest, position, value, write_ranges...)` — defines an array written at `position` over
     `write_ranges` with scalar `value` (tinygrad's `BUFFERIZE`, mirrored on `ProgramOp.STORE` so
     Range IR does not collide with optimal-control time stages). Consumers read it via
     `INDEX(store, read_coords...)`. Before scalarization, `inline_stores` can eliminate a private
     `STORE` by substituting `read_coords` into `write_ranges`.
5. **Workspace-backed sparse contraction (`SPARSE_CONTRACT`):**
   - `SPARSE_CONTRACT(lhs, rhs, out_pattern, batch_ranges, mode)` — covers Gustavson SpGEMM,
     sampled sparse products `(A @ B)[P]`, and batched sparse `MATMUL`
     ([#403](https://github.com/PREDICT-EPFL/scaly/issues/403)). Pull-based `REDUCE` cannot express
     `O(nnz)` Gustavson scatter-accumulate without scanning `O(m · n)` empty slots, so this stays
     one explicit primitive that owns its sparse work array and lowers directly to tight CSR/CSC
     loops during bufferization. Batch dimensions are ordinary enclosing `Range`s (so batched
     sparse `MATMUL` works uniformly with `Mapped` and `Dense` batch axes).
6. **Runtime scatter (`SCATTER_ADD`):**
   - `SCATTER_ADD(base, value, place_coords, src_ranges, mode, in_place_hint)` — used when
     scatter indices are runtime-dependent (`ExprOp.SCATTER` with dynamic index operand) or when a
     static scatter is not pulled back by a sole `GATHER`. Static scatters read by a `GATHER` are
     eliminated relationally during `rangeify` (Section 4.3).
7. **Control flow and external calls:**
   - `CALL(callee_kind, target, inputs..., output_index, invocation_key)` — covers `EXTERN`,
     `PRINT`, `COND` branches, and non-inlined `CALL`s.
   - `CARRIED_LOOP(inits, seq_inputs, body_graph, cond_graph, carried_range, output_specs, in_place_slots)`
     — structured loop node whose `body_graph` and `cond_graph` are themselves `RangeGraph`s,
     scheduled jointly with the enclosing graph.

### 3.3 How `Expr.support` and `CanonicalPattern` flow through Range IR

- **Stored patterns (`CanonicalPattern`)** define the iteration space of sparse inputs and outputs
  as `SparseSlot(pattern, order)` or `(outer, Compressed(ptr, outer))`. No pass walks `m × n`
  dense pairs for a sparse tensor.
- **Derived support (`Expr.support`)** is consulted during `rangeify` and `scalarize`:
  - If `INDEX(node, coords)` is evaluated at a statically known entry outside `node.support`, it
    folds directly to `CONST(0)` with zero computation.
  - When a `STORE` is materialized for a dense node with sparse `Support` (such as a forward
    tangent with seed support, [#225](https://github.com/PREDICT-EPFL/scaly/issues/225)), its
    write domain can be restricted to the supported entries or compressed static index map rather
    than writing known zeros.
  - A support allows folding; it never requires a run-time mask. An absent entry of a dense value
    that is computed anyway may hold what the user's arithmetic gives there, such as NaN from
    `inf * 0` ([Decision 4](../core_compiler_roadmap.md#decisions)). `rangeify` states a support as
    a select that chooses zero outside it, only where the entries are not visible otherwise: at sums, at
    inputs and at values stored outside the loop that reads them
    ([#613](https://github.com/PREDICT-EPFL/scaly/issues/613)). The zeros then spread through the other operations by folding,
    and `scalarize` drops each select that did not fold.

---

## 4. Symbolic index algebra, static index maps, and relational pullback

### 4.1 Symbolic integer algebra (`passes/range/symbolic.py`)

Every integer `RangeNode` carries cached exact interval bounds `(vmin, vmax)` propagated bottom-up
from `RangeDomain` bounds (`0 <= r < N`, `0 <= k < nnz`, table min/max for static `CONST` index
tables). A small `PatternMatcher` rule set simplifies index expressions continuously during
`rangeify`, `scalarize`, and `schedule`:

- **Canonical affine sum:** normalize linear combinations `base + sum(stride_i * r_i)`.
- **`divandmod` simplification (from tinygrad `uop/divandmod.py`):**
  - `x // d -> 0` and `x % d -> x` whenever `0 <= x.vmin` and `x.vmax < d`.
  - `(a * d + b) // d -> a + (b // d)` and `(a * d + b) % d -> b % d` for positive `d` and
    nonnegative dividends (exact match between floor division and C truncation).
  - Factor extraction: `(a * r + b) // d` and `% d` simplify when `gcd(a, d) > 1` or when
    `b.vmax < d` and `a % d == 0`.
  - Recombination: `(x // d) * d + (x % d) -> x`.
  - Range substitution: when a flat index `f` is split via `f = r_outer * C + r_inner` (`0 <= r_inner < C`),
    every `f // C` collapses immediately to `r_outer` and every `f % C` to `r_inner`.

**Immediate payoff on harvested benchmarks:**
- Broadcasts, strided slices (`a[:, 9:18]`), and fused reads (`a[:, 9:18].sin()`, `a * b + c`)
  keep multi-axis affine ranges from birth with **zero `/` or `%`** (subsuming
  [#556](https://github.com/PREDICT-EPFL/scaly/pull/556)).
- Fatrop M = 6 stage derivatives: demanded boxes and link-adjoint expressions never flatten and
  re-divide by `39`, `21`, `18`, `6`, or `3` — eliminating both the 34 widened and 273 scalar
  index-division loops without post-hoc row splitting.

### 4.2 Unified static index map and periodic/piecewise-affine compression (`passes/range/index_map.py`)

Any static integer map `M: 0..L-1 -> int` (from `GATHER`, `SCATTER`, `CanonicalPattern`
permutation tables, seed-support maps, or multistage sparse blocks) is compressed once into a
`StaticIndexMap`:

1. **Affine:** `base + stride * r` (1D) or `base + sum(stride_j * r_j)` (N-D box).
2. **Periodic / tiled:** `L = repeats * tile_len`, `M[t * tile_len + j] = t * repeat_stride + inner_map[j]`
   (recursively compressed). Directly captures multistage OCP and periodic KKT block indices —
   subsuming Gonçalo's 234-line `examples/piqp_multistage/periodic.py` and cutting multistage C
   size ([#538](https://github.com/PREDICT-EPFL/scaly/issues/538)) automatically!
3. **Piecewise-affine runs:** maximal partition into non-overlapping affine/box segments
   `[(start_s, shape_s, base_s, strides_s), ...]` when the segment count stays small relative to `L`
   — subsuming `affine.py`, [#446](https://github.com/PREDICT-EPFL/scaly/issues/446), and
   `emit_domain`'s demanded boxes.
4. **Compact table:** `CONST` integer array only when genuinely irregular (e.g., general sparse
   fill-in permutation).

For static affine relations like Fatrop's `6 * k25[col] + k26[col] = col + 3`, composing two
static tables at index-map construction time evaluates the composite table and recognizes the
resulting affine `col + 3` directly!

### 4.3 Static `SCATTER` / `GATHER` relational pullback

When `rangeify` pulls a static `GATHER(read_map)` (or a fused consumer expression reading through a
`GATHER`) across a `SCATTER(base, val, place_map)` — or an `ADD` tree of scatters through any
`RESHAPE`/`TRANSPOSE`/`SLICE`/`CONCAT`/`STACK` — it does **not** materialize the dense target
buffer:

1. Compute the static join `R = {(k_out, k_src) : place_map[k_src] == read_map[k_out]}` in Python
   using a linear-time bucket map `O(|read| + |place|)`.
2. **At most one contributor per `k_out`:** rewrite directly to
   `INDEX(val, StaticIndexMap(k_src_of_k_out), valid=hit_mask)` (plus `INDEX(base, read_map)` if
   `base` is non-zero).
3. **Multiple contributors per `k_out`** (e.g., overlapping stage Hessian windows in chain M = 9):
   - If the maximum fan-in is small and uniform (e.g., 2 overlapping stage windows), emit a small
     `REDUCE(ADD, ...)` over the static fan-in (or grouped by fan-in class) using compressed
     `StaticIndexMap`s.
   - Otherwise, emit `REDUCE(ADD, INDEX(val, col_table[p]), Compressed(ptr, k_out))`.
4. **Zero fitted thresholds:** there is no `1/20` or `1/10` narrowing heuristic, no dense Hessian
   buffer, and a consumer reading through `GATHER` (such as scaling, adding, or packing the
   assembled Hessian) fuses directly onto the pulled-back expression! This completely subsumes
   [#427](https://github.com/PREDICT-EPFL/scaly/issues/427) /
   [#551](https://github.com/PREDICT-EPFL/scaly/pull/551) and removes the 8 remaining `/3` scatter
   loops in Fatrop M = 6.

   **Measured exception at the cutover (#562).** `rangeify.py` keeps two density cutoffs for a
   producer read through a gather: it stages only the producer's demanded entries when they are
   at most a tenth of a matrix product, or a twentieth of a stored elementwise vector, and
   otherwise computes the whole producer in a dense loop. The maintainer accepted them for the
   cutover; a follow-up replaces them with a cost rule measured on Range IR.

---

## 5. Unified range propagation and fusion (`rangeify` + `inline_stores`)

### 5.1 Pre-pass: `mop_cleanup` on `Expr`

Before entering Range IR, a small `Expr`-level cleanup simplifies movement chains:
- Collapse consecutive `RESHAPE`s, `TRANSPOSE`s, and `SLICE`s.
- Eliminate identity `RESHAPE`/`TRANSPOSE`/`SLICE` and `VALUES(PACK(x, P)) -> x`.
- Canonicalize `MATMUL` operand transposes as view metadata rather than copies.

### 5.2 Reverse-topological range propagation (`run_rangeify`)

Starting from the function's output `Expr`s, assign fresh output `Range`s (`Dense` per dense axis,
`SparseSlot(P, out_layout)` for sparse outputs) and propagate backward in reverse topological order:

- **Pointwise ops (`ADD`, `MUL`, `SIN`, `SELECT`, `CAST`, ...):** forward consumer ranges unchanged;
  for broadcast dimensions, drop the broadcast coordinate so the producer does **not** carry the
  broadcast range.
  - *Concrete win:* in December's guarded Fatrop chain, `sumsqr(d) > 0` depends only on the link
    axis, never on the 42 forward directions. Keeping it range-minimal eliminates the 1,638-entry
    boolean-to-double-to-boolean mask expansion that pushed runtime from 4.5 ms to 16.7 ms!
- **Movement ops (`RESHAPE`, `TRANSPOSE`, `SLICE`, `CONCAT`, `STACK`):** pure coordinate
  transformations on consumer ranges, simplified immediately by `symbolic.py` (`divandmod`).
  No buffer is allocated.
- **`GATHER`:** substitute `read_map(consumer_ranges)` (or runtime index node for dynamic
  `GATHER`); trigger relational pullback when hitting static `SCATTER`.
- **`REDUCE` and dense `MATMUL`:** append fresh `REDUCE` range(s) for contracted axes and propagate
  `(consumer_ranges, reduce_ranges)` to operands.
- **`SPARSE_CONTRACT`:** create a `STORE` boundary with `SparseSlot(out_pattern, preferred_order)`
  or dense output ranges; batch dimensions remain outer `Range`s.
- **Mapped calls (`vmap` / carry-free `LOOP`) and cached callee graphs:** bind a `Mapped(N)` range
  and cache each nested `RangeGraph` once per `(callee, argument_support, varying_inputs)` rather
  than rebuilding per call site or duplicating an eager `scalar_body` ([#570](https://github.com/PREDICT-EPFL/scaly/issues/570)).
  When hoisting loop-invariant expressions out of a nested body, **skip pure views**
  (`SLICE`/`RESHAPE`/`TRANSPOSE` of invariant inputs or parameters) so they compile to offset
  indexing (`pw[offset + ...]`) instead of private buffer copies.
- **One-pass static `SELECT` splitting:** partition static `SELECT` chains in one pass rather than
  peeling one condition at a time and re-simplifying the whole tree at each step
  ([#570](https://github.com/PREDICT-EPFL/scaly/issues/570)).
- **`CARRIED_LOOP`:** bind a `Carried` range and run `rangeify` recursively on `body_graph` and
  `cond_graph`. Any value inside `body_graph` that does not depend on the `Carried` range or loop
  carries is automatically loop-invariant (hoisted for free by the DAG structure!).
  - **Associative carry-to-`REDUCE` promotion:** when a `CARRIED_LOOP` has no early-exit `cond` and
    a carry `c` has no trajectory output and no other read inside `body_graph`, and its update has
    the form `c_next = c + term(t)`, `c_next = c - term(t)`, `c_next = max(c, term(t))`, or
    `c_next = min(c, term(t))` where `term(t)` does not depend on any carry, promote `c_final` to
    `c_init ⊕ REDUCE(op, ±term(t), range(t))` (over the loop's static or runtime-bound `range(t)`).
    When `c` is the sole carry (as in `scaly.linalg.sparse._upper_sweep`'s backward dot over
    `ptr[j]..ptr[j+1]`), the entire `CARRIED_LOOP` collapses into one `REDUCE` node that inherits
    loaded-bound vectorization (`vector_width != 1`) or preserves exact sequential order
    (`vector_width == 1`).

### 5.3 Materialization boundaries: multi-consumer agreement, loop-multiplicative staging, and exact demand

A non-view producer `X` materializes into a private `STORE` in two cases:

1. **Multi-consumer disagreement:** `X` has multiple consumer uses with incoming coordinate tuples
   `R_1, ..., R_m` that do not all agree (different index expressions, e.g., `x[i]` vs `x[i+1]`, or
   `A` read both normally and transposed, or a reduction output consumed along a different axis).
   When all consumers agree (same symbolic coordinates and compatible `SparseSlot` layout order),
   `X` fuses directly — e.g., a CSR producer feeding a CSC output through `2 * tanh(sin(x))`
   ([#473](https://github.com/PREDICT-EPFL/scaly/issues/473)) performs the CSR→CSC permutation once
   at the input read with zero intermediate buffer.
2. **Loop-multiplicative consumption (`ending_ranges`, added 2026-12-04 in [#570](https://github.com/PREDICT-EPFL/scaly/issues/570)):**
   A consumer evaluates `X` inside extra enclosing loop axes that `X` does not depend on
   (`trip_multiplier > 1`, e.g., a 1D activation `h = softplus(z)` or its adjoint derivative read
   inside a 2D contraction `W @ h`, or a 6-element `CONCAT` read inside a `256 × 6` matmul).
   Mirroring tinygrad's `ending_ranges` rule, materialize `X` as a private `STORE` on its own
   minimal domain unless `X` is a pure view or a trivial 0–1-op scalar expression (never fuse
   `expensive` ops such as `sqrt`/`sin`/`exp`, `DIV`, `SELECT`, `REDUCE`, or multi-op trees across
   an added loop dimension). This eliminates the 3.3× op blowup (`262,144` scalar `sqrt`s and
   `1,048,576` scalar FP divisions) measured on Unbumpercars after [#560](https://github.com/PREDICT-EPFL/scaly/issues/560)
   and removes the need for `place_reductions` in `schedule.py`.

When `X` materializes:
- Compute the **exact demanded domain** of `X` from the union of consumer index maps (restricted
  to `X.support`).
- Insert a `STORE` node on `X` over that demanded domain (compressed via `StaticIndexMap` so a
  contiguous demanded slice becomes an affine box, never a flat division loop!).
- Consumers read the `STORE` via `INDEX(store, consumer_coords)`.
- Exact demand ([#75](https://github.com/PREDICT-EPFL/scaly/issues/75)) is therefore built into
  `STORE` creation — not bolted on after fusion!

### 5.4 Cost-based `inline_stores` (formerly `remove_stage`)

A single pass walks private `STORE` nodes and decides whether to eliminate (inline/recompute) or
keep each one, using target parameters (`ScheduleTarget`, [#492](https://github.com/PREDICT-EPFL/scaly/issues/492)):

- **Always eliminate:** single-piece pure views/constants/direct index reads (`len(pieces) == 1`)
  and single-consumer `STORE`s whose consumer reads each entry at most once (1-to-1 invertible
  index map). Multi-piece `STORE`s (`len(pieces) > 1`, whose `_read()` synthesizes
  `MAXIMUM`/`DIV`/`MOD`/`EQ`/`SELECT` chains) are **never** unconditionally inlined.
- **Eliminate by honest CPU cost (revised 2026-12-04 in [#570](https://github.com/PREDICT-EPFL/scaly/issues/570)):**
  price both the body and any `DIV`/`MOD`/`SELECT` coordinate-recovery ops emitted by `_read()`,
  never recompute across a `REDUCE`, `SPARSE_CONTRACT`, `CALL`, or `expensive` transcendental
  (`sin`/`cos`/`exp`/`log`/`sqrt`/`tanh`), and require
  `recompute_cost * max(count - stored, 0) < memory_cost * stored` (not `memory_cost * (stored + count)`,
  which wrongly let 3–4-op expressions inline across 128× loop expansion on CPU L1-resident vectors).
  - *Concrete win:* restores the link-adjoint elementwise fusion lost in
    [#452](https://github.com/PREDICT-EPFL/scaly/pull/452) on the Fatrop M = 6 Hessian without
    turning Unbumpercars' multi-piece stores into `/ 68 % 68` `SELECT` trees.
- **Never leaks state:** eliminating a `STORE` is a pure functional substitution on immutable
  `RangeNode`s — no mutable `LowerCtx` table mutation, closing the root cause of
  [#467](https://github.com/PREDICT-EPFL/scaly/issues/467).

---

## 6. Pre-bufferization scalarization and scheduling (`scalarize` + `schedule`)

*(Revised 2026-12-04 in [#571](https://github.com/PREDICT-EPFL/scaly/issues/571): replaced the
earlier `schedule → expand_unroll` order — which copied tinygrad's post-tiling GPU micro-unroll —
with unified `scalarize` before `schedule`. In Scaly, scalarization is a graph simplification and
sparse constant-folding pass that changes which loops exist; deciding `UNROLL` before expanding
forced `schedule` to predict what expansion would delete, ran `_static_loop` up to three times per
loop, required `unroll_from` and private `schedule → expand` coupling, and caused 78 of 83 4-lane
failures after [#569](https://github.com/PREDICT-EPFL/scaly/pull/569).)*

### 6.1 Unified scalarization (`passes/range/scalarize.py`, runs BEFORE `schedule`)

One width-independent pass decides `UNROLL` and expands it immediately, followed by `verify_range`:

- **Small / sparse / explicit `.scalar()` axes:** expand ranges within `scalarize_budget` into
  hash-consed scalar expressions, immediately simplifying symbolic indices, folding structural zeros
  from `Support`/`Valid`, folding constant arithmetic, and collapsing common subexpressions (CSE).
  A graph whose estimate fits the budget but whose expansion runs out of it partway is expanded
  again as if it did not fit: expanded readers inline the stores that rolled readers load, so a
  partly expanded graph computes those values twice ([#606](https://github.com/PREDICT-EPFL/scaly/issues/606)).
- **Static carried-loop partial evaluation** ([#470](https://github.com/PREDICT-EPFL/scaly/issues/470),
  [#496](https://github.com/PREDICT-EPFL/scaly/issues/496)): when a `Carried` loop has a static
  bound and no runtime `trip`/`cond`, evaluate it lazily (reading only the input elements the loop
  actually touches, fixing `ms2x40`'s 18.5 s wasted eager input preparation) under one clean
  operation budget (`unroll_budget`, counting only the loop's own arithmetic and result stores, not
  upstream producers). Do not contort the budget around brittle exact order pins (`LDL^T` 12→13,
  `Cholesky` 15→16); treat those as sanity checks on the single budget rule.
- After `scalarize`, every remaining range is rolled (`LOOP`, `REDUCE`, `CARRIED`, `Mapped`,
  `Compressed`, `SparseSlot`), so `schedule` never predicts expansion.

### 6.2 Vectorization (`passes/range/schedule.py`, runs AFTER `scalarize`)

Given `ScheduleTarget(vector_width, vector_libm, frame_budget, ...)` where `"auto"` resolves from
the target width (never hardcoded to `4` in scheduler branches):

- **Local, non-transitive `eligible()`:** check only the expression inside the current `STORE` or
  `REDUCE`, stopping at `RangeOp.INDEX` buffer boundaries (reading a buffer is always a valid vector
  load regardless of how the upstream `STORE` was computed).
- **Vector `SELECT` in [codegen/c.py](../../../src/scaly/codegen/c.py):** support lane-blended
  floating-point `SELECT` directly in vectorized bodies (~15 lines), so piecewise dynamics,
  clamping, `maximum`/`minimum`, and `np.where` vectorize cleanly without forcing scalar fallbacks.
- **Top-down outer `Mapped` axis (`vmap`):** prefer vectorizing an enclosing `Mapped(N)` axis
  whenever `N >= W` (or `N >= 2` at `"auto"`), the body is vectorizable, and either the body
  contains contractions/shared-parameter reads (turning shared weight loads into 1-load broadcasts
  with zero horizontal reductions) or lacks wide unit-stride inner loops. Do **not** let a
  `wide_inner` check reject outer-`Mapped` vectorization on hoisted invariants or on MLP/dynamics
  bodies containing contractions (e.g., Unbumpercars' 256-wide `softplus` stage between matmuls).
  Inner buffers become lane-interleaved (`[size * W]`) so every inner activation stays contiguous
  SIMD across the `W` mapped items.
- **Unit-stride inner axis (`STORE` without outer `VECTOR`):** pick the **unit-stride output (or
  read) axis** with `length >= W` (not `candidates[-1]`). When `length == W` (e.g., 4 or 8
  columns), emit a single full vector group with no scalar loop — eliminating the 8-lane Gram cliff.
  For forward-over-reverse AD seed axes, verify symbolically that stores along the seed axis have
  positive stride `S` with inner offset span `< S`, preferring an inner unit-stride output axis when
  it is better (`test_strided_batch_leaves_lanes_on_the_inner_loop`).
- **Unordered scalar reductions (`ADD`/`MAX`/`MIN`, `float64`/`float32`):** split loaded-bound
  (`Compressed` or promoted `Carried`) or unnested `Dense` (`length >= 2 * W`) reductions into `W`
  per-lane partial accumulators + scalar remainder + horizontal combine (preserving NaN propagation
  for `MAX`/`MIN` and ULP accuracy for `ADD`, subsuming [#552](https://github.com/PREDICT-EPFL/scaly/pull/552)
  and [#557](https://github.com/PREDICT-EPFL/scaly/pull/557)). Promoted carried scans may
  reassociate across SIMD lanes (Decision 13).
- **Carried loops (`CARRIED_LOOP`):** never vectorize across `Carried`; schedule `body_graph` with
  the exact same rules above (fixing [#554](https://github.com/PREDICT-EPFL/scaly/pull/554)'s
  all-or-nothing tradeoff).
- **`VECTOR` retention:** unlike tinygrad's GPU devectorizer, Scaly keeps `VECTOR` ranges explicit
  into `ProgramNode` so `codegen/c.py` emits GNU vector typedefs, glibc `vector_libm` calls, or C99
  lane loops cleanly.

### 6.3 Unified two-case contraction schedule (no `is_table` branching)

Every dense floating-point contraction `C[..., i, j] = sum_k A[...] * B[...]` — whether weights are
a constant table or a runtime parameter such as `pw` — follows two hardware rules (retiring the
ad-hoc `is_table(weight)` split and `place_reductions` from [#560](https://github.com/PREDICT-EPFL/scaly/issues/560)):

1. **Case A — Strided `k`, unit-stride output `j` (`W.T @ v`, `a @ a.T`, `A @ B`):** put `k`
   outside and vectorize unit-stride `j` inside (`outer_reduction`, allowing a single full vector
   group at `length == W`). Scratch-copy a strided operand into a contiguous tile only when outer
   reuse amortizes the copy (`reuse >= 4`, e.g., `a @ a.T` has reuse `8`) and the contraction is
   not already inside an outer `VECTOR` mapped loop.
2. **Case B — Unit-stride `k` (`W @ v`, `vmap(W @ x)`, `X @ W.T`):** vectorize the batch axis (if
   present, unifying `X @ W.T` with `vmap(W @ x)` and sharing weights across lanes) and apply
   FMA-latency register blocking (`output_batch = 4`) along the output row axis whenever `rows >= 4`
   and `k >= 8`, regardless of whether the weight operand is a constant table or a runtime input.
3. **Amortized operand staging (`stage_read`):** stage a strided batch-varying input (`X[batch, k]`,
   when non-aliased — preserving `test_mapped_call_reads_writes_through_aliased_argument`) into a
   lane-contiguous `(k, lane)` scratch buffer **only when reuse or cache-set aliasing pays for the
   copy** (e.g., `vector_width >= 8` with power-of-two/page-aligned stride, or high row-block reuse
   `rows / 4 >= 8`). *Revised 2026-12-04: unconditional `stage_read` was tuned for 8-lane AVX-512
   L1D 8-way aliasing in [#548](https://github.com/PREDICT-EPFL/scaly/pull/548) and regressed 4-lane
   AVX2 `mapped` matvec (`reuse = 3`) by 14–16% (`26.5 → 30.7 µs`) after
   [#569](https://github.com/PREDICT-EPFL/scaly/pull/569).*

---

## 7. Bufferization, destination passing, and in-place reuse (`passes/range/bufferize.py`)

Bufferization lowers the scheduled, expanded `RangeGraph` into verified `ProgramNode` in one pass:

1. **View-aware destination passing:**
   - Before allocating a private buffer for a `STORE`, check if its sole consumer is a function
     output, a view-compatible slice of an output (`RESHAPE`, `SLICE`, `CONCAT`, `STACK`, `PACK`,
     `VALUES`, `vmap` output slice), or a `CALL`/`COND`/`CARRIED_LOOP` output slot — and prove no
     input alias conflict.
   - When safe, bind the `STORE` directly to the destination view (zero staging buffer, zero copy!).
   - Immediately eliminates the 8,960-byte staging buffer + copy loop in `sc.vmap(stage, 8)(z)`
     without `.ravel()`.
2. **In-place updates for carries, scatter targets, and sparse layouts** (absorbing
   [#532](https://github.com/PREDICT-EPFL/scaly/issues/532) and
   [#376](https://github.com/PREDICT-EPFL/scaly/issues/376)):
   - **Loop carries:** an `in_place` carry (or a carry whose previous value is dead after the update)
     maps to one persistent buffer; `CARRIED_LOOP` writes directly into it without ping-pong or
     entry/exit copies.
   - **Scatter targets (`SCATTER_ADD`, including `mode="fill"`):** when `base` has no remaining
     reads after the scatter, reuse `base`'s buffer directly (zero whole-array copy!).
   - **Dead zero-fill & identity-reorder elision:** omit zero-fill whenever every entry of a buffer
     is overwritten before any read; omit sparse layout copies whenever producer and consumer
     share the same `SparseSlot` order.
   - Target gate from [#532](https://github.com/PREDICT-EPFL/scaly/issues/532): eliminate the copy
     storm in `examples/piqp_sparse/` (`YAO` 51M `memcpy`/`memset` instructions and `CVXQP1_M` 54M
     instructions) so generated sparse solvers match hand-written C copy counts.
3. **Vector-aware storage scoping and lifetime packing:**
   - Temporaries strictly inside a `VECTOR` chunk loop (`outer_chunk`) are allocated with
     chunk-local lifetime and `size * max_lanes` capacity (never promoted to full-horizon size!).
   - Any buffer zero-fill on interleaved lane storage emits explicit lane-indexed assignments rather
     than raw `memset`, fixing the pre-existing `c`-dialect bug discovered during
     [#553](https://github.com/PREDICT-EPFL/scaly/pull/553)'s bug hunt.
   - `pack_workspace` runs afterward on the emitted `ProgramNode` to pack non-overlapping private
     buffers (and unused slot tails, preserving `#553`'s Neural MPC and 6-layer MLP reductions)
     into stack slots under `frame_budget` or into the typed workspace struct.
4. **Thin `ProgramNode` finishing passes (grouped explicitly by role in `docs/dev/codebase.md`):**
   - **General C-prep:** `pack_workspace`, `hoist_reciprocals`, `name_products`, `coalesce_stores`,
     `prepare_scalar`, and `prune_procedures`.
   - **Multistage / colored-Hessian C-prep:** `pack_masks` (1-bit compression of forward-over-reverse
     coloring multiplier tables) and `fold_reorders` (boundary layout folding for scalarized
     multistage callees, moved out of retired `scalarize.py`). Keeping these explicitly labelled
     post-bufferization passes avoids leaking multistage special cases into general Range IR
     scheduling.

---

## 8. Cutover plan and issue breakdown

The rebuild builds alongside the frozen legacy stack behind an internal-only switch (never published
in user docs or public API) until [#562](https://github.com/PREDICT-EPFL/scaly/issues/562) flips the
default and deletes the old passes. After [#560](https://github.com/PREDICT-EPFL/scaly/issues/560)
landed at `9c26a180`, a post-merge audit inserted three focused cleanup issues before cutover
([#573](https://github.com/PREDICT-EPFL/scaly/issues/573) →
[#570](https://github.com/PREDICT-EPFL/scaly/issues/570) →
[#571](https://github.com/PREDICT-EPFL/scaly/issues/571) ∥
[#561](https://github.com/PREDICT-EPFL/scaly/issues/561) →
[#562](https://github.com/PREDICT-EPFL/scaly/issues/562)) plus a pre-cutover shadow sweep of all 27
[#481](https://github.com/PREDICT-EPFL/scaly/issues/481) cells under matched `-mno-avx512f` flags
(AVX-512 was disabled by default in [#569](https://github.com/PREDICT-EPFL/scaly/pull/569)).

Why shadow-build through [#558](https://github.com/PREDICT-EPFL/scaly/issues/558)–[#561](https://github.com/PREDICT-EPFL/scaly/issues/561) and cut over once in [#562](https://github.com/PREDICT-EPFL/scaly/issues/562):
- Zero C snapshot churn and zero regressions on `main` during the shadow build; unblocked solver and
  example work ([#538](https://github.com/PREDICT-EPFL/scaly/issues/538),
  [#543](https://github.com/PREDICT-EPFL/scaly/issues/543),
  [#544](https://github.com/PREDICT-EPFL/scaly/issues/544),
  [#531](https://github.com/PREDICT-EPFL/scaly/issues/531),
  [#492](https://github.com/PREDICT-EPFL/scaly/issues/492)) never gets disrupted.
- Every slice has concrete, executable differential and structural tests against NumPy and against
  `main`, so each pull request delivers one coherent, reviewable result.
- C snapshots regenerate **once**, in [#562](https://github.com/PREDICT-EPFL/scaly/issues/562), paired with one complete `la015` benchmark study under matched `-mno-avx512f` flags.

| Issue | Vertical slice | New / updated modules | Coherent result & verification gates |
| --- | --- | --- | --- |
| **[#558](https://github.com/PREDICT-EPFL/scaly/issues/558)** *(done, `160f5b8f`)* | **Range IR core, symbolic index algebra, dense/sparse `rangeify`, and basic bufferizer** | `passes/range/{ir,symbolic,index_map,rangeify,bufferize}.py` | End-to-end `Expr -> RangeNode -> ProgramNode -> C` for all dense ops, movement, reductions, dense `MATMUL`, static `GATHER`/`SCATTER` relational pullback, and stored sparse ops (CSR/CSC layout propagation; folds [#473](https://github.com/PREDICT-EPFL/scaly/issues/473)). |
| **[#564](https://github.com/PREDICT-EPFL/scaly/issues/564)** *(done, [#565](https://github.com/PREDICT-EPFL/scaly/pull/565))* | **Promote Range IR to a third IR dialect with verifier and assembly printer** | `ir/range.py`, `ir/range_spec.py`, `ir/text.py` (`render_range_assembly`), `docs/dev/{codebase,conventions}.md` | Import Layer 1 dialect, `Spec`-based `verify_range`, deterministic `range.` assembly printer. |
| **[#559](https://github.com/PREDICT-EPFL/scaly/issues/559)** *(done, [#567](https://github.com/PREDICT-EPFL/scaly/pull/567))* | **Control flow, `SPARSE_CONTRACT`, periodic maps, and cost-based `remove_stage`** | `passes/range/{contract,remove_stage,rangeify}.py`; `ir/{range,range_spec,text}.py` | Full `ExprOp` coverage, carry-to-`REDUCE` promotion, Gustavson/sampled/batched sparse `MATMUL` (lowering half of [#403](https://github.com/PREDICT-EPFL/scaly/issues/403)), periodic/piecewise-affine maps (folds [#446](https://github.com/PREDICT-EPFL/scaly/issues/446)), 100% 1-lane suite parity. |
| **[#560](https://github.com/PREDICT-EPFL/scaly/issues/560)** *(done, `9c26a180`)* | **Initial scheduler and scalarization (`VECTOR` vs `UNROLL`)** | `passes/range/{schedule,expand}.py`; `ir/{range,range_spec,text}.py` | Initial vectorization/scalarization/static-loop unrolling, Fatrop M = 6 Hessian `4,647 → 622 µs` (7.5× faster, beats 912 µs gate), unified `explicit_product` matvec, folds [#71](https://github.com/PREDICT-EPFL/scaly/issues/71). Follow-up cleanup split into [#573](https://github.com/PREDICT-EPFL/scaly/issues/573), [#570](https://github.com/PREDICT-EPFL/scaly/issues/570), and [#571](https://github.com/PREDICT-EPFL/scaly/issues/571). |
| **[#573](https://github.com/PREDICT-EPFL/scaly/issues/573)** | **Rename `RangeOp.STAGE` → `RangeOp.STORE` and `remove_stage` → `inline_stores`** | `ir/{range,range_spec,text}.py`, `passes/range/`, `tests/`, `docs/dev/codebase.md` | Pure mechanical rename avoiding collision with OCP time stages before [#570](https://github.com/PREDICT-EPFL/scaly/issues/570) and [#561](https://github.com/PREDICT-EPFL/scaly/issues/561). Zero behavior or snapshot change. |
| **[#570](https://github.com/PREDICT-EPFL/scaly/issues/570)** | **Callee graph sharing, one-pass `split`, `ending_ranges` staging, zero-cost invariant views, and honest `inline_stores` cost** | `passes/range/{rangeify,inline_stores,bufferize}.py` | Canonical callee cache (no `scalar_body`), one-pass `split()` (Gram Hessian lowering within 3× of default), `ending_ranges` loop-multiplicative staging (eliminating Unbumpercars' 3.3× op blowup, 262K `sqrt`s, 1M `div`s), skip zero-cost views in `nested()` (eliminating 3× `pw` copies), honest `inline_stores` cost (no multi-piece `/68` `SELECT` inlining), and simplification cleanup. |
| **[#571](https://github.com/PREDICT-EPFL/scaly/issues/571)** *(parallelizable with [#561](https://github.com/PREDICT-EPFL/scaly/issues/561) after [#570](https://github.com/PREDICT-EPFL/scaly/issues/570))* | **Unified `scalarize` before `schedule`, 6-rule scheduler, vector `SELECT`, and code simplification** | `passes/range/{scalarize,schedule}.py`, `codegen/c.py` | Single-pass `scalarize` before `schedule` with lazy static-loop inputs (`ms2x15`/`ms2x40` lowering within 2× of default) and single budget rule; local non-transitive `eligible()`, vector `SELECT` in `codegen/c.py`, top-down outer-`Mapped` lanes, unit-stride axis choice, unified 2-case contractions (no `is_table` / `place_reductions` / `wide_inner`), amortized `stage_read`, promoted-scan reassociation, full `1/2/4/8/auto` width suite + CI, Unbumpercars C = 8 within 5% of `main`, and trimming `passes/range/` from 4,143 toward ~2,800–3,200 lines. |
| **[#561](https://github.com/PREDICT-EPFL/scaly/issues/561)** *(parallelizable with [#571](https://github.com/PREDICT-EPFL/scaly/issues/571) after [#570](https://github.com/PREDICT-EPFL/scaly/issues/570))* | **Destination passing, in-place reuse, and vector-aware lifetime packing** | `passes/range/bufferize.py`, `pack_workspace.py`; `ir/{range,range_spec,text}.py` | View-aware output forwarding (`vmap` without `.ravel()` has zero staging copy), in-place loop carries, scatter targets, and `mode="fill"` reuse (folds [#532](https://github.com/PREDICT-EPFL/scaly/issues/532) and [#376](https://github.com/PREDICT-EPFL/scaly/issues/376)), dead zero-fill & identity-reorder elision, chunk-scoped vector storage, and `c`-dialect interleaved-lane zeroing fix. Eliminates `YAO`/`CVXQP1_M` copy storm. |
| **[#562](https://github.com/PREDICT-EPFL/scaly/issues/562)** | **Cutover, three-dialect docs, legacy deletion, snapshot regeneration, and benchmark gate** | Default switch; delete retired `passes/lowering/` & `passes/program/` modules; update `docs/how_it_works/` and `docs/dev/codebase.md` | Preceded by a shadow `--range-ir` sweep of all 27 [#481](https://github.com/PREDICT-EPFL/scaly/issues/481) cells under matched `-mno-avx512f`. Flips default pipeline, deletes ~6,400 lines of legacy passes, groups surviving general vs. multistage/colored-Hessian C-prep passes clearly in `docs/dev/codebase.md`, renames `lanes=` → `vector_width=`, updates `docs/how_it_works/` to `expr → range → prog` with `range.store`, re-exports `sc.render_range_assembly`, regenerates the 11 C snapshots once, and closes [#481](https://github.com/PREDICT-EPFL/scaly/issues/481). Folds [#467](https://github.com/PREDICT-EPFL/scaly/issues/467); unblocks [#74](https://github.com/PREDICT-EPFL/scaly/issues/74). |

---

## 9. Decisions (settled 2026-12-02; revised 2026-12-04)

Confirmed by the maintainer on 2026-12-02 (items 1–8) and 2026-12-04 (items 9–14):

1. **Terminology: "vectorization" vs "scalarization", and `vector_width=`.** Retire "lane widening"
   and `widen_ranges`, contrasting **vectorization** (`VECTOR`) directly against **scalarization**
   (`UNROLL`). Rename the public width option from `lanes=` / `--lanes` / `SCALY_LANES` to
   `vector_width=` / `--vector-width` / `SCALY_VECTOR_WIDTH`: `passes/range/` uses `vector_width`
   from Issue 1, and the public API, CLI, C macros, docs, and snapshots switch once in Issue 5 so
   Issues 1–4 cause zero snapshot churn.
2. **Parallel build and single cutover.** Build `passes/range/` alongside the frozen legacy stack
   behind an internal-only switch through Issues 1–4 (zero C snapshot churn and zero disruption to
   unblocked work), verify 100% suite parity and all harvested gates on the Range IR path, then
   cut over, delete the legacy passes, and regenerate the 11 C snapshots once in Issue 5.
3. **`SPARSE_CONTRACT` as an explicit Range IR primitive.** Keep one explicit workspace-backed
   `SPARSE_CONTRACT` op for Gustavson SpGEMM, sampled sparse products, and batched sparse `MATMUL`
   ([#403](https://github.com/PREDICT-EPFL/scaly/issues/403)), revisit later only if it proves a
   limitation.
4. **Associative carried-scan promotion to `REDUCE`.** Promote `CARRIED_LOOP` carries of the form
   `c_next = c ± term(t)` (or `max`/`min`, with no `cond`, no trajectory output, and no other use
   of `c` in `body_graph`) to `REDUCE` during `rangeify` (Section 5.2), giving `trisolve`'s
   backward dot loaded-bound vectorization automatically. (Amends Decision 6's strict carried-loop
   rule for pure associative scalar/tensor accumulations.)
5. **Static carried-loop partial evaluation in Issue 3.** Include static carried-loop `UNROLL`
   ([#470](https://github.com/PREDICT-EPFL/scaly/issues/470)/[#496](https://github.com/PREDICT-EPFL/scaly/issues/496))
   in Issue 3, sharing `expand_unroll` directly.
6. **Internal `ScheduleTarget` dataclass in Issue 3.** Centralize all scheduler and fusion cost/budget
   knobs (`vector_width`, `vector_libm`, `frame_budget`, `scalarize_budget`, `unroll_budget`,
   recompute cap) in one internal dataclass so [#492](https://github.com/PREDICT-EPFL/scaly/issues/492)
   can expose whichever fields should become public later.
7. **Disposition of the nine paused issues (recorded 2026-12-02):**
   - Closed as duplicates (examples and gates carried into the corresponding Range IR issue):
     [#71](https://github.com/PREDICT-EPFL/scaly/issues/71) (→ [#560](https://github.com/PREDICT-EPFL/scaly/issues/560)),
     [#532](https://github.com/PREDICT-EPFL/scaly/issues/532) & [#376](https://github.com/PREDICT-EPFL/scaly/issues/376) (→ [#561](https://github.com/PREDICT-EPFL/scaly/issues/561), with `while_loop` hoisting and sparse carries also in [#559](https://github.com/PREDICT-EPFL/scaly/issues/559)),
     [#473](https://github.com/PREDICT-EPFL/scaly/issues/473) (→ [#558](https://github.com/PREDICT-EPFL/scaly/issues/558)),
     [#446](https://github.com/PREDICT-EPFL/scaly/issues/446) (→ [#559](https://github.com/PREDICT-EPFL/scaly/issues/559)),
     [#467](https://github.com/PREDICT-EPFL/scaly/issues/467) (→ [#562](https://github.com/PREDICT-EPFL/scaly/issues/562)).
   - Kept open with updated dependencies:
     [#403](https://github.com/PREDICT-EPFL/scaly/issues/403) (narrowed to `ad/sparsity.py`; lowering half in [#559](https://github.com/PREDICT-EPFL/scaly/issues/559)),
     [#481](https://github.com/PREDICT-EPFL/scaly/issues/481) (blocked by [#562](https://github.com/PREDICT-EPFL/scaly/issues/562), closed by its `la015` gate),
     [#74](https://github.com/PREDICT-EPFL/scaly/issues/74) (blocked by [#562](https://github.com/PREDICT-EPFL/scaly/issues/562)).
8. **Third IR dialect in `src/scaly/ir/` (added 2026-12-02, tracked in [#564](https://github.com/PREDICT-EPFL/scaly/issues/564)).**
   Promote Range IR from `passes/range/ir.py` to Scaly's third dialect in `src/scaly/ir/range.py`,
   `src/scaly/ir/range_spec.py` (`verify_range`, using `ir/spec.py` with a phase hook), and
   `render_range_assembly` in `src/scaly/ir/text.py` (Import Layer 1) immediately after
   [#558](https://github.com/PREDICT-EPFL/scaly/issues/558) (`160f5b8f`) and before
   [#559](https://github.com/PREDICT-EPFL/scaly/issues/559). Keep reusing `ProgramOp`'s
   `SCALAR_OPS` (`RangeOp | ProgramOp`) so adding a scalar op stays a three-file change. Keep the
   dialect internal (no `scaly/__init__.py` exports and no `docs/how_it_works/` updates) until
   [#562](https://github.com/PREDICT-EPFL/scaly/issues/562) switches the architecture docs to three
   dialects and re-exports `sc.render_range_assembly` alongside `sc.render_expr_assembly` and
   `sc.render_program_assembly`; leave `scaly.viz` out of scope while unmaintained. *Replaced the earlier "internal to
   `passes/range/` with no verifier or text form" framing so [#559](https://github.com/PREDICT-EPFL/scaly/issues/559)–[#561](https://github.com/PREDICT-EPFL/scaly/issues/561)
   build on verified pass boundaries and readable assembly listings from day one.*
9. **Rename `RangeOp.STAGE` → `RangeOp.STORE` and `remove_stage` → `inline_stores` (settled
   2026-12-04, tracked in [#573](https://github.com/PREDICT-EPFL/scaly/issues/573)).** Mirror
   `ProgramOp.STORE` across dialects so Range IR's buffer write never collides with optimal-control
   time stages (`stage_problem`, `stage_cost`, `stage_oracles`). Land as a standalone mechanical PR
   before [#570](https://github.com/PREDICT-EPFL/scaly/issues/570) and
   [#561](https://github.com/PREDICT-EPFL/scaly/issues/561). *Rejected: `BUFFERIZE` (tinygrad
   jargon), `fuse_stores` (less explicit than `inline_stores`), or folding the rename into
   [#570](https://github.com/PREDICT-EPFL/scaly/issues/570) (muddies a behavioral diff).*
10. **Unified `scalarize` before `schedule` and single static-loop budget (settled 2026-12-04,
    tracked in [#571](https://github.com/PREDICT-EPFL/scaly/issues/571)).** Move unified
    decide-and-expand scalarization before vector scheduling with lazy static-loop input evaluation
    and one clean budget rule (treating the legacy `LDL^T` 12→13 / `Cholesky` 15→16 orders as sanity
    checks rather than brittle exact pins). *Replaced the 2026-12-02 `schedule → expand_unroll`
    order copied from tinygrad, which forced `schedule` to predict what expansion would delete and
    caused 78 of 83 4-lane failures after [#569](https://github.com/PREDICT-EPFL/scaly/pull/569).*
11. **Loop-multiplicative staging (`ending_ranges`), zero-cost invariant views, and honest
    `inline_stores` cost (settled 2026-12-04, tracked in [#570](https://github.com/PREDICT-EPFL/scaly/issues/570)).**
    Stage non-view producers in `rangeify` whenever a consumer evaluates them under extra enclosing
    loop axes (`trip_multiplier > 1`) unless trivial 0–1-op scalar arithmetic; skip pure views in
    `nested()` invariant hoisting; block `always` on multi-piece stores and compare
    `recompute_cost * (count - stored) < memory_cost * stored` in `inline_stores`. *Replaced the
    multi-consumer-only staging rule in [#558](https://github.com/PREDICT-EPFL/scaly/issues/558) and
    `place_reductions` in [#560](https://github.com/PREDICT-EPFL/scaly/issues/560), which caused a
    3.3× op blowup (`262,144` `sqrt`s, `1,048,576` FP divisions) and 3× `pw` copies on Unbumpercars.*
12. **General six-rule scheduler, vector `SELECT`, amortized `stage_read`, and promoted-scan
    reassociation (settled 2026-12-04, tracked in [#571](https://github.com/PREDICT-EPFL/scaly/issues/571)).**
    Keep `eligible()` local (stopping at `INDEX(store)`), add vector `SELECT` blending in
    `codegen/c.py`, choose outer-`Mapped` vectorization top-down on bodies with contractions or
    shared weights (dropping `wide_inner` there), replace `is_table` branching with the unified
    two-case contraction law, gate `stage_read` on reuse or 8-lane cache aliasing (relaxing the
    unconditional 8-lane AVX-512 test pin that slowed 4-lane `mapped` matvec by 14–16%), and allow
    promoted floating-point carried reductions to reassociate across SIMD lanes (matching Decision 13).
13. **Code-size simplification during [#570](https://github.com/PREDICT-EPFL/scaly/issues/570) and
    [#571](https://github.com/PREDICT-EPFL/scaly/issues/571) (settled 2026-12-04).** Trim
    `src/scaly/passes/range/` back from 4,143 lines toward ~2,800–3,200 lines before
    [#561](https://github.com/PREDICT-EPFL/scaly/issues/561) by removing `scalar_body`,
    `place_reductions`, `is_table`, `wide_inner`, `unroll_from`, duplicate `_static_loop` runs, and
    the `schedule`/`expand` split.
14. **Explicitly separate multistage/colored-Hessian C-prep passes and matched `-mno-avx512f`
    benchmark gates (settled 2026-12-04, tracked in [#562](https://github.com/PREDICT-EPFL/scaly/issues/562)
    and [#481](https://github.com/PREDICT-EPFL/scaly/issues/481)).** Document surviving
    `passes/program/` passes explicitly as general C-prep vs. multistage/colored-Hessian C-prep
    (`pack_masks`, `fold_reorders`), run a shadow `--range-ir` sweep of all 27
    [#481](https://github.com/PREDICT-EPFL/scaly/issues/481) cells before cutover, and re-measure
    `e7f80e1f` under matched `-mno-avx512f` flags after [#569](https://github.com/PREDICT-EPFL/scaly/pull/569).
