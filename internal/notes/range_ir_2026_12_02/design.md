# Range Intermediate Representation (Range IR) Loop Compiler Design

**Status:** Settled design (2026-12-02; revised 2026-12-02 to promote Range IR to a third dialect
in `src/scaly/ir/`), recorded as Decision 16 in
[`core_compiler_roadmap.md`](../core_compiler_roadmap.md#decisions) and tracked in
[#558](https://github.com/PREDICT-EPFL/scaly/issues/558) →
[#564](https://github.com/PREDICT-EPFL/scaly/issues/564) →
[#559](https://github.com/PREDICT-EPFL/scaly/issues/559) →
[#560](https://github.com/PREDICT-EPFL/scaly/issues/560) →
[#561](https://github.com/PREDICT-EPFL/scaly/issues/561) →
[#562](https://github.com/PREDICT-EPFL/scaly/issues/562).

**Context:** Harvested tests, measurement scripts, and timing gates from the paused
[#71](https://github.com/PREDICT-EPFL/scaly/issues/71) pull requests live alongside this note in
[`harvested_issue71_gates.md`](harvested_issue71_gates.md) and [`issue71_studies/`](issue71_studies/).
Prior surveys and evidence informing this design:
[`core_compiler_roadmap.md`](../core_compiler_roadmap.md),
[`perf_2026_09_07/tinygrad_rangeify.md`](../perf_2026_09_07/tinygrad_rangeify.md),
[`lowering_fusion_layer4_2026_11_19/README.md`](../lowering_fusion_layer4_2026_11_19/README.md),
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
  │                              pullback, multi-consumer staging, exact demand)
  ▼  3. symbolic + index_map    (divandmod, vmin/vmax bounds, piecewise-affine/periodic compression)
  ▼  4. remove_stage            (cost-based fusion / recomputation vs materialization)
  ▼  5. schedule                (axis order, transpose staging, VECTOR vs UNROLL vs LOOP,
  │                              loaded-bound partial accumulators, static carried unroll)
  ▼  6. expand_unroll           (scalarization: expand UNROLL ranges with zero-folding & CSE)
  ▼  7. bufferize               (STAGE → BUFFER/STORE, destination passing, in-place reuse,
  │                              vector-aware chunk scoping)
  ▼
ProgramNode (ir/program.py)
  │
  ▼  Thin C-prep passes         (pack_workspace, pack_masks, hoist_reciprocals, name_products,
  │                              coalesce_stores, prepare_scalar, prune_procedures)
  ▼
C codegen & ABI (codegen/c.py, aot.py, jit.py)
```

**Untouched packages:** `ir/expr.py`, `ir/expr_spec.py`, `ir/types.py`, `ir/support.py`,
`ir/layout.py`, `ir/program.py` (at most minor cleanup of obsolete attrs at cutover), `function/`,
`ad/`, `linalg/`, `solvers/`, `codegen/`, `plugins/`, and `examples/`. The C ABI, typed workspace
struct, sparse leaf header tables, and all public Python APIs stay unchanged.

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
`STAGE`, `SPARSE_CONTRACT`, `SCATTER_ADD`, `CALL`, and `CARRIED_LOOP`, which represent explicit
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
     `CONST`, `STAGE`, `SPARSE_CONTRACT`, `SCATTER_ADD`, `CALL`, or `CARRIED_LOOP` output.
2. **Scalar / pointwise compute:**
   - The exact scalar subset of `ProgramOp` (unary math, binary arithmetic, comparisons, boolean
     ops, `SELECT`, `CAST`, `FLOORDIV`, `MOD`, `ISFINITE`). No tensor-level elementwise ops exist
     in Range IR.
3. **Reduction:**
   - `REDUCE(kind, body, ranges...)` where `kind ∈ {ADD, MAX, MIN, PROD}` and `attrs["ordered"]`
     records whether exact left-to-right order is pinned (e.g., `lanes=1` or explicit order test).
4. **Staging (materialization boundary):**
   - `STAGE(value, write_ranges..., shape, pattern, layout, in_place_hint)` — defines an array
     indexed by `write_ranges` whose entry at `write_ranges` is `value` (tinygrad's `BUFFERIZE`).
     Consumers read it via `INDEX(stage, read_coords...)`. Before bufferization, `remove_stage` can
     eliminate a `STAGE` by substituting `read_coords` into `write_ranges`.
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
- **Derived support (`Expr.support`)** is consulted during `rangeify` and `expand_unroll`:
  - If `INDEX(node, coords)` is evaluated at a statically known entry outside `node.support`, it
    folds directly to `CONST(0)` with zero computation.
  - When a `STAGE` is materialized for a dense node with sparse `Support` (such as a forward
    tangent with seed support, [#225](https://github.com/PREDICT-EPFL/scaly/issues/225)), its
    write domain can be restricted to the supported entries or compressed static index map rather
    than writing known zeros.

---

## 4. Symbolic index algebra, static index maps, and relational pullback

### 4.1 Symbolic integer algebra (`passes/range/symbolic.py`)

Every integer `RangeNode` carries cached exact interval bounds `(vmin, vmax)` propagated bottom-up
from `RangeDomain` bounds (`0 <= r < N`, `0 <= k < nnz`, table min/max for static `CONST` index
tables). A small `PatternMatcher` rule set simplifies index expressions continuously during
`rangeify`, `schedule`, and `expand_unroll`:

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

---

## 5. Unified range propagation and fusion (`rangeify` + `remove_stage`)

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
- **`SPARSE_CONTRACT`:** create a `STAGE` boundary with `SparseSlot(out_pattern, preferred_order)`
  or dense output ranges; batch dimensions remain outer `Range`s.
- **Mapped calls (`vmap` / carry-free `LOOP`):** bind a `Mapped(N)` range and propagate it straight
  into the callee's `Expr` graph (respecting explicit user `.block()` / size limits so huge shared
  callees can still stay separate `CALL`s when code size warrants). Replaces `fuse_ranges.py`
  completely.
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
    loaded-bound vectorization (`lanes != 1`) or preserves exact sequential order (`lanes == 1`).

### 5.3 Multi-consumer agreement and exact demand

When a node `X` has multiple consumer uses with incoming range-tuples `R_1, ..., R_m`:

1. **All consumers agree** (same symbolic coordinates and compatible `SparseSlot` layout order):
   `X` inherits `R_1` and fuses directly into every consumer — no `STAGE`, no buffer.
   - For sparse tensors ([#473](https://github.com/PREDICT-EPFL/scaly/issues/473)): a CSR producer
     feeding a CSC output through `2 * tanh(sin(x))` propagates the consumer's `SparseSlot(P, "csc")`
     backward across the elementwise chain; the permutation from CSR to CSC happens **once** at the
     input read, fusing the entire chain with zero intermediate buffer!
2. **Consumers disagree** (different index expressions, e.g., `x[i]` vs `x[i+1]`, or `A` read both
   normally and transposed, or a reduction output consumed along a different axis):
   - Compute the **exact demanded domain** of `X` from the union of consumer index maps (restricted
     to `X.support`).
   - Insert a `STAGE` node on `X` over that demanded domain (compressed via `StaticIndexMap` so a
     contiguous demanded slice becomes an affine box, never a flat division loop!).
   - Consumers read the `STAGE` via `INDEX(stage, consumer_coords)`.
   - Exact demand ([#75](https://github.com/PREDICT-EPFL/scaly/issues/75)) is therefore built into
     `STAGE` creation — not bolted on after fusion!

### 5.4 Cost-based `remove_stage`

A single pass walks `STAGE` nodes and decides whether to eliminate (inline/recompute) or keep each
one, using target parameters (`ScheduleTarget`, [#492](https://github.com/PREDICT-EPFL/scaly/issues/492)):

- **Always eliminate:** pure views/movement/broadcasts/constants, boolean predicates/masks, and
  single-consumer `STAGE`s whose consumer reads each entry at most once (except explicit
  contraction/stride-staging hints decided by the scheduler).
- **Eliminate by cost:** cheap multi-consumer elementwise expressions (arithmetic, negation,
  casts, small `a * b` products) when recomputing costs less than a store + reload, **never**
  recomputing across a `REDUCE`, `SPARSE_CONTRACT`, `CALL`, or expensive transcendental
  (`sin`/`cos`/`exp`/`log`/`sqrt`/`tanh`) when read multiple times.
  - *Concrete win:* immediately restores the link-adjoint elementwise fusion lost in
    [#452](https://github.com/PREDICT-EPFL/scaly/pull/452) on the Fatrop M = 6 Hessian!
- **Never leaks state:** eliminating a `STAGE` is a pure functional substitution on immutable
  `RangeNode`s — no mutable `LowerCtx` table mutation, closing the root cause of
  [#467](https://github.com/PREDICT-EPFL/scaly/issues/467).

---

## 6. Pre-bufferization scheduler (`schedule` + `expand_unroll`)

After `remove_stage`, every `STAGE` defines a kernel nest with all its enclosing `Mapped`,
`Carried`, `Dense`, `Compressed`, `SparseSlot`, and `REDUCE` ranges visible together. One
scheduler tags every range (`VECTOR`, `UNROLL`, `LOOP`, `REDUCE`, `CARRIED`), chooses axis order,
and decides local operand staging — all driven by `ScheduleTarget(vector_width, vector_libm,
frame_budget, scalarize_budget, unroll_budget)`.

### 6.1 Axis ordering and contraction staging

- **Contiguous-store order:** for every `STAGE`, order output `Dense` ranges so the unit-stride
  output dimension is innermost, unless an enclosing `Mapped` axis is vectorized (in which case
  the `Mapped` lane axis becomes the SIMD vector dimension across independent scalar/unrolled
  inner work).
- **Contractions (`REDUCE` over `MATMUL` / inner products):**
  - Unifies `X @ W.T` (`explicit_product`) and `sc.vmap(W @ x, 64)` (`mapped`): when a batch or
    row axis (`batch=64`) is independent and the inner reduction (`k=512`) broadcasts the other
    operand (`W[row, k]`), the scheduler tiles/vectorizes the independent axis under the ordered
    `k` reduction and stages any strided read-only operand (`X[batch, k]`, stride 512) into a
    chunk-local `(k, lane)` buffer (when non-aliased — preserving the
    `test_mapped_call_reads_writes_through_aliased_argument` safety rule!). Both `X @ W.T` and
    `vmap(W @ x)` produce the same fast schedule (~17 µs instead of 154 µs).
  - **Transposed operand copy rule** (subsuming [#555](https://github.com/PREDICT-EPFL/scaly/pull/555)):
    when a reused operand is strided along the vectorized output axis (e.g., `a @ a.T`), copy it
    iff the vectorized output loop can take at least **one full vector group** at the target
    vector width `W` (no artificial two-group cliff at fixed 8 lanes on 8 columns!). When
    enclosed inside an already-vectorized `Mapped` axis, the inner contraction runs at width 1
    (each lane already runs an independent matrix product) and skips the transpose copy without
    needing to lower the function twice!

### 6.2 Vectorization (`VECTOR`) vs scalarization (`UNROLL`)

Given target vector width `W` (fixed `2`/`4`/`8`, or `"auto"` emitting `SCALY_WIDTH_*` helpers
selecting `8` on AVX-512, `4` on AVX2/SVE-256, `2` on SSE2/NEON, `1` scalar):

1. **Outer `Mapped` axis present:**
   - Tag `Mapped(N)` as `VECTOR` (via `shift_to`: outer chunk loop `0..(N // W)` + inner
     `VECTOR(W)` lane axis + scalar remainder `0..(N % W)` when `N % W != 0`).
   - Tag small or sparse inner axes inside the mapped body as `UNROLL` (within `scalarize_budget`),
     so structural zeros fold away per lane while every nonzero executes as a `W`-wide SIMD op!
   - Large dense inner loops stay `LOOP`/`REDUCE` with vector-typed operands across the `W` lanes.
2. **No outer parallel axis (standalone kernel or inside one trip of a `Carried` loop):**
   - **Dense uniform axis (`length >= W`, floating-point):** tag `VECTOR`! When `length == W`
     (e.g., a 4-element or 8-element dense vector), there is **no loop at all** — just one `W`-wide
     vector operation. When `length > W`, split via `shift_to` into chunk loop + `VECTOR(W)` +
     remainder.
   - **Seed axes (forward-over-reverse AD):** check symbolically that all stores along the seed
     axis share one positive stride `S` with inner offset span `< S` (exact window independence),
     then tag the seed axis `VECTOR` (unless an inner unit-stride output axis is already a better
     `VECTOR` target, preserving `test_strided_batch_leaves_lanes_on_the_inner_loop`).
   - **Loaded-bound and dense scalar reductions (`ADD`/`MAX`/`MIN`, `float64`/`float32`,
     non-carried, non-ordered):** split the `Compressed` or `Dense` `REDUCE` axis into `W`
     per-lane partial accumulators over full `W`-step groups + scalar remainder loop + final
     horizontal combine (preserving NaN propagation for `MAX`/`MIN` and ULP accuracy for `ADD`,
     subsuming [#552](https://github.com/PREDICT-EPFL/scaly/pull/552),
     [#557](https://github.com/PREDICT-EPFL/scaly/pull/557), and dense scalar sums!).
   - **Small sparse / constant-heavy axes (or explicit `.scalar()`, or `lanes=1`):** tag `UNROLL`
     within `scalarize_budget`.
   - **Carried loops (`CARRIED_LOOP`):** never vectorize across `Carried`; schedule `body_graph`
     with the exact same rule above, so a 64-wide dense body gets `VECTOR` while a 3-element or
     sparse body gets `UNROLL` (fixing [#554](https://github.com/PREDICT-EPFL/scaly/pull/554)'s
     all-or-nothing tradeoff!).
3. **Static carried-loop partial evaluation** ([#470](https://github.com/PREDICT-EPFL/scaly/issues/470),
   [#496](https://github.com/PREDICT-EPFL/scaly/issues/496)):
   - When a `Carried` loop has a static bound, no runtime `trip`/`cond`, and unrolling it resolves
     inner `Compressed` bounds and constant-table indices into compile-time constants within
     `unroll_budget`, tag it `UNROLL`. The exact same `expand_unroll` pass produces straight-line
     sparse factorizations (e.g., per-stage sparse LDL^T inside a horizon loop, unblocking
     [#497](https://github.com/PREDICT-EPFL/scaly/issues/497)).

### 6.3 Scalarization (`expand_unroll`) vs explicit SIMD retention

- **`UNROLL` expansion (`passes/range/expand.py`):** walks `RangeNode`s bottom-up and expands
  every `UNROLL` range into a tuple of `RangeNode`s (one per trip), immediately simplifying
  symbolic indices, folding structural zeros from `Support`/`Valid`, folding constant arithmetic,
  and hash-consing identical subexpressions (CSE). When an `UNROLL` range sits inside an outer
  `VECTOR` range, the expanded nodes stay vector-valued! This single ~150-line pass replaces both
  `passes/program/scalarize.py` and `expand_static_loop`.
- **`VECTOR` retention:** unlike tinygrad's GPU devectorizer (which breaks vectors into scalars for
  SIMT threads), Scaly keeps `VECTOR` ranges explicit into `ProgramNode` so `codegen/c.py` emits
  GNU vector typedefs, glibc `vector_libm` calls, or C99 lane loops cleanly.

---

## 7. Bufferization, destination passing, and in-place reuse (`passes/range/bufferize.py`)

Bufferization lowers the scheduled, expanded `RangeGraph` into verified `ProgramNode` in one pass:

1. **View-aware destination passing:**
   - Before allocating a private buffer for a `STAGE`, check if its sole consumer is a function
     output, a view-compatible slice of an output (`RESHAPE`, `SLICE`, `CONCAT`, `STACK`, `PACK`,
     `VALUES`, `vmap` output slice), or a `CALL`/`COND`/`CARRIED_LOOP` output slot — and prove no
     input alias conflict.
   - When safe, bind the `STAGE` directly to the destination view (zero staging buffer, zero copy!).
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
4. **Thin `ProgramNode` finishing passes:**
   - Only `pack_workspace`, `pack_masks` (for 1-bit Hessian color masks), `hoist_reciprocals`,
     `name_products`, `coalesce_stores`, `prepare_scalar`, and `prune_procedures` remain after
     bufferization.

---

## 8. Cutover plan and issue breakdown

The rebuild decomposes cleanly into **six sequential issues**, built alongside the frozen legacy
stack behind an internal-only switch (never published in user docs or public API) until
[#562](https://github.com/PREDICT-EPFL/scaly/issues/562) flips the default and deletes the old
passes.

Why shadow-build through [#558](https://github.com/PREDICT-EPFL/scaly/issues/558)–[#561](https://github.com/PREDICT-EPFL/scaly/issues/561) and cut over once in [#562](https://github.com/PREDICT-EPFL/scaly/issues/562):
- Zero C snapshot churn and zero regressions on `main` during the shadow build; unblocked solver and
  example work ([#538](https://github.com/PREDICT-EPFL/scaly/issues/538),
  [#543](https://github.com/PREDICT-EPFL/scaly/issues/543),
  [#544](https://github.com/PREDICT-EPFL/scaly/issues/544),
  [#531](https://github.com/PREDICT-EPFL/scaly/issues/531),
  [#492](https://github.com/PREDICT-EPFL/scaly/issues/492)) never gets disrupted.
- Every slice has concrete, executable differential and structural tests against NumPy and against
  `main`, so each pull request delivers one coherent, reviewable result (~300–900 lines).
- C snapshots regenerate **once**, in [#562](https://github.com/PREDICT-EPFL/scaly/issues/562), paired with one complete `la015` benchmark study.

| Issue | Vertical slice | New / updated modules | Coherent result & verification gates |
| --- | --- | --- | --- |
| **[#558](https://github.com/PREDICT-EPFL/scaly/issues/558)** *(done, `160f5b8f`)* | **Range IR core, symbolic index algebra, dense/sparse `rangeify`, and basic bufferizer** | `passes/range/{ir,symbolic,index_map,rangeify,bufferize}.py` | End-to-end `Expr -> RangeNode -> ProgramNode -> C` for all dense ops, movement, reductions, dense `MATMUL`, static `GATHER`/`SCATTER` relational pullback, and stored sparse ops (CSR/CSC layout propagation). Zero `/` or `%` on slices/broadcasts/demanded boxes; chain M = 9 Hessian builds with zero dense buffer; CSR→CSC `2*tanh(sin(x))` fuses (folds [#473](https://github.com/PREDICT-EPFL/scaly/issues/473)); differential pass against NumPy on all non-control-flow lowering tests. |
| **[#564](https://github.com/PREDICT-EPFL/scaly/issues/564)** | **Promote Range IR to a third IR dialect with verifier and assembly printer** | `ir/range.py` (moved from `passes/range/ir.py`), `ir/range_spec.py`, `ir/text.py` (`render_range_assembly`), `docs/dev/{codebase,conventions}.md` | Moves `RangeNode`/`RangeOp`/`RangeDomain`/`AxisType` to Import Layer 1 (`ir/range.py`, sharing `ProgramOp`'s `SCALAR_OPS`), adds `Spec`-based `verify_range` (with phase hook) wired before `bufferize`, adds deterministic `range.` textual assembly in `ir/text.py`, keeps dialect internal (no `scaly/__init__.py`, `docs/how_it_works/`, or `scaly.viz` edits) and snapshots byte-identical. |
| **[#559](https://github.com/PREDICT-EPFL/scaly/issues/559)** | **Control flow, `SPARSE_CONTRACT`, periodic maps, and cost-based `remove_stage`** | `passes/range/{contract,remove_stage,rangeify}.py`; extend `ir/{range,range_spec,text}.py` | Full `ExprOp` coverage (`LOOP`/`vmap`, `COND`, `CALL`, `EXTERN`, `PRINT`), associative carry-to-`REDUCE` promotion (`trisolve` backward dot), `while_loop` invariant hoisting and non-canonical sparse carries, Gustavson/sampled/batched sparse `MATMUL` (lowering half of [#403](https://github.com/PREDICT-EPFL/scaly/issues/403)), piecewise-affine & periodic static map compression (folds [#446](https://github.com/PREDICT-EPFL/scaly/issues/446)), and cost-based `remove_stage`. **100% functional parity**: entire 5,600+ pytest suite passes when routed through Range IR (`vector_width=1`), `verify_range` passes after `rangeify` and `remove_stage`, and Fatrop M = 6 fusion loss from [#452](https://github.com/PREDICT-EPFL/scaly/pull/452) is recovered. |
| **[#560](https://github.com/PREDICT-EPFL/scaly/issues/560)** | **Pre-bufferization scheduler and scalarization (`VECTOR` vs `UNROLL`)** | `passes/range/{schedule,expand}.py`; extend `ir/{range,range_spec,text}.py` | Unified axis ordering, contraction staging (`X @ W.T` matches `vmap(W @ x)`), transpose-copy scheduling without the 8-lane cliff, `VECTOR` vectorization (outer mapped, standalone dense, seed axes, loaded-bound & dense reductions/extrema, carried bodies), budgeted `UNROLL` scalarization, static carried-loop partial evaluation preserving [#470](https://github.com/PREDICT-EPFL/scaly/issues/470)/[#496](https://github.com/PREDICT-EPFL/scaly/issues/496), and post-`schedule`/`expand_unroll` `verify_range` invariants. Folds [#71](https://github.com/PREDICT-EPFL/scaly/issues/71), ports all 28 slice 1–3 tests from [`harvested_issue71_tests.patch`](harvested_issue71_tests.patch); Fatrop M = 6 November Hessian **under 912 µs** on `la015`. |
| **[#561](https://github.com/PREDICT-EPFL/scaly/issues/561)** | **Destination passing, in-place reuse, and vector-aware lifetime packing** | `passes/range/bufferize.py`, `pack_workspace.py`; update `ir/{range,range_spec,text}.py` as needed | View-aware output forwarding (`vmap` without `.ravel()` has zero staging copy), in-place loop carries, scatter targets, and `mode="fill"` reuse (folds [#532](https://github.com/PREDICT-EPFL/scaly/issues/532) and [#376](https://github.com/PREDICT-EPFL/scaly/issues/376)), dead zero-fill & identity-reorder elision, and chunk-scoped vector storage. Ports the 6 lifetime tests from [`harvested_issue71_tests.patch`](harvested_issue71_tests.patch), eliminates the `YAO`/`CVXQP1_M` copy storm, and fixes the `c`-dialect interleaved-lane `memset` bug. |
| **[#562](https://github.com/PREDICT-EPFL/scaly/issues/562)** | **Cutover, three-dialect docs, legacy deletion, snapshot regeneration, and benchmark gate** | Default switch; delete retired `passes/lowering/` & `passes/program/` modules; update `docs/how_it_works/` | Flip default compiler pipeline to Range IR, delete ~5,000+ lines of superseded lowering/program passes, rename `lanes=` / `--lanes` / `SCALY_LANES` → `vector_width=` / `--vector-width` / `SCALY_VECTOR_WIDTH` across `BuildRecipe`, CLI, codegen, and docs (retiring "lane widening" → "vectorization"), update `docs/how_it_works/` to three dialects (`expr` → `range` → `prog`) and `docs/dev/codebase.md`, re-export `sc.render_range_assembly` from `scaly/__init__.py`, regenerate the 11 C snapshots once, and pass the full `la015` benchmark gate against `e7f80e1f` (closing [#481](https://github.com/PREDICT-EPFL/scaly/issues/481)). Folds [#467](https://github.com/PREDICT-EPFL/scaly/issues/467); unblocks [#74](https://github.com/PREDICT-EPFL/scaly/issues/74). |

---

## 9. Decisions (all settled 2026-12-02)

Confirmed by the maintainer on 2026-12-02; ready for `record-decisions`:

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
