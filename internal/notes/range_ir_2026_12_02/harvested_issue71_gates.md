# Harvested tests, measurements and gates from the closed #71 pull requests

Extracted on 2026-12-02 before closing pull requests
[#548](https://github.com/PREDICT-EPFL/scaly/pull/548) and
[#552](https://github.com/PREDICT-EPFL/scaly/pull/552)–[#557](https://github.com/PREDICT-EPFL/scaly/pull/557)
as part of the freeze on `passes/lowering/` and `passes/program/` for the Range Intermediate
Representation (Range IR) loop compiler rebuild (see [`design.md`](design.md)).

Pull requests [#549](https://github.com/PREDICT-EPFL/scaly/pull/549) (signed-zero sum policy) and
[#551](https://github.com/PREDICT-EPFL/scaly/pull/551) (Hessian assembly without the dense buffer,
[#427](https://github.com/PREDICT-EPFL/scaly/issues/427)) were already queued for merge and stay
open; their tests and notes land directly on `main`.

## Preserved artifacts

- [`issue71_studies/`](issue71_studies/) — verbatim copies of all seven study directories from
  [#548](https://github.com/PREDICT-EPFL/scaly/pull/548) (scripts, native timer, recovered November
  paper-chain model, raw CSV/JSON measurements, and READMEs):
  - [`issue71_timings_2026_12_02/`](issue71_studies/issue71_timings_2026_12_02/README.md)
  - [`issue71_fatrop_hessian_2026_12/`](issue71_studies/issue71_fatrop_hessian_2026_12/README.md)
  - [`issue71_affine_derivatives_2026_12/`](issue71_studies/issue71_affine_derivatives_2026_12/README.md)
  - [`issue71_mapped_matvec_2026_12/`](issue71_studies/issue71_mapped_matvec_2026_12/README.md)
  - [`issue71_nest_lanes_2026_12/`](issue71_studies/issue71_nest_lanes_2026_12/README.md)
  - [`issue71_nested_lifetimes_2026_12/`](issue71_studies/issue71_nested_lifetimes_2026_12/README.md)
  - [`issue71_transpose_schedules_2026_12/`](issue71_studies/issue71_transpose_schedules_2026_12/README.md)
- [`harvested_issue71_tests.patch`](harvested_issue71_tests.patch) — unified diff of all 35 tests
  added or updated across [#548](https://github.com/PREDICT-EPFL/scaly/pull/548) (which is a strict
  superset of the tests in [#552](https://github.com/PREDICT-EPFL/scaly/pull/552)–[#557](https://github.com/PREDICT-EPFL/scaly/pull/557),
  excluding `tests/baseline/pytest_nodeids.txt`).

## Closed pull requests

| PR | Branch | Scope | Preserved in |
| --- | --- | --- | --- |
| [#548](https://github.com/PREDICT-EPFL/scaly/pull/548) | `ted/implement-issue-71` | Integration draft for [#71](https://github.com/PREDICT-EPFL/scaly/issues/71) (P2–P7, P6b demanded boxes, P9 studies) | All 7 study directories + `harvested_issue71_tests.patch` |
| [#552](https://github.com/PREDICT-EPFL/scaly/pull/552) | `ted/issue-71-loaded-reductions` | Per-lane partial sums and remainder loop for loaded-bound floating-point sums (float64 and float32) | `harvested_issue71_tests.patch` (`test_schedule.py`, `test_sparse_plans.py`) |
| [#553](https://github.com/PREDICT-EPFL/scaly/pull/553) | `ted/issue-71-nested-lifetimes` | Reuse temporaries and unused slot tails inside mapped chunks in `pack_workspace` | `issue71_studies/issue71_nested_lifetimes_2026_12/` + `harvested_issue71_tests.patch` (`test_vectors.py`) |
| [#554](https://github.com/PREDICT-EPFL/scaly/pull/554) | `ted/issue-71-carried-bodies` | Keep vectorizable loops inside one carried trip instead of auto-scalarizing the callee | `harvested_issue71_tests.patch` (`test_carried_ranges.py`) |
| [#555](https://github.com/PREDICT-EPFL/scaly/pull/555) | `ted/issue-71-transpose-strides` | Choose in-place vs copied transpose operand in `MATMUL` by stride and lane width | `issue71_studies/issue71_transpose_schedules_2026_12/` + `harvested_issue71_tests.patch` (`test_schedule.py`, `test_fusion.py`) |
| [#556](https://github.com/PREDICT-EPFL/scaly/pull/556) | `ted/issue-71-nest-lanes` | Lower broadcasts, strided slice copies and fused reads as affine loop nests | `issue71_studies/issue71_nest_lanes_2026_12/` + `harvested_issue71_tests.patch` (`test_nest.py`) |
| [#557](https://github.com/PREDICT-EPFL/scaly/pull/557) | `ted/issue-71-loaded-extrema` | Per-lane accumulators and NaN propagation for loaded-bound `max` and `min` | `harvested_issue71_tests.patch` (`test_schedule.py`) |

## Key measurements and target gates

All timings below were measured on `la015` (CPU 3 pinned, `performance` governor, boost off,
reference check before timing).

### 1. Fatrop paper-chain stage Hessian (M = 6, N = 25, November workload)

Gate target from [#71](https://github.com/PREDICT-EPFL/scaly/issues/71): **under 912 µs** on the
recovered November paper-chain stage oracle (`issue71_studies/issue71_fatrop_hessian_2026_12/`, GCC
13.3 `-O2 -march=native -fno-math-errno`, `-lmvec -lm`).

| Revision / control | Median, µs | Notes |
| --- | ---: | --- |
| November compiler `5638c2f7` | 2,422 | Original baseline (November note reported 2,419 µs) |
| Parent of [#452](https://github.com/PREDICT-EPFL/scaly/pull/452) (`0a618a71`) | 1,832 | Best `main` revision before fusion moved to lowering |
| Parent of [#452](https://github.com/PREDICT-EPFL/scaly/pull/452) + historical affine pass | **633.5** | Beats the 912 µs gate; needs both fusion and affine coordinates |
| [#452](https://github.com/PREDICT-EPFL/scaly/pull/452) (`f6010125`, fusion moved to lowering) | 4,260 | 2.33× regression; omitting old `fuse_elementwise` reproduces it (4,361 µs) |
| `main` (`c51a57cc`) | 4,516 | 24 scalar product-store loops take 48.3% of CPU cycles (`perf`) |
| [#548](https://github.com/PREDICT-EPFL/scaly/pull/548) draft | 4,376 | 4.80× over target; widening alone cannot touch the unfused scalar loops |
| December guarded-norm workload on `main` | 16,686 | Adds direction-sized predicate expansion through `/39`, `/6`, `%7`, `%6` |

Index-division counts on `DiscreteOCP.stage_problem()` (M = 6, N = 25):

- `origin/main`: Jacobian `7/41` widened, `74/260` scalar; Hessian `34/146` widened, `315/455` scalar.
- [#548](https://github.com/PREDICT-EPFL/scaly/pull/548) demanded boxes: Jacobian `0/35` widened, `74/272` scalar (`seed_*` packed support); Hessian `8/146` widened (all `/3` in `lower_scatter_sum`), `273/603` scalar (`177` `/39`, `50` `/21`, `35` `/18`, `11` `/3`).

### 2. Gram matrix product (`8 × 16` times its transpose, `a @ a.T`)

From `issue71_studies/issue71_transpose_schedules_2026_12/` (`-ffp-contract=off`, 5 processes per
cell, median ns per call):

| Compiler | Width | In place, ns | Copied, ns | Copied / in place |
| --- | --- | ---: | ---: | ---: |
| GCC 13.3 | Fixed 1 / 2 / 4 / 8 | 220.8 / 220.9 / 221.0 / 220.8 | 303.1 / 172.0 / 97.7 / 303.9 | 1.37 / 0.78 / **0.44** / 1.38 |
| GCC 13.3 | Auto native (8) / forced 4 / forced 2 | 220.8 / 221.0 / 221.0 | 126.5 / 98.0 / 172.4 | **0.57** / **0.44** / 0.78 |
| Clang 20.1 | Fixed 1 / 2 / 4 / 8 | 161.4 / 161.6 / 162.1 / 162.4 | 302.5 / 197.9 / 85.0 / 304.5 | 1.87 / 1.22 / **0.52** / 1.88 |
| Clang 20.1 | Auto native (8) / forced 4 / forced 2 | 161.7 / 162.2 / 162.4 | 83.4 / 85.3 / 198.6 | **0.52** / **0.53** / 1.22 |

Key architectural lesson: at fixed 8 lanes, the copied schedule regressed to 304 ns because an
8-column output loop failed widening's two-group (`>= 2 * width`) trip test and ran scalar. A
scheduler that allows a single full vector group (with no scalar loop) eliminates that cliff.

### 3. Mapped matrix-vector product (`12 × 512` over 64 inputs)

From `issue71_studies/issue71_mapped_matvec_2026_12/` and `issue71_timings_2026_12_02/` (Clang 20,
`--lanes auto`, 5 runs, µs per call):

- `mapped` (`sc.vmap(W @ x, 64)`): **20.1 µs** (base) → **17.6 µs** (after staging the strided mapped input, −12.5%).
- `explicit_product` (`X @ W.T`): **154 µs** (8.6× slower than `mapped` — a contraction scheduling gap to close directly in Range IR).

### 4. Affine nests on Unbumpercars C = 8 Hessian

From `issue71_studies/issue71_nest_lanes_2026_12/` and `issue71_timings_2026_12_02/` (Clang 20
`-O3 -march=native -fveclib=libmvec`):

- Runtime: `371.7 µs` (flat `main`) → `370.5 µs` (plain nests, −0.3%, passes the within-5% gate).
- Resyncs (`resyncs_or_nc_redirects`, 128 calls): `2,494–3,617` → `2,221–2,704` (no [#275](https://github.com/PREDICT-EPFL/scaly/pull/275) replay).
- Clang syntax-tree integer `/` and `%`: `92 → 78`.

### 5. Nested temporary storage on Neural MPC Jacobian

From `issue71_studies/issue71_nested_lifetimes_2026_12/` (root private `double` declarations, zero
caller workspace in every cell):

| Horizon | Lanes | Before | After (#553) |
| ---: | --- | ---: | ---: |
| 6 | Auto | 3,200 | 2,912 |
| 6 | 2 | 872 | 800 |
| 100 | Auto | 4,848 | 4,560 |
| 100 | 2 | 2,920 | 2,848 |
| 100 | 4 | 3,440 | 3,296 |

## Harvested tests (35 total) and Range IR ownership

Every test below lives verbatim in [`harvested_issue71_tests.patch`](harvested_issue71_tests.patch)
and should be ported into the suite as its owning Range IR slice lands.

### Slice 1–2: Range IR core, symbolic index algebra, and fusion
- `tests/passes/lowering/test_nest.py::test_broadcasts_lower_to_affine_nests` — broadcasts lower to multi-axis affine nests with zero `/` or `%`.
- `tests/passes/lowering/test_nest.py::test_strided_slice_copies_in_an_affine_nest` — `a[:, 9:18]` lowers to a `(7, 9)` nest with strides `(27, 1)` and `(9, 1)`.
- `tests/passes/lowering/test_nest.py::test_fused_reads_lower_to_affine_nests` — `a[:, 9:18].sin()`, `a * b + c`, and `(a * b) * 2` fuse into affine nests without division.
- `tests/passes/lowering/test_demand.py::test_demanded_slice_emits_affine_boxes` — contiguous demanded slice `sc.gather(x[:, 6:12], np.r_[3:22, 5])` emits affine boxes with zero `/` or `%`.
- `tests/passes/lowering/test_nest.py::test_widened_derivative_slice_keeps_affine_indices` — `jvp_many(2.5 * x[:, 6:12], x, seeds)` keeps widened loops free of integer `/` and `%`.
- `tests/passes/lowering/test_fusion.py::test_matmul_defers_a_left_transpose_that_keeps_unit_reduction_stride` — `a.transpose((1, 0, 2, 3)) @ b.T` allocates no private scratch.

### Slice 3: Pre-bufferization scheduler (lanes, stride order, carried bodies, loaded reductions)
- `tests/passes/lowering/test_schedule.py::test_blocked_sum_has_typed_lanes_and_a_remainder` — CSR `x.sum(axis=1)` gets typed `float64`/`float32` per-lane partial sums + remainder loop (within 4 ULPs).
- `tests/passes/lowering/test_schedule.py::test_triangular_row_dots_have_lanes_inside_each_row` — sparse `T.T @ x` gets per-lane partial sums inside loaded bounds.
- `tests/passes/lowering/test_schedule.py::test_loaded_extrema_have_lanes_and_propagate_nan` — CSR `max`/`min` with loaded bounds, float32 lanes, and NaN propagation in main loop and remainder.
- `tests/passes/lowering/test_sparse_plans.py::test_loaded_bound_reduce_splits_only_when_not_carried` — carried loaded-bound reduction is never split across lanes.
- `tests/passes/lowering/test_schedule.py::test_gram_transpose_switches_the_reduction_schedule` — `a @ a.T` across rows/lanes chooses copied vs in-place schedule consistently with target width.
- `tests/passes/lowering/test_schedule.py::test_integer_gram_keeps_the_transpose_in_place` — integer `MATMUL` keeps transpose in place.
- `tests/passes/lowering/test_schedule.py::test_mapped_gram_can_share_its_function_with_a_direct_call` — a callee called both inside a widened map and directly gets the right schedule for each context.
- `tests/passes/lowering/test_schedule.py::test_matmul_defers_a_transpose_when_copying_preserves_the_schedule` — `j.T @ j` and batched `a @ b.transpose((1, 0, 2))` keep transpose in place with widened output columns.
- `tests/passes/lowering/test_schedule.py::test_reused_left_transpose_is_copied_to_make_the_reduction_contiguous` — `a.T @ b.T` copies the operand that makes the inner reduction contiguous.
- `tests/passes/lowering/test_nest.py::test_nested_slice_and_broadcast_with_lanes_match_numpy` — slice and broadcast nests across widths `{2, 4, 8, auto}`, dialects `{gnu, c}`, and threshold deltas `{-1, 0, 1}`.
- `tests/passes/lowering/test_nest.py::test_forward_matvec_widens_seed_axis` — `jvp_many((A @ x).sin(), x, seeds)` widens the 17-seed axis for 1, 2, 3, 4, 5, and 8 rows.
- `tests/passes/test_carried_ranges.py::test_scan_vectorizes_inside_one_trip` — 20-step `sc.scan` over 64-wide body vectorizes inside one trip and does not fuse a trailing `vmap` into the carried loop.
- `tests/passes/test_carried_ranges.py::test_conditional_loop_with_runtime_trip_count_vectorizes_inside_one_trip` — conditional carried loop with runtime trip count vectorizes inside one trip.
- `tests/passes/test_carried_ranges.py::test_scan_whose_body_is_a_map_vectorizes_inside_one_trip` — `sc.scan` whose body is a 64-entry `sc.vmap` vectorizes inside one trip.
- `tests/passes/test_carried_ranges.py::test_scan_keeps_scalar_body_when_vectorization_is_unwanted` — size-3, explicit `.scalar()`, or `lanes=1` carried bodies still unroll/scalarize.
- `tests/codegen/test_vectors.py::test_mapped_matvec_widens_the_batch_under_the_ordered_reduction` — 64-wide mapped `12 × 512` matvec (`plain`, `bias`, `tanh`, `broadcast`) keeps exact reduction order, broadcasts weights, and uses unit-stride input loads inside the reduction.
- `tests/codegen/test_vectors.py::test_mapped_matvec_matches_numpy_and_keeps_each_rows_sum_order` — numerical + ordered-sum equality across `gnu`/`c`, `batch` 64/65, `lanes` 1/4/`auto`.
- `tests/codegen/test_vectors.py::test_mapped_call_reads_writes_through_aliased_argument` — regression test for staging a mapped input that aliases an output or `inout` buffer.
- `tests/codegen/test_vectors.py::test_mapped_call_stages_input_with_int32_view_index` — regression test for staging a mapped input indexed with `int32`.
- `tests/passes/test_widen_ranges.py::test_nested_stores_overlap_between_iterations` — overlapping outer+inner store `y[i + j]` is not falsely proven independent.
- `tests/passes/test_widen_ranges.py::test_strided_batch_leaves_lanes_on_the_inner_loop` — `(16, 12)` batch copy gives lanes to the contiguous inner 12-column loop over the strided batch.
- `tests/passes/test_widen_ranges.py::test_flat_copy_with_two_columns_keeps_its_lanes` — flat 1,000-entry copy with 2-column stride keeps its lanes instead of splitting into scalar 2-trip loops.

### Slice 4: Bufferization, destination passing, and lifetime packing
- `tests/codegen/test_vectors.py::test_mapped_pipeline_reuses_temporaries_inside_each_chunk` — 6-layer `32 × 32` mapped pipeline uses zero caller workspace, reuses two `32 * capacity` chunk buffers, and handles aliased input/output.
- `tests/codegen/test_vectors.py::test_lane_buffers_stay_live_across_trips_of_an_inner_map` — lane buffers read across trips of an inner map are not clobbered.
- `tests/codegen/test_vectors.py::test_mapped_temporaries_share_unused_tail_of_larger_slot` — smaller temporary shares unused tail of a larger slot in both stack and workspace modes.
- `tests/codegen/test_vectors.py::test_tail_guest_first_written_by_the_last_read_of_its_host` — live-range boundary where guest write overlaps host last read.
- `tests/codegen/test_vectors.py::test_tail_host_first_written_by_the_last_read_of_its_guest` — symmetric live-range boundary.
- `tests/codegen/test_vectors.py::test_two_tail_guests_stack_in_one_host` — two tail guests share one 32-double host slot.

### Already handled by queued PR [#549](https://github.com/PREDICT-EPFL/scaly/pull/549)
- `tests/passes/lowering/test_reduce.py::test_no_axis_sum_matches_numpy_up_to_the_sign_of_zero`.

## Unfiled bugs and deferred items recorded in `#71`'s plan

Preserve these for the Range IR design and follow-up tracking:

1. **`c`-dialect `memset` over interleaved lane scratch (pre-existing bug).** Found by
   [#553](https://github.com/PREDICT-EPFL/scaly/pull/553)'s bug hunt: zero-filling an interleaved
   lane scratch buffer in the plain C99 dialect can overwrite neighbouring lanes. The Range IR
   bufferization and code-generation path must avoid emitting raw `memset` across interleaved lane
   storage.
2. **Per-lane partial sums for dense scalar sums.** Deferred from [#557](https://github.com/PREDICT-EPFL/scaly/pull/557):
   splitting dense scalar sums at `count >= 2 * width` (and updating the three legacy order-pinning
   tests in `tests/passes/lowering/test_schedule.py` / `tests/codegen/test_float32.py` to pin
   `lanes=1` for ordered summation) belongs in the Range IR scheduler.
3. **Carried-scan reduction pattern (`trisolve` backward dot).** `scaly.linalg.sparse._upper_sweep`
   writes its dot product as a carried `sc.scan` whose carry update is `carry ± f(t)`. The Range
   IR design should decide whether to keep a reduction expression with runtime loaded bounds or
   recognize associative scalar carry-accumulations during lowering.
