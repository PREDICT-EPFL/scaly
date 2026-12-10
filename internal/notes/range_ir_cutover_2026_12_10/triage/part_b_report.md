# Range IR cutover test triage, part B

Branch `ted/triage-range-ir-tests`, head `e45561ec`. Ruff format and lint passed. Final scoped pytest: `5 failed, 608 passed in 32.00s`.

| Original pytest node ID | Class | Reason |
| --- | --- | --- |
| `tests/ad/test_const_seed_bake.py::test_constant_seed_tiles[aperiodic]` | 2 | Checks the seed parameter on derivative callees in the expression graph before Range IR inlines them. |
| `tests/ad/test_const_seed_bake.py::test_constant_seed_tiles[distinct_short]` | 2 | Checks the seed parameter on derivative callees in the expression graph before Range IR inlines them. |
| `tests/ad/test_const_seed_bake.py::test_constant_seed_tiles[equal]` | 2 | Checks the seed parameter on derivative callees in the expression graph before Range IR inlines them. |
| `tests/ad/test_const_seed_bake.py::test_constant_seed_tiles[equal_with_zero_row]` | 2 | Checks the seed parameter on derivative callees in the expression graph before Range IR inlines them. |
| `tests/ad/test_const_seed_bake.py::test_constant_seed_tiles[period2]` | 2 | Checks the seed parameter on derivative callees in the expression graph before Range IR inlines them. |
| `tests/ad/test_const_seed_bake.py::test_constant_seed_tiles[period3]` | 2 | Checks the seed parameter on derivative callees in the expression graph before Range IR inlines them. |
| `tests/ad/test_const_seed_bake.py::test_constant_seed_tiles[period8]` | 2 | Checks the seed parameter on derivative callees in the expression graph before Range IR inlines them. |
| `tests/ad/test_const_seed_bake.py::test_constant_seed_tiles[period9]` | 2 | Checks the seed parameter on derivative callees in the expression graph before Range IR inlines them. |
| `tests/ad/test_lowering_hints.py::test_derived_procs_inherit_stage_hint[block]` | 2 | Checks the derived call graph and whether each helper lowers with loops. |
| `tests/ad/test_lowering_hints.py::test_derived_procs_inherit_stage_hint[scalar]` | 2 | Checks the derived call graph and whether each helper lowers with loops. |
| `tests/ad/test_sparse_kernels.py::test_sparse_multiseeds_keep_one_pattern_and_one_index_table` | 2 | The sparse pattern is shared and the generated kernel needs zero index tables. |
| `tests/benchmarks/test_sweep.py::test_dispatch_metrics_allow_scheduled_indices_before_a_mapped_call` | 2 | Builds a retained dispatch with an assigned integer index for the metrics reader. |
| `tests/benchmarks/test_sweep.py::test_dispatch_metrics_follow_hoisted_callees_and_exclude_the_prologue[1]` | 2 | Checks the exponentiation before the mapped loop and the exact per-trip work. |
| `tests/benchmarks/test_sweep.py::test_dispatch_metrics_follow_hoisted_callees_and_exclude_the_prologue[5]` | 2 | Checks the exponentiation before the mapped loop and the exact per-trip work. |
| `tests/benchmarks/test_sweep.py::test_dispatch_metrics_handle_unit_and_mixed_trip_counts` | 2 | Checks which of the two Range IR trip counts contributes the most work. |
| `tests/benchmarks/test_sweep.py::test_dispatch_metrics_include_spilled_nested_call_output` | 3 | Dispatch metrics miss the spilled nested-call output. |
| `tests/benchmarks/test_sweep.py::test_dispatch_metrics_include_stack_scratch_and_exclude_index_arithmetic` | 3 | Dispatch metrics miss stack scratch in the inlined mapped body. |
| `tests/benchmarks/test_sweep.py::test_dispatch_workspace_counts_promoted_lane_scratch` | 2 | Checks the exact lane scratch after Range IR fuses the scalar path and promotes the vector path. |
| `tests/benchmarks/test_sweep.py::test_store_pairs_preserve_dispatch_arithmetic` | 2 | Counts the same mapped work before and after coalescing the stage stores. |
| `tests/codegen/test_bit_select.py::test_lane_varying_word_matches_numpy[c-8]` | 2 | Uses the shared lane builder for the Program IR-only bit selection and retains the NumPy and sign-bit checks. |
| `tests/codegen/test_bit_select.py::test_lane_varying_word_matches_numpy[gnu-1]` | 2 | Uses the shared lane builder for the Program IR-only bit selection and retains the NumPy and sign-bit checks. |
| `tests/codegen/test_bit_select.py::test_lane_varying_word_matches_numpy[gnu-2]` | 2 | Uses the shared lane builder for the Program IR-only bit selection and retains the NumPy and sign-bit checks. |
| `tests/codegen/test_bit_select.py::test_lane_varying_word_matches_numpy[gnu-4]` | 2 | Uses the shared lane builder for the Program IR-only bit selection and retains the NumPy and sign-bit checks. |
| `tests/codegen/test_bit_select.py::test_lane_varying_word_matches_numpy[gnu-8]` | 2 | Uses the shared lane builder for the Program IR-only bit selection and retains the NumPy and sign-bit checks. |
| `tests/codegen/test_carried_ranges.py::test_carried_recurrence_and_trip_count_match_numpy[0-0-False-c-1-False]` | 2 | Lowers the recurrence as a Function and checks the carried early exit at every Program IR stage. |
| `tests/codegen/test_carried_ranges.py::test_carried_recurrence_and_trip_count_match_numpy[0-0-False-gnu-2-True]` | 2 | Lowers the recurrence as a Function and checks the carried early exit at every Program IR stage. |
| `tests/codegen/test_carried_ranges.py::test_carried_recurrence_and_trip_count_match_numpy[0-0-True-c-1-False]` | 2 | Lowers the recurrence as a Function and checks the carried early exit at every Program IR stage. |
| `tests/codegen/test_carried_ranges.py::test_carried_recurrence_and_trip_count_match_numpy[0-0-True-gnu-2-True]` | 2 | Lowers the recurrence as a Function and checks the carried early exit at every Program IR stage. |
| `tests/codegen/test_carried_ranges.py::test_carried_recurrence_and_trip_count_match_numpy[1-1-False-c-1-False]` | 2 | Lowers the recurrence as a Function and checks the carried early exit at every Program IR stage. |
| `tests/codegen/test_carried_ranges.py::test_carried_recurrence_and_trip_count_match_numpy[1-1-False-gnu-2-True]` | 2 | Lowers the recurrence as a Function and checks the carried early exit at every Program IR stage. |
| `tests/codegen/test_carried_ranges.py::test_carried_recurrence_and_trip_count_match_numpy[1-1-True-c-1-False]` | 2 | Lowers the recurrence as a Function and checks the carried early exit at every Program IR stage. |
| `tests/codegen/test_carried_ranges.py::test_carried_recurrence_and_trip_count_match_numpy[1-1-True-gnu-2-True]` | 2 | Lowers the recurrence as a Function and checks the carried early exit at every Program IR stage. |
| `tests/codegen/test_carried_ranges.py::test_carried_recurrence_and_trip_count_match_numpy[6-3-False-c-1-False]` | 2 | Lowers the recurrence as a Function and checks the carried early exit at every Program IR stage. |
| `tests/codegen/test_carried_ranges.py::test_carried_recurrence_and_trip_count_match_numpy[6-3-False-gnu-2-True]` | 2 | Lowers the recurrence as a Function and checks the carried early exit at every Program IR stage. |
| `tests/codegen/test_carried_ranges.py::test_carried_recurrence_and_trip_count_match_numpy[6-3-True-c-1-False]` | 2 | Lowers the recurrence as a Function and checks the carried early exit at every Program IR stage. |
| `tests/codegen/test_carried_ranges.py::test_carried_recurrence_and_trip_count_match_numpy[6-3-True-gnu-2-True]` | 2 | Lowers the recurrence as a Function and checks the carried early exit at every Program IR stage. |
| `tests/codegen/test_carried_ranges.py::test_carried_recurrence_and_trip_count_match_numpy[6-6-False-c-1-False]` | 2 | Lowers the recurrence as a Function and checks the carried early exit at every Program IR stage. |
| `tests/codegen/test_carried_ranges.py::test_carried_recurrence_and_trip_count_match_numpy[6-6-False-gnu-2-True]` | 2 | Lowers the recurrence as a Function and checks the carried early exit at every Program IR stage. |
| `tests/codegen/test_carried_ranges.py::test_carried_recurrence_and_trip_count_match_numpy[6-6-True-c-1-False]` | 2 | Lowers the recurrence as a Function and checks the carried early exit at every Program IR stage. |
| `tests/codegen/test_carried_ranges.py::test_carried_recurrence_and_trip_count_match_numpy[6-6-True-gnu-2-True]` | 2 | Lowers the recurrence as a Function and checks the carried early exit at every Program IR stage. |
| `tests/codegen/test_casadi.py::test_casadi_byte_workspace_under_strict_aliasing` | 2 | Makes the integer temporary cross a call boundary so the strict-aliasing byte-workspace check still exercises both dtypes. |
| `tests/codegen/test_c.py::test_entry_refuses_a_null_workspace_it_needs` | 2 | A matrix-product callee forces the workspace allocation needed to test null-pointer rejection. |
| `tests/codegen/test_frame_budget.py::test_zero_frame_budget_spills_bool_mask_with_float32_leaves` | 2 | A separate mask callee materializes the bool buffer and preserves the exact spill and numerical checks. |
| `tests/codegen/test_jit_index.py::test_solver_warm_start_never_lowers_at_construction_or_on_an_index_hit` | 2 | The child process counts calls to the Range IR lowerer and still checks the cold, warm and verification counts. |
| `tests/codegen/test_jit.py::test_hoisted_solver_oracles_compile_and_run[False]` | 2 | Checks the objective and gradient exponentiation outside the mapped loop and keeps the solver result check. |
| `tests/codegen/test_jit.py::test_hoisted_solver_oracles_compile_and_run[True]` | 2 | Checks the objective and gradient exponentiation outside the mapped loop and keeps the solver result check. |
| `tests/codegen/test_typed_entry.py::test_sibling_callees_share_their_caller_array_by_dtype` | 2 | Makes the integer temporary cross a call boundary so all three calls use caller scratch. |
| `tests/codegen/test_typed_entry.py::test_spilled_slots_of_mixed_dtypes_start_at_64_byte_offsets` | 2 | Retains a bool array in the workspace and a scalar on the stack so the exact mixed-dtype alignment checks still run. |
| `tests/codegen/test_vmap.py::test_vmap_sparse_hessian_c_source_is_one_mapped_loop[1]` | 3 | A second loop transfers Hessian values from private storage into the output. |
| `tests/function/test_loop.py::test_sparse_carries_and_outputs[csc]` | 2 | Keeps both layout and numerical checks and exercises CSC carries instead of expecting legacy rejection. |
| `tests/function/test_loop.py::test_sparse_carries_and_outputs[csr]` | 2 | Keeps both layout and numerical checks and exercises CSC carries instead of expecting legacy rejection. |
| `tests/integration/test_overlapping_stage_hessian.py::test_overlapping_stage_hessian_matches_numpy_through_packed_masks[30]` | 3 | Hessian assembly emits larger constant tables and loses the packed-mask path. |
| `tests/integration/test_overlapping_stage_hessian.py::test_overlapping_stage_hessian_matches_numpy_through_packed_masks[8]` | 3 | Hessian assembly emits larger constant tables and loses the packed-mask path. |
| `tests/ir/test_expr.py::test_sparse_batch_error` | 1 | Range IR supports the operation. Covered by `tests/passes/range/test_contract.py::test_batched_sparse_products_match_numpy`. |
| `tests/linalg/test_dense.py::test_the_primal_loops_update_their_carries_in_place` | 2 | Checks rolled Program IR for floating-point carry updates, alternating storage and vector copies. |
| `tests/linalg/test_ldl_lu.py::test_the_primal_loops_update_their_carries_in_place[gen-loops1]` | 2 | Checks rolled Program IR for floating-point carry updates, alternating storage and vector copies. |
| `tests/linalg/test_ldl_lu.py::test_the_primal_loops_update_their_carries_in_place[sym-loops0]` | 2 | Checks rolled Program IR for floating-point carry updates, alternating storage and vector copies. |
| `tests/linalg/test_sparse.py::test_every_loop_updates_its_carries_in_place[pos-cholesky]` | 2 | Checks rolled Program IR for floating-point carry updates, alternating storage and vector copies. |
| `tests/linalg/test_sparse.py::test_every_loop_updates_its_carries_in_place[sym-ldl]` | 2 | Checks rolled Program IR for floating-point carry updates, alternating storage and vector copies. |
| `tests/linalg/test_sparse.py::test_triangular_solves_read_the_matrix_where_it_is_stored[False-False]` | 2 | Checks that the rolled sweep reads the row-major input directly, with no other reads or workspace. |
| `tests/linalg/test_sparse.py::test_triangular_solves_read_the_matrix_where_it_is_stored[False-True]` | 2 | Checks that the rolled sweep reads the row-major input directly, with no other reads or workspace. |
| `tests/linalg/test_sparse.py::test_triangular_solves_read_the_matrix_where_it_is_stored[True-False]` | 2 | Checks that the rolled sweep reads the row-major input directly, with no other reads or workspace. |
| `tests/linalg/test_sparse.py::test_triangular_solves_read_the_matrix_where_it_is_stored[True-True]` | 2 | Checks that the rolled sweep reads the row-major input directly, with no other reads or workspace. |
| `tests/linalg/test_sparse_unrolled.py::test_a_stage_solve_inside_a_scan_gives_the_same_code_at_every_horizon` | 2 | Compares the inlined scan body byte for byte at all horizons and keeps the numerical and source-growth checks. |
| `tests/linalg/test_sparse_unrolled.py::test_one_size_over_the_budget_keeps_the_loops[cholesky]` | 2 | Checks the carried loops at the Range IR budget boundary, including the extra diagonal stores in sparse LDL. |
| `tests/linalg/test_sparse_unrolled.py::test_one_size_over_the_budget_keeps_the_loops[ldl]` | 2 | Checks the carried loops at the Range IR budget boundary, including the extra diagonal stores in sparse LDL. |
| `tests/linalg/test_sparse_unrolled.py::test_one_size_over_the_budget_keeps_the_loops[pos]` | 2 | Checks the carried loops at the Range IR budget boundary, including the extra diagonal stores in sparse LDL. |
| `tests/linalg/test_sparse_unrolled.py::test_one_size_over_the_budget_keeps_the_loops[sym]` | 2 | Checks the carried loops at the Range IR budget boundary, including the extra diagonal stores in sparse LDL. |
| `tests/solvers/test_codegen.py::test_solver_bridge_compiles_with_typed_where_scratch` | 2 | Uses a mask that Range IR materializes so the compiled bridge still has typed bool scratch. |

## Class 3 measurements

All 69 original node IDs passed on `origin/main` at `577b3a1b`. The commands ran in the detached `benchmarks/results/triage-part-b/main` checkout. The test IDs in the table reproduce the failures.

| Test ID | Property | `origin/main` | Range IR cutover |
| --- | --- | --- | --- |
| `tests/benchmarks/test_sweep.py::test_dispatch_metrics_include_stack_scratch_and_exclude_index_arithmetic` | Dispatch metrics count the floating-point scratch live during a mapped iteration and exclude integer index arithmetic. | Four trips, six scratch elements, 25 floating-point operations per trip. | Four trips, zero reported scratch elements, 25 operations. The inlined dispatch still uses a one-element private call-output slot. |
| `tests/benchmarks/test_sweep.py::test_dispatch_metrics_include_spilled_nested_call_output` | Dispatch metrics include the private output of a nested call when it spills. | Two trips, 1,024 reported scratch elements, 2,048 operations per trip. | Two trips, zero reported scratch elements, 2,048 operations. The mapped loop still passes a 1,024-element private slot to the inner call, using 8,192 workspace bytes. |
| `tests/codegen/test_vmap.py::test_vmap_sparse_hessian_c_source_is_one_mapped_loop[1]` | The Hessian uses one loop to compute and write each mapped stage directly. | One loop at lengths 2, 8 and 32. | Two loops at each length. The second loop has 8, 32 and 128 trips and combines the staged values with the direct quadratic contribution in the final sparse output. |
| `tests/integration/test_overlapping_stage_hessian.py::test_overlapping_stage_hessian_matches_numpy_through_packed_masks[8]` | The overlapping-stage Hessian uses packed masks for its sparse assembly and covers the NumPy reference. | Four distinct `BIT_SELECT` nodes and 1,216 bytes of Program IR constant tables at vector width 1. | Zero `BIT_SELECT` nodes and 15,272 bytes of constant tables. |
| `tests/integration/test_overlapping_stage_hessian.py::test_overlapping_stage_hessian_matches_numpy_through_packed_masks[30]` | The overlapping-stage Hessian uses packed masks for its sparse assembly and covers the NumPy reference. | Eight distinct `BIT_SELECT` nodes and 4,508 bytes of Program IR constant tables at vector width 1. | Zero `BIT_SELECT` nodes and 60,152 bytes of constant tables. |

The two Range IR Hessians still agree with NumPy. Their maximum absolute errors were `4.44e-16` at 8 stages and `3.33e-16` at 30 stages.

The sparse triangular checks now use explicit row-major (CSR) boundaries, so the assertion measures copies inside the solve. Both compilers reorder the original column-major boundary for the nontrivial matrix and both read the matrix directly with a CSR boundary. The upper case uses the transpose of the lower fixture so it exercises off-diagonal loads.

The factorization checks look for copies or alternating storage of the floating-point vector carries. The legacy factorization already used two slots for the scalar status and the dense LU permutation. Range IR keeps the floating-point carries in place and inlines the loop bodies.

## Outside part B

`ty check` reports five calls to `optimize_program(..., vector_width=...)` in `tests/passes/test_pack_masks.py`. That file belongs to part A.
