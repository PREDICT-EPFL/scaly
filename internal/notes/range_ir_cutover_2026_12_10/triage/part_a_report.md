# Range IR compiler-pass test triage, part A

Branch `ted/triage-range-ir-pass-tests`, head `76feecf650818d354ed0902243710110e7a7bddb`.

The manifest covers 129 cases. I removed 22, ported 43, and retained 64 failing checks.

All 129 original cases passed on `origin/main` at `577b3a1b` in the detached scratch worktree. The 18 original files and their predecessors collected 631 passing cases there. The same comparison used the legacy lowering except where an original test explicitly invoked the experimental Range lowering.

The assigned-file pytest run ended with `64 failed, 471 passed in 12.86s`.

Ruff format and lint passed on the 18 assigned files. The type check reported the three diagnostics listed below. Counts of loops, buffers and instructions describe the lowered or final Program IR, according to where the original assertion ran. An instruction site inside a loop can execute more than once.

## All manifest entries

| Original pytest node ID | Class | Reason |
| --- | --- | --- |
| `tests/passes/range/test_calls.py::test_custom_rule_residual_shares_its_primal_invocation[True]` | 2 | Range IR groups both output slots under a single invocation before inlining. |
| `tests/passes/range/test_calls.py::test_different_map_layouts_are_distinct_invocations` | 2 | Four distinct Range IR invocations become four mapped loops. |
| `tests/passes/range/test_calls.py::test_loop_residuals_precede_the_count_and_trajectories[False]` | 2 | The carried Range IR invocation owns the primal, residual, count and optional trajectory slots. |
| `tests/passes/range/test_calls.py::test_loop_residuals_precede_the_count_and_trajectories[True]` | 2 | The carried Range IR invocation owns the primal, residual, count and optional trajectory slots. |
| `tests/passes/range/test_calls.py::test_multi_output_map_uses_one_loop_and_matches_numpy[5]` | 2 | The Range IR invocation exposes both used siblings and its mapped loop computes them together. |
| `tests/passes/range/test_calls.py::test_sparse_siblings_preserve_each_declared_layout[5]` | 2 | One Range IR invocation carries the two used sparse siblings directly. |
| `tests/passes/range/test_calls.py::test_static_loop_preserves_a_block_callee_boundary` | 1 | Legacy refusal to promote or expand a static loop around a block callee. The cases in `test_duplicate_loop_results_share_storage_and_hints` cover the block hint on the loop itself. |
| `tests/passes/range/test_calls.py::test_step_dependent_expansion_charges_trips_and_constant_results` | 2 | Count interpreter evaluations for the empty-result case whose runtime loops disappear. Retain the 200 versus 300 output expansion cutoff. |
| `tests/passes/range/test_demand.py::test_a_computed_part_of_a_concatenation_stays_whole` | 3 | Read a mostly used concatenation piece through a contiguous producer instead of indexing each input through the gather table. |
| `tests/passes/range/test_demand.py::test_a_gather_reaches_a_stored_product_through[slice]` | 2 | The initialization checker resolves declared integer indices. The original multiply count still holds. |
| `tests/passes/range/test_demand.py::test_a_gather_that_repeats_entries_reads_a_sum_computed_once_per_entry` | 3 | Compute the sum once per distinct entry, even when the gather repeats it. |
| `tests/passes/range/test_demand.py::test_an_elementwise_value_narrows_through_a_table_at_a_twentieth_of_its_entries[30-100]` | 3 | Use the measured contiguous producer at 30% table coverage. |
| `tests/passes/range/test_demand.py::test_a_product_of_two_matrices_narrows_through_a_table_at_a_tenth_of_its_entries[410-65536]` | 3 | Use the measured dense product when the table reads about a fifth of its entries. |
| `tests/passes/range/test_demand.py::test_a_stored_copy_computes_only_the_entries_two_readers_use[concatenation]` | 3 | Only compute the entries reached by the two consumers of the concatenated copy. |
| `tests/passes/range/test_demand.py::test_a_stored_copy_computes_only_the_entries_two_readers_use[gather]` | 3 | Only compute the entries reached by the two consumers of the gathered copy. |
| `tests/passes/range/test_demand.py::test_a_stored_copy_computes_only_the_entries_two_readers_use[slice]` | 3 | Only compute the entries reached by the two consumers of the sliced copy. |
| `tests/passes/range/test_demand.py::test_a_stored_copy_computes_only_the_entries_two_readers_use[stack]` | 3 | Only compute the entries reached by the two consumers of the stacked copy. |
| `tests/passes/range/test_demand.py::test_a_stored_copy_computes_only_the_entries_two_readers_use[transpose]` | 2 | The initialization checker resolves declared integer indices. The original count of six sines still holds. |
| `tests/passes/range/test_fusion.py::test_agreement_through_shared_gather_computes_only_selected_entries` | 3 | Feed both consumers the four selected sines without a materialized producer. |
| `tests/passes/range/test_fusion.py::test_folded_matmul_seeds_keep_their_logical_layout[5]` | 3 | Lower the batched seed product without private layout copies or index division. |
| `tests/passes/range/test_fusion.py::test_folded_matmul_seeds_keep_their_logical_layout[None]` | 3 | Lower the vector seed product without private layout copies or index division. |
| `tests/passes/range/test_fusion.py::test_loop_body_fuses_within_one_trip_and_keeps_shared_work_apart` | 2 | The carried loop contains fused sine-and-scale stores and the three exponentials execute before it. |
| `tests/passes/range/test_fusion.py::test_non_elementwise_readers_split_transpose_index_divisions[matmul]` | 3 | Decompose the transposed read into affine indices for the consumer. |
| `tests/passes/range/test_fusion.py::test_non_elementwise_readers_split_transpose_index_divisions[reduce]` | 3 | Decompose the transposed read into affine indices for the consumer. |
| `tests/passes/range/test_fusion.py::test_seed_contraction_applies_the_activation_before_storing` | 3 | Commit a compact active seed intermediate after applying the activation. |
| `tests/passes/range/test_fusion.py::test_seed_pointwise_maps_share_the_active_pairs` | 2 | Check buffers written by the inlined mapped body. No 12-entry seed temporary is written there. |
| `tests/passes/range/test_fusion.py::test_shared_producer_merges_only_agreeing_consumer_loops[same]` | 3 | Compute the shared sine and write agreeing consumers without staging the producer. |
| `tests/passes/range/test_fusion.py::test_sparse_fusion_leaves_shared_work_hoistable_in_a_carried_body` | 2 | Eight sines execute in the inlined prologue before the carried loop. |
| `tests/passes/range/test_fusion.py::test_sparse_fusion_requires_the_same_stored_traversal[transposed]` | 2 | A permutation feeds the output traversal directly and writes no private copy. The original exact sine and tanh work checks remain. The current test name is `test_sparse_fusion_uses_the_output_stored_traversal[transposed]`. |
| `tests/passes/range/test_inline_stores.py::test_the_stage_hessian_keeps_its_link_products_fused` | 2 | Keep the existing Range IR gate at zero private link-product loops and zero surviving private reorder copies. |
| `tests/passes/range/test_in_place.py::test_batched_integer_indices_remain_provable` | 3 | Apply the two proved-disjoint integer-index updates without copying the carry each trip. |
| `tests/passes/range/test_in_place.py::test_disjoint_later_read` | 3 | Keep both disjoint updates in one carry buffer when the later update reads the entering carry. |
| `tests/passes/range/test_in_place.py::test_disjointness_keeps_steps_separate` | 3 | Keep alternating disjoint updates in place without copying an older carry version each trip. |
| `tests/passes/range/test_in_place.py::test_dynamic_index_keeps_an_in_place_loop_rolled` | 2 | Check that the carried loop reads and updates the same output buffer without a carry-sized copy. |
| `tests/passes/range/test_in_place.py::test_float_index_cannot_prove_disjointness` | 2 | An unrolled reference uses scalar libm at the rounding boundary. The strict in-place request still raises. |
| `tests/passes/range/test_in_place.py::test_inner_loop_threads_the_carry_in_place` | 2 | The nested Program IR loop reads and updates the outer carry directly with no eight-element private vector. |
| `tests/passes/range/test_in_place.py::test_inout_carry_is_not_hoisted` | 2 | Check that every rolled update reads and writes the carry buffer directly. |
| `tests/passes/range/test_in_place.py::test_large_integer_index_constants_remain_exact` | 3 | Use the exact integer disjointness proof to update the carry in place. |
| `tests/passes/range/test_in_place.py::test_last_use` | 2 | The carried body reads and writes the same buffer and uses no private storage. |
| `tests/passes/range/test_in_place.py::test_same_runtime_index` | 3 | Apply the same-index update directly with no per-step floating scratch. |
| `tests/passes/range/test_in_place.py::test_static_unroll_matches_rolled_in_place[block]` | 2 | The block case updates its output buffer in the carried loop. The unrolling check still distinguishes the two hints. |
| `tests/passes/range/test_in_place.py::test_unchanged_carry_needs_no_step_copy` | 2 | The inlined step has no stores and allocates no private carry buffer. |
| `tests/passes/range/test_kkt_assembly.py::test_kkt_assembly_is_one_loop` | 3 | Assemble the 15 stored KKT entries with one loop and no private storage. |
| `tests/passes/range/test_lowering.py::test_concat_seed_mass_component_axes_match_numpy_after_index_folding` | 2 | Inspect the lowered Program IR for the original division and remainder bound. |
| `tests/passes/range/test_nest.py::test_broadcasts_in_one_flat_loop[leading]` | 1 | Legacy flat nest selected before vectorization supported nested broadcasts. `test_elementwise_matches_numpy` covers this shape and `test_nested_slice_and_broadcast_with_lanes_match_numpy` covers the vectorized case. |
| `tests/passes/range/test_nest.py::test_broadcasts_in_one_flat_loop[middle]` | 1 | Legacy flat nest selected before vectorization supported nested broadcasts. `test_elementwise_matches_numpy` covers this shape and `test_nested_slice_and_broadcast_with_lanes_match_numpy` covers the vectorized case. |
| `tests/passes/range/test_nest.py::test_broadcasts_in_one_flat_loop[outer]` | 1 | Legacy flat nest selected before vectorization supported nested broadcasts. `test_elementwise_matches_numpy` covers this shape and `test_nested_slice_and_broadcast_with_lanes_match_numpy` covers the vectorized case. |
| `tests/passes/range/test_nest.py::test_broadcasts_in_one_flat_loop[rank5]` | 1 | Legacy flat nest selected before vectorization supported nested broadcasts. `test_elementwise_matches_numpy` covers this shape and `test_nested_slice_and_broadcast_with_lanes_match_numpy` covers the vectorized case. |
| `tests/passes/range/test_nest.py::test_broadcasts_in_one_flat_loop[trailing]` | 1 | Legacy flat nest selected before vectorization supported nested broadcasts. `test_elementwise_matches_numpy` covers this shape and `test_nested_slice_and_broadcast_with_lanes_match_numpy` covers the vectorized case. |
| `tests/passes/range/test_nest.py::test_concat_skips_an_empty_piece` | 2 | Count six stores and verify that the copy uses identical source and destination indices in the nonempty piece. |
| `tests/passes/range/test_nest.py::test_empty_extent_emits_no_store[shapes0-<lambda>]` | 3 | Emit no loops or stores for an empty broadcast result. |
| `tests/passes/range/test_nest.py::test_empty_extent_emits_no_store[shapes1-<lambda>]` | 3 | Emit no loops or stores for an empty transpose result. |
| `tests/passes/range/test_nest.py::test_empty_extent_emits_no_store[shapes2-<lambda>]` | 3 | Emit no loops or stores for an empty sliced result. |
| `tests/passes/range/test_nest.py::test_empty_extent_emits_no_store[shapes3-<lambda>]` | 3 | Emit no loops or stores for an empty stacked result. |
| `tests/passes/range/test_nest.py::test_leading_seed_matvec_access_maps` | 2 | Follow index assignments in the fused loop and verify affine seed loads and contiguous output offsets. |
| `tests/passes/range/test_nest.py::test_reshape_reads_a_transpose_in_place` | 2 | Follow the loop nest through integer index assignments and retain the 4-by-6 affine traversal and NumPy check. |
| `tests/passes/range/test_nest.py::test_single_seed_jvp_keeps_reduction_outermost` | 1 | Legacy exact placement of the reduction loop. `test_forward_matvec_widens_seed_axis` and `test_mapped_matvec_matches_numpy_and_keeps_each_rows_sum_order` cover the current contraction schedule. |
| `tests/passes/range/test_nest.py::test_strided_slice_copies_in_one_flat_loop` | 1 | Legacy single flat loop with integer division. `test_nested_slice_and_broadcast_with_lanes_match_numpy` covers nested slice copies. |
| `tests/passes/range/test_reduce.py::test_reverse_broadcast_evaluates_only_the_known_support` | 3 | Evaluate the masked broadcast derivatives only on their known support. |
| `tests/passes/range/test_reduce.py::test_sparse_reductions_keep_loaded_bounds_and_linear_tables[add]` | 2 | Count one floating-point addition per stored entry in the fixed-size loops. Keep the linear table bound. |
| `tests/passes/range/test_schedule_lowering.py::test_strided_product_keeps_automatic_scalarization_and_constant_folding` | 3 | Keep the constant-permutation product straight-line within each stage and fold its floating-point multiplies. |
| `tests/passes/range/test_schedule_lowering.py::test_strided_reduction_precedes_the_contiguous_output_axis` | 1 | Legacy loop interchange and read-modify-write accumulator shape. `test_strided_batch_leaves_lanes_on_the_inner_loop` covers the Range IR scheduling rule. |
| `tests/passes/range/test_schedule_lowering.py::test_unit_stride_reduction_has_four_independent_accumulators_and_a_tail` | 1 | Legacy choice of four scalar accumulators. `test_mapped_matvec_matches_numpy_and_keeps_each_rows_sum_order` covers explicit vector widths, tails and ordered sums. |
| `tests/passes/range/test_sparse_plans.py::test_each_map_region_form_matches_numpy[straight]` | 1 | Legacy three-entry straight-line preference. `test_sparse_movement_maps_match_numpy[block-gather]` covers numeric sparse gather and its storage bound. |
| `tests/passes/range/test_sparse_plans.py::test_sparse_mapped_stage_expands_small_default_product[128]` | 3 | Expand the sparse product and its pointwise consumer within the per-stage scalarization budget. |
| `tests/passes/range/test_sparse_plans.py::test_sparse_mapped_stage_expands_small_default_product[4]` | 2 | Inspect the inlined mapped iteration for straight-line code without table loads. |
| `tests/passes/range/test_sparse_products.py::test_sparse_product_matches_scipy_in_declared_layout[block-coordinates-rectangular]` | 3 | Use one dense accumulator column of six floats for the sparse product. |
| `tests/passes/range/test_sparse_products.py::test_sparse_product_matches_scipy_in_declared_layout[block-csc-rectangular]` | 3 | Use one dense accumulator column of six floats for the sparse product. |
| `tests/passes/range/test_sparse_products.py::test_sparse_product_matches_scipy_in_declared_layout[scalar-coordinates-rectangular]` | 3 | Use one dense accumulator column of six floats for the sparse product. |
| `tests/passes/range/test_sparse_products.py::test_sparse_product_matches_scipy_in_declared_layout[scalar-csc-rectangular]` | 3 | Use one dense accumulator column of six floats for the sparse product. |
| `tests/passes/range/test_sparse_products.py::test_sparse_product_matches_scipy_in_declared_layout[scalar-csr-rectangular]` | 3 | Use one dense accumulator column of six floats for the sparse product. |
| `tests/passes/test_fold_reorders.py::test_a_layout_copy_two_calls_read_stays` | 2 | Both calls read the same input directly. No shared reorder copy is needed. The current test name is `test_two_calls_share_the_same_layout_input`. |
| `tests/passes/test_fold_reorders.py::test_a_short_copy_into_a_large_buffer_takes_no_memory_of_its_size` | 3 | Lower a two-element copy into a million-element concatenation within the 4 MiB compiler allocation bound. |
| `tests/passes/test_fold_reorders.py::test_layout_copies_move_into_the_expanded_callee_they_feed[csc]` | 1 | CSC is already the callee's stored order, so disabling the fold no longer creates a reorder. The CSR case still checks the fold and `test_same_sparse_order_across_opaque_calls_needs_no_reorder[csc]` checks the equal-layout case. |
| `tests/passes/test_fuse_ranges.py::test_an_entry_that_depends_on_no_stage_does_not_keep_the_stages_whole` | 3 | Keep only demanded stage results when terminal outputs also need stores. |
| `tests/passes/test_fuse_ranges.py::test_assembly_rewrite_folds_shared_scalar_graph_once` | 1 | Tests the private rewrite of the deleted Program IR pass. `test_a_chain_reading_each_value_twice_lowers_in_linear_time` checks bounded work through the Range IR inliner. |
| `tests/passes/test_fuse_ranges.py::test_chained_mapped_stages_share_their_scalar_values` | 3 | Chain the maps without materializing the entire first map. |
| `tests/passes/test_fuse_ranges.py::test_cross_stage_consumer_keeps_materialized_producer` | 2 | Observe the nine-element private buffer and count exactly nine sines without requiring a call boundary. |
| `tests/passes/test_fuse_ranges.py::test_discarded_callee_outputs_do_not_materialize_reused_scratch` | 3 | Skip the discarded sibling's computations and scratch. |
| `tests/passes/test_fuse_ranges.py::test_shared_consumers_schedule_expensive_scalar_once` | 3 | Share the mapped sine between consumers without allocating a private buffer. |
| `tests/passes/test_fuse_ranges.py::test_shared_seed_outputs_substitute_their_common_graph_once` | 1 | Builds Program IR for a deleted pass and counts its private rebuild calls. `test_a_chain_reading_each_value_twice_lowers_in_linear_time` checks shared graph traversal cost and `test_nested_graphs_share_the_expansion_growth_limit` checks shared expansion limits. |
| `tests/passes/test_fuse_ranges.py::test_shifted_ranges_align_through_input_offsets` | 3 | Fuse the offset maps into their consumer without staging either mapped output. |
| `tests/passes/test_fuse_ranges.py::test_sparse_hessian_lower_triangle_has_only_surviving_stage_stores[22-3]` | 3 | Assemble the lower Hessian directly with at most three store sites. |
| `tests/passes/test_fuse_ranges.py::test_sparse_hessian_lower_triangle_has_only_surviving_stage_stores[2-8]` | 3 | Assemble the lower Hessian directly with at most eight store sites. |
| `tests/passes/test_fuse_ranges.py::test_stencil_rewrite_work_is_independent_of_stage_count` | 2 | Range IR simplification makes 398 visits at both 64 and 4,096 stages. The legacy rewrite made eight visits at each size. The visit counters belong to different passes. |
| `tests/passes/test_fuse_ranges.py::test_transpose_gather_discards_unused_scalar_outputs[31]` | 3 | Emit only the selected two stage values without staging a full four-value stage result. |
| `tests/passes/test_fuse_ranges.py::test_transpose_gather_discards_unused_scalar_outputs[4]` | 3 | Emit only the selected two stage values without staging a full four-value stage result. |
| `tests/passes/test_fuse_ranges.py::test_two_block_gathers_upstream_of_map_still_fuse` | 3 | Fuse the two gathered inputs with the stage results without private staging. |
| `tests/passes/test_hoist_reciprocals.py::test_compiled_reciprocal_policy[True-True]` | 3 | Honor reciprocal multiplication for a mapped broadcast divisor. |
| `tests/passes/test_pack_masks.py::test_cleared_bits_are_structural_zeros_for_nonfinite_and_negative_values[1]` | 3 | A cleared mask bit writes positive zero and does not propagate NaN or infinity. |
| `tests/passes/test_pack_masks.py::test_cleared_bits_are_structural_zeros_for_nonfinite_and_negative_values[2]` | 3 | A cleared mask bit writes positive zero and does not propagate NaN or infinity. |
| `tests/passes/test_pack_masks.py::test_cleared_bits_are_structural_zeros_for_nonfinite_and_negative_values[4]` | 3 | A cleared mask bit writes positive zero and does not propagate NaN or infinity. |
| `tests/passes/test_pack_masks.py::test_cleared_bits_are_structural_zeros_for_nonfinite_and_negative_values[8]` | 3 | A cleared mask bit writes positive zero and does not propagate NaN or infinity. |
| `tests/passes/test_pack_masks.py::test_cleared_bits_are_structural_zeros_for_nonfinite_and_negative_values[scalar]` | 3 | A cleared mask bit writes positive zero and does not propagate NaN or infinity. |
| `tests/passes/test_pack_masks.py::test_masks_with_the_same_lane_bits_share_one_bit_vector` | 3 | Use one shared bit vector per helper for masks with the same lane bits. |
| `tests/passes/test_pack_masks.py::test_scalar_rendering_matches_numpy` | 3 | Keep masks packed in the scalar compiled kernel. |
| `tests/passes/test_pack_masks.py::test_small_tables_are_packed_and_match_numpy[1-no_tail]` | 3 | Pack a whole-block mask without a tail. |
| `tests/passes/test_pack_masks.py::test_small_tables_are_packed_and_match_numpy[1-tail_only]` | 3 | Pack a tail-only mask. |
| `tests/passes/test_pack_masks.py::test_small_tables_are_packed_and_match_numpy[4-no_tail]` | 3 | Pack a whole-block mask without a tail. |
| `tests/passes/test_pack_masks.py::test_small_tables_are_packed_and_match_numpy[4-tail_only]` | 3 | Pack a tail-only mask. |
| `tests/passes/test_pack_masks.py::test_split_loop_matches_numpy_at_every_lane_width[1]` | 3 | Use bit selection in a vector helper and preserve the scalar tail. |
| `tests/passes/test_pack_masks.py::test_split_loop_matches_numpy_at_every_lane_width[2]` | 3 | Use bit selection in a vector helper and preserve the scalar tail. |
| `tests/passes/test_pack_masks.py::test_split_loop_matches_numpy_at_every_lane_width[4]` | 3 | Use bit selection in a vector helper and preserve the scalar tail. |
| `tests/passes/test_pack_masks.py::test_split_loop_matches_numpy_at_every_lane_width[8]` | 3 | Use bit selection in a vector helper and preserve the scalar tail. |
| `tests/passes/test_program.py::test_call_output_does_not_reuse_slot_that_produced_input` | 1 | The generated derivative fixture has lost the inter-input producer dependency. `test_multi_buffer_write_keeps_previous_call_input_dependencies` and `test_mapped_calls_keep_input_producer_closures_live_across_iterations` exercise the packer on the dependency directly. |
| `tests/passes/test_program.py::test_contiguous_slice_aliases_source` | 2 | The callee gets the original input directly and reads offsets 2 through 5. |
| `tests/passes/test_program.py::test_hoist_moves_broadcast_argument_work_before_the_mapped_loop` | 2 | The nine exponentials precede the mapped loop, which contains the sines. |
| `tests/passes/test_program.py::test_hoist_names_each_invariant_position_set_of_one_callee` | 2 | The two maps do nine and three invariant exponentials respectively before their loops. |
| `tests/passes/test_program.py::test_hoist_positions_and_existing_procedure_names_do_not_collide` | 1 | Checks names generated by the deleted outlining pass. `test_generated_name_reserves_raw_and_c_identifier_collisions` covers name allocation and the ported `test_hoist_names_each_invariant_position_set_of_one_callee` covers different invariant positions. |
| `tests/passes/test_program.py::test_hoist_prunes_before_scalarization_and_preserves_prologue_policy[auto-inline]` | 1 | The removed hoist pass's procedure-pruning point and scalarization-mode labels have no counterpart. The ported `test_hint_selects_callee_without_expanding_mapped_horizon` covers effective hints. |
| `tests/passes/test_program.py::test_hoist_prunes_before_scalarization_and_preserves_prologue_policy[block-disabled]` | 1 | The removed hoist pass's procedure-pruning point and scalarization-mode labels have no counterpart. The ported `test_hint_selects_callee_without_expanding_mapped_horizon` covers effective hints. |
| `tests/passes/test_program.py::test_hoist_prunes_before_scalarization_and_preserves_prologue_policy[scalar-procedure]` | 1 | The removed hoist pass's procedure-pruning point and scalarization-mode labels have no counterpart. The ported `test_hint_selects_callee_without_expanding_mapped_horizon` covers effective hints. |
| `tests/passes/test_program.py::test_hoist_recognizes_generated_pure_callees_in_nested_maps` | 3 | Hoist a scalar shared by the inner and outer maps before either loop. |
| `tests/passes/test_program.py::test_packing_reuses_slots_and_spills` | 1 | The lowered reductions no longer materialize a 1,600-element product, so workspace is zero under either frame budget. `test_mapped_workspace_reuses_temporaries_but_preserves_inputs_and_live_outputs` and `test_many_small_buffers_spill_largest_first` cover packing and spilling. |
| `tests/passes/test_program.py::test_scatter_lowering_marks_repeats_as_reductions` | 1 | Checks a Program IR range-kind label for repeated scatter destinations. `test_static_scatter_keeps_source_order` covers repeated updates in the Range IR schedule. |
| `tests/passes/test_program.py::test_scatter_sum_combines_accumulate_loops[False]` | 2 | The compiler writes every output entry once and uses no private buffer. |
| `tests/passes/test_program.py::test_scatter_sum_combines_reshaped_scatters` | 2 | The sum writes each of its eight output entries once with no separate fill. |
| `tests/passes/test_program.py::test_slice_gradient_combines_pads[2]` | 2 | Retain the no-dense-buffer check and count one write per output entry before and after packing. |
| `tests/passes/test_program.py::test_slice_gradient_combines_pads[8]` | 2 | Retain the no-dense-buffer check and count one write per output entry before and after packing. |
| `tests/passes/test_program.py::test_spilled_function_matches_numpy` | 1 | The compiler fuses this expression into the reduction and needs zero spill bytes. `test_generated_frames_fit_and_match_numpy` exercises generated code with a nonzero workspace. |
| `tests/passes/test_scalarize.py::test_forward_over_reverse_folds_constant_seeds_and_matches_analytic_hessian` | 3 | Expand the seeded Hessian without private buffers and fold the baked seed arithmetic. |
| `tests/passes/test_scalarize.py::test_hint_selects_callee_without_expanding_mapped_horizon[auto]` | 2 | Compare the mapped bodies at both horizons. Auto and scalar emit straight-line work per trip and block keeps a nested loop. |
| `tests/passes/test_scalarize.py::test_hint_selects_callee_without_expanding_mapped_horizon[block]` | 2 | Compare the mapped bodies at both horizons. Auto and scalar emit straight-line work per trip and block keeps a nested loop. |
| `tests/passes/test_scalarize.py::test_hint_selects_callee_without_expanding_mapped_horizon[scalar]` | 2 | Compare the mapped bodies at both horizons. Auto and scalar emit straight-line work per trip and block keeps a nested loop. |
| `tests/passes/test_scalarize.py::test_known_zero_entries_skip_arithmetic_and_still_initialize_outputs[False]` | 2 | Inspect the lowered Program IR before store coalescing. The exact store and zero checks still hold. |
| `tests/passes/test_scalarize.py::test_known_zero_entries_skip_arithmetic_and_still_initialize_outputs[True]` | 2 | Inspect the lowered Program IR before store coalescing. The exact store and zero checks still hold. |
| `tests/passes/test_scalarize.py::test_known_zero_entries_survive_loop_invariant_hoisting` | 2 | The two active weights are loaded and multiplied once across both stages. No masked weight is read. |
| `tests/passes/test_scalarize.py::test_reductions_keep_left_to_right_order_and_handle_empty_inputs` | 3 | Keep the small reductions straight-line while preserving exact ordering and empty outputs. |
| `tests/passes/test_scalarize.py::test_small_nested_maps_expand_inside_a_stage` | 3 | Expand the three-trip nested map inside a stage without scratch or work for a discarded sibling. |

## Class 3 measurements

The test in each row reproduces the issue with local inputs. The two known narrowing thresholds and the contiguous concatenation case pin choices backed by the legacy performance study. Range IR does fewer operations but introduces indirect reads, and the checks remain until the new schedules can be measured. The empty-output cases record generated loop and store sites, including those that execute zero trips.

| Pytest node ID | origin/main | Range IR |
| --- | --- | --- |
| `tests/passes/range/test_demand.py::test_a_computed_part_of_a_concatenation_stays_whole` | 6 sines over a contiguous input and no table read in the sine loop. | 5 sines and an indirect table read per sine. The legacy performance choice is pinned here, and runtime on the new schedule is unmeasured. |
| `tests/passes/range/test_demand.py::test_a_gather_that_repeats_entries_reads_a_sum_computed_once_per_entry` | 4 sines, 4 cosines and 4 adds. | 7 sines, 7 cosines and 7 adds. |
| `tests/passes/range/test_demand.py::test_an_elementwise_value_narrows_through_a_table_at_a_twentieth_of_its_entries[30-100]` | 100 sines. | 30 sines using the narrowed schedule. Its runtime is unmeasured. |
| `tests/passes/range/test_demand.py::test_a_product_of_two_matrices_narrows_through_a_table_at_a_tenth_of_its_entries[410-65536]` | 65,536 multiplies. | 13,120 multiplies using selected dots. Runtime is unmeasured. |
| `tests/passes/range/test_demand.py::test_a_stored_copy_computes_only_the_entries_two_readers_use[concatenation]` | 6 sines. | 12 sines. |
| `tests/passes/range/test_demand.py::test_a_stored_copy_computes_only_the_entries_two_readers_use[gather]` | 6 sines. | 16 sines. |
| `tests/passes/range/test_demand.py::test_a_stored_copy_computes_only_the_entries_two_readers_use[slice]` | 6 sines. | 15 sines. |
| `tests/passes/range/test_demand.py::test_a_stored_copy_computes_only_the_entries_two_readers_use[stack]` | 6 sines. | 12 sines. |
| `tests/passes/range/test_fusion.py::test_agreement_through_shared_gather_computes_only_selected_entries` | 0 private elements and 1 loop. | 12 private floats and 4 loops. |
| `tests/passes/range/test_fusion.py::test_folded_matmul_seeds_keep_their_logical_layout[5]` | 0 private floats and 0 final divisions or remainders. | 40- and 30-float buffers, 2 division sites and 2 remainder sites. |
| `tests/passes/range/test_fusion.py::test_folded_matmul_seeds_keep_their_logical_layout[None]` | 0 private floats and 0 final divisions or remainders. | 8- and 6-float buffers, 1 division site and 1 remainder site. |
| `tests/passes/range/test_fusion.py::test_non_elementwise_readers_split_transpose_index_divisions[matmul]` | 0 divisions and 0 remainders in lowered Program IR. | 1 integer division and 1 integer remainder in lowered Program IR. |
| `tests/passes/range/test_fusion.py::test_non_elementwise_readers_split_transpose_index_divisions[reduce]` | 0 divisions and 0 remainders in lowered Program IR. | 1 integer division and 1 integer remainder in lowered Program IR. |
| `tests/passes/range/test_fusion.py::test_seed_contraction_applies_the_activation_before_storing` | 8 floats in the active seed intermediate and no 12-entry intermediate. | 12 floats in the corresponding per-stage intermediate. |
| `tests/passes/range/test_fusion.py::test_shared_producer_merges_only_agreeing_consumer_loops[same]` | 0 private elements and 1 loop. | 16 private floats and 8 loop sites, including inner loops. |
| `tests/passes/range/test_in_place.py::test_batched_integer_indices_remain_provable` | 0 full carry copies in each of 6 steps. | One 8-float private carry and 2 full copies per step, 96 extra float writes total. |
| `tests/passes/range/test_in_place.py::test_disjoint_later_read` | 0 full carry copies in each of 3 steps. | One 8-float private carry and 2 full copies per step, 48 extra float writes total. |
| `tests/passes/range/test_in_place.py::test_disjointness_keeps_steps_separate` | 0 full carry copies in each of 6 steps. | Two 3-float private carries and 3 full copies per step, 54 extra float writes total. |
| `tests/passes/range/test_in_place.py::test_large_integer_index_constants_remain_exact` | Result `[2, 2, 2]` with 0 full copies in the step. | Result `[2, 2, 2]` with two 3-float private carries and 3 full copies in the step. |
| `tests/passes/range/test_in_place.py::test_same_runtime_index` | 0 private floats in the update step. | One private float written and read each trip. The carry still updates in place. |
| `tests/passes/range/test_kkt_assembly.py::test_kkt_assembly_is_one_loop` | 1 loop and 0 private floats. | 5 loop sites and 0 private floats. The NumPy check passes. |
| `tests/passes/range/test_nest.py::test_empty_extent_emits_no_store[shapes0-<lambda>]` | 0 loops, 0 store sites. | 2 loops and 1 store site under a zero-trip outer loop. |
| `tests/passes/range/test_nest.py::test_empty_extent_emits_no_store[shapes1-<lambda>]` | 0 loops, 0 store sites. | 2 loops and 1 store site under a zero-trip outer loop. |
| `tests/passes/range/test_nest.py::test_empty_extent_emits_no_store[shapes2-<lambda>]` | 0 loops, 0 store sites. | 2 loops and 1 store site. The outer loop runs twice and the inner loop runs zero times. |
| `tests/passes/range/test_nest.py::test_empty_extent_emits_no_store[shapes3-<lambda>]` | 0 loops, 0 store sites. | 3 loops and 1 store site under a zero-trip outer loop. |
| `tests/passes/range/test_reduce.py::test_reverse_broadcast_evaluates_only_the_known_support` | 79 sines and 79 cosines. | 1,600 sines and 1,600 cosines. |
| `tests/passes/range/test_schedule_lowering.py::test_strided_product_keeps_automatic_scalarization_and_constant_folding` | 0 inner loop sites, 0 private floats and 0 floating multiplies. | 5 inner loop sites and an 800-float transpose buffer. Floating multiplies are still folded. |
| `tests/passes/range/test_sparse_plans.py::test_sparse_mapped_stage_expands_small_default_product[128]` | 0 inner loop sites and 0 private floats in the stage at order 128. | 1 inner loop for the pointwise consumer and a 128-float per-stage buffer. Total scratch, including the parent map, falls from 3,328 to 1,152 floats. |
| `tests/passes/range/test_sparse_products.py::test_sparse_product_matches_scipy_in_declared_layout[block-coordinates-rectangular]` | Private shapes `(6,)`. | Private shapes `(20,)` and `(6,)`. SciPy agreement passes. |
| `tests/passes/range/test_sparse_products.py::test_sparse_product_matches_scipy_in_declared_layout[block-csc-rectangular]` | Private shapes `(6,)`. | Private shapes `(20,)` and `(6,)`. SciPy agreement passes. |
| `tests/passes/range/test_sparse_products.py::test_sparse_product_matches_scipy_in_declared_layout[scalar-coordinates-rectangular]` | Private shapes `(6,)`. | Private shapes `(20,)` and `(6,)`. SciPy agreement passes. |
| `tests/passes/range/test_sparse_products.py::test_sparse_product_matches_scipy_in_declared_layout[scalar-csc-rectangular]` | Private shapes `(6,)`. | Private shapes `(20,)` and `(6,)`. SciPy agreement passes. |
| `tests/passes/range/test_sparse_products.py::test_sparse_product_matches_scipy_in_declared_layout[scalar-csr-rectangular]` | Private shapes `(6,)`. | Private shapes `(20,)` and `(6,)`. SciPy agreement passes. |
| `tests/passes/test_fold_reorders.py::test_a_short_copy_into_a_large_buffer_takes_no_memory_of_its_size` | 51,203 bytes peak in a standalone tracemalloc repeat. | 30,041,100 bytes peak in the same repeat. The final pytest run also exceeds 30 MB. |
| `tests/passes/test_fuse_ranges.py::test_an_entry_that_depends_on_no_stage_does_not_keep_the_stages_whole` | 0 private floats and 0 exponentials. | 4 private floats and 0 exponentials. |
| `tests/passes/test_fuse_ranges.py::test_chained_mapped_stages_share_their_scalar_values` | 0 private floats. | 14 private floats. |
| `tests/passes/test_fuse_ranges.py::test_discarded_callee_outputs_do_not_materialize_reused_scratch` | 0 private floats and 0 exponentials. | 2 private floats and 12 exponentials over the six trips. |
| `tests/passes/test_fuse_ranges.py::test_shared_consumers_schedule_expensive_scalar_once` | 12 sines and 0 private floats. | 12 sines and one private float. The work count holds and the no-buffer bound fails. |
| `tests/passes/test_fuse_ranges.py::test_shifted_ranges_align_through_input_offsets` | 0 private floats. | Two private buffers of 12 and 14 floats. |
| `tests/passes/test_fuse_ranges.py::test_sparse_hessian_lower_triangle_has_only_surviving_stage_stores[22-3]` | 0 private floats and 3 store sites. | Private buffers of 1 and 44 floats and 6 store sites. |
| `tests/passes/test_fuse_ranges.py::test_sparse_hessian_lower_triangle_has_only_surviving_stage_stores[2-8]` | 0 private floats and 8 store sites. | Private buffers of 1 and 44 floats and 7 store sites. |
| `tests/passes/test_fuse_ranges.py::test_transpose_gather_discards_unused_scalar_outputs[31]` | 0 private floats and 0 exponentials. | 4 private floats and 0 exponentials. |
| `tests/passes/test_fuse_ranges.py::test_transpose_gather_discards_unused_scalar_outputs[4]` | 0 private floats and 0 exponentials. | 4 private floats and 0 exponentials. |
| `tests/passes/test_fuse_ranges.py::test_two_block_gathers_upstream_of_map_still_fuse` | 0 private floats and 1 loop. | 16 private floats and 5 loop sites. |
| `tests/passes/test_hoist_reciprocals.py::test_compiled_reciprocal_policy[True-True]` | 0 divisions in the mapped loop. All 6 ordinary values and both extreme cases agree bit for bit. | 2 division sites in the mapped loop, 6 divisions at runtime and 2 of 6 ordinary values differ by one ULP. |
| `tests/passes/test_pack_masks.py::test_cleared_bits_are_structural_zeros_for_nonfinite_and_negative_values[1]` | 7 NaNs in 315 entries, with 0 mismatches. | 117 NaNs in 315 entries and 110 mismatches at each tested width. |
| `tests/passes/test_pack_masks.py::test_cleared_bits_are_structural_zeros_for_nonfinite_and_negative_values[2]` | 7 NaNs in 315 entries, with 0 mismatches. | 117 NaNs in 315 entries and 110 mismatches at each tested width. |
| `tests/passes/test_pack_masks.py::test_cleared_bits_are_structural_zeros_for_nonfinite_and_negative_values[4]` | 7 NaNs in 315 entries, with 0 mismatches. | 117 NaNs in 315 entries and 110 mismatches at each tested width. |
| `tests/passes/test_pack_masks.py::test_cleared_bits_are_structural_zeros_for_nonfinite_and_negative_values[8]` | 7 NaNs in 315 entries, with 0 mismatches. | 117 NaNs in 315 entries and 110 mismatches at each tested width. |
| `tests/passes/test_pack_masks.py::test_cleared_bits_are_structural_zeros_for_nonfinite_and_negative_values[scalar]` | 7 NaNs in 315 entries, with 0 mismatches. | 117 NaNs in 315 entries and 110 mismatches at each tested width. |
| `tests/passes/test_pack_masks.py::test_masks_with_the_same_lane_bits_share_one_bit_vector` | 2 shared bit-vector declarations and 0 duplicate declarations. | 0 bit-vector declarations because neither mask is packed. |
| `tests/passes/test_pack_masks.py::test_scalar_rendering_matches_numpy` | 4 bit-select sites and 84 constant table bytes. | 0 bit-select sites and 5,056 constant table bytes. |
| `tests/passes/test_pack_masks.py::test_small_tables_are_packed_and_match_numpy[1-no_tail]` | 2 bit-select sites and 70 table bytes. | 0 bit-select sites and 4,496 table bytes. |
| `tests/passes/test_pack_masks.py::test_small_tables_are_packed_and_match_numpy[1-tail_only]` | 2 bit-select sites and 14 table bytes. | 0 bit-select sites and 576 table bytes. |
| `tests/passes/test_pack_masks.py::test_small_tables_are_packed_and_match_numpy[4-no_tail]` | 2 bit-select sites and 70 table bytes. | 0 bit-select sites and 4,496 table bytes. |
| `tests/passes/test_pack_masks.py::test_small_tables_are_packed_and_match_numpy[4-tail_only]` | 2 bit-select sites and 14 table bytes. | 0 bit-select sites and 576 table bytes. |
| `tests/passes/test_pack_masks.py::test_split_loop_matches_numpy_at_every_lane_width[1]` | 4 bit-select sites and 84 table bytes. | 0 bit-select sites and 5,056 table bytes. |
| `tests/passes/test_pack_masks.py::test_split_loop_matches_numpy_at_every_lane_width[2]` | 4 bit-select sites and 84 table bytes. | 0 bit-select sites and 5,056 table bytes. |
| `tests/passes/test_pack_masks.py::test_split_loop_matches_numpy_at_every_lane_width[4]` | 4 bit-select sites and 84 table bytes. | 0 bit-select sites and 5,056 table bytes. |
| `tests/passes/test_pack_masks.py::test_split_loop_matches_numpy_at_every_lane_width[8]` | 4 bit-select sites and 84 table bytes. | 0 bit-select sites and 5,056 table bytes. |
| `tests/passes/test_program.py::test_hoist_recognizes_generated_pure_callees_in_nested_maps` | 1 sine. | 3 sines, one per outer trip. |
| `tests/passes/test_scalarize.py::test_forward_over_reverse_folds_constant_seeds_and_matches_analytic_hessian` | 0 private floats with either seed source. 297 symbolic arithmetic nodes and 153 baked arithmetic nodes. | One packed private float with either seed source. The arithmetic counts remain 297 and 153. |
| `tests/passes/test_scalarize.py::test_reductions_keep_left_to_right_order_and_handle_empty_inputs` | 0 final loops. | 1 final loop over 4 terms in the dot output. The explicitly hinted sum still expands. |
| `tests/passes/test_scalarize.py::test_small_nested_maps_expand_inside_a_stage` | 0 loop sites, 0 private floats and 0 sibling multiplies. | 1 loop, 2 private floats and 6 discarded-output multiplies. |

### Short reproductions

The nonfinite mask cases reduce to this function. The legacy compiler returns zeros off the diagonal. Range IR returns NaNs there.

```python
import numpy as np
import scaly as sc

@sc.function(sc.arg('x', 2))
def f(x):
    return (sc.const(np.eye(2)) * x).block()

print(f(np.array([np.nan, np.inf])))
```

The short-copy regression reduces to concatenating `small(x)`, where `small` explicitly takes a two-vector and returns its sine, with a million-vector argument. Call lowering first with `fold_reorders=False`, then measure `tracemalloc.get_traced_memory()[1]` around a second lowering with the default settings. The test runs exactly these two calls.

For the Hessian assembly bounds, map `sin(z[0]) + z[0]*z[1] + z[1]**3` over eleven two-element stages. Add a quadratic objective over the first 2 or 22 coordinates and request the lower triangle of the weighted Lagrangian Hessian. The private buffers and store counts come from the final main procedure before generating C.

For the staged seed contraction, take two mapped stages with three seed directions of four entries each, zero the middle direction, and compute the directional derivative of `w @ sin(w @ x)` times `cos(x)`. Compare the private stores inside the mapped body. The legacy compact intermediate stores two active four-entry directions. The Range IR intermediate stores twelve entries.

## Outside part A

- `tests/codegen/jit_warm_start.py:21` still imports the deleted `scaly.passes.lowering`.
- `tests/codegen/test_bit_select.py:30` and `tests/codegen/test_carried_ranges.py:72` still pass `vector_width` to `optimize_program`.
- The deleted and renamed node IDs need the cutover's baseline refresh. Part A's edits contain tests only.
