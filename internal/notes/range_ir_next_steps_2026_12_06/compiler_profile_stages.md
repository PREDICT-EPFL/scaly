# Compiler stage timings

Times are wall seconds / CPU seconds. Counts beside pass times are instrumented calls. The two time columns use exclusive pass times, so nested template work is attributed to the pass that did it. Totals include their children. The JSON also keeps inclusive times. A dash indicates that no call ran.

Generation covers lowering and rendering, including the header for object builds. It excludes graph construction, file writes and C compilation. C compilation includes CPU time in the driver and its child processes. It ends at the object file for the Maros–Mészáros and Hessian builds, and at the shared library for the just-in-time builds.

Verification shares divide verification time by generation time. The Program pass subtotal excludes verification in both modes. The Range subtotal sums exclusive pass times. The default subtotal includes Program pipeline dispatch and excludes its first verifier. The default lowering subtotal includes normalization. The default fold-reorders row is nested inside the scalarize Program pass.

A Range template is a cached procedure graph, including any instantiated support variants. Embedded graphs are cached control-region graphs. The default template count is the number of base procedures before Program optimization. Its support and in-place variants are reported separately. Reorder variants count extra procedures created before pruning.

## Build summary

| Workload | Lowering | Generation s | C compilation s | C bytes | Workspace bytes | Procedures | Templates | Support variants | In-place variants | Reorder variants | Embedded graphs | Range verification wall / CPU | Program verification wall / CPU |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CVXQP1_M solve | default | 141.583944 / 141.560688 | 2.278559 / 2.274134 | 4,002,595 | 7,724,096 | 31 | 29 | 2 | 14 | 0 | — | — | 0.04% / 0.04% |
| CVXQP1_M solve | range | 104.343961 / 104.321408 | 3.699945 / 3.695500 | 4,848,916 | 3,215,680 | 12 | 12 | 2 | — | 0 | 18 | 0.22% / 0.22% | 0.06% / 0.06% |
| YAO solve | default | 40.410700 / 40.403469 | 3.512769 / 3.507965 | 1,141,672 | 5,643,968 | 34 | 32 | 2 | 22 | 0 | — | — | 0.26% / 0.26% |
| YAO solve | range | 31.214635 / 31.208014 | 5.932877 / 5.927463 | 1,227,671 | 4,841,536 | 13 | 13 | 2 | — | 0 | 20 | 0.73% / 0.73% | 0.48% / 0.48% |
| Multistage N=15 sparse | default | 4.399827 / 4.399239 | 2.491902 / 2.488962 | 504,262 | 229,120 | 50 | 77 | 2 | 19 | 0 | — | — | 1.87% / 1.87% |
| Multistage N=15 sparse | range | 6.731487 / 6.730537 | 6.359399 / 6.356222 | 653,488 | 148,416 | 17 | 37 | 2 | — | 0 | 34 | 4.87% / 4.87% | 1.73% / 1.73% |
| Multistage N=15 dense | default | 5.101098 / 5.100407 | 2.596131 / 2.593725 | 484,599 | 263,936 | 38 | 67 | 2 | 8 | 0 | — | — | 1.48% / 1.48% |
| Multistage N=15 dense | range | 5.925462 / 5.924687 | 5.636954 / 5.631802 | 587,276 | 180,736 | 16 | 36 | 2 | — | 0 | 25 | 5.30% / 5.30% | 1.72% / 1.72% |
| Multistage N=40 sparse | default | 4.759247 / 4.758570 | 2.236195 / 2.233599 | 515,129 | 597,440 | 50 | 77 | 2 | 19 | 0 | — | — | 1.64% / 1.64% |
| Multistage N=40 sparse | range | 6.551601 / 6.550648 | 3.861411 / 3.858588 | 651,816 | 417,536 | 17 | 37 | 2 | — | 0 | 34 | 5.74% / 5.74% | 1.83% / 1.83% |
| Multistage N=40 dense | default | 4.793038 / 4.792402 | 2.448345 / 2.445985 | 492,815 | 1,121,024 | 38 | 67 | 2 | 8 | 0 | — | — | 1.62% / 1.62% |
| Multistage N=40 dense | range | 5.920283 / 5.919468 | 3.571283 / 3.568631 | 590,319 | 681,280 | 16 | 36 | 2 | — | 0 | 25 | 5.93% / 5.93% | 1.71% / 1.70% |
| Unbumpercars C=8 Hessian | default | 1.186314 / 1.186141 | 1.492833 / 1.490609 | 257,573 | 281,088 | 10 | 8 | 1 | 0 | 0 | — | — | 3.32% / 3.32% |
| Unbumpercars C=8 Hessian | range | 1.980057 / 1.979792 | 3.136635 / 3.134121 | 438,788 | 198,912 | 2 | 2 | 0 | — | 0 | 7 | 3.77% / 3.77% | 1.91% / 1.91% |
| Chain M=9 Hessian | default | 16.653528 / 16.650577 | 6.632088 / 6.628870 | 902,504 | 0 | 3 | 12 | 7 | 0 | 0 | — | — | 0.81% / 0.81% |
| Chain M=9 Hessian | range | 78.614617 / 78.603409 | 134.721410 / 134.697949 | 3,645,299 | 1,249,920 | 1 | 8 | 2 | — | 0 | 6 | 2.24% / 2.24% | 1.09% / 1.09% |
| Race cars N=200 Hessian | default | 0.744001 / 0.743883 | 0.219712 / 0.217700 | 88,688 | 0 | 3 | 4 | 2 | 0 | 0 | — | — | 3.22% / 3.22% |
| Race cars N=200 Hessian | range | 0.879092 / 0.878993 | 0.260742 / 0.259655 | 116,074 | 134,528 | 1 | 1 | 0 | — | 0 | 4 | 3.28% / 3.28% | 2.86% / 2.86% |
| NP-MPC N=200 Hessian | default | 1.069903 / 1.069757 | 0.495442 / 0.493102 | 211,165 | 302,400 | 3 | 3 | 0 | 0 | 0 | — | — | 0.75% / 0.75% |
| NP-MPC N=200 Hessian | range | 0.615293 / 0.615211 | 0.387192 / 0.385167 | 70,898 | 57,600 | 1 | 1 | 0 | — | 0 | 2 | 2.43% / 2.43% | 1.41% / 1.41% |
| Dense Cholesky n=16 | default | 0.060449 / 0.060445 | 0.064915 / 0.062534 | 8,369 | 0 | 5 | 5 | 0 | 1 | 0 | — | — | 2.59% / 2.58% |
| Dense Cholesky n=16 | range | 0.132568 / 0.132538 | 0.132450 / 0.130304 | 18,990 | 0 | 2 | 2 | 0 | — | 0 | 2 | 7.00% / 6.99% | 4.42% / 4.42% |
| Dense Cholesky n=64 | default | 0.228490 / 0.228431 | 0.065224 / 0.063112 | 9,680 | 32,768 | 5 | 5 | 0 | 1 | 0 | — | — | 0.71% / 0.71% |
| Dense Cholesky n=64 | range | 0.038281 / 0.038278 | 0.064336 / 0.062169 | 6,603 | 0 | 2 | 2 | 0 | — | 0 | 2 | 8.19% / 8.16% | 2.63% / 2.62% |
| Sparse LDL n=240 | default | 0.902647 / 0.902526 | 0.095526 / 0.093446 | 88,035 | 0 | 7 | 7 | 0 | 10 | 0 | — | — | 0.39% / 0.39% |
| Sparse LDL n=240 | range | 0.395268 / 0.395220 | 0.082187 / 0.080089 | 83,953 | 0 | 2 | 2 | 0 | — | 0 | 5 | 1.44% / 1.44% | 0.42% / 0.42% |

## CVXQP1_M solve

- default used gcc-13 (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0. Status ok. [Raw timing JSON](../../../benchmarks/results/monday-2026-12-06/compiler-profile/raw/CVXQP1_M-default/timing.json)
- range used gcc-13 (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0. Status ok. [Raw timing JSON](../../../benchmarks/results/monday-2026-12-06/compiler-profile/raw/CVXQP1_M-range/timing.json)

| Stage | Default wall / CPU s | Calls | Range wall / CPU s | Calls |
| --- | ---: | ---: | ---: | ---: |
| build_expr | 0.379568 / 0.379508 | — | 0.735607 / 0.394157 | — |
| **generation** | 141.583944 / 141.560688 | — | 104.343961 / 104.321408 | — |
| **lower_total** | 141.376501 / 141.353491 | 1 | 104.089771 / 104.067251 | 1 |
| lower_before_program | 139.145337 / 139.122648 | — | — | — |
| normalize | 100.763881 / 100.746774 | 59 | 99.522204 / 99.502643 | 29 |
| rangeify | — | — | 1.990477 / 1.987847 | 12 |
| inline_stores | — | — | 0.320770 / 0.320688 | 12 |
| scalarize | — | — | 0.102969 / 0.102956 | 12 |
| schedule | — | — | 0.266314 / 0.266269 | 12 |
| bufferize | — | — | 1.298349 / 1.298169 | 12 |
| verify_range.after_rangeify | — | — | 0.063996 / 0.063968 | 12 |
| verify_range.after_inline_stores | — | — | 0.059374 / 0.059355 | 12 |
| verify_range.after_scalarize | — | — | 0.054218 / 0.054171 | 12 |
| verify_range.after_schedule | — | — | 0.054151 / 0.054128 | 12 |
| **verify_range.total** | — | — | 0.231738 / 0.231622 | 48 |
| fold_reorders | — | — | 0.011559 / 0.011557 | 1 |
| post_fold_cleanup | — | — | 0.011004 / 0.011002 | 1 |
| lower_other | 38.381456 / 38.375874 | — | 0.018832 / 0.019004 | — |
| program.total | 2.170523 / 2.170209 | 1 | 0.248979 / 0.248937 | 6 |
| verify_program.before_passes | 0.033029 / 0.033026 | 1 | 0.032778 / 0.032769 | 1 |
| program.hoist_invariant | 0.033253 / 0.033250 | 1 | — | — |
| program.scalarize | 1.426266 / 1.426058 | 1 | — | — |
| program.fold_reorders | 0.004457 / 0.004453 | 1 | — | — |
| program.hoist_scalar_invariant | 0.032764 / 0.032761 | 1 | — | — |
| program.fold_tiles | 0.030148 / 0.030135 | 1 | — | — |
| program.fuse_ranges | 0.000495 / 0.000494 | 1 | — | — |
| program.prune_procedures | 0.004364 / 0.004363 | 1 | 0.004677 / 0.004675 | 1 |
| program.fold_arith | 0.206364 / 0.206333 | 1 | — | — |
| program.pack_masks | 0.004790 / 0.004788 | 1 | 0.010326 / 0.010325 | 1 |
| program.unroll_unit_loops | 0.029407 / 0.029404 | 1 | — | — |
| program.fold_arith_after_unroll | 0.093191 / 0.093185 | 1 | — | — |
| program.hoist_reciprocals | — | — | — | — |
| program.prepare_scalar | 0.062122 / 0.062117 | 1 | 0.090658 / 0.090641 | 1 |
| program.widen_ranges | 0.105643 / 0.105614 | 1 | — | — |
| program.pack_workspace | 0.104679 / 0.104664 | 1 | 0.111661 / 0.111645 | 1 |
| program.name_products | 0.028065 / 0.028049 | 1 | 0.028166 / 0.028163 | 1 |
| program.coalesce_stores | 0.003847 / 0.003845 | 1 | 0.003491 / 0.003489 | 1 |
| verify_program.after_passes | 0.027611 / 0.027608 | 1 | 0.033799 / 0.033787 | 1 |
| **verify_program.total** | 0.060640 / 0.060634 | 2 | 0.066576 / 0.066556 | 2 |
| render_c | 0.202414 / 0.202163 | 1 | 0.248860 / 0.248836 | 1 |
| render_header | 0.003273 / 0.003271 | 1 | 0.003492 / 0.003477 | 1 |
| generation_other | 0.001756 / 0.001763 | — | 0.001838 / 0.001845 | — |
| **cc** | 2.278559 / 2.274134 | — | 3.699945 / 3.695500 | — |

## YAO solve

- default used gcc-13 (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0. Status ok. [Raw timing JSON](../../../benchmarks/results/monday-2026-12-06/compiler-profile/raw/YAO-default/timing.json)
- range used gcc-13 (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0. Status ok. [Raw timing JSON](../../../benchmarks/results/monday-2026-12-06/compiler-profile/raw/YAO-range/timing.json)

| Stage | Default wall / CPU s | Calls | Range wall / CPU s | Calls |
| --- | ---: | ---: | ---: | ---: |
| build_expr | 0.268941 / 0.268897 | — | 0.270001 / 0.269971 | — |
| **generation** | 40.410700 / 40.403469 | — | 31.214635 / 31.208014 | — |
| **lower_total** | 40.157949 / 40.150756 | 1 | 30.965521 / 30.958919 | 1 |
| lower_before_program | 35.843758 / 35.837631 | — | — | — |
| normalize | 29.313315 / 29.308390 | 76 | 25.448389 / 25.442727 | 32 |
| rangeify | — | — | 2.143139 / 2.142800 | 13 |
| inline_stores | — | — | 0.271717 / 0.271657 | 13 |
| scalarize | — | — | 0.618559 / 0.618511 | 13 |
| schedule | — | — | 0.420410 / 0.420352 | 13 |
| bufferize | — | — | 1.209828 / 1.209539 | 13 |
| verify_range.after_rangeify | — | — | 0.042092 / 0.041937 | 13 |
| verify_range.after_inline_stores | — | — | 0.034562 / 0.034538 | 13 |
| verify_range.after_scalarize | — | — | 0.076248 / 0.076227 | 13 |
| verify_range.after_schedule | — | — | 0.075171 / 0.075150 | 13 |
| **verify_range.total** | — | — | 0.228073 / 0.227852 | 52 |
| fold_reorders | — | — | 0.012124 / 0.012121 | 1 |
| post_fold_cleanup | — | — | 0.025545 / 0.025523 | 1 |
| lower_other | 6.530443 / 6.529241 | — | 0.023680 / 0.023868 | — |
| program.total | 4.207871 / 4.206822 | 1 | 0.415058 / 0.414991 | 6 |
| verify_program.before_passes | 0.037599 / 0.037595 | 1 | 0.076630 / 0.076625 | 1 |
| program.hoist_invariant | 0.039628 / 0.039609 | 1 | — | — |
| program.scalarize | 3.006532 / 3.006077 | 1 | — | — |
| program.fold_reorders | 0.005700 / 0.005697 | 1 | — | — |
| program.hoist_scalar_invariant | 0.087440 / 0.087425 | 1 | — | — |
| program.fold_tiles | 0.018063 / 0.018060 | 1 | — | — |
| program.fuse_ranges | 0.000788 / 0.000787 | 1 | — | — |
| program.prune_procedures | 0.010172 / 0.009945 | 1 | 0.010147 / 0.010145 | 1 |
| program.fold_arith | 0.277381 / 0.277341 | 1 | — | — |
| program.pack_masks | 0.004370 / 0.004368 | 1 | 0.000354 / 0.000353 | 1 |
| program.unroll_unit_loops | 0.031920 / 0.031917 | 1 | — | — |
| program.fold_arith_after_unroll | 0.183033 / 0.183012 | 1 | — | — |
| program.hoist_reciprocals | — | — | — | — |
| program.prepare_scalar | 0.159114 / 0.159105 | 1 | 0.165249 / 0.165230 | 1 |
| program.widen_ranges | 0.169655 / 0.169636 | 1 | — | — |
| program.pack_workspace | 0.128804 / 0.128772 | 1 | 0.158162 / 0.158134 | 1 |
| program.name_products | 0.063066 / 0.063051 | 1 | 0.059250 / 0.059235 | 1 |
| program.coalesce_stores | 0.021479 / 0.021263 | 1 | 0.021896 / 0.021893 | 1 |
| verify_program.after_passes | 0.068722 / 0.068707 | 1 | 0.072369 / 0.072353 | 1 |
| **verify_program.total** | 0.106320 / 0.106303 | 2 | 0.148999 / 0.148979 | 2 |
| render_c | 0.248441 / 0.248399 | 1 | 0.244702 / 0.244679 | 1 |
| render_header | 0.002733 / 0.002731 | 1 | 0.002778 / 0.002776 | 1 |
| generation_other | 0.001578 / 0.001583 | — | 0.001634 / 0.001640 | — |
| **cc** | 3.512769 / 3.507965 | — | 5.932877 / 5.927463 | — |

## Multistage N=15 sparse

- default used gcc-13 (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0. Status ok. [Raw timing JSON](../../../benchmarks/results/monday-2026-12-06/compiler-profile/raw/multistage-15-sparse-default/timing.json)
- range used gcc-13 (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0. Status ok. [Raw timing JSON](../../../benchmarks/results/monday-2026-12-06/compiler-profile/raw/multistage-15-sparse-range/timing.json)

| Stage | Default wall / CPU s | Calls | Range wall / CPU s | Calls |
| --- | ---: | ---: | ---: | ---: |
| build_expr | 1.235974 / 1.147665 | — | 1.100230 / 1.100035 | — |
| **generation** | 4.399827 / 4.399239 | — | 6.731487 / 6.730537 | — |
| **lower_total** | 4.233304 / 4.232733 | 1 | 6.527315 / 6.526404 | 1 |
| lower_before_program | 2.948397 / 2.948026 | — | — | — |
| normalize | 2.372273 / 2.371745 | 130 | 1.663059 / 1.662674 | 77 |
| rangeify | — | — | 0.740965 / 0.740887 | 37 |
| inline_stores | — | — | 0.370315 / 0.370218 | 37 |
| scalarize | — | — | 1.021335 / 1.021331 | 37 |
| schedule | — | — | 0.867322 / 0.867213 | 17 |
| bufferize | — | — | 0.875364 / 0.875211 | 17 |
| verify_range.after_rangeify | — | — | 0.070526 / 0.070478 | 37 |
| verify_range.after_inline_stores | — | — | 0.062566 / 0.062521 | 37 |
| verify_range.after_scalarize | — | — | 0.105205 / 0.105137 | 37 |
| verify_range.after_schedule | — | — | 0.089792 / 0.089754 | 17 |
| **verify_range.total** | — | — | 0.328088 / 0.327891 | 128 |
| fold_reorders | — | — | 0.011447 / 0.011444 | 1 |
| post_fold_cleanup | — | — | 0.021484 / 0.021481 | 1 |
| lower_other | 0.576124 / 0.576282 | — | 0.025469 / 0.025683 | — |
| program.total | 1.202576 / 1.202383 | 1 | 0.485776 / 0.485702 | 6 |
| verify_program.before_passes | 0.046214 / 0.046209 | 1 | 0.058428 / 0.058423 | 1 |
| program.hoist_invariant | 0.043093 / 0.043075 | 1 | — | — |
| program.scalarize | 0.377536 / 0.377487 | 1 | — | — |
| program.fold_reorders | 0.004518 / 0.004514 | 1 | — | — |
| program.hoist_scalar_invariant | 0.055401 / 0.055385 | 1 | — | — |
| program.fold_tiles | 0.017423 / 0.017421 | 1 | — | — |
| program.fuse_ranges | 0.007589 / 0.007587 | 1 | — | — |
| program.prune_procedures | 0.005670 / 0.005668 | 1 | 0.009008 / 0.009006 | 1 |
| program.fold_arith | 0.172702 / 0.172670 | 1 | — | — |
| program.pack_masks | 0.004809 / 0.004807 | 1 | 0.016368 / 0.016356 | 1 |
| program.unroll_unit_loops | 0.029191 / 0.029188 | 1 | — | — |
| program.fold_arith_after_unroll | 0.100263 / 0.100247 | 1 | — | — |
| program.hoist_reciprocals | — | — | — | — |
| program.prepare_scalar | 0.091236 / 0.091219 | 1 | 0.231378 / 0.231347 | 1 |
| program.widen_ranges | 0.130876 / 0.130842 | 1 | — | — |
| program.pack_workspace | 0.117874 / 0.117867 | 1 | 0.171159 / 0.171149 | 1 |
| program.name_products | 0.036544 / 0.036532 | 1 | 0.050535 / 0.050518 | 1 |
| program.coalesce_stores | 0.006209 / 0.006207 | 1 | 0.007327 / 0.007325 | 1 |
| verify_program.after_passes | 0.036117 / 0.036114 | 1 | 0.058264 / 0.058247 | 1 |
| **verify_program.total** | 0.082330 / 0.082323 | 2 | 0.116692 / 0.116670 | 2 |
| render_c | 0.164532 / 0.164511 | 1 | 0.202157 / 0.202114 | 1 |
| generation_other | 0.001991 / 0.001995 | — | 0.002015 / 0.002018 | — |
| **cc** | 2.491902 / 2.488962 | — | 6.359399 / 6.356222 | — |

## Multistage N=15 dense

- default used gcc-13 (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0. Status ok. [Raw timing JSON](../../../benchmarks/results/monday-2026-12-06/compiler-profile/raw/multistage-15-dense-default/timing.json)
- range used gcc-13 (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0. Status ok. [Raw timing JSON](../../../benchmarks/results/monday-2026-12-06/compiler-profile/raw/multistage-15-dense-range/timing.json)

| Stage | Default wall / CPU s | Calls | Range wall / CPU s | Calls |
| --- | ---: | ---: | ---: | ---: |
| build_expr | 1.061571 / 1.061385 | — | 1.053333 / 1.053156 | — |
| **generation** | 5.101098 / 5.100407 | — | 5.925462 / 5.924687 | — |
| **lower_total** | 4.937177 / 4.936507 | 1 | 5.747375 / 5.746617 | 1 |
| lower_before_program | 2.906202 / 2.905832 | — | — | — |
| normalize | 2.341698 / 2.341210 | 108 | 1.654873 / 1.654524 | 67 |
| rangeify | — | — | 0.619191 / 0.619127 | 36 |
| inline_stores | — | — | 0.317725 / 0.317629 | 36 |
| scalarize | — | — | 0.823338 / 0.823405 | 36 |
| schedule | — | — | 0.796683 / 0.796618 | 16 |
| bufferize | — | — | 0.707973 / 0.707861 | 16 |
| verify_range.after_rangeify | — | — | 0.068823 / 0.068759 | 36 |
| verify_range.after_inline_stores | — | — | 0.058942 / 0.058899 | 36 |
| verify_range.after_scalarize | — | — | 0.092289 / 0.092213 | 36 |
| verify_range.after_schedule | — | — | 0.094100 / 0.094046 | 16 |
| **verify_range.total** | — | — | 0.314154 / 0.313916 | 124 |
| fold_reorders | — | — | 0.011752 / 0.011749 | 1 |
| post_fold_cleanup | — | — | 0.017558 / 0.017555 | 1 |
| lower_other | 0.564504 / 0.564622 | — | 0.022157 / 0.022345 | — |
| program.total | 1.955258 / 1.954965 | 1 | 0.359780 / 0.359705 | 6 |
| verify_program.before_passes | 0.038908 / 0.038904 | 1 | 0.051391 / 0.051386 | 1 |
| program.hoist_invariant | 0.040131 / 0.040128 | 1 | — | — |
| program.scalarize | 1.082985 / 1.082812 | 1 | — | — |
| program.fold_reorders | 0.004493 / 0.004490 | 1 | — | — |
| program.hoist_scalar_invariant | 0.059280 / 0.059265 | 1 | — | — |
| program.fold_tiles | 0.016773 / 0.016770 | 1 | — | — |
| program.fuse_ranges | 0.006275 / 0.006273 | 1 | — | — |
| program.prune_procedures | 0.006729 / 0.006727 | 1 | 0.007466 / 0.007464 | 1 |
| program.fold_arith | 0.190954 / 0.190934 | 1 | — | — |
| program.pack_masks | 0.004878 / 0.004876 | 1 | 0.014137 / 0.014135 | 1 |
| program.unroll_unit_loops | 0.029105 / 0.029102 | 1 | — | — |
| program.fold_arith_after_unroll | 0.101448 / 0.101416 | 1 | — | — |
| program.hoist_reciprocals | — | — | — | — |
| program.prepare_scalar | 0.094894 / 0.094880 | 1 | 0.149586 / 0.149554 | 1 |
| program.widen_ranges | 0.128670 / 0.128643 | 1 | — | — |
| program.pack_workspace | 0.143849 / 0.143831 | 1 | 0.138690 / 0.138657 | 1 |
| program.name_products | 0.036689 / 0.036685 | 1 | 0.044583 / 0.044579 | 1 |
| program.coalesce_stores | 0.006385 / 0.006383 | 1 | 0.005318 / 0.005316 | 1 |
| verify_program.after_passes | 0.036809 / 0.036806 | 1 | 0.050801 / 0.050796 | 1 |
| **verify_program.total** | 0.075717 / 0.075710 | 2 | 0.102192 / 0.102182 | 2 |
| render_c | 0.162035 / 0.162010 | 1 | 0.176153 / 0.176134 | 1 |
| generation_other | 0.001886 / 0.001889 | — | 0.001933 / 0.001937 | — |
| **cc** | 2.596131 / 2.593725 | — | 5.636954 / 5.631802 | — |

## Multistage N=40 sparse

- default used gcc-13 (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0. Status ok. [Raw timing JSON](../../../benchmarks/results/monday-2026-12-06/compiler-profile/raw/multistage-40-sparse-default/timing.json)
- range used gcc-13 (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0. Status ok. [Raw timing JSON](../../../benchmarks/results/monday-2026-12-06/compiler-profile/raw/multistage-40-sparse-range/timing.json)

| Stage | Default wall / CPU s | Calls | Range wall / CPU s | Calls |
| --- | ---: | ---: | ---: | ---: |
| build_expr | 1.103064 / 1.102901 | — | 1.111746 / 1.111599 | — |
| **generation** | 4.759247 / 4.758570 | — | 6.551601 / 6.550648 | — |
| **lower_total** | 4.590838 / 4.590201 | 1 | 6.351274 / 6.350351 | 1 |
| lower_before_program | 2.950372 / 2.949973 | — | — | — |
| normalize | 2.367481 / 2.366908 | 130 | 1.653351 / 1.652966 | 77 |
| rangeify | — | — | 0.738469 / 0.738414 | 37 |
| inline_stores | — | — | 0.334100 / 0.333991 | 37 |
| scalarize | — | — | 0.962954 / 0.962946 | 37 |
| schedule | — | — | 0.893249 / 0.893151 | 17 |
| bufferize | — | — | 0.800551 / 0.800395 | 17 |
| verify_range.after_rangeify | — | — | 0.070359 / 0.070306 | 37 |
| verify_range.after_inline_stores | — | — | 0.062551 / 0.062507 | 37 |
| verify_range.after_scalarize | — | — | 0.113681 / 0.113609 | 37 |
| verify_range.after_schedule | — | — | 0.129526 / 0.129473 | 17 |
| **verify_range.total** | — | — | 0.376117 / 0.375894 | 128 |
| fold_reorders | — | — | 0.011471 / 0.011468 | 1 |
| post_fold_cleanup | — | — | 0.020433 / 0.020431 | 1 |
| lower_other | 0.582891 / 0.583065 | — | 0.024264 / 0.024483 | — |
| program.total | 1.562276 / 1.562052 | 1 | 0.416537 / 0.416463 | 6 |
| verify_program.before_passes | 0.040900 / 0.040889 | 1 | 0.065940 / 0.065926 | 1 |
| program.hoist_invariant | 0.041723 / 0.041712 | 1 | — | — |
| program.scalarize | 0.700629 / 0.700521 | 1 | — | — |
| program.fold_reorders | 0.004765 / 0.004761 | 1 | — | — |
| program.hoist_scalar_invariant | 0.057709 / 0.057695 | 1 | — | — |
| program.fold_tiles | 0.017618 / 0.017615 | 1 | — | — |
| program.fuse_ranges | 0.007656 / 0.007654 | 1 | — | — |
| program.prune_procedures | 0.005898 / 0.005897 | 1 | 0.008728 / 0.008726 | 1 |
| program.fold_arith | 0.202014 / 0.201991 | 1 | — | — |
| program.pack_masks | 0.004923 / 0.004921 | 1 | 0.016595 / 0.016593 | 1 |
| program.unroll_unit_loops | 0.029580 / 0.029578 | 1 | — | — |
| program.fold_arith_after_unroll | 0.103822 / 0.103806 | 1 | — | — |
| program.hoist_reciprocals | — | — | — | — |
| program.prepare_scalar | 0.095657 / 0.095636 | 1 | 0.163670 / 0.163651 | 1 |
| program.widen_ranges | 0.128116 / 0.128100 | 1 | — | — |
| program.pack_workspace | 0.116695 / 0.116674 | 1 | 0.170668 / 0.170636 | 1 |
| program.name_products | 0.036776 / 0.036772 | 1 | 0.048061 / 0.048057 | 1 |
| program.coalesce_stores | 0.007043 / 0.007041 | 1 | 0.008814 / 0.008800 | 1 |
| verify_program.after_passes | 0.037290 / 0.037287 | 1 | 0.053838 / 0.053823 | 1 |
| **verify_program.total** | 0.078190 / 0.078176 | 2 | 0.119778 / 0.119749 | 2 |
| render_c | 0.166411 / 0.166367 | 1 | 0.198310 / 0.198276 | 1 |
| generation_other | 0.001998 / 0.002002 | — | 0.002017 / 0.002020 | — |
| **cc** | 2.236195 / 2.233599 | — | 3.861411 / 3.858588 | — |

## Multistage N=40 dense

- default used gcc-13 (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0. Status ok. [Raw timing JSON](../../../benchmarks/results/monday-2026-12-06/compiler-profile/raw/multistage-40-dense-default/timing.json)
- range used gcc-13 (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0. Status ok. [Raw timing JSON](../../../benchmarks/results/monday-2026-12-06/compiler-profile/raw/multistage-40-dense-range/timing.json)

| Stage | Default wall / CPU s | Calls | Range wall / CPU s | Calls |
| --- | ---: | ---: | ---: | ---: |
| build_expr | 1.062515 / 1.062309 | — | 1.058005 / 1.057881 | — |
| **generation** | 4.793038 / 4.792402 | — | 5.920283 / 5.919468 | — |
| **lower_total** | 4.621746 / 4.621135 | 1 | 5.744285 / 5.743502 | 1 |
| lower_before_program | 2.939309 / 2.938953 | — | — | — |
| normalize | 2.367286 / 2.366771 | 108 | 1.652036 / 1.651692 | 67 |
| rangeify | — | — | 0.652786 / 0.652712 | 36 |
| inline_stores | — | — | 0.328963 / 0.328839 | 36 |
| scalarize | — | — | 0.773515 / 0.773550 | 36 |
| schedule | — | — | 0.800061 / 0.800004 | 16 |
| bufferize | — | — | 0.679189 / 0.679060 | 16 |
| verify_range.after_rangeify | — | — | 0.068066 / 0.068007 | 36 |
| verify_range.after_inline_stores | — | — | 0.059370 / 0.059314 | 36 |
| verify_range.after_scalarize | — | — | 0.091613 / 0.091558 | 36 |
| verify_range.after_schedule | — | — | 0.132191 / 0.132153 | 16 |
| **verify_range.total** | — | — | 0.351240 / 0.351032 | 124 |
| fold_reorders | — | — | 0.011849 / 0.011846 | 1 |
| post_fold_cleanup | — | — | 0.017564 / 0.017557 | 1 |
| lower_other | 0.572023 / 0.572182 | — | 0.021948 / 0.022142 | — |
| program.total | 1.604942 / 1.604703 | 1 | 0.354185 / 0.354142 | 6 |
| verify_program.before_passes | 0.039493 / 0.039481 | 1 | 0.050183 / 0.050165 | 1 |
| program.hoist_invariant | 0.042776 / 0.042764 | 1 | — | — |
| program.scalarize | 0.759353 / 0.759206 | 1 | — | — |
| program.fold_reorders | 0.004339 / 0.004335 | 1 | — | — |
| program.hoist_scalar_invariant | 0.054799 / 0.054795 | 1 | — | — |
| program.fold_tiles | 0.016246 / 0.016244 | 1 | — | — |
| program.fuse_ranges | 0.006170 / 0.006168 | 1 | — | — |
| program.prune_procedures | 0.005856 / 0.005855 | 1 | 0.007527 / 0.007526 | 1 |
| program.fold_arith | 0.196647 / 0.196637 | 1 | — | — |
| program.pack_masks | 0.004782 / 0.004781 | 1 | 0.013974 / 0.013972 | 1 |
| program.unroll_unit_loops | 0.028898 / 0.028895 | 1 | — | — |
| program.fold_arith_after_unroll | 0.103014 / 0.102989 | 1 | — | — |
| program.hoist_reciprocals | — | — | — | — |
| program.prepare_scalar | 0.096583 / 0.096567 | 1 | 0.148489 / 0.148470 | 1 |
| program.widen_ranges | 0.127088 / 0.127072 | 1 | — | — |
| program.pack_workspace | 0.112728 / 0.112721 | 1 | 0.138141 / 0.138126 | 1 |
| program.name_products | 0.037774 / 0.037770 | 1 | 0.041160 / 0.041156 | 1 |
| program.coalesce_stores | 0.006360 / 0.006358 | 1 | 0.004895 / 0.004894 | 1 |
| verify_program.after_passes | 0.038002 / 0.037998 | 1 | 0.050764 / 0.050760 | 1 |
| **verify_program.total** | 0.077495 / 0.077479 | 2 | 0.100948 / 0.100925 | 2 |
| render_c | 0.169402 / 0.169373 | 1 | 0.174091 / 0.174056 | 1 |
| generation_other | 0.001890 / 0.001894 | — | 0.001908 / 0.001911 | — |
| **cc** | 2.448345 / 2.445985 | — | 3.571283 / 3.568631 | — |

## Unbumpercars C=8 Hessian

- default used Ubuntu clang version 20.1.8 (++20250804090239+87f0227cb601-1~exp1~20250804210352.139). Status ok. [Raw timing JSON](../../../benchmarks/results/monday-2026-12-06/compiler-profile/raw/unbumpercars-8-default/timing.json)
- range used Ubuntu clang version 20.1.8 (++20250804090239+87f0227cb601-1~exp1~20250804210352.139). Status ok. [Raw timing JSON](../../../benchmarks/results/monday-2026-12-06/compiler-profile/raw/unbumpercars-8-range/timing.json)

| Stage | Default wall / CPU s | Calls | Range wall / CPU s | Calls |
| --- | ---: | ---: | ---: | ---: |
| build_expr | 0.578619 / 0.578546 | — | 0.581767 / 0.581699 | — |
| **generation** | 1.186314 / 1.186141 | — | 1.980057 / 1.979792 | — |
| **lower_total** | 1.031223 / 1.031064 | 1 | 1.731687 / 1.731466 | 1 |
| lower_before_program | 0.298119 / 0.298090 | — | — | — |
| normalize | 0.037986 / 0.037963 | 9 | 0.039184 / 0.039160 | 9 |
| rangeify | — | — | 0.540399 / 0.540338 | 2 |
| inline_stores | — | — | 0.221446 / 0.221414 | 2 |
| scalarize | — | — | 0.060742 / 0.060736 | 2 |
| schedule | — | — | 0.162931 / 0.162921 | 2 |
| bufferize | — | — | 0.406619 / 0.406567 | 2 |
| verify_range.after_rangeify | — | — | 0.020437 / 0.020433 | 2 |
| verify_range.after_inline_stores | — | — | 0.018359 / 0.018345 | 2 |
| verify_range.after_scalarize | — | — | 0.019055 / 0.019052 | 2 |
| verify_range.after_schedule | — | — | 0.016838 / 0.016824 | 2 |
| **verify_range.total** | — | — | 0.074689 / 0.074654 | 8 |
| fold_reorders | — | — | 0.007827 / 0.007825 | 1 |
| post_fold_cleanup | — | — | 0.005842 / 0.005841 | 1 |
| lower_other | 0.260133 / 0.260127 | — | 0.006163 / 0.006211 | — |
| program.total | 0.693771 / 0.693647 | 1 | 0.167938 / 0.167896 | 6 |
| verify_program.before_passes | 0.024361 / 0.024358 | 1 | 0.018859 / 0.018856 | 1 |
| program.hoist_invariant | 0.072394 / 0.072389 | 1 | — | — |
| program.scalarize | 0.102470 / 0.102459 | 1 | — | — |
| program.fold_reorders | 0.000988 / 0.000984 | 1 | — | — |
| program.hoist_scalar_invariant | 0.026231 / 0.026220 | 1 | — | — |
| program.fold_tiles | 0.003942 / 0.003941 | 1 | — | — |
| program.fuse_ranges | 0.039434 / 0.039422 | 1 | — | — |
| program.prune_procedures | 0.002088 / 0.002087 | 1 | 0.002698 / 0.002697 | 1 |
| program.fold_arith | 0.065099 / 0.065083 | 1 | — | — |
| program.pack_masks | 0.001012 / 0.001011 | 1 | 0.005690 / 0.005688 | 1 |
| program.unroll_unit_loops | 0.002975 / 0.002973 | 1 | — | — |
| program.fold_arith_after_unroll | 0.052948 / 0.052945 | 1 | — | — |
| program.hoist_reciprocals | — | — | — | — |
| program.prepare_scalar | 0.043381 / 0.043378 | 1 | 0.070326 / 0.070322 | 1 |
| program.widen_ranges | 0.228639 / 0.228592 | 1 | — | — |
| program.pack_workspace | 0.037524 / 0.037521 | 1 | 0.071640 / 0.071626 | 1 |
| program.name_products | 0.013086 / 0.013068 | 1 | 0.016012 / 0.016001 | 1 |
| program.coalesce_stores | 0.001293 / 0.001292 | 1 | 0.001572 / 0.001562 | 1 |
| verify_program.after_passes | 0.014971 / 0.014969 | 1 | 0.019048 / 0.019045 | 1 |
| **verify_program.total** | 0.039332 / 0.039327 | 2 | 0.037906 / 0.037902 | 2 |
| render_c | 0.152499 / 0.152482 | 1 | 0.245733 / 0.245686 | 1 |
| render_header | 0.001445 / 0.001444 | 1 | 0.001460 / 0.001458 | 1 |
| generation_other | 0.001147 / 0.001151 | — | 0.001178 / 0.001182 | — |
| **cc** | 1.492833 / 1.490609 | — | 3.136635 / 3.134121 | — |

## Chain M=9 Hessian

- default used Ubuntu clang version 20.1.8 (++20250804090239+87f0227cb601-1~exp1~20250804210352.139). Status ok. [Raw timing JSON](../../../benchmarks/results/monday-2026-12-06/compiler-profile/raw/chain-9-default/timing.json)
- range used Ubuntu clang version 20.1.8 (++20250804090239+87f0227cb601-1~exp1~20250804210352.139). Status ok. [Raw timing JSON](../../../benchmarks/results/monday-2026-12-06/compiler-profile/raw/chain-9-range/timing.json)

| Stage | Default wall / CPU s | Calls | Range wall / CPU s | Calls |
| --- | ---: | ---: | ---: | ---: |
| build_expr | 2.849372 / 2.848948 | — | 2.866948 / 2.866506 | — |
| **generation** | 16.653528 / 16.650577 | — | 78.614617 / 78.603409 | — |
| **lower_total** | 15.378840 / 15.376280 | 1 | 75.065088 / 75.054396 | 1 |
| lower_before_program | 1.215677 / 1.215485 | — | — | — |
| normalize | 0.033219 / 0.033173 | 19 | 0.024574 / 0.024538 | 13 |
| rangeify | — | — | 6.853691 / 6.852571 | 8 |
| inline_stores | — | — | 5.633497 / 5.632732 | 8 |
| scalarize | — | — | 30.735606 / 30.731649 | 8 |
| schedule | — | — | 17.924347 / 17.921597 | 1 |
| bufferize | — | — | 8.321227 / 8.320012 | 1 |
| verify_range.after_rangeify | — | — | 0.281257 / 0.281204 | 8 |
| verify_range.after_inline_stores | — | — | 0.320011 / 0.319945 | 8 |
| verify_range.after_scalarize | — | — | 0.513297 / 0.513212 | 8 |
| verify_range.after_schedule | — | — | 0.643440 / 0.643342 | 1 |
| **verify_range.total** | — | — | 1.758006 / 1.757702 | 25 |
| fold_reorders | — | — | 0.171009 / 0.170971 | 1 |
| post_fold_cleanup | — | — | 0.175641 / 0.175623 | 1 |
| lower_other | 1.182459 / 1.182312 | — | 0.150464 / 0.150503 | — |
| program.total | 14.027839 / 14.025506 | 1 | 2.457559 / 2.457153 | 6 |
| verify_program.before_passes | 0.029052 / 0.029049 | 1 | 0.427633 / 0.427576 | 1 |
| program.hoist_invariant | 0.084297 / 0.084270 | 1 | — | — |
| program.scalarize | 5.786991 / 5.786100 | 1 | — | — |
| program.fold_reorders | 0.000900 / 0.000897 | 1 | — | — |
| program.hoist_scalar_invariant | 0.832444 / 0.832317 | 1 | — | — |
| program.fold_tiles | 0.052943 / 0.052937 | 1 | — | — |
| program.fuse_ranges | 4.973057 / 4.972348 | 1 | — | — |
| program.prune_procedures | 0.023235 / 0.023232 | 1 | 0.083107 / 0.083075 | 1 |
| program.fold_arith | 0.335692 / 0.335630 | 1 | — | — |
| program.pack_masks | 0.000046 / 0.000045 | 1 | 0.163110 / 0.163089 | 1 |
| program.unroll_unit_loops | 0.000864 / 0.000863 | 1 | — | — |
| program.fold_arith_after_unroll | 0.333497 / 0.333428 | 1 | — | — |
| program.hoist_reciprocals | — | — | — | — |
| program.prepare_scalar | 0.355175 / 0.355143 | 1 | 1.012555 / 1.012388 | 1 |
| program.widen_ranges | 0.903436 / 0.903236 | 1 | — | — |
| program.pack_workspace | 0.191222 / 0.190997 | 1 | 0.791180 / 0.791063 | 1 |
| program.name_products | 0.103304 / 0.103297 | 1 | 0.389056 / 0.388990 | 1 |
| program.coalesce_stores | 0.003130 / 0.003128 | 1 | 0.018551 / 0.018548 | 1 |
| verify_program.after_passes | 0.106272 / 0.106239 | 1 | 0.431834 / 0.431770 | 1 |
| **verify_program.total** | 0.135323 / 0.135288 | 2 | 0.859467 / 0.859346 | 2 |
| render_c | 1.263002 / 1.262608 | 1 | 3.539451 / 3.538933 | 1 |
| render_header | 0.010886 / 0.010882 | 1 | 0.009202 / 0.009198 | 1 |
| generation_other | 0.000800 / 0.000807 | — | 0.000876 / 0.000882 | — |
| **cc** | 6.632088 / 6.628870 | — | 134.721410 / 134.697949 | — |

## Race cars N=200 Hessian

- default used Ubuntu clang version 20.1.8 (++20250804090239+87f0227cb601-1~exp1~20250804210352.139). Status ok. [Raw timing JSON](../../../benchmarks/results/monday-2026-12-06/compiler-profile/raw/race_cars-200-default/timing.json)
- range used Ubuntu clang version 20.1.8 (++20250804090239+87f0227cb601-1~exp1~20250804210352.139). Status ok. [Raw timing JSON](../../../benchmarks/results/monday-2026-12-06/compiler-profile/raw/race_cars-200-range/timing.json)

| Stage | Default wall / CPU s | Calls | Range wall / CPU s | Calls |
| --- | ---: | ---: | ---: | ---: |
| build_expr | 0.309457 / 0.309419 | — | 0.316666 / 0.316607 | — |
| **generation** | 0.744001 / 0.743883 | — | 0.879092 / 0.878993 | — |
| **lower_total** | 0.695532 / 0.695427 | 1 | 0.833451 / 0.833354 | 1 |
| lower_before_program | 0.237254 / 0.237213 | — | — | — |
| normalize | 0.023929 / 0.023914 | 6 | 0.013966 / 0.013938 | 5 |
| rangeify | — | — | 0.260871 / 0.260851 | 1 |
| inline_stores | — | — | 0.092164 / 0.092158 | 1 |
| scalarize | — | — | 0.053048 / 0.053035 | 1 |
| schedule | — | — | 0.084819 / 0.084794 | 1 |
| bufferize | — | — | 0.139163 / 0.139155 | 1 |
| verify_range.after_rangeify | — | — | 0.008032 / 0.008030 | 1 |
| verify_range.after_inline_stores | — | — | 0.007154 / 0.007153 | 1 |
| verify_range.after_scalarize | — | — | 0.006691 / 0.006689 | 1 |
| verify_range.after_schedule | — | — | 0.006994 / 0.006992 | 1 |
| **verify_range.total** | — | — | 0.028871 / 0.028863 | 4 |
| fold_reorders | — | — | 0.005016 / 0.005014 | 1 |
| post_fold_cleanup | — | — | 0.003961 / 0.003960 | 1 |
| lower_other | 0.213324 / 0.213299 | — | 0.003352 / 0.003388 | — |
| program.total | 0.434355 / 0.434295 | 1 | 0.123086 / 0.123069 | 6 |
| verify_program.before_passes | 0.015690 / 0.015688 | 1 | 0.012690 / 0.012688 | 1 |
| program.hoist_invariant | 0.048352 / 0.048337 | 1 | — | — |
| program.scalarize | 0.079443 / 0.079434 | 1 | — | — |
| program.fold_reorders | 0.000362 / 0.000359 | 1 | — | — |
| program.hoist_scalar_invariant | 0.010083 / 0.010081 | 1 | — | — |
| program.fold_tiles | 0.003041 / 0.003026 | 1 | — | — |
| program.fuse_ranges | 0.144132 / 0.144113 | 1 | — | — |
| program.prune_procedures | 0.001446 / 0.001444 | 1 | 0.002054 / 0.002052 | 1 |
| program.fold_arith | 0.027487 / 0.027483 | 1 | — | — |
| program.pack_masks | 0.002842 / 0.002840 | 1 | 0.004651 / 0.004649 | 1 |
| program.unroll_unit_loops | 0.000400 / 0.000399 | 1 | — | — |
| program.fold_arith_after_unroll | 0.027124 / 0.027121 | 1 | — | — |
| program.hoist_reciprocals | — | — | — | — |
| program.prepare_scalar | 0.027483 / 0.027480 | 1 | 0.045977 / 0.045973 | 1 |
| program.widen_ranges | 0.030995 / 0.030992 | 1 | — | — |
| program.pack_workspace | 0.015695 / 0.015693 | 1 | 0.042481 / 0.042477 | 1 |
| program.name_products | 0.014228 / 0.014225 | 1 | 0.026199 / 0.026195 | 1 |
| program.coalesce_stores | 0.000539 / 0.000537 | 1 | 0.001725 / 0.001723 | 1 |
| verify_program.after_passes | 0.008233 / 0.008231 | 1 | 0.012443 / 0.012441 | 1 |
| **verify_program.total** | 0.023923 / 0.023919 | 2 | 0.025133 / 0.025129 | 2 |
| render_c | 0.046895 / 0.046879 | 1 | 0.044018 / 0.044013 | 1 |
| render_header | 0.001114 / 0.001112 | 1 | 0.001175 / 0.001173 | 1 |
| generation_other | 0.000461 / 0.000465 | — | 0.000447 / 0.000452 | — |
| **cc** | 0.219712 / 0.217700 | — | 0.260742 / 0.259655 | — |

## NP-MPC N=200 Hessian

- default used Ubuntu clang version 20.1.8 (++20250804090239+87f0227cb601-1~exp1~20250804210352.139). Status ok. [Raw timing JSON](../../../benchmarks/results/monday-2026-12-06/compiler-profile/raw/npmpc-200-default/timing.json)
- range used Ubuntu clang version 20.1.8 (++20250804090239+87f0227cb601-1~exp1~20250804210352.139). Status ok. [Raw timing JSON](../../../benchmarks/results/monday-2026-12-06/compiler-profile/raw/npmpc-200-range/timing.json)

| Stage | Default wall / CPU s | Calls | Range wall / CPU s | Calls |
| --- | ---: | ---: | ---: | ---: |
| build_expr | 0.291138 / 0.291104 | — | 0.290944 / 0.290898 | — |
| **generation** | 1.069903 / 1.069757 | — | 0.615293 / 0.615211 | — |
| **lower_total** | 1.027793 / 1.027650 | 1 | 0.589037 / 0.588957 | 1 |
| lower_before_program | 0.134554 / 0.134541 | — | — | — |
| normalize | 0.007273 / 0.007264 | 3 | 0.007343 / 0.007333 | 3 |
| rangeify | — | — | 0.295340 / 0.295309 | 1 |
| inline_stores | — | — | 0.106214 / 0.106194 | 1 |
| scalarize | — | — | 0.011845 / 0.011843 | 1 |
| schedule | — | — | 0.056040 / 0.056029 | 1 |
| bufferize | — | — | 0.054009 / 0.053995 | 1 |
| verify_range.after_rangeify | — | — | 0.003893 / 0.003892 | 1 |
| verify_range.after_inline_stores | — | — | 0.003802 / 0.003800 | 1 |
| verify_range.after_scalarize | — | — | 0.003459 / 0.003457 | 1 |
| verify_range.after_schedule | — | — | 0.003790 / 0.003788 | 1 |
| **verify_range.total** | — | — | 0.014944 / 0.014938 | 4 |
| fold_reorders | — | — | 0.001851 / 0.001849 | 1 |
| post_fold_cleanup | — | — | 0.001273 / 0.001272 | 1 |
| lower_other | 0.127281 / 0.127277 | — | 0.001364 / 0.001394 | — |
| program.total | 0.885189 / 0.885068 | 1 | 0.030141 / 0.030131 | 6 |
| verify_program.before_passes | 0.004209 / 0.004207 | 1 | 0.004377 / 0.004376 | 1 |
| program.hoist_invariant | 0.011702 / 0.011700 | 1 | — | — |
| program.scalarize | 0.712799 / 0.712695 | 1 | — | — |
| program.fold_reorders | 0.000705 / 0.000702 | 1 | — | — |
| program.hoist_scalar_invariant | 0.007423 / 0.007422 | 1 | — | — |
| program.fold_tiles | 0.003212 / 0.003210 | 1 | — | — |
| program.fuse_ranges | 0.004312 / 0.004310 | 1 | — | — |
| program.prune_procedures | 0.000554 / 0.000553 | 1 | 0.000600 / 0.000598 | 1 |
| program.fold_arith | 0.029102 / 0.029099 | 1 | — | — |
| program.pack_masks | 0.001409 / 0.001408 | 1 | 0.001401 / 0.001400 | 1 |
| program.unroll_unit_loops | 0.002478 / 0.002476 | 1 | — | — |
| program.fold_arith_after_unroll | 0.023960 / 0.023957 | 1 | — | — |
| program.hoist_reciprocals | — | — | — | — |
| program.prepare_scalar | 0.009227 / 0.009225 | 1 | 0.011633 / 0.011631 | 1 |
| program.widen_ranges | 0.062035 / 0.062023 | 1 | — | — |
| program.pack_workspace | 0.012100 / 0.012098 | 1 | 0.012417 / 0.012415 | 1 |
| program.name_products | 0.003431 / 0.003430 | 1 | 0.003575 / 0.003574 | 1 |
| program.coalesce_stores | 0.000562 / 0.000561 | 1 | 0.000515 / 0.000514 | 1 |
| verify_program.after_passes | 0.003842 / 0.003833 | 1 | 0.004296 / 0.004294 | 1 |
| **verify_program.total** | 0.008051 / 0.008040 | 2 | 0.008673 / 0.008670 | 2 |
| render_c | 0.040755 / 0.040752 | 1 | 0.024890 / 0.024887 | 1 |
| render_header | 0.001046 / 0.001045 | 1 | 0.001079 / 0.001078 | 1 |
| generation_other | 0.000308 / 0.000311 | — | 0.000287 / 0.000290 | — |
| **cc** | 0.495442 / 0.493102 | — | 0.387192 / 0.385167 | — |

## Dense Cholesky n=16

- default used gcc-13 (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0. Status ok. [Raw timing JSON](../../../benchmarks/results/monday-2026-12-06/compiler-profile/raw/cholesky-16-default/timing.json)
- range used gcc-13 (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0. Status ok. [Raw timing JSON](../../../benchmarks/results/monday-2026-12-06/compiler-profile/raw/cholesky-16-range/timing.json)

| Stage | Default wall / CPU s | Calls | Range wall / CPU s | Calls |
| --- | ---: | ---: | ---: | ---: |
| build_expr | 0.010256 / 0.010255 | — | 0.010324 / 0.010322 | — |
| **generation** | 0.060449 / 0.060445 | — | 0.132568 / 0.132538 | — |
| **lower_total** | 0.058126 / 0.058122 | 1 | 0.126960 / 0.126929 | 1 |
| lower_before_program | 0.037011 / 0.037011 | — | — | — |
| normalize | 0.003968 / 0.003952 | 9 | 0.002309 / 0.002300 | 5 |
| rangeify | — | — | 0.011814 / 0.011816 | 2 |
| inline_stores | — | — | 0.001142 / 0.001140 | 2 |
| scalarize | — | — | 0.021495 / 0.021484 | 2 |
| schedule | — | — | 0.017696 / 0.017702 | 2 |
| bufferize | — | — | 0.033731 / 0.033711 | 2 |
| verify_range.after_rangeify | — | — | 0.000884 / 0.000882 | 2 |
| verify_range.after_inline_stores | — | — | 0.000769 / 0.000767 | 2 |
| verify_range.after_scalarize | — | — | 0.003890 / 0.003887 | 2 |
| verify_range.after_schedule | — | — | 0.003735 / 0.003732 | 2 |
| **verify_range.total** | — | — | 0.009278 / 0.009267 | 8 |
| fold_reorders | — | — | 0.000017 / 0.000015 | 1 |
| post_fold_cleanup | — | — | 0.001002 / 0.001001 | 1 |
| lower_other | 0.033043 / 0.033059 | — | 0.001319 / 0.001347 | — |
| program.total | 0.019552 / 0.019551 | 1 | 0.021302 / 0.021293 | 6 |
| verify_program.before_passes | 0.000969 / 0.000968 | 1 | 0.003353 / 0.003352 | 1 |
| program.hoist_invariant | 0.001014 / 0.001013 | 1 | — | — |
| program.scalarize | 0.003129 / 0.003129 | 1 | — | — |
| program.fold_reorders | 0.000020 / 0.000019 | 1 | — | — |
| program.hoist_scalar_invariant | 0.000989 / 0.000988 | 1 | — | — |
| program.fold_tiles | 0.000331 / 0.000329 | 1 | — | — |
| program.fuse_ranges | 0.000954 / 0.000953 | 1 | — | — |
| program.prune_procedures | 0.000138 / 0.000137 | 1 | 0.000444 / 0.000443 | 1 |
| program.fold_arith | 0.004292 / 0.004290 | 1 | — | — |
| program.pack_masks | 0.000032 / 0.000031 | 1 | 0.000042 / 0.000041 | 1 |
| program.unroll_unit_loops | 0.000899 / 0.000898 | 1 | — | — |
| program.fold_arith_after_unroll | 0.001675 / 0.001674 | 1 | — | — |
| program.hoist_reciprocals | — | — | — | — |
| program.prepare_scalar | 0.001405 / 0.001403 | 1 | 0.006495 / 0.006494 | 1 |
| program.widen_ranges | 0.001566 / 0.001565 | 1 | — | — |
| program.pack_workspace | 0.002313 / 0.002311 | 1 | 0.010125 / 0.010123 | 1 |
| program.name_products | 0.000585 / 0.000584 | 1 | 0.002427 / 0.002425 | 1 |
| program.coalesce_stores | 0.000125 / 0.000124 | 1 | 0.001769 / 0.001768 | 1 |
| verify_program.after_passes | 0.000594 / 0.000593 | 1 | 0.002502 / 0.002500 | 1 |
| **verify_program.total** | 0.001563 / 0.001561 | 2 | 0.005855 / 0.005852 | 2 |
| render_c | 0.002074 / 0.002072 | 1 | 0.005358 / 0.005357 | 1 |
| generation_other | 0.000249 / 0.000251 | — | 0.000250 / 0.000252 | — |
| **cc** | 0.064915 / 0.062534 | — | 0.132450 / 0.130304 | — |

## Dense Cholesky n=64

- default used gcc-13 (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0. Status ok. [Raw timing JSON](../../../benchmarks/results/monday-2026-12-06/compiler-profile/raw/cholesky-64-default/timing.json)
- range used gcc-13 (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0. Status ok. [Raw timing JSON](../../../benchmarks/results/monday-2026-12-06/compiler-profile/raw/cholesky-64-range/timing.json)

| Stage | Default wall / CPU s | Calls | Range wall / CPU s | Calls |
| --- | ---: | ---: | ---: | ---: |
| build_expr | 0.010855 / 0.010854 | — | 0.010834 / 0.010832 | — |
| **generation** | 0.228490 / 0.228431 | — | 0.038281 / 0.038278 | — |
| **lower_total** | 0.225825 / 0.225765 | 1 | 0.036599 / 0.036596 | 1 |
| lower_before_program | 0.158719 / 0.158678 | — | — | — |
| normalize | 0.003951 / 0.003924 | 9 | 0.002320 / 0.002311 | 5 |
| rangeify | — | — | 0.011904 / 0.011906 | 2 |
| inline_stores | — | — | 0.001226 / 0.001223 | 2 |
| scalarize | — | — | 0.001972 / 0.001970 | 2 |
| schedule | — | — | 0.004539 / 0.004546 | 2 |
| bufferize | — | — | 0.005706 / 0.005703 | 2 |
| verify_range.after_rangeify | — | — | 0.000904 / 0.000901 | 2 |
| verify_range.after_inline_stores | — | — | 0.000801 / 0.000798 | 2 |
| verify_range.after_scalarize | — | — | 0.000716 / 0.000714 | 2 |
| verify_range.after_schedule | — | — | 0.000713 / 0.000711 | 2 |
| **verify_range.total** | — | — | 0.003133 / 0.003124 | 8 |
| fold_reorders | — | — | 0.000015 / 0.000014 | 1 |
| post_fold_cleanup | — | — | 0.000145 / 0.000144 | 1 |
| lower_other | 0.154767 / 0.154753 | — | 0.000637 / 0.000663 | — |
| program.total | 0.065475 / 0.065458 | 1 | 0.003994 / 0.003988 | 6 |
| verify_program.before_passes | 0.001010 / 0.001009 | 1 | 0.000497 / 0.000496 | 1 |
| program.hoist_invariant | 0.001019 / 0.001017 | 1 | — | — |
| program.scalarize | 0.048338 / 0.048326 | 1 | — | — |
| program.fold_reorders | 0.000029 / 0.000025 | 1 | — | — |
| program.hoist_scalar_invariant | 0.001001 / 0.001000 | 1 | — | — |
| program.fold_tiles | 0.000420 / 0.000419 | 1 | — | — |
| program.fuse_ranges | 0.000967 / 0.000966 | 1 | — | — |
| program.prune_procedures | 0.000136 / 0.000135 | 1 | 0.000064 / 0.000063 | 1 |
| program.fold_arith | 0.004385 / 0.004383 | 1 | — | — |
| program.pack_masks | 0.000025 / 0.000024 | 1 | 0.000023 / 0.000022 | 1 |
| program.unroll_unit_loops | 0.000939 / 0.000937 | 1 | — | — |
| program.fold_arith_after_unroll | 0.001730 / 0.001728 | 1 | — | — |
| program.hoist_reciprocals | — | — | — | — |
| program.prepare_scalar | 0.001403 / 0.001402 | 1 | 0.001588 / 0.001586 | 1 |
| program.widen_ranges | 0.001885 / 0.001884 | 1 | — | — |
| program.pack_workspace | 0.002379 / 0.002378 | 1 | 0.001537 / 0.001536 | 1 |
| program.name_products | 0.000594 / 0.000593 | 1 | 0.000702 / 0.000701 | 1 |
| program.coalesce_stores | 0.000132 / 0.000131 | 1 | 0.000080 / 0.000079 | 1 |
| verify_program.after_passes | 0.000621 / 0.000620 | 1 | 0.000509 / 0.000508 | 1 |
| **verify_program.total** | 0.001632 / 0.001629 | 2 | 0.001006 / 0.001004 | 2 |
| render_c | 0.002398 / 0.002396 | 1 | 0.001435 / 0.001433 | 1 |
| generation_other | 0.000267 / 0.000269 | — | 0.000247 / 0.000248 | — |
| **cc** | 0.065224 / 0.063112 | — | 0.064336 / 0.062169 | — |

## Sparse LDL n=240

- default used gcc-13 (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0. Status ok. [Raw timing JSON](../../../benchmarks/results/monday-2026-12-06/compiler-profile/raw/ldl-240-default/timing.json)
- range used gcc-13 (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0. Status ok. [Raw timing JSON](../../../benchmarks/results/monday-2026-12-06/compiler-profile/raw/ldl-240-range/timing.json)

| Stage | Default wall / CPU s | Calls | Range wall / CPU s | Calls |
| --- | ---: | ---: | ---: | ---: |
| build_expr | 0.057824 / 0.057811 | — | 0.057651 / 0.057626 | — |
| **generation** | 0.902647 / 0.902526 | — | 0.395268 / 0.395220 | — |
| **lower_total** | 0.896412 / 0.896290 | 1 | 0.390722 / 0.390674 | 1 |
| lower_before_program | 0.747116 / 0.747021 | — | — | — |
| normalize | 0.074523 / 0.074459 | 24 | 0.292729 / 0.292687 | 7 |
| rangeify | — | — | 0.039779 / 0.039782 | 2 |
| inline_stores | — | — | 0.002088 / 0.002086 | 2 |
| scalarize | — | — | 0.003379 / 0.003376 | 2 |
| schedule | — | — | 0.007736 / 0.007731 | 2 |
| bufferize | — | — | 0.030486 / 0.030481 | 2 |
| verify_range.after_rangeify | — | — | 0.001581 / 0.001579 | 2 |
| verify_range.after_inline_stores | — | — | 0.001404 / 0.001401 | 2 |
| verify_range.after_scalarize | — | — | 0.001357 / 0.001355 | 2 |
| verify_range.after_schedule | — | — | 0.001349 / 0.001346 | 2 |
| **verify_range.total** | — | — | 0.005691 / 0.005681 | 8 |
| fold_reorders | — | — | 0.000083 / 0.000081 | 1 |
| post_fold_cleanup | — | — | 0.000238 / 0.000237 | 1 |
| lower_other | 0.672593 / 0.672562 | — | 0.000744 / 0.000772 | — |
| program.total | 0.145749 / 0.145725 | 1 | 0.006090 / 0.006082 | 6 |
| verify_program.before_passes | 0.002575 / 0.002573 | 1 | 0.000859 / 0.000858 | 1 |
| program.hoist_invariant | 0.002912 / 0.002911 | 1 | — | — |
| program.scalarize | 0.113710 / 0.113690 | 1 | — | — |
| program.fold_reorders | 0.000109 / 0.000106 | 1 | — | — |
| program.hoist_scalar_invariant | 0.002900 / 0.002898 | 1 | — | — |
| program.fold_tiles | 0.001707 / 0.001705 | 1 | — | — |
| program.fuse_ranges | 0.000101 / 0.000100 | 1 | — | — |
| program.prune_procedures | 0.000234 / 0.000233 | 1 | 0.000104 / 0.000103 | 1 |
| program.fold_arith | 0.008275 / 0.008273 | 1 | — | — |
| program.pack_masks | 0.000045 / 0.000044 | 1 | 0.000031 / 0.000030 | 1 |
| program.unroll_unit_loops | 0.001731 / 0.001730 | 1 | — | — |
| program.fold_arith_after_unroll | 0.003252 / 0.003250 | 1 | — | — |
| program.hoist_reciprocals | — | — | — | — |
| program.prepare_scalar | 0.002084 / 0.002082 | 1 | 0.001996 / 0.001995 | 1 |
| program.widen_ranges | 0.003711 / 0.003709 | 1 | — | — |
| program.pack_workspace | 0.003848 / 0.003846 | 1 | 0.002774 / 0.002773 | 1 |
| program.name_products | 0.000821 / 0.000819 | 1 | 0.001049 / 0.001048 | 1 |
| program.coalesce_stores | 0.000207 / 0.000205 | 1 | 0.000135 / 0.000134 | 1 |
| verify_program.after_passes | 0.000972 / 0.000971 | 1 | 0.000820 / 0.000819 | 1 |
| **verify_program.total** | 0.003547 / 0.003544 | 2 | 0.001679 / 0.001677 | 2 |
| render_c | 0.005943 / 0.005941 | 1 | 0.004257 / 0.004255 | 1 |
| generation_other | 0.000292 / 0.000294 | — | 0.000289 / 0.000291 | — |
| **cc** | 0.095526 / 0.093446 | — | 0.082187 / 0.080089 | — |
