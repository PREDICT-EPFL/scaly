# Frozen compiler exit measurements

A time ratio is candidate divided by reference. The speedup is its reciprocal. Each cell has the same sample weights. Family scores first average over backends and quantities at a size, then give each size equal weight. The application score excludes standalone Cholesky kernels.

Flag sample median slowdowns above 5% when the paired 95% interval excludes one. Flag kernel text and working memory increases above 10% and host generation or cold compilation increases above 25%. Working memory is measured stack plus caller workspace. Persistent data is reported separately. Alternative backend and Devrush outputs use the study's original numerical reference checks. Same-backend compiler comparisons also require byte equality.

Fresh board batches pass a native validation run with zero timed calls. Native validation of the archived adapters uses the current harness with the P1 sample-load hook. The board comparisons use the existing P1 binaries and timings where matched.

Host generation covers graph construction and the first C render, excluding numerical preparation of frozen inputs. Each median uses three fresh processes in shuffled order. Cold kernel compilation uses independent Zig caches. Matched tuning runs are reused only when the loaded executable image, sample inputs, C source and header match.

## Pilots

| Contrast | Cell | Time ratio | Worst sample | Text B | Stack B | Workspace B | Persistent B | Generation ms | Cold compile ms | Flags | Checked batch |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| p3b-exit-e1 | tinympc_safety_filter/solve/scaly:20 | 0.35830 | 0.36217 (sample 2) | 8,676 → 5,556 | 3,640 → 1,576 | 0 → 0 | 2,832 → 2,832 | 97.7 → 109.2 | 175.3 → 137.9 | — | timed in p3b-exit-e1 |
| p3b-exit-e1 | oscillating_masses/solve/scaly_multistage:10 | 0.60339 | 0.60339 (sample 0) | 180,492 → 138,068 | 42,648 → 42,568 | 32,448 → 32,448 | 24,944 → 24,944 | 4,660.4 → 5,458.2 | 2,504.1 → 2,431.0 | — | timed in p3b-exit-e1 |
| p3b-exit-e1 | quadcopter_tracking/solve/scaly_multistage:10 | 0.60162 | 0.60883 (sample 1) | 144,032 → 134,448 | 35,048 → 37,712 | 168,768 → 168,768 | 113,328 → 113,328 | 9,140.4 → 11,010.9 | 1,919.0 → 2,049.0 | — | timed in p3b-exit-e1 |

| Family | Time ratio | Speedup |
| --- | --- | --- |
| oscillating_masses | 0.60339 | 1.65731 |
| quadcopter_tracking | 0.60162 | 1.66218 |
| tinympc_safety_filter | 0.35830 | 2.79095 |

Equal-family speedup on the checked cells is 1.97369×.

3/3 checked comparisons, 840 timed blocks and 2 blocks with a disturbance flag. Cross-arm bytes match for 7/7 samples.

| Contrast | Cell | Sample | Ratio | 95% interval | Clean ratio | Disturbed blocks | Equal bytes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| p3b-exit-e1 | tinympc_safety_filter/solve/scaly:20 | 0 | 0.35449 | [0.35425, 0.35475] | 0.35449 | 0 | True |
| p3b-exit-e1 | tinympc_safety_filter/solve/scaly:20 | 1 | 0.35828 | [0.35821, 0.35869] | 0.35828 | 0 | True |
| p3b-exit-e1 | tinympc_safety_filter/solve/scaly:20 | 2 | 0.36217 | [0.36217, 0.36218] | 0.36217 | 0 | True |
| p3b-exit-e1 | oscillating_masses/solve/scaly_multistage:10 | 0 | 0.60339 | [0.60256, 0.60458] | 0.60357 | 2 | True |
| p3b-exit-e1 | quadcopter_tracking/solve/scaly_multistage:10 | 0 | 0.60109 | [0.59953, 0.60343] | 0.60109 | 0 | True |
| p3b-exit-e1 | quadcopter_tracking/solve/scaly_multistage:10 | 1 | 0.60883 | [0.60636, 0.60957] | 0.60883 | 0 | True |
| p3b-exit-e1 | quadcopter_tracking/solve/scaly_multistage:10 | 2 | 0.59502 | [0.59313, 0.59871] | 0.59502 | 0 | True |

## Direct backend comparisons

The Devrush comparisons use the archived P1 fixed-bounds TinyMPC and split interior-point solver entries. They use the same test problems and timing boundaries documented in the P1 study. The interior-point timings include each implementation's solve and its portion of the split setup.

The quadcopter sparse-to-sparse comparison against Devrush reuses the checked direct 60-pair schedule. Both arms match the archived loaded code, data and addresses as well as the frozen inputs.

| Contrast | Cell | Time ratio | Worst sample | Text B | Stack B | Workspace B | Persistent B | Generation ms | Cold compile ms | Flags | Checked batch |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| p3b-exit-e2-safety-devrush | tinympc_safety_filter/solve/scaly:20 | 0.34946 | 0.35608 (sample 0) | 25,628 → 5,556 | 11,888 → 1,576 | 17,088 → 0 | 2,832 → 2,832 | 201.9 → 109.2 | 458.2 → 137.9 | — | timed in p3b-exit-e2-safety-devrush |
| p3b-exit-e2-masses-devrush | oscillating_masses/solve/scaly_multistage:10 | 0.83678 | 0.83678 (sample 0) | 107,436 → 138,068 | 92,688 → 42,568 | 50,432 → 32,448 | 24,944 → 24,944 | 951.9 → 5,458.2 | 1,289.3 → 2,431.0 | text, generation, cold_kernel | timed in p3b-exit-e2-masses-devrush |
| p3b-exit-e2-quad-multistage-devrush | quadcopter_tracking/solve/scaly_multistage:10 | 1.04363 | 1.05461 (sample 1) | 80,704 → 134,448 | 117,840 → 37,712 | 190,464 → 168,768 | 113,328 → 113,328 | 773.5 → 11,010.9 | 821.0 → 2,049.0 | time, text, generation, cold_kernel | timed in p3b-exit-e2-quad-multistage-devrush |
| p3b-exit-e2-quad-sparse-devrush | quadcopter_tracking/solve/scaly_multistage:10 | 1.07265 | 1.07296 (sample 2) | 80,704 → 200,176 | 117,840 → 51,472 | 190,464 → 142,208 | 113,328 → 113,328 | 773.5 → 8,206.3 | 821.0 → 3,044.4 | time, text, generation, cold_kernel | reused from p1-parity-extra-final |
| p3b-exit-e2-quad-baseline-backends | quadcopter_tracking/solve/scaly_multistage:10 | 1.35139 | 1.35775 (sample 2) | 213,760 → 144,032 | 50,896 → 35,048 | 139,904 → 168,768 | 113,328 → 113,328 | 7,353.6 → 9,140.4 | 3,072.8 → 1,919.0 | time | timed in p3b-exit-e2-quad-baseline-backends |
| p3b-exit-e2-quad-frozen-backends | quadcopter_tracking/solve/scaly_multistage:10 | 0.95775 | 0.96696 (sample 1) | 200,176 → 134,448 | 51,472 → 37,712 | 142,208 → 168,768 | 113,328 → 113,328 | 8,206.3 → 11,010.9 | 3,044.4 → 2,049.0 | generation | timed in p3b-exit-e2-quad-frozen-backends |
| p3b-exit-e2-quad-baseline-sparse-frozen-multistage | quadcopter_tracking/solve/scaly_multistage:10 | 0.81891 | 0.82728 (sample 1) | 213,760 → 134,448 | 50,896 → 37,712 | 139,904 → 168,768 | 113,328 → 113,328 | 7,353.6 → 11,010.9 | 3,072.8 → 2,049.0 | generation | timed in p3b-exit-e2-quad-baseline-sparse-frozen-multistage |
| p3b-exit-e2-quad-baseline-sparse-frozen-sparse | quadcopter_tracking/solve/scaly_multistage:10 | 0.83727 | 0.84361 (sample 0) | 213,760 → 200,176 | 50,896 → 51,472 | 139,904 → 142,208 | 113,328 → 113,328 | 7,353.6 → 8,206.3 | 3,072.8 → 3,044.4 | — | timed in p3b-exit-e2-quad-baseline-sparse-frozen-sparse |

8/8 checked comparisons, 2,640 timed blocks and 9 blocks with a disturbance flag. Cross-arm bytes match for 3/22 samples.

| Contrast | Cell | Sample | Ratio | 95% interval | Clean ratio | Disturbed blocks | Equal bytes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| p3b-exit-e2-safety-devrush | tinympc_safety_filter/solve/scaly:20 | 0 | 0.35608 | [0.35550, 0.35645] | 0.35608 | 0 | False |
| p3b-exit-e2-safety-devrush | tinympc_safety_filter/solve/scaly:20 | 1 | 0.34779 | [0.34736, 0.34871] | 0.34779 | 0 | False |
| p3b-exit-e2-safety-devrush | tinympc_safety_filter/solve/scaly:20 | 2 | 0.34462 | [0.34401, 0.34485] | 0.34462 | 0 | False |
| p3b-exit-e2-masses-devrush | oscillating_masses/solve/scaly_multistage:10 | 0 | 0.83678 | [0.83487, 0.83927] | 0.83678 | 2 | False |
| p3b-exit-e2-quad-multistage-devrush | quadcopter_tracking/solve/scaly_multistage:10 | 0 | 1.03655 | [1.03337, 1.04188] | 1.03731 | 1 | False |
| p3b-exit-e2-quad-multistage-devrush | quadcopter_tracking/solve/scaly_multistage:10 | 1 | 1.05461 | [1.05202, 1.05792] | 1.05466 | 1 | False |
| p3b-exit-e2-quad-multistage-devrush | quadcopter_tracking/solve/scaly_multistage:10 | 2 | 1.03982 | [1.03596, 1.04375] | 1.03982 | 0 | False |
| p3b-exit-e2-quad-sparse-devrush | quadcopter_tracking/solve/scaly_multistage:10 | 0 | 1.07259 | [1.06900, 1.08134] | 1.07259 | 0 | False |
| p3b-exit-e2-quad-sparse-devrush | quadcopter_tracking/solve/scaly_multistage:10 | 1 | 1.07240 | [1.06503, 1.07674] | 1.07240 | 0 | False |
| p3b-exit-e2-quad-sparse-devrush | quadcopter_tracking/solve/scaly_multistage:10 | 2 | 1.07296 | [1.07057, 1.07866] | 1.07296 | 0 | False |
| p3b-exit-e2-quad-baseline-backends | quadcopter_tracking/solve/scaly_multistage:10 | 0 | 1.34836 | [1.34646, 1.35073] | 1.34839 | 1 | False |
| p3b-exit-e2-quad-baseline-backends | quadcopter_tracking/solve/scaly_multistage:10 | 1 | 1.34809 | [1.34634, 1.34939] | 1.34809 | 0 | False |
| p3b-exit-e2-quad-baseline-backends | quadcopter_tracking/solve/scaly_multistage:10 | 2 | 1.35775 | [1.35508, 1.36156] | 1.35775 | 0 | False |
| p3b-exit-e2-quad-frozen-backends | quadcopter_tracking/solve/scaly_multistage:10 | 0 | 0.95351 | [0.95031, 0.95570] | 0.95364 | 1 | False |
| p3b-exit-e2-quad-frozen-backends | quadcopter_tracking/solve/scaly_multistage:10 | 1 | 0.96696 | [0.96208, 0.96921] | 0.96696 | 0 | False |
| p3b-exit-e2-quad-frozen-backends | quadcopter_tracking/solve/scaly_multistage:10 | 2 | 0.95284 | [0.95113, 0.95525] | 0.95284 | 0 | False |
| p3b-exit-e2-quad-baseline-sparse-frozen-multistage | quadcopter_tracking/solve/scaly_multistage:10 | 0 | 0.81729 | [0.81344, 0.82137] | 0.81720 | 1 | False |
| p3b-exit-e2-quad-baseline-sparse-frozen-multistage | quadcopter_tracking/solve/scaly_multistage:10 | 1 | 0.82728 | [0.82596, 0.83258] | 0.82728 | 0 | False |
| p3b-exit-e2-quad-baseline-sparse-frozen-multistage | quadcopter_tracking/solve/scaly_multistage:10 | 2 | 0.81222 | [0.80960, 0.81546] | 0.81222 | 0 | False |
| p3b-exit-e2-quad-baseline-sparse-frozen-sparse | quadcopter_tracking/solve/scaly_multistage:10 | 0 | 0.84361 | [0.84269, 0.84458] | 0.84361 | 2 | True |
| p3b-exit-e2-quad-baseline-sparse-frozen-sparse | quadcopter_tracking/solve/scaly_multistage:10 | 1 | 0.83656 | [0.83513, 0.83824] | 0.83656 | 0 | True |
| p3b-exit-e2-quad-baseline-sparse-frozen-sparse | quadcopter_tracking/solve/scaly_multistage:10 | 2 | 0.83169 | [0.82927, 0.83268] | 0.83169 | 0 | True |

## Calibration

Twenty checked breadth comparisons are reused. The baseline builds and inputs match byte for byte. The previous candidate and the frozen build match in every allocated ELF section, virtual address and program header. Within the loaded bytes, only the file offset of the section-header table differs. Random horizons 6 and 10 and dense masses horizon 20 have new timings.

| Contrast | Cell | Time ratio | Worst sample | Text B | Stack B | Workspace B | Persistent B | Generation ms | Cold compile ms | Flags | Checked batch |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| p3b-exit-e3 | cholesky/factor/scaly:16 | 1.00000 | 1.00000 (sample 0) | 2,916 → 2,916 | 304 → 304 | 0 → 0 | 0 → 0 | 61.7 → 65.8 | 102.1 → 104.8 | — | reused from breadth-board-1 |
| p3b-exit-e3 | cholesky/factor/scaly:4 | 1.00000 | 1.00000 (sample 0) | 696 → 696 | 0 → 0 | 0 → 0 | 0 → 0 | 35.9 → 39.4 | 81.2 → 83.5 | — | reused from breadth-board-1 |
| p3b-exit-e3 | npmpc/hess/scaly:12 | 1.00018 | 1.00018 (sample 0) | 24,212 → 24,244 | 18,528 → 18,528 | 0 → 0 | 0 → 0 | 392.5 → 431.0 | 440.5 → 465.4 | — | reused from breadth-board-3 |
| p3b-exit-e3 | npmpc/hess/scaly:6 | 1.00198 | 1.00198 (sample 0) | 24,260 → 24,276 | 16,240 → 16,240 | 0 → 0 | 0 → 0 | 390.4 → 427.0 | 450.2 → 463.2 | — | reused from breadth-board-3 |
| p3b-exit-e3 | npmpc/jac/scaly:12 | 1.00108 | 1.00108 (sample 0) | 13,172 → 13,172 | 10,880 → 10,880 | 0 → 0 | 0 → 0 | 231.3 → 248.0 | 303.0 → 317.8 | — | reused from breadth-board-3 |
| p3b-exit-e3 | npmpc/jac/scaly:6 | 0.99858 | 0.99858 (sample 0) | 12,964 → 12,964 | 10,112 → 10,112 | 0 → 0 | 0 → 0 | 230.4 → 246.8 | 297.0 → 308.4 | — | reused from breadth-board-3 |
| p3b-exit-e3 | npmpc_decoder/hess/scaly:16 | 0.99795 | 0.99795 (sample 0) | 20,628 → 20,660 | 13,072 → 13,072 | 0 → 0 | 0 → 0 | 395.0 → 429.8 | 397.1 → 409.6 | — | reused from breadth-board-3 |
| p3b-exit-e3 | npmpc_decoder/hess/scaly:32 | 0.99930 | 0.99930 (sample 0) | 24,212 → 24,244 | 18,528 → 18,528 | 0 → 0 | 0 → 0 | 378.1 → 435.8 | 426.1 → 466.3 | — | reused from breadth-board-3 |
| p3b-exit-e3 | npmpc_decoder/jac/scaly:16 | 0.99932 | 0.99932 (sample 0) | 10,084 → 10,084 | 6,640 → 6,640 | 0 → 0 | 0 → 0 | 229.5 → 246.6 | 245.3 → 255.0 | — | reused from breadth-board-3 |
| p3b-exit-e3 | npmpc_decoder/jac/scaly:32 | 1.00095 | 1.00095 (sample 0) | 13,172 → 13,172 | 10,880 → 10,880 | 0 → 0 | 0 → 0 | 230.2 → 248.0 | 300.6 → 315.7 | — | reused from breadth-board-3 |
| p3b-exit-e3 | oscillating_masses/solve/scaly_dense:10 | 0.85494 | 0.87445 (sample 2) | 212,916 → 140,088 | 41,152 → 40,400 | 274,496 → 274,496 | 125,360 → 125,360 | 5,122.9 → 5,853.3 | 3,489.7 → 2,207.9 | — | reused from breadth-board-4 |
| p3b-exit-e3 | oscillating_masses/solve/scaly_dense:20 | 0.91607 | 0.92597 (sample 2) | 202,672 → 154,084 | 44,336 → 43,536 | 1,045,888 → 1,045,888 | 461,200 → 461,200 | 5,180.4 → 5,751.2 | 3,530.3 → 3,199.9 | — | timed in p3b-exit-e3 |
| p3b-exit-e3 | oscillating_masses/solve/scaly_dense:3 | 0.82719 | 0.84841 (sample 2) | 152,256 → 127,304 | 51,776 → 51,888 | 0 → 0 | 15,936 → 15,936 | 4,671.0 → 5,045.7 | 2,002.2 → 1,893.1 | — | reused from breadth-board-4 |
| p3b-exit-e3 | oscillating_masses/solve/scaly_multistage:10 | 0.60945 | 0.61963 (sample 2) | 180,492 → 138,068 | 42,648 → 42,568 | 32,448 → 32,448 | 24,944 → 24,944 | 4,660.4 → 5,458.2 | 2,504.1 → 2,431.0 | — | reused from breadth-board-4 |
| p3b-exit-e3 | oscillating_masses/solve/scaly_multistage:20 | 0.63625 | 0.66019 (sample 2) | 181,296 → 137,488 | 24,080 → 26,232 | 120,896 → 118,016 | 48,144 → 48,144 | 4,498.5 → 5,441.6 | 2,710.4 → 2,594.4 | — | reused from breadth-board-4 |
| p3b-exit-e3 | oscillating_masses/solve/scaly_multistage:3 | 0.72660 | 0.75609 (sample 2) | 130,176 → 104,252 | 27,440 → 27,400 | 0 → 0 | 8,704 → 8,704 | 4,791.2 → 5,208.6 | 1,717.5 → 1,708.3 | — | reused from breadth-board-4 |
| p3b-exit-e3 | oscillating_masses/solve/scaly_sparse:10 | 0.84525 | 0.85507 (sample 2) | 281,860 → 239,856 | 46,864 → 46,672 | 63,232 → 63,744 | 13,472 → 13,472 | 8,079.2 → 8,899.5 | 3,533.1 → 3,325.1 | — | reused from breadth-board-4 |
| p3b-exit-e3 | oscillating_masses/solve/scaly_sparse:20 | 0.82846 | 0.83267 (sample 0) | 281,208 → 220,312 | 49,184 → 41,232 | 139,392 → 140,416 | 26,512 → 26,512 | 7,581.0 → 8,787.3 | 4,530.8 → 3,604.6 | — | reused from breadth-board-4 |
| p3b-exit-e3 | oscillating_masses/solve/scaly_sparse:3 | 0.85224 | 0.86864 (sample 2) | 213,540 → 185,632 | 34,336 → 34,416 | 0 → 0 | 4,344 → 4,344 | 5,732.5 → 6,230.0 | 3,239.1 → 2,835.2 | — | reused from breadth-board-4 |
| p3b-exit-e3 | tinympc_random/solve/scaly:10 | 0.79435 | 0.81303 (sample 0) | 10,324 → 6,564 | 3,472 → 2,000 | 0 → 0 | 1,632 → 1,632 | 104.5 → 123.0 | 194.3 → 150.2 | — | timed in p3b-exit-e3 |
| p3b-exit-e3 | tinympc_random/solve/scaly:6 | 0.71739 | 0.83949 (sample 0) | 6,020 → 4,596 | 1,376 → 1,000 | 0 → 0 | 672 → 672 | 98.4 → 110.8 | 194.1 → 136.8 | — | timed in p3b-exit-e3 |
| p3b-exit-e3 | tinympc_safety_filter/solve/scaly:10 | 0.50664 | 0.68418 (sample 0) | 7,684 → 5,444 | 1,984 → 1,032 | 0 → 0 | 1,392 → 1,392 | 100.8 → 113.5 | 215.7 → 181.6 | — | reused from breadth-board-2 |
| p3b-exit-e3 | tinympc_safety_filter/solve/scaly:30 | 0.41314 | 0.58352 (sample 0) | 7,476 → 4,628 | 5,176 → 2,328 | 0 → 0 | 4,272 → 4,272 | 96.5 → 110.2 | 166.1 → 132.9 | — | reused from breadth-board-2 |

| Family | Time ratio | Speedup |
| --- | --- | --- |
| cholesky | 1.00000 | 1.00000 |
| npmpc | 1.00045 | 0.99955 |
| npmpc_decoder | 0.99938 | 1.00062 |
| oscillating_masses | 0.78166 | 1.27933 |
| tinympc_random | 0.75489 | 1.32469 |
| tinympc_safety_filter | 0.45751 | 2.18574 |

Equal-family speedup on the checked cells is 1.29943×.

23/23 checked comparisons, 2,320 timed blocks and 68 blocks with a disturbance flag. Cross-arm bytes match for 58/58 samples.

| Contrast | Cell | Sample | Ratio | 95% interval | Clean ratio | Disturbed blocks | Equal bytes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| p3b-exit-e3 | cholesky/factor/scaly:16 | 0 | 1.00000 | [0.99650, 1.00179] | 1.00000 | 0 | True |
| p3b-exit-e3 | cholesky/factor/scaly:4 | 0 | 1.00000 | [1.00000, 1.00000] | 1.00000 | 23 | True |
| p3b-exit-e3 | npmpc/hess/scaly:12 | 0 | 1.00018 | [0.99714, 1.00775] | 1.00040 | 5 | True |
| p3b-exit-e3 | npmpc/hess/scaly:6 | 0 | 1.00198 | [0.99375, 1.01104] | 1.00198 | 0 | True |
| p3b-exit-e3 | npmpc/jac/scaly:12 | 0 | 1.00108 | [1.00004, 1.00651] | 1.00108 | 0 | True |
| p3b-exit-e3 | npmpc/jac/scaly:6 | 0 | 0.99858 | [0.99354, 1.00472] | 0.99858 | 0 | True |
| p3b-exit-e3 | npmpc_decoder/hess/scaly:16 | 0 | 0.99795 | [0.99715, 1.00068] | 0.99795 | 0 | True |
| p3b-exit-e3 | npmpc_decoder/hess/scaly:32 | 0 | 0.99930 | [0.99272, 1.02065] | 0.99930 | 0 | True |
| p3b-exit-e3 | npmpc_decoder/jac/scaly:16 | 0 | 0.99932 | [0.99753, 1.00017] | 0.99932 | 0 | True |
| p3b-exit-e3 | npmpc_decoder/jac/scaly:32 | 0 | 1.00095 | [0.99861, 1.00281] | 1.00095 | 0 | True |
| p3b-exit-e3 | oscillating_masses/solve/scaly_dense:10 | 0 | 0.85104 | [0.82065, 0.86975] | 0.84743 | 1 | True |
| p3b-exit-e3 | oscillating_masses/solve/scaly_dense:10 | 1 | 0.85084 | [0.81800, 0.86640] | 0.84974 | 1 | True |
| p3b-exit-e3 | oscillating_masses/solve/scaly_dense:10 | 2 | 0.87445 | [0.85840, 0.92117] | 0.87502 | 1 | True |
| p3b-exit-e3 | oscillating_masses/solve/scaly_dense:10 | 3 | 0.84373 | [0.78198, 0.85600] | 0.84373 | 0 | True |
| p3b-exit-e3 | oscillating_masses/solve/scaly_dense:20 | 0 | 0.91248 | [0.90877, 0.91617] | 0.91248 | 0 | True |
| p3b-exit-e3 | oscillating_masses/solve/scaly_dense:20 | 1 | 0.91468 | [0.91245, 0.91719] | 0.91468 | 0 | True |
| p3b-exit-e3 | oscillating_masses/solve/scaly_dense:20 | 2 | 0.92597 | [0.92432, 0.93122] | 0.92597 | 0 | True |
| p3b-exit-e3 | oscillating_masses/solve/scaly_dense:20 | 3 | 0.91121 | [0.90952, 0.92115] | 0.91121 | 0 | True |
| p3b-exit-e3 | oscillating_masses/solve/scaly_dense:3 | 0 | 0.82088 | [0.81900, 0.82518] | 0.82088 | 0 | True |
| p3b-exit-e3 | oscillating_masses/solve/scaly_dense:3 | 1 | 0.82040 | [0.81731, 0.82133] | 0.82040 | 0 | True |
| p3b-exit-e3 | oscillating_masses/solve/scaly_dense:3 | 2 | 0.84841 | [0.84725, 0.85028] | 0.84841 | 0 | True |
| p3b-exit-e3 | oscillating_masses/solve/scaly_dense:3 | 3 | 0.81943 | [0.81288, 0.82213] | 0.81943 | 0 | True |
| p3b-exit-e3 | oscillating_masses/solve/scaly_multistage:10 | 0 | 0.60297 | [0.60224, 0.60623] | 0.60297 | 0 | True |
| p3b-exit-e3 | oscillating_masses/solve/scaly_multistage:10 | 1 | 0.60406 | [0.60290, 0.60492] | 0.60406 | 0 | True |
| p3b-exit-e3 | oscillating_masses/solve/scaly_multistage:10 | 2 | 0.61963 | [0.61466, 0.62172] | 0.62139 | 5 | True |
| p3b-exit-e3 | oscillating_masses/solve/scaly_multistage:10 | 3 | 0.61129 | [0.60958, 0.61386] | 0.61129 | 0 | True |
| p3b-exit-e3 | oscillating_masses/solve/scaly_multistage:20 | 0 | 0.63009 | [0.62804, 0.63383] | 0.63009 | 0 | True |
| p3b-exit-e3 | oscillating_masses/solve/scaly_multistage:20 | 1 | 0.62482 | [0.62248, 0.62714] | 0.62482 | 0 | True |
| p3b-exit-e3 | oscillating_masses/solve/scaly_multistage:20 | 2 | 0.66019 | [0.65652, 0.66266] | 0.65976 | 2 | True |
| p3b-exit-e3 | oscillating_masses/solve/scaly_multistage:20 | 3 | 0.63051 | [0.62532, 0.63257] | 0.63051 | 0 | True |
| p3b-exit-e3 | oscillating_masses/solve/scaly_multistage:3 | 0 | 0.72440 | [0.71705, 0.72817] | 0.72440 | 0 | True |
| p3b-exit-e3 | oscillating_masses/solve/scaly_multistage:3 | 1 | 0.71866 | [0.71491, 0.73414] | 0.71866 | 0 | True |
| p3b-exit-e3 | oscillating_masses/solve/scaly_multistage:3 | 2 | 0.75609 | [0.75192, 0.76135] | 0.75609 | 0 | True |
| p3b-exit-e3 | oscillating_masses/solve/scaly_multistage:3 | 3 | 0.70813 | [0.70133, 0.71912] | 0.70748 | 2 | True |
| p3b-exit-e3 | oscillating_masses/solve/scaly_sparse:10 | 0 | 0.84213 | [0.83906, 0.84420] | 0.84213 | 0 | True |
| p3b-exit-e3 | oscillating_masses/solve/scaly_sparse:10 | 1 | 0.84030 | [0.83796, 0.84362] | 0.84048 | 1 | True |
| p3b-exit-e3 | oscillating_masses/solve/scaly_sparse:10 | 2 | 0.85507 | [0.84756, 0.85810] | 0.86209 | 17 | True |
| p3b-exit-e3 | oscillating_masses/solve/scaly_sparse:10 | 3 | 0.84359 | [0.84274, 0.84637] | 0.84359 | 0 | True |
| p3b-exit-e3 | oscillating_masses/solve/scaly_sparse:20 | 0 | 0.83267 | [0.83163, 0.83423] | 0.83267 | 0 | True |
| p3b-exit-e3 | oscillating_masses/solve/scaly_sparse:20 | 1 | 0.83156 | [0.82685, 0.83564] | 0.83156 | 0 | True |
| p3b-exit-e3 | oscillating_masses/solve/scaly_sparse:20 | 2 | 0.82467 | [0.81708, 0.83585] | 0.82467 | 0 | True |
| p3b-exit-e3 | oscillating_masses/solve/scaly_sparse:20 | 3 | 0.82499 | [0.82094, 0.82866] | 0.82499 | 0 | True |
| p3b-exit-e3 | oscillating_masses/solve/scaly_sparse:3 | 0 | 0.84085 | [0.83594, 0.85112] | 0.84005 | 7 | True |
| p3b-exit-e3 | oscillating_masses/solve/scaly_sparse:3 | 1 | 0.84002 | [0.83452, 0.84996] | 0.83842 | 3 | True |
| p3b-exit-e3 | oscillating_masses/solve/scaly_sparse:3 | 2 | 0.86864 | [0.86663, 0.87200] | 0.86864 | 0 | True |
| p3b-exit-e3 | oscillating_masses/solve/scaly_sparse:3 | 3 | 0.85980 | [0.85201, 0.86474] | 0.85980 | 0 | True |
| p3b-exit-e3 | tinympc_random/solve/scaly:10 | 0 | 0.81303 | [0.81303, 0.81777] | 0.81303 | 0 | True |
| p3b-exit-e3 | tinympc_random/solve/scaly:10 | 1 | 0.78846 | [0.78317, 0.78868] | 0.78846 | 0 | True |
| p3b-exit-e3 | tinympc_random/solve/scaly:10 | 2 | 0.78191 | [0.78123, 0.78289] | 0.78191 | 0 | True |
| p3b-exit-e3 | tinympc_random/solve/scaly:6 | 0 | 0.83949 | [0.83356, 0.85734] | 0.83949 | 0 | True |
| p3b-exit-e3 | tinympc_random/solve/scaly:6 | 1 | 0.65201 | [0.65201, 0.65221] | 0.65201 | 0 | True |
| p3b-exit-e3 | tinympc_random/solve/scaly:6 | 2 | 0.67453 | [0.67451, 0.67455] | 0.67453 | 0 | True |
| p3b-exit-e3 | tinympc_safety_filter/solve/scaly:10 | 0 | 0.68418 | [0.68418, 0.68418] | 0.68418 | 0 | True |
| p3b-exit-e3 | tinympc_safety_filter/solve/scaly:10 | 1 | 0.42892 | [0.42892, 0.42892] | 0.42892 | 0 | True |
| p3b-exit-e3 | tinympc_safety_filter/solve/scaly:10 | 2 | 0.44316 | [0.44316, 0.44319] | 0.44316 | 0 | True |
| p3b-exit-e3 | tinympc_safety_filter/solve/scaly:30 | 0 | 0.58352 | [0.57680, 0.59865] | 0.58352 | 0 | True |
| p3b-exit-e3 | tinympc_safety_filter/solve/scaly:30 | 1 | 0.33797 | [0.33771, 0.33814] | 0.33797 | 0 | True |
| p3b-exit-e3 | tinympc_safety_filter/solve/scaly:30 | 2 | 0.35758 | [0.35725, 0.35837] | 0.35758 | 0 | True |

## Held out

The 12 held-out cells were generated after the default settings were pushed. Each cell has one fresh 20-pair schedule per sample in the single held-out batch. Its measurements did not inform the default settings.

| Contrast | Cell | Time ratio | Worst sample | Text B | Stack B | Workspace B | Persistent B | Generation ms | Cold compile ms | Flags | Checked batch |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| p3b-exit-e4 | chain/hess/scaly:3 | 0.99986 | 0.99986 (sample 0) | 17,716 → 17,844 | 9,872 → 9,872 | 0 → 0 | 0 → 0 | 1,594.0 → 1,632.5 | 295.1 → 295.1 | — | timed in p3b-exit-e4 |
| p3b-exit-e4 | chain/hess/scaly:9 | 0.99792 | 0.99792 (sample 0) | 275,156 → 275,156 | 74,768 → 74,768 | 0 → 0 | 0 → 0 | 15,900.2 → 15,878.8 | 17,589.3 → 17,119.4 | — | timed in p3b-exit-e4 |
| p3b-exit-e4 | chain/jac/scaly:3 | 1.00043 | 1.00043 (sample 0) | 9,268 → 9,268 | 4,224 → 4,224 | 0 → 0 | 0 → 0 | 794.0 → 820.0 | 206.2 → 214.3 | — | timed in p3b-exit-e4 |
| p3b-exit-e4 | chain/jac/scaly:9 | 1.00337 | 1.00337 (sample 0) | 94,548 → 94,548 | 18,496 → 18,496 | 0 → 0 | 0 → 0 | 4,497.5 → 4,745.7 | 2,740.7 → 2,752.8 | — | timed in p3b-exit-e4 |
| p3b-exit-e4 | piqp_random_mpc/solve/scaly_multistage:4 | 0.66680 | 0.68397 (sample 1) | 94,908 → 79,152 | 21,600 → 20,888 | 0 → 0 | 7,136 → 7,136 | 5,052.5 → 5,641.2 | 1,369.6 → 1,702.8 | — | timed in p3b-exit-e4 |
| p3b-exit-e4 | race_cars/hess/scaly:25 | 1.00052 | 1.00052 (sample 0) | 22,660 → 22,660 | 26,432 → 26,432 | 0 → 0 | 0 → 0 | 640.0 → 690.3 | 958.8 → 983.5 | — | timed in p3b-exit-e4 |
| p3b-exit-e4 | race_cars/hess/scaly:5 | 1.00002 | 1.00002 (sample 0) | 22,052 → 22,052 | 8,528 → 8,528 | 0 → 0 | 0 → 0 | 615.7 → 641.9 | 910.9 → 926.6 | — | timed in p3b-exit-e4 |
| p3b-exit-e4 | race_cars/jac/scaly:25 | 1.00036 | 1.00036 (sample 0) | 7,756 → 7,756 | 1,408 → 1,408 | 0 → 0 | 0 → 0 | 309.7 → 304.2 | 159.0 → 149.2 | — | timed in p3b-exit-e4 |
| p3b-exit-e4 | race_cars/jac/scaly:5 | 1.00000 | 1.00000 (sample 0) | 7,660 → 7,660 | 1,600 → 1,600 | 0 → 0 | 0 → 0 | 294.2 → 301.5 | 150.3 → 149.0 | — | timed in p3b-exit-e4 |
| p3b-exit-e4 | tinympc_random/solve/scaly:15 | 0.84313 | 0.89466 (sample 0) | 12,260 → 9,924 | 6,376 → 4,920 | 0 → 0 | 3,888 → 3,888 | 134.6 → 148.5 | 201.6 → 179.1 | — | timed in p3b-exit-e4 |
| p3b-exit-e4 | unbumpercars/hess/scaly:2 | 0.70347 | 0.70347 (sample 0) | 49,396 → 47,476 | 55,744 → 55,744 | 73,728 → 73,728 | 0 → 0 | 1,797.6 → 2,114.1 | 1,027.1 → 987.5 | — | timed in p3b-exit-e4 |
| p3b-exit-e4 | unbumpercars/hess/scaly:4 | 0.69542 | 0.69542 (sample 0) | 81,876 → 85,300 | 59,792 → 61,792 | 57,344 → 57,344 | 0 → 0 | 2,271.7 → 2,599.0 | 1,981.0 → 2,067.5 | — | timed in p3b-exit-e4 |

| Family | Time ratio | Speedup |
| --- | --- | --- |
| chain | 1.00039 | 0.99961 |
| piqp_random_mpc | 0.66680 | 1.49970 |
| race_cars | 1.00022 | 0.99978 |
| tinympc_random | 0.84313 | 1.18605 |
| unbumpercars | 0.69944 | 1.42973 |

Equal-family speedup on the checked cells is 1.20509×.

12/12 checked comparisons, 640 timed blocks and 0 blocks with a disturbance flag. Cross-arm bytes match for 16/16 samples.

| Contrast | Cell | Sample | Ratio | 95% interval | Clean ratio | Disturbed blocks | Equal bytes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| p3b-exit-e4 | chain/hess/scaly:3 | 0 | 0.99986 | [0.99961, 1.00021] | 0.99986 | 0 | True |
| p3b-exit-e4 | chain/hess/scaly:9 | 0 | 0.99792 | [0.99299, 1.00423] | 0.99792 | 0 | True |
| p3b-exit-e4 | chain/jac/scaly:3 | 0 | 1.00043 | [0.99899, 1.00144] | 1.00043 | 0 | True |
| p3b-exit-e4 | chain/jac/scaly:9 | 0 | 1.00337 | [1.00080, 1.00713] | 1.00337 | 0 | True |
| p3b-exit-e4 | piqp_random_mpc/solve/scaly_multistage:4 | 0 | 0.66129 | [0.65506, 0.66709] | 0.66129 | 0 | True |
| p3b-exit-e4 | piqp_random_mpc/solve/scaly_multistage:4 | 1 | 0.68397 | [0.67695, 0.69978] | 0.68397 | 0 | True |
| p3b-exit-e4 | piqp_random_mpc/solve/scaly_multistage:4 | 2 | 0.65548 | [0.65069, 0.66226] | 0.65548 | 0 | True |
| p3b-exit-e4 | race_cars/hess/scaly:25 | 0 | 1.00052 | [0.99856, 1.00176] | 1.00052 | 0 | True |
| p3b-exit-e4 | race_cars/hess/scaly:5 | 0 | 1.00002 | [0.99820, 1.00181] | 1.00002 | 0 | True |
| p3b-exit-e4 | race_cars/jac/scaly:25 | 0 | 1.00036 | [0.99927, 1.00091] | 1.00036 | 0 | True |
| p3b-exit-e4 | race_cars/jac/scaly:5 | 0 | 1.00000 | [0.99697, 1.00152] | 1.00000 | 0 | True |
| p3b-exit-e4 | tinympc_random/solve/scaly:15 | 0 | 0.89466 | [0.88952, 0.90164] | 0.89466 | 0 | True |
| p3b-exit-e4 | tinympc_random/solve/scaly:15 | 1 | 0.84880 | [0.84847, 0.84897] | 0.84880 | 0 | True |
| p3b-exit-e4 | tinympc_random/solve/scaly:15 | 2 | 0.78927 | [0.78884, 0.78964] | 0.78927 | 0 | True |
| p3b-exit-e4 | unbumpercars/hess/scaly:2 | 0 | 0.70347 | [0.70107, 0.70650] | 0.70347 | 0 | True |
| p3b-exit-e4 | unbumpercars/hess/scaly:4 | 0 | 0.69542 | [0.68756, 0.70283] | 0.69542 | 0 | True |

## Fastest quadcopter backends

The baseline selects sparse and the frozen compiler selects multistage. Their direct ratio is 0.81891 (1.22114× speedup). The direct frozen-to-Devrush-sparse ratio is 1.04363.
