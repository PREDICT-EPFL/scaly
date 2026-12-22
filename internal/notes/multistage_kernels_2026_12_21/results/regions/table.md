
## M = 2: one call of each region, µs

| Region | Scaly | Hand-written, dense | Hand-written, structured | BLASFEO |
|---|--:|--:|--:|--:|
| assemble | 21.1 | 14.9 | 4.3 | 36.9 |
| stage factor | 16.7 | 4.8 | 4.8 | 14.5 |
| last factor | 2.3 | 0.8 | 0.8 | 1.8 |
| rhs | 18.2 | 5.9 | 3.7 | 10.9 |
| forward + last | 3.7 | 1.4 | 1.4 | 6.3 |
| backward | 2.7 | 1.4 | 1.4 | 5.7 |
| recover | 6.1 | 4.3 | 2.7 | 10.5 |
| **factor_kkt** | **40.1** | **20.5** | **10.0** | **53.2** |
| **kkt_solve** | **30.7** | **13.0** | **9.2** | **33.5** |

Scaly measured directly: factor_kkt 38.2 µs hot, kkt_solve 28.5 µs hot.

## M = 2: whole solve

| | Scaly (PIQP) | QOCOGEN | QOCO library |
|---|--:|--:|--:|
| solve | 1786 µs | 1264 µs | 2063 µs |
| iterations | 7 | 4 | 4 |
| per iteration | 255 µs | 316 µs | 516 µs |
| factorizations | 8 × 40.1 µs | 4 × 26.3 µs | |
| KKT solves | 15 × 30.7 µs | 8 × 73.6 µs | |
| KKT total | 781 µs (44%) | 694 µs (55%) | |
| rest of the IPM | 1005 µs | 570 µs | |
| workspace | 32448 B | | |

## M = 4: one call of each region, µs

| Region | Scaly | Hand-written, dense | Hand-written, structured | BLASFEO |
|---|--:|--:|--:|--:|
| assemble | 107.9 | 81.0 | 18.9 | 92.4 |
| stage factor | 122.7 | 79.1 | 79.1 | 36.3 |
| last factor | 21.8 | 8.9 | 8.9 | 5.0 |
| rhs | 22.8 | 19.8 | 9.5 | 22.4 |
| forward + last | 6.5 | 5.3 | 5.3 | 11.9 |
| backward | 2.2 | 5.5 | 5.5 | 11.3 |
| recover | 33.6 | 14.4 | 7.2 | 23.2 |
| **factor_kkt** | **252.4** | **168.9** | **106.8** | **133.6** |
| **kkt_solve** | **65.0** | **45.0** | **27.4** | **68.7** |

Scaly measured directly: factor_kkt 260.3 µs hot, kkt_solve 63.6 µs hot.

## M = 4: whole solve

| | Scaly (PIQP) | QOCOGEN | QOCO library |
|---|--:|--:|--:|
| solve | 5535 µs | 4719 µs | 6740 µs |
| iterations | 7 | 5 | 5 |
| per iteration | 791 µs | 944 µs | 1348 µs |
| factorizations | 8 × 252.4 µs | 5 × 258.5 µs | |
| KKT solves | 15 × 65.0 µs | 10 × 180.6 µs | |
| KKT total | 2994 µs (54%) | 3098 µs (66%) | |
| rest of the IPM | 2540 µs | 1621 µs | |
| workspace | 150528 B | | |
