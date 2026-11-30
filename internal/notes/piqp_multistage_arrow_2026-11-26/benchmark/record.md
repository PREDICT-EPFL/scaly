| M | N | n | Stages: R x d + t, arrow a | Pattern of L, regular stage: D / B / E entries of dense | Kernels D / B / E | Flops per stage: factor / forward / backward | Stage kernels C bytes, sparse / dense | Whole C kB, sparse / dense |
|---|---|--:|---|---|---|---|--:|--:|
| 2 | 10 | 54 | 8 x 5 + 9, arrow 5 | 15 of 25 / 21 of 25 / 25 of 25 | 2 / 1 / 2 | 1,041 / 125 / 125 | 87,290 / 53,778 | 593 / 546 |
| 2 | 50 | 254 | 48 x 5 + 9, arrow 5 | 15 of 25 / 21 of 25 / 25 of 25 | 2 / 1 / 2 | 1,041 / 125 / 125 | 99,135 / 54,483 | 586 / 561 |
| 2 | 100 | 504 | 98 x 5 + 9, arrow 5 | 15 of 25 / 21 of 25 / 25 of 25 | 2 / 1 / 2 | 1,041 / 125 / 125 | 100,530 / 54,498 | 605 / 595 |
| 5 | 10 | 150 | 8 x 14 + 24, arrow 14 | 105 of 196 / 150 of 196 / 196 of 196 | 2 / 1 / 2 | 22,866 / 980 / 980 | 182,002 / 123,106 | 772 / 671 |
| 5 | 50 | 710 | 48 x 14 + 24, arrow 14 | 105 of 196 / 150 of 196 / 196 of 196 | 2 / 1 / 2 | 22,866 / 980 / 980 | 182,646 / 122,910 | 728 / 704 |
| 5 | 100 | 1410 | 98 x 14 + 24, arrow 14 | 105 of 196 / 150 of 196 / 196 of 196 | 2 / 1 / 2 | 22,866 / 980 / 980 | 182,796 / 123,042 | 734 / 803 |
| 10 | 10 | 310 | 8 x 29 + 49, arrow 29 | 435 of 841 / 625 of 841 / 841 of 841 | 2 / 1 / 2 | 203,241 / 4,205 / 4,205 | 320,797 / 233,400 | 1,216 / 760 |
| 10 | 50 | 1470 | 48 x 29 + 49, arrow 29 | 435 of 841 / 625 of 841 / 841 of 841 | 2 / 1 / 2 | 203,241 / 4,205 / 4,205 | 321,735 / 234,164 | 1,247 / 832 |
| 10 | 100 | 2920 | 98 x 29 + 49, arrow 29 | 435 of 841 / 625 of 841 / 841 of 841 | 2 / 1 / 2 | 203,241 / 4,205 / 4,205 | 321,765 / 234,253 | 1,246 / 758 |

Ordering: the given order of the variables, unpermuted, as PIQP's sparse_multistage. Flops count every entry of each block, as the kernels compute them, in PIQP's `flops_*` counts.
