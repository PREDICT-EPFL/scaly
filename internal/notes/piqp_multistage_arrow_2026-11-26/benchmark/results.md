| M | N | n | Solver | Status | Iter | Δx vs PIQP | Generate s (setup + solve) | Compile s | Setup ms | Solve ms | C source kB | Object kB |
|---|---|--:|---|---|--:|--:|--:|--:|--:|--:|--:|--:|
| 2 | 10 | 54 | PIQP multistage | SOLVED | 10 | | | | 0.0541 | 0.167 | | |
| 2 | 10 | 54 | piqp_sparse + stages | SOLVED | 10 | 5e-12 | 0.3 + 6.2 | 3.7 | 0.0407 | 0.221 | 593 | 132 |
| 2 | 10 | 54 | piqp_dense + stages | SOLVED | 10 | 2e-12 | 2.8 + 6.5 | 3.5 | 0.242 | 0.255 | 546 | 116 |
| 2 | 50 | 254 | PIQP multistage | SOLVED | 10 | | | | 0.203 | 0.78 | | |
| 2 | 50 | 254 | piqp_sparse + stages | SOLVED | 10 | 2e-11 | 0.6 + 6.9 | 3.5 | 0.206 | 1.14 | 586 | 136 |
| 2 | 50 | 254 | piqp_dense + stages | SOLVED | 10 | 4e-11 | 0.2 + 7.4 | 5.3 | 8.39 | 3.09 | 561 | 124 |
| 2 | 100 | 504 | PIQP multistage | SOLVED | 10 | | | | 0.392 | 1.55 | | |
| 2 | 100 | 504 | piqp_sparse + stages | SOLVED | 10 | 4e-11 | 0.9 + 8.1 | 3.1 | 0.42 | 2.26 | 605 | 134 |
| 2 | 100 | 504 | piqp_dense + stages | SOLVED | 10 | 4e-11 | 0.3 + 6.0 | 15.8 | 43.4 | 11.5 | 595 | 131 |
| 5 | 10 | 150 | PIQP multistage | SOLVED | 10 | | | | 0.189 | 0.39 | | |
| 5 | 10 | 150 | piqp_sparse + stages | SOLVED | 10 | 3e-13 | 0.7 + 7.9 | 4.4 | 0.293 | 2.77 | 772 | 226 |
| 5 | 10 | 150 | piqp_dense + stages | SOLVED | 10 | 3e-13 | 1.1 + 9.2 | 4.9 | 2.14 | 3.08 | 671 | 143 |
| 5 | 50 | 710 | PIQP multistage | SOLVED | 10 | | | | 0.87 | 2.03 | | |
| 5 | 50 | 710 | piqp_sparse + stages | SOLVED | 10 | 3e-13 | 1.0 + 9.1 | 3.8 | 1.52 | 14.4 | 728 | 221 |
| 5 | 50 | 710 | piqp_dense + stages | SOLVED | 10 | 2e-13 | 0.4 + 6.8 | 38.0 | 106 | 36 | 704 | 174 |
| 5 | 100 | 1410 | PIQP multistage | SOLVED | 10 | | | | 1.75 | 4.05 | | |
| 5 | 100 | 1410 | piqp_sparse + stages | SOLVED | 10 | 2e-13 | 1.8 + 6.9 | 4.0 | 3.09 | 29.1 | 734 | 209 |
| 5 | 100 | 1410 | piqp_dense + stages | SOLVED | 10 | 3e-13 | 0.8 + 7.1 | 7.0 | 1.07e+03 | 238 | 803 | 224 |
| 10 | 10 | 310 | PIQP multistage | SOLVED | 10 | | | | 0.69 | 1.12 | | |
| 10 | 10 | 310 | piqp_sparse + stages | SOLVED | 10 | 1e-11 | 0.7 + 12.9 | 7.0 | 1.51 | 11.6 | 1,216 | 709 |
| 10 | 10 | 310 | piqp_dense + stages | SOLVED | 10 | 7e-12 | 0.2 + 8.4 | 10.1 | 11.5 | 13.4 | 760 | 191 |
| 10 | 50 | 1470 | PIQP multistage | SOLVED | 10 | | | | 4.79 | 5.88 | | |
| 10 | 50 | 1470 | piqp_sparse + stages | SOLVED | 10 | 1e-11 | 2.4 + 9.0 | 6.8 | 7.99 | 64.2 | 1,247 | 695 |
| 10 | 50 | 1470 | piqp_dense + stages | SOLVED | 10 | 1e-11 | 0.9 + 8.7 | 8.5 | 1.22e+03 | 290 | 832 | 235 |
| 10 | 100 | 2920 | PIQP multistage | SOLVED | 11 | | | | 6.92 | 12.9 | | |
| 10 | 100 | 2920 | piqp_sparse + stages | SOLVED | 11 | 2e-13 | 1.0 + 9.4 | 6.5 | 16.3 | 151 | 1,246 | 683 |
| 10 | 100 | 2920 | piqp_dense + stages | SOLVED | 11 | 1e-13 | 1.5 + 9.4 | 6.1 | 1.67e+04 | 1.38e+03 | 758 | 203 |
