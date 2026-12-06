# GCC 13 miscompiles an unrolled triangular mask

[gcc13_masked_scan.c](gcc13_masked_scan.c) reduces the dense PIQP factorization failure to a C11 program. It masks eight rows of an 8 × 8 matrix, transposes the result, then adds one to the diagonal. Element `(4, 4)` should be `39` because its input is `38` and the mask keeps the diagonal.

The input and output arrays are distinct. The two loops write all elements of `cols` and `tmp` before the transpose reads them. Every matrix index is between 0 and 63. The program uses ordinary array accesses and has no vector types or pointer casts.

Run from the repository root on an x86-64-v3 host.

```sh
src=internal/notes/range_ir_merge_2026_12/gcc13_masked_scan.c
gcc -std=c11 -march=x86-64-v3 -O2 "$src" -o gcc13-masked-scan
./gcc13-masked-scan
```

On la015, GCC 13.3.0 gives the same wrong result with Scaly's native flags `-march=native -mno-avx512f -fno-math-errno`. The table uses `-march=x86-64-v3`.

| Compiler | Optimization and diagnostic flags | Printed value |
| --- | --- | ---: |
| GCC 13.3.0 | `-O2` | 1 |
| GCC 13.3.0 | `-O2 -fno-strict-aliasing` | 1 |
| GCC 13.3.0 | `-O2 -fno-tree-loop-vectorize` | 39 |
| GCC 13.3.0 | `-O0` | 39 |
| Clang 20.1.8 | `-O2` | 39 |
| Clang 20.1.8 | `-O2 -fsanitize=address,undefined` | 39 |

Clang reports no sanitizer errors. Rolling the eight masked writes into a column loop also gives `39` with GCC at `-O2`. Range IR leaves these stores rolled during automatic scalarization when a carry-free indexed scan uses its step index in a `SELECT` condition. Masks driven by other inputs can still scalarize.
