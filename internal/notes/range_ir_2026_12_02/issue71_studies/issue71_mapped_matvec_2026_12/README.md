# Mapped matrix-vector input loads

The issue example maps a 12-by-512 constant matrix over 64 inputs. At four lanes
and in automatic mode, the base compiler already inlines the stage, puts batch entries in the lanes,
shares each weight across lanes and sums the terms of each row in order. Each
lane reads a different row of `X`, so the loads inside the reduction are 512
doubles apart. The same stride appears when the stage adds a bias or applies
`tanh` after the product. The generated C for `explicit_product` is byte-identical
between the two branches. [Issue example](https://github.com/PREDICT-EPFL/scaly/issues/71)

The first implementation matched a single constant matrix times one input in
`fuse_ranges` and inlined the stage at every width. That pattern missed bias,
activation, and multiple layers, and scalar inlining duplicated constant tables.

Widening now copies a read-only floating-point input before inlining a mapped
stage when the input view has a known batch stride other than zero or one and
the stage loads it inside a loop whose index the load does not use. Widening
lays the private copy out with adjacent lanes. The copy itself reads the row-major
input at stride 512 once per lane group, using scalar loads and no gather
instructions under the gather flags.
The reduction then reads the copy at unit stride. This reads the example's pin as
"the reduction's loads are unit stride". The maintainer decides whether that
reading holds. [Gather flags](https://github.com/PREDICT-EPFL/scaly/issues/158)

The code generation tests also cover a broadcast input, which the reduction
reads directly at batch stride zero, and compare generated kernels with NumPy
and the original summation order. A two-layer stage and a three-row matrix
also use unit-stride input loads in their reductions and match NumPy. For
`W @ (x + u)`, the stage reads each input while forming the sum and widening
adds no copy. The unbumpercars C=8 and neural model predictive control N=12
Hessians and Jacobians generate byte-identical C source and headers in
automatic mode.

## Measure on la015

Run from the implementation branch while holding the machine's measurement
lock, with other builds and tests idle.

```sh
uv run internal/notes/issue71_mapped_matvec_2026_12/measure.py \
  benchmarks/results/issue71-mapped-matvec
```

The script resolves `ted/implement-issue-71` and the current `HEAD` at startup.
It renders `mapped` and `explicit_product` from each revision and uses the
same Clang sweep harness, native flags, glibc vector math and gather flags
for all four builds. The seeded order runs one Google Benchmark process per
cell, with a NumPy reference check before timing and CPU policy checks
before and after each run. [Benchmark protocol](../benchmark_protocol.md#measurement-protocol),
[C-79 record](../c77_c79_implementation.md#the-c-79-todo-entry-at-closure)

The output directory holds the compiled sources, logs, revision and compiler
provenance, and raw timings. `matvec.json` gives the mapped-to-explicit ratio
at each revision, the head-to-base ratio for each kernel and the head's result
against the 2× gate. To measure a fixed width, pass `--lanes 4` or another
supported width and use a fresh output directory. The 2× gate awaits timing.
