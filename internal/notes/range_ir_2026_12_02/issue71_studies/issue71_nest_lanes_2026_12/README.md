# Affine nests for strided slice copies and broadcasts

The pull request implements the plain-nest form. Dense elementwise kernels and strided slice
copies loop over the output axes, including when a consumer reads a slice or broadcast in
place. Lowering merges adjoining axes when all accesses are contiguous across them and hands
the resulting loops to the existing widening rules. Mask packing also recognizes row-major
nests for sparse Hessians assembled from overlapping stage windows.
[Pull request 556](https://github.com/PREDICT-EPFL/scaly/pull/556),
[issue 71](https://github.com/PREDICT-EPFL/scaly/issues/71).

## Run the comparison

Run from the plain-nest checkout on la015 while holding the measurement lock at
`~/.scaly-measuring`, with all CPU governors set to `performance` and boost disabled. Use a
fresh output directory and the retained unbumpercars sample to reproduce these inputs.

```sh
UNBUMPER_INPUTS="$HOME/dev/scaly/benchmarks/results/closed-loop/unbumpercars/ipopt+scaly/representative_fe_inputs.npz"
taskset -c 3 uv run internal/notes/issue71_nest_lanes_2026_12/measure.py build /tmp/scaly-nest-lanes \
  --harvested-unbumpercars "$UNBUMPER_INPUTS"
uv run internal/notes/issue71_nest_lanes_2026_12/measure.py count /tmp/scaly-nest-lanes \
  --cpu 3 --repetitions 3 --calls 128
```

The flat compiler comes from `c51a57cc`, the merge base with main. Build B uses the checkout's
`HEAD`. Both use the same benchmark harness, byte-identical inputs and references, and a fresh
process and cache for each build. Clang compiles the kernels as C with
`-O3 -march=native -fno-math-errno -fveclib=libmvec` and links with `-lmvec -lm`.

The `count` command runs one pinned process at a time and rotates the variant order using seed
0. It records user-mode `resyncs_or_nc_redirects` for process startup, a check of the compiled
result against the reference, and 128 more Hessian calls. The `time` command measures CPU time
per call with Google Benchmark. The `study` command runs `build` and `time` in sequence.

## Results

Chain M=9 at horizon 40 emits byte-identical C source and headers in the two builds.
The kernel and wrapper objects and both executables match byte for byte. Scalarization
expands the slice nests before widening.

Unbumpercars C=8 uses 59,648 workspace doubles in each build. In the mapped network
helper `lanes_86`, the 512-entry broadcast into `s18` becomes a 2 by 256 nest. Each
store writes a contiguous vector of car lanes in the same address order as the flat
form. The root procedure copies into `s2`, `s3`, and `s4` in three scalar 8 by 2 nests.
The flat form uses 16-position vector helpers for those copies.

Clang's syntax tree has 92 integer index divisions and remainders in the flat form,
82 in the original pull request, and 78 after lowering fused reads as nests. This
counts `long` and `long long` operations and omits the `int` remainders that size
partial lane groups.

Each process passed the compiled reference check. Three processes per cell on la015
with Clang 20.1.8 gave these resync counts in run order.

| Hessian | Flat | Plain nests |
| --- | --- | --- |
| Chain M=9 | 30,533 · 28,637 · 23,590 | 21,374 · 22,320 · 23,182 |
| Unbumpercars C=8 | 3,617 · 2,905 · 2,494 | 2,704 · 2,692 · 2,221 |

The pass, code generation, and integration suites had 1,697 passes and 14 skips. The
repository-wide run with the timing smoke cases excluded had 5,694 passes and 18 skips.
Ruff and ty passed, and all 11 generated C snapshots matched.

The spread on identical chain executables shows the variation in these counts. Only
unbumpercars C=8 still needs the timing gate. Its Hessian must run within 5% of the flat
form.

## History

An earlier version kept slice copies and broadcasts flat after a comparison on la015. The
chain M=9 Hessian took 2.7 ms flat and 3.9 ms in rows. Resyncs rose from 2.1 million to
32.7 million. A nine-element row got an eight-element vector store and a one-element tail.
A later gather could read part of one row's tail and part of the next row's vector store.
[Pull request 275](https://github.com/PREDICT-EPFL/scaly/pull/275).

The unbumpercars C=8 Hessian took 269 µs flat and 310 µs with nested broadcasts. Resyncs
rose from 0.3 million to 22.8 million. Both forms stored the car lanes in the same order in C.
Clang unrolled the outer loop of the nested form and then unrolled each long inner loop by
eight. The flat form had one loop unrolled by eight. The counter reports a process-wide total.

Variant A re-linearized marked nests before widening. Its first comparison against
flat lowering produced byte-identical kernel objects and executables for both
Hessians. Over three runs A recorded 12,675 to 34,956 resyncs for chain M=9 and 2,137 to
2,547 for unbumpercars C=8. In a later integration-branch comparison A recorded 19,686 to
32,035 and 1,049 to 1,504, respectively. The later comparison used other compiler changes
from the issue.

The plain-nest form dropped A's `pack_rows` marker and its widening rewrite. It also dropped
`test_lanes_store_contiguously_across_short_rows`, `test_mapped_broadcast_uses_one_loop_over_its_rows`,
and the 63-position widened-helper assertion in `test_strided_slice_copies_in_an_affine_nest`.
Those checks exercised A's extra scheduling. Disabling that scheduling made all three checks
fail.
