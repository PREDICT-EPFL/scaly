# Lane scheduling for slice and broadcast nests

[Issue #71](https://github.com/PREDICT-EPFL/scaly/issues/71) restores affine loop nests for
strided slice copies and broadcasts. [PR #275](https://github.com/PREDICT-EPFL/scaly/pull/275)
kept these operations flat after comparing them with nested forms on la015. Variant A
lowers them to nests and marks their stores for repacking into a single loop during widening.
Variant B lowers them to the same nests and passes them directly to the existing widening rules.

| Historical comparison | Flat | Rows | Flat resyncs | Row resyncs |
| --- | ---: | ---: | ---: | ---: |
| Chain M=9 Hessian, 7 by 9 slices | 2.7 ms | 3.9 ms | 2.1 million | 32.7 million |
| Unbumpercars C=8 Hessian, mapped broadcasts | 269 µs | 310 µs | 0.3 million | 22.8 million |

The chain C from PR #275 shows why the row boundaries matter. The nested version wrote
`s14[9 * row + start]` with an eight-element store and a one-element tail on each row.
Successive vector stores started one element farther into their cache line, and a later
gather read `s14` at each lane's index modulo 63. A reader could depend on the tail of one
store and part of the next. The flat version took the same gather from a buffer written in
consecutive full-width chunks with one tail for the whole copy. The current chain lowering
emits 33 such nests, which scalarization expands before widening.

The historical C=8 broadcast nests were 2 by 256, 4 by 128 and 4 by 256. Both schedules wrote
each element's map lanes contiguously, in the same address order in C. Clang's unroll remarks
show a different machine schedule. It fully unrolls the two- and four-row outer loops, then
unrolls each long inner loop by eight. The flat form gets one loop unrolled by eight. The
following stage operations read the same scratch. The aggregate counter cannot identify which
of those reads replayed.

In the current C=8 code, the rows-only change makes the 512-element broadcast that produces
`s12` a 2 by 256 nest inside the mapped network stage. Three copies in the root procedure also
switch from contiguous stores into `s2`, `s3`, and `s4` to two scalar stores per row. A later
loop reads those three buffers at the same computed index.

Variant A marks dense stores in the two lowering rules. Widening checks for a perfect nest over static,
zero-based, unit-step ranges and a single dense, row-major destination. It uses a linear position
for contiguous views and reconstructs coordinates for other reads. Inside a mapped chunk it
schedules the same store over a single position per stage and retains the stage lane layout.
This covers the broadcast even with 256-element rows. Selecting the innermost axis or flattening
only short rows leaves that broadcast nested. Flattening every matching store also changed two
existing seed-support loops in the C=8 program. The store mark limits the change to this part of
the issue.

## Run the comparison

Run from the variant B checkout on la015 while holding the measurement lock, with all CPU
governors set to `performance` and boost disabled. Use a fresh output directory. Pass the
retained unbumpercars input sample to reproduce the counter inputs below. With no explicit
sample, the script uses the sweep's local input selection.

```sh
UNBUMPER_INPUTS="$HOME/dev/scaly/benchmarks/results/closed-loop/unbumpercars/ipopt+scaly/representative_fe_inputs.npz"
uv run internal/notes/issue71_nest_lanes_2026_12/measure.py study /tmp/scaly-nest-lanes \
  --harvested-unbumpercars "$UNBUMPER_INPUTS"
```

`study` runs `build` and `time` in sequence. The compiler sources default to main at
`c51a57cc`, variant A at `26a20db7`, and the variant B checkout's `HEAD`. The builds share the
sweep harness and require byte-identical samples and references. They compile the kernels as C
with Clang, `-O3 -march=native -fno-math-errno -fveclib=libmvec`, and link with `-lmvec -lm`.
Each build starts in a fresh process with a fresh cache. The timing stage runs one process at a
time on CPU 3 with five repetitions by default, rotating order per workload from seed 0. Each
process checks the compiled result against the reference before Google Benchmark starts. The
output keeps raw results, build and run logs, and `timings.json` with CPU times in nanoseconds
per call.

`build` followed by `count --repetitions 3 --calls 128` runs the counter comparison without
starting Google Benchmark. It counts user-mode `resyncs_or_nc_redirects` for process startup,
one correctness check, and 128 repeated Hessian calls per process.

## Main, A and B

Chain M=9 (horizon 40) emitted byte-identical C and headers in all three builds. The objects and
both drivers were also byte-identical. Scalarization expands the slice nests before widening.

Unbumpercars C=8 differs in the mapped network helper `lanes_86`, three copy helpers and the
root kernel. A and B inherit the same workspace packing changes relative to main. Their headers
reserve 38,080 doubles, compared with 59,648 on main. All three kernel objects differ.

In `lanes_86`, main and A traverse the broadcast as a 512-position loop with a `% 256` read.
B keeps the two rows and 256 columns as scalar loops inside the eight-car mapped helper. Each
store writes a contiguous vector of car lanes. For lane width `W`, the destination addresses in
B are `s12[1024 + (row * 256 + col) * W + lane]`, the same order as A. Main uses `s18` for
this temporary. B's broadcast indices use row and column directly, with no division or remainder.
Other loops still have both operators in their index arithmetic. The paper chain M=6 stage
Hessian is a separate example.

B emits three scalar 8-by-2 copies into `s2`, `s3` and `s4` in the root kernel. Main and A use
16-position vector helpers with `/ 2` and `% 2` in their gather indices. The later loop reading
all three destinations computes the same indices in each variant.

Three pinned processes per cell on la015 with Clang 20.1.8 gave these resync totals in run order.
Every run passed the compiled reference check.

| Hessian | Flat | A | B |
| --- | --- | --- | --- |
| Chain M=9 | 21,059 · 18,979 · 22,747 | 32,035 · 19,686 · 20,723 | 22,003 · 28,037 · 29,836 |
| Unbumpercars C=8 | 2,315 · 2,442 · 2,420 | 1,504 · 1,504 · 1,049 | 1,988 · 1,798 · 1,333 |

The spread on the identical chain binaries shows how much a counter-only run can vary. The
unbumpercars counts do not show the large replay increase seen on PR #275. Expect the chain to
tie. A is a weak candidate for the fastest unbumpercars build. It keeps the flat vector copy
schedule and has fewer resyncs in these runs, but the counts leave the timing order open.

B removes `pack_rows` and the widening rewrite that uses it. It drops
`test_lanes_store_contiguously_across_short_rows`, `test_mapped_broadcast_uses_one_loop_over_its_rows`
and the 63-position widened-helper check inside `test_strided_slice_copies_in_an_affine_nest`.
The affine-index assertions and NumPy comparisons pass. Ruff and ty pass, the pass and codegen
suite has 1,615 passes and 13 skips, and the full suite has 5,725 passes and 18 skips. All 11 C
snapshot checks pass. The timing command was checked with a stubbed runner. The timing comparison
remains for the locked run.

### Earlier flat and A comparison

Counter-only runs on la015 with Clang 20.1.8 and affinity set to CPU 3 gave these totals per
128 calls. All runs passed the compiled correctness check.

| Kernel | Flat resyncs | Nest resyncs |
| --- | --- | --- |
| Chain M=9 | 27,681, 32,871, 12,494 | 34,956, 12,675, 32,825 |
| Unbumpercars C=8 | 2,073, 2,596, 2,350 | 2,137, 2,419, 2,547 |

The chain variants reuse the binary after a byte comparison of their C and header. For
unbumpercars, the separate builds produced byte-identical kernel objects and executables.
The differences in the counters come from run-to-run variation on the shared machine.
The timing gate remains for the locked run.

On the starting code, the new tests that pin lowering and lane placement failed seven times.
The 24 comparisons against NumPy passed. Disabling the new scheduling made the two direct lane
tests and the slice pipeline test fail. The 11 C snapshot checks passed on both revisions.
