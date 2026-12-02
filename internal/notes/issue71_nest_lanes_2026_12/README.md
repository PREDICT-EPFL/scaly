# Lane scheduling for slice and broadcast nests

[Issue #71](https://github.com/PREDICT-EPFL/scaly/issues/71) restores affine loop nests for
strided slice copies and broadcasts. [PR #275](https://github.com/PREDICT-EPFL/scaly/pull/275)
kept these operations flat after comparing them with nested forms on la015.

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
emits 33 such nests, which scalarization expands before widening. Its flat, rows-only and
final builds emit identical C. The 63-element schedule has a direct widening test.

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

The two lowering rules mark their dense stores. Widening checks for a perfect nest over static,
zero-based, unit-step ranges and a single dense, row-major destination. It uses a linear position
for contiguous views and reconstructs coordinates for other reads. Inside a mapped chunk it
schedules the same store over a single position per stage and retains the stage lane layout.
This covers the broadcast even with 256-element rows. Selecting the innermost axis or flattening
only short rows leaves that broadcast nested. Flattening every matching store also changed two
existing seed-support loops in the C=8 program. The store mark limits the change to this part of
the issue.

## Measurement

Run from the Scaly checkout containing the nest changes. Use the starting revision of this part
as `FLAT_REF`. The script builds both variants with the current sweep builders and inputs, the
same toolchain, and the usual compiled-reference check.

```sh
uv run internal/notes/issue71_nest_lanes_2026_12/measure.py build /tmp/scaly-nest-lanes --flat-ref "$FLAT_REF"
uv run internal/notes/issue71_nest_lanes_2026_12/measure.py count /tmp/scaly-nest-lanes --calls 128
uv run internal/notes/issue71_nest_lanes_2026_12/measure.py time /tmp/scaly-nest-lanes --repetitions 4
```

Run the timing command under the maintainer's measurement lock and CPU controls. The script
alternates flat and nest order per workload. The count driver makes a fixed number of calls with
no internal clock. It uses the user-mode `resyncs_or_nc_redirects` event. The count includes process
startup and one correctness check. The output directories keep the raw counter CSV and timing
JSON files.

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
