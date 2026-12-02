# #427: Assemble the Hessian from scattered values without the dense buffer

Branch `ted/implement-issue-427`. Lands after #435, #375 and #377 in the snapshot order, before
#532 and the parts of #71. Stays in draft until those of #435, #375 and #377 that are open have
merged.

## Baseline (main `c51a57cc`, la015 under load, counts exact, times observations)

| Kernel | Operations per stage | C bytes | Caller workspace (doubles) | Generation |
|---|---:|---:|---:|---:|
| chain M=9 Hessian | 58,541 | 2,320,987 | 238,776 | 47 s |
| chain M=5 Hessian | 21,679 | 788,666 | 66,744 | 18 s |

`fuse_ranges` gives up on the chain M=9 main procedure at its no-trip guard
(`fuse_ranges.py`, "an output entry has no mapped trip"), as the diagnosis of 2026-11-11 found.
Chain M=5's dense assembly (24 x 981) has 12,003 read entries: 1,803 receive one value and 10,200
two (a stage block and a cost block), from 42 scatters of 37,512 values of which 22,203 land on a
read entry.

## Parts

| Part | Examples | Files | Owner | State |
|---|---|---|---|---|
| A. Stage-independent entries stored beside the fused range | chain M=9 gate | `passes/program/fuse_ranges.py`, `tests/passes/test_fuse_ranges.py`, `tests/benchmarks/test_kernel_gates.py` | this thread | done (`a1e248aa`): M=9 46,736 ops, 902,800 bytes; M=5 17,383 ops, 351,194 bytes, no workspace |
| B. A gather reads a sum of scatters in place through composed tables | gather example, chain M=5 pin | `passes/lowering/{gather,demand,fusion,ctx}.py`, `tests/passes/lowering/test_demand.py` | this thread | done (`0365a31b`), tests pass; M=5 350,651 bytes |
| C. Unused-entry counts on the three paths #75 left whole | demanded entries example | `internal/notes/hessian_assembly_2026_12_02/unused_entries.py` | sol, thread "Unused-entry counts for #427", branch `ted/measure-unused-hessian-entries`, started 11:50 | merged (`bf1e037c`): no kernel has a sparse compact map or a carry body; seed plans 2,142 of 66,945 unused at M=9 |
| D. Threshold study, narrowed against whole | thresholds example | `internal/notes/hessian_assembly_2026_12_02/thresholds/`, then `LowerCtx._narrows` (this thread) | sol wrote the harness (thread "Narrowing threshold study harness for #427", branch `ted/measure-narrowing-thresholds`, started 11:51); this thread added the composed-table case | done (`96194d23`): run 13:37 on quiet la015; elementwise at 1/20, matrix-matrix at 1/10 as one dot per entry, composed scatter sum always; no benchmark kernel's C changes |
| E. Chain timings (M=9 evaluation against 507 µs, generation, compile) | chain M=9 gate | `internal/notes/hessian_assembly_2026_12_02/chain_timings/` | `benchmark-study` | done: M=9 251.1 µs (main 497.8), Clang 7.5 s (main 20.4 s), generation 19.5 s (main 25.3 s) |

Forward helpers planned by seed support (`plan_seed_map`, `_lower_supported_matmul`,
`_lower_supported_reduce`): count only, unchanged (maintainer, 2026-12-01; #71 takes them over).

## Decisions

- Part A: entries of a fused output that depend on no stage are stored once in a unit range after
  the fused ranges, instead of refusing the fusion. Alternative: carry the caller's demand into the
  mapped callee in lowering, a new mechanism across call boundaries and through the forward-helper
  path the maintainer left to #71. The roadmap keeps `fuse_ranges` ("inlining a scalarized callee
  into its mapped range is not something lowering-time deferral can do").
- Part B, several values at one read entry: the gather's output is zeroed where the first scatter
  does not write, and the later scatters add, in the sum's order, as `lower_scatter_sum` does for
  the whole buffer. Alternative: one loop per (scatter, first-or-later) pair storing without zeros,
  which needs two tables per scatter.

- Thresholds: one fraction per operation class that pays at both measured sizes, instead of a
  size-dependent rule. Sine pays up to about 38% at 984 entries but only about 8% at 8,192, and
  `a*b + a` the other way round, so a twentieth is the point where both classes pay at both sizes.
  The libm case and `cheap` are gone.
- Composed tables for a gathered sum of scatters stay unconditional: they paid at every fraction
  (0.82 and 0.91 of the dense buffer's time at 90%). npmpc N=100 grows from 133,543 to 150,941
  bytes for them, with the target tables shared (review). npmpc timings on the kernel whose
  scatters need no table whole: N=12 15.12 -> 14.55 µs, N=100 110.2 -> 93.8 µs (medians of five).
- The values of a gathered scatter are demanded exactly where they land on a read entry (restored
  after review: a stored product under such a scatter was computed at every row).

## Left out

- Sparse compact maps and in-place carry bodies: no benchmark kernel has either (count 0).
- Forward helpers planned by seed support: counts reported, path left to #71 (maintainer, 2026-12-01).
- A gather evaluated inside its reader (`sc.gather(dense, read) * 2.0`) still reads the dense
  buffer. Its reader's loop runs over the gather's entries and evaluates the gather at each, so
  taking the scattered values straight would need the reader to iterate over the scatters instead,
  a different lowering of the reader than the issue's assembly. No benchmark kernel has it: each
  Hessian's assembly gather is stored.
