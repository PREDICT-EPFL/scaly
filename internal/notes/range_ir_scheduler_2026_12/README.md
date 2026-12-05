# Range IR scheduler development measurements

[Issue #571](https://github.com/PREDICT-EPFL/scaly/issues/571). Both lowerers ran from the same
checkout on CPU 3 of la015 with four effective lanes, `-mno-avx512f`, the performance governor,
and boost off. The measurement lock was absent. Other jobs were running. The one-minute load in
the [run log](raw/run.log) ranged from 11.63 to 18.19. Each cell is the median of five fresh native
processes. Every process passed its numerical oracle check. A later render of the final scheduler
produced byte-identical C for both products and the Hessian.

## Matrix-vector products

| Compiler | Form | Default, µs | Range IR, µs |
| --- | --- | ---: | ---: |
| GCC 13 | Mapped | 36.95 | 27.01 |
| GCC 13 | Explicit product | 105.54 | 37.57 |
| Clang 20 | Mapped | 36.94 | 34.49 |
| Clang 20 | Explicit product | 119.45 | 39.26 |

Both forms load the input directly at four lanes and share each weight across the batch. Both
beat their default-lowering measurements under load. They missed the 26.5 µs reference from
the [earlier quiet run](../range_ir_schedule_2026_12/README.md). The
[process samples and schedules](raw/matvec.json) record the load strides and show zero gather
instructions. An experiment naming the shared input load in each four-row block did not improve
these timings and was dropped.

## Unbumpercars, eight cars

| Lowering | Median, ms | Range, ms | Arithmetic count |
| --- | ---: | ---: | ---: |
| Default | 0.515 | 0.496–0.527 | 976,438 |
| Range IR | 62.069 | 57.914–65.443 | 69,544,694 |

Range IR missed the 5% target. In the [cycle profile](raw/profile-branch.txt), 92.16% of sampled
cycles are on lines 4988–4990 of the generated C. The 256-term dot on those lines depends on
`r_24` and `i_199`. The enclosing loops also bind `r_23` and `i_200`, so they repeat the dot
512 times per `r_24` and `i_199`. The outer map for this body vectorizes across cars. The
map at `it_2` stays scalar because its body calls `ctdt_pose_dot_raw`.

In a [single-process diagnostic](raw/unbumpercars-previous-placement.csv), restoring only the
previous reduction placement in memory reduced the arithmetic count to 1,580,790 and runtime
to 1.516 ms. The oracle check passed. The result isolates the effect of removing that pass.
That sample was still 2.94 times the default median.

## Reproduce

From the repository root, run the timing grid and profile the first process on each side.

```bash
out=$PWD/benchmarks/results/range-ir-scheduler
bash internal/notes/range_ir_scheduler_2026_12/run.sh "$out"
taskset -c 3 uv run --no-sync internal/notes/range_ir_schedule_2026_12/profile_unbumpercars.py "$out" "$out/profile"
```

The profile script verifies that adding debug line information leaves the timed machine code
byte identical. The raw sweep rows are available for the [default lowerer](raw/unbumpercars-main.csv)
and [Range IR](raw/unbumpercars-branch.csv).
