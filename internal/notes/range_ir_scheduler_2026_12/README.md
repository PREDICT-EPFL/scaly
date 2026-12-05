# Range IR scheduler development measurements

[Issue #571](https://github.com/PREDICT-EPFL/scaly/issues/571). Both lowerers ran from the same
checkout on CPU 3 of la015 with four effective lanes, `-mno-avx512f`, the performance governor,
and boost off. The measurement lock was absent. Other jobs were running. The one-minute load in
the [run log](raw/run.log) ranged from 11.63 to 18.19. Each cell is the median of five fresh native
processes. Every process passed its numerical oracle check. A later render after the sparse layout fix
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

## Placement follow-up after the Part A2 merge

The repeated dot is inside two reductions in private store `t_209` of the mapped body that becomes
`it_7`. At rangeify it depends on a flattened seed coordinate through its quotient. The enclosing
term uses the remainder of the same coordinate. Both uses name the same Range IR axis, so
`ending_ranges` sees no unrelated enclosing axis to remove. The dot and its free ranges are
unchanged by store inlining and scalarization. The scheduler splits the coordinate into separate
quotient and remainder axes. This exposes the dot's independence from the remainder and from
the enclosing 256-term reduction. The [Range IR trace](raw/placement-followup/range-trace.log)
records the dot before and after the split.

The scheduler now materializes such a reduction over just its free axes, before choosing lanes.
This rule covers positive dense enclosing extents. Bufferization can already hoist a reduction
when its free axes are bound before any unrelated loop. A possibly empty enclosing loop can
guard reads and precludes materialization outside it. The focused test checks the placed store,
its four-lane contraction schedule, and its numerical result. Disabling placement made both
widths fail at the missing store. [Perturbation output](raw/placement-followup/perturb.log).

Both lowerers ran on CPU 3 with the same four-lane recipe as the first run. The one-minute load
was 23.90–29.84 at the sweep boundaries and 22.91–23.58 during profiling. All five processes
on each side passed the oracle check. [Run log](raw/placement-followup/run.log).

| Lowering | Median, µs | Range, µs | Floating arithmetic per car |
| --- | ---: | ---: | ---: |
| Default | 529.47 | 501.75–555.96 | 976,438 |
| Range IR | 1,010.86 | 1,005.36–1,265.74 | 1,580,795 |

Range IR is 1.91 times the default median and remains above the 5% runtime limit. The formerly
repeated inner dot is now a four-row contraction at lines 5156–5201. The new cycle samples show
three other costs.

- Line 5236 accounts for 22.95% of sampled cycles. It evaluates the same derivative coefficient
  across all 256 output rows of the contraction. The coefficient depends on the two seed
  groups and 128 hidden units. Its seven multiplies, division, and subtraction run 65,536 times
  per car. The default C computes the coefficient 256 times at lines 1605–1618 and then loads it
  in the contraction. This site alone repeats 65,280 divisions and 65,280 subtractions.
- Lines 588, 617, and 4933 account for 19.83% together. They load shared weights in three
  256-term contractions with one output accumulator at a time. The default C uses four
  independent accumulators for comparable contractions, including lines 657–666.
- Lines 5259 and 5261 account for 10.32% together. A separate transposed weight product uses
  the 128-term reduction as its inner loop and reads weights with a stride of 256 doubles.
  Lines 1650–1658 of the default C walk those weights contiguously across output rows.

Lines 5212–5238 show that the repeated coefficient runs under each of two seed groups. The
256-fold duplication comes from the output-row loop within each group. The product at line
5261 has no seed loop. The profile points first to materializing the coefficient and to
contraction loop order. It gives no evidence that seed narrowing would remove these costs.

| Floating op per car | Default | Range IR |
| --- | ---: | ---: |
| Add | 482,795 | 488,683 |
| Multiply | 489,938 | 956,794 |
| Divide | 1,616 | 67,420 |
| Subtract | 863 | 66,667 |
| Square root | 1,160 | 1,160 |

[Default counts](raw/placement-followup/ops-main.json), [Range IR counts](raw/placement-followup/ops-branch.json),
[default hot lines](raw/placement-followup/hot-lines-main.txt), [Range IR hot lines](raw/placement-followup/hot-lines-branch.txt),
[default profile](raw/placement-followup/profile-main.txt), and [Range IR profile](raw/placement-followup/profile-branch.txt).

Pass `hessian` as the second argument to `run.sh` to repeat only the Hessian sweep. To count
operations for the two routes, use the same study `PYTHONPATH` and environment as `run.sh`,
then run `uv run --no-sync internal/notes/range_ir_scheduler_2026_12/hessian_ops.py` with
`SCALY_STUDY_RANGE_IR` set to zero and one. Each total matches the eight-car dispatch count
reported in the sweep CSV.

## Contraction follow-up

The unit-stride reductions at the earlier profile's lines 588, 617, and 4933 were visible
in Range IR. Each sat inside a store that also applied a bias or an activation. The register
block rule expected the store value itself to be a reduction. It now recognizes a dense dot
inside the store's expression, computes four accumulators, and evaluates the final expression
for each output. This also blocks the rows in the scalar map that calls `ctdt_pose_dot_raw`.

The product at lines 5259–5261 also had a final scale. Its shared weights have stride 256
along the reduction and stride one across outputs. The scheduler required an inner vector
axis for this rule, so the active car map excluded it. It now keeps the car lanes and
interchanges the reduction with the scalar output-row loop. That walks the weights
contiguously. A private accumulation buffer holds the dot when the store has a final
expression.

The coefficient at line 5236 has the same dependency gap as the earlier dot. It depends
on the seed group and reduction coordinate, and the output row loop repeats it. Invariant
placement now includes reductions, floating divisions, and expensive math and the
expressions that contain them. It places an expression over just its free axes and uses the
shorter loop context when examining its operands. The rule requires nonempty dense enclosing
ranges. Cheap indexing arithmetic stays inline. [Range IR traces before](raw/contraction-followup/trace-before.log)
and [after](raw/contraction-followup/trace-after.log).

Both lowerers ran on CPU 3 with four lanes, `-mno-avx512f`, the performance governor, and
boost off. The one-minute load was 3.60–4.76 at the sweep boundaries. All five fresh
processes for each lowerer passed the oracle. [Run log](raw/contraction-followup/run.log).

| Lowering | Median, µs | Range, µs | Floating arithmetic per car | Divisions per car |
| --- | ---: | ---: | ---: | ---: |
| Default | 402.99 | 401.98–403.05 | 976,438 | 1,616 |
| Range IR | 352.94 | 352.83–485.93 | 982,517 | 1,626 |

The Range IR median is 12.4% faster and clears the 5% limit. Its four other processes ran
between 352.83 and 358.08 µs. Division count fell from 67,420 per car to 1,626.
[Default timings](raw/contraction-followup/unbumpercars-main.csv),
[Range IR timings](raw/contraction-followup/unbumpercars-branch.csv),
[default counts](raw/contraction-followup/ops-main.json), and
[Range IR counts](raw/contraction-followup/ops-branch.json).

The focused tests pin the four accumulator updates through an activation, the contiguous
output-row loop under the reduction in a mapped transpose, and the placement and division
count of a coefficient that varies over fewer axes. Each test failed when its rule was
disabled. [Activation test](raw/contraction-followup/perturb-epilogue.log),
[transpose test](raw/contraction-followup/perturb-transpose.log), and
[coefficient test](raw/contraction-followup/perturb-coefficient.log).
