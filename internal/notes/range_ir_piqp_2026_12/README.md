# Multistage PIQP lowering at four lanes

This study covers Example 1 of [#571](https://github.com/PREDICT-EPFL/scaly/issues/571).
The timing driver runs the existing solver test in fresh processes with fresh JIT caches.
Both paths use default lowering for setup. The timer covers the solve's Python lowering
and verification. The byte count covers the entire generated solve translation unit.
CPU time measures compiler work during a shared-machine run. The raw records also give
wall time and load before and after each subprocess.

```sh
SCALY_CC_OPT=-O0 taskset -c 15 uv run internal/notes/range_ir_piqp_2026_12/lowering_time.py
```

## The dense 40-stage profile

The baseline Range IR profile took 197.1 seconds under cProfile, compared with 17.1 seconds
for default lowering. Rangeify's `split` took 116.2 seconds cumulatively, of which 92.9 seconds
went to `periodic` and 11.5 seconds went to affine run detection. The large matrix had 204
rows and columns. Flattening it before staging it turned the two axes and a diagonal
selection into a common periodic-map search over 41,616 points. The affine fallback
repeatedly peeled one row and started the search again. The baseline C was 1,087,938 bytes.
[Profile and raw timing](baseline_profile.txt)

Rangeify now stages a whole flattened dense tensor over its producer's axes. The linear
address still follows the flattened view's storage order. This avoids the large index
search and hundreds of copies of the row loop. An alternative was a search cutoff, which
would still discard the matrix axes and would depend on where the cutoff fell.

The lowering also shares normalization across regular, specialized and nested templates
of the same concrete function. Argument support and varying inputs still belong to the
individual Range graphs. This reuses the expression normalization before specialization,
where the alternatives were caching separate expressions per variant or sharing Range
graphs across contexts. Store inlining stops pricing a candidate at the first read that
rules it out. Evaluating the remaining reads cannot recover that candidate.

Scalarization uses the estimated arithmetic and writes of a plain dense carried body
against the existing unroll budget. The alternative trip-count cutoff counted only the
longest axis and treated a wide copy and a wide reduction alike. The per-graph scalarization
budget still applies. The affine-box helper is public within its pass module, where its
other caller already uses it. Moving it to the symbolic module would broaden that
module's responsibilities.

When a scatter's hit mask already discards an entry, its selected source index can
come from any valid entry. The pullback now checks whether using the index from a
neighbor on one axis preserves every hit. This exposes the diagonal update's
one-dimensional source index while keeping the existing bounds and hit mask. The
alternative is to preserve the zero sentinel between hits, which requires a dense
integer table. The two 40-stage dense factor variants previously each emitted a
41,616-entry table of 125,181 source bytes. Removing the tables brought the generated
solve from 869,804 bytes after the reshape fix to 618,910 bytes.

## Remaining C size

The default lowering emits reusable stage and solver-loop procedures. Range IR
writes the carried stage bodies, factor retry, refinement and solver iteration
into their callers. The factor and solve also have separate support variants.
In the 15-stage sparse comparison the factor and solve groups grow from about
67 KB to 402 KB, and the root grows from 61 KB to 316 KB as code moves out of
separate procedures. See the exact group counts in [procedure_sizes.txt](procedure_sizes.txt).

The existing horizon-invariance test names stage-procedure emission as
[#562](https://github.com/PREDICT-EPFL/scaly/issues/562) work. Destination passing
and elimination of carry copies are [#561](https://github.com/PREDICT-EPFL/scaly/issues/561)
work. Those changes affect bytes in these procedures too. The C-size pin needs
to be checked again when those changes are available.

## Paired runs on la015

Both compilers used four lanes and `-mno-avx512f`. Load shows the one-minute average
before the default test process, before the Range test process, and after the
Range process exited. The raw output includes all three load averages and elapsed
and process CPU time for both lowerings. [Raw paired runs](lowering_time.txt)

| Stages | Backend | CPU ratio | Wall ratio | Default C bytes | Range C bytes | Load |
| ---: | --- | ---: | ---: | ---: | ---: | --- |
| 15 | Sparse | 2.07 | 1.96 | 504,262 | 834,492 | 33.52 → 30.83 → 27.71 |
| 15 | Dense | 1.42 | 1.87 | 484,599 | 609,088 | 25.17 → 31.56 → 37.58 |
| 40 | Sparse | 1.71 | 0.98 | 515,129 | 674,067 | 37.58 → 38.50 → 33.52 |
| 40 | Dense | 1.18 | 0.69 | 492,815 | 618,910 | 22.74 → 24.85 → 25.17 |

All four wall ratios in this run met the time pin. The 15-stage sparse CPU ratio
was above 2×. Three repeats gave CPU ratios of 2.23×, 2.25× and 2.22× and wall
ratios of 2.90×, 1.52× and 2.10×. A further pair after the test suites finished
gave 2.40× CPU and 2.49× wall at load 12.12 → 11.26 → 13.14. The time pin for
15-stage sparse and the C-size pin for all four cases remain open.
[Raw sparse repeats](lowering_time_15_sparse_repeat.txt) · [Pair after tests](lowering_time_15_sparse_after_tests.txt)

The 15-stage sparse profile after the first group of fixes spends 13.6 seconds
cumulatively in expression normalization, 10.3 seconds in rangeify, and 6.0 seconds
in scheduling. The profile counts 37 template builds and 12 procedures that reach
scheduling. The scalarization entry also includes template builds triggered by
partial evaluation, so those times overlap. [Sparse profile](sparse_15_profile.txt)

## Numerical comparison

Both lowerings returned solved status and 10 iterations on all four cases and passed
the existing PIQP comparison with absolute tolerance `1e-8`. The paired solutions
differed by at most `1.94e-11` at 15 stages and `7.98e-12` at 40 stages. The test's
tolerance and exact solver decisions define equivalence here, consistent with the
issue's permission to reassociate a promoted reduction across lanes.

In both 15-stage initial solves the right-hand side and the regular-stage factor
blocks agree bit for bit. The first differing factor entry is the final Cholesky
pivot of the last stage, `L_tail[8, 8]`, before substitution, off by about `2e-15`.
The default C accumulates the pivot dot product serially. Range IR promotes the
carried dot product and combines four lane accumulators before subtracting the sum
and taking the square root. At 40 stages the initial factors, initial solution and
first Newton iteration's solution were bitwise equal in both backends. The trace
on the final code first differs at the same last-stage pivot in Newton iteration 8.
The following substitution is the first to change the primal iterate. The traced
solves also passed the PIQP test. Their instrumentation changes the C byte counts.
[Initial probes](initial_kkt.txt) · [Other initial probes](initial_kkt_other_cases.txt) · [Iteration traces](kkt_trace.txt)

## Verification

Ruff formatting, Ruff lint and strict `ty` passed. The Range IR runs at widths 1, 4
and auto each reported 3,424 passed, 18 skipped and the 11 known Part C failures.
The default suite reported 6,101 passed, 18 skipped and the same 11 failure IDs.
All 11 C snapshots passed. The Range IR multistage integration tests reported
36 passed and two default-only skips with PIQP required.

The regression test checks that a flattened producer retains its two axes and its
diagonal update needs no matrix-sized index table. It also compares diagonal and
off-diagonal reads with NumPy. Restoring either old compiler rule made its
corresponding structural assertion fail. The Range pass package grew from 4,236
to 4,278 lines.

## Part E after the scheduler changes

`partial_reduce` emits independent scalar accumulators for each lane of a
`max` or `min`. It tracks the input index for each accumulator, merges the
partial results in input order to preserve NaN and signed-zero semantics, and
handles the tail. Splitting a contiguous load can hide accumulator latency
without repeating a computed expression. A dense extremum of a computed expression
now keeps one accumulator. Compressed and loaded carried reductions keep their
existing lane schedules. A true vector extrema accumulator with index tracking
would also have to preserve ordering, and would require a bufferization change.

In the 15-stage sparse solve, the baseline contains 108 extrema splits.
Applying the scheduler change alone removes all 108. Separately, 69 lane
helpers use the floating-point `SELECT` blend introduced in Part B. Their
definitions occupy 87,873 bytes before Part E and 87,616 bytes after it.
The helpers operate on separate elementwise stores. A render with only the
scheduler fixes removed 302,574 bytes from this case.

Turning off runtime floating-point blending in a separate build saved
about 100 KB of C on each 15-stage solve. In alternating native runs on
CPU 3, blending made the sparse solves 8–13% faster and the dense solves
4–6% slower across three pairs. Each fresh process checked the primal
solution against PIQP and took the median thread CPU time across seven
batches of 400 native calls. One-minute load was 16.4–16.7. The experiment
measures the combined effect of the helpers and the changed schedules.

A caller now has to fit the graph-wide scalarization budget before it
partially evaluates a pure call. A sparse signature can still enable local
expansion within budget. The scheduler's layout-copy check now uses the
expanded graph's structure. Loops and calls leave it rolled, unless scalar
lowering was requested. A straight-line callee keeps the surrounding layout
copies scalar so that reorder folding can absorb them into its accesses.
Keeping the sparsity hint on rolled graphs blocked vectorization of copies
around callees that could never absorb them. Admitting those callees for
partial evaluation also duplicated them. The baseline 15-stage sparse C had
one call to `eval_P_x`. The new C has six. Each of the two KKT solve variants
recovers one call, and the kernel recovers three.
The scalarization change removes a further 135,640 bytes in the same
render-only comparison.
The measured calls into the partial evaluator for `eval_P_x` drop from
seven to two. The direct evaluations account for 43–52 ms of CPU time before
and 7–11 ms after. The consult's 8.9-second estimate needs a wider attribution.
The two render-only repeats of the entire sparse lowering took 14.67 and
16.99 CPU seconds before Part E, and 14.10 and 8.79 CPU seconds after.
One-minute load was 15.9–19.8.

The eight-lane staging path now requires a byte stride of at least 128 for
its cache-set rule. A power-of-two stride of 64 bytes, the line size on la015,
walks all the sets. A stride of 128 bytes or more can skip sets. Sufficient
reuse still permits staging at shorter strides. The four-double test case
keeps its 32-byte stride, and the existing 4,096-byte matvec still stages at
eight lanes. A target-specific cache description could supply the floor
when the target exposes those parameters.

### Four-lane lowering

Each pair ran on CPU 3 of la015 with `-mno-avx512f`, the performance governor
and boost off. Load is the one-minute average before default, before Range IR
and after Range IR. The timing includes lowering and verification. The C sizes
cover the complete solve translation unit.

| Case | Run | Default / Range wall seconds | Wall ratio | CPU ratio | Default C bytes | Range C bytes | Load |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 15 sparse | Before | 8.25 / 10.71 | 1.30× | 1.30× | 504,262 | 1,297,767 | 15.93 / 14.68 / 9.67 |
| 15 sparse | After | 8.34 / 14.18 | 1.70× | 1.78× | 504,262 | 859,553 | 9.16 / 12.60 / 11.94 |
| 15 dense | Before | 5.61 / 7.92 | 1.41× | 1.41× | 484,599 | 1,081,348 | 9.67 / 8.88 / 6.44 |
| 15 dense | After | 5.75 / 9.79 | 1.70× | 1.68× | 484,599 | 726,357 | 11.94 / 11.35 / 13.15 |
| 40 sparse | Before | 5.09 / 9.13 | 1.79× | 1.79× | 515,129 | 1,170,639 | 6.44 / 5.91 / 6.97 |
| 40 sparse | After | 10.28 / 14.17 | 1.38× | 1.56× | 515,129 | 821,864 | 13.15 / 15.31 / 16.01 |
| 40 dense | Before | 8.41 / 8.87 | 1.05× | 1.06× | 492,815 | 1,092,031 | 6.97 / 9.60 / 8.88 |
| 40 dense | After | 8.98 / 10.96 | 1.22× | 1.29× | 492,815 | 736,618 | 16.01 / 17.84 / 17.29 |

All four Part E pairs meet the 2× time limit at the observed loads. The
primal solutions differ from the default lowering by at most `2.21e-11`,
and both paths agree with PIQP on solved status, 10 iterations and primal
solution within the test's `1e-8` absolute tolerance.

A second set of pairs ran one case at a time on CPU 7. The driver passed
`-O0` to the C compiler to shorten the untimed build. All C sizes matched
the first run. Both sparse baselines exceeded 2× in this repeat. All four
Part E pairs cleared it again.

| Case | Before wall / CPU ratio | Before load | After wall / CPU ratio | After load |
| --- | ---: | --- | ---: | --- |
| 15 sparse | 2.24× / 2.24× | 7.76 / 8.94 / 7.76 | 1.91× / 1.91× | 7.76 / 7.59 / 6.96 |
| 15 dense | 1.80× / 1.76× | 6.96 / 6.35 / 8.46 | 1.37× / 1.31× | 8.46 / 11.44 / 15.44 |
| 40 sparse | 2.07× / 2.09× | 15.44 / 14.88 / 14.01 | 1.60× / 1.60× | 14.01 / 13.12 / 12.03 |
| 40 dense | 1.67× / 1.67× | 12.03 / 12.83 / 14.01 | 1.38× / 1.36× | 14.01 / 15.39 / 16.87 |

### C that remains

The C-size pin remains open. Part E removes 349–438 KB from the Range IR
translation units. They exceed the default's size by 242–355 KB.

Scalar copy loops and zero-trip loops account for an extra 79–89 KB across
the four cases. This count includes copy loops with integer index setup and
counts a zero-trip copy once. It excludes vector copy helpers. For 15 sparse,
there are 621 scalar copy loops against the default's 25. The Range IR
copy-or-zero-trip total is 89,888 bytes against 2,537. Destination passing and
carry reuse in [#561](https://github.com/PREDICT-EPFL/scaly/issues/561) address
this part of the gap.

Range IR also puts carried bodies and conditions inline in each specialization.
At 15 sparse, `factor_kkt_16_support_raw` and `factor_kkt_16_raw` each have a
68,384-byte body with 93% line similarity. The KKT solve variants each have
about 103 KB of body and 96% line similarity. Default lowering puts the
factor and refinement bodies, their conditions and the solver iteration in
separate procedures. The two support variant bodies alone add about 150 KB
over their default counterparts in the 15-stage sparse C. They include
copies, so this figure overlaps the copy-loop count. The 69 blend helpers
add a separate 88 KB of definitions. The remaining gap is larger than the
consult's estimate of 100–130 KB, and eliminating copies alone cannot close it.
The bodies can be shared by outlining the carried loops and conditions.
That work still needs an explicit downstream pin.

### Native kernel timings

`range_ir_scheduler_2026_12/run.sh` used CPU 3, four lanes, boost off and five
fresh processes per cell. Each process passed the oracle. The one-minute
load at the run boundaries was 6.96–14.26.

| Kernel | Compiler | Default median, µs | Range IR median, µs |
| --- | --- | ---: | ---: |
| Mapped matvec | GCC 13 | 26.89 | 26.42 |
| Explicit product | GCC 13 | 128.16 | 26.27 |
| Mapped matvec | Clang 20 | 26.91 | 27.89 |
| Explicit product | Clang 20 | 153.84 | 25.73 |
| Eight-car Unbumpercars Hessian | GCC 13 | 406.20 | 468.81 |

Load changed from 6.96 to 14.26 during the Range IR Hessian samples.
Replaying the same binaries in alternating order on CPU 3 kept the load
between 14.28 and 14.47. In five fresh processes per side the medians
were 514.02 µs default and 459.32 µs Range IR for the Hessian, and 37.13 µs
default and 36.78 µs Range IR for the Clang mapped product. The Hessian
and both products have the same generated C hashes as before Part E.

### Checks

Ruff formatting, Ruff lint and strict `ty` passed. The selected Range IR
suite passed 3,443 tests and skipped 18 at each width, 1, 2, 4, 8 and auto.
The Range IR multistage integration suite passed 36 tests with two
default-only skips. The default suite passed 6,120 with 18 skips.
All 11 default snapshot checks passed.

The regression cases keep the same collected test IDs. The computed
extremum expects a single step-one reduction. The small sparse callee
keeps a call in an over-budget caller, and the rolled sparse callee's
scalar-kernel flag stays false. The eight-lane contraction with a 32-byte
stride expects direct reads. The old rule for each case made the new
assertion fail. At four lanes a straight-line sparse callee still absorbs
its input and output layout copies.

`schedule.py` grew from 588 to 597 lines and `scalarize.py` from 653 to 655.

The hash corpus passed 421 tests with one skip. Of 984 existing source
hashes, 19 changed. The two 15-stage PIQP solve renders and the three sparse
`tables_15_solve`, `tables_40_solve` and `tables_80_solve` renders changed
at widths 1, 4 and 8. At width 1 only scalarization changes. At widths 4
and 8 the computed extrema also keep one accumulator. Rolled Cholesky
at order 18 and LDL at order 15 changed at widths 4 and 8 because the
scheduler can widen copies around rolled callees. Restoring the old sparse
flag restored their four baseline hashes. The short-stride matvec adds one
render at all three corpus widths.
