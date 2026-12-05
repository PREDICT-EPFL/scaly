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
