# Affine indices in stage derivatives

The first version recovered rows inside widening by looking for division and
remainder in flat index expressions. It left scalar copies untouched, changed
unrelated kernels, and took lanes away from copies whose recovered rows were
shorter than the widening threshold.

`LowerCtx.emit_domain` now takes the largest aligned box at each step through a
contiguous demanded interval. It computes the store and its value from the box
coordinates. Static gathers keep their flat index-map traversal, as do demands
that are not contiguous. In the Fatrop chain, the offset-three slices take a
partial first row and six full rows. Six slices read through a reshape that
still gives lowering a `/18`. The existing arithmetic pass folds it once the
row and column have their own bounds. Widening's row splitter, its block splice,
and the extra carry rule in arithmetic folding are gone.

For each output buffer, all stores must have the same positive stride along the
candidate axis. The farthest offsets at iteration zero must differ by less
than that stride, including offsets reached by nested constant loops. Enclosing
variables may shift the window by the same amount for every store. The batch
marker still permits strides greater than one. When the window rule was
first added, removing the marker check widened four-accumulator contraction
blocks in unbumpercars C = 8. When the seed axis is the only output loop, the
reduction scheduler keeps it intact so widening can use it. A strided batch
axis gets lanes only when its inner loops stay scalar under the usual widening
rules.

## Fatrop paper chain, M = 6

[Issue #71](https://github.com/PREDICT-EPFL/scaly/issues/71) uses the
three-dimensional chain with six free masses, 39 states and 25 shooting
intervals. The probe builds both oracles through `DiscreteOCP.stage_problem()`.

```sh
uv run --no-sync internal/notes/issue71_affine_derivatives_2026_12/measure.py \
  .venv/affine-main-probe --probe-only --masses 6 --base-ref origin/main --head-ref b3228e16
uv run --no-sync internal/notes/issue71_affine_derivatives_2026_12/measure.py \
  .venv/affine-boxes-probe --probe-only --masses 6 --base-ref b3228e16 --head-ref HEAD
```

Each entry below gives the number of loops with integer `/` or `%` over the
number of loops of that kind. Operators in a lane helper count against the
widened loop. Elsewhere, each operator counts against its nearest scalar loop.
The probe excludes the C preprocessor's remainder expressions for lane tails.
`build.json` lists the procedure and range of each affected loop.

| Revision | Jacobian widened | Jacobian scalar | Hessian widened | Hessian scalar |
| --- | ---: | ---: | ---: | ---: |
| `origin/main` | 7 / 41 | 74 / 260 | 34 / 146 | 315 / 455 |
| `b3228e16` | 0 / 35 | 74 / 272 | 0 / 138 | 273 / 583 |
| Demanded boxes | 0 / 35 | 74 / 272 | 8 / 146 | 273 / 603 |

On `origin/main`, the widened Jacobian divisions come from six copies of
strided slice data in the forward helper and the mapped output layout copy.
Of the 34 widened Hessian loops on main, two walk 756 entries through `/18`
and `%18`. The earlier nest lowering already removes those two divisions.
This change addresses 24 demanded slices through `/6` and `%6`, six of which
also use `/18`. The first version counted zero widened Hessian divisions in
part because it made the eight scatter loops scalar.

The eight remaining widened Hessian loops are the `/3` copies and additions
in `lower_scatter_sum` at `i_t49`, `i_t98`, `i_t378`, `i_t503` and each
range's `_2` variant. They skip three unused adjoint components per link.
They remain until the scatter work in [#427](https://github.com/PREDICT-EPFL/scaly/issues/427)
lands. [#532](https://github.com/PREDICT-EPFL/scaly/issues/532) also changes
this code.

The remaining scalar loops with integer division or remainder have these
sources.

| Oracle | Loops | Cause |
| --- | ---: | --- |
| Jacobian | 74 | The `seed_*` regions decode packed seed support, split between the ordinary differential equation and step forward helpers. |
| Hessian | 177 | Division by 39 decodes the direction in flat demanded or recovery loops. Some loops also use remainder by 39 and decode coordinates within the selected slice. |
| Hessian | 50 | Division by 21 advances the direction in 21-entry strips used by slices and by the copies that scatter them back. |
| Hessian | 35 | Division by 18 advances the direction or row of an 18-entry strip. Some reads and stores also divide by 3 or 6 to reach a component group. |
| Hessian | 11 | Division by 3 advances past gaps between groups of three components in scatter stores, accumulation, and zero fill. |

## Unbumpercars C = 8

The Hessian C grows from 266,623 to 266,945 bytes and has 40 emitted lane
helpers instead of 39. The header is byte-identical and caller workspace is
304,640 bytes on both revisions.

- `i_t33` has lanes over its 128-entry inner loop, with contiguous reads
  and stores, as on `b3228e16`. The window rule also proves the four outer
  batch entries independent, but the inner loop takes priority.
- `i_t43` uses one flat widened loop, as on `origin/main`. The loop uses `%2`
  to read two repeated coefficients and writes four consecutive values.
  The old splitter emitted two scalar loops of length two.
- `i_t18` and `i_t21` each use one widened 196-entry loop with `/7` in its
  source index, as on `origin/main`. `gather.py::lower_scatter_sum` emits
  those flat loops with the `/7` already present. The removed widening
  splitter used 28 rows of seven entries on `b3228e16`. Emitting those rows
  at the source belongs to [#427](https://github.com/PREDICT-EPFL/scaly/issues/427).

## Checks and measurement

The tests compare the emitted functions with NumPy. They cover 17 forward
seeds at four lanes for 1, 2, 3, 4, 5 and 8 output rows, an offset-three demand
with two partial rows, nested overlapping stores, and a flat 1,000-entry copy
whose rows have two entries. A batched copy also checks that a unit-stride
12-column loop keeps its four lanes inside a 16-entry batch. On `b3228e16`,
the demanded slice used one flat range, the nested stores wrote 12 wrong
entries, the flat copy had no lanes, and all seed cases except four output
rows had no widened seed loop.

`--probe-only` emits C without compiling it. Use `--check-only --masses 6`
to compile the C and compare it with the CasADi reference without timing.
For timing, the script takes `~/.scaly-measuring`, pins CPU 3, and reports
revision medians and the 912 microsecond target. This comparison used only
the probe. See the [benchmark protocol](../../../benchmark_protocol.md#kernel-comparisons).
