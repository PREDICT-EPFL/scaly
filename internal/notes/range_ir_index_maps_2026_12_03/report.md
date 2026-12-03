# Static Range IR index maps

Part D of [issue 559](https://github.com/PREDICT-EPFL/scaly/issues/559) compresses
static index maps without adding Range dialect operations. The changes are confined to
`passes/range/index_map.py`, `symbolic.py` and the assigned `rangeify.py` helpers.

`periodic` finds a shared tiled region in a loop's static maps. Rangeify replaces that
region with outer repetition and inner local ranges, leaving its prefix and suffix as
separate regions. Symbolic table folding now evaluates maps over several ranges and
recognizes affine boxes or separates an affine axis from recursively compressed inner
maps. Static selections group independent stores by branch before compressing their
remaining maps. Affine runs and compact tables handle the remainder.

The extra PRIMALC5 addition came from an absent sparse operand. A selection became zero
after range substitution, but its enclosing addition survived. Rebuilding an addition
now removes that masked-out operand. Explicit scatter initializers retain their zero
addition, preserving the sign of zero. Ordinary floating-point arithmetic is unchanged.

## Decisions

- Recognize three repeated tiles before choosing periodic structure. Two arbitrary
  tiles always admit a per-entry slope, so two alone offer no evidence of repetition.
  Affine arrays over existing multidimensional boxes still compress directly.
- Reuse the user-space extractor's bounded-window search, with windows of 2 through
  64 entries at several interior positions. Verify every point of a proposed region.
  Keep the longest region found and stop once it covers 90% of the map. An exhaustive
  search would find more small regions at greater compilation cost.
- Keep maps below 32 entries out of that periodic search. Small affine runs and tables
  avoid extra loop overhead. Removing this cutoff grew LOTSCHD's full assembly beyond
  the default source and changed the established five-entry sparse permutation listing.
- Allow a tile's slope to vary by local entry and compress that slope recursively.
  Sparse membership maps use zero at absent entries, so requiring one scalar slope
  for a whole tile would hide repetition. Splitting local branch regions removes
  inactive entries and often turns the remaining slopes into constants.
- Group points of a static selection by its outermost branch rather than partitioning
  on every predicate at once. The latter includes predicates of inactive branches and
  creates unnecessary groups and tables. Stores are independent; each scalar expression
  keeps its arithmetic order and each branch keeps its original point order.
- Retain the existing affine-run cutoff of four points per piece on average. Tiny
  irregular maps keep their tables rather than generating many loops.
- Fold index expressions of type int64 and Boolean. Ordinary int32 tensor values keep
  their declared dtype rather than being rebuilt with int64 index arithmetic.
- Remove only zeros introduced by a masked-out addend. Applying general arithmetic
  identities here changed explicit scatter signed-zero behavior and invalid constant
  division. The existing regression tests catch both cases.

## Source sizes and operations

These are source-size and structural checks, not execution-time measurements. The
function is `tests.passes.range.test_index_map._kkt("PRIMALC5", False)[0]`, rendered
with `render_c_source(..., lanes=1)`. The default render uses `lower_function`; the
Range render adapts `lanes` to `lower_function_range`'s `vector_width` argument.

| PRIMALC5 full assembly | Before | After |
| --- | ---: | ---: |
| Default C bytes | 31,702 | 31,702 |
| Range IR C bytes | 56,815 | 2,815 |
| Range IR loops | 295 | 8 |
| Range IR kernel index-table entries | 0 | 0 |
| Executed Range IR additions | 287 | 286 |
| Executed Range IR negations | 8 | 8 |

The periodic gather retains index tables of 3, 7 and 4 entries at 5, 12 and 48 stages.
The table lengths and their order are independent of the horizon.

## Checks

All 100 index-map tests, including all 96 full and upper Maros–Mészáros assemblies,
pass with the slow tests enabled. Every assembly matches SciPy and its Range IR source
is no larger than the default source. Before the change, 70 failed and 30 passed.

The Range and IR tests report 33 failed and 443 passed. All failures belong to the
existing tests for calls, carried loops and sparse contractions outside part D.
The established Range IR text listings are unchanged. No assertion, C snapshot or
test-node baseline was edited.

Default C snapshots and import boundary/layer checks report 22 passed and
110 deselected. Ruff formatting and lint, and ty type checking, pass.

Disabling periodic recognition in a separate process makes both periodic table-size
checks fail, with tables of 91 and 343 entries. The perturbation changes no files.

The full Range IR baseline reports 69 failed, 4,408 passed and 1,202 skipped.
The final run reports `48 failed, 4429 passed, 1202 skipped in 48.94s`.
Every remaining failure was present in the baseline. The 21 tests fixed by this change
are the index-map cases. The before/after failure lists are in `results.json`.

The remaining failures cover calls, carried loops and sparse contractions; the current
Range IR test routing and cache behavior; default-only snapshots and code-generation
checks; scalarized constants and initialization of known zeros. The coordinator owns
these parts of the issue. No bufferization or operation-rule change was needed here.
