# Draft: Keep the index tables of the multistage setup and update independent of the horizon

Draft of the follow-up issue left out of #626, not filed. It depends on #624 (Range IR as the
default lowering).

On the chain mass, `setup` and `update` of the multistage PIQP backend still carry index tables
that grow with the horizon, even though #626 runs every repeating loop over stored entries as an
`sc.scan` over the stages. `solve` carries none at any horizon.

The two largest tables have `n + p + m + 1` entries: 140 at N = 15, 365 at N = 40, the size of a
row-pointer table over every column of the KKT matrix. The investigation in #626 traced them to the
Ruiz column maxima, `MultistageRuizEquilibration.kkt_column_max`, where each scatter-max is an
`EntryLoop`: a loop over the stages plus two short scatters, of the stages before and after it.
The diagnosis was that Range IR lowers the short scatters as a segment reduction whose row pointers
span the whole target. This is not confirmed: one short scatter-max into a 500-entry target, or two
chained ones, emit no table larger than the scatter, so the cause lies in how these scatters
combine with the loop over the stages.

Tried in #626 and dropped: writing each cluster of the short scatters into its own slice of the
target. It broke the fusion of the loop's scatter and made the tables larger, 1,820 entries at
N = 40.

`internal/notes/multistage_stage_kernels_2026_12_11/tables.py` reproduces the tables:

```
uv run internal/notes/multistage_stage_kernels_2026_12_11/tables.py 15 40 80
```

## Example

Pin:
- The generated C of the chain mass's `setup` and `update` (`piqp_scaly`, `SPARSE_MULTISTAGE`) has
  a largest index table that stays the same from N = 15 to N = 80. This extends
  `test_multistage_solver_keeps_index_tables_independent_of_the_horizon` to `setup` and `update`.
- A small reproduction of the lowering that emits the tables is a test in `tests/passes/range/`,
  differential against NumPy.

Leave free:
- Whether the fix is in the lowering or in how `EntryLoop` builds the scatters.

Out of scope: `solve`, which carries no growing table since #626.
