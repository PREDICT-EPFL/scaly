# Draft: Lower a short static scatter with repeated destinations without row pointers over the whole target

Draft of the follow-up issue left out of #626, not filed. It belongs to Range IR's scatter lowering
(`Rangeify.pullback` in `src/scaly/passes/range/rangeify.py`).

On the chain mass, the generated `setup` and `update` of the multistage PIQP backend carry index
tables that grow with the horizon: 140 entries at N = 15, 365 at N = 40, and at N = 80 three tables
of 725 and one of 335. `solve` carries none. The tables come from the Ruiz column maxima,
`MultistageRuizEquilibration.kkt_column_max`, where each `EntryLoop` is a loop over the stages
between a few short scatter-max over the stages before and after the loop. Some of those short
scatters send several entries to one column.

A static scatter whose destinations repeat lowers through `pullback`, which reduces over a
compressed range of sources per target entry: its row pointers `ptr` have one entry per entry of
the target plus one. On its own, the scatter's target is narrowed to the entries it writes. Placed
between two scans that carry the target, it keeps the whole target as its domain, and the table
grows with the target:

```python
I64 = sc.dtypes.int64
index = lambda values: sc.const(np.asarray(values, dtype=np.int64), dtype=I64)

@sc.function(sc.arg("t", dtype=...), sc.arg("i", sc.TensorType((), I64)))
def step(t, i):
  return (sc.scatter(t, i * 2 + index([0, 1]), sc.const(np.ones(2)), combine="max"),)

@sc.function(sc.arg("b", 724), sc.arg("v", 4))
def f(b, v):
  (out,), _ = sc.scan(step, (b,), (), length=5, index=True)
  out = sc.scatter(out, index([0, 0, 2, 3]), v, combine="max")   # 4 entries, 0 repeated
  (out,), _ = sc.scan(step, (out,), (), length=6, index=True)
  return out
```

Its largest table has 140, 365 and 725 entries for targets of 139, 364 and 724; with one scan or
none, it has 4. Routing the scatters with repeated destinations through the ordered scatter path
brought the chain mass's largest setup and update tables at N = 80 to 81, in a probe during the
review of #626.

Tried in #626 and dropped, in the backend: writing each cluster of the short scatters into its own
slice of the target. It broke the fusion of the loop's scatter and made the tables larger, 1,820
entries at N = 40.

## Example

The function above.

Pin:
- Its largest index table has at most as many entries as the scatter has sources, for targets of
  139, 364 and 724. A test in `tests/passes/range/` checks this and the result against NumPy's
  `np.maximum.at`.
- The largest index table of the chain mass's generated `setup` and `update` (`piqp_scaly`,
  `SPARSE_MULTISTAGE`) stays the same from N = 15 to N = 80, extending
  `test_multistage_solver_keeps_index_tables_independent_of_the_horizon` to them.
- The C snapshots stay byte-identical, or the PR shows the reviewed diff.

Leave free:
- Whether the lowering narrows the reduction's domain to the entries written or takes the ordered
  scatter path.

Out of scope: the multistage backend, which needs no change.
