# Partial scalarization budget (#606)

Executed operations at one lane, counted with `tests/passes/range/counting.py`, on main `0443e21b`
and on the branch of [#606](https://github.com/PREDICT-EPFL/scaly/issues/606). Run from the
repository root on la015:

```bash
PYTHONPATH=. uv run python internal/notes/partial_scalarize_2026_12_07/budget_sweep.py 1000 2000 4096 10000
PYTHONPATH=. uv run python internal/notes/partial_scalarize_2026_12_07/counts.py
```

For main, put an export of main's `src/` first on `PYTHONPATH`.

- `budget_sweep_*.tsv`: the race-car N=5 Hessian at several values of `scalarize_budget`.
- `counts_*.tsv`: the benchmark kernels at the default budget. Only the race-car Hessians and
  Unbumpercars C=2 change. The counter fails on Unbumpercars C=4 and above on main and the branch
  alike, so they are not listed.
