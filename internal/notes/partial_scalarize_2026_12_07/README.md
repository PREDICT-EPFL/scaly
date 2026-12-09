# Partial scalarization budget (#606)

Operation counts through Range IR, on main `0443e21b` and on the branch of
[#606](https://github.com/PREDICT-EPFL/scaly/issues/606). Run from the repository root on la015:

```bash
PYTHONPATH=. uv run python internal/notes/partial_scalarize_2026_12_07/budget_sweep.py 1000 2000 4096 10000
PYTHONPATH=. uv run python internal/notes/partial_scalarize_2026_12_07/counts.py
PYTHONPATH=. uv run python internal/notes/partial_scalarize_2026_12_07/solve_static.py
```

For main, put an export of main's `src/` first on `PYTHONPATH`.

- `budget_sweep_*.tsv`: executed operations of the race-car N=5 Hessian at one lane, at several
  values of `scalarize_budget`.
- `counts_*.tsv`: executed operations of the benchmark kernels at one lane and the default budget,
  counted with `tests/passes/range/counting.py`. `expensive_calls` counts sines, exponentials and
  the other library calls. Only the race-car Hessians and Unbumpercars C=2 change: fewer
  multiplies, divisions and additions, more selects. The counter fails on Unbumpercars C=4 and
  above on main and the branch alike, so they are not listed.
- `solve_static_*.tsv`: static counts of the multistage sparse PIQP functions (setup, solve,
  update), since the counter fails on them on both trees. The solve function changes: at M=3, N=10
  its multiplies drop from 4,121 to 3,151 and its divisions from 529 to 408.
