# `qp_ipm` example

The generated PIQP 0.7.0 interior-point solver now lives in core Scaly (`scaly.solvers.generated.qp_ipm`)
and is constructed through `sc.solver(problem, "qp_ipm", options={"linear_solver": ...})` with
`"dense"`, `"sparse"`, or `"multistage"` linear solvers.

See [`dense_example.py`](dense_example.py) for a minimal dense QP example:

```bash
uv run examples/piqp_scaly/dense_example.py
```

`reference.py` and `benchmark_problems.py` remain here as shared reference/problem helpers for the
integration tests and benchmarks.
