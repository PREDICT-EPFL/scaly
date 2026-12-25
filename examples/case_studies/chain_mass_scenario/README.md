# The chain-mass scenario problem

The robust scenario MPC problem of a chain of masses from the benchmarks of "Exploiting Multistage
Optimization Structure in Proximal Solvers" (Schwan, Kuhn and Jones, CDC 2025), ported from
[piqp_multistage_benchmarks](https://github.com/PREDICT-EPFL/piqp_multistage_benchmarks) (BSD 2-Clause).

`problem.py` builds the QP for `M` masses, `Ns` scenarios and a horizon of `N` steps. Its size is
`n = nx + nu + Ns ((N - 1)(nx + nu) + nx)` variables, with `nx = 2M` states and `nu = M - 1` inputs:
each scenario is one more rollout of the chain over the horizon, with its own spring constant, and
all of them share the first state and input `(x_0, u_0)`.

```bash
uv run examples/case_studies/chain_mass_scenario/run.py --M 2 --Ns 1                       # multistage_dense_blocks
uv run examples/case_studies/chain_mass_scenario/run.py --M 2 --Ns 2 --backend dense --c-dir c_out
```

`run.py` solves with a backend of `examples/piqp_scaly`, `multistage_dense_blocks` by default, which
factors `Psi` by stages, or `sparse` or `dense`, and with PIQP's own solver of the same kind, and
compares them. With `--c-dir` it writes the solver's C ahead of time.
