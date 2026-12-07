# TinyMPC in Scaly

Box-constrained linear Model Predictive Control (MPC) solved with TinyMPC's Alternating Direction Method of Multipliers (ADMM) and generated as standalone C with Scaly.

## Interface

`build_solver` follows the same `Solver` convention as `examples/piqp_scaly`: plain `sc.Function` entry points, explicit warm-start state passed in and returned, `int32` `ScalySolveStatus`, and grouped `solution` / `info` outputs. Because TinyMPC's infinite-horizon Riccati cache is computed once at code generation and baked in as constants, there is no separate `setup` function.

```python
from tinympc import Settings, build_solver
from tinympc.random_mpc import make_random_mpc
from scaly.codegen import write_module

A, B, Q, R, xref, uref, xmin, xmax, umin, umax = make_random_mpc(nx=10, nu=4, N=10)
solver = build_solver(A, B, Q, R, N=10, settings=Settings(rho=0.1, max_iter=200), name="random_mpc")

state = solver.zero_state()
status, state, (x, u), (iters,) = solver.solve(
    state,
    solver.values(x0=xref[0], xref=xref, uref=uref, xmin=xmin, xmax=xmax, umin=umin, umax=umax),
)

write_module(solver.solve, "generated")  # random_mpc_solve.c and random_mpc_solve.h
```

Pass `fixed_bounds={"xmin": xmin, "xmax": xmax, "umin": umin, "umax": umax}` to bake constant bounds into the generated C and omit them from runtime inputs.

Run the closed-loop script from the repository root:

```bash
PYTHONPATH=examples uv run python -m tinympc.random_mpc
```

Second-order cone projections, `safety_filter.py`, `rocket_landing.py`, and the 52-instance microcontroller benchmark parity suite are tracked in [#601](https://github.com/PREDICT-EPFL/scaly/issues/601).
