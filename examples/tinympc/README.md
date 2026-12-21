# TinyMPC in Scaly

Box-constrained linear Model Predictive Control (MPC) solved with TinyMPC's Alternating Direction Method of Multipliers (ADMM) and generated as standalone C with Scaly.

## Interface

`build_solver` returns a `Solver` named tuple holding a plain `sc.Function` (`{name}_solve`) and input helpers. The infinite-horizon Riccati cache is computed once at code generation and baked into the generated C as constants, so there is no separate `setup` function. Warm-start slacks and duals (`v`, `z`, `vnew`, `znew`, `g`, `y`) pass in as `state` and come back out as `state_next`; `status` is an `int32` `ScalySolveStatus`, `solution` is `(x, u)`, and `info` is `(iter,)`.

Each solve starts with a backward Riccati pass on the current references rather than carrying `d` from a previous solve, which keeps the warm-start state smaller and can differ from upstream TinyMPC's forward-first iteration count by about one iteration.

```python
from tinympc import Settings, build_solver
from tinympc.random_mpc import make_random_mpc
from scaly.codegen import write_module

A, B, Q, R, xref, uref, xmin, xmax, umin, umax = make_random_mpc(nx=10, nu=4, N=10)
solver = build_solver(A, B, Q, R, N=10, settings=Settings(rho=1.0, max_iter=300), name="random_mpc")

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

## Safety filter

`safety_filter.py` keeps a double integrator in the box `|x| <= 1.5`, `|u| <= 2` while a proportional-derivative (PD) controller chases `2 sin(t)` in both positions. At each step the controller's planned inputs are the input reference of an MPC problem with `Q = 0` and `R = 100`. The first filtered input is applied and the warm-start state carries into the next solve.

The solver keeps TinyMPC's conventions. It weights the references by `R + rho`, and its terminal cost is the Riccati solution for `Q + rho I`, which pulls the last state towards zero. The filtered inputs therefore differ from the planned ones even where the plan is safe, and in this episode the input bound and the terminal cost hold the plant near the box. The applied input is the solver's `u[0]` rather than its projection on the box, so the input and the next state meet their bounds to within the primal tolerance of `1e-2`.

The scenario is the safety-filter benchmark of the 2024 IEEE Conference on Decision and Control (CDC) TinyMPC paper, from [mcu-solver-benchmarks](https://github.com/RoboticExplorationLab/mcu-solver-benchmarks), with PD gains of 2.5 instead of 7 and 3. With the benchmark's gains the ADMM stops at its iteration limit on 142 of 180 steps, as the original code does, and the plant leaves the box by up to 0.036.

```bash
PYTHONPATH=examples uv run python -m tinympc.safety_filter
```

```text
180 steps, 11.4 ADMM iterations per step (max 16), 0 unconverged
the solution lies on the input bound at 116 steps and on the state bound at 5
largest |x| 1.501 (box 1.5), largest |u| 2.000 (bound 2.0)
```

The benchmark case `tinympc_safety_filter/solve/scaly` times one generated `solve` of this filter, as the [benchmarks README](../../benchmarks/README.md) describes.

Second-order cone projections, `rocket_landing.py`, and the 52-instance microcontroller benchmark parity suite are tracked in [#601](https://github.com/PREDICT-EPFL/scaly/issues/601).
