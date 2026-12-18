# Neural process MPC on the Furuta pendulum

The model-predictive controller from *Neural Process Model Predictive Control* (Waibel, Mello Rella,
Jones; European Journal of Control, 2026). A conditional neural process is meta-trained across a
family of Furuta pendulums; at deployment its encoder turns a short open-loop context trajectory
into a four-number latent code, and its decoder — conditioned on that code — is the one-step
dynamics model inside a nonlinear MPC that swings the pendulum up and holds it upright.

Reference implementation: <https://github.com/PREDICT-EPFL/neural_process_mpc>. Only the controller
is reproduced here; the training pipeline, the dataset generators and the hardware driver are out of
scope.

## Why it is in the suite

The other three problems cover analytic dynamics over a horizon (`race_cars`), neural dynamics
without a horizon (`unbumpercars`, a one-step filter mapped over cars) and a large sparse structured
NLP (`chain`). This is the missing combination: **a dense neural network evaluated at every node of
a prediction horizon**, which is the shape most deployed learning-based MPC actually has.

It is also the one problem whose reference implementation states a limit in its own paper. The
authors report a 20 ms sampling time, 10–20 ms measured solve times, and that they shrank the
decoder to two layers of 32 units — "NP dimensions are chosen as small as possible while providing
the necessary performance" (§5.3). With 65 decision variables there is almost no linear algebra for
the solver to do, so function evaluation is most of the solve, and the interesting question is not
whether a kernel is faster but how much network fits inside the real-time budget.

## Formulation

State `x = (θ, φ, θ̇, φ̇)` with θ = 0 upright and θ = π hanging, φ the arm angle; input `u = τ`, an
arm torque. `dt = 0.02`, horizon `N = 12`.

Their `FurutaDynamics` docstring lists the state order as `(θ, θ̇, φ, φ̇)`; the code and the paper
both use `(θ, φ, θ̇, φ̇)`. The docstring is wrong and the code is followed.

### The learned model

Decoder features are `(sin θ, cos θ, θ̇, φ̇, τ)`, scaled elementwise, concatenated with the length-4
latent code, then `9 → 32 → 32 → 2` with sigmoids on the two hidden layers, a bias on the last, and
the output rescaled. The full one-step map closes the position rows by explicit trapezoidal
integration (paper eq. 17):

```text
x_next = x + [ dt * (x[2:4] + Δx_vel / 2),  Δx_vel ]
```

### The optimal control problem

Decision variables are blocked rather than interleaved, so both VMAP windows stride cleanly and
there is no dead trailing control:

```text
z = [ x_0 … x_N (4 each) | u_0 … u_{N-1} (1 each) | s ]     4(N+1) + N + 1 = 65 at N = 12
```

Cost, with `χ = (2 sin(θ/2), φ, θ̇, φ̇)` — the half-angle lift makes every upright configuration cost
the same, since `(2 sin(θ/2))² = 2(1 − cos θ)`:

| term | weights |
|---|---|
| stage, `Σ_{i<N} χ_iᵀ Q χ_i + R τ_i²` | `Q = diag(2.5, 1.5, 0.005, 0.01)`, `R = 1` |
| inter-stage, `Σ_{i<N} Δx_iᵀ Q_Δ Δx_i` | `Q_Δ = diag(0, 0, 0.05, 0.125)` |
| terminal, `χ_Nᵀ P χ_N` | `P` from the Riccati solve below |
| slack penalty | `1000 · 0.5 · (s² + s)` |

Constraints: the `4N` dynamics equalities; `φ_i ∈ [−2, 2]` at all `N+1` nodes, softened by the
single slack with `s ∈ [0, 5]`; `τ_i ∈ [−0.05, 0.05]`; and the initial state, imposed as a ±1e-3
band of inequalities rather than an equality, as theirs is.

`P` solves the discrete algebraic Riccati equation for the learned dynamics linearized at the upright
equilibrium with `Q_f = diag(1, 10, 0.1, 0.1)` and `R_f = 1`. Their code takes `A`, `B` from
`torch.autograd`. `terminal_P` takes them from the Jacobian of Scaly's stage function instead, which
removes the torch dependency.

Both the dynamics and the per-stage cost use `sc.vmap`. Using VMAP for the cost is not cosmetic: written
as a Python loop over stages it unrolls, which grows the Lagrangian Hessian's generated source
linearly in the horizon and, past roughly 75 stages, exceeds the Program IR passes' recursion depth
during lowering.

### The parameter vector

At the shipped decoder width, both generated backends accept the same 1427-entry runtime vector:

```text
p = [xstart (4) | pw (1396) | dt (1) | cost (10) | P (16)]
```

The cost block contains the four state weights, four inter-stage weights, the input weight, and the
slack weight. `P` is row-major. The decoder tail is, in order:

```text
x_scale_w 5 | x_scale_b 5 | y_inv_w 2 | y_inv_b 2 | W0 288 | W1 1024 | W2 64 | b2 2 | z 4
```

Both backends read all numerical tuning data from `p`. Generated C can therefore change the model,
sample time, cost, and terminal weight without recompilation. The horizon and decoder architecture
still specialize the generated function because they determine loop bounds and buffer shapes. This
benchmark assumes that the packed decoder-vector length identifies its architecture. Arbitrary MLP
layouts can share a total parameter count, so a general `FunctionTemplate` must use the individual
layer shapes instead.

The shipped inter-stage weights start with two zeros. Keeping those weights runtime-configurable
means the generated Hessian retains the corresponding structural entries instead of folding them
away: 12 entries at N = 6 and 200 at N = 100 are zero for the default configuration. Both backends
receive the same runtime data and retain the same structure.

## Data

The trained checkpoint is `examples/closed_loop/data/cnp_model.pth`, shared with the
[closed-loop example](../../../examples/closed_loop/neural_mpc.py) and read without torch by
`scaly.utils.load_torch_state_dict`.

The latent code is pinned data rather than something computed. Their code computes it at startup by
encoding a context trajectory and never saves it, and the trajectory is not reproducible: their
plant runs in a separate process at 4 kHz on wall-clock time steps. It is only four numbers, though,
and their released episode `experiment_np_m3.npz` holds `x_np`, a full neural-process open-loop
rollout, so the four unknowns were fitted to it by multistart Levenberg–Marquardt over ~1200 one-step
residuals. The fit converges from many starts to

```text
z = [-2.34141442, 0.16122490, -10.00758909, -1.65464341]
```

with a largest one-step residual of 1.7e-5 against velocity changes of magnitude up to 11 — agreement
at the precision of their float32 checkpoint. That single number both pinned the latent code for
system 3 and showed that this re-implementation of their decoder was faithful. The episode and the
check that compared the decoder with it were in this directory up to revision `c395879c`.

## Deliberate departures from the reference implementation

- **One slack instead of four.** Their `slack` is a 4-vector but only component 1, the arm angle, is
  ever constrained, penalized, or referenced; the other three are free, cost-free and appear in no
  constraint. IPOPT survives this by regularizing, but three variables absent from the Lagrangian
  make the exact KKT matrix singular, which an exact-Hessian SQP has no reason to tolerate.
  Allocating one slack is mathematically equivalent, since the dead variables cannot influence the
  solution.
- **The encoder is not reproduced.** It is `GELU[64, 128, 128, 64]`, and GELU needs `erf`, which
  Scaly's expression surface does not have. Nothing in this benchmark needs the encoder: the latent
  code is pinned. An in-graph encoder is only needed for the online adaptation their conclusion
  points at, and the clean route there is an `erf` op in Scaly rather than a benchmark workaround —
  CasADi has `ca.erf` natively, so only Scaly is missing a primitive. A tanh approximation must not
  be used on any path that claims to reproduce the paper, because it changes the model and so moves
  the latent code.

## Benchmark results

The [scalability results](../../../docs/benchmarks/scalability.md) include the horizon sweep.
See the [closed-loop example](../../../examples/closed_loop/README.md) for the controller.

## Cases

`npmpc/<kernel>/<implementation>` runs the trained decoder over the horizons 6 to 200.
`npmpc_decoder/<kernel>/<implementation>` keeps the horizon at 12 and sweeps the width of both hidden
layers from 16 to 256. Its weights are untrained at every width, including 32, so the axis stays
homogeneous: kernel timing and code size depend on the graph's shape, not on the numbers in it. An
untrained model has no reason to be stabilizable upright, so these cells take `Q_f` as the terminal
weight instead of solving the Riccati equation.

Before timing, every cell checks its kernel at a sampled point against a dense reference: the
Lagrangian Hessian against hyper-dual numbers through a NumPy decoder, and the constraint Jacobian
against the stage function's own Jacobian, scattered block by block, beside the inequality rows
written out by hand.

## Compiler coverage

The IR shape this problem leans on — a dense-matmul stage body with a broadcast weight tail, used
through VMAP over a horizon and differentiated to second order — has a self-contained reproduction in
`tests/integration/test_vmap_mlp.py`: a small MLP used through VMAP over a few stages, with `spjac` and
`sphess` checked against an unrolled twin, a NumPy-scattered dense reference, and finite differences
of the Lagrangian's gradient. It runs unconditionally, so retiring this benchmark cannot silently
drop the coverage.
