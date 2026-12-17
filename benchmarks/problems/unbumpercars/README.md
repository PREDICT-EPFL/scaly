# Unbumpercars safety filter

The sweep measures the sparse Lagrangian Hessian of a centralized safety filter based on
`bumper_car_simulator`. Its constraints use a neural vehicle model to predict the separation
between pairs of cars and between each car and the arena walls. The
[closed-loop example](../../../examples/closed_loop/README.md) shows the filter in Scaly.

## Vehicle prediction

The measured formulation uses the discrete-time kinematic multilayer perceptron from
`examples/closed_loop/data/dt_kinematic_mlp.pt`, the checkpoint the closed-loop example also
reads. The network maps six features through hidden layers of 256 and 128
units to three next-state velocity components. With `alpha_f = beta_f - delta`, its feature
and output order is

```text
features = [vf/1.9, alpha_f/0.6, beta_r/0.1, delta/2.012, u_s, u_m]
outputs  = [vf+, alpha_f+, beta_r+]
```

Analytic fourth-order Runge–Kutta integration advances the pose at the current velocity. A
first-order actuator updates steering with a time constant of 0.155 s. The filter smooths the
rectified linear units as `(x + sqrt(x² + 0.01²)) / 2` and omits the plant's low-speed clamp so
the predictor has second derivatives.

## Constraints

### Pair constraint

The pair barrier is the hyperbolic control barrier function (HCBF) from `bumper_car_simulator`
(`control/algorithms.py::gradient_HCBF`). With `p = p_j - p_i`, `r = ‖p‖`,
`v = v_j - v_i` the relative world velocity, `v_x = p·v / r` the separation rate,
`v_y = (p x v) / r` the transverse rate, `R` the safety radius and `d = r - R`:

```text
d_eps = sqrt(d^2 + eps^2)                       smooth |d|
s     = d / d_eps                               smooth sign(d)
a_env = envelope_c d_eps^envelope_q             braking envelope V(d)
q     = sqrt(d_eps (r + R)) / R * v_y           lateral-miss allowance
b_ij  = v_x + s (a_env^4 + q^4)^(1/4)
```

`b_ij >= 0` reads "close no faster than you can brake, unless you have enough
transverse velocity to pass wide". The next-step velocity responds directly to the control,
which gives the barrier relative degree one.

The power-law envelope `V(d) = c_pair d^q` replaces the reference implementation's
tabulated inversion of the full-brake speed map, which is why that implementation
refuses HCBF in its discrete-time mode; the power law is smooth and branch-free. The
shipped `(c_pair, q)` is a single conservative fit covering this model and a continuous-time
vehicle model: the tightest power law that never over-predicts either one's exact discrete pair
stopping envelope. The constants are `ENVELOPE_C` and `ENVELOPE_Q` in `__init__.py`.

### Wall constraints and slacks

The walls use the order-1 velocity barrier from
`ControllerCBF.gradient_walls_velocity`. For each axis-aligned wall, let `c_w` be
the signed clearance from the `wall_margin` inset, `n_w` its outward unit normal,
and `v_out = n_w dot v` the velocity toward it. The pair envelope is converted back
to its single-car form using `V_pair(d) = 2 V_single(d / 2)`:

```text
d_eps       = sqrt(c_w^2 + wall_eps^2)
s           = c_w / d_eps
c_single    = envelope_c / 2^(1 - envelope_q)
V_single(d) = c_single d^envelope_q
b_iw        = s V_single(d_eps) - v_out
```

Thus `b_iw >= 0` says that a car may approach a wall no faster than it can brake
within its clearance. Outside the inset, the smooth sign flips and demands inward
motion. The filter applies the same one-step decrease condition to the pair
and wall velocity barriers. Every row gets its own non-negative slack, penalized in
L1:

```text
b_ij(x[k+1]) - (1 - gamma_pair) b_ij(x[k]) + s_ij   >= 0
b_iw(x[k+1]) - (1 - gamma_wall) b_iw(x[k]) + s_iw   >= 0

z    = [u_0, ..., u_{C-1}, s_0, ..., s_{m-1}],   s >= 0
cost = sum_i ‖u_i - u_des_i‖^2_R + w_slack * sum_k s_k
```

The L1 penalty relaxes only the rows that are actually infeasible; the single
shared slack it replaced was an L-infinity penalty, which let one hard row relax
every other row with it.

### Why it is called hyperbolic

Setting `b = 0` with `s = 1` and rearranging:

```text
v_x + (a_env^4 + (c_env v_y)^4)^(1/4) = 0   <=>   v_x^4 - c_env^4 v_y^4 = a_env^4
```

which is one branch of a quartic hyperbola in the plane of the pair's *relative velocity* —
vertex at a closing speed of `a_env`, i.e. brake and stop in time, and asymptotes of slope
`c_env`, i.e. pass wide enough to miss. With the exponent 2 instead of 4 it is literally
`v_x^2 - c_env^2 v_y^2 = a_env^2`, a textbook hyperbola; the 4 only sharpens the corner
between the two regimes toward a hard maximum of them.

## Benchmark

Run the car-count sweep, or the cases that compile within the smoke budget once at two cars, with

```bash
uv run benchmarks/run.py sweep unbumpercars
uv run benchmarks/run.py smoke 'unbumpercars/hess/scaly' 'unbumpercars/hess/casadi_mx*'
```

Scaly maps the car step, pair rows and wall rows separately. CasADi builds the same formulation
with the same parameters, with `SX` and `MX` symbols, and with `MX` symbols and each network layer
of all cars computed as one matrix product (`casadi_mx_gemm`). Each case samples seeded arena states
and compares its compiled Hessian with CasADi's own Hessian of the `MX` formulation, which serves
as the dense reference. The [scalability results](../../../docs/benchmarks/scalability.md) show the
measured Hessians.
