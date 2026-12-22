# Can one compiler halve solver time on a Raspberry Pi Zero 2 W?

Proposed experiment, 21 December 2026. Keep it independent of the 0.2 alpha.
(Maintainer's brief, saved verbatim for the agents of this study. Relative links are written
as if the file lived in `internal/notes/`.)

## The bet

Generate the same control computations from unchanged Python programs, in the same precision,
on one CPU core. Aim for twice the speed on small generated solvers. Use only the Raspberry Pi
Zero 2 W for this campaign. After initial setup, leave the SD card intact. Testing on the Radxa Zero 3W would be a
separate study after the maintainer decides to switch boards.

Use a fixed revision of main and one experimental branch. The primary score is the geometric
mean of paired baseline-to-candidate solve-time ratios,
weighted equally by problem family and then by size. Publish every ratio in the internal report.
Flag any repeatable slowdown above 5%, any increase in peak working memory or executable code
above 10%, and any increase in generation or compilation time above 25%. These are proposed
review thresholds. A useful experiment may miss the target.

## Work that belongs on the board

Proposed starting point on main is two applications. Keep the closed loops in `examples/`.
Each advances a simulated plant with the first control, carries solver state where appropriate
and checks the trajectory and constraints. Keep one-call microbenchmarks in `benchmarks/`.
Share the mathematical formulation and solver settings. Keep simulation out of the benchmark.

Time one generated `solve` call with inputs prepared before timing. Use the existing
[Case and Sample](../../benchmarks/harness/case.py) interface. For TinyMPC, take a few
deterministic snapshots from a reference episode, including an initial solve and a warm solve
with an active bound. Each snapshot includes its incoming warm state. Repeat each independently
and check the status, iterations, solution and outgoing state. Give each application equal
weight regardless of how many snapshots it contributes. Keep the existing PIQP timing boundary.

| Application | First experiment | What it tests |
|---|---|---|
| TinyMPC predictive safety filter | Adapt `examples/ocp/tinympc/safety_filter.py` and `problems.py` from frozen devrush to [main's solver](../../examples/tinympc/solver.py). Four states, two controls, horizon 20, 50 ms sampling. Only box constraints. | Repeated Riccati passes, clipping, warm starts and convergence |
| Generated quadratic program (QP) for oscillating masses | Two masses, horizon 10. Reuse the [multistage PIQP case](../../benchmarks/problems/oscillating_masses.py). Update the initial state in the example. Reserve the sparse backend for validation. | Sparse assembly, factorization, substitutions and workspace reuse |

Use small dense Cholesky, triangular solves and sparse LDLᵀ from the actual applications to
explain their results. Keep standalone kernel timings out of the application score.

Freeze the pilot formulations before changing the compiler. Try one additional robotics task
after the pilot, measuring it against the unchanged baseline too. Keep other candidates in reserve.

- [Seven-joint arm](../../examples/robot_arm_ik.py). Solve one inverse-kinematics target at a time.
  Check the pose and convergence against the reference. This exercises derivatives through a
  short scan, small dense solves and an early exit.
- Robot localization from devrush's `examples/case_studies/symforce/scaly_impl.py`. Try three
  poses and four known landmarks. Check one linearization and update against the reference
  before attempting a full solve. This combines geometry, mapped Jacobians and sparse blocks.
- [OSQP quadcopter tracking](https://osqp.org/docs/examples/mpc.html). Keep its horizon of ten
  and replay reference changes. Use the upstream solver on the host as an independent reference.
- For nonlinear dynamics, choose either the [race car](../../benchmarks/problems/race_cars/__init__.py)
  at five or ten stages or the [acados cart-pole](https://github.com/acados/acados/blob/main/examples/acados_python/pendulum_on_cart/ocp/ocp_example_cost_formulations.py).
  Admit it to the solver comparison only once a standalone generated solve closes the loop.
  The existing race-car episode uses IPOPT.

Before tuning, check that each selected case runs repeatedly without swapping or throttling,
record its working set and agree on the timed boundary. Freeze the cases and sizes then.
Exclude large benchmark sweeps, Unbumpercars and neural-process workloads entirely.

## Measurement

Run the investigation thread on bestiav2. Generate C and reference traces there. Transfer
them and a standalone C harness over the wired link to the board, cross-compile once per variant on bestiav2
and collect the results on bestiav2. No direct connection from la015 to the board is assumed.
Keep Python, solver builds and network transfers out of the board's timed region.
Use the same compiler, flags, math policy, affinity and input sequence for each pair. Interleave
baseline and candidate runs in randomized order. Measure baseline against itself first. Record
clock policy, temperature, throttling where exposed, run spread and failed cases. Repeat noisy
pairs and leave inconclusive results unranked. Follow the [measurement protocol](benchmark_protocol.md)
for reference-machine checks and keep exploratory board timings separate from published tables.

Check compiled outputs before timing, including solver status, iterations and residuals. Keep
the workload, stopping conditions and numerical tolerances fixed. Count stack, external workspace
and persistent state separately. Retain generated C, assembly, measurements and reproduction
commands under a dated directory in `benchmarks/results/`.

## Freedom to investigate

First find where time goes. Trace a costly operation from generated instructions back through
buffer allocation, scheduling, differentiation and the expression graph. A hand-written kernel
or intentionally specialized rewrite can estimate the headroom. Only a general compiler rule
counts toward the score. Try eliminating whole passes over stage data before tuning individual
instructions. Let the measurements change that order.

For each promising rule, keep the smallest input that explains it, compare the rule enabled
and disabled, and find a counterexample. Check combinations against both the frozen baseline
and the best preceding result. Keep negative findings. Never select behavior by benchmark name.

## What the analysis tools should teach us

Treat the experience of investigating the compiler as a second result. Start with the
[compiler report](../../src/scaly/inspect.py), the visualizer and the benchmark artifacts.
Build disposable tools freely when a question is hard to answer. Keep their implementations
on the experimental branch.

When a tool changes a decision or leaves a question unresolved, save a short example alongside
the experiment. What was the question? What did existing tools show or miss? What extra evidence
was needed, what did it cost to get, and how did it change the next experiment? Record useful
existing features and misleading measurements too.

For example, a static copy count inside a runtime loop counts the loop once. If a measured
hotspot appears to be a copy, can we identify the responsible pass and estimate bytes moved
per solve without distorting the timing? Save the smallest case and the evidence needed to
answer it. Leave the implementation open.

At handoff, rank recurring questions by how often they arose and how much investigation they
cost. For each worthwhile capability, show one concrete input and the answer a maintainer
would need. Recommend an existing workflow, a small extension, a new capability or no further
work. Design production tools separately from this evidence. Discard the prototypes.

## Working unattended

Begin with a 48-hour pilot after access is ready. One board, one unprivileged account, a writable
scratch directory and a stable power supply are enough. Run finite batches locally on the board
and save results after each case. Verify recovery after bestiav2 sleeps or disconnects before
leaving a long run unattended. Leave system settings alone. If a board disappears, continue with
host-side analysis and queue the unmeasured cases. Do not compete with another study for a board.

Stop the pilot with a reproducible baseline, one measured hypothesis, an estimate of the
remaining opportunity and the most consequential tooling observation. Send one short report.
Interrupt earlier only for an access problem that
blocks all useful work, a safety concern or a decision that changes the scope.

Keep experimental commits isolated. No merge, release, tracker churn or automatic backports.
For each successful idea, record the compiler rule, minimal reproducer, correctness evidence,
per-case effects, tradeoffs and likely production ownership. A later implementation starts from
main and takes one idea at a time through normal review.

## Standing constraints from the launch message

- Coordinator: Fable. Astra (`gpt-6.3-astra`, high) is the thinking partner on every ideation
  task. Opus (`claude-opus-5-5`, high) and Sol (`gpt-6.2-sol`, xhigh, priority) only for bounded
  experiments and implementation with clear ownership. No silent model substitution.
- Board: Raspberry Pi Zero 2 W only, `ubuntu@10.55.0.2` over USB-NCM from bestiav2. No Radxa.
- Cross-compile on bestiav2: `zig cc -target aarch64-linux-musl -mcpu=cortex_a53 -O3 -static`,
  as in `/Users/tudoroancea/dev/scaly-boards` and `tests/codegen/test_cortex_a53.py`.
- No merging, pushing, publishing, pull requests or tracker changes. Study stays private and local.
- Throwaway worktree, branch `ted/pi-zero-compiler-experiment`, baseline = main at `365713a7`.
