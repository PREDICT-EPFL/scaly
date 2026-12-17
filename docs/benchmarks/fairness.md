# Are the comparisons fair?

A speedup only means something if the two sides differ in the one thing being compared. Here
that is the generated code for the model functions. This page lists what the benchmarks hold
fixed, the machine they ran on, and what the results do not show.

The closed-loop comparisons describe the October 29, 2026 runs at [`06e10c16`](https://github.com/PREDICT-EPFL/scaly/commit/06e10c16) and use the [saved step data](../assets/benchmarks/closed_loop.steps.csv) and [episode summaries](../assets/benchmarks/closed_loop.summary.csv). Reproducing those runs requires that revision.

## What both sides share

- **The same model.** Scaly and CasADi build the same formulation of each problem, and each
  timed Hessian is checked against a separately constructed reference before it counts. Chain,
  race cars and neural-process MPC use NumPy references. Unbumpercars uses a separate CasADi MX
  formulation, which cannot rule out an error shared by both formulations.
- **The same compiler and flags.** Both use the same optimization level and `-march=native`
  without AVX-512, because Scaly compiles on the machine it runs on. Both use glibc's vector
  math library, with no fast-math options that could reorder floating-point arithmetic.
- **The same solver.** Closed-loop pairs share the solver build, its settings, bounds, warm starts
  and tolerances. Only the provider of the model functions changes.
- **The same timing boundary.** The timers cover native code only. Python, plant simulation and
  controller construction are never inside them.
- **CasADi's best implementation.** CasADi is measured with several implementations, and each
  comparison uses the fastest one that compiled at that size, including where CasADi wins. Closed
  loops use the fastest validated Hessian implementation at their canonical size, SX for race cars
  and chain and MX for neural-process MPC and unbumpercars. The same implementation supplies every
  oracle.
- **Fresh processes and fixed CPU policy.** Each cell or provider runs once with an empty cache,
  one benchmark at a time. Order seed 0 fixes the order of the implementations. The runner checks
  the `performance` governor and disabled boost state before and after each headline run.

The October 29 study called CasADi's generated function directly. The current harness calls it
through a small Scaly function that declares it with `sc.extern`, so that every benchmark is
measured the same way. The wrapper passes the caller's buffers to CasADi's function without
copying them. A check on the reference machine found that it adds 2 to 4 ns to race-car kernels
that take 1.3 to 2.0 µs, and nothing measurable to a chain kernel that takes 56 µs. A CasADi
result from the current harness counts the wrapper in its sizes, about 3 to 4 kB of C source and
300 to 500 bytes of object code, and a few bytes of rounding in its workspace. Its stack frame
estimate, vector width and argument counts describe the wrapper, not CasADi's code.

## The machine

| | |
| --- | --- |
| Machine | Minisforum F7BSC desktop |
| CPU | AMD Ryzen 9 7940HS, 8 cores, boost disabled, `performance` governor |
| System | Ubuntu 24.04, glibc 2.39 |
| Compilers | System Clang 20.1.8 for both providers' controllers and generated Hessians |
| Versions | Python 3.14.3, Scaly at `06e10c16` measured October 29, 2026, CasADi 3.8.0, PIQP 0.6.4 |

Absolute times depend on the machine. The results come from this one machine only and say
nothing about others, such as Apple silicon.

## What the results do not show

- **A missing CasADi time is not a speedup.** When no tested implementation compiles within 180
  seconds, the result is that Scaly compiled and those implementations did not. Another formulation
  of the same model might still compile.
- **Function-evaluation timers differ slightly in scope.** Scaly's includes a bounds function with
  no CasADi counterpart, and Scaly evaluates the objective and constraints together where CasADi
  evaluates them separately. These differences are part of what is measured.
- **One controller does not do identical work.** Unbumpercars with SQP takes a different number of
  iterations on one of 200 steps and different oracle-call counts on three steps, as described
  on the [closed-loop page](closed_loop.md).
- **Step spread is not measurement noise.** One fresh process per cell shortens the study but
  provides no estimate of variation between runs. Closed-loop standard deviations and percentile
  ranges describe the changing workload along an episode. The paired per-step speedup compares
  matching steps, with the iteration mismatch above still part of the unbumpercars SQP result.
  The sweep accepts `--repetitions N` to measure variation between processes.
- **Binary size is not normalized.** The two generators store constants and sparsity patterns in
  different forms, so binary size compares the files each one ships, not the information in them.
