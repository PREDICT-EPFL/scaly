# Benchmarks

This package owns Scaly's reproducible benchmark workloads and correctness-gated harness. Generated sources, binaries, logs, CSV files, and provenance live under `benchmarks/results/` and are not committed.

The runnable controllers live in [the closed-loop examples](../examples/closed_loop/README.md).

## Layout

- `problems/` contains importable chain-of-masses, race-car NMPC, unbumpercars HCBF filter, and neural-process-MPC formulations.
- `cases.py` defines the inputs and numerical checks for individual generated functions.
- `harness/` contains the native drivers, dense-reference checks, sweep mechanics, and provenance capture.
- `run.py` runs individual function measurements, continuous integration smoke gates, and scalability sweeps.

## Prerequisites

The sweep and its smoke gates use a C++ compiler, `git`, and `cmake`. Google Benchmark does not have to be installed:
the harness clones the pinned tag in `harness/gbench.py` and builds it into
`~/.cache/scaly/gbench/<tag>/<compiler>` the first time a cell is compiled on the machine,
then links that static library by absolute path. Every checkout on the machine shares
that build. It is built in a sibling directory and renamed into place, so parallel
worktrees never read a prefix another one is still installing. Delete the directory to
force a rebuild. A failed build leaves its sibling directory with a `build.log` to read.

## Smoke gates

```bash
uv run benchmarks/run.py smoke
uv run benchmarks/run.py smoke --full
uv run benchmarks/run.py smoke --select benchmarks
uv run benchmarks/run.py smoke --select problems
```

Smoke runs three groups, all on by default. Without `--full`, as on pull requests, each problem runs
one gate and the `benchmarks` group runs Scaly and one CasADi implementation per problem; the nightly
workflow passes `--full`, which runs everything below.

- `problems` runs formulation checks from `problems/*/checks.py`. The default checks compare
  the chain Jacobian with CasADi and NumPy, the race-car stage costs and derivatives with CasADi,
  and the Unbumpercars safety-filter oracles with CasADi. The neural-process check solves from the
  recorded states and warm starts of the released episode and compares feasibility, objective and
  applied torque.
- `benchmarks` — Python and compiled-C derivative kernels against a dense reference,
  plus sparsity invariants. Every Scaly cell evaluates the exact sparse Jacobian or Hessian and
  sparsity supplied by its solver descriptor. The workspace and loop-preservation invariants only
  need generated source, so they run in pytest (`tests/benchmarks/test_kernel_gates.py`). For `npmpc`
  loop preservation is checked on two axes: the generated source must not grow with the
  horizon (the decoder uses VMAP, not per-stage unrolling) and must not grow with the
  decoder width either, since the weights are read out of the parameter tail rather than
  baked in as literals. Independent dense NumPy references cover every equality and inequality row
  in the race-car and `npmpc` solver descriptors.
- `solver_call` — the QP/IPOPT solver-call ABI, when vendored solver libraries
  are present.

Each problem's gates and the `benchmarks` group run in parallel, each in its own process, and
all of them report even when one fails. Any failure produces a nonzero exit status.

### Adding a problem gate

A problem's `checks.py` holds one function per gate and a `CHECKS` table mapping a
short name to `(check, solver_backend, needs_casadi)`, with `None` for checks needing no solver.
The smoke reports each gate as `ok` or `skipped: ...` when an optional dependency is missing.
Required solvers fail the run when unavailable. The nightly benchmark job runs `smoke --full`, which runs every gate. Plain `smoke` selects the quick gates in `run.py`.
The gates compile their generated code at `-O0`, since they evaluate it
only a few times.
Checks raise (bare `assert` or `numpy.testing`) instead of returning a bool, so the
failure message carries the offending values.

Build a per-cell dense reference from the *stage* function, not by differentiating
an unrolled twin of the whole formulation. The neural-process-MPC reference was
written the second way first: at N = 100 it consumed 900 MB and never finished,
where scattering per-stage blocks takes 2.2 ms at N = 100 against 25 s at N = 25
and agrees with the unrolled version to 0.0 wherever that is affordable. It is
also *more* independent of the kernel under test, not less, because it never
builds the VMAP graph at all.

Confirm a new gate can actually fail, by perturbing the thing it checks and
watching it fire. A gate that cannot fail is worse than no gate, because it reads
as coverage. Beware perturbations that are secretly no-ops: scaling an objective
does not move its argmin, so multiplying a cost by a constant will not disturb a
trajectory-agreement gate, while biasing one control term will.

## Individual functions

```bash
uv run benchmarks/run.py function --case sweep:chain:5 --case cholesky:16 \
  --case piqp:solve:sparse:20 --out benchmarks/results/functions --budget 0.1
```

Each case runs in a fresh process with an empty Scaly cache. Pass `--cache DIR` to reuse a cache,
or `--headline --boost off` to check Linux CPU settings for a published run. The harness uses
Scaly's C compiler on Linux and macOS. It builds the function for each run and checks the compiled
outputs before timing repeated native calls. PIQP setup, solve, and update are separate cases.

The case's `record.json` describes the inputs and records generation, compilation, and link times,
the compiler flags, vector width, source and object sizes, and cache entries at startup.
It also records input and output sizes, scratch workspace, estimated frame size, measured stack
use, and persistent solver state. `functions.csv` lists the input hash and native call measurements
for each input set. A provenance file records the command and host settings.

## Sweeps

```bash
uv run benchmarks/run.py sweep
uv run benchmarks/run.py sweep --workloads race_cars --sizes 1,5,10,50 --backends scaly,casadi_sx,casadi_mx,casadi_call_mx,casadi_map_sx
uv run benchmarks/run.py sweep --out benchmarks/results/sweep/my-sweep.csv
```

Sweeps run CasADi 3.8's `Function.transform()` simplification flow on every CasADi kernel before
generating code. `--casadi-transform` is enabled by default; use `--no-casadi-transform` to disable it. The unsuffixed workload on each axis measures the exact sparse Lagrangian Hessian from the solver
descriptor. Add `_jac` to `chain`, `race_cars`, `npmpc`, or `npmpc_decoder` to run the constraint
Jacobian row retained for the long paper. The default sweep runs only the Hessian workloads.

The sweep runs each cell once by default, in a fresh Python process, with backend order varied
using `--order-seed`. `--repetitions N` repeats every cell in N fresh processes, for checking how
much a timing moves between processes. The raw CSV records repetition and backend order. A sibling `.summary.csv` reports mean, median, sample
standard deviation, coefficient of variation, minimum, and maximum across successful processes.
Failed attempts remain in the raw CSV and the summary counts. A single sample has no dispersion
estimate. `kernel_compile_ms`, `wrapper_compile_ms`, and `link_ms` separate generated code from the
measurement wrapper. `compile_ms` retains their total elapsed time.

The regular commands work on Linux and macOS. On hosts without Linux CPU frequency controls,
provenance records empty policies and an unknown boost state. CPU affinity is unknown when the
operating system does not expose it. Fresh processes, varied order, and dispersion reporting remain
available. The reference-machine `--headline` frequency check is Linux-specific and rejects
unsupported hosts explicitly. It does not try to change macOS power settings.

For headline runs on Linux, set every CPU policy to `performance` and choose the boost state first. Then use
`--headline --boost on` or `--headline --boost off`. The runner checks those settings before and
after each cell. Provenance records the frequency policies,
boost state, and CPU affinity. Run boost-on and boost-off comparisons into separate output
directories with the same grid and seed. Keep compilation and other benchmark jobs out of timed
runs. The runner validates machine settings but does not change them.

Each `(workload, size, backend)` cell retains its generated C/header, raw float64 samples, wrapper, binary, and compile log next to the CSV, under `<csv-parent>/repeat_<n>/<workload>/<backend>_<axis><size>/`. With the default CSV this is `benchmarks/results/sweep/repeat_<n>/<workload>/`. Rows stream to CSV as cells finish; a sibling `.provenance.json` records the exact CLI, git state, package and compiler versions, platform, Python, and timestamp. It also records the resolved IPOPT library and its MUMPS, METIS, and OpenBLAS build.

Unbumpercars kernel inputs use seeded states in the arena. They allow nearby cars so every sweep size can generate inputs.

The stage-based workloads default to Scaly and four CasADi implementations of the repeated dynamics
stage: unrolled `SX`, unrolled `MX`, repeated calls to an elemental `MX` `Function`, and a serial map
of an elemental `SX` `Function` in an `MX` outer graph. The objective and inequality expressions
remain in the problem's canonical outer graph. The chain smoke tier uses literal `casadi_sx` at M=3 and mapped SX at M=5;
full sweeps record compilation outcomes at each requested mass count. Unbumpercars defaults to Scaly, `SX`, and `MX` because its pairwise
formulation has no single repeated stage. If an explicit backend does not apply to a workload, the
sweep records `not_applicable` and continues.

The CSV records two sizes, each with the part spent on constant data. `source_bytes` is the
generated C translation unit, and `source_lines` its line count. `source_constant_bytes` is the text
of its `static const` array definitions, found by a scan that skips comments, literals and
preprocessor lines. `executable_bytes` is the compiled kernel: the total `size` reports for
`kernel.o`, which counts machine code, constant tables and static data, built by the same command as
the timed kernel and without the Google Benchmark wrapper. `executable_constant_bytes` is the part in
its read-only data sections. A cell whose object holds more named constant tables than the scan
found stops with an error, so a change in a generator's output cannot quietly zero the source
column. A cell that fails to compile has source sizes but no executable sizes.

The CSV records floating-point and integer ABI workspace and the required lengths of the argument
and result pointer arrays. `coloring_width` is specific to each backend and must not be compared across
backends. For Scaly, it is the number of compressed tangent directions the generated
derivative actually executes. A structured Jacobian sums the independently executed directions from
each formal or local batch; a sparse Hessian reports the global star-color count. CasADi leaves the
field blank because its generated code does not expose its internal derivative count. Scaly rows
group the mapped dispatch loops by trip count and report the family whose trip count times
per-iteration arithmetic is largest: `dispatch_trip_count` is that family's trip count and
`dispatch_arithmetic` is the sum of its callees' floating-point Program IR operations per iteration.
Other families are not reported (the unbumpercars pair rows, for example, lose to the per-car
network step). `dispatch_workspace` is the maximum floating-point scratch across every mapped
callee, stack slots and `w[]` slots included. The dispatch fields are empty for kernels without a
map. CasADi does not expose the derivative function inside its generated map as a stable inspection
boundary, so its dispatch fields are empty.

All benchmark artifacts follow the same command-first layout:

```text
benchmarks/results/
  sweep/repeat_<n>/<problem>/<cell>/ # generated code, binaries, samples, and logs
  sweep/scalability.csv             # default sweep table and provenance sidecar
  smoke/<problem>/<cell>/           # smoke-generated code, binaries, samples, and logs
  smoke/solver_call/                 # generated solver-call smoke artifacts
```

**Only harness numbers count.** Timing a backend from Python includes dispatch overhead.
Treat a Python-level reading as a smoke test for whether a cell builds, never as a result.

The doctrine is claims-first: broad sweeps establish scaling and canonical points support comparisons; correctness gates always run before speed is measured; every result carries enough provenance to reproduce it. The governing claim matrix lives in the paper repository.

The gates here guard the *measurements*, not the compiler. Op and composition coverage lives in `tests/` as small artificial cases checked against unrolled or NumPy references; a benchmark problem must never be the only thing exercising an IR, AD, or codegen path. That separation is what lets the problem set follow the workload roadmap without silently dropping compiler coverage.

The split runs both ways: a check that is about *a problem* rather than about Scaly belongs in that problem's `checks.py`, not in `tests/`, so the pytest suite never imports a benchmark problem. `race_cars` is the worked example — `problems/race_cars/checks.py` owns its formulation gates, and `tests/integration/test_stage_transcription.py` carries a self-contained copy of the RK4 stage-transcription shape that problem surfaced, so retiring the problem cannot drop the compiler coverage. The chain-of-masses and unbumpercars problems follow the same shape; the IR behaviours they lean on are reproduced self-contained in `tests/ad/test_sparsity.py` and `tests/function/test_factory.py`.

## Studies

```bash
uv run benchmarks/run.py study --out-dir benchmarks/results/<study-name>
uv run benchmarks/run.py study --out-dir benchmarks/results/<study-name> --problem race_cars,unbumpercars
uv run benchmarks/run.py report benchmarks/results/<study-name>
```

`study` runs the exact-Hessian sweeps defined in `harness/study.py` with one fresh process
per cell and order seed 0 by default. It checks the performance governor and disabled boost
unless you pass `--no-headline` or choose another boost state. It writes each problem's CSV
under `sweep/<problem>/` in the study directory and records each command and its exit status
in `study.json`. Use an empty output directory or pass `--overwrite` to reuse one.
`report` renders the sweep's `table.md` files and the combined `report.md` from the saved
CSV files.

## Problems

| problem | scaling axis | reference |
|---|---|---|
| chain of masses | number of masses | laopt/acados chain-mass formulation |
| race cars | horizon | CasADi SX/MX; reference stages followed by symbolic vehicle parameters in `p` |
| unbumpercars HCBF filter | number of cars | CasADi MX; neural weights followed by symbolic vehicle parameters and `dt` |
| neural process MPC | horizon (`npmpc`) and decoder width (`npmpc_decoder`); append `_jac` for the long-paper Jacobian rows | the Furuta-pendulum controller of *Neural Process Model Predictive Control*; a conditional-neural-process decoder evaluated at every horizon node, weights and latent code in the parameter tail. Formulation, vendored data, and departures from the reference implementation are in [`problems/npmpc/README.md`](problems/npmpc/README.md) |

### Race-car track data

`problems/race_cars/data/tracks/` holds four Formula Student Driverless Simulator
tracks, vendored as CSV from the `minimal_tracking_nmpc` reference implementation:
`center_line.csv` (`x,y,right_width,left_width`) and `cones.csv`
(`cone_type,X,Y,Z,std_*,right,left`). Each is a closed circuit 340–460 m long with
a corridor about 1.7 m wide per side.

The race-car checks build a tracking reference from these tracks with a periodic spline. The sweep uses seeded numerical inputs.
