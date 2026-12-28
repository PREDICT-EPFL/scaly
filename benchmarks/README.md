# Benchmarks

The benchmark suite measures one call of a generated `sc.Function` at a time. Each benchmark is a
case: a function built at a range of sizes, the inputs to call it with and a check of its outputs.
For each case and size, the harness generates C, compiles it, checks the outputs of the compiled
code and only then times it with [Google Benchmark](https://github.com/google/benchmark), in a
fresh process with an empty compilation cache. The published results are on the
[benchmark pages](../docs/benchmarks/index.md). Generated sources, binaries, logs and CSV files go to
`benchmarks/results/`, which is not committed.

The controllers that run in a loop against a simulated plant are
[the closed-loop examples](../examples/closed_loop/README.md).

## Layout

- `run.py` is the command line: `smoke`, `sweep`, `study` and `report`.
- `registry.py` collects the `CASES` of every module in `problems/` and selects cases by name.
- `harness/` builds, checks and times one case at one size and writes the CSV. It names no problem.
- `study.py` holds the grid of the published study and runs it.
- `nlp.py` makes the cases for the sparse derivatives of a nonlinear program (NLP), from Scaly's
  solver and from CasADi's IPOPT oracles, all checked against one dense reference.
- `problems/` holds one module or package per problem.

## Cases

A case is named `<problem>/<kernel>/<implementation>`, such as `chain/hess/scaly`,
`race_cars/jac/casadi_map_sx`, `cholesky/factor/scaly` or `oscillating_masses/solve/scaly_sparse`.
Cases that differ only in their implementation compute the same thing, so their rows can be
compared.

| Problem | What it is | Size | Kernels |
| --- | --- | --- | --- |
| [`chain`](problems/chain) | Model predictive control (MPC) of a chain of masses joined by springs | number of masses | `hess`, `jac` |
| [`race_cars`](problems/race_cars) | MPC of a race car following a track | horizon | `hess`, `jac` |
| [`npmpc`](problems/npmpc) | MPC of a Furuta pendulum with a neural-process model. `npmpc_decoder` is the same problem over the decoder width | horizon | `hess`, `jac` |
| [`unbumpercars`](problems/unbumpercars) | A safety filter that keeps cars apart, with a neural model in its pairwise constraints | number of cars | `hess` |
| [`cholesky`](problems/cholesky.py) | `sc.linalg.cholesky` of a symmetric positive definite matrix, checked against NumPy | matrix size | `factor` |
| [`product`](problems/product.py) | Dense products `A @ B` and `A @ B.T`, checked against NumPy. The narrow ones multiply 32x128 by four columns, the others `n`x`2n` by `n` columns | columns of the result | `plain`, `transposed`, `narrow`, `narrow_transposed` |
| [`oscillating_masses`](problems/oscillating_masses.py) | The PIQP solver generated with Scaly, on an oscillating-masses MPC problem, with its sparse, dense and multistage backends, checked against PIQP. `setup` runs before timing and the timed call is `solve` | horizon | `solve` |
| [`tinympc_safety_filter`](problems/tinympc_safety_filter.py) | The [TinyMPC safety filter](../examples/tinympc/README.md#safety-filter) generated with Scaly, timed on a cold solve, a warm solve away from the box and a warm solve on it, each checked against the NumPy reference | horizon | `solve` |

`hess` is the sparse Hessian of the Lagrangian and `jac` the sparse constraint Jacobian, the two
derivatives IPOPT asks for. Scaly's come from the solver's descriptor. CasADi's come from
`nlpsol`, simplified with `Function.transform`, in up to five implementations of the same
formulation:

| Implementation | CasADi formulation |
| --- | --- |
| `casadi_sx` | every operation unrolled into scalars (`SX`) |
| `casadi_mx` | matrix operations kept whole (`MX`) |
| `casadi_call_mx` | `MX`, each stage a call of one stage function |
| `casadi_map_sx` | an `SX` stage function applied to every stage with `Function.map` |
| `casadi_mx_gemm` | `MX`, each network layer computed for every stage or car at once as one matrix product. Only the problems with a neural network have it |

A CasADi case is a Scaly function too. `benchmarks.nlp.casadi_function` generates CasADi's C and
calls it through `sc.extern`, so the harness measures every case the same way. The Scaly side of
that call passes the caller's buffers straight to CasADi's function, without copies.

## Running the suite

The harness needs a C++ compiler, `git` and `cmake`. The first cell compiled on a machine clones
the Google Benchmark tag pinned in `harness/gbench.py` and builds it into
`~/.cache/scaly/gbench/<tag>/<compiler>`, which every checkout on the machine then shares. Delete
that directory to force a rebuild. A failed build leaves a `build.log` in a sibling directory.

`smoke` and `sweep` take selectors. A selector is a case name, a prefix of one made of whole
parts, such as `chain` or `chain/hess`, or a glob over either, such as `'race_cars/*/scaly'`. It
can end with `:` and comma-separated sizes, which replace the case's own. A selector that matches
nothing prints every case name.

### Smoke

```bash
uv run benchmarks/run.py smoke
uv run benchmarks/run.py smoke cholesky oscillating_masses
```

`smoke` runs each selected case once at its smallest size, every case in its own process and all
of them in parallel, with a short timing. It fails unless every case compiles, passes its check
and runs, so a selection must leave out the cases that exceed the compile limit at their smallest
size: `chain/hess/casadi_mx`, `chain/jac/casadi_mx` and `unbumpercars/hess/casadi_sx`. A case whose
solver plugin does not load is skipped, unless `SCALY_REQUIRE_SOLVERS` requires it. Without selectors, `smoke` runs every Scaly case and CasADi's `casadi_call_mx`
Jacobians, the selection in `run.py`. Pull requests and the pre-merge command run that default.
The nightly benchmark job adds the selection in `.github/actions/test/action.yml`. Each cell's
files go to `benchmarks/results/smoke/<case>/<size>/`.

### Sweep

```bash
uv run benchmarks/run.py sweep cholesky/factor/scaly:16
uv run benchmarks/run.py sweep oscillating_masses/solve/scaly_sparse:3
uv run benchmarks/run.py sweep 'race_cars/*/scaly:5' race_cars/hess/casadi_sx:5,10
```

`sweep` runs every selected case at each of its sizes, each cell in a fresh process, and writes one
row per input set to `--out`, by default `benchmarks/results/sweep/scalability.csv`. The
implementations of one kernel run one after another at each size, in an order shuffled from
`--order-seed`. A case that fails to generate or compile at one size is skipped at the larger ones.
Compilation stops after `--compile-timeout` seconds (180), code generation after
`--codegen-timeout` (300), and a source above `--max-source-mb` (50) is not compiled. `sweep` exits
with an error when a cell fails to generate or compile, fails its check or fails to run, but not
when it reaches one of those limits.

`--repetitions N` runs every cell in `N` fresh processes, to measure how much a timing moves
between processes. Beside the CSV, `.summary.csv` gives the mean, spread and range over the
successful processes of each case, size and input set, and `.provenance.json` records the
command, Git state, compilers and flags, package versions, platform and CPU settings. Each cell
keeps its generated C, inputs, outputs, Google Benchmark wrapper, binary and logs under
`repeat_<n>/<case>/<size>/` beside the CSV.

For a headline run on Linux, set every CPU policy to the `performance` governor and choose the
boost state, then pass `--headline --boost on` or `--headline --boost off`. The runner checks those
settings before and after each cell but does not change them. Keep other jobs off the machine
while a timed run is going.

Only harness numbers count. Timing a function from Python includes the call overhead, so a
Python-level reading tells whether a case builds, never how fast it is.

### Study and report

```bash
uv run benchmarks/run.py study --out-dir benchmarks/results/<study-name>
uv run benchmarks/run.py study race_cars unbumpercars --out-dir benchmarks/results/<study-name>
uv run benchmarks/run.py report benchmarks/results/<study-name>
```

`study` runs the Hessian sweeps of the published study, defined as selectors in `SWEEP_GRID` in
`study.py`: `race_cars`, `npmpc`, `unbumpercars` and `chain`, or the entries it is given.
It times each call for at least half a second, checks the `performance` governor and disabled
boost unless given `--no-headline` or another `--boost`, and holds `~/.scaly-measuring` while it
runs so that other work on the machine can wait. It writes each entry's CSV to
`sweep/<entry>/<entry>.csv` in the study directory, records each command and its exit status in
`study.json` and ends with `report`. It refuses a directory that is not empty unless given
`--overwrite`. `report` writes a `table.md` beside each sweep CSV and the combined `report.md`.

## The CSV

Each row is one input set of one case at one size.

| Column | Meaning |
| --- | --- |
| `case`, `size`, `input_index` | what was measured |
| `process_id`, `repetition`, `order` | the process, the repetition, and the place of the case among the implementations of its kernel |
| `compile_status`, `runtime_status`, `note` | the outcome: `ok`, a time or size limit, a failed check, or an error with its message |
| `runtime_ns` | Google Benchmark's CPU time per call |
| `codegen_ms`, `build_ms`, `render_ms` | building the function and writing its C, and the two parts of that time |
| `compile_ms`, `kernel_compile_ms`, `wrapper_compile_ms`, `link_ms` | compiling the generated C, the Google Benchmark wrapper and the link, and their total |
| `source_bytes`, `source_lines`, `source_constant_bytes` | the generated C files, and the text of their `static const` array definitions |
| `executable_bytes`, `executable_constant_bytes` | the compiled objects without the wrapper, as `size` reports them, and their read-only data |
| `inputs_sha256`, `input_bytes`, `output_bytes` | a digest of the input bytes in argument order, and the sizes of the inputs and outputs |
| `workspace_bytes`, `state_bytes`, `stack_bytes`, `frame_bytes` | the workspace the caller provides, solver state prepared before the timed call, the stack the call uses on Linux and macOS, and Scaly's estimate of its own stack frame |
| `vector_width`, `argument_pointers`, `result_pointers` | the vector width of Scaly's build recipe and the lengths of the argument and result arrays |
| `dispatch_trip_count`, `dispatch_workspace`, `dispatch_arithmetic` | for a function with mapped calls, the trip count and floating-point operations per iteration of the mapped loops that do the most arithmetic, and the largest scratch space of any mapped call |
| `layout`, `nnz`, `coloring_width` | for a sparse derivative, which part of the matrix it stores, its number of nonzeros and, for Scaly, the number of compressed directions it evaluates |

A row of a CasADi case describes CasADi's generated code called through a small Scaly function.
Its source and object sizes include that wrapper, about 3 to 4 kB of C and 300 to 500 bytes of
object code, and its `workspace_bytes` includes a few bytes of rounding. `frame_bytes`,
`vector_width`, `argument_pointers` and `result_pointers` describe the wrapper, not CasADi's code,
and CasADi leaves `coloring_width` and the dispatch columns empty. `coloring_width` cannot be
compared across implementations.

## Adding a problem

A problem is `problems/<name>.py`, or a package `problems/<name>/` whose `__init__.py` holds the
formulation in Scaly, its dense reference, the formulation in CasADi, the sampled values and then
`CASES`, with an optional `README.md`. The registry finds it by its `CASES`, a tuple of `Case`. The
Cholesky problem is a complete example:

```python
from typing import Annotated

import numpy as np

import scaly as sc
from benchmarks.harness.case import Case, Sample


def build(n: int) -> sc.Function:
  @sc.function("benchmark_cholesky")
  def factor(A: Annotated[sc.MatrixXd, (n, n)]):
    return sc.linalg.cholesky(A)

  return factor


def sample(n: int, function) -> Sample:
  matrix = np.random.default_rng(0).standard_normal((n, n))
  A = matrix @ matrix.T + np.eye(n)
  expected = np.linalg.cholesky(A)

  def check(index: int, outputs: tuple[np.ndarray, ...]) -> None:
    L, status = outputs
    np.testing.assert_equal(status, np.zeros((), np.int32))
    np.testing.assert_allclose(L, expected, rtol=1e-12, atol=1e-12)

  return Sample(((A,),), check)


CASES = (Case("cholesky/factor/scaly", (4, 16, 32), build, sample),)
```

`build` returns the function at one size. `sample` receives the size and the built function and
returns a `Sample`: one or more input sets, each a tuple of arrays in the function's input order,
and a check that raises on a wrong output for one set. The harness writes the inputs, calls the
compiled code once per set, runs the check on its outputs and times the cell only if every set
passes. A `Sample` can also carry `state_bytes`, for solver state prepared outside the timed call,
and `columns`, values for the CSV columns that only some cases fill, such as `layout` and `nnz`.
A new column of that kind is added to `FIELDS` in `harness/cell.py`.
Each cell receives its case in a fresh process by pickling, so `build` and `sample` are module-level
functions or partials of them. A case that needs a solver plugin names it in `solvers`.

An NLP problem states its formulations and sampled values and lets `benchmarks.nlp.nlp_cases`
make the `hess` and `jac` cases, as [`chain`](problems/chain) does. To compare with another code
generator, call its C from a Scaly function through `sc.extern`, as `benchmarks.nlp.casadi_function`
does for CasADi.

The check is the problem's only correctness test. It compares the compiled result with a
reference built independently of the code under test. Build a dense derivative reference from the
stage function, not by differentiating an unrolled copy of the whole formulation, which can take
gigabytes at long horizons. Make sure a new check can fail, by perturbing what it checks and
watching it fire. Scaling a cost does not move its minimizer, for example, so it cannot disturb a
check on a solution.

Everything that tests Scaly itself belongs in `tests/`, as
[Conventions](../docs/dev/conventions.md#tests-against-benchmarks) explains. A test reaches a
problem only through `benchmarks.registry`.
