# Contributing

To contribute a change, set up a checkout and run the checks below. You do not need to build the
optional solvers to work on expressions, derivatives, or most compiler tests.

Use [Tracking work](issue_tracking.md) to find issues, interpret planning metadata, and check
dependencies and overlapping work before starting a change.

## Setup

```bash
git clone https://github.com/PREDICT-EPFL/scaly.git
cd scaly
uv sync
```

Run commands through `uv run` so they use the project's pinned environment. For example, use
`uv run pytest` for tests and `uv run benchmarks/run.py` for the benchmark script.

Scaly itself is pure Python, but the `scaly-piqp`, `scaly-ipopt` and `scaly-fatrop` plugins vendor
their solvers and look first in the local solver cache, then in the newest PyPI release. A compatible release
wheel supplies its libraries, headers and licenses when its recorded native-input hash matches
the checkout. The hook verifies the download against PyPI's SHA-256 before copying any files.
An offline machine, a missing platform wheel or a different hash falls back to a source build.
Only source builds need a system C++ compiler and, for IPOPT, a Fortran compiler. CMake comes
from PyPI as a build requirement:

```bash
# macOS
brew install gcc

# Debian / Ubuntu
sudo apt-get install gfortran build-essential
```

On Windows, IPOPT source builds use MSYS2 UCRT64, which targets the Universal C Runtime. Install
its GFortran, CMake and Ninja packages with Git, make, patch, diffutils and pkgconf, as the
[CI build action](https://github.com/PREDICT-EPFL/scaly/blob/main/.github/actions/build/action.yml)
does, and add its `ucrt64/bin` and `usr/bin` directories to `PATH`. The hook runs source-build
commands through its MSYS2 shell.

Then:

```bash
SCALY_BUILD_SOLVERS=required uv sync
```

A source build takes 5 to 8 minutes on Linux and macOS, and about an hour on Windows, most of it
for OpenBLAS. Builds are shared by checkouts through `~/.cache/scaly/solvers`. The native-input
hash covers the plugin's `native_build.py` recipe, `build_config.json` and license texts.
The hook and shared lookup helper stay outside it, so lookup fixes reuse existing native libraries. Released
libraries are cached by this hash and platform alone. Source builds also include compiler
identity and build environment in their key. Without an explicit compiler selection, lookup can
reuse the recorded compiler build even when the machine's default compiler differs. Explicit
`CC`, `CXX` and `FC` selections must match the cached build. Builds unused for 30 days are deleted. A failed
build keeps its sources and build trees in the cache directory, at the path it prints.

`SCALY_BUILD_SOLVERS=required` makes a missing toolchain fatal when neither cache nor PyPI can
supply the libraries. The default `auto` lets an editable install skip them instead, and the
solver tests then skip. `SCALY_BUILD_SOLVERS=skip` skips native preparation entirely.

To force compilation even when cached or released libraries match, use
`SCALY_BUILD_SOLVERS=source uv sync --reinstall-package scaly-piqp --reinstall-package scaly-ipopt --reinstall-package scaly-fatrop`.
The Monday nightly uses the same forcing value. Releases use the ordinary lookup order, so their
native libraries remain byte-identical until the recipe changes.

In the three vendoring plugins (`scaly-piqp`, `scaly-ipopt`, `scaly-fatrop`), a new vendored
dependency needs an entry in `src/scaly_*/build_config.json`, which pins its version, and an entry
in the part of that plugin's `native_build.py` that writes `THIRD_PARTY_NOTICES.md` and copies
the license texts into the wheel. A test in each of those plugins fails when a pinned dependency has no
license directory: `test_*_notices.py` for PIQP and IPOPT, and `test_fatrop_build.py` for Fatrop.

## Run the checks

```bash
uv run pytest -n=auto              # default suite in parallel
uv run ruff check                  # lint
uv run ruff format --check         # formatting, as CI runs it; drop --check to fix
uv run ty check --error-on-warning # types, including expected-error assertions
```

Run all four before you consider a change done. `pytest` collects `tests/` and `plugins/`.
Strict type checking covers the assertions in `tests/typing/`. An expected error that disappears leaves an unused ignore, which fails the check.

Type checking also covers the benchmarks. Their CasADi imports are treated as `Any`
because CasADi does not supply complete type information. This exception applies only
to benchmark files, so Scaly calls and the benchmark code's own annotations remain checked.

The default suite skips both `slow` and `nightly` tests. Mark extra deterministic cases
`@pytest.mark.slow` and exhaustive sweeps or fresh random searches `@pytest.mark.nightly`.
Cases in the dedicated nightly jobs also carry `nightly_fuzz` or `nightly_maros`.
Use `uv run pytest -n=auto -m "not nightly"` for the Platforms selection and
`uv run pytest -n=auto -m=` for the full suite. Use `-m nightly` to run only the nightly cases.

The root `conftest.py` checks the node-ID baseline when collecting the complete suite with `-m=`.
CI checks this in `lint`. After adding, removing, or renaming a test, regenerate it from the complete
collection:

```bash
(
  set -e
  raw=$(mktemp)
  fresh=$(mktemp)
  trap 'rm -f "$raw" "$fresh"' EXIT
  uv run pytest --collect-only -q -m= >"$raw" 2>/dev/null || true
  grep -E '^(tests|plugins)/[^:]+\.py::' "$raw" | LC_ALL=C sort >"$fresh"
  test -s "$fresh"
  mv "$fresh" tests/baseline/pytest_nodeids.txt
)
generation_status=$?
[ "$generation_status" -eq 0 ] && uv run pytest --collect-only -q -m=
```

The first collection can exit nonzero because the existing baseline is stale or missing. The recipe
discards its error output: written to the same file, the error can land in the middle of a node ID
and corrupt the baseline. The `grep` keeps only pytest node IDs, including parameter IDs with
spaces, and `sort` makes the file deterministic. The final collection must pass.
The baseline merges by union so concurrent additions do not conflict, and the check still catches stale results.

A test that needs a built solver carries a marker:

```python
@pytest.mark.solver("piqp")
def test_something(): ...
```

The root `conftest.py` skips those when the library is absent; CI installs every solver wheel and
requires every solver. Never hand-roll a "is the solver loadable" skip condition.

## Tests for a generated solver

Pull requests and the merge queue each aim to finish in 15 minutes on a typical run and in 20
minutes on nine runs out of ten. Nearly all of that time is pytest, and the tests of generated
solvers are its largest family, so a new solver comes with a budget.

- **On every pull request**, a new generated solver runs one small end-to-end problem per
  backend, compared with a reference solver. Beside it go the checks of its status codes and
  failure cases, and one update of the problem data followed by a second solve where the solver
  supports updates.
- **Marked `slow`**, the same comparison runs over a matrix that varies problem families,
  horizons, settings and backends together. Run it before landing a change to the solver or to
  the compiler paths it relies on, with `uv run pytest -n=auto -m slow <test file>`.
- **Marked `nightly`**, exhaustive problem sets and fresh random searches run every night. A
  random search reports the seed of a failure, and each failure it finds becomes a fixed test in
  the default suite.

Put the mark on the individual parameters with `pytest.param(..., marks=pytest.mark.slow)`, so
that the collected node IDs stay the same in every selection. Compile a solver once in a module
fixture and let the tests of that module share it, and solve a reference problem once per problem
when the comparison repeats per backend. When a large problem is the only one that reaches a
special branch, write a small differential test for that branch before moving the large problem
to `slow`.

The `solver` marker says which native library a test needs. It says nothing about cost. A
generated solver needs no native library and its tests can be the expensive ones, so do not
select the fast tests with `-m "not solver"`.

## What CI runs

Pull requests and the merge queue run the same jobs of `ci.yml`, all on the Python version in
`.python-version`:

- `lint` runs Ruff, the format check, the node-ID baseline and ty three times: at the oldest
  supported Python, at 3.14 and for Windows. On a pull request it also rejects a title with a
  conventional-commit prefix, since the title becomes the commit title on main. Ruff forbids
  `sys.version_info`, because CI runs a single Python version and would never test the other branch.
- `docs` builds the site and fails on any warning, such as a broken link.
- `random-programs` runs `uv run -m tests.fuzz.slice --sanitizers` when the change touches
  `src/scaly/ir/`, `ad/`, `passes/`, `codegen/`, `function/` or `tests/fuzz/`, and passes at once
  otherwise. It runs the slow random programs one process per program with a limit of fifteen
  minutes each, so a program that hangs is reported by its seed instead of stopping the job.
- `platforms / linux-x86_64` builds the wheels and checks clean installations. Its pytest suite
  includes the Scaly closed-loop examples and skips tests marked `slow` or `nightly`.
- `smoke / linux-x86_64` builds the wheels and runs the benchmark smoke checks.
- `ci` passes only when every other job passed. It is the one required check, and its summary
  reports the Linux build, install, test and smoke results.

`Platforms` runs after each push to main, except changes confined to `internal/**`. It runs the
default and slow tests on linux-x86_64, linux-arm64, macos-arm64 and windows-x86_64,
and repeats them on linux-x86_64 with JIT index verification. One push run executes at a time, with
at most one waiting. A newer push replaces the waiting run. Manual runs use separate concurrency groups per
branch, including on main, so they cannot replace a waiting push run.

A pull request touching the toolchain, plugins or workflows must run `Platforms` on its branch
before merge, and all platforms must pass:

```bash
gh workflow run platforms.yml --ref <branch>
```

A failing push run opens or updates the issue labelled `ci:platforms-failing`. The first green
push run closes it. Fix a red Platforms issue before starting new work. Manual runs do not update
this issue.

Platforms saves uv and native-library caches on main for every platform. The native cache tracks each plugin's `native_build.py`, `build_config.json` and
`licenses/`, so Python wrapper and lookup changes reuse the libraries. Google Benchmark builds
are cached per compiler. Release validation uses Nightly or Release artifacts, independently of CI.

## Nightly and release checks

The nightly builds wheels on all four platforms. Its toolchain and Python matrices cover the
default and slow tests and the nightly cases that benefit from several environments.

- `toolchain / <image> <compiler>` runs the unit tests and benchmark smoke with each compiler
  and runner image.
- `python / <version>` runs only the unit tests on linux-x86_64 for every Python version in the
  package classifiers.
- `fuzz` draws fresh random programs once on linux-x86_64. Failures report the program seed.
- `maros-meszaros` runs the exhaustive Maros–Mészáros cases once on linux-x86_64. The smaller
  selection also runs in the toolchain and Python matrices.
- `benchmarks / <platform>` runs the benchmark smoke with more CasADi implementations, and one
  sweep in two fresh processes, on each of the four platforms. The toolchain jobs run the
  closed-loop examples as part of pytest.

Nightly compile caches and Google Benchmark builds start cold. The nightly saves native
libraries and Google Benchmark builds on main so pull requests can reuse them. On Mondays the
native builds also start without a cache and compile the vendored solvers from source. A manual
nightly run accepts `rebuild-native` to exercise this source build on another day.
Scheduled runs skip an unchanged main except on Mondays.

A failing scheduled run opens or updates one issue with the labels `source:maintainer`, `kind:bug`
and `area:tooling`. It adds `area:benchmarks` while a benchmark entry fails and removes that label
when only other entries fail. The first passing run closes the issue.

A release reuses completed checks and their built files for the exact release commit on main.
It first looks for completed TestPyPI verification, then a completed full nightly. With neither
available, it builds and runs the full nightly suite. An unchanged nightly that skipped its tests does not
qualify, and missing or expired files force fresh validation. A fresh run on Monday also rebuilds
the native plugins from source.

A `pypi` release automatically uploads to TestPyPI, checks clean installations, then publishes the
same files to PyPI. It skips the TestPyPI checks when those files already passed them for this
commit. A `testpypi` release stops after those checks. Neither target pauses for manual approval,
and the run summary links to any earlier validation it reused.

## Where things live

`tests/` mirrors `src/scaly/` directory for directory, so a change to `src/scaly/passes/range/`
has its tests in `tests/passes/range/`. Outside the mirror:

- `tests/integration/` holds workload-shaped end-to-end checks.
- `tests/benchmarks/` tests the benchmark harness, the registry of cases and properties of the
  generated benchmark kernels.
  [Conventions](conventions.md#tests-against-benchmarks) explains which side a check belongs on.
- `tests/fuzz/` draws random programs and compares their compiled results and derivatives with NumPy.
  The default and slow tests use fixed seeds. Nightly also draws fresh programs. A failure prints
  a small program that can be pasted into a test. To cover a new operation, add one `@op` function to `tests/fuzz/programs.py`.
  Before each call the runner fills the outputs, the workspace and the stack with NaN, so a
  program that reads memory it never wrote disagrees with NumPy. `test_memory_poison.py` checks
  that and runs programs with all their arrays in the workspace. `uv run -m tests.fuzz.slice`
  runs the slow programs one by one under a time limit, as CI does for compiler changes.
- `tests/test_guide_examples.py` runs every Python example of the user guide, one page at a time.
  A guide example that must fail states the error it raises.
- `tests/typing/` holds the expected-error assertions that `ty check` covers.
- `tests/baseline/` holds `pytest_nodeids.txt` and the generated-C snapshots under `c/`, checked by
  the root-level `tests/test_c_snapshot.py`.

Two root-level tests are structural and permanent. `tests/test_import_layering.py` holds the
import-layer table, the two sanctioned exceptions and the acyclicity check. A new module needs an
entry in `IMPORT_LAYERS`. `tests/test_import_boundaries.py` pins the public names: that `sc.Expr` is
`scaly.ir.expr.Expr`, that every dialect verifies through the same types, and that retired module
paths stay retired.

The integration tests include fourth-order Runge-Kutta stage derivatives in
`tests/integration/test_stage_transcription.py` and chained mapped functions in
`tests/integration/test_vmap.py`. They compare mapped and unrolled versions of the same calculation,
including values, Jacobians, and Hessians. These comparisons detect errors that would otherwise
appear as missing nonzero derivative entries.

## Making a change

Read [the architecture](../how_it_works/architecture.md) first, then [The codebase](codebase.md).
[Where to add things](codebase.md#where-to-add-things) lists, for each kind of change, every
file it touches. Adding a scalar operation touches seven.

Then read the surrounding code, follow what is already there, make a focused change, run the
narrowest relevant check, then widen. Match the style you find, as described in
[Conventions](conventions.md).

Anything touching the IR, differentiation or code generation runs the full suite. Those paths break
subtly and are expensive to debug later.

NumPy and SciPy are Scaly's only runtime dependencies. Do not import `torch`, `tinygrad`, or
another library at run time. Prefer a small local implementation, as with
`scaly.utils.load_torch_state_dict`.

## Adding a solver backend

A backend is a separate distribution under `plugins/`, discovered by entry point, providing
packaging metadata and one code generation hook. The contract is in
[Solver plugins](solver_plugins.md).

## Documentation

The site is built with [Zensical](https://zensical.org):

```bash
uv run --only-group docs zensical serve    # live preview
uv run --only-group docs zensical build    # into site/
```

Everything under `docs/` is published. Zensical has no exclusion mechanism, so anything that should
stay unpublished lives in `internal/` at the repository root, including design notes and investigation records.
Actionable work lives in [GitHub Issues](https://github.com/PREDICT-EPFL/scaly/issues).

The API reference is generated from docstrings, so a new public name needs one. Use Google style
and say what the thing is for instead of restating its signature.
