# Installation

Scaly supports Python 3.12 or newer on Linux, on Apple silicon Macs, and on
Windows for x86-64 processors only. Numerical function calls compile generated
C, so the Python package needs access to a C compiler even when the application
itself is entirely Python.

## The core package and solver plugins

The core package provides symbolic expressions, functions, derivatives, and
C generation. It can be installed in a uv project or a Python environment:

```bash
uv add scaly
# or
pip install scaly
```

Optimization solvers are optional packages:

| Solver | uv command | pip command |
| --- | --- | --- |
| PIQP, for convex quadratic problems | `uv add "scaly[piqp]"` | `pip install "scaly[piqp]"` |
| IPOPT, for nonlinear problems | `uv add "scaly[ipopt]"` | `pip install "scaly[ipopt]"` |
| Scaly SQP, for nonlinear problems | `uv add "scaly[sqp]"` | `pip install "scaly[sqp]"` |
| Fatrop, for nonlinear problems with stage structure | `uv add "scaly[fatrop]"` | `pip install "scaly[fatrop]"` |
| All solvers | `uv add "scaly[solvers]"` | `pip install "scaly[solvers]"` |

A solver plugin connects the symbolic problem to a native optimization library.
The solver wheels include those native libraries. If no wheel matches the
platform, a source build needs additional tools, described in
[Contributing](../dev/contributing.md#setup). The
[backend guide](solver_backends.md) compares the supported problems and
solver options.

On x86-64, the PIQP and Fatrop wheels need a processor with AVX2 and FMA instructions:
Intel Core processors from Haswell (2013) on, or any AMD Zen processor. Scaly SQP
uses PIQP, so it needs them too. On an older processor, or in a virtual machine
whose CPU model hides AVX2, these solvers crash with an illegal-instruction error. The
IPOPT wheels run on any x86-64 processor.

The commands above install the latest stable release. uv and pip install a
pre-release, such as an alpha, only when the request names its version:

```bash
uv add "scaly[solvers]==0.2.0a1"
# or
pip install "scaly[solvers]==0.2.0a1"
```

The extras then select solver plugins compatible with that version. With uv
older than 0.12, add `--prerelease=allow` to the command, because those versions
do not accept pre-releases of the plugins otherwise.

## Compiler selection

On Linux and macOS, Scaly normally uses `cc` from `PATH`. Apple's command-line
developer tools provide it on macOS, and `build-essential` provides it on Debian
and Ubuntu. On Windows, the core package depends on `zig-bin`, which installs
`zig cc` into the Python environment. Scaly uses it without Visual Studio, MSYS2
or a separate MinGW installation.

On Linux and macOS, the `toolchain` extra installs the same compiler as a Python
package:

```bash
uv add "scaly[toolchain]"
# or
pip install "scaly[toolchain]"
```

It brings `zig cc` 0.17 from the `zig-bin` package. `zig cc` is a Clang driver
that ships with its own C runtime support, so the same Clang compiles numerical
functions on every system. When `zig-bin` is installed, Scaly prefers it to
`CC` and `cc`.

The first compilation on a machine takes longer while zig builds that runtime
support into its own cache. Scaly compiles for the host processor, so zig builds
it once per processor model and zig version, and builds it again when its cache
moves to a machine with another processor. It takes 2 to 3 seconds on Linux and
macOS. On Windows, where zig also builds a MinGW-w64 C runtime, the first
compilation of a small function took about 13 seconds on a recent desktop
processor, and about 0.4 seconds in later processes. On a four-core Windows
runner of GitHub Actions it took 1.3 to 1.5 minutes, so a test with a time limit
should compile one function first.

`SCALY_CC` selects a different compiler and takes precedence over all of
these. If it is unset and `zig-bin` is not installed, Scaly respects `CC`
before falling back to `cc`.

For example, this selects Clang for one process:

```bash
SCALY_CC=clang uv run scaly_toolchain
```

## Tested environments

Scaly is tested every night in these environments with Python 3.14, and on x86-64 Ubuntu also
with 3.12 and 3.13. Other compilers and systems may work, but they are not tested.

| System | Architectures | C compilers |
| --- | --- | --- |
| Ubuntu 22.04 | x86-64 | GCC 11 and Clang 14 |
| Ubuntu 24.04 | x86-64, arm64 | GCC 13, and Clang 18 and `zig cc` 0.17 on x86-64 |
| Ubuntu 26.04 | x86-64, arm64 | GCC 15, and Clang 22 on x86-64 |
| macOS 15 | arm64 | Apple Clang 17 (Xcode 16.4), and `zig cc` 0.17 |
| macOS 26 | arm64 | Apple Clang 21 (Xcode 26) |
| Windows Server 2025 | x86-64 | `zig cc` 0.17 |

The selected executable must exist. An invalid override does not fall back to
the system compiler. [Environment variables](env_vars.md) describes the
compiler and cache settings.

## Reading the toolchain report

`scaly_toolchain` reports the selected compiler, the compiled-function cache,
the native compilation settings, and the installed solver libraries:

```bash
uv run scaly_toolchain
```

In an environment installed with pip, the command is `scaly_toolchain`.
An excerpt from a Linux installation with IPOPT available looks like this.
Paths are shortened, and other installed solvers are omitted:

```text
Scaly native toolchain
  cache root: /home/user/.cache/scaly/jit
  cc: /usr/bin/cc (PATH)
  native build recipe:
/* Scaly build recipe
 * CPU baseline: host-local native CPU
 * vector_width=4, dialect=gnu, vector_libm=glibc, reciprocal=False, frame_budget=65536
 * Math library: glibc x86-64; tanh requires glibc >= 2.35
 * gcc -O3 -DNDEBUG -march=native -mno-avx512f -fno-math-errno -c module.c
 * clang -O3 -DNDEBUG -march=native -mno-avx512f -fno-math-errno -fveclib=libmvec -c module.c
 * Link with: -lmvec -lm
 */
  solver source: plugin
  include dirs: .../scaly_ipopt/include, ...
  lib dirs: .../scaly_ipopt/lib, ...
  ipopt: .../scaly_ipopt/lib/libipopt.so
  ipopt discoverable: True
  ipopt loadable: True
  ...
  native solver consumer flags: -I... -L... -Wl,-rpath,... -lipopt ...
```

The native build recipe describes the detected CPU and vector math settings.
Its `gcc` and `clang` lines are the suggested commands for building exported
code. Numerical evaluation from Python uses the same CPU and math flags but
compiles with `SCALY_CC_OPT`, `-O2` by default, as described in
[environment variables](env_vars.md#compiler-selection-and-optimization).
Vector width and library selection vary by machine. The
[code generation guide](codegen.md) explains these choices and how to select
them for exported code.

`discoverable` means Scaly found the library and its C headers. `loadable`
also checks that the operating system can load the library. A library can be
present but fail to load because one of its native dependencies is unavailable.
The final line reports the include and link flags for native solver consumers.
Solver graphs declare these requirements through their external libraries.

A `cc: <missing>` line prevents numerical evaluation of any function. A missing
solver library only affects functions that use that solver. For an installed
plugin, failure to locate or load its native library raises
[`sc.SolverLibraryError`](../api/solvers.md#scaly.solvers.paths.SolverLibraryError).
Missing compiler and solver-library problems can therefore be diagnosed
separately.

## A numerical check

Importing scaly alone does not check C compilation. Evaluating this function
checks the numerical path as well:

```python
import numpy as np
import scaly as sc


@sc.function
def energy(x: sc.Vector3d) -> sc.DenseTensor:
    return sc.sumsqr(x)


value = energy(np.array([1.0, 2.0, 3.0]))
np.testing.assert_allclose(value, 14.0)
print(value)
# 14.0
```

This example needs no solver plugin. [Getting started](getting_started.md)
introduces the symbolic model and adds an optimization solve.
