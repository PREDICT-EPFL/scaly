# Environment variables

Scaly's environment settings select the compiler used for Python evaluation,
locate cached artifacts and visualization recordings, and configure native
solver discovery.
They apply to the Python process that reads them. Setting them before starting
that process avoids a mixture of old and new settings in already loaded
functions.

For example, this command reports the toolchain with Clang selected:

```bash
SCALY_CC=clang uv run scaly_toolchain
```

The report includes the resolved compiler path, cache location, and available
solver libraries. These settings do not change how your application's build
system compiles exported C.

## Compiler selection and optimization

| Variable | Default | Meaning |
| --- | --- | --- |
| `SCALY_CC` | `zig cc` from the `toolchain` extra or, on Windows, the core package, then `CC`, then `cc` from `PATH` | Compiler command for numerical evaluation |
| `SCALY_CC_OPT` | `-O2` | One optimization flag passed to that compiler |
| `SCALY_VECTOR_LIBM` | Native host detection | `none` for scalar math calls or `glibc` for supported vector math functions |
| `SCALY_AVX512` | Host detection | `1` forces AVX-512 on and `0` forces it off for native x86-64 builds |

An explicit `SCALY_CC` takes precedence over the `toolchain` extra and `CC`. Its value is an executable
name or path, such as `clang` or `/usr/bin/clang`, or a command with arguments,
such as `zig cc`. Quote an executable path containing spaces. Arguments are passed
directly to the compiler without a shell. If the selected executable cannot be found, Scaly does
not silently try another compiler.

`SCALY_CC_OPT=-O3` selects a different optimization level. It is a single
compiler argument, not a space-separated list of flags. Scaly also adds
`-fno-math-errno` and the host CPU flags (`-mcpu=native` on AArch64, or the
x86-64 flags below). With Clang on x86-64 it adds `-mno-gather -mno-scatter`
when that Clang accepts them, and with `zig cc` the same setting as CPU
features, because vector gather loads made the generated matrix-vector loops
slower than scalar code. With Clang 17 or 18, other than Apple Clang, it also adds
`-fno-slp-vectorize`, because their vectorizer for straight-line code miscompiles some generated
code. With GCC 12 or 13, when the native target has AArch64's Scalable Vector Extension (SVE) or
AVX-512, it adds `-fno-tree-loop-if-convert`, because their vectorizer miscompiles some masked loads.

On x86-64, Scaly probes CPUID once to choose whether native builds enable
AVX-512 and a vector width of 8:

| AVX-512 | Host without AVX10 | Host with AVX10 (and OS register state active) |
| --- | --- | --- |
| On | `-march=native` | `-march=x86-64-v4 -mtune=native` (with 512-bit AVX10) |
| Off | `-march=native -mno-avx512f` | `-march=x86-64-v3 -mtune=native` |

When `SCALY_AVX512` is unset, AVX-512 is on by default only for allowlisted
processors with native 512-bit execution: AMD Zen 5 desktop, server and Ryzen AI
Max (Strix Halo) models, and Intel Ice Lake-SP, Ice Lake-D, Sapphire Rapids,
Emerald Rapids, Granite Rapids and Diamond Rapids, provided the operating system
enables AVX-512 register state and QEMU software emulation is absent. Other
x86-64 processors keep AVX-512 off by default. That avoids AMD Zen 4 (where
GCC's AVX-512 code computed wrong values because a load into one half of a
register xmm16 to xmm31 can merge the wrong half), mobile Zen 5 parts that split
512-bit operations across 256-bit execution units, Intel Skylake-X processors
that lower clock speed under 512-bit instructions, and 256-bit-only AVX10 hosts.
It is also off with GCC before 13.4 and from 14.0 to 14.2, which compile some
AVX-512 shuffles wrongly.
Using `-march=x86-64-v3` or `-march=x86-64-v4` with `-mtune=native` on AVX10
hosts avoids a GCC 14.3 and 15 warning on `-mavx10.1` and ensures `-mno-avx512f`
does not leave AVX-512 enabled. `SCALY_AVX512=1` forces AVX-512 on, and
`SCALY_AVX512=0` forces it off everywhere. Scaly reads it once, when it is
imported. Set `SCALY_AVX512=1` only with a processor and a compiler known to
handle AVX-512 correctly.

The Python compiler detects a fixed vector width for the native CPU. On supported x86-64 hosts
with glibc 2.35 or newer, it also selects the libmvec vector math library. `SCALY_VECTOR_LIBM=none`
forces scalar math calls. `SCALY_VECTOR_LIBM=glibc` requests libmvec explicitly and requires a
compatible target. With libmvec selected, Clang and `zig cc` also get `-fveclib=libmvec`, so
loops that they vectorize call libmvec too. Vector and scalar math implementations can produce
different rounded results.
`scaly_toolchain` reports the detected native build recipe.

The build recipe, the compiler and its flags, and the CPU that `-march=native` resolves to
contribute to the cache key. Changing the optimization level or pointing `SCALY_CC` at another
compiler therefore produces a different artifact when the function is compiled again, and several
machines can share one cache directory. An already loaded function continues using its current
library. See [compilation and caching](codegen.md#compilation-and-caching-in-python).

## Cache directory

`SCALY_CACHE_DIR` holds generated source and compiled function libraries. It
defaults to `$XDG_CACHE_HOME/scaly/jit`, otherwise `~/.cache/scaly/jit`. A path
beginning with `~` expands to the user's home directory. Compiled artifacts can
be deleted and are rebuilt on a later compilation.

## Visualization recordings

`SCALY_VIZ_DIR` holds the recordings that [`scaly.viz`](../api/viz.md) writes
for marked functions. It defaults to `$XDG_CACHE_HOME/scaly/viz`, otherwise
`~/.cache/scaly/viz`.

## Native solver builds

`SCALY_BUILD_SOLVERS` controls the PIQP, IPOPT and Fatrop plugin build hooks when
installing from source. It does not rebuild libraries in an installed wheel.

| Value | Behavior |
| --- | --- |
| `auto` | Default. Try cached and released native libraries, then build from source. Editable installs may skip unavailable toolchains. |
| `skip`, `0`, or `false` | Skip native solver builds |
| `required`, `1`, or `true` | Require native libraries even for an editable install, using the cache and releases first |
| `source` or `force` | Compile from source even when cached or released libraries match |

`SCALY_SOLVER_CACHE` sets the directory where the build hooks keep finished
builds, shared by every source checkout on the machine. It defaults to
`$XDG_CACHE_HOME/scaly/solvers`, otherwise `~/.cache/scaly/solvers`.

Skipping a build does not provide a Python solver alternative. Solver calls
still need the native libraries. This setting is mainly relevant to source
checkouts and custom packaging. [Installation](installation.md) covers normal
package installation, and [Contributing](../dev/contributing.md#setup) lists
the source-build requirements.

## Custom solver-library locations

Installed plugins normally supply the required headers and libraries. The
following settings select custom builds or help diagnose library discovery:

| Variable | Meaning |
| --- | --- |
| `SCALY_SOLVER_INCLUDE_DIR` | Directory containing solver C headers |
| `SCALY_SOLVER_LIB_DIR` | Directory containing solver shared libraries |
| `SCALY_<NAME>_LIB` | Absolute path of one solver's library, such as `SCALY_PIQP_LIB` or `SCALY_IPOPT_LIB` |

The include and library overrides add locations before the plugin's locations.
A custom library still needs matching headers and its own native dependencies.
An exact library path alone does not supply those headers. `scaly_toolchain`
checks that exact file, and generated code links the library of the usual name
from the same directory.
`uv run scaly_toolchain` shows the resolved locations and whether the libraries
can be loaded.
