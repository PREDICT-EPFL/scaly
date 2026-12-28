# Generated code and compilation

This page opens up the C file that Scaly writes and follows it through the
compiler and the Python cache. The [code generation
guide](../guide/codegen.md) covers how to export, build and call a module,
including the typed headers, the sparse coordinate tables and the CasADi
queries. This page explains what is inside the files and why they are built
the way they are.

## An annotated module

Here is a stage function mapped over a ten-step horizon, followed by a call
that takes a terminal cost on the last state:

```python
from typing import Annotated

import scaly as sc
from scaly.codegen import render_c_module

@sc.function
def euler(z: sc.Vector2d, u: sc.Scalar64) -> Annotated[sc.DenseTensor, "znext"]:
    return sc.stack([z[0] + 0.1 * z[1], z[1] + 0.1 * u.sin()])

@sc.function
def terminal(z: sc.Vector2d) -> Annotated[sc.DenseTensor, "cost"]:
    return (z * z).sum()

@sc.function
def rollout(zs: Annotated[sc.VectorXd, 20], us: Annotated[sc.VectorXd, 10]) -> sc.Tup[
    Annotated[sc.DenseTensor, "zn"],
    Annotated[sc.DenseTensor, "cost"],
]:
    zn = sc.vmap(euler, 10)(zs.reshape((10, 2)), us)
    return sc.tup(zn.ravel(), terminal(zn[9]))

print(render_c_module(rollout, vector_width=1).source)
```

`vector_width=1` turns off vectorization so the listing stays short. This is
the part of the printed `rollout.c` that evaluates the function. It leaves out
the overlap checks that both entries make unless the file is compiled with
`-DNDEBUG`:

```c
static inline void terminal_raw(const double* __restrict z, double* __restrict cost) {
  double v0 = z[0];
  double v1 = z[1];
  cost[0] = ((v0 * v0) + (v1 * v1));
}

static inline void SCALY_KERNEL_rollout(const double* __restrict zs, const double* __restrict us, double* __restrict zn, double* __restrict cost) {
  for (long long it = 0; it < 10; ++it) {
    int64_t v0 = (it * 2);
    int64_t v1 = (v0 + 1);
    double v2 = zs[v1];
    zn[v1] = (v2 + (0.10000000000000001 * sin(us[it])));
    zn[v0] = (zs[v0] + (0.10000000000000001 * v2));
  }
  terminal_raw((zn + 18), cost);
}

int rollout_abi(const void* const* arg, void* const* res, rollout_workspace_t* w) {
  if (!arg || !res) return SCALY_ERR_NULL_ABI;
  (void)w;
  if (!arg[0]) return SCALY_ERR_NULL_INPUT;
  if (!arg[1]) return SCALY_ERR_NULL_INPUT;
  if (!res[0]) return SCALY_ERR_NULL_RESULT;
  if (!res[1]) return SCALY_ERR_NULL_RESULT;
  SCALY_KERNEL_rollout((const double*)arg[0], (const double*)arg[1], (double*)res[0], (double*)res[1]);
  return SCALY_SUCCESS;
}

void rollout(const rollout_zs_t* zs, const rollout_us_t* us, rollout_zn_t* zn, rollout_cost_t* cost, rollout_workspace_t* w) {
  (void)w;
  SCALY_KERNEL_rollout((const double*)zs->data, (const double*)us->data, (double*)zn->data, (double*)cost->data);
}
```

`euler` has no procedure of its own. A mapped function is lowered inside its
loop, here as two scalar statements. `terminal` is an ordinary call and keeps a
procedure. It reads the last state from `zn` directly. The entry point passes a
pointer to element 18 and copies nothing (see
[lowering](lowering.md#loops-or-scalar-code)). `__restrict` tells the C compiler
that the buffers do not overlap, which the caller
[has to ensure](../guide/codegen.md#buffers-must-not-overlap).

## Build recipe

The full generated source starts with a comment that records its `BuildRecipe`. It
names the CPU baseline, the vector width, the C dialect, the math library, the
reciprocal policy and the frame budget, and it gives a GCC and a Clang command that build the file
the way Scaly expects. The same comment opens the header.

The recipe is not advice. Rendering made decisions that only hold under its
flags. With `vector_width="auto"`, the width is chosen by the preprocessor from
the target macros the compiler defines, so building without the recipe's
`-march` flag silently gives narrower vectors. With glibc vector math the
generated guards refuse to build at all. For a 64-element `sin` rendered with
`cpu="x86-64-v4", vector_width=8, vector_libm="glibc"`:

```console
$ cc -O3 -fno-math-errno -c waves.c
waves.c:43:2: error: #error "vector_libm=glibc width 8 requires __AVX512F__ and -lmvec"
$ cc -O3 -DNDEBUG -march=x86-64-v4 -fno-math-errno -c waves.c
```

The second command, with the recipe's flags, compiles. `-fno-math-errno` lets
the compiler inline and vectorize calls such as `sqrt`, because they no longer
have to set `errno`. Scaly never enables general fast-math flags. The
[guide](../guide/codegen.md#cpu-targets-vector-width-and-math-libraries)
lists the recipe options and their values.

The recipe leaves one rounding choice to the C compiler. A fused multiply-add
computes `a * b + c` in one instruction and rounds once, where a
multiplication followed by an addition rounds twice. The recipe does not set
`-ffp-contract`, and GCC and Clang both fuse by default when the target has
the instruction, which AArch64 always does and x86 does from `x86-64-v3`. The
same generated C can therefore differ in the last bits between compilers and
between targets. Adding `-ffp-contract=off` to the command gives up the fused
instruction and removes this one source of difference.

## Module layout

Every module has a main C source and one header. The source contains, in order:

1. The recipe comment and, for a C header, `#include` of that header.
2. System includes, vector typedefs and width macros.
3. The input, output, and workspace type definitions, and the status codes.
4. One `static inline void <callee>_raw(...)` per retained callee, followed by the root kernel.
5. The pointer-array entry and the typed entry.

A module of [several functions](../guide/codegen.md#several-functions-in-one-module)
has the entries of item 5 for each of them, and names every kernel `<name>_raw`.
They are lowered as one program with several entry points, so a procedure they
share appears once. An exported function that another one calls is lowered twice,
as an entry and as a callee, since only small callees are written out as scalar
code. When both give the same code, one is kept.

Distinct functions may share a Python name. Scaly gives their internal C
procedures distinct names and keeps each call attached to its own function.
The exported entry keeps its C identifier, so a clash with a reserved name
such as `log` raises `ValueError` before compilation. Buffer and loop names
are renamed when needed, including C++ keywords in typed headers.

A `_raw` procedure takes a const pointer per input, a writable pointer per
output, and one pointer per workspace array it needs. A caller passes the
slice after its own spills for each dtype. Sibling calls share those slices.
`terminal_raw` needs no workspace array.

A module that reaches a solver also exports a build manifest and external
wrapper sources. Each wrapper compiles with its oracles as a separate C
translation unit. It links to the plugin's native library and exports a solve
function, an option setter and a statistics accessor. The host entry validates
the pointer arrays when the caller uses the pointer-array entry. Both entries
supply solver options before they call the same kernel. [Solvers](solvers.md) describes what each wrapper does.

## The pointer ABI

The typed entry takes a pointer to each input and output struct and one
pointer to the workspace struct. The pointer-array entry `<name>_abi` accepts
separate input and output buffers with the same workspace. Python uses that
entry. A module containing a solver also exports `<name>_abi_with_options`
for the call-time [option arrays](../guide/codegen.md#solver-options-in-c).
The `casadi=True` export has its own five-argument entry and
[workspace queries](../guide/codegen.md#casadi-compatible-exports).

The pointer-array entry checks its arguments and returns a status.

| Code                    | Value | Returned when                                         |
| ----------------------- | ----- | ----------------------------------------------------- |
| `SCALY_SUCCESS`         | 0     | evaluation finished                                   |
| `SCALY_ERR_NULL_ABI`    | 1     | `arg` or `res` is null                                |
| `SCALY_ERR_NULL_WORK`   | 2     | `w` is null and the header reports workspace bytes       |
| `SCALY_ERR_NULL_RESULT` | 3     | an output that holds values has a null pointer        |
| `SCALY_ERR_NULL_INPUT`  | 4     | an input that holds values has a null pointer         |
| `SCALY_ERR_ALLOC_WORK`  | 5     | a CasADi entry could not allocate typed staging for external C |

An input or output with no stored values may have a null pointer. The `arg`
and `res` pointer arrays must still be non-null.

`rollout` has no workspace, so its entry casts `w` away and the
`SCALY_ERR_NULL_WORK` check is absent. The checks cannot tell whether a
non-null pointer refers to a buffer that is large enough. A solver that fails
to converge still returns `SCALY_SUCCESS`. Convergence is reported in the
statistics described [below](#solver-statistics).

### Alignment

The pointer-array entry needs the natural alignment of each input and output
element type. Vector loads and stores use types declared with that alignment and
`may_alias`, so they work on ordinary arrays. The typed input and output structs request 16-byte alignment.
Workspace members request 64-byte alignment, and each spilled slot starts at
a 64-byte offset within its dtype's member.

### C++ linkage

The source wraps its functions in `extern "C"` when compiled as C++, so the file
builds with either compiler and exports the same symbol. The C++ header
declares the entry `extern "C"` inside a namespace of the same name, so
`rollout::rollout` is the symbol a C caller reaches as `rollout`. With
`lang="cpp"` the source does not include the header, because a C++ header
cannot be included from C.

## Sparse outputs

A sparse derivative output is a sparse matrix output like any other: its buffer
holds the stored values in the output's declared layout, compressed-column by
default, and the header publishes that layout's index tables. Inside the graph
the values follow the row-major order of the pattern, and lowering writes them
in the declared order at the boundary. When the computed order already matches
the declared one, as for a solver oracle that declares the order its
derivative is computed in, the values are written straight into the output.
The [guide](../guide/codegen.md#sparse-output-patterns) shows the tables for a
concrete Jacobian, and [versioning](../dev/versioning.md) says what a release
promises about them.

## The CasADi layer

CasADi expects sparse values in compressed-column order, the default layout, so
`casadi=True` writes every sparse output directly into `res` and refuses a CSR,
coordinate or batched sparse output. The header's sparsity tables and the
`sparsity_out` query describe the same compressed-column order.

`casadi.external` passes a null pointer for an input or output with no values.
The sparsity queries keep its declared dimensions, with a shape `(0,)`
reported as a zero-by-one column vector.

## Solver statistics

A module that reaches a solver defines a fixed-width statistics struct in its
header and exports one `<solver>_stats` accessor per wrapper, which copies the
latest statistics of that wrapper into the caller's struct. The struct as it
appears in the header:

```c
#define SCALY_SOLVER_STATS_VERSION 3
#define SCALY_SOLVE_OK 0
#define SCALY_SOLVE_ACCEPTABLE 1
#define SCALY_SOLVE_MAX_ITER 2
#define SCALY_SOLVE_PRIMAL_INFEASIBLE 3
#define SCALY_SOLVE_DUAL_INFEASIBLE 4
#define SCALY_SOLVE_NUMERICS 5
#define SCALY_SOLVE_USER_STOP 6
#define SCALY_SOLVE_ERROR 7
typedef struct {
  int32_t version;
  int32_t status;
  int32_t native_status;
  int32_t iter;
  double obj;
  double t_total;
  double t_fe;
  double t_solver;
  double t_qp;
  double t_globalization;
  double t_glue;
  int32_t n_eval_f;
  int32_t n_eval_grad_f;
  int32_t n_eval_g;
  int32_t n_eval_jac_g;
  int32_t n_eval_h;
  int32_t _pad0;
  double primal_viol;
  double step_inf;
  double alpha;
  double merit_penalty;
  int32_t backtracks;
  int32_t qp_iter;
} scaly_solver_stats;
```

The layout is 136 bytes, and new fields are only ever appended with a version
bump. `version` is zero until the wrapper has run once. Fields a backend has no
use for stay zero.

Times are in seconds from a monotonic clock. `t_fe` is function evaluation,
and the wrapper sets `t_glue` so that
`t_total = t_fe + t_solver + t_qp + t_globalization + t_glue`. PIQP puts its
time in `t_qp`, IPOPT puts the time spent outside oracle calls in `t_solver`,
and Scaly SQP splits `t_qp` from the line search in `t_globalization`.

The statistics live in a `static` variable next to the wrapper's native
workspace, which is why a wrapper
[must not be called concurrently](../guide/solvers.md#solvers-in-generated-c).

## Compilation and caching

A numerical call such as `energy(x)` reaches the same `render_c_module` as an
export, with a recipe for the host machine. The first call on a fresh cache
compiles a shared library, and later processes reuse it. Timing
`energy.compile()` for the `energy` function from the guide, with
`SCALY_CACHE_DIR=/tmp/scaly-cache`:

```python
import time

start = time.perf_counter()
energy.compile()
print(f"compile() took {1e3 * (time.perf_counter() - start):.0f} ms")
```

On a fresh cache the first process prints 42 ms. A second process loads the
library the first one built, as [What a new process reuses](#what-a-new-process-reuses)
explains. Running it again with `SCALY_CC_OPT=-O3` prints 41 ms, because the new flag
gives a new cache key and a new compilation. The cache root then holds one
directory per key, each with `energy.c` and `libenergy.so`.

### The host recipe

On x86-64 the JIT first builds and runs a small CPUID program once per compiler
to read the processor model, AVX-512 and AVX10 support, operating-system
register state and QEMU software-emulation signature, then probes the compiler
with `-dM -E` under the resulting
[native flags](../guide/env_vars.md#compiler-selection-and-optimization). The
widest supported vector register sets a fixed vector width, 8 with AVX-512 or
4 with AVX2, and glibc vector math is selected on x86-64 with glibc 2.35 or newer.
On an AVX2 host the rendered recipe reads:

```c
/* Scaly build recipe
 * CPU baseline: host-local native CPU
 * vector_width=4, dialect=gnu, vector_libm=glibc, reciprocal=False, frame_budget=65536
 * Math library: glibc x86-64; tanh requires glibc >= 2.35
 * gcc -O3 -DNDEBUG -march=native -mno-avx512f -fno-math-errno -c energy.c
 * clang -O3 -DNDEBUG -march=native -mno-avx512f -fno-math-errno -fveclib=libmvec -c energy.c
 * Link with: -lmvec -lm
 */
```

The compiler commands in the recipe are for building an exported module
ahead of time. The JIT itself compiles with `-O2 -DNDEBUG -march=native -fno-math-errno`, or with
`SCALY_CC_OPT` in place of `-O2`, then, with Clang or `zig cc` on x86-64, the flags that turn off
vector gather loads where the compiler accepts them and `-fveclib=libmvec` when libmvec is
selected, followed by `-fPIC -shared`, the solver include, library and `rpath` flags, `-lmvec` when
selected, and `-lm`.

### The cache key

The key is a SHA-256 hash over, in order:

- a cache version string in `src/scaly/codegen/jit.py`, raised whenever
  generated code or the cache layout changes
- the function's name
- the rendered translation unit, which includes the recipe comment and the
  entry signatures
- a fingerprint of the compiler and host: the compiler command, the real path,
  size and modification time of its executable, its `--version` output, and
  the macros the host recipe probe prints, which name the CPU features and the
  compiler version
- for external libraries, fingerprints of their sources, headers, compilation
  flags and resolved native dependencies
- the full compile command apart from file paths: the optimization, `-DNDEBUG`, CPU and
  `-fno-math-errno` flags, `-fPIC -shared`, the link flags (solver paths,
  `-lmvec`) and `-lm`

Changing the optimization level therefore gives a new key, as the `-O3` run
shows. So does pointing `SCALY_CC` at another compiler, replacing the compiler
or a wrapper script at the same path, or running on a CPU with other features.
Scaly checks the executable's path and file metadata before reusing a compiler
probe in the same process. Replacing the executable reruns the probes even when
the replacement has the same size and modification time.
Numerical inputs and runtime solver tuning never enter the key. Structural
choices such as PIQP's `sparse` and SQP's `qp` change the generated interface and
therefore the key.

### Where artifacts live

Each key gets a directory under the cache root holding the exact source that
was compiled, as `<name>.c`, and `lib<name>.so` (`.dylib` on macOS). Both are
written to a file named after the process ID and then renamed into place, so
parallel test workers building the same function on a cold cache never see a
half-written library.

### What a new process reuses

A new process runs the Python body again when the decorator executes, which
traces the graph. It does not lower or render the graph when the cache already
holds its library. An index under the cache root maps a second key to each
library, computed from the traced graph instead of the rendered C. That key is
a SHA-256 hash over:

- a digest of the `Function`: its name, its input and output names, and every
  node's operation, type, name, lowering hint, constant values and attributes,
  with each called `Function` taken by its own digest
- a digest of the installed Scaly compiler and solver plugin source, with the
  Scaly, Python and NumPy versions
- the cache version, the host recipe, the compiler
  fingerprint, external-library fingerprints and the compile command, as
  in the cache key above, and the glibc version when glibc vector math is
  selected

A process that finds an entry loads the library it names, without lowering,
rendering or compiling the host graph or its solver oracles. Library fingerprints
still inspect declared headers and linked dependencies. A miss renders the host C
and solver bridges with the selected recipe, compiles them when the library is
not there yet, and records the library in the index. An entry names its library
by its path inside the cache root, so the cache can be moved, and a library
deleted behind an entry is rendered and compiled again. Entries are written
like the libraries, to a temporary file renamed into place.

A graph the digest cannot encode has no index key and is rendered as before.
So is a function that a [`scaly.viz`](../api/viz.md) recording watches, and a
function this process recompiled. A process whose compiler or solver plugin files
changed after Scaly was imported, or less than two seconds before, renders
every graph, because the files on disk may then not be the code that runs.
Visualization files and Python bytecode writes have no effect on the index key.
Within a process, a second `Function` with the same generated source finds the
artifact in an in-memory table and does not touch the compiler either.

`compile()` does all of this and loads the library without evaluating. It
opens the library with `ctypes`, resolves the entry and any `_stats`
accessors, and keeps the handle on the `Function`. On Linux a library that
reaches a solver is opened with `dlmopen` into a separate linker namespace,
shared with other external kernels whose dependency names resolve to the
same paths and contents. Conflicting versions use different namespaces. Each
namespace starts with libc and loads kernels with ordinary local symbol
lookup, so solver dependencies stay isolated from Python packages.

`recompile()` drops the handle and advances a process-local counter. It does
not compile. The next call or `compile()` uses another cache path whose key
includes the process ID and counter. That build renders the C, and leaves the
index entry other processes use as it was. Existing directories remain available
to processes still building or loading the library, and existing handles stay callable.
Scaly does not prune these files. Delete them only when no process uses the cache.

The module map in [the codebase](../dev/codebase.md) points to the files
behind each stage.
