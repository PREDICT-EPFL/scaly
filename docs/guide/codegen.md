# Code generation

To evaluate a `Function` on concrete numerical values, scaly generates C code
from the symbolic computational graph. This happens both in Python and at the
user's request for deployment in a C or C++ application. This allows, for
example, a controller in a ROS node to reuse the optimal controller written
during prototyping without having to rewrite it. The model is written once,
in Python, and both uses compile from it.

This page assumes familiarity with scaly [functions](functions.md) and basic C
concepts (such as pointers and how to compile C code).

## Exported source and compiled functions

Consider a function representing \(E(x)=\sum_i x_i^2\):

```python
import scaly as sc

@sc.function
def energy(x: sc.Vector3d) -> sc.Scalar64:
    return sc.sumsqr(x)
```

The decorated `energy` is an `sc.Function`. Constructing it records the
expression graph without generating or compiling C. There are two ways to
use that graph:

- A numerical Python call automatically generates C, compiles a shared library,
  and evaluates it. Scaly caches the library for later calls. This is the
  _just-in-time_, or JIT, compilation path.
- Export the `Function` to source and header files in a specific directory and
  integrate them with your application's build system. This is the
  _ahead-of-time_, or AOT, compilation path.

Both paths use the same code generator. Exporting source does not compile it,
and exporting alone does not directly require numerical inputs or a C compiler.

```python
from pathlib import Path
from scaly.codegen import write_module

module = write_module(energy, Path("generated"))
print(module.header_name, module.source_name)
# energy.h energy.c
```

`write_module` writes `generated/energy.h` and `generated/energy.c` and returns
a `CModule`. This object holds the generated text, filenames, workspace size,
the build recipe, and link flags. Existing files with those names are
overwritten.

The command-line equivalent refers to the Python object by module and attribute
name. If `energy` is defined in an importable module named `model`, the command is:

```bash
uv run scaly_codegen model:energy -o generated/
```

`model:energy` means import `model` and use its `energy` attribute. The module
must be importable in the command's Python environment. For a `model.py` in the
current directory, run `uv run -m scaly.codegen model:energy -o generated/`. It takes
the same arguments and also imports from the current directory.

## The C header

The generated header declares one struct per input and output, one workspace
struct for scratch, and a function that takes pointers to these structs.
These are excerpts from `energy.h`:

```c
typedef struct { SCALY_ALIGNAS(16) double data[3]; } energy_x_t;
typedef struct { SCALY_ALIGNAS(16) double data[1]; } energy_energy__t;
typedef struct {
  unsigned char unused;
} energy_workspace_t;

void energy(const energy_x_t* x, energy_energy__t* energy_, energy_workspace_t* w);
```

Each struct holds one contiguous buffer of an input's or output's values,
`double` for the default `float64`. Arrays use
row-major order by default, as in a contiguous NumPy array, and a scalar occupies one
entry. A leaf declared with
`Annotated[sc.MatrixXd, (2, 3), sc.ColumnMajor]` stores
each matrix by column. For shape `(4, 2, 3)`, the four two-by-three matrices
follow one another, with each matrix stored by column.
The C header marks such a leaf with `<function>_<leaf>_COLUMN_MAJOR 1`.
Python calls keep ordinary NumPy indexing regardless of buffer order.
Python tuple groups do not become extra buffers. The output name becomes
`energy_` inside the generated interface to avoid a collision with the function
name, which accounts for the double underscore in `energy_energy__t`.

The structs own their storage. Each input and output buffer requests 16-byte
alignment, and each workspace array requests 64-byte alignment. These requests
apply in C11 and C++, and with GCC and Clang in C99 mode.
A workspace with no scratch has one unused member because C requires a nonempty
struct. Its reported scratch size is zero. This is the case for `energy`.

For the `energy` model above, the following complete C caller supplies one
three-element input and reads one scalar output. The compilation command below
uses `main.c` as its filename:

```c
#include <stdio.h>
#include "energy.h"

int main(void) {
    energy_x_t x = {{1.0, 2.0, 3.0}};
    energy_energy__t result;
    energy_workspace_t workspace;

    energy(&x, &result, &workspace);
    printf("%g\n", result.data[0]);
    return 0;
}
```

```bash
cc -O2 -Igenerated main.c generated/energy.c -lm -o energy_demo
./energy_demo
```

The program prints `14`. It links the C math library with `-lm` and needs no
Python runtime.

The exported files are ordinary C source, so the application compiles them
with whatever compiler and build system it already uses, such as CMake, a ROS
package or a microcontroller's toolchain. Scaly does not need to be installed
where they are compiled. The commands on this page write `cc` for that
compiler. The default [GNU dialect](#c-dialect-and-vector-math) needs GCC or
Clang, and `dialect="c"` suits other C99 compilers.

`zig cc` is one way to compile them where no C compiler is installed. Scaly
installs it with the core package on Windows, and the `toolchain` extra installs
it on Linux and macOS, as [Installation](installation.md#compiler-selection)
explains. With the `zig-bin` package, `uv run zig cc` takes the place of `cc` in
these commands.

Clang 17 and 18, the Clang of Ubuntu 24.04 among them, miscompile some generated
code when they vectorize straight-line code. Add `-fno-slp-vectorize` after the
optimization level when compiling exported files with them, as Scaly does for its
own builds: `clang-18 -O2 -fno-slp-vectorize` in place of `cc -O2` above. With
`clang-cl`, write it as `/clang:-fno-slp-vectorize`.

GCC 12 and 13, the GCC of Ubuntu 24.04 among them, miscompile some generated
loops that they vectorize with masked loads, for AArch64 CPUs with SVE (the
Scalable Vector Extension) and for x86-64 CPUs with AVX-512. Add
`-fno-tree-loop-if-convert` when compiling exported files for such a CPU with
them, as Scaly does for its own builds.

### Tuples as C structs

Mark a tuple with `sc.CStruct` to pass its buffers as one C struct.
This example uses the same state type for the input and the result.

```python
from pathlib import Path
from typing import Annotated

import scaly as sc
from scaly.codegen import write_module

type Position = sc.Vector2d
type Velocity = sc.Vector2d
type State = Annotated[sc.Tup[Position, Velocity], sc.CStruct]

@sc.function
def advance(state: State, dt: sc.Scalar64) -> State:
    p, v = state
    return sc.tup(p + dt * v, v)

module = write_module(advance, Path("generated"))
```

The header adds `advance_state_t` and `advance_grouped`. The ordinary
`advance`, `advance_call` and `advance_abi` entries remain available.

```c
#include "advance.h"

int main(void) {
    advance_state_t state = {
        .position.data = {1.0, 2.0},
        .velocity.data = {2.0, -1.0},
    };
    advance_dt_t dt = {.data = {0.5}};
    advance_state_t next;
    advance_workspace_t workspace;
    int status = advance_grouped(&state, &dt, &next, &workspace);
    if (status) return status;
    return next.position.data[0] != 2.0 || next.position.data[1] != 1.5;
}
```

The inline wrapper passes pointers to the existing buffers and returns the
status from `advance_abi`. Each buffer keeps its alignment and storage order.
Mark nested tuples individually to generate nested structs. Unmarked tuples
contribute their members in order. Without any `sc.CStruct` marker, Scaly
omits the wrapper. Internal helpers and the C++ and CasADi headers keep their
usual signatures.

Scaly converts aliases to snake case for the struct and its fields. Here
`State` gives `advance_state_t`, and `Position` gives `position`. Fields without
a name or a user-defined alias default to `item0`, `item1`, and so on. The
header disambiguates colliding identifiers. Matching names, fields, types
and layouts share a struct within a header.

The marker leaves the names used by derivatives unchanged. For example,
`sc.jacobian(advance, of="out0", wrt="state_1")` differentiates the next
position with respect to the initial velocity. To override a name, supply a
string separately. `Annotated[Pair, "initial"]` prefixes the tensor names,
and `Annotated[Pair, "initial", sc.CStruct]` passes the struct as `initial`.
The alias determines the struct type. For example, `current: State` and
`goal: State` share one type and keep their parameter names in C.

### Several functions in one module

A program often needs more than one function, such as the two steps of a
filter. Pass them as a list to write one header and one source, and give the
files a `name`. This Kalman filter passes its estimate from one step to the
other:

```python
from pathlib import Path
from typing import Annotated

import numpy as np
import scaly as sc
from scaly.codegen import write_module

type Mean = sc.Vector2d
type Covariance = sc.Matrix22d
type Estimate = Annotated[sc.Tup[Mean, Covariance], sc.CStruct]

@sc.function
def predict(estimate: Estimate, dt: sc.Scalar64) -> Estimate:
    x, P = estimate
    A = sc.stack([sc.stack([1.0, dt]), sc.stack([0.0, 1.0])])
    return sc.tup(A @ x, A @ P @ A.T + 0.01 * np.eye(2))

@sc.function
def correct(estimate: Estimate, position: sc.Scalar64) -> Estimate:
    x, P = estimate
    K = P[:, 0] / (P[0, 0] + 0.1)
    return sc.tup(x + K * (position - x[0]), P - K[:, None] * P[0])

module = write_module([predict, correct], Path("generated"), name="kalman")
print(module.header_name, module.source_name)
# kalman.h kalman.c
```

Each function keeps the names and the interface it has when exported alone.
What changes is what the functions share. Buffers of the same shape, data type
and storage order have one C type, and so do structs with the same name and
fields. The header calls that type `predict_estimate_t` and
`correct_estimate_t`, so the result of one function goes into the next without
a cast or a copy. A procedure that several functions call is defined once.

```c
#include <stdio.h>
#include "kalman.h"

int main(void) {
    predict_estimate_t estimate = {.covariance.data = {1.0, 0.0, 0.0, 1.0}};
    predict_estimate_t predicted;
    predict_dt_t dt = {{0.1}};
    correct_position_t position = {{0.5}};
    predict_workspace_t predict_workspace;
    correct_workspace_t correct_workspace;

    predict_grouped(&estimate, &dt, &predicted, &predict_workspace);
    correct_grouped(&predicted, &position, &estimate, &correct_workspace);
    printf("%.4f %.4f\n", estimate.mean.data[0], estimate.mean.data[1]);
    return 0;
}
```

```bash
cc -O2 -Igenerated main.c generated/kalman.c -lm -o kalman_demo
./kalman_demo
```

The program prints `0.4554 0.0446`. The command-line equivalent takes one
target per function:

```bash
uv run scaly_codegen model:predict model:correct --name kalman -o generated/
```

Each function has its own workspace type and `<function>_WORKSPACE_BYTES`, the
same as in a separate export, and `module.workspace_sizes` lists the bytes by
function. A workspace keeps nothing between calls. Where memory is scarce,
functions that never run at the same time can share one:

```c
union {
    predict_workspace_t predict;
    correct_workspace_t correct;
} workspace;
```

When one exported function calls another and the called one is small, the
module holds two versions of it: the one a C program calls, and one written out
for the caller. The caller would contain the second version in a separate
export too.

Two functions whose names lead to the same C identifier raise `ValueError`. For
example, `update_cost` with an input `scale` and `update` with an input
`cost_scale` would both declare `update_cost_scale_t`. A module of several
functions has only the C interface. `casadi=True`, `lang="cpp"` and functions
that call a solver plugin are refused and need a module of their own. A C++
program can include the C header.

### The pointer entry

The typed entry expects pointers to the structs in the header. To pass
buffers owned by another library, use the pointer-array entry:

```c
int energy_abi(const void* const* arg, void* const* res, energy_workspace_t* w);
```

Pass one pointer per input in `arg` and one per output in `res`, in declaration
order. Each pointer refers to values of the C type declared for that leaf.
The workspace still has type `energy_workspace_t`. The header-only
`energy_call` helper accepts the same typed buffers as `energy` and returns
the status from `energy_abi`. The [interface reference](../how_it_works/generated_interface.md#the-pointer-abi)
lists the status codes.

### Buffers must not overlap

An output buffer may not share memory with an input, with another output or with
the workspace. The generated code tells the C compiler so with `restrict`, and
an overlap silently gives wrong results. Two inputs may be the same buffer, since
neither is written.

A simulation loop is where this is easiest to forget. With `advance` from
[Tuples as C structs](#tuples-as-c-structs), the call
`advance_grouped(&state, &dt, &state, &workspace)` is not allowed. Keep two
states and alternate between them:

```c
advance_state_t states[2] = {state};
for (int k = 0; k < steps; ++k) {
    advance_grouped(&states[k % 2], &dt, &states[(k + 1) % 2], &workspace);
}
```

A build without `-DNDEBUG` checks every call and stops with a message such as
`total overlaps another buffer`. The compile command at the top of each generated file sets
`-DNDEBUG`, which removes the checks, so leave it out while you develop.

A function called from Python needs none of this, because every call returns new
arrays.

### Solver options in C

A module containing a solver exports an additional `<name>_abi_with_options`
entry. It takes the three arguments of the pointer-array entry, followed by
`const scaly_solver_option* const* solver_options`, with one option array per
solver. The header's `<name>_OPTIONS_<solver>` macros give each array's index,
and `<name>_N_SOLVERS` gives the count.

An option array ends with a null `name`. Each entry has `name`, `kind`,
`integer`, `number` and `text` fields. Kind `0` uses the `int64_t` integer,
kind `1` uses the `double` number, and kind `2` uses the string pointer.
Names and string values must remain alive throughout the call.

Each `<solver>_default_options()` accessor returns a read-only array of the
defaults that Scaly sets for the backend. Copy this array, including its terminator, before
changing entries. SQP's `globalization` and `hessian` entries use integers.
Their value `1` selects `"l1"` and `"exact"`, respectively.
Value `0` selects the other choice listed in the
[backend guide](solver_backends.md#scaly-sqp).

The typed C helper `<name>_call_with_options` accepts the same option-pointer
array after its workspace argument. The C++ `call` helper has a corresponding
overload. Python supplies validated options automatically. A C or C++ caller
must supply names and values valid for the backend and include every entry
required by its default array.

The typed entry and the helpers without an option argument use backend tuning
defaults. PIQP's `sparse` and SQP's `qp` select the compiled
matrix interface and are absent from the runtime arrays. Other options supplied
to `sc.solver` affect Python calls without changing the exported source. An
ahead-of-time caller supplies its chosen tuning through `_call_with_options`
or `_abi_with_options`.

## Float32 and integer functions

A `TensorType` in place of a shape gives an input or output another data type:
`float32`, `int32`, `int64` or `bool`. Expressions built from such an input
have its type, the generated C stores and computes them in the matching C
type, and the entry, the typed buffers and a numerical Python call pass the
values in that type too. In this function a Python `2.0` takes the type of
`x`, so the product stays `float32` and the C code calls `sinf`:

```python
from typing import Annotated

import numpy as np

@sc.function
def scaled(x: sc.Vector3f) -> Annotated[sc.Vector3f, "y"]:
    return 2.0 * x.sin()

y = scaled(np.array([0.0, 0.5, 1.0]))
print(y, y.dtype)
# [0.        0.9588511 1.6829419] float32
```

A numerical call converts each input array to the input's type when the
conversion does not turn floats into integers or numbers into `bool`. A
`float64` or integer array is accepted for a `float32` input, and a `bool`
array for an integer one. A float array for an integer input raises
`TypeError` naming the function and the input. Each output comes back in the
type of the expression it returns, `float32` for `scaled`.

Each input or output buffer holds `double`, `float`, `int32_t`, `int64_t` or
`bool`, according to its declared type. The C++ header uses the same C types,
as in `Buffer<float, 3>`. A bool value is one byte holding 0 or 1.

This function mixes three types:

```python
steps = sc.TensorType((4,), dtype=sc.dtypes.int64)
mask = sc.TensorType((4,), dtype=sc.dtypes.bool_)

@sc.function
def gated(
    x: sc.Vector4d,
    k: Annotated[sc.DenseTensor, steps],
    active: Annotated[sc.DenseTensor, mask],
) -> Annotated[sc.DenseTensor, "y"]:
    return sc.where(active, x * sc.cast(k // 2, "float64"), 0.0)

print(gated(np.ones(4), np.array([1, 2, 3, 4]), np.array([True, False, True, True])))
# [0. 0. 1. 2.]
```

Its header declares:

```c
typedef struct { SCALY_ALIGNAS(16) double data[4]; } gated_x_t;
typedef struct { SCALY_ALIGNAS(16) int64_t data[4]; } gated_k_t;
typedef struct { SCALY_ALIGNAS(16) bool data[4]; } gated_active_t;
typedef struct { SCALY_ALIGNAS(16) double data[4]; } gated_y_t;
void gated(const gated_x_t* x, const gated_k_t* k, const gated_active_t* active,
           gated_y_t* y, gated_workspace_t* w);
```

The argument types do not determine the workspace layout. For example, a
function with only float32 inputs and outputs can still have a `bool b[]`
workspace member for a temporary mask. The header declares one array per
type that needs scratch.

!!! note "Solvers and CasADi stay float64"
    A module that calls a solver needs `float64` inputs and outputs in every
    function it contains, and `casadi=True` needs `float64` inputs and
    outputs. Both raise an error otherwise.

## Generated text and export options

`render_c_module` returns a `CModule` without writing files:

```python
from scaly.codegen import render_c_module

module = render_c_module(energy)
print(module.workspace_size)  # 0
print(module.link_flags)      # ()
header = module.header       # C declarations and buffer metadata
source = module.source       # C implementation
```

The zero workspace size means this function needs no caller-provided scratch
buffer. Its local C variables still occupy memory. Empty `link_flags` means
there are no additional solver or vector-math libraries to link beyond `-lm`.

The main export choices are:

| Python keyword        | Command-line option  | Result                                                      |
| --------------------- | -------------------- | ----------------------------------------------------------- |
| `lang="c"`            | `--lang c`           | C header with typed buffer structs, the default             |
| `lang="cpp"`          | `--lang cpp`         | C++ header with buffer types and a namespace                |
| `casadi=True`         | `--casadi`           | CasADi entry and metadata queries |
| `name="kalman"`       | `--name kalman`      | File names, required for [several functions](#several-functions-in-one-module) |

## C++ buffers

`lang="cpp"` generates a C++17 header. The implementation remains C, which
lets the C and C++ interfaces use the same compiled numerical function:

```python
cpp_module = write_module(energy, Path("generated_cpp"), lang="cpp")
print(cpp_module.header_name, cpp_module.source_name)
# energy.hpp energy.c
```

The header contains a `Buffer` template with inline storage and compile-time
shape information. Its declaration begins as follows, with indexing methods
omitted from this excerpt:

```cpp
template <typename T, std::size_t... Ns>
struct alignas(16) Buffer {
  static constexpr std::size_t ndim = sizeof...(Ns);
  static constexpr std::array<std::size_t, ndim> shape = {Ns...};
  static constexpr std::size_t size = (Ns * ... * std::size_t{1});
  T data[size > 0 ? size : 1];
  T* ptr() { return data; }
  const T* ptr() const { return data; }
  // Indexing methods omitted.
};
```

`Buffer<double, 2, 3>` holds a two-by-three matrix in row-major order.
`buffer(i, j)` accesses an element, with bounds assertions in debug builds.
Column-major leaves use a separate `ColumnMajorBuffer` type.
`buffer(i, j)` still selects row `i`, column `j`.
`Buffer<double>` is a scalar, accessed as `buffer()`. Empty buffers reserve
one physical element while reporting a logical `size` of zero.

Each function has its own namespace. For `energy`, the generated aliases are:

```cpp
using x_t = Buffer<double, 3>;
using energy__t = Buffer<double>;
using workspace_t = ::energy_workspace_t;
```

These aliases live inside `namespace energy`. The output alias contains two
underscores for the same name-collision reason as the typed C struct.
Use the `Buffer` aliases with `energy::call`. The typed C entry takes the
same C structs declared in `energy.h`.
A complete `main.cpp` using this header is:

```cpp
#include <iostream>
#include "energy.hpp"

int main() {
    energy::x_t x = {{1.0, 2.0, 3.0}};
    energy::energy__t result{};
    energy::workspace_t workspace{};
    int status = energy::call(x, result, workspace);
    if (status != 0) return status;
    std::cout << result() << '\n';
}
```

```bash
cc -O2 -c generated_cpp/energy.c -o energy.o
c++ -std=c++17 -Igenerated_cpp main.cpp energy.o -lm -o energy_cpp_demo
./energy_cpp_demo
```

This prints `14`. The `energy::call` helper forwards the buffers and workspace
to the C implementation. `workspace_t` is the same struct used by the C
header. For arrays owned by another library, use `energy::energy_abi`.

## Sparse output patterns

Sparse derivative functions write only the stored values of the matrix, in the
output's declared [layout](sparse_matrices.md#layouts). The generated header
contains the fixed index tables of that layout, so the caller can identify the
matrix entry of each value. For example:

```python
@sc.function
def measurements(x: sc.Vector3d) -> Annotated[sc.DenseTensor, "y"]:
    return sc.stack([x[0] * x[2], x[1], x[0] + x[2]])

measurements_jac = sc.sparse_jacobian(measurements, "y", "x", name="measurements_jac")
sparse_module = write_module(measurements_jac, Path("generated_sparse"))
```

The Jacobian is

\[
J(x)=\begin{bmatrix}x_2 & 0 & x_0 \\ 0 & 1 & 0 \\ 1 & 0 & 1\end{bmatrix}.
\]

Its output has five values instead of nine. The default layout is compressed
sparse column, or CSC, and `measurements_jac.h` declares:

```c
#define measurements_jac_spjac_y_x_NROW 3
#define measurements_jac_spjac_y_x_NCOL 3
#define measurements_jac_spjac_y_x_NNZ 5
#define measurements_jac_spjac_y_x_NDIM 2
#define measurements_jac_spjac_y_x_STORAGE_SIZE 5
static const int measurements_jac_spjac_y_x_shape[2] = {3, 3};
static const int measurements_jac_spjac_y_x_csc_col_ptr[4] = {0, 2, 3, 5};
static const int measurements_jac_spjac_y_x_csc_row_ind[5] = {0, 2, 1, 0, 2};
```

The prefix combines the function name and derivative output name. For input
`[2, 3, 4]`, the value array is `[4, 1, 1, 2, 1]`: column 0 holds
\(J_{00}=4\) and \(J_{20}=1\), column 1 holds \(J_{11}=1\), and column 2 holds
\(J_{02}=2\) and \(J_{22}=1\). With `sc.CSR` the header publishes
`csr_row_ptr` and `csr_col_ind` and the values come row by row, and with a
coordinate layout it publishes `rows` and `cols` in the declared order. These
are the tables of any [sparse output](sparse_matrices.md#generated-c).

C++ headers expose the same tables as `constexpr` arrays inside a namespace
named after the derivative output. The [sparse derivatives guide](sparsity.md)
explains the layouts and the triangle choices for Hessians.

## CasADi-compatible exports

With `casadi=True`, the function's symbol takes the five arguments used by
CasADi 3.8 external functions. The export also includes the metadata queries
that describe its inputs, outputs, and scratch.

```python
casadi_module = write_module(energy, Path("generated_casadi"), casadi=True)
```

For this model, the header declares:

```c
int energy(const double** arg, double** res, casadi_int* iw, void* w, int mem);
casadi_int energy_n_in(void);
casadi_int energy_n_out(void);
const char* energy_name_in(casadi_int i);
const char* energy_name_out(casadi_int i);
const casadi_int* energy_sparsity_in(casadi_int i);
const casadi_int* energy_sparsity_out(casadi_int i);
int energy_work(casadi_int* sz_arg, casadi_int* sz_res, casadi_int* sz_iw, casadi_int* sz_w);
int energy_checkout(void);
void energy_release(int mem);
```

`energy_n_in()` and `energy_n_out()` both return one. The name queries return
`"x"` and `"energy"` at index zero. The sparsity queries describe a dense
three-by-one input and one-by-one output. `energy_work` returns the required
pointer-array sizes and the scratch capacity rounded up to a number of doubles.
`energy_work_bytes` reports these sizes in bytes. The implementation reads and
writes `w` as byte storage, so a caller can supply CasADi's double array or its
own byte array. If the function calls separately compiled C, the adapter uses
`malloc` to allocate typed buffers on each evaluation. Scaly renders vectorized
loops with scalar C in this mode. The entry ignores `iw` and `mem`,
`energy_checkout()` returns zero, and `energy_release` does nothing.

For example, on Linux this command builds a shared library for CasADi:

```bash
cc -O2 -fPIC -shared generated_casadi/energy.c -lm -o generated_casadi/libenergy.so
```

With CasADi installed, it can then be loaded and called:

```python
import casadi as ca

external_energy = ca.external("energy", "generated_casadi/libenergy.so")
print(float(external_energy([1.0, 2.0, 3.0])))  # 14.0
```

The generated `casadi_int` macro defaults to `long long int`, matching CasADi's
loader. Consumers expecting another integer width need a matching build.
An acados build must pass `-Dcasadi_int=int` through
`ocp.code_gen_options.ext_fun_compile_flags`, as the
[acados race-car example](https://github.com/PREDICT-EPFL/scaly/blob/main/examples/acados_race_car.py)
does. The option works with either `lang="c"` or `lang="cpp"`.

CasADi reads sparse values in CSC order, so this mode accepts sparse outputs,
sparse derivatives included, only in the default CSC layout and refuses a CSR
or coordinate layout.

With `casadi=True`, dense matrix buffers use column-major order. The original
Function declaration and Python calls keep their behavior. Both header languages
describe this order. The work query includes any scratch space needed to change
buffer order.

Jacobian rows and columns still number matrix outputs and inputs in
[Scaly's row-major order](derivatives.md). A CasADi consumer that numbers matrix
entries by column must reorder the corresponding Jacobian rows and columns.

!!! warning "Buffer compatibility"
    Dense arrays of rank greater than two are rejected by `casadi=True`.
    Scalars, vectors, dense matrices and
    [sparse matrices](sparse_matrices.md#generated-c), sparse derivatives
    included, in CSC order without batch axes are supported, all in `float64`.
    Solvers require row-major declarations for dense variables and parameters.
    To export `solver.function` with matrix arguments or results for CasADi,
    call it inside an ordinary `Function` and export that wrapper. Direct
    export is refused.
    An input or output with no values accepts a null pointer. Other inputs and
    outputs require pointers, while CasADi treats a null input as zero and skips
    a null output. The `arg` and `res` pointer arrays must always be non-null.

The example uses this interface for discrete dynamics and external costs, including their
sparse Jacobians and exact Hessians. Its `build_scaly_solver` helper takes
functions that express the next state and stage cost in Scaly. It generates an
acados solver with shaped zero CasADi placeholders and replaces
the dynamics and cost sources with Scaly modules before compilation. acados
reads the actual sparsity and workspace requirements from Scaly's queries, so
the placeholders need only the correct shapes. The example solves race-car
tracking with acados' sequential quadratic programming solver.
The example's docstring gives the setup for acados-wheels 0.6.0, which requires
access to its private repository.

## External C functions

[`sc.CLibrary`](../api/core.md#scaly.function.extern.CLibrary) describes C sources and their
build dependencies. [`sc.extern`](../api/core.md#scaly.function.extern.extern) declares a C
symbol's inputs and outputs so that a `Function` can call it. All input and output leaves
must have fixed shapes and dtype `float64`. Struct arguments and results are not supported.

The C signature is `void f(const double*..., double*..., double* w)`, with one pointer per
input leaf, then one per output leaf, in declaration order. The last pointer supplies
`workspace` doubles of scratch memory, or `NULL` when `workspace=0`.

This kernel squares a three-element vector. The enclosing `Function` adds one to each
entry, and the numerical call checks the compiled result against NumPy:

```python
from typing import Annotated
import numpy as np
import scaly as sc

library = sc.CLibrary("square", sources={"square.c": """
void external_square(const double* x, double* y, double* w) {
    (void)w;
    for (int i = 0; i < 3; ++i) y[i] = x[i] * x[i];
}
"""})
square = sc.extern(
    library, "external_square",
    inputs=(Annotated[sc.Vector3d, "x"],), outputs=Annotated[sc.Vector3d, "y"],
)

@sc.function
def shifted_square(x: sc.Vector3d) -> Annotated[sc.DenseTensor, "y"]:
    return square(x) + 1.0

shifted_square.compile()
values = np.array([-1.0, 0.5, 2.0])
np.testing.assert_allclose(shifted_square(values), values**2 + 1.0)
```

The C function must be deterministic and reentrant. It must read inputs without changing
them, write every output, and retain no pointers or hidden state between calls. Differentiating
through it requires [`sc.custom_derivative`](../api/functions.md#scaly.function.api.custom_derivative)
rules on a wrapping `Function`.

`write_module` exports the library's sources and headers under `libraries/` in the output
directory and records its build settings in `<name>.build.json`. A `CLibrary`'s `include_dirs`
and `library_dirs` appear in this manifest as absolute paths. These describe the exporting
machine and may need changing for a deployment target. See
[deployment dependencies](#solver-export-and-deployment-dependencies) for compilation and linking.

## Solver export and deployment dependencies

`write_module` and `scaly_codegen` accept an `sc.Solver` as well as a
`Function`. They export the solver's underlying `solve.function`, including
its objective, constraints, derivatives, and native solver wrapper.
`render_c_module` and `workspace_size` take a `Function`, so those calls use
`solve.function` explicitly.

The C interface always requires the initial variables, initial multipliers,
and parameters. Defaults supplied by the Python `Solver` wrapper do not
become defaults in C. Generated solver wrappers also keep static state, so
the same wrapper cannot be called concurrently.

Ordinary generated model code has no dependency on Python, NumPy, or SciPy.
Solver exports include a `<name>.build.json` manifest and wrapper sources under
`libraries/`. Compile those sources separately, using each library record's
`include_dirs`, `defines` and `compile_flags`, then link their objects with the
main source. `library_dirs` gives the search directories for the names in `link`.
The first include directory and all source paths are relative to the manifest.
Other directories describe the exporting machine and may need changing for a
deployment target.

Solver code also needs the corresponding native solver headers and
libraries. The `CModule.link_flags` property reports the flags discovered for
those dependencies and the selected math library in the current environment. Reading it requires the
libraries to be available, even though rendering their wrapper source does not.
For deployment on another machine, provide libraries and paths appropriate to
that target. On Windows these flags contain no rpath, so an executable finds the
solver DLLs at run time as described in
[Solver backends](solver_backends.md#native-libraries-and-deployment).

## Prints in exported C

A function containing [`sc.print`](functions.md#printing-from-generated-code)
calls `SCALY_PRINTF` with a `printf` format and its values. Its source includes
`<stdio.h>` and defines `SCALY_PRINTF` as `printf`, unless the macro is already
defined, so a definition on the compiler command line replaces every print:

```bash
cc -c model.c '-DSCALY_PRINTF(...)='
cc -c model.c -DSCALY_PRINTF=uart_printf -include uart.h
```

The first command removes the prints, and the values they return are still
computed. The second sends each print to `uart_printf`, a function taking the
same arguments as `printf`, such as one writing to a serial port on a
microcontroller. Its declaration has to come from somewhere, here a header
given to `-include`, because the source includes `<stdio.h>` only for its own
definition. A source without prints does not mention `SCALY_PRINTF`.

## Embedded builds

An oracle `Function`, such as a dynamics model or its Jacobian, can be compiled
for a bare-metal Cortex-M4F or M7. Its generated C needs no Python runtime or
heap. Supply the target's math library for any libm calls it uses.

The [embedded oracle example](https://github.com/PREDICT-EPFL/scaly/blob/main/examples/embedded_oracle.py)
exports the nonlinear stages from the mapped-derivatives example and their sparse
Jacobian in `float32`. The `.block()` hint retains arrays so this build checks
that they move into the caller's workspace.
From a repository checkout, generate it with a zero frame
budget and compile it with Zig:

```bash
PYTHONPATH=. uv run scaly_codegen examples.embedded_oracle:oracle -o examples/generated/embedded \
    --dialect c --vector-width 1 --frame-budget 0
uv run --extra toolchain zig cc -target thumb-freestanding-eabihf \
    -mcpu=cortex_m4+vfp4d16sp -ffreestanding -Os \
    -fno-unwind-tables -fno-asynchronous-unwind-tables \
    '-DSCALY_PRINTF(...)=' -Iexamples/embedded \
    -c examples/generated/embedded/embedded_oracle.c -o examples/generated/embedded/oracle.o
size examples/generated/embedded/oracle.o
nm --undefined-only examples/generated/embedded/oracle.o
```

Zig spells Clang's `thumbv7em-none-eabihf` target as
`thumb-freestanding-eabihf` with the CPU selected separately. The `vfp4d16sp`
feature enables the single-precision floating-point unit. Use
`-mcpu=cortex_m7+vfp4d16sp` for the M7. Disabling unwind tables avoids an
unwind-runtime dependency, and `SCALY_PRINTF` removes generated prints.
Zig supplies no bare-metal `math.h`, so the example includes a minimal one,
`examples/embedded/math.h`, with the libm declarations the embedded examples use
and the `isfinite` macro that `linalg.ldl` and the solves' pivot tests need. An
application can use its board toolchain's math header instead. This object needs only `sinf` and
`cosf`, which the final application must link from a hard-float target libm.

`frame_budget=0` in Python, or `--frame-budget 0` on the command line, puts all
temporary arrays in the caller's `embedded_oracle_workspace_t`. Declare this
workspace alongside the eight input floats, eight output values and sixteen
Jacobian values. All of these buffers can have static storage. The generated
header describes the Jacobian's stored entries. Scalar locals, saved registers,
return addresses and libm still need stack space.

The Linux `size` command reports the object sections. Flash usage is
`text + data`, and static RAM is `data + bss`. Add the caller's input, output
and workspace buffers to RAM. These object sizes exclude the target libm,
startup code and application stack, and do not measure a complete firmware
image. The continuous integration build records the object sizes and caller
buffer requirements for both targets without executing on hardware.

## CPU targets, vector width, and math libraries

A generated module carries a `BuildRecipe` in `module.recipe`. It records the
CPU target, vector width, C dialect, and numerical options used to generate the
source. The header and source begin with a comment showing matching GCC and
Clang compilation commands and required math libraries.

The vector width is the number of loop iterations that one vector operation
processes together. Scaly can vectorize a loop whose iterations are
independent without changing the function's input and output layout. For
example:

```python
vector_module = render_c_module(
    energy, cpu="x86-64-v3", vector_width=4, dialect="gnu", vector_libm="glibc",
)
print(vector_module.recipe.cpu_flags)  # ('-march=x86-64-v3',)
print(vector_module.link_flags)        # ('-lmvec',)
```

These options request a target configuration. They do not guarantee that a
particular small model uses vector instructions. Scaly vectorizes the loops
that qualify and can reduce their width to limit register pressure.

### CPU baseline and vector width

Export defaults to `cpu="generic"`, which adds no target-specific compiler
flags, and `vector_width="auto"`. Automatic widths follow the target macros
set by the C compiler:

| Target features | Vector width |
| --- | --- |
| AVX-512 | 8 |
| AVX or fixed Arm SVE width of at least 256 bits | 4 |
| SSE2 or AArch64 | 2 |
| Other targets | 1 |

A fixed `vector_width=1`, `2`, `4`, or `8` bypasses this detection. A width of
one disables vectorization. With automatic selection,
`-DSCALY_VECTOR_WIDTH=4` can select the width at C compilation time. Partial
groups use guarded stores, and input and output arrays need no extra padding.
Workspace capacity supports a width of up to eight, so selecting the width at
C compilation time does not change the header's workspace size.

`cpu="native"` selects `-mcpu=native` on AArch64. On x86-64, it enables
AVX-512 by default only on allowlisted native 512-bit processors and keeps it
off on AMD Zen 4 (where GCC's AVX-512 code computed wrong values), 256-bit-split
and clock-throttling AVX-512 parts, and QEMU software emulation. `SCALY_AVX512=1`
forces AVX-512 on and `SCALY_AVX512=0` forces it off for `native`, while
`x86-64-v4` always includes it. Set `SCALY_AVX512=1` or choose `x86-64-v4` only
with a processor and a compiler known to handle AVX-512 correctly: GCC before 13.4
and GCC 14.0 to 14.2 generate wrong code for it. See
[environment variables](env_vars.md#compiler-selection-and-optimization) for the
allowlist and exact compiler flags, including the AVX10 handling.
The other named targets are `x86-64-v3`, `x86-64-v4`, and `apple-m4`.
`module.recipe.cpu_flags` gives their matching flags.

!!! note "The target belongs to the application build"
    Export records the requested target without checking the deployment machine.
    Compile with the recipe's flags and choose a baseline supported by every
    destination. A `native` binary is intended for the build machine, rather
    than an arbitrary computer with the same operating system.

### C dialect and vector math

`dialect="gnu"` is the default and uses GNU vector extensions supported by
GCC and Clang. `dialect="c"` emits vectorized loops as scalar C99 loops for
compilers without those extensions. This option is separate from `lang`,
which chooses the language of the caller's header.

Export defaults to `vector_libm="none"`, so each element uses a scalar math
call.
`vector_libm="glibc"` selects supported libmvec implementations of `sin`,
`cos`, `tan`, `exp`, `log`, `pow`, and `tanh`. It requires the GNU dialect,
x86-64 with compatible target features, and glibc. `tanh` additionally
requires glibc 2.35 or newer. Generated guards reject incompatible builds.
The recipe adds `-lmvec`, in addition to the usual `-lm` math-library link,
and its Clang command adds `-fveclib=libmvec`, so math calls in loops that
Clang vectorizes on its own also use libmvec. GCC has no such option.

Vector math can produce different rounded results from scalar math. Likewise,
`reciprocal=True` allows invariant division `x / y` to become multiplication
by a precomputed `1 / y`, which changes rounding and can change overflow.
Both are separate numerical choices. Neither enables general fast-math flags.
See [arithmetic semantics](../how_it_works/lowering.md#arithmetic-semantics)
for simplifications that apply independently of these options.

A product becomes zero when the compiler proves that its two factors cannot
both be nonzero at any entry:

```python
import numpy as np

@sc.function
def zero_product(x: sc.Vector2d) -> Annotated[sc.DenseTensor, "y"]:
    return (x * sc.const([1, 0])) * sc.const([0, np.nan])

print(zero_product(np.ones(2)))  # [0. 0.]
```

NumPy evaluates `(np.ones(2) * [1, 0]) * [0, np.nan]` as `[0, nan]`.

The same choices are available to `scaly_codegen` as `--cpu`,
`--vector-width`, `--dialect`, `--vector-libm`, and `--reciprocal`. The
[render-options reference](../api/codegen.md#render-options) lists their values.

## Loops or scalar code

Scaly writes small operations out as straight-line scalar code and keeps loops
for large ones. Two hints override that choice for the function they appear in.
`.scalar()` on a result asks for straight-line code, and `.block()` asks for
loops. [Loops or scalar code](../how_it_works/lowering.md#loops-or-scalar-code)
explains the default choice and how hints combine.

Some operations stay loops even with `.scalar()`. The code still compiles and
gives the same result, and a warning names each operation that kept a loop. Here
the number of steps depends on the input:

```python
@sc.function
def halve(x: sc.Vector3d) -> sc.Vector3d:
    return 0.5 * x

@sc.function(bare=True)
def too_large(x):
    return x.sum() > 1.0

@sc.function
def shrink(x: sc.Vector3d) -> sc.Vector3d:
    result, _ = sc.while_loop(too_large, halve, x, max_iter=20)
    return result.scalar()

print(shrink(np.array([1.0, 2.0, 3.0])))  # [0.125 0.25  0.375]
```

```
UserWarning: the `.scalar()` hint of function 'shrink' left loops in its code, for `sc.while_loop` of `halve` (its number of steps is known only at run time)
```

The operations below stay loops too:

- `sc.cond` on a value from the inputs, when a branch contains a loop
- `sc.vmap` or `sc.scan` whose body reads or updates entries at indices known only at run time
- `sc.scan` over a function that computes in `float32`
- `sc.vmap` or `sc.scan` over a function with a `.block()` hint
- the loops of a function that also prints or calls external C
- a computation too large to write out

To silence the warning, remove the hint, or move the part that can be written
out into a function of its own and hint that one. Scaly warns when it generates
the code, not at each call. A function loaded from the
[cache](#compilation-and-caching-in-python) does not warn again.

## Compilation and caching in Python

A numerical call compiles on first use unless a matching artifact already
exists in the disk cache. Scaly then keeps the loaded library in memory.
The Python compiler detects a native CPU recipe with a fixed vector width.
On supported glibc x86-64 hosts it also selects vector math automatically.
`SCALY_VECTOR_LIBM=none` forces scalar math calls, as described in
[environment settings](env_vars.md#compiler-selection-and-optimization).
The cache key includes the generated source and its recipe, function name,
interface version, the compiler command and its flags, and the compiler and
CPU it runs on. New numerical inputs do not cause recompilation. Another
compiler, an upgraded one at the same path, or another machine sharing the
cache directory compiles a fresh library.

`compile()` prepares the library without evaluating the function:

```python
energy.compile()
```

This is useful before a time-sensitive calculation. It also reuses a cached
library when available. For a solver, `solve.function.compile()` prepares the
compiled wrapper without running an optimization.

The default cache directory is `$XDG_CACHE_HOME/scaly/jit`, or
`~/.cache/scaly/jit` when `XDG_CACHE_HOME` is unset, which on Windows is
`.cache\scaly\jit` in the user's profile directory. `SCALY_CACHE_DIR` overrides
it. Deleting cached files does not invalidate an already loaded function, but
future compilations rebuild missing artifacts.

```python
energy.recompile()
```

Despite its name, `recompile()` drops the function's compiled handle without
compiling. The next numerical call or explicit `compile()` in this process
uses another path in the cache, and the old handle stays callable beside the
new one. Nothing is deleted, so a process still building or loading the old
library is unaffected. Other processes, including ones started later, keep
reusing it. Scaly writes each library under a temporary name and renames it
into place, so no process finds a partial one.

Because `recompile()` preserves existing libraries, it also works on Windows,
which refuses to replace or delete a loaded DLL. Scaly does not prune the
cache on any platform, so old libraries remain after the process exits.
To reclaim the space, or make all processes build again, stop the processes
using the cache and delete its directory before starting them again.

Scaly does not fall back to Python evaluation when compilation fails.
`uv run scaly_toolchain` reports the compiler, cache directory, and resolved
solver libraries when diagnosing such a failure.

## Working memory

`workspace_size` obtains the caller-provided workspace requirement without
rendering all the generated text:

```python
from scaly.codegen import workspace_size

print(workspace_size(energy))  # 0
```

The number is the scratch capacity in bytes, including padding. The generated
header reports it as `<name>_WORKSPACE_BYTES`. Use the size from the same
`CModule` or header as the source you compile.

For a function with scratch, declare a `<name>_workspace_t` object. For several
functions called in sequence, put their workspace types in a C union and pass
the matching member to each entry. In C++, start the lifetime of the matching
member with placement `new` before using it. For dynamic allocation in C11, use
`aligned_alloc(_Alignof(f_workspace_t), sizeof(f_workspace_t))` for a function
named `f`, and release it with `free`. An embedded application can put each
function's workspace in a linker section.

`frame_budget` defaults to 65,536 estimated stack bytes per generated C
procedure. The estimate counts temporary arrays, including arrays from calls
that can be inlined, and a 4,096-byte allowance for scalar spills. While the
estimate exceeds the budget, Scaly moves the largest remaining temporary arrays
into the caller's workspace, regardless of data type. Zero moves all temporary
arrays and reports zero buffer bytes. The C compiler can still need stack space
to call functions and save registers.

`module.frame_bytes` and `<name>_FRAME_BYTES` give the largest estimate over the
generated C functions. At a zero frame budget, the estimate counts only arrays
and omits the scalar-spill allowance. A non-inlined call adds its own frame to
its caller's on the stack. The estimate excludes that sum and the frames of
external C functions and solver libraries. To check compiled frames, use
`-Wframe-larger-than=<stack-limit> -Werror` with the application's stack limit
and compiler flags.
