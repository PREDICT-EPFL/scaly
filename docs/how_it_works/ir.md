# Intermediate representations

This page is the reference for Scaly's three intermediate representations
(IRs), the expression dialect, the range dialect and the program dialect. The
[architecture overview](architecture.md#why-three-dialects) explains why there
are three and what an IR node is. Each section below lists what a dialect
contains and shows how its constructs look when printed.

## The expression dialect

### Expression nodes

An `Expr` has these fields:

| Field      | Meaning                                                       |
| ---------- | ------------------------------------------------------------- |
| `op`       | The `ExprOp` operation tag                                    |
| `args`     | Ordered operand nodes                                         |
| `type`     | A `TensorType`: shape, data type and the `diff` flag          |
| `attrs`    | Operation-specific data, such as a callee or transpose axes  |
| `name`     | The input name, or `None` for other nodes                     |
| `value`    | The NumPy array of a constant, or `None` for other nodes      |
| `lowering` | The `auto`, `scalar` or `block` hint                          |

`sc.format_expr(expr)` prints the graph below one node, and
`sc.render_expr_assembly(fn)` prints a `Function` and every function it calls.
The assembly numbers nodes in traversal order, so two runs print the same text.

### Types

A `TensorType` holds a fixed shape of non-negative integers, a data type and a
`diff` flag. Shape `()` is a scalar.

| Data type           | C type     | Bytes |
| ------------------- | ---------- | ----- |
| `sc.dtypes.bool_`   | `uint8_t`  | 1     |
| `sc.dtypes.int32`   | `int32_t`  | 4     |
| `sc.dtypes.int64`   | `int64_t`  | 8     |
| `sc.dtypes.float32` | `float`    | 4     |
| `sc.dtypes.float64` | `double`   | 8     |

The default is `float64`. An operation on two data types fails when you build
it, and `sc.cast` converts one explicitly:

```python
x = sc.sym("x", 3)
n = sc.sym("n", 3, dtype=sc.dtypes.int64, diff=False)
x + n                    # TypeError: mixed dtypes float64 and int64; convert one with sc.cast
x + sc.cast(n, "float64")  # float64
```

`sc.cast` follows NumPy's `astype`: a float becomes an integer by dropping its
fraction, and a cast to `bool` is `x != 0`, so NaN is true. A comparison,
`sc.isfinite`, `&`, `|` and `~` give `bool`. `//` and `%` take integers and
round the quotient down, as NumPy does, so `-7 // 2` is `-4` and `-7 % 2` is
`1`. A zero divisor gives `0` for both, as in NumPy. `/` takes floating
operands only. Arithmetic on `bool` raises and asks for a cast.

A Python number or list beside an expression takes that expression's data type.
An `int` may join an integer or floating expression, but it raises
`OverflowError` outside an integer type's range, and a `float` beside an integer
expression raises `TypeError`. NumPy arrays and scalars keep their own data
type, so they must match the expression. `sc.const` follows the same rule: it
keeps a NumPy value's data type, makes a Python `bool` a `bool` and makes
anything else `float64`.

NumPy's unsigned byte dtype, `uint8`, is not supported for expressions.
A cast, symbol, constant or `TensorType` requesting that dtype
raises `ValueError` at construction.

```python
n + 1                    # int64
x * np.int64(2)          # TypeError: mixed dtypes float64 and int64
sc.const(np.arange(3))   # an int64 constant
sc.const([0, 1, 2])      # a float64 constant
sc.const(False)          # a bool constant
```

A numerical call converts each argument to its leaf's data type when NumPy's
`same_kind` casting rule allows it, as from `int64` to `float64`,
and raises `TypeError` for anything else, such as a complex array.

Data types matter inside the graph and the generated procedures. A `Function`
input or output leaf may be `float64`, `float32`, `int32`, `int64` or `bool`,
and the generated C stores each in the matching C type, as
[Float32 and integer functions](../guide/codegen.md#float32-and-integer-functions)
describes. Modules that call a solver, `sc.extern` functions and `casadi=True`
exports still require `float64` leaves.

The `diff` flag says whether a value can carry a derivative. Inputs have it
unless created with `diff=False`. Constants and non-differentiable operations
never have it, and any other operation has it when one of its operands does:

```python
x.type.diff                   # True
sc.const(2.0).type.diff       # False
x.floor().type.diff           # True
(x * x.floor()).type.diff     # True
```

The flag is metadata. The differentiation rules give `floor` and `ceil` zero
derivative and split ties equally for `minimum` and `maximum`. The
[derivative conventions](../guide/derivatives.md#non-smooth-conventions) also
cover `abs` and extremum reductions.

A [sparse matrix](../guide/sparse_matrices.md) also carries its stored pattern in its type, and so
does a [sparse derivative](../guide/sparsity.md), which is a sparse matrix whose stored values are
built from the derivative's coloring.

### Operations

Arity is the number of operands.

| Family          | Operations                                    | Arity    | Notes                                     |
| --------------- | --------------------------------------------- | -------- | ----------------------------------------- |
| Sources         | `input`, `const`                              | 0        | A named input or a constant array         |
| Arithmetic      | `neg`, `add`, `sub`, `mul`, `div`, `pow`      | 1 or 2   | Binary operations broadcast like NumPy    |
| Trigonometric   | `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `atan2` | 1 or 2 | Elementwise                         |
| Hyperbolic      | `sinh`, `cosh`, `tanh`                        | 1        | Elementwise                               |
| Other math      | `erf`, `exp`, `log`, `sqrt`, `abs`            | 1        | Elementwise                               |
| Non-smooth      | `floor`, `ceil`, `minimum`, `maximum`         | 1 or 2   | Zero slopes or equal shares at ties       |
| Comparison      | `lt`, `le`, `eq`, `ne`, `isfinite`            | 1 or 2   | A `bool` result, no derivative            |
| Logic           | `and`, `or`, `not`                            | 1 or 2   | `bool` operands                           |
| Selection       | `select`                                      | 3        | `sc.where`, derivative of the chosen branch |
| Conversion      | `cast`                                        | 1        | A derivative between floating types only  |
| Integer         | `floordiv`, `mod`                             | 2        | Rounding down, as in NumPy                |
| Reduction       | `reduce`                                      | 1        | Sum, maximum, minimum, `any` or `all` over chosen axes |
| Shape           | `reshape`, `transpose`                        | 1        | Size-preserving reshape, axis permutation |
| Indexing        | `slice`, `gather`, `scatter`                  | 1, 2 or 3 | Gather and scatter take int64 index operands |
| Assembly        | `stack`, `concat`                             | Variable | Along one axis                            |
| Linear algebra  | `matmul`                                      | 2 or 4   | NumPy's rules, leading axes broadcast, and a derivative's sampled sparse product adds a Boolean mask per operand |
| Function calls  | `call`, `loop`, `cond`                        | Variable | An ordinary call, a loop or a branch      |
| Sparse storage  | `pack`, `values`                              | 1        | Between a sparse matrix and its stored values |
| Other           | `print`, `stop_gradient`                      | Variable | `sc.print` and `sc.stop_gradient`         |

`dot`, `sumsqr`, `norm_1`, `norm_2`, `norm_inf`, `argmin`, `argmax`, `mean`,
`diag` and `ravel` are builders that expand into these operations, and so are the
matrix decompositions and solves of [`scaly.linalg`](../guide/linalg.md). There
are no interpolation tables, and no `expm1` or `log1p`.

### Calls and mapped calls

A symbolic call to a `Function` adds one `call` node, and `sc.vmap` adds one
`loop` node without carries or a condition, whatever the size of the callee.
Here a stage model like the one in
[Getting started](../guide/getting_started.md) is mapped over ten stages.
The function returns all the next states and a terminal cost of the last one:

```python
from typing import Annotated

@sc.function
def model(z: sc.Vector2d, u: sc.Vector1d) -> Annotated[sc.DenseTensor, "znext"]:
    return z + 0.1 * sc.concat([z[1:], u])


@sc.function
def terminal(z: sc.Vector2d) -> Annotated[sc.DenseTensor, "cost"]:
    return sc.sumsqr(z)


@sc.function
def stages(
    zs: Annotated[sc.VectorXd, 20],
    us: Annotated[sc.VectorXd, 10],
) -> sc.Tup[Annotated[sc.DenseTensor, "znexts"], Annotated[sc.DenseTensor, "J"]]:
    znexts = sc.vmap(model, 10)(zs.reshape((10, 2)), us.reshape((10, 1))).ravel()
    return znexts, terminal(znexts[18:])


print(sc.render_expr_assembly(stages))
```

The module lists `model` and `terminal` first. This is the part for `stages`:

```
  expr.func @stages(%zs: tensor<20xfloat64 diff>, %us: tensor<10xfloat64 diff>) -> (%znexts: tensor<20xfloat64 diff>, %J: tensor<float64 diff>) {
    %0 = expr.input {lowering="auto", name="zs"} : tensor<20xfloat64 diff>
    %1 = expr.input {lowering="auto", name="us"} : tensor<10xfloat64 diff>
    %2 = expr.loop(%0, %1) {callee="model", cond=None, index=False, length=10, n_carry=0, output=0, reverse=False, starts=[0, 0], strides=[2, 1]} : tensor<20xfloat64 diff>
    %3 = expr.reshape(%2) {shape=[10, 2]} : tensor<10x2xfloat64 diff>
    %4 = expr.reshape(%3) {shape=[20]} : tensor<20xfloat64 diff>
    %5 = expr.slice(%4) {index=[slice(18, None, None)]} : tensor<2xfloat64 diff>
    %6 = expr.call(%5) {callee="terminal", output=0} : tensor<float64 diff>
    expr.return %4, %6
  }
```

Both nodes keep the callee as an attribute and select one of its outputs with
`output`. The `loop` node records the leading-axis slicing as reads of the flat
operands. Iteration `i` reads `zs[2i : 2i+2]` and `us[i : i+1]`, from `starts`
and `strides`, and writes two values of the flat output. Outer operands
of a mapped loop are always one-dimensional, so the reshapes of `zs` and `us`
leave no node behind. The
[functions guide](../guide/functions.md#regular-repetition-vmap) covers the
slicing rules. The [program dialect](#calls-and-loops-after-lowering) shows what
these two nodes become.

### Verification

Builders reject most invalid nodes as you write them. `x.reshape(4)` on a
three-element `x` raises a `ValueError` before any node exists. `sc.verify_expr`
checks a whole graph against the rule table in `ir/expr_spec.py`, which matters
after a pass has rebuilt it. Function construction runs this check automatically,
including on graphs rewritten before lowering. To see a failure, build a bad node
directly with the `Expr` constructor, which skips the builder's checks:

```python
x = sc.sym("x", 3)
bad = sc.Expr(sc.ExprOp.RESHAPE, (x,), sc.TensorType((4,)), attrs={"shape": (4,)})
sc.verify_expr((bad * 2.0).sum())
# VerifyError: verify_expr: node %128283723843408 op=reshape failed rule 'reshape-size': RESHAPE source size 3 != target size 4
```

The message names the node, its operation, the rule and the reason. An unnamed
node is labelled with its Python object id, which changes from run to run.
Rules that apply to every node, such as the arity check, are in
`spec_expr_shared`. `spec_expr` adds the rules for each operation.

## The range dialect

A `RangeNode` is a scalar value that depends on the ranges below it, or a
store that writes such a value into a buffer. Where an expression node is a
whole array, a range node is one entry of it, at the position its ranges point
at. It has the fields `op`, `args`, `attrs` and `dtype`. You do not build range
graphs yourself. Lowering produces them, and `lower_function` in
`scaly.passes.range` hands the stores to an `observe_range` callback after each
of its range passes. `sc.render_range_assembly` prints them:

```python
from scaly.passes.range import lower_function


@sc.function
def scale(x: sc.Vector3d, y: Annotated[sc.MatrixXd, (4, 3)]) -> Annotated[sc.DenseTensor, "out"]:
    return x.sin() * y


def show(name, stores):
    if name == "schedule":
        print(sc.render_range_assembly(stores))


lower_function(scale, observe_range=show)
```

```
range.func(%x: param<3xfloat64, input>, %y: param<12xfloat64, input>, %out: param<12xfloat64, output>) {
  %r0 = range.range dense<4> {axis=loop} : int64
  %r1 = range.range dense<3> {axis=loop} : int64
  %0 = range.add(range.mul(%r0, 3), %r1) : int64
  %t = range.param : param<3xfloat64, private>
  %r2 = range.range dense<3> {axis=loop} : int64
  %1 = range.store %t[%r2] = range.sin(range.index %x[%r2]) over (%r2) : float64
  %2 = range.store %out[%0] = range.mul(range.index %1[%r1], range.index %y[%0]) over (%r0, %r1) : float64
}
```

Buffers are flat, so `%y` has 12 entries and `%0` is the position of row `%r0`
and column `%r1`. The second store writes `%out` at every point of the two
ranges after `over`. It reads the three sines through `%1`, the first store,
at the column index alone. A store is the value of its buffer after the write,
which is why a read names a store and not a buffer. The callback's `name` is
`rangeify`, `inline_stores`, `stages`, `fuse`, `scalarize` or `schedule`, the
step that has just run. [Lowering and optimization](lowering.md) describes them.

### Range operations

| Operation                        | Meaning                                                              |
| -------------------------------- | -------------------------------------------------------------------- |
| `param`                          | A flat buffer: a function input, an output or private storage        |
| `const`                          | A scalar constant or a read-only table                               |
| `range`                          | An index variable over a domain                                      |
| `index`                          | Read a buffer, a table or a store at one flat position               |
| `reduce`                         | Combine a value over ranges of its own, by sum, difference, maximum, minimum, `any` or `all` |
| `store`                          | Write a value at a position of a buffer, at every point of its ranges |
| `call`                           | A call, a mapped call, a branch, a print or external C               |
| `carried_loop`                   | A loop that carries values from one step to the next                 |
| `sparse_contract`                | A product over stored sparse entries                                 |

Scalar arithmetic reuses the program dialect's scalar operations and prints
with the `range.` prefix. A mapped call, a carried loop and a branch hold their
bodies as nested range graphs, which the listing prints as `range.func` blocks
of their own.

### Range domains and axis types

Each `range` has a domain, which says what it iterates over:

| Domain       | Iteration space                                         | Comes from                              |
| ------------ | ------------------------------------------------------- | --------------------------------------- |
| `dense`      | `0 <= r < n`                                            | Array axes and reductions               |
| `mapped`     | `n` independent calls                                   | `sc.vmap`                               |
| `carried`    | At most `n` steps in order, with an optional condition  | `sc.scan` and `sc.while_loop`           |
| `compressed` | `ptr[outer] <= r < ptr[outer + 1]` for an outer range   | The rows or columns of a sparse matrix  |
| `slot`       | The stored entries of a sparse pattern in a given order | Sparse inputs and outputs               |

Each `range` also has an axis type, printed as `axis=`, which says how it
runs. The set is modelled on tinygrad's `AxisType`[^tinygrad-axis].

| Axis type | Meaning                                                              |
| --------- | -------------------------------------------------------------------- |
| `loop`    | A scalar loop over the points of a store                             |
| `reduce`  | A scalar loop over the terms of a `reduce`                           |
| `carried` | A loop over sequential steps                                         |
| `vector`  | Groups of iterations run together in vector lanes, kept through to C |
| `unroll`  | Every point written out as its own scalar expressions                |

Range propagation gives every range one of the first three. Scheduling changes
a range to `vector` when it vectorizes it. Scalarization removes the ranges it
writes out, so no `unroll` range is left when the stores become a program.

Besides `axis=`, a node can carry attributes that record what the range passes
decided about it. The listing prints each of them in braces after the node,
with a true flag written as its name alone. A vector range shows the
`vector_width` it was scheduled for. A reduction marked `ordered` must add its
terms in order, and an `index` marked `stage_read=%r1` is copied into local
storage along `%r1` before the loop that reads it. An arithmetic operation
marked `strict` must be evaluated exactly as written. The other attributes,
such as `reduction_schedule` on a store, name loop shapes that
`bufferize` reads when it builds the program.

### Range verification

`verify_range` checks a range graph against the rule table in
`ir/range_spec.py`: the attributes of buffers and ranges, the operands of each
operation, and that every range a value uses is bound by the store or the
reduction around it. Lowering runs it after each range pass.

## The program dialect

A `ProgramNode` is a statement, a declaration or a scalar calculation. You do
not build programs yourself. Lowering produces them when Scaly generates C, and
the listings below show the final program for each example.

### Program operations

| Operation                    | Meaning                                                    |
| ---------------------------- | ---------------------------------------------------------- |
| `program`                    | A module of procedures                                     |
| `proc`                       | A procedure                                                |
| `buffer`                     | Storage with a shape, data type and address space          |
| `view`                       | An indexed location in a buffer                            |
| `load`, `store`              | Read or write one scalar at a view                         |
| `assign`                     | Assign a scalar variable, optionally declaring it          |
| `block`                      | A sequence of statements                                   |
| `range`, `for`               | A loop domain and a loop over it                           |
| `if`, `break_if`             | A choice between two blocks, and an early end of a loop    |
| `call`                       | Call another procedure                                     |
| `print`                      | Print values, from `sc.print`                              |
| `const_int`, `const_float`, `var` | Scalar constants and variables                        |

Scalar arithmetic reuses the expression dialect's elementwise operations, with
two integer divisions. `floordiv` and `floormod` round down, as the expression
dialect's `floordiv` and `mod` do. `div` and `mod` on integers round toward zero
as C does, and serve index arithmetic, whose operands are never negative.

### Calls and loops after lowering

Lowering `stages` from the [expression example](#calls-and-mapped-calls) turns
the mapped `loop` into a program loop and keeps the `call`:

```
prog.module {function_symbols=[[@stages, "stages"], [@model, "model"], [@terminal, "terminal"]], workspace_dtype=float64} {
  prog.proc @terminal(%z: memref<2xfloat64>, %cost: memref<1xfloat64>) {device=host, disjoint=[0, 1], frame_bytes=4096, input_count=1, lowering="auto", scalarized=True, sz_w=0, workspace_layout=[]} {
    %v0 = prog.assign prog.load %z[0] : float64 {declare=True}
    %v1 = prog.assign prog.load %z[1] : float64 {declare=True}
    prog.store prog.add(prog.mul(%v0, %v0), prog.mul(%v1, %v1)), %cost[0] : float64
  }
  prog.proc @stages(%zs: memref<20xfloat64>, %us: memref<10xfloat64>, %znexts: memref<20xfloat64>, %J: memref<1xfloat64>) {device=host, disjoint=[0, 1, 2, 3], frame_bytes=4096, input_count=2, lowering="auto", sz_w=0, workspace_layout=[]} {
    prog.for %it = 0 to 10 step 1 {kind=serial} {
      %v0 = prog.assign prog.mul(%it, 2) : int64 {declare=True}
      %v1 = prog.assign prog.add(%v0, 1) : int64 {declare=True}
      %v2 = prog.assign prog.load %zs[%v1] : float64 {declare=True}
      prog.store prog.add(%v2, prog.mul(0.1, prog.load %us[%it])), %znexts[%v1] : float64
      prog.store prog.add(prog.load %zs[%v0], prog.mul(0.1, %v2)), %znexts[%v0] : float64
    }
    prog.call @terminal(%znexts[18], %J) {n_in=1, n_out=1, workspace_offsets=[]}
  }
}
```

A mapped function has no procedure of its own. Its body is lowered inside the
loop that maps it, where the `starts` and `strides` of the `loop` node became
the index arithmetic on `%it`. An ordinary `call` keeps a procedure and passes
it buffers. `terminal` takes two values, the end of `%znexts`, so the call passes a
view that starts at element 18, printed as `%znexts[18]`. The C for
`stages`, rendered with `vector_width=1`, follows the program line by line:

```c
  for (long long it = 0; it < 10; ++it) {
    int64_t v0 = (it * 2);
    int64_t v1 = (v0 + 1);
    double v2 = zs[v1];
    znexts[v1] = (v2 + (0.10000000000000001 * us[it]));
    znexts[v0] = (zs[v0] + (0.10000000000000001 * v2));
  }
  terminal_raw((znexts + 18), J);
```

A function called from anywhere but the entry point can also be written out
into its caller, and then no procedure remains for it. A `call` node therefore
does not promise a separate C function.
[Lowering and optimization](lowering.md) says when each happens.

### Reading a lowered program

The attributes on a `prog.proc` line are these:

| Attribute          | Meaning                                                              |
| ------------------ | -------------------------------------------------------------------- |
| `input_count`      | How many leading parameters are inputs, rendered as `const` pointers |
| `lowering`         | The combined hint of the function's nodes                            |
| `scalarized`       | Present when the procedure was written out as scalar statements      |
| `disjoint`         | The parameters, by position, that no other parameter overlaps        |
| `workspace_layout` | Element count per dtype, including scratch for callees               |
| `sz_w`             | Workspace capacity in bytes, including padding                      |
| `frame_bytes`      | Estimated stack bytes for this procedure                             |

A `prog.call` records its callee's starting offset in each dtype array as
`workspace_offsets`. Each offset counts elements of that dtype.

Every buffer has an address space. Parameters are `global`, which the listing
leaves out, temporaries are `private`, and constant tables are `constant`.
Buffers are flat and row-major, so a reshape costs nothing: the callee indexes
the same storage with its own shape.

### Loop kinds

Each `range` carries a `RangeKind`, printed as `kind=` on a `prog.for`.
Bufferization sets it from the axis type of the range it lowers:

| Kind     | Lowered from                                               | Meaning                                              |
| -------- | ---------------------------------------------------------- | ---------------------------------------------------- |
| `global` | A `loop` range of a store                                  | Independent iterations, as in elementwise loops      |
| `reduce` | A `reduce` range                                           | Iterations accumulating into one variable, as in `sum` and `matmul` |
| `serial` | A mapped or carried loop, and the groups of a `vector` range | Iterations in order                                |
| `vector` | A `vector` range                                           | The lanes of one group                               |

The C renderer emits a `global`, `reduce` or `serial` loop as a plain `for`. A
`vector` range becomes a `serial` loop over groups around a `vector` loop over
the lanes of one group. With `vector_width=4`, the loop of `x.sin() * x` over 64
elements becomes this (trimmed to the loop headers):

```
prog.for %i_start = 0 to 64 step prog.mul(1, %SCALY_WIDTH_4) {kind=serial} {
  prog.for %i_lane = 0 to prog.minimum(%SCALY_WIDTH_4, prog.sub(64, %i_start)) step 1 {kind=vector} {
```

The width is a C macro rather than a number, so that with
`vector_width="auto"` the C preprocessor settles it for each target. A short
loop limits it to the smallest power of two not below its iteration count.
[Lowering and optimization](lowering.md#vectorization) describes vectorization.

### Program verification

`verify_program` applies the same kind of rule table to programs, from
`ir/program_spec.py`. It checks buffer attributes, that views index with
scalars, that loads and stores take views, and that loop kinds are valid. A
whole module must also have unique procedure names. Lowering verifies the
program before and after its C-preparation passes, so a malformed program fails
before any C exists.

[^tinygrad-axis]: tinygrad, `AxisType` in `tinygrad/uop/ops.py`,
    <https://github.com/tinygrad/tinygrad>. The two sets have since diverged.
