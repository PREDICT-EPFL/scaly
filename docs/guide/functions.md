# Building functions

An `Expr` represents a symbolic value. A `Function` gives a calculation named
inputs and outputs, and is the unit of composition, differentiation, and code
generation. Its declarations give the body its symbolic inputs and fix the
structure of symbolic and numerical calls.

## Input and output declarations

This function computes a vector's sum and its projection through a matrix:

```python
import numpy as np
import scaly as sc

@sc.function(
    sc.arg("x", 3), sc.arg("A", (2, 3)),
    outputs=sc.group(sc.arg("sum", ()), sc.arg("projection", 2)),
)
def features(x: sc.Expr, A: sc.Expr) -> tuple[sc.Expr, sc.Expr]:
    return x.sum(), A @ x

total, projected = features(np.array([1.0, 2.0, 3.0]), np.eye(2, 3))
print(total)      # 6.0
print(projected)  # [1. 2.]
```

`sc.arg` declares one named input or output array. `sc.group` combines several
declarations into a tuple, and a group may contain other groups. The decorator
takes one declaration per Python parameter, so the body receives `x` and `A`
separately. The keyword-only `outputs=` declares what the body returns. Here
that is a group, so the body returns a tuple and numerical calls return one.
After decoration, `features` is a `Function`, not the original Python function.

The decorator never calls the body with arrays. For each input declaration it
creates a symbolic input, the same `Expr` that `sc.sym("x", 3)` creates, runs
the body once with those symbols, and records the returned expressions. The
recorded graph is what evaluation, differentiation, and code generation use.
You rarely need `sc.sym` yourself, because declarations create the symbols.

!!! info "Declarations form a tree"
    Declarations nest the way [JAX pytrees](https://docs.jax.dev/en/latest/pytrees.html)
    do. `sc.arg` is a leaf and `sc.group` is a node whose children are leaves or
    further groups. Every symbolic call, numerical call, and result has the same
    nested tuple structure as the declarations. The API reference uses this leaf
    and tree vocabulary.

The annotations describe the symbolic body and let an IDE's type checker compare
its parameter and return types with the declarations. They are optional and do
not change evaluation. Array shapes remain runtime checks.

Explicit arguments to `sc.group` preserve the exact tuple type. For a list or
generator of leaf declarations, `sc.group(*parts)` retains the leaf type but not
a fixed tuple length. Dynamically mixing leaves and nested groups loses the
element types as well.

The shape after a name describes the array:

| Declaration | Meaning |
| --- | --- |
| `sc.arg("x", 3)` | vector with shape `(3,)` |
| `sc.arg("A", (2, 3))` | matrix with two rows and three columns |
| `sc.arg("dt", ())` | scalar, with no array axes |
| `sc.arg("y")` | shape left open, see [below](#leaving-shapes-out) |
| `sc.arg("p", sc.TensorType((3,), diff=False))` | vector that is never differentiated |

A scalar with shape `()` and a one-element vector with shape `(1,)` are
different shapes.

Names such as `"projection"` let you select outputs for
[differentiation](derivatives.md). Names need not match Python parameter names,
but each input name must be unique, as must each output name.

## Leaving shapes out

An output declared without a shape takes its shape from the returned expression.
Leaving `outputs=` out altogether does the same for the whole output tree. One
returned value is named after the function, and several are named `out0`,
`out1`, and so on:

```python
@sc.function(sc.arg("x", 3))
def cost(x: sc.Expr) -> sc.Expr:
    return (x * x).sum()

print(cost(np.array([1.0, 2.0, 3.0])))  # 14.0
print(cost.instantiate().output_names)  # ('cost',)
```

Input shapes must be known before the body can run. An input declared without a
shape makes the function a template, whose body runs once for each new set of
input shapes:

```python
@sc.function(sc.arg("x"), outputs=sc.arg("squared"))
def square(x: sc.Expr) -> sc.Expr:
    return x * x

print(square(np.ones(3)))  # [1. 1. 1.]
print(square(np.ones(5)))  # [1. 1. 1. 1. 1.]
```

Each set of shapes gives one *instance*, a concrete graph with its own generated
C. Calls with the same shapes share the instance, whether they are symbolic or
numerical. `square.instantiate((3,))` returns the instance for a tuple of input
shapes without calling the function. A fully declared function has one
instance, which `instantiate()` returns with no arguments.

Code generation needs a concrete graph, so pass an instance to export a
template ahead of time:

```python
from pathlib import Path
from scaly.codegen import write_module

write_module(square.instantiate((3,)), Path("generated"))
```

Passing `square` itself raises `TypeError: square has shape holes in ('x',);
pass shapes to bind them`. The exported symbol appends the bound shapes to the
function name, here `square_3` followed by a short suffix, so it does not depend
on which shapes were called first. [Exported C symbols](../dev/versioning.md#exported-c-symbols)
gives the exact spelling.

An open input is a differentiable float64 array. A `TensorType` in place of the
shape fixes the dtype or marks an input as never differentiated, and fixes the
shape with it.

### Leaving the dtype open

`dtype=...` leaves an input's dtype to the call, as a missing shape leaves its
shape. A function written once then runs in float32 as well as float64:

```python
@sc.function(sc.arg("x", dtype=...))
def scale(x: sc.Expr) -> sc.Expr:
    return 2 * x

print(scale(np.ones(2, dtype=np.float32)).dtype)  # float32
print(scale(np.ones(2)).dtype)                    # float64
print(scale(3))                                   # 6
```

A call binds the dtype of its expression or NumPy array. A Python number binds
the dtype `np.asarray` gives it, so `scale(3)` runs an int64 instance. Each dtype
gives its own instance. When every open dtype binds float64, the instance name
has no dtype in it. Otherwise each open dtype adds one, such as `f32` or `i64`.
A `TensorType` fixes a dtype, and `instantiate` binds an open dtype only through
one: `scale.instantiate((sc.TensorType((3,), sc.dtypes.float32),))`.

Each input binds its dtype separately, and expressions of different dtypes do
not mix. A body that multiplies a float32 input by a float64 one raises
`TypeError: mixed dtypes float32 and float64; convert one with sc.cast`, and no
instance is created. A body that should accept the mixture casts explicitly:

```python
@sc.function(sc.arg("A", dtype=...), sc.arg("b", dtype=...))
def apply(A: sc.Expr, b: sc.Expr) -> sc.Expr:
    return A @ sc.cast(b, A.type.dtype)

print(apply(np.eye(2, dtype=np.float32), np.array([1.0, 2.0])).dtype)  # float32
```

An integer array binds an instance that behaves as if the input were declared
with an integer `TensorType`. An operation that needs floating operands, such as
`/`, raises and asks for `sc.cast`, and the derivative with respect to the input
is zero. An output declared without a shape takes its dtype from the body. One
declared with a shape is float64 unless it also says `dtype=...`.

### Bare helpers

A decorator with no declarations reads the parameter tree and each input's shape,
dtype and stored pattern from the call:

```python
@sc.function()
def product(x: sc.Expr, gain: sc.Expr) -> sc.Expr:
    return x * gain

@sc.function(sc.arg("x", 3), outputs=sc.arg("y", 3))
def doubled(x: sc.Expr) -> sc.Expr:
    return product(x, sc.const(2.0))

print(doubled(np.ones(3)))  # [2. 2. 2.]
```

Pass array inputs as `Expr`, NumPy arrays or SciPy sparse arrays. Use `np.asarray`
to pass a Python list as one array. Python scalars take the dtype `np.asarray`
gives them, so `0` is int64 and `False` is bool. The same dtype rules apply to
direct calls, mapped calls, loops and branches. Bare inputs are named `in0`,
`in1`, and so on.

A body without parameters has nothing to read from a call, so `@sc.function()`
on it counts as fully declared. The decorator runs the body at once, and the
single instance and its C symbol take the function name:

```python
@sc.function()
def offset() -> sc.Expr:
    return sc.const([1.0, -1.0])

print(offset.instantiate().name)  # offset
```

### Which declaration to use

Declare every input shape for anything you export, differentiate by name, or
hand to `sc.problem`. Scaly checks the shapes when the function is defined.
There is exactly one instance, and its C symbol is the function name. Output
shapes can always be left out. The body determines them and the number of
instances does not change.

Leave an input shape open when one body is useful at several sizes, such as a
norm or a stage cost shared by models of different dimension. Each caller binds
its own instance at the shapes it uses, and exporting one means choosing its
shapes with `instantiate`. The template saves repeating the body, not the
shapes. They move from the declaration to the call sites and the export.

Use a bare decorator only for small symbolic helpers called from declared
functions. Nothing is checked before the first call, the inputs carry generated
names, and a derivative cannot select them by name.

## Python execution and symbolic calculations

The decorator runs the Python body once with symbolic values of type `sc.Expr`.
An expression records a calculation rather than storing its result. For example,
`A @ x` records a matrix-vector product whose numerical inputs will arrive later.
A template runs its body at the first call with each new set of shapes instead.

Use Scaly operations inside the body. Arithmetic such as `x * x` is elementwise,
`A @ x` is matrix multiplication, and `x.sin()` applies sine elementwise. Use
NumPy to prepare data outside the function and `sc.const(array)` to put fixed
numerical data inside a symbolic calculation.

Python runs when the function is defined, not on each evaluation. The next
three subsections show where this changes the meaning of ordinary Python.

### Python values are captured once

A value read from the surrounding Python scope enters the graph as a constant:

```python
gain = 2.0

@sc.function(sc.arg("x", 2), outputs=sc.arg("y"))
def scale(x: sc.Expr) -> sc.Expr:
    return gain * x

gain = 10.0
print(scale(np.ones(2)))  # [2. 2.]
```

The multiplication already contains the constant `2.0`. Changing the Python
name `gain` cannot change that expression. A gain that varies between calls
belongs in the input declaration. For a template, each instance captures the
values current at its first call, so changing `gain` between calls at two
shapes gives those instances different constants.

A Python loop similarly executes during construction and builds its body once
per iteration. It does not become a loop in the recorded graph. Independent
repetition can instead use [`vmap`](#regular-repetition-vmap). A sequential recurrence can use
[`scan`](control_flow.md#a-fixed-number-of-steps).

### Prints happen while the body runs

A `print` in the body runs when the decorator records the graph, not when the
function is evaluated:

```python
@sc.function(sc.arg("x", 2), outputs=sc.arg("y"))
def noisy(x: sc.Expr) -> sc.Expr:
    print("called with", x)
    return 2 * x

print(noisy(np.ones(2)))   # [2. 2.]
print(noisy(np.zeros(2)))  # [0. 0.]
```

The message appears once, before either call, and shows a symbolic `Expr`
rather than numbers. Neither numerical call prints anything, because the
compiled code runs instead of the Python body. The same holds for logging,
breakpoints, and any other side effect. To inspect numerical values, print the
result of the call, or [print from the generated code](#printing-from-generated-code).

### Symbolic values are not Python conditions

A condition based on a symbolic input cannot select a branch at evaluation time.
The body runs once, while Scaly builds the graph, and a branch Python took then
would be taken for every input. An `Expr` therefore has no truth value:

```python
@sc.function(sc.arg("x", ()), outputs=sc.arg("y"))
def branch(x: sc.Expr) -> sc.Expr:
    return x if x else sc.const(10.0)
# TypeError: an Expr has no truth value: a Python branch on one would take the same path for every input; use sc.where to choose a value
```

The error comes from the decorator, which traces a fully declared body straight
away. `and`, `or`, `not` and `while` on an `Expr` raise the same way.

`sc.where(condition, a, b)` chooses between values instead, elementwise, as
`np.where` does. The condition is a `bool` expression, built from the comparisons
`<`, `<=`, `>` and `>=`, from `sc.equal`, `sc.not_equal` and `sc.isfinite`, and
combined with `&`, `|` and `~`:

```python
@sc.function(sc.arg("x", 3), outputs=sc.arg("y"))
def clipped_log(x: sc.Expr) -> sc.Expr:
    return sc.where((x > 0.0) & sc.isfinite(x), x.log(), 0.0)

print(clipped_log(np.array([-1.0, 2.0, np.inf])))  # [0.         0.69314718 0.        ]
```

`==` and `!=` compare expressions themselves, not their values, because Scaly
relies on them to recognise a node it has already built. `x == 0` is therefore
`False`, and `sc.where` refuses it with a message pointing to `sc.equal(x, 0)`.

The generated code computes both branches and keeps one, so the branch not
chosen may be NaN or infinite where it is not used, as `log` is at `-1` above.
Derivatives ignore it as well: `sc.where(x > 0, x.sqrt(), 0.0)` has derivative
zero at `x = 0`, although the derivative of the square root is infinite there.
The condition has no derivative, and neither has any comparison.

The same holds when a `Function` or `sc.vmap` computes the branch. With `root`
a `Function` returning `sqrt`, `sc.where(x > 0, root(x), 0.0).sum()` has
gradient `[0.0, 0.25]` at `x = [0.0, 4.0]`.
Custom derivative rules receive numerical seeds without the select's condition
and must return finite results on inactive entries.

In reverse mode, a select inside a mapped `Function` also guards operations on
the map's arguments. Mapping a function that returns `sc.where(u > 0.0, u, 0.0)` over
`x.sqrt()` gives gradient `[0.0, 0.25]` at `x = [0.0, 4.0]` after summing the
mapped values.

In forward mode, a selected zero tangent stays zero through later partial
derivatives, including across ordinary and mapped calls. For example,
`sc.where(x > 0.0, x, 0.0).sqrt()` has derivative zero at `x = -1`, although the
square root's partial derivative is infinite at zero.

With `root` returning `sqrt` and `selected` returning `sc.where(u > 0, u, 0)`,
both `root(sc.where(x > 0, x, 0))` and `selected(x).sqrt()` have forward
derivative zero at `x = -1`. The condition also survives the seed assembly in
a mapped call, so multiple forward seeds and Jacobians obey the same rule.
Custom forward rules still receive numerical tangents only.

### Supported array operations

`Expr` supports fixed shapes, indexing, broadcasting, and common arithmetic.
The available operations cover part of the NumPy API, and a NumPy operation
missing from the reference is not available on `Expr`. The
[expression reference](../api/core.md#expressions) lists supported methods.
NumPy arrays are numerical data, so use Scaly operations to construct symbolic
calculations rather than assuming a NumPy function accepts `Expr`.

`x.reshape(shape)` changes the shape while keeping the number and row-major
order of entries. `x.flatten()` returns a rank-1 expression in row-major order.
It accepts only `order="C"` and, like `reshape`, does not request a storage copy.

`x.squeeze(axis=None)` removes singleton axes. With an integer or tuple of
axes, it removes only those axes and raises if any has extent other than one.
`sc.squeeze(x, axis=None)` is also available.
`sc.expand_dims(x, axis)` inserts singleton axes at the specified positions
in the resulting shape.
Indexing supports integers, slices, steps, `...`, and `None` for a new axis:

```python
@sc.function(sc.arg("x", (2, 3)), outputs=sc.arg("column"))
def last_column(x: sc.Expr) -> sc.Expr:
    return x[..., -1, None]

print(last_column(np.arange(6.0).reshape(2, 3)))
# [[2.]
#  [5.]]
```

`sc.broadcast_to(x, shape)` repeats entries along singleton axes and any new
leading axes. It requires compatible shapes, as in NumPy, and retains the input's dtype.

`x.transpose(axes)` permutes axes, and `x.T` reverses their order.
`x.swapaxes(axis1, axis2)` exchanges two axes, as does `sc.swapaxes`.
`sc.moveaxis(x, source, destination)` moves one axis or tuples of axes while
keeping the other axes in their relative order. Negative axes count from the end.
`sc.flip(x, axis=None)` reverses entries along every axis, or only the integer
or tuple of axes given by `axis`.

`sc.pad(x, pad_width, mode="constant", constant_values=0)` adds a border.
The width is an integer for both ends of every axis, a shared `(before, after)`
pair, or one such pair per axis. Only constant padding with a scalar value is
supported. The value converts to the input's dtype, which the result retains.

`x.sum()` reduces every axis. `x.sum(axis=1)` sums each row of a matrix,
and `x.mean(axis=(0, 2), keepdims=True)` averages over two axes while retaining
them with extent one. Negative axes count from the end, as in NumPy. An empty
axis tuple leaves each entry unchanged. An empty reduction domain sums to zero
and has a mean of NaN. The sign of a zero sum can differ from NumPy's, as
[arithmetic semantics](../how_it_works/lowering.md#arithmetic-semantics) explains.
The mean of an integer or bool tensor is `float64`. Floating inputs keep their
dtype, so the mean of a `float32` tensor is `float32`.

```python
@sc.function(sc.arg("x", (2, 3)), outputs=sc.arg("centered"))
def center_rows(x: sc.Expr) -> sc.Expr:
    return x - x.mean(axis=1, keepdims=True)

print(center_rows(np.arange(6.0).reshape(2, 3)))
# [[-1.  0.  1.]
#  [-1.  0.  1.]]
```

`sc.max(x, axis=..., keepdims=...)` and `sc.min` use the same
axis conventions, as do the methods `x.max()` and `x.min()`.
They propagate NaN, include structural zeros in sparse
inputs, and reject empty reduction domains during construction.
`sc.argmax` and `sc.argmin` accept one axis or `None` and return the first
extremum's index as `int64`. A NaN takes precedence over finite entries.
With `axis=None`, indices address the flattened logical array.
`sc.norm_inf(x)` is the maximum absolute entry, and `sc.norm_1(x)` sums
absolute entries. Both norms reduce over every entry and propagate NaN.

For example, row maxima can retain an axis for broadcasting while their
indices remain a vector:

```python
@sc.function(
    sc.arg("x", (2, 3)),
    outputs=sc.group(sc.arg("peaks"), sc.arg("indices", sc.TensorType((2,), sc.dtypes.int64))),
)
def row_extrema(x: sc.Expr) -> tuple[sc.Expr, sc.Expr]:
    return sc.max(x, axis=1, keepdims=True), sc.argmax(x, axis=1)

peaks, indices = row_extrema(np.arange(6.0).reshape(2, 3))
print(peaks.shape)  # (2, 1)
print(peaks.ravel())  # [2. 5.]
print(indices)  # [2 2]
```

`sc.diag(vector)` builds a diagonal matrix, and `sc.diag(matrix)` extracts
its diagonal. The optional integer `k` selects a diagonal above the main one
when positive and below when negative.

`sc.einsum(spec, *operands)` contracts labelled axes, as in NumPy. For example,
`"bij,bjk->bik"` multiplies batches of matrices. A label repeated within one
operand selects a diagonal, and `...` represents broadcast leading axes.

```python
@sc.function(sc.arg("x", (2, 3)), outputs=sc.arg("row_totals"))
def row_totals(x: sc.Expr) -> sc.Expr:
    return sc.einsum("ij->i", x)

print(row_totals(np.arange(6.0).reshape(2, 3)))  # [ 3. 12.]
```

Operands contract from left to right without reordering, so their order decides
the size of the intermediate arrays.

`sc.const` keeps a NumPy array's dtype, as described in
[Types](../how_it_works/ir.md#types). NumPy `uint8` arrays and scalars cannot
become expressions, and `sc.cast(x, "uint8")` raises `ValueError`. Convert byte
data to a supported type explicitly, for example with `sc.const(data, dtype="int32")`.

`sc.cast(x, dtype)` converts values elementwise. Float-to-integer conversions
drop the fractional part. Out-of-range and non-finite values follow the target's
C conversion, which is undefined in standard C. Constant folding leaves these
conversions as casts.

### Runtime indexing

`sc.gather(x, indices)` reads flat entries of `x`, with the result shaped like
`indices`. The indices can be a fixed integer array or an int64 expression
computed by the function. `axis=` selects an axis instead of the flattened
array. Its dimension is replaced by the shape of `indices`, as with
`np.take`. Negative indices are out of range, rather than counting from the end.

`sc.take` reads along the last axis by default. Its default `mode="fill"`
returns zero for an out-of-range index, or the specified `fill_value`:

```python
@sc.function(
    sc.arg("x", 4), sc.arg("positions", sc.TensorType((3,), sc.dtypes.int64)),
    outputs=sc.arg("selected"),
)
def select_entries(x: sc.Expr, positions: sc.Expr) -> sc.Expr:
    return sc.take(x, positions, fill_value=-1.0)

print(select_entries(np.array([2.0, 3.0, 5.0, 7.0]), np.array([3, -1, 1])))
# [ 7. -1.  3.]
```

The `positions` input accepts integer arrays. A float array raises `TypeError`.
This function mixes `float64` and `int64` leaves, so its C entry takes `void`
pointers, as described in
[Float32 and integer functions](codegen.md#float32-and-integer-functions).

`sc.dynamic_slice(x, start, size)` reads `size` consecutive entries along the
last axis, starting at an int64 scalar expression. The size stays fixed between
calls. Positions past either end of the axis return the fill value, including
when the source is empty. The start is left unchanged. Both builders accept `axis=`.

`sc.scatter(base, indices, values)` returns an updated array with the shape of
`base`. The default `combine="add"` adds values in index order. `"set"` keeps
the last write to each entry. `"max"` and `"min"` include the base value and
propagate NaN. `sc.index_add` and `sc.index_set`
update along the last axis by default, and accept `axis=`. With an axis, the
values have the shape a gather at those indices would return.

In `mode="fill"`, out-of-range writes are discarded. `gather` and `scatter`
default to `mode="promise_in_bounds"`, which requires every index to be valid.
Breaking that promise has undefined behavior. `take`, `dynamic_slice`,
`index_add` and `index_set` default to `"fill"`.

`sc.segment_sum(values, ids, n)` sums values into `n` segments, with zero for
empty segments. `sc.segment_max` takes their maximum, using negative infinity
for an empty segment, or a chosen `fill_value`. `segment_sum` requires ids in
`[0, n)`, while `segment_max` discards out-of-range ids.

```python
@sc.function(sc.arg("values", 4), outputs=sc.arg("totals"))
def totals(values: sc.Expr) -> sc.Expr:
    return sc.segment_sum(values, [0, 2, 0, 2], 4)

print(totals(np.array([1.0, 2.0, 3.0, 4.0])))  # [4. 0. 6. 0.]
```

Derivatives treat indices as discrete choices. A gather adds the derivatives
from repeated reads of the same source entry. A set update
passes derivatives only through the last write and the untouched base entries.
Maxima and minima split derivatives equally between tied updates and the base
when it ties. Constant indices give an exact Jacobian sparsity pattern.
For runtime indices, that pattern includes every source entry an index might
select.

## Numerical evaluation and symbolic composition

Numerical inputs evaluate the function. The first call generates and compiles C.
Later calls reuse the compiled code. Results are NumPy arrays, including
zero-dimensional arrays for scalar outputs.

Symbolic inputs let you use one function inside another:

```python
@sc.function(sc.arg("x", 3), outputs=sc.arg("energy"))
def energy(x: sc.Expr) -> sc.Expr:
    return square(x).sum()

print(energy(np.array([1.0, 2.0, 3.0])))  # 14.0
```

The symbolic calculation records a call to `square`, bound at shape `(3,)`
because that is the shape of `x`. Derivatives work across this boundary, so you
can organize a model into functions without manually combining their bodies.
Differentiation and compilation may expand an ordinary callee into its caller.
The standalone
[composition example](https://github.com/PREDICT-EPFL/scaly/blob/main/examples/function_composition.py)
evaluates this calculation, differentiates it, and exports its C source.

All inputs to a call must be numerical or all must be symbolic. To combine a
symbolic argument with fixed data, wrap the data in `sc.const`. Explicit
`fn.symbolic_call(*args)` and `fn.numerical_call(*args)` methods are also
available. A function with no parameters needs them to choose, because `fn()`
has no arguments to inspect and evaluates numerically:

```python
@sc.function(outputs=sc.arg("value", ()))
def constant() -> sc.Expr:
    return sc.const(2.0)

print(type(constant()).__name__)                # ndarray
print(type(constant.symbolic_call()).__name__)  # Expr
```

## Arrays, tuples, and fixed shapes

A single `sc.arg` takes or returns an array directly. Only `sc.group` introduces
a tuple:

```python
squared = square(np.ones(3))
total, projected = features(np.ones(3), np.eye(2, 3))
```

A single-output call already returns its array. Writing `(squared,) =
square(...)` instead iterates over that array. For this length-three result,
Python raises `ValueError: too many values to unpack (expected 1)`. A length-one
result would silently unpack to one element, changing its shape.

A declared input shape is fixed. A numerical call with another shape is an
error, not a new instance:

```python
try:
    features(np.ones((3, 1)), np.eye(2, 3))
except ValueError as error:
    print(error)
# features: expected shape (3,) for 'x', got (3, 1)
```

A three-element column matrix and a vector have the same number of entries,
but different shapes. The same distinction applies to a scalar `()` and a
one-element vector `(1,)`. Only an open input accepts a new shape, by binding
a new instance: `square(np.ones((3, 1)))` returns a `(3, 1)` array.

A group can be a parameter, and groups may contain other groups. This function
takes its cost parameters as one tuple:

```python
@sc.function(
    sc.arg("x", 2), sc.group(sc.arg("weights", 2), sc.arg("offset", ())),
    outputs=sc.arg("cost", ()),
)
def weighted(x: sc.Expr, params: tuple[sc.Expr, sc.Expr]) -> sc.Expr:
    weights, offset = params
    return (weights * x * x).sum() + offset

print(weighted(np.ones(2), (np.array([1.0, 2.0]), np.array(0.5))))  # 3.5
```

The [generated C interface](codegen.md#the-pointer-entry) uses the
individual arrays in declaration order.
Python grouping does not add C buffers. Runtime checks validate the structure
and shapes. Type annotations can also catch mismatched tuple structures before
running the code.

## Regular repetition: `vmap`

Use `sc.vmap` to apply the same function to every slice along the leading axis
of its arguments. For example, sum five groups of three values:

```python
@sc.function(sc.arg("x", 3), outputs=sc.arg("sum", ()))
def reduce3(x: sc.Expr) -> sc.Expr:
    return x.sum()

@sc.function(sc.arg("xs", 15), outputs=sc.arg("sums"))
def sum_groups(xs: sc.Expr) -> sc.Expr:
    return sc.vmap(reduce3, 5)(xs.reshape((5, 3)))

print(sum_groups(np.arange(15.0)))  # [ 3. 12. 21. 30. 39.]
```

`sc.vmap(reduce3, 5)` is a callable with the same parameters as `reduce3` that
calls it five times. Each argument has a leading axis of length five, and call
`i` receives slice `i` along that axis. Here each call receives one row of the
`(5, 3)` matrix. The mapped axis is always the leading one, so reshape an
argument to put it first. The reshape only describes how the vector is read,
and the generated loop indexes the original storage. A transpose copies the
argument first.

Each output gains a leading axis of length five. The result here has shape
`(5,)`, and a callee returning a vector of length two would give `(5, 2)`.
`.ravel()` flattens such a result back into one vector when the surrounding
calculation needs one. A callee with several outputs returns a tuple of mapped
arrays. A mapped callable also accepts numerical arrays directly.

An argument that every call should see whole, such as a shared parameter, is
wrapped in `sc.broadcast`:

```python
@sc.function(sc.arg("x", 3), sc.arg("gain", ()), outputs=sc.arg("y", 3))
def scaled(x: sc.Expr, gain: sc.Expr) -> sc.Expr:
    return gain * x

print(sc.vmap(scaled, 2)(np.arange(6.0).reshape(2, 3), sc.broadcast(np.array(2.0))))
# [[ 0.  2.  4.]
#  [ 6.  8. 10.]]
```

For overlapping or offset windows into a vector, `sc.window(x, start, stride)`
reads from index `start + i * stride` on call `i`, taking as many elements as
the callee declares:

```python
@sc.function(sc.arg("pair", 2), outputs=sc.arg("difference", ()))
def difference(pair: sc.Expr) -> sc.Expr:
    return pair[1] - pair[0]

print(sc.vmap(difference, 4)(sc.window(np.arange(5.0), 0, 1)))
# [1. 1. 1. 1.]
```

Mapped repetition remains represented as a loop, including in generated
derivatives. In optimal control, this is useful for evaluating dynamics defects
at all horizon stages. The calls must be independent. `vmap` does not feed one
iteration's output into the next iteration. The loop body need not grow with
the number of calls, but numerical work, input and output storage, and
derivative sparsity tables can.

## Printing from generated code

`sc.print` prints numerical values each time the compiled code computes them.
It returns its first value, and the print belongs to that returned expression.
The body uses it in place of the original value, which keeps the print in the
compiled function:

```python
@sc.function(sc.arg("x", 2), sc.arg("gain", ()), outputs=sc.arg("y", 2))
def damped(x: sc.Expr, gain: sc.Expr) -> sc.Expr:
    x = sc.print("x={} gain={}", x, gain)
    return gain * x

print(damped(np.array([1.0, 0.1]), np.array(0.5)))
# x=[1, 0.10000000000000001] gain=0.5
# [0.5  0.05]
```

The format has one `{}` for each value, and `{{` and `}}` stand for literal
braces. Each print ends its line. A float64 value prints with 17 significant
digits, enough to read it back exactly, which is why `0.1` prints as
`0.10000000000000001`. A float32 value prints with 9 significant digits, also
enough to read it back exactly. An `int32` or `int64` value prints in full,
and a `bool` prints as `True` or `False`. A tensor prints flat as `[a, b, ...]`
whatever its shape.

A print runs whenever the generated code computes its value. Inside `vmap` it
runs once per call, in call order. A mapped function with several outputs runs
once per call and computes all the outputs the caller uses. A call is shared
only when its arguments are the same expressions, so `callee(x)` and
`callee(sc.print("x={}", x))` each run the callee. Two identical prints of the same values are
the same expression and print once, and prints that do not depend on each other
have no guaranteed order. A function called from another runs only when the
caller uses one of its outputs, so a print inside an unused call never runs.

A derivative prints when it computes the printed value. The gradient of
`sc.print("x={}", x).sin().sum()` is `cos(x)`, so it prints `x`. The gradient of
`(2 * sc.print("x={}", x)).sum()` is the constant 2 and prints nothing.

A print that the outputs do not use would never run, so it raises when the
body runs:

```python
@sc.function(sc.arg("x", 2), outputs=sc.arg("y", 2))
def forgotten(x: sc.Expr) -> sc.Expr:
    sc.print("x={}", x)
    return 2 * x
# ValueError: print 'x={}' in function 'forgotten' does not reach its outputs; use the value it returns
```

Compiled code prints to the process's C standard output rather than to Python's
`sys.stdout`. Scaly flushes both around each call of a function that prints, so
its lines appear in order with Python's own output. Some notebook front ends
show only Python's output, and the lines then go wherever the kernel's standard
output goes, often the terminal that started it. Exported C can remove or
redirect its prints, as [Code generation](codegen.md#prints-in-exported-c)
describes. The standalone
[print example](https://github.com/PREDICT-EPFL/scaly/blob/main/examples/function_with_print.py)
evaluates the function above and writes its C source.

## Function metadata

Shapes and the recorded operations belong to an instance:

```python
instance = features.instantiate()
print(instance.input_names)    # ('x', 'A')
print(instance.output_shapes)  # ((), (2,))
print(sc.render_expr_assembly(instance))
```

The assembly listing shows the recorded operations. `features.inputs` and
`features.outputs` hold the declarations, including any open shapes.
