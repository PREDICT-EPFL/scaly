# Sparse matrices

A sparse matrix in Scaly is a value whose type lists the entries it stores. Every
other entry is identically zero, so generated code stores, passes and computes
only the stored entries. This page covers sparse inputs, outputs and constants,
the operations that keep a pattern, and what reaches derivatives and generated C.

For [sparse derivatives](sparsity.md), Scaly finds which entries of a Jacobian or
Hessian may be nonzero and uses them as the matrix's stored pattern. You can
also declare a pattern for your own matrices, as this page describes.

## Stored patterns

Consider the tridiagonal matrix

\[
A = \begin{bmatrix} 4 & -1 & 0 \\ -1 & 4 & -1 \\ 0 & -1 & 4 \end{bmatrix}.
\]

Its pattern is the seven coordinates on and beside the diagonal. A
`SparsityPattern` lists coordinates in any order, here read from the compressed
sparse column (CSC) arrays of a SciPy matrix. `canonicalize` sorts them into
row-major order and returns the `CanonicalPattern` that a `TensorType` holds,
together with the permutation from the original order:

```python
import numpy as np
from scipy import sparse
import scaly as sc

A_value = sparse.csc_array([[4.0, -1.0, 0.0], [-1.0, 4.0, -1.0], [0.0, -1.0, 4.0]])
pattern, _ = sc.SparsityPattern.from_csc(A_value.shape, A_value.indptr, A_value.indices).canonicalize()
A_type = sc.TensorType((3, 3), pattern=pattern)

print(pattern.nnz)           # 7
print(pattern.rows)          # (0, 0, 1, 1, 1, 2, 2)
print(pattern.cols)          # (0, 1, 0, 1, 2, 1, 2)
print(A_type.shape)          # (3, 3)
print(A_type.storage_shape)  # (7,)
```

`shape` keeps its mathematical meaning. `storage_shape` is the shape of the
stored values. A stored entry may hold zero and still counts as stored. An entry
outside the pattern is a structural zero: it has no storage and no operation
reads it. Like a shape, the pattern is fixed when the type is built and never
depends on numerical values. Equal coordinates give the same `CanonicalPattern`
object, so `is` compares two patterns.

Leading axes are batch axes. `sc.TensorType((5, 3, 3), pattern=pattern)` is five
matrices sharing one pattern, with stored values of shape `(5, 7)`.

## Sparse inputs and outputs

Choose `sc.SparseTensor` when the computation requires a stored pattern or
guarantees a sparse result. Use `sc.AnyTensor` when either storage kind works.

```python
@sc.function
def sparse_sine(A: sc.SparseTensor) -> sc.SparseTensor:
    return A.sin()

np.testing.assert_allclose(sparse_sine(A_value).toarray(), np.sin(A_value.toarray()))
```

Each new pattern binds a separate instance. Passing a dense array or returning
a dense expression violates this signature. For a fixed pattern use
`Annotated[sc.SparseTensor, A_type]`. The numerical type in ty covers SciPy
COO, CSR and CSC arrays. A NumPy vector of stored values also works at runtime
when the pattern is fixed. To type-check calls that pass that vector, use
`Annotated[sc.AnyTensor, A_type]` for the input.

The following function accepts either representation of the same matrix.

```python
from typing import Annotated

@sc.function
def apply(A: Annotated[sc.AnyTensor, A_type], x: sc.Vector3d) -> Annotated[sc.DenseTensor, "y"]:
    return A @ x

x_value = np.array([1.0, 2.0, 3.0])
print(apply(A_value, x_value))       # [ 2.  4. 10.]
print(apply(A_value.data, x_value))  # [ 2.  4. 10.]
```

The numerical argument is either a SciPy sparse array with exactly the declared
pattern, in any SciPy format, or the vector of stored values in the input's
layout, described below. Scaly copies a SciPy argument, sums duplicate entries
and checks every stored coordinate. A dense array is refused:

```python
apply(np.eye(3), x_value)
# ValueError: expected a sparse array of shape (3, 3) or stored values of shape (7,), got (3, 3)
```

So is a SciPy array with a different pattern, which raises
`ValueError: sparse input has a different stored pattern`. A symbolic call needs
an argument with exactly the declared pattern too.

A sparse result comes back as a SciPy sparse array. Here the output declares
compressed sparse row (CSR) order:

```python
@sc.function
def scale(
    A: Annotated[sc.AnyTensor, A_type],
) -> Annotated[sc.SparseTensor, A_type, "B", sc.CSR]:
    return 2.0 * A

B_value = scale(A_value)
print(type(B_value).__name__)  # csr_array
print(B_value.data)            # [ 8. -2. -2.  8. -2. -2.  8.]
```

Set the external layout with `sc.CSR`, `sc.CSC` or `sc.Layout(triplets)`.
When Scaly infers a sparse output pattern, it defaults to compressed sparse
column (CSC) order. A batched result comes back as an N-dimensional
`coo_array`. Each call returns a new array of values and shares read-only
index arrays. The numerical type of `sc.AnyTensor` includes dense and sparse
arrays. An `isinstance` check narrows the type before accessing format-specific
attributes.

## Layouts

The layout of a sparse input or output is the order of its stored values in a
buffer. It applies to a vector of values passed from Python, to the buffers of
the generated C and to the tables its header publishes. There are three:

| Annotation metadata | Value order |
| --- | --- |
| `sc.CSC`, the default | Column by column, as in a SciPy `csc_array` |
| `sc.CSR` | Row by row, as in a SciPy `csr_array` |
| `sc.Layout(pattern)` | The order of its coordinates, for a solver that reads triplets in its own order |

The layout belongs to the input or output, not to the pattern, so two inputs with
one pattern can use different layouts. A coordinate layout lists the pattern's
coordinates in the caller's order:

```python
triplets = sc.SparsityPattern((3, 3), rows=(2, 1, 0, 1, 2, 0, 1), cols=(2, 1, 0, 2, 1, 1, 0))

@sc.function
def scale_triplets(
    A: Annotated[sc.AnyTensor, A_type, "A", sc.Layout(triplets)],
) -> Annotated[sc.SparseTensor, A_type, "B", sc.Layout(triplets)]:
    return 2.0 * A

B_value = scale_triplets(np.arange(1.0, 8.0))
assert isinstance(B_value, sparse.coo_array)
print(B_value.data)    # [ 2.  4.  6.  8. 10. 12. 14.]
print(B_value.coords)  # (array([2, 1, 0, 1, 2, 0, 1]), array([2, 1, 0, 2, 1, 1, 0]))
```

The stored value `1.0` belongs at `(2, 2)`, the first coordinate of `triplets`,
and the result keeps that order. Inside an expression graph, stored values are
always in row-major order. Scaly reorders them at the function boundary.

## Leaving the pattern open

`sc.AnyTensor` takes the shape, dtype, and stored pattern from the call.
A shape alone fixes the dimensions and leaves the dtype and pattern open.
A `TensorType` supplied with `sc.AnyTensor` fixes all three, including dense
storage when the pattern is absent. Each distinct binding gets its own instance.

```python
@sc.function
def apply_any(
    A: Annotated[sc.AnyTensor, (3, 3)],
    x: sc.Vector3d,
) -> Annotated[sc.DenseTensor, "y"]:
    return A @ x

print(apply_any(A_value, x_value))                      # [ 2.  4. 10.]
print(apply_any(sparse.csr_array(np.eye(3)), x_value))  # [1. 2. 3.]
```

A SciPy array binds its own pattern. A dense array binds an instance without a
stored pattern. A vector of stored values carries no coordinates, so it cannot
bind an open pattern. Use `sc.AnyTensor` by itself to leave the shape open too.
An open pattern takes the layout `sc.CSC` or `sc.CSR`, since a coordinate layout
names its coordinates. Before export, bind the pattern with a type:
`apply_any.instantiate((A_type, (3,)))`.

## Sparse constants

`sc.const` accepts a SciPy sparse array. It copies the array, sums duplicate
entries, sorts the indices and keeps explicitly stored zeros:

```python
A_const = sc.const(A_value)
print(A_const.type.pattern is pattern)  # True
```

`sc.const(values, pattern=triplets)` builds the same kind of constant from a
vector of stored values in the order of a `SparsityPattern`.

## Stored values and dense matrices

Five functions convert between sparse and dense expressions:

| Call | Result |
| --- | --- |
| `A.values()` or `sc.values(A)` | The stored values as a dense array of the storage shape, in row-major coordinate order |
| `sc.pack(values, pattern)` | A sparse matrix holding `values`. With a `SparsityPattern`, the values are in its coordinate order |
| `A.to_dense()` or `sc.to_dense(A)` | A dense matrix with zeros outside the pattern |
| `sc.from_dense(D, pattern)` | A sparse matrix holding the entries of `D` inside `pattern`. The others are dropped |
| `sc.sparsify(D)` | A sparse matrix over the entries of `D` that may be nonzero |

`sc.sparsify` relies on `Expr.support`, the entries of an expression that may be
nonzero, which Scaly derives from constants, products and the other operations
that preserve zeros:

```python
z = sc.sym("z", 3)
D = sc.stack([z, z * sc.const([0.0, 1.0, 1.0]), sc.const([0.0, 0.0, 2.0])])
D_sparse = sc.sparsify(D)
print(D_sparse.type.pattern.rows)  # (0, 0, 0, 1, 1, 2)
print(D_sparse.type.pattern.cols)  # (0, 1, 2, 1, 2, 2)
```

The support treats a product with a constant zero as zero. With `z[0] = inf`,
entry `(1, 0)` of `D` computes `inf * 0.0`, which is NaN, while `D_sparse` drops
that entry and gives zero there.

Expression listings, such as those of `sc.render_expr_assembly`, show `sc.pack`
and `sc.values` as the operations `pack` and `values`. A sparse constant is a
`pack` of a dense constant holding its stored values. `to_dense` appears as a
`scatter`, and `from_dense` as a `gather` feeding a `pack`.

## Operations on sparse values

The pattern of a result follows from the patterns of the operands, never from
their values:

| Operation | Pattern of the result |
| --- | --- |
| `-A`, `abs`, `sqrt`, `floor`, `ceil`, `sin`, `tan`, `asin`, `atan`, `sinh`, `tanh`, `erf`, `sc.cast`, `sc.stop_gradient` | The pattern of `A` |
| `A + B`, `A - B`, `sc.minimum(A, B)`, `sc.maximum(A, B)` | The union of the patterns. A dense operand stores every entry |
| `A * B` | The intersection. With a dense operand, the pattern of the sparse one |
| `A / B`, `A // B`, `A % B` with a dense `B` | The pattern of `A` |
| Slicing, transposition, reshaping, `sc.stack`, `sc.concat` | The stored entries, moved. Matrices stacked along a batch axis share the union of their patterns. A result with fewer than two axes is dense |
| `sc.gather`, and `sc.scatter` adding into zeros, with constant indices and the default `mode` | The stored entries, moved. A result with fewer than two axes is dense, and so is one with run-time indices, another `mode` or another base |
| `sc.where(condition, A, B)` | The union of the branches' patterns. A dense branch, including a scalar, stores every entry |
| `A @ B` | See [products](#products) |
| `A.sum(axis)`, `A.mean(axis)`, `A.max(axis)`, `A.min(axis)` | Over batch axes, the pattern of `A`. Over a matrix axis, the entries the reduction reaches. A result with fewer than two axes, such as `A.sum()`, is dense |

So `A_const + 0.0` stores all nine entries while `A_const * 0.0` keeps seven.
The unary operations in the table map zero to zero. Any other elementwise
operation raises as the expression is built, including `exp`, `log`, `cos`,
powers, division by a sparse value, comparisons, `sc.isfinite` and `sc.atan2`:

```python
A_const.exp()
# ValueError: exp has no stored-pattern rule for sparse operands with output shape (3, 3); use to_dense() explicitly
```

`A_const.to_dense().exp()` computes the dense result. Dividing by a dense value
keeps the numerator's pattern, so `A_const / s` stores the same seven entries
as `A_const * (1 / s)`. A sparse denominator, as in `1.0 / A_const`, raises,
because each absent entry would be a division by zero.

`sc.where` chooses between sparse branches entry by entry over the stored
entries of the result. Its condition usually comes from a dense expression, since a
comparison refuses a sparse operand:

```python
@sc.function
def choose(A: Annotated[sc.AnyTensor, A_type], s: sc.Scalar64) -> Annotated[sc.AnyTensor, "B"]:
    return sc.where(s > 0, A, 2.0 * A)

print(choose(A_value, np.array(1.0)).data)   # [ 4. -1. -1.  4. -1. -1.  4.]
print(choose(A_value, np.array(-1.0)).data)  # [ 8. -2. -2.  8. -2. -2.  8.]
```

As with [dense values](functions.md#symbolic-values-are-not-python-conditions),
the branch not chosen does not contribute to derivatives.

## Structural zeros

A product never reads an entry outside the pattern, even where `0 * inf` would
give NaN:

```python
@sc.function
def compare(A: Annotated[sc.AnyTensor, A_type], x: sc.Vector3d) -> sc.Tup[
    Annotated[sc.DenseTensor, "stored"],
    Annotated[sc.DenseTensor, "dense"],
]:
    return sc.tup(A @ x, A.to_dense() @ x)

print(compare(A_value, np.array([1.0, 2.0, np.inf])))
# (array([  2., -inf,  inf]), array([ nan, -inf,  inf]))
```

Row 0 of `A` stores no entry in column 2, so the sparse product never multiplies
by `inf`. The dense product computes `0 * inf` and gets NaN. A stored zero is
still multiplied. In the same way, `A * D` with a dense `D` keeps the
structural zeros of `A` whatever `D` holds.

!!! note "Zeros in dense expressions"

    Only a stored pattern guarantees that an entry is skipped. In a dense
    expression, simplification folds `x * 0.0` to zero and removes a NaN in `x`,
    but `x * sc.const([1.0, 0.0])` multiplies both entries, so an `inf` in
    `x[1]` gives NaN. [Loops or scalar code](../how_it_works/lowering.md#loops-or-scalar-code)
    describes a related difference between the two forms of generated code.

## Products

A product with a sparse operand multiplies only stored entries. Its pattern
depends on the other operand:

| Product | Result |
| --- | --- |
| Sparse matrix times dense vector, or the reverse | A dense vector |
| Sparse `A` times dense matrix | Sparse, storing every column of each row where `A` stores an entry |
| Dense matrix times sparse `B` | Sparse, storing every row of each column where `B` stores an entry |
| Sparse times sparse | Sparse, with the Boolean product of the two patterns |

Stacks of matrices are multiplied pair by pair, and their leading axes broadcast
as in NumPy. The table then describes each matrix of the result, and they all
share one pattern.

The Boolean product stores entry \((i, j)\) of \(AB\) whenever some \(k\) has
both \(A_{ik}\) and \(B_{kj}\) stored, even if the products cancel numerically.
Scaly computes this pattern when the expression is built. A weighted normal
matrix \(G^\top W G\), with \(W\) diagonal, is a typical case:

```python
G_value = sparse.csr_array([[1.0, 0.0, 2.0, 0.0], [0.0, 3.0, 0.0, 0.0], [4.0, 0.0, 0.0, 5.0]])
G_type = sc.TensorType((3, 4), pattern=sc.const(G_value).type.pattern)

@sc.function
def normal_matrix(G: Annotated[sc.AnyTensor, G_type], w: sc.Vector3d) -> Annotated[sc.AnyTensor, "H"]:
    return G.T @ (w.reshape((3, 1)) * G)

H_value = normal_matrix(G_value, np.array([1.0, 2.0, 3.0]))
assert isinstance(H_value, sparse.csc_array)
print(H_value.nnz)  # 8
print(H_value.toarray())
# [[49.  0.  2. 60.]
#  [ 0. 18.  0.  0.]
#  [ 2.  0.  4.  0.]
#  [60.  0.  0. 75.]]
```

`w.reshape((3, 1)) * G` scales the rows of `G` and keeps its pattern. A row of
`G` with \(r\) stored entries contributes up to \(r^2\) entries of the result, so
a single dense row makes \(G^\top W G\) dense.

## Derivatives

A gradient or adjoint with respect to a sparse input is sparse, with the input's
pattern and layout. For \(f(A, x) = x^\top A x\),
\(\partial f / \partial A_{ij} = x_i x_j\) at each stored \((i, j)\):

```python
@sc.function
def quadratic(
    A: Annotated[sc.AnyTensor, A_type, "A", sc.CSR],
    x: sc.Vector3d,
) -> Annotated[sc.DenseTensor, "f"]:
    return x @ (A @ x)

grad_A = sc.gradient(quadratic, "f", "A")
gradient = grad_A(A_value, x_value)
assert isinstance(gradient, sparse.csr_array)
print(gradient.toarray())
# [[1. 2. 0.]
#  [2. 4. 6.]
#  [0. 6. 9.]]
```

The entries outside the pattern are not variables, so the gradient has none. A
forward derivative of a sparse output takes the output's pattern and layout.
Derivatives are computed on the stored entries, without a dense copy of `A`.

`sc.jacobian` with respect to a sparse input has one column per logical entry,
nine here, and the columns of entries outside the pattern are zero.
`sc.sparse_jacobian` and `sc.sparse_hessian` index the same logical entries and
return a [sparse derivative](sparsity.md), itself a sparse matrix with a
declared layout.

## Generated C

The [pointer interface](codegen.md#the-pointer-entry) passes only stored values,
each buffer in its input's or output's layout. For `scale`, from
[Sparse inputs and outputs](#sparse-inputs-and-outputs), the generated header
sizes both buffers by the seven stored entries and publishes each pattern in
its declared layout. This excerpt leaves out the lines between them:

```c
typedef struct { SCALY_ALIGNAS(16) double data[7]; } scale_A_t;
typedef struct { SCALY_ALIGNAS(16) double data[7]; } scale_B_t;
#define scale_A_NROW 3
#define scale_A_NCOL 3
#define scale_A_NNZ 7
#define scale_A_NDIM 2
#define scale_A_STORAGE_SIZE 7
static const int scale_A_shape[2] = {3, 3};
static const int scale_A_csc_col_ptr[4] = {0, 2, 5, 7};
static const int scale_A_csc_row_ind[7] = {0, 1, 0, 1, 2, 1, 2};
/* The same five constants and the shape for B, then: */
static const int scale_B_csr_row_ptr[4] = {0, 2, 5, 7};
static const int scale_B_csr_col_ind[7] = {0, 1, 0, 1, 2, 1, 2};
```

A CSC input or output publishes `csc_col_ptr` and `csc_row_ind`, a CSR one
`csr_row_ptr` and `csr_col_ind`, and a coordinate layout `rows` and `cols` in its
own order. Each name starts with the function and the input or output name. A
batched matrix publishes its shared pattern once, and its `STORAGE_SIZE` counts
the values of every batch entry. A C header omits a table with no entries, such
as the row indices of an empty CSC pattern, and an input or output with no
stored values accepts a null pointer. The C++
header publishes the same tables as `constexpr std::array` constants in a
namespace per function and per input or output.

CasADi reads sparse values in CSC order only, so `casadi=True` accepts CSC
sparse inputs and outputs without batch axes and refuses any other layout.
Sparse derivative outputs publish the same tables, as
[sparse output patterns](codegen.md#sparse-output-patterns) shows.
