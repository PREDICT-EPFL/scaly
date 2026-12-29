# Building functions

Declare a function's shape, dtype, and tuple structure in its annotated signature.
Derivative wrappers such as `gradient` build functions from that declaration.
See the [functions guide](../guide/functions.md) for examples and the
[derivatives guide](../guide/derivatives.md) for choosing a derivative.

## The decorator

::: scaly.function.api.function
    options:
      show_overloads: false
      show_signature: false
      show_source: false
      heading: "@sc.function"

## Signature types

::: scaly.function.annotated.Tup
    options:
      show_overloads: false
      show_source: false

::: scaly.function.annotated.tup
    options:
      show_source: false

::: scaly.function.annotated.CStruct
    options:
      show_source: false

### Tensor aliases

| Dense shape | float32 | float64 |
| --- | --- | --- |
| Scalar | `Scalar32` | `Scalar64` |
| Vector of length 1 through 5 | `Vector1f` through `Vector5f` | `Vector1d` through `Vector5d` |
| Vector of any length | `VectorXf` | `VectorXd` |
| Square matrix of size 2, 3 or 4 | `Matrix22f`, `Matrix33f`, `Matrix44f` | `Matrix22d`, `Matrix33d`, `Matrix44d` |
| Matrix of any size | `MatrixXf` | `MatrixXd` |

Use `Annotated[sc.VectorXd, 12]` or `Annotated[sc.MatrixXf, (2, 3)]` for other
fixed sizes. `sc.DenseTensor` takes its shape and dtype from the call.
`sc.AnyTensor` also accepts sparse arrays and binds their stored pattern.

`sc.SparseTensor` requires a stored pattern and gives a sparse numerical result.
See [sparse inputs and outputs](../guide/sparse_matrices.md#sparse-inputs-and-outputs)
for fixed patterns and stored values.

### Call types

`sc.NumericalArray` is the numerical type of an array whose storage can be dense or
sparse. It covers NumPy arrays and SciPy's `coo_array`, `csr_array` and `csc_array`.

For a function with one vector input, the gradient keeps `Tup[Vector3d]`.
A forward derivative takes an extra direction, so its input declaration appears
as `Seeded[Tup[Vector3d], DenseTensor]`. Pass the direction as the last argument.

::: scaly.function.annotated.Seeded
    options:
      show_source: false

::: scaly.function.annotated.Dual
    options:
      show_source: false

::: scaly.function.annotated.Symbolic
    options:
      show_source: false

::: scaly.function.annotated.Bare
    options:
      show_source: false

## Building a signature at runtime

`sc.Function.build(body, inputs, outputs=None, name=None)` takes a Python callable
and a tuple of annotations, one per positional parameter. Omitting `outputs` lets
Scaly infer the result during tracing. Use `sc.Tup.of(*fields)` to assemble one
tuple annotation from a sequence. [External kernels](core.md#scaly.function.extern.extern)
use the same input and output declarations.

Pass `name="state"` to prefix tensor names or `c_struct=True` to request a
[grouped C entry](../guide/codegen.md#tuples-as-c-structs). The options are
independent. In an annotation, write `Annotated[Pair, "state", sc.CStruct]`
to request both.

## Buffer layouts

Use `sc.RowMajor` or `sc.ColumnMajor` as metadata in `Annotated` for dense matrices,
and `sc.CSR` or `sc.CSC` for sparse matrices. For a specific coordinate order, use
`sc.Layout(pattern)` with a [sparsity pattern](../guide/sparse_matrices.md).

## Derivative requests

Pass these request objects to `Function.factory` when you need several outputs or derivatives in
one function. For a single derivative, the named wrappers below are usually more convenient.

::: scaly.function.factory.DerivSpec

::: scaly.function.factory.Jac

::: scaly.function.factory.Grad

::: scaly.function.factory.Hess

::: scaly.function.factory.SpJac

::: scaly.function.factory.SpHess

::: scaly.function.factory.Fwd

::: scaly.function.factory.Adj

## Named wrappers

The common derivative functions accept either an Expr and an Expr input, or a Function, an output
name, and an input name.

::: scaly.function.api.jacobian

::: scaly.function.api.gradient
    options:
      show_overloads: false

::: scaly.function.api.hessian

::: scaly.function.api.sparse_jacobian

::: scaly.function.api.sparse_hessian

::: scaly.function.api.forward
    options:
      show_overloads: false

::: scaly.function.api.adjoint
    options:
      show_overloads: false

::: scaly.function.api.lagrangian_hessian

::: scaly.function.api.sparse_lagrangian_hessian

## Custom derivative rules

::: scaly.function.api.custom_derivative

::: scaly.function.api.nondifferentiable


## Mapped calls

::: scaly.function.sugar.vmap
    options:
      show_source: false

::: scaly.function.sugar.broadcast

::: scaly.function.sugar.window

## Control flow

::: scaly.function.sugar.scan
    options:
      show_source: false
      show_signature: false
      heading: "scan(body, init, xs=(), *, length, trip=None, index=False, reverse=False, max_trajectory=None)"

::: scaly.function.sugar.while_loop
    options:
      show_source: false
      show_signature: false
      heading: "while_loop(cond, body, init, *, max_iter, params=(), index=False, max_trajectory=None)"

::: scaly.function.sugar.cond
    options:
      show_source: false
      show_signature: false
      heading: "cond(selector, branches, *operands)"
