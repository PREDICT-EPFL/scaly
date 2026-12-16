# Changelog

## Unreleased

`sc.SparseTensor` declares sparse inputs and results. Marking a tuple
with `sc.CStruct` adds a grouped entry to the exported C header while keeping
the flat entries available.

**Breaking change.** `@sc.function` and `@sc.problem` read their declarations from
the Python signature. Replace `@sc.function(sc.arg("x", 3), outputs=sc.arg("y", ()))`
with `@sc.function` and annotate the body as
`def cost(x: sc.Vector3d) -> Annotated[sc.Scalar64, "y"]`.
For problems, replace `vars=` and `params=` with annotated first and second
arguments. `sc.Function.build` and `sc.extern` take the same annotations.
Use `sc.Tup[...]` for nested tuples or `sc.Tup.of(*fields)` at runtime.
This removes `sc.arg`, `sc.group`, `sc.Tree` and `Function.from_trees`. Use `@sc.function(bare=True)`
to skip annotations. Empty parentheses now raise an error.

Type hints are checked with ty 1.0. The operands of `Expr` operators and `sc.*` functions are
typed `ExprLike`, an `Expr` or a NumPy or Python value, and indices are typed `Index`.
`sc.cond` returns its branches' output type, and `sc.scan` and `sc.while_loop` type their
results when the body has one carry and at most one output. `Expr.op` is typed `ExprOp`, and
constructing an `Expr` directly needs an `ExprOp` rather than its string value.
`ConcreteFunction.descriptor` is typed `SolverDescriptor | None`, so a solver plugin asserts
that it is set. Sparse inputs and results are typed `coo_array | csr_array | csc_array`
instead of `sparray`, so that type checkers see their methods. Other sparse formats are still
accepted as inputs at run time.

`scaly.linalg.solve_triangular` takes a sparse triangular matrix, such as the `L`
of a sparse `ldl`, and `scaly.linalg.permutation` returns the ordering that a
sparse `cholesky` or `ldl` applies, so that one sparse factorization serves
several solves.

`scaly.linalg` takes float32 matrices as well as float64 and computes in the
matrix's dtype, with the pivot test in that dtype's machine epsilon. The status
of `solve`, `cholesky`, `ldl` and `lu_factor` is now int32 instead of int64, so
an output declared for it needs `sc.dtypes.int32`.

Renamed `sc.reduce_max` and `sc.reduce_min` to `sc.max` and `sc.min`, and added
`Expr.max` and `Expr.min`. Renamed `sc.vec` and `Expr.vec` to `sc.ravel` and
`Expr.ravel`. The old names have been removed. Flattening remains row-major.
