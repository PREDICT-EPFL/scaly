# Changelog

## Unreleased

A `.scalar()` hint that cannot be followed everywhere now gives a warning that names the operations
left as loops.

`sc.SparseTensor` declares sparse inputs and results. Marking a tuple
with `sc.CStruct` adds a grouped entry to the exported C header while keeping
the flat entries available.

`sc.sparse_jacobian` computes long rows in reverse mode when it estimates that this is cheaper, and
so does `sc.jacobian` with fewer than a sixteenth as many outputs as inputs. Pass `mode="forward"` or
`mode="reverse"` to choose the mode of every row yourself. In reverse mode a derivative can overflow
where forward mode stays finite, as with `sc.gradient`.

**Breaking change.** `@sc.function` and `@sc.problem` read their declarations from
the Python signature. Replace `@sc.function(sc.arg("x", 3), outputs=sc.arg("y", ()))`
with `@sc.function` and annotate the body as
`def cost(x: sc.Vector3d) -> Annotated[sc.Scalar64, "y"]`.
For problems, replace `vars=` and `params=` with annotated first and second
arguments. `sc.Function.build` and `sc.extern` take the same annotations.
Use `sc.Tup[...]` for nested tuples or `sc.Tup.of(*fields)` at runtime.
This removes `sc.arg`, `sc.group`, `sc.Tree` and `Function.from_trees`. Use `@sc.function(bare=True)`
to skip annotations. Empty parentheses now raise an error.

**Breaking change.** From C, the buffers of a call may no longer overlap: a result may not
share memory with an input, another result or the workspace. Two inputs may still be the
same buffer. The generated code relies on this, and a build without `-DNDEBUG` checks every
call. The build commands printed in the generated source and the builds Scaly runs itself now
pass `-DNDEBUG`.

**Breaking change.** `sc.scan` no longer takes `in_place=`. Loops reuse the storage of a carry
whenever that is safe.

**Breaking change.** `sc.maximum`, `sc.minimum`, `sc.max` and `sc.min` may return either zero when
both operands are zero, depending on the processor.

The compiler from expressions to loops is new. Most solvers and derivatives run faster, and work
that only one side of an `sc.where` reads is skipped when one condition decides for the whole
array. AVX-512 is now off with GCC before 13.4 and from 14.0 to 14.2, which compile
some of its shuffles wrongly.

Scaly SQP no longer stalls when variables without curvature of their own are declared before the
variable they are multiplied with, and it factorizes its Hessian in a low-fill order. Correcting an
indefinite Hessian no longer shifts the multipliers of equality constraints, which saves iterations.

Type hints are checked with ty 1.5. The operands of `Expr` operators and `sc.*` functions are
typed `ExprLike`, an `Expr` or a NumPy or Python value, and indices are typed `Index`.
`sc.cond` returns its branches' output type, and `sc.scan` and `sc.while_loop` type their
results for single- and two-carry loops, including multiple stacked outputs. `Expr.op` is typed `ExprOp`, and
constructing an `Expr` directly needs an `ExprOp` rather than its string value.
`ConcreteFunction.descriptor` is typed `SolverDescriptor | None`, so a solver plugin asserts
that it is set. Sparse inputs and results are typed `coo_array | csr_array | csc_array`
instead of `sparray`, so that type checkers see their methods. Other sparse formats are still
accepted as inputs at run time.

`@sc.function(symbolic_only=True)` declares graph-internal helpers that take and return `sc.Expr`,
plain fixed or variable-length `tuple[...]`, and `typing.NamedTuple` records without a numerical
array signature. Named tuples preserve their class across calls, `sc.vmap`, `sc.scan`,
`sc.while_loop`, `sc.cond`, and `sc.where`.

Nested decorated `@sc.function` and `@sc.problem` bodies isolate their formal inputs from enclosing
scopes. Nested `@sc.function` and two-argument `@sc.problem` bodies refuse captured outer
expressions even when parameter names match, and one-argument `@sc.problem` bodies keep decision
variables separate from enclosing inputs. Plain Python functions and lambdas passed directly to
`sc.cond`, `sc.scan`, and `sc.while_loop` automatically capture pre-existing outer `sc.Expr` values
they read.

`ConcreteFunction[Parameters, Result]` and `Solver[V, P]` now carry two type parameters instead of
four, `@sc.function(bare=True)` uses `sc.Bare[...]` so symbolic calls are typed by the body, and
`sc.extern` preserves its declared input and output types.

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
