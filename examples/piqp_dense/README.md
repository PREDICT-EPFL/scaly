# PIQP's dense interior-point method in Scaly

This example writes PIQP 0.7.0's `DenseSolver` in Scaly and generates it as C, one solver per
problem size. It solves the QP of `examples/piqp_sparse`,

```
minimize    1/2 x^T P x + c^T x
subject to  A x = b,  h_l <= G x <= h_u,  x_l <= x <= x_u
```

with `P`, `A` and `G` dense, and factors the same condensed matrix over the variables,

```
Psi = P + diag(x_reg) + A^T A / delta + G^T diag(z_reg)^-1 G
```

with a dense Cholesky factorization, as PIQP's KKT solver `dense_cholesky` does with Eigen's `LLT`.
On the problems the tests compare, it ends with PIQP's status after PIQP's number of iterations,
with the same `rho` and `delta` at every iteration.

## Using it

```python
from piqp_dense import DenseSolver, Settings

solver = DenseSolver(Settings())
solver.setup(P, c, A, b, G, h_l, h_u, x_l, x_u)  # generates the solver for these sizes
status = solver.solve()
solver.result.x, solver.result.info.iter

solver.update(P=P_new, c=c_new)                  # new values, same sizes
status = solver.solve()
```

The calls, their arguments and the result are `piqp_sparse.SparseSolver`'s. The matrices are NumPy
arrays or SciPy matrices, and only the upper triangle of `P` is read. A new matrix may change any
entry, zeros included, as long as it keeps its shape.

`build_solver(P, A, G, settings)` returns the three generated Functions, `setup`, `solve` and
`update`, named `piqp_dense_setup`, `piqp_dense_solve` and `piqp_dense_update`. They take and return
what `piqp_sparse`'s do, with `P` (`n × n`), `A` (`p × n`), `G` (`m × n`) and `A^T A` (`n × n`, or
empty without equalities) as whole arrays in place of their stored values.

## How it shares PIQP's iteration with `piqp_sparse`

PIQP runs one `solver.tpp` and one `kkt_system.tpp` for its dense and sparse modes. They differ only
in the data, the equilibration and the KKT solver, and in how `P`'s diagonal is read. This example
does the same: the iteration is `piqp_sparse.solver`'s, which takes those parts from a `Backend`,
and `DENSE` here supplies the dense ones.

| PIQP 0.7.0 | Here | What it holds |
|---|---|---|
| `dense/data.hpp`, `data.tpp` | `data.py` | `Structure` (the sizes), `make_data`; `Data` is `piqp_sparse`'s |
| `dense/preconditioner.hpp`, `.tpp` | `preconditioner.py` | Ruiz equilibration over whole columns and rows |
| `dense/kkt.hpp`, `kkt.tpp` | `kkt.py` | `KKT`: the assembly of `Psi`, its Cholesky factorization and the solve, `eval_P_x`, ... |
| `kkt_system.hpp`, `solver.hpp`, `solver.tpp`, `settings.hpp`, `results.hpp`, `variables.hpp` | `examples/piqp_sparse` | the Newton system, the iteration, the settings and the results |
| `DenseSolver` | `solver.py` | `DenseSolver`, `build_solver` and the backend `DENSE` |

`reference.py` calls PIQP's dense C interface in the library the `scaly-piqp` plugin vendors, and
`tests/integration/test_piqp_dense.py` compares the two solvers on the problems of
`test_piqp_sparse.py`: random QPs with every kind of constraint, a linear program, infeasible and
unbounded problems, iterative refinement, cost scaling and no equilibration.

## Differences from PIQP

- As in `piqp_sparse`, the settings are constants of the generated code and the timings are not
  reported.
- Success of the factorization is Eigen's test, every pivot positive, read from the diagonal of `L`.
  `scaly.linalg.cholesky`'s own status also refuses a pivot that is tiny beside its diagonal entry.
- `Psi` is assembled whole, as a decision for now, where PIQP fills only its lower triangle. See
  below.

## No tables of the problem's size

`P`'s upper triangle, which `make_data` keeps, and its strict part, which `eval_P_x` reads, are
taken by a loop over the rows that compares column numbers with the row's. A mask of `n x n`
constants would be folded into a table of that size in the generated C, one copy per use, which at
`n = 604` made the C 9 MB. `eval_P_x` is one function of the generated C, called from every place.

## `Psi` is assembled whole

`KKT.assemble` computes every entry of `Psi`, and `KKT.init_AtA` every entry of `A^T A`, although
the Cholesky factorization reads only the lower triangle. PIQP computes only that triangle:
`kkt_mat.triangularView<Lower>() += GT * W_delta_inv_G` is a triangular product in Eigen, and so is
`AT_A`. The results are the same, and the work is not: the product `G^T diag(z_reg)^-1 G`, which
runs at every factorization, costs about twice PIQP's multiply-adds, and `A^T A`, once per setup,
too.

Masking the whole matrix to its lower triangle with `sc.where` does not recover the difference. The
generated C still runs the full product, then selects entries from it. A saving needs a product
that computes only the lower entries, such as `sc.matmul(..., sampled=...)` over the lower
triangle's pattern, scattered into the dense matrix, or a loop over the columns. That is left for
later, and the timings of this solver against PIQP's dense one should be read with it in mind.
