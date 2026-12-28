# PIQP's interior-point method in Scaly

This example writes PIQP 0.7.0's proximal interior-point method in Scaly and generates it as C. It
solves

```
minimize    1/2 x^T P x + c^T x
subject to  A x = b,  h_l <= G x <= h_u,  x_l <= x <= x_u
```

with one of four backends:

- `SPARSE`, PIQP's `SparseSolver` with the KKT solver `sparse_ldlt_cond`: `P`, `A` and `G` are sparse,
  and one solver is generated per sparsity pattern.
- `DENSE`, PIQP's `DenseSolver` with the KKT solver `dense_cholesky`: the matrices are dense, and one
  solver is generated per problem size.
- `MULTISTAGE_DENSE_BLOCKS`, from `piqp_scaly.multistage`, PIQP's `SparseSolver` with the KKT solver
  `sparse_multistage`: the data are sparse as for `SPARSE`, and the KKT solver factors by stages. It
  stores only the blocks of each stage, and each of them dense, zeros included.

`MULTISTAGE_DENSE_BLOCKS_SPARSE_DATA`, also from `piqp_scaly.multistage`, is `MULTISTAGE_DENSE_BLOCKS`
whose blocks of the problem data store only their entries, so that the products with `P`, `A` and
`G` skip the zeros inside the blocks. Its factor is the same, in dense blocks.

All four eliminate every constraint and factor one positive definite matrix over the variables,

```
Psi = P + diag(x_reg) + A^T A / delta + G^T diag(z_reg)^-1 G
```

with an LDLt factorization (sparse), a Cholesky factorization (dense), or a block Cholesky
factorization of its block-tridiagonal and arrow structure (multistage). On the problems the
comparisons run, each backend ends with its PIQP mode's status after the same number of
iterations, with the same solution.

## Using it

`setup`, `solve` and `update` are PIQP's `setup_impl`, `solve_impl` and `update_impl`, written on
Scaly values. They run while a Scaly Function is traced, so they become the generated code:

```python
import numpy as np
import scaly as sc

from piqp_scaly import SPARSE, Settings, setup, solve, update

settings = Settings()

@sc.function
def my_qp(P_values: sc.VectorXd, c: sc.VectorXd, A_values: sc.VectorXd, b: sc.VectorXd, G_values: sc.VectorXd):
  problem, result, solver_vars, preconditioner, kkt_system, kkt = setup(
    sc.pack(P_values, P_pattern), c, sc.pack(A_values, A_pattern), b, sc.pack(G_values, G_pattern), h_l, h_u, x_l, x_u,
    h_l_idx=h_l_idx, h_u_idx=h_u_idx, x_l_idx=x_l_idx, x_u_idx=x_u_idx,
    settings=settings, backend=SPARSE,
  )
  status = solve(problem, result, solver_vars, preconditioner, kkt_system, kkt, settings)
  return status, result.x, result.info.iter
```

| Call | Takes | Returns |
|---|---|---|
| `setup` | `P` (n × n), `c` (n), and optionally `A` (p × n), `b` (p), `G` (m × n), `h_l`, `h_u` (m), `x_l`, `x_u` (n); the finite entries of each bound; `settings` and `backend` | the solver's objects: `Problem`, `Result`, `SolverVars`, `RuizEquilibration`, `KKTSystem`, `KKT` |
| `solve` | those objects and `settings` | PIQP's `Status`, as an int32 value; `result` holds the solution and `result.info` PIQP's `Info` without its timings |
| `update` | the objects, any of the nine inputs by keyword, and `settings` | a bool value, false when the update is invalid (see below) |

`P`, `A` and `G` are sparse Scaly values for `SPARSE` and dense ones for `DENSE`. Only the upper
triangle of `P` is read. The settings are constants of the generated code, so changing one
generates another solver.

### Which bounds are finite is fixed

`h_l_idx`, `h_u_idx`, `x_l_idx` and `x_u_idx` list the finite entries of each bound, and are chosen
when the solver is generated: a bound given without its list is finite everywhere. Only the
values at those entries are read when the code runs. A row of `G` with neither bound finite is set
to zero, as in PIQP.

The solver stores one entry per finite bound, for the bound itself and for its dual, its slack and
their steps, so a one-sided problem `G x <= h_u` has no vectors for the missing side. The solution
has PIQP's sizes again, with dual 0 and slack `1e30` where the bound is infinite. The exception is
an inequality side with no finite bound at all: without `h_l`, `z_l` and `s_l` have shape `(0,)`.
A row whose `h_u` is infinite too changes that: `setup` gives it the bounds -1 and 1, as PIQP does,
so both sides have a finite bound and `z_l` and `s_l` have `m` entries.

An update cannot change which bounds are finite:

- a different list of finite entries raises `ValueError` while the solver is generated;
- the bool `update` returns is false when, at run time, a bound that `setup` made finite is beyond
  `1e30` in magnitude, or one it made infinite is not. The update is then invalid, and a new solver
  must be generated for the new bounds.

A sparse update must also keep the patterns of `P`, `A` and `G`, or it raises `ValueError` ("P
nonzeros mismatch"). A dense update may change any entry. A new matrix runs the equilibration
again, unless `preconditioner_reuse_on_update`; new vectors reuse the scaling.

## Generating setup, solve and update

`build_solver` generates the three calls as separate Functions, each its own C entry point. It
reads only the problem's structure: the shapes, the patterns of `P` (its upper triangle), `A` and
`G` for `SPARSE`, and which entries of each bound are finite. A bound left out is absent.

```python
from piqp_scaly import SPARSE, Settings, build_solver

solver = build_solver(P, A, G, h_l, h_u, x_l, x_u, settings=Settings(), backend=SPARSE, name="my_qp")

state = solver.setup(solver.values(P=P, c=c, A=A, b=b, G=G, h_l=h_l, h_u=h_u, x_l=x_l, x_u=x_u))
status, solution, info = solver.solve(state)
error, state = solver.update(state, solver.values(solver.update_inputs, P=P2, c=c2, ...))

write_module([solver.setup, solver.solve, solver.update], out_dir, name="my_qp")  # my_qp.c and my_qp.h
```

The generated code keeps nothing between calls, so the caller holds the solver's state, as a C
caller holds PIQP's workspace struct:

| Function | Takes | Returns |
|---|---|---|
| `{name}_setup` | the problem's inputs, `solver.inputs` | the state |
| `{name}_solve` | the state | a `ScalySolveStatus` code (int32), the solution (`SOLUTION_FIELDS`) and PIQP's `Info` without its timings (`INFO_FIELDS`) |
| `{name}_update` | the state, then the inputs it replaces, `solver.update_inputs` | an error code, `ERROR` when the new bounds are not finite where setup's were and `OK` otherwise, and the new state |

The state is what the iterations only read: the scaled data, the scaling, the diagonal of `P` and
the KKT solver's `param_fields`, which `params_fields` in `solver.py` lists, plus the cost scaling `c`,
which `update` reuses. `solve` and `update` rebuild the solver's objects from it. An
inequality side with no finite bound, `h_l` or `h_u`, is not part of it.

A matrix is passed as the backend stores it: for `SPARSE` its stored values row by row, on the
pattern the solver was built for; for `DENSE` the whole matrix, row-major. `solver.values` does
this from SciPy and NumPy data.

`update_parts` names the parts `update` replaces, all nine by default. Which parts an update
gives decides whether it runs the equilibration again, as in PIQP, so each choice is its own
generated `update`: with `update_parts=("c", "b", "h_l", "h_u")` it takes only those vectors and
reuses the scaling.

## How the code is laid out

PIQP shares `solver.tpp` and `kkt_system.tpp` between its modes. Its modes differ only in how the
matrices are stored, scaled and factorized. This example does the same: the package level holds
everything the solver always needs, and `sparse/`, `dense/` and `multistage/` add the backend's
methods to its parent classes.

```
piqp_scaly/
  __init__.py        build_solver, setup, solve, update, Settings, Status, Info, Result, SPARSE, DENSE
  settings.py        Settings
  results.py         Status, Info, Result
  variables.py       BasicVariables, Variables
  utils.py           PIQP's infinity, C++-style extrema, norms, transpose, and named values for loops and branches
  data.py            Problem (parent), SolverVars
  preconditioner.py  RuizEquilibration (parent): the whole equilibration and every unscale_*
  kkt.py             KKT (parent): the KKT solver's interface; KKTUpdateOptions
  kkt_system.py      KKTSystem: x_reg and z_reg, iterative refinement, recovery of the eliminated duals
  solver.py          solve: the iteration, the factorization loop, the residuals and the certificates
  setup.py           setup
  update.py          update
  build.py           build_solver: setup, solve and update as three generated Functions
  backend.py         Backend: the three classes setup builds the solver from
  reference.py       PIQP itself, for comparison: solve (sparse interface) and solve_dense
  benchmark_problems.py  multistage QPs (mpc_qp, banded_qp, oscillating_masses) for the tests and checks
  sparse/            SPARSE: SparseProblem, SparseRuizEquilibration, SparseKKT
  dense/             DENSE: DenseProblem, DenseRuizEquilibration, DenseKKT
  multistage/        MULTISTAGE_DENSE_BLOCKS: MultistageProblem, MultistageRuizEquilibration, MultistageKKT
                     MULTISTAGE_DENSE_BLOCKS_SPARSE_DATA: the same, with SparseDataMultistageKKT
    multistage_kkt.py    extract_arrow_structure: the stage blocks, from the pattern of Psi
    block_structure.py   the block containers (BlockKKT, BlockMat, BlockVec) and the segments of stages
    stage_kernels.py     StageKernels: the kernels of the factorization and solves, and the stages each covers
    kkt.py               MultistageKKT: the blocks, their factorization by stages, the solve and products
    data.py, preconditioner.py  the sparse data and equilibration, their loops over entries by stages
    periodic.py          EntryLoop: a loop over stored entries run by stages, with one stage's tables
```

A `Backend` names three subclasses, and `setup(..., backend=...)` builds the solver from them.
`solve` and `update` only use the objects `setup` returned, so they need no backend argument.

| Parent class | What a backend supplies | Sparse | Dense |
|---|---|---|---|
| `Problem` | `zero_matrix`, `upper_triangular`, `transpose`, `same_structure`, `set_G_row_zero`, `P_diagonal` | stored entries on a fixed pattern | whole arrays |
| `RuizEquilibration` | `kkt_column_max`, `P_column_max`, `scale_P`, `scale_matrix`, `scale_values` | over the stored entries, with rows and columns read from the pattern | over whole rows and columns |
| `KKT` | `__init__`, `update_scalings_and_factor`, `solve`, `eval_P_x`, `eval_A_xn_and_AT_xt`, `eval_G_xn_and_GT_xt`, `update_data`, and its field tables | the pattern and ordering of `Psi`, its symbolic and numeric LDLt factorization | `Psi`'s lower triangle and its Cholesky factorization |

`MULTISTAGE_DENSE_BLOCKS` computes what `SPARSE` does, as PIQP's `SparseSolver` does whatever its KKT
solver, with `MultistageKKT` as its KKT solver. Which blocks exist and where each stored entry goes
are found when the solver is generated, in three steps that `MultistageKKT.__init__` lays out:

1. the multistage structure: each stage's blocks `D_i` (`d x d`), `B_i` (`o x d`) and `E_i`
   (`a x d`), from the pattern of the condensed KKT matrix;
2. the stage kernels (`stage_kernels.py`): stages whose blocks have the same shapes, or fit the
   shapes of others once `B_i` is padded with zero rows, share one kernel, a factorization step
   and two substitution steps generated once. Each kernel lists the ranges of stages it covers,
   wherever they lie in the horizon, and each range is one `sc.scan` calling it once per stage on
   that stage's blocks. `print(kkt.stage_kernels)` shows them:

   ```text
   2 stage kernels for 14 stages:
     kernel 0: D 5x5, B 5x5, E 5x5, on stages 0-12
     kernel 1: D 9x9, B none, E 5x9, on stage 13
   ```

3. the storage: the factor by the kernels' ranges of stages, the other containers by segments
   within them, stages with the same blocks in every container, whose products run at once.

`MULTISTAGE_DENSE_BLOCKS_SPARSE_DATA` differs in the storage alone. Its KKT solver,
`SparseDataMultistageKKT`, stores each segment's blocks of `P`, `AT`, `GT`, `AtA` and `GtG` as a
sparse tensor whose pattern all its stages share, and the stages of a segment also have their
entries at the same places in these blocks. The pattern of `AtA` and `GtG` is that of the
products of the patterns, so a sum that meets a dense block still stores only those entries. A block
whose every entry is stored stays dense. The products read the stored entries only: on the
oscillating masses with 2 masses, a regular stage's `P` and `GT` blocks store 6 of their 36
entries. The factor, a dense block per stage, is filled from them.

The factorization, the solve and the products are each also one named Function that every call
site calls, as PIQP calls its KKT solver. A kernel with several ranges of stages is one C procedure
that each range's loop calls; a kernel with one range is expanded into its loop.

A multistage problem stores the same entries at every stage, shifted. `multistage/periodic.EntryLoop` runs a
loop over stored entries as a loop over the stages wherever its index tables repeat stage after
stage, reading one stage's tables: `MultistageProblem.transpose`, `MultistageRuizEquilibration` and
`MultistageKKT`'s block assembly use it. The tables of
the generated `solve` then keep their size as the horizon grows. Those of `setup` and `update` do
on the oscillating masses but not yet on the chain mass, where a short scatter of the Ruiz column
maxima between two loops over the stages still gets a table as long as the KKT matrix.

The loops of `solve` see only their arguments, so they pass the solver's state by name. A `KKT`
names its own fields in three tables, the only part of the backend the loops need to know:

| Table | What it lists | Sparse | Dense | Multistage |
|---|---|---|---|---|
| `factor_fields` | written by the factorization and read after it, carried by the loops | `m_delta`, `m_z_reg_inv`, `GT_W_delta_inv_G`, `LT`, `D`, `D_inv` | `m_delta`, `m_z_reg_inv`, `L` | `m_delta`, `m_z_reg_inv`, the factor's blocks |
| `solve_fields` | read by `solve` and the `eval_*` products, passed to the iterative refinement | `m_delta`, `m_z_reg_inv`, `LT`, `D_inv`, `P_strict_utri` | `m_delta`, `m_z_reg_inv`, `L` | those of `factor_fields`, and the blocks of `P`, `AT` and `GT` |
| `param_fields(data)` | set at setup or update, only read by the iteration | `AT_A`, `P_strict_utri` | `AT_A`, when there are equalities | the blocks of `P`, `AT`, `GT` and `AtA` |

A multistage block container is not one value, so each block that exists is its own field, named
`{container}_{kind}{segment}` (`kkt_fac_D0`, `AT_B1`, `kkt_fac_corner`); `MultistageKKT` routes those
names to its blocks.

A matrix with no columns, `AT` without equalities or `GT` without inequalities, is left out of the
loops in every backend.

## Where PIQP's code went

| PIQP 0.7.0 | Here |
|---|---|
| `settings.hpp`, `results.hpp`, `variables.hpp` | `settings.py`, `results.py`, `variables.py` |
| `sparse/data.hpp`, `dense/data.hpp` | `data.py`, with `sparse/data.py` and `dense/data.py` |
| `sparse/preconditioner.tpp`, `dense/preconditioner.tpp` | `preconditioner.py`, with `sparse/preconditioner.py` and `dense/preconditioner.py` |
| `kkt_solver_base.hpp`, `kkt_fwd.hpp` | `kkt.py` |
| `sparse/kkt.tpp`, `kkt_all_eliminated.hpp`, `ordering.hpp`, `ldlt.hpp` | `sparse/kkt.py`, with `scaly.linalg.ldl` and `solve_triangular` |
| `dense/kkt.tpp` | `dense/kkt.py`, with `scaly.linalg.cholesky` and `solve_triangular` |
| `sparse/multistage_kkt.tpp`, `sparse/blocksparse/` | `multistage/`, with `scaly.linalg.cholesky` and `solve_triangular` for BLASFEO's kernels |
| `kkt_system.tpp` | `kkt_system.py` |
| `solver.tpp`: `setup_impl`, `solve_impl`, `update_impl` | `setup.py`, `solver.py`, `update.py` |

Everything that depends only on the patterns, the sizes and which bounds are finite runs in NumPy
when the solver is generated: the pattern of `Psi`, its fill-reducing ordering, the tables that
place each product of entries, and the indices of the finite bounds. The generated code computes
values only.

## Checking it against PIQP

`reference.py` calls the PIQP library vendored by the `scaly-piqp` plugin through its C interface:
`solve` with `kkt_solver = sparse_ldlt_cond`, the reference of `SPARSE`, `solve` with
`sparse_multistage`, the reference of `MULTISTAGE_DENSE_BLOCKS`, and `solve_dense` with
`dense_cholesky`, the reference of `DENSE`. The dense C interface takes its matrices row-major.

Some sparse problems are sensitive to rounding. Late in a solve, with `rho` and `delta` at
`1e-10`, `Psi` holds entries near `1e10` beside a diagonal of `1e-10`, and a direct solve with it
keeps few correct digits. Whether a step still makes progress then depends on the order of
elimination, so on such problems this solver and PIQP can take different numbers of iterations,
as PIQP's own KKT modes do with each other.

## Differences from PIQP

- The settings are constants of the generated code, and which bounds are finite is fixed with them.
- PIQP's timings are not reported.
- `scaly.linalg.ldl` and `cholesky` agree with PIQP's QDLDL, Eigen's `LLT` and BLASFEO to rounding,
  not bit for bit. Their status is stricter: a pivot no larger than machine epsilon times its
  diagonal entry fails too, where PIQP fails only on a zero pivot (sparse) or one that is not
  positive (dense and multistage).
- The multistage backend runs on one thread: PIQP's `num_threads` and OpenMP regions have no
  counterpart, and `A x` and `A^T y` are two block products where PIQP's single-thread path fuses
  them.
- PIQP stops refining a solution whose residual is not finite and then skips the recovery of the
  eliminated duals, a failure its caller ignores. This solver keeps the last finite solution and
  recovers the duals from it.
