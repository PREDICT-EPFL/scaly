# PIQP's multistage KKT system in Scaly

This example ports PIQP 0.7.0's `sparse_multistage` KKT solver, `sparse/multistage_kkt.hpp` and
`.tpp`, onto both `examples/piqp_sparse` and `examples/piqp_dense`. PIQP shares its data,
equilibration and iteration between its KKT solvers, and so do these examples: only the KKT
system is new. It factors the condensed matrix

```
Psi = P + diag(x_reg) + A^T A / delta + G^T diag(z_reg)^-1 G
```

in the given order of the variables, by stages. The analysis of its structure and the factorization
are the same for both solvers; only the way `Psi` is read into blocks differs.

| Module | What it holds | Depends on the solver? |
|---|---|---|
| `multistage_kkt.py` | `MultistageKKT`: the arrow, the blocks, the symbolic pattern of `L`, `stage_changes`, `stage_kernels` | no: it reads the pattern of `Psi` |
| `stages.py` | `StageLayout`, the kernels, `factor` and `solve` on stacked `Blocks` | no |
| `backends.py` | `SparseMultistageKKT`, `DenseMultistageKKT`, the two solvers and `build_solver` | yes: how `Psi` becomes `Blocks` |

## The arrow structure

For a problem written stage after stage, `Psi` is block tridiagonal, and the variables coupled to
every stage, such as parameters shared by all stages, form a dense border at the end:

```
[D_1                                  ]
[B_1 D_2                              ]
[    B_2 D_3                          ]
[            ...                      ]
[                      B_N-2 D_N-1    ]
[E_1 E_2 E_3 ... E_N-3 E_N-2 E_N-1 D_N]
```

`extract_arrow_structure` finds the blocks from the pattern of `Psi` alone, as PIQP's constructor
does, deciding for each entry whether to grow the current block or to widen the arrow by comparing
the flops of the two factorizations. A Cholesky factor of `Psi` in this order keeps the structure:
its fill stays inside the blocks.

```python
from piqp_multistage import MultistageKKT

kkt = MultistageKKT.from_matrices(P, A, G)   # sparse matrices, or dense arrays read for their nonzero entries
kkt = MultistageKKT.of_structure(structure)  # or piqp_sparse's Structure
kkt.block_info      # PIQP's block_info: (start, diag_size, off_diag_size) per block, the arrow's corner last
kkt.blocks          # the D_i, B_i and E_i blocks of PIQP's BlockKKT, as row and column ranges
```

Sparse matrices and the nonzero entries of the same matrices dense give one pattern of `Psi`, and
so the same analysis. A dense matrix may later hold a nonzero where it held a zero; the blocks would
then need to be found again, where a sparse pattern is fixed.

### The flop model

The flop counts that place the arrow are a `BlockCost`, and they depend on how the blocks are
factored, not on which solver assembles `Psi`. `DENSE_BLOCKS`, PIQP's counts, is for kernels that
compute every entry of a block, as BLASFEO's and `stages.py`'s do; both solvers factor with those
kernels and use it. Kernels that computed only a block's pattern would need counts over the pattern,
and in the given order those come out the same whichever way an entry goes, so the arrow would have
to be chosen by another rule. PIQP's keeps the stages apart from the shared variables, which is what
leaves stages to loop over.

## Stages with the same pattern

A loop over the stages runs one body for many stages, so the blocks of `L` must have the same
pattern from stage to stage. `stage_changes` compares each stage's `D_i`, `B_i` and `E_i` in `L` with
the previous stage's, by shape and by the entries stored, using the symbolic pattern of `L`:

```python
kkt.changed_stages()   # (5,): stage 5 differs from stage 4
kkt.stage_changes()    # StageChange(stage, kind, shape, previous_shape, added, removed) per block that differs
```

`stage_changes` flags every difference, and some of them only need zeros: a stage whose block
pattern is another stage's with entries left out can run that stage's kernel and pass zeros for
the rest. `stage_kernels` finds the fewest such kernels for each kind of block and the runs of
consecutive stages that share all three, which is what one loop over the stages can compute:

```python
kernels = kkt.stage_kernels()
kernels.B        # (BlockKernel(kind="B", shape=(5, 5), entries=..., stages=(0, ..., 12), padded={0: ((4, 0), ...)}),)
kernels.runs     # (StageRun(first=0, last=12, D=0, B=0, E=0), StageRun(first=13, last=13, D=1, B=None, E=1))
```

`D_i` and `E_i` fit only a kernel of their shape: a diagonal block padded with rows would have
zero pivots. `B_i` may gain rows, which are rows of the next block that hold zeros in `Psi`, as the
first stage of the chain-mass problem does. A kernel's pattern is always some stage's own, so it
never computes more than the largest stage it serves; patterns that do not contain each other, as
random stages give, keep separate kernels. With several scenarios, the runs repeat scenario after
scenario with the same kernels.

Any factor can replace the symbolic pattern, a dense one included, which counts its nonzero
entries: `kkt.changed_stages(L)`. `piqp_dense`'s factor of `Psi` is nonzero exactly on the symbolic
pattern, so it gives the same changes.

## Factoring by stages

`stages.py` factors `Psi` by stages, PIQP's block-tridiagonal-arrow Cholesky factorization, with
one kernel per kind of block, each a function of the generated C:

| Block | Factorization | Forward substitution | Backward substitution |
|---|---|---|---|
| `D_i` | `factor_D`: `L_i = chol(D_i - C_{i-1} C_{i-1}^T)` | `forward_D` | `backward_D` |
| `B_i` | `factor_B`: `C_i = B_i L_i^{-T}` | `forward_B` | `backward_B` |
| `E_i` | `factor_E`: `F_i = (E_i - F_{i-1} C_{i-1}^T) L_i^{-T}` | `forward_E` | `backward_E` |
| corner | `factor_corner`: `chol(D_N - sum F_i F_i^T)` | `forward_D` | `backward_D` |

The regular stages run in one `sc.scan` that calls the kernels, so the C has one loop whose bound
is the number of stages, at every horizon. The last stage, larger by the terminal state, calls
`factor_D` and `factor_E` at its own size, which generates their second copy. A stage that couples
to fewer rows of the next one, such as the first stage of the chain-mass problem, holds zeros in
the missing rows, so all regular stages share one `factor_B`.

`backends.py` gives each solver this factorization. `piqp_dense` reads its whole `Psi` stage by
stage, at an offset from tables of one block's size. `piqp_sparse` never forms `Psi` or `A^T A`: it
adds each stored value of `P`, each `x_reg`, and each product `A[k, i] A[k, j]` of two entries of
one row (`G`'s, weighted, in the same way) at its place among the blocks, rows in PIQP's order.

Every loop over stored entries, those and `piqp_sparse`'s own products with `P`, `A` and `G`, its
equilibration and `P`'s diagonal, goes through `piqp_sparse.entries.Entries`. The multistage
solver passes `periodic.Periodic`, which finds the stretch of each loop's index tables that repeats
stage after stage, shifted, and runs it as a `sc.scan` over one stage's tables. Only the first and
last stages keep tables of their own, so the generated C has as many table entries at every
horizon and loops more often as it grows.

```python
from piqp_multistage.backends import DenseMultistageSolver, SparseMultistageSolver, build_solver

solver = SparseMultistageSolver(Settings())      # piqp_sparse.SparseSolver, factoring by stages
solver = DenseMultistageSolver(Settings())       # piqp_dense.DenseSolver, factoring by stages
solver.setup(P, c, A, b, G, h_l, h_u, x_l, x_u)  # each solver's matrices; the layout comes from their pattern
setup, solve, update = build_solver(P, A, G, Settings(), backend="sparse")   # or "dense": the Functions for scaly.codegen.write_module
```

The layout it takes is a run of stages of one size, one last stage and an arrow (`StageLayout`).
Others raise `ValueError`, among them the scenario problem with more than one scenario, whose
every scenario ends with its own last stage. `examples/case_studies/chain_mass_scenario` runs it
with either solver.

To draw the structure on `Psi`, on its factor, and the entries of the factor that change from one stage to the next, for every problem the port was compared on (PIQP's `tests/data` is optional):

```bash
uv run examples/piqp_multistage/plot_arrow_structure.py out_dir [piqp/tests/data]
```

## Where PIQP's code went

| PIQP 0.7.0 | Here | What it holds |
|---|---|---|
| `sparse/blocksparse/block_info.hpp` | `multistage_kkt.py` | `BlockInfo` |
| `sparse/multistage_kkt.hpp`, `.tpp` | `multistage_kkt.py`, `stages.py`, `backends.py`, `periodic.py` | `extract_arrow_structure` and its `flops_*` counts, the blocks of `BlockKKT` and their assembly, `factor_kkt` and `solve` |
| everything else | `examples/piqp_sparse`, `examples/piqp_dense` | the data, the assembly of `Psi`, the equilibration and the iteration |

`tests/integration/test_piqp_multistage.py` checks `block_info` against PIQP's on generated
problems, the stage comparison and the kernels on problems with equal and with random stage
patterns, that both solvers find the same structure, and, with each solver, the factorization by
stages against NumPy, the solves against PIQP's own solver of that kind, and that the generated C
has the same kernels at two horizons.

## Not yet

PIQP's factorization over the blocks uses BLASFEO's register-blocked kernels; these are Scaly's
dense loops, and no timing compares them. Only the layout of one run of stages and one last stage
is taken.
