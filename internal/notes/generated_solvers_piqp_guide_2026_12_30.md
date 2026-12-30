# From `examples/piqp_scaly` to `qp_ipm`: a guide for Gonçalo

30 December 2026. This branch, `ted/generated-solvers`, moves your PIQP port from `examples/piqp_scaly` into the
`scaly.solvers` package as `qp_ipm`, and shares its linear algebra with two nonlinear solvers. It is a prototype to
discuss, not a pull request ready to merge. This guide shows what changed in your code, what did not, and
[where we need your opinion](#questions-for-you).

The reasons behind the design are in the [design note](generated_solvers_design_2026_12_28.md). The additions to
Scaly's core API are listed in the [API note](generated_solvers_api_additions_2026_12_29.md). "Before" links point to
your code on `main`, and "after" links to this branch.

## Try it

```bash
uv run examples/piqp_scaly/dense_example.py
uv run pytest -n=auto tests/solvers/test_qp_ipm.py tests/integration/test_piqp_{dense,sparse,multistage}.py
```

The usual interface stays the same, and the solver is chosen by name:

```python
  solver = sc.solver(small_qp, "qp_ipm", options={"linear_solver": "dense"})
```

`linear_solver` is `"dense"`, `"sparse"`, `"multistage"`, `"multistage_sparse_data"` or `"auto"`.

## Where your code went

| In `examples/piqp_scaly` | Now in `src/scaly/solvers/generated` |
|---|---|
| `solver.py` | [`qp_ipm/iteration.py`](../../src/scaly/solvers/generated/qp_ipm/iteration.py) |
| `setup.py`, `update.py`, `build.py` | [`qp_ipm/update.py`](../../src/scaly/solvers/generated/qp_ipm/update.py), and [`qp_ipm/__init__.py`](../../src/scaly/solvers/generated/qp_ipm/__init__.py) for `sc.solver` |
| `settings.py`, `variables.py`, `results.py` | [`qp_ipm/types.py`](../../src/scaly/solvers/generated/qp_ipm/types.py) |
| `data.py`, `backend.py` | [`qp_ipm/data.py`](../../src/scaly/solvers/generated/qp_ipm/data.py) |
| `kkt_system.py` | [`qp_ipm/kkt_system.py`](../../src/scaly/solvers/generated/qp_ipm/kkt_system.py) |
| `preconditioner.py` and one per backend | [`qp_ipm/preconditioner.py`](../../src/scaly/solvers/generated/qp_ipm/preconditioner.py) |
| `kkt.py`, `dense/kkt.py`, `sparse/kkt.py` | [`kkt/__init__.py`](../../src/scaly/solvers/generated/kkt/__init__.py), [`kkt/dense.py`](../../src/scaly/solvers/generated/kkt/dense.py), [`kkt/sparse.py`](../../src/scaly/solvers/generated/kkt/sparse.py) |
| `multistage/kkt.py`, `multistage/stage_kernels.py` | [`kkt/block.py`](../../src/scaly/solvers/generated/kkt/block.py), [`kkt/stage_kernels.py`](../../src/scaly/solvers/generated/kkt/stage_kernels.py) |
| `multistage/multistage_kkt.py` (stage detection) | [`kkt/arrow.py`](../../src/scaly/solvers/generated/kkt/arrow.py) |
| `multistage/block_structure.py`, `periodic.py`, `utils.py` | [`kkt/block_structure.py`](../../src/scaly/solvers/generated/kkt/block_structure.py), [`kkt/periodic.py`](../../src/scaly/solvers/generated/kkt/periodic.py), [`kkt/block_utils.py`](../../src/scaly/solvers/generated/kkt/block_utils.py) |

The example directory keeps its README, a [small dense example](../../examples/piqp_scaly/dense_example.py),
`reference.py` and `benchmark_problems.py`.

## What did not change

- The algorithm is still PIQP 0.7.0, with its Ruiz equilibration, its three ways of solving the Karush-Kuhn-Tucker (KKT)
  system (dense, sparse, multistage), your stage detection and your sharing of kernels between stages.
- The tests still require the same iteration count as PIQP, including after updates of the data.
- Both multistage variants are there, with dense and with sparse stage data.

There is one deliberate difference from PIQP. A cost whose entries are all below `1e-3` is scaled up internally
([`tiny_cost_threshold`](../../src/scaly/solvers/generated/qp_ipm/types.py#L127)). Setting it to `0.0` turns this off.

## What reads differently

The code is simpler in places, but not shorter overall. Without comments and docstrings it grew from about 3,840 to
4,650 lines, because it also handles `sc.problem`, updates of one part of the data, bounds switched off at run time and
the layouts of the C structs. Many of your explanations were lost in the move, such as the
[overview of the stage kernels](https://github.com/PREDICT-EPFL/scaly/blob/3463e601fc6ff464c52f3ed637d9f3da96421b54/examples/piqp_scaly/multistage/stage_kernels.py#L1). They are worth restoring.

### Sparse factorization

`sc.linalg.analyze` does the symbolic work once and then takes care of the reordering.

Before, in [`sparse/kkt.py`](https://github.com/PREDICT-EPFL/scaly/blob/3463e601fc6ff464c52f3ed637d9f3da96421b54/examples/piqp_scaly/sparse/kkt.py#L215), with a hand-written `solve_ldlt_in_place`:

```python
    self.rhs_perm = sc.gather(self.rhs, index(self.ldlt.perm))

    self.rhs_perm = self.solve_ldlt_in_place(self.rhs_perm)

    # we reuse the memory of rhs for the solution
    self.rhs = sc.gather(self.rhs_perm, index(self.ldlt.iperm))
```

After, in [`kkt/sparse.py`](../../src/scaly/solvers/generated/kkt/sparse.py#L68), at setup and then at each factorization. The solve is
`self.fac.solve(factors.LT, factors.D, rhs)`.

```python
    self.fac = linalg.analyze(self.KKT_pattern, assume="sym", ordering=self.ordering)
```

```python
    LT, D, status = self.fac.factor(pack(vals, self.KKT_pattern))
```

### Triangles of sparse matrices

`sc.triu` and `sc.tril` keep the sparsity pattern.

Before, in [`sparse/kkt.py`](https://github.com/PREDICT-EPFL/scaly/blob/3463e601fc6ff464c52f3ed637d9f3da96421b54/examples/piqp_scaly/sparse/kkt.py#L255):

```python
    P_pattern = pattern_of(data.P_utri)
    rows, cols = np.asarray(P_pattern.rows), np.asarray(P_pattern.cols)
    strict = np.flatnonzero(rows < cols)
    pattern, _ = sc.SparsityPattern(P_pattern.shape, rows=tuple(rows[strict].tolist()), cols=tuple(cols[strict].tolist())).canonicalize()
    self.P_strict_utri = sc.pack(sc.gather(data.P_utri.values(), index(strict)), pattern)
```

After, in [`kkt/sparse.py`](../../src/scaly/solvers/generated/kkt/sparse.py#L97):

```python
    return (triu(P_utri, 1),)
```

### Updates of the iterates

The state is now made of `NamedTuple` records, and `sc.tree_map` applies one formula to the four kinds of bounds.

Before, in [`solver.py`](https://github.com/PREDICT-EPFL/scaly/blob/3463e601fc6ff464c52f3ed637d9f3da96421b54/examples/piqp_scaly/solver.py#L550), followed by the same four lines for `s`:

```python
    result.z_l = result.z_l + info.dual_step * step.z_l
    result.z_u = result.z_u + info.dual_step * step.z_u
    result.z_bl = set_head(result.z_bl, result.z_bl[:n_x_l] + info.dual_step * step.z_bl[:n_x_l], n_x_l)
    result.z_bu = set_head(result.z_bu, result.z_bu[:n_x_u] + info.dual_step * step.z_bu[:n_x_u], n_x_u)
```

After, in [`qp_ipm/iteration.py`](../../src/scaly/solvers/generated/qp_ipm/iteration.py#L353):

```python
      .with_z(tree_map(lambda z, dz: z + d_step * dz, v.z_sides, step.z_sides))
      .with_s(tree_map(lambda s, ds: s + p_step * ds, v.s_sides, step.s_sides))
```

### Procedures shared in the generated C

A decorated method replaces `Outlined`, `with_values` and the lists of field names. `outline=True` keeps the Function as
one C procedure that every call uses.

Before, in [`multistage/kkt.py`](https://github.com/PREDICT-EPFL/scaly/blob/3463e601fc6ff464c52f3ed637d9f3da96421b54/examples/piqp_scaly/multistage/kkt.py#L584):

```python
    def body(kkt: MultistageKKT, v: dict[str, sc.Expr]) -> dict[str, sc.Expr]:
      x, y, z = kkt._solve(v["rhs_x"], v["rhs_y"], v["rhs_z"])
      return {"lhs_x": x, "lhs_y": y, "lhs_z": z, "work_z": kkt.work_z}

    out = self._outlined("kkt_solve", self.solve_fields, body, rhs_x=rhs_x, rhs_y=rhs_y, rhs_z=rhs_z)
```

After, in [`kkt/block.py`](../../src/scaly/solvers/generated/kkt/block.py#L194):

```python
  @function("kkt_solve", symbolic_only=True, outline=True)
  def _solve_fn(
    self, AT_flat: tuple[Expr, ...], GT_flat: tuple[Expr, ...], factors: BlockFactors, rhs_x: Expr, rhs_y: Expr, rhs_z: Expr
  ) -> tuple[Expr, Expr, Expr]:
```

### Bounds and derivatives

- **Bounds.** `build.py` decided which bounds are finite [from the example values](https://github.com/PREDICT-EPFL/scaly/blob/3463e601fc6ff464c52f3ed637d9f3da96421b54/examples/piqp_scaly/build.py#L125), so an update could
  not change it. [`bounds.py`](../../src/scaly/solvers/generated/bounds.py#L153) now drops a side only when it is provably infinite and masks the others
  at run time. A parameter can therefore switch a bound on or off. The builder that takes raw matrices,
  [`build_qp_solver`](../../src/scaly/solvers/generated/qp_ipm/update.py#L652), still reads the values.
- **Derivatives.** `sc.nondifferentiable` makes a derivative through a solve raise an error.

## What the solvers share

| Piece | `qp_ipm` | `nlp_sqp` (sequential quadratic programming) | `nlp_ipm` (nonlinear interior point) |
|---|---|---|---|
| Your block Cholesky, [`MultistageKKT`](../../src/scaly/solvers/generated/kkt/block.py#L125) | yes | through `qp_ipm` | [yes](../../src/scaly/solvers/generated/nlp_ipm/kkt.py#L307), the default for problems with stages |
| `SparseKKT`, `DenseKKT` | yes | through `qp_ipm` | no, it has its own |
| `sc.linalg.analyze` | yes | through `qp_ipm` | yes |
| `bounds.py`, `common.py` | yes | yes | yes |

Faster stage kernels ([#687](https://github.com/PREDICT-EPFL/scaly/issues/687), [#691](https://github.com/PREDICT-EPFL/scaly/pull/691)) or sparse stage blocks ([#538](https://github.com/PREDICT-EPFL/scaly/issues/538)) would therefore
serve all three solvers.

## Updating the data

Your [`update`](https://github.com/PREDICT-EPFL/scaly/blob/3463e601fc6ff464c52f3ed637d9f3da96421b54/examples/piqp_scaly/update.py#L17) takes and returns the whole state. Now the cost, the equalities, the inequalities and
the vectors [each have their own update](../../src/scaly/solvers/generated/qp_ipm/update.py#L227), which reads nothing else but the scaling.
[#769](https://github.com/PREDICT-EPFL/scaly/pull/769) exports them with `setup` and `solve` as one C header and source with compatible structs, as in this
[test](../../tests/solvers/test_qp_ipm.py#L275):

```c
  if (simple_qp_ipm_update_cost_grouped(&w2, &data.scaling, &data.cost, &ws.upd) != SCALY_SUCCESS) return 3;
```

- The cost, equality and inequality updates write into `data` directly. The vector update returns its own struct, whose
  fields the caller copies into `data`.
- **In Python**, [calling the solver](../../src/scaly/solvers/generated/qp_ipm/__init__.py#L300) finds what changed. As in PIQP, a changed matrix
  computes a new scaling unless `preconditioner_reuse_on_update` is set.
- **In C**, and with the explicit Python methods such as `update_cost`, the old scaling is always kept. The caller runs
  `setup` again to get a new one.

## Licences

- PIQP's BSD-2 notice is in [`THIRD_PARTY_LICENSES.md`](../../THIRD_PARTY_LICENSES.md) and ships with the package.
- The LGPL part of PIQP, Tim Davis's LDL, is not used. Scaly has its own sparse LDLᵀ factorization.

## Your issues and pull request

These are proposals. Nothing has been closed or changed.

| Proposal | Item | Why |
|---|---|---|
| Close when this lands | [#544](https://github.com/PREDICT-EPFL/scaly/issues/544) | `KKT[F]` is generic over its factor, and no `ty: ignore` is left |
| Fold into [#746](https://github.com/PREDICT-EPFL/scaly/issues/746) | [#205](https://github.com/PREDICT-EPFL/scaly/issues/205) | `qp_ipm` covers it. Still to show: solutions within 1e-8, and code size at horizons 10, 100 and 1000 |
| Rewrite, then fold into [#746](https://github.com/PREDICT-EPFL/scaly/issues/746) | [#206](https://github.com/PREDICT-EPFL/scaly/issues/206) | `nlp_sqp` solves its QPs with `qp_ipm`, not a Riccati step, and has no comparison with acados |
| Close, if you accept its gaps | [#518](https://github.com/PREDICT-EPFL/scaly/issues/518) | The measurements are posted. The real-time SQP and TinyMPC rows are missing and need another home |
| Agree on one rule | [#477](https://github.com/PREDICT-EPFL/scaly/issues/477) | See question 4 below |
| Move to `generated/kkt/` | [#691](https://github.com/PREDICT-EPFL/scaly/pull/691) with [#687](https://github.com/PREDICT-EPFL/scaly/issues/687), [#538](https://github.com/PREDICT-EPFL/scaly/issues/538), [#577](https://github.com/PREDICT-EPFL/scaly/issues/577) | This branch deletes the files they would change |
| Keep | [#692](https://github.com/PREDICT-EPFL/scaly/issues/692) | A fix in the compiler is unaffected. A fix in the solver would go in `kkt/block.py` |
| Keep | [#492](https://github.com/PREDICT-EPFL/scaly/issues/492), [#542](https://github.com/PREDICT-EPFL/scaly/issues/542), [#600](https://github.com/PREDICT-EPFL/scaly/issues/600) | Independent of this work |

## Questions for you

1. **How should we bring [#691](https://github.com/PREDICT-EPFL/scaly/pull/691) over?** It changes both `kkt.py` and `stage_kernels.py`. Either it lands on
   `main` first and is then ported here, or it is rebased onto `kkt/block.py` and `kkt/stage_kernels.py`. The kernel
   math is the same in both places.
2. **Should sparse stage data become the default for problems with stages?** `"auto"` still picks
   [dense data](../../src/scaly/solvers/generated/qp_ipm/__init__.py#L81). Your solver on `main`, measured on la015 for [#518](https://github.com/PREDICT-EPFL/scaly/issues/518), was faster
   with sparse data at equal iterations:

   | Problems | Time saved over dense data | Solve times, sparse / dense |
   |---|---|---|
   | Oscillating masses | 14–35%, median 21% | |
   | Fuller blocks | 0–14%, median 5% | |
   | Chain of masses, horizon 15 | 9% | 79 / 86.6 µs (PIQP's multistage solver: 212 µs) |
   | Chain of masses, horizon 40 | 8% | 207 / 224 µs (PIQP's multistage solver: 546 µs) |

3. **When should an update compute a new scaling?** Is it enough that a C caller runs `setup` again? Should Python keep
   both the automatic and the explicit updates?
4. **How should a Function refuse derivatives?** [#477](https://github.com/PREDICT-EPFL/scaly/issues/477) settled on no new name, a refusal per output and a
   `TypeError`. `sc.nondifferentiable` is a new name, covers a whole Function and raises `NotImplementedError`.
5. **Should we store `A` and `G` as well as their transposes?** The dense and sparse solvers still
   [multiply by the transpose](../../src/scaly/solvers/generated/kkt/__init__.py#L251). [#577](https://github.com/PREDICT-EPFL/scaly/issues/577) asks for the measurement, and the copies
   would fit in the equality and inequality updates.
6. **Is the scaling of tiny costs acceptable as a default**, although PIQP does not do it?
7. **Is `qp_ipm` a good name**, and where should PIQP be credited beyond the licence and the docstrings?
8. **Should other packages be able to register generated solvers**, or only Scaly itself?
9. **Which of your tests should run on every pull request**, given the
   [budget for generated solvers](../../docs/dev/contributing.md#tests-for-a-generated-solver)?

## Still missing before a merge

- **Timings on la015.** The numbers above are for your code on `main`. The design note requires `qp_ipm` to be no slower
  than `piqp_scaly`, and this has not been measured.
- **The slow and nightly tests.** On 30 December the default tests of `qp_ipm` and its comparison with PIQP passed on a
  Mac. The slow and nightly ones were not run.
- **The core API additions**, which land first as separate pull requests, in the
  [order given in the API note](generated_solvers_api_additions_2026_12_29.md#suggested-extraction-order-into-main).
