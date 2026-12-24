# What surprised me in the generated solver

Source: `shot/nipm_scaly.py`, an interior-point solver for the hovercraft's shot problem (247 variables, 147 equalities, 171 inequalities, 20 stages), written in Scaly and exported as one C function.
Compiler: `main` at 1d885998, `vector_width=1` unless stated. Times are from a Cortex-A55 at 1.416 GHz.
Each finding was checked against the titles of all open and closed issues, and by reading the nearest ones.

Reproductions: `uv run --project ../../.. repro/r.py`, output in `repro/out.txt`, C next to the script.

## Opened as issues

### 1. `.scalar()` does nothing to a sparse × sparse product, and does not say so ([#694](https://github.com/PREDICT-EPFL/scaly/issues/694))

In `A.T @ (P @ A)` with a dense 7×7 `P` and 17 entries in the 7×12 `A`, `P @ A` has a sparse type, so the outer product is sparse × sparse. It stays a loop over index tables with a 64-bit division and modulo per entry, even with `.scalar()`:

| Case (`repro/r.py`) | loops | modulo | tables |
|---|---:|---:|---:|
| `A.T @ (P @ A)` | 7 | 7 | 7 |
| the same with `.scalar()` | 5 | 5 | 5 |
| `A.T @ (P @ A).to_dense()` | 6 | 2 | 10 |
| the same with `.scalar()` | 0 | 0 | 0 |
| in a `scan` body, sparse, `.scalar()` | 11 | 8 | 6 |
| in a `scan` body, `.to_dense()`, no hint needed | 5 | 2 | 1 |

Cost here: adding `.to_dense()` to the intermediate products of the stage factorization took the whole solver from 0.557 to 0.421 ms per iteration with clang, and from 0.59 to 0.407 with GCC. It was the largest single gain, and nothing pointed to it except reading the C.

Cause: `_gustavson` (`src/scaly/passes/range/contract.py`) emits a `SPARSE_CONTRACT` with three stores. The evaluator in `scalarize.py` handles only those with one store, raises `_Dynamic` for the rest, and the caller drops the exception. The docstring of `Expr.scalar` promises that the hint "overrides the automatic size limits".

Two separate fixes: expand a small static sparse × sparse product, and report a hint that could not be followed.

Nearest issues, none of which covers it:
- [#538](https://github.com/PREDICT-EPFL/scaly/issues/538) wants straight-line stage blocks for the PIQP factorization.
- [#625](https://github.com/PREDICT-EPFL/scaly/issues/625) wants the PIQP stage products to skip zeros. Whoever solves it with sparse blocks will meet this.
- [#74](https://github.com/PREDICT-EPFL/scaly/issues/74) wants lowering hints kept. It could hold the second fix.
- [#47](https://github.com/PREDICT-EPFL/scaly/issues/47) (closed) added the product as a loop on purpose, for large patterns.

### 2. `.scalar()` on a value that is an input fails with a misleading error ([#695](https://github.com/PREDICT-EPFL/scaly/issues/695))

`return x.scalar(), 2.0 * x` raises `ValueError: function 'f' has undeclared symbolic inputs: ['x']`, although `x` is declared. The hint makes a new input node that no longer matches the declared one. The same happens in a scan body that passes a slice through. It should be ignored, or named in the error.

### 3. A dense carry that comes back sparse gives an internal error ([#696](https://github.com/PREDICT-EPFL/scaly/issues/696))

If a scan body returns its dense carry as a sparse value that happens to store all 49 entries, the user sees `VerifyError: verify_expr: node %… op=loop failed rule 'loop-attrs': LOOP carry 0 must keep its type: … nnz=49 pattern=…`. This is easy to hit, since any product with a sparse factor has a sparse type. `scan` could check it when it binds the body, name the carry and suggest `.to_dense()`. [#620](https://github.com/PREDICT-EPFL/scaly/issues/620) (closed) and [#412](https://github.com/PREDICT-EPFL/scaly/issues/412) (closed) cover other cases of sparse carries.

### 4. Selects and loops that do nothing are printed ([#697](https://github.com/PREDICT-EPFL/scaly/issues/697))

In the final C: 7 comparisons of a variable with itself, `((r_4 == r_4) ? in_ge[(r_4 + 4)] : 0.0)`; 8 repeated selects, `(v80 ? (v80 ? (v80 ? s0[v79] : 0.0) : 0.0) : 0.0)`; and 40 loops of one step, `for (r = 0; r < 1; ++r)`. The one-step loop is reproduced by `B[:, 0:1] @ a[None, :]` (case 4b). I did not find a small reproduction of the other two. The C compiler should remove most of them, so the cost is mainly readability. I did not measure it. [#613](https://github.com/PREDICT-EPFL/scaly/issues/613) covers the support masks, but not the self-comparisons or the one-step loops.

## Already covered

| Finding | Issue |
|---|---|
| Masks looked up in a table for each entry in loops that were not expanded | [#613](https://github.com/PREDICT-EPFL/scaly/issues/613) |
| Slices joined with `concat` or `stack` become chains of selects on the index | [#692](https://github.com/PREDICT-EPFL/scaly/issues/692), for the PIQP right-hand side |
| The workspace of 250 KB, on a core with 32 KB of L1 and 512 KB of L2 | [#689](https://github.com/PREDICT-EPFL/scaly/issues/689) |
| Elementwise work on long vectors executes many instructions | [#666](https://github.com/PREDICT-EPFL/scaly/issues/666) |
| Whether something is expanded depends on fixed budgets that a user cannot set | [#492](https://github.com/PREDICT-EPFL/scaly/issues/492) |

## Seen, but no issue suggested

- **Copies of procedures.** Each set of inputs known to be zero gives its own copy: 3 of `factor`, 5 of `substitute`, 4 of `add_jt`. This is what [#221](https://github.com/PREDICT-EPFL/scaly/issues/221) (closed) asked for and it saves work, but the copies add up to a large part of the 10,197 lines. It matters if code size does.
- **Two lanes bring little.** For the first version, `vector_width=2` gained 0 to 3% on the A55 and doubled the C (917 KB against 432 KB). I did not repeat this on the final version.
