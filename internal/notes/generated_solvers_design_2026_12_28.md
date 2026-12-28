# Solvers written in Scaly, under `scaly.solvers`

28 December 2026. A design note for [#746](https://github.com/PREDICT-EPFL/scaly/issues/746). It records what was
decided, what is still open, and the shape of one experiment that would build all of it. **The experiment has not
started, and no issue follows from this note yet.** It covers the quadratic (QP) and nonlinear (NLP) interior-point
methods, and says where the others fit.

It draws on two throwaway drafts of both solvers, on `examples/piqp_scaly`, and on the nonlinear solver of
[#698](https://github.com/PREDICT-EPFL/scaly/pull/698).

## Principles

1. **We do not design algorithms.** Each solver reproduces one that already works, and says so clearly. The QP method is
   PIQP's, the NLP method is Fatrop's, and the SQP method is laOPT's, as in `scaly-sqp`. Gaps with IPOPT are closed
   later, if robustness problems show up.
2. **Share as much as possible between solvers**: everything except the iteration itself.
3. **The user's side does not change.** The same `sc.problem`, `sc.DiscreteOCP` and `sc.solver` as today, with a new
   name to select: `qp_ipm`, `nlp_ipm`, and later `socp_ipm` and `nlp_sqp`. They live in the core package, since they
   have no native library to install.

## Decided

| Topic | Decision |
|---|---|
| Equal bounds | A row is an equality when its two sides are provably equal at generation. Sides that parameters make equal stay a two-sided inequality |
| Infinite bounds | Sides that are always infinite are dropped at generation. The others are masked at run time, so a parameter can switch a bound off |
| Settings | Tolerances and the iteration limit at run time, under a compiled cap. Everything else is fixed at generation |
| Derivatives through a solve | Refused at first, as the plugins do. A proper rule comes later |
| Fidelity | Same status and iteration count as PIQP and Fatrop on a fixed problem set, and the same solution to a tolerance. For Fatrop, the iteration count is back in question: see *Are the papers enough?* |
| Restoration | Part of the first NLP version |
| SQP | `nlp_sqp` is `scaly-sqp` rewritten in Scaly's control flow, with `qp_ipm` inside |
| `examples/piqp_scaly` | Its algorithm moves to `scaly.solvers`. At most a small dense example stays |

Never sample a bound at a few parameters to decide whether it is an equality. One draft did, and returned `OK` with a wrong
answer when a parameter opened the bound.

## Updating part of the data

An update must be efficient for vectors and for matrices, and for one part of the problem alone. The SQP method needs
the same operation at every iteration.

**Group the solver's data by part, and let each update return only its part.**

| Part | Holds | An update recomputes |
|---|---|---|
| `cost` | `P`, `c` | their scaled values |
| `eq` | `A`, `b` | their scaled values, and `A^T A` where the factorization uses it |
| `ineq` | `G`, both sides, the variables' bounds | their scaled values |
| `scaling` | PIQP's equilibration | nothing, except in `setup` |

With the scaling kept, the parts do not depend on each other, so updating several is one call for each. `setup` computes a new
scaling and all parts.

```c
qp_setup(&params, &data, &work);                               /* new scaling, every part */
qp_update_cost(&params, &data.scaling, &data.cost, &work);     /* writes data.cost only */
qp_update_eq(&params, &data.scaling, &data.eq, &work);
qp_solve(&data, &warm, &result, &work);
```

- **Nothing is copied.** An update never takes the old value of what it writes, so inputs and outputs do not overlap and
  the parts that stay are not touched.
- **No optional inputs are needed**, so this does not wait for [#534](https://github.com/PREDICT-EPFL/scaly/issues/534).
- **Finer subsets**, such as `c` alone, come from the same code. Inside Scaly the update is a Python function over
  expressions, `update(scaling, P=..., c=...)`, that takes any subset. The SQP loop calls it directly. For C, the
  generated entries are the three parts and one for all vectors, unless the caller asks for others.
- **PIQP rescales by default when a matrix changes.** Keeping the scaling is its `preconditioner_reuse_on_update`. A
  comparison with PIQP must set the same option on both sides.
- **In Python**, `sc.solver` knows which parameters each part depends on, so it can call the updates it needs.
  In C, the caller chooses them.

Open: when to rescale. A matrix that drifts far from the one `setup` saw makes the old scaling poor. The simplest rule is
that the caller runs `setup` again.

## Linear solvers

Both methods solve the same form of system, so they share one interface: build the matrix, factor it, solve for a right-hand
side, and say whether the factorization is usable.

```
[ H + D_x   A^T    G^T ]
[ A         -D_e   0   ]
[ G          0    -D_i ]
```

PIQP puts its proximal weight in `D_e` for every equality, the dynamics included. Fatrop leaves the dynamics exact.

| Solver | Structure | Status |
|---|---|---|
| Dense Cholesky | any small problem | in `piqp_scaly` |
| Sparse LDL^T | any pattern | in `piqp_scaly` |
| Block Cholesky | stages, global variables, any coupling of neighbouring stages | in `piqp_scaly` |
| Riccati | stages with explicit dynamics, and global variables only as extra states | in #698, for one problem |

The last two do work proportional to the horizon and to the cube of the stage size. The block Cholesky is the more general.

### Can PIQP's block Cholesky serve Fatrop's algorithm?

It looks promising. PIQP's matrix `H + A^T A / delta` is not Fatrop's, but it can be used to solve Fatrop's system by iterative
refinement, which Fatrop already runs after each solve. Fatrop also needs to know when the curvature is wrong, so that it can add
regularization, and here a failed Cholesky says so.

A small dense check in NumPy, on cart-pole matrices with 20 and 60 stages, 240 systems, half of them with the wrong curvature:

| `delta` | Curvature judged correctly | Residual below 1e-8 within 30 solves | Solves needed, median and largest |
|---|---:|---:|---:|
| 1e-8 | 240 of 240 | 120 of 120 | 2, 4 |
| 1e-6 | 240 of 240 | 120 of 120 | 3 to 4, 29 |
| 1e-4 | 239 of 240 | 72 of 119 | 7.5 to 13, 30 |

So a small `delta` is needed, and one or two extra solves for each factorization. **This does not show** what happens late in a
solve, where weights exceed the 1e4 tested here, nor with redundant or badly scaled constraints. One of the drafts used a weight
of 1e8 without refinement and failed when a terminal constraint was scaled by 1e5.

**Plan:** start both methods on the block Cholesky, and write the Riccati recursion second, as the reference for iteration
counts and as the faster choice if it proves to be one.

Stages come from `DiscreteOCP` for both methods. PIQP's detection of stages in a general sparse QP stays, since it exists.

## What the language is missing

Most of what the drafts wanted turns out not to be needed.

| Wish | Verdict |
|---|---|
| Records on exported Functions | **Not needed.** `sc.Tup` with names and `sc.CStruct` gives named C structs, and `Data(*tree)` gives names inside the body |
| Integers or `None` in records | **Not needed.** Sizes and tables are captured from Python, and an absent vector can have size zero |
| Optional inputs, default values | **Not needed** for these solvers. Updates by part replace the first, and the `Solver` object supplies settings |
| **Several Functions in one C module** | **Needed to ship**, not to start. See below |
| A factorization to reuse | **Useful.** See below |
| Arithmetic over records, `sc.tree_map` | Easy and optional. It shortens the step `p + alpha * d` |
| `x[index_array]`, `sc.zeros`, `sc.eye`, `sc.clip`, the norm of an empty vector, status codes that stay int32 | Easy. Worth doing |
| Loops over stages of different shapes | Not a priority. `piqp_scaly` has its own way |

**Several Functions in one C module.** `write_module` takes one Function. Two modules that use the same struct each define their
own type: `update_cost` returns `update_cost_cost_t_t` and `solve` expects `solve_cost_t_t`. A C caller cannot pass one to the other
without a cast. The pointer entry `<name>_abi` avoids the problem, since it takes the address of each array: a C program that ran
`update_cost` and then `solve` on one struct, with no copy and no cast, compiled and gave the right result. So the experiment can start on
that entry. The modules also repeat every procedure they share, such as the factorization, which costs flash on a small board.
One call that exports `setup`, the updates and `solve` together, with shared types and procedures, would fix both.

**A factorization to reuse.** `linalg.ldl` returns the factors of a reordered sparse matrix, and each caller reorders its right-hand
sides by hand. The ordering depends only on the pattern, so it is computed when the solver is generated and costs nothing at run
time. An object made at that point can hold it:

```python
ldl = sc.linalg.analyze(K)          # at generation: ordering, fill, tables
L, d, status = ldl.factor(K)        # arrays, which cross loops like any others
x = ldl.solve(L, d, b)              # reorders b and x itself
```

## Licences and credit

*Not legal advice.* Fatrop 1.2.0 is under two licences:

- **BSD-2** for most of it, including its linear algebra.
- **EPL-2.0** for 12 files derived from IPOPT, each marked: the main loop, line search, barrier update, convergence
  checks and the core of the restoration phase.

Fatrop does not relicense IPOPT's code. Those files stay under the EPL, the others are BSD, and the library is distributed with
both. The `scaly-fatrop` plugin does the same, by shipping the library unchanged with its notices.

Copyright covers code and not algorithms. A translation of an EPL file into Scaly may be a derived work, which would stay under the
EPL. The question that matters most for us is whether the C that users generate would carry it too. The Eclipse Foundation's
[own answers](https://www.eclipse.org/legal/documents/html/epl-2.0-faq.html) say of a similar case, templates copied into generated
applications, that "there is no clear answer to this question". The options:

1. **Write those parts from the published papers**, and use Fatrop only as a program to compare iterations with. Scaly stays BSD-2.
   Whoever writes them must not have read the EPL files.
2. **Translate, and mark those files EPL-2.0**, as Fatrop does. Closer to Fatrop, but users of the generated C may inherit conditions.
   This needs an answer from someone qualified first.

### Are the papers enough?

**Enough for a complete and working solver, restoration included. Not enough to match Fatrop's iterations exactly.** Each
behaviour of the 12 files was compared with the papers. The main source is
[Wächter and Biegler, 2006](https://cepac.cheme.cmu.edu/pasilectures/biegler/ipopt.pdf). The
[Fatrop paper](https://arxiv.org/abs/2303.16746) gives the Newton system and the stage solve, and predates restoration.

| Behaviour | In the papers | What is missing |
|---|---|---|
| Newton step, inertia correction, multiplier updates | fully | Fatrop's constants, which its BSD files give |
| Filter and its reset when the barrier changes | fully | when a shortened or corrected step adds an entry |
| Convergence test | fully | the looser "acceptable" test |
| Line search acceptance | mostly | which step length the tests use, and two constants |
| Second-order correction | mostly | the right-hand side when the first step was shortened |
| Barrier update | mostly | several decreases in a row, which Fatrop allows |
| Watchdog, tiny steps, soft restoration | mostly | trigger counts and the order of tests |
| Restoration problem and its start | fully | how one weight changes over time |
| End of restoration and return from it | partly | exact exit tests and failure counts |

The gaps can be filled without the EPL files: from Fatrop's BSD files, from IPOPT's option documentation, and by running Fatrop with
one option changed at a time. Some of them change ordinary solves. On the 20-stage cart-pole, Fatrop takes 12 iterations, 15
without second-order corrections and 13 without repeated barrier decreases.

**Recommendation:** option 1. Match Fatrop's solutions and status first, then close the differences in iterations by looking at the
first trial point that differs. Exact iteration counts are then a goal for the NLP method, and not a condition for merging.

The solver of #698 describes its iteration as Fatrop's 1.2.0, so how it was written must be known before its code is reused.

PIQP is BSD-2, so its notice travels with translated code. Its sparse LDL^T is under the LGPL, and is not used here: Scaly has
its own. The user guide names PIQP, Fatrop, IPOPT and laOPT as the source of each method.

## The experiment

One long-lived branch that builds everything at once, as the compiler rebuild did, and is judged as a whole before any of it is
split or polished. It starts only when the maintainers say so.

**In scope:** `qp_ipm` and `nlp_ipm` with restoration, partial updates, the shared linear solvers, `nlp_sqp` on top of `qp_ipm`,
and the language pieces marked above. **Out of scope:** `socp_ipm`, derivatives through a solve, sparse blocks within a
stage, and stages of different shapes.

What each step needs from the one before:

1. The reusable factorization.
2. The QP method with its three linear solvers and its updates, moved from `piqp_scaly`.
3. The NLP method on the block Cholesky, then the Riccati recursion.
4. The SQP method, which tests that the updates and `qp_ipm` work inside another solver's loop.

Steps 3 and 4 do not depend on each other. Several Functions in one module can come at any point, and is needed before merging.

**It is worth merging if:**

- `qp_ipm` matches PIQP's iterations on the fixed problem set;
- `nlp_ipm` matches Fatrop's status and solutions there, HoloHover's 2,003 recorded solves included, and every difference in
  iterations that remains is explained (see *Are the papers enough?*, still to be agreed);
- solve time is no worse than `piqp_scaly` and the solver of #698 today, on the reference machine;
- the shared code is really shared: a new method adds its iteration and little else;
- the tests stay within the [budget for a generated solver](../../docs/dev/contributing.md#tests-for-a-generated-solver);
- all maintainers agree.

## Open

1. EPL parts: from the papers, as recommended, or translated and marked? The first means that `nlp_ipm` may not match Fatrop's
   iterations exactly.
2. Whether the block Cholesky replaces the Riccati recursion for the NLP method, or both stay.
3. When an update should rescale.
4. How `sc.solver` exposes the updates in Python: automatic, explicit, or both.
5. Whether other packages can register a generated solver, or only the core package.
