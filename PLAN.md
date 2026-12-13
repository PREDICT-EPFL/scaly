# Plan for #597

Goal: the three Range IR loops behind the dense multistage PIQP slowdown lower to tight loops.

## Parts

1. **Multi-contraction stores** (`src/scaly/passes/range/schedule.py`). In the prepare phase, a store
   whose value sums two or more products moves each product that reads with a non-unit stride along
   its reduction axis into its own private store over fresh copies of the loops. The existing
   per-store schedule then gives it an outer reduction with contiguous output lanes.
   Test: `test_both_products_of_a_symmetric_product_from_its_triangle_are_scheduled`, plus a `norm`
   case added by the thread: the solver's dual residual takes the norm of the product inside one
   reduction, so products inside an enclosing reduction are stored over its axes too. State: merged
   (75ae9573), norm case done. Was delegated
   on 2026-12-13 to the implementer (task `acf50868-1b97-44ca-9a17-99e5d5185946`, its own worktree
   from 353cb635, branch `ted/597-multi-contraction`). It owns `schedule.py` except the `frozen` set
   in `_vectorize.run`.
2. **Carry-free indexed scans become nests** (`rangeify.py`, `control` and `plan`). A stacked output
   of a scan with no carry, no trip, no condition and a body without control flow is staged as a
   plain nest that evaluates the body at each point, reading the index as the step coordinate.
   Test: `test_an_upper_triangle_copy_loops_over_triangular_bounds`. State: done.
3. **Affine predicates split stores** (`rangeify.py` `split`, `range_spec.py`, `symbolic.affine_box`,
   `schedule._vectorize`). A select whose condition bounds a store's inner loop by affine
   expressions of its outer loops splits the store into pieces. A point region (`==`) overwrites a
   full nest computed with the false branch. An interval region gives pieces over a runtime-trip
   `Carried` range with `AxisType.LOOP`.
   Tests: `test_an_upper_triangle_copy_loops_over_triangular_bounds`,
   `test_a_diagonal_added_to_a_dense_matrix_leaves_no_select_in_the_nest`. State: done. Triangle pieces stay scalar: a store cannot bind a `Carried` VECTOR
   range.
4. **Measurement** on la015: current dense solve before and after at N=15 and N=40, setup and update
   separately, identical inputs. State: todo.

## Finishing state

- Main had not moved at 51adeadd. Snapshots are byte-identical, so none were regenerated; the
  node-ID baseline gained the six new cases.
- Pruning (task `e826abc8`): no kills. Its REWRITE is done: the schedule test now checks the
  lowered loops, and it fails on main's scheduler and when bufferize ignores `outer_reduction`.
- The pre-merge suite is running through `~/.scaly-suite/run`.
- Timing Pin: the big-picture reviewer (task `90701a8b`, `escalate`) found the Pin was measured on
  the stage-factored dense multistage solver that the port dropped; today's DENSE factors the full
  matrix. The maintainer chose a relative Pin: current DENSE vs pre-change main on identical inputs
  at N=15 and N=40, same status, solutions and iterations, no solve regression above 5%, speedup
  reported with setup and update apart. The maintainer revises the issue's Pin text.
- Pre-merge passed at 51adeadd (6024 passed). Draft description is on the PR.
- Study running in tmux `study-issue597-dense` (benchmarks/results/issue597_dense_2026-12-13).
- Reviews: big-picture (`75cf53ab`) returned fix-here: (1) runtime-trip pieces must skip the
  static per-range split in `split`; (2) restrict nest scans to one result and an `auto` callee
  lowering; (3) narrow the inline_stores bare-copy rule to an identical position; (4) note #605
  downstream; (5) narrow the PR claim (the row product keeps its 4-row dot, scalar in the norm).
  Taste (`5f39e43e`, Fable xhigh) and correctness (`31f9b453`, sol; first try `db090afb` failed on
  a content filter) are running. Edits wait until they finish (shared checkout).

## Decisions

- Triangular bounds use `Carried(n, trip=True)` ranges with `AxisType.LOOP` as store loops, which
  needs one range-spec rule relaxed. Alternative: a `Compressed` range over the flattened triangle,
  which needs no spec change but reads its bounds from a pointer table.
- A diagonal (`==`) region overwrites the full nest rather than splitting it into two triangles,
  so the full nest keeps static bounds and lanes.
- A diagonal split also applies to a private store that reads other buffers (`keep_box`), since
  both its pieces keep affine boxes; triangle pieces do not and stay blocked there. Found on the
  N=40 solver, whose KKT store is such a store.
- `inline_stores` no longer inlines a chain of several pieces whose only reader is a bare copy:
  that rebuilt a per-entry select from the pieces. The copy is then removed later. Alternative:
  retarget the pieces at the copy's destination inside `inline_stores`.
- Inlined scans stay staged to a buffer, as control outputs are now, so consumers such as the
  product of part 1 still read a dense matrix.

## Left out

- The absolute 1.541 ms / 0.347 ms target: it was measured on the stage-factored dense multistage
  solver, which no longer exists. Owner: no issue (restoring that backend).
