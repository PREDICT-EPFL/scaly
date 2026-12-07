# Range IR C for the pass deduplication

`render.py` renders the snapshot corpus and small benchmark kernels through the Range Intermediate
Representation (Range IR) compiler at one, four, eight and auto lanes. Two revisions are compared
with `diff -rq -x times.json BASE NEW` on their render directories.

## Shared helpers and one evaluator

With one box tabulation, one affine-box inversion and one partial evaluator in `scalarize.py`, all
68 files are byte-identical to `origin/main`.

## Staged boxes

A staged elementwise value read in a box allocated its whole tensor: a value read at two
coordinates of a 10,000-by-10,000 product asked for 800 MB. Staged boxes now allocate only the box
and index it from the box's corner. Fourteen files change: the chain M=3, race-car N=5 and
eight-car Unbumpercars Hessians at every width, and the neural-process model predictive control
(NP-MPC) Hessian at one and eight lanes. Only buffer sizes, strides and constant offsets differ,
apart from one Unbumpercars temporary that moves from the workspace to the stack.

## Kernel timing

`run.sh` times the eight-car Unbumpercars Lagrangian Hessian through Range IR on `origin/main` and
this branch, five fresh processes per side, under the measurement lock on CPU 3 with the
performance governor and boost off (`raw/`).

| | median µs | min–max µs |
| --- | ---: | ---: |
| main | 352.50 | 352.08–354.03 |
| branch | 352.45 | 352.26–352.98 |

Every process passed its correctness check. The Hessian stays at the 352.3 µs reference.
