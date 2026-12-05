# Range pass simplification

Part D of [Scaly issue 571](https://github.com/PREDICT-EPFL/scaly/issues/571) reduced the Range pass
package from 4,356 to 4,304 lines. The reduction falls short of the issue's 2,800–3,200 line target.
The shared graph helpers add 19 lines to the Range dialect, for a net reduction of 33 lines
across the passes and dialect.

| File | Before | After |
| --- | ---: | ---: |
| `passes/range/__init__.py` | 212 | 213 |
| `passes/range/bufferize.py` | 709 | 709 |
| `passes/range/contract.py` | 176 | 176 |
| `passes/range/index_map.py` | 89 | 89 |
| `passes/range/inline_stores.py` | 162 | 151 |
| `passes/range/rangeify.py` | 1,195 | 1,159 |
| `passes/range/scalarize.py` | 672 | 653 |
| `passes/range/schedule.py` | 612 | 588 |
| `passes/range/symbolic.py` | 529 | 566 |
| `ir/range.py` | 272 | 291 |
| `ir/range_spec.py` | 440 | 440 |

- Deleted unused target fields, redundant scalarization admission checks and effect tracking
  after range construction has already ruled out effects. Eight Range pass lines saved.
- Shared graph roots, nested graph rewrites, scalar walks and range substitution. Twenty-seven
  Range pass lines saved.
- Shared store and layout construction and narrowed the scheduler's scans to stores or reductions.
  Seventeen Range pass lines saved.

## Generated C

`hashes.json` records SHA-256 digests for 328 renders at widths 1, 4 and 8. It covers the eight-car
Unbumpercars Hessian, the sparse and dense PIQP multistage solvers at M = 2 and N = 15, the mapped
and explicit matrix-vector products, and the Gram product. It also covers explicit C module and
source renders in `tests/passes/range` and `tests/codegen/test_vmap.py`, including tests marked slow.
The script replays each test render at all three widths while running its assertions with the
widths specified by the test. Numeric calls use the four-lane test configuration.
The benchmark kernels run in a fresh process because PIQP uses a process-wide counter for
generated function names.
All 984 generated C hashes matched the baseline at each change. The manifest's SHA-256 is
`f05677ded78a7fbb08bc782dd91ee2012701123c64ef82c621b58fdfadab6a83`.

Run from the repository root.

```sh
PYTHONHASHSEED=0 uv run internal/notes/range_ir_simplify_2026_12/hash_corpus.py /tmp/scaly-range-corpus.json
cmp internal/notes/range_ir_simplify_2026_12/hashes.json /tmp/scaly-range-corpus.json
```

## Coverage gaps kept

A temporary uv environment supplied pytest-cov. The four-lane run of the Range pass tests and
the mapped-code generation tests passed 350 tests and skipped one. Combined line and branch
coverage of the Range pass package was 97%.

- The lowering entry point still calls expression observers and supports disabling reorder folding.
  The scheduler's scalar-callee layout check also remains reachable. A pure callee can advertise
  a sparse output and retain a run-time call when the caller leaves automatic scalarization off.
- Range construction still recognizes print and external effects. Its loop-in-place checks,
  runtime gathers, static-map size limit and empty sparse slots handle valid input shapes and
  execution modes. Predicate partitions still handle inactive branches and an entire region
  selecting one branch.
- Scalarization still handles nested conditions, bounded trips, carry trajectories, unavailable
  static inputs, empty results and the limits on arithmetic and work. Nested graphs can reach
  these paths even when the enclosing loop has a static trip count. Explicit `UNROLL` axes
  remain covered by direct dialect tests.
- The scheduler still rejects incompatible store translations and self-dependent copies. A
  reduction can already have lanes when contraction scheduling runs. A store can lose its last
  vector candidate when row blocking takes that axis.
- Sparse contraction and runtime scatter retain dense masked operands, omitted matches, clipping
  and reduction combinations. Symbolic and affine map rules retain empty boxes, reversed or
  overlapping strides, and the cases where bounds are too weak to simplify division.

## Bufferization

`bufferize.py` still has a separate root rewrite in `fresh`. It can use `RangeGraph.roots` and
`RangeGraph.with_roots` when the destination-passing work updates that path. Its first forwarding
loop in `run` also tests the root operation, which the Range verifier already checks before normal
bufferization. The scoped operand walk deliberately leaves reduction bodies to their own scopes.

## Checks

| Suite | Passed | Skipped |
| --- | ---: | ---: |
| Range, width 1 | 3,443 | 18 |
| Range, width 2 | 3,443 | 18 |
| Range, width 4 | 3,443 | 18 |
| Range, width 8 | 3,443 | 18 |
| Range, auto | 3,443 | 18 |
| PIQP multistage with Range | 36 | 2 |
| Default | 6,120 | 18 |
| Source corpus tests with slow cases | 421 | 1 |
| Snapshots and import checks | 22 | 0 |

Ruff formatting, Ruff lint and `ty check --error-on-warning .` passed. The snapshot tests
compared the generated files byte for byte.
