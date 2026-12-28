# Compiler and control-flow bug sweep

One pull request closes [#695](https://github.com/PREDICT-EPFL/scaly/issues/695), [#696](https://github.com/PREDICT-EPFL/scaly/issues/696), and [#714](https://github.com/PREDICT-EPFL/scaly/issues/714). The holiday audit adds the cache, substitution, sparse storage, and Gaussian-process work. The Gaussian-process example advances [#660](https://github.com/PREDICT-EPFL/scaly/issues/660).

- [x] Check issue ownership, dependencies, and overlapping open pull requests.
- [x] Reproduce the input hint, carry storage, and `cond` typing failures. Fix them at the expression builder, loop construction, and the typing overloads.
- [x] Reproduce cache invalidation from visualization assets and stale compiler flags after binary replacement. Patch the digest and toolchain cache keys.
- [x] Reproduce inconsistent loop binders after range substitution. Preserve free loop bindings and check against a reference computation.
- [x] Trace sparse pattern cache ownership, bound retained entries, and inspect the sparse storage order at function, conditional, and loop boundaries.
- [x] Run the example with 120 training points and verify convergence.
- [ ] Prune tests, regenerate the collection baseline and compare generated C byte-for-byte, run pre-merge checks, then request review.

The fixes and example checks can proceed independently. Baseline collection and snapshot verification follow all edits. Leave `schedule.py`, `bufferize.py`, `codegen/c.py`, and `examples/piqp_scaly/solver.py` out of the diff. Keep collection stderr separate from node IDs.

## Decisions

Keep the original input node under the existing identity expression used for lowering hints, so both concrete and inline tracing see the declared input. Refuse dense and sparse carry transitions explicitly. Use fixed-width overloads for decorated branches to retain numerical constants as operands. Give each sparse factorization cache that retains patterns or their tables a 32-entry limit.

## Left out

Keep ordinary Function and decorated conditional boundaries on the default column-major layout. Bare loop instances use canonical row-major storage so a carry can reuse buffers across iterations. A uniform default would change the sparse C application binary interface or require a new internal layout rule. No open issue owns that decision.
