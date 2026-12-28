# Compiler and control-flow bug sweep

One pull request closes [#695](https://github.com/PREDICT-EPFL/scaly/issues/695), [#696](https://github.com/PREDICT-EPFL/scaly/issues/696), and [#714](https://github.com/PREDICT-EPFL/scaly/issues/714). The holiday audit adds the cache, substitution, sparse storage, and Gaussian-process work. The Gaussian-process example advances [#660](https://github.com/PREDICT-EPFL/scaly/issues/660).

- [x] Check issue ownership, dependencies, and overlapping open pull requests.
- [ ] Reproduce the input hint, carry storage, and `cond` typing failures. Fix them at function tracing, loop construction, and the typing overloads.
- [ ] Reproduce cache invalidation from visualization assets and stale compiler flags after binary replacement. Patch the digest and toolchain cache keys.
- [ ] Reproduce inconsistent loop binders after range substitution. Fix binder rewriting and check against a reference computation.
- [ ] Trace sparse pattern cache ownership, bound retained entries, and inspect the sparse storage order at function, conditional, and loop boundaries.
- [ ] Run the example with 120 training points and verify convergence.
- [ ] Prune tests, regenerate the collection baseline and compare generated C byte-for-byte, run pre-merge checks, then request review.

The fixes and example checks can proceed independently. Baseline collection and snapshot verification follow all edits. Leave `schedule.py`, `bufferize.py`, `codegen/c.py`, and `examples/piqp_scaly/solver.py` out of the diff. Keep collection stderr separate from node IDs.

## Decisions

Pending implementation.

## Left out

Pending the sparse storage order investigation.
