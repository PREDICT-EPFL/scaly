# Pack mapped stages with first-stage cost weights

[Issue 619](https://github.com/PREDICT-EPFL/scaly/issues/619) pins horizon-independent private arrays and a correct Hessian for two tracking costs left after [PR 707](https://github.com/PREDICT-EPFL/scaly/pull/707). The compiler rebuild design requires deciding from values before storage.

- [ ] In `tests/passes/range/test_bufferize.py`, reproduce the split and five-residual costs with the existing dynamics and bounds. Check both lane widths and a NumPy reference. Observe the scratch assertions fail on main.
- [ ] In `src/scaly/passes/range/stages.py`, inspect producer input and reader windows and make stage formation retain a steady region where possible. Rerun targeted tests and demonstrate that the scratch gate catches the old behavior.
- [ ] Check the 400-stage race-car Hessian and constant-seed representation. Measure native Mac cases on main and the final branch. These measurements follow the lowering investigation.
- [ ] Prune tests; run the slow range fuzz tests and pre-merge checks; check C snapshots and regenerate the node-ID baseline. Request cross-review before handing the pull request over.

## Decisions

- Reuse the tracking fixture and its NumPy Hessian. The five-residual objective is still affine in the differentiated variables at each stage, so its reference changes only the residual Jacobian and weights.

## Left out

- la015 timings are deferred to [#481](https://github.com/PREDICT-EPFL/scaly/issues/481) while the machine is offline.
