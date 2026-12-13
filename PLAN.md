# Plan: eleven standalone examples

Without an issue. Ten problems ported from frozen `origin/devrush` (problem and reference values,
not code) plus a new MPPI pendulum example. One writer (this thread), no delegated parts.

Each example is a top-level `examples/<name>.py`, so `tests/test_examples.py` runs it (120 s
limit, compile included). Each asserts its own numerical checks against an independent NumPy or
SciPy reference. No compiler edits, no benchmark work, no la015 timings, nothing under
`examples/closed_loop/` (PR 652).

| # | Example | Devrush source | State |
|---|---|---|---|
| 1 | `examples/lqr_tuning.py` | `examples/linalg/lqr_tuning.py` | done |
| 2 | `examples/robot_arm_ik.py` | `examples/linalg/robot_arm_ik.py` | done |
| 3 | `examples/gaussian_process.py` | `examples/linalg/gaussian_process.py` | done |
| 4 | `examples/periodic_orbit.py` | `examples/roots/periodic_orbit.py` | done |
| 5 | `examples/sinkhorn_transport.py` | `examples/core/sinkhorn_transport.py` | done |
| 6 | `examples/heat_control.py` | `examples/linalg/heat_control.py` | done |
| 7 | `examples/lagrangian_mechanics.py` | `examples/integrators/lagrangian_mechanics.py` | done |
| 8 | `examples/ekf_identification.py` | `examples/integrators/ekf_identification.py` | done |
| 9 | `examples/ilqr.py` | `examples/ocp/ilqr.py` | done |
| 10 | `examples/diffmpc_episode.py` | `examples/case_studies/diffmpc/scaly_impl.py` | done |
| 11 | `examples/mppi_pendulum.py` | new | done |

## Decisions

- Top-level `examples/*.py` rather than a subdirectory: the existing example test already runs
  every top-level script, so no test file changes. Alternative: `examples/devrush/` with its own
  test, like PR 652's `examples/closed_loop/`.

## Left out

## Compiler gaps found
- Second derivatives through `linalg.cholesky` grow about as n^5 at run time (1.3 s at n = 120,
  first derivatives under 2 ms). Reproduction: `internal/scratch/examples_2026_12_13/chol_hessian_repro.py`.
  The Gaussian-process example uses n = 80 and calls the Hessian only a few times. Owner: no issue.
