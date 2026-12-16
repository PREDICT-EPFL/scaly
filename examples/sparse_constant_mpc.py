"""Solve a small linear MPC with fixed sparse dynamics and a changing target."""

from typing import Annotated

import numpy as np

import scaly as sc


@sc.problem
def tracking_mpc(w: Annotated[sc.VectorXd, 7], target: sc.Scalar64) -> sc.ProblemSpec[sc.VectorXd]:
  states, controls = w[:4], w[4:]
  return sc.ProblemSpec(
    minimize=sc.sumsqr(states - target) + 0.1 * sc.sumsqr(controls),
    eq=(states[:1] - 1.0, states[1:] - states[:-1] - controls),
  )


solve = sc.solver(tracking_mpc, "piqp", options={"sparse": True})

for target in (0.0, 2.0):
  result = solve(np.array(target))
  assert solve.stats().to_solver_status().ok
  states, controls = result[0][:4], result[0][4:]
  print(f"target={target}: states={states.round(3)}, controls={controls.round(3)}")
