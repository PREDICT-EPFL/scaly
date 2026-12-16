from pathlib import Path
from typing import Annotated

import numpy as np

import scaly as sc

N = 20

type States = Annotated[sc.MatrixXd, (N + 1, 2)]
type Controls = Annotated[sc.MatrixXd, (N, 1)]


@sc.function
def defect(x: sc.Vector2d, u: sc.Vector1d, xnext: sc.Vector2d):
  return x + 0.1 * sc.concat([x[1:], u]) - xnext


@sc.problem
def multiple_shooting(trajectory: sc.Tup[States, Controls], x0: sc.Vector2d):
  xs, us = trajectory
  defects = sc.vmap(defect, N)(xs[:-1], us, xs[1:]).ravel()  # one loop, not N copies
  return sc.ProblemSpec(minimize=sc.sumsqr(xs) + 0.1 * sc.sumsqr(us), eq=(xs[0] - x0, defects))


solve = sc.solver(multiple_shooting, "ipopt")
(xs_opt, us_opt), *_ = solve(np.array([1.0, 0.0]))

sc.codegen.write_module(solve, Path(__file__).parent / "generated")  # generated/multiple_shooting_ipopt.h and .c
