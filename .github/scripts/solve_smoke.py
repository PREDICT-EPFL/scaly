"""Solve small problems with every official backend from installed wheels."""

import numpy as np
import scaly as sc


@sc.problem
def tracking(x: sc.Vector2d, target: sc.Vector2d) -> sc.ProblemSpec:
  return sc.ProblemSpec(minimize=sc.sumsqr(x - target), lb=sc.const(0.0))


for backend in ("piqp", "ipopt", "sqp"):
  solve = sc.solver(tracking, backend)
  x, *_ = solve(np.array([-1.0, 2.0]), x0=np.ones(2))
  assert solve.stats().to_solver_status().ok, backend
  np.testing.assert_allclose(x, [0.0, 2.0], atol=1e-4)
  print(backend, "ok", x)


@sc.problem
def trajectory(z: sc.Vector5d, initial: sc.Scalar64) -> sc.ProblemSpec:
  x0, u0, x1, u1, x2 = (z[i] for i in range(5))
  return sc.ProblemSpec(minimize=u0**2 + u1**2 + (x2 - 4.0) ** 2, eq=(x0 - initial, x1 - x0 - u0, x2 - x1 - u1))


fatrop = sc.solver(trajectory, "fatrop")
z, *_ = fatrop(np.array(1.0), x0=np.zeros(5))
stats = fatrop.stats()
assert stats.to_solver_status().ok and stats.iter > 0, stats
np.testing.assert_allclose(z, [1.0, 1.0, 2.0, 1.0, 3.0], rtol=0.0, atol=1e-7)
print("fatrop ok", z)
