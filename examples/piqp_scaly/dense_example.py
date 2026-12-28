"""Small dense QP solved with Scaly's generated ``qp_ipm`` solver (reproducing PIQP 0.7.0).

Run with::

    uv run examples/piqp_scaly/dense_example.py
"""

from __future__ import annotations

import numpy as np
import scaly as sc


def main() -> None:
  @sc.problem
  def small_qp(x: sc.Vector2d, p: sc.Scalar64):
    return sc.ProblemSpec(
      minimize=0.5 * (6.0 * x[0] ** 2 + 4.0 * x[1] ** 2) - p * x[0] - 4.0 * x[1],
      eq=(x[0] + x[1] - 1.0,),
      lb=sc.const(np.zeros(2)),
    )

  solver = sc.solver(small_qp, "qp_ipm", options={"linear_solver": "dense"})
  for p_val in (3.0, 5.0, 1.0):
    x_sol, _, _, _ = solver(np.array(p_val))
    stats = solver.stats()
    print(f"p={p_val:.1f}: status={stats.status.name}, iter={stats.iter}, obj={stats.obj:.6f}, x={x_sol}")


if __name__ == "__main__":
  main()
