"""Control the oscillating masses in closed loop with the generated multistage PIQP solver, set up once and updated at every step.

    uv run -m examples.piqp_scaly.closed_loop

The problem is ``benchmark_problems.oscillating_masses``: two masses on springs, a horizon of 10
steps of 0.25 s, ``|x_k| <= 2`` and ``|u_k| <= 5``. The solver is generated and set up once. At each
step it solves, the first pair of forces drives the plant, the same model the problem steps, and
``update`` writes the new state into the initial-state equalities ``b`` for the next solve. The
matrices do not change, so the update keeps setup's scaling.
"""

from __future__ import annotations

import numpy as np

from .benchmark_problems import QP, oscillating_masses
from .build import FROM_SCALY_STATUS, SOLUTION_FIELDS, build_solver
from .multistage import SPARSE_MULTISTAGE
from .results import Status
from .settings import Settings
from .utils import Layout

HORIZON, MASSES = 10, 2


def plant(qp: QP) -> tuple[np.ndarray, np.ndarray]:
  """The model's ``A_d`` and ``B_d``, read from the first dynamics rows of the equalities ``A_d x_0 + B_d u_0 - x_1 = 0``."""
  nx = qp.b.size // (HORIZON + 1)
  step = qp.A[nx : 2 * nx].toarray()
  return step[:, :nx], step[:, nx : nx + MASSES]


def run_episode(steps: int = 40) -> tuple[np.ndarray, np.ndarray, list[Status]]:
  """The states, the forces applied and the status of every solve, over ``steps`` steps from the problem's ``x_0``."""
  qp = oscillating_masses(HORIZON, MASSES)
  Ad, Bd = plant(qp)
  nx = Ad.shape[0]
  solver = build_solver(
    qp.P, qp.A, qp.G, qp.h_l, qp.h_u, settings=Settings(), backend=SPARSE_MULTISTAGE, update_parts=("b",), name="oscillating_masses_loop"
  )
  state = solver.setup(solver.values(**qp._asdict()))

  b = qp.b.copy()
  states, controls, statuses = [b[:nx].copy()], [], []
  for _ in range(steps):
    status, solution, _ = solver.solve(state)
    statuses.append(FROM_SCALY_STATUS.get(int(status), Status.UNSOLVED))
    controls.append(Layout(SOLUTION_FIELDS, ()).unpack(solution)["x"][nx : nx + MASSES])
    b[:nx] = Ad @ states[-1] + Bd @ controls[-1]
    states.append(b[:nx].copy())
    _, state = solver.update(state, solver.values(solver.update_inputs, b=b))
  return np.array(states), np.array(controls), statuses


if __name__ == "__main__":
  states, controls, statuses = run_episode()
  solved = sum(status == Status.SOLVED for status in statuses)
  print(
    f"{len(statuses)} steps, {solved} solved, |x| from {np.linalg.norm(states[0]):.3f} to {np.linalg.norm(states[-1]):.2e}, max |u| {np.abs(controls).max():.3f}"
  )
