"""Hold two oscillating masses inside their bounds with the generated multistage PIQP solver, set up once and updated at every step.

Two masses on springs, each driven by a force of at most 5, start 1.8 out on either side and both
moving at 1.8, close to the bound of 2 on every position and velocity. The model and the quadratic
program (QP) are the ones the `oscillating_masses` benchmark solves: ``oscillating_masses`` of
``piqp_scaly``, 10 steps of 0.25 s ahead. The solver is generated and set up once. At each step it
solves, the first pair of forces drives the plant, the same model the QP steps, and ``update``
writes the new state into the initial-state equalities ``b`` for the next solve. The matrices do not
change, so the update keeps setup's scaling.
"""

import sys
from pathlib import Path

import numpy as np

# piqp_scaly is a package in examples/, one level up.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from piqp_scaly import Settings, Status, build_solver  # noqa: E402
from piqp_scaly.benchmark_problems import oscillating_masses  # noqa: E402
from piqp_scaly.build import FROM_SCALY_STATUS, SOLUTION_FIELDS  # noqa: E402
from piqp_scaly.multistage import MULTISTAGE_DENSE_BLOCKS  # noqa: E402
from piqp_scaly.utils import Layout  # noqa: E402

HORIZON, MASSES = 10, 2
START = np.array([1.8, -1.8, 1.8, 1.8])  # the positions of both masses, then their velocities


def run_episode(steps: int = 40) -> tuple[np.ndarray, np.ndarray, list[Status]]:
  """The states, the forces applied and the status of every solve, over ``steps`` steps from ``START``."""
  qp = oscillating_masses(HORIZON, MASSES)
  # the plant is the model, read from the first dynamics rows of the equalities, A_d x_0 + B_d u_0 - x_1 = 0
  nx = 2 * MASSES
  dynamics = qp.A[nx : 2 * nx].toarray()
  Ad, Bd = dynamics[:, :nx], dynamics[:, nx : nx + MASSES]
  solver = build_solver(
    qp.P, qp.A, qp.G, qp.h_l, qp.h_u, settings=Settings(), backend=MULTISTAGE_DENSE_BLOCKS, update_parts=("b",), name="oscillating_masses_loop"
  )
  state = solver.setup(solver.values(**qp._replace(b=np.concatenate([START, qp.b[nx:]]))._asdict()))

  states, controls, statuses = [START], [], []
  for _ in range(steps):
    status, solution, _ = solver.solve(state)
    statuses.append(FROM_SCALY_STATUS.get(int(status), Status.UNSOLVED))
    controls.append(Layout(SOLUTION_FIELDS, ()).unpack(solution)["x"][nx : nx + MASSES])
    states.append(Ad @ states[-1] + Bd @ controls[-1])
    _, state = solver.update(state, solver.values(solver.update_inputs, b=np.concatenate([states[-1], qp.b[nx:]])))
  return np.array(states), np.array(controls), statuses


if __name__ == "__main__":
  states, controls, statuses = run_episode()
  solved = sum(status == Status.SOLVED for status in statuses)
  on_bound = np.count_nonzero(np.abs(states).max(axis=1) > 2.0 - 1e-6)
  print(
    f"{len(statuses)} steps, {solved} solved, {on_bound} states on their bound, |x| {np.linalg.norm(states[0]):.3f} to {np.linalg.norm(states[-1]):.3f}, max |u| {np.abs(controls).max():.3f}"
  )
