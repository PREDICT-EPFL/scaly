"""Steer the free end of a chain of masses with model predictive control (MPC).

Five masses joined by springs hang from an anchor at the origin. The control is the velocity of the
last mass, at most 1 m/s along each axis, and it must bring that mass from (7, 0, 0) to (0.75, 0, 0)
while gravity swings the masses in between. Every 0.2 s the controller plans 12 steps ahead with
IPOPT, applies the first velocity and starts the next plan from this one, shifted by a step.

Pass ``--record chain.mcap`` to write a Foxglove recording.
"""

import argparse
from pathlib import Path
from typing import Annotated

import numpy as np

import scaly as sc

MASSES, N, DT = 5, 12, 0.2
NPOS = 3 * (MASSES - 1)  # the positions of every mass but the anchor
NX = NPOS + 3 * (MASSES - 2)  # and the velocities of every mass but the anchor and the end
STIFFNESS_PER_MASS, REST_LENGTH = 1.0 / 0.033, 0.033
END_REF = np.array([0.75, 0.0, 0.0])

type State = Annotated[sc.VectorXd, NX]
type Plan = sc.Tup[Annotated[sc.MatrixXd, (N + 1, NX), "xs"], Annotated[sc.MatrixXd, (N, 3), "us"]]


@sc.function
def spring_accel(link: sc.Vector3d) -> sc.Vector3d:
  return STIFFNESS_PER_MASS * (1.0 - REST_LENGTH / sc.norm_2(link)) * link


@sc.function
def dynamics(x: State, u: sc.Vector3d) -> State:
  positions = sc.concat([sc.const(np.zeros(3)), x[:NPOS]]).reshape((MASSES, 3))
  links = sc.vmap(spring_accel, MASSES - 1)(positions[1:] - positions[:-1])
  accel = links[1:] - links[:-1] + sc.const(np.tile([0.0, 0.0, -9.81], (MASSES - 2, 1)))
  return sc.concat([x[NPOS:], u, accel.ravel()])


@sc.function
def plant_step(x: State, u: sc.Vector3d) -> State:
  k1 = dynamics(x, u)
  k2 = dynamics(x + DT / 2 * k1, u)
  k3 = dynamics(x + DT / 2 * k2, u)
  k4 = dynamics(x + DT * k3, u)
  return x + DT / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


@sc.problem
def chain_mpc(variables: Plan, measured: State) -> sc.ProblemSpec[Plan]:
  xs, us = variables
  end_error = xs[:, NPOS - 3 : NPOS] - sc.const(np.tile(END_REF, (N + 1, 1)))
  stage_cost = 2.5 * sc.sumsqr(end_error[:-1]) + 25.0 * sc.sumsqr(xs[:-1, NPOS:]) + 0.1 * sc.sumsqr(us)
  predicted = sc.vmap(plant_step, N)(xs[:-1], us)
  return sc.ProblemSpec(
    minimize=stage_cost / (2 * N) + 5.0 * sc.sumsqr(end_error[-1]),
    eq=(xs[0] - measured, (predicted - xs[1:]).ravel()),
    lb=sc.tup(sc.NO_LB, sc.const(-1.0)),
    ub=sc.tup(sc.NO_UB, sc.const(1.0)),
  )


def positions(x: np.ndarray) -> np.ndarray:
  """The positions of all masses, anchor first, from one state or a stack of them."""
  free = x[..., :NPOS].reshape(*x.shape[:-1], MASSES - 1, 3)
  return np.concatenate([np.zeros((*x.shape[:-1], 1, 3)), free], axis=-2)


def run_episode(steps: int = 90) -> tuple[np.ndarray, np.ndarray, list[sc.SolverStats], np.ndarray]:
  solve = sc.solver(chain_mpc, "ipopt", options={"print_level": 0, "sb": "yes", "tol": 1e-6})
  state = np.zeros(NX)
  state[:NPOS:3] = np.linspace(7.0 / (MASSES - 1), 7.0, MASSES - 1)
  xs, us = np.empty((N + 1, NX)), np.zeros((N, 3))
  xs[0] = state
  for stage in range(N):
    xs[stage + 1] = plant_step(xs[stage], us[stage])

  states, controls, plans, stats = [state], [], [], []
  for step in range(steps):
    (xs, us), *_ = solve(state, x0=(xs, us))
    stats.append(solve.stats())
    if not stats[-1].to_solver_status().ok:
      raise RuntimeError(f"Solve {step} failed with {stats[-1].status.name}")
    control = np.clip(us[0], -1.0, 1.0)
    state = plant_step(state, control)
    states.append(state)
    controls.append(control)
    plans.append(xs)

    # Shift the plan by a step and extend it at the end.
    xs = np.concatenate([xs[1:], [plant_step(xs[-1], us[-1])]])
    xs[0] = state
    us = np.concatenate([us[1:], us[-1:]])
  return np.array(states), np.array(controls), stats, np.array(plans)


def record_episode(path: Path, states: np.ndarray, controls: np.ndarray, stats: list[sc.SolverStats], plans: np.ndarray) -> None:
  from recording import Recorder, chain_plan_scene, chain_reference_scene, chain_scene

  chain = positions(states)
  with Recorder(path, "chain", DT, center=chain[0].mean(axis=0)) as recorder:
    recorder.scene(0, chain_reference_scene(END_REF), topic="/scene/static")
    for step, masses in enumerate(chain):
      control = controls[step] if step < len(controls) else None
      recorder.scene(step, chain_scene(step * DT, masses, chain[: step + 1, -1], control))
      if control is not None:
        recorder.scene(step, chain_plan_scene(step * DT, positions(plans[step])), topic="/scene/horizon")
        recorder.control(step, "tip", control)
        recorder.telemetry(step, stats[step])


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--record", type=Path, metavar="MCAP", help="write a Foxglove recording")
  args = parser.parse_args()
  states, controls, stats, plans = run_episode()
  errors = np.linalg.norm(states[:, NPOS - 3 : NPOS] - END_REF, axis=1)
  print(f"{len(stats)} steps, end-mass error {errors[0]:.3f} to {errors[-1]:.3f} m")
  if args.record is not None:
    record_episode(args.record, states, controls, stats, plans)
    print(f"Recorded {args.record}")
