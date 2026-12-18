"""Drive one lap of a cone-lined track with model predictive control (MPC).

The car is a kinematic bicycle driven by a throttle against rolling resistance and drag. Its state
is (x, y, yaw, speed) and its control (throttle, steering angle). Every 0.05 s the controller plans 50
steps (2.5 s) ahead with IPOPT. The reference starts at the point of the center line nearest the car
and runs along it at 5 m/s, and the front corners of the car must stay within 1.5 m of it.

The center line is a periodic cubic spline through the waypoints of the track `fsds_competition_1`,
parametrized by the straight-line distance between waypoints, which over a lap is 0.2 % shorter than
the curve.

Pass ``--record race_car.mcap`` to write a Foxglove recording.
"""

import argparse
from pathlib import Path
from typing import Annotated

import numpy as np
from scipy.interpolate import CubicSpline

import scaly as sc

TRACK = Path(__file__).resolve().parent / "data" / "fsds_competition_1"
N, DT, SPEED = 50, 0.05, 5.0
WHEELBASE, LENGTH, WIDTH = 1.5706, 2.8, 1.5
HALF_CORRIDOR = 1.5
CONTROL_LIMITS = np.array([500.0, 0.5])
# The throttle that balances rolling resistance and drag at SPEED, as in `dynamics`.
CRUISE_THROTTLE = (297.030 + 16.665 * SPEED + 0.6784 * SPEED**2) / 4.950

type Plan = sc.Tup[Annotated[sc.MatrixXd, (N + 1, 4), "xs"], Annotated[sc.MatrixXd, (N, 2), "us"]]


@sc.function
def dynamics(x: sc.Vector4d, u: sc.Vector2d) -> sc.Vector4d:
  yaw, speed = x[2], x[3]
  throttle, steer = u[0], u[1]
  slip = 0.5 * steer
  forward = speed * slip.cos()
  resistance = (297.030 + 16.665 * forward + 0.6784 * forward**2) * (10.0 * forward).tanh()
  return sc.stack(
    [speed * (yaw + slip).cos(), speed * (yaw + slip).sin(), speed * slip.sin() / (0.5 * WHEELBASE), (4.950 * throttle - resistance) / 230.0]
  )


@sc.function
def plant_step(x: sc.Vector4d, u: sc.Vector2d) -> sc.Vector4d:
  k1 = dynamics(x, u)
  k2 = dynamics(x + DT / 2 * k1, u)
  k3 = dynamics(x + DT / 2 * k2, u)
  k4 = dynamics(x + DT * k3, u)
  return x + DT / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


@sc.function
def path_error(x: sc.Vector4d, point: sc.Vector3d) -> sc.Vector4d:
  """How far the car is ahead of and left of a reference point (x, y, yaw), and its yaw and speed errors."""
  dx, dy = x[0] - point[0], x[1] - point[1]
  cosine, sine = point[2].cos(), point[2].sin()
  return sc.stack([cosine * dx + sine * dy, -sine * dx + cosine * dy, x[2] - point[2], x[3] - SPEED])


@sc.function
def front_corners(x: sc.Vector4d, point: sc.Vector3d) -> sc.Vector2d:
  """How far left of the reference point the two front corners of the car are."""
  error = path_error(x, point)
  front = error[1] + 0.5 * LENGTH * error[2].sin()
  half_width = 0.5 * WIDTH * error[2].cos()
  return sc.stack([front + half_width, front - half_width])


@sc.problem
def race_car_mpc(
  variables: Plan, params: sc.Tup[Annotated[sc.Vector4d, "measured"], Annotated[sc.MatrixXd, (N + 1, 3), "reference"]]
) -> sc.ProblemSpec[Plan]:
  xs, us = variables
  measured, reference = params
  weights = np.tile([10.0, 20.0, 50.0, 20.0], (N, 1))
  weights[-1] = [1000.0, 1000.0, 500.0, 1000.0]
  errors = sc.vmap(path_error, N)(xs[1:], reference[1:])
  control_errors = us - sc.const(np.tile([CRUISE_THROTTLE, 0.0], (N, 1)))
  corners = sc.vmap(front_corners, N)(xs[1:], reference[1:])
  return sc.ProblemSpec(
    minimize=(sc.const(weights) * errors**2).sum() + (sc.const(np.tile([0.001, 2.0], (N, 1))) * control_errors**2).sum(),
    eq=(xs[0] - measured, (sc.vmap(plant_step, N)(xs[:-1], us) - xs[1:]).ravel()),
    ineq=(sc.bounded(corners.ravel(), lo=-HALF_CORRIDOR, hi=HALF_CORRIDOR),),
    lb=sc.tup(sc.const(np.tile([-np.inf, -np.inf, -np.inf, 0.0], (N + 1, 1))), sc.const(np.tile(-CONTROL_LIMITS, (N, 1)))),
    ub=sc.tup(sc.const(np.tile([np.inf, np.inf, np.inf, SPEED], (N + 1, 1))), sc.const(np.tile(CONTROL_LIMITS, (N, 1)))),
  )


def center_line() -> CubicSpline:
  """The track's center line as a closed curve of the distance along it, which wraps around past either end."""
  waypoints = np.loadtxt(TRACK / "center_line.csv", delimiter=",", skiprows=1, usecols=(0, 1))
  closed = np.vstack([waypoints, waypoints[:1]])
  distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))]
  return CubicSpline(distance, closed, bc_type="periodic")


def nearest(line: CubicSpline, xy: np.ndarray, near: float) -> float:
  """The distance along the line of its point nearest to `xy`, to 1 cm, within 2 m of `near`."""
  s = near + np.linspace(-2.0, 2.0, 401)
  return float(s[np.argmin(np.linalg.norm(line(s) - xy, axis=1))])


def look_ahead(line: CubicSpline, x: np.ndarray, s: float) -> np.ndarray:
  """The points (x, y, yaw) of the line where a car leaving the point at `s` at SPEED would be at each stage."""
  ahead = s + SPEED * DT * np.arange(N + 1)
  dx, dy = line(ahead, 1).T
  yaw = (np.arctan2(dy, dx) - x[2] + np.pi) % (2 * np.pi) + x[2] - np.pi
  return np.column_stack([line(ahead), yaw])


def run_episode(steps: int = 1500) -> tuple[np.ndarray, np.ndarray, list[sc.SolverStats], np.ndarray, np.ndarray, np.ndarray]:
  line = center_line()
  lap = line.x[-1]
  yaw = np.arctan2(*line(0.0, 1)[::-1])
  state = np.array([*line(0.0) + 0.5 * np.array([-np.sin(yaw), np.cos(yaw)]), yaw, 0.0])
  start = s = nearest(line, state[:2], 0.0)
  reference = look_ahead(line, state, s)
  xs, us = np.column_stack([reference, np.full(N + 1, SPEED)]), np.tile([CRUISE_THROTTLE, 0.0], (N, 1))
  solve = sc.solver(race_car_mpc, "ipopt", options={"print_level": 0, "sb": "yes", "tol": 1e-6, "max_iter": 80})

  states, controls, stats, references, predictions, progress = [state], [], [], [reference], [], [0.0]
  for step in range(steps):
    (xs, us), *_ = solve((state, reference), x0=(xs, us))
    stats.append(solve.stats())
    if not stats[-1].to_solver_status().ok:
      raise RuntimeError(f"Solve {step} failed with {stats[-1].status.name}")
    control = np.clip(us[0], -CONTROL_LIMITS, CONTROL_LIMITS)
    state = plant_step(state, control)
    s = nearest(line, state[:2], s)
    reference = look_ahead(line, state, s)
    states.append(state)
    controls.append(control)
    predictions.append(xs)
    references.append(reference)
    progress.append(s - start)
    if s - start >= lap:
      break

    # Shift the plan by a step and extend it at the end.
    xs = np.concatenate([xs[1:], [plant_step(xs[-1], us[-1])]])
    xs[0] = state
    us = np.concatenate([us[1:], us[-1:]])
  return np.array(states), np.array(controls), stats, np.array(references), np.array(predictions), np.array(progress)


def record_episode(
  path: Path,
  states: np.ndarray,
  controls: np.ndarray,
  stats: list[sc.SolverStats],
  references: np.ndarray,
  predictions: np.ndarray,
  progress: np.ndarray,
) -> None:
  from recording import CarShape, Recorder, cars, horizon_scene, track_scene

  line = center_line()
  center = line(np.linspace(0.0, line.x[-1], 500, endpoint=False))
  cones = np.loadtxt(TRACK / "cones.csv", delimiter=",", dtype=str, skiprows=1)
  shape = CarShape(length=LENGTH, width=WIDTH, height=0.55, max_steer=CONTROL_LIMITS[1], max_throttle=CONTROL_LIMITS[0], wheelbase=WHEELBASE)
  with Recorder(path, "race_car", DT, center=(*center.mean(axis=0), 0.0)) as recorder:
    recorder.scene(0, track_scene(center, cones), topic="/scene/static")
    for step, state in enumerate(states):
      applied = controls[step : step + 1] if step < len(controls) else None
      frames, scene = cars(step * DT, ["vehicle"], states[: step + 1, None, :3], shape, applied)
      recorder.scene(step, scene, frames=frames)
      if applied is not None:
        recorder.scene(step, horizon_scene(step * DT, references[step], predictions[step]), topic="/scene/horizon")
        recorder.control(step, "vehicle", controls[step])
        lateral_error = path_error(state, references[step, 0])[1]
        recorder.telemetry(step, stats[step], speed=state[3], lateral_error=lateral_error, arc_length=progress[step])


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--record", type=Path, metavar="MCAP", help="write a Foxglove recording")
  args = parser.parse_args()
  states, controls, stats, references, predictions, progress = run_episode()
  print(f"{len(stats)} steps, {progress[-1]:.2f} m along {TRACK.name}")
  if args.record is not None:
    record_episode(args.record, states, controls, stats, references, predictions, progress)
    print(f"Recorded {args.record}")
