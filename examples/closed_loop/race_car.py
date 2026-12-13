"""Follow one lap of a cone-lined track with a constrained bicycle model."""

import argparse
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

import scaly as sc

if TYPE_CHECKING:
  from recording import PlanarVehicleState, RaceCarRecorder

TRACK = "fsds_competition_1"
TRACK_DATA = Path(__file__).resolve().parents[2] / "benchmarks/problems/race_cars/data/tracks" / TRACK
N, DT, SPEED = 50, 0.05, 5.0
NX, NZ = 4, 6
WHEELBASE, LENGTH, WIDTH = 1.5706, 2.8, 1.5
HALF_CORRIDOR = 1.5
CONTROL_LIMITS = np.array([500.0, 0.5])


@sc.function(sc.arg("x", NX), sc.arg("u", 2))
def dynamics(x: sc.Expr, u: sc.Expr) -> sc.Expr:
  yaw, speed = x[2], x[3]
  throttle, steer = u[0], u[1]
  slip = 0.5 * steer
  forward = speed * slip.cos()
  resistance = (297.030 + 16.665 * forward + 0.6784 * forward**2) * (10.0 * forward).tanh()
  return sc.stack(
    [speed * (yaw + slip).cos(), speed * (yaw + slip).sin(), speed * slip.sin() / (0.5 * WHEELBASE), (4.950 * throttle - resistance) / 230.0]
  )


@sc.function(sc.arg("x", NX), sc.arg("u", 2), outputs=sc.arg("xnext", NX))
def plant_step(x: sc.Expr, u: sc.Expr) -> sc.Expr:
  k1 = dynamics(x, u)
  k2 = dynamics(x + DT / 2 * k1, u)
  k3 = dynamics(x + DT / 2 * k2, u)
  k4 = dynamics(x + DT * k3, u)
  return x + DT / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


@sc.function(sc.arg("z", NZ), sc.arg("znext", NZ))
def defect(z: sc.Expr, znext: sc.Expr) -> sc.Expr:
  return plant_step(z[:NX], z[NX:]) - znext[:NX]


@sc.function(sc.arg("z", NZ), sc.arg("reference", NX))
def residuals(z: sc.Expr, reference: sc.Expr) -> sc.Expr:
  dx, dy = z[0] - reference[0], z[1] - reference[1]
  cosine, sine = reference[2].cos(), reference[2].sin()
  speed = reference[3]
  throttle = (10.0 * speed).tanh() * (297.030 + 16.665 * speed + 0.6784 * speed**2) / 4.950
  return sc.stack([z[4] - throttle, z[5], cosine * dx + sine * dy, -sine * dx + cosine * dy, z[2] - reference[2], z[3] - speed])


@sc.function(sc.arg("z", NZ), sc.arg("reference", NX))
def front_corners(z: sc.Expr, reference: sc.Expr) -> sc.Expr:
  dx, dy = z[0] - reference[0], z[1] - reference[1]
  lateral = -reference[2].sin() * dx + reference[2].cos() * dy
  yaw_error = z[2] - reference[2]
  front = lateral + 0.5 * LENGTH * yaw_error.sin()
  half_width = 0.5 * WIDTH * yaw_error.cos()
  return sc.stack([front + half_width, front - half_width])


@sc.problem(vars=sc.arg("z", ((N + 1) * NZ,)), params=sc.arg("reference", ((N + 1) * NX,)))
def race_car_mpc(z: sc.Expr, reference: sc.Expr) -> sc.ProblemSpec[sc.Expr]:
  stages = z.reshape((N + 1, NZ))
  refs = reference.reshape((N + 1, NX))
  weights = np.tile([0.001, 2.0, 10.0, 20.0, 50.0, 20.0], (N + 1, 1))
  weights[0, 2:] = 0.0
  weights[-1, 2:] = [1000.0, 1000.0, 500.0, 1000.0]
  error = sc.vmap(residuals, N + 1)(stages, refs)
  corners = sc.vmap(front_corners, N)(stages[1:], refs[1:]).ravel()
  return sc.ProblemSpec(
    minimize=(sc.const(weights) * error**2).sum(),
    eq=(stages[0, :NX] - refs[0], sc.vmap(defect, N)(stages[:-1], stages[1:]).ravel()),
    ineq=(sc.bounded(corners, lo=-HALF_CORRIDOR, hi=HALF_CORRIDOR),),
    lb=sc.const(np.tile([-np.inf, -np.inf, -np.inf, 0.0, *-CONTROL_LIMITS], N + 1)),
    ub=sc.const(np.tile([np.inf, np.inf, np.inf, SPEED, *CONTROL_LIMITS], N + 1)),
  )


def center_path(waypoints: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Fit a smooth closed cubic spline and sample poses at equal arc intervals."""
  n = len(waypoints)
  chord = np.linalg.norm(np.roll(waypoints, -1, axis=0) - waypoints, axis=1)
  ratio = chord / np.roll(chord, -1)

  # Match value and the first two derivatives at each knot. Penalize curvature
  # so the reference smooths corners in the measured center line.
  base = 4 * np.arange(n)
  following = np.roll(base, -1)
  constraints = np.zeros((3 * n, 4 * n))
  for derivative, coefficients in enumerate(([1, 1, 1, 1], [0, 1, 2, 3], [0, 0, 2, 6])):
    rows = 3 * np.arange(n) + derivative
    constraints[rows[:, None], base[:, None] + np.arange(4)] = coefficients
    constraints[rows, following + derivative] -= (1, 1, 2)[derivative] * ratio**derivative
  fit = np.zeros((n, 4 * n))
  curvature = np.zeros_like(fit)
  fit[np.arange(n), base] = 1.0
  curvature[np.arange(n), base + 2] = 2.0 / chord**2
  hessian = fit.T @ fit + 2.0 * curvature.T @ curvature + 1e-10 * np.eye(4 * n)
  matrix = np.block([[hessian, constraints.T], [constraints, np.zeros((3 * n, 3 * n))]])
  coeffs = np.linalg.solve(matrix, np.vstack([fit.T @ waypoints, np.zeros((3 * n, 2))]))[: 4 * n].reshape(n, 4, 2)

  t = np.linspace(0.0, 1.0, 100)
  points = np.stack([np.ones_like(t), t, t**2, t**3], axis=-1) @ coeffs
  lengths = np.linalg.norm(np.diff(points, axis=1), axis=2).sum(axis=1)
  ends = np.cumsum(lengths)
  s = np.linspace(0.0, ends[-1], 500, endpoint=False)
  index = np.searchsorted(ends, s, side="right")
  t = (s - np.r_[0.0, ends[:-1]][index]) / lengths[index]
  a, b, c, d = coeffs[index].transpose(1, 0, 2)
  xy = a + b * t[:, None] + c * t[:, None] ** 2 + d * t[:, None] ** 3
  dx, dy = (b + 2.0 * c * t[:, None] + 3.0 * d * t[:, None] ** 2).T
  return xy, np.arctan2(dy, dx), s


class Reference:
  """Project the car onto the center line and look ahead at constant speed."""

  def __init__(self, waypoints: np.ndarray):
    self.xy, yaw, s = center_path(waypoints)
    self.lap_length = float(s[-1] + np.linalg.norm(self.xy[-1] - self.xy[0]))
    self.s = np.concatenate([s - self.lap_length, s, s + self.lap_length])
    self.points = np.tile(self.xy, (3, 1))
    self.yaw = np.unwrap(np.tile(yaw, 3))

  def plan(self, state: np.ndarray, progress: float) -> tuple[float, np.ndarray]:
    lo, hi = np.searchsorted(self.s, [progress - 10.0, progress + 10.0])
    point = state[:2]
    nearest = lo + int(np.argmin(np.linalg.norm(self.points[lo:hi] - point, axis=1)))
    i = np.array([nearest - 1, nearest])
    a, b = self.points[i], self.points[i + 1]
    segment = b - a
    fraction = np.clip(np.sum((point - a) * segment, axis=1) / np.sum(segment**2, axis=1), 0.0, 1.0)
    best = np.argmin(np.linalg.norm(point - (a + fraction[:, None] * segment), axis=1))
    s0 = float(self.s[i[best]] + fraction[best] * (self.s[i[best] + 1] - self.s[i[best]]))
    s = s0 + SPEED * DT * np.arange(N + 1)
    yaw = np.interp(s, self.s, self.yaw)
    yaw = (yaw - state[2] + np.pi) % (2 * np.pi) + state[2] - np.pi
    return s0, np.column_stack([np.interp(s, self.s, self.points[:, 0]), np.interp(s, self.s, self.points[:, 1]), yaw, np.full(N + 1, SPEED)])


def run_episode(steps: int = 1500, *, record: Path | None = None) -> tuple[np.ndarray, np.ndarray, list[sc.SolverStats], np.ndarray, np.ndarray]:
  waypoints = np.loadtxt(TRACK_DATA / "center_line.csv", delimiter=",", skiprows=1, usecols=(0, 1))
  planner = Reference(waypoints)
  yaw = planner.yaw[0]
  x, y = planner.xy[0] + 0.5 * np.array([-np.sin(yaw), np.cos(yaw)])
  state = np.array([x, y, yaw, 0.0])
  start_s, reference = planner.plan(state, 0.0)
  s = start_s
  throttle = np.tanh(10.0 * SPEED) * (297.030 + 16.665 * SPEED + 0.6784 * SPEED**2) / 4.950
  guess = np.column_stack([reference, np.full(N + 1, throttle), np.zeros(N + 1)]).ravel()
  warm = (guess, np.zeros_like(guess), np.zeros((N + 1) * NX), np.zeros(2 * N))
  solve = sc.solver(race_car_mpc, "ipopt", options={"print_level": 0, "sb": "yes", "tol": 1e-6, "max_iter": 80, "warm_start_init_point": "yes"})
  states, controls, stats, refs, progress = [state], [], [], [reference[0]], [0.0]

  with open_recording(record, planner, steps) as recorder:
    for step in range(steps):
      targets = reference.copy()
      targets[0] = state
      z, lam_box, lam_eq, lam_ineq = solve(targets.ravel(), warm=warm)
      status = solve.stats()
      if not status.to_solver_status().ok or status.primal_viol > 1e-6 or not np.isfinite(z).all():
        raise RuntimeError(f"Race-car solve {step} returned {status.status.name} with constraint violation {status.primal_viol:g}")
      solution = z.reshape(N + 1, NZ)
      control = np.clip(solution[0, NX:], -CONTROL_LIMITS, CONTROL_LIMITS)
      previous_state, previous_reference = state, reference
      state = plant_step(state, control)
      s, reference = planner.plan(state, s)
      distance = s - start_s
      states.append(state)
      controls.append(control)
      stats.append(status)
      refs.append(reference[0])
      progress.append(distance)
      if recorder is not None:
        record_step(recorder, step, previous_state, control, previous_reference, solution[:, :NX], status, distance, planner.lap_length)
      if distance >= planner.lap_length:
        break

      shifted = np.concatenate([solution[1:], solution[-1:]])
      shifted[0, :NX] = state
      shifted[-1, :NX] = plant_step(shifted[-2, :NX], shifted[-2, NX:])
      warm = (shifted.ravel(), shift(lam_box, NZ), shift(lam_eq, NX), shift(lam_ineq, 2))

    if recorder is not None:
      recorder.record_planar([vehicle_state(len(controls), state)])

  return np.array(states), np.array(controls), stats, np.array(refs), np.array(progress)


def shift(multipliers: np.ndarray, width: int) -> np.ndarray:
  return np.concatenate([multipliers[width:], multipliers[-width:]])


@contextmanager
def open_recording(path: Path | None, planner: Reference, steps: int) -> Generator["RaceCarRecorder | None"]:
  if path is None:
    yield None
    return

  from recording import CarShape, RaceCarRecorder, RunMetadata

  data = np.loadtxt(TRACK_DATA / "cones.csv", delimiter=",", dtype=str, skiprows=1)
  cones = {color: data[data[:, 0] == color, 1:3].astype(float) for color in ("blue", "yellow", "big_orange", "small_orange")}
  cx, cy = planner.xy.mean(axis=0)
  shape = CarShape(length=LENGTH, width=WIDTH, height=0.55, max_throttle=500.0, max_steer=0.5, wheelbase=WHEELBASE)
  with RaceCarRecorder(path, allow_overwrite=True, scene_center=(float(cx), float(cy), 0.0), car_shape=shape) as recorder:
    recorder.record_metadata(
      RunMetadata(
        run_id=f"race_cars-ipopt+scaly-{TRACK}-N{N}",
        problem="race_cars",
        solver="ipopt",
        oracle="scaly",
        seed=0,
        dt=DT,
        config={"track": TRACK, "horizon": N, "max_steps": steps, "v_ref": SPEED, "lap_length": planner.lap_length},
      )
    )
    recorder.record_track(planner.xy, cones)
    yield recorder


def vehicle_state(step: int, state: np.ndarray) -> "PlanarVehicleState":
  from recording import PlanarVehicleState

  return PlanarVehicleState(step=step, time_s=step * DT, vehicle_id="vehicle", x=float(state[0]), y=float(state[1]), yaw=float(state[2]))


def record_step(
  recorder: "RaceCarRecorder",
  step: int,
  state: np.ndarray,
  control: np.ndarray,
  reference: np.ndarray,
  prediction: np.ndarray,
  stats: sc.SolverStats,
  distance: float,
  lap_length: float,
) -> None:
  from recording import ControlState, HorizonPath, solver_telemetry

  time_s = step * DT
  controls = [ControlState(step=step, time_s=time_s, entity_id="vehicle", applied=control.tolist())]
  recorder.record_planar([vehicle_state(step, state)], controls=controls)
  recorder.record_control(controls)
  recorder.record_horizons(
    [
      HorizonPath(step=step, time_s=time_s, path_id=name, x=path[:, 0].tolist(), y=path[:, 1].tolist(), yaw=path[:, 2].tolist())
      for name, path in (("reference", reference), ("prediction", prediction))
    ]
  )
  dx, dy = state[:2] - reference[0, :2]
  yaw = reference[0, 2]
  recorder.record_telemetry(
    solver_telemetry(
      stats,
      step,
      time_s,
      native_status=float(stats.native_status),
      speed=float(state[3]),
      lateral_error=float(-np.sin(yaw) * dx + np.cos(yaw) * dy),
      arc_length=distance,
      laps=float(distance // lap_length),
    )
  )


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--record", type=Path, metavar="MCAP", help="write a Foxglove recording")
  args = parser.parse_args()
  states, controls, stats, references, progress = run_episode(record=args.record)
  print(f"{len(stats)} steps, {progress[-1]:.2f} m along {TRACK}")
  if args.record is not None:
    print(f"Recorded {args.record}")
