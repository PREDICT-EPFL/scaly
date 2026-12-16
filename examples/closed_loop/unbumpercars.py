"""Keep eight simulated cars apart with a hyperbolic control barrier function."""

import argparse
from collections.abc import Callable
from pathlib import Path

import numpy as np

import scaly as sc
from scaly.utils import load_torch_state_dict

CHECKPOINT = Path(__file__).resolve().parents[2] / "benchmarks/problems/unbumpercars/data/dt_kinematic_mlp.pt"
CARS, NX, DT, SEED = 8, 7, 0.1, 42
ARENA, WALL_MARGIN = 15.0, 1.0
COLLISION_RADIUS, SAFETY_RADIUS = 1.9, 2.28
LF, LR, MAX_STEER, STEER_TAU = 0.54, 0.33, 2.012, 0.155
GAMMA, ENVELOPE_C, ENVELOPE_Q = 0.35, 1.00994, 0.8355
PAIR_I, PAIR_J = np.triu_indices(CARS, k=1)
ROWS = len(PAIR_I) + 4 * CARS
LAYERS = ((256, 6), (128, 256), (3, 128))
MODEL_BLOCKS = tuple(size for out_dim, in_dim in LAYERS for size in (out_dim * in_dim, out_dim))
MODEL_SIZE = sum(MODEL_BLOCKS)
MODEL_ARG = sc.arg("model", sc.TensorType((MODEL_SIZE,), diff=False))


def load_model() -> np.ndarray:
  weights = load_torch_state_dict(CHECKPOINT)
  return np.concatenate([weights[f"model.{i}.{name}"].ravel() for i in (0, 2, 4) for name in ("weight", "bias")]).astype(float)


def world_velocity(x: sc.Expr) -> sc.Expr:
  yaw, speed, slip_front, slip_rear = (x[i] for i in range(2, 6))
  yaw_rate = speed * (slip_front - slip_rear).sin() / ((LF + LR) * slip_rear.cos())
  forward = speed * slip_front.cos()
  lateral = speed * slip_front.sin() - LF * yaw_rate
  return sc.stack([forward * yaw.cos() - lateral * yaw.sin(), forward * yaw.sin() + lateral * yaw.cos(), yaw_rate])


def vehicle_step(x: sc.Expr, u: sc.Expr, model: sc.Expr, activation: Callable[[sc.Expr], sc.Expr]) -> sc.Expr:
  """Advance pose with fixed body velocities and predict the new velocities with the network."""

  def pose_dot(state: sc.Expr) -> sc.Expr:
    return sc.concat([world_velocity(state), sc.const(np.zeros(4))])

  k1 = pose_dot(x)
  k2 = pose_dot(x + DT / 2 * k1)
  k3 = pose_dot(x + DT / 2 * k2)
  k4 = pose_dot(x + DT * k3)
  pose = (x + DT / 6 * (k1 + 2 * k2 + 2 * k3 + k4))[:3]

  steer = x[6]
  features = sc.stack([x[3], x[4] - steer, x[5], steer]) / sc.const(np.array([1.9, 0.6, 0.1, MAX_STEER]))
  w0, b0, w1, b1, w2, b2 = sc.split(model, MODEL_BLOCKS)
  h = sc.concat([features, sc.stack([u[1], u[0]])])
  h = activation(w0.reshape(LAYERS[0]) @ h + b0)
  h = activation(w1.reshape(LAYERS[1]) @ h + b1)
  learned = w2.reshape(LAYERS[2]) @ h + b2
  steer_next = steer + DT * (u[1] * MAX_STEER - steer) / STEER_TAU
  return sc.concat([pose, sc.stack([learned[0], learned[1] + steer_next, learned[2], steer_next])])


@sc.function(sc.arg("x", NX), sc.arg("u", 2), MODEL_ARG)
def prediction(x: sc.Expr, u: sc.Expr, model: sc.Expr) -> sc.Expr:
  # Smooth the rectifier and omit the low-speed dead zone for IPOPT derivatives.
  return vehicle_step(x, u, model, lambda h: 0.5 * (h + (h**2 + 0.01**2).sqrt()))


@sc.function(sc.arg("x", NX), sc.arg("u", 2), MODEL_ARG)
def plant_car(x: sc.Expr, u: sc.Expr, model: sc.Expr) -> sc.Expr:
  state = vehicle_step(x, u, model, lambda h: h.maximum(0.0))
  return sc.concat([state[:3], sc.stack([sc.where(state[3] >= 0.03, state[3], 0.0)]), state[4:]])


@sc.function(sc.arg("states", (CARS, NX)), sc.arg("controls", (CARS, 2)), MODEL_ARG, outputs=sc.arg("next", (CARS, NX)))
def plant_step(states: sc.Expr, controls: sc.Expr, model: sc.Expr) -> sc.Expr:
  return sc.vmap(plant_car, CARS)(states, controls, sc.broadcast(model))


def pair_barrier(xi: sc.Expr, xj: sc.Expr) -> sc.Expr:
  """Compare closing speed with how fast the cars can brake or pass wide."""
  dx, dy = xj[0] - xi[0], xj[1] - xi[1]
  velocity = world_velocity(xj) - world_velocity(xi)
  distance = (dx**2 + dy**2).sqrt()
  separation_rate = (dx * velocity[0] + dy * velocity[1]) / distance
  transverse_rate = (dx * velocity[1] - dy * velocity[0]) / distance
  clearance = distance - SAFETY_RADIUS
  smooth_abs = (clearance**2 + 0.05**2).sqrt()
  brake = ENVELOPE_C * smooth_abs**ENVELOPE_Q
  pass_wide = (smooth_abs * (distance + SAFETY_RADIUS)).sqrt() / SAFETY_RADIUS * transverse_rate
  return separation_rate + (clearance / smooth_abs) * (brake**4 + pass_wide**4).sqrt().sqrt()


@sc.function(sc.arg("xi", NX), sc.arg("xj", NX), sc.arg("xi_next", NX), sc.arg("xj_next", NX))
def pair_row(xi: sc.Expr, xj: sc.Expr, xi_next: sc.Expr, xj_next: sc.Expr) -> sc.Expr:
  return pair_barrier(xi_next, xj_next) - (1.0 - GAMMA) * pair_barrier(xi, xj)


def wall_barrier(x: sc.Expr) -> sc.Expr:
  velocity = world_velocity(x)
  vx, vy = velocity[0], velocity[1]
  clearance = sc.stack([x[0] - WALL_MARGIN, ARENA - WALL_MARGIN - x[0], x[1] - WALL_MARGIN, ARENA - WALL_MARGIN - x[1]])
  smooth_abs = (clearance**2 + 1e-8).sqrt()
  single_car_brake = ENVELOPE_C / 2.0 ** (1.0 - ENVELOPE_Q) * smooth_abs**ENVELOPE_Q
  return (clearance / smooth_abs) * single_car_brake - sc.stack([-vx, vx, -vy, vy])


@sc.function(sc.arg("x", NX), sc.arg("xnext", NX))
def wall_rows(x: sc.Expr, xnext: sc.Expr) -> sc.Expr:
  return wall_barrier(xnext) - (1.0 - GAMMA) * wall_barrier(x)


@sc.function(sc.arg("states", (CARS, NX)), sc.arg("controls", (CARS, 2)), MODEL_ARG, outputs=sc.arg("rows", ROWS))
def barriers(states: sc.Expr, controls: sc.Expr, model: sc.Expr) -> sc.Expr:
  predicted = sc.vmap(prediction, CARS)(states, controls, sc.broadcast(model))
  pairs = sc.vmap(pair_row, len(PAIR_I))(
    sc.gather(states, PAIR_I, axis=0),
    sc.gather(states, PAIR_J, axis=0),
    sc.gather(predicted, PAIR_I, axis=0),
    sc.gather(predicted, PAIR_J, axis=0),
  )
  walls = sc.vmap(wall_rows, CARS)(states, predicted)
  return sc.concat([pairs.ravel(), walls.ravel()])


@sc.problem(
  vars=sc.group(sc.arg("controls", (CARS, 2)), sc.arg("slack", ROWS)),
  params=sc.group(sc.arg("states", (CARS, NX)), sc.arg("desired", (CARS, 2)), MODEL_ARG),
)
def safety_filter(variables: tuple[sc.Expr, sc.Expr], params: tuple[sc.Expr, sc.Expr, sc.Expr]) -> sc.ProblemSpec[tuple[sc.Expr, sc.Expr]]:
  controls, slack = variables
  states, desired, model = params
  diff = controls - desired
  return sc.ProblemSpec(
    minimize=10.0 * sc.sumsqr(diff[:, 0]) + sc.sumsqr(diff[:, 1]) + 1000.0 * slack.sum(),
    ineq=(sc.bounded(barriers(states, controls, model) + slack, lo=0.0),),
    lb=(sc.const(-1.0), sc.const(0.0)),
    ub=(sc.const(1.0), sc.NO_UB),
  )


def initial_states() -> np.ndarray:
  rng = np.random.default_rng(SEED)
  states = np.zeros((CARS, NX))
  for i in range(CARS):
    while True:
      xy = rng.uniform(SAFETY_RADIUS + 0.4, ARENA - SAFETY_RADIUS - 0.4, size=2)
      if np.all(np.linalg.norm(xy - states[:i, :2], axis=1) >= SAFETY_RADIUS + 0.35):
        states[i, :4] = [*xy, rng.uniform(-np.pi, np.pi), 0.05]
        break
  return states


def min_distance(states: np.ndarray) -> float:
  return float(np.min(np.linalg.norm(states[..., PAIR_I, :2] - states[..., PAIR_J, :2], axis=-1)))


def run_episode(steps: int = 200, *, record: Path | None = None) -> tuple[np.ndarray, np.ndarray, list[sc.SolverStats], np.ndarray, np.ndarray]:
  model = load_model()
  solve = sc.solver(
    safety_filter,
    "ipopt",
    options={"print_level": 0, "sb": "yes", "tol": 1e-6, "max_iter": 300, "warm_start_init_point": "yes"},
  )
  state = initial_states()
  states, applied, targets, slacks, margins, violations, stats = [state], [], [], [], [], [], []
  warm = None
  for step in range(steps):
    # Ask every car to drive toward the center, then let the filter modify those requests.
    dx, dy = (ARENA / 2.0 - state[:, :2]).T
    error = (np.arctan2(dy, dx) - state[:, 2] + np.pi) % (2.0 * np.pi) - np.pi
    desired = np.column_stack([np.full(CARS, 0.55), np.clip(error / MAX_STEER, -1.0, 1.0)])
    params = (state, desired, model)
    warm = solve(params, x0=(desired, np.zeros(ROWS))) if warm is None else solve(params, warm=warm)
    raw, slack = warm[0]
    status = solve.stats()
    margin = float(np.min(barriers(state, raw, model) + slack))
    violation = float(np.max([0.0, -margin, np.max(np.abs(raw)) - 1.0, -slack.min()]))
    if not status.to_solver_status().ok or not violation <= 1e-6:
      raise RuntimeError(f"Safety filter solve {step} returned {status.status.name} with constraint violation {violation:g}")
    control = np.clip(raw, -1.0, 1.0)
    state = plant_step(state, control, model).copy()
    state[:, 2] = (state[:, 2] + np.pi) % (2.0 * np.pi) - np.pi
    states.append(state)
    applied.append(control)
    targets.append(desired)
    slacks.append(slack)
    margins.append(margin)
    violations.append(violation)
    stats.append(status)

  if record is not None:
    record_episode(record, states, applied, targets, slacks, margins, stats)
  return np.array(states), np.array(applied), stats, np.array(targets), np.array(violations)


def record_episode(
  path: Path,
  states: list[np.ndarray],
  applied: list[np.ndarray],
  targets: list[np.ndarray],
  slacks: list[np.ndarray],
  margins: list[float],
  stats: list[sc.SolverStats],
) -> None:
  from recording import CarShape, ControlState, PlanarVehicleState, RunMetadata, ScalarTelemetry, UnbumpercarsRecorder

  shape = CarShape(
    length=LF + LR + 0.33,
    width=0.9,
    height=0.5,
    center_offset=0.5 * (LF - LR),
    safety_radius=0.5 * COLLISION_RADIUS,
    keep_out_radius=0.5 * SAFETY_RADIUS,
    max_steer=MAX_STEER,
    arrow_length=SAFETY_RADIUS,
  )
  with UnbumpercarsRecorder(path, allow_overwrite=True, scene_center=(ARENA / 2, ARENA / 2, 0.0), car_shape=shape) as recorder:
    recorder.record_arena((0.0, ARENA, 0.0, ARENA), margin=WALL_MARGIN)
    recorder.record_metadata(
      RunMetadata(
        run_id=f"unbumpercars-ipopt+scaly-{SEED}",
        problem="unbumpercars",
        solver="ipopt",
        oracle="scaly",
        seed=SEED,
        dt=DT,
        config={"ncars": CARS, "steps": len(stats), "exact_hessian": True},
      )
    )
    for step, frame in enumerate(states):
      time_s = step * DT
      controls = (
        [
          ControlState(step=step, time_s=time_s, entity_id=str(i), desired=targets[step][i].tolist(), applied=applied[step][i].tolist())
          for i in range(CARS)
        ]
        if step < len(stats)
        else []
      )
      recorder.record_planar(
        [
          PlanarVehicleState(step=step, time_s=time_s, vehicle_id=str(i), x=float(x), y=float(y), yaw=float(yaw))
          for i, (x, y, yaw) in enumerate(frame[:, :3])
        ],
        controls=controls,
      )
      if controls:
        recorder.record_control(controls)
        status = stats[step]
        diff = applied[step] - targets[step]
        recorder.record_telemetry(
          ScalarTelemetry(
            step=step,
            time_s=time_s,
            success=status.to_solver_status().ok,
            solver_time_ms=1000.0 * status.t_total,
            fe_time_ms=1000.0 * status.t_fe,
            objective=status.obj,
            constraint_margin=margins[step],
            scalars={
              "iterations": float(status.iter),
              "qp_time_ms": 1000.0 * status.t_qp,
              "globalization_time_ms": 1000.0 * status.t_globalization,
              "glue_time_ms": 1000.0 * status.t_glue,
              "slack_l1": float(slacks[step].sum()),
              "slack_max": float(slacks[step].max()),
              "tracking_cost": float(np.sum(diff**2 * [10.0, 1.0])),
              "min_pair_distance": min_distance(frame),
            },
          )
        )


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--record", type=Path, metavar="MCAP", help="write a Foxglove recording")
  args = parser.parse_args()
  states, controls, stats, desired, violations = run_episode(record=args.record)
  closest = min_distance(states)
  print(f"{len(stats)} steps, closest pair {closest:.3f} m apart (contact at {COLLISION_RADIUS:.2f} m)")
  if args.record is not None:
    print(f"Recorded {args.record}")
