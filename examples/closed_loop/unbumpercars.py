"""Keep eight cars apart with a safety filter built on a hyperbolic control barrier function.

Eight small cars drive in a 15 m square arena, each asking for the control that heads it to the
middle. Every 0.1 s the filter changes those requests as little as it can, solved with IPOPT, so that
over the next step the barrier of each pair of cars, and of each car and wall, shrinks by at most
35 %. The barrier of a pair compares how fast the two close in with how fast they could still brake
or pass wide of each other. Slack variables, at a high cost, keep the problem feasible.

Each car's state is (x, y, yaw, speed, front slip, rear slip, steering angle) and its control
(throttle, steering), both in [-1, 1]. A step moves the pose with the current velocities and predicts
the new speed, slips and steering with a trained network. The filter predicts with a smoothed copy of
that model and the plant steps with the model itself.

Pass ``--record unbumpercars.mcap`` to write a Foxglove recording.
"""

import argparse
from collections.abc import Callable
from pathlib import Path
from typing import Annotated

import numpy as np

import scaly as sc
from scaly.utils import load_torch_state_dict

CARS, DT = 8, 0.1
ARENA, WALL_MARGIN = 15.0, 1.0
COLLISION_RADIUS, SAFETY_RADIUS = 1.9, 2.28
LF, LR, MAX_STEER, STEER_TAU = 0.54, 0.33, 2.012, 0.155
GAMMA, ENVELOPE_C, ENVELOPE_Q = 0.35, 1.00994, 0.8355
PAIR_I, PAIR_J = np.triu_indices(CARS, k=1)
ROWS = len(PAIR_I) + 4 * CARS
LAYERS = ((256, 6), (128, 256), (3, 128))
MODEL_BLOCKS = tuple(size for out_dim, in_dim in LAYERS for size in (out_dim * in_dim, out_dim))

type State = Annotated[sc.VectorXd, 7]
type States = Annotated[sc.MatrixXd, (CARS, 7)]
type Controls = Annotated[sc.MatrixXd, (CARS, 2)]
type Slack = Annotated[sc.VectorXd, ROWS]
# The network's weights and biases, layer by layer. They are a parameter rather than constants because
# the generated code is far slower with constant matrices this large.
type Model = Annotated[sc.DenseTensor, sc.TensorType((sum(MODEL_BLOCKS),), diff=False)]


def load_model() -> np.ndarray:
  weights = load_torch_state_dict(Path(__file__).resolve().parent / "data/dt_kinematic_mlp.pt")
  return np.concatenate([weights[f"model.{i}.{name}"].ravel() for i in (0, 2, 4) for name in ("weight", "bias")]).astype(np.float64)


def world_velocity(x: sc.Expr) -> sc.Expr:
  yaw, speed, slip_front, slip_rear = (x[i] for i in range(2, 6))
  yaw_rate = speed * (slip_front - slip_rear).sin() / ((LF + LR) * slip_rear.cos())
  forward = speed * slip_front.cos()
  lateral = speed * slip_front.sin() - LF * yaw_rate
  return sc.stack([forward * yaw.cos() - lateral * yaw.sin(), forward * yaw.sin() + lateral * yaw.cos(), yaw_rate])


def vehicle_step(x: sc.Expr, u: sc.Expr, model: sc.Expr, activation: Callable[[sc.Expr], sc.Expr]) -> sc.Expr:
  """Advance the pose with fixed body velocities and predict the new velocities with the network."""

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


@sc.function
def prediction(x: State, u: sc.Vector2d, model: Model) -> State:
  # Smooth the rectifier and omit the low-speed dead zone so that IPOPT gets smooth derivatives.
  return vehicle_step(x, u, model, lambda h: 0.5 * (h + (h**2 + 0.01**2).sqrt()))


@sc.function
def plant_car(x: State, u: sc.Vector2d, model: Model) -> State:
  state = vehicle_step(x, u, model, lambda h: h.maximum(0.0))
  return sc.concat([state[:3], sc.stack([sc.where(state[3] >= 0.03, state[3], 0.0)]), state[4:]])


@sc.function
def plant_step(states: States, controls: Controls, model: Model) -> States:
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


@sc.function
def pair_row(xi: State, xj: State, xi_next: State, xj_next: State) -> sc.Scalar64:
  return pair_barrier(xi_next, xj_next) - (1.0 - GAMMA) * pair_barrier(xi, xj)


def wall_barrier(x: sc.Expr) -> sc.Expr:
  velocity = world_velocity(x)
  vx, vy = velocity[0], velocity[1]
  clearance = sc.stack([x[0] - WALL_MARGIN, ARENA - WALL_MARGIN - x[0], x[1] - WALL_MARGIN, ARENA - WALL_MARGIN - x[1]])
  smooth_abs = (clearance**2 + 1e-8).sqrt()
  single_car_brake = ENVELOPE_C / 2.0 ** (1.0 - ENVELOPE_Q) * smooth_abs**ENVELOPE_Q
  return (clearance / smooth_abs) * single_car_brake - sc.stack([-vx, vx, -vy, vy])


@sc.function
def wall_rows(x: State, xnext: State) -> sc.Vector4d:
  return wall_barrier(xnext) - (1.0 - GAMMA) * wall_barrier(x)


@sc.function
def barriers(states: States, controls: Controls, model: Model) -> Slack:
  predicted = sc.vmap(prediction, CARS)(states, controls, sc.broadcast(model))
  pairs = sc.vmap(pair_row, len(PAIR_I))(
    sc.gather(states, PAIR_I, axis=0),
    sc.gather(states, PAIR_J, axis=0),
    sc.gather(predicted, PAIR_I, axis=0),
    sc.gather(predicted, PAIR_J, axis=0),
  )
  walls = sc.vmap(wall_rows, CARS)(states, predicted)
  return sc.concat([pairs.ravel(), walls.ravel()])


type Decisions = sc.Tup[Annotated[Controls, "controls"], Annotated[Slack, "slack"]]


@sc.problem
def safety_filter(
  variables: Decisions, params: sc.Tup[Annotated[States, "states"], Annotated[Controls, "desired"], Annotated[Model, "model"]]
) -> sc.ProblemSpec[Decisions]:
  controls, slack = variables
  states, desired, model = params
  diff = controls - desired
  return sc.ProblemSpec(
    minimize=10.0 * sc.sumsqr(diff[:, 0]) + sc.sumsqr(diff[:, 1]) + 1000.0 * slack.sum(),
    ineq=(sc.bounded(barriers(states, controls, model) + slack, lo=0.0),),
    lb=sc.tup(sc.const(-1.0), sc.const(0.0)),
    ub=sc.tup(sc.const(1.0), sc.NO_UB),
  )


def initial_states() -> np.ndarray:
  """Place the cars at random, but always the same way, apart from each other and from the walls."""
  rng = np.random.default_rng(42)
  states = np.zeros((CARS, 7))
  for i in range(CARS):
    while True:
      xy = rng.uniform(SAFETY_RADIUS + 0.4, ARENA - SAFETY_RADIUS - 0.4, size=2)
      if np.all(np.linalg.norm(xy - states[:i, :2], axis=1) >= SAFETY_RADIUS + 0.35):
        states[i, :4] = [*xy, rng.uniform(-np.pi, np.pi), 0.05]
        break
  return states


def min_distance(states: np.ndarray) -> float:
  return float(np.min(np.linalg.norm(states[..., PAIR_I, :2] - states[..., PAIR_J, :2], axis=-1)))


def run_episode(steps: int = 200) -> tuple[np.ndarray, np.ndarray, list[sc.SolverStats], np.ndarray, np.ndarray, np.ndarray]:
  solve = sc.solver(safety_filter, "ipopt", options={"print_level": 0, "sb": "yes", "tol": 1e-6, "max_iter": 300, "warm_start_init_point": "yes"})
  model = load_model()
  state = initial_states()
  states, controls, stats, requests, slacks, margins = [state], [], [], [], [], []
  result = None
  for step in range(steps):
    # Ask every car to drive toward the center, then let the filter change those requests.
    dx, dy = (ARENA / 2.0 - state[:, :2]).T
    error = (np.arctan2(dy, dx) - state[:, 2] + np.pi) % (2.0 * np.pi) - np.pi
    desired = np.column_stack([np.full(CARS, 0.55), np.clip(error / MAX_STEER, -1.0, 1.0)])
    params = (state, desired, model)
    result = solve(params, x0=(desired, np.zeros(ROWS))) if result is None else solve(params, warm=result)
    stats.append(solve.stats())
    if not stats[-1].to_solver_status().ok:
      raise RuntimeError(f"Solve {step} failed with {stats[-1].status.name}")
    filtered, slack = result[0]
    margins.append(float(np.min(barriers(state, filtered, model) + slack)))
    control = np.clip(filtered, -1.0, 1.0)
    state = plant_step(state, control, model)
    states.append(state)
    controls.append(control)
    requests.append(desired)
    slacks.append(slack)
  return np.array(states), np.array(controls), stats, np.array(requests), np.array(slacks), np.array(margins)


def record_episode(
  path: Path, states: np.ndarray, controls: np.ndarray, stats: list[sc.SolverStats], desired: np.ndarray, slacks: np.ndarray, margins: np.ndarray
) -> None:
  from recording import CarShape, Recorder, arena_scene, cars

  shape = CarShape(
    length=LF + LR + 0.33,
    width=0.9,
    height=0.5,
    max_steer=MAX_STEER,
    center_offset=0.5 * (LF - LR),
    safety_radius=0.5 * COLLISION_RADIUS,
    keep_out_radius=0.5 * SAFETY_RADIUS,
    arrow_length=SAFETY_RADIUS,
  )
  ids = [str(i) for i in range(CARS)]
  with Recorder(path, "unbumpercars", DT, center=(ARENA / 2, ARENA / 2, 0.0)) as recorder:
    recorder.scene(0, arena_scene(ARENA, WALL_MARGIN), topic="/scene/static")
    for step, frame in enumerate(states):
      applied, wanted = (controls[step], desired[step]) if step < len(controls) else (None, None)
      frames, scene = cars(step * DT, ids, states[: step + 1, :, :3], shape, applied, wanted)
      recorder.scene(step, scene, frames=frames)
      if applied is not None and wanted is not None:
        for car_id, car_applied, car_wanted in zip(ids, applied, wanted, strict=True):
          recorder.control(step, car_id, car_applied, car_wanted)
        slack = slacks[step]
        recorder.telemetry(
          step, stats[step], constraint_margin=margins[step], slack_l1=slack.sum(), slack_max=slack.max(), min_pair_distance=min_distance(frame)
        )


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--record", type=Path, metavar="MCAP", help="write a Foxglove recording")
  args = parser.parse_args()
  states, controls, stats, desired, slacks, margins = run_episode()
  print(f"{len(stats)} steps, closest pair {min_distance(states):.3f} m apart (contact at {COLLISION_RADIUS:.2f} m)")
  if args.record is not None:
    record_episode(args.record, states, controls, stats, desired, slacks, margins)
    print(f"Recorded {args.record}")
