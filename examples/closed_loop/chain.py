"""Steer the free end of a hanging chain with model predictive control."""

import argparse
from pathlib import Path

import numpy as np

import scaly as sc

MASSES, N, DT = 5, 12, 0.2
NU = 3
NPOS = 3 * (MASSES - 1)
NX = NPOS + 3 * (MASSES - 2)
END_REF = (0.75, 0.0, 0.0)


@sc.function(sc.arg("distance", 3))
def spring_accel(distance: sc.Expr) -> sc.Expr:
  return (1.0 / 0.033) * (1.0 - 0.033 / sc.norm_2(distance)) * distance


@sc.function(sc.arg("x", NX), sc.arg("u", NU))
def dynamics(x: sc.Expr, u: sc.Expr) -> sc.Expr:
  positions = sc.concat([sc.const(np.zeros(3)), x[:NPOS]]).reshape((MASSES, 3))
  links = sc.vmap(spring_accel, MASSES - 1)(positions[1:] - positions[:-1])
  accel = links[1:] - links[:-1] + sc.const(np.tile([0.0, 0.0, -9.81], (MASSES - 2, 1)))
  return sc.concat([x[NPOS:], u, accel.ravel()])


@sc.function(sc.arg("x", NX), sc.arg("u", NU), outputs=sc.arg("xnext", NX))
def plant_step(x: sc.Expr, u: sc.Expr) -> sc.Expr:
  k1 = dynamics(x, u)
  k2 = dynamics(x + DT / 2 * k1, u)
  k3 = dynamics(x + DT / 2 * k2, u)
  k4 = dynamics(x + DT * k3, u)
  return x + DT / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


@sc.problem(vars=sc.group(sc.arg("xs", (N + 1, NX)), sc.arg("us", (N, NU))), params=sc.arg("measured", NX))
def chain_mpc(variables: tuple[sc.Expr, sc.Expr], measured: sc.Expr) -> sc.ProblemSpec[tuple[sc.Expr, sc.Expr]]:
  xs, us = variables
  end_error = xs[:, NPOS - 3 : NPOS] - sc.const(np.tile(END_REF, (N + 1, 1)))
  stage_cost = 2.5 * sc.sumsqr(end_error[:-1]) + 25.0 * sc.sumsqr(xs[:-1, NPOS:]) + 0.1 * sc.sumsqr(us)
  predicted = sc.vmap(plant_step, N)(xs[:-1], us)
  return sc.ProblemSpec(
    minimize=stage_cost / (2 * N) + 5.0 * sc.sumsqr(end_error[-1]),
    eq=(xs[0] - measured, (predicted - xs[1:]).ravel()),
    lb=(sc.NO_LB, sc.const(-1.0)),
    ub=(sc.NO_UB, sc.const(1.0)),
  )


def positions(state: np.ndarray) -> np.ndarray:
  return np.concatenate([np.zeros(3), state[:NPOS]]).reshape(MASSES, 3)


def run_episode(steps: int = 90, *, record: Path | None = None) -> tuple[np.ndarray, np.ndarray, list[sc.SolverStats]]:
  solve = sc.solver(chain_mpc, "ipopt", options={"print_level": 0, "sb": "yes", "tol": 1e-6})
  state = np.zeros(NX)
  state[:NPOS:3] = np.linspace(7.0 / (MASSES - 1), 7.0, MASSES - 1)
  xs, us = np.empty((N + 1, NX)), np.zeros((N, NU))
  xs[0] = state
  for stage in range(N):
    xs[stage + 1] = plant_step(xs[stage], us[stage])

  states, controls, plans, stats = [state], [], [], []
  for step in range(steps):
    (xs, us), *_ = solve(state, x0=(xs, us))
    status = solve.stats()
    if not status.to_solver_status().ok:
      raise RuntimeError(f"Chain solve {step} failed with {status.status.name}")
    control = np.clip(us[0], -1.0, 1.0)
    state = plant_step(state, control)
    states.append(state)
    controls.append(control)
    stats.append(status)
    if record is not None:
      plans.append(xs)

    # Shift the previous solution and extend the final stage.
    xs = np.concatenate([xs[1:], [plant_step(xs[-1], us[-1])]])
    xs[0] = state
    us = np.concatenate([us[1:], us[-1:]])

  if record is not None:
    record_episode(record, states, controls, plans, stats)
  return np.array(states), np.array(controls), stats


def record_episode(path: Path, states: list[np.ndarray], controls: list[np.ndarray], plans: list[np.ndarray], stats: list[sc.SolverStats]) -> None:
  from recording import ChainPlan, ChainRecorder, ControlState, PointState3D, RunMetadata, solver_telemetry

  x, y, z = positions(states[0]).mean(axis=0)
  with ChainRecorder(path, allow_overwrite=True, scene_center=(float(x), float(y), float(z))) as recorder:
    recorder.record_metadata(
      RunMetadata(
        run_id="chain-M5-N12",
        problem="chain",
        solver="ipopt",
        oracle="scaly",
        seed=0,
        dt=DT,
        config={"n_masses": MASSES, "horizon": N, "steps": len(controls)},
      )
    )
    recorder.record_chain_references({"end-mass reference": END_REF})
    for step, state in enumerate(states):
      time_s = step * DT
      points = [
        PointState3D(step=step, time_s=time_s, point_id=str(i), x=float(x), y=float(y), z=float(z)) for i, (x, y, z) in enumerate(positions(state))
      ]
      control = ControlState(step=step, time_s=time_s, entity_id="tip", applied=controls[step].tolist()) if step < len(controls) else None
      recorder.record_chain(points, control=control)
      if control is not None:
        recorder.record_control([control])
        recorder.record_chain_plan(
          ChainPlan(step=step, time_s=time_s, n_masses=MASSES, nodes=[positions(node).ravel().tolist() for node in plans[step]])
        )
        recorder.record_telemetry(solver_telemetry(stats[step], step, time_s))


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--record", type=Path, metavar="MCAP", help="write a Foxglove recording")
  args = parser.parse_args()
  states, controls, stats = run_episode(record=args.record)
  errors = np.linalg.norm(states[:, NPOS - 3 : NPOS] - END_REF, axis=1)
  print(f"{len(stats)} steps, end-mass error {errors[0]:.3f} to {errors[-1]:.3f} m")
  if args.record is not None:
    print(f"Recorded {args.record}")
