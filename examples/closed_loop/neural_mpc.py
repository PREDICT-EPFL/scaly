"""Swing a Furuta pendulum upright with model predictive control (MPC) on a learned model.

A Furuta pendulum is a pendulum hanging from the end of an arm that a motor turns about the vertical.
Its state is (theta, phi, theta rate, phi rate): theta is the pendulum angle, zero upright, and phi
the arm angle. The controller does not know the pendulum's physics. It predicts with the decoder of a
conditional neural process, a network trained on many pendulums, whose four-number latent code here
selects this one. Every 0.02 s it plans 12 steps ahead with IPOPT, under a torque limit and a limit
on the arm angle that a slack variable softens. Its terminal cost is the cost-to-go of the network
linearized upright.

The plant is the pendulum's rigid-body model, integrated in NumPy. The controller never sees it.

Pass ``--record neural_mpc.mcap`` to write a Foxglove recording.
"""

import argparse
from pathlib import Path
from typing import Annotated

import numpy as np
from scipy.linalg import solve_discrete_are

import scaly as sc
from scaly.utils import load_torch_state_dict

N, DT = 12, 0.02
ARM_LIMIT, TORQUE_LIMIT = 2.0, 0.05
ARM_LENGTH, ARM_MASS = 0.08949330135206067, 0.027303962257072
PENDULUM_LENGTH, PENDULUM_MASS = 0.1377502795417797, 0.00880773464519363

CHECKPOINT = load_torch_state_dict(Path(__file__).resolve().parent / "data/cnp_model.pth")
# The latent code of the pendulum used in the original swing-up experiment.
LATENT = np.array([-2.34141442, 0.16122490, -10.00758909, -1.65464341])


def weight(group: str, name: str) -> sc.Expr:
  return sc.const(CHECKPOINT[group][name].astype(np.float64))


@sc.function
def learned_step(x: sc.Vector4d, u: sc.Vector1d) -> sc.Vector4d:
  """Predict the change of the two rates over one step with the network, and integrate the angles."""
  features = sc.stack([x[0].sin(), x[0].cos(), x[2], x[3], u[0]])
  h = sc.concat([weight("x_direct_scaler", "weight") * features + weight("x_direct_scaler", "bias"), sc.const(LATENT)])
  for layer in (0, 2):
    h = 1.0 / (1.0 + (-(weight("decoder", f"mu_decoder.{layer}.weight") @ h)).exp())
  network = weight("decoder", "mu_decoder.4.weight") @ h + weight("decoder", "mu_decoder.4.bias")
  rate_change = weight("y_inverse_scaler", "weight") * network + weight("y_inverse_scaler", "bias")
  return x + sc.concat([DT * (x[2:] + 0.5 * rate_change), rate_change])


# The terminal cost is the cost-to-go of the network linearized upright, from the Riccati equation.
UPRIGHT = (np.zeros(4), np.zeros(1))
TERMINAL_WEIGHT = solve_discrete_are(
  np.asarray(sc.jacobian(learned_step, wrt="x")(*UPRIGHT), dtype=np.float64),
  np.asarray(sc.jacobian(learned_step, wrt="u")(*UPRIGHT), dtype=np.float64),
  np.diag(np.array([1.0, 10.0, 0.1, 0.1], dtype=np.float64)),
  np.eye(1),
)

type Plan = sc.Tup[
  Annotated[sc.MatrixXd, (N + 1, 4), "xs"],
  Annotated[sc.MatrixXd, (N, 1), "us"],
  Annotated[sc.Scalar64, "slack"],
]


@sc.problem
def pendulum_mpc(variables: Plan, measured: sc.Vector4d) -> sc.ProblemSpec[Plan]:
  xs, us, slack = variables
  predicted = sc.vmap(learned_step, N)(xs[:-1], us)
  theta, phi, theta_rate, phi_rate = (xs[:-1, i] for i in range(4))
  rate_change = xs[1:, 2:] - xs[:-1, 2:]
  cost = 5.0 * (1.0 - theta.cos()).sum() + 1.5 * sc.sumsqr(phi) + 0.005 * sc.sumsqr(theta_rate) + 0.01 * sc.sumsqr(phi_rate)
  cost += 0.05 * sc.sumsqr(rate_change[:, 0]) + 0.125 * sc.sumsqr(rate_change[:, 1]) + sc.sumsqr(us)
  terminal = sc.concat([sc.stack([2.0 * (0.5 * xs[-1, 0]).sin()]), xs[-1, 1:]])
  return sc.ProblemSpec(
    minimize=cost + sc.dot(terminal, sc.const(TERMINAL_WEIGHT) @ terminal) + 500.0 * (slack**2 + slack),
    eq=((predicted - xs[1:]).ravel(),),
    ineq=(
      sc.bounded(xs[0] - measured, lo=-1e-3, hi=1e-3),
      sc.bounded(xs[:, 1] + slack, lo=-ARM_LIMIT),
      sc.bounded(xs[:, 1] - slack, hi=ARM_LIMIT),
    ),
    lb=sc.tup(sc.NO_LB, sc.const(-TORQUE_LIMIT), sc.const(0.0)),
    ub=sc.tup(sc.NO_UB, sc.const(TORQUE_LIMIT), sc.const(5.0)),
  )


J_ARM = ARM_MASS * ARM_LENGTH**2 / 3.0 + PENDULUM_MASS * ARM_LENGTH**2
J_PENDULUM = PENDULUM_MASS * PENDULUM_LENGTH**2 / 3.0
COUPLING = PENDULUM_MASS * ARM_LENGTH * PENDULUM_LENGTH / 2.0


def dynamics(x: np.ndarray, torque: float) -> np.ndarray:
  theta, _, theta_rate, phi_rate = x
  mass = np.array([[J_PENDULUM, -COUPLING * np.cos(theta)], [-COUPLING * np.cos(theta), J_ARM + J_PENDULUM * np.sin(theta) ** 2]])
  forces = np.array(
    [
      0.5 * J_PENDULUM * np.sin(2.0 * theta) * phi_rate**2 + PENDULUM_MASS * PENDULUM_LENGTH * 9.81 / 2.0 * np.sin(theta),
      torque - J_PENDULUM * np.sin(2.0 * theta) * phi_rate * theta_rate - COUPLING * np.sin(theta) * theta_rate**2,
    ]
  )
  return np.concatenate([x[2:], np.linalg.solve(mass, forces)])


def plant_step(x: np.ndarray, torque: float, substeps: int = 80) -> np.ndarray:
  """Hold the torque for one step and integrate the rigid-body model with the midpoint rule."""
  h = DT / substeps
  for _ in range(substeps):
    x = x + h * dynamics(x + 0.5 * h * dynamics(x, torque), torque)
  return x


def upright_error(x: np.ndarray) -> np.ndarray:
  return np.abs((x[..., 0] + np.pi) % (2 * np.pi) - np.pi)


def run_episode(steps: int = 100) -> tuple[np.ndarray, np.ndarray, list[sc.SolverStats], np.ndarray, np.ndarray]:
  solve = sc.solver(pendulum_mpc, "ipopt", options={"print_level": 0, "sb": "yes", "max_iter": 50, "tol": 1e-6, "warm_start_init_point": "yes"})
  state = np.array([np.pi, 0.0, 0.0, 0.0])
  xs, us, slack = np.zeros((N + 1, 4)), np.zeros((N, 1)), np.array(0.0)
  xs[:, 0] = np.linspace(np.pi, 2.0 * np.pi, N + 1)

  states, controls, stats, plans, slacks = [state], [], [], [], []
  for step in range(steps):
    (plan, us, slack), *_ = solve(state, x0=(xs, us, slack))
    stats.append(solve.stats())
    if not stats[-1].to_solver_status().ok:
      raise RuntimeError(f"Solve {step} failed with {stats[-1].status.name}")
    control = np.clip(us[0], -TORQUE_LIMIT, TORQUE_LIMIT)
    state = plant_step(state, float(control[0]))
    states.append(state)
    controls.append(control)
    plans.append(plan)
    slacks.append(float(slack))

    # Shift the torques by a step, then roll out the learned model from the new measurement.
    us = np.concatenate([us[1:], us[-1:]])
    xs[0] = state
    for stage in range(N):
      xs[stage + 1] = learned_step(xs[stage], us[stage])
  return np.array(states), np.array(controls), stats, np.array(plans), np.array(slacks)


def record_episode(path: Path, states: np.ndarray, controls: np.ndarray, stats: list[sc.SolverStats], plans: np.ndarray, slacks: np.ndarray) -> None:
  from recording import FurutaShape, Recorder, furuta, furuta_plan_scene, furuta_static_scene

  shape = FurutaShape(arm_length=ARM_LENGTH, pendulum_length=PENDULUM_LENGTH, torque_scale=0.5 * ARM_LENGTH / TORQUE_LIMIT, arm_limit=ARM_LIMIT)
  with Recorder(path, "neural_mpc", DT) as recorder:
    recorder.scene(0, furuta_static_scene(shape), topic="/scene/static")
    for step, state in enumerate(states):
      torque = float(controls[step, 0]) if step < len(controls) else 0.0
      frames, scene = furuta(step * DT, shape, states[: step + 1, :2], torque)
      recorder.scene(step, scene, frames=frames)
      if step < len(controls):
        recorder.scene(step, furuta_plan_scene(step * DT, shape, plans[step, :, :2]), topic="/scene/horizon")
        recorder.control(step, "arm", [torque])
        error = float(np.rad2deg(upright_error(state)))
        recorder.telemetry(step, stats[step], constraint_margin=ARM_LIMIT - abs(state[1]), upright_error_deg=error, slack=slacks[step])


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--record", type=Path, metavar="MCAP", help="write a Foxglove recording")
  args = parser.parse_args()
  states, controls, stats, plans, slacks = run_episode()
  print(f"{len(stats)} steps, final pendulum error {np.rad2deg(upright_error(states[-1])):.3f} deg")
  if args.record is not None:
    record_episode(args.record, states, controls, stats, plans, slacks)
    print(f"Recorded {args.record}")
